/* Quantized matvec kernels: the hot path of inference.
 *
 * Decode is memory-bandwidth bound: every token streams (almost) every
 * weight once. So the win comes from (a) reading few bytes per weight
 * (Q4_0 = 0.56 B/param, Q8_0 = 1.06 B/param), (b) never materializing
 * dequantized weights, and (c) integer dot products against a once-
 * quantized activation vector.
 *
 * Fast paths: Q8_0 and Q4_0 with AVX2 intrinsics, plus AVX-512-VNNI
 * (vpdpbusd) variants when the CPU/build has them (Q2_K/Q3_K included:
 * Q8_K-style activation blocks, register-tiled batched GEMM), F32/F16
 * with AVX2+FMA. Everything else (Q4_1/Q5_0/Q5_1, or any type on a pre-AVX2
 * CPU) uses a correct scalar dequantizing dot product. Rows are split
 * across OpenMP threads when built with -fopenmp.
 *
 * Prefill (bood_matmat, ntok > 1): activations for the whole chunk are
 * quantized first, then the loop is rows-outer / blocks-middle /
 * tokens-inner, so each weight block is streamed from RAM once per
 * chunk instead of once per token and then reused from cache for the
 * remaining tokens.
 */
#include "bood.h"
#include "iq_tables.h" /* IQ grid/codebook tables (ggml format constants) */
#include "tq_tables.h" /* TQ trellis "Hyb" codebook (fp16 bit patterns) */

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Phase-0 activation-quantization timers (always on: two clock reads
   per call against microseconds of work). quantize_act* runs serially
   on the calling thread before the parallel row loop, so its cost is
   pure decode latency while the other thread idles. */
static _Atomic uint64_t g_act_ns = 0, g_act_calls = 0;
static _Atomic uint64_t g_batch_ns = 0, g_batch_calls = 0;
static double quant_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
void bood_quant_prof(double *act_s, double *batch_s,
                     uint64_t *act_calls, uint64_t *batch_calls) {
    *act_s = (double)atomic_load(&g_act_ns) * 1e-9;
    *batch_s = (double)atomic_load(&g_batch_ns) * 1e-9;
    *act_calls = atomic_load(&g_act_calls);
    *batch_calls = atomic_load(&g_batch_calls);
}

#if defined(__AVX2__) || defined(__F16C__) || defined(__AVX512VNNI__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

/* ---- Runtime ISA dispatch -------------------------------------------
   Q2_K/Q3_K kernel selection is runtime-based so a build targeting
   AVX-512-VNNI does not fault on a Skylake-class CPU (AVX-512F+BW, no
   VNNI): CPUID is probed once (with OS ymm/zmm state checks),
   BOOD_ISA caps the detected level for testing/fallback, and the
   compiled-in kernel set bounds what dispatch may select. Other
   kernel families still select at compile time; when the build
   targets a higher level than the CPU has we warn once rather than
   misrouting silently. */
#if defined(__x86_64__)
/* Pure leaf->level mapping (unit-tested by tools/isa_test.c with
   synthetic CPUID values). Bits: leaf1 ECX: OSXSAVE=27, AVX=28
   (bit 5 is VMX — NOT AVX2; cloud VMs often hide VMX, and gating
   AVX2 on it silently demotes those hosts to scalar). Leaf7.0
   EBX: AVX2=5, AVX512F=16, AVX512BW=30, AVX512VL=31. Leaf7.0 ECX:
   AVX512VNNI=11. XCR0 must cover xmm+ymm (bits 1,2) for level>=1
   and additionally opmask/zmm-hi256/hi16-zmm (bits 5,6,7) for
   level>=2 — otherwise the OS would fault on 512-bit state. */
static int bood_isa_from_leaves(unsigned int leaf1_ecx,
                                unsigned long long xcr0,
                                unsigned int maxleaf,
                                unsigned int leaf7_ebx,
                                unsigned int leaf7_ecx) {
    int osxsave = (int)((leaf1_ecx >> 27) & 1u);
    int avx = (int)((leaf1_ecx >> 28) & 1u);
    int avx2 = (int)((leaf7_ebx >> 5) & 1u);
    int level = 0;
    if (osxsave && avx && avx2 && maxleaf >= 7 &&
        ((xcr0 & 0x6ull) == 0x6ull))
        level = 1; /* AVX2 + OS ymm state */
    if (level >= 1 && ((xcr0 & 0xe6ull) == 0xe6ull)) {
        int f512 = (int)((leaf7_ebx >> 16) & 1u);
        int bw = (int)((leaf7_ebx >> 30) & 1u);
        int vl = (int)((leaf7_ebx >> 31) & 1u);
        int vnni = (int)((leaf7_ecx >> 11) & 1u);
        if (f512 && bw) level = 2;
        if (f512 && bw && vl && vnni) level = 3;
    }
    return level;
}
#endif /* __x86_64__ */

#if defined(__x86_64__)
#include <cpuid.h>
static int bood_detect_isa(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    int osxsave = (int)((ecx >> 27) & 1u);
    unsigned long long xcr0 = 0;
    if (osxsave) {
        unsigned int lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = (unsigned long long)lo | ((unsigned long long)hi << 32);
    }
    unsigned int maxleaf = __get_cpuid_max(0, NULL);
    unsigned int b7 = 0, c7 = 0;
    if (maxleaf >= 7) {
        unsigned int a7, d7;
        __cpuid_count(7, 0, a7, b7, c7, d7);
    }
    return bood_isa_from_leaves(ecx, xcr0, maxleaf, b7, c7);
}
#endif

/* ISA levels: 0 scalar, 1 AVX2, 2 AVX-512F+BW, 3 AVX-512-VNNI. */
int bood_isa_level(void) {
    static _Atomic int cached = -1;
    int lv = atomic_load(&cached);
    if (lv >= 0) return lv;
#if defined(__x86_64__)
    lv = bood_detect_isa();
#else
    lv = 0;
#endif
    fprintf(stderr, "[bood] ISA detected level %d\n", lv);
    const char *e = getenv("BOOD_ISA");
    if (e) {
        int cap = -1;
        if (!strcmp(e, "avx2")) cap = 1;
        else if (!strcmp(e, "avx512")) cap = 2;
        else if (!strcmp(e, "vnni")) cap = 3;
        else if (!strcmp(e, "scalar")) cap = 0;
        if (cap >= 0 && cap < lv) lv = cap;
        fprintf(stderr, "[bood] BOOD_ISA=%s -> effective ISA level %d\n",
                e, lv);
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (lv < 3)
        fprintf(stderr, "[bood] warning: built with AVX-512-VNNI kernels "
                        "but CPU ISA level is %d; Q2_K/Q3_K dispatch at "
                        "runtime, other VNNI kernels may fault\n", lv);
#elif defined(__AVX512BW__)
    if (lv < 2)
        fprintf(stderr, "[bood] warning: built with AVX-512BW kernels "
                        "but CPU ISA level is %d\n", lv);
#endif
    atomic_store(&cached, lv);
    return lv;
}

/* Q2_K/Q3_K kernel ids (candidates are the compiled kernels
   whose ISA level the CPU meets; see the selection block). */
#define BK_SCALAR 0
#define BK_AVX2   1
#define BK_BW     2
#define BK_VNNI   3

/* Slot defaults per (type, phase): [0]=Q2_K, [1]=Q3_K;
   [0]=prefill, [1]=decode. Level order is vnni > bw > avx2,
   with one measured exception from the Step A report
   (tools/kernel_ab_bench.py, 2027-01-02, this host class:
   Xeon AVX-512-VNNI, interleaved 7-rep end-to-end A/B):
   prefill bw beat the vnni median by 9.5% (Q2_K, 7/7 paired
   wins) and 9.6% (Q3_K, 6/7), so both prefill slots default
   to bw. No decode challenger met the Step A gate (>=5%
   median AND >=6/7 wins: Q2_K avx2 -5.4% at 2/7, Q3_K bw
   -2.3% at 2/7), so decode defaults stay vnni. On-model
   calibration at load can still move any slot off this table
   (see bood_decide_kernel). */
static const int bood_default_kernel_table[2][2] = {
    /* Q2_K */ { BK_BW, BK_VNNI },
    /* Q3_K */ { BK_BW, BK_VNNI },
};

/* block size / bytes per block for each ggml type we can at least size */
int bood_ggml_block_size(uint32_t type) {
    switch (type) {
    case BOOD_GGML_F32: case BOOD_GGML_F16: case BOOD_GGML_BF16: return 1;
    case BOOD_GGML_Q4_0: case BOOD_GGML_Q4_1:
    case BOOD_GGML_Q5_0: case BOOD_GGML_Q5_1:
    case BOOD_GGML_Q8_0: case 9 /*Q8_1*/: return 32;
    case 10 /*Q2_K*/: return 256;
    case 11 /*Q3_K*/: return 256;
    case BOOD_GGML_Q4_K: return 256;
    case 13 /*Q5_K*/: return 256;
    case BOOD_GGML_Q6_K: return 256;
    case BOOD_GGML_IQ4_NL: return 32;
    case BOOD_GGML_IQ2_XXS: case BOOD_GGML_IQ2_XS: case BOOD_GGML_IQ2_S:
    case BOOD_GGML_IQ3_XXS: case BOOD_GGML_IQ3_S:
    case BOOD_GGML_IQ1_S: case BOOD_GGML_IQ1_M: case BOOD_GGML_IQ4_XS:
    case BOOD_GGML_IQ2_K: case BOOD_GGML_IQ3_K: case BOOD_GGML_IQ4_K:
    case BOOD_GGML_IQ5_K: case BOOD_GGML_IQ6_K:
        return 256;
    case BOOD_GGML_TQK6: case BOOD_GGML_TQK7: case BOOD_GGML_TQ2_T:
    case BOOD_GGML_TQP5: case BOOD_GGML_TQP6: case BOOD_GGML_TQP7:
        return 128;
    default: return 0;
    }
}
int bood_ggml_type_size(uint32_t type) {
    switch (type) {
    case BOOD_GGML_F32: return 4;
    case BOOD_GGML_F16: case BOOD_GGML_BF16: return 2;
    case BOOD_GGML_Q4_0: return 18;
    case BOOD_GGML_Q4_1: return 20;
    case BOOD_GGML_Q5_0: return 22;
    case BOOD_GGML_Q5_1: return 24;
    case BOOD_GGML_Q8_0: return 34;
    case 9: return 36;
    case 10: return 84;   /* Q2_K */
    case 11: return 110;  /* Q3_K */
    case BOOD_GGML_Q4_K: return 144;
    case 13: return 176;  /* Q5_K */
    case BOOD_GGML_Q6_K: return 210;
    case BOOD_GGML_IQ4_NL: return 18;   /* 32 elems */
    case BOOD_GGML_IQ2_XXS: return 66;  /* 256 elems */
    case BOOD_GGML_IQ2_XS: return 74;
    case BOOD_GGML_IQ2_S: return 82;
    case BOOD_GGML_IQ3_XXS: return 98;
    case BOOD_GGML_IQ3_S: return 110;
    case BOOD_GGML_IQ1_S: return 50;
    case BOOD_GGML_IQ1_M: return 56;
    case BOOD_GGML_IQ4_XS: return 136;
    case BOOD_GGML_IQ2_K: return 76;    /* 256 elems */
    case BOOD_GGML_IQ3_K: return 110;
    case BOOD_GGML_IQ4_K: return 144;
    case BOOD_GGML_IQ5_K: return 176;
    case BOOD_GGML_IQ6_K: return 212;
    case BOOD_GGML_TQK6: return 26;    /* 128 elems: d + 4*6 */
    case BOOD_GGML_TQK7: return 30;    /* d + 4*7 */
    case BOOD_GGML_TQ2_T: return 34;   /* d + 32 */
    case BOOD_GGML_TQP5: return 42;    /* d + 8*5 */
    case BOOD_GGML_TQP6: return 50;    /* d + 8*6 */
    case BOOD_GGML_TQP7: return 58;    /* d + 8*7 */
    default: return 0;
    }
}
bool bood_ggml_supported(uint32_t type) {
    switch (type) {
    case BOOD_GGML_F32: case BOOD_GGML_F16: case BOOD_GGML_BF16:
    case BOOD_GGML_Q4_0: case BOOD_GGML_Q4_1:
    case BOOD_GGML_Q5_0: case BOOD_GGML_Q5_1:
    case BOOD_GGML_Q8_0:
    case BOOD_GGML_Q2_K: case BOOD_GGML_Q3_K:
    case BOOD_GGML_Q4_K: case BOOD_GGML_Q5_K: case BOOD_GGML_Q6_K:
    case BOOD_GGML_IQ2_XXS: case BOOD_GGML_IQ2_XS: case BOOD_GGML_IQ2_S:
    case BOOD_GGML_IQ3_XXS: case BOOD_GGML_IQ3_S: case BOOD_GGML_IQ4_NL:
    case BOOD_GGML_IQ4_XS: case BOOD_GGML_IQ1_S: case BOOD_GGML_IQ1_M:
    case BOOD_GGML_IQ2_K: case BOOD_GGML_IQ3_K: case BOOD_GGML_IQ4_K:
    case BOOD_GGML_IQ5_K: case BOOD_GGML_IQ6_K:
    case BOOD_GGML_TQK6: case BOOD_GGML_TQK7: case BOOD_GGML_TQ2_T:
    case BOOD_GGML_TQP5: case BOOD_GGML_TQP6: case BOOD_GGML_TQP7:
        return true;
    default: return false;
    }
}

float bood_fp16_to_f32(uint16_t h) {
    /* NOTE: this is called once per quantization block (~19M times per
       generated token on a 0.5B Q4 model), so it must be a handful of
       instructions — the previous ldexpf() version cost more than the
       entire matvec. Hardware F16C when available, else a bit trick. */
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t frac = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign; /* zero */
        } else { /* subnormal: value = frac * 2^-24; normalize frac to
                    [1024,2047] and track the exponent (starts at -14
                    for the unshifted subnormal quantum) */
            int e = -14;
            while (!(frac & 0x400)) { frac <<= 1; e--; }
            frac &= 0x3ff;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13); /* inf / nan */
    } else {
        bits = sign | ((exp + 112) << 23) | (frac << 13); /* exp-15+127 */
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

static inline float rd_f16(const void *p) {
    uint16_t h; memcpy(&h, p, 2); return bood_fp16_to_f32(h);
}

/* Q4_K/Q5_K sub-block scale/min unpacking (ggml get_scale_min_k4):
   12 bytes hold eight 6-bit scales and eight 6-bit mins. j in 0..7. */
static inline void get_scale_min_k4(int j, const uint8_t *q,
                                    uint8_t *sc, uint8_t *mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/* ---- Agention trellis (TQ) helpers: ik tq2t_hyb_index / tqk_state /
   tqp_state (literal ports). State is a 16-bit window (masked to 15 bits
   inside the index hash) of a circular LSB-first bit stream. ---- */
static inline uint32_t tq_hyb_index(uint32_t e) {
    const uint32_t x = ((e >> 1) & 0x7fffu) * 0x9e3779b1u;
    return (e & 1) ? ((x >> 10) & 2047u) : (x >> 21);
}

static inline uint32_t tq_stream_state(const uint8_t *qs, int nbytes, int k,
                                       int tmax, int t) {
    const uint32_t off = (uint32_t)(tmax - t) * (uint32_t)k;
    const uint32_t i0 = off >> 3;
    const uint32_t w = (uint32_t)qs[i0] |
                       ((uint32_t)qs[(i0 + 1) % (uint32_t)nbytes] << 8) |
                       ((uint32_t)qs[(i0 + 2) % (uint32_t)nbytes] << 16);
    return (w >> (off & 7)) & 0xffffu;
}

/* ---- dequantize one row (embeddings; also the correctness reference) -- */
void bood_dequant_row(const bood_tensor_t *w, uint64_t row,
                      float *out, uint64_t ncol) {
    const uint8_t *base = (const uint8_t *)w->data;
    switch (w->type) {
    case BOOD_GGML_F32: {
        const float *r = (const float *)base + row * ncol;
        memcpy(out, r, ncol * sizeof(float));
        return; }
    case BOOD_GGML_F16: {
        const uint16_t *r = (const uint16_t *)base + row * ncol;
        for (uint64_t i = 0; i < ncol; i++) out[i] = bood_fp16_to_f32(r[i]);
        return; }
    case BOOD_GGML_BF16: {
        const uint16_t *r = (const uint16_t *)base + row * ncol;
        for (uint64_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)r[i] << 16;
            float f; memcpy(&f, &u, 4); out[i] = f;
        }
        return; }
    case BOOD_GGML_Q8_0: {
        uint64_t nb = ncol / 32;
        const uint8_t *r = base + row * nb * 34;
        for (uint64_t b = 0; b < nb; b++) {
            float d = rd_f16(r + b * 34);
            const int8_t *q = (const int8_t *)(r + b * 34 + 2);
            for (int i = 0; i < 32; i++) out[b * 32 + i] = d * (float)q[i];
        }
        return; }
    case BOOD_GGML_Q4_0: {
        uint64_t nb = ncol / 32;
        const uint8_t *r = base + row * nb * 18;
        for (uint64_t b = 0; b < nb; b++) {
            float d = rd_f16(r + b * 18);
            const uint8_t *q = r + b * 18 + 2;
            for (int i = 0; i < 16; i++) {
                out[b * 32 + i]      = d * (float)((q[i] & 0x0f) - 8);
                out[b * 32 + 16 + i] = d * (float)((q[i] >> 4) - 8);
            }
        }
        return; }
    case BOOD_GGML_Q4_1: {
        uint64_t nb = ncol / 32;
        const uint8_t *r = base + row * nb * 20;
        for (uint64_t b = 0; b < nb; b++) {
            float d = rd_f16(r + b * 20), m = rd_f16(r + b * 20 + 2);
            const uint8_t *q = r + b * 20 + 4;
            for (int i = 0; i < 16; i++) {
                out[b * 32 + i]      = d * (float)(q[i] & 0x0f) + m;
                out[b * 32 + 16 + i] = d * (float)(q[i] >> 4) + m;
            }
        }
        return; }
    case BOOD_GGML_Q5_0: {
        uint64_t nb = ncol / 32;
        const uint8_t *r = base + row * nb * 22;
        for (uint64_t b = 0; b < nb; b++) {
            float d = rd_f16(r + b * 22);
            uint32_t qh; memcpy(&qh, r + b * 22 + 2, 4);
            const uint8_t *q = r + b * 22 + 6;
            for (int i = 0; i < 16; i++) {
                int lo = (q[i] & 0x0f) + (((qh >> i) & 1) << 4);
                int hi = (q[i] >> 4) + (((qh >> (i + 16)) & 1) << 4);
                out[b * 32 + i]      = d * (float)(lo - 16);
                out[b * 32 + 16 + i] = d * (float)(hi - 16);
            }
        }
        return; }
    case BOOD_GGML_Q5_1: {
        uint64_t nb = ncol / 32;
        const uint8_t *r = base + row * nb * 24;
        for (uint64_t b = 0; b < nb; b++) {
            float d = rd_f16(r + b * 24), m = rd_f16(r + b * 24 + 2);
            uint32_t qh; memcpy(&qh, r + b * 24 + 4, 4);
            const uint8_t *q = r + b * 24 + 8;
            for (int i = 0; i < 16; i++) {
                int lo = (q[i] & 0x0f) + (((qh >> i) & 1) << 4);
                int hi = (q[i] >> 4) + (((qh >> (i + 16)) & 1) << 4);
                out[b * 32 + i]      = d * (float)lo + m;
                out[b * 32 + 16 + i] = d * (float)hi + m;
            }
        }
        return; }
    /* ---- K-quants: 256-element super-blocks (ggml layouts) -------- */
    case BOOD_GGML_Q4_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 144;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 144;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qs = blk + 16;
            float *o = out + b * 256;
            for (int g = 0; g < 4; g++) {
                for (int s = 0; s < 2; s++) {
                    uint8_t sc, mn;
                    get_scale_min_k4(2 * g + s, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qs + g * 32;
                    for (int l = 0; l < 32; l++)
                        o[g * 64 + s * 32 + l] =
                            A * (float)(s ? (qb[l] >> 4) : (qb[l] & 0x0f)) - B;
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_Q5_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 176;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 176;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qh = blk + 16, *qs = blk + 48;
            float *o = out + b * 256;
            for (int g = 0; g < 4; g++) {
                uint8_t u1 = (uint8_t)(1u << (2 * g)), u2 = (uint8_t)(2u << (2 * g));
                for (int s = 0; s < 2; s++) {
                    uint8_t sc, mn;
                    get_scale_min_k4(2 * g + s, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qs + g * 32;
                    for (int l = 0; l < 32; l++) {
                        int v = (s ? (qb[l] >> 4) : (qb[l] & 0x0f)) +
                                ((qh[l] & (s ? u2 : u1)) ? 16 : 0);
                        o[g * 64 + s * 32 + l] = A * (float)v - B;
                    }
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_Q6_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 210;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 210;
            float d = rd_f16(blk + 208);
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            float *o = out + b * 256;
            for (int h = 0; h < 2; h++) {
                const uint8_t *qlh = ql + h * 64, *qhh = qh + h * 32;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)(qlh[l] & 0x0f) | (((qhh[l] >> 0) & 3) << 4);
                    int q2 = (int)(qlh[l + 32] & 0x0f) | (((qhh[l] >> 2) & 3) << 4);
                    int q3 = (int)(qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4);
                    int q4 = (int)(qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4);
                    o[h * 128 + l]      = d * (float)sc[h * 8 + is]     * (float)(q1 - 32);
                    o[h * 128 + l + 32] = d * (float)sc[h * 8 + is + 2] * (float)(q2 - 32);
                    o[h * 128 + l + 64] = d * (float)sc[h * 8 + is + 4] * (float)(q3 - 32);
                    o[h * 128 + l + 96] = d * (float)sc[h * 8 + is + 6] * (float)(q4 - 32);
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_Q3_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 110;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 110;
            float d = rd_f16(blk + 108);
            const uint8_t *hm = blk, *qs = blk + 32, *scales = blk + 96;
            uint8_t sb[16];
            for (int i = 0; i < 4; i++) {
                sb[i]     = (scales[i] & 0x0f) | (((scales[8 + i] >> 0) & 3) << 4);
                sb[4 + i] = (scales[4 + i] & 0x0f) | (((scales[8 + i] >> 2) & 3) << 4);
                sb[8 + i] = ((scales[i] >> 4) & 0x0f) | (((scales[8 + i] >> 4) & 3) << 4);
                sb[12 + i] = ((scales[4 + i] >> 4) & 0x0f) | (((scales[8 + i] >> 6) & 3) << 4);
            }
            float *o = out + b * 256;
            int is = 0;
            uint8_t m = 1;
            for (int n = 0; n < 2; n++) {
                const uint8_t *q = qs + n * 32;
                for (int j = 0; j < 4; j++) {
                    int shift = 2 * j;
                    for (int seg = 0; seg < 2; seg++) {
                        float A = d * (float)((int)sb[is++] - 32);
                        for (int l = 0; l < 16; l++) {
                            int idx = seg * 16 + l;
                            int v = (int)((q[idx] >> shift) & 3) - ((hm[idx] & m) ? 0 : 4);
                            *o++ = A * (float)v;
                        }
                    }
                    m = (uint8_t)(m << 1);
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_Q2_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 84;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 84;
            float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
            const uint8_t *scales = blk, *qs = blk + 16;
            float *o = out + b * 256;
            int is = 0;
            for (int n = 0; n < 2; n++) {
                const uint8_t *q = qs + n * 32;
                for (int j = 0; j < 4; j++) {
                    int shift = 2 * j;
                    for (int seg = 0; seg < 2; seg++) {
                        uint8_t scb = scales[is++];
                        float A = d * (float)(scb & 0x0f), B = dm * (float)(scb >> 4);
                        for (int l = 0; l < 16; l++) {
                            int idx = seg * 16 + l;
                            *o++ = A * (float)((q[idx] >> shift) & 3) - B;
                        }
                    }
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    /* ---- IQ quants: scalar dequant (ggml dequantize_row_* semantics).
       These run through matvec_scalar / per-token matmat fallback;
       vectorized kernels are future work. ---- */
    case BOOD_GGML_IQ4_NL: {
        uint64_t nb = ncol / 32;
        const uint8_t *r = base + row * nb * 18;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 18;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            float *o = out + b * 32;
            for (int j = 0; j < 16; j++) {
                o[j] = d * (float)bood_kvalues_iq4nl[qs[j] & 0xf];
                o[j + 16] = d * (float)bood_kvalues_iq4nl[qs[j] >> 4];
            }
        }
        for (uint64_t i = nb * 32; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ4_XS: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 136;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 136;
            float d = rd_f16(blk);
            uint16_t sh; memcpy(&sh, blk + 2, 2);
            const uint8_t *sl = blk + 4, *qs = blk + 8;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (int)((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) |
                         (int)(((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; j++) {
                    o[j] = dl * (float)bood_kvalues_iq4nl[qs[j] & 0xf];
                    o[j + 16] = dl * (float)bood_kvalues_iq4nl[qs[j] >> 4];
                }
                o += 32; qs += 16;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ2_XXS: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 66;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 66;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                uint32_t a0, a1;
                memcpy(&a0, qs + 8 * ib, 4);
                memcpy(&a1, qs + 8 * ib + 4, 4);
                float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint8_t *grid = (const uint8_t *)(bood_iq2xxs_grid + ((a0 >> (8 * l)) & 0xff));
                    uint8_t signs = bood_ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                    for (int j = 0; j < 8; j++)
                        o[j] = db * (float)grid[j] *
                               (signs & bood_kmask_iq2xs[j] ? -1.0f : 1.0f);
                    o += 8;
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ2_XS: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 74;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 74;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2, *scales = blk + 66;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                float db[2];
                db[0] = d * (0.5f + (float)(scales[ib] & 0xf)) * 0.25f;
                db[1] = d * (0.5f + (float)(scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    uint16_t q; memcpy(&q, qs + 8 * ib + 2 * l, 2);
                    const uint8_t *grid = (const uint8_t *)(bood_iq2xs_grid + (q & 511));
                    uint8_t signs = bood_ksigns_iq2xs[q >> 9];
                    for (int j = 0; j < 8; j++)
                        o[j] = db[l / 2] * (float)grid[j] *
                               (signs & bood_kmask_iq2xs[j] ? -1.0f : 1.0f);
                    o += 8;
                }
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ2_S: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 82;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 82;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2, *qh = blk + 66, *scales = blk + 74;
            const uint8_t *signs = qs + 32;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                float db[2];
                db[0] = d * (0.5f + (float)(scales[ib] & 0xf)) * 0.25f;
                db[1] = d * (0.5f + (float)(scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint8_t *grid = (const uint8_t *)(bood_iq2s_grid +
                        (qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)));
                    for (int j = 0; j < 8; j++)
                        o[j] = db[l / 2] * (float)grid[j] *
                               (signs[l] & bood_kmask_iq2xs[j] ? -1.0f : 1.0f);
                    o += 8;
                }
                qs += 4; signs += 4;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ3_XXS: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 98;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 98;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            const uint8_t *sas = qs + 64;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                uint32_t aux; memcpy(&aux, sas + 4 * ib, 4);
                float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    uint8_t signs = bood_ksigns_iq2xs[(aux >> (7 * l)) & 127];
                    const uint8_t *g1 = (const uint8_t *)(bood_iq3xxs_grid + qs[2 * l]);
                    const uint8_t *g2 = (const uint8_t *)(bood_iq3xxs_grid + qs[2 * l + 1]);
                    for (int j = 0; j < 4; j++) {
                        o[j] = db * (float)g1[j] *
                               (signs & bood_kmask_iq2xs[j] ? -1.0f : 1.0f);
                        o[j + 4] = db * (float)g2[j] *
                                   (signs & bood_kmask_iq2xs[j + 4] ? -1.0f : 1.0f);
                    }
                    o += 8;
                }
                qs += 8;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ3_S: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 110;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 110;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74,
                          *scales = blk + 106;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib += 2) {
                float db1 = d * (1.0f + 2.0f * (float)(scales[ib / 2] & 0xf));
                float db2 = d * (1.0f + 2.0f * (float)(scales[ib / 2] >> 4));
                for (int half = 0; half < 2; half++) {
                    float db = half ? db2 : db1;
                    const uint8_t *qhb = qh + half;
                    for (int l = 0; l < 4; l++) {
                        const uint8_t *g1 = (const uint8_t *)(bood_iq3s_grid +
                            (qs[2 * l] | ((qhb[0] << (8 - 2 * l)) & 256)));
                        const uint8_t *g2 = (const uint8_t *)(bood_iq3s_grid +
                            (qs[2 * l + 1] | ((qhb[0] << (7 - 2 * l)) & 256)));
                        for (int j = 0; j < 4; j++) {
                            o[j] = db * (float)g1[j] *
                                   (signs[l] & bood_kmask_iq2xs[j] ? -1.0f : 1.0f);
                            o[j + 4] = db * (float)g2[j] *
                                       (signs[l] & bood_kmask_iq2xs[j + 4] ? -1.0f : 1.0f);
                        }
                        o += 8;
                    }
                    qs += 8; signs += 4;
                }
                qh += 2;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ1_S: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 50;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 50;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            const uint16_t *qh = (const uint16_t *)(blk + 34);
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                uint16_t qh16; memcpy(&qh16, &qh[ib], 2);
                float dl = d * (float)(2 * ((qh16 >> 12) & 7) + 1);
                float delta = (qh16 & 0x8000) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++) {
                    const int8_t *grid = (const int8_t *)(bood_iq1s_grid +
                        (qs[l] | (((qh16 >> (3 * l)) & 7) << 8)));
                    for (int j = 0; j < 8; j++) o[j] = dl * ((float)grid[j] + delta);
                    o += 8;
                }
                qs += 4;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ1_M: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 56;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 56;
            const uint8_t *qs = blk, *qh = blk + 32;
            const uint16_t *sc = (const uint16_t *)(blk + 48);
            uint16_t scv[4];
            for (int i = 0; i < 4; i++) memcpy(&scv[i], &sc[i], 2);
            uint16_t scale_bits = (uint16_t)((scv[0] >> 12) |
                ((scv[1] >> 8) & 0x00f0) | ((scv[2] >> 4) & 0x0f00) |
                (scv[3] & 0xf000));
            float d = bood_fp16_to_f32(scale_bits);
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                float dl1 = d * (float)(2 * ((scv[ib / 2] >> (6 * (ib % 2))) & 7) + 1);
                float dl2 = d * (float)(2 * ((scv[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
                uint16_t idx[4];
                idx[0] = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
                idx[1] = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
                idx[2] = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
                idx[3] = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
                float delta[4];
                delta[0] = (qh[0] & 0x08) ? -0.125f : 0.125f;
                delta[1] = (qh[0] & 0x80) ? -0.125f : 0.125f;
                delta[2] = (qh[1] & 0x08) ? -0.125f : 0.125f;
                delta[3] = (qh[1] & 0x80) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++) {
                    const int8_t *grid = (const int8_t *)(bood_iq1s_grid + idx[l]);
                    float dl = l < 2 ? dl1 : dl2;
                    for (int j = 0; j < 8; j++) o[j] = dl * ((float)grid[j] + delta[l]);
                    o += 8;
                }
                qs += 4; qh += 2;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    /* ---- ik_llama IQ-K superblocks: scalar dequant (iqk
       dequantize_row_iq*_k semantics, literal port). ---- */
    case BOOD_GGML_IQ2_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 76;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 76;
            float d = rd_f16(blk);
            uint16_t extra; memcpy(&extra, blk + 2, 2);
            const uint8_t *scales = blk + 4, *qs = blk + 12;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                float dl1 = d * (float)((int)(scales[ib] & 0xf) - 8);
                float dl2 = d * (float)((int)(scales[ib] >> 4) - 8);
                const int8_t *v1 = (extra & 1) ? bood_iq2nl_values + 4 : bood_iq2nl_values;
                const int8_t *v2 = (extra & 2) ? bood_iq2nl_values + 4 : bood_iq2nl_values;
                extra >>= 2;
                int shift = 2 * (ib % 4);
                const uint8_t *qb = qs + (ib / 4) * 32;
                for (int j = 0; j < 16; j++) {
                    o[j] = dl1 * (float)v1[(qb[j] >> shift) & 3];
                    o[j + 16] = dl2 * (float)v2[(qb[j + 16] >> shift) & 3];
                }
                o += 32;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ3_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 110;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 110;
            float d = rd_f16(blk);
            uint16_t extra, sh;
            memcpy(&extra, blk + 2, 2); memcpy(&sh, blk + 4, 2);
            const uint8_t *sl = blk + 6, *qs = blk + 14, *qh = blk + 78;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                float dl1 = d * (float)((2 * (int)(sl[ib] & 0xf) + 1) * ((sh & 1) ? -1 : 1));
                float dl2 = d * (float)((2 * (int)(sl[ib] >> 4) + 1) * ((sh & 2) ? -1 : 1));
                sh >>= 2;
                const int8_t *v1 = (extra & 1) ? bood_iq3nl_values + 8 : bood_iq3nl_values;
                const int8_t *v2 = (extra & 2) ? bood_iq3nl_values + 8 : bood_iq3nl_values;
                extra >>= 2;
                int shift_l = 2 * (ib % 4), shift_h = ib % 8;
                const uint8_t *qb = qs + (ib / 4) * 32;
                for (int j = 0; j < 16; j++) {
                    o[j] = dl1 * (float)v1[((qb[j] >> shift_l) & 3) |
                                           (((qh[j] >> shift_h) & 1) << 2)];
                    o[j + 16] = dl2 * (float)v2[((qb[j + 16] >> shift_l) & 3) |
                                                (((qh[j + 16] >> shift_h) & 1) << 2)];
                }
                o += 32;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ4_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 144;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 144;
            float d = rd_f16(blk);
            uint16_t extra; memcpy(&extra, blk + 2, 2);
            const uint8_t *shb = blk + 4, *sl = blk + 8, *qs = blk + 16;
            float *o = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                const uint8_t sh = (uint8_t)(shb[ib / 2] >> (4 * (ib % 2)));
                float dl1 = d * (float)(((sl[ib] & 0xf) | ((sh << 4) & 0x30)) - 32);
                float dl2 = d * (float)(((sl[ib] >> 4) | ((sh << 2) & 0x30)) - 32);
                const int8_t *v1 = (extra & 1) ? bood_iq4k_values_p1 : bood_kvalues_iq4nl;
                const int8_t *v2 = (extra & 2) ? bood_iq4k_values_p1 : bood_kvalues_iq4nl;
                extra >>= 2;
                const uint8_t *qb = qs + ib * 16;
                for (int j = 0; j < 16; j++) {
                    o[j] = dl1 * (float)v1[qb[j] & 0xf];
                    o[j + 16] = dl2 * (float)v2[qb[j] >> 4];
                }
                o += 32;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ5_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 176;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 176;
            float d = rd_f16(blk);
            uint16_t extra; memcpy(&extra, blk + 2, 2);
            const uint8_t *sh = blk + 4, *sl = blk + 8, *qs = blk + 16, *qh = blk + 144;
            float *o = out + b * 256;
            for (int ib = 0; ib < 4; ib++) {
                float dl1 = d * (float)(((sl[2 * ib] & 0xf) | ((sh[ib] << 4) & 0x30)) - 32);
                float dl2 = d * (float)(((sl[2 * ib] >> 4) | ((sh[ib] << 2) & 0x30)) - 32);
                float dl3 = d * (float)(((sl[2 * ib + 1] & 0xf) | ((sh[ib] >> 0) & 0x30)) - 32);
                float dl4 = d * (float)(((sl[2 * ib + 1] >> 4) | ((sh[ib] >> 2) & 0x30)) - 32);
                const int8_t *v1 = bood_iq5nl_values + ((extra & 1) << 5);
                const int8_t *v2 = bood_iq5nl_values + ((extra & 2) << 4);
                const int8_t *v3 = bood_iq5nl_values + ((extra & 4) << 3);
                const int8_t *v4 = bood_iq5nl_values + ((extra & 8) << 2);
                extra >>= 4;
                int shift = 2 * ib;
                const uint8_t *qb = qs + ib * 32;
                for (int j = 0; j < 16; j++) {
                    o[j] = dl1 * (float)v1[(qb[j] & 0xf) | (((qh[j] >> shift) & 1) << 4)];
                    o[j + 16] = dl2 * (float)v2[(qb[j + 16] & 0xf) | (((qh[j + 16] >> shift) & 1) << 4)];
                    o[j + 32] = dl3 * (float)v3[(qb[j] >> 4) | (((qh[j] >> shift) & 2) << 3)];
                    o[j + 48] = dl4 * (float)v4[(qb[j + 16] >> 4) | (((qh[j + 16] >> shift) & 2) << 3)];
                }
                o += 64;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_IQ6_K: {
        uint64_t nb = ncol / 256;
        const uint8_t *r = base + row * nb * 212;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 212;
            float d = rd_f16(blk);
            uint16_t extra; memcpy(&extra, blk + 2, 2);
            const int8_t *sl = (const int8_t *)(blk + 4);
            const uint8_t *qs = blk + 20, *qhb = blk + 148;
            float *o = out + b * 256;
            for (int ib = 0; ib < 4; ib++) {
                float dl1 = d * (float)sl[4 * ib + 0];
                float dl2 = d * (float)sl[4 * ib + 1];
                float dl3 = d * (float)sl[4 * ib + 2];
                float dl4 = d * (float)sl[4 * ib + 3];
                float m1 = (extra & 1) ? 1.0f : 0.0f;
                float m2 = (extra & 2) ? 1.0f : 0.0f;
                float m3 = (extra & 4) ? 1.0f : 0.0f;
                float m4 = (extra & 8) ? 1.0f : 0.0f;
                extra >>= 4;
                int shift = 4 * (ib % 2);
                const uint8_t *qb = qs + ib * 32;
                const uint8_t *qh = qhb + (ib / 2) * 32;
                for (int j = 0; j < 16; j++) {
                    float q1 = (float)((qb[j] & 0xf) | (((qh[j] >> shift) & 0x03) << 4));
                    float q2 = (float)((qb[j + 16] & 0xf) | (((qh[j + 16] >> shift) & 0x03) << 4));
                    float q3 = (float)((qb[j] >> 4) | (((qh[j] >> shift) & 0x0c) << 2));
                    float q4 = (float)((qb[j + 16] >> 4) | (((qh[j + 16] >> shift) & 0x0c) << 2));
                    o[j] = dl1 * (-127.f + q1 * (6.2568f + q1 * (-0.11218f + q1 * 0.0011972f)) + m1);
                    o[j + 16] = dl2 * (-127.f + q2 * (6.2568f + q2 * (-0.11218f + q2 * 0.0011972f)) + m2);
                    o[j + 32] = dl3 * (-127.f + q3 * (6.2568f + q3 * (-0.11218f + q3 * 0.0011972f)) + m3);
                    o[j + 48] = dl4 * (-127.f + q4 * (6.2568f + q4 * (-0.11218f + q4 * 0.0011972f)) + m4);
                }
                o += 64;
            }
        }
        for (uint64_t i = nb * 256; i < ncol; i++) out[i] = 0.0f;
        return; }
    /* ---- Agention trellis quants (ik dequantize_row_tqk, tq2_t, tqp;
       scalar ports, shared "Hyb" codebook). ---- */
    case BOOD_GGML_TQK6: case BOOD_GGML_TQK7: {
        int kb = (w->type == BOOD_GGML_TQK6) ? 6 : 7;
        int bsz = 2 + 4 * kb;
        uint64_t nb = ncol / 128;
        const uint8_t *r = base + row * nb * bsz;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * bsz;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            float *o = out + b * 128;
            for (int t = 0; t < 32; t++) {
                uint32_t s = tq_stream_state(qs, 4 * kb, kb, 31, t);
                for (int h = 0; h < 2; h++) {
                    uint32_t idx = tq_hyb_index(2 * s + (uint32_t)h);
                    *o++ = d * bood_fp16_to_f32(bood_tq2t_lut_f16[2 * idx]);
                    *o++ = d * bood_fp16_to_f32(bood_tq2t_lut_f16[2 * idx + 1]);
                }
            }
        }
        for (uint64_t i = nb * 128; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_TQ2_T: {
        uint64_t nb = ncol / 128;
        const uint8_t *r = base + row * nb * 34;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * 34;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            float *o = out + b * 128;
            for (int t = 0; t < 32; t++) {
                uint32_t s = ((uint32_t)qs[(t + 31) % 32] << 8) | qs[t];
                for (int h = 0; h < 2; h++) {
                    uint32_t idx = tq_hyb_index(2 * s + (uint32_t)h);
                    *o++ = d * bood_fp16_to_f32(bood_tq2t_lut_f16[2 * idx]);
                    *o++ = d * bood_fp16_to_f32(bood_tq2t_lut_f16[2 * idx + 1]);
                }
            }
        }
        for (uint64_t i = nb * 128; i < ncol; i++) out[i] = 0.0f;
        return; }
    case BOOD_GGML_TQP5: case BOOD_GGML_TQP6: case BOOD_GGML_TQP7: {
        int kb = (w->type == BOOD_GGML_TQP5) ? 5 : (w->type == BOOD_GGML_TQP6) ? 6 : 7;
        int bsz = 2 + 8 * kb;
        uint64_t nb = ncol / 128;
        const uint8_t *r = base + row * nb * bsz;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = r + b * bsz;
            float d = rd_f16(blk);
            const uint8_t *qs = blk + 2;
            float *o = out + b * 128;
            for (int t = 0; t < 64; t++) {
                uint32_t s = tq_stream_state(qs, 8 * kb, kb, 63, t);
                uint32_t idx = tq_hyb_index(2 * s);
                *o++ = d * bood_fp16_to_f32(bood_tq2t_lut_f16[2 * idx]);
                *o++ = d * bood_fp16_to_f32(bood_tq2t_lut_f16[2 * idx + 1]);
            }
        }
        for (uint64_t i = nb * 128; i < ncol; i++) out[i] = 0.0f;
        return; }
    default:
        for (uint64_t i = 0; i < ncol; i++) out[i] = 0.0f;
        return;
    }
}

/* ---- activation quantization (per 32-block, symmetric int8) ---------- */
/* Alongside the quantized values we keep each block's scale and the
   block sum sum(qx). The sum is what the AVX-512-VNNI dots need for
   their bias correction: vpdpbusd multiplies unsigned-by-signed bytes,
   so a signed weight w is fed as (w+128) (Q8_0) resp. a Q4_0 nibble
   u in 0..15 stands for (u-8); in both cases
       dot_signed = dpbusd_result - K * sum(qx)   (K = 128 resp. 8)
   exactly, in integer arithmetic. Computing the sums here costs one
   pass over the activations per matvec instead of one per weight row. */
static void quantize_one_block(const float *xb, int cnt, int8_t *qb,
                               float *scale_out, int32_t *sum_out) {
#if defined(__AVX2__) && defined(__SSE4_1__)
    /* Vectorized full-block path (the common case). Rounding is
       round-to-nearest-even (cvtps) vs scalar roundf's half-away:
       differs only on exact .5 products, well inside the logit
       tolerances the tests check; the scalar path below stays the
       reference for tails (cnt<32) and non-AVX2 builds. */
    if (cnt == 32) {
        __m256 v0 = _mm256_loadu_ps(xb),     v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 am = _mm256_max_ps(_mm256_andnot_ps(absmask, v0),
                                  _mm256_andnot_ps(absmask, v1));
        am = _mm256_max_ps(am, _mm256_andnot_ps(absmask, v2));
        am = _mm256_max_ps(am, _mm256_andnot_ps(absmask, v3));
        __m128 alo = _mm256_castps256_ps128(am), ahi = _mm256_extractf128_ps(am, 1);
        __m128 a128 = _mm_max_ps(alo, ahi);
        a128 = _mm_max_ps(a128, _mm_shuffle_ps(a128, a128, _MM_SHUFFLE(1, 0, 3, 2)));
        a128 = _mm_max_ps(a128, _mm_shuffle_ps(a128, a128, _MM_SHUFFLE(1, 1, 1, 1)));
        float amax = _mm_cvtss_f32(a128);
        if (amax > 0.0f) {
            float scale = amax / 127.0f;
            *scale_out = scale;
            __m256 inv = _mm256_set1_ps(1.0f / scale);
            const __m256i lo127 = _mm256_set1_epi32(-127), hi127 = _mm256_set1_epi32(127);
            __m128i g[8];
            const __m256 vs[4] = { v0, v1, v2, v3 };
            __m128i sumv = _mm_setzero_si128();
            for (int c = 0; c < 4; c++) {
                __m256i t = _mm256_cvtps_epi32(_mm256_mul_ps(vs[c], inv));
                t = _mm256_max_epi32(t, lo127);
                t = _mm256_min_epi32(t, hi127);
                g[2 * c]     = _mm256_castsi256_si128(t);
                g[2 * c + 1] = _mm256_extracti128_si256(t, 1);
                sumv = _mm_add_epi32(sumv, g[2 * c]);
                sumv = _mm_add_epi32(sumv, g[2 * c + 1]);
            }
            sumv = _mm_add_epi32(sumv, _mm_shuffle_epi32(sumv, _MM_SHUFFLE(1, 0, 3, 2)));
            sumv = _mm_add_epi32(sumv, _mm_shuffle_epi32(sumv, _MM_SHUFFLE(2, 3, 0, 1)));
            *sum_out = _mm_cvtsi128_si32(sumv);
            __m128i p0 = _mm_packs_epi32(g[0], g[1]);  /* elems 0..7  */
            __m128i p1 = _mm_packs_epi32(g[2], g[3]);  /* elems 8..15 */
            __m128i p2 = _mm_packs_epi32(g[4], g[5]);  /* elems 16..23 */
            __m128i p3 = _mm_packs_epi32(g[6], g[7]);  /* elems 24..31 */
            _mm_storeu_si128((__m128i *)qb, _mm_packs_epi16(p0, p1));
            _mm_storeu_si128((__m128i *)(qb + 16), _mm_packs_epi16(p2, p3));
            return;
        }
        /* amax == 0: fall through to scalar (scale := 1, zeros). */
    }
#endif
    float amax = 0.0f;
    for (int i = 0; i < cnt; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
    float scale = amax / 127.0f;
    if (scale == 0.0f) scale = 1.0f;
    *scale_out = scale;
    float inv = 1.0f / scale;
    int32_t sum = 0;
    for (int i = 0; i < cnt; i++) {
        float v = roundf(xb[i] * inv);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        qb[i] = (int8_t)v;
        sum += qb[i];
    }
    for (int i = cnt; i < 32; i++) qb[i] = 0;
    *sum_out = sum;
}

static __thread int8_t  *tls_qx = NULL;
static __thread float   *tls_qs = NULL;
static __thread int32_t *tls_qsum = NULL;
static __thread size_t   tls_cap_blocks = 0; /* in blocks of 32 */

static void quantize_act(const float *x, int64_t n, int8_t **qx_out,
                         float **qs_out, int32_t **qsum_out) {
    double _t0 = quant_now_ns();
    size_t nb = (size_t)((n + 31) / 32);
    if (nb > tls_cap_blocks) {
        free(tls_qx); free(tls_qs); free(tls_qsum);
        tls_qx = (int8_t *)malloc(nb * 32);
        tls_qs = (float *)malloc(nb * sizeof(float));
        tls_qsum = (int32_t *)malloc(nb * sizeof(int32_t));
        tls_cap_blocks = nb;
    }
    for (size_t b = 0; b < nb; b++) {
        int64_t rem = n - (int64_t)(b * 32);
        int cnt = rem < 32 ? (int)rem : 32;
        quantize_one_block(x + b * 32, cnt, tls_qx + b * 32,
                           &tls_qs[b], &tls_qsum[b]);
    }
    *qx_out = tls_qx;
    *qs_out = tls_qs;
    *qsum_out = tls_qsum;
    atomic_fetch_add(&g_act_ns, (uint64_t)(quant_now_ns() - _t0));
    atomic_fetch_add(&g_act_calls, 1);
}

/* Batched variant: x is [ntok][n]; outputs are flat [ntok][nb] blocks
   (stride nb blocks per token). Buffers are thread-local and grow on
   demand, like the single-vector ones above. */
static __thread int8_t  *tls_bqx = NULL;
static __thread float   *tls_bqs = NULL;
static __thread int32_t *tls_bqsum = NULL;
static __thread size_t   tls_bcap_blocks = 0; /* total blocks, all tokens */

static void quantize_act_batch(const float *x, int64_t n, uint32_t ntok,
                               int8_t **qx_out, float **qs_out,
                               int32_t **qsum_out, int64_t *nb_out) {
    double _t0 = quant_now_ns();
    int64_t nb = (n + 31) / 32;
    size_t total = (size_t)ntok * (size_t)nb;
    if (total > tls_bcap_blocks) {
        free(tls_bqx); free(tls_bqs); free(tls_bqsum);
        tls_bqx = (int8_t *)malloc(total * 32);
        tls_bqs = (float *)malloc(total * sizeof(float));
        tls_bqsum = (int32_t *)malloc(total * sizeof(int32_t));
        tls_bcap_blocks = total;
    }
    /* tokens are independent slices of the scratch; parallelize for
       full chunks (was serial: the other core idled through it).
       NOTE: the buffers are __thread locals of the calling thread —
       workers would see NULL copies, so capture plain locals first. */
    int8_t *bqx = tls_bqx;
    float *bqs = tls_bqs;
    int32_t *bqsum = tls_bqsum;
    #pragma omp parallel for schedule(static) if(total >= 1024)
    for (uint32_t t = 0; t < ntok; t++) {
        const float *xt = x + (size_t)t * (size_t)n;
        int8_t *qxt = bqx + (size_t)t * (size_t)nb * 32;
        float *qst = bqs + (size_t)t * (size_t)nb;
        int32_t *qsumt = bqsum + (size_t)t * (size_t)nb;
        for (int64_t b = 0; b < nb; b++) {
            int64_t rem = n - b * 32;
            int cnt = rem < 32 ? (int)rem : 32;
            quantize_one_block(xt + b * 32, cnt, qxt + b * 32,
                               &qst[b], &qsumt[b]);
        }
    }
    *qx_out = tls_bqx;
    *qs_out = tls_bqs;
    *qsum_out = tls_bqsum;
    *nb_out = nb;
    atomic_fetch_add(&g_batch_ns, (uint64_t)(quant_now_ns() - _t0));
    atomic_fetch_add(&g_batch_calls, 1);
}

/* Public front-end (engine.c): quantized activations live in
   thread-local scratch, valid until the next call on this thread. */
int8_t *bood_quantize_act_batch(const float *x, int64_t n, uint32_t ntok,
                                float **qs_out, int32_t **qsum_out,
                                int64_t *nb_out) {
    int8_t *qx;
    quantize_act_batch(x, n, ntok, &qx, qs_out, qsum_out, nb_out);
    return qx;
}

/* ---- scalar reference matvec (any supported type, via dequant) ------- */
static void matvec_scalar(const bood_tensor_t *w, const float *x, float *y,
                          int64_t nrow, int64_t ncol) {
    if (w->type == BOOD_GGML_F32) {
        const float *W = (const float *)w->data;
        #pragma omp parallel for schedule(static) if(nrow >= 512)
        for (int64_t r = 0; r < nrow; r++) {
            const float *wr = W + r * ncol;
            float s = 0.0f;
            for (int64_t i = 0; i < ncol; i++) s += wr[i] * x[i];
            y[r] = s;
        }
        return;
    }
    /* scratch row on stack via alloca-free heap: use a thread-local buffer */
    static __thread float *rowbuf = NULL;
    static __thread size_t rowcap = 0;
    if ((size_t)ncol > rowcap) {
        free(rowbuf);
        rowbuf = (float *)malloc((size_t)ncol * sizeof(float));
        rowcap = (size_t)ncol;
    }
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        /* NOTE: rowbuf is per-thread (TLS), safe under OpenMP — but each
           worker grows its own copy lazily here; the allocation above
           only covers the calling thread. (Previously workers
           dereferenced a NULL buffer for nrow >= 512.) */
        if ((size_t)ncol > rowcap) {
            free(rowbuf);
            rowbuf = (float *)malloc((size_t)ncol * sizeof(float));
            rowcap = (size_t)ncol;
        }
        bood_dequant_row(w, (uint64_t)r, rowbuf, (uint64_t)ncol);
        float s = 0.0f;
        for (int64_t i = 0; i < ncol; i++) s += rowbuf[i] * x[i];
        y[r] = s;
    }
}

#if defined(__AVX2__)
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
static inline int32_t hsum256i(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* (Per-block horizontal-sum dots were replaced by the unreduced
   dotvec_* helpers below + vector accumulators in the kernels.) */
#endif /* __AVX2__ */

#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
/* AVX-512-VNNI prep (vpdpbusd: unsigned x signed bytes -> epi32).
   Per-block integer dots are exact, identical to the AVX2/scalar
   paths; the -K*sum(qx) correction (see quantize_one_block) accounts
   for the unsigned reinterpretation of the weights and is applied by
   the kernels as a scalar side accumulator. */

/* Q4_0 nibbles (unsigned 0..15, bias -8) prepped for dpbusd against
   int8 activations. The 16 packed bytes are duplicated into both
   128-bit lanes of a YMM; one lane is masked to the low nibbles, the
   other (shifted right 4, exact after the 0x0f mask) to the high
   nibbles, giving the byte order [lo0..lo15, hi0..hi15] that matches
   the activations. */
static inline __m256i prep_q4_0_vnni(const uint8_t *qw) {
    __m128i p = _mm_loadu_si128((const __m128i *)qw);
    __m256i packed = _mm256_inserti128_si256(_mm256_castsi128_si256(p), p, 1);
    /* per-BYTE 0x0f masks (bytes are packed pairs here, unlike the AVX2
       path where cvtepu8_epi16 has already widened them to words) */
    __m256i wlo = _mm256_and_si256(packed, _mm256_set1_epi8(0x0f));
    __m256i whi = _mm256_and_si256(_mm256_srli_epi16(packed, 4),
                                   _mm256_set1_epi8(0x0f));
    return _mm256_inserti128_si256(wlo, _mm256_castsi256_si128(whi), 1);
}
#endif /* AVX2 && AVX512-VNNI && AVX512VL */

/* Q4_K sub-block dots: one 32-element sub-block's nibbles are the low
   (or high) nibbles of 32 consecutive qs bytes. The result is the
   unsigned dot sum(nibble * qx); callers combine it as
   qs_scale * (A * dot - B * sum_qx) with A/B the sub-block scale/min. */
#if defined(__AVX2__)
static inline void prep_q4k_avx2(const uint8_t *qs32, int high,
                                 __m256i *wp0, __m256i *wp1) {
    *wp0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs32));
    *wp1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(qs32 + 16)));
    if (high) {
        *wp0 = _mm256_srli_epi16(*wp0, 4);
        *wp1 = _mm256_srli_epi16(*wp1, 4);
    }
    __m256i mask = _mm256_set1_epi16(0x000f);
    *wp0 = _mm256_and_si256(*wp0, mask);
    *wp1 = _mm256_and_si256(*wp1, mask);
}
#endif /* __AVX2__ */

#if defined(__AVX2__)
/* FMA where available (x86-64-v3+), else separate mul+add. */
static inline __m256 fmadd256_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
/* Q4_0 prep (AVX2): signed epi16 value vectors (nibble-8) for elems
   0..15 (lo nibbles) and 16..31 (hi nibbles). */
static inline void prep_q4_0_avx2(const uint8_t *qs16, __m256i *wp0, __m256i *wp1) {
    __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs16));
    __m256i mask = _mm256_set1_epi16(0x000f);
    __m256i eight = _mm256_set1_epi16(8);
    *wp0 = _mm256_sub_epi16(_mm256_and_si256(v, mask), eight);
    *wp1 = _mm256_sub_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), mask), eight);
}
/* Unreduced epi32 dot product (8 lanes of partial sums) of two epi16
   weight vectors against 32 int8 activations. The vector-accumulator
   kernels below scale and fold these into a __m256 float accumulator
   across blocks and horizontal-sum once per row, instead of the old
   per-block hsum + scalar accumulate (measured 1.2-1.5x on decode,
   1.4-1.8x on prefill matmat). Per-block integer dots stay exact;
   only the float summation order changes. */
static inline __m256i dotvec_epi16_avx2(__m256i wp0, __m256i wp1, const int8_t *qx) {
    __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qx));
    __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qx + 16)));
    return _mm256_add_epi32(_mm256_madd_epi16(wp0, x0),
                            _mm256_madd_epi16(wp1, x1));
}
/* Unreduced epi32 dot of 16 int8 pairs (for Q6_K 16-element segments). */
static inline __m256i dotvec_8x16_avx2(const int8_t *a, const int8_t *b) {
    return _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a)),
                             _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)b)));
}
#endif /* __AVX2__ */

#if defined(__AVX2__)
/* Q4_1 prep: 16 nibble bytes -> epi16 value vectors for elems 0..15
   (lo nibbles) and 16..31 (hi nibbles), values in [0,15]. */
static inline void prep_q4_1_avx2(const uint8_t *qs16, __m256i *wp0, __m256i *wp1) {
    __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs16));
    __m256i mask = _mm256_set1_epi16(0x000f);
    *wp0 = _mm256_and_si256(v, mask);
    *wp1 = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
}
#endif /* __AVX2__ */

#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
/* ymm (256-bit) VNNI preps for the vector-accumulator kernels: the
   dpbusd result stays as 8 epi32 partial-sum lanes (no horizontal
   sum, no 512-bit ops with only 32 useful bytes). */
static inline __m256i prep_q8_vnni256(const int8_t *a) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)a),
                            _mm256_set1_epi8((char)0x80));
}
static inline __m256i prep_q4k_vnni256(const uint8_t *qs32, int high) {
    __m256i w = _mm256_loadu_si256((const __m256i *)qs32);
    if (high) w = _mm256_srli_epi16(w, 4);
    return _mm256_and_si256(w, _mm256_set1_epi8(0x0f));
}
static inline __m256i prep_q4_1_vnni256(const uint8_t *qs16) {
    __m128i p = _mm_loadu_si128((const __m128i *)qs16);
    __m128i m = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(p, m);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), m);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static inline __m256i prep_u8x32_vnni256(const uint8_t *v32) {
    return _mm256_loadu_si256((const __m256i *)v32);
}
static inline __m256i dotvec_vnni256(__m256i wu, const int8_t *qx) {
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu,
                               _mm256_loadu_si256((const __m256i *)qx));
}
#endif /* AVX2 && AVX512-VNNI && AVX512VL */

/* Q5_0/Q5_1: expand the 32 5-bit values (nibbles + qh high bits) into
   unsigned bytes v[32] in element order. The qh bit expansion uses a
   byte->bit-spread table (byte i of the entry = bit i of the input
   byte); nibble+bit combination is SIMD where available. The scalar
   bit-at-a-time loop cost ~3x decode speed on these types. */
static const uint64_t q5_bit_spread[256] = {
    0x0000000000000000ULL, 0x0000000000000001ULL, 0x0000000000000100ULL, 0x0000000000000101ULL, 0x0000000000010000ULL, 0x0000000000010001ULL, 0x0000000000010100ULL, 0x0000000000010101ULL,
    0x0000000001000000ULL, 0x0000000001000001ULL, 0x0000000001000100ULL, 0x0000000001000101ULL, 0x0000000001010000ULL, 0x0000000001010001ULL, 0x0000000001010100ULL, 0x0000000001010101ULL,
    0x0000000100000000ULL, 0x0000000100000001ULL, 0x0000000100000100ULL, 0x0000000100000101ULL, 0x0000000100010000ULL, 0x0000000100010001ULL, 0x0000000100010100ULL, 0x0000000100010101ULL,
    0x0000000101000000ULL, 0x0000000101000001ULL, 0x0000000101000100ULL, 0x0000000101000101ULL, 0x0000000101010000ULL, 0x0000000101010001ULL, 0x0000000101010100ULL, 0x0000000101010101ULL,
    0x0000010000000000ULL, 0x0000010000000001ULL, 0x0000010000000100ULL, 0x0000010000000101ULL, 0x0000010000010000ULL, 0x0000010000010001ULL, 0x0000010000010100ULL, 0x0000010000010101ULL,
    0x0000010001000000ULL, 0x0000010001000001ULL, 0x0000010001000100ULL, 0x0000010001000101ULL, 0x0000010001010000ULL, 0x0000010001010001ULL, 0x0000010001010100ULL, 0x0000010001010101ULL,
    0x0000010100000000ULL, 0x0000010100000001ULL, 0x0000010100000100ULL, 0x0000010100000101ULL, 0x0000010100010000ULL, 0x0000010100010001ULL, 0x0000010100010100ULL, 0x0000010100010101ULL,
    0x0000010101000000ULL, 0x0000010101000001ULL, 0x0000010101000100ULL, 0x0000010101000101ULL, 0x0000010101010000ULL, 0x0000010101010001ULL, 0x0000010101010100ULL, 0x0000010101010101ULL,
    0x0001000000000000ULL, 0x0001000000000001ULL, 0x0001000000000100ULL, 0x0001000000000101ULL, 0x0001000000010000ULL, 0x0001000000010001ULL, 0x0001000000010100ULL, 0x0001000000010101ULL,
    0x0001000001000000ULL, 0x0001000001000001ULL, 0x0001000001000100ULL, 0x0001000001000101ULL, 0x0001000001010000ULL, 0x0001000001010001ULL, 0x0001000001010100ULL, 0x0001000001010101ULL,
    0x0001000100000000ULL, 0x0001000100000001ULL, 0x0001000100000100ULL, 0x0001000100000101ULL, 0x0001000100010000ULL, 0x0001000100010001ULL, 0x0001000100010100ULL, 0x0001000100010101ULL,
    0x0001000101000000ULL, 0x0001000101000001ULL, 0x0001000101000100ULL, 0x0001000101000101ULL, 0x0001000101010000ULL, 0x0001000101010001ULL, 0x0001000101010100ULL, 0x0001000101010101ULL,
    0x0001010000000000ULL, 0x0001010000000001ULL, 0x0001010000000100ULL, 0x0001010000000101ULL, 0x0001010000010000ULL, 0x0001010000010001ULL, 0x0001010000010100ULL, 0x0001010000010101ULL,
    0x0001010001000000ULL, 0x0001010001000001ULL, 0x0001010001000100ULL, 0x0001010001000101ULL, 0x0001010001010000ULL, 0x0001010001010001ULL, 0x0001010001010100ULL, 0x0001010001010101ULL,
    0x0001010100000000ULL, 0x0001010100000001ULL, 0x0001010100000100ULL, 0x0001010100000101ULL, 0x0001010100010000ULL, 0x0001010100010001ULL, 0x0001010100010100ULL, 0x0001010100010101ULL,
    0x0001010101000000ULL, 0x0001010101000001ULL, 0x0001010101000100ULL, 0x0001010101000101ULL, 0x0001010101010000ULL, 0x0001010101010001ULL, 0x0001010101010100ULL, 0x0001010101010101ULL,
    0x0100000000000000ULL, 0x0100000000000001ULL, 0x0100000000000100ULL, 0x0100000000000101ULL, 0x0100000000010000ULL, 0x0100000000010001ULL, 0x0100000000010100ULL, 0x0100000000010101ULL,
    0x0100000001000000ULL, 0x0100000001000001ULL, 0x0100000001000100ULL, 0x0100000001000101ULL, 0x0100000001010000ULL, 0x0100000001010001ULL, 0x0100000001010100ULL, 0x0100000001010101ULL,
    0x0100000100000000ULL, 0x0100000100000001ULL, 0x0100000100000100ULL, 0x0100000100000101ULL, 0x0100000100010000ULL, 0x0100000100010001ULL, 0x0100000100010100ULL, 0x0100000100010101ULL,
    0x0100000101000000ULL, 0x0100000101000001ULL, 0x0100000101000100ULL, 0x0100000101000101ULL, 0x0100000101010000ULL, 0x0100000101010001ULL, 0x0100000101010100ULL, 0x0100000101010101ULL,
    0x0100010000000000ULL, 0x0100010000000001ULL, 0x0100010000000100ULL, 0x0100010000000101ULL, 0x0100010000010000ULL, 0x0100010000010001ULL, 0x0100010000010100ULL, 0x0100010000010101ULL,
    0x0100010001000000ULL, 0x0100010001000001ULL, 0x0100010001000100ULL, 0x0100010001000101ULL, 0x0100010001010000ULL, 0x0100010001010001ULL, 0x0100010001010100ULL, 0x0100010001010101ULL,
    0x0100010100000000ULL, 0x0100010100000001ULL, 0x0100010100000100ULL, 0x0100010100000101ULL, 0x0100010100010000ULL, 0x0100010100010001ULL, 0x0100010100010100ULL, 0x0100010100010101ULL,
    0x0100010101000000ULL, 0x0100010101000001ULL, 0x0100010101000100ULL, 0x0100010101000101ULL, 0x0100010101010000ULL, 0x0100010101010001ULL, 0x0100010101010100ULL, 0x0100010101010101ULL,
    0x0101000000000000ULL, 0x0101000000000001ULL, 0x0101000000000100ULL, 0x0101000000000101ULL, 0x0101000000010000ULL, 0x0101000000010001ULL, 0x0101000000010100ULL, 0x0101000000010101ULL,
    0x0101000001000000ULL, 0x0101000001000001ULL, 0x0101000001000100ULL, 0x0101000001000101ULL, 0x0101000001010000ULL, 0x0101000001010001ULL, 0x0101000001010100ULL, 0x0101000001010101ULL,
    0x0101000100000000ULL, 0x0101000100000001ULL, 0x0101000100000100ULL, 0x0101000100000101ULL, 0x0101000100010000ULL, 0x0101000100010001ULL, 0x0101000100010100ULL, 0x0101000100010101ULL,
    0x0101000101000000ULL, 0x0101000101000001ULL, 0x0101000101000100ULL, 0x0101000101000101ULL, 0x0101000101010000ULL, 0x0101000101010001ULL, 0x0101000101010100ULL, 0x0101000101010101ULL,
    0x0101010000000000ULL, 0x0101010000000001ULL, 0x0101010000000100ULL, 0x0101010000000101ULL, 0x0101010000010000ULL, 0x0101010000010001ULL, 0x0101010000010100ULL, 0x0101010000010101ULL,
    0x0101010001000000ULL, 0x0101010001000001ULL, 0x0101010001000100ULL, 0x0101010001000101ULL, 0x0101010001010000ULL, 0x0101010001010001ULL, 0x0101010001010100ULL, 0x0101010001010101ULL,
    0x0101010100000000ULL, 0x0101010100000001ULL, 0x0101010100000100ULL, 0x0101010100000101ULL, 0x0101010100010000ULL, 0x0101010100010001ULL, 0x0101010100010100ULL, 0x0101010100010101ULL,
    0x0101010101000000ULL, 0x0101010101000001ULL, 0x0101010101000100ULL, 0x0101010101000101ULL, 0x0101010101010000ULL, 0x0101010101010001ULL, 0x0101010101010100ULL, 0x0101010101010101ULL,
};

static inline void build_q5_vals(uint32_t qh, const uint8_t *qs16, uint8_t *v) {
    const uint64_t e[4] = { q5_bit_spread[qh & 0xff],        q5_bit_spread[(qh >> 8) & 0xff],
                            q5_bit_spread[(qh >> 16) & 0xff], q5_bit_spread[(qh >> 24) & 0xff] };
    uint8_t bits[32];
    memcpy(bits, e, 32); /* bits[i] = (qh >> i) & 1 */
#if defined(__AVX2__)
    __m128i q = _mm_loadu_si128((const __m128i *)qs16);
    __m128i m0f = _mm_set1_epi8(0x0f), m10 = _mm_set1_epi8(0x10);
    __m128i lo = _mm_or_si128(_mm_and_si128(q, m0f),
        _mm_and_si128(_mm_slli_epi16(_mm_loadu_si128((const __m128i *)bits), 4), m10));
    __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q, 4), m0f),
        _mm_and_si128(_mm_slli_epi16(_mm_loadu_si128((const __m128i *)(bits + 16)), 4), m10));
    _mm_storeu_si128((__m128i *)v, lo);
    _mm_storeu_si128((__m128i *)(v + 16), hi);
#else
    for (int i = 0; i < 16; i++) {
        v[i]      = (uint8_t)((qs16[i] & 0x0f) | (bits[i] << 4));
        v[i + 16] = (uint8_t)((qs16[i] >> 4)   | (bits[i + 16] << 4));
    }
#endif
}

static void matvec_q8_0(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 34;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        /* Correction in 8-block groups: vector fmadd over sc[8] x
           qsum[8] instead of scalar ops per block (harness: +12%
           streaming). Tail blocks (<8) use the scalar corr below. */
        __m256 corrv = _mm256_setzero_ps();
        float corr = 0.0f; /* -128 * sum_qx tail corrections */
#endif
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            float scs[8];
#endif
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                const uint8_t *pfp = wr + (bb + 8) * 34; /* ~272B ahead */
                if (bb + 8 < nb) {
                    _mm_prefetch((const char *)pfp, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 128), _MM_HINT_T0);
                }
                const int8_t *qw = (const int8_t *)(wr + bb * 34 + 2);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(prep_q8_vnni256(qw), qx + bb * 32);
#else
                __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qw));
                __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qw + 16)));
                __m256i dv = dotvec_epi16_avx2(w0, w1, qx + bb * 32);
#endif
                float sc = rd_f16(wr + bb * 34) * qs[bb];
                acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                scs[i] = sc;
#endif
            }
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            corrv = fmadd256_ps(_mm256_loadu_ps(scs),
                                _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))),
                                corrv);
#endif
        }
        for (; b < nb; b++) {
            const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i dv = dotvec_vnni256(prep_q8_vnni256(qw), qx + b * 32);
#else
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qw));
            __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qw + 16)));
            __m256i dv = dotvec_epi16_avx2(w0, w1, qx + b * 32);
#endif
            float sc = rd_f16(wr + b * 34) * qs[b];
            acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            corr -= sc * 128.0f * (float)qsum[b];
#endif
        }
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        y[r] = hsum256(acc) - 128.0f * hsum256(corrv) + corr;
#else
        y[r] = hsum256(acc);
#endif
#else
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 34);
            const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
            int32_t d = 0;
            for (int i = 0; i < 32; i++) d += (int32_t)qw[i] * (int32_t)(qx + b * 32)[i];
            s += dw * qs[b] * (float)d;
        }
        y[r] = s;
#endif
    }
}

static void matvec_q4_0(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 18;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        /* Correction in 8-block groups (see matvec_q8_0). */
        __m256 corrv = _mm256_setzero_ps();
        float corr = 0.0f; /* -8 * sum_qx tail corrections */
#endif
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            float scs[8];
#endif
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                const uint8_t *pfp = wr + (bb + 16) * 18; /* ~288B ahead */
                if (bb + 16 < nb) {
                    _mm_prefetch((const char *)pfp, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 128), _MM_HINT_T0);
                }
                const uint8_t *qw = wr + bb * 18 + 2;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(prep_q4_0_vnni(qw), qx + bb * 32);
#else
                __m256i wp0, wp1;
                prep_q4_0_avx2(qw, &wp0, &wp1);
                __m256i dv = dotvec_epi16_avx2(wp0, wp1, qx + bb * 32);
#endif
                float sc = rd_f16(wr + bb * 18) * qs[bb];
                acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                scs[i] = sc;
#endif
            }
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            corrv = fmadd256_ps(_mm256_loadu_ps(scs),
                                _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))),
                                corrv);
#endif
        }
        for (; b < nb; b++) {
            const uint8_t *qw = wr + b * 18 + 2;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i dv = dotvec_vnni256(prep_q4_0_vnni(qw), qx + b * 32);
#else
            __m256i wp0, wp1;
            prep_q4_0_avx2(qw, &wp0, &wp1);
            __m256i dv = dotvec_epi16_avx2(wp0, wp1, qx + b * 32);
#endif
            float sc = rd_f16(wr + b * 18) * qs[b];
            acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            corr -= sc * 8.0f * (float)qsum[b];
#endif
        }
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        y[r] = hsum256(acc) - 8.0f * hsum256(corrv) + corr;
#else
        y[r] = hsum256(acc);
#endif
#else
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 18);
            const uint8_t *qw = wr + b * 18 + 2;
            const int8_t *qb = qx + b * 32;
            int32_t d = 0;
            for (int i = 0; i < 16; i++) {
                d += ((int32_t)(qw[i] & 0x0f) - 8) * (int32_t)qb[i];
                d += ((int32_t)(qw[i] >> 4) - 8) * (int32_t)qb[i + 16];
            }
            s += dw * qs[b] * (float)d;
        }
        y[r] = s;
#endif
    }
}

/* Q4_1 (20B/block): fp16 d, fp16 m, qs[16] nibbles; value = d*q + m.
   Block contribution: qs_a * (d*dot_u + m*sum_qx). */
static void matvec_q4_1(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 20;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        /* qs*mw*sum_qx terms (value = d*q + m), accumulated in
           8-block groups (see matvec_q8_0). */
        __m256 corrv = _mm256_setzero_ps();
        float corr = 0.0f; /* tail blocks (<8) */
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            float cs[8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                const uint8_t *pfp = wr + (bb + 14) * 20; /* ~280B ahead */
                if (bb + 14 < nb) {
                    _mm_prefetch((const char *)pfp, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 128), _MM_HINT_T0);
                }
                float dw = rd_f16(wr + bb * 20), mw = rd_f16(wr + bb * 20 + 2);
                const uint8_t *qw = wr + bb * 20 + 4;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(prep_q4_1_vnni256(qw), qx + bb * 32);
#else
                __m256i wp0, wp1;
                prep_q4_1_avx2(qw, &wp0, &wp1);
                __m256i dv = dotvec_epi16_avx2(wp0, wp1, qx + bb * 32);
#endif
                acc = fmadd256_ps(_mm256_set1_ps(qs[bb] * dw), _mm256_cvtepi32_ps(dv), acc);
                cs[i] = qs[bb] * mw;
            }
            corrv = fmadd256_ps(_mm256_loadu_ps(cs),
                                _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))),
                                corrv);
        }
        for (; b < nb; b++) {
            float dw = rd_f16(wr + b * 20), mw = rd_f16(wr + b * 20 + 2);
            const uint8_t *qw = wr + b * 20 + 4;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i dv = dotvec_vnni256(prep_q4_1_vnni256(qw), qx + b * 32);
#else
            __m256i wp0, wp1;
            prep_q4_1_avx2(qw, &wp0, &wp1);
            __m256i dv = dotvec_epi16_avx2(wp0, wp1, qx + b * 32);
#endif
            acc = fmadd256_ps(_mm256_set1_ps(qs[b] * dw), _mm256_cvtepi32_ps(dv), acc);
            corr += qs[b] * mw * (float)qsum[b];
        }
        y[r] = hsum256(acc) + hsum256(corrv) + corr;
#else
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 20), mw = rd_f16(wr + b * 20 + 2);
            const uint8_t *qw = wr + b * 20 + 4;
            const int8_t *qb = qx + b * 32;
            int32_t dot = 0;
            for (int i = 0; i < 16; i++) {
                dot += (int32_t)(qw[i] & 0x0f) * (int32_t)qb[i];
                dot += (int32_t)(qw[i] >> 4) * (int32_t)qb[i + 16];
            }
            s += qs[b] * (dw * (float)dot + mw * (float)qsum[b]);
        }
        y[r] = s;
#endif
    }
}

/* Q5_0 (22B/block): fp16 d, uint32 qh, qs[16]; value = d*(q-16).
   Block contribution: qs_a * d * (dot_u - 16*sum_qx). */
static void matvec_q5_0(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 22;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        /* -16 * sum_qx corrections (value = d*(q-16)), in 8-block
           groups (see matvec_q8_0). */
        __m256 corrv = _mm256_setzero_ps();
        float corr = 0.0f; /* tail blocks (<8) */
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            float scs[8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                const uint8_t *pfp = wr + (bb + 13) * 22; /* ~286B ahead */
                if (bb + 13 < nb) {
                    _mm_prefetch((const char *)pfp, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 128), _MM_HINT_T0);
                }
                float dw = rd_f16(wr + bb * 22);
                uint32_t qh; memcpy(&qh, wr + bb * 22 + 2, 4);
                uint8_t vals[32];
                build_q5_vals(qh, wr + bb * 22 + 6, vals);
                const int8_t *qb = qx + bb * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(prep_u8x32_vnni256(vals), qb);
#else
                __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
                __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
                __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
                float sc = qs[bb] * dw;
                acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
                scs[i] = sc;
            }
            corrv = fmadd256_ps(_mm256_loadu_ps(scs),
                                _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))),
                                corrv);
        }
        for (; b < nb; b++) {
            float dw = rd_f16(wr + b * 22);
            uint32_t qh; memcpy(&qh, wr + b * 22 + 2, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 22 + 6, vals);
            const int8_t *qb = qx + b * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i dv = dotvec_vnni256(prep_u8x32_vnni256(vals), qb);
#else
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
            __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
            float sc = qs[b] * dw;
            acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
            corr -= sc * 16.0f * (float)qsum[b];
        }
        y[r] = hsum256(acc) - 16.0f * hsum256(corrv) + corr;
#else
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 22);
            uint32_t qh; memcpy(&qh, wr + b * 22 + 2, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 22 + 6, vals);
            const int8_t *qb = qx + b * 32;
            int32_t dot = 0;
            for (int i = 0; i < 32; i++) dot += (int32_t)vals[i] * (int32_t)qb[i];
            s += qs[b] * dw * ((float)dot - 16.0f * (float)qsum[b]);
        }
        y[r] = s;
#endif
    }
}

/* Q5_1 (24B/block): fp16 d, fp16 m, uint32 qh, qs[16]; value = d*q + m.
   Block contribution: qs_a * (d*dot_u + m*sum_qx). */
static void matvec_q5_1(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 24;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        /* qs*mw*sum_qx terms (value = d*q + m), in 8-block groups
           (see matvec_q8_0). */
        __m256 corrv = _mm256_setzero_ps();
        float corr = 0.0f; /* tail blocks (<8) */
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            float cs[8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                const uint8_t *pfp = wr + (bb + 12) * 24; /* ~288B ahead */
                if (bb + 12 < nb) {
                    _mm_prefetch((const char *)pfp, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 128), _MM_HINT_T0);
                }
                float dw = rd_f16(wr + bb * 24), mw = rd_f16(wr + bb * 24 + 2);
                uint32_t qh; memcpy(&qh, wr + bb * 24 + 4, 4);
                uint8_t vals[32];
                build_q5_vals(qh, wr + bb * 24 + 8, vals);
                const int8_t *qb = qx + bb * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(prep_u8x32_vnni256(vals), qb);
#else
                __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
                __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
                __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
                acc = fmadd256_ps(_mm256_set1_ps(qs[bb] * dw), _mm256_cvtepi32_ps(dv), acc);
                cs[i] = qs[bb] * mw;
            }
            corrv = fmadd256_ps(_mm256_loadu_ps(cs),
                                _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))),
                                corrv);
        }
        for (; b < nb; b++) {
            float dw = rd_f16(wr + b * 24), mw = rd_f16(wr + b * 24 + 2);
            uint32_t qh; memcpy(&qh, wr + b * 24 + 4, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 24 + 8, vals);
            const int8_t *qb = qx + b * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i dv = dotvec_vnni256(prep_u8x32_vnni256(vals), qb);
#else
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
            __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
            acc = fmadd256_ps(_mm256_set1_ps(qs[b] * dw), _mm256_cvtepi32_ps(dv), acc);
            corr += qs[b] * mw * (float)qsum[b];
        }
        y[r] = hsum256(acc) + hsum256(corrv) + corr;
#else
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 24), mw = rd_f16(wr + b * 24 + 2);
            uint32_t qh; memcpy(&qh, wr + b * 24 + 4, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 24 + 8, vals);
            const int8_t *qb = qx + b * 32;
            int32_t dot = 0;
            for (int i = 0; i < 32; i++) dot += (int32_t)vals[i] * (int32_t)qb[i];
            s += qs[b] * (dw * (float)dot + mw * (float)qsum[b]);
        }
        y[r] = s;
#endif
    }
}

/* ---- K-quant matvecs -------------------------------------------------- */
/* Q4_K: integer dot per 32-element sub-block against the quantized
   activation block (sub-blocks align with activation blocks), combined
   as qs * (A*dot_unsigned - B*sum_qx). */
static void matvec_q4_k(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nsb = ncol / 256;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nsb * 144;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        float corr = 0.0f; /* -B*sum_qx terms (value = A*q - B) */
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 144;
            if (sb + 2 < nsb) { /* prefetch ~288B ahead */
                _mm_prefetch((const char *)(blk + 288), _MM_HINT_T0);
                _mm_prefetch((const char *)(blk + 352), _MM_HINT_T0);
            }
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qsptr = blk + 16;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    const int8_t *qxb = qx + actblk * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                    __m256i dv = dotvec_vnni256(prep_q4k_vnni256(qb, sub), qxb);
#else
                    __m256i wp0, wp1;
                    prep_q4k_avx2(qb, sub, &wp0, &wp1);
                    __m256i dv = dotvec_epi16_avx2(wp0, wp1, qxb);
#endif
                    acc = fmadd256_ps(_mm256_set1_ps(qs[actblk] * A),
                                      _mm256_cvtepi32_ps(dv), acc);
                    corr -= qs[actblk] * B * (float)qsum[actblk];
                }
            }
        }
        y[r] = hsum256(acc) + corr;
#else
        float s = 0.0f;
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 144;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qsptr = blk + 16;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    const int8_t *qxb = qx + actblk * 32;
                    int32_t dot = 0;
                    for (int l = 0; l < 32; l++)
                        dot += (int32_t)(sub ? (qb[l] >> 4) : (qb[l] & 0x0f)) * (int32_t)qxb[l];
                    s += qs[actblk] * (A * (float)dot - B * (float)qsum[actblk]);
                }
            }
        }
        y[r] = s;
#endif
    }
}

/* Q5_K: like Q4_K with values 0..31 (low nibble plus a high bit from
   qh). Scalar integer dot (the high-bit plane makes the AVX2/VNNI
   nibble tricks inapplicable without a second dot pass). */
static void matvec_q5_k(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nsb = ncol / 256;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nsb * 176;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        float corr = 0.0f; /* -B*sum_qx terms (value = A*q - B) */
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 176;
            if (sb + 2 < nsb) { /* prefetch ~352B ahead */
                _mm_prefetch((const char *)(blk + 352), _MM_HINT_T0);
                _mm_prefetch((const char *)(blk + 416), _MM_HINT_T0);
            }
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qh = blk + 16, *qsptr = blk + 48;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    const int8_t *qxb = qx + actblk * 32;
                    uint8_t bit = (uint8_t)((sub ? 2u : 1u) << (2 * g));
                    uint8_t vals[32];
                    for (int l = 0; l < 32; l++)
                        vals[l] = (uint8_t)((sub ? (qb[l] >> 4) : (qb[l] & 0x0f)) +
                                            ((qh[l] & bit) ? 16 : 0));
                    __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
                    __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
                    __m256i dv = dotvec_epi16_avx2(w0, w1, qxb);
                    acc = fmadd256_ps(_mm256_set1_ps(qs[actblk] * A),
                                      _mm256_cvtepi32_ps(dv), acc);
                    corr -= qs[actblk] * B * (float)qsum[actblk];
                }
            }
        }
        y[r] = hsum256(acc) + corr;
#else
        float s = 0.0f;
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 176;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qh = blk + 16, *qsptr = blk + 48;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    const int8_t *qxb = qx + actblk * 32;
                    uint8_t bit = (uint8_t)((sub ? 2u : 1u) << (2 * g));
                    uint8_t vals[32];
                    for (int l = 0; l < 32; l++)
                        vals[l] = (uint8_t)((sub ? (qb[l] >> 4) : (qb[l] & 0x0f)) +
                                            ((qh[l] & bit) ? 16 : 0));
                    int32_t dot = 0;
                    for (int l = 0; l < 32; l++) dot += (int32_t)vals[l] * (int32_t)qxb[l];
                    s += qs[actblk] * (A * (float)dot - B * (float)qsum[actblk]);
                }
            }
        }
        y[r] = s;
#endif
    }
}

/* Q6_K: 16-element segments with signed int8 scales; scalar integer
   dot per segment of (packed6 - 32) against quantized activations. */
/* Q6_K: build one 32-element segment's signed values (packed-32)
   from the ql nibbles and qh 2-bit fields. SIMD where available:
   extraction via epi16 shifts + epi8 masks (the shift leaks the
   neighbouring byte's bits into high positions, which the per-byte
   mask then clears). Scalar extraction dominated Q6_K decode. */
static inline void build_q6_seg(const uint8_t *qsrc, const uint8_t *qhh,
                                int lowshift, int highshift, int8_t *vals) {
#if defined(__AVX2__)
    __m256i q = _mm256_loadu_si256((const __m256i *)qsrc);
    __m256i nib = lowshift ? _mm256_srli_epi16(q, 4) : q;
    nib = _mm256_and_si256(nib, _mm256_set1_epi8(0x0f));
    __m256i h = _mm256_loadu_si256((const __m256i *)qhh);
    __m256i f;
    switch (highshift) {
    case 0:  f = h; break;
    case 2:  f = _mm256_srli_epi16(h, 2); break;
    case 4:  f = _mm256_srli_epi16(h, 4); break;
    default: f = _mm256_srli_epi16(h, 6); break; /* highshift == 6 */
    }
    f = _mm256_and_si256(f, _mm256_set1_epi8(0x03));
    __m256i v = _mm256_sub_epi8(_mm256_or_si256(nib, _mm256_slli_epi16(f, 4)),
                                _mm256_set1_epi8(32));
    _mm256_storeu_si256((__m256i *)vals, v);
#else
    for (int l = 0; l < 32; l++) {
        int packed = (int)((qsrc[l] >> lowshift) & 0x0f) |
                     (((qhh[l] >> highshift) & 3) << 4);
        vals[l] = (int8_t)(packed - 32);
    }
#endif
}

static void matvec_q6_k(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    (void)qsum;
    int64_t nsb = ncol / 256;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nsb * 210;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 210;
            if (sb + 2 < nsb) { /* prefetch ~420B ahead */
                _mm_prefetch((const char *)(blk + 420), _MM_HINT_T0);
                _mm_prefetch((const char *)(blk + 484), _MM_HINT_T0);
            }
            float d = rd_f16(blk + 208);
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            for (int half = 0; half < 2; half++) {
                const uint8_t *qlh = ql + half * 64, *qhh = qh + half * 32;
                const int8_t *sch = sc + half * 8;
                for (int gg = 0; gg < 4; gg++) {
                    const uint8_t *qsrc = qlh + (gg % 2) * 32;
                    int lowshift = (gg / 2) * 4, highshift = gg * 2;
                    int64_t actblk = sb * 8 + half * 4 + gg;
                    const int8_t *qxb = qx + actblk * 32;
                    int8_t vals[32];
                    build_q6_seg(qsrc, qhh, lowshift, highshift, vals);
                    __m256i dv0 = dotvec_8x16_avx2(vals, qxb);
                    __m256i dv1 = dotvec_8x16_avx2(vals + 16, qxb + 16);
                    float base = qs[actblk] * d;
                    acc = fmadd256_ps(_mm256_set1_ps(base * (float)sch[gg * 2]),
                                      _mm256_cvtepi32_ps(dv0), acc);
                    acc = fmadd256_ps(_mm256_set1_ps(base * (float)sch[gg * 2 + 1]),
                                      _mm256_cvtepi32_ps(dv1), acc);
                }
            }
        }
        y[r] = hsum256(acc);
#else
        float s = 0.0f;
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 210;
            float d = rd_f16(blk + 208);
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            for (int half = 0; half < 2; half++) {
                const uint8_t *qlh = ql + half * 64, *qhh = qh + half * 32;
                const int8_t *sch = sc + half * 8;
                for (int gg = 0; gg < 4; gg++) {
                    const uint8_t *qsrc = qlh + (gg % 2) * 32;
                    int lowshift = (gg / 2) * 4, highshift = gg * 2;
                    int64_t actblk = sb * 8 + half * 4 + gg;
                    const int8_t *qxb = qx + actblk * 32;
                    int8_t vals[32];
                    build_q6_seg(qsrc, qhh, lowshift, highshift, vals);
                    int32_t dot0 = 0, dot1 = 0;
                    for (int l = 0; l < 32; l++) {
                        int32_t term = (int32_t)vals[l] * (int32_t)qxb[l];
                        if (l < 16) dot0 += term; else dot1 += term;
                    }
                    s += qs[actblk] * (d * (float)sch[gg * 2] * (float)dot0 +
                                       d * (float)sch[gg * 2 + 1] * (float)dot1);
                }
            }
        }
        y[r] = s;
#endif
    }
}

#if defined(__AVX2__)
/* Q8_K-style activation blocks shared by the VNNI, AVX-512BW and
   AVX2-tiled Q2_K/Q3_K kernels (all use the same quantization and
   scale/correction structure; only the integer dot differs). */
typedef struct {
    float    d[16];     /* per-16 activation scale */
    int32_t  bsums[16]; /* per-16 sum of qs */
    int8_t   qs[256];
} bood_q8k_blk;

static __thread bood_q8k_blk *tls_q8k = NULL;
static __thread size_t tls_q8k_cap = 0; /* in blocks */
static bood_q8k_blk *q8k_scratch(size_t nblocks) {
    if (nblocks > tls_q8k_cap) {
        free(tls_q8k);
        tls_q8k = (bood_q8k_blk *)malloc(nblocks * sizeof(bood_q8k_blk));
        tls_q8k_cap = tls_q8k ? nblocks : 0;
    }
    return tls_q8k;
}

static void quantize_q8k(const float *x, int64_t ncol, bood_q8k_blk *out) {
    int64_t nb = ncol / 256;
    for (int64_t b = 0; b < nb; b++) {
        bood_q8k_blk *blk = &out[b];
        const float *xb = x + b * 256;
        for (int g = 0; g < 16; g++) {
            const float *xg = xb + g * 16;
            float amax = 0.0f;
            for (int i = 0; i < 16; i++) {
                float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }
            blk->d[g] = (amax > 0.0f) ? amax / 127.0f : 0.0f;
            float inv = (amax > 0.0f) ? 127.0f / amax : 0.0f;
            int32_t s = 0;
            for (int i = 0; i < 16; i++) {
                int q = (int)lrintf(xg[i] * inv);
                q = q > 127 ? 127 : q < -127 ? -127 : q;
                blk->qs[g * 16 + i] = (int8_t)q;
                s += q;
            }
            blk->bsums[g] = s;
        }
    }
}

/* Q3_K 12 scale bytes -> 16 subblock scales (6 bits each), packed
   four per u32 with lane-wise ops (was a 16-iteration scalar loop —
   the dominant cost of the Q3_K dot). */
static inline void q3k_sb16(const uint8_t *scales, uint8_t sb16[16]) {
    uint32_t s0, s1, s2;
    memcpy(&s0, scales, 4);
    memcpy(&s1, scales + 4, 4);
    memcpy(&s2, scales + 8, 4);
    uint32_t o0 = (s0 & 0x0f0f0f0fu) | ((s2 & 0x03030303u) << 4);
    uint32_t o1 = (s1 & 0x0f0f0f0fu) | (((s2 >> 2) & 0x03030303u) << 4);
    uint32_t o2 = ((s0 >> 4) & 0x0f0f0f0fu) | (((s2 >> 4) & 0x03030303u) << 4);
    uint32_t o3 = ((s1 >> 4) & 0x0f0f0f0fu) | (((s2 >> 6) & 0x03030303u) << 4);
    memcpy(sb16, &o0, 4);
    memcpy(sb16 + 4, &o1, 4);
    memcpy(sb16 + 8, &o2, 4);
    memcpy(sb16 + 12, &o3, 4);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
/* ---- VNNI K-quant kernels (AXM formulation, independent code): Q8_K-
   style internal activation blocks (per-256, per-16 scales + group sums),
   weights masked to unsigned bytes and dotted with dpbusd over seg
   pairs (lo/hi 128 lanes = subblocks is/is+1). Q3_K folds the hm flag
   into the operand: wu = q3 | (hm?4:0), correction -4*bsum per seg. ---- */
static float dot_q2_k_vnni(const uint8_t *wp, const bood_q8k_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    __m256 acc = _mm256_setzero_ps();
    __m256 corrv = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wp + b * 84;
        if (b + 2 < nb) _mm_prefetch((const char *)(blk + 168), _MM_HINT_T0);
        const uint8_t *scales = blk, *qs = blk + 16;
        float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
        __m256i sci = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)scales));
        __m256i sci1 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)(scales + 8)));
        __m256 dv = _mm256_set1_ps(d), dmv = _mm256_set1_ps(dm);
        __m256 A6[2], B6[2];
        A6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dv,
            _mm256_cvtepi32_ps(_mm256_and_si256(sci, m0f))));
        A6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dv,
            _mm256_cvtepi32_ps(_mm256_and_si256(sci1, m0f))));
        B6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dmv,
            _mm256_cvtepi32_ps(_mm256_srli_epi32(sci, 4))));
        B6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dmv,
            _mm256_cvtepi32_ps(_mm256_srli_epi32(sci1, 4))));
        const int8_t *xq = x[b].qs;
        int is = 0;
        for (int half = 0; half < 2; half++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int j = 0; j < 4; j++) {
                __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                                                _mm256_and_si256(q, m03),
                                                _mm256_loadu_si256((const __m256i *)xq));
                __m256 sv = _mm256_permutevar8x32_ps(A6[half],
                    _mm256_loadu_si256((const __m256i *)pidx[(is - half * 8) / 2]));
                acc = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc);
                q = _mm256_srli_epi16(q, 2);
                xq += 32;
                is += 2;
            }
            corrv = fmadd256_ps(B6[half],
                                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                    (const __m256i *)(x[b].bsums + half * 8))),
                                corrv);
        }
    }
    return hsum256(acc) - hsum256(corrv);
}

static float dot_q3_k_vnni(const uint8_t *wp, const bood_q8k_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    __m256 acc = _mm256_setzero_ps();
    __m256 corrv = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wp + b * 110;
        if (b + 2 < nb) _mm_prefetch((const char *)(blk + 220), _MM_HINT_T0);
        const uint8_t *hm = blk, *qsp = blk + 32, *scales = blk + 96;
        float d = rd_f16(blk + 108);
        uint8_t sb16[16];
        q3k_sb16(scales, sb16);
        __m256i sbi0 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)sb16));
        __m256i sbi1 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)(sb16 + 8)));
        __m256 dv = _mm256_set1_ps(d);
        __m256 A6[2], C6[2];
        A6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dv,
            _mm256_sub_ps(_mm256_cvtepi32_ps(sbi0), _mm256_set1_ps(32.0f))));
        A6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dv,
            _mm256_sub_ps(_mm256_cvtepi32_ps(sbi1), _mm256_set1_ps(32.0f))));
        __m256 neg4 = _mm256_set1_ps(-4.0f);
        C6[0] = _mm256_mul_ps(neg4, A6[0]);
        C6[1] = _mm256_mul_ps(neg4, A6[1]);
        const __m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
        const int8_t *xq = x[b].qs;
        int is = 0;
        uint8_t m = 1;
        for (int half = 0; half < 2; half++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qsp + half * 32));
            for (int j = 0; j < 4; j++) {
                __mmask32 km = _mm256_test_epi8_mask(hmv, _mm256_set1_epi8((char)m));
                __m256i wu = _mm256_or_si256(_mm256_and_si256(q, m03),
                                             _mm256_maskz_mov_epi8(km, four));
                __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu,
                                                _mm256_loadu_si256((const __m256i *)xq));
                __m256 sv = _mm256_permutevar8x32_ps(A6[half],
                    _mm256_loadu_si256((const __m256i *)pidx[(is - half * 8) / 2]));
                acc = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc);
                q = _mm256_srli_epi16(q, 2);
                xq += 32;
                is += 2;
                m = (uint8_t)(m << 1);
            }
            corrv = fmadd256_ps(C6[half],
                                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                    (const __m256i *)(x[b].bsums + half * 8))),
                                corrv);
        }
    }
    return hsum256(acc) + hsum256(corrv);
}

static void matvec_q2_k_vnni(const bood_tensor_t *w, const float *x, float *y,
                             int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)nb);
    if (!xb) { matvec_scalar(w, x, y, nrow, ncol); return; }
    quantize_q8k(x, ncol, xb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++)
        y[r] = dot_q2_k_vnni(W + r * nb * 84, xb, nb);
}

static void matvec_q3_k_vnni(const bood_tensor_t *w, const float *x, float *y,
                             int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)nb);
    if (!xb) { matvec_scalar(w, x, y, nrow, ncol); return; }
    quantize_q8k(x, ncol, xb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++)
        y[r] = dot_q3_k_vnni(W + r * nb * 110, xb, nb);
}

/* Batched Q2_K: tokens in register tiles of 4 — each weight operand
   is unpacked once and dotted against all 4 activation vectors, and
   the per-segment scales A = qa*d*sc (and the B correction weights)
   are built vectorized per (token, block), broadcast to segment
   pairs with one vpermps each. Tail tokens use the scalar-dot path. */
static void matmat_q2_k_vnni(const bood_tensor_t *w, const float *x, float *y,
                             uint32_t ntok, int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)ntok * (size_t)nb);
    if (!xb) {
        for (uint32_t t = 0; t < ntok; t++)
            matvec_scalar(w, x + (size_t)t * (size_t)ncol,
                          y + (size_t)t * (size_t)nrow, nrow, ncol);
        return;
    }
    for (uint32_t t = 0; t < ntok; t++)
        quantize_q8k(x + (size_t)t * (size_t)ncol, ncol, xb + (size_t)t * (size_t)nb);
    const uint8_t *W = (const uint8_t *)w->data;
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 84;
        uint32_t t0 = 0;
        for (; t0 + 4 <= ntok; t0 += 4) {
            __m256 acc[4], corrv[4];
            for (int t = 0; t < 4; t++) {
                acc[t] = _mm256_setzero_ps();
                corrv[t] = _mm256_setzero_ps();
            }
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + b * 84;
                const uint8_t *scales = blk, *qs = blk + 16;
                float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
                const bood_q8k_blk *xt[4];
                __m256 A6[4][2], B6[4][2];
                __m256i sci = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)scales));
                __m256i sci1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(scales + 8)));
                __m256 dv = _mm256_set1_ps(d), dmv = _mm256_set1_ps(dm);
                __m256 dsc0 = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_and_si256(sci, m0f)));
                __m256 dsc1 = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_and_si256(sci1, m0f)));
                __m256 dmc0 = _mm256_mul_ps(dmv, _mm256_cvtepi32_ps(
                    _mm256_srli_epi32(sci, 4)));
                __m256 dmc1 = _mm256_mul_ps(dmv, _mm256_cvtepi32_ps(
                    _mm256_srli_epi32(sci1, 4)));
                for (int t = 0; t < 4; t++) {
                    xt[t] = &xb[(size_t)(t0 + t) * (size_t)nb + b];
                    __m256 qa0 = _mm256_loadu_ps(xt[t]->d);
                    __m256 qa1 = _mm256_loadu_ps(xt[t]->d + 8);
                    A6[t][0] = _mm256_mul_ps(qa0, dsc0);
                    A6[t][1] = _mm256_mul_ps(qa1, dsc1);
                    B6[t][0] = _mm256_mul_ps(qa0, dmc0);
                    B6[t][1] = _mm256_mul_ps(qa1, dmc1);
                }
                int is = 0;
                for (int half = 0; half < 2; half++) {
                    __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qs + half * 32));
                    for (int j = 0; j < 4; j++) {
                        __m256i wu = _mm256_and_si256(q, m03);
                        __m256i pidxv = _mm256_loadu_si256(
                            (const __m256i *)pidx[(is - half * 8) / 2]);
                        for (int t = 0; t < 4; t++) {
                            const bood_q8k_blk *xb_t = xt[t];
                            __m256i p = _mm256_dpbusd_epi32(
                                _mm256_setzero_si256(), wu,
                                _mm256_loadu_si256((const __m256i *)
                                    (xb_t->qs + half * 128 + j * 32)));
                            __m256 A8 = (half == 0) ? A6[t][0] : A6[t][1];
                            __m256 sv = _mm256_permutevar8x32_ps(A8, pidxv);
                            acc[t] = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc[t]);
                        }
                        q = _mm256_srli_epi16(q, 2);
                        is += 2;
                    }
                    for (int t = 0; t < 4; t++)
                        corrv[t] = fmadd256_ps(B6[t][half],
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                (const __m256i *)(xt[t]->bsums + half * 8))),
                            corrv[t]);
                }
            }
            for (int t = 0; t < 4; t++)
                y[(size_t)(t0 + t) * (size_t)nrow + (size_t)r] =
                    hsum256(acc[t]) - hsum256(corrv[t]);
        }
        for (; t0 < ntok; t0++)
            y[(size_t)t0 * (size_t)nrow + (size_t)r] =
                dot_q2_k_vnni(wr, xb + (size_t)t0 * (size_t)nb, nb);
    }
}

/* Batched Q3_K: same register-tile-4 structure as the Q2_K kernel.
   The correction weights are -4*A (hm folded into the operand). */
static void matmat_q3_k_vnni(const bood_tensor_t *w, const float *x, float *y,
                             uint32_t ntok, int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)ntok * (size_t)nb);
    if (!xb) {
        for (uint32_t t = 0; t < ntok; t++)
            matvec_scalar(w, x + (size_t)t * (size_t)ncol,
                          y + (size_t)t * (size_t)nrow, nrow, ncol);
        return;
    }
    for (uint32_t t = 0; t < ntok; t++)
        quantize_q8k(x + (size_t)t * (size_t)ncol, ncol, xb + (size_t)t * (size_t)nb);
    const uint8_t *W = (const uint8_t *)w->data;
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 110;
        uint32_t t0 = 0;
        for (; t0 + 4 <= ntok; t0 += 4) {
            __m256 acc[4], corrv[4];
            for (int t = 0; t < 4; t++) {
                acc[t] = _mm256_setzero_ps();
                corrv[t] = _mm256_setzero_ps();
            }
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + b * 110;
                const uint8_t *hm = blk, *qsp = blk + 32, *scales = blk + 96;
                float d = rd_f16(blk + 108);
                uint8_t sb16[16];
                q3k_sb16(scales, sb16);
                const __m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
                const bood_q8k_blk *xt[4];
                __m256 A6[4][2], C6[4][2];
                __m256i sbi0 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)sb16));
                __m256i sbi1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(sb16 + 8)));
                __m256 dv = _mm256_set1_ps(d);
                __m256 dsb0 = _mm256_mul_ps(dv, _mm256_sub_ps(
                    _mm256_cvtepi32_ps(sbi0), _mm256_set1_ps(32.0f)));
                __m256 dsb1 = _mm256_mul_ps(dv, _mm256_sub_ps(
                    _mm256_cvtepi32_ps(sbi1), _mm256_set1_ps(32.0f)));
                __m256 neg4 = _mm256_set1_ps(-4.0f);
                for (int t = 0; t < 4; t++) {
                    xt[t] = &xb[(size_t)(t0 + t) * (size_t)nb + b];
                    __m256 qa0 = _mm256_loadu_ps(xt[t]->d);
                    __m256 qa1 = _mm256_loadu_ps(xt[t]->d + 8);
                    A6[t][0] = _mm256_mul_ps(qa0, dsb0);
                    A6[t][1] = _mm256_mul_ps(qa1, dsb1);
                    C6[t][0] = _mm256_mul_ps(neg4, A6[t][0]);
                    C6[t][1] = _mm256_mul_ps(neg4, A6[t][1]);
                }
                int is = 0;
                uint8_t m = 1;
                for (int half = 0; half < 2; half++) {
                    __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qsp + half * 32));
                    for (int j = 0; j < 4; j++) {
                        __mmask32 km = _mm256_test_epi8_mask(hmv,
                            _mm256_set1_epi8((char)m));
                        __m256i wu = _mm256_or_si256(
                            _mm256_and_si256(q, m03),
                            _mm256_maskz_mov_epi8(km, four));
                        __m256i pidxv = _mm256_loadu_si256(
                            (const __m256i *)pidx[(is - half * 8) / 2]);
                        for (int t = 0; t < 4; t++) {
                            const bood_q8k_blk *xb_t = xt[t];
                            __m256i p = _mm256_dpbusd_epi32(
                                _mm256_setzero_si256(), wu,
                                _mm256_loadu_si256((const __m256i *)
                                    (xb_t->qs + half * 128 + j * 32)));
                            __m256 A8 = (half == 0) ? A6[t][0] : A6[t][1];
                            __m256 sv = _mm256_permutevar8x32_ps(A8, pidxv);
                            acc[t] = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc[t]);
                        }
                        q = _mm256_srli_epi16(q, 2);
                        is += 2;
                        m = (uint8_t)(m << 1);
                    }
                    for (int t = 0; t < 4; t++)
                        corrv[t] = fmadd256_ps(C6[t][half],
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                (const __m256i *)(xt[t]->bsums + half * 8))),
                            corrv[t]);
                }
            }
            for (int t = 0; t < 4; t++)
                y[(size_t)(t0 + t) * (size_t)nrow + (size_t)r] =
                    hsum256(acc[t]) + hsum256(corrv[t]);
        }
        for (; t0 < ntok; t0++)
            y[(size_t)t0 * (size_t)nrow + (size_t)r] =
                dot_q3_k_vnni(wr, xb + (size_t)t0 * (size_t)nb, nb);
    }
}
#endif /* AVX512F+BW+VL+VNNI */

#if defined(__AVX512F__) && defined(__AVX512BW__)
/* ---- AVX-512BW K-quant kernels (the no-VNNI path, e.g. Skylake):
   same Q8_K activations and scale/correction structure as the VNNI
   kernels, but the dot is maddubs+madd on zmm (64 elems/step).
   Operand ranges make saturation impossible: unsigned weights are
   <=3 (Q2_K) or <=7 (Q3_K hm-folded) and activations are clamped to
   [-127,127] by quantize_q8k, so a maddubs pair sums to at most
   |7*127 + 7*127| = 1778 (i16 range is +-32767). ---- */
static inline __m512i madd512(__m512i wu, __m512i act, __m512i ones) {
    return _mm512_madd_epi16(_mm512_maddubs_epi16(wu, act), ones);
}
static inline __m512i pair256_zmm(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
static const int32_t bw_sidx[2][16] = {
    {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3},
    {4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7} };

static float dot_q2_k_bw(const uint8_t *wp, const bood_q8k_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m512i ones = _mm512_set1_epi16(1);
    __m512 acc = _mm512_setzero_ps();
    __m256 corrv = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wp + b * 84;
        if (b + 2 < nb) _mm_prefetch((const char *)(blk + 168), _MM_HINT_T0);
        const uint8_t *scales = blk, *qs = blk + 16;
        float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
        __m256i sci = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)scales));
        __m256i sci1 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)(scales + 8)));
        __m256 dv = _mm256_set1_ps(d), dmv = _mm256_set1_ps(dm);
        __m256 A6[2], B6[2];
        A6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dv,
            _mm256_cvtepi32_ps(_mm256_and_si256(sci, m0f))));
        A6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dv,
            _mm256_cvtepi32_ps(_mm256_and_si256(sci1, m0f))));
        B6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dmv,
            _mm256_cvtepi32_ps(_mm256_srli_epi32(sci, 4))));
        B6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dmv,
            _mm256_cvtepi32_ps(_mm256_srli_epi32(sci1, 4))));
        const int8_t *xq = x[b].qs;
        for (int half = 0; half < 2; half++) {
            __m512 A512 = _mm512_castps256_ps512(A6[half]);
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int s = 0; s < 2; s++) {
                __m512i wu = pair256_zmm(
                    _mm256_and_si256(q, m03),
                    _mm256_and_si256(_mm256_srli_epi16(q, 2), m03));
                __m512 sv = _mm512_permutexvar_ps(
                    _mm512_loadu_si512((const void *)bw_sidx[s]), A512);
                __m512i p = madd512(wu,
                    _mm512_loadu_si512((const void *)(xq + s * 64)), ones);
                acc = _mm512_fmadd_ps(sv, _mm512_cvtepi32_ps(p), acc);
                q = _mm256_srli_epi16(q, 4);
            }
            xq += 128;
            corrv = fmadd256_ps(B6[half],
                                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                    (const __m256i *)(x[b].bsums + half * 8))),
                                corrv);
        }
    }
    return _mm512_reduce_add_ps(acc) - hsum256(corrv);
}

static float dot_q3_k_bw(const uint8_t *wp, const bood_q8k_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);
    const __m512i ones = _mm512_set1_epi16(1);
    __m512 acc = _mm512_setzero_ps();
    __m256 corrv = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wp + b * 110;
        if (b + 2 < nb) _mm_prefetch((const char *)(blk + 220), _MM_HINT_T0);
        const uint8_t *hm = blk, *qsp = blk + 32, *scales = blk + 96;
        float d = rd_f16(blk + 108);
        uint8_t sb16[16];
        q3k_sb16(scales, sb16);
        __m256i sbi0 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)sb16));
        __m256i sbi1 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)(sb16 + 8)));
        __m256 dv = _mm256_set1_ps(d);
        __m256 A6[2], C6[2];
        A6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dv,
            _mm256_sub_ps(_mm256_cvtepi32_ps(sbi0), _mm256_set1_ps(32.0f))));
        A6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dv,
            _mm256_sub_ps(_mm256_cvtepi32_ps(sbi1), _mm256_set1_ps(32.0f))));
        __m256 neg4 = _mm256_set1_ps(-4.0f);
        C6[0] = _mm256_mul_ps(neg4, A6[0]);
        C6[1] = _mm256_mul_ps(neg4, A6[1]);
        const __m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
        const int8_t *xq = x[b].qs;
        for (int half = 0; half < 2; half++) {
            __m512 A512 = _mm512_castps256_ps512(A6[half]);
            __m256i q = _mm256_loadu_si256((const __m256i *)(qsp + half * 32));
            for (int s = 0; s < 2; s++) {
                /* hm flag bits run continuously across halves:
                   bit (half*4 + j) belongs to step j of this half. */
                __mmask32 km0 = _mm256_test_epi8_mask(hmv,
                    _mm256_set1_epi8((char)(1 << (half * 4 + 2 * s))));
                __m256i qn = _mm256_srli_epi16(q, 2);
                __mmask32 km1 = _mm256_test_epi8_mask(hmv,
                    _mm256_set1_epi8((char)(1 << (half * 4 + 2 * s + 1))));
                __m512i wu = pair256_zmm(
                    _mm256_or_si256(_mm256_and_si256(q, m03),
                                    _mm256_maskz_mov_epi8(km0, four)),
                    _mm256_or_si256(_mm256_and_si256(qn, m03),
                                    _mm256_maskz_mov_epi8(km1, four)));
                __m512 sv = _mm512_permutexvar_ps(
                    _mm512_loadu_si512((const void *)bw_sidx[s]), A512);
                __m512i p = madd512(wu,
                    _mm512_loadu_si512((const void *)(xq + s * 64)), ones);
                acc = _mm512_fmadd_ps(sv, _mm512_cvtepi32_ps(p), acc);
                q = _mm256_srli_epi16(qn, 2);
            }
            xq += 128;
            corrv = fmadd256_ps(C6[half],
                                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                    (const __m256i *)(x[b].bsums + half * 8))),
                                corrv);
        }
    }
    return _mm512_reduce_add_ps(acc) + hsum256(corrv);
}

static void matvec_q2_k_bw(const bood_tensor_t *w, const float *x, float *y,
                           int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)nb);
    if (!xb) { matvec_scalar(w, x, y, nrow, ncol); return; }
    quantize_q8k(x, ncol, xb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++)
        y[r] = dot_q2_k_bw(W + r * nb * 84, xb, nb);
}

static void matvec_q3_k_bw(const bood_tensor_t *w, const float *x, float *y,
                           int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)nb);
    if (!xb) { matvec_scalar(w, x, y, nrow, ncol); return; }
    quantize_q8k(x, ncol, xb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++)
        y[r] = dot_q3_k_bw(W + r * nb * 110, xb, nb);
}

static void matmat_q2_k_bw(const bood_tensor_t *w, const float *x, float *y,
                           uint32_t ntok, int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)ntok * (size_t)nb);
    if (!xb) {
        for (uint32_t t = 0; t < ntok; t++)
            matvec_scalar(w, x + (size_t)t * (size_t)ncol,
                          y + (size_t)t * (size_t)nrow, nrow, ncol);
        return;
    }
    for (uint32_t t = 0; t < ntok; t++)
        quantize_q8k(x + (size_t)t * (size_t)ncol, ncol, xb + (size_t)t * (size_t)nb);
    const uint8_t *W = (const uint8_t *)w->data;
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m512i ones = _mm512_set1_epi16(1);
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 84;
        uint32_t t0 = 0;
        for (; t0 + 4 <= ntok; t0 += 4) {
            __m512 acc[4];
            __m256 corrv[4];
            for (int t = 0; t < 4; t++) {
                acc[t] = _mm512_setzero_ps();
                corrv[t] = _mm256_setzero_ps();
            }
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + b * 84;
                const uint8_t *scales = blk, *qs = blk + 16;
                float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
                const bood_q8k_blk *xt[4];
                __m256 A6[4][2], B6[4][2];
                __m256i sci = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)scales));
                __m256i sci1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(scales + 8)));
                __m256 dv = _mm256_set1_ps(d), dmv = _mm256_set1_ps(dm);
                __m256 dsc0 = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_and_si256(sci, m0f)));
                __m256 dsc1 = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_and_si256(sci1, m0f)));
                __m256 dmc0 = _mm256_mul_ps(dmv, _mm256_cvtepi32_ps(
                    _mm256_srli_epi32(sci, 4)));
                __m256 dmc1 = _mm256_mul_ps(dmv, _mm256_cvtepi32_ps(
                    _mm256_srli_epi32(sci1, 4)));
                for (int t = 0; t < 4; t++) {
                    xt[t] = &xb[(size_t)(t0 + t) * (size_t)nb + b];
                    __m256 qa0 = _mm256_loadu_ps(xt[t]->d);
                    __m256 qa1 = _mm256_loadu_ps(xt[t]->d + 8);
                    A6[t][0] = _mm256_mul_ps(qa0, dsc0);
                    A6[t][1] = _mm256_mul_ps(qa1, dsc1);
                    B6[t][0] = _mm256_mul_ps(qa0, dmc0);
                    B6[t][1] = _mm256_mul_ps(qa1, dmc1);
                }
                for (int half = 0; half < 2; half++) {
                    __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qs + half * 32));
                    for (int s = 0; s < 2; s++) {
                        __m512i wu = pair256_zmm(
                            _mm256_and_si256(q, m03),
                            _mm256_and_si256(_mm256_srli_epi16(q, 2), m03));
                        __m512i sidx = _mm512_loadu_si512(
                            (const void *)bw_sidx[s]);
                        for (int t = 0; t < 4; t++) {
                            __m512 A512 = _mm512_castps256_ps512(A6[t][half]);
                            __m512 sv = _mm512_permutexvar_ps(sidx, A512);
                            __m512i p = madd512(wu, _mm512_loadu_si512(
                                (const void *)(xt[t]->qs + half * 128 + s * 64)),
                                ones);
                            acc[t] = _mm512_fmadd_ps(sv,
                                _mm512_cvtepi32_ps(p), acc[t]);
                        }
                        q = _mm256_srli_epi16(q, 4);
                    }
                    for (int t = 0; t < 4; t++)
                        corrv[t] = fmadd256_ps(B6[t][half],
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                (const __m256i *)(xt[t]->bsums + half * 8))),
                            corrv[t]);
                }
            }
            for (int t = 0; t < 4; t++)
                y[(size_t)(t0 + t) * (size_t)nrow + (size_t)r] =
                    _mm512_reduce_add_ps(acc[t]) - hsum256(corrv[t]);
        }
        for (; t0 < ntok; t0++)
            y[(size_t)t0 * (size_t)nrow + (size_t)r] =
                dot_q2_k_bw(wr, xb + (size_t)t0 * (size_t)nb, nb);
    }
}

static void matmat_q3_k_bw(const bood_tensor_t *w, const float *x, float *y,
                           uint32_t ntok, int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)ntok * (size_t)nb);
    if (!xb) {
        for (uint32_t t = 0; t < ntok; t++)
            matvec_scalar(w, x + (size_t)t * (size_t)ncol,
                          y + (size_t)t * (size_t)nrow, nrow, ncol);
        return;
    }
    for (uint32_t t = 0; t < ntok; t++)
        quantize_q8k(x + (size_t)t * (size_t)ncol, ncol, xb + (size_t)t * (size_t)nb);
    const uint8_t *W = (const uint8_t *)w->data;
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);
    const __m512i ones = _mm512_set1_epi16(1);
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 110;
        uint32_t t0 = 0;
        for (; t0 + 4 <= ntok; t0 += 4) {
            __m512 acc[4];
            __m256 corrv[4];
            for (int t = 0; t < 4; t++) {
                acc[t] = _mm512_setzero_ps();
                corrv[t] = _mm256_setzero_ps();
            }
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + b * 110;
                const uint8_t *hm = blk, *qsp = blk + 32, *scales = blk + 96;
                float d = rd_f16(blk + 108);
                uint8_t sb16[16];
                q3k_sb16(scales, sb16);
                const __m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
                const bood_q8k_blk *xt[4];
                __m256 A6[4][2], C6[4][2];
                __m256i sbi0 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)sb16));
                __m256i sbi1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(sb16 + 8)));
                __m256 dv = _mm256_set1_ps(d);
                __m256 dsb0 = _mm256_mul_ps(dv, _mm256_sub_ps(
                    _mm256_cvtepi32_ps(sbi0), _mm256_set1_ps(32.0f)));
                __m256 dsb1 = _mm256_mul_ps(dv, _mm256_sub_ps(
                    _mm256_cvtepi32_ps(sbi1), _mm256_set1_ps(32.0f)));
                __m256 neg4 = _mm256_set1_ps(-4.0f);
                for (int t = 0; t < 4; t++) {
                    xt[t] = &xb[(size_t)(t0 + t) * (size_t)nb + b];
                    __m256 qa0 = _mm256_loadu_ps(xt[t]->d);
                    __m256 qa1 = _mm256_loadu_ps(xt[t]->d + 8);
                    A6[t][0] = _mm256_mul_ps(qa0, dsb0);
                    A6[t][1] = _mm256_mul_ps(qa1, dsb1);
                    C6[t][0] = _mm256_mul_ps(neg4, A6[t][0]);
                    C6[t][1] = _mm256_mul_ps(neg4, A6[t][1]);
                }
                for (int half = 0; half < 2; half++) {
                    __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qsp + half * 32));
                    for (int s = 0; s < 2; s++) {
                        __mmask32 km0 = _mm256_test_epi8_mask(hmv,
                            _mm256_set1_epi8((char)(1 << (half * 4 + 2 * s))));
                        __m256i qn = _mm256_srli_epi16(q, 2);
                        __mmask32 km1 = _mm256_test_epi8_mask(hmv,
                            _mm256_set1_epi8((char)(1 << (half * 4 + 2 * s + 1))));
                        __m512i wu = pair256_zmm(
                            _mm256_or_si256(_mm256_and_si256(q, m03),
                                            _mm256_maskz_mov_epi8(km0, four)),
                            _mm256_or_si256(_mm256_and_si256(qn, m03),
                                            _mm256_maskz_mov_epi8(km1, four)));
                        __m512i sidx = _mm512_loadu_si512(
                            (const void *)bw_sidx[s]);
                        for (int t = 0; t < 4; t++) {
                            __m512 A512 = _mm512_castps256_ps512(A6[t][half]);
                            __m512 sv = _mm512_permutexvar_ps(sidx, A512);
                            __m512i p = madd512(wu, _mm512_loadu_si512(
                                (const void *)(xt[t]->qs + half * 128 + s * 64)),
                                ones);
                            acc[t] = _mm512_fmadd_ps(sv,
                                _mm512_cvtepi32_ps(p), acc[t]);
                        }
                        q = _mm256_srli_epi16(qn, 2);
                    }
                    for (int t = 0; t < 4; t++)
                        corrv[t] = fmadd256_ps(C6[t][half],
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                (const __m256i *)(xt[t]->bsums + half * 8))),
                            corrv[t]);
                }
            }
            for (int t = 0; t < 4; t++)
                y[(size_t)(t0 + t) * (size_t)nrow + (size_t)r] =
                    _mm512_reduce_add_ps(acc[t]) + hsum256(corrv[t]);
        }
        for (; t0 < ntok; t0++)
            y[(size_t)t0 * (size_t)nrow + (size_t)r] =
                dot_q3_k_bw(wr, xb + (size_t)t0 * (size_t)nb, nb);
    }
}
#endif /* AVX512F+BW */



/* ---- AVX2 tiled Q2_K/Q3_K matmat: same Q8_K activations and
  tile-4 register structure as the VNNI/BW paths, dot via
   maddubs+madd (ymm). Saturation bound as in the BW kernels. ---- */
static float dot_q2_k_avx2(const uint8_t *wp, const bood_q8k_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    __m256 acc = _mm256_setzero_ps();
    __m256 corrv = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wp + b * 84;
        if (b + 2 < nb) _mm_prefetch((const char *)(blk + 168), _MM_HINT_T0);
        const uint8_t *scales = blk, *qs = blk + 16;
        float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
        __m256i sci = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)scales));
        __m256i sci1 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)(scales + 8)));
        __m256 dv = _mm256_set1_ps(d), dmv = _mm256_set1_ps(dm);
        __m256 A6[2], B6[2];
        A6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dv,
            _mm256_cvtepi32_ps(_mm256_and_si256(sci, m0f))));
        A6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dv,
            _mm256_cvtepi32_ps(_mm256_and_si256(sci1, m0f))));
        B6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dmv,
            _mm256_cvtepi32_ps(_mm256_srli_epi32(sci, 4))));
        B6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dmv,
            _mm256_cvtepi32_ps(_mm256_srli_epi32(sci1, 4))));
        const int8_t *xq = x[b].qs;
        int is = 0;
        for (int half = 0; half < 2; half++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
            for (int j = 0; j < 4; j++) {
                __m256i p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(q, m03),
                                         _mm256_loadu_si256((const __m256i *)xq)),
                    ones16);
                __m256 sv = _mm256_permutevar8x32_ps(A6[half],
                    _mm256_loadu_si256((const __m256i *)pidx[(is - half * 8) / 2]));
                acc = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc);
                q = _mm256_srli_epi16(q, 2);
                xq += 32;
                is += 2;
            }
            corrv = fmadd256_ps(B6[half],
                                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                    (const __m256i *)(x[b].bsums + half * 8))),
                                corrv);
        }
    }
    return hsum256(acc) - hsum256(corrv);
}

static float dot_q3_k_avx2(const uint8_t *wp, const bood_q8k_blk *x, int64_t nb) {
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    __m256 acc = _mm256_setzero_ps();
    __m256 corrv = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = wp + b * 110;
        if (b + 2 < nb) _mm_prefetch((const char *)(blk + 220), _MM_HINT_T0);
        const uint8_t *hm = blk, *qsp = blk + 32, *scales = blk + 96;
        float d = rd_f16(blk + 108);
        uint8_t sb16[16];
        q3k_sb16(scales, sb16);
        __m256i sbi0 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)sb16));
        __m256i sbi1 = _mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i *)(sb16 + 8)));
        __m256 dv = _mm256_set1_ps(d);
        __m256 A6[2], C6[2];
        A6[0] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d), _mm256_mul_ps(dv,
            _mm256_sub_ps(_mm256_cvtepi32_ps(sbi0), _mm256_set1_ps(32.0f))));
        A6[1] = _mm256_mul_ps(_mm256_loadu_ps(x[b].d + 8), _mm256_mul_ps(dv,
            _mm256_sub_ps(_mm256_cvtepi32_ps(sbi1), _mm256_set1_ps(32.0f))));
        __m256 neg4 = _mm256_set1_ps(-4.0f);
        C6[0] = _mm256_mul_ps(neg4, A6[0]);
        C6[1] = _mm256_mul_ps(neg4, A6[1]);
        const int8_t *xq = x[b].qs;
        int is = 0;
        const __m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
        const __m256i one8 = _mm256_set1_epi8(1);
        const __m256i four8 = _mm256_set1_epi8(4);
        for (int half = 0; half < 2; half++) {
            __m256i q = _mm256_loadu_si256((const __m256i *)(qsp + half * 32));
            for (int j = 0; j < 4; j++) {
                /* hm flag bit (half*4+j), normalized to 0/1 then -> 0/4 */
                __m256i hem4 = _mm256_and_si256(_mm256_slli_epi16(
                    _mm256_and_si256(_mm256_srli_epi16(hmv, half * 4 + j),
                                     one8), 2), four8);
                __m256i wu = _mm256_or_si256(_mm256_and_si256(q, m03), hem4);
                __m256i p = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(wu,
                                         _mm256_loadu_si256((const __m256i *)xq)),
                    ones16);
                __m256 sv = _mm256_permutevar8x32_ps(A6[half],
                    _mm256_loadu_si256((const __m256i *)pidx[(is - half * 8) / 2]));
                acc = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc);
                q = _mm256_srli_epi16(q, 2);
                xq += 32;
                is += 2;
            }
            corrv = fmadd256_ps(C6[half],
                                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                    (const __m256i *)(x[b].bsums + half * 8))),
                                corrv);
        }
    }
    return hsum256(acc) + hsum256(corrv);
}

static void matvec_q2_k_avx2(const bood_tensor_t *w, const float *x, float *y,
                             int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)nb);
    if (!xb) { matvec_scalar(w, x, y, nrow, ncol); return; }
    quantize_q8k(x, ncol, xb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++)
        y[r] = dot_q2_k_avx2(W + r * nb * 84, xb, nb);
}

static void matvec_q3_k_avx2(const bood_tensor_t *w, const float *x, float *y,
                             int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)nb);
    if (!xb) { matvec_scalar(w, x, y, nrow, ncol); return; }
    quantize_q8k(x, ncol, xb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++)
        y[r] = dot_q3_k_avx2(W + r * nb * 110, xb, nb);
}

static void matmat_q2_k_avx2t4(const bood_tensor_t *w, const float *x, float *y,
                               uint32_t ntok, int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)ntok * (size_t)nb);
    if (!xb) {
        for (uint32_t t = 0; t < ntok; t++)
            matvec_scalar(w, x + (size_t)t * (size_t)ncol,
                          y + (size_t)t * (size_t)nrow, nrow, ncol);
        return;
    }
    for (uint32_t t = 0; t < ntok; t++)
        quantize_q8k(x + (size_t)t * (size_t)ncol, ncol, xb + (size_t)t * (size_t)nb);
    const uint8_t *W = (const uint8_t *)w->data;
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i ones16 = _mm256_set1_epi16(1);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 84;
        uint32_t t0 = 0;
        for (; t0 + 4 <= ntok; t0 += 4) {
            __m256 acc[4], corrv[4];
            for (int t = 0; t < 4; t++) {
                acc[t] = _mm256_setzero_ps();
                corrv[t] = _mm256_setzero_ps();
            }
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + b * 84;
                const uint8_t *scales = blk, *qs = blk + 16;
                float d = rd_f16(blk + 80), dm = rd_f16(blk + 82);
                const bood_q8k_blk *xt[4];
                __m256 A6[4][2], B6[4][2];
                __m256i sci = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)scales));
                __m256i sci1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(scales + 8)));
                __m256 dv = _mm256_set1_ps(d), dmv = _mm256_set1_ps(dm);
                __m256 dsc0 = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_and_si256(sci, m0f)));
                __m256 dsc1 = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(
                    _mm256_and_si256(sci1, m0f)));
                __m256 dmc0 = _mm256_mul_ps(dmv, _mm256_cvtepi32_ps(
                    _mm256_srli_epi32(sci, 4)));
                __m256 dmc1 = _mm256_mul_ps(dmv, _mm256_cvtepi32_ps(
                    _mm256_srli_epi32(sci1, 4)));
                for (int t = 0; t < 4; t++) {
                    xt[t] = &xb[(size_t)(t0 + t) * (size_t)nb + b];
                    __m256 qa0 = _mm256_loadu_ps(xt[t]->d);
                    __m256 qa1 = _mm256_loadu_ps(xt[t]->d + 8);
                    A6[t][0] = _mm256_mul_ps(qa0, dsc0);
                    A6[t][1] = _mm256_mul_ps(qa1, dsc1);
                    B6[t][0] = _mm256_mul_ps(qa0, dmc0);
                    B6[t][1] = _mm256_mul_ps(qa1, dmc1);
                }
                int is = 0;
                for (int half = 0; half < 2; half++) {
                    __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qs + half * 32));
                    for (int j = 0; j < 4; j++) {
                        __m256i wu = _mm256_and_si256(q, m03);
                        __m256i pidxv = _mm256_loadu_si256(
                            (const __m256i *)pidx[(is - half * 8) / 2]);
                        for (int t = 0; t < 4; t++) {
                            __m256i p = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(wu,
                                    _mm256_loadu_si256((const __m256i *)
                                        (xt[t]->qs + half * 128 + j * 32))),
                                ones16);
                            __m256 sv = _mm256_permutevar8x32_ps(
                                A6[t][half], pidxv);
                            acc[t] = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc[t]);
                        }
                        q = _mm256_srli_epi16(q, 2);
                        is += 2;
                    }
                    for (int t = 0; t < 4; t++)
                        corrv[t] = fmadd256_ps(B6[t][half],
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                (const __m256i *)(xt[t]->bsums + half * 8))),
                            corrv[t]);
                }
            }
            for (int t = 0; t < 4; t++)
                y[(size_t)(t0 + t) * (size_t)nrow + (size_t)r] =
                    hsum256(acc[t]) - hsum256(corrv[t]);
        }
        for (; t0 < ntok; t0++)
            y[(size_t)t0 * (size_t)nrow + (size_t)r] =
                dot_q2_k_avx2(wr, xb + (size_t)t0 * (size_t)nb, nb);
    }
}

static void matmat_q3_k_avx2t4(const bood_tensor_t *w, const float *x, float *y,
                               uint32_t ntok, int64_t nrow, int64_t ncol) {
    int64_t nb = ncol / 256;
    bood_q8k_blk *xb = q8k_scratch((size_t)ntok * (size_t)nb);
    if (!xb) {
        for (uint32_t t = 0; t < ntok; t++)
            matvec_scalar(w, x + (size_t)t * (size_t)ncol,
                          y + (size_t)t * (size_t)nrow, nrow, ncol);
        return;
    }
    for (uint32_t t = 0; t < ntok; t++)
        quantize_q8k(x + (size_t)t * (size_t)ncol, ncol, xb + (size_t)t * (size_t)nb);
    const uint8_t *W = (const uint8_t *)w->data;
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);
    const __m256i ones16 = _mm256_set1_epi16(1);
    static const int32_t pidx[4][8] = {
        {0,0,0,0,1,1,1,1}, {2,2,2,2,3,3,3,3},
        {4,4,4,4,5,5,5,5}, {6,6,6,6,7,7,7,7} };
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 110;
        uint32_t t0 = 0;
        for (; t0 + 4 <= ntok; t0 += 4) {
            __m256 acc[4], corrv[4];
            for (int t = 0; t < 4; t++) {
                acc[t] = _mm256_setzero_ps();
                corrv[t] = _mm256_setzero_ps();
            }
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *blk = wr + b * 110;
                const uint8_t *hm = blk, *qsp = blk + 32, *scales = blk + 96;
                float d = rd_f16(blk + 108);
                uint8_t sb16[16];
                q3k_sb16(scales, sb16);
                const __m256i hmv = _mm256_loadu_si256((const __m256i *)hm);
                const bood_q8k_blk *xt[4];
                __m256 A6[4][2], C6[4][2];
                __m256i sbi0 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)sb16));
                __m256i sbi1 = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64((const __m128i *)(sb16 + 8)));
                __m256 dv = _mm256_set1_ps(d);
                __m256 dsb0 = _mm256_mul_ps(dv, _mm256_sub_ps(
                    _mm256_cvtepi32_ps(sbi0), _mm256_set1_ps(32.0f)));
                __m256 dsb1 = _mm256_mul_ps(dv, _mm256_sub_ps(
                    _mm256_cvtepi32_ps(sbi1), _mm256_set1_ps(32.0f)));
                __m256 neg4 = _mm256_set1_ps(-4.0f);
                for (int t = 0; t < 4; t++) {
                    xt[t] = &xb[(size_t)(t0 + t) * (size_t)nb + b];
                    __m256 qa0 = _mm256_loadu_ps(xt[t]->d);
                    __m256 qa1 = _mm256_loadu_ps(xt[t]->d + 8);
                    A6[t][0] = _mm256_mul_ps(qa0, dsb0);
                    A6[t][1] = _mm256_mul_ps(qa1, dsb1);
                    C6[t][0] = _mm256_mul_ps(neg4, A6[t][0]);
                    C6[t][1] = _mm256_mul_ps(neg4, A6[t][1]);
                }
                int is = 0;
                const __m256i one8 = _mm256_set1_epi8(1);
                for (int half = 0; half < 2; half++) {
                    __m256i q = _mm256_loadu_si256(
                        (const __m256i *)(qsp + half * 32));
                    for (int j = 0; j < 4; j++) {
                        __m256i hem4 = _mm256_and_si256(_mm256_slli_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(hmv,
                                half * 4 + j), one8), 2), four);
                        __m256i wu = _mm256_or_si256(
                            _mm256_and_si256(q, m03), hem4);
                        __m256i pidxv = _mm256_loadu_si256(
                            (const __m256i *)pidx[(is - half * 8) / 2]);
                        for (int t = 0; t < 4; t++) {
                            __m256i p = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(wu,
                                    _mm256_loadu_si256((const __m256i *)
                                        (xt[t]->qs + half * 128 + j * 32))),
                                ones16);
                            __m256 sv = _mm256_permutevar8x32_ps(
                                A6[t][half], pidxv);
                            acc[t] = fmadd256_ps(sv, _mm256_cvtepi32_ps(p), acc[t]);
                        }
                        q = _mm256_srli_epi16(q, 2);
                        is += 2;
                    }
                    for (int t = 0; t < 4; t++)
                        corrv[t] = fmadd256_ps(C6[t][half],
                            _mm256_cvtepi32_ps(_mm256_loadu_si256(
                                (const __m256i *)(xt[t]->bsums + half * 8))),
                            corrv[t]);
                }
            }
            for (int t = 0; t < 4; t++)
                y[(size_t)(t0 + t) * (size_t)nrow + (size_t)r] =
                    hsum256(acc[t]) + hsum256(corrv[t]);
        }
        for (; t0 < ntok; t0++)
            y[(size_t)t0 * (size_t)nrow + (size_t)r] =
                dot_q3_k_avx2(wr, xb + (size_t)t0 * (size_t)nb, nb);
    }
}

/* BF16 matvec: widen u16 -> u32 << 16 -> f32 (no F16C needed). */
static void matvec_bf16_avx(const bood_tensor_t *w, const float *x, float *y,
                            int64_t nrow, int64_t ncol) {
    const uint16_t *W = (const uint16_t *)w->data;
    int64_t nv = ncol / 8;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint16_t *wr = W + r * ncol;
        __m256 acc = _mm256_setzero_ps();
        for (int64_t v = 0; v < nv; v++) {
            __m256i u = _mm256_cvtepu16_epi32(
                _mm_loadu_si128((const __m128i *)(wr + v * 8)));
            acc = fmadd256_ps(
                _mm256_castsi256_ps(_mm256_slli_epi32(u, 16)),
                _mm256_loadu_ps(x + v * 8), acc);
        }
        float s = hsum256(acc);
        for (int64_t i = nv * 8; i < ncol; i++) {
            uint32_t uu = (uint32_t)wr[i] << 16;
            float f; memcpy(&f, &uu, 4);
            s += f * x[i];
        }
        y[r] = s;
    }
}
#endif /* __AVX2__ */

/* ---- Per-phase Q2_K/Q3_K kernel selection ----
   Prefill (batched matmat) and decode (matvec) can favor different
   kernels per quant type and per host. The choice is resolved
   once per process at model load (bood_calibrate_kernels, called
   from bood_model_load, before any timed region):
     candidates = compiled kernels whose ISA level the (possibly
       BOOD_ISA-capped) CPU meets: level 3 {vnni,bw,avx2},
       level 2 {bw,avx2}, level 1 {avx2}, level 0 {} (scalar path).
       The candidate set is the same for all four (type, phase)
       slots: the compile guards are symmetric across Q2_K/Q3_K
       and across the matmat/matvec variants (see dispatch sites).
     default = bood_default_kernel_table (top of this file;
       level order vnni > bw > avx2, except slots where the
       measured Step A A/B (tools/kernel_ab_bench.py) found a
       real winner: prefill defaults to bw here).
     calibration (unless BOOD_NO_CALIB is set, any value — the
       historical parse): on the loaded model's own representative
       tensor per present type (read-only; scratch activations),
       default and challengers run interleaved for 5 reps (3 if
       the 1.5 s load budget tightens). A challenger replaces the
       default only if its median beats the default's median by
       at least BOOD_CALIB_MARGIN_PCT percent (constant below;
       env BOOD_CALIB_MARGIN_PCT overrides it) AND it wins at
       least 4 of 5 paired reps. Types absent from the model are
       skipped (logged) and keep defaults.
     BOOD_PREFILL_KERNEL / BOOD_DECODE_KERNEL (avx2|bw|avx512|vnni)
       override calibration for that phase (both types); an
       unavailable request clamps to the best available candidate
       with a warning.
   Precedence: per-phase override > calibrated > slot default.
   Dispatch falls back to the slot default when selection has not
   been resolved (direct library/tool callers that never load a
   model through bood_model_load). Timing calls the same kernel
   functions bood_matmat/bood_matvec dispatch to, directly,
   because dispatch itself reads the selection being resolved. */

#ifndef BOOD_CALIB_MARGIN_PCT
#define BOOD_CALIB_MARGIN_PCT 5
#endif

/* candidate mask for a CPU ISA level: bit (1<<level) per kernel,
   gated by the same compile guards as the dispatch sites. */
static int bood_cand_mask(int level) {
    int m = 0;
#if defined(__AVX2__)
    if (level >= 1) m |= 1 << BK_AVX2;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (level >= 2) m |= 1 << BK_BW;
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
    if (level >= 3) m |= 1 << BK_VNNI;
#endif
#endif
    (void)level;
    return m;
}

static int bood_best_candidate(int mask) {
    if (mask & (1 << BK_VNNI)) return BK_VNNI;
    if (mask & (1 << BK_BW)) return BK_BW;
    if (mask & (1 << BK_AVX2)) return BK_AVX2;
    return BK_SCALAR;
}

/* requested kernel clamped to the best available candidate */
static int bood_clamp_kernel(int mask, int want) {
    if (want >= BK_AVX2 && want <= BK_VNNI && (mask & (1 << want)))
        return want;
    return bood_best_candidate(mask);
}

/* env override name -> kernel id; -1 = unset/unknown */
static int bood_kernel_from_name(const char *s) {
    if (!s || !*s) return -1;
    if (!strcmp(s, "avx2")) return BK_AVX2;
    if (!strcmp(s, "bw") || !strcmp(s, "avx512")) return BK_BW;
    if (!strcmp(s, "vnni")) return BK_VNNI;
    return -1;
}

static const char *bood_kernel_name(int k) {
    switch (k) {
    case BK_VNNI: return "vnni";
    case BK_BW:   return "bw";
    case BK_AVX2: return "avx2";
    default:      return "scalar";
    }
}

#if defined(__x86_64__) && defined(__AVX2__)
/* median of n (<=16) values */
static double bood_median(const double *v, int n) {
    double tmp[16];
    if (n <= 0) return 0.0;
    if (n > 16) n = 16;
    for (int i = 0; i < n; i++) tmp[i] = v[i];
    for (int i = 1; i < n; i++) {
        double x = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = x;
    }
    return (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static int bood_pair_wins(const double *def_ms, const double *chal_ms,
                          int n) {
    int w = 0;
    for (int i = 0; i < n; i++)
        if (chal_ms[i] < def_ms[i]) w++;
    return w;
}

/* Pairwise decision (unit-tested with stub timings in
   tools/kernel_select_test.c): the challenger replaces the
   default iff its median beats the default's median by at
   least margin_pct percent AND it wins at least n-1 of the
   paired reps (n<=2: must win all). Ties keep the default. */
static int bood_decide_kernel(const double *def_ms,
                              const double *chal_ms, int n,
                              int margin_pct) {
    if (n <= 0) return 0;
    double md = bood_median(def_ms, n), mc = bood_median(chal_ms, n);
    if (!(mc <= md * (100.0 - (double)margin_pct) / 100.0)) return 0;
    int need = n <= 2 ? n : n - 1;
    return bood_pair_wins(def_ms, chal_ms, n) >= need;
}

#endif /* __x86_64__ && __AVX2__ (calibration decision) */

static int bood_calib_margin_pct(void) {
    const char *e = getenv("BOOD_CALIB_MARGIN_PCT");
    if (e && *e) {
        char *end = NULL;
        long v = strtol(e, &end, 10);
        if (end != e && v >= 0 && v <= 90) return (int)v;
        fprintf(stderr, "[bood] warning: ignoring invalid "
                        "BOOD_CALIB_MARGIN_PCT='%s' (want 0..90)\n", e);
    }
    return BOOD_CALIB_MARGIN_PCT;
}

/* slot default: table entry if it is a candidate, else the
   level-order best candidate */
static int bood_slot_default(int mask, int ti, int ph) {
    int d = bood_default_kernel_table[ti][ph];
    if (d >= BK_AVX2 && d <= BK_VNNI && (mask & (1 << d))) return d;
    return bood_best_candidate(mask);
}

/* resolved selection: [type][phase]; type 0=Q2_K, 1=Q3_K;
   phase 0=prefill, 1=decode. Values are BK_* levels. */
static _Atomic int bood_sel_state; /* 0 unresolved, 1 resolving, 2 resolved */
static int bood_sel[2][2];

#if defined(__AVX2__)
static int bood_selected_kernel(int type_idx, int phase) {
    if (atomic_load(&bood_sel_state) == 2)
        return bood_sel[type_idx][phase];
    /* unresolved: slot default for this CPU/build */
    return bood_slot_default(bood_cand_mask(bood_isa_level()),
                             type_idx, phase);
}

static int bood_kernel_prefill(uint32_t type) {
    return bood_selected_kernel(type == BOOD_GGML_Q2_K ? 0 : 1, 0);
}

static int bood_kernel_decode(uint32_t type) {
    return bood_selected_kernel(type == BOOD_GGML_Q2_K ? 0 : 1, 1);
}
#endif /* __AVX2__ (dispatch getters) */

#if defined(__x86_64__) && defined(__AVX2__)
typedef void (*bood_mm_fn)(const bood_tensor_t *, const float *, float *,
                           uint32_t, int64_t, int64_t);
typedef void (*bood_mv_fn)(const bood_tensor_t *, const float *, float *,
                           int64_t, int64_t);

static bood_mm_fn bood_mm_kernel_for(uint32_t type, int level) {
    switch (level) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
    case BK_VNNI:
        return type == BOOD_GGML_Q2_K ? matmat_q2_k_vnni : matmat_q3_k_vnni;
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    case BK_BW:
        return type == BOOD_GGML_Q2_K ? matmat_q2_k_bw : matmat_q3_k_bw;
#endif
    case BK_AVX2:
        return type == BOOD_GGML_Q2_K ? matmat_q2_k_avx2t4 : matmat_q3_k_avx2t4;
    default:
        return NULL;
    }
}

static bood_mv_fn bood_mv_kernel_for(uint32_t type, int level) {
    switch (level) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
    case BK_VNNI:
        return type == BOOD_GGML_Q2_K ? matvec_q2_k_vnni : matvec_q3_k_vnni;
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    case BK_BW:
        return type == BOOD_GGML_Q2_K ? matvec_q2_k_bw : matvec_q3_k_bw;
#endif
    case BK_AVX2:
        return type == BOOD_GGML_Q2_K ? matvec_q2_k_avx2 : matvec_q3_k_avx2;
    default:
        return NULL;
    }
}

static int bood_model_has_type(const bood_model_t *m, uint32_t type) {
    if (!m) return 0;
    for (uint32_t i = 0; i < m->n_tensors; i++)
        if (m->tensors[i].type == type) return 1;
    return 0;
}

/* Representative calibration tensor: first matmul tensor of the
   type, preferring FFN gate (score 0), then FFN up (1), else any
   2D tensor with ncol % 256 == 0 (2). Read-only use. */
static const bood_tensor_t *bood_calib_tensor_for(const bood_model_t *m,
                                                  uint32_t type) {
    const bood_tensor_t *best = NULL;
    int best_score = 3;
    if (!m) return NULL;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const bood_tensor_t *t = &m->tensors[i];
        if (t->type != type || t->n_dims != 2) continue;
        if (t->dims[0] == 0 || t->dims[0] % 256 != 0) continue;
        int score = 2;
        if (strstr(t->name, "ffn_gate")) score = 0;
        else if (strstr(t->name, "ffn_up")) score = 1;
        if (score < best_score) { best = t; best_score = score; }
    }
    return best;
}

/* single-invocation timings in ms */
static double bood_time_mm1(bood_mm_fn fn, const bood_tensor_t *w,
                            const float *x, float *y, uint32_t ntok) {
    double t0 = quant_now_ns();
    fn(w, x, y, ntok, (int64_t)w->dims[1], (int64_t)w->dims[0]);
    return (quant_now_ns() - t0) / 1e6;
}

static double bood_time_mv1(bood_mv_fn fn, const bood_tensor_t *w,
                            const float *x, float *y) {
    double t0 = quant_now_ns();
    fn(w, x, y, (int64_t)w->dims[1], (int64_t)w->dims[0]);
    return (quant_now_ns() - t0) / 1e6;
}

/* scratch activations sized to tensor t (model weights and KV
   cache are never touched): xmm ntok x ncol, xmv ncol, y ntok x
   nrow (matvec uses the first nrow). Values are deterministic
   pseudo-random in [-1.43, 1.43]. */
static int bood_calib_scratch(const bood_tensor_t *t, float **xmm_out,
                              float **xmv_out, float **y_out) {
    int64_t ncol = (int64_t)t->dims[0], nrow = (int64_t)t->dims[1];
    uint32_t ntok = BOOD_PREFILL_CHUNK;
    float *xmm, *xmv, *y;
    uint32_t s = 2463534242u;
    if (ncol <= 0 || nrow <= 0) return -1;
    xmm = (float *)malloc((size_t)ntok * (size_t)ncol * sizeof(float));
    xmv = (float *)malloc((size_t)ncol * sizeof(float));
    y = (float *)malloc((size_t)ntok * (size_t)nrow * sizeof(float));
    if (!xmm || !xmv || !y) {
        free(xmm); free(xmv); free(y);
        return -1;
    }
    for (size_t i = 0; i < (size_t)ntok * (size_t)ncol; i++) {
        s = s * 1664525u + 1013904223u;
        xmm[i] = ((int)((s >> 9) % 2000) - 1000) / 700.0f;
    }
    for (int64_t i = 0; i < ncol; i++) {
        s = s * 1664525u + 1013904223u;
        xmv[i] = ((int)((s >> 9) % 2000) - 1000) / 700.0f;
    }
    *xmm_out = xmm;
    *xmv_out = xmv;
    *y_out = y;
    return 0;
}

static void bood_log_calib(uint32_t type, int phase, int mask, int def,
                           int pick, const double *med,
                           const double ms[][5], int reps, int margin) {
    char buf[384];
    int n = snprintf(buf, sizeof buf, "[bood] calib %s %s:",
                     type == BOOD_GGML_Q2_K ? "Q2_K" : "Q3_K",
                     phase == 0 ? "prefill" : "decode");
    if (n < 0) n = 0;
    for (int l = BK_VNNI; l >= BK_AVX2; l--) {
        if (!(mask & (1 << l))) continue;
        if (n > (int)sizeof buf - 48) break;
        int w = snprintf(buf + n, sizeof buf - (size_t)n, " %s %.1f ms",
                         bood_kernel_name(l), med[l]);
        if (w > 0) n += w;
    }
    int any_chal = 0;
    for (int l = BK_AVX2; l <= BK_VNNI; l++)
        if (l != def && (mask & (1 << l))) any_chal = 1;
    if (any_chal && n <= (int)sizeof buf - 64) {
        int w = snprintf(buf + n, sizeof buf - (size_t)n, " (pairs:");
        if (w > 0) n += w;
        for (int l = BK_VNNI; l >= BK_AVX2; l--) {
            if (l == def || !(mask & (1 << l))) continue;
            if (n > (int)sizeof buf - 32) break;
            w = snprintf(buf + n, sizeof buf - (size_t)n, " %s %d/%d",
                         bood_kernel_name(l),
                         bood_pair_wins(ms[def], ms[l], reps), reps);
            if (w > 0) n += w;
        }
        if (n <= (int)sizeof buf - 40) {
            w = snprintf(buf + n, sizeof buf - (size_t)n, ")");
            if (w > 0) n += w;
        }
    }
    if (n <= (int)sizeof buf - 40) {
        int w = snprintf(buf + n, sizeof buf - (size_t)n,
                         " -> %s (margin %d%%)",
                         bood_kernel_name(pick), margin);
        if (w > 0) n += w;
    }
    fprintf(stderr, "%s\n", buf);
}
#endif /* calibration timing (x86 + AVX2 kernels compiled) */

/* Resolve all four (type, phase) selections for a CPU ISA level.
   do_calib=0 (or no model) skips timing: slot defaults + overrides. */
static void bood_resolve_selection(const bood_model_t *m, int level,
                                   int do_calib) {
    int mask = bood_cand_mask(level);
    int margin = bood_calib_margin_pct();
    const char *pre_e = getenv("BOOD_PREFILL_KERNEL");
    const char *dec_e = getenv("BOOD_DECODE_KERNEL");
    int ovr[2] = { bood_kernel_from_name(pre_e),
                   bood_kernel_from_name(dec_e) };
    if (pre_e && *pre_e && ovr[0] < 0)
        fprintf(stderr, "[bood] warning: ignoring invalid "
                        "BOOD_PREFILL_KERNEL='%s' (want avx2|bw|avx512|vnni)\n",
                pre_e);
    if (dec_e && *dec_e && ovr[1] < 0)
        fprintf(stderr, "[bood] warning: ignoring invalid "
                        "BOOD_DECODE_KERNEL='%s' (want avx2|bw|avx512|vnni)\n",
                dec_e);
    int cpick[2][2];
    for (int ti = 0; ti < 2; ti++)
        for (int ph = 0; ph < 2; ph++) cpick[ti][ph] = -1;
#if defined(__x86_64__) && defined(__AVX2__)
    if (do_calib && mask && m) {
        static const uint32_t types[2] = { BOOD_GGML_Q2_K, BOOD_GGML_Q3_K };
        static const char *tnames[2] = { "Q2_K", "Q3_K" };
        double calib_t0 = quant_now_ns();
        int budget_logged = 0;
        int ncand = 0;
        for (int l = BK_AVX2; l <= BK_VNNI; l++)
            if (mask & (1 << l)) ncand++;
        for (int ti = 0; ti < 2 && ncand >= 2; ti++) {
            if (!bood_model_has_type(m, types[ti])) {
                fprintf(stderr, "[bood] calib: model has no %s tensors; "
                                "%s slots keep their defaults\n",
                        tnames[ti], tnames[ti]);
                continue;
            }
            const bood_tensor_t *t = bood_calib_tensor_for(m, types[ti]);
            if (!t) {
                fprintf(stderr, "[bood] calib: no usable 2D %s tensor "
                                "for calibration; defaults kept\n",
                        tnames[ti]);
                continue;
            }
            float *xmm = NULL, *xmv = NULL, *y = NULL;
            if (bood_calib_scratch(t, &xmm, &xmv, &y) != 0) continue;
            int64_t nrow = (int64_t)t->dims[1], ncol = (int64_t)t->dims[0];
            for (int ph = 0; ph < 2; ph++) {
                double elapsed = (quant_now_ns() - calib_t0) / 1e6;
                if (elapsed > 1200.0) {
                    if (!budget_logged) {
                        fprintf(stderr, "[bood] calib: 1.2 s budget "
                                        "exceeded; remaining slots use "
                                        "defaults\n");
                        budget_logged = 1;
                    }
                    break;
                }
                int reps = 5;
                if (elapsed > 750.0) {
                    reps = 3;
                    fprintf(stderr, "[bood] calib: %.2f s elapsed over "
                                    "soft budget; reducing reps to 3\n",
                            elapsed / 1000.0);
                }
                int def = bood_slot_default(mask, ti, ph);
                /* untimed warmup per kernel: fault tensor pages in,
                   spin up the OpenMP pool */
                for (int l = BK_AVX2; l <= BK_VNNI; l++) {
                    if (!(mask & (1 << l))) continue;
                    if (ph == 0) {
                        bood_mm_fn fn = bood_mm_kernel_for(types[ti], l);
                        if (fn) fn(t, xmm, y, BOOD_PREFILL_CHUNK, nrow, ncol);
                    } else {
                        bood_mv_fn fn = bood_mv_kernel_for(types[ti], l);
                        if (fn) fn(t, xmv, y, nrow, ncol);
                    }
                }
                double ms[4][5];
                memset(ms, 0, sizeof ms);
                int order[3], no = 0;
                order[no++] = def;
                for (int l = BK_VNNI; l >= BK_AVX2; l--)
                    if (l != def && (mask & (1 << l))) order[no++] = l;
                for (int r = 0; r < reps; r++) {
                    for (int oi = 0; oi < no; oi++) {
                        int l = order[oi];
                        if (ph == 0) {
                            bood_mm_fn fn = bood_mm_kernel_for(types[ti], l);
                            ms[l][r] = fn ? bood_time_mm1(fn, t, xmm, y,
                                                          BOOD_PREFILL_CHUNK)
                                          : 1e300;
                        } else {
                            bood_mv_fn fn = bood_mv_kernel_for(types[ti], l);
                            ms[l][r] = fn ? bood_time_mv1(fn, t, xmv, y)
                                          : 1e300;
                        }
                    }
                }
                double med[4] = { 0, 0, 0, 0 };
                for (int l = BK_AVX2; l <= BK_VNNI; l++)
                    if (mask & (1 << l)) med[l] = bood_median(ms[l], reps);
                int pick = def;
                double best_med = 1e300;
                for (int l = BK_AVX2; l <= BK_VNNI; l++) {
                    if (l == def || !(mask & (1 << l))) continue;
                    if (bood_decide_kernel(ms[def], ms[l], reps, margin) &&
                        med[l] < best_med) {
                        best_med = med[l];
                        pick = l;
                    }
                }
                cpick[ti][ph] = pick;
                bood_log_calib(types[ti], ph, mask, def, pick, med,
                               ms, reps, margin);
            }
            free(xmm); free(xmv); free(y);
        }
    }
#else
    (void)do_calib;
    (void)m;
    (void)margin;
#endif
    for (int ti = 0; ti < 2; ti++) {
        for (int ph = 0; ph < 2; ph++) {
            int sel;
            if (ovr[ph] >= BK_AVX2) {
                sel = bood_clamp_kernel(mask, ovr[ph]);
                if (sel != ovr[ph])
                    fprintf(stderr, "[bood] warning: BOOD_%s_KERNEL=%s "
                                    "unavailable (ISA level %d); using %s\n",
                            ph == 0 ? "PREFILL" : "DECODE",
                            bood_kernel_name(ovr[ph]), level,
                            bood_kernel_name(sel));
            } else if (cpick[ti][ph] >= 0) {
                sel = cpick[ti][ph];
            } else {
                sel = bood_slot_default(mask, ti, ph);
            }
            bood_sel[ti][ph] = sel;
        }
    }
    if (level >= 1 || ovr[0] >= BK_AVX2 || ovr[1] >= BK_AVX2 ||
        (pre_e && *pre_e) || (dec_e && *dec_e))
        fprintf(stderr, "[bood] kernels: Q2_K prefill=%s decode=%s | "
                        "Q3_K prefill=%s decode=%s\n",
                bood_kernel_name(bood_sel[0][0]),
                bood_kernel_name(bood_sel[0][1]),
                bood_kernel_name(bood_sel[1][0]),
                bood_kernel_name(bood_sel[1][1]));
}

/* Resolve kernel selection once per process; called at model load
   (bood_model_load) so calibration never runs inside a timed
   prefill/decode region. Thread-safe: the CAS winner resolves,
   concurrent callers spin until the result publishes. During
   resolution, dispatch getters see the slot default. */
void bood_calibrate_kernels(const bood_model_t *m) {
    int expected = 0;
    if (!atomic_compare_exchange_strong(&bood_sel_state, &expected, 1)) {
        while (atomic_load(&bood_sel_state) != 2) {
            /* another thread is resolving */
        }
        return;
    }
    /* presence-based, matching the historical BOOD_NO_CALIB parse */
    bood_resolve_selection(m, bood_isa_level(),
                           getenv("BOOD_NO_CALIB") == NULL);
    atomic_store(&bood_sel_state, 2);
}

#if defined(__AVX2__) && defined(__FMA__)
static void matvec_f32_avx(const bood_tensor_t *w, const float *x, float *y,
                           int64_t nrow, int64_t ncol) {
    const float *W = (const float *)w->data;
    int64_t nv = ncol / 8;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const float *wr = W + r * ncol;
        __m256 acc = _mm256_setzero_ps();
        for (int64_t v = 0; v < nv; v++)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + v * 8),
                                  _mm256_loadu_ps(x + v * 8), acc);
        float s = hsum256(acc);
        for (int64_t i = nv * 8; i < ncol; i++) s += wr[i] * x[i];
        y[r] = s;
    }
}
#if defined(__F16C__)
static void matvec_f16_avx(const bood_tensor_t *w, const float *x, float *y,
                           int64_t nrow, int64_t ncol) {
    const uint16_t *W = (const uint16_t *)w->data;
    int64_t nv = ncol / 8;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint16_t *wr = W + r * ncol;
        __m256 acc = _mm256_setzero_ps();
        for (int64_t v = 0; v < nv; v++) {
            __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + v * 8)));
            acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + v * 8), acc);
        }
        float s = hsum256(acc);
        for (int64_t i = nv * 8; i < ncol; i++) s += bood_fp16_to_f32(wr[i]) * x[i];
        y[r] = s;
    }
}
#endif
#endif

/* ---- batched matmat (prefill): ntok <= BOOD_PREFILL_CHUNK ---------- */
/* Loop order is rows-outer / blocks-middle / tokens-inner: a weight
   block is loaded once and its (exact integer) dot is evaluated for
   every token while the block is still in registers/cache, instead of
   re-streaming the whole matrix from RAM for each token. acc[t]
   accumulates block contributions in block order, so results match
   bood_matvec bit-for-bit for the same token. */
static void matmat_q8_0(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 34;
#if defined(__AVX2__)
        /* Per-token __m256 accumulators: no per-(block,token) horizontal
           sum (the old kernel's bottleneck, measured ~1.5-2x). Same
           per-block terms and order as matvec_q8_0, so results still
           match decode bit-for-bit. */
        __m256 accv[BOOD_PREFILL_CHUNK];
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        float corr[BOOD_PREFILL_CHUNK];
#endif
        for (uint32_t t = 0; t < ntok; t++) {
            accv[t] = _mm256_setzero_ps();
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            corr[t] = 0.0f;
#endif
        }
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 34);
            const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i wp = prep_q8_vnni256(qw); /* unpack once per block */
#else
            __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qw));
            __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qw + 16)));
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(wp, qb);
#else
                __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
                float sc = dw * qs[tok];
                accv[t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), accv[t]);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                corr[t] -= sc * 128.0f * (float)qsum[tok];
#endif
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]);
#endif
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 34);
            const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
            for (uint32_t t = 0; t < ntok; t++) {
                const int8_t *qb = qx + ((size_t)t * (size_t)nb + (size_t)b) * 32;
                int32_t d = 0;
                for (int i = 0; i < 32; i++) d += (int32_t)qw[i] * (int32_t)qb[i];
                acc[t] += dw * qs[(size_t)t * (size_t)nb + (size_t)b] * (float)d;
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

static void matmat_q4_0(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 18;
#if defined(__AVX2__)
        /* Per-token __m256 accumulators (see matmat_q8_0); the AVX2 path
           also hoists the nibble unpack out of the token loop, which
           the old kernel repeated for every token. */
        __m256 accv[BOOD_PREFILL_CHUNK];
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        float corr[BOOD_PREFILL_CHUNK];
#endif
        for (uint32_t t = 0; t < ntok; t++) {
            accv[t] = _mm256_setzero_ps();
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            corr[t] = 0.0f;
#endif
        }
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 18);
            const uint8_t *qw = wr + b * 18 + 2;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i wp = prep_q4_0_vnni(qw); /* unpack once per block */
#else
            __m256i wp0, wp1;
            prep_q4_0_avx2(qw, &wp0, &wp1);
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(wp, qb);
#else
                __m256i dv = dotvec_epi16_avx2(wp0, wp1, qb);
#endif
                float sc = dw * qs[tok];
                accv[t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), accv[t]);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                corr[t] -= sc * 8.0f * (float)qsum[tok];
#endif
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]);
#endif
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 18);
            const uint8_t *qw = wr + b * 18 + 2;
            for (uint32_t t = 0; t < ntok; t++) {
                const int8_t *qb = qx + ((size_t)t * (size_t)nb + (size_t)b) * 32;
                int32_t d = 0;
                for (int i = 0; i < 16; i++) {
                    d += ((int32_t)(qw[i] & 0x0f) - 8) * (int32_t)qb[i];
                    d += ((int32_t)(qw[i] >> 4) - 8) * (int32_t)qb[i + 16];
                }
                acc[t] += dw * qs[(size_t)t * (size_t)nb + (size_t)b] * (float)d;
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

/* Batched Q4_1/Q5_0/Q5_1 matmats: same loop order as matmat_q4_0
   (prep once per weight block, tokens innermost). */
static void matmat_q4_1(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 20;
#if defined(__AVX2__)
        __m256 accv[BOOD_PREFILL_CHUNK];
        float corr[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) { accv[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 20), mw = rd_f16(wr + b * 20 + 2);
            const uint8_t *qw = wr + b * 20 + 4;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i wp = prep_q4_1_vnni256(qw); /* unpack once per block */
#else
            __m256i wp0, wp1;
            prep_q4_1_avx2(qw, &wp0, &wp1);
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok_off = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok_off * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(wp, qb);
#else
                __m256i dv = dotvec_epi16_avx2(wp0, wp1, qb);
#endif
                accv[t] = fmadd256_ps(_mm256_set1_ps(qs[tok_off] * dw),
                                      _mm256_cvtepi32_ps(dv), accv[t]);
                corr[t] += qs[tok_off] * mw * (float)qsum[tok_off];
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 20), mw = rd_f16(wr + b * 20 + 2);
            const uint8_t *qw = wr + b * 20 + 4;
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok_off = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok_off * 32;
                int32_t dot = 0;
                for (int i = 0; i < 16; i++) {
                    dot += (int32_t)(qw[i] & 0x0f) * (int32_t)qb[i];
                    dot += (int32_t)(qw[i] >> 4) * (int32_t)qb[i + 16];
                }
                acc[t] += qs[tok_off] * (dw * (float)dot + mw * (float)qsum[tok_off]);
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

static void matmat_q5_0(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 22;
#if defined(__AVX2__)
        __m256 accv[BOOD_PREFILL_CHUNK];
        float corr[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) { accv[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 22);
            uint32_t qh; memcpy(&qh, wr + b * 22 + 2, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 22 + 6, vals);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i wp = prep_u8x32_vnni256(vals); /* unpack once per block */
#else
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok_off = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok_off * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(wp, qb);
#else
                __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
                float sc = qs[tok_off] * dw;
                accv[t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), accv[t]);
                corr[t] -= sc * 16.0f * (float)qsum[tok_off];
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 22);
            uint32_t qh; memcpy(&qh, wr + b * 22 + 2, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 22 + 6, vals);
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok_off = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok_off * 32;
                int32_t dot = 0;
                for (int i = 0; i < 32; i++) dot += (int32_t)vals[i] * (int32_t)qb[i];
                acc[t] += qs[tok_off] * dw * ((float)dot - 16.0f * (float)qsum[tok_off]);
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

static void matmat_q5_1(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 24;
#if defined(__AVX2__)
        __m256 accv[BOOD_PREFILL_CHUNK];
        float corr[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) { accv[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 24), mw = rd_f16(wr + b * 24 + 2);
            uint32_t qh; memcpy(&qh, wr + b * 24 + 4, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 24 + 8, vals);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i wp = prep_u8x32_vnni256(vals); /* unpack once per block */
#else
            __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
            __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok_off = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok_off * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = dotvec_vnni256(wp, qb);
#else
                __m256i dv = dotvec_epi16_avx2(w0, w1, qb);
#endif
                accv[t] = fmadd256_ps(_mm256_set1_ps(qs[tok_off] * dw),
                                      _mm256_cvtepi32_ps(dv), accv[t]);
                corr[t] += qs[tok_off] * mw * (float)qsum[tok_off];
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 24), mw = rd_f16(wr + b * 24 + 2);
            uint32_t qh; memcpy(&qh, wr + b * 24 + 4, 4);
            uint8_t vals[32];
            build_q5_vals(qh, wr + b * 24 + 8, vals);
            for (uint32_t t = 0; t < ntok; t++) {
                size_t tok_off = (size_t)t * (size_t)nb + (size_t)b;
                const int8_t *qb = qx + tok_off * 32;
                int32_t dot = 0;
                for (int i = 0; i < 32; i++) dot += (int32_t)vals[i] * (int32_t)qb[i];
                acc[t] += qs[tok_off] * (dw * (float)dot + mw * (float)qsum[tok_off]);
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

/* Batched K-quant matmats: same block/token loop order as the Q4_0
   kernel above (acc[t] accumulates in block order). */
static void matmat_q4_k(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nbact;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nbact);
    int64_t nsb = ncol / 256;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nsb * 144;
#if defined(__AVX2__)
        __m256 accv[BOOD_PREFILL_CHUNK];
        float corr[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) { accv[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 144;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qsptr = blk + 16;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                    __m256i wp = prep_q4k_vnni256(qb, sub);
#else
                    __m256i wp0, wp1;
                    prep_q4k_avx2(qb, sub, &wp0, &wp1);
#endif
                    for (uint32_t t = 0; t < ntok; t++) {
                        size_t tok_off = (size_t)t * (size_t)nbact + (size_t)actblk;
                        const int8_t *qxb = qx + tok_off * 32;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                        __m256i dv = dotvec_vnni256(wp, qxb);
#else
                        __m256i dv = dotvec_epi16_avx2(wp0, wp1, qxb);
#endif
                        accv[t] = fmadd256_ps(_mm256_set1_ps(qs[tok_off] * A),
                                              _mm256_cvtepi32_ps(dv), accv[t]);
                        corr[t] -= qs[tok_off] * B * (float)qsum[tok_off];
                    }
                }
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 144;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qsptr = blk + 16;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    for (uint32_t t = 0; t < ntok; t++) {
                        size_t tok_off = (size_t)t * (size_t)nbact + (size_t)actblk;
                        const int8_t *qxb = qx + tok_off * 32;
                        int32_t dot = 0;
                        for (int l = 0; l < 32; l++)
                            dot += (int32_t)(sub ? (qb[l] >> 4) : (qb[l] & 0x0f)) * (int32_t)qxb[l];
                        acc[t] += qs[tok_off] * (A * (float)dot - B * (float)qsum[tok_off]);
                    }
                }
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

static void matmat_q5_k(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nbact;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nbact);
    int64_t nsb = ncol / 256;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nsb * 176;
#if defined(__AVX2__)
        __m256 accv[BOOD_PREFILL_CHUNK];
        float corr[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) { accv[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 176;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qh = blk + 16, *qsptr = blk + 48;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    uint8_t bit = (uint8_t)((sub ? 2u : 1u) << (2 * g));
                    uint8_t vals[32];
                    for (int l = 0; l < 32; l++)
                        vals[l] = (uint8_t)((sub ? (qb[l] >> 4) : (qb[l] & 0x0f)) +
                                            ((qh[l] & bit) ? 16 : 0));
                    __m256i w0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)vals));
                    __m256i w1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(vals + 16)));
                    for (uint32_t t = 0; t < ntok; t++) {
                        size_t tok_off = (size_t)t * (size_t)nbact + (size_t)actblk;
                        const int8_t *qxb = qx + tok_off * 32;
                        __m256i dv = dotvec_epi16_avx2(w0, w1, qxb);
                        accv[t] = fmadd256_ps(_mm256_set1_ps(qs[tok_off] * A),
                                              _mm256_cvtepi32_ps(dv), accv[t]);
                        corr[t] -= qs[tok_off] * B * (float)qsum[tok_off];
                    }
                }
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 176;
            float d = rd_f16(blk), dm = rd_f16(blk + 2);
            const uint8_t *scales = blk + 4, *qh = blk + 16, *qsptr = blk + 48;
            for (int g = 0; g < 4; g++) {
                for (int sub = 0; sub < 2; sub++) {
                    int idx = 2 * g + sub;
                    uint8_t sc, mn;
                    get_scale_min_k4(idx, scales, &sc, &mn);
                    float A = d * (float)sc, B = dm * (float)mn;
                    const uint8_t *qb = qsptr + g * 32;
                    int64_t actblk = sb * 8 + idx;
                    uint8_t bit = (uint8_t)((sub ? 2u : 1u) << (2 * g));
                    uint8_t vals[32];
                    for (int l = 0; l < 32; l++)
                        vals[l] = (uint8_t)((sub ? (qb[l] >> 4) : (qb[l] & 0x0f)) +
                                            ((qh[l] & bit) ? 16 : 0));
                    for (uint32_t t = 0; t < ntok; t++) {
                        size_t tok_off = (size_t)t * (size_t)nbact + (size_t)actblk;
                        const int8_t *qxb = qx + tok_off * 32;
                        int32_t dot = 0;
                        for (int l = 0; l < 32; l++) dot += (int32_t)vals[l] * (int32_t)qxb[l];
                        acc[t] += qs[tok_off] * (A * (float)dot - B * (float)qsum[tok_off]);
                    }
                }
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

static void matmat_q6_k(const bood_tensor_t *w, const float *x, float *y,
                        uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nbact;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nbact);
    (void)qsum;
    int64_t nsb = ncol / 256;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nsb * 210;
#if defined(__AVX2__)
        __m256 accv[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) accv[t] = _mm256_setzero_ps();
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 210;
            float d = rd_f16(blk + 208);
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            for (int half = 0; half < 2; half++) {
                const uint8_t *qlh = ql + half * 64, *qhh = qh + half * 32;
                const int8_t *sch = sc + half * 8;
                for (int gg = 0; gg < 4; gg++) {
                    const uint8_t *qsrc = qlh + (gg % 2) * 32;
                    int lowshift = (gg / 2) * 4, highshift = gg * 2;
                    int64_t actblk = sb * 8 + half * 4 + gg;
                    int8_t vals[32];
                    build_q6_seg(qsrc, qhh, lowshift, highshift, vals);
                    float A0 = d * (float)sch[gg * 2], A1 = d * (float)sch[gg * 2 + 1];
                    for (uint32_t t = 0; t < ntok; t++) {
                        size_t tok_off = (size_t)t * (size_t)nbact + (size_t)actblk;
                        const int8_t *qxb = qx + tok_off * 32;
                        __m256i dv0 = dotvec_8x16_avx2(vals, qxb);
                        __m256i dv1 = dotvec_8x16_avx2(vals + 16, qxb + 16);
                        float base = qs[tok_off];
                        accv[t] = fmadd256_ps(_mm256_set1_ps(base * A0),
                                              _mm256_cvtepi32_ps(dv0), accv[t]);
                        accv[t] = fmadd256_ps(_mm256_set1_ps(base * A1),
                                              _mm256_cvtepi32_ps(dv1), accv[t]);
                    }
                }
            }
        }
        for (uint32_t t = 0; t < ntok; t++)
            y[(size_t)t * (size_t)nrow + (size_t)r] = hsum256(accv[t]);
#else
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t sb = 0; sb < nsb; sb++) {
            const uint8_t *blk = wr + sb * 210;
            float d = rd_f16(blk + 208);
            const uint8_t *ql = blk, *qh = blk + 128;
            const int8_t *sc = (const int8_t *)(blk + 192);
            for (int half = 0; half < 2; half++) {
                const uint8_t *qlh = ql + half * 64, *qhh = qh + half * 32;
                const int8_t *sch = sc + half * 8;
                for (int gg = 0; gg < 4; gg++) {
                    const uint8_t *qsrc = qlh + (gg % 2) * 32;
                    int lowshift = (gg / 2) * 4, highshift = gg * 2;
                    int64_t actblk = sb * 8 + half * 4 + gg;
                    int8_t vals[32];
                    build_q6_seg(qsrc, qhh, lowshift, highshift, vals);
                    float A0 = d * (float)sch[gg * 2], A1 = d * (float)sch[gg * 2 + 1];
                    for (uint32_t t = 0; t < ntok; t++) {
                        size_t tok_off = (size_t)t * (size_t)nbact + (size_t)actblk;
                        const int8_t *qxb = qx + tok_off * 32;
                        int32_t dot0 = 0, dot1 = 0;
                        for (int l = 0; l < 16; l++) dot0 += (int32_t)vals[l] * (int32_t)qxb[l];
                        for (int l = 16; l < 32; l++) dot1 += (int32_t)vals[l] * (int32_t)qxb[l];
                        acc[t] += qs[tok_off] * (A0 * (float)dot0 + A1 * (float)dot1);
                    }
                }
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
#endif
    }
}

/* ---- grouped repack (Phase 1/2): rows grouped by 4, block-major ----
   Layout: for group g (rows 4g..4g+3) and block b, the four rows'
   verbatim type blocks are contiguous. One activation block load then
   serves 4 rows (matvec) and weight prep is amortized over 4 rows x
   8 tokens in matmat tiles. Same bytes/param as the mmap layout
   (Q4_0 additionally gets an fp32 scale side-array). Prototyped in
   tools/kbench.c lineage (pkG4): matvec L3 +18%, DRAM ~neutral,
   matmat 111 vs 89 GFLOPS shipped. Only built under AVX2; unpacked
   tensors and non-AVX2 builds keep the kernels above. */
#if defined(__AVX2__)
#define BOOD_GROUP 4
/* Bias-correction factors for the grouped kernels: the VNNI prep feeds
   unsigned bytes (nibbles 0..15 resp. w+128), needing the -K*sum(qx)
   correction; the AVX2 prep already subtracts the bias, so the factor
   is 0 there. (Applying it under AVX2 was a real bug caught by the
   x86-64-v3 reference test.) */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define GRP_CORR_Q4_0 8.0f
#define GRP_CORR_Q8_0 128.0f
#else
#define GRP_CORR_Q4_0 0.0f
#define GRP_CORR_Q8_0 0.0f
#endif
static void matvec_q4_0_grouped(const bood_tensor_t *w, const float *x, float *y,
                                int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    int64_t ng = nrow / BOOD_GROUP;
    const uint8_t *W = (const uint8_t *)w->packed;
    const float *S = w->packed_sc;
    #pragma omp parallel for schedule(static) if(ng >= 128)
    for (int64_t g = 0; g < ng; g++) {
        const uint8_t *wg = W + (size_t)g * nb * BOOD_GROUP * 18;
        const float *sg = S + (size_t)g * nb * BOOD_GROUP;
        __m256 acc[BOOD_GROUP]; float corr[BOOD_GROUP];
        for (int r = 0; r < BOOD_GROUP; r++) { acc[r] = _mm256_setzero_ps(); corr[r] = 0.0f; }
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            if (b + 16 <= nb) { /* stream next batch's weights in early */
                const uint8_t *pn = wg + (size_t)(b + 8) * BOOD_GROUP * 18;
                for (int pi = 0; pi < 9; pi++) __builtin_prefetch(pn + pi * 64, 0, 3);
            }
            float scs[BOOD_GROUP][8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                __m256i qxv = _mm256_loadu_si256((const __m256i *)(qx + bb * 32));
                const uint8_t *wb = wg + (size_t)bb * BOOD_GROUP * 18;
                const float *sb = sg + (size_t)bb * BOOD_GROUP;
                for (int r = 0; r < BOOD_GROUP; r++) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                    __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                        prep_q4_0_vnni(wb + r * 18 + 2), qxv);
#else
                    __m256i wp0, wp1;
                    prep_q4_0_avx2(wb + r * 18 + 2, &wp0, &wp1);
                    __m256i dv = dotvec_epi16_avx2(wp0, wp1, qx + bb * 32);
#endif
                    float sc = sb[r] * qs[bb];
                    scs[r][i] = sc;
                    acc[r] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r]);
                }
            }
            __m256 qsv = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b)));
            for (int r = 0; r < BOOD_GROUP; r++)
                corr[r] -= GRP_CORR_Q4_0 * hsum256(fmadd256_ps(_mm256_loadu_ps(scs[r]), qsv,
                                                      _mm256_setzero_ps()));
        }
        for (; b < nb; b++) {
            __m256i qxv = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            const uint8_t *wb = wg + (size_t)b * BOOD_GROUP * 18;
            const float *sb = sg + (size_t)b * BOOD_GROUP;
            for (int r = 0; r < BOOD_GROUP; r++) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                    prep_q4_0_vnni(wb + r * 18 + 2), qxv);
#else
                __m256i wp0, wp1;
                prep_q4_0_avx2(wb + r * 18 + 2, &wp0, &wp1);
                __m256i dv = dotvec_epi16_avx2(wp0, wp1, qx + b * 32);
#endif
                float sc = sb[r] * qs[b];
                acc[r] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r]);
                corr[r] -= sc * GRP_CORR_Q4_0 * (float)qsum[b];
            }
        }
        for (int r = 0; r < BOOD_GROUP; r++) y[g * BOOD_GROUP + r] = hsum256(acc[r]) + corr[r];
    }
}

static void matvec_q8_0_grouped(const bood_tensor_t *w, const float *x, float *y,
                                int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    int64_t ng = nrow / BOOD_GROUP;
    const uint8_t *W = (const uint8_t *)w->packed;
    #pragma omp parallel for schedule(static) if(ng >= 128)
    for (int64_t g = 0; g < ng; g++) {
        const uint8_t *wg = W + (size_t)g * nb * BOOD_GROUP * 34;
        __m256 acc[BOOD_GROUP]; float corr[BOOD_GROUP];
        for (int r = 0; r < BOOD_GROUP; r++) { acc[r] = _mm256_setzero_ps(); corr[r] = 0.0f; }
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            if (b + 16 <= nb) {
                const uint8_t *pn = wg + (size_t)(b + 8) * BOOD_GROUP * 34;
                for (int pi = 0; pi < 17; pi++) __builtin_prefetch(pn + pi * 64, 0, 3);
            }
            float scs[BOOD_GROUP][8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                __m256i qxv = _mm256_loadu_si256((const __m256i *)(qx + bb * 32));
                const uint8_t *wb = wg + (size_t)bb * BOOD_GROUP * 34;
                for (int r = 0; r < BOOD_GROUP; r++) {
                    const uint8_t *qw = wb + r * 34 + 2;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                    __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                        prep_q8_vnni256((const int8_t *)qw), qxv);
#else
                    __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qw));
                    __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qw + 16)));
                    __m256i dv = dotvec_epi16_avx2(w0, w1, qx + bb * 32);
#endif
                    float sc = rd_f16(wb + r * 34) * qs[bb];
                    scs[r][i] = sc;
                    acc[r] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r]);
                }
            }
            __m256 qsv = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b)));
            for (int r = 0; r < BOOD_GROUP; r++)
                corr[r] -= GRP_CORR_Q8_0 * hsum256(fmadd256_ps(_mm256_loadu_ps(scs[r]), qsv,
                                                        _mm256_setzero_ps()));
        }
        for (; b < nb; b++) {
            __m256i qxv = _mm256_loadu_si256((const __m256i *)(qx + b * 32));
            const uint8_t *wb = wg + (size_t)b * BOOD_GROUP * 34;
            for (int r = 0; r < BOOD_GROUP; r++) {
                const uint8_t *qw = wb + r * 34 + 2;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                    prep_q8_vnni256((const int8_t *)qw), qxv);
#else
                __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qw));
                __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qw + 16)));
                __m256i dv = dotvec_epi16_avx2(w0, w1, qx + b * 32);
#endif
                float sc = rd_f16(wb + r * 34) * qs[b];
                acc[r] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r]);
                corr[r] -= sc * GRP_CORR_Q8_0 * (float)qsum[b];
            }
        }
        for (int r = 0; r < BOOD_GROUP; r++) y[g * BOOD_GROUP + r] = hsum256(acc[r]) + corr[r];
    }
}

/* grouped matmat: 4-row x 8-token register tiles over full 8-token
   tiles; a trailing partial tile falls back to the shipped kernel on
   the subrange (its own activation quantization). */
static void matmat_q4_0_grouped(const bood_tensor_t *w, const float *x, float *y,
                                uint32_t ntok, int64_t nrow, int64_t ncol);
static void matmat_q8_0_grouped(const bood_tensor_t *w, const float *x, float *y,
                                uint32_t ntok, int64_t nrow, int64_t ncol);

/* prep/dot abstraction so tile bodies need no preprocessor branches */
typedef struct { __m256i v[2]; } q4wp_t;
static inline q4wp_t q4_prep(const uint8_t *qw) {
    q4wp_t r;
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    r.v[0] = prep_q4_0_vnni(qw); r.v[1] = _mm256_setzero_si256();
#else
    prep_q4_0_avx2(qw, &r.v[0], &r.v[1]);
#endif
    return r;
}
static inline __m256i q4_dot(q4wp_t wp, __m256i qxv, const int8_t *qxptr) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    (void)qxptr;
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), wp.v[0], qxv);
#else
    (void)qxv;
    return dotvec_epi16_avx2(wp.v[0], wp.v[1], qxptr);
#endif
}

/* Fixed-token-size grouped tiles: acc[RT][NT] stays in registers when
   RT*NT is small (the shipped kernel's accv[32] stack array caps it at
   ~89 GFLOPS; a variable-bound tile loop spills the same way, hence
   one generated function per (NT, RT)). RT<4 splits each 4-row group
   into sub-tiles — weights still stream once, activations re-read
   from L1. Sizes: NT=8/RT=4 for prefill chunks (measured best there),
   RT=2 for odd small NT (speculation batches), RT=4 for NT<=4. */
#define DEF_Q4_TILE(NT, RT) \
static void tile_q4_##NT##_##RT(const uint8_t *W, const float *S, const int8_t *qx, \
                         const float *qs, const int32_t *qsum, int64_t nb, \
                         int64_t ng, uint32_t tb, float *y, int64_t nrow) { \
    _Pragma("omp parallel for schedule(static) if(ng >= 128)") \
    for (int64_t g = 0; g < ng; g++) { \
        const uint8_t *wg = W + (size_t)g * nb * BOOD_GROUP * 18; \
        const float *sg = S + (size_t)g * nb * BOOD_GROUP; \
        for (int rb = 0; rb < BOOD_GROUP; rb += RT) { \
            __m256 acc[RT][NT]; float corr[RT][NT]; \
            for (int r = 0; r < RT; r++) \
                for (int t = 0; t < NT; t++) { acc[r][t] = _mm256_setzero_ps(); corr[r][t] = 0.0f; } \
            for (int64_t b = 0; b < nb; b++) { \
                const uint8_t *wb = wg + (size_t)b * BOOD_GROUP * 18; \
                const float *sb = sg + (size_t)b * BOOD_GROUP; \
                __m256i qxv[NT]; \
                for (int t = 0; t < NT; t++) \
                    qxv[t] = _mm256_loadu_si256((const __m256i *)(qx + ((size_t)(tb + t) * nb + b) * 32)); \
                for (int r = 0; r < RT; r++) { \
                    q4wp_t wp = q4_prep(wb + (rb + r) * 18 + 2); \
                    float dw = sb[rb + r]; \
                    for (int t = 0; t < NT; t++) { \
                        size_t tok = (size_t)(tb + t) * (size_t)nb + (size_t)b; \
                        __m256i dv = q4_dot(wp, qxv[t], qx + tok * 32); \
                        float sc = dw * qs[tok]; \
                        acc[r][t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r][t]); \
                        corr[r][t] -= sc * GRP_CORR_Q4_0 * (float)qsum[tok]; \
                    } \
                } \
            } \
            for (int r = 0; r < RT; r++) \
                for (int t = 0; t < NT; t++) \
                    y[(size_t)(tb + t) * (size_t)nrow + g * BOOD_GROUP + rb + r] = \
                        hsum256(acc[r][t]) + corr[r][t]; \
        } \
    } \
}
DEF_Q4_TILE(1, 4)
DEF_Q4_TILE(2, 4)
DEF_Q4_TILE(3, 2)
DEF_Q4_TILE(4, 4)
DEF_Q4_TILE(5, 2)
DEF_Q4_TILE(6, 2)
DEF_Q4_TILE(7, 1)
DEF_Q4_TILE(8, 4)

static void matmat_q4_0_grouped_q(const bood_tensor_t *w, const int8_t *qx,
                                  const float *qs, const int32_t *qsum,
                                  int64_t nb, float *y, uint32_t ntok,
                                  int64_t nrow) {
    int64_t ng = nrow / BOOD_GROUP;
    const uint8_t *W = (const uint8_t *)w->packed;
    const float *S = w->packed_sc;
    /* single pass per <=8-token tile: exact-size tile for the tail so
       a small speculation batch streams each weight once */
    uint32_t tb = 0;
    while (tb < ntok) {
        uint32_t rem = ntok - tb;
        if (rem >= 8) { tile_q4_8_4(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); tb += 8; continue; }
        switch (rem) {
        case 7: tile_q4_7_1(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        case 6: tile_q4_6_2(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        case 5: tile_q4_5_2(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        case 4: tile_q4_4_4(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        case 3: tile_q4_3_2(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        case 2: tile_q4_2_4(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        default: tile_q4_1_4(W, S, qx, qs, qsum, nb, ng, tb, y, nrow); break;
        }
        break;
    }
}

static void matmat_q4_0_grouped(const bood_tensor_t *w, const float *x, float *y,
                                uint32_t ntok, int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    matmat_q4_0_grouped_q(w, qx, qs, qsum, nb, y, ntok, nrow);
}


static void matmat_q8_0_grouped_q(const bood_tensor_t *w, const int8_t *qx,
                                  const float *qs, const int32_t *qsum,
                                  int64_t nb, float *y, uint32_t full,
                                  int64_t nrow) {
    if (full) {
        int64_t ng = nrow / BOOD_GROUP;
        const uint8_t *W = (const uint8_t *)w->packed;
        #pragma omp parallel for schedule(static) if(ng >= 128)
        for (int64_t g = 0; g < ng; g++) {
            const uint8_t *wg = W + (size_t)g * nb * BOOD_GROUP * 34;
            for (uint32_t tb = 0; tb < full; tb += 8) {
                __m256 acc[BOOD_GROUP][8]; float corr[BOOD_GROUP][8];
                for (int r = 0; r < BOOD_GROUP; r++)
                    for (int t = 0; t < 8; t++) { acc[r][t] = _mm256_setzero_ps(); corr[r][t] = 0.0f; }
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t *wb = wg + (size_t)b * BOOD_GROUP * 34;
                    __m256i qxv[8];
                    for (int t = 0; t < 8; t++)
                        qxv[t] = _mm256_loadu_si256((const __m256i *)(qx + ((size_t)(tb + t) * nb + b) * 32));
                    for (int r = 0; r < BOOD_GROUP; r++) {
                        const uint8_t *qw = wb + r * 34 + 2;
                        float dw = rd_f16(wb + r * 34);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
                        __m256i wp = prep_q8_vnni256((const int8_t *)qw);
                        for (int t = 0; t < 8; t++) {
                            size_t tok = (size_t)(tb + t) * (size_t)nb + (size_t)b;
                            __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wp, qxv[t]);
                            float sc = dw * qs[tok];
                            acc[r][t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r][t]);
                            corr[r][t] -= sc * GRP_CORR_Q8_0 * (float)qsum[tok];
                        }
#else
                        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qw));
                        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qw + 16)));
                        for (int t = 0; t < 8; t++) {
                            size_t tok = (size_t)(tb + t) * (size_t)nb + (size_t)b;
                            __m256i dv = dotvec_epi16_avx2(w0, w1, qx + tok * 32);
                            float sc = dw * qs[tok];
                            acc[r][t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc[r][t]);
                            corr[r][t] -= sc * GRP_CORR_Q8_0 * (float)qsum[tok];
                        }
#endif
                    }
                }
                for (int r = 0; r < BOOD_GROUP; r++)
                    for (int t = 0; t < 8; t++)
                        y[(size_t)(tb + t) * (size_t)nrow + g * BOOD_GROUP + r] =
                            hsum256(acc[r][t]) + corr[r][t];
            }
        }
    }
}

static void matmat_q8_0_grouped(const bood_tensor_t *w, const float *x, float *y,
                                uint32_t ntok, int64_t nrow, int64_t ncol) {
    uint32_t full = ntok & ~7u;
    if (full) {
        int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
        quantize_act_batch(x, ncol, full, &qx, &qs, &qsum, &nb);
        matmat_q8_0_grouped_q(w, qx, qs, qsum, nb, y, full, nrow);
    }
    if (full < ntok)
        matmat_q8_0(w, x + (size_t)full * (size_t)ncol,
                    y + (size_t)full * (size_t)nrow, ntok - full, nrow, ncol);
}
#endif /* __AVX2__ */

/* Build the grouped layout for every eligible 2D Q4_0/Q8_0 tensor.
   Failure (OOM) leaves the tensor unpacked — kernels fall back. */
void bood_pack_grouped(bood_model_t *m) {
#if defined(__AVX2__)
    const char *e = getenv("BOOD_NO_PACK");
    if (e && atoi(e) != 0) return;
    if (!m || !m->tensors) return;
    for (uint32_t ti = 0; ti < m->n_tensors; ti++) {
        bood_tensor_t *t = &m->tensors[ti];
        if (t->n_dims != 2) continue; /* 3D expert stacks stay unpacked */
        if (t->type != BOOD_GGML_Q4_0 && t->type != BOOD_GGML_Q8_0) continue;
        int64_t ncol = (int64_t)t->dims[0], nrow = (int64_t)t->dims[1];
        if (ncol % 32 != 0 || nrow % BOOD_GROUP != 0 || nrow < BOOD_GROUP) continue;
        int64_t nb = ncol / 32, ng = nrow / BOOD_GROUP;
        int bpb = (t->type == BOOD_GGML_Q4_0) ? 18 : 34;
        uint8_t *packed = (uint8_t *)malloc((size_t)ng * nb * BOOD_GROUP * bpb);
        float *psc = NULL;
        if (t->type == BOOD_GGML_Q4_0)
            psc = (float *)malloc((size_t)ng * nb * BOOD_GROUP * sizeof(float));
        if (!packed || (t->type == BOOD_GGML_Q4_0 && !psc)) {
            free(packed); free(psc);
            continue;
        }
        const uint8_t *W = (const uint8_t *)t->data;
        for (int64_t g = 0; g < ng; g++) {
            for (int64_t b = 0; b < nb; b++) {
                for (int r = 0; r < BOOD_GROUP; r++) {
                    const uint8_t *src = W + ((size_t)(g * BOOD_GROUP + r) * nb + b) * bpb;
                    memcpy(packed + (((size_t)g * nb + b) * BOOD_GROUP + r) * bpb,
                           src, bpb);
                    if (psc) psc[((size_t)g * nb + b) * BOOD_GROUP + r] = rd_f16(src);
                }
            }
        }
        t->packed = packed;
        t->packed_sc = psc;
    }
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    /* GEMM repack: expand to biased u8, interleave by 16 rows (see
       bood_tensor_t). Independent of the grouped pack above; OOM or
       non-eligible shapes leave packed_g NULL (fallback kernels). */
    for (uint32_t ti = 0; ti < m->n_tensors; ti++) {
        bood_tensor_t *t = &m->tensors[ti];
        if (t->n_dims != 2) continue;
        if (t->type != BOOD_GGML_Q4_0 && t->type != BOOD_GGML_Q8_0) continue;
        int64_t ncol = (int64_t)t->dims[0], nrow = (int64_t)t->dims[1];
        if (ncol % 32 != 0 || nrow % 16 != 0 || nrow < 16) continue;
        int64_t nb = ncol / 32, ng = nrow / 16;
        int bpb = (t->type == BOOD_GGML_Q4_0) ? 18 : 34;
        uint8_t *pg = (uint8_t *)malloc((size_t)ng * nb * 512);
        float *pgs = (float *)malloc((size_t)ng * nb * 16 * sizeof(float));
        if (!pg || !pgs) { free(pg); free(pgs); continue; }
        const uint8_t *W = (const uint8_t *)t->data;
        int isq4 = (t->type == BOOD_GGML_Q4_0);
        #pragma omp parallel for schedule(static) if(ng >= 64)
        for (int64_t g = 0; g < ng; g++) {
            for (int64_t b = 0; b < nb; b++) {
                float *dstS = pgs + ((size_t)g * nb + b) * 16;
                uint8_t *dstW = pg + ((size_t)g * nb + b) * 512;
                for (int r = 0; r < 16; r++) {
                    const uint8_t *srow = W + ((size_t)(g * 16 + r) * nb + b) * bpb;
                    dstS[r] = rd_f16(srow);
                    const uint8_t *qb = srow + 2;
                    if (isq4) {
                        /* Q4_0 nibbles: elems 0..15 are the low nibbles
                           of the 16 bytes, elems 16..31 the high nibbles */
                        for (int c = 0; c < 8; c++)
                            for (int j = 0; j < 4; j++) {
                                int e = c * 4 + j;
                                dstW[c * 64 + r * 4 + j] = (e < 16)
                                    ? (uint8_t)(qb[e] & 15)
                                    : (uint8_t)(qb[e - 16] >> 4);
                            }
                    } else {
                        for (int c = 0; c < 8; c++)
                            for (int j = 0; j < 4; j++)
                                dstW[c * 64 + r * 4 + j] = (uint8_t)(qb[c * 4 + j] ^ 0x80);
                    }
                }
            }
        }
        t->packed_g = pg;
        t->packed_gs = pgs;
    }
#endif /* __AVX512F__ && __AVX512VNNI__ */
#else
    (void)m;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
/* GEMM kernel over the packed_g layout: 16 weight rows x 8 tokens.
   One dpbusd512 accumulates 16 rows' dots for one token (lanes = rows,
   weights biased u8, activations s8); scales apply once per
   (token, block) as single zmm ops, and the bias correction
   -C*qs*qsum*dw folds in with the same dw vector via fnmadd.
   ntok8 multiple of 8, nrow multiple of 16. */
static void matmat_gemm16_q(const bood_tensor_t *w, const int8_t *qx,
                            const float *qs, const int32_t *qsum, int64_t nb,
                            float *y, uint32_t ntok8, int64_t nrow, float corrC) {
    const uint8_t *W = (const uint8_t *)w->packed_g;
    const float *S = w->packed_gs;
    const int32_t *qx32 = (const int32_t *)qx;
    int64_t ng = nrow / 16;
    for (uint32_t tb = 0; tb < ntok8; tb += 8) {
        #pragma omp parallel for schedule(static) if(ng >= 64)
        for (int64_t g = 0; g < ng; g++) {
            const uint8_t *wg = W + (size_t)g * nb * 8 * 64;
            const float *sg = S + (size_t)g * nb * 16;
            __m512 acc[8];
            for (int t = 0; t < 8; t++) acc[t] = _mm512_setzero_ps();
            for (int64_t b = 0; b < nb; b++) {
                const uint8_t *wb = wg + (size_t)b * 8 * 64;
                if (b + 1 < nb) {
                    const uint8_t *wn = wb + 8 * 64;
                    for (int c = 0; c < 8; c += 2)
                        _mm_prefetch((const char *)(wn + c * 64), _MM_HINT_T0);
                }
                __m512i iacc[8];
                for (int t = 0; t < 8; t++) iacc[t] = _mm512_setzero_si512();
                #pragma GCC unroll 8
                for (int c = 0; c < 8; c++) {
                    __m512i wc = _mm512_loadu_si512(wb + (size_t)c * 64);
                    for (int t = 0; t < 8; t++) {
                        __m512i ab = _mm512_set1_epi32(
                            qx32[(((size_t)(tb + t) * nb) + b) * 8 + c]);
                        iacc[t] = _mm512_dpbusd_epi32(iacc[t], wc, ab);
                    }
                }
                __m512 dwv = _mm512_loadu_ps(sg + (size_t)b * 16);
                for (int t = 0; t < 8; t++) {
                    size_t tok = (size_t)(tb + t) * (size_t)nb + (size_t)b;
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[t]),
                        _mm512_mul_ps(dwv, _mm512_set1_ps(qs[tok])), acc[t]);
                    acc[t] = _mm512_fnmadd_ps(dwv,
                        _mm512_set1_ps(corrC * qs[tok] * (float)qsum[tok]), acc[t]);
                }
            }
            for (int t = 0; t < 8; t++)
                _mm512_storeu_ps(y + (size_t)(tb + t) * (size_t)nrow + (size_t)g * 16,
                                 acc[t]);
        }
    }
}
#endif /* __AVX512F__ && __AVX512VNNI__ */

void bood_matmat(const bood_tensor_t *w, const float *x, float *y,
                 uint32_t ntok) {
    if (ntok == 0 || !w || !x || !y) return;
    if (ntok == 1) { bood_matvec(w, x, y); return; }
    int64_t ncol = (int64_t)w->dims[0];
    int64_t nrow = (int64_t)w->dims[1];
    int batched = (ncol % 32 == 0 &&
                   (w->type == BOOD_GGML_Q8_0 || w->type == BOOD_GGML_Q4_0 ||
                    w->type == BOOD_GGML_Q4_1 || w->type == BOOD_GGML_Q5_0 ||
                    w->type == BOOD_GGML_Q5_1)) ||
                  (ncol % 256 == 0 &&
                   (w->type == BOOD_GGML_Q4_K || w->type == BOOD_GGML_Q5_K ||
                    w->type == BOOD_GGML_Q6_K))
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
                  || (ncol % 256 == 0 &&
                      (w->type == BOOD_GGML_Q2_K || w->type == BOOD_GGML_Q3_K) &&
                      bood_isa_level() >= 3)
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
                  || (ncol % 256 == 0 &&
                      (w->type == BOOD_GGML_Q2_K || w->type == BOOD_GGML_Q3_K) &&
                      bood_isa_level() >= 2)
#endif
#if defined(__AVX2__)
                  || (ncol % 256 == 0 &&
                      (w->type == BOOD_GGML_Q2_K || w->type == BOOD_GGML_Q3_K) &&
                      bood_isa_level() >= 1)
#endif
                  ;
    if (batched) {
        /* chunk internally so the per-chunk activation buffers and the
           acc[] arrays in the kernels stay bounded for any ntok */
        for (uint32_t off = 0; off < ntok; off += BOOD_PREFILL_CHUNK) {
            uint32_t chunk = ntok - off < (uint32_t)BOOD_PREFILL_CHUNK
                                 ? ntok - off : (uint32_t)BOOD_PREFILL_CHUNK;
            const float *xc = x + (size_t)off * (size_t)ncol;
            float *yc = y + (size_t)off * (size_t)nrow;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            if (w->packed_g && chunk >= 8 &&
                (w->type == BOOD_GGML_Q4_0 || w->type == BOOD_GGML_Q8_0)) {
                int8_t *aqx; float *aqs; int32_t *aqsum; int64_t anb;
                quantize_act_batch(xc, ncol, chunk, &aqx, &aqs, &aqsum, &anb);
                bood_matmat_preq(w, aqx, aqs, aqsum, anb, xc, yc, chunk);
                continue;
            }
#endif
            switch (w->type) {
#if defined(__AVX2__)
            case BOOD_GGML_Q8_0:
                if (w->packed) matmat_q8_0_grouped(w, xc, yc, chunk, nrow, ncol);
                else matmat_q8_0(w, xc, yc, chunk, nrow, ncol);
                break;
            case BOOD_GGML_Q4_0:
                if (w->packed) matmat_q4_0_grouped(w, xc, yc, chunk, nrow, ncol);
                else matmat_q4_0(w, xc, yc, chunk, nrow, ncol);
                break;
#else
            case BOOD_GGML_Q8_0: matmat_q8_0(w, xc, yc, chunk, nrow, ncol); break;
            case BOOD_GGML_Q4_0: matmat_q4_0(w, xc, yc, chunk, nrow, ncol); break;
#endif
            case BOOD_GGML_Q4_1: matmat_q4_1(w, xc, yc, chunk, nrow, ncol); break;
            case BOOD_GGML_Q5_0: matmat_q5_0(w, xc, yc, chunk, nrow, ncol); break;
            case BOOD_GGML_Q5_1: matmat_q5_1(w, xc, yc, chunk, nrow, ncol); break;
            case BOOD_GGML_Q4_K: matmat_q4_k(w, xc, yc, chunk, nrow, ncol); break;
            case BOOD_GGML_Q5_K: matmat_q5_k(w, xc, yc, chunk, nrow, ncol); break;
#if defined(__AVX2__)
            case BOOD_GGML_Q2_K: {
                int sel = bood_kernel_prefill(BOOD_GGML_Q2_K);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
                if (sel >= BK_VNNI) { matmat_q2_k_vnni(w, xc, yc, chunk, nrow, ncol); break; }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
                if (sel == BK_BW) { matmat_q2_k_bw(w, xc, yc, chunk, nrow, ncol); break; }
#endif
                if (sel == BK_AVX2) { matmat_q2_k_avx2t4(w, xc, yc, chunk, nrow, ncol); break; }
                /* sel==scalar unreachable here: the batched gate above
                   already required isa>=1, i.e. a non-empty candidate set */
                break;
            }
            case BOOD_GGML_Q3_K: {
                int sel = bood_kernel_prefill(BOOD_GGML_Q3_K);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
                if (sel >= BK_VNNI) { matmat_q3_k_vnni(w, xc, yc, chunk, nrow, ncol); break; }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
                if (sel == BK_BW) { matmat_q3_k_bw(w, xc, yc, chunk, nrow, ncol); break; }
#endif
                if (sel == BK_AVX2) { matmat_q3_k_avx2t4(w, xc, yc, chunk, nrow, ncol); break; }
                break; /* sel==scalar: unreachable, see Q2_K case */
            }
#endif
            default:             matmat_q6_k(w, xc, yc, chunk, nrow, ncol); break;
            }
        }
        return;
    }
    /* Other types (F32/F16/Q2_K/Q3_K/IQ...): panel GEMM. Dequantize
       each weight row once per chunk into a per-thread float panel
       and apply it to every token while it is hot — weights stream
       once per chunk instead of once per token. (The old per-token
       fallback re-read/re-dequantized them ntok times: Q2_K pp768
       measured 3.8 tok/s on the 4B-shape fixture before this.) */
    {
        int nthr = 1;
#if defined(_OPENMP)
        nthr = omp_get_max_threads();
#endif
        float *panel = (float *)malloc((size_t)nthr * (size_t)ncol *
                                       sizeof(float));
        if (!panel) { /* OOM: per-token fallback */
            for (uint32_t t = 0; t < ntok; t++)
                bood_matvec(w, x + (size_t)t * (size_t)ncol,
                            y + (size_t)t * (size_t)nrow);
            return;
        }
        #pragma omp parallel if(nrow >= 64)
        {
            int tid = 0;
#if defined(_OPENMP)
            tid = omp_get_thread_num();
#endif
            float *rowbuf = panel + (size_t)tid * (size_t)ncol;
            #pragma omp for schedule(static)
            for (int64_t r = 0; r < nrow; r++) {
                bood_dequant_row(w, (uint64_t)r, rowbuf, (uint64_t)ncol);
                for (uint32_t t = 0; t < ntok; t++) {
                    const float *xt = x + (size_t)t * (size_t)ncol;
                    float s;
#if defined(__AVX2__) && defined(__FMA__)
                    __m256 acc = _mm256_setzero_ps();
                    int64_t v = 0;
                    for (; v + 8 <= ncol; v += 8)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(rowbuf + v),
                                              _mm256_loadu_ps(xt + v), acc);
                    s = hsum256(acc);
                    for (; v < ncol; v++) s += rowbuf[v] * xt[v];
#else
                    s = 0.0f;
                    for (int64_t v = 0; v < ncol; v++) s += rowbuf[v] * xt[v];
#endif
                    y[(size_t)t * (size_t)nrow + (size_t)r] = s;
                }
            }
        }
        free(panel);
    }
}

/* Matmat on pre-quantized activations (bood_quantize_act_batch with
   this tensor's row length). Uses the grouped kernels when packed;
   otherwise falls back to bood_matmat (which re-quantizes). */
void bood_matmat_preq(const bood_tensor_t *w, const int8_t *qx,
                      const float *qs, const int32_t *qsum, int64_t nb,
                      const float *x, float *y, uint32_t ntok) {
    if (!w || !y || ntok == 0) return;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    {
        int64_t nrow = (int64_t)w->dims[1];
        if (w->packed_g && ntok >= 8 && nrow % 16 == 0 &&
            (w->type == BOOD_GGML_Q4_0 || w->type == BOOD_GGML_Q8_0)) {
            float corrC = (w->type == BOOD_GGML_Q8_0) ? 128.0f : 8.0f;
            uint32_t full8 = ntok & ~7u;
            matmat_gemm16_q(w, qx, qs, qsum, nb, y, full8, nrow, corrC);
            if (full8 < ntok) {
                int tail_done = 0;
#if defined(__AVX2__)
                if (w->type == BOOD_GGML_Q4_0 && w->packed) {
                    matmat_q4_0_grouped_q(w, qx + (size_t)full8 * nb * 32,
                        qs + (size_t)full8 * nb, qsum + (size_t)full8 * nb, nb,
                        y + (size_t)full8 * (size_t)nrow, ntok - full8, nrow);
                    tail_done = 1;
                }
#endif
                if (!tail_done)
                    bood_matmat(w, x + (size_t)full8 * (size_t)(nb * 32),
                                y + (size_t)full8 * (size_t)nrow, ntok - full8);
            }
            return;
        }
    }
#endif
#if defined(__AVX2__)
    int64_t nrow = (int64_t)w->dims[1];
    if (w->packed && w->type == BOOD_GGML_Q4_0) {
        matmat_q4_0_grouped_q(w, qx, qs, qsum, nb, y, ntok, nrow);
        return;
    }
    if (w->packed && w->type == BOOD_GGML_Q8_0 && (ntok & 7u) == 0) {
        matmat_q8_0_grouped_q(w, qx, qs, qsum, nb, y, ntok, nrow);
        return;
    }
#endif
    bood_matmat(w, x, y, ntok);
}

void bood_matvec_expert(const bood_tensor_t *w, uint32_t expert,
                        const float *x, float *y) {
    if (!w || w->n_dims != 3 || expert >= w->dims[2]) return;
    int bs = bood_ggml_block_size(w->type);
    int ts = bood_ggml_type_size(w->type);
    if (bs <= 0 || ts <= 0) return;
    bood_tensor_t view = *w;
    size_t row_bytes = (size_t)(w->dims[0] / (uint64_t)bs) * (size_t)ts;
    view.data = (const uint8_t *)w->data +
                (size_t)expert * row_bytes * (size_t)w->dims[1];
    view.n_dims = 2;
    view.packed = NULL;     /* grouped layout is whole-tensor only */
    view.packed_sc = NULL;
    view.packed_g = NULL;
    view.packed_gs = NULL;
    bood_matvec(&view, x, y);
}

/* Batched expert-slab matmat ([ntok][ncol] -> [ntok][nrow]) for grouped
   MoE prefill: tokens routed to the same expert share one weight pass
   instead of one matvec per token. */
void bood_matmat_expert(const bood_tensor_t *w, uint32_t expert,
                        const float *x, float *y, uint32_t ntok) {
    if (!w || w->n_dims != 3 || expert >= w->dims[2] || !x || !y || !ntok)
        return;
    int bs = bood_ggml_block_size(w->type);
    int ts = bood_ggml_type_size(w->type);
    if (bs <= 0 || ts <= 0) return;
    bood_tensor_t view = *w;
    size_t row_bytes = (size_t)(w->dims[0] / (uint64_t)bs) * (size_t)ts;
    view.data = (const uint8_t *)w->data +
                (size_t)expert * row_bytes * (size_t)w->dims[1];
    view.n_dims = 2;
    view.packed = NULL;
    view.packed_sc = NULL;
    view.packed_g = NULL;
    view.packed_gs = NULL;
    bood_matmat(&view, x, y, ntok);
}

void bood_matvec(const bood_tensor_t *w, const float *x, float *y) {
    int64_t ncol = (int64_t)w->dims[0];
    int64_t nrow = (int64_t)w->dims[1];
    /* GPU backends will hook in here (see gpu/README.md): the CPU path
       below is the reference every other backend must match. */
    switch (w->type) {
    case BOOD_GGML_Q8_0:
        if (ncol % 32 == 0) {
#if defined(__AVX2__)
            if (w->packed) { matvec_q8_0_grouped(w, x, y, nrow, ncol); return; }
#endif
            matvec_q8_0(w, x, y, nrow, ncol); return;
        }
        break;
    case BOOD_GGML_Q4_0:
        if (ncol % 32 == 0) {
#if defined(__AVX2__)
            if (w->packed) { matvec_q4_0_grouped(w, x, y, nrow, ncol); return; }
#endif
            matvec_q4_0(w, x, y, nrow, ncol); return;
        }
        break;
    case BOOD_GGML_Q4_1:
        if (ncol % 32 == 0) { matvec_q4_1(w, x, y, nrow, ncol); return; }
        break;
    case BOOD_GGML_Q5_0:
        if (ncol % 32 == 0) { matvec_q5_0(w, x, y, nrow, ncol); return; }
        break;
    case BOOD_GGML_Q5_1:
        if (ncol % 32 == 0) { matvec_q5_1(w, x, y, nrow, ncol); return; }
        break;
    case BOOD_GGML_Q4_K:
        if (ncol % 256 == 0) { matvec_q4_k(w, x, y, nrow, ncol); return; }
        break;
    case BOOD_GGML_Q5_K:
        if (ncol % 256 == 0) { matvec_q5_k(w, x, y, nrow, ncol); return; }
        break;
    case BOOD_GGML_Q6_K:
        if (ncol % 256 == 0) { matvec_q6_k(w, x, y, nrow, ncol); return; }
        break;
#if defined(__AVX2__)
    case BOOD_GGML_Q2_K:
        if (ncol % 256 == 0) {
            int sel = bood_kernel_decode(BOOD_GGML_Q2_K);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
            if (sel >= BK_VNNI) { matvec_q2_k_vnni(w, x, y, nrow, ncol); return; }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if (sel == BK_BW) { matvec_q2_k_bw(w, x, y, nrow, ncol); return; }
#endif
            if (sel == BK_AVX2) { matvec_q2_k_avx2(w, x, y, nrow, ncol); return; }
            break; /* scalar selection: fall through to matvec_scalar */
        }
        break;
    case BOOD_GGML_Q3_K:
        if (ncol % 256 == 0) {
            int sel = bood_kernel_decode(BOOD_GGML_Q3_K);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
            if (sel >= BK_VNNI) { matvec_q3_k_vnni(w, x, y, nrow, ncol); return; }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if (sel == BK_BW) { matvec_q3_k_bw(w, x, y, nrow, ncol); return; }
#endif
            if (sel == BK_AVX2) { matvec_q3_k_avx2(w, x, y, nrow, ncol); return; }
            break; /* scalar selection: fall through to matvec_scalar */
        }
        break;
#endif
#if defined(__AVX2__) && defined(__FMA__)
    case BOOD_GGML_F32:
        matvec_f32_avx(w, x, y, nrow, ncol); return;
#if defined(__F16C__)
    case BOOD_GGML_F16:
        matvec_f16_avx(w, x, y, nrow, ncol); return;
#endif
    case BOOD_GGML_BF16:
        matvec_bf16_avx(w, x, y, nrow, ncol); return;
#endif
    default: break;
    }
    matvec_scalar(w, x, y, nrow, ncol);
}
