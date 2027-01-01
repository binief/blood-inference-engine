/* Quantized matvec kernels: the hot path of inference.
 *
 * Decode is memory-bandwidth bound: every token streams (almost) every
 * weight once. So the win comes from (a) reading few bytes per weight
 * (Q4_0 = 0.56 B/param, Q8_0 = 1.06 B/param), (b) never materializing
 * dequantized weights, and (c) integer dot products against a once-
 * quantized activation vector.
 *
 * Fast paths: Q8_0 and Q4_0 with AVX2 intrinsics, plus AVX-512-VNNI
 * (vpdpbusd) variants when the CPU/build has them, F32/F16 with
 * AVX2+FMA. Everything else (Q4_1/Q5_0/Q5_1, or any type on a pre-AVX2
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

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) || defined(__F16C__) || defined(__AVX512VNNI__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

/* block size / bytes per block for each ggml type we can at least size */
int bood_ggml_block_size(uint32_t type) {
    switch (type) {
    case BOOD_GGML_F32: case BOOD_GGML_F16: case 30 /*BF16*/: return 1;
    case BOOD_GGML_Q4_0: case BOOD_GGML_Q4_1:
    case BOOD_GGML_Q5_0: case BOOD_GGML_Q5_1:
    case BOOD_GGML_Q8_0: case 9 /*Q8_1*/: return 32;
    case 10 /*Q2_K*/: return 256;
    case 11 /*Q3_K*/: return 256;
    case BOOD_GGML_Q4_K: return 256;
    case 13 /*Q5_K*/: return 256;
    case BOOD_GGML_Q6_K: return 256;
    default: return 0;
    }
}
int bood_ggml_type_size(uint32_t type) {
    switch (type) {
    case BOOD_GGML_F32: return 4;
    case BOOD_GGML_F16: case 30: return 2;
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
    default: return 0;
    }
}
bool bood_ggml_supported(uint32_t type) {
    switch (type) {
    case BOOD_GGML_F32: case BOOD_GGML_F16:
    case BOOD_GGML_Q4_0: case BOOD_GGML_Q4_1:
    case BOOD_GGML_Q5_0: case BOOD_GGML_Q5_1:
    case BOOD_GGML_Q8_0:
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
        } else { /* subnormal: normalize (rare for scales) */
            int e = -15;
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
    int64_t nb = (n + 31) / 32;
    size_t total = (size_t)ntok * (size_t)nb;
    if (total > tls_bcap_blocks) {
        free(tls_bqx); free(tls_bqs); free(tls_bqsum);
        tls_bqx = (int8_t *)malloc(total * 32);
        tls_bqs = (float *)malloc(total * sizeof(float));
        tls_bqsum = (int32_t *)malloc(total * sizeof(int32_t));
        tls_bcap_blocks = total;
    }
    for (uint32_t t = 0; t < ntok; t++) {
        const float *xt = x + (size_t)t * (size_t)n;
        int8_t *qxt = tls_bqx + (size_t)t * (size_t)nb * 32;
        float *qst = tls_bqs + (size_t)t * (size_t)nb;
        int32_t *qsumt = tls_bqsum + (size_t)t * (size_t)nb;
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
        /* NOTE: rowbuf is per-thread (TLS), safe under OpenMP */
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

/* int32 dot of 32 int8 pairs (signed x signed) */
static inline int32_t dot8x32_avx2(const int8_t *a, const int8_t *b) {
    __m128i a0 = _mm_loadu_si128((const __m128i *)a);
    __m128i b0 = _mm_loadu_si128((const __m128i *)b);
    __m128i a1 = _mm_loadu_si128((const __m128i *)(a + 16));
    __m128i b1 = _mm_loadu_si128((const __m128i *)(b + 16));
    __m256i s = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0));
    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1),
                                              _mm256_cvtepi8_epi16(b1)));
    return hsum256i(s);
}

/* dot of Q4_0 nibbles (values 0..15, bias -8) against int8 activations */
static inline int32_t dot_q4_0_avx2(const uint8_t *qw, const int8_t *qx) {
    __m256i bytes = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qw));
    __m256i lo = _mm256_sub_epi16(_mm256_and_si256(bytes, _mm256_set1_epi16(0x0f)),
                                  _mm256_set1_epi16(8));
    __m256i hi = _mm256_sub_epi16(
        _mm256_and_si256(_mm256_srli_epi16(bytes, 4), _mm256_set1_epi16(0x0f)),
        _mm256_set1_epi16(8));
    __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)qx));
    __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(qx + 16)));
    __m256i s = _mm256_madd_epi16(lo, x0);
    s = _mm256_add_epi32(s, _mm256_madd_epi16(hi, x1));
    return hsum256i(s);
}
#endif /* __AVX2__ */

#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
/* AVX-512-VNNI dots (vpdpbusd: unsigned x signed bytes -> epi32).
   Results are exact integer dots, identical to the AVX2/scalar paths;
   the -K*sum(qx) correction (see quantize_one_block) accounts for the
   unsigned reinterpretation of the weights. */
static inline int32_t hsum512i(__m512i v) {
    __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(v),
                                 _mm512_extracti32x8_epi32(v, 1));
    return hsum256i(s);
}

/* int32 dot of 32 int8 pairs (signed x signed). The unsigned weight
   vector can be prepared once per weight block and reused for every
   token in a matmat chunk (see *_prepped variants). */
static inline __m512i prep_q8_vnni(const int8_t *a) {
    __m512i w = _mm512_inserti32x4(_mm512_setzero_si512(),
                                   _mm_loadu_si128((const __m128i *)a), 0);
    w = _mm512_inserti32x4(w, _mm_loadu_si128((const __m128i *)(a + 16)), 1);
    /* flip the sign bit: unsigned u = w + 128 */
    return _mm512_xor_si512(w, _mm512_set1_epi8((char)0x80));
}
static inline int32_t dot8x32_vnni_prepped(__m512i wu, const int8_t *b,
                                           int32_t sum_b) {
    __m512i x = _mm512_inserti32x4(_mm512_setzero_si512(),
                                   _mm_loadu_si128((const __m128i *)b), 0);
    x = _mm512_inserti32x4(x, _mm_loadu_si128((const __m128i *)(b + 16)), 1);
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, x);
    return hsum512i(acc) - 128 * sum_b;
}
static inline int32_t dot8x32_vnni(const int8_t *a, const int8_t *b,
                                   int32_t sum_b) {
    return dot8x32_vnni_prepped(prep_q8_vnni(a), b, sum_b);
}

/* dot of Q4_0 nibbles (unsigned 0..15, bias -8) against int8 activations.
   The 16 packed bytes are duplicated into both 128-bit lanes of a YMM;
   one lane is masked to the low nibbles, the other (shifted right 4,
   which is exact after the 0x0f mask) to the high nibbles, giving the
   byte order [lo0..lo15, hi0..hi15] that matches the activations. */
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
static inline int32_t dot_q4_0_vnni_prepped(__m256i wu, const int8_t *qx,
                                            int32_t sum_x) {
    __m256i x = _mm256_loadu_si256((const __m256i *)qx);
    __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, x);
    return hsum256i(acc) - 8 * sum_x;
}
static inline int32_t dot_q4_0_vnni(const uint8_t *qw, const int8_t *qx,
                                    int32_t sum_x) {
    return dot_q4_0_vnni_prepped(prep_q4_0_vnni(qw), qx, sum_x);
}
#endif /* AVX2 && AVX512-VNNI && AVX512VL */

static void matvec_q8_0(const bood_tensor_t *w, const float *x, float *y,
                        int64_t nrow, int64_t ncol) {
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 34;
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 34);
            const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
            int32_t d = dot8x32_vnni(qw, qx + b * 32, qsum[b]);
#elif defined(__AVX2__)
            int32_t d = dot8x32_avx2(qw, qx + b * 32);
#else
            int32_t d = 0;
            for (int i = 0; i < 32; i++) d += (int32_t)qw[i] * (int32_t)(qx + b * 32)[i];
#endif
            s += dw * qs[b] * (float)d;
        }
        y[r] = s;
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
        float s = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 18);
            const uint8_t *qw = wr + b * 18 + 2;
            const int8_t *qb = qx + b * 32;
#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
            int32_t d = dot_q4_0_vnni(qw, qb, qsum[b]);
#elif defined(__AVX2__)
            int32_t d = dot_q4_0_avx2(qw, qb);
#else
            int32_t d = 0;
            for (int i = 0; i < 16; i++) {
                d += ((int32_t)(qw[i] & 0x0f) - 8) * (int32_t)qb[i];
                d += ((int32_t)(qw[i] >> 4) - 8) * (int32_t)qb[i + 16];
            }
#endif
            s += dw * qs[b] * (float)d;
        }
        y[r] = s;
    }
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
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 34);
            const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m512i wprep = prep_q8_vnni(qw); /* unpack once per block */
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                const int8_t *qb = qx + ((size_t)t * (size_t)nb + (size_t)b) * 32;
#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
                int32_t d = dot8x32_vnni_prepped(wprep, qb, qsum[(size_t)t * (size_t)nb + (size_t)b]);
#elif defined(__AVX2__)
                int32_t d = dot8x32_avx2(qw, qb);
#else
                int32_t d = 0;
                for (int i = 0; i < 32; i++) d += (int32_t)qw[i] * (int32_t)qb[i];
#endif
                acc[t] += dw * qs[(size_t)t * (size_t)nb + (size_t)b] * (float)d;
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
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
        float acc[BOOD_PREFILL_CHUNK];
        for (uint32_t t = 0; t < ntok; t++) acc[t] = 0.0f;
        for (int64_t b = 0; b < nb; b++) {
            float dw = rd_f16(wr + b * 18);
            const uint8_t *qw = wr + b * 18 + 2;
#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
            __m256i wprep = prep_q4_0_vnni(qw); /* unpack once per block */
#endif
            for (uint32_t t = 0; t < ntok; t++) {
                const int8_t *qb = qx + ((size_t)t * (size_t)nb + (size_t)b) * 32;
#if defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
                int32_t d = dot_q4_0_vnni_prepped(wprep, qb, qsum[(size_t)t * (size_t)nb + (size_t)b]);
#elif defined(__AVX2__)
                int32_t d = dot_q4_0_avx2(qw, qb);
#else
                int32_t d = 0;
                for (int i = 0; i < 16; i++) {
                    d += ((int32_t)(qw[i] & 0x0f) - 8) * (int32_t)qb[i];
                    d += ((int32_t)(qw[i] >> 4) - 8) * (int32_t)qb[i + 16];
                }
#endif
                acc[t] += dw * qs[(size_t)t * (size_t)nb + (size_t)b] * (float)d;
            }
        }
        for (uint32_t t = 0; t < ntok; t++) y[(size_t)t * (size_t)nrow + (size_t)r] = acc[t];
    }
}

void bood_matmat(const bood_tensor_t *w, const float *x, float *y,
                 uint32_t ntok) {
    if (ntok == 0 || !w || !x || !y) return;
    if (ntok == 1) { bood_matvec(w, x, y); return; }
    int64_t ncol = (int64_t)w->dims[0];
    int64_t nrow = (int64_t)w->dims[1];
    if (ncol % 32 == 0 &&
        (w->type == BOOD_GGML_Q8_0 || w->type == BOOD_GGML_Q4_0)) {
        /* chunk internally so the per-chunk activation buffers and the
           acc[] arrays in the kernels stay bounded for any ntok */
        for (uint32_t off = 0; off < ntok; off += BOOD_PREFILL_CHUNK) {
            uint32_t chunk = ntok - off < (uint32_t)BOOD_PREFILL_CHUNK
                                 ? ntok - off : (uint32_t)BOOD_PREFILL_CHUNK;
            const float *xc = x + (size_t)off * (size_t)ncol;
            float *yc = y + (size_t)off * (size_t)nrow;
            if (w->type == BOOD_GGML_Q8_0)
                matmat_q8_0(w, xc, yc, chunk, nrow, ncol);
            else
                matmat_q4_0(w, xc, yc, chunk, nrow, ncol);
        }
        return;
    }
    /* Other types (F32/F16 vectorized matvecs, Q4_1/Q5_* scalar): run
       the per-token kernel. Correct, just no weight-block reuse; the
       quantized types above are the ones real GGUF deployments use. */
    for (uint32_t t = 0; t < ntok; t++)
        bood_matvec(w, x + (size_t)t * (size_t)ncol,
                    y + (size_t)t * (size_t)nrow);
}

void bood_matvec(const bood_tensor_t *w, const float *x, float *y) {
    int64_t ncol = (int64_t)w->dims[0];
    int64_t nrow = (int64_t)w->dims[1];
    /* GPU backends will hook in here (see gpu/README.md): the CPU path
       below is the reference every other backend must match. */
    switch (w->type) {
    case BOOD_GGML_Q8_0:
        if (ncol % 32 == 0) { matvec_q8_0(w, x, y, nrow, ncol); return; }
        break;
    case BOOD_GGML_Q4_0:
        if (ncol % 32 == 0) { matvec_q4_0(w, x, y, nrow, ncol); return; }
        break;
#if defined(__AVX2__) && defined(__FMA__)
    case BOOD_GGML_F32:
        matvec_f32_avx(w, x, y, nrow, ncol); return;
#if defined(__F16C__)
    case BOOD_GGML_F16:
        matvec_f16_avx(w, x, y, nrow, ncol); return;
#endif
#endif
    default: break;
    }
    matvec_scalar(w, x, y, nrow, ncol);
}
