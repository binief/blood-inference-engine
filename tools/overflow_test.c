/* Overflow/saturation test for the Q2_K/Q3_K integer-dot kernels.
 *
 * The VNNI path uses vpdpbusd (no saturation); the AVX-512BW and AVX2
 * paths use maddubs, whose i16 pair sums SATURATE. Saturation is
 * impossible for these operand ranges (unsigned weights <= 7 after
 * the Q3_K hm fold, activations clamped to [-127,127] by
 * quantize_q8k, so a pair sums to at most 1778 << 32767) — this test
 * proves it empirically at the extremes: maximum unsigned weights,
 * all-(-127) activations (max correction term), outlier activations,
 * and both hm extremes. Results are compared against a double
 * reference built from the shipped scalar dequantizer and the
 * (modeled) quantized activations; any saturation would deviate by
 * orders of magnitude more than the 1e-3 relative tolerance.
 *
 * Build like tools/kbench.c; run under each BOOD_ISA level:
 *   BOOD_ISA=avx2|avx512|vnni tools/overflow_test
 * (wired into `make test`). Exit status 0 = pass.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "src/quant.c"

static int failures = 0;

static void put_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

/* f16 bit patterns: 1.0, 0.5, 2.0, 1.5, 0.25 */
enum { F_1 = 0x3c00, F_05 = 0x3800, F_2 = 0x4000, F_15 = 0x3e00, F_025 = 0x3400 };

static void build_q2_row(uint8_t *out, int row) {
    /* block 0: scales 0xFF (A-coeff 15, B-coeff 15), qs all max (q=3) */
    memset(out, 0xff, 64 + 16);
    put_u16(out + 80, F_1);
    put_u16(out + 82, F_05);
    /* block 1: mixed scales/qs */
    uint8_t *b1 = out + 84;
    for (int i = 0; i < 16; i++) b1[i] = (uint8_t)(i & 1 ? 0xf0 : 0x0f);
    for (int i = 16; i < 80; i++) b1[i] = (uint8_t)(i & 1 ? 0xaa : 0x55);
    put_u16(b1 + 80, F_2);
    put_u16(b1 + 82, F_15);
    if (row == 1) { /* invert the 2-bit fields of block 0 */
        for (int i = 16; i < 80; i++) out[i] = (uint8_t)~out[i];
    } else if (row == 2) { /* zero scales block 0 (weights become -B) */
        memset(out, 0x00, 16);
        put_u16(out + 82, F_05);
    }
}

static void build_q3_row(uint8_t *out, int row) {
    /* block 0: hm all set (wu = q3|4 = 7), qs all set, scales 0xFF (sb=63) */
    memset(out, 0xff, 32 + 64 + 12);
    put_u16(out + 108, F_1);
    /* block 1: hm clear (wu = q3), scales 0x00 (sb=0, coeff -32) */
    uint8_t *b1 = out + 110;
    memset(b1, 0x00, 32);
    memset(b1 + 32, 0xff, 64);
    memset(b1 + 96, 0x00, 12);
    put_u16(b1 + 108, F_025);
    if (row == 1) {
        memset(out, 0x00, 32);       /* hm clear in block 0 */
        memset(b1, 0xff, 32);       /* hm set in block 1 */
        memset(b1 + 96, 0xff, 12);  /* sb=63 in block 1 */
    } else if (row == 2) {
        for (int i = 32; i < 96; i++) out[i] = (uint8_t)(i & 1 ? 0x55 : 0xaa);
        for (int i = 32; i < 96; i++) b1[i] = (uint8_t)(i & 2 ? 0xff : 0x00);
    }
}

/* activation patterns (ncol = 512) */
static void build_x(float *x, int tok) {
    switch (tok) {
    case 0: for (int i = 0; i < 512; i++) x[i] = -1000.0f; break; /* q=-127 */
    case 1: for (int i = 0; i < 512; i++) x[i] = (i & 1) ? 1000.0f : -1000.0f; break;
    case 2: for (int i = 0; i < 512; i++) x[i] = 1.0f; x[0] = 1.0e6f; break; /* outlier */
    case 3: for (int i = 0; i < 512; i++) x[i] = (float)(i - 256); break; /* ramp */
    default: for (int i = 0; i < 512; i++) x[i] = 1000.0f; break; /* q=+127 */
    }
}

/* Reference: dequantized weights (shipped scalar path) dotted in
   double with the activations AS THE KERNEL SEES THEM (quantized to
   bood_q8k_blk when the integer paths are compiled in). */
static double ref_dot(const bood_tensor_t *w, int64_t row, const float *x,
                      int64_t ncol, float *wrow, float *xhat) {
#if defined(__AVX2__)
    if (bood_isa_level() >= 1) {
        /* integer dispatch paths quantize activations (Q8_K blocks) */
        bood_q8k_blk *blks = (bood_q8k_blk *)malloc((size_t)(ncol / 256) * sizeof(bood_q8k_blk));
        quantize_q8k(x, ncol, blks);
        for (int64_t i = 0; i < ncol; i++)
            xhat[i] = blks[i / 256].d[(i % 256) / 16] * (float)blks[i / 256].qs[i % 256];
        free(blks);
    } else
#endif
    memcpy(xhat, x, (size_t)ncol * sizeof(float));
    bood_dequant_row(w, (uint64_t)row, wrow, (uint64_t)ncol);
    double s = 0.0;
    for (int64_t i = 0; i < ncol; i++) s += (double)wrow[i] * (double)xhat[i];
    return s;
}

static void check_one(const char *what, double got, double ref) {
    double denom = fabs(ref) > 1.0 ? fabs(ref) : 1.0;
    double rel = fabs(got - ref) / denom;
    if (rel > 1e-3) {
        printf("FAIL %s got=%.6f ref=%.6f rel=%.3g\n", what, got, ref, rel);
        failures++;
    }
}

static void run_type(const char *name, uint32_t type, int blockbytes) {
    const int64_t ncol = 512, nrow = 3;
    const uint32_t ntok = 5;
    uint8_t *data = (uint8_t *)malloc((size_t)nrow * 2 * (size_t)blockbytes);
    for (int r = 0; r < nrow; r++) {
        if (type == BOOD_GGML_Q2_K) build_q2_row(data + (size_t)r * 168, r);
        else build_q3_row(data + (size_t)r * 220, r);
    }
    bood_tensor_t tw;
    memset(&tw, 0, sizeof tw);
    tw.type = type;
    tw.dims[0] = ncol;
    tw.dims[1] = nrow;
    tw.data = data;
    float *X = (float *)malloc((size_t)ntok * (size_t)ncol * sizeof(float));
    float *Ymv = (float *)malloc((size_t)nrow * sizeof(float));
    float *Ymm = (float *)malloc((size_t)ntok * (size_t)nrow * sizeof(float));
    float *wrow = (float *)malloc((size_t)ncol * sizeof(float));
    float *xhat = (float *)malloc((size_t)ncol * sizeof(float));
    for (uint32_t t = 0; t < ntok; t++) build_x(X + (size_t)t * (size_t)ncol, (int)t);
    bood_matmat(&tw, X, Ymm, ntok);
    for (uint32_t t = 0; t < ntok; t++) {
        bood_matvec(&tw, X + (size_t)t * (size_t)ncol, Ymv);
        for (int64_t r = 0; r < nrow; r++) {
            double ref = ref_dot(&tw, r, X + (size_t)t * (size_t)ncol, ncol,
                                 wrow, xhat);
            char what[64];
            snprintf(what, sizeof what, "%s tok%u row%lld mv", name, t,
                     (long long)r);
            check_one(what, Ymv[r], ref);
            snprintf(what, sizeof what, "%s tok%u row%lld mm", name, t,
                     (long long)r);
            check_one(what, Ymm[(size_t)t * (size_t)nrow + (size_t)r], ref);
        }
    }
    free(data); free(X); free(Ymv); free(Ymm); free(wrow); free(xhat);
}

int main(void) {
    printf("overflow_test: ISA level %d\n", bood_isa_level());
    run_type("Q2_K", BOOD_GGML_Q2_K, 84);
    run_type("Q3_K", BOOD_GGML_Q3_K, 110);
    if (failures) {
        printf("overflow_test: %d FAILURES\n", failures);
        return 1;
    }
    printf("overflow_test: PASS\n");
    return 0;
}
