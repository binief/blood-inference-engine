/* Kernel harness: Q4_0 matvec/matmat prototypes vs the shipped kernels.
   Dev tool (not part of the build): it #includes src/quant.c to reach
   statics like quantize_act. Build:
     gcc -O3 -march=native -std=c11 -D_POSIX_C_SOURCE=200809L -fopenmp \
         -o /tmp/kbench tools/kbench.c src/gguf.c src/tokenizer.c -lm
   Run: /tmp/kbench MODEL.gguf   (needs a Q4_0 model with 2560-dim FFN
   tensors for the built-in shapes; correctness checks gate/down.)
   Prototypes that lost (2-row matvec, token-blocked matmat, 512-bit
   VNNI in kbench round 1) are kept for reference. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "src/quant.c"

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void fill_pat(float *x, int64_t n) {
    uint32_t s = 12345;
    for (int64_t i = 0; i < n; i++) {
        s = s * 2654435761u + 97u;
        x[i] = ((int)((s >> 9) % 2000) - 1000) / 700.0f;
    }
}
static double tensor_bytes(const bood_tensor_t *t) {
    return (double)t->dims[0] * (double)t->dims[1] * 18.0 / 32.0;
}

/* ---------- matvec variants (Q4_0) ---------- */

/* V5: current ymm loop + prefetch + correction vectorized in groups of 8. */
static void proto_mv_v5(const bood_tensor_t *w, const float *x, float *y, int pf, int rowpf) {
    int64_t ncol = (int64_t)w->dims[0], nrow = (int64_t)w->dims[1];
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 18;
        if (rowpf && r + 1 < nrow) {
            const uint8_t *nr = wr + nb * 18;
            for (int64_t off = 0; off < nb * 18; off += 64)
                _mm_prefetch((const char *)(nr + off), _MM_HINT_T0);
        }
        __m256 acc = _mm256_setzero_ps();
        __m256 corrv = _mm256_setzero_ps();
        float corr_tail = 0.0f;
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            float scs[8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                if (pf && bb + pf < nb) {
                    const uint8_t *pfp = wr + (bb + pf) * 18;
                    _mm_prefetch((const char *)pfp, _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)(pfp + 128), _MM_HINT_T0);
                }
                scs[i] = rd_f16(wr + bb * 18) * qs[bb];
                __m256i dv = dotvec_vnni256(prep_q4_0_vnni(wr + bb * 18 + 2), qx + bb * 32);
                acc = fmadd256_ps(_mm256_set1_ps(scs[i]), _mm256_cvtepi32_ps(dv), acc);
            }
            corrv = fmadd256_ps(_mm256_loadu_ps(scs),
                                _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))),
                                corrv);
        }
        for (; b < nb; b++) {
            float sc = rd_f16(wr + b * 18) * qs[b];
            __m256i dv = dotvec_vnni256(prep_q4_0_vnni(wr + b * 18 + 2), qx + b * 32);
            acc = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc);
            corr_tail -= sc * 8.0f * (float)qsum[b];
        }
        y[r] = hsum256(acc) - 8.0f * hsum256(corrv) + corr_tail;
    }
}

/* V6: 2 rows at a time (shared activation loads), V5 correction per row. */
static void proto_mv_v6(const bood_tensor_t *w, const float *x, float *y, int pf) {
    int64_t ncol = (int64_t)w->dims[0], nrow = (int64_t)w->dims[1];
    int8_t *qx; float *qs; int32_t *qsum;
    quantize_act(x, ncol, &qx, &qs, &qsum);
    int64_t nb = ncol / 32;
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r += 2) {
        const uint8_t *wr0 = W + r * nb * 18;
        const uint8_t *wr1 = wr0 + nb * 18;
        int64_t rows = (r + 1 < nrow) ? 2 : 1;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 cor0 = _mm256_setzero_ps(), cor1 = _mm256_setzero_ps();
        int64_t b = 0;
        for (; b + 8 <= nb; b += 8) {
            float sc0[8], sc1[8];
            for (int i = 0; i < 8; i++) {
                int64_t bb = b + i;
                if (pf && bb + pf < nb) {
                    const uint8_t *p0 = wr0 + (bb + pf) * 18;
                    const uint8_t *p1 = wr1 + (bb + pf) * 18;
                    _mm_prefetch((const char *)p0, _MM_HINT_T0);
                    _mm_prefetch((const char *)(p0 + 64), _MM_HINT_T0);
                    _mm_prefetch((const char *)p1, _MM_HINT_T0);
                    _mm_prefetch((const char *)(p1 + 64), _MM_HINT_T0);
                }
                sc0[i] = rd_f16(wr0 + bb * 18) * qs[bb];
                __m256i dv0 = dotvec_vnni256(prep_q4_0_vnni(wr0 + bb * 18 + 2), qx + bb * 32);
                acc0 = fmadd256_ps(_mm256_set1_ps(sc0[i]), _mm256_cvtepi32_ps(dv0), acc0);
                if (rows == 2) {
                    sc1[i] = rd_f16(wr1 + bb * 18) * qs[bb];
                    __m256i dv1 = dotvec_vnni256(prep_q4_0_vnni(wr1 + bb * 18 + 2), qx + bb * 32);
                    acc1 = fmadd256_ps(_mm256_set1_ps(sc1[i]), _mm256_cvtepi32_ps(dv1), acc1);
                }
            }
            cor0 = fmadd256_ps(_mm256_loadu_ps(sc0),
                               _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))), cor0);
            if (rows == 2)
                cor1 = fmadd256_ps(_mm256_loadu_ps(sc1),
                                   _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *)(qsum + b))), cor1);
        }
        float ct0 = 0.0f, ct1 = 0.0f;
        for (; b < nb; b++) {
            float sc = rd_f16(wr0 + b * 18) * qs[b];
            __m256i dv = dotvec_vnni256(prep_q4_0_vnni(wr0 + b * 18 + 2), qx + b * 32);
            acc0 = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), acc0);
            ct0 -= sc * 8.0f * (float)qsum[b];
            if (rows == 2) {
                float scb = rd_f16(wr1 + b * 18) * qs[b];
                __m256i dvb = dotvec_vnni256(prep_q4_0_vnni(wr1 + b * 18 + 2), qx + b * 32);
                acc1 = fmadd256_ps(_mm256_set1_ps(scb), _mm256_cvtepi32_ps(dvb), acc1);
                ct1 -= scb * 8.0f * (float)qsum[b];
            }
        }
        y[r] = hsum256(acc0) - 8.0f * hsum256(cor0) + ct0;
        if (rows == 2) y[r + 1] = hsum256(acc1) - 8.0f * hsum256(cor1) + ct1;
    }
}

typedef void (*mv_fn)(const bood_tensor_t *, const float *, float *, int);
static void mv_v0(const bood_tensor_t *w, const float *x, float *y, int pf) { (void)pf; bood_matvec(w, x, y); }
static void mv_v5(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v5(w, x, y, 16, 0); (void)pf; }
static void mv_v5np(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v5(w, x, y, 0, 0); (void)pf; }
static void mv_v5pf32(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v5(w, x, y, 32, 0); (void)pf; }
static void mv_v5pf64(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v5(w, x, y, 64, 0); (void)pf; }
static void mv_v5row(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v5(w, x, y, 16, 1); (void)pf; }
static void mv_v6(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v6(w, x, y, 16); (void)pf; }
static void mv_v6np(const bood_tensor_t *w, const float *x, float *y, int pf) { proto_mv_v6(w, x, y, 0); (void)pf; }

/* ---------- matmat variants (Q4_0) ---------- */
typedef void (*mm_fn)(const bood_tensor_t *, const float *, float *, uint32_t);

/* M1: 8-token register blocking (accv[8] in registers), single row. */
static void proto_mm_m1(const bood_tensor_t *w, const float *x, float *y, uint32_t ntok) {
    int64_t ncol = (int64_t)w->dims[0], nrow = (int64_t)w->dims[1];
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r++) {
        const uint8_t *wr = W + r * nb * 18;
        for (uint32_t tb = 0; tb < ntok; tb += 8) {
            uint32_t tc = ntok - tb < 8 ? ntok - tb : 8;
            __m256 accv[8]; float corr[8];
            for (uint32_t t = 0; t < tc; t++) { accv[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
            for (int64_t b = 0; b < nb; b++) {
                float dw = rd_f16(wr + b * 18);
                __m256i wp = prep_q4_0_vnni(wr + b * 18 + 2);
                for (uint32_t t = 0; t < tc; t++) {
                    size_t tok = (size_t)(tb + t) * (size_t)nb + (size_t)b;
                    __m256i dv = dotvec_vnni256(wp, qx + tok * 32);
                    float sc = dw * qs[tok];
                    accv[t] = fmadd256_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(dv), accv[t]);
                    corr[t] -= sc * 8.0f * (float)qsum[tok];
                }
            }
            for (uint32_t t = 0; t < tc; t++)
                y[(size_t)(tb + t) * (size_t)nrow + (size_t)r] = hsum256(accv[t]) + corr[t];
        }
    }
}

/* M2: 2 rows x 8 tokens register tile. */
static void proto_mm_m2(const bood_tensor_t *w, const float *x, float *y, uint32_t ntok) {
    int64_t ncol = (int64_t)w->dims[0], nrow = (int64_t)w->dims[1];
    int8_t *qx; float *qs; int32_t *qsum; int64_t nb;
    quantize_act_batch(x, ncol, ntok, &qx, &qs, &qsum, &nb);
    const uint8_t *W = (const uint8_t *)w->data;
    #pragma omp parallel for schedule(static) if(nrow >= 512)
    for (int64_t r = 0; r < nrow; r += 2) {
        int64_t rows = (r + 1 < nrow) ? 2 : 1;
        const uint8_t *wr0 = W + r * nb * 18;
        const uint8_t *wr1 = wr0 + nb * 18;
        for (uint32_t tb = 0; tb < ntok; tb += 8) {
            uint32_t tc = ntok - tb < 8 ? ntok - tb : 8;
            __m256 acc0[8], acc1[8]; float cor0[8], cor1[8];
            for (uint32_t t = 0; t < tc; t++) {
                acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps();
                cor0[t] = 0.0f; cor1[t] = 0.0f;
            }
            for (int64_t b = 0; b < nb; b++) {
                __m256i wp0 = prep_q4_0_vnni(wr0 + b * 18 + 2);
                float dw0 = rd_f16(wr0 + b * 18);
                __m256i wp1 = rows == 2 ? prep_q4_0_vnni(wr1 + b * 18 + 2) : _mm256_setzero_si256();
                float dw1 = rows == 2 ? rd_f16(wr1 + b * 18) : 0.0f;
                for (uint32_t t = 0; t < tc; t++) {
                    size_t tok = (size_t)(tb + t) * (size_t)nb + (size_t)b;
                    const int8_t *qb = qx + tok * 32;
                    float sc0 = dw0 * qs[tok];
                    __m256i dv0 = dotvec_vnni256(wp0, qb);
                    acc0[t] = fmadd256_ps(_mm256_set1_ps(sc0), _mm256_cvtepi32_ps(dv0), acc0[t]);
                    cor0[t] -= sc0 * 8.0f * (float)qsum[tok];
                    if (rows == 2) {
                        float sc1 = dw1 * qs[tok];
                        __m256i dv1 = dotvec_vnni256(wp1, qb);
                        acc1[t] = fmadd256_ps(_mm256_set1_ps(sc1), _mm256_cvtepi32_ps(dv1), acc1[t]);
                        cor1[t] -= sc1 * 8.0f * (float)qsum[tok];
                    }
                }
            }
            for (uint32_t t = 0; t < tc; t++) {
                y[(size_t)(tb + t) * (size_t)nrow + (size_t)r] = hsum256(acc0[t]) + cor0[t];
                if (rows == 2) y[(size_t)(tb + t) * (size_t)nrow + (size_t)(r + 1)] = hsum256(acc1[t]) + cor1[t];
            }
        }
    }
}

static void mm_v0(const bood_tensor_t *w, const float *x, float *y, uint32_t ntok) {
    bood_matmat(w, x, y, ntok);
}

/* ---------- drivers ---------- */
static void check_mv(const char *name, mv_fn fn, const bood_tensor_t *t,
                     const float *x, float *yref, float *y) {
    memset(y, 0, (size_t)t->dims[1] * sizeof(float));
    fn(t, x, y, 0);
    double mx = 0, num = 0, da = 0, db = 0;
    for (int64_t i = 0; i < t->dims[1]; i++) {
        double d = fabs((double)y[i] - yref[i]);
        if (d > mx) mx = d;
        num += (double)y[i] * yref[i]; da += (double)y[i] * y[i]; db += (double)yref[i] * yref[i];
    }
    printf("  mv %-8s maxdiff=%.3e cosine=%.9f\n", name, mx,
           num / (sqrt(da) * sqrt(db) + 1e-30));
}
static void check_mm(const char *name, mm_fn fn, const bood_tensor_t *t,
                     const float *x, float *yref, float *y, uint32_t ntok) {
    memset(y, 0, (size_t)ntok * (size_t)t->dims[1] * sizeof(float));
    fn(t, x, y, ntok);
    double mx = 0, num = 0, da = 0, db = 0;
    int64_t n = (int64_t)ntok * t->dims[1];
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)y[i] - yref[i]);
        if (d > mx) mx = d;
        num += (double)y[i] * yref[i]; da += (double)y[i] * y[i]; db += (double)yref[i] * yref[i];
    }
    printf("  mm %-8s maxdiff=%.3e cosine=%.9f\n", name, mx,
           num / (sqrt(da) * sqrt(db) + 1e-30));
}

typedef struct { const bood_tensor_t *t; const float *x; float *y; double bytes; } entry_t;

static double bench_mv_single(mv_fn fn, const bood_tensor_t *t, const float *x, float *y,
                              int reps, int trials) {
    double best = 1e300;
    for (int tr = 0; tr < trials; tr++) {
        double t0 = now_s();
        for (int i = 0; i < reps; i++) fn(t, x, y, 0);
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    return best / reps;
}
static double bench_mv_cycle(mv_fn fn, entry_t *e, int ne, int sweeps, int trials) {
    double total = 0;
    for (int i = 0; i < ne; i++) total += e[i].bytes;
    double best = 1e300;
    for (int tr = 0; tr < trials; tr++) {
        double t0 = now_s();
        for (int s = 0; s < sweeps; s++)
            for (int i = 0; i < ne; i++) fn(e[i].t, e[i].x, e[i].y, 0);
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    return total / (best / sweeps) / 1e9;
}
static double bench_mm_single(mm_fn fn, const bood_tensor_t *t, const float *x, float *y,
                              uint32_t ntok, int reps, int trials) {
    double best = 1e300;
    for (int tr = 0; tr < trials; tr++) {
        double t0 = now_s();
        for (int i = 0; i < reps; i++) fn(t, x, y, ntok);
        double dt = now_s() - t0;
        if (dt < best) best = dt;
    }
    return best / reps;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/tmp/qwen3-4bshape-q4_0.gguf";
    omp_set_num_threads(2);
    char err[256];
    bood_model_t *m = NULL;
    if (bood_model_load(path, &m, err, sizeof err) != 0) {
        fprintf(stderr, "load failed: %s\n", err); return 1;
    }
    const bood_tensor_t *gate = m->layers[0].ffn_gate;
    const bood_tensor_t *down = m->layers[0].ffn_down;

    float *x2560 = malloc(2560 * sizeof(float));
    float *x4096 = malloc(4096 * sizeof(float));
    float *x9728 = malloc(9728 * sizeof(float));
    float *y2560 = malloc(2560 * sizeof(float));
    float *y4096 = malloc(4096 * sizeof(float));
    float *y9728 = malloc(9728 * sizeof(float));
    float *yref = malloc(9728 * sizeof(float));
    fill_pat(x2560, 2560); fill_pat(x4096, 4096); fill_pat(x9728, 9728);
    float *X32 = malloc(32 * 2560 * sizeof(float));
    float *Y32 = malloc(32 * 9728 * sizeof(float));
    float *Yref = malloc(32 * 9728 * sizeof(float));
    for (int i = 0; i < 32; i++) fill_pat(X32 + i * 2560, 2560);

    struct { const char *name; mv_fn fn; } mvvars[] = {
        { "v0cur", mv_v0 }, { "v5np", mv_v5np }, { "v5+pf16", mv_v5 },
        { "v5+pf32", mv_v5pf32 }, { "v5+pf64", mv_v5pf64 }, { "v5row", mv_v5row },
    };
    int nmv = sizeof(mvvars) / sizeof(mvvars[0]);
    struct { const char *name; mm_fn fn; } mmvars[] = {
        { "v0cur", mm_v0 }, { "m1tok8", proto_mm_m1 }, { "m2r2t8", proto_mm_m2 },
    };
    int nmm = sizeof(mmvars) / sizeof(mmvars[0]);

    printf("correctness matvec (gate):\n");
    bood_matvec(gate, x2560, yref);
    for (int i = 0; i < nmv; i++) check_mv(mvvars[i].name, mvvars[i].fn, gate, x2560, yref, y9728);
    printf("correctness matvec (down):\n");
    bood_matvec(down, x9728, yref);
    for (int i = 0; i < nmv; i++) check_mv(mvvars[i].name, mvvars[i].fn, down, x9728, yref, y2560);
    printf("correctness matmat T=32 (gate):\n");
    bood_matmat(gate, X32, Yref, 32);
    for (int i = 0; i < nmm; i++) check_mm(mmvars[i].name, mmvars[i].fn, gate, X32, Yref, Y32, 32);

    printf("matvec L3 (gate 14MB, best of 3x300):\n");
    for (int i = 0; i < nmv; i++) {
        double sec = bench_mv_single(mvvars[i].fn, gate, x2560, y9728, 300, 3);
        printf("  %-8s %.3f ms  %.2f GB/s\n", mvvars[i].name, sec * 1e3,
               tensor_bytes(gate) / sec / 1e9);
    }

    /* FFN-only cycle (168MB) and full-token cycle (FFN + attn, ~218MB). */
    entry_t ffn[12]; int nf = 0;
    entry_t full[28]; int nu = 0;
    for (int il = 0; il < 4; il++) {
        const bood_tensor_t *g = m->layers[il].ffn_gate;
        const bood_tensor_t *u = m->layers[il].ffn_up;
        const bood_tensor_t *d = m->layers[il].ffn_down;
        const bood_tensor_t *q = m->layers[il].attn_q;
        const bood_tensor_t *k = m->layers[il].attn_k;
        const bood_tensor_t *v = m->layers[il].attn_v;
        const bood_tensor_t *o = m->layers[il].attn_out;
        ffn[nf++] = (entry_t){ g, x2560, y9728, tensor_bytes(g) };
        ffn[nf++] = (entry_t){ u, x2560, y9728, tensor_bytes(u) };
        ffn[nf++] = (entry_t){ d, x9728, y2560, tensor_bytes(d) };
        full[nu++] = (entry_t){ q, x2560, y4096, tensor_bytes(q) };
        full[nu++] = (entry_t){ k, x2560, y2560, tensor_bytes(k) };
        full[nu++] = (entry_t){ v, x2560, y2560, tensor_bytes(v) };
        full[nu++] = (entry_t){ o, x4096, y2560, tensor_bytes(o) };
        full[nu++] = (entry_t){ g, x2560, y9728, tensor_bytes(g) };
        full[nu++] = (entry_t){ u, x2560, y9728, tensor_bytes(u) };
        full[nu++] = (entry_t){ d, x9728, y2560, tensor_bytes(d) };
    }
    double full_bytes = 0;
    for (int i = 0; i < nu; i++) full_bytes += full[i].bytes;

    printf("matvec DRAM FFN-cycle (168MB/sweep, best of 3x24):\n");
    for (int i = 0; i < nmv; i++)
        printf("  %-8s %.2f GB/s\n", mvvars[i].name, bench_mv_cycle(mvvars[i].fn, ffn, nf, 24, 3));
    printf("matvec DRAM full-token cycle (%.0f MB/sweep, best of 3x24):\n", full_bytes / 1e6);
    for (int i = 0; i < nmv; i++) {
        double gbs = bench_mv_cycle(mvvars[i].fn, full, nu, 24, 3);
        printf("  %-8s %.2f GB/s  (%.1f tok/s matvec-only)\n", mvvars[i].name, gbs,
               gbs * 1e9 / full_bytes);
    }

    printf("matmat T=32 L3 (gate, best of 3x20):\n");
    for (int i = 0; i < nmm; i++) {
        double sec = bench_mm_single(mmvars[i].fn, gate, X32, Y32, 32, 20, 3);
        double gflop = 2.0 * (double)gate->dims[0] * (double)gate->dims[1] * 32.0 / sec / 1e9;
        printf("  %-8s %.3f ms  %.1f GFLOPS\n", mmvars[i].name, sec * 1e3, gflop);
    }

    bood_model_free(m);
    return 0;
}
