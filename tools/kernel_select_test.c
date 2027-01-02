/* Kernel-selection tests for the per-phase Q2_K/Q3_K dispatch:
 *   - pairwise decision rule with stub timings (bood_decide_kernel:
 *     4% win keeps the default, 6% win at 5/5 switches, 6% win at
 *     3/5 keeps, ties keep, 4/5 at the boundary switches)
 *   - slot defaults from bood_default_kernel_table (fall back to
 *     the level-order best candidate when the entry is unavailable)
 *   - override parsing and clamping to the candidate set
 *   - absent-type handling with a stub model (no Q3_K tensors:
 *     has_type false, no calibration tensor, defaults kept)
 *   - env-driven resolution with timing off (BOOD_PREFILL_KERNEL /
 *     BOOD_DECODE_KERNEL routing, clamping, garbage values)
 *
 * Portable: exercises only the non-timing selection machinery in
 * src/quant.c (included directly, like tools/isa_detect_test.c).
 * Expected selections are computed from bood_cand_mask() /
 * bood_slot_default() so the test adapts to the build's compiled
 * kernel set and to the measured default table; the decision rule
 * itself is checked against absolute stub timings.
 *
 * Build exactly like tools/overflow_test.c; wired into `make test`.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../src/quant.c"

static int failures;

static void check(const char *name, int got, int want) {
    printf("kernel_select_test %-44s got=%d want=%d %s\n", name, got,
           want, got == want ? "ok" : "FAIL");
    if (got != want) failures++;
}

static void check_close(const char *name, double got, double want,
                        double tol) {
    int ok = fabs(got - want) <= tol;
    printf("kernel_select_test %-44s got=%.6f want=%.6f %s\n", name,
           got, want, ok ? "ok" : "FAIL");
    if (!ok) failures++;
}

/* resolve with timing off under explicit env overrides; level is
   passed explicitly so BOOD_ISA caching in bood_isa_level() is
   bypassed. bood_sel[t][p]: t 0=Q2_K 1=Q3_K, p 0=prefill 1=decode. */
static void resolve_case(const char *tag, int level, const char *pre,
                         const char *dec, int want[2][2]) {
    if (pre) setenv("BOOD_PREFILL_KERNEL", pre, 1);
    else unsetenv("BOOD_PREFILL_KERNEL");
    if (dec) setenv("BOOD_DECODE_KERNEL", dec, 1);
    else unsetenv("BOOD_DECODE_KERNEL");
    atomic_store(&bood_sel_state, 0);
    bood_resolve_selection(NULL, level, 0);
    char name[96];
    snprintf(name, sizeof name, "%s Q2 prefill", tag);
    check(name, bood_sel[0][0], want[0][0]);
    snprintf(name, sizeof name, "%s Q2 decode", tag);
    check(name, bood_sel[0][1], want[0][1]);
    snprintf(name, sizeof name, "%s Q3 prefill", tag);
    check(name, bood_sel[1][0], want[1][0]);
    snprintf(name, sizeof name, "%s Q3 decode", tag);
    check(name, bood_sel[1][1], want[1][1]);
}

static void fill_defaults(int level, int w[2][2]) {
    int mask = bood_cand_mask(level);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) w[i][j] = bood_slot_default(mask, i, j);
}

int main(void) {
    unsetenv("BOOD_PREFILL_KERNEL");
    unsetenv("BOOD_DECODE_KERNEL");
    unsetenv("BOOD_CALIB_MARGIN_PCT");
    unsetenv("BOOD_NO_CALIB");

#if defined(__x86_64__) && defined(__AVX2__)
    /* ---- pairwise decision rule (stub timings, margin 5%) ---- */
    double def[5] = { 100, 100, 100, 100, 100 };
    double chal[5];
    for (int i = 0; i < 5; i++) chal[i] = 96;
    check("decide: 4% win 5/5 keeps default",
          bood_decide_kernel(def, chal, 5, 5), 0);
    for (int i = 0; i < 5; i++) chal[i] = 94;
    check("decide: 6% win 5/5 switches",
          bood_decide_kernel(def, chal, 5, 5), 1);
    double chal3[5] = { 94, 94, 94, 105, 105 };
    check("decide: 6% median win 3/5 keeps",
          bood_decide_kernel(def, chal3, 5, 5), 0);
    for (int i = 0; i < 5; i++) chal[i] = 100;
    check("decide: tie keeps default",
          bood_decide_kernel(def, chal, 5, 5), 0);
    double chal4[5] = { 94, 94, 94, 94, 105 };
    check("decide: 6% win 4/5 boundary switches",
          bood_decide_kernel(def, chal4, 5, 5), 1);
    for (int i = 0; i < 5; i++) chal[i] = 95;
    check("decide: exactly 5% win 5/5 switches",
          bood_decide_kernel(def, chal, 5, 5), 1);
    double chal3n[3] = { 94, 120, 94 };
    double def3[3] = { 100, 100, 100 };
    check("decide: n=3, 6% win 2/3 switches",
          bood_decide_kernel(def3, chal3n, 3, 5), 1);
    double chal3b[3] = { 94, 120, 120 };
    check("decide: n=3, median loss keeps",
          bood_decide_kernel(def3, chal3b, 3, 5), 0);
    check_close("median even count", bood_median((double[]){1, 2, 3, 4}, 4),
                2.5, 1e-9);
#endif /* decide helpers are x86+AVX2 (calibration) */

    /* ---- slot defaults from the table ---- */
    int mask_all = (1 << BK_AVX2) | (1 << BK_BW) | (1 << BK_VNNI);
    for (int ti = 0; ti < 2; ti++) {
        for (int ph = 0; ph < 2; ph++) {
            char name[96];
            snprintf(name, sizeof name, "slot default table [%d][%d]",
                     ti, ph);
            check(name, bood_slot_default(mask_all, ti, ph),
                  bood_default_kernel_table[ti][ph]);
            int entry = bood_default_kernel_table[ti][ph];
            int mask_ex = mask_all & ~(1 << entry);
            snprintf(name, sizeof name, "slot default fallback [%d][%d]",
                     ti, ph);
            check(name, bood_slot_default(mask_ex, ti, ph),
                  bood_best_candidate(mask_ex));
        }
    }

    /* ---- calibration-margin env parsing ---- */
    check("margin env default is the constant",
          bood_calib_margin_pct(), BOOD_CALIB_MARGIN_PCT);
    setenv("BOOD_CALIB_MARGIN_PCT", "7", 1);
    check("margin env override 7", bood_calib_margin_pct(), 7);
    setenv("BOOD_CALIB_MARGIN_PCT", "junk", 1);
    check("margin env garbage uses constant",
          bood_calib_margin_pct(), BOOD_CALIB_MARGIN_PCT);
    unsetenv("BOOD_CALIB_MARGIN_PCT");

    /* ---- overrides & clamping (pure helpers) ---- */
    int mask2 = (1 << BK_AVX2) | (1 << BK_BW);
    check("clamp want bw available", bood_clamp_kernel(mask_all, BK_BW),
          BK_BW);
    check("clamp want vnni clamped at level2 mask",
          bood_clamp_kernel(mask2, BK_VNNI), BK_BW);
    check("clamp want bw, only avx2 compiled",
          bood_clamp_kernel(1 << BK_AVX2, BK_BW), BK_AVX2);
    check("clamp want vnni, empty mask",
          bood_clamp_kernel(0, BK_VNNI), BK_SCALAR);
    check("best of level2 mask is bw",
          bood_best_candidate(mask2), BK_BW);

    /* ---- env name parsing ---- */
    check("parse avx2", bood_kernel_from_name("avx2"), BK_AVX2);
    check("parse bw", bood_kernel_from_name("bw"), BK_BW);
    check("parse avx512", bood_kernel_from_name("avx512"), BK_BW);
    check("parse vnni", bood_kernel_from_name("vnni"), BK_VNNI);
    check("parse garbage", bood_kernel_from_name("garbage"), -1);
    check("parse empty", bood_kernel_from_name(""), -1);
    check("parse NULL", bood_kernel_from_name(NULL), -1);

    /* ---- absent-type stub model (no Q3_K tensors) ---- */
#if defined(__x86_64__) && defined(__AVX2__)
    {
        static bood_tensor_t tensors[3];
        static bood_model_t stub;
        memset(&stub, 0, sizeof stub);
        memset(tensors, 0, sizeof tensors);
        strcpy(tensors[0].name, "blk.0.ffn_up.weight");
        tensors[0].type = BOOD_GGML_Q2_K;
        tensors[0].n_dims = 2;
        tensors[0].dims[0] = 2560;
        tensors[0].dims[1] = 9728;
        strcpy(tensors[1].name, "blk.0.ffn_gate.weight");
        tensors[1].type = BOOD_GGML_Q2_K;
        tensors[1].n_dims = 2;
        tensors[1].dims[0] = 2560;
        tensors[1].dims[1] = 9728;
        strcpy(tensors[2].name, "token_embd.weight");
        tensors[2].type = BOOD_GGML_F16;
        tensors[2].n_dims = 2;
        tensors[2].dims[0] = 2560;
        tensors[2].dims[1] = 151936;
        stub.tensors = tensors;
        stub.n_tensors = 3;
        check("stub model has Q2_K", bood_model_has_type(&stub, BOOD_GGML_Q2_K), 1);
        check("stub model lacks Q3_K", bood_model_has_type(&stub, BOOD_GGML_Q3_K), 0);
        check("stub model calib tensor for Q3_K is NULL",
              bood_calib_tensor_for(&stub, BOOD_GGML_Q3_K) == NULL, 1);
        check("stub model prefers ffn_gate for Q2_K",
              bood_calib_tensor_for(&stub, BOOD_GGML_Q2_K) == &tensors[1], 1);
        /* resolving with the stub model but timing off (or a
           scalar-only mask) must keep the slot defaults */
        atomic_store(&bood_sel_state, 0);
        bood_resolve_selection(&stub, 0, 1);
        check("stub resolve L0 Q2 prefill scalar", bood_sel[0][0], BK_SCALAR);
        check("stub resolve L0 Q3 decode scalar", bood_sel[1][1], BK_SCALAR);
    }
#endif

    /* ---- env-driven resolution (timing off) ---- */
    int w[2][2];
    fill_defaults(3, w);
    resolve_case("L3 no override", 3, NULL, NULL, w);
    fill_defaults(3, w);
    w[0][0] = w[1][0] = bood_clamp_kernel(bood_cand_mask(3), BK_BW);
    resolve_case("L3 prefill=bw", 3, "bw", NULL, w);
    fill_defaults(3, w);
    w[0][1] = w[1][1] = bood_clamp_kernel(bood_cand_mask(3), BK_AVX2);
    resolve_case("L3 decode=avx2", 3, NULL, "avx2", w);
    fill_defaults(2, w);
    w[0][1] = w[1][1] = bood_clamp_kernel(bood_cand_mask(2), BK_VNNI);
    resolve_case("L2 decode=vnni (clamped)", 2, NULL, "vnni", w);
    fill_defaults(3, w);
    resolve_case("L3 prefill=garbage ignored", 3, "garbage", NULL, w);
    memset(w, BK_SCALAR, sizeof w);
    resolve_case("L0 scalar", 0, "bw", "vnni", w);

    if (failures) {
        printf("kernel_select_test: %d FAILURES\n", failures);
        return 1;
    }
    printf("kernel_select_test: PASS\n");
    return 0;
}
