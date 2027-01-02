/* Kernel-selection tests for the per-phase Q2_K/Q3_K dispatch:
 *   - margin rule with stub timings (9% keeps the default, 11%
 *     switches, ties keep the default, exact-margin switches)
 *   - override parsing and clamping to the candidate set
 *   - env-driven resolution with timing off (BOOD_PREFILL_KERNEL /
 *     BOOD_DECODE_KERNEL routing, clamping, garbage values)
 *   - fp16 round-trip of the calibration scale value (0.0123)
 *
 * Portable: exercises only the non-timing selection machinery in
 * src/quant.c (included directly, like tools/isa_detect_test.c).
 * Expected selections are computed from bood_cand_mask() so the
 * test adapts to the build's compiled kernel set; the margin
 * logic itself is checked against absolute stub timings.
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
    bood_resolve_selection(level, 0);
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

int main(void) {
    unsetenv("BOOD_PREFILL_KERNEL");
    unsetenv("BOOD_DECODE_KERNEL");
    unsetenv("BOOD_CALIB_MARGIN_PCT");

    /* ---- margin rule (stub timings, full candidate mask) ---- */
    int mask_all = (1 << BK_AVX2) | (1 << BK_BW) | (1 << BK_VNNI);
    double t[4] = { 0, 130, 91, 100 }; /* vnni=100 default */
    check("margin: bw 9% faster keeps vnni",
          bood_pick_kernel(mask_all, t, 0, 10), BK_VNNI);
    t[BK_BW] = 89;
    check("margin: bw 11% faster switches to bw",
          bood_pick_kernel(mask_all, t, 0, 10), BK_BW);
    t[BK_BW] = 90;
    check("margin: bw exactly 10% faster switches",
          bood_pick_kernel(mask_all, t, 0, 10), BK_BW);
    t[BK_BW] = 100; t[BK_AVX2] = 100;
    check("margin: tie keeps vnni",
          bood_pick_kernel(mask_all, t, 0, 10), BK_VNNI);
    t[BK_AVX2] = 80; t[BK_BW] = 95;
    check("margin: avx2 20% faster switches to avx2",
          bood_pick_kernel(mask_all, t, 0, 10), BK_AVX2);
    t[BK_AVX2] = 95; /* fastest is bw at 95, only 5% faster */
    check("margin: best only 5% faster keeps vnni",
          bood_pick_kernel(mask_all, t, 0, 10), BK_VNNI);
    check("no timings -> level-order default vnni",
          bood_pick_kernel(mask_all, NULL, 0, 10), BK_VNNI);

    /* level-2 mask {bw, avx2}: default is bw */
    int mask2 = (1 << BK_AVX2) | (1 << BK_BW);
    t[BK_AVX2] = 85; t[BK_BW] = 100; t[BK_VNNI] = 1; /* vnni ignored */
    check("level2: avx2 15% faster switches to avx2",
          bood_pick_kernel(mask2, t, 0, 10), BK_AVX2);
    t[BK_AVX2] = 95;
    check("level2: avx2 5% faster keeps bw",
          bood_pick_kernel(mask2, t, 0, 10), BK_BW);
    check("avx2-only mask -> avx2",
          bood_pick_kernel(1 << BK_AVX2, t, 0, 10), BK_AVX2);
    check("empty mask -> scalar",
          bood_pick_kernel(0, t, 0, 10), BK_SCALAR);
    check("empty mask + override -> scalar",
          bood_pick_kernel(0, NULL, BK_VNNI, 10), BK_SCALAR);

    /* ---- overrides & clamping (pure helpers) ---- */
    check("override bw available wins outright",
          bood_pick_kernel(mask_all, NULL, BK_BW, 10), BK_BW);
    check("override vnni clamped at level2 mask",
          bood_pick_kernel(mask2, NULL, BK_VNNI, 10), BK_BW);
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

    /* ---- env-driven resolution (timing off) ---- */
    int best3 = bood_best_candidate(bood_cand_mask(3));
    int best2 = bood_best_candidate(bood_cand_mask(2));
    int w[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) w[i][j] = best3;
    resolve_case("L3 no override", 3, NULL, NULL, (int (*)[2])w);
    w[0][0] = w[1][0] = bood_clamp_kernel(bood_cand_mask(3), BK_BW);
    resolve_case("L3 prefill=bw", 3, "bw", NULL, (int (*)[2])w);
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) w[i][j] = best3;
    w[0][1] = w[1][1] = bood_clamp_kernel(bood_cand_mask(3), BK_AVX2);
    resolve_case("L3 decode=avx2", 3, NULL, "avx2", (int (*)[2])w);
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) w[i][j] = best2;
    w[0][1] = w[1][1] = bood_clamp_kernel(bood_cand_mask(2), BK_VNNI);
    resolve_case("L2 decode=vnni (clamped)", 2, NULL, "vnni", (int (*)[2])w);
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) w[i][j] = best3;
    resolve_case("L3 prefill=garbage ignored", 3, "garbage", NULL,
                 (int (*)[2])w);
    memset(w, BK_SCALAR, sizeof w);
    resolve_case("L0 scalar", 0, "bw", "vnni", (int (*)[2])w);

    /* ---- fp16 calibration scale round-trip ---- */
#if defined(__x86_64__) && defined(__AVX2__)
    uint16_t b1 = bood_fp16_from_f32(0.0123f);
    check_close("fp16 0.0123 round-trip", rd_f16(&b1), 0.0123, 1e-4);
    uint16_t b2 = bood_fp16_from_f32(1.0f);
    check_close("fp16 1.0 round-trip", rd_f16(&b2), 1.0, 0.0);
    uint16_t b3 = bood_fp16_from_f32(-2.5f);
    check_close("fp16 -2.5 round-trip", rd_f16(&b3), -2.5, 0.0);
    uint16_t b4 = bood_fp16_from_f32(0.0f);
    check_close("fp16 0.0 round-trip", rd_f16(&b4), 0.0, 0.0);
#endif

    if (failures) {
        printf("kernel_select_test: %d FAILURES\n", failures);
        return 1;
    }
    printf("kernel_select_test: PASS\n");
    return 0;
}
