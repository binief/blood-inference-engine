/* Runtime ISA detection test: feeds synthetic CPUID leaf values to
 * bood_isa_from_leaves (the pure half of bood_detect_isa) and asserts
 * the level. Regression case: AVX2 is leaf 7 EBX bit 5 — an earlier
 * version gated level 1 on leaf 1 ECX bit 5 (VMX), which demoted
 * VMX-less cloud VMs (common Kaggle hosting) to the scalar path and
 * made the AVX-512 levels unreachable.
 *
 * Build like tools/kbench.c; wired into `make test`.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__)
#include "src/quant.c"

#define L1_OSXSAVE (1u << 27)
#define L1_AVX     (1u << 28)
#define L1_VMX     (1u << 5)
#define L7_AVX2    (1u << 5)
#define L7_F       (1u << 16)
#define L7_BW      (1u << 30)
#define L7_VL      (1u << 31)
#define L7E_VNNI   (1u << 11)
#define XCR_YMM    0x6ull
#define XCR_ZMM    0xe6ull

struct isa_case {
    const char *name;
    unsigned int leaf1_ecx;
    unsigned long long xcr0;
    unsigned int maxleaf;
    unsigned int leaf7_ebx;
    unsigned int leaf7_ecx;
    int expect;
};

static const struct isa_case cases[] = {
    /* the regression: AVX2 host without VMX exposed (Kaggle-like) */
    { "avx2-no-vmx",        L1_OSXSAVE | L1_AVX,        XCR_YMM, 0x20,
      L7_AVX2, 0, 1 },
    /* VMX present but no AVX2 feature bit -> must stay scalar */
    { "vmx-only",           L1_OSXSAVE | L1_AVX | L1_VMX, XCR_YMM, 0x20,
      0, 0, 0 },
    /* Skylake-X class: AVX512F+BW, no VL/VNNI */
    { "skylake-bw",         L1_OSXSAVE | L1_AVX,        XCR_ZMM, 0x20,
      L7_AVX2 | L7_F | L7_BW, 0, 2 },
    /* Cascade Lake+: F+BW+VL+VNNI */
    { "cascade-vnni",       L1_OSXSAVE | L1_AVX,        XCR_ZMM, 0x20,
      L7_AVX2 | L7_F | L7_BW | L7_VL, L7E_VNNI, 3 },
    /* F+BW+VL but no VNNI */
    { "bw+vl-no-vnni",      L1_OSXSAVE | L1_AVX,        XCR_ZMM, 0x20,
      L7_AVX2 | L7_F | L7_BW | L7_VL, 0, 2 },
    /* no OSXSAVE -> xgetbv state unavailable -> scalar */
    { "no-osxsave",         L1_AVX,                     XCR_ZMM, 0x20,
      L7_AVX2 | L7_F | L7_BW | L7_VL, L7E_VNNI, 0 },
    /* OS has not enabled ymm state */
    { "os-no-ymm",          L1_OSXSAVE | L1_AVX,        0x2ull, 0x20,
      L7_AVX2, 0, 0 },
    /* OS has not enabled zmm state -> cap at AVX2 despite 512 bits */
    { "os-no-zmm",          L1_OSXSAVE | L1_AVX,        XCR_YMM, 0x20,
      L7_AVX2 | L7_F | L7_BW | L7_VL, L7E_VNNI, 1 },
    /* maxleaf < 7: leaf 7 features unknown -> scalar */
    { "maxleaf6",           L1_OSXSAVE | L1_AVX,        XCR_ZMM, 6,
      L7_AVX2 | L7_F | L7_BW | L7_VL, L7E_VNNI, 0 },
    /* AVX2 bit without base AVX */
    { "avx2-no-avx",        L1_OSXSAVE,                 XCR_YMM, 0x20,
      L7_AVX2, 0, 0 },
    /* F without BW -> stays AVX2 */
    { "f-no-bw",            L1_OSXSAVE | L1_AVX,        XCR_ZMM, 0x20,
      L7_AVX2 | L7_F, L7E_VNNI, 1 },
};

int main(void) {
    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const struct isa_case *c = &cases[i];
        int got = bood_isa_from_leaves(c->leaf1_ecx, c->xcr0, c->maxleaf,
                                       c->leaf7_ebx, c->leaf7_ecx);
        printf("isa_test %-16s expect=%d got=%d %s\n", c->name,
               c->expect, got, got == c->expect ? "ok" : "FAIL");
        if (got != c->expect) fails++;
    }
    printf("isa_test: live host level=%d (%s)\n", bood_isa_level(),
           bood_isa_level() >= 3 ? "vnni" : bood_isa_level() == 2 ? "avx512" :
           bood_isa_level() == 1 ? "avx2" : "scalar");
    if (fails) {
        printf("isa_test: %d FAILURES\n", fails);
        return 1;
    }
    printf("isa_test: PASS\n");
    return 0;
}
#else /* !__x86_64__ */
int main(void) {
    printf("isa_test: SKIP (not x86_64; bood_isa_from_leaves is "
           "unavailable)\n");
    return 0;
}
#endif
