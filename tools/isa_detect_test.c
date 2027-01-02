/* ISA detection test: feeds synthetic CPUID leaf values to
 * bood_isa_from_leaves() (the pure half of bood_detect_isa, in
 * src/quant.c) and asserts the detected ISA level.
 *
 * Case 1 is the regression for the historical bug: AVX2 is leaf 7
 * EBX bit 5, but an earlier version gated level 1 on leaf 1 ECX
 * bit 5 (VMX). Cloud VMs that hide VMX (common Kaggle hosting)
 * were demoted to the scalar path, and the AVX-512 levels were
 * unreachable because they required level >= 1 first.
 *
 * On non-x86 the helper does not exist in quant.c, so this test
 * prints a skip message and exits 0.
 *
 * Build: gcc -O2 -std=c11 -Wall -Wextra -fopenmp \
 *            tools/isa_detect_test.c -o /tmp/isa_detect_test -lm
 * (plus src/gguf.c src/tokenizer.c if the linker needs them,
 * same as tools/overflow_test.c). Wired into `make test`.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__)
#include "../src/quant.c"

/* CPUID bit positions */
#define L1_OSXSAVE (1u << 27)   /* leaf 1 ECX */
#define L1_AVX     (1u << 28)   /* leaf 1 ECX */
#define L1_VMX     (1u << 5)    /* leaf 1 ECX */
#define L7_AVX2    (1u << 5)    /* leaf 7.0 EBX */
#define L7_F       (1u << 16)   /* leaf 7.0 EBX */
#define L7_BW      (1u << 30)   /* leaf 7.0 EBX */
#define L7_VL      (1u << 31)   /* leaf 7.0 EBX */
#define L7E_VNNI   (1u << 11)   /* leaf 7.0 ECX */

static int failures;

static void expect(const char *name, unsigned int leaf1_ecx,
                   unsigned long long xcr0, unsigned int maxleaf,
                   unsigned int leaf7_ebx, unsigned int leaf7_ecx,
                   int want) {
    int got = bood_isa_from_leaves(leaf1_ecx, xcr0, maxleaf,
                                   leaf7_ebx, leaf7_ecx);
    printf("isa_detect_test %-38s want=%d got=%d %s\n", name, want, got,
           got == want ? "ok" : "FAIL");
    if (got != want)
        failures++;
}

int main(void) {
    /* the regression: AVX2 host with VMX hidden (Kaggle-like VM) */
    expect("AVX2, VMX hidden", L1_OSXSAVE | L1_AVX, 0x6, 7,
           L7_AVX2, 0, 1);
    expect("AVX2, VMX exposed", L1_OSXSAVE | L1_AVX | L1_VMX, 0x6, 7,
           L7_AVX2, 0, 1);
    /* VMX bit set but no AVX2 feature bit must stay scalar */
    expect("AVX only, VMX set", L1_OSXSAVE | L1_AVX | L1_VMX, 0x6, 7,
           0, 0, 0);
    expect("No OSXSAVE", L1_AVX, 0, 7, L7_AVX2, 0, 0);
    /* OSXSAVE+AVX but XCR0 lacks ymm state (bits 1,2) */
    expect("OS lacks ymm state", L1_OSXSAVE | L1_AVX, 0x3, 7,
           L7_AVX2, 0, 0);
    /* leaf 7 unavailable: AVX2 bit cannot be known -> scalar */
    expect("Max leaf < 7", L1_OSXSAVE | L1_AVX, 0x6, 6,
           L7_AVX2, 0, 0);
    /* Skylake-SP class: AVX512F+BW+VL, no VNNI */
    expect("Skylake-SP (BW, no VNNI)", L1_OSXSAVE | L1_AVX, 0xe7, 7,
           L7_AVX2 | L7_F | L7_BW | L7_VL, 0, 2);
    /* Cascade Lake class: + VNNI */
    expect("Cascade Lake (VNNI)", L1_OSXSAVE | L1_AVX, 0xe7, 7,
           L7_AVX2 | L7_F | L7_BW | L7_VL, L7E_VNNI, 3);
    /* 512-bit bits present but OS never saved zmm state */
    expect("AVX-512 bits, OS lacks zmm state", L1_OSXSAVE | L1_AVX,
           0x6, 7, L7_AVX2 | L7_F | L7_BW | L7_VL, L7E_VNNI, 1);
    /* VNNI requires VL too in this engine's level-3 definition */
    expect("VNNI without VL", L1_OSXSAVE | L1_AVX, 0xe7, 7,
           L7_AVX2 | L7_F | L7_BW, L7E_VNNI, 2);
    /* F without BW -> AVX2 only */
    expect("F without BW", L1_OSXSAVE | L1_AVX, 0xe7, 7,
           L7_AVX2 | L7_F | L7_VL, 0, 1);
    /* 512-bit bits without AVX2: level 1 gate fails -> scalar */
    expect("AVX-512 without AVX2", L1_OSXSAVE | L1_AVX, 0xe7, 7,
           L7_F | L7_BW | L7_VL, L7E_VNNI, 0);

    if (failures) {
        printf("isa_detect_test: %d FAILURES\n", failures);
        return 1;
    }
    printf("isa_detect_test: PASS (all 12 cases)\n");
    return 0;
}

#else /* !__x86_64__ */
int main(void) {
    printf("isa_detect_test: SKIP (not x86_64; bood_isa_from_leaves "
           "is unavailable)\n");
    return 0;
}
#endif
