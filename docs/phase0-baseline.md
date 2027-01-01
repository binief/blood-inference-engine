# Phase 0 baseline (roadmap R1) — measured 2027-01-01

Method: `BOOD_PROFILE=1` env-gated segment timers in `engine.c`
(categories: matmul incl. activation quantization, attention core,
rmsnorm, rope, embedding dequant, glue) + always-on activation-quant
timers in `quant.c`. Synthetic Qwen3-shape Q4_0 model (same file as the
comparison doc), 2 threads, `-march=native`. Host noise ±7%; A/Bs interleaved.

## llama.cpp reference re-measured (same commit 7f5d680, same file)

| Engine | pp256 | pp768 | tg128 |
|---|---:|---:|---:|
| llama.cpp Q4_0 | 298.7 | 282.8 | 62.2 |
| llama.cpp Q8_0 | — | 203.7 | 35.6 |

## Blood segment split (Q4_0)

Decode-dominated run (prompt 32, generate 128):

| Category | % of eval time |
|---|---:|
| matmul (incl. serial act-quant 2.9%) | 96.2% |
| attention core | 3.3% |
| glue (biases/qk-norm/silu/residuals) | 0.4% |
| norm / rope / embd | 0.1% |

Prefill-only run (prompt 768):

| Category | % |
|---|---:|
| matmul (incl. batch act-quant 4.8% of prefill, serial) | 80.1% |
| attention core | 19.1% |
| glue | 0.7% |

## Conclusions (supersede roadmap §2.4 hypotheses)

1. **The "~23% non-matvec decode overhead" hypothesis is REFUTED** at
   short context: non-matmul work is ~4%. The decode gap at short ctx is
   inside the matmul segment itself (kernels + serial act-quant +
   OpenMP fork/join per matvec). Repacked layouts (R2) remain the right
   lever; a persistent thread pool (R9) is secondary.
2. **Activation quantization runs serially on the calling thread**
   (2.9% of decode, 4.8% of prefill). Vectorizing `quantize_one_block`
   (AVX2) measured interleaved prefill +3% (3/3 wins), decode +~5%.
3. **Attention grows with context**: decode tok/s 41.1 @256ctx →
   32.9 @768 → 23.7 @2048 → 11.3 @3968. KV reads (F32, strided
   head slices in a [pos][kv_dim] layout) dominate long-ctx decode.
   Head-major KV layout + KV quantization (R5) target this.
4. **Prefill attention is 19%** at 768 tokens with strided KV access;
   head-major layout should cut this materially (Phase 2).

Exit criteria for Phase 0: overhead split published (above); §2.4.2
confirmed/refuted with numbers (refuted for short-ctx decode).
