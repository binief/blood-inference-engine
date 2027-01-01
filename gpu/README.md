# Bood GPU backends: design (CPU-first shipped; GPU is the next milestone)

Status: **not yet implemented** — this sandbox has no GPU and no
`nvcc`/Vulkan SDK. What exists today is the CPU backend plus the exact
hook point and kernel contracts a GPU backend must match. Files here:
`cuda_matvec.cu` (CUDA reference kernel) and `vulkan_matvec.comp`
(Vulkan compute sketch), both **untested on hardware**.

## Where it plugs in
`bood_matvec()` in `../src/quant.c` is the single dispatch point.
A GPU build replaces/augments its quantized cases:

```c
// planned backend interface (quant.c keeps the CPU reference paths, which
// double as the correctness oracle for GPU kernels):
int bood_gpu_matvec_q8_0(const bood_tensor_t *w, const float *x_host,
                         float *y_host, cudaStream_t / VkQueue);
int bood_gpu_matvec_q4_0(...);
```

## Data placement strategy (decode is bandwidth-bound everywhere)
- Weights: mmap'ed on host today. For GPU they must be resident in
  VRAM (Qwen2.5-0.5B Q4_0 ≈ 350 MB plus KV — trivially fits; a 7B Q4
  needs ~4–5 GB). Copy once at load (`cudaMemcpy` / Vulkan buffer
  upload), never per token.
- Activations: one vector per matvec (≤ a few KB) — keep the hidden
  state **on-device** across a whole token step. Host round-trips per
  matvec (hundreds per token) would kill you on latency.
- Layer split option (`--gpu-layers N`): first N layers on GPU, rest
  on CPU. Useful when VRAM < model size; cost is one hidden-state
  transfer per token at the boundary.

## CUDA plan (fastest on NVIDIA; do this first if you have an RTX-class GPU)
1. **Activation pre-quantization kernel**: quantize x to int8 blocks
   of 32 once per matvec (same layout as CPU `quantize_act`).
2. **Q8_0 matvec**: one warp/block per output row; threads cooperatively
   sum int8 products (`__dp4a` intrinsic does 4 int8 MACs/cycle — this
   is the GPU equivalent of AVX2 `madd`), warp-shuffle reduction,
   per-block scale applied in the epilogue.
3. **Q4_0 matvec**: same, with nibble unpack in registers
   (`__byte_perm` / shifts) — weights stay packed, never materialized.
4. **Fused transformer kernels**: RMSNorm, RoPE, attention
   (flash-decoding: split KV across blocks, online softmax), SwiGLU —
   one kernel launch per op to start, then a persistent fused decode
   kernel (the vLLM/llama.cpp lesson: launch overhead dominates at
   batch=1, so fusion matters more than raw FLOPs).
5. **Batched prefill**: matmat tiles (like cuBLAS SGEMM shape but
   quantized weights × quantized activations). This is also the top
   CPU optimization (see main README roadmap) — same math, shared
   block-layout design.

## Vulkan plan (portable: NVIDIA/AMD/Intel/Apple-Silicon-via-MoltenVK)
Match llama.cpp's approach: compute shaders, storage buffers for
weights, push constants for shapes/scales, `gl_GlobalInvocationID`
for row parallelism. `vulkan_matvec.comp` sketches the Q8_0 shader.
Portability costs you ~20–40% vs hand-tuned CUDA on NVIDIA, and buys
you every other GPU. Recommended order: CUDA first (validate the
backend contract), Vulkan second (port the same kernels).

## Hybrid CPU+GPU (the `--offload` endgame)
- Prefill on GPU (compute-bound, batched) — biggest single win.
- Decode: whole-model on whichever device fits; if split, CPU runs
  early layers, GPU late layers (or vice-versa), boundary tensor is
  the hidden state only.
- Speculative decoding later: small draft model on CPU, big model on
  GPU verifying in parallel — the classic way to make hybrid actually
  faster than either device alone.

## How we'll know it's correct
Same test as CPU: `tools/reference.py` tolerances. GPU logits must
match the float reference / CPU engine to cosine > 0.999 (quantized
activation error is deterministic and identical by construction if
the int sums are exact; only reduction order differs).
