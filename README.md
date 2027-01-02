# Bood — a fast LLM inference engine (CPU now, GPU-ready, Blood front-end)

Bood is a dependency-free GGUF inference engine for Llama/Qwen-class
models: mmap'ed weights, quantized AVX2 matvec kernels, multithreaded
decode, KV cache, BPE tokenizer, sampler, CLI and an OpenAI-compatible
server — plus a clean C ABI (`libbood.so`) designed for a **Blood**
front-end via FFI, and a concrete CUDA/Vulkan backend design.

> **Why C kernels + Blood front-end?** Inference speed lives in the
> quantized kernels, which are C on every serious engine (llama.cpp is
> C++, vLLM is Python glued to CUDA kernels). The front-end language
> does not make matvec faster. So Bood puts the hot path in C and
> exposes a boring, stable C ABI that Blood (or anything else) calls.
> See [`blood/README.md`](blood/README.md) for the integration status.

## TL;DR performance (this sandbox: 2× Xeon vCPU @ 2.6 GHz; host drifts ±15–20% between runs)

Synthetic Qwen3-shaped **Q4_0** fixture (`--d 2560 --ff 9728 --nh 32
--hd 128 --nkv 8`, layer-truncated for the sandbox), greedy, 2 threads,
vs llama.cpp `7f5d680` measured on the same box:

| Metric | Bood | llama.cpp | Notes |
|---|---|---|---|
| pp768 (prefill) | ~235–253 tok/s | 282.75 tok/s | ~85–90% of llama.cpp |
| tg128 (decode, short ctx) | ~60–64 tok/s | 62.18 tok/s | parity within noise |
| decode @ ~4k ctx, F32 KV | ~29 tok/s | — | KV-traffic bound |
| decode @ ~4k ctx, `BOOD_KV_Q8=1` | ~38–47 tok/s | — | integer KV decode path |

Same fixtures in Q2_K/Q3_K (harness medians, `tools/bench_harness.py`,
single-host re-run after the CPUID fix — see roadmap addendum 6):
Q2_K pp768 ~96 (AVX2) / ~108 (AVX-512BW) / ~101 (VNNI) tok/s vs
llama.cpp ~208; tg128 ~68 / ~68 / ~70 vs ~78. Q3_K is similar
(pp768 ~87–101 vs ~405; tg128 ~52–59 vs ~58). Decode is at/near
parity; the remaining prefill gap is compute-bound (larger prefill
chunks were tested and rejected — 32 is optimal). Details in
`docs/comparison-roadmap.md` addenda 4–8. Per-phase kernel choice
(prefill/decode × Q2_K/Q3_K) is calibrated at model load on the
model's own tensors: a challenger needs a >=5% median win
(`BOOD_CALIB_MARGIN_PCT`) and >=4/5 paired reps over the slot
default (measured defaults: prefill bw, decode vnni — see addendum
8). `BOOD_PREFILL_KERNEL`/`BOOD_DECODE_KERNEL` override;
`BOOD_NO_CALIB=1` restores the default table.

How we got there: batched prefill in 32-token chunks (weights streamed
once per chunk), an AVX-512-VNNI lane-per-row GEMM over a load-time
packed layout for Q4_0/Q8_0, grouped-repack matvecs with next-batch
prefetch for decode, 4-query-blocked parallel prefill attention,
parallel-over-heads decode attention, and optional quantized KV
caches (Q8/Q4) whose decode dots run in integer arithmetic
(`dpbusd` against biased K). Batched prefill is **bit-identical** to
the token-by-token path where the kernels share accumulation order,
and within int8-activation tolerance elsewhere (see Correctness).
The honest claim is *correct, fast, and structured for speed* — at
parity with llama.cpp on decode, ~10–15% behind on prefill here —
not "beats llama.cpp". Full gate history: `docs/comparison-roadmap.md`.

**Profiling lesson (worth more than the speedup):** our first version
ran at 6 tok/s. The bottleneck was not the matvec at all — it was
calling libm `ldexpf()` to convert each fp16 block scale
(~19M times/token). Replacing it with the hardware F16C instruction
took decode to 24 tok/s. Profile first; guess later.

## Quick start

```bash
make            # builds ./bood and ./libbood.so  (gcc, -O3 -march=native -fopenmp)
# portable build (any x86-64/arm64, scalar fallback): make portable

# get a model (Q4_0 or Q8_0 build — see Limitations)
curl -L -o qwen2.5-0.5b-instruct-q4_0.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf

./bood run -m qwen2.5-0.5b-instruct-q4_0.gguf -p "What is the capital of France?" --greedy
# -> "The capital of France is Paris. ..."

./bood run -m model.gguf -p "Write a haiku about the sea." --temp 0.7 --seed 7 -n 80

./bood bench -m model.gguf -n 256 --no-chat          # tok/s, greedy
./bood tokens -m model.gguf -p "Hello world 12345"   # tokenizer debug view
./bood info -m model.gguf -v                         # model/tokenizer summary

./bood serve -m model.gguf --port 8080 &
curl localhost:8080/health
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32,"temperature":0}'
```

## Features

- **GGUF loader** (v2/v3): metadata, tensor directory, `mmap` zero-copy
  weights; types **F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
  Q4_K, Q5_K, Q6_K**, plus IQ quants **IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, IQ2_K, IQ3_K, IQ4_K, IQ5_K,
  IQ6_K** and Agention trellis quants **TQK6, TQK7, TQ2_T, TQP5, TQP6,
  TQP7** via scalar dequantize (mixed-type files such as Q4_K_M work
  per-tensor; trellis files are recognized by their
  `agention.trellis.state_bits=15` metadata).
- **Architecture**: llama-arch family — Llama 2/3, Qwen2, Qwen3
  (incl. Qwen2 biases, Qwen3 q/k-norms, decoupled head_dim), GQA,
  dense SwiGLU and MoE (top-k softmax routing, shared expert),
  tied or separate output embeddings, RMSNorm, RoPE (per-arch
  auto-selected: interleaved for llama GGUFs, NEOX/rotate-half for
  Qwen GGUFs — verified empirically; `--rope` overrides).
- **Kernels**: integer matvec against once-quantized activations;
  AVX2 intrinsics (incl. F16C scales), AVX-512-VNNI (`vpdpbusd`) dots
  for Q8_0/Q4_0 where available (exact integer correction via per-block
  activation sums), scalar fallback; OpenMP row-parallel; no allocation
  in the decode loop; preallocated KV cache. **Batched prefill**
  (`bood_eval_prompt`): matmats over 32-token chunks stream each weight
  block once per chunk, with precomputed RoPE frequencies and
  per-position cos/sin tables shared across layers. Prefill matmats
  for eligible Q4_0/Q8_0 tensors use a load-time packed layout
  (`packed_g`) and a lane-per-row AVX-512 GEMM; decode uses grouped
  repacked matvecs with next-batch prefetch.
- **KV-cache quantization** (session-level): F32 for short contexts;
  sessions with `n_ctx ≥ 1024` default to symmetric int8 KV (Q8 wins
  increasingly with length — ~neutral at 224 tokens, +64% decode at
  ~4k — and cuts KV memory 4×). Overrides: `BOOD_KV_Q8=1` /
  `BOOD_KV_Q4=1` force int8 / nibble-packed 4-bit KV (Q4 halves Q8
  memory, lossier; better for very long contexts), `BOOD_KV_Q8=0`
  (or `BOOD_KV_Q4=0`) forces exact F32.
  On AVX-512-VNNI builds decode attention over quantized KV runs an
  integer fast path (query quantized once, `dpbusd` QK, vectorized
  int8/nibble V accumulate, parallel over heads); other builds use a
  dequantizing fallback. Q8 decode @4k ≈ 1.5× F32 on the fixture;
  Q4 ≈ Q8 on decode but halves KV memory.
- **Tokenizer**: GGUF GPT-2 BPE (hash-table merge ranks), special-token
  recognition, byte-level decode; `tokens` subcommand for debugging.
- **Sampler**: greedy / temperature / top-k / top-p / repeat-penalty
  (bounded candidate heap — no 150k sort per token).
- **Server**: `GET /health`, `POST /v1/completions`,
  `POST /v1/chat/completions` (ChatML, full message history),
  OpenAI-shaped JSON + **SSE streaming** (`stream:true` → per-token
  `chat.completion.chunk`/`text_completion.chunk` events ending with
  `[DONE]`; client disconnect aborts generation). **Continuous
  batching**: a poll-driven scheduler advances concurrent requests
  one token per round over a small session pool; prefill is chunked
  into 32-token slices interleaved with peers' decode, and a
  per-slot **prompt-prefix cache** reuses resident KV when a new
  request shares a prefix with a slot's previous prompt.
- **Speculation** (`--spec N`, greedy only): n-gram lookup drafts
  from prompt+history are verified with one batched eval per round.
  Honest status: on synthetic fixtures it does not beat plain decode
  (verify rounds are weight-traffic bound); needs a real-model,
  repetitive-corpus measurement before tuning further.
- **Blood-ready ABI**: `bood_open / bood_generate / bood_model_info /
  bood_close` in `libbood.so` (see `src/bood.h`), tested via ctypes.

## Limitations (honest list)

- **Kernel coverage varies by type**: Q4_K has a full integer-dot
  kernel (AVX2/VNNI, decode ≈ Q4_0 on same-size synthetic models);
  Q5_K/Q6_K extract values (SIMD extraction) then use AVX2 dots
  (~70–80% of Q4_0 speed synthetic); Q2_K/Q3_K have integer
  kernels on all three x86 paths (AVX-512-VNNI `dpbusd`, AVX-512BW
  and AVX2 `maddubs` vs Q8_K-style activations), selected at
  runtime via CPUID (`BOOD_ISA` overrides/caps the level) so a
  VNNI build runs correctly on Skylake-class CPUs. All nine IQ
  quants use the scalar dequantizing matvec (correct, but several×
  slower — IQ is a correctness fallback, not a speed path).
  Q4_1/Q5_0/Q5_1 have integer kernels.
- **Prefill**: 32-token matmat chunks for
  Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K/Q2_K/Q3_K (tiled integer
  kernels on VNNI/BW/AVX2); other types use the panel GEMM inside
  `bood_matmat`. The packed-GEMM
  fast path covers only 2D Q4_0/Q8_0 tensors (ncol % 32 == 0,
  nrow % 16 == 0) on AVX-512F+VNNI builds, and the packed layout
  costs ~1 extra byte/param at load for eligible tensors — fine on
  the fixture, multiple GB on a true 4B model. Prefill is at
  ~85–90% of llama.cpp's pp768 on this sandbox.
- **Quantized KV is opt-in** (F32 remains default): prefill
  attention over Q8/Q4 KV stays serial (shared dequant scratch),
  and Q4's scalar unpack makes prefill notably slower — Q4 is a
  memory/context play, not a speed one. Quality: Q4 KV costs
  ~1–2% cosine on the tiny reference vs ~0.02% for Q8.
- **MoE prefill** routes per-token expert matvecs (no grouped
  expert GEMM yet); 3D expert stacks skip the packed-GEMM path.
- **Server continuous batching is token-interleaved, not a fused
  multi-request graph**: evaluations run sequentially on the shared
  thread pool, so aggregate throughput is unchanged — the win is
  latency/fairness under concurrent clients. The prompt-prefix
  cache reuses a slot's resident KV for matching prefixes, but a
  non-matching prompt still evaluates in full.
- **Pre-tokenizer matches the Qwen2/GPT-4 regex** (all alternatives;
  `BOOD_DEBUG_PRETOK=1` prints the splits). `\p{L}`/`\p{N}` membership
  uses generated Unicode 14 range tables, and `tools/test_pretok.py`
  (run by `make test` when the Python `regex` module is present)
  verifies the splits chunk-for-chunk against the canonical regex.
  Scripts encoded after Unicode 14 may still split differently from
  a newer tokenizer — token ids remain valid model tokens either way.
- **No GPU yet**: CPU backend ships; CUDA/Vulkan designs + reference
  kernels are in [`gpu/`](gpu/README.md), blocked on hardware.
- **Blood wrapper is a skeleton** (adaptation to your Blood version's
  FFI guide needed; the C ABI it calls is done and tested).

## Correctness tests

`make test` (needs Python + NumPy) runs the whole suite below plus a
generation smoke run:

Independent NumPy reference (`tools/reference.py`) vs the C engine on
tiny synthetic GGUFs (`tools/make_tiny_gguf.py`), final-position logits:

```bash
python3 tools/make_tiny_gguf.py --quant f32  --out /tmp/tiny-f32.gguf
python3 tools/make_tiny_gguf.py --quant q8_0 --out /tmp/tiny-q8_0.gguf
python3 tools/make_tiny_gguf.py --quant q4_0 --out /tmp/tiny-q4_0.gguf
python3 tools/reference.py /tmp/tiny-f32.gguf  --bood ./bood
python3 tools/reference.py /tmp/tiny-q8_0.gguf --bood ./bood --tol 0.05
python3 tools/reference.py /tmp/tiny-q4_0.gguf --bood ./bood --tol 0.05
```

Measured: F32 max|diff| **7.5e-07** (cosine 1.0); Q8_0/Q4_0 cosine
0.99985 (residual = int8 activation quantization, by design).
`make test` also covers Q2_K..Q6_K tiny models (256-aligned dims);
K matmat output is bit-identical to K matvec, and the Python K
dequantizers match gguf-py's exactly.
`make test` also runs 16- and 40-token prompts in F32/Q8_0/Q4_0 —
long enough to exercise the ≥8-token packed-GEMM path and the
4-query-blocked attention that the 5-token default misses (this
coverage gap hid two real GEMM bugs historically) — and the same
40-token case under `BOOD_KV_Q8=1` / `BOOD_KV_Q4=1`. The portable
(scalar) and AVX2-only builds and ASan/UBSan runs are covered
separately; 1-thread vs 2-thread logits are bitwise identical
(no races in the parallel attention paths).
Real-model smoke test: Qwen2.5-0.5B Q4_0 greedy/chat/sampled outputs
are coherent (see TL;DR commands).

## Roadmap (in impact order)

1. ~~**Batched prefill matmat**~~ — **done**: 32-token chunks plus
   a load-time packed layout and lane-per-row AVX-512 GEMM for
   Q4_0/Q8_0 (see TL;DR; ~85–90% of llama.cpp pp768 on this box).
   A nibble-packed GEMM layout was analyzed and deferred: unpack
   shuffles would saturate the shuffle port at current tile sizes.
2. ~~**AVX-512-VNNI dot products**~~ — **done** (`vpdpbusd` for
   Q8_0/Q4_0, exact-integer correction; decode gain small on this
   bandwidth-bound box, prefill gain part of the 1.9×).
3. ~~**Q4_K/Q6_K kernels**~~ — **done** (all of Q2_K..Q6_K; Q4_K_M
   mixed files included). Verified against gguf-py's dequantizers
   (exact match on generated files) in addition to `make test`.
4. **Fused ops**: RMSNorm+matvec epilogues, flash-decoding attention.
   (RoPE frequencies/cos-sin caching already done. Persistent thread
   pool measured 2027-01: no headroom — libgomp spin-wait already
   hides fork cost; `OMP_WAIT_POLICY=PASSIVE` costs ~45% decode
   (82 vs 144 tok/s synthetic) from worker wake-up latency, so
   spin-waiting is what we want. Revisit only at many-thread counts.)
5. **GPU backends**: CUDA first (design + reference kernels in
   [`gpu/`](gpu/README.md)), then Vulkan; `--gpu-layers` hybrid split.
6. ~~**Server continuous batching, KV-cache quantization,
   speculative decoding**~~ — **v1s done**: token-interleaved
   continuous batching + prompt-prefix cache + chunked prefill in
   the server; Q8/Q4 KV modes with integer decode dots; greedy
   n-gram lookup speculation. Remaining in this area: a true
   batched multi-request graph, grouped MoE prefill GEMM, and
   real-model tuning of speculation (fixture-verdict: negative).
   **Blood front-end** completion (CLI/server in Blood over the
   C ABI) is still open.

## Layout

```
src/bood.h        public C ABI (engine + FFI surface)
src/gguf.c        GGUF parser (mmap, metadata, tensor directory)
src/quant.c       quantized matvec kernels (AVX2/scalar, OpenMP)  <- hot path
src/engine.c      transformer forward, KV cache, sampler
src/tokenizer.c   GPT-2 BPE encode/decode
src/server.c      OpenAI-compatible HTTP server (raw sockets)
src/blood_api.c   minimal FFI API for Blood front-ends (libbood.so)
src/main.c        CLI: run / bench / serve / tokens / info
tools/            tiny-GGUF generator + NumPy reference checker
blood/            Blood front-end skeleton + integration guide
gpu/              CUDA/Vulkan backend design + reference kernels
Makefile          make | make portable | make libbood.so | make test
```

Build deps: a C11 compiler and OpenMP runtime only (`gcc -fopenmp`);
no external libraries. `-march=native` enables AVX2/F16C where present;
`make portable` builds the scalar fallback everywhere.
