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

## TL;DR performance (this sandbox: 2× Xeon vCPU @ 2.6 GHz, 1.9 GB RAM)

Qwen2.5-0.5B-Instruct **Q4_0** GGUF, greedy decode, 2 threads:

| Engine | Decode | Prefill (prompt) | Notes |
|---|---|---|---|
| **Bood (native, AVX2)** | **23.1 tok/s** | ~23 tok/s | token-by-token prefill (v1) |
| Bood portable (scalar) | 8.7 tok/s | ~8 tok/s | same code, no `-march=native` |
| Bood native, 1 thread | 13.4 tok/s | ~13 tok/s | |
| llama.cpp (same box) | 34–36 tok/s | 263 tok/s (pp128) | AVX-512-VNNI + batched prefill |

Bood decode is at **~65% of llama.cpp** in v1. Prefill has since been
batched (roadmap item #1, done): on a synthetic Qwen2.5-0.5B-shaped
Q4_0 model (24 layers, d=896, ff=4864, vocab 320) built with
`tools/make_tiny_gguf.py`'s generator, a 256-token greedy prompt went
from **~30 tok/s token-by-token to ~60 tok/s batched (~1.9×,
interleaved A/B on this box)**, with decode unchanged within noise
(~29 tok/s both ways — decode is memory-bandwidth bound, so the
AVX-512-VNNI kernels added alongside buy little there). Batched
prefill results are **bit-identical** to the old token-by-token path
for Q4_0/Q8_0 (exact integer dots; only the last prompt token pays
the output projection). The remaining prefill gap to llama.cpp's
pp128 is compute-side: per-block horizontal reductions and scales
dominate once weights are streamed once per chunk, so token-vectorized
matmat kernels are the next step. The honest claim is *correct, fast,
and structured for speed*, not "beats llama.cpp".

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
  weights; types **F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
  Q4_K, Q5_K, Q6_K** (mixed-type files such as Q4_K_M work per-tensor).
- **Architecture**: llama-arch family — Llama 2/3, Qwen2, Qwen3
  (incl. Qwen2 biases and Qwen3 q/k-norms), GQA, tied or separate
  output embeddings, RMSNorm, SwiGLU, RoPE (per-arch auto-selected:
  interleaved for llama GGUFs, NEOX/rotate-half for Qwen GGUFs —
  verified empirically; `--rope` overrides).
- **Kernels**: integer matvec against once-quantized activations;
  AVX2 intrinsics (incl. F16C scales), AVX-512-VNNI (`vpdpbusd`) dots
  for Q8_0/Q4_0 where available (exact integer correction via per-block
  activation sums), scalar fallback; OpenMP row-parallel; no allocation
  in the decode loop; preallocated KV cache. **Batched prefill**
  (`bood_eval_prompt`): matmats over 32-token chunks stream each weight
  block once per chunk for Q4_0/Q8_0, with precomputed RoPE
  frequencies and per-position cos/sin tables shared across layers.
- **Tokenizer**: GGUF GPT-2 BPE (hash-table merge ranks), special-token
  recognition, byte-level decode; `tokens` subcommand for debugging.
- **Sampler**: greedy / temperature / top-k / top-p / repeat-penalty
  (bounded candidate heap — no 150k sort per token).
- **Server**: `GET /health`, `POST /v1/completions`,
  `POST /v1/chat/completions` (ChatML, full message history),
  OpenAI-shaped JSON + **SSE streaming** (`stream:true` → per-token
  `chat.completion.chunk`/`text_completion.chunk` events ending with
  `[DONE]`; client disconnect aborts generation).
- **Blood-ready ABI**: `bood_open / bood_generate / bood_model_info /
  bood_close` in `libbood.so` (see `src/bood.h`), tested via ctypes.

## Limitations (v1, honest list)

- **K-quant kernels are v1**: Q4_K has a full integer-dot kernel
  (AVX2/VNNI, decode ≈ Q4_0 on same-size synthetic models); Q5_K/Q6_K
  extract values (SIMD extraction) then use AVX2 dots (~70–80% of
  Q4_0 speed synthetic); Q2_K/Q3_K use the scalar dequantizing
  matvec. Q4_1/Q5_0/Q5_1 have integer kernels too. IQ-quants are not
  supported (loader errors clearly).
- **Prefill is batched for Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K**
  (32-token matmat chunks, ~1.9× measured on Q4_0); F32/F16/Q2_K/Q3_K
  fall back to per-token matvecs inside `bood_matmat`. Still well
  short of llama.cpp's pp128 — token-vectorized matmat kernels are
  future work.
- **Server uses continuous batching**: a poll-driven scheduler
  accepts requests concurrently and advances each in-flight request
  one token per round (small session pool, 1–4 sessions capped at
  ~1 GiB total KV). Prefill is chunked into 32-token slices
  interleaved with other clients' decode steps, so a long prompt
  stalls peers by at most one slice. Streaming and multi-turn chat
  work, but there is no per-session KV reuse — each request
  re-evaluates its prompt (clients resend history, so this is just
  a speed cost on long histories), and evaluations run sequentially
  on the shared thread pool, so aggregate throughput is unchanged:
  the win is latency/fairness under concurrent clients.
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
The batched-prefill path is covered by the same tests at prompt
lengths 1/31/32/33/64/100 (chunk boundaries), both RoPE modes, the
portable (scalar) and AVX2-only builds, and ASan/UBSan runs; on the
synthetic 0.5B-shaped Q4_0 model its 256-token prompt logits and 32
greedy generated tokens are bit-identical to the previous
token-by-token engine.
Real-model smoke test: Qwen2.5-0.5B Q4_0 greedy/chat/sampled outputs
are coherent (see TL;DR commands).

## Roadmap (in impact order)

1. ~~**Batched prefill matmat**~~ — **done**: 32-token chunks,
   Q4_0/Q8_0 block reuse, ~1.9× measured prefill (see TL;DR).
   Token-vectorized matmat kernels remain to close on llama.cpp pp128.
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
6. **Blood front-end** completion (CLI/server in Blood over the C ABI),
   then server continuous batching (streaming + multi-turn chat
   already done), KV-cache quantization,
   speculative decoding.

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
