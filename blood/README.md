# Bood × Blood: status and how to finish the integration

## Why this split?
Inference speed lives in quantized matvec kernels (AVX2 today, CUDA/Vulkan
next). Those are C regardless of front-end language — exactly how
llama.cpp (C++) and vLLM (Python + CUDA kernels) are built. So Bood's
engine is C, exposed through a deliberately boring C ABI, and Blood is
the front-end: CLI parsing, config, server orchestration, REPL — the
parts where Blood's batteries (services, structured concurrency,
compile-time `@derive` for JSON/CLI/HTTP) genuinely help.

**The C ABI is the stable contract** (`../src/bood.h`, "FFI-friendly API"):

```c
uint64_t bood_open(const char *path, int ctx, int n_threads);   // 0 = error
int bood_generate(uint64_t h, const char *prompt, int max_tokens,
                  float temp, char *out, int out_cap);          // tokens or <0
int bood_model_info(uint64_t h, char *out, int out_cap);
void bood_close(uint64_t h);
```

It is already tested end-to-end (via Python ctypes against
`libbood.so`). `main.blood` / `package.blood` here are a **skeleton**
following Blood's `docs/guide/ffi.md` (`extern service`, `provide`,
`Ffi { symbols, Link { libs, lib_dirs } }`) — they have **not** been
compiled, because the sandbox used to develop Bood has no Clang ≥16
(Blood's C backend requirement) and no sudo to install one.

## To build it on your machine
Requirements (from github.com/anomalyco/blood): Linux x86-64 with
glibc 2.27+, **Clang 16+**, Intel Haswell/AMD Zen or newer.

```bash
# 1. Install Blood
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

# 2. Build the engine library first
cd bood-engine && make libbood.so && cd ..

# 3. Create a Blood project and drop in these two files, adjusting
#    lib_dirs in package.blood to wherever libbood.so lives:
blood new boodapp
cp blood/package.blood blood/main.blood boodapp/   # adapt to its layout
cd boodapp
blood check    # fix any FFI spelling differences for your version
blood run
```

Expected friction points (pre-1.0 language, will change): exact
string→`[u8]` slice construction for FFI, void-return spelling in
`extern service`, and whether external (non-`c_sources`) libraries need
`Dep { allow_ffi: true }` in the manifest — all documented in
`docs/guide/ffi.md` for your version. The C side needs no changes.
