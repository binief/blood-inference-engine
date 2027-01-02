/* Bood — a fast, dependency-free LLM inference engine.
 *
 * Design (see ../README.md):
 *  - Kernels in C (quantized matvec: Q4_0/Q5_0/Q8_0/F16/F32, AVX2 + scalar,
 *    multithreaded). This is where inference speed actually lives.
 *  - A small, stable C ABI (this header) so higher-level front-ends —
 *    including the Blood wrapper in ../blood/ — can drive the engine via
 *    FFI without knowing anything about tensor layouts.
 *  - CPU backend today; the matvec dispatch in quant.c is the single
 *    place where CUDA/Vulkan backends will plug in (see ../gpu/).
 */
#ifndef BOOD_H
#define BOOD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ---- ggml quantized types (subset we support) ----------------------- */
enum {
    BOOD_GGML_F32  = 0,
    BOOD_GGML_F16  = 1,
    BOOD_GGML_BF16 = 30,
    BOOD_GGML_Q4_0 = 2,
    BOOD_GGML_Q4_1 = 3,
    BOOD_GGML_Q5_0 = 6,
    BOOD_GGML_Q5_1 = 7,
    BOOD_GGML_Q8_0 = 8,
    /* K-quants: 256-element super-blocks (ggml-common.h layouts) */
    BOOD_GGML_Q2_K = 10,
    BOOD_GGML_Q3_K = 11,
    BOOD_GGML_Q4_K = 12,
    BOOD_GGML_Q5_K = 13,
    BOOD_GGML_Q6_K = 14,
    /* IQ quants (ggml-common.h layouts). IQ2_M/Q3_M/... "M" files are
       mixes of these block types (no IQ2_M tensor type exists). */
    BOOD_GGML_IQ2_XXS = 16,
    BOOD_GGML_IQ2_XS  = 17,
    BOOD_GGML_IQ3_XXS = 18,
    BOOD_GGML_IQ1_S   = 19,
    BOOD_GGML_IQ4_NL  = 20,
    BOOD_GGML_IQ3_S   = 21,
    BOOD_GGML_IQ2_S   = 22,
    BOOD_GGML_IQ4_XS  = 23,
    BOOD_GGML_IQ1_M   = 29,
    /* ik_llama IQ-K super-block quants (ggml ids; scalar dequant) */
    BOOD_GGML_IQ2_K   = 137,
    BOOD_GGML_IQ3_K   = 138,
    BOOD_GGML_IQ4_K   = 139,
    BOOD_GGML_IQ5_K   = 140,
    BOOD_GGML_IQ6_K   = 141,
    /* ik_llama Agention trellis quants: INTERNAL ids (on-disk 144-149,
       remapped at load when agention.trellis.state_bits==15 is present) */
    BOOD_GGML_TQK6    = 162,
    BOOD_GGML_TQK7    = 163,
    BOOD_GGML_TQ2_T   = 164,
    BOOD_GGML_TQP5    = 165,
    BOOD_GGML_TQP6    = 166,
    BOOD_GGML_TQP7    = 167,
};

/* ---- strings pointing into the mmap'ed file (not NUL-terminated) ---- */
typedef struct {
    const char *ptr;
    uint32_t    len;
} bood_str_t;

/* ---- GGUF metadata KV ------------------------------------------------ */
typedef struct {
    char     key[128];
    uint32_t type; /* GGUF metadata type */
    uint64_t u64;
    int64_t  i64;
    double   f64;
    bood_str_t str; /* STRING */
    struct {
        uint32_t    elem_type;
        uint64_t    count;
        const void *data;       /* numeric arrays: borrowed from mmap */
        bood_str_t *strs;       /* string arrays: owned copy of views */
    } arr;
} bood_kv_t;

/* ---- GGUF tensor ----------------------------------------------------- */
typedef struct {
    char     name[128];
    uint32_t n_dims;
    uint64_t dims[4];  /* gguf ne[]: dims[0] = contiguous / input dim */
    uint32_t type;     /* ggml type */
    uint64_t offset;   /* from start of tensor data section */
    const void *data;  /* mmap pointer */
    /* Grouped repack (quant.c, built at load; NULL when not repacked):
       rows grouped by 4, blocks contiguous across the group so one
       activation load serves 4 rows. `packed` holds verbatim copies
       of the type's blocks in grouped order; `packed_sc` (Q4_0 only)
       holds per-block scales preconverted to fp32 [group][block][4].
       The mmap `data` stays authoritative for dequant_row (embeddings)
       and as the fallback for unrepacked shapes/builds. */
    void  *packed;
    float *packed_sc;
    /* GEMM repack (quant.c; AVX512-VNNI builds only, NULL otherwise):
       weights expanded to biased u8 (Q4_0: nibble value 0..15; Q8_0:
       raw byte ^ 0x80) and interleaved by 16 rows so one dpbusd512
       produces 16 rows' partial dots in its lanes. Layout:
       `packed_g` [16-row group][32-block][4-elem chunk][row][4 bytes];
       `packed_gs` fp32 scales [group][block][16]. Costs 1 byte/param
       (vs 0.5 for Q4_0 packed); only built for the matmat path —
       matvec decode keeps using `packed`. */
    void  *packed_g;
    float *packed_gs;
} bood_tensor_t;

/* ---- per-layer resolved tensors -------------------------------------- */
typedef struct {
    const bood_tensor_t *attn_norm, *attn_q, *attn_k, *attn_v, *attn_out;
    const bood_tensor_t *attn_q_norm, *attn_k_norm;          /* Qwen3: may be NULL */
    const bood_tensor_t *ffn_norm, *ffn_gate, *ffn_up, *ffn_down;
    /* MoE (model n_expert > 0): router + stacked expert weights;
       dense ffn_gate/up/down are NULL then. *_exps are 3D tensors
       [in, out, n_expert]; the shexp trio (shared expert) is optional. */
    const bood_tensor_t *ffn_gate_inp;
    const bood_tensor_t *ffn_gate_exps, *ffn_up_exps, *ffn_down_exps;
    const bood_tensor_t *ffn_gate_shexp, *ffn_up_shexp, *ffn_down_shexp;
    const bood_tensor_t *q_bias, *k_bias, *v_bias;           /* Qwen2: may be NULL */
} bood_layer_t;

/* ---- model ------------------------------------------------------------ */
typedef struct bood_model {
    int   fd;
    void *map;
    size_t map_size;

    char arch[32];
    uint32_t n_layer, n_embd, n_ff, n_head, n_head_kv, n_ctx;
    uint32_t n_expert, n_expert_used; /* 0 = dense FFN; n_ff = per-expert ff */
    float expert_w_scale;             /* router weight scale (default 1) */
    uint32_t head_dim;   /* n_embd / n_head */
    uint32_t rope_dim;   /* <= head_dim, usually == head_dim */
    uint32_t vocab_size;
    float rope_freq_base;
    float rms_eps;

    bood_tensor_t *tensors;
    uint32_t       n_tensors;
    bood_kv_t     *kvs;
    uint32_t       n_kvs;
    uint64_t       alignment;

    bood_layer_t *layers; /* resolved, [n_layer] */
    const bood_tensor_t *tok_embd;
    const bood_tensor_t *output;        /* NULL => tied to tok_embd */
    const bood_tensor_t *output_norm;

    /* tokenizer (filled from GGUF metadata) */
    uint32_t    tok_n;
    bood_str_t *tok_strs;      /* [tok_n] token strings (borrowed views) */
    int32_t    *tok_types;     /* [tok_n] 1=normal 2=unk 3=control 6=byte... */
    bood_str_t *merges;        /* [n_merges] "A B" strings */
    uint32_t    n_merges;
    int32_t bos_id, eos_id, pad_id;
    char tok_model[16];        /* "gpt2" */
    char tok_pre[32];          /* "qwen2", "llama-bpe", ... */

    void *tokenizer_state;     /* opaque hash tables, built lazily */
} bood_model_t;

/* Load a GGUF file (mmap). Returns 0 on success. */
int  bood_model_load(const char *path, bood_model_t **out,
                     char *errbuf, size_t errcap);
void bood_model_free(bood_model_t *m);

const bood_tensor_t *
bood_find_tensor(const bood_model_t *m, const char *name);

/* Metadata getters: return 1 if found. */
int bood_kv_u64(const bood_model_t *m, const char *key, uint64_t *out);
int bood_kv_f64(const bood_model_t *m, const char *key, double *out);
int bood_kv_str(const bood_model_t *m, const char *key,
                const char **out, uint32_t *len);

/* ---- quantized kernels (quant.c) -------------------------------------- */
/* y[nrow] = W * x[ncol];  W dims[0]=ncol (contiguous), dims[1]=nrow. */
void bood_matvec(const bood_tensor_t *w, const float *x, float *y);
/* Batched prefill matmat: x is [ntok][ncol], y is [ntok][nrow], i.e.
   y[t] = W * x[t] for every t. Q8_0/Q4_0 stream each weight block once
   per chunk of up to BOOD_PREFILL_CHUNK tokens (activations are
   quantized for the whole chunk first), instead of once per token. */
#ifndef BOOD_PREFILL_CHUNK
#define BOOD_PREFILL_CHUNK 32
#endif
void bood_matmat(const bood_tensor_t *w, const float *x, float *y,
                 uint32_t ntok);
/* Quantize [ntok][n] activations into thread-local scratch (valid
   until the next call on this thread); pair with bood_matmat_preq
   to share one quantization across several matmats (q/k/v, gate/up). */
int8_t *bood_quantize_act_batch(const float *x, int64_t n, uint32_t ntok,
                                float **qs_out, int32_t **qsum_out,
                                int64_t *nb_out);
/* Matmat on pre-quantized activations; falls back to bood_matmat
   (re-quantizing) when the tensor has no grouped layout. */
void bood_matmat_preq(const bood_tensor_t *w, const int8_t *qx,
                      const float *qs, const int32_t *qsum, int64_t nb,
                      const float *x, float *y, uint32_t ntok);
/* Dequantize one row (used for embeddings). */
void bood_dequant_row(const bood_tensor_t *w, uint64_t row,
                      float *out, uint64_t ncol);
/* Load-time grouped repack of Q4_0/Q8_0 2D tensors (quant.c).
   No-op without AVX2 or when BOOD_NO_PACK=1. Called by the loader. */
void bood_pack_grouped(bood_model_t *m);
/* Matvec against one expert slab of a 3D [in, out, n_expert] tensor. */
void bood_matvec_expert(const bood_tensor_t *w, uint32_t expert,
                        const float *x, float *y);
/* Batched matmat against one expert slab ([ntok][ncol] -> [ntok][nrow]);
   used by grouped MoE prefill. */
void bood_matmat_expert(const bood_tensor_t *w, uint32_t expert,
                        const float *x, float *y, uint32_t ntok);
float bood_fp16_to_f32(uint16_t h);
/* Runtime CPU ISA level for kernel dispatch: 0 scalar, 1 AVX2,
   2 AVX-512F+BW, 3 AVX-512-VNNI. Detected once via CPUID (with OS
   vector-state checks), cached. Env BOOD_ISA=avx2|avx512|vnni|scalar
   caps the detected level (requesting more than the CPU has clamps
   to the detected level). */
int bood_isa_level(void);
/* Resolve per-phase Q2_K/Q3_K kernel selection once per process
   (on-model calibration + env overrides); called by
   bood_model_load with the loaded model (its tensors are the
   calibration subjects; NULL resolves to slot defaults). */
void bood_calibrate_kernels(const bood_model_t *m);
int   bood_ggml_block_size(uint32_t type);
int   bood_ggml_type_size(uint32_t type);
bool  bood_ggml_supported(uint32_t type);

/* ---- tokenizer (tokenizer.c) ------------------------------------------ */
/* Encode UTF-8 text to token ids. Caller frees *out. */
int bood_tokenize(bood_model_t *m, const char *text, bool add_bos,
                  int32_t **out, uint32_t *out_n);
/* Decode token ids to bytes (malloc'ed, NUL-terminated for convenience;
   *out_len gives the true byte length). Caller frees. */
int bood_detokenize(bood_model_t *m, const int32_t *toks, uint32_t n,
                    bool skip_special, char **out, uint32_t *out_len);
void bood_tokenizer_dispose(void *state); /* tokenizer.c; called by model_free */
/* Decode a single token id to bytes appended to a growable buffer API. */
int bood_token_bytes(bood_model_t *m, int32_t id, bool skip_special,
                     char **out, uint32_t *out_len, uint32_t *out_cap);

/* ---- session / forward pass (engine.c) -------------------------------- */
enum { BOOD_ROPE_AUTO = -1,       /* resolve by arch (see engine.c)   */
       BOOD_ROPE_INTERLEAVED = 0, /* llama GGUF (weights are permuted) */
       BOOD_ROPE_NEOX        = 1  /* qwen2/qwen3 GGUF (rotate_half)    */ };

/* ---- engine profiling (Phase 0 instrumentation, env BOOD_PROFILE) ---- */
enum {
    BOOD_P_TOTAL = 0,  /* wall time inside eval_token/eval_prompt       */
    BOOD_P_MATMUL,     /* bood_matvec / bood_matmat calls (incl. act quant) */
    BOOD_P_ATTN,       /* attention core: scores + softmax + weighted V   */
    BOOD_P_NORM,       /* rmsnorm (embedding-wide)                        */
    BOOD_P_ROPE,       /* RoPE cos/sin cache build + rope_apply           */
    BOOD_P_EMBD,       /* token embedding dequantization                  */
    BOOD_P_GLUE,       /* biases, qk-norms, KV memcpy, silu, residuals    */
    BOOD_P_NCAT
};

typedef struct bood_session {
    bood_model_t *model;
    uint32_t n_ctx;            /* KV capacity for this session */
    int      n_threads;
    int      rope_mode;
    /* Phase-0 timers: enabled when BOOD_PROFILE=1 at session creation.
       ns[] accumulates CLOCK_MONOTONIC nanoseconds per category. */
    struct {
        int      on;
        double   ns[BOOD_P_NCAT];
        uint64_t token_calls;  /* decode tokens timed */
        uint64_t prompt_calls; /* prefill calls timed */
    } prof;

    /* KV cache, head-major: [n_layer][n_head_kv][n_ctx][head_dim] so
       each head's K/V stream is contiguous (the old [pos][kv_dim]
       layout made attention gather strided head slices). Exactly one
       representation is allocated, selected by kv_quant:
         0 = F32 in kv_k/kv_v (above)
         8 = per-(layer,head,pos) symmetric Q8_0 in kv_kq/kv_vq with
             fp32 scales kv_ks/kv_vs; reads dequantize into k_deq/v_deq.
         4 = same scales, but values nibble-packed (call it Q4_0 KV):
             (head_dim+1)/2 bytes per slice, nibble = signed + 8.
       kv_quant is chosen at session creation: BOOD_KV_Q4=1 /
       BOOD_KV_Q8=1 select modes 4/8 (Q4 wins if both set), either
       set to 0 forces F32; when neither is set, long-context
       sessions (n_ctx >= 1024) default to Q8, shorter ones to F32.
       Decode has integer fast paths for both quantized modes on
       AVX-512-VNNI builds. */
    float *kv_k; /* [n_layer][n_ctx][n_kv_dim] elements, head-major order */
    float *kv_v;
    int      kv_quant; /* 0 = F32, 8 = Q8_0 KV, 4 = Q4_0 KV */
    int8_t  *kv_kq, *kv_vq;
    float   *kv_ks, *kv_vs;
    float   *k_deq, *v_deq; /* [head_dim] dequant scratch */
    /* scratch (no allocation in the decode loop) */
    float *x, *x_norm, *q, *k, *v, *attn, *attn_scores;
    float *ff_gate, *ff_up, *ff_mid, *logits;
    uint8_t *qx;      /* quantized activation scratch */
    float   *qx_scale;
    uint32_t qx_cap;  /* capacity in blocks of 32 */
    /* batched-prefill scratch: [batch_cap][...] rows, allocated once */
    float *bx, *bx_norm, *bq, *bk, *bv, *battn;
    float *bff_gate, *bff_up, *bff_mid;
    uint32_t batch_cap; /* == BOOD_PREFILL_CHUNK */
    /* RoPE: inv_freq[i] = base^(-2i/rope_dim), precomputed once (was a
       powf per pair per token per layer); cos/sin tables are filled per
       evaluated position (decode) or per chunk (prefill) and reused
       across every head and layer at that position. */
    float *rope_inv_freq; /* [rope_dim/2] */
    float *rope_cos, *rope_sin; /* [batch_cap][rope_dim/2] */
    float *blogits; /* [batch_cap][vocab] lazy scratch for batched-logits eval */
    /* MoE scratch (allocated only when n_expert > 0) */
    float   *moe_logits; /* [n_expert] router logits, probs in place after route */
    float   *moe_w;      /* [n_expert_used] renormalized top-k weights */
    int32_t *moe_idx;    /* [n_expert_used] selected experts */
    float   *moe_tmp;    /* [n_embd] per-expert output scratch */
    /* grouped MoE prefill scratch ([batch_cap] rows; routes per token) */
    float   *moe_gx;     /* [batch_cap][n_embd] gathered token inputs */
    float   *moe_tg;     /* [batch_cap][n_ff] gathered gate rows */
    float   *moe_tu;     /* [batch_cap][n_ff] gathered up rows (silu in place) */
    float   *moe_rw;     /* [batch_cap][n_expert_used] routing weights */
    int32_t *moe_ridx;   /* [batch_cap][n_expert_used] routing experts */
    uint64_t spec_stats[3]; /* lookup speculation counters (engine.c) */
} bood_session_t;

bood_session_t *bood_session_new(bood_model_t *m, uint32_t n_ctx,
                                 int n_threads, int rope_mode,
                                 char *errbuf, size_t errcap);
void bood_session_free(bood_session_t *s);
/* Evaluate one token at position pos. On success *logits_out (session
   scratch, valid until next eval) holds vocab_size logits. */
int bood_eval_token(bood_session_t *s, int32_t token, uint32_t pos,
                    const float **logits_out);
/* Evaluate a token sequence starting at pos0 (batched prefill: the
   transformer matmats are computed for up to BOOD_PREFILL_CHUNK tokens
   at a time, streaming each weight once per chunk; attention stays
   causal). *logits_out holds the logits of the LAST token only.
   Returns -1 without touching the KV cache if the range is invalid. */
int bood_eval_prompt(bood_session_t *s, const int32_t *tokens,
                     uint32_t n_tokens, uint32_t pos0,
                     const float **logits_out);
/* Phase-0 profile helpers (engine.c / quant.c). bood_prof_dump prints
   the per-category split plus activation-quantization time (which runs
   serially on the calling thread inside every matvec/matmat). */
void bood_prof_reset(bood_session_t *s);
void bood_prof_dump(const bood_session_t *s);
void bood_quant_prof(double *act_s, double *batch_s,
                     uint64_t *act_calls, uint64_t *batch_calls);

/* ---- sampler ------------------------------------------------------------ */
typedef struct {
    float   temp;        /* 0 => greedy */
    float   top_p;       /* 1.0 = off */
    int32_t top_k;       /* 0 = off */
    float   repeat_penalty; /* 1.0 = off */
    int     repeat_last_n;
} bood_sample_params_t;

uint32_t bood_sample(const float *logits, uint32_t vocab,
                     const bood_sample_params_t *p,
                     const int32_t *history, uint32_t hist_n,
                     uint64_t *rng_state);
/* Greedy lookup (ngram) speculative generation: drafts are proposed
   from earlier occurrences of the recent token suffix in the prompt +
   generated history and verified with one batched eval per round.
   With temp != 0 this falls back to plain one-token decoding (draft
   verification here is greedy-only). Generated ids go to out_tokens
   (capacity max_new); stats (may be NULL) receives
   [rounds, drafted_tokens, accepted_tokens]. prefill_s / decode_s
   (may be NULL) split prompt eval vs generation time. Returns the
   generated count or -1 on error. */
int bood_generate_spec(bood_session_t *s, const int32_t *prompt,
                       uint32_t n_prompt, int max_new,
                       const bood_sample_params_t *sp, uint64_t *rng,
                       int draft_max, int32_t *out_tokens,
                       uint64_t *stats, double *prefill_s, double *decode_s);
/* Same, but drafts come from a draft model (classic speculative
   decoding) instead of n-gram lookup. draft_s may be NULL (ngram).
   The draft model must share the target's vocab_size (draft tokens
   are target token ids); its KV positions >= the last synced prefix
   are overwritten each round, so rejected drafts need no rollback.
   Output tokens are identical to plain greedy target decoding. */
int bood_generate_spec_model(bood_session_t *s, bood_session_t *draft_s,
                             const int32_t *prompt,
                             uint32_t n_prompt, int max_new,
                             const bood_sample_params_t *sp, uint64_t *rng,
                             int draft_max, int32_t *out_tokens,
                             uint64_t *stats, double *prefill_s, double *decode_s);

/* ---- FFI-friendly API (blood_api.c) ------------------------------------- */
/* Deliberately boring C ABI for Blood (and any other FFI) front-ends:
   opaque u64 handles, NUL-terminated strings, no structs by value.
   See ../blood/. */
uint64_t bood_open(const char *path, int ctx, int n_threads); /* 0 = error */
int bood_generate(uint64_t handle, const char *prompt, int max_tokens,
                  float temp, char *out, int out_cap); /* completion tokens or <0 */
/* Writes a human-readable model summary; returns bytes written. */
int bood_model_info(uint64_t handle, char *out, int out_cap);
void bood_close(uint64_t handle);

/* ---- HTTP server (server.c) --------------------------------------------- */
/* OpenAI-compatible: GET /health, POST /v1/completions,
   POST /v1/chat/completions (stream=false). Blocks forever. */
int bood_server_run(bood_model_t *m, const char *host, int port,
                    uint32_t n_ctx, int n_threads, int rope_mode,
                    const bood_sample_params_t *gen_defaults,
                    int32_t default_max_tokens);

#endif /* BOOD_H */
