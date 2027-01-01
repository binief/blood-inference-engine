/* Transformer forward pass (llama/qwen2/qwen3 GGUF architecture family).
 *
 * Decode evaluates one token at a time; prefill (bood_eval_prompt)
 * evaluates a whole prompt in chunks of BOOD_PREFILL_CHUNK tokens,
 * running the transformer matmats as matmats over the chunk so each
 * weight block is streamed once per chunk instead of once per token
 * (see bood_matmat in quant.c). Attention remains causal per token.
 * Both paths share a preallocated KV cache, precomputed RoPE
 * frequencies, and per-position cos/sin tables reused across heads
 * and layers. No allocation in either hot loop.
 */
#include "bood.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__) || defined(__F16C__) || defined(__AVX512VNNI__)
#include <immintrin.h>
#endif

/* Phase-0 segment timers (see bood_prof_dump near the sampler). */
static double prof_now_ns_early(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#define PROF_DECL(s) \
    double _pseg = (s)->prof.on ? prof_now_ns_early() : 0.0; \
    double _pstart = _pseg
#define PROF_REC(s, cat) do { \
    if ((s)->prof.on) { double _pn = prof_now_ns_early(); \
        (s)->prof.ns[cat] += _pn - _pseg; _pseg = _pn; } \
} while (0)
#define PROF_END(s) do { \
    if ((s)->prof.on) (s)->prof.ns[BOOD_P_TOTAL] += prof_now_ns_early() - _pstart; \
} while (0)
#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

/* a·b over n elements. The scalar form is a serial FP-add chain
   (no reassociation without -ffast-math); the AVX2+FMA form keeps
   two vector accumulators and sums once. Summation order changes,
   values agree to float rounding. */
static inline float dot_f32(const float *a, const float *b, uint32_t n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                               _mm256_loadu_ps(b + i + 8), acc1);
    }
    if (i + 8 <= n) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                               _mm256_loadu_ps(b + i), acc0);
        i += 8;
    }
    float s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

/* oh[0..n) += p * vt[0..n) (attention weighted-V accumulation). */
static inline void axpy_f32(float *oh, float p, const float *vt, uint32_t n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 pv = _mm256_set1_ps(p);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(oh + i,
            _mm256_fmadd_ps(pv, _mm256_loadu_ps(vt + i),
                            _mm256_loadu_ps(oh + i)));
    for (; i < n; i++) oh[i] += p * vt[i];
#else
    for (uint32_t i = 0; i < n; i++) oh[i] += p * vt[i];
#endif
}

#if defined(__AVX2__) && defined(__SSE4_1__)
/* Vector expf (Cephes-style polynomial, public-domain design):
   max relative error ~1e-6 over the clamped range [-87.3, 87.3]
   (verified against libm expf); outside, inputs clamp — softmax
   (x <= 0 after max subtraction) and SiLU (exp(-g)) are both
   insensitive to the clamp values. floor_ps needs SSE4.1, which
   every AVX2 CPU has; guarded anyway. */
static inline __m256 exp256_ps(__m256 x) {
    const __m256 c1 = _mm256_set1_ps(0.693359375f);      /* log(2) hi */
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);   /* log(2) lo */
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.336544f));
    x = _mm256_min_ps(x, _mm256_set1_ps(87.336544f));
    __m256 fx = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x, log2e),
                                              _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(fx, c1));
    r = _mm256_sub_ps(r, _mm256_mul_ps(fx, c2));
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_add_ps(_mm256_mul_ps(y, r), _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, r), _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, r), _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_add_ps(_mm256_mul_ps(y, r), _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, r), _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_mul_ps(y, r2);
    y = _mm256_add_ps(y, r);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm = _mm256_cvtps_epi32(fx);
    emm = _mm256_add_epi32(emm, _mm256_set1_epi32(127));
    __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(emm, 23));
    return _mm256_mul_ps(y, pow2);
}
#endif

/* scores[t] = exp(scores[t] - mx) for t < n; returns the sum.
   (Softmax max-subtraction + exponentiation, vectorized.) */
static inline float softmax_exp(float *scores, float mx, uint32_t n) {
#if defined(__AVX2__) && defined(__SSE4_1__)
    __m256 mxv = _mm256_set1_ps(mx);
    __m256 acc = _mm256_setzero_ps();
    uint32_t t = 0;
    for (; t + 8 <= n; t += 8) {
        __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + t), mxv));
        _mm256_storeu_ps(scores + t, e);
        acc = _mm256_add_ps(acc, e);
    }
    float sum = hsum256_ps(acc);
    for (; t < n; t++) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t t = 0; t < n; t++) { scores[t] = expf(scores[t] - mx); sum += scores[t]; }
    return sum;
#endif
}

/* mid[i] = silu(gate[i]) * up[i], silu(g) = g / (1 + exp(-g)). */
static inline void silu_mul(const float *gate, const float *up,
                            float *mid, uint32_t n) {
#if defined(__AVX2__) && defined(__SSE4_1__)
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_loadu_ps(gate + i);
        __m256 e = exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), gv));
        __m256 silu = _mm256_div_ps(gv, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        _mm256_storeu_ps(mid + i,
                         _mm256_mul_ps(silu, _mm256_loadu_ps(up + i)));
    }
    for (; i < n; i++) {
        float g = gate[i];
        mid[i] = (g / (1.0f + expf(-g))) * up[i];
    }
#else
    for (uint32_t i = 0; i < n; i++) {
        float g = gate[i];
        mid[i] = (g / (1.0f + expf(-g))) * up[i];
    }
#endif
}

/* ---- MoE routing (llama.cpp build_moe_ffn semantics, softmax gating) ----
   probs = softmax(router logits over ALL experts); top-k experts by
   prob; weights = probs[topk] renormalized (divided by their sum,
   clamped below at 6.1e-5 like ggml) × expert_w_scale. */
static void moe_route(bood_session_t *s, const bood_layer_t *L,
                      const float *x_norm) {
    bood_model_t *m = s->model;
    bood_matvec(L->ffn_gate_inp, x_norm, s->moe_logits);
    float mx = s->moe_logits[0];
    for (uint32_t e = 1; e < m->n_expert; e++)
        if (s->moe_logits[e] > mx) mx = s->moe_logits[e];
    float sum = 0.0f;
    for (uint32_t e = 0; e < m->n_expert; e++) {
        s->moe_logits[e] = expf(s->moe_logits[e] - mx);
        sum += s->moe_logits[e];
    }
    float inv = 1.0f / sum;
    for (uint32_t e = 0; e < m->n_expert; e++) s->moe_logits[e] *= inv;
    uint32_t used = m->n_expert_used < m->n_expert ? m->n_expert_used
                                                   : m->n_expert;
    float wsum = 0.0f;
    for (uint32_t k = 0; k < used; k++) {
        uint32_t best = 0;
        float bv = -1.0f;
        for (uint32_t e = 0; e < m->n_expert; e++)
            if (s->moe_logits[e] > bv) { bv = s->moe_logits[e]; best = e; }
        s->moe_idx[k] = (int32_t)best;
        s->moe_w[k] = bv;
        wsum += bv;
        s->moe_logits[best] = -1.0f; /* mask out for the next pick */
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    float sc = m->expert_w_scale / wsum;
    for (uint32_t k = 0; k < used; k++) s->moe_w[k] *= sc;
}

/* acc += Σ_k w_k · down_e(silu(gate_e(x)) ⊙ up_e(x)) over the routed
   experts, plus the shared expert (weight 1) when present. acc is not
   zeroed here. gate/up/mid are n_ff caller scratch; moe_tmp internal. */
static void moe_ffn_accum(bood_session_t *s, const bood_layer_t *L,
                          const float *x_norm, float *acc,
                          float *gate, float *up, float *mid) {
    bood_model_t *m = s->model;
    uint32_t used = m->n_expert_used < m->n_expert ? m->n_expert_used
                                                   : m->n_expert;
    for (uint32_t k = 0; k < used; k++) {
        uint32_t e = (uint32_t)s->moe_idx[k];
        bood_matvec_expert(L->ffn_gate_exps, e, x_norm, gate);
        bood_matvec_expert(L->ffn_up_exps, e, x_norm, up);
        silu_mul(gate, up, mid, m->n_ff);
        bood_matvec_expert(L->ffn_down_exps, e, mid, s->moe_tmp);
        float w = s->moe_w[k];
        for (uint32_t i = 0; i < m->n_embd; i++) acc[i] += w * s->moe_tmp[i];
    }
    if (L->ffn_gate_shexp && L->ffn_up_shexp && L->ffn_down_shexp) {
        bood_matvec(L->ffn_gate_shexp, x_norm, gate);
        bood_matvec(L->ffn_up_shexp, x_norm, up);
        silu_mul(gate, up, mid, m->n_ff);
        bood_matvec(L->ffn_down_shexp, mid, s->moe_tmp);
        for (uint32_t i = 0; i < m->n_embd; i++) acc[i] += s->moe_tmp[i];
    }
}

static void rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps) {
    float ss = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    ss = hsum256_ps(acc);
    for (; i < n; i++) ss += x[i] * x[i];
#else
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
#endif
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

/* RMSNorm over one head-dim slice (Qwen3 q/k norms) */
static void rmsnorm_head(const float *x, const float *w, float *out, uint32_t n, float eps) {
    rmsnorm(x, w, out, n, eps);
}

static void add_bias(float *x, const bood_tensor_t *bias, uint32_t n) {
    if (!bias) return;
    /* biases are stored F32 in every GGUF we target */
    const float *b = (const float *)bias->data;
    for (uint32_t i = 0; i < n; i++) x[i] += b[i];
}

/* Fill cos_t/sin_t [rope_dim/2] for one position from the session's
   precomputed inverse frequencies. Called once per position (decode:
   once per token; prefill: once per chunk token) instead of once per
   head per layer, and with a multiply instead of a powf per pair. */
static void rope_cache_pos(bood_session_t *s, uint32_t pos,
                           float *cos_t, float *sin_t) {
    uint32_t half = s->model->rope_dim / 2;
    if (!s->rope_inv_freq) return;
    for (uint32_t i = 0; i < half; i++) {
        float theta = (float)pos * s->rope_inv_freq[i];
        cos_t[i] = cosf(theta);
        sin_t[i] = sinf(theta);
    }
}

static void rope_apply_cached(float *v, const float *cos_t,
                              const float *sin_t, uint32_t rope_dim,
                              int mode) {
    uint32_t half = rope_dim / 2;
    for (uint32_t i = 0; i < half; i++) {
        uint32_t i0, i1;
        if (mode == BOOD_ROPE_NEOX) { i0 = i; i1 = i + half; }
        else                        { i0 = 2 * i; i1 = 2 * i + 1; }
        float a = v[i0], b = v[i1];
        float c = cos_t[i], sn = sin_t[i];
        v[i0] = a * c - b * sn;
        v[i1] = a * sn + b * c;
    }
}

bood_session_t *bood_session_new(bood_model_t *m, uint32_t n_ctx,
                                 int n_threads, int rope_mode,
                                 char *errbuf, size_t errcap) {
    if (n_ctx > m->n_ctx) n_ctx = m->n_ctx;
    if (n_ctx == 0) n_ctx = m->n_ctx;
#if defined(_OPENMP)
    if (n_threads > 0) omp_set_num_threads(n_threads);
#endif
    bood_session_t *s = (bood_session_t *)calloc(1, sizeof(*s));
    if (!s) { snprintf(errbuf, errcap, "out of memory"); return NULL; }
    /* GGUF weight-permutation conventions differ by architecture:
       llama-arch conversions permute Q/K rows so interleaved RoPE is
       correct; qwen2/qwen3 conversions keep HF order, so rotate_half
       (NEOX) pairing is correct. Verified empirically against
       Qwen2.5-0.5B (interleaved => gibberish, neox => coherent). */
    if (rope_mode == BOOD_ROPE_AUTO)
        rope_mode = !strcmp(m->arch, "llama") ? BOOD_ROPE_INTERLEAVED : BOOD_ROPE_NEOX;
    s->model = m; s->n_ctx = n_ctx; s->n_threads = n_threads; s->rope_mode = rope_mode;
    { const char *pe = getenv("BOOD_PROFILE"); s->prof.on = (pe && atoi(pe) != 0); }

    uint32_t kv_dim = m->n_head_kv * m->head_dim;
    /* q_dim may differ from n_embd (decoupled head_dim, e.g. Qwen3):
       q/attn buffers and their strides must use q_dim, not n_embd. */
    uint32_t q_dim = m->n_head * m->head_dim;
    uint32_t q_buf = q_dim > m->n_embd ? q_dim : m->n_embd; /* q reused for n_embd-wide outputs too */
    size_t kv_size = (size_t)m->n_layer * n_ctx * kv_dim;
    { const char *kq4 = getenv("BOOD_KV_Q4"), *kve = getenv("BOOD_KV_Q8");
      /* Explicit env wins (Q4 over Q8); either var set to 0 forces F32.
         Unset: default to Q8 KV for long-context sessions (n_ctx >= 1024),
         where F32 KV bandwidth dominates decode (measured: ~neutral at
         224 tokens, +64% at 3936) and KV memory drops 4x. */
      if (kq4 && atoi(kq4) != 0) s->kv_quant = 4;
      else if (kve && atoi(kve) != 0) s->kv_quant = 8;
      else if (kq4 || kve) s->kv_quant = 0;
      else s->kv_quant = (n_ctx >= 1024) ? 8 : 0; }
    if (s->kv_quant == 8) {
        size_t kv_scales = (size_t)m->n_layer * m->n_head_kv * n_ctx;
        s->kv_kq = (int8_t *)malloc(kv_size);
        s->kv_vq = (int8_t *)malloc(kv_size);
        s->kv_ks = (float *)malloc(kv_scales * sizeof(float));
        s->kv_vs = (float *)malloc(kv_scales * sizeof(float));
        s->k_deq = (float *)malloc(m->head_dim * sizeof(float));
        s->v_deq = (float *)malloc(m->head_dim * sizeof(float));
    } else if (s->kv_quant == 4) {
        /* nibble-packed: (head_dim+1)/2 bytes per slice */
        size_t kv_scales = (size_t)m->n_layer * m->n_head_kv * n_ctx;
        size_t kv_bytes = (size_t)m->n_layer * m->n_head_kv * n_ctx *
                          ((m->head_dim + 1) / 2);
        s->kv_kq = (int8_t *)malloc(kv_bytes);
        s->kv_vq = (int8_t *)malloc(kv_bytes);
        s->kv_ks = (float *)malloc(kv_scales * sizeof(float));
        s->kv_vs = (float *)malloc(kv_scales * sizeof(float));
        s->k_deq = (float *)malloc(m->head_dim * sizeof(float));
        s->v_deq = (float *)malloc(m->head_dim * sizeof(float));
    } else {
        s->kv_k = (float *)calloc(kv_size, sizeof(float));
        s->kv_v = (float *)calloc(kv_size, sizeof(float));
    }
    s->x = (float *)malloc(m->n_embd * sizeof(float));
    s->x_norm = (float *)malloc(m->n_embd * sizeof(float));
    s->q = (float *)malloc((size_t)q_buf * sizeof(float));
    s->k = (float *)malloc(kv_dim * sizeof(float));
    s->v = (float *)malloc(kv_dim * sizeof(float));
    s->attn = (float *)malloc((size_t)q_dim * sizeof(float));
    s->attn_scores = (float *)malloc(n_ctx * sizeof(float));
    s->ff_gate = (float *)malloc(m->n_ff * sizeof(float));
    s->ff_up = (float *)malloc(m->n_ff * sizeof(float));
    s->ff_mid = (float *)malloc(m->n_ff * sizeof(float));
    s->logits = (float *)malloc(m->vocab_size * sizeof(float));

    /* batched-prefill scratch + RoPE tables */
    s->batch_cap = BOOD_PREFILL_CHUNK;
    uint32_t bc = s->batch_cap, half = m->rope_dim / 2;
    s->bx = (float *)malloc((size_t)bc * m->n_embd * sizeof(float));
    s->bx_norm = (float *)malloc((size_t)bc * m->n_embd * sizeof(float));
    s->bq = (float *)malloc((size_t)bc * q_buf * sizeof(float));
    s->bk = (float *)malloc((size_t)bc * kv_dim * sizeof(float));
    s->bv = (float *)malloc((size_t)bc * kv_dim * sizeof(float));
    s->battn = (float *)malloc((size_t)bc * q_dim * sizeof(float));
    s->bff_gate = (float *)malloc((size_t)bc * m->n_ff * sizeof(float));
    s->bff_up = (float *)malloc((size_t)bc * m->n_ff * sizeof(float));
    s->bff_mid = (float *)malloc((size_t)bc * m->n_ff * sizeof(float));
    if (m->n_expert > 0) {
        s->moe_logits = (float *)malloc((size_t)m->n_expert * sizeof(float));
        s->moe_w = (float *)malloc((size_t)m->n_expert_used * sizeof(float));
        s->moe_idx = (int32_t *)malloc((size_t)m->n_expert_used * sizeof(int32_t));
        s->moe_tmp = (float *)malloc((size_t)m->n_embd * sizeof(float));
        s->moe_gx = (float *)malloc((size_t)bc * m->n_embd * sizeof(float));
        s->moe_tg = (float *)malloc((size_t)bc * m->n_ff * sizeof(float));
        s->moe_tu = (float *)malloc((size_t)bc * m->n_ff * sizeof(float));
        s->moe_rw = (float *)malloc((size_t)bc * m->n_expert_used * sizeof(float));
        s->moe_ridx = (int32_t *)malloc((size_t)bc * m->n_expert_used * sizeof(int32_t));
    }
    if (half > 0) {
        s->rope_inv_freq = (float *)malloc(half * sizeof(float));
        s->rope_cos = (float *)malloc((size_t)bc * half * sizeof(float));
        s->rope_sin = (float *)malloc((size_t)bc * half * sizeof(float));
        if (s->rope_inv_freq)
            for (uint32_t i = 0; i < half; i++)
                s->rope_inv_freq[i] =
                    powf(m->rope_freq_base, -(float)(2 * i) / (float)m->rope_dim);
    }

    if (((s->kv_quant != 0 && (!s->kv_kq || !s->kv_vq || !s->kv_ks || !s->kv_vs ||
                               !s->k_deq || !s->v_deq)) ||
         (s->kv_quant == 0 && (!s->kv_k || !s->kv_v))) ||
        !s->x || !s->x_norm || !s->q || !s->k || !s->v ||
        !s->attn || !s->attn_scores || !s->ff_gate || !s->ff_up || !s->ff_mid ||
        !s->logits || !s->bx || !s->bx_norm || !s->bq || !s->bk || !s->bv ||
        !s->battn || !s->bff_gate || !s->bff_up || !s->bff_mid ||
        (m->n_expert > 0 && (!s->moe_logits || !s->moe_w || !s->moe_idx ||
                             !s->moe_tmp || !s->moe_gx || !s->moe_tg ||
                             !s->moe_tu || !s->moe_rw || !s->moe_ridx)) ||
        (half > 0 && (!s->rope_inv_freq || !s->rope_cos || !s->rope_sin))) {
        snprintf(errbuf, errcap, "out of memory allocating session (ctx=%u)", n_ctx);
        bood_session_free(s);
        return NULL;
    }
    return s;
}

void bood_session_free(bood_session_t *s) {
    if (!s) return;
    free(s->kv_k); free(s->kv_v);
    free(s->kv_kq); free(s->kv_vq); free(s->kv_ks); free(s->kv_vs);
    free(s->k_deq); free(s->v_deq); free(s->blogits);
    free(s->moe_logits); free(s->moe_w); free(s->moe_idx); free(s->moe_tmp);
    free(s->moe_gx); free(s->moe_tg); free(s->moe_tu);
    free(s->moe_rw); free(s->moe_ridx);
    free(s->x); free(s->x_norm); free(s->q); free(s->k); free(s->v);
    free(s->attn); free(s->attn_scores);
    free(s->ff_gate); free(s->ff_up); free(s->ff_mid); free(s->logits);
    free(s->qx); free(s->qx_scale);
    free(s->bx); free(s->bx_norm); free(s->bq); free(s->bk); free(s->bv);
    free(s->battn); free(s->bff_gate); free(s->bff_up); free(s->bff_mid);
    free(s->rope_inv_freq); free(s->rope_cos); free(s->rope_sin);
    free(s);
}

/* KV cache access (head-major). Slice index within a layer:
   ((kvh * n_ctx) + pos) * head_dim. F32 mode memcpy's; Q8 mode
   quantizes per slice on store and dequantizes into scratch on load. */
static inline size_t kv_slice_off(const bood_model_t *m, const bood_session_t *s,
                                  uint32_t il, uint32_t kvh, uint32_t pos) {
    return (((size_t)il * m->n_head_kv + kvh) * s->n_ctx + pos) * m->head_dim;
}
static inline size_t kv_scale_off(const bood_model_t *m, const bood_session_t *s,
                                  uint32_t il, uint32_t kvh, uint32_t pos) {
    return ((size_t)il * m->n_head_kv + kvh) * s->n_ctx + pos;
}
/* byte offset in the packed buffers (Q8: head_dim bytes/slice,
   Q4: (head_dim+1)/2 bytes/slice; F32 mode does not use this) */
static inline size_t kv_byte_off(const bood_model_t *m, const bood_session_t *s,
                                 uint32_t il, uint32_t kvh, uint32_t pos) {
    size_t stride = (s->kv_quant == 4) ? (m->head_dim + 1) / 2 : m->head_dim;
    return kv_scale_off(m, s, il, kvh, pos) * stride;
}
static void kv_store_k(bood_session_t *s, uint32_t il, uint32_t kvh, uint32_t pos,
                       const float *src) {
    if (s->kv_quant == 0) {
        bood_model_t *m = s->model;
        memcpy(s->kv_k + kv_slice_off(m, s, il, kvh, pos), src,
               m->head_dim * sizeof(float));
        return;
    }
    bood_model_t *m = s->model;
    uint32_t hd = m->head_dim;
    float amax = 0.0f;
    for (uint32_t i = 0; i < hd; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
    if (s->kv_quant == 4) {
        /* nibble = signed value + 8 (0..15); byte j holds elems 2j
           (low nibble) and 2j+1 (high nibble) — the layout the decode
           fast path expands with unpacklo/hi_epi8 */
        float scale4 = amax > 0.0f ? amax / 7.0f : 1.0f;
        s->kv_ks[kv_scale_off(m, s, il, kvh, pos)] = scale4;
        uint8_t *dst = (uint8_t *)(s->kv_kq + kv_byte_off(m, s, il, kvh, pos));
        float inv4 = 1.0f / scale4;
        for (uint32_t i = 0; i < hd; i += 2) {
            float v0 = roundf(src[i] * inv4);
            v0 = v0 > 7.0f ? 7.0f : (v0 < -8.0f ? -8.0f : v0);
            uint32_t q0 = (uint32_t)((int)v0 + 8), q1 = 8;
            if (i + 1 < hd) {
                float v1 = roundf(src[i + 1] * inv4);
                v1 = v1 > 7.0f ? 7.0f : (v1 < -8.0f ? -8.0f : v1);
                q1 = (uint32_t)((int)v1 + 8);
            }
            dst[i / 2] = (uint8_t)(q0 | (q1 << 4));
        }
        return;
    }
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    s->kv_ks[kv_scale_off(m, s, il, kvh, pos)] = scale;
    /* stored biased (v ^ 0x80) so decode can use dpbusd(u8, s8)
       directly against the int8 query; kv_load_k unbaises */
    uint8_t *dst = (uint8_t *)(s->kv_kq + kv_slice_off(m, s, il, kvh, pos));
    float inv = 1.0f / scale;
    for (uint32_t i = 0; i < hd; i++) {
        float v = roundf(src[i] * inv);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        dst[i] = (uint8_t)(int8_t)v ^ 0x80u;
    }
}
static void kv_store_v(bood_session_t *s, uint32_t il, uint32_t kvh, uint32_t pos,
                       const float *src) {
    if (s->kv_quant == 0) {
        bood_model_t *m = s->model;
        memcpy(s->kv_v + kv_slice_off(m, s, il, kvh, pos), src,
               m->head_dim * sizeof(float));
        return;
    }
    bood_model_t *m = s->model;
    uint32_t hd = m->head_dim;
    float amax = 0.0f;
    for (uint32_t i = 0; i < hd; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
    if (s->kv_quant == 4) {
        /* same nibble layout as K (see kv_store_k) */
        float scale4 = amax > 0.0f ? amax / 7.0f : 1.0f;
        s->kv_vs[kv_scale_off(m, s, il, kvh, pos)] = scale4;
        uint8_t *dst = (uint8_t *)(s->kv_vq + kv_byte_off(m, s, il, kvh, pos));
        float inv4 = 1.0f / scale4;
        for (uint32_t i = 0; i < hd; i += 2) {
            float v0 = roundf(src[i] * inv4);
            v0 = v0 > 7.0f ? 7.0f : (v0 < -8.0f ? -8.0f : v0);
            uint32_t q0 = (uint32_t)((int)v0 + 8), q1 = 8;
            if (i + 1 < hd) {
                float v1 = roundf(src[i + 1] * inv4);
                v1 = v1 > 7.0f ? 7.0f : (v1 < -8.0f ? -8.0f : v1);
                q1 = (uint32_t)((int)v1 + 8);
            }
            dst[i / 2] = (uint8_t)(q0 | (q1 << 4));
        }
        return;
    }
    float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    s->kv_vs[kv_scale_off(m, s, il, kvh, pos)] = scale;
    int8_t *dst = s->kv_vq + kv_slice_off(m, s, il, kvh, pos);
    float inv = 1.0f / scale;
    for (uint32_t i = 0; i < hd; i++) {
        float v = roundf(src[i] * inv);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        dst[i] = (int8_t)v;
    }
}
static inline const float *kv_load_k(const bood_session_t *s, uint32_t il, uint32_t kvh,
                              uint32_t pos) {
    bood_model_t *m = s->model;
    if (s->kv_quant == 0) return s->kv_k + kv_slice_off(m, s, il, kvh, pos);
    if (s->kv_quant == 4) {
        float scale = s->kv_ks[kv_scale_off(m, s, il, kvh, pos)];
        const uint8_t *src = (const uint8_t *)(s->kv_kq + kv_byte_off(m, s, il, kvh, pos));
        uint32_t hd = m->head_dim;
        for (uint32_t i = 0; i + 1 < hd; i += 2) {
            s->k_deq[i] = (float)((int)(src[i / 2] & 0x0Fu) - 8) * scale;
            s->k_deq[i + 1] = (float)((int)(src[i / 2] >> 4) - 8) * scale;
        }
        if (hd & 1) s->k_deq[hd - 1] = (float)((int)(src[hd / 2] & 0x0Fu) - 8) * scale;
        return s->k_deq;
    }
    float scale = s->kv_ks[kv_scale_off(m, s, il, kvh, pos)];
    const uint8_t *src = (const uint8_t *)(s->kv_kq + kv_slice_off(m, s, il, kvh, pos));
    for (uint32_t i = 0; i < m->head_dim; i++)
        s->k_deq[i] = (float)(int8_t)(src[i] ^ 0x80u) * scale;
    return s->k_deq;
}
static inline const float *kv_load_v(const bood_session_t *s, uint32_t il, uint32_t kvh,
                              uint32_t pos) {
    bood_model_t *m = s->model;
    if (s->kv_quant == 0) return s->kv_v + kv_slice_off(m, s, il, kvh, pos);
    if (s->kv_quant == 4) {
        float scale = s->kv_vs[kv_scale_off(m, s, il, kvh, pos)];
        const uint8_t *src = (const uint8_t *)(s->kv_vq + kv_byte_off(m, s, il, kvh, pos));
        uint32_t hd = m->head_dim;
        for (uint32_t i = 0; i + 1 < hd; i += 2) {
            s->v_deq[i] = (float)((int)(src[i / 2] & 0x0Fu) - 8) * scale;
            s->v_deq[i + 1] = (float)((int)(src[i / 2] >> 4) - 8) * scale;
        }
        if (hd & 1) s->v_deq[hd - 1] = (float)((int)(src[hd / 2] & 0x0Fu) - 8) * scale;
        return s->v_deq;
    }
    float scale = s->kv_vs[kv_scale_off(m, s, il, kvh, pos)];
    const int8_t *src = s->kv_vq + kv_slice_off(m, s, il, kvh, pos);
    for (uint32_t i = 0; i < m->head_dim; i++) s->v_deq[i] = (float)src[i] * scale;
    return s->v_deq;
}

#if defined(__AVX2__)
/* Expand 16 packed Q4-KV bytes (32 elems: byte j = elem 2j in the low
   nibble, elem 2j+1 in the high) into biased bytes 0..15 in element
   order — the u8 operand dpbusd wants (signed value = byte - 8). */
static inline __m256i kvq4_expand32(const uint8_t *packed) {
    __m128i b = _mm_loadu_si128((const __m128i *)packed);
    __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
    __m128i e0 = _mm_unpacklo_epi8(lo, hi); /* elems 0..15  */
    __m128i e1 = _mm_unpackhi_epi8(lo, hi); /* elems 16..31 */
    return _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);
}
#endif

int bood_eval_token(bood_session_t *s, int32_t token, uint32_t pos,
                    const float **logits_out) {
    bood_model_t *m = s->model;
    if (pos >= s->n_ctx) return -1;
    if (token < 0 || (uint32_t)token >= m->vocab_size) return -1;

    uint32_t n_embd = m->n_embd;
    uint32_t q_dim = m->n_head * m->head_dim;
    uint32_t kv_dim = m->n_head_kv * m->head_dim;
    uint32_t head_dim = m->head_dim;
    uint32_t group = m->n_head / m->n_head_kv; /* queries per KV head */

    PROF_DECL(s);
    bood_dequant_row(m->tok_embd, (uint64_t)token, s->x, n_embd);
    PROF_REC(s, BOOD_P_EMBD);

    /* one cos/sin pair per (position, freq), reused by all layers/heads */
    if (s->rope_inv_freq)
        rope_cache_pos(s, pos, s->rope_cos, s->rope_sin);
    PROF_REC(s, BOOD_P_ROPE);

    for (uint32_t il = 0; il < m->n_layer; il++) {
        const bood_layer_t *L = &m->layers[il];

        /* ---- attention ---- */
        rmsnorm(s->x, (const float *)L->attn_norm->data, s->x_norm, n_embd, m->rms_eps);
        PROF_REC(s, BOOD_P_NORM);
        bood_matvec(L->attn_q, s->x_norm, s->q);
        bood_matvec(L->attn_k, s->x_norm, s->k);
        bood_matvec(L->attn_v, s->x_norm, s->v);
        PROF_REC(s, BOOD_P_MATMUL);
        add_bias(s->q, L->q_bias, q_dim);
        add_bias(s->k, L->k_bias, kv_dim);
        add_bias(s->v, L->v_bias, kv_dim);

        if (L->attn_q_norm) {
            const float *w = (const float *)L->attn_q_norm->data;
            for (uint32_t h = 0; h < m->n_head; h++)
                rmsnorm_head(s->q + h * head_dim, w, s->q + h * head_dim, head_dim, m->rms_eps);
        }
        if (L->attn_k_norm) {
            const float *w = (const float *)L->attn_k_norm->data;
            for (uint32_t h = 0; h < m->n_head_kv; h++)
                rmsnorm_head(s->k + h * head_dim, w, s->k + h * head_dim, head_dim, m->rms_eps);
        }

        PROF_REC(s, BOOD_P_GLUE); /* biases + qk head norms above */
        if (s->rope_inv_freq) {
            for (uint32_t h = 0; h < m->n_head; h++)
                rope_apply_cached(s->q + h * head_dim, s->rope_cos, s->rope_sin,
                                  m->rope_dim, s->rope_mode);
            for (uint32_t h = 0; h < m->n_head_kv; h++)
                rope_apply_cached(s->k + h * head_dim, s->rope_cos, s->rope_sin,
                                  m->rope_dim, s->rope_mode);
        }
        PROF_REC(s, BOOD_P_ROPE);

        for (uint32_t kvh = 0; kvh < m->n_head_kv; kvh++) {
            kv_store_k(s, il, kvh, pos, s->k + kvh * head_dim);
            kv_store_v(s, il, kvh, pos, s->v + kvh * head_dim);
        }

        memset(s->attn, 0, (size_t)q_dim * sizeof(float));
        float scale = 1.0f / sqrtf((float)head_dim);
        {
            /* Heads are independent given the KV cache: spread them
               over threads at long contexts (per-thread score buffers).
               Q8 KV uses an integer fast path when available: the
               query head is quantized once, QK scores are dpbusd dots
               against the biased-u8 K rows (correction -128*sum(q)),
               and V accumulates via int8->float conversion — half the
               KV traffic of F32 and no shared dequant scratch, so it
               parallelizes too. Other builds fall back to the serial
               dequantizing path. */
            int nthreads = 1;
#if defined(_OPENMP)
            nthreads = omp_get_max_threads();
#endif
            float *scores_all = (float *)malloc(
                (size_t)nthreads * s->n_ctx * sizeof(float));
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__)
            const int kv8_fast = (s->kv_quant == 8);
            const int kv4_fast = (s->kv_quant == 4);
#else
            const int kv8_fast = 0;
            const int kv4_fast = 0;
#endif
            #pragma omp parallel if(pos >= 128 && (s->kv_quant == 0 || kv8_fast || kv4_fast) && scores_all)
            {
                float *scores = scores_all ? scores_all : s->attn_scores;
#if defined(_OPENMP)
                if (scores_all) scores += (size_t)omp_get_thread_num() * s->n_ctx;
#endif
                int8_t *qint = NULL;
                if (kv8_fast || kv4_fast) qint = (int8_t *)malloc(head_dim);
                #pragma omp for schedule(static)
                for (uint32_t h = 0; h < m->n_head; h++) {
                    uint32_t kvh = h / group;
                    const float *qh = s->q + h * head_dim;
                    float *oh = s->attn + h * head_dim;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__)
                    if (kv4_fast && qint) {
                        /* Q4 KV decode: query quantized once; K nibbles
                           expanded to biased bytes in-register and
                           dotted with dpbusd (correction -8*sum(q));
                           V nibbles expanded u8->epi32->ps. Half the
                           KV traffic of Q8. */
                        float amax = 0.0f;
                        for (uint32_t i = 0; i < head_dim; i++) {
                            float a = fabsf(qh[i]);
                            if (a > amax) amax = a;
                        }
                        float qsc = amax > 0.0f ? amax / 127.0f : 1.0f;
                        float qinv = 1.0f / qsc;
                        int32_t qsum = 0;
                        for (uint32_t i = 0; i < head_dim; i++) {
                            int v = (int)lrintf(qh[i] * qinv);
                            v = v > 127 ? 127 : (v < -127 ? -127 : v);
                            qint[i] = (int8_t)v;
                            qsum += v;
                        }
                        const float *kscale = s->kv_ks +
                            ((size_t)il * m->n_head_kv + kvh) * s->n_ctx;
                        const uint32_t kstride = (head_dim + 1) / 2;
                        const uint8_t *kb = (const uint8_t *)(s->kv_kq +
                            kv_byte_off(m, s, il, kvh, 0));
                        float mx = -INFINITY;
                        for (uint32_t t = 0; t <= pos; t++, kb += kstride) {
                            if (t + 4 <= pos) { /* stream K rows ahead */
                                __builtin_prefetch(kb + 4 * kstride, 0, 3);
                                __builtin_prefetch(kb + 4 * kstride + 64, 0, 3);
                            }
                            __m256i acc8 = _mm256_setzero_si256();
                            uint32_t i = 0;
                            for (; i + 32 <= head_dim; i += 32)
                                acc8 = _mm256_dpbusd_epi32(acc8,
                                    kvq4_expand32(kb + i / 2),
                                    _mm256_loadu_si256((const __m256i *)(qint + i)));
                            __m128i sv = _mm_add_epi32(
                                _mm256_castsi256_si128(acc8),
                                _mm256_extracti128_si256(acc8, 1));
                            sv = _mm_add_epi32(sv, _mm_srli_si128(sv, 8));
                            sv = _mm_add_epi32(sv, _mm_srli_si128(sv, 4));
                            int32_t dotb = _mm_cvtsi128_si32(sv);
                            for (; i < head_dim; i += 2) {
                                dotb += (int)(kb[i / 2] & 0x0Fu) * (int)qint[i];
                                if (i + 1 < head_dim)
                                    dotb += (int)(kb[i / 2] >> 4) * (int)qint[i + 1];
                            }
                            float d = (float)(dotb - 8 * qsum) *
                                      (qsc * kscale[t]) * scale;
                            scores[t] = d;
                            if (d > mx) mx = d;
                        }
                        float sum = softmax_exp(scores, mx, pos + 1);
                        float inv = 1.0f / sum;
                        const float *vscale = s->kv_vs +
                            ((size_t)il * m->n_head_kv + kvh) * s->n_ctx;
                        const uint8_t *vb = (const uint8_t *)(s->kv_vq +
                            kv_byte_off(m, s, il, kvh, 0));
                        const __m256 eight = _mm256_set1_ps(8.0f);
                        for (uint32_t t = 0; t <= pos; t++, vb += kstride) {
                            float p = scores[t] * inv;
                            if (p == 0.0f) continue;
                            if (t + 2 <= pos) /* stream V rows ahead */
                                __builtin_prefetch(vb + 2 * kstride, 0, 3);
                            float coeff = p * vscale[t];
                            __m256 cb = _mm256_set1_ps(coeff);
                            uint32_t i = 0;
                            for (; i + 32 <= head_dim; i += 32) {
                                __m256i e = kvq4_expand32(vb + i / 2);
                                __m128i elo = _mm256_castsi256_si128(e);
                                __m128i ehi = _mm256_extracti128_si256(e, 1);
                                const __m128i parts[4] = {
                                    elo, _mm_srli_si128(elo, 8),
                                    ehi, _mm_srli_si128(ehi, 8) };
                                for (uint32_t c8 = 0; c8 < 4; c8++) {
                                    float *op = oh + i + c8 * 8;
                                    __m256 fv = _mm256_sub_ps(
                                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(parts[c8])),
                                        eight);
                                    _mm256_storeu_ps(op, _mm256_fmadd_ps(cb, fv,
                                        _mm256_loadu_ps(op)));
                                }
                            }
                            for (; i < head_dim; i += 2) {
                                oh[i] += coeff * (float)((int)(vb[i / 2] & 0x0Fu) - 8);
                                if (i + 1 < head_dim)
                                    oh[i + 1] += coeff * (float)((int)(vb[i / 2] >> 4) - 8);
                            }
                        }
                    } else if (kv8_fast && qint) {
                        float amax = 0.0f;
                        for (uint32_t i = 0; i < head_dim; i++) {
                            float a = fabsf(qh[i]);
                            if (a > amax) amax = a;
                        }
                        float qsc = amax > 0.0f ? amax / 127.0f : 1.0f;
                        float qinv = 1.0f / qsc;
                        int32_t qsum = 0;
                        for (uint32_t i = 0; i < head_dim; i++) {
                            int v = (int)lrintf(qh[i] * qinv);
                            v = v > 127 ? 127 : (v < -127 ? -127 : v);
                            qint[i] = (int8_t)v;
                            qsum += v;
                        }
                        const float *kscale = s->kv_ks +
                            ((size_t)il * m->n_head_kv + kvh) * s->n_ctx;
                        const uint8_t *kb = (const uint8_t *)(s->kv_kq +
                            kv_slice_off(m, s, il, kvh, 0));
                        float mx = -INFINITY;
                        for (uint32_t t = 0; t <= pos; t++, kb += head_dim) {
                            if (t + 4 <= pos) { /* stream K rows ahead */
                                __builtin_prefetch(kb + 4 * head_dim, 0, 3);
                                __builtin_prefetch(kb + 4 * head_dim + 64, 0, 3);
                            }
                            __m256i acc8 = _mm256_setzero_si256();
                            uint32_t i = 0;
                            for (; i + 32 <= head_dim; i += 32)
                                acc8 = _mm256_dpbusd_epi32(acc8,
                                    _mm256_loadu_si256((const __m256i *)(kb + i)),
                                    _mm256_loadu_si256((const __m256i *)(qint + i)));
                            __m128i sv = _mm_add_epi32(
                                _mm256_castsi256_si128(acc8),
                                _mm256_extracti128_si256(acc8, 1));
                            sv = _mm_add_epi32(sv, _mm_srli_si128(sv, 8));
                            sv = _mm_add_epi32(sv, _mm_srli_si128(sv, 4));
                            int32_t dotb = _mm_cvtsi128_si32(sv);
                            for (; i < head_dim; i++)
                                dotb += (int)kb[i] * (int)qint[i];
                            float d = (float)(dotb - 128 * qsum) *
                                      (qsc * kscale[t]) * scale;
                            scores[t] = d;
                            if (d > mx) mx = d;
                        }
                        float sum = softmax_exp(scores, mx, pos + 1);
                        float inv = 1.0f / sum;
                        const float *vscale = s->kv_vs +
                            ((size_t)il * m->n_head_kv + kvh) * s->n_ctx;
                        const int8_t *vb = s->kv_vq + kv_slice_off(m, s, il, kvh, 0);
                        for (uint32_t t = 0; t <= pos; t++, vb += head_dim) {
                            float p = scores[t] * inv;
                            if (p == 0.0f) continue;
                            if (t + 2 <= pos) /* stream V rows ahead */
                                __builtin_prefetch(vb + 2 * head_dim, 0, 3);
                            float coeff = p * vscale[t];
                            __m256 cb = _mm256_set1_ps(coeff);
                            uint32_t i = 0;
                            for (; i + 32 <= head_dim; i += 32) {
                                for (uint32_t c8 = 0; c8 < 4; c8++) {
                                    __m256i e = _mm256_cvtepi8_epi32(
                                        _mm_loadl_epi64((const __m128i *)(vb + i + c8 * 8)));
                                    float *op = oh + i + c8 * 8;
                                    _mm256_storeu_ps(op, _mm256_fmadd_ps(cb,
                                        _mm256_cvtepi32_ps(e), _mm256_loadu_ps(op)));
                                }
                            }
                            for (; i < head_dim; i++) oh[i] += coeff * (float)vb[i];
                        }
                    } else
#endif
                    {
                        float mx = -INFINITY;
                        for (uint32_t t = 0; t <= pos; t++) {
                            const float *kt = kv_load_k(s, il, kvh, t);
                            float d = dot_f32(qh, kt, head_dim) * scale;
                            scores[t] = d;
                            if (d > mx) mx = d;
                        }
                        float sum = softmax_exp(scores, mx, pos + 1);
                        float inv = 1.0f / sum;
                        for (uint32_t t = 0; t <= pos; t++) {
                            float p = scores[t] * inv;
                            if (p == 0.0f) continue;
                            const float *vt = kv_load_v(s, il, kvh, t);
                            axpy_f32(oh, p, vt, head_dim);
                        }
                    }
                }
                free(qint);
            }
            free(scores_all);
        }

        PROF_REC(s, BOOD_P_ATTN); /* KV memcpy + scores/softmax/axpy above */
        /* attention output projection + residual (into a temp via ff_mid? no:
           use q buffer? q is dead now — reuse it as the projected vector) */
        bood_matvec(L->attn_out, s->attn, s->q);
        PROF_REC(s, BOOD_P_MATMUL);
        for (uint32_t i = 0; i < n_embd; i++) s->x[i] += s->q[i];
        PROF_REC(s, BOOD_P_GLUE);

        /* ---- feed-forward (SwiGLU / MoE) ---- */
        rmsnorm(s->x, (const float *)L->ffn_norm->data, s->x_norm, n_embd, m->rms_eps);
        PROF_REC(s, BOOD_P_NORM);
        if (L->ffn_gate_inp) {
            moe_route(s, L, s->x_norm);
            memset(s->q, 0, n_embd * sizeof(float));
            moe_ffn_accum(s, L, s->x_norm, s->q,
                          s->ff_gate, s->ff_up, s->ff_mid);
            PROF_REC(s, BOOD_P_MATMUL);
            for (uint32_t i = 0; i < n_embd; i++) s->x[i] += s->q[i];
            PROF_REC(s, BOOD_P_GLUE);
        } else {
            bood_matvec(L->ffn_gate, s->x_norm, s->ff_gate);
            bood_matvec(L->ffn_up, s->x_norm, s->ff_up);
            PROF_REC(s, BOOD_P_MATMUL);
            silu_mul(s->ff_gate, s->ff_up, s->ff_mid, m->n_ff);
            PROF_REC(s, BOOD_P_GLUE);
            bood_matvec(L->ffn_down, s->ff_mid, s->q); /* reuse dead q buffer */
            PROF_REC(s, BOOD_P_MATMUL);
            for (uint32_t i = 0; i < n_embd; i++) s->x[i] += s->q[i];
            PROF_REC(s, BOOD_P_GLUE);
        }
    }

    rmsnorm(s->x, (const float *)m->output_norm->data, s->x_norm, n_embd, m->rms_eps);
    PROF_REC(s, BOOD_P_NORM);
    const bood_tensor_t *out_w = m->output ? m->output : m->tok_embd;
    bood_matvec(out_w, s->x_norm, s->logits);
    PROF_REC(s, BOOD_P_MATMUL);
    PROF_END(s);
    s->prof.token_calls++;
    *logits_out = s->logits;
    return 0;
}

/* Batched prefill: same math as bood_eval_token per token, but the
   per-layer matmats run over a chunk of tokens at once (bood_matmat),
   and the output projection is computed only for the last token of the
   whole sequence (the only logits a caller can use). Attention is
   still causal: token t attends to positions <= pos0+t. */
/* Internal impl: when all_logits != NULL it must point to
   [n_tokens][vocab] floats and receives the logits of EVERY evaluated
   position (used by lookup speculation to verify drafts in one batch);
   *logits_out then aliases s->logits holding the last token's row.
   When NULL, behavior is exactly the historical bood_eval_prompt. */
static int eval_prompt_impl(bood_session_t *s, const int32_t *tokens,
                            uint32_t n_tokens, uint32_t pos0,
                            float *all_logits,
                            const float **logits_out) {
    if (!s || !tokens || n_tokens == 0 || !logits_out) return -1;
    bood_model_t *m = s->model;
    if ((uint64_t)pos0 + n_tokens > s->n_ctx) return -1;
    for (uint32_t i = 0; i < n_tokens; i++)
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= m->vocab_size) return -1;

    uint32_t n_embd = m->n_embd;
    uint32_t q_dim = m->n_head * m->head_dim;
    uint32_t kv_dim = m->n_head_kv * m->head_dim;
    uint32_t head_dim = m->head_dim;
    uint32_t group = m->n_head / m->n_head_kv;
    uint32_t half = m->rope_dim / 2;
    uint32_t done = 0;

    PROF_DECL(s);
    while (done < n_tokens) {
        uint32_t T = n_tokens - done < s->batch_cap ? n_tokens - done : s->batch_cap;
        uint32_t base = pos0 + done;

        if (s->rope_inv_freq)
            for (uint32_t t = 0; t < T; t++)
                rope_cache_pos(s, base + t,
                               s->rope_cos + (size_t)t * half,
                               s->rope_sin + (size_t)t * half);
        PROF_REC(s, BOOD_P_ROPE);

        for (uint32_t t = 0; t < T; t++)
            bood_dequant_row(m->tok_embd, (uint64_t)tokens[done + t],
                             s->bx + (size_t)t * n_embd, n_embd);
        PROF_REC(s, BOOD_P_EMBD);

        for (uint32_t il = 0; il < m->n_layer; il++) {
            const bood_layer_t *L = &m->layers[il];

            /* ---- attention ---- */
            for (uint32_t t = 0; t < T; t++)
                rmsnorm(s->bx + (size_t)t * n_embd,
                        (const float *)L->attn_norm->data,
                        s->bx_norm + (size_t)t * n_embd, n_embd, m->rms_eps);
            PROF_REC(s, BOOD_P_NORM);
            {   /* one activation quantization serves q/k/v */
                float *aqs; int32_t *aqsum; int64_t anb;
                int8_t *aqx = bood_quantize_act_batch(s->bx_norm, n_embd, T,
                                                      &aqs, &aqsum, &anb);
                bood_matmat_preq(L->attn_q, aqx, aqs, aqsum, anb, s->bx_norm, s->bq, T);
                bood_matmat_preq(L->attn_k, aqx, aqs, aqsum, anb, s->bx_norm, s->bk, T);
                bood_matmat_preq(L->attn_v, aqx, aqs, aqsum, anb, s->bx_norm, s->bv, T);
            }
            PROF_REC(s, BOOD_P_MATMUL);
            for (uint32_t t = 0; t < T; t++) {
                add_bias(s->bq + (size_t)t * q_dim, L->q_bias, q_dim);
                add_bias(s->bk + (size_t)t * kv_dim, L->k_bias, kv_dim);
                add_bias(s->bv + (size_t)t * kv_dim, L->v_bias, kv_dim);
                if (L->attn_q_norm) {
                    const float *w = (const float *)L->attn_q_norm->data;
                    for (uint32_t h = 0; h < m->n_head; h++)
                        rmsnorm_head(s->bq + (size_t)t * q_dim + h * head_dim, w,
                                     s->bq + (size_t)t * q_dim + h * head_dim,
                                     head_dim, m->rms_eps);
                }
                if (L->attn_k_norm) {
                    const float *w = (const float *)L->attn_k_norm->data;
                    for (uint32_t h = 0; h < m->n_head_kv; h++)
                        rmsnorm_head(s->bk + (size_t)t * kv_dim + h * head_dim, w,
                                     s->bk + (size_t)t * kv_dim + h * head_dim,
                                     head_dim, m->rms_eps);
                }
                if (s->rope_inv_freq) {
                    const float *ct = s->rope_cos + (size_t)t * half;
                    const float *st = s->rope_sin + (size_t)t * half;
                    for (uint32_t h = 0; h < m->n_head; h++)
                        rope_apply_cached(s->bq + (size_t)t * q_dim + h * head_dim,
                                          ct, st, m->rope_dim, s->rope_mode);
                    for (uint32_t h = 0; h < m->n_head_kv; h++)
                        rope_apply_cached(s->bk + (size_t)t * kv_dim + h * head_dim,
                                          ct, st, m->rope_dim, s->rope_mode);
                }
                for (uint32_t kvh = 0; kvh < m->n_head_kv; kvh++) {
                    kv_store_k(s, il, kvh, base + t,
                               s->bk + (size_t)t * kv_dim + kvh * head_dim);
                    kv_store_v(s, il, kvh, base + t,
                               s->bv + (size_t)t * kv_dim + kvh * head_dim);
                }
            }
            PROF_REC(s, BOOD_P_GLUE); /* biases, qk-norms, rope_apply, KV memcpy */

            memset(s->battn, 0, (size_t)T * q_dim * sizeof(float));
            float scale = 1.0f / sqrtf((float)head_dim);
            {
                /* Causal attention in blocks of 4 query tokens per
                   head: each K/V row then streams once per block
                   instead of once per query, and (head x token-block)
                   work items spread over threads. Remainder tokens
                   (<4) use the plain per-token loop in the same
                   item space. Quantized-KV modes (Q8/Q4) stay
                   serial: kv_load_k/v share the session dequant
                   scratch buffers. */
                uint32_t nblk = T / 4;
                uint32_t ntail = T - nblk * 4;
                uint32_t nwork = (nblk + ntail) * m->n_head;
                int nthreads = 1;
#if defined(_OPENMP)
                nthreads = omp_get_max_threads();
#endif
                float *scores_all = (float *)malloc(
                    (size_t)nthreads * 4 * s->n_ctx * sizeof(float));
                if (!scores_all) { /* OOM: s->attn_scores serial path */
                    nwork = 0; nblk = 0; ntail = T;
                }
                #pragma omp parallel if(nwork >= 16 && s->kv_quant == 0 && scores_all)
                {
                    float *scores4 = scores_all;
#if defined(_OPENMP)
                    scores4 += (size_t)omp_get_thread_num() * 4 * s->n_ctx;
#endif
                    #pragma omp for schedule(static, 1)
                    for (uint32_t w = 0; w < nwork; w++) {
                        if (scores_all && w < nblk * m->n_head) {
                            uint32_t t0 = (w / m->n_head) * 4;
                            uint32_t h = w % m->n_head;
                            uint32_t kvh = h / group;
                            const float *qptrs[4];
                            float *opts[4];
                            float mx4[4];
                            for (uint32_t u = 0; u < 4; u++) {
                                qptrs[u] = s->bq + (size_t)(t0 + u) * q_dim + h * head_dim;
                                opts[u] = s->battn + (size_t)(t0 + u) * q_dim + h * head_dim;
                                mx4[u] = -INFINITY;
                            }
                            uint32_t posmax = base + t0 + 3;
                            for (uint32_t tt = 0; tt <= posmax; tt++) {
                                const float *kt = kv_load_k(s, il, kvh, tt);
                                float d[4];
#if defined(__AVX2__) && defined(__FMA__)
                                __m256 acc[4][2];
                                for (uint32_t u = 0; u < 4; u++) {
                                    acc[u][0] = _mm256_setzero_ps();
                                    acc[u][1] = _mm256_setzero_ps();
                                }
                                uint32_t i = 0;
                                for (; i + 16 <= head_dim; i += 16) {
                                    __m256 k0 = _mm256_loadu_ps(kt + i);
                                    __m256 k1 = _mm256_loadu_ps(kt + i + 8);
                                    for (uint32_t u = 0; u < 4; u++) {
                                        acc[u][0] = _mm256_fmadd_ps(
                                            _mm256_loadu_ps(qptrs[u] + i), k0, acc[u][0]);
                                        acc[u][1] = _mm256_fmadd_ps(
                                            _mm256_loadu_ps(qptrs[u] + i + 8), k1, acc[u][1]);
                                    }
                                }
                                if (i + 8 <= head_dim) {
                                    __m256 k0 = _mm256_loadu_ps(kt + i);
                                    for (uint32_t u = 0; u < 4; u++)
                                        acc[u][0] = _mm256_fmadd_ps(
                                            _mm256_loadu_ps(qptrs[u] + i), k0, acc[u][0]);
                                    i += 8;
                                }
                                for (uint32_t u = 0; u < 4; u++)
                                    d[u] = hsum256_ps(_mm256_add_ps(acc[u][0], acc[u][1]));
                                for (; i < head_dim; i++)
                                    for (uint32_t u = 0; u < 4; u++)
                                        d[u] += qptrs[u][i] * kt[i];
#else
                                for (uint32_t u = 0; u < 4; u++)
                                    d[u] = dot_f32(qptrs[u], kt, head_dim);
#endif
                                for (uint32_t u = 0; u < 4; u++) {
                                    if (tt <= base + t0 + u) {
                                        float sc = d[u] * scale;
                                        scores4[(size_t)u * s->n_ctx + tt] = sc;
                                        if (sc > mx4[u]) mx4[u] = sc;
                                    }
                                }
                            }
                            float inv[4];
                            for (uint32_t u = 0; u < 4; u++) {
                                uint32_t len = base + t0 + u + 1;
                                float sum = softmax_exp(
                                    scores4 + (size_t)u * s->n_ctx, mx4[u], len);
                                inv[u] = 1.0f / sum;
                            }
                            for (uint32_t tt = 0; tt <= posmax; tt++) {
                                const float *vt = kv_load_v(s, il, kvh, tt);
                                float p[4];
                                for (uint32_t u = 0; u < 4; u++)
                                    p[u] = (tt <= base + t0 + u)
                                        ? scores4[(size_t)u * s->n_ctx + tt] * inv[u] : 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                                uint32_t i = 0;
                                for (; i + 8 <= head_dim; i += 8) {
                                    __m256 vv = _mm256_loadu_ps(vt + i);
                                    for (uint32_t u = 0; u < 4; u++) {
                                        if (p[u] == 0.0f) continue;
                                        float *oh = opts[u] + i;
                                        _mm256_storeu_ps(oh, _mm256_fmadd_ps(
                                            _mm256_set1_ps(p[u]), vv,
                                            _mm256_loadu_ps(oh)));
                                    }
                                }
                                for (; i < head_dim; i++)
                                    for (uint32_t u = 0; u < 4; u++)
                                        if (p[u] != 0.0f) opts[u][i] += p[u] * vt[i];
#else
                                for (uint32_t u = 0; u < 4; u++)
                                    if (p[u] != 0.0f) axpy_f32(opts[u], p[u], vt, head_dim);
#endif
                            }
                        } else {
                            /* remainder token (or serial fallback when
                               scores_all is NULL: buffer is the shared
                               s->attn_scores, only used single-threaded) */
                            uint32_t t = nblk * 4 + (w - nblk * m->n_head) / m->n_head;
                            uint32_t h = (w - nblk * m->n_head) % m->n_head;
                            uint32_t kvh = h / group;
                            const float *qh = s->bq + (size_t)t * q_dim + h * head_dim;
                            float *scores = scores_all ? scores4 : s->attn_scores;
                            uint32_t pos = base + t;
                            float mx = -INFINITY;
                            for (uint32_t tt = 0; tt <= pos; tt++) {
                                const float *kt = kv_load_k(s, il, kvh, tt);
                                float d = dot_f32(qh, kt, head_dim) * scale;
                                scores[tt] = d;
                                if (d > mx) mx = d;
                            }
                            float sum = softmax_exp(scores, mx, pos + 1);
                            float inv = 1.0f / sum;
                            float *oh = s->battn + (size_t)t * q_dim + h * head_dim;
                            for (uint32_t tt = 0; tt <= pos; tt++) {
                                float p = scores[tt] * inv;
                                if (p == 0.0f) continue;
                                const float *vt = kv_load_v(s, il, kvh, tt);
                                axpy_f32(oh, p, vt, head_dim);
                            }
                        }
                    }
                }
                free(scores_all);
            }

            PROF_REC(s, BOOD_P_ATTN); /* memset + causal attention above */
            /* attn output projection (reuse dead bq) + residual */
            bood_matmat(L->attn_out, s->battn, s->bq, T);
            PROF_REC(s, BOOD_P_MATMUL);
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t i = 0; i < n_embd; i++)
                    s->bx[(size_t)t * n_embd + i] += s->bq[(size_t)t * n_embd + i];
            PROF_REC(s, BOOD_P_GLUE);

            /* ---- feed-forward (SwiGLU / MoE) ---- */
            for (uint32_t t = 0; t < T; t++)
                rmsnorm(s->bx + (size_t)t * n_embd,
                        (const float *)L->ffn_norm->data,
                        s->bx_norm + (size_t)t * n_embd, n_embd, m->rms_eps);
            PROF_REC(s, BOOD_P_NORM);
            if (L->ffn_gate_inp) {
                /* Grouped expert prefill: route every token, then run
                   each expert once over its gathered token subset
                   (batched matmat) instead of per-token matvecs —
                   expert weights stream once per chunk per used
                   expert. Accumulators live in bq rows at q_buf stride
                   (the old per-token loop used n_embd stride, which
                   aliases rows when q_buf > n_embd on decoupled-head
                   MoE models). */
                uint32_t used = m->n_expert_used < m->n_expert
                                ? m->n_expert_used : m->n_expert;
                uint32_t q_buf = q_dim > n_embd ? q_dim : n_embd;
                memset(s->bq, 0, (size_t)T * q_buf * sizeof(float));
                for (uint32_t t = 0; t < T; t++) {
                    moe_route(s, L, s->bx_norm + (size_t)t * n_embd);
                    memcpy(s->moe_ridx + (size_t)t * used, s->moe_idx,
                           used * sizeof(int32_t));
                    memcpy(s->moe_rw + (size_t)t * used, s->moe_w,
                           used * sizeof(float));
                }
                for (uint32_t e = 0; e < m->n_expert; e++) {
                    uint32_t toks[BOOD_PREFILL_CHUNK];
                    float ws[BOOD_PREFILL_CHUNK];
                    uint32_t cnt = 0;
                    for (uint32_t t = 0; t < T; t++)
                        for (uint32_t k = 0; k < used; k++)
                            if ((uint32_t)s->moe_ridx[(size_t)t * used + k] == e) {
                                toks[cnt] = t;
                                ws[cnt] = s->moe_rw[(size_t)t * used + k];
                                cnt++;
                            }
                    if (!cnt) continue;
                    for (uint32_t j = 0; j < cnt; j++)
                        memcpy(s->moe_gx + (size_t)j * n_embd,
                               s->bx_norm + (size_t)toks[j] * n_embd,
                               n_embd * sizeof(float));
                    bood_matmat_expert(L->ffn_gate_exps, e, s->moe_gx,
                                       s->moe_tg, cnt);
                    bood_matmat_expert(L->ffn_up_exps, e, s->moe_gx,
                                       s->moe_tu, cnt);
                    for (uint32_t j = 0; j < cnt; j++)
                        silu_mul(s->moe_tg + (size_t)j * m->n_ff,
                                 s->moe_tu + (size_t)j * m->n_ff,
                                 s->moe_tu + (size_t)j * m->n_ff, m->n_ff);
                    bood_matmat_expert(L->ffn_down_exps, e, s->moe_tu,
                                       s->moe_gx, cnt);
                    for (uint32_t j = 0; j < cnt; j++)
                        axpy_f32(s->bq + (size_t)toks[j] * q_buf, ws[j],
                                 s->moe_gx + (size_t)j * n_embd, n_embd);
                }
                if (L->ffn_gate_shexp && L->ffn_up_shexp && L->ffn_down_shexp) {
                    bood_matmat(L->ffn_gate_shexp, s->bx_norm, s->bff_gate, T);
                    bood_matmat(L->ffn_up_shexp, s->bx_norm, s->bff_up, T);
                    for (uint32_t t = 0; t < T; t++)
                        silu_mul(s->bff_gate + (size_t)t * m->n_ff,
                                 s->bff_up + (size_t)t * m->n_ff,
                                 s->bff_mid + (size_t)t * m->n_ff, m->n_ff);
                    bood_matmat(L->ffn_down_shexp, s->bff_mid, s->moe_gx, T);
                    for (uint32_t t = 0; t < T; t++)
                        axpy_f32(s->bq + (size_t)t * q_buf, 1.0f,
                                 s->moe_gx + (size_t)t * n_embd, n_embd);
                }
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t i = 0; i < n_embd; i++)
                        s->bx[(size_t)t * n_embd + i] +=
                            s->bq[(size_t)t * q_buf + i];
                PROF_REC(s, BOOD_P_MATMUL);
                PROF_REC(s, BOOD_P_GLUE);
            } else {
                {   /* one activation quantization serves gate/up */
                    float *aqs; int32_t *aqsum; int64_t anb;
                    int8_t *aqx = bood_quantize_act_batch(s->bx_norm, n_embd, T,
                                                          &aqs, &aqsum, &anb);
                    bood_matmat_preq(L->ffn_gate, aqx, aqs, aqsum, anb, s->bx_norm, s->bff_gate, T);
                    bood_matmat_preq(L->ffn_up, aqx, aqs, aqsum, anb, s->bx_norm, s->bff_up, T);
                }
                PROF_REC(s, BOOD_P_MATMUL);
                for (uint32_t t = 0; t < T; t++) {
                    const float *gate = s->bff_gate + (size_t)t * m->n_ff;
                    const float *up = s->bff_up + (size_t)t * m->n_ff;
                    float *mid = s->bff_mid + (size_t)t * m->n_ff;
                    silu_mul(gate, up, mid, m->n_ff);
                }
                PROF_REC(s, BOOD_P_GLUE);
                bood_matmat(L->ffn_down, s->bff_mid, s->bq, T);
                PROF_REC(s, BOOD_P_MATMUL);
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t i = 0; i < n_embd; i++)
                        s->bx[(size_t)t * n_embd + i] += s->bq[(size_t)t * n_embd + i];
                PROF_REC(s, BOOD_P_GLUE);
            }
        }

        if (all_logits) {
            const bood_tensor_t *out_w = m->output ? m->output : m->tok_embd;
            if (!s->blogits) {
                s->blogits = (float *)malloc((size_t)s->batch_cap *
                                             m->vocab_size * sizeof(float));
                if (!s->blogits) return -1;
            }
            for (uint32_t t = 0; t < T; t++)
                rmsnorm(s->bx + (size_t)t * n_embd,
                        (const float *)m->output_norm->data,
                        s->bx_norm + (size_t)t * n_embd, n_embd, m->rms_eps);
            PROF_REC(s, BOOD_P_NORM);
            bood_matmat(out_w, s->bx_norm, s->blogits, T);
            PROF_REC(s, BOOD_P_MATMUL);
            memcpy(all_logits + (size_t)done * m->vocab_size,
                   s->blogits, (size_t)T * m->vocab_size * sizeof(float));
        }

        done += T;
        if (!all_logits && done >= n_tokens) {
            /* logits for the last token of the whole prompt only */
            rmsnorm(s->bx + (size_t)(T - 1) * n_embd,
                    (const float *)m->output_norm->data, s->x_norm,
                    n_embd, m->rms_eps);
            PROF_REC(s, BOOD_P_NORM);
            const bood_tensor_t *out_w = m->output ? m->output : m->tok_embd;
            bood_matvec(out_w, s->x_norm, s->logits);
            PROF_REC(s, BOOD_P_MATMUL);
            *logits_out = s->logits;
        }
    }
    if (all_logits) {
        memcpy(s->logits, all_logits + (size_t)(n_tokens - 1) * m->vocab_size,
               m->vocab_size * sizeof(float));
        *logits_out = s->logits;
    }
    PROF_END(s);
    s->prof.prompt_calls++;
    return 0;
}

int bood_eval_prompt(bood_session_t *s, const int32_t *tokens,
                     uint32_t n_tokens, uint32_t pos0,
                     const float **logits_out) {
    return eval_prompt_impl(s, tokens, n_tokens, pos0, NULL, logits_out);
}

/* ---- Phase-0 profiling (BOOD_PROFILE=1) --------------------------------
   Segment timers around the decode/prefill sections. When disabled the
   macros compile to a single predictable branch on prof.on. Segments
   are recorded into the *previous* category when PROF_REC runs, so a
   section ending with PROF_REC(cat) charges everything since the last
   REC — keep that in mind when editing the instrumented regions. */
void bood_prof_reset(bood_session_t *s) {
    if (!s) return;
    memset(s->prof.ns, 0, sizeof(s->prof.ns));
    s->prof.token_calls = 0;
    s->prof.prompt_calls = 0;
}

void bood_prof_dump(const bood_session_t *s) {
    if (!s || !s->prof.on) return;
    static const char *names[BOOD_P_NCAT] = {
        "total", "matmul", "attn", "norm", "rope", "embd", "glue"
    };
    double tot = s->prof.ns[BOOD_P_TOTAL];
    fprintf(stderr, "[bood-prof] tokens(decode)=%llu prompts=%llu total=%.3fs\n",
            (unsigned long long)s->prof.token_calls,
            (unsigned long long)s->prof.prompt_calls, tot * 1e-9);
    double named = 0.0;
    for (int i = 1; i < BOOD_P_NCAT; i++) {
        named += s->prof.ns[i];
        fprintf(stderr, "[bood-prof]   %-7s %8.3f ms  %6.2f%%\n", names[i],
                s->prof.ns[i] * 1e-6,
                tot > 0 ? 100.0 * s->prof.ns[i] / tot : 0.0);
    }
    fprintf(stderr, "[bood-prof]   %-7s %8.3f ms  %6.2f%%\n", "other",
            (tot - named) * 1e-6,
            tot > 0 ? 100.0 * (tot - named) / tot : 0.0);
    double act_s = 0, batch_s = 0; uint64_t ac = 0, bc = 0;
    bood_quant_prof(&act_s, &batch_s, &ac, &bc);
    fprintf(stderr,
            "[bood-prof] act-quant: single %.3f ms (%llu calls, %.2f us/call) "
            "batch %.3f ms (%llu calls)\n",
            act_s * 1e3, (unsigned long long)ac,
            ac ? act_s * 1e6 / (double)ac : 0.0,
            batch_s * 1e3, (unsigned long long)bc);
}

/* ---- sampler ------------------------------------------------------------ */
static uint64_t rng_next(uint64_t *st) {
    /* splitmix64 */
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rng_float(uint64_t *st) { /* [0,1) */
    return (float)(rng_next(st) >> 40) * (1.0f / 16777216.0f);
}

typedef struct { float prob; int32_t id; } cand_t;
static int cand_cmp(const void *a, const void *b) {
    float pa = ((const cand_t *)a)->prob, pb = ((const cand_t *)b)->prob;
    return (pa < pb) - (pa > pb);
}

uint32_t bood_sample(const float *logits_in, uint32_t vocab,
                     const bood_sample_params_t *p,
                     const int32_t *history, uint32_t hist_n,
                     uint64_t *rng_state) {
    /* copy logits (repeat penalty must not mutate the caller's buffer,
       and temperature scaling is local) — caller passes session logits;
       we copy into a static-ish heap buffer grown on demand. */
    static __thread float *buf = NULL;
    static __thread uint32_t cap = 0;
    if (vocab > cap) {
        free(buf);
        buf = (float *)malloc(vocab * sizeof(float));
        cap = vocab;
    }
    memcpy(buf, logits_in, vocab * sizeof(float));

    if (p->repeat_penalty != 1.0f && history && hist_n > 0) {
        uint32_t start = hist_n > (uint32_t)p->repeat_last_n && p->repeat_last_n > 0
                             ? hist_n - (uint32_t)p->repeat_last_n : 0;
        for (uint32_t i = start; i < hist_n; i++) {
            int32_t id = history[i];
            if (id < 0 || (uint32_t)id >= vocab) continue;
            if (buf[id] > 0) buf[id] /= p->repeat_penalty;
            else buf[id] *= p->repeat_penalty;
        }
    }

    if (p->temp == 0.0f) { /* greedy */
        uint32_t best = 0;
        for (uint32_t i = 1; i < vocab; i++) if (buf[i] > buf[best]) best = i;
        return best;
    }

    float inv_temp = 1.0f / p->temp;
    float mx = -INFINITY;
    for (uint32_t i = 0; i < vocab; i++) { buf[i] *= inv_temp; if (buf[i] > mx) mx = buf[i]; }

    /* Keep only the top_k candidates (bounded insertion into a small
       array) — sorting 152k logits per token would rival decode time.
       top_p is then applied within that candidate set. */
    int32_t k = p->top_k > 0 ? p->top_k : (int32_t)vocab;
    if (k > 2048) k = 2048; /* safety cap for the candidate buffer */
    cand_t *cands = (cand_t *)malloc((size_t)k * sizeof(cand_t));
    uint32_t nc = 0;
    float threshold = -INFINITY; /* current k-th best prob (exp space) */
    for (uint32_t i = 0; i < vocab; i++) {
        float prob = expf(buf[i] - mx);
        if (nc < (uint32_t)k) {
            cands[nc++] = (cand_t){ prob, (int32_t)i };
            if (nc == (uint32_t)k) {
                float mn = INFINITY;
                for (int32_t j = 0; j < k; j++) if (cands[j].prob < mn) mn = cands[j].prob;
                threshold = mn;
            }
        } else if (prob > threshold) {
            /* replace current minimum */
            int32_t mi = 0;
            for (int32_t j = 1; j < k; j++) if (cands[j].prob < cands[mi].prob) mi = j;
            cands[mi] = (cand_t){ prob, (int32_t)i };
            float mn = INFINITY;
            for (int32_t j = 0; j < k; j++) if (cands[j].prob < mn) mn = cands[j].prob;
            threshold = mn;
        }
    }
    qsort(cands, nc, sizeof(cand_t), cand_cmp);

    uint32_t keep = nc;
    if (p->top_p < 1.0f) {
        float total = 0.0f, cum = 0.0f;
        for (uint32_t i = 0; i < nc; i++) total += cands[i].prob;
        keep = nc;
        for (uint32_t i = 0; i < nc; i++) {
            cum += cands[i].prob / total;
            if (cum >= p->top_p) { keep = i + 1; break; }
        }
        if (keep == 0) keep = 1;
    }
    float total = 0.0f;
    for (uint32_t i = 0; i < keep; i++) total += cands[i].prob;
    float r = rng_float(rng_state) * total;
    uint32_t pick = keep - 1;
    float cum = 0.0f;
    for (uint32_t i = 0; i < keep; i++) {
        cum += cands[i].prob;
        if (r <= cum) { pick = i; break; }
    }
    uint32_t result = (uint32_t)cands[pick].id;
    free(cands);
    return result;
}

/* ---- lookup (ngram) speculative decoding, greedy -----------------------
   Draft = tokens following an earlier occurrence of the current suffix
   (longest match wins, ngram length 3..10, searched nearest-first).
   Verification evaluates [pending, drafts...] as one batch; accepted
   prefix = longest draft prefix matching per-position argmax. KV slots
   of rejected drafts are overwritten by the next round's batch, which
   starts at the first wrong position — no explicit rollback needed. */
static int find_draft(const int32_t *hist, uint32_t n,
                      int32_t *out, int maxd) {
    if (n < 4 || maxd <= 0) return 0;
    uint32_t maxL = n - 1 < 10 ? n - 1 : 10;
    for (uint32_t L = maxL; L >= 3; L--) {
        const int32_t *pat = hist + (n - L);
        for (int64_t j = (int64_t)n - (int64_t)L - 1; j >= 0; j--) {
            if (hist[j] != pat[0]) continue;
            uint32_t i = 1;
            while (i < L && hist[j + i] == pat[i]) i++;
            if (i == L) {
                int cnt = 0;
                while (cnt < maxd && (uint32_t)(j + L + cnt) < n) {
                    out[cnt] = hist[j + L + cnt];
                    cnt++;
                }
                return cnt;
            }
        }
        if (L == 3) break;
    }
    return 0;
}

static uint32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

static int generate_spec_impl(bood_session_t *s, bood_session_t *draft_s,
                              const int32_t *prompt,
                       uint32_t n_prompt, int max_new,
                       const bood_sample_params_t *sp, uint64_t *rng,
                       int draft_max, int32_t *out_tokens,
                       uint64_t *stats, double *prefill_s, double *decode_s) {
    bood_model_t *m = s->model;
    if (!s || !out_tokens || max_new <= 0) return -1;
    if (draft_s && draft_s->model->vocab_size != m->vocab_size)
        draft_s = NULL; /* token ids would be meaningless to the target */
    if (draft_max < 1) draft_max = 1;
    if (draft_max > 32) draft_max = 32;
    uint64_t st[3] = {0, 0, 0};
    double t0 = prof_now_ns_early();
    const float *logits = NULL;
    uint32_t hist_cap = n_prompt + (uint32_t)max_new + (uint32_t)draft_max + 2;
    int32_t *hist = (int32_t *)malloc(hist_cap * sizeof(int32_t));
    if (!hist) return -1;
    if (n_prompt > 0) {
        memcpy(hist, prompt, n_prompt * sizeof(int32_t));
        if (eval_prompt_impl(s, prompt, n_prompt, 0, NULL, &logits) != 0) {
            free(hist); return -1;
        }
    }
    double t1 = prof_now_ns_early();
    if (prefill_s) *prefill_s = (t1 - t0) * 1e-9;
    uint32_t hist_n = n_prompt;
    int out_n = 0;
    int32_t eos = m->eos_id;

    if (sp->temp != 0.0f || n_prompt == 0) {
        /* sampled path: plain decode (draft verification is greedy) */
        while (out_n < max_new && logits) {
            int32_t tok = (int32_t)bood_sample(logits, m->vocab_size, sp,
                                               hist, hist_n, rng);
            if (tok == eos) break;
            out_tokens[out_n++] = tok;
            hist[hist_n++] = tok;
            if (out_n >= max_new) break;
            if (bood_eval_token(s, tok, n_prompt + (uint32_t)out_n - 1,
                                &logits) != 0) break;
        }
        if (stats) memcpy(stats, st, sizeof(st));
        if (decode_s) *decode_s = (prof_now_ns_early() - t1) * 1e-9;
        free(hist);
        return out_n;
    }

    float *all_logits = (float *)malloc((size_t)(draft_max + 1) *
                                        m->vocab_size * sizeof(float));
    int32_t *draft = (int32_t *)malloc(sizeof(int32_t) * draft_max);
    if (!all_logits || !draft) { free(all_logits); free(draft); free(hist); return -1; }

    int32_t pending = (int32_t)argmax_f32(logits, m->vocab_size);
    int done = 0;
    uint32_t draft_sync = 0; /* draft KV is valid for hist[0..draft_sync) */
    const float *dlogits = NULL;
    while (out_n < max_new && !done) {
        int32_t nt = pending;
        if (nt == eos) break;
        out_tokens[out_n++] = nt;
        hist[hist_n++] = nt;
        if (out_n >= max_new) break;
        uint32_t pos = hist_n - 1; /* position of nt (unevaluated) */
        if (pos >= s->n_ctx) break;
        int k = 0;
        if (draft_s) {
            /* Sync draft KV to hist[0..hist_n): positions in
               [draft_sync, hist_n) are unfed or hold tokens rejected
               last round; re-feeding the correct tokens overwrites
               them. Then draft greedily up to draft_max tokens. */
            if (draft_sync < hist_n &&
                eval_prompt_impl(draft_s, hist + draft_sync,
                                 hist_n - draft_sync, draft_sync,
                                 NULL, &dlogits) != 0) {
                done = 1; break;
            }
            draft_sync = hist_n;
            uint32_t kmax = (uint32_t)draft_max;
            if (hist_n + kmax > draft_s->n_ctx)
                kmax = draft_s->n_ctx > hist_n ? draft_s->n_ctx - hist_n : 0;
            int32_t deos = draft_s->model->eos_id;
            int32_t dtok = (int32_t)argmax_f32(dlogits, m->vocab_size);
            while (k < (int)kmax && dlogits) {
                draft[k++] = dtok;
                if (dtok == deos || k >= (int)kmax) break;
                if (bood_eval_token(draft_s, dtok,
                                    hist_n + (uint32_t)k - 1,
                                    &dlogits) != 0) break;
                dtok = (int32_t)argmax_f32(dlogits, m->vocab_size);
            }
        } else {
            k = find_draft(hist, hist_n, draft, draft_max);
        }
        if (pos + 1 + (uint32_t)k > s->n_ctx)
            k = (int)(s->n_ctx - pos - 1);
        if (k < 0) k = 0;
        /* batch = [nt, draft...] (drafts live in their own buffer) */
        int32_t batch[33];
        batch[0] = nt;
        for (int i = 0; i < k; i++) batch[1 + i] = draft[i];
        if (eval_prompt_impl(s, batch, (uint32_t)k + 1, pos,
                             all_logits, &logits) != 0) {
            done = 1; break;
        }
        st[0]++; st[1] += (uint64_t)k;
        int m_acc = 0;
        while (m_acc < k) {
            uint32_t pred = argmax_f32(all_logits + (size_t)m_acc * m->vocab_size,
                                       m->vocab_size);
            if ((int32_t)pred != draft[m_acc]) break;
            m_acc++;
        }
        st[2] += (uint64_t)m_acc;
        for (int i = 0; i < m_acc && out_n < max_new; i++) {
            if (draft[i] == eos) { done = 1; break; }
            out_tokens[out_n++] = draft[i];
            hist[hist_n++] = draft[i];
        }
        if (done || out_n >= max_new) break;
        pending = (int32_t)argmax_f32(all_logits + (size_t)m_acc * m->vocab_size,
                                      m->vocab_size);
    }
    if (stats) memcpy(stats, st, sizeof(st));
    s->spec_stats[0] += st[0]; s->spec_stats[1] += st[1]; s->spec_stats[2] += st[2];
    if (decode_s) *decode_s = (prof_now_ns_early() - t1) * 1e-9;
    free(all_logits); free(draft); free(hist);
    return out_n;
}

int bood_generate_spec(bood_session_t *s, const int32_t *prompt,
                       uint32_t n_prompt, int max_new,
                       const bood_sample_params_t *sp, uint64_t *rng,
                       int draft_max, int32_t *out_tokens,
                       uint64_t *stats, double *prefill_s, double *decode_s) {
    return generate_spec_impl(s, NULL, prompt, n_prompt, max_new, sp, rng,
                              draft_max, out_tokens, stats, prefill_s, decode_s);
}

int bood_generate_spec_model(bood_session_t *s, bood_session_t *draft_s,
                             const int32_t *prompt,
                             uint32_t n_prompt, int max_new,
                             const bood_sample_params_t *sp, uint64_t *rng,
                             int draft_max, int32_t *out_tokens,
                             uint64_t *stats, double *prefill_s, double *decode_s) {
    return generate_spec_impl(s, draft_s, prompt, n_prompt, max_new, sp, rng,
                              draft_max, out_tokens, stats, prefill_s, decode_s);
}
