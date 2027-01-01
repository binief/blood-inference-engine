/* FFI-friendly API: the contract the Blood wrapper (../blood/) calls.
 *
 * Blood (like Rust/Python/Go FFI) is happiest with boring C signatures:
 * opaque handles, pointers + lengths, int32 return codes. Everything
 * fancy (GGUF parsing, KV cache, kernels) stays behind this door.
 */
#include "bood.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    bood_model_t *model;
    bood_session_t *session;
} bood_handle_t;

uint64_t bood_open(const char *path, int ctx, int n_threads) {
    char err[256];
    bood_model_t *m = NULL;
    if (bood_model_load(path, &m, err, sizeof err) != 0) {
        fprintf(stderr, "[bood-ffi] %s\n", err);
        return 0;
    }
    uint32_t n_ctx = ctx > 0 ? (uint32_t)ctx : m->n_ctx;
    if (n_ctx > m->n_ctx) n_ctx = m->n_ctx;
    if (n_ctx > 4096) n_ctx = 4096;
    bood_session_t *s = bood_session_new(m, n_ctx, n_threads,
                                         BOOD_ROPE_AUTO, err, sizeof err);
    if (!s) {
        fprintf(stderr, "[bood-ffi] %s\n", err);
        bood_model_free(m);
        return 0;
    }
    /* tokenizer hash tables are built lazily on first use */
    bood_handle_t *h = (bood_handle_t *)calloc(1, sizeof(bood_handle_t));
    h->model = m; h->session = s;
    return (uint64_t)(uintptr_t)h;
}

int bood_generate(uint64_t handle, const char *prompt, int max_tokens,
                  float temp, char *out, int out_cap) {
    bood_handle_t *h = (bood_handle_t *)(uintptr_t)handle;
    if (!h || !h->model || !out || out_cap <= 0) return -1;
    out[0] = '\0';
    bood_model_t *m = h->model;
    bood_session_t *sess = h->session;

    int32_t *ptoks = NULL; uint32_t nptoks = 0;
    if (bood_tokenize(m, prompt, false, &ptoks, &nptoks) != 0) return -2;
    if (nptoks == 0 || nptoks + (uint32_t)max_tokens > sess->n_ctx) {
        free(ptoks);
        return -3;
    }
    bood_sample_params_t sp = { temp, 0.95f, 40, 1.0f, 64 };
    uint64_t rng = 0x5eed1234ULL;
    int32_t *history = (int32_t *)malloc((nptoks + (uint32_t)max_tokens + 16) * sizeof(int32_t));
    memcpy(history, ptoks, nptoks * sizeof(int32_t));
    uint32_t hist_n = nptoks;

    const float *logits = NULL;
    for (uint32_t i = 0; i < nptoks; i++) {
        if (bood_eval_token(sess, ptoks[i], i, &logits) != 0) {
            free(ptoks); free(history); return -4;
        }
    }
    int done = 0;
    int written = 0;
    char *piece = NULL; uint32_t plen = 0, pcap = 0;
    for (int n = 0; n < max_tokens; n++) {
        if (!logits) break;
        int32_t tok = (int32_t)bood_sample(logits, m->vocab_size, &sp, history, hist_n, &rng);
        if (tok == m->eos_id) break;
        plen = 0;
        if (bood_token_bytes(m, tok, true, &piece, &plen, &pcap) == 0) {
            int room = out_cap - 1 - written;
            if (room > 0) {
                uint32_t copy = plen < (uint32_t)room ? plen : (uint32_t)room;
                memcpy(out + written, piece, copy);
                written += (int)copy;
                out[written] = '\0';
            }
        }
        history[hist_n++] = tok;
        done++;
        if (n + 1 >= max_tokens) break;
        if (bood_eval_token(sess, tok, nptoks + (uint32_t)n, &logits) != 0) break;
    }
    free(piece); free(ptoks); free(history);
    return done;
}

int bood_model_info(uint64_t handle, char *out, int out_cap) {
    bood_handle_t *h = (bood_handle_t *)(uintptr_t)handle;
    if (!h || !h->model || !out || out_cap <= 0) return -1;
    bood_model_t *m = h->model;
    return snprintf(out, (size_t)out_cap,
                    "%s layers=%u embd=%u ff=%u heads=%u kv=%u vocab=%u ctx=%u",
                    m->arch, m->n_layer, m->n_embd, m->n_ff, m->n_head,
                    m->n_head_kv, m->vocab_size, m->n_ctx);
}

void bood_close(uint64_t handle) {
    bood_handle_t *h = (bood_handle_t *)(uintptr_t)handle;
    if (!h) return;
    bood_session_free(h->session);
    bood_model_free(h->model);
    free(h);
}
