/* llama.cpp logit/token dump for tools/gate_check.py: loads a GGUF
 * with libllama, feeds fixed token ids, prints the top-5 logits
 * after the prompt and the greedy continuation. Requires a built
 * llama.cpp checkout (build/bin/libllama.{so,a}); see gate_check.py.
 *
 * Usage: llama_logits MODEL NPROMPT GEN
 * Output: "TOP5 id:val ..." then "IDS id id ..."
 */
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void quiet(ggml_log_level lvl, const char *text, void *ud) {
    (void)lvl; (void)text; (void)ud;
}
static int argmaxf(const float *x, int n) {
    int bi = 0; float bv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > bv) { bv = x[i]; bi = i; }
    return bi;
}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL NPROMPT GEN\n", argv[0]); return 2; }
    const char *path = argv[1];
    int nprompt = atoi(argv[2]);
    int gen = atoi(argv[3]);
    llama_log_set(quiet, NULL);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model *model = llama_model_load_from_file(path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    llama_batch b = llama_batch_init(nprompt + gen, 0, 1);
    int32_t *prompt = (int32_t *)malloc((size_t)nprompt * sizeof(int32_t));
    for (int i = 0; i < nprompt; i++) prompt[i] = (10 + 7 * i) % 300;
    b.n_tokens = nprompt;
    for (int i = 0; i < nprompt; i++) {
        b.token[i] = prompt[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == nprompt - 1);
    }
    if (llama_decode(ctx, b)) { fprintf(stderr, "decode prompt failed\n"); return 1; }
    float *logits = llama_get_logits_ith(ctx, nprompt - 1);
    char *taken = (char *)calloc((size_t)nv, 1);
    printf("TOP5");
    for (int k = 0; k < 5; k++) {
        int bi = -1; float bv = -1e30f;
        for (int i = 0; i < nv; i++) {
            if (!taken[i] && logits[i] > bv) { bv = logits[i]; bi = i; }
        }
        if (bi < 0) break;
        taken[bi] = 1;
        printf(" %d:%.6f", bi, (double)bv);
    }
    printf("\nIDS");
    int cur = argmaxf(logits, nv);
    for (int g = 0; g < gen; g++) {
        printf(" %d", cur);
        b.n_tokens = 1;
        b.token[0] = cur;
        b.pos[0] = nprompt + g;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        if (llama_decode(ctx, b)) break;
        cur = argmaxf(llama_get_logits_ith(ctx, 0), nv);
    }
    printf("\n");
    return 0;
}
