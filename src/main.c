/* Bood CLI: run | bench | serve | tokens | info */
#include "bood.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

typedef struct {
    const char *model;
    const char *prompt;
    const char *prompt_tokens;
    int predict;
    int threads;
    uint32_t ctx;
    float temp, top_p, repeat_penalty;
    int top_k, repeat_last_n;
    int chat; /* -1 auto, 0 off, 1 on */
    int rope_mode;
    uint64_t seed;
    const char *host;
    int port;
    bool verbose;
    bool debug_logits;
    bool print_ids;
    int spec_draft; /* >0: speculation draft length (--spec N) */
    const char *draft_model; /* optional draft GGUF for --spec (else n-gram lookup) */
} opts_t;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void usage(const char *argv0) {
    fprintf(stderr,
        "Bood — fast LLM inference (CPU now, GPU-ready)\n"
        "Usage:\n"
        "  %s run   -m MODEL.gguf -p \"PROMPT\" [options]\n"
        "  %s bench -m MODEL.gguf [-p \"PROMPT\"] -n 256\n"
        "  %s serve -m MODEL.gguf --port 8080\n"
        "  %s tokens -m MODEL.gguf -p \"TEXT\"\n"
        "  %s info  -m MODEL.gguf\n"
        "Options:\n"
        "  -m, --model PATH        GGUF model (F32/F16/Q4_0/Q8_0/Q2_K..Q6_K)\n"
        "  -p, --prompt TEXT       prompt text\n"
        "      --prompt-tokens IDS comma-separated token ids (debug/testing)\n"
        "  -n, --predict N         tokens to generate (default 128)\n"
        "  -t, --threads N         CPU threads (default: all cores)\n"
        "  -c, --ctx N             KV cache size (default min(model, 4096))\n"
        "      --temp F            temperature, 0 = greedy (default 0.7)\n"
        "      --top-k N           (default 40)   --top-p F (default 0.95)\n"
        "      --repeat-penalty F  (default 1.0 = off), --repeat-last-n N (64)\n"
        "      --seed N\n"
        "      --chat / --no-chat  ChatML template (default: on for Qwen)\n"
        "      --rope MODE         auto (default, by arch) | interleaved | neox\n"
        "      --host ADDR         serve bind address (default 0.0.0.0)\n"
        "      --port N            serve port (default 8080)\n"
        "  -v, --verbose           model/timing info to stderr\n"
        "      --debug-logits      print top-5 logits after the prompt\n"
        "      --print-ids         print generated token ids to stderr\n"
        "      --spec N            speculative decoding, draft up to N tokens\n"
        "                        (greedy only; env BOOD_SPEC=N)\n"
        "      --draft-model PATH  draft model for --spec (classic speculative\n"
        "                        decoding; else n-gram lookup drafts).\n"
        "                        Draft vocab must match the target model.\n",
        argv0, argv0, argv0, argv0, argv0);
}

static bool parse_opts(int argc, char **argv, int start, opts_t *o, const char **cmd) {
    *cmd = argv[start];
    o->model = NULL; o->prompt = NULL; o->prompt_tokens = NULL;
    o->predict = 128; o->threads = 0; o->ctx = 0;
    o->temp = 0.7f; o->top_p = 0.95f; o->top_k = 40;
    o->repeat_penalty = 1.0f; o->repeat_last_n = 64;
    o->chat = -1; o->rope_mode = BOOD_ROPE_AUTO;
    o->seed = 1234; o->host = "0.0.0.0"; o->port = 8080;
    o->verbose = false; o->debug_logits = false; o->print_ids = false;
    o->draft_model = NULL;
    { const char *se = getenv("BOOD_SPEC"); o->spec_draft = se ? atoi(se) : 0; }
    for (int i = start + 1; i < argc; i++) {
        const char *a = argv[i];
        /* Missing value -> "" (atoi/atof/strtoull-safe, no NULL deref);
           downstream empty-model/prompt checks reject it where needed. */
        #define ARG_VAL() (i + 1 < argc ? argv[++i] : (char *)"")
        if (!strcmp(a, "-m") || !strcmp(a, "--model")) { o->model = ARG_VAL(); }
        else if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) { o->prompt = ARG_VAL(); }
        else if (!strcmp(a, "--prompt-tokens")) { o->prompt_tokens = ARG_VAL(); }
        else if (!strcmp(a, "-n") || !strcmp(a, "--predict")) { o->predict = atoi(ARG_VAL()); }
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) { o->threads = atoi(ARG_VAL()); }
        else if (!strcmp(a, "-c") || !strcmp(a, "--ctx")) { o->ctx = (uint32_t)atoi(ARG_VAL()); }
        else if (!strcmp(a, "--temp")) { o->temp = (float)atof(ARG_VAL()); }
        else if (!strcmp(a, "--top-k")) { o->top_k = atoi(ARG_VAL()); }
        else if (!strcmp(a, "--top-p")) { o->top_p = (float)atof(ARG_VAL()); }
        else if (!strcmp(a, "--repeat-penalty")) { o->repeat_penalty = (float)atof(ARG_VAL()); }
        else if (!strcmp(a, "--repeat-last-n")) { o->repeat_last_n = atoi(ARG_VAL()); }
        else if (!strcmp(a, "--seed")) { o->seed = strtoull(ARG_VAL(), NULL, 10); }
        else if (!strcmp(a, "--chat")) { o->chat = 1; }
        else if (!strcmp(a, "--no-chat")) { o->chat = 0; }
        else if (!strcmp(a, "--greedy")) { o->temp = 0.0f; }
        else if (!strcmp(a, "--rope")) {
            const char *v = ARG_VAL();
            if (v && !strcmp(v, "neox")) o->rope_mode = BOOD_ROPE_NEOX;
            else if (v && !strcmp(v, "auto")) o->rope_mode = BOOD_ROPE_AUTO;
            else if (v && !strcmp(v, "interleaved")) o->rope_mode = BOOD_ROPE_INTERLEAVED;
            else { fprintf(stderr, "unknown --rope mode '%s'\n", v ? v : ""); return false; }
        }
        else if (!strcmp(a, "--host")) { o->host = ARG_VAL(); }
        else if (!strcmp(a, "--port")) { o->port = atoi(ARG_VAL()); }
        else if (!strcmp(a, "-v") || !strcmp(a, "--verbose")) { o->verbose = true; }
        else if (!strcmp(a, "--debug-logits")) { o->debug_logits = true; }
        else if (!strcmp(a, "--print-ids")) { o->print_ids = true; }
        else if (!strcmp(a, "--spec")) { o->spec_draft = atoi(ARG_VAL()); }
        else if (!strcmp(a, "--draft-model")) { o->draft_model = ARG_VAL(); }
        else { fprintf(stderr, "unknown option '%s'\n", a); return false; }
        #undef ARG_VAL
    }
    return o->model != NULL;
}

static void print_model_info(bood_model_t *m, double load_s) {
    fprintf(stderr,
        "[bood] arch=%s layers=%u embd=%u ff=%u heads=%u kv_heads=%u head_dim=%u\n"
        "[bood] ctx(model)=%u vocab=%u rope_base=%.0f eps=%.1e rope_dim=%u\n"
        "[bood] tokenizer=%s pre=%s tokens=%u merges=%u bos=%d eos=%d pad=%d\n"
        "[bood] tensors=%u load=%.2fs\n",
        m->arch, m->n_layer, m->n_embd, m->n_ff, m->n_head, m->n_head_kv, m->head_dim,
        m->n_ctx, m->vocab_size, (double)m->rope_freq_base, (double)m->rms_eps, m->rope_dim,
        m->tok_model, m->tok_pre, m->tok_n, m->n_merges, m->bos_id, m->eos_id, m->pad_id,
        m->n_tensors, load_s);
}

static char *build_prompt(bood_model_t *m, const opts_t *o) {
    int use_chat = o->chat;
    if (use_chat < 0)
        use_chat = (strstr(m->arch, "qwen") != NULL); /* ChatML models */
    if (!use_chat) return strdup(o->prompt ? o->prompt : "");
    const char *tpl =
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n%s<|im_end|>\n"
        "<|im_start|>assistant\n";
    size_t need = strlen(tpl) + strlen(o->prompt) + 1;
    char *buf = (char *)malloc(need);
    snprintf(buf, need, tpl, o->prompt);
    return buf;
}

static int32_t *parse_token_ids(const char *s, uint32_t *n_out) {
    uint32_t cap = 64, n = 0;
    int32_t *arr = (int32_t *)malloc(cap * sizeof(int32_t));
    const char *p = s;
    while (*p) {
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (n == cap) { cap *= 2; arr = (int32_t *)realloc(arr, cap * sizeof(int32_t)); }
        arr[n++] = (int32_t)v;
        p = end;
        if (*p == ',') p++;
    }
    *n_out = n;
    return arr;
}

static void print_top_logits(const float *logits, uint32_t vocab, int k) {
    /* simple selection of top-k by repeated max (k small) */
    char *used = (char *)calloc(vocab, 1);
    for (int j = 0; j < k; j++) {
        uint32_t best = 0; bool found = false;
        for (uint32_t i = 0; i < vocab; i++) {
            if (used[i]) continue;
            if (!found || logits[i] > logits[best]) { best = i; found = true; }
        }
        if (!found) break;
        used[best] = 1;
        fprintf(stderr, "  logit[%u] = %.6f\n", best, (double)logits[best]);
    }
    free(used);
}

/* shared generation loop; returns generated count */
static int generate(bood_session_t *sess, bood_model_t *m,
                    const int32_t *prompt_toks, uint32_t n_prompt,
                    const opts_t *o, bool print_out,
                    double *prefill_s, double *decode_s) {
    bood_sample_params_t sp = { o->temp, o->top_p, o->top_k,
                                o->repeat_penalty, o->repeat_last_n };
    uint64_t rng = o->seed ? o->seed : 0x1234567ULL;
    if (o->spec_draft > 0 || o->draft_model) {
        int32_t *outt = (int32_t *)malloc((size_t)(o->predict > 0 ? o->predict : 1) * sizeof(int32_t));
        uint64_t stats[3] = {0, 0, 0};
        double pf = 0, dc = 0;
        bood_model_t *dm = NULL;
        bood_session_t *ds = NULL;
        if (o->draft_model) {
            char err[256] = {0};
            if (bood_model_load(o->draft_model, &dm, err, sizeof err) != 0 || !dm ||
                dm->vocab_size != m->vocab_size) {
                fprintf(stderr, "[bood] draft model %s: %s (vocab must match target %u)\n",
                        o->draft_model, err, m->vocab_size);
                if (dm) bood_model_free(dm);
                free(outt);
                return -1;
            }
            ds = bood_session_new(dm, sess->n_ctx, o->threads, o->rope_mode,
                                  err, sizeof err);
            if (!ds) {
                fprintf(stderr, "[bood] draft session: %s\n", err);
                bood_model_free(dm);
                free(outt);
                return -1;
            }
        }
        int gen = bood_generate_spec_model(sess, ds, prompt_toks, n_prompt,
                                           o->predict,
                                           &sp, &rng,
                                           o->spec_draft > 0 ? o->spec_draft : 4,
                                           outt, stats, &pf, &dc);
        if (ds) bood_session_free(ds);
        if (dm) bood_model_free(dm);
        if (gen < 0) { free(outt); return -1; }
        *prefill_s = pf; *decode_s = dc;
        if (print_out) {
            char *piece = NULL; uint32_t plen = 0, pcap = 0;
            for (int i = 0; i < gen; i++) {
                plen = 0;
                if (bood_token_bytes(m, outt[i], true, &piece, &plen, &pcap) == 0 && plen)
                    fwrite(piece, 1, plen, stdout);
                if (o->print_ids)
                    fprintf(stderr, "[bood] tok %d at pos %u\n", outt[i],
                            n_prompt + (uint32_t)i);
            }
            fflush(stdout);
            free(piece);
        }
        fprintf(stderr,
            "[bood] spec rounds=%llu drafted=%llu accepted=%llu "
            "accept=%.1f%% tok/round=%.2f\n",
            (unsigned long long)stats[0], (unsigned long long)stats[1],
            (unsigned long long)stats[2],
            stats[1] ? 100.0 * (double)stats[2] / (double)stats[1] : 0.0,
            stats[0] ? (double)gen / (double)stats[0] : 0.0);
        free(outt);
        return gen;
    }
    uint32_t hist_cap = n_prompt + (uint32_t)o->predict + 16;
    int32_t *history = (int32_t *)malloc(hist_cap * sizeof(int32_t));
    uint32_t hist_n = 0;
    memcpy(history, prompt_toks, n_prompt * sizeof(int32_t));
    hist_n = n_prompt;

    const float *logits = NULL;
    double t0 = now_s();
    /* batched prefill (matmat over chunks of prompt tokens); falls back
       to per-token matvecs inside bood_matmat for unsupported types */
    if (n_prompt > 0 &&
        bood_eval_prompt(sess, prompt_toks, n_prompt, 0, &logits) != 0) {
        fprintf(stderr, "[bood] prompt eval failed (ctx=%u)\n", sess->n_ctx);
        free(history);
        return -1;
    }
    double t1 = now_s();
    *prefill_s = t1 - t0;
    if (o->debug_logits && logits) {
        fprintf(stderr, "[bood] top-5 logits after prompt:\n");
        print_top_logits(logits, m->vocab_size, 5);
    }
    if (logits && getenv("BOOD_DUMP_LOGITS")) { /* test/debug hook */
        FILE *f = fopen(getenv("BOOD_DUMP_LOGITS"), "wb");
        if (f) { fwrite(logits, sizeof(float), m->vocab_size, f); fclose(f); }
    }

    int generated = 0;
    char *piece = NULL; uint32_t piece_len = 0, piece_cap = 0;
    double tdec0 = now_s();
    for (int n = 0; n < o->predict; n++) {
        uint32_t pos = n_prompt + (uint32_t)n;
        if (!logits || pos > sess->n_ctx) break;
        int32_t tok = (int32_t)bood_sample(logits, m->vocab_size, &sp,
                                           history, hist_n, &rng);
        if (o->print_ids) fprintf(stderr, "[bood] tok %d at pos %u\n", tok, pos);
        if (tok == m->eos_id) break;
        if (print_out) {
            piece_len = 0;
            if (bood_token_bytes(m, tok, true, &piece, &piece_len, &piece_cap) == 0 && piece_len)
                fwrite(piece, 1, piece_len, stdout);
            fflush(stdout);
        }
        history[hist_n++] = tok;
        generated++;
        if (n + 1 >= o->predict) break;
        if (bood_eval_token(sess, tok, pos, &logits) != 0) break;
    }
    double t2 = now_s();
    *decode_s = t2 - tdec0;
    free(piece);
    free(history);
    return generated;
}

static int cmd_run(bood_model_t *m, const opts_t *o, uint32_t ctx) {
    char err[256];
    bood_session_t *sess = bood_session_new(m, ctx, o->threads, o->rope_mode, err, sizeof err);
    if (!sess) { fprintf(stderr, "[bood] %s\n", err); return 1; }

    int32_t *ptoks = NULL; uint32_t nptoks = 0;
    char *prompt_text = NULL;
    if (o->prompt_tokens) {
        ptoks = parse_token_ids(o->prompt_tokens, &nptoks);
    } else {
        prompt_text = build_prompt(m, o);
        if (bood_tokenize(m, prompt_text, false, &ptoks, &nptoks) != 0) {
            fprintf(stderr, "[bood] tokenization failed (unsupported tokenizer model '%s'? "
                            "try --prompt-tokens)\n", m->tok_model);
            return 1;
        }
    }
    if (o->verbose)
        fprintf(stderr, "[bood] prompt tokens=%u predict=%d ctx=%u threads=%d temp=%.2f\n",
                nptoks, o->predict, ctx,
                o->threads ? o->threads :
#if defined(_OPENMP)
                omp_get_max_threads()
#else
                1
#endif
                , (double)o->temp);
    if (nptoks + (uint32_t)o->predict > ctx) {
        fprintf(stderr, "[bood] prompt+predict (%u) exceeds ctx (%u); raise -c\n",
                nptoks + (uint32_t)o->predict, ctx);
        return 1;
    }
    double pre = 0, dec = 0;
    int gen = generate(sess, m, ptoks, nptoks, o, true, &pre, &dec);
    if (gen < 0) return 1;
    fprintf(stderr,
        "\n[bood] generated=%d prefill=%.1f tok/s (%.3fs) decode=%.2f tok/s (%.3fs)\n",
        gen, nptoks / (pre > 0 ? pre : 1e-9), pre,
        gen / (dec > 0 ? dec : 1e-9), dec);
    if (sess->prof.on) bood_prof_dump(sess);
    free(ptoks); free(prompt_text);
    bood_session_free(sess);
    return 0;
}

static int cmd_bench(bood_model_t *m, const opts_t *o, uint32_t ctx) {
    opts_t bo = *o;
    bo.temp = 0.0f; /* greedy: isolates engine throughput */
    if (!bo.prompt && !bo.prompt_tokens) bo.prompt = "The capital of France is";
    return cmd_run(m, &bo, ctx);
}

static int cmd_tokens(bood_model_t *m, const opts_t *o) {
    if (!o->prompt) { fprintf(stderr, "[bood] tokens requires -p\n"); return 1; }
    int32_t *toks = NULL; uint32_t n = 0;
    if (bood_tokenize(m, o->prompt, false, &toks, &n) != 0) {
        fprintf(stderr, "[bood] tokenization failed\n"); return 1;
    }
    printf("n_tokens=%u\n", n);
    for (uint32_t i = 0; i < n; i++) {
        char *piece = NULL; uint32_t plen = 0, pcap = 0;
        bood_token_bytes(m, toks[i], false, &piece, &plen, &pcap);
        printf("%6d  \"", toks[i]);
        for (uint32_t j = 0; j < plen; j++) {
            unsigned char c = (unsigned char)piece[j];
            if (c == '\n') printf("\\n");
            else if (c == '"') printf("\\\"");
            else if (c >= 32 && c < 127) putchar(c);
            else printf("\\x%02x", c);
        }
        printf("\"\n");
        free(piece);
    }
    free(toks);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    opts_t o; const char *cmd = NULL;
    /* allow `bood -m model.gguf -p ...` as shorthand for run */
    bool implicit_run = (argc > 1 && argv[1][0] == '-');
    if (!parse_opts(argc, argv, implicit_run ? 0 : 1, &o, &cmd)) {
        if (implicit_run) { usage(argv[0]); return 2; }
        /* parse_opts with start=0 reads argv[0] as cmd; handled below */
        if (!o.model) { usage(argv[0]); return 2; }
    }
    if (implicit_run) cmd = "run";

    double t0 = now_s();
    bood_model_t *model = NULL;
    char err[512];
    if (bood_model_load(o.model, &model, err, sizeof err) != 0) {
        fprintf(stderr, "[bood] %s\n", err);
        return 1;
    }
    double load_s = now_s() - t0;
    if (o.verbose) print_model_info(model, load_s);

    uint32_t ctx = o.ctx ? o.ctx : model->n_ctx;
    if (ctx > model->n_ctx) ctx = model->n_ctx;
    if (ctx > 4096 && !o.ctx) ctx = 4096;

    int rc = 1;
    if (!strcmp(cmd, "run")) rc = cmd_run(model, &o, ctx);
    else if (!strcmp(cmd, "bench")) rc = cmd_bench(model, &o, ctx);
    else if (!strcmp(cmd, "tokens")) rc = cmd_tokens(model, &o);
    else if (!strcmp(cmd, "info")) { print_model_info(model, load_s); rc = 0; }
    else if (!strcmp(cmd, "serve")) {
        bood_sample_params_t sp = { o.temp, o.top_p, o.top_k, o.repeat_penalty, o.repeat_last_n };
        rc = bood_server_run(model, o.host, o.port, ctx, o.threads, o.rope_mode, &sp, o.predict);
    } else {
        fprintf(stderr, "[bood] unknown command '%s'\n", cmd);
        usage(argv[0]);
        rc = 2;
    }
    bood_model_free(model);
    return rc;
}
