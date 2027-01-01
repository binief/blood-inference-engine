/* Minimal OpenAI-compatible HTTP server (no dependencies, raw sockets).
 *
 *   GET  /health                 -> {"status":"ok", ...}
 *   POST /v1/completions         -> {prompt, max_tokens, temperature...}
 *   POST /v1/chat/completions    -> {messages:[...], max_tokens...}
 *
 * Continuous batching: requests are served concurrently by a
 * token-interleaved scheduler over a small session pool (see the
 * scheduler section below); prefill still blocks the loop.
 * stream=true is supported as SSE (text/event-stream chunks, proper
 * UTF-8-safe deltas, [DONE] terminator). Chat prompts are built from
 * the full message history as ChatML.
 */
#include "bood.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>

static int send_all_rc(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, 0);
        if (n <= 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static void send_all(int fd, const char *buf, size_t len) {
    (void)send_all_rc(fd, buf, len);
}

static void respond_json(int fd, int status, const char *body) {
    const char *status_txt = status == 200 ? "OK" : status == 400 ? "Bad Request"
                           : status == 404 ? "Not Found"
                           : status == 405 ? "Method Not Allowed" : "Error";
    char head[256];
    int hn = snprintf(head, sizeof head,
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
        status, status_txt, strlen(body));
    send_all(fd, head, (size_t)hn);
    send_all(fd, body, strlen(body));
}

static void respond_error(int fd, int status, const char *msg) {
    char *esc = NULL;
    size_t elen = 0, ecap = 0;
    for (const char *p = msg; *p; p++) {
        char tmp[8]; int tl;
        if (*p == '"') { tmp[0] = '\\'; tmp[1] = '"'; tmp[2] = 0; tl = 2; }
        else if (*p == '\\') { tmp[0] = '\\'; tmp[1] = '\\'; tmp[2] = 0; tl = 2; }
        else { tmp[0] = *p; tmp[1] = 0; tl = 1; }
        if (elen + tl + 1 > ecap) {
            ecap = (elen + tl + 1) * 2 + 64;
            esc = (char *)realloc(esc, ecap);
        }
        memcpy(esc + elen, tmp, (size_t)tl); elen += (size_t)tl;
    }
    if (!esc) { esc = strdup(""); elen = 0; }
    esc[elen] = '\0';
    char body[1024];
    snprintf(body, sizeof body,
             "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", esc);
    free(esc);
    respond_json(fd, status, body);
}

/* JSON string escaping into buf (returns bytes written). Byte-level
   tokenizers can emit partial/invalid UTF-8 sequences; JSON strings
   must be valid Unicode, so invalid bytes become U+FFFD. */
static size_t json_escape_into(const char *s, size_t len, char *out, size_t cap) {
    size_t o = 0, i = 0;
    while (i < len && o + 7 < cap) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 0x80) { /* validate a multi-byte UTF-8 sequence */
            size_t need = (c & 0xe0) == 0xc0 ? 2 : (c & 0xf0) == 0xe0 ? 3
                        : (c & 0xf8) == 0xf0 ? 4 : 0;
            bool ok = need > 0 && i + need <= len;
            for (size_t k = 1; ok && k < need; k++)
                ok = (((unsigned char)s[i + k]) & 0xc0) == 0x80;
            if (ok) {
                memcpy(out + o, s + i, need);
                o += need; i += need;
            } else {
                o += (size_t)snprintf(out + o, cap - o, "\\ufffd");
                i++;
            }
            continue;
        }
        switch (c) {
        case '"': out[o++] = '\\'; out[o++] = '"'; break;
        case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
        case '\n': out[o++] = '\\'; out[o++] = 'n'; break;
        case '\r': out[o++] = '\\'; out[o++] = 'r'; break;
        case '\t': out[o++] = '\\'; out[o++] = 't'; break;
        default:
            if (c < 0x20) o += (size_t)snprintf(out + o, cap - o, "\\u%04x", c);
            else out[o++] = (char)c;
        }
        i++;
    }
    out[o] = '\0';
    return o;
}

/* Parse a JSON string starting at p (must point at '"'). Returns malloc'ed
   unescaped string and sets *end_pos past the closing quote. NULL on error. */
static char *json_parse_string_at(const char *p, const char **end_pos) {
    if (*p != '"') return NULL;
    p++;
    size_t cap = 256, len = 0;
    char *out = (char *)malloc(cap);
    while (*p && *p != '"') {
        unsigned char c = (unsigned char)*p;
        char enc[4]; int elen = 1;
        if (c == '\\' && p[1]) {
            p++;
            switch (*p) {
            case 'n': enc[0] = '\n'; break;
            case 't': enc[0] = '\t'; break;
            case 'r': enc[0] = '\r'; break;
            case 'b': enc[0] = '\b'; break;
            case 'f': enc[0] = '\f'; break;
            case 'u': {
                unsigned cp = 0;
                for (int i = 0; i < 4 && isxdigit((unsigned char)p[1 + i]); i++) {
                    char h = p[1 + i];
                    cp = cp * 16 + (h <= '9' ? h - '0' : (tolower((unsigned char)h) - 'a' + 10));
                }
                p += 4;
                if (cp < 0x80) { enc[0] = (char)cp; elen = 1; }
                else if (cp < 0x800) {
                    enc[0] = (char)(0xc0 | (cp >> 6));
                    enc[1] = (char)(0x80 | (cp & 0x3f)); elen = 2;
                } else {
                    enc[0] = (char)(0xe0 | (cp >> 12));
                    enc[1] = (char)(0x80 | ((cp >> 6) & 0x3f));
                    enc[2] = (char)(0x80 | (cp & 0x3f)); elen = 3;
                }
                break; }
            default: enc[0] = *p; break;
            }
            p++;
        } else {
            enc[0] = *p; p++;
        }
        if (len + elen + 1 > cap) { cap *= 2; out = (char *)realloc(out, cap); }
        memcpy(out + len, enc, (size_t)elen); len += (size_t)elen;
    }
    if (*p != '"') { free(out); return NULL; }
    p++;
    out[len] = '\0';
    if (end_pos) *end_pos = p;
    return out;
}

/* find "\"key\" <ws>* : <ws>* \"value\"" at or after `from`.
   On success returns malloc'ed value; *after points just past the value. */
static char *json_string_field(const char *from, const char *key,
                               const char **after) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(from, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return json_parse_string_at(p, after);
}

static bool json_number_field(const char *body, const char *key, double *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    char *end;
    double v = strtod(p + 1, &end);
    if (end == p + 1) return false;
    *out = v;
    return true;
}

/* true if body has "key" : true (simple scan, same heuristic class as
   the other field helpers) */
static bool json_bool_field_true(const char *body, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return strncmp(p, "true", 4) == 0;
}

/* Build a ChatML prompt from the full message history (system/user/
   assistant turns, in order). OpenAI clients resend the whole history
   per request, so multi-turn works statelessly. A default system
   prompt is prepended when the history has no system message. */
static char *build_chat_prompt(const char *body) {
    char **roles = NULL, **contents = NULL;
    size_t n = 0, cap = 0;
    bool have_system = false, have_user = false;
    const char *p = body;
    while (1) {
        const char *after_role = NULL;
        char *role = json_string_field(p, "role", &after_role);
        if (!role) break;
        const char *after_content = NULL;
        char *content = json_string_field(after_role, "content", &after_content);
        if (!content) { /* message without string content: skip it */
            free(role);
            p = after_role;
            continue;
        }
        p = after_content;
        if (!strcmp(role, "system")) have_system = true;
        else if (!strcmp(role, "user")) have_user = true;
        else if (strcmp(role, "assistant")) { /* tool/other roles: skip */
            free(role); free(content);
            continue;
        }
        if (n == cap) {
            cap = cap ? cap * 2 : 8;
            roles = (char **)realloc(roles, cap * sizeof(char *));
            contents = (char **)realloc(contents, cap * sizeof(char *));
        }
        roles[n] = role; contents[n] = content; n++;
    }
    if (!have_user) {
        /* shorthand: a bare {"content": "..."} body, single turn */
        char *user = json_string_field(body, "content", NULL);
        for (size_t i = 0; i < n; i++) { free(roles[i]); free(contents[i]); }
        free(roles); free(contents);
        if (!user) return NULL;
        size_t need = strlen(user) + 128;
        char *out = (char *)malloc(need);
        snprintf(out, need,
                 "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                 "<|im_start|>user\n%s<|im_end|>\n"
                 "<|im_start|>assistant\n", user);
        free(user);
        return out;
    }
    size_t need = 256;
    if (!have_system) need += 64;
    for (size_t i = 0; i < n; i++) need += strlen(roles[i]) + strlen(contents[i]) + 64;
    char *out = (char *)malloc(need);
    size_t o = 0;
    if (!have_system)
        o += (size_t)snprintf(out + o, need - o,
                 "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
    for (size_t i = 0; i < n; i++)
        o += (size_t)snprintf(out + o, need - o, "<|im_start|>%s\n%s<|im_end|>\n",
                              roles[i], contents[i]);
    o += (size_t)snprintf(out + o, need - o, "<|im_start|>assistant\n");
    (void)o;
    for (size_t i = 0; i < n; i++) { free(roles[i]); free(contents[i]); }
    free(roles); free(contents);
    return out;
}

/* --- SSE streaming (stream=true) ------------------------------------
   Headers + role chunk are sent lazily on the first token, so a
   prefill failure can still be answered with a plain JSON error.
   Token deltas may split a multi-byte UTF-8 character; such tails are
   held back until the next token completes the character, so every
   SSE chunk is valid UTF-8 on its own. */
typedef struct {
    int fd;
    const char *model;    /* borrowed: server-lifetime string */
    bool is_chat;
    bool started;         /* headers + role chunk sent */
    char *pend;           /* held-back partial UTF-8 tail */
    size_t pend_len, pend_cap;
} stream_ctx_t;

static int stream_start(stream_ctx_t *s) {
    if (s->started) return 0;
    const char *head =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    if (send_all_rc(s->fd, head, strlen(head)) != 0) return -1;
    s->started = true;
    if (s->is_chat) {
        char chunk[1024];
        int n = snprintf(chunk, sizeof chunk,
            "data: {\"id\":\"chatcmpl-bood\",\"object\":\"chat.completion.chunk\",\"created\":0,"
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},"
            "\"finish_reason\":null}]}\n\n", s->model);
        if (n < 0 || send_all_rc(s->fd, chunk, (size_t)n) != 0) return -1;
    }
    return 0;
}

/* One SSE data chunk. finish_reason==NULL: delta chunk with the given
   text; otherwise final chunk with empty delta and that finish reason. */
static int stream_send_text_chunk(stream_ctx_t *s, const char *bytes, size_t len,
                                  const char *finish_reason) {
    /* +16 slack: escape budget is 6 bytes/char worst case and the
       escaper's loop guard needs a few bytes of headroom per char —
       an exact len*6+1 buffer would silently drop short deltas. */
    char *esc = (char *)malloc(len * 6 + 16);
    size_t el = json_escape_into(bytes, len, esc, len * 6 + 16);
    const char *obj = s->is_chat ? "chat.completion.chunk" : "text_completion.chunk";
    size_t cap = el + 768;
    char *msg = (char *)malloc(cap);
    int n;
    /* finish_reason==NULL -> text delta chunk, finish_reason:null.
       Otherwise -> final chunk: empty delta, quoted finish reason. */
    char frbuf[32];
    const char *fr = "null";
    if (finish_reason) {
        snprintf(frbuf, sizeof frbuf, "\"%s\"", finish_reason);
        fr = frbuf;
    }
    if (s->is_chat) {
        n = snprintf(msg, cap,
            "data: {\"id\":\"chatcmpl-bood\",\"object\":\"%s\",\"created\":0,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":%s}]}\n\n",
            obj, s->model, finish_reason ? "" : esc, fr);
    } else {
        n = snprintf(msg, cap,
            "data: {\"id\":\"cmpl-bood\",\"object\":\"%s\",\"created\":0,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":%s}]}\n\n",
            obj, s->model, finish_reason ? "" : esc, fr);
    }
    int rc = (n < 0) ? -1 : send_all_rc(s->fd, msg, (size_t)n);
    free(esc); free(msg);
    return rc;
}

/* Length of the longest prefix of p[0..n) that does not end in the
   middle of a UTF-8 multi-byte sequence. */
static size_t utf8_complete_prefix(const unsigned char *p, size_t n) {
    size_t i = 0, good = 0;
    while (i < n) {
        unsigned char c = p[i];
        size_t l = (c < 0x80) ? 1
                 : (c & 0xe0) == 0xc0 ? 2
                 : (c & 0xf0) == 0xe0 ? 3
                 : (c & 0xf8) == 0xf0 ? 4 : 1; /* invalid lead: pass through */
        if (i + l > n) break;
        i += l; good = i;
    }
    return good;
}

static int stream_on_token(void *v, const char *bytes, size_t len) {
    stream_ctx_t *s = (stream_ctx_t *)v;
    if (stream_start(s) != 0) return -1;
    if (s->pend_len + len > s->pend_cap) {
        size_t ncap = (s->pend_len + len) * 2 + 64;
        s->pend = (char *)realloc(s->pend, ncap);
        s->pend_cap = ncap;
    }
    memcpy(s->pend + s->pend_len, bytes, len);
    s->pend_len += len;
    size_t good = utf8_complete_prefix((const unsigned char *)s->pend, s->pend_len);
    if (good == 0) return 0;
    int rc = stream_send_text_chunk(s, s->pend, good, NULL);
    memmove(s->pend, s->pend + good, s->pend_len - good);
    s->pend_len -= good;
    return rc;
}

static int stream_finish(stream_ctx_t *s, const char *finish_reason) {
    if (stream_start(s) != 0) return -1;
    int rc = 0;
    if (s->pend_len > 0) { /* flush any held-back tail as-is */
        rc |= stream_send_text_chunk(s, s->pend, s->pend_len, NULL);
        s->pend_len = 0;
    }
    rc |= stream_send_text_chunk(s, "", 0, finish_reason);
    const char *done = "data: [DONE]\n\n";
    rc |= send_all_rc(s->fd, done, strlen(done));
    return rc;
}

/* --- continuous batching: token-interleaved scheduler -----------------
   Requests are accepted concurrently (poll-driven). Each in-flight
   request owns a session from a small pool; the scheduler advances
   every generating request by one token per round, so a new request
   gets its prefill and starts streaming without waiting for earlier
   generations to finish. Prefill is chunked too: each round advances
   a prefilling request by one BOOD_PREFILL_CHUNK slice, so a long
   prompt stalls peers by at most one slice instead of its whole
   prefill. Evaluations still run sequentially on the shared OpenMP
   pool, so aggregate token throughput is unchanged —
   this buys latency/fairness under concurrent clients, not FLOPs.
   The pool is capped so total KV-cache memory stays bounded
   (~1 GiB across sessions, 1..4 sessions). */
#define BOOD_MAX_CLIENTS 16
#define BOOD_MAX_REQ (1u << 20)

typedef enum { CL_FREE, CL_READ, CL_QUEUED, CL_PREFILL, CL_GEN } cl_state_t;

typedef struct {
    int fd;
    cl_state_t state;
    /* inbound request accumulation (CL_READ) */
    char *req;
    size_t len;
    long content_length;
    bool headers_done;
    /* parsed job (CL_QUEUED/CL_PREFILL/CL_GEN) */
    char *prompt;
    bool is_chat, stream;
    bood_sample_params_t sp;
    int max_tokens;
    /* generation state (CL_PREFILL/CL_GEN) */
    bood_session_t *sess;
    int32_t *ptoks;
    uint32_t nptoks;
    int32_t *history;
    uint32_t hist_n;
    uint64_t rng;
    const float *logits;
    uint32_t eval_pos; /* position for the next bood_eval_token */
    uint32_t prefill_pos; /* prompt tokens prefilled so far (CL_PREFILL) */
    int32_t done;      /* completion tokens produced so far */
    char *out;         /* non-stream text accumulation */
    uint32_t out_len, out_cap;
    bool cache_saved;  /* client_finish already saved the slot prefix */
    stream_ctx_t sctx; /* streaming state (fd/model borrowed) */
} client_t;

typedef struct {
    bood_model_t *m;
    uint32_t n_ctx; /* effective (clamped) ctx */
    int n_threads, rope_mode;
    char model_name[128];
    bood_sample_params_t gen_defaults;
    int32_t default_max_tokens;
    bood_session_t *pool[4];
    bool pool_busy[4];
    int n_pool, max_pool;
    /* Prompt cache (R6): per-slot token prefix whose KV is resident
       in that session. On acquire we take the idle slot with the
       longest common prefix with the new prompt and prefill only
       the remainder — multi-turn chat reuses everything but the
       newest turn. Disabled by BOOD_NO_PROMPT_CACHE=1. */
    int32_t *pool_prefix[4];
    uint32_t pool_prefix_n[4];
    bool cache_enabled;
    client_t clients[BOOD_MAX_CLIENTS];
} server_t;

static void client_close(server_t *S, client_t *c) {
    if (c->sess) {
        for (int i = 0; i < S->n_pool; i++)
            if (S->pool[i] == c->sess) {
                S->pool_busy[i] = false;
                /* Error exits never saved a prefix: the slot's KV no
                   longer matches any recorded token sequence. */
                if (!c->cache_saved) S->pool_prefix_n[i] = 0;
            }
    }
    if (c->fd >= 0) close(c->fd);
    free(c->req); free(c->prompt); free(c->ptoks); free(c->history);
    free(c->out); free(c->sctx.pend);
    memset(c, 0, sizeof *c);
    c->fd = -1;
    c->state = CL_FREE;
}

/* Take an idle slot (longest cached-prefix match with ptoks wins),
   or grow the pool. *reuse_out gets the common-prefix length whose
   KV is already resident in the returned session. */
static bood_session_t *pool_acquire(server_t *S, const int32_t *ptoks,
                                     uint32_t nptoks, uint32_t *reuse_out) {
    *reuse_out = 0;
    int best = -1;
    uint32_t best_n = 0;
    for (int i = 0; i < S->n_pool; i++) {
        if (S->pool_busy[i]) continue;
        uint32_t n = 0;
        if (S->cache_enabled && S->pool_prefix[i]) {
            uint32_t lim = S->pool_prefix_n[i] < nptoks ? S->pool_prefix_n[i] : nptoks;
            while (n < lim && S->pool_prefix[i][n] == ptoks[n]) n++;
        }
        if (best < 0 || n > best_n) { best = i; best_n = n; }
    }
    if (best >= 0) {
        S->pool_busy[best] = true;
        *reuse_out = best_n;
        return S->pool[best];
    }
    if (S->n_pool < S->max_pool) {
        char err[256];
        bood_session_t *s = bood_session_new(S->m, S->n_ctx, S->n_threads,
                                             S->rope_mode, err, sizeof err);
        if (!s) { fprintf(stderr, "[bood] session alloc failed: %s\n", err); return NULL; }
        int i = S->n_pool++;
        S->pool[i] = s;
        S->pool_busy[i] = true;
        S->pool_prefix[i] = NULL;
        S->pool_prefix_n[i] = 0;
        return s;
    }
    return NULL; /* pool exhausted: caller stays queued */
}

/* Final response (streaming finish chunk or the full JSON body),
   then release the client slot and its session. */
static void client_finish(server_t *S, client_t *c, const char *finish_reason) {
    fprintf(stderr, "[bood] %s prompt=%d completion=%d%s\n",
            c->is_chat ? "chat" : "completion", (int)c->nptoks, (int)c->done,
            c->stream ? " (stream)" : "");
    if (c->stream) {
        stream_finish(&c->sctx, finish_reason);
    } else {
        const char *text = c->out ? c->out : "";
        char *esc = (char *)malloc(strlen(text) * 6 + 16);
        size_t esc_len = json_escape_into(text, strlen(text), esc, strlen(text) * 6 + 16);
        char *resp = (char *)malloc(esc_len + strlen(text) + 2048);
        if (c->is_chat) {
            snprintf(resp, esc_len + strlen(text) + 2048,
                "{\"id\":\"chatcmpl-bood\",\"object\":\"chat.completion\",\"created\":0,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                "\"content\":\"%s\"},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                S->model_name, esc, finish_reason,
                (int)c->nptoks, (int)c->done, (int)c->nptoks + (int)c->done);
        } else {
            snprintf(resp, esc_len + strlen(text) + 2048,
                "{\"id\":\"cmpl-bood\",\"object\":\"text_completion\",\"created\":0,"
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\","
                "\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                S->model_name, esc, finish_reason,
                (int)c->nptoks, (int)c->done, (int)c->nptoks + (int)c->done);
        }
        respond_json(c->fd, 200, resp);
        free(esc); free(resp);
    }
    /* Prompt cache: record the evaluated token prefix now resident
       in this slot (prompt + generated tokens that were actually
       evaluated — the last generated token is excluded because
       finish happens before its eval on the length path). */
    if (c->sess && S->cache_enabled) {
        uint32_t save_n = (c->state == CL_PREFILL) ? c->prefill_pos
                        : (c->hist_n < c->eval_pos ? c->hist_n : c->eval_pos);
        for (int i = 0; i < S->n_pool; i++)
            if (S->pool[i] == c->sess) {
                int32_t *pfx = NULL;
                if (save_n > 0 && c->history) {
                    pfx = (int32_t *)malloc(save_n * sizeof(int32_t));
                    if (pfx) memcpy(pfx, c->history, save_n * sizeof(int32_t));
                }
                free(S->pool_prefix[i]);
                S->pool_prefix[i] = pfx;
                S->pool_prefix_n[i] = pfx ? save_n : 0;
                break;
            }
        c->cache_saved = true;
    }
    client_close(S, c);
}

/* CL_QUEUED -> CL_PREFILL: take a pool session, tokenize, prep
   history. The prompt itself is prefilled incrementally by
   client_prefill_step (one BOOD_PREFILL_CHUNK slice per scheduler
   round) so a long prompt cannot stall other clients' streams.
   On failure the client gets the same 500 the old single-flight
   server sent (streaming headers are sent lazily, so none have
   gone out yet) and is closed. */
static void client_try_start(server_t *S, client_t *c) {
    /* Tokenize before acquiring: the prompt-cache match needs the
       token ids. Tokens are kept across retries while queued. */
    if (!c->ptoks) {
        uint32_t nptoks = 0;
        if (bood_tokenize(S->m, c->prompt, false, &c->ptoks, &nptoks) != 0) {
            respond_error(c->fd, 500, "generation failed (tokenizer or ctx?)");
            client_close(S, c);
            return;
        }
        c->nptoks = nptoks;
        if (!c->ptoks) c->ptoks = (int32_t *)malloc(sizeof(int32_t)); /* empty-prompt sentinel */
    }
    uint32_t reuse = 0;
    c->sess = pool_acquire(S, c->ptoks, c->nptoks, &reuse);
    if (!c->sess) return; /* stay queued until a session frees */
    uint32_t nptoks = c->nptoks;
    if (nptoks + (uint32_t)c->max_tokens > c->sess->n_ctx)
        c->max_tokens = c->sess->n_ctx > nptoks ? (int)(c->sess->n_ctx - nptoks) : 0;
    c->history = (int32_t *)malloc((nptoks + (uint32_t)c->max_tokens + 16) * sizeof(int32_t));
    memcpy(c->history, c->ptoks, nptoks * sizeof(int32_t));
    c->hist_n = nptoks;
    c->rng = 0x5eed1234ULL;
    c->logits = NULL;
    c->eval_pos = nptoks;
    c->done = 0;
    /* Prompt cache: skip the resident prefix. An exact-prefix hit
       still re-evaluates the last token (one token of prefill) —
       the session's logits may lag the cached sequence by one
       generated token, and re-evaluating rewrites identical KV. */
    uint32_t skip = reuse;
    if (skip >= nptoks && nptoks > 0) skip = nptoks - 1;
    if (skip > 0)
        fprintf(stderr, "[bood] prompt cache: reused %u/%u tokens\n", skip, nptoks);
    c->prefill_pos = skip;
    /* Empty prompts skip prefill (eval_prompt requires >= 1 token)
       and finish immediately in CL_GEN with no logits. */
    c->state = nptoks > 0 ? CL_PREFILL : CL_GEN;
}

/* Advance one prefilling client by one BOOD_PREFILL_CHUNK slice;
   on the final slice the state flips to CL_GEN. Slice boundaries
   align with the engine's own prefill chunking (batch_cap), so
   results are identical to a whole-prompt prefill. */
static void client_prefill_step(server_t *S, client_t *c) {
    uint32_t slice = c->nptoks - c->prefill_pos;
    if (slice > BOOD_PREFILL_CHUNK) slice = BOOD_PREFILL_CHUNK;
    if (bood_eval_prompt(c->sess, c->ptoks + c->prefill_pos, slice,
                         c->prefill_pos, &c->logits) != 0) {
        respond_error(c->fd, 500, "generation failed (tokenizer or ctx?)");
        client_close(S, c);
        return;
    }
    c->prefill_pos += slice;
    if (c->prefill_pos >= c->nptoks) c->state = CL_GEN;
}

/* Advance one generating client by one token (mirrors the old
   generate_text_sink loop body, one iteration per scheduler round). */
static void client_gen_step(server_t *S, client_t *c) {
    if (!c->logits || c->done >= c->max_tokens) {
        client_finish(S, c, c->done >= c->max_tokens ? "length" : "stop");
        return;
    }
    int32_t tok = (int32_t)bood_sample(c->logits, S->m->vocab_size, &c->sp,
                                       c->history, c->hist_n, &c->rng);
    if (tok == S->m->eos_id) { client_finish(S, c, "stop"); return; }
    size_t prev_len = c->out_len;
    if (bood_token_bytes(S->m, tok, true, &c->out, &c->out_len, &c->out_cap) != 0) {
        client_finish(S, c, "stop");
        return;
    }
    c->history[c->hist_n++] = tok;
    c->done++;
    if (c->stream && c->out_len > prev_len &&
        stream_on_token(&c->sctx, c->out + prev_len, c->out_len - prev_len) != 0) {
        client_finish(S, c, "stop"); /* client gone; finish sends are best-effort */
        return;
    }
    if (c->done >= c->max_tokens) { client_finish(S, c, "length"); return; }
    if (bood_eval_token(c->sess, tok, c->eval_pos, &c->logits) != 0) {
        client_finish(S, c, "stop");
        return;
    }
    c->eval_pos++;
}

/* Request bytes complete (or too large): route + parse. Health and
   errors answer immediately; generations become CL_QUEUED. */
static void client_parse(server_t *S, client_t *c) {
    char method[16] = {0}, path[256] = {0};
    sscanf(c->req, "%15s %255s", method, path);
    const char *body_end = strstr(c->req, "\r\n\r\n");
    const char *body = body_end ? body_end + 4 : c->req + c->len;

    if (!strcmp(method, "GET") && !strcmp(path, "/health")) {
        char resp[512];
        snprintf(resp, sizeof resp,
                 "{\"status\":\"ok\",\"model\":\"%s\",\"arch\":\"%s\",\"ctx\":%u}",
                 S->model_name, S->m->arch, S->n_ctx);
        respond_json(c->fd, 200, resp);
        client_close(S, c);
        return;
    }
    if (strcmp(method, "POST") ||
        (strcmp(path, "/v1/chat/completions") && strcmp(path, "/v1/completions"))) {
        respond_error(c->fd, 404, "not found: try GET /health, POST /v1/completions or /v1/chat/completions");
        client_close(S, c);
        return;
    }
    bool is_chat = !strcmp(path, "/v1/chat/completions");
    double dv;
    int max_tokens = S->default_max_tokens;
    if (json_number_field(body, "max_tokens", &dv)) max_tokens = (int)dv;
    if (max_tokens <= 0) max_tokens = 128;
    if (max_tokens > 4096) max_tokens = 4096;
    bood_sample_params_t sp = S->gen_defaults;
    if (json_number_field(body, "temperature", &dv)) sp.temp = (float)dv;
    if (json_number_field(body, "top_p", &dv)) sp.top_p = (float)dv;
    if (json_number_field(body, "top_k", &dv)) sp.top_k = (int)dv;

    char *prompt = NULL;
    if (is_chat) {
        prompt = build_chat_prompt(body);
    } else {
        prompt = json_string_field(body, "prompt", NULL);
        if (!prompt) { /* some clients send an array of strings: take first */
            const char *arr = strchr(body, '[');
            if (arr) prompt = json_string_field(arr, "prompt", NULL);
        }
    }
    if (!prompt) {
        respond_error(c->fd, 400, is_chat ? "missing messages[].content" : "missing prompt");
        client_close(S, c);
        return;
    }
    c->prompt = prompt;
    c->is_chat = is_chat;
    c->sp = sp;
    c->max_tokens = max_tokens;
    c->stream = json_bool_field_true(body, "stream");
    if (c->stream) {
        int nd = 1; /* flush every SSE chunk promptly */
        setsockopt(c->fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof nd);
        memset(&c->sctx, 0, sizeof c->sctx);
        c->sctx.fd = c->fd;
        c->sctx.model = S->model_name;
        c->sctx.is_chat = is_chat;
    }
    c->state = CL_QUEUED;
    free(c->req); /* parsed; release the 1 MiB buffer while queued */
    c->req = NULL;
    c->len = 0;
}

/* Accumulate request bytes until headers + Content-Length body are
   complete, then parse. Called when poll reports the fd readable. */
static void client_read_step(server_t *S, client_t *c) {
    if (c->len >= BOOD_MAX_REQ) { client_parse(S, c); return; }
    ssize_t n = recv(c->fd, c->req + c->len, BOOD_MAX_REQ - c->len, 0);
    if (n <= 0) { client_close(S, c); return; }
    c->len += (size_t)n;
    c->req[c->len] = '\0';
    if (!c->headers_done) {
        const char *he = strstr(c->req, "\r\n\r\n");
        if (!he) {
            if (c->len >= BOOD_MAX_REQ) client_parse(S, c);
            return;
        }
        c->headers_done = true;
        const char *clp = strstr(c->req, "Content-Length:");
        if (!clp) clp = strstr(c->req, "content-length:");
        if (clp) c->content_length = strtol(clp + 15, NULL, 10);
    }
    const char *he = strstr(c->req, "\r\n\r\n");
    size_t have_body = he ? c->len - (size_t)(he + 4 - c->req) : 0;
    if ((long)have_body >= c->content_length || c->len >= BOOD_MAX_REQ)
        client_parse(S, c);
}

int bood_server_run(bood_model_t *m, const char *host, int port,
                    uint32_t n_ctx, int n_threads, int rope_mode,
                    const bood_sample_params_t *gen_defaults,
                    int32_t default_max_tokens) {
    signal(SIGPIPE, SIG_IGN);
    server_t *S = (server_t *)calloc(1, sizeof *S);
    if (!S) return 1;
    S->m = m;
    S->n_ctx = n_ctx;
    if (S->n_ctx == 0 || S->n_ctx > m->n_ctx) S->n_ctx = m->n_ctx;
    S->n_threads = n_threads;
    S->rope_mode = rope_mode;
    S->gen_defaults = *gen_defaults;
    S->default_max_tokens = default_max_tokens;
    strcpy(S->model_name, "bood-model");
    { const char *p; uint32_t l;
      if (bood_kv_str(m, "general.name", &p, &l)) {
          if (l > sizeof S->model_name - 1) l = sizeof S->model_name - 1;
          memcpy(S->model_name, p, l); S->model_name[l] = '\0';
      } }
    {
        size_t kv_bytes = (size_t)m->n_layer * S->n_ctx *
                          (size_t)(m->n_head_kv * m->head_dim) * 2 * sizeof(float);
        int mp = kv_bytes ? (int)((1024ull << 20) / kv_bytes) : 4;
        S->max_pool = mp < 1 ? 1 : mp > 4 ? 4 : mp;
    }
    S->cache_enabled = getenv("BOOD_NO_PROMPT_CACHE") == NULL;
    for (int i = 0; i < BOOD_MAX_CLIENTS; i++) S->clients[i].fd = -1;

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); free(S); return 1; }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[bood] bad --host '%s' (IPv4 expected)\n", host);
        close(fd); free(S);
        return 1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0) { perror("bind"); close(fd); free(S); return 1; }
    if (listen(fd, 64) != 0) { perror("listen"); close(fd); free(S); return 1; }
    fprintf(stderr, "[bood] serving '%s' on http://%s:%d (%d session(s), Ctrl-C to stop)\n",
            S->model_name, host, port, S->max_pool);
    fflush(stderr);

    while (1) {
        /* scheduler: start queued jobs, advance each prefilling
           client by one chunk slice, then one token per generating
           client (a client whose final slice lands this round also
           produces its first token below) */
        for (int i = 0; i < BOOD_MAX_CLIENTS; i++) {
            client_t *c = &S->clients[i];
            if (c->state == CL_QUEUED) client_try_start(S, c);
        }
        for (int i = 0; i < BOOD_MAX_CLIENTS; i++) {
            client_t *c = &S->clients[i];
            if (c->state == CL_PREFILL) client_prefill_step(S, c);
            if (c->state == CL_GEN) client_gen_step(S, c);
        }
        bool cpu_work = false, free_slot = false;
        for (int i = 0; i < BOOD_MAX_CLIENTS; i++) {
            cl_state_t st = S->clients[i].state;
            if (st == CL_FREE) free_slot = true;
            else if (st == CL_GEN || st == CL_PREFILL) cpu_work = true;
        }
        struct pollfd pfds[BOOD_MAX_CLIENTS + 1];
        client_t *owners[BOOD_MAX_CLIENTS + 1];
        int nf = 0;
        owners[nf] = NULL;
        if (free_slot) { pfds[nf].fd = fd; pfds[nf].events = POLLIN; pfds[nf].revents = 0; nf++; }
        for (int i = 0; i < BOOD_MAX_CLIENTS; i++) {
            client_t *c = &S->clients[i];
            if (c->state == CL_READ) {
                owners[nf] = c;
                pfds[nf].fd = c->fd; pfds[nf].events = POLLIN; pfds[nf].revents = 0;
                nf++;
            }
        }
        int r = poll(pfds, nf, cpu_work ? 0 : -1);
        if (r <= 0) continue;
        for (int i = 0; i < nf; i++) {
            if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            if (!owners[i]) { /* listener */
                int cfd = accept(fd, NULL, NULL);
                if (cfd < 0) continue;
                for (int j = 0; j < BOOD_MAX_CLIENTS; j++) {
                    client_t *c = &S->clients[j];
                    if (c->state != CL_FREE) continue;
                    memset(c, 0, sizeof *c);
                    c->fd = cfd;
                    c->state = CL_READ;
                    c->req = (char *)calloc(BOOD_MAX_REQ + 1, 1);
                    if (!c->req) { close(cfd); memset(c, 0, sizeof *c); c->fd = -1; }
                    break;
                }
                continue;
            }
            if (owners[i]->state == CL_READ) client_read_step(S, owners[i]);
        }
    }
}
