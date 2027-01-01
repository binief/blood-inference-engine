/* Minimal OpenAI-compatible HTTP server (no dependencies, raw sockets).
 *
 *   GET  /health                 -> {"status":"ok", ...}
 *   POST /v1/completions         -> {prompt, max_tokens, temperature...}
 *   POST /v1/chat/completions    -> {messages:[...], max_tokens...}
 *
 * v1 limitations (see README roadmap): one generation at a time
 * (requests queue on the accept loop — no continuous batching yet),
 * stream=true is answered with a single complete JSON body, and chat
 * history is flattened to system + last user message with ChatML.
 */
#include "bood.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static void send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, 0);
        if (n <= 0) return;
        off += (size_t)n;
    }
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

/* JSON string escaping into buf (returns bytes written) */
static size_t json_escape_into(const char *s, size_t len, char *out, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; i < len && o + 7 < cap; i++) {
        unsigned char c = (unsigned char)s[i];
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

/* Extract chat prompt: system (optional) + last user content, ChatML. */
static char *build_chat_prompt(const char *body) {
    char *system = NULL, *user = NULL;
    const char *p = body;
    while (1) {
        const char *after_role = NULL;
        char *role = json_string_field(p, "role", &after_role);
        if (!role) break;
        char *content = json_string_field(after_role, "content", &p);
        if (content) {
            if (!strcmp(role, "system")) { free(system); system = content; }
            else if (!strcmp(role, "user")) { free(user); user = content; }
            else free(content);
        }
        free(role);
        if (!p) break;
    }
    if (!user) user = json_string_field(body, "content", NULL);
    if (!user) { free(system); return NULL; }
    const char *sys_txt = system ? system : "You are a helpful assistant.";
    size_t need = strlen(sys_txt) + strlen(user) + 128;
    char *out = (char *)malloc(need);
    snprintf(out, need,
             "<|im_start|>system\n%s<|im_end|>\n"
             "<|im_start|>user\n%s<|im_end|>\n"
             "<|im_start|>assistant\n", sys_txt, user);
    free(system); free(user);
    return out;
}

/* Generate completion text; returns malloc'ed string, sets token counts. */
static char *generate_text(bood_session_t *sess, bood_model_t *m,
                           const char *prompt, int max_tokens,
                           const bood_sample_params_t *sp_in,
                           int32_t *out_prompt_tokens, int32_t *out_completion_tokens) {
    int32_t *ptoks = NULL; uint32_t nptoks = 0;
    if (bood_tokenize(m, prompt, false, &ptoks, &nptoks) != 0) return NULL;
    *out_prompt_tokens = (int32_t)nptoks;
    if (nptoks + (uint32_t)max_tokens > sess->n_ctx) {
        max_tokens = (int)(sess->n_ctx > nptoks ? sess->n_ctx - nptoks : 0);
    }
    bood_sample_params_t sp = *sp_in;
    uint64_t rng = 0x5eed1234ULL;
    int32_t *history = (int32_t *)malloc((nptoks + (uint32_t)max_tokens + 16) * sizeof(int32_t));
    memcpy(history, ptoks, nptoks * sizeof(int32_t));
    uint32_t hist_n = nptoks;
    const float *logits = NULL;
    for (uint32_t i = 0; i < nptoks; i++) {
        if (bood_eval_token(sess, ptoks[i], i, &logits) != 0) {
            free(ptoks); free(history); return NULL;
        }
    }
    char *out = NULL; uint32_t out_len = 0, out_cap = 0;
    int32_t done = 0;
    for (int n = 0; n < max_tokens; n++) {
        if (!logits) break;
        int32_t tok = (int32_t)bood_sample(logits, m->vocab_size, &sp, history, hist_n, &rng);
        if (tok == m->eos_id) break;
        if (bood_token_bytes(m, tok, true, &out, &out_len, &out_cap) != 0) break;
        history[hist_n++] = tok;
        done++;
        if (n + 1 >= max_tokens) break;
        if (bood_eval_token(sess, tok, nptoks + (uint32_t)n, &logits) != 0) break;
    }
    *out_completion_tokens = done;
    free(ptoks); free(history);
    if (!out) { out = (char *)malloc(1); out[0] = '\0'; }
    return out;
}

int bood_server_run(bood_model_t *m, const char *host, int port,
                    uint32_t n_ctx, int n_threads, int rope_mode,
                    const bood_sample_params_t *gen_defaults,
                    int32_t default_max_tokens) {
    signal(SIGPIPE, SIG_IGN);
    char err[256];
    bood_session_t *sess = bood_session_new(m, n_ctx, n_threads, rope_mode, err, sizeof err);
    if (!sess) { fprintf(stderr, "[bood] %s\n", err); return 1; }

    char model_name[128] = "bood-model";
    { const char *p; uint32_t l;
      if (bood_kv_str(m, "general.name", &p, &l)) {
          if (l > sizeof model_name - 1) l = sizeof model_name - 1;
          memcpy(model_name, p, l); model_name[l] = '\0';
      } }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[bood] bad --host '%s' (IPv4 expected)\n", host);
        return 1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0) { perror("bind"); return 1; }
    if (listen(fd, 16) != 0) { perror("listen"); return 1; }
    fprintf(stderr, "[bood] serving '%s' on http://%s:%d (Ctrl-C to stop)\n",
            model_name, host, port);
    fflush(stderr);

    const size_t MAX_REQ = 1u << 20;
    while (1) {
        int c = accept(fd, NULL, NULL);
        if (c < 0) continue;
        char *req = (char *)calloc(MAX_REQ + 1, 1);
        size_t len = 0;
        /* read headers + body (Content-Length) */
        long content_length = 0;
        bool headers_done = false;
        while (len < MAX_REQ) {
            ssize_t n = recv(c, req + len, MAX_REQ - len, 0);
            if (n <= 0) break;
            len += (size_t)n;
            req[len] = '\0';
            if (!headers_done) {
                const char *he = strstr(req, "\r\n\r\n");
                if (he) {
                    headers_done = true;
                    const char *clp = strstr(req, "Content-Length:");
                    if (!clp) clp = strstr(req, "content-length:");
                    if (clp) content_length = strtol(clp + 15, NULL, 10);
                }
            }
            if (headers_done) {
                const char *he = strstr(req, "\r\n\r\n");
                size_t have_body = len - (size_t)(he + 4 - req);
                if ((long)have_body >= content_length) break;
            }
        }
        if (len == 0) { free(req); close(c); continue; }
        req[len] = '\0';
        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        const char *body = strstr(req, "\r\n\r\n");
        body = body ? body + 4 : req + len;

        if (!strcmp(method, "GET") && !strcmp(path, "/health")) {
            char resp[512];
            snprintf(resp, sizeof resp,
                     "{\"status\":\"ok\",\"model\":\"%s\",\"arch\":\"%s\",\"ctx\":%u}",
                     model_name, m->arch, sess->n_ctx);
            respond_json(c, 200, resp);
        } else if (!strcmp(method, "POST") &&
                   (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/v1/completions"))) {
            bool is_chat = !strcmp(path, "/v1/chat/completions");
            double dv;
            int max_tokens = default_max_tokens;
            if (json_number_field(body, "max_tokens", &dv)) max_tokens = (int)dv;
            if (max_tokens <= 0) max_tokens = 128;
            if (max_tokens > 4096) max_tokens = 4096;
            bood_sample_params_t sp = *gen_defaults;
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
                respond_error(c, 400, is_chat ? "missing messages[].content"
                                              : "missing prompt");
                free(prompt);
                close(c); free(req);
                continue;
            }
            int32_t npt = 0, nct = 0;
            char *text = generate_text(sess, m, prompt, max_tokens, &sp, &npt, &nct);
            free(prompt);
            if (!text) {
                respond_error(c, 500, "generation failed (tokenizer or ctx?)");
                close(c); free(req);
                continue;
            }
            /* response must escape the generated text */
            char *esc = (char *)malloc(strlen(text) * 6 + 16);
            size_t esc_len = json_escape_into(text, strlen(text), esc, strlen(text) * 6 + 16);
            char *resp = (char *)malloc(esc_len + strlen(text) + 2048);
            if (is_chat) {
                snprintf(resp, esc_len + strlen(text) + 2048,
                    "{\"id\":\"chatcmpl-bood\",\"object\":\"chat.completion\",\"created\":0,"
                    "\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                    "\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                    model_name, esc, npt, nct, npt + nct);
            } else {
                snprintf(resp, esc_len + strlen(text) + 2048,
                    "{\"id\":\"cmpl-bood\",\"object\":\"text_completion\",\"created\":0,"
                    "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\","
                    "\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                    model_name, esc, npt, nct, npt + nct);
            }
            fprintf(stderr, "[bood] %s prompt=%d completion=%d\n",
                    is_chat ? "chat" : "completion", npt, nct);
            respond_json(c, 200, resp);
            free(text); free(esc); free(resp);
        } else {
            respond_error(c, 404, "not found: try GET /health, POST /v1/completions or /v1/chat/completions");
        }
        close(c);
        free(req);
    }
    close(fd);
    bood_session_free(sess);
    return 0;
}
