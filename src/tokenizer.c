/* GPT-2-style byte-level BPE tokenizer, as stored in GGUF files
 * (tokenizer.ggml.tokens / .merges / .token_type).
 *
 * Encoding: specials first, then the Qwen2/GPT-4 pre-tokenizer regex
 * (all alternatives incl. the whitespace lookahead forms; verified
 * chunk-for-chunk against a reference regex implementation), then
 * byte-level BPE using merge ranks from a hash table. The one
 * remaining approximation is Unicode character categories: \p{L}/
 * \p{N} are approximated (ASCII letters/digits exact, White_Space
 * exact, other non-ASCII treated as letters), so exotic scripts can
 * still split differently from the reference — the resulting token
 * ids are valid tokens the model understands. See README.
 *
 * Decoding reverses the byte->unicode mapping, so multi-byte UTF-8
 * characters split across tokens reassemble correctly in the byte
 * stream.
 */
#include "bood.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- small open-addressing hash: owned string key -> int64 value ---- */
typedef struct {
    char *key;
    uint32_t key_len;
    int64_t value;
    bool used;
} hentry_t;
typedef struct {
    hentry_t *entries;
    size_t size; /* power of two */
} hash_t;

static uint64_t hash_bytes(const char *p, uint32_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ULL;
    }
    h ^= len;
    return h;
}
static void hash_init(hash_t *h, size_t expect) {
    size_t sz = 1024;
    while (sz < expect * 4 + 16) sz <<= 1;
    h->entries = (hentry_t *)calloc(sz, sizeof(hentry_t));
    h->size = sz;
}
static void hash_put(hash_t *h, const char *key, uint32_t len, int64_t value) {
    size_t mask = h->size - 1;
    size_t i = (size_t)hash_bytes(key, len) & mask;
    while (h->entries[i].used) {
        if (h->entries[i].key_len == len &&
            memcmp(h->entries[i].key, key, len) == 0) {
            h->entries[i].value = value;
            return;
        }
        i = (i + 1) & mask;
    }
    char *copy = (char *)malloc(len + 1);
    memcpy(copy, key, len); copy[len] = '\0';
    h->entries[i] = (hentry_t){ copy, len, value, true };
}
static bool hash_get(const hash_t *h, const char *key, uint32_t len, int64_t *out) {
    if (!h->entries) return false;
    size_t mask = h->size - 1;
    size_t i = (size_t)hash_bytes(key, len) & mask;
    while (h->entries[i].used) {
        if (h->entries[i].key_len == len &&
            memcmp(h->entries[i].key, key, len) == 0) {
            *out = h->entries[i].value;
            return true;
        }
        i = (i + 1) & mask;
    }
    return false;
}
static void hash_free(hash_t *h) {
    if (!h->entries) return;
    for (size_t i = 0; i < h->size; i++) free(h->entries[i].key);
    free(h->entries);
    h->entries = NULL;
}

/* ---- tokenizer state -------------------------------------------------- */
typedef struct {
    uint32_t byte_to_cp[256];
    int16_t  cp_to_byte[1024];
    hash_t tok_hash;    /* token string -> id */
    hash_t merge_hash;  /* "A B" -> rank */
    int32_t *special_ids;
    uint32_t n_special;
} tok_state_t;

static tok_state_t *build_state(bood_model_t *m) {
    tok_state_t *st = (tok_state_t *)calloc(1, sizeof(tok_state_t));
    if (!st) return NULL;
    /* GPT-2 bytes_to_unicode */
    uint32_t bs[256], cs[256];
    int n = 0;
    bool in_bs[256] = {0};
    for (uint32_t b = 33; b <= 126; b++) { bs[n] = b; cs[n] = b; in_bs[b] = true; n++; }
    for (uint32_t b = 161; b <= 172; b++) { bs[n] = b; cs[n] = b; in_bs[b] = true; n++; }
    for (uint32_t b = 174; b <= 255; b++) { bs[n] = b; cs[n] = b; in_bs[b] = true; n++; }
    int extra = 0;
    for (uint32_t b = 0; b < 256; b++) {
        if (!in_bs[b]) { bs[n] = b; cs[n] = 256 + extra; extra++; n++; }
    }
    for (int i = 0; i < 1024; i++) st->cp_to_byte[i] = -1;
    for (int i = 0; i < n; i++) {
        st->byte_to_cp[bs[i]] = cs[i];
        if (cs[i] < 1024) st->cp_to_byte[cs[i]] = (int16_t)bs[i];
    }

    hash_init(&st->tok_hash, m->tok_n);
    for (uint32_t i = 0; i < m->tok_n; i++)
        hash_put(&st->tok_hash, m->tok_strs[i].ptr, m->tok_strs[i].len, (int64_t)i);
    hash_init(&st->merge_hash, m->n_merges);
    for (uint32_t i = 0; i < m->n_merges; i++)
        hash_put(&st->merge_hash, m->merges[i].ptr, m->merges[i].len, (int64_t)i);

    st->special_ids = (int32_t *)malloc((m->tok_n ? m->tok_n : 1) * sizeof(int32_t));
    st->n_special = 0;
    if (m->tok_types) {
        for (uint32_t i = 0; i < m->tok_n; i++) {
            int32_t t = m->tok_types[i];
            if (t == 3 || t == 4) /* control / user-defined */
                st->special_ids[st->n_special++] = (int32_t)i;
        }
    }
    return st;
}

void bood_tokenizer_dispose(void *state) {
    tok_state_t *st = (tok_state_t *)state;
    if (!st) return;
    hash_free(&st->tok_hash);
    hash_free(&st->merge_hash);
    free(st->special_ids);
    free(st);
}

static tok_state_t *ensure_state(bood_model_t *m) {
    if (!m->tok_strs || m->tok_n == 0) return NULL;
    if (!m->tokenizer_state) m->tokenizer_state = build_state(m);
    return (tok_state_t *)m->tokenizer_state;
}

/* ---- UTF-8 helpers ----------------------------------------------------- */
static int utf8_decode(const char *p, uint32_t rem, uint32_t *cp) {
    if (rem == 0) { *cp = 0; return 0; }
    uint8_t b0 = (uint8_t)p[0];
    if (b0 < 0x80) { *cp = b0; return 1; }
    if ((b0 & 0xe0) == 0xc0 && rem >= 2 && ((uint8_t)p[1] & 0xc0) == 0x80) {
        *cp = ((b0 & 0x1f) << 6) | ((uint8_t)p[1] & 0x3f); return 2;
    }
    if ((b0 & 0xf0) == 0xe0 && rem >= 3 &&
        ((uint8_t)p[1] & 0xc0) == 0x80 && ((uint8_t)p[2] & 0xc0) == 0x80) {
        *cp = ((b0 & 0x0f) << 12) | (((uint8_t)p[1] & 0x3f) << 6) |
              ((uint8_t)p[2] & 0x3f); return 3;
    }
    if ((b0 & 0xf8) == 0xf0 && rem >= 4 &&
        ((uint8_t)p[1] & 0xc0) == 0x80 && ((uint8_t)p[2] & 0xc0) == 0x80 &&
        ((uint8_t)p[3] & 0xc0) == 0x80) {
        *cp = ((b0 & 0x07) << 18) | (((uint8_t)p[1] & 0x3f) << 12) |
              (((uint8_t)p[2] & 0x3f) << 6) | ((uint8_t)p[3] & 0x3f); return 4;
    }
    *cp = b0; return 1; /* invalid byte: treat as latin-1-ish single byte */
}
static int utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xc0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3f)); return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xe0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3f));
        out[2] = (char)(0x80 | (cp & 0x3f)); return 3;
    }
    out[0] = (char)(0xf0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3f));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3f));
    out[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

enum { CLS_SPACE, CLS_DIGIT, CLS_LETTER, CLS_PUNCT };
static int classify_cp(uint32_t cp) {
    /* ASCII whitespace + Unicode White_Space property (the regex \s set) */
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' ||
        cp == '\f' || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202f || cp == 0x205f || cp == 0x3000)
        return CLS_SPACE;
    if (cp >= '0' && cp <= '9') return CLS_DIGIT;
    if (cp >= 128) return CLS_LETTER; /* approximation for non-ASCII scripts */
    if (isalpha((int)cp)) return CLS_LETTER;
    return CLS_PUNCT;
}

/* contraction suffixes: 's 't 're 've 'm 'll 'd (byte lengths incl ') */
static int contraction_len(const char *p, uint32_t rem) {
    static const char *sufs[] = { "'re", "'ve", "'ll", "'s", "'t", "'m", "'d" };
    static const int lens[] = { 3, 3, 3, 2, 2, 2, 2 };
    if (rem < 2 || p[0] != '\'') return 0;
    for (int i = 0; i < 7; i++) {
        int L = lens[i];
        if (rem < (uint32_t)L) continue;
        bool eq = true;
        for (int j = 1; j < L; j++)
            if (tolower((unsigned char)p[j]) != sufs[i][j]) { eq = false; break; }
        if (!eq) continue;
        /* the regex has no word boundary after the suffix: "'said"
           splits as "'s" + "aid" */
        return L;
    }
    return 0;
}

/* Determine pre-token chunk [0, len) at p (bytes). Approximates the
   Qwen2/GPT-4 regex: contractions | [^\r\n\w]?letters | digits{1,3} |
   space?punct+ | whitespace. */
static uint32_t pretoken_len(const char *p, uint32_t rem) {
    if (rem == 0) return 0;
    int clen = contraction_len(p, rem);
    if (clen) return (uint32_t)clen;

    uint32_t cp0; int w0 = utf8_decode(p, rem, &cp0);
    int c0 = classify_cp(cp0);

    /* optional single prefix char (not \r\n, not letter/digit) + letters */
    if (c0 != CLS_LETTER && c0 != CLS_DIGIT && cp0 != '\r' && cp0 != '\n') {
        uint32_t rem2 = rem - (uint32_t)w0;
        if (rem2 > 0) {
            uint32_t cp1; utf8_decode(p + w0, rem2, &cp1);
            if (classify_cp(cp1) == CLS_LETTER) {
                uint32_t n = (uint32_t)w0;
                while (n < rem) {
                    uint32_t cp; int w = utf8_decode(p + n, rem - n, &cp);
                    if (classify_cp(cp) != CLS_LETTER) break;
                    n += (uint32_t)w;
                }
                return n;
            }
        }
    }
    if (c0 == CLS_LETTER) {
        uint32_t n = 0;
        while (n < rem) {
            uint32_t cp; int w = utf8_decode(p + n, rem - n, &cp);
            if (classify_cp(cp) != CLS_LETTER) break;
            n += (uint32_t)w;
        }
        return n;
    }
    if (c0 == CLS_DIGIT) {
        uint32_t n = 0; int digits = 0;
        while (n < rem && digits < 3) {
            uint32_t cp; int w = utf8_decode(p + n, rem - n, &cp);
            if (classify_cp(cp) != CLS_DIGIT) break;
            n += (uint32_t)w; digits++;
        }
        return n;
    }
    if (c0 == CLS_PUNCT) {
        /* punct run + trailing [\r\n]* (regex alt4) */
        uint32_t n = 0;
        while (n < rem) {
            uint32_t cp; int w = utf8_decode(p + n, rem - n, &cp);
            if (classify_cp(cp) != CLS_PUNCT) break;
            n += (uint32_t)w;
        }
        while (n < rem && (p[n] == '\r' || p[n] == '\n')) n++;
        return n;
    }
    /* alt4 with leading space: " "? punct+ [\r\n]* — the optional char
       is a literal space (0x20), not any whitespace. (Space+letters
       was already handled by the prefix branch above.) */
    if (cp0 == ' ' && rem > (uint32_t)w0) {
        uint32_t cp1; utf8_decode(p + w0, rem - (uint32_t)w0, &cp1);
        if (classify_cp(cp1) == CLS_PUNCT) {
            uint32_t n = (uint32_t)w0;
            while (n < rem) {
                uint32_t cp; int w = utf8_decode(p + n, rem - n, &cp);
                if (classify_cp(cp) != CLS_PUNCT) break;
                n += (uint32_t)w;
            }
            while (n < rem && (p[n] == '\r' || p[n] == '\n')) n++;
            return n;
        }
    }
    /* whitespace alternatives:
         alt5 \s*[\r\n]+ : run truncated just after its last \r or \n
         alt6 \s+(?!\S)  : whole run at end of input; else run minus
                           its last char (backtrack so the next char
                           is not \S)
         alt7 \s+        : single-char run followed by non-space */
    {
        uint32_t n = 0, last_w = 0, after_crlf = 0;
        bool has_crlf = false;
        while (n < rem) {
            uint32_t cp; int w = utf8_decode(p + n, rem - n, &cp);
            if (classify_cp(cp) != CLS_SPACE) break;
            last_w = (uint32_t)w;
            n += (uint32_t)w;
            if (cp == '\r' || cp == '\n') { has_crlf = true; after_crlf = n; }
        }
        if (has_crlf) return after_crlf;
        if (n < rem && n > last_w) n -= last_w;
        return n ? n : (uint32_t)w0;
    }
}

/* ---- BPE on one pre-token chunk ---------------------------------------- */
typedef struct { char *str; uint32_t len; } sym_t;

static void bpe_encode_chunk(bood_model_t *m, tok_state_t *st,
                             const char *chunk, uint32_t chunk_len,
                             int32_t **out, uint32_t *out_n, uint32_t *out_cap) {
    if (chunk_len == 0) return;
    /* byte-encode: one symbol per byte, as its byte->unicode char */
    sym_t *syms = (sym_t *)malloc((chunk_len + 1) * sizeof(sym_t));
    uint32_t nsym = 0;
    for (uint32_t i = 0; i < chunk_len; i++) {
        char tmp[4];
        int tl = utf8_encode(st->byte_to_cp[(uint8_t)chunk[i]], tmp);
        syms[nsym].str = (char *)malloc(tl + 1);
        memcpy(syms[nsym].str, tmp, tl);
        syms[nsym].str[tl] = '\0';
        syms[nsym].len = (uint32_t)tl;
        nsym++;
    }

    /* merge loop: repeatedly merge every occurrence of the lowest-rank pair */
    while (nsym > 1 && m->n_merges > 0) {
        int64_t best_rank = -1;
        uint32_t best_left = 0, best_right_len = 0;
        char *pairbuf = NULL; size_t paircap = 0;   /* search scratch */
        char *best_pair = NULL;                      /* owned copy of best pair */
        for (uint32_t i = 0; i + 1 < nsym; i++) {
            uint32_t need = syms[i].len + 1 + syms[i + 1].len;
            if (need + 1 > paircap) {
                paircap = need + 64;
                pairbuf = (char *)realloc(pairbuf, paircap);
            }
            memcpy(pairbuf, syms[i].str, syms[i].len);
            pairbuf[syms[i].len] = ' ';
            memcpy(pairbuf + syms[i].len + 1, syms[i + 1].str, syms[i + 1].len);
            int64_t rank;
            if (hash_get(&st->merge_hash, pairbuf, need, &rank)) {
                if (best_rank < 0 || rank < best_rank) {
                    best_rank = rank;
                    best_left = syms[i].len;
                    best_right_len = syms[i + 1].len;
                    free(best_pair);
                    best_pair = (char *)malloc(need + 1);
                    memcpy(best_pair, pairbuf, need);
                    best_pair[need] = '\0';
                }
            }
        }
        free(pairbuf);
        if (best_rank < 0) { free(best_pair); break; }
        char *pairbuf_best = best_pair; /* used by the merge pass below */
        /* merge all occurrences of the chosen pair, left to right */
        uint32_t w = 0;
        for (uint32_t i = 0; i < nsym; i++) {
            if (i + 1 < nsym && syms[i].len == best_left && syms[i + 1].len == best_right_len &&
                memcmp(syms[i].str, pairbuf_best, best_left) == 0 &&
                pairbuf_best[best_left] == ' ' &&
                memcmp(syms[i + 1].str, pairbuf_best + best_left + 1, best_right_len) == 0) {
                uint32_t nl = best_left + best_right_len;
                char *ns = (char *)malloc(nl + 1);
                memcpy(ns, syms[i].str, best_left);
                memcpy(ns + best_left, syms[i + 1].str, best_right_len);
                ns[nl] = '\0';
                free(syms[i].str); free(syms[i + 1].str);
                syms[w].str = ns; syms[w].len = nl; w++;
                i++; /* consume partner */
            } else {
                syms[w++] = syms[i];
            }
        }
        nsym = w;
        free(pairbuf_best);
    }

    for (uint32_t i = 0; i < nsym; i++) {
        int64_t id;
        if (hash_get(&st->tok_hash, syms[i].str, syms[i].len, &id)) {
            if (*out_n == *out_cap) {
                *out_cap = *out_cap ? *out_cap * 2 : 256;
                *out = (int32_t *)realloc(*out, *out_cap * sizeof(int32_t));
            }
            (*out)[(*out_n)++] = (int32_t)id;
        } else {
            /* fallback: emit per-byte tokens for this symbol */
            uint32_t p = 0;
            while (p < syms[i].len) {
                uint32_t cp; int w = utf8_decode(syms[i].str + p, syms[i].len - p, &cp);
                if (w <= 0) w = 1;
                if (cp < 1024 && st->cp_to_byte[cp] >= 0) {
                    char tmp[4]; int tl = utf8_encode(cp, tmp);
                    int64_t bid;
                    if (hash_get(&st->tok_hash, tmp, (uint32_t)tl, &bid)) {
                        if (*out_n == *out_cap) {
                            *out_cap = *out_cap ? *out_cap * 2 : 256;
                            *out = (int32_t *)realloc(*out, *out_cap * sizeof(int32_t));
                        }
                        (*out)[(*out_n)++] = (int32_t)bid;
                    }
                }
                p += (uint32_t)w;
            }
        }
        free(syms[i].str);
    }
    free(syms);
}

/* ---- public encode ------------------------------------------------------ */
int bood_tokenize(bood_model_t *m, const char *text, bool add_bos,
                  int32_t **out, uint32_t *out_n) {
    *out = NULL; *out_n = 0;
    tok_state_t *st = ensure_state(m);
    if (!st) return -1;
    if (m->tok_model[0] && strcmp(m->tok_model, "gpt2") != 0) return -1;

    uint32_t cap = 0;
    uint32_t total = (uint32_t)strlen(text);
    bool add_bos_meta = false;
    {   /* tokenizer.ggml.add_bos_token, default false for gpt2/qwen */
        uint64_t v; add_bos_meta = bood_kv_u64(m, "tokenizer.ggml.add_bos_token", &v) && v;
    }
    if ((add_bos || add_bos_meta) && m->bos_id >= 0) {
        cap = 64; *out = (int32_t *)malloc(cap * sizeof(int32_t));
        (*out)[(*out_n)++] = m->bos_id;
    }

    uint32_t i = 0;
    while (i < total) {
        /* special tokens (longest match wins) */
        int32_t best_id = -1; uint32_t best_len = 0;
        for (uint32_t s = 0; s < st->n_special; s++) {
            int32_t id = st->special_ids[s];
            bood_str_t ts = m->tok_strs[id];
            if (ts.len > best_len && ts.len <= total - i &&
                memcmp(text + i, ts.ptr, ts.len) == 0) {
                best_id = id; best_len = ts.len;
            }
        }
        if (best_id >= 0) {
            if (*out_n == cap) {
                cap = cap ? cap * 2 : 256;
                *out = (int32_t *)realloc(*out, cap * sizeof(int32_t));
            }
            (*out)[(*out_n)++] = best_id;
            i += best_len;
            continue;
        }
        uint32_t clen = pretoken_len(text + i, total - i);
        if (clen == 0) clen = 1;
        if (getenv("BOOD_DEBUG_PRETOK")) /* test/debug hook (like BOOD_DUMP_LOGITS) */
            fprintf(stderr, "PRETOK %u %u\n", i, clen);
        bpe_encode_chunk(m, st, text + i, clen, out, out_n, &cap);
        i += clen;
    }
    return 0;
}

/* ---- decode -------------------------------------------------------------- */
static bool ensure_cap(char **out, uint32_t *len, uint32_t *cap, uint32_t need) {
    if (*len + need + 1 <= *cap) return true;
    uint32_t nc = *cap ? *cap : 256;
    while (*len + need + 1 > nc) nc *= 2;
    char *nb = (char *)realloc(*out, nc);
    if (!nb) return false;
    *out = nb; *cap = nc;
    return true;
}

int bood_token_bytes(bood_model_t *m, int32_t id, bool skip_special,
                     char **out, uint32_t *out_len, uint32_t *out_cap) {
    if (id < 0 || (uint32_t)id >= m->tok_n || !m->tok_strs) return -1;
    tok_state_t *st = ensure_state(m);
    int32_t type = m->tok_types ? m->tok_types[id] : 1;
    bool is_special = (type == 3 || type == 4);
    if (is_special && skip_special) return 0;
    bood_str_t ts = m->tok_strs[id];
    if (type == 1 || type == 6) { /* normal / byte: byte-unicode encoded */
        if (!st) return -1;
        uint32_t p = 0;
        while (p < ts.len) {
            uint32_t cp; int w = utf8_decode(ts.ptr + p, ts.len - p, &cp);
            if (w <= 0) w = 1;
            if (!ensure_cap(out, out_len, out_cap, 4)) return -1;
            if (cp < 1024 && st->cp_to_byte[cp] >= 0) {
                (*out)[(*out_len)++] = (char)st->cp_to_byte[cp];
            } else {
                int tl = utf8_encode(cp, *out + *out_len);
                *out_len += (uint32_t)tl;
            }
            p += (uint32_t)w;
        }
    } else { /* control / unknown / user-defined: literal string */
        if (!ensure_cap(out, out_len, out_cap, ts.len)) return -1;
        memcpy(*out + *out_len, ts.ptr, ts.len);
        *out_len += ts.len;
    }
    (*out)[*out_len] = '\0';
    return 0;
}

int bood_detokenize(bood_model_t *m, const int32_t *toks, uint32_t n,
                    bool skip_special, char **out, uint32_t *out_len) {
    *out = NULL; *out_len = 0;
    uint32_t cap = 0;
    for (uint32_t i = 0; i < n; i++)
        if (bood_token_bytes(m, toks[i], skip_special, out, out_len, &cap) != 0)
            return -1;
    if (!*out) { *out = (char *)malloc(1); (*out)[0] = '\0'; }
    (*out)[*out_len] = '\0';
    return 0;
}
