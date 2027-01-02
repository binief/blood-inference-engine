/* GGUF parser: mmap + metadata + tensor directory. No copies of weights. */
#include "bood.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* GGUF metadata types */
enum {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3,
    GGUF_UINT32 = 4, GGUF_INT32 = 5, GGUF_FLOAT32 = 6, GGUF_BOOL = 7,
    GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12,
};

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    bool v3;          /* v3: u64 lengths/counts; v2: u32 */
    bool err;
} reader_t;

static uint64_t rd_u(reader_t *r, int bytes) {
    if ((size_t)(r->end - r->p) < (size_t)bytes) { r->err = true; return 0; }
    uint64_t v = 0;
    for (int i = bytes - 1; i >= 0; i--) v = (v << 8) | r->p[i];
    /* the loop above reads little-endian correctly: p[0] is LSB, and we
       shift from the top byte down — verify: i=bytes-1 first sets the
       high byte. Yes. */
    r->p += bytes;
    return v;
}
static uint64_t rd_count(reader_t *r) { return rd_u(r, r->v3 ? 8 : 4); }
static uint32_t rd_u32(reader_t *r)   { return (uint32_t)rd_u(r, 4); }
static uint64_t rd_u64(reader_t *r)   { return rd_u(r, 8); }

static bood_str_t rd_str(reader_t *r) {
    uint64_t n = rd_count(r);
    bood_str_t s = { NULL, 0 };
    if (r->err) return s;
    if ((uint64_t)(r->end - r->p) < n) { r->err = true; return s; }
    s.ptr = (const char *)r->p;
    s.len = (uint32_t)n;
    r->p += n;
    return s;
}

static int gguf_elem_size(uint32_t t) {
    switch (t) {
    case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
    case GGUF_UINT16: case GGUF_INT16: return 2;
    case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
    case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
    default: return 0;
    }
}

static void rd_value(reader_t *r, bood_kv_t *kv, uint32_t type) {
    if (type == GGUF_STRING) {
        kv->str = rd_str(r);
    } else if (type == GGUF_ARRAY) {
        uint32_t et = rd_u32(r);
        uint64_t n = rd_count(r);
        kv->arr.elem_type = et;
        kv->arr.count = n;
        if (et == GGUF_STRING) {
            kv->arr.strs = (bood_str_t *)calloc(n ? n : 1, sizeof(bood_str_t));
            for (uint64_t i = 0; i < n && !r->err; i++)
                kv->arr.strs[i] = rd_str(r);
        } else {
            kv->arr.data = r->p;
            int es = gguf_elem_size(et);
            if (!es || (uint64_t)(r->end - r->p) < n * (uint64_t)es) r->err = true;
            else r->p += n * (uint64_t)es;
        }
    } else if (type == GGUF_FLOAT32) {
        uint32_t u = rd_u32(r); float f; memcpy(&f, &u, 4); kv->f64 = f;
    } else if (type == GGUF_FLOAT64) {
        uint64_t u = rd_u64(r); double d; memcpy(&d, &u, 8); kv->f64 = d;
    } else if (type == GGUF_UINT64 || type == GGUF_UINT32 ||
               type == GGUF_UINT16 || type == GGUF_UINT8 || type == GGUF_BOOL) {
        kv->u64 = rd_u(r, gguf_elem_size(type));
    } else if (type == GGUF_INT64 || type == GGUF_INT32 ||
               type == GGUF_INT16 || type == GGUF_INT8) {
        int es = gguf_elem_size(type);
        uint64_t u = rd_u(r, es);
        if (es == 1) kv->i64 = (int8_t)u;
        else if (es == 2) kv->i64 = (int16_t)u;
        else if (es == 4) kv->i64 = (int32_t)u;
        else kv->i64 = (int64_t)u;
    } else {
        r->err = true;
    }
}

/* tensor byte size from ggml type table (gguf.c owns this) */
static uint64_t tensor_nbytes(const bood_tensor_t *t, bool *ok) {
    int bs = bood_ggml_block_size(t->type);
    int ts = bood_ggml_type_size(t->type);
    *ok = (bs > 0 && ts > 0);
    if (!*ok) return 0;
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) n *= t->dims[i];
    return (n / (uint64_t)bs) * (uint64_t)ts;
}

const bood_tensor_t *bood_find_tensor(const bood_model_t *m, const char *name) {
    if (!m) return NULL;
    for (uint32_t i = 0; i < m->n_tensors; i++)
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    return NULL;
}

static const bood_kv_t *find_kv(const bood_model_t *m, const char *key) {
    for (uint32_t i = 0; i < m->n_kvs; i++)
        if (strcmp(m->kvs[i].key, key) == 0) return &m->kvs[i];
    return NULL;
}

int bood_kv_u64(const bood_model_t *m, const char *key, uint64_t *out) {
    const bood_kv_t *kv = find_kv(m, key);
    if (!kv) return 0;
    switch (kv->type) {
    case GGUF_UINT8: case GGUF_UINT16: case GGUF_UINT32:
    case GGUF_UINT64: case GGUF_BOOL: *out = kv->u64; return 1;
    case GGUF_INT8: case GGUF_INT16: case GGUF_INT32: case GGUF_INT64:
        *out = (uint64_t)kv->i64; return 1;
    case GGUF_FLOAT32: case GGUF_FLOAT64: *out = (uint64_t)kv->f64; return 1;
    default: return 0;
    }
}

int bood_kv_f64(const bood_model_t *m, const char *key, double *out) {
    const bood_kv_t *kv = find_kv(m, key);
    if (!kv) return 0;
    if (kv->type == GGUF_FLOAT32 || kv->type == GGUF_FLOAT64) {
        *out = kv->f64; return 1;
    }
    uint64_t u; if (bood_kv_u64(m, key, &u)) { *out = (double)u; return 1; }
    return 0;
}

int bood_kv_str(const bood_model_t *m, const char *key,
                const char **out, uint32_t *len) {
    const bood_kv_t *kv = find_kv(m, key);
    if (!kv || kv->type != GGUF_STRING) return 0;
    *out = kv->str.ptr; *len = kv->str.len; return 1;
}

static bool hparam_u32(const bood_model_t *m, const char *suffix, uint32_t *out) {
    char key[128];
    snprintf(key, sizeof key, "%s.%s", m->arch, suffix);
    uint64_t v; if (bood_kv_u64(m, key, &v)) { *out = (uint32_t)v; return true; }
    return false;
}
static bool hparam_f32(const bood_model_t *m, const char *suffix, float *out) {
    char key[128];
    snprintf(key, sizeof key, "%s.%s", m->arch, suffix);
    double v; if (bood_kv_f64(m, key, &v)) { *out = (float)v; return true; }
    return false;
}

static void copy_str(char *dst, size_t cap, bood_str_t s) {
    size_t n = s.len < cap - 1 ? s.len : cap - 1;
    memcpy(dst, s.ptr, n); dst[n] = '\0';
}

#define FAIL(...) do { snprintf(errbuf, errcap, __VA_ARGS__); goto fail; } while (0)

int bood_model_load(const char *path, bood_model_t **out,
                    char *errbuf, size_t errcap) {
    *out = NULL;
    if (errbuf && errcap) errbuf[0] = '\0';
    bood_model_t *m = (bood_model_t *)calloc(1, sizeof(bood_model_t));
    if (!m) FAIL("out of memory");

    int fd = open(path, O_RDONLY);
    if (fd < 0) FAIL("cannot open '%s'", path);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) FAIL("'%s' is too small / not a GGUF file", path);
    m->fd = fd;
    m->map_size = (size_t)st.st_size;
    void *map = mmap(NULL, m->map_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) FAIL("mmap failed for '%s'", path);
    m->map = map;

    reader_t r = { (const uint8_t *)map, (const uint8_t *)map + m->map_size, true, false };
    uint32_t magic = rd_u32(&r);
    if (magic != 0x46554747u) /* "GGUF" little-endian */ FAIL("bad magic: not a GGUF file");
    uint32_t version = rd_u32(&r);
    if (version != 2 && version != 3) FAIL("unsupported GGUF version %u (need 2 or 3)", version);
    r.v3 = (version == 3);
    uint64_t n_tensors = rd_count(&r);
    uint64_t n_kv = rd_count(&r);
    if (n_tensors > 100000 || n_kv > 100000) FAIL("implausible counts in header");

    m->kvs = (bood_kv_t *)calloc(n_kv ? n_kv : 1, sizeof(bood_kv_t));
    m->n_kvs = (uint32_t)n_kv;
    for (uint64_t i = 0; i < n_kv && !r.err; i++) {
        bood_kv_t *kv = &m->kvs[i];
        bood_str_t k = rd_str(&r);
        copy_str(kv->key, sizeof kv->key, k);
        kv->type = rd_u32(&r);
        rd_value(&r, kv, kv->type);
    }
    if (r.err) FAIL("truncated/corrupt GGUF metadata");

    m->tensors = (bood_tensor_t *)calloc(n_tensors ? n_tensors : 1, sizeof(bood_tensor_t));
    m->n_tensors = (uint32_t)n_tensors;
    for (uint64_t i = 0; i < n_tensors && !r.err; i++) {
        bood_tensor_t *t = &m->tensors[i];
        bood_str_t name = rd_str(&r);
        copy_str(t->name, sizeof t->name, name);
        t->n_dims = rd_u32(&r);
        if (t->n_dims > 4) FAIL("tensor '%s' has %u dims (>4)", t->name, t->n_dims);
        for (uint32_t d = 0; d < t->n_dims; d++) t->dims[d] = rd_u64(&r);
        t->type = rd_u32(&r);
        t->offset = rd_u64(&r);
    }
    if (r.err) FAIL("truncated/corrupt GGUF tensor directory");

    /* Agention trellis GGUFs store TQ types under on-disk ids 144-149,
       colliding with ik IQ4_KS/IQ2_KS/IQ4_KSS/Q8_K16/Q8_K32/Q8_KR8; the
       agention.trellis.state_bits KV (must be 15) disambiguates them.
       Remap to internal TQ ids before any size/type validation. */
    {
        uint64_t state_bits = 0;
        if (bood_kv_u64(m, "agention.trellis.state_bits", &state_bits)) {
            if (state_bits != 15)
                FAIL("unsupported agention.trellis.state_bits: %llu (need 15)",
                     (unsigned long long)state_bits);
            for (uint32_t i = 0; i < m->n_tensors; i++) {
                uint32_t *tp = &m->tensors[i].type;
                switch (*tp) {
                case 144: *tp = BOOD_GGML_TQ2_T; break;
                case 145: *tp = BOOD_GGML_TQK6; break;
                case 146: *tp = BOOD_GGML_TQK7; break;
                case 147: *tp = BOOD_GGML_TQP5; break;
                case 148: *tp = BOOD_GGML_TQP6; break;
                case 149: *tp = BOOD_GGML_TQP7; break;
                default: break;
                }
            }
        }
    }

    uint64_t alignment = 32;
    bood_kv_u64(m, "general.alignment", &alignment);
    if (alignment == 0 || alignment > 4096) alignment = 32;
    m->alignment = alignment;
    uint64_t data_start = (uint64_t)(r.p - (const uint8_t *)map);
    data_start = (data_start + alignment - 1) / alignment * alignment;
    if (data_start > m->map_size) FAIL("tensor data starts past end of file");

    for (uint32_t i = 0; i < m->n_tensors; i++) {
        bood_tensor_t *t = &m->tensors[i];
        bool ok; uint64_t nb = tensor_nbytes(t, &ok);
        t->data = (const uint8_t *)map + data_start + t->offset;
        if (ok && data_start + t->offset + nb > m->map_size)
            FAIL("tensor '%s' extends past end of file", t->name);
        if (ok && t->n_dims >= 2 && t->dims[0] % (uint64_t)bood_ggml_block_size(t->type) != 0)
            FAIL("tensor '%s': inner dim %llu not a multiple of block size %d",
                 t->name, (unsigned long long)t->dims[0], bood_ggml_block_size(t->type));
    }

    /* ---- hyperparameters ---- */
    const char *arch_ptr; uint32_t arch_len = 0;
    if (!bood_kv_str(m, "general.architecture", &arch_ptr, &arch_len))
        FAIL("missing general.architecture");
    copy_str(m->arch, sizeof m->arch, (bood_str_t){ arch_ptr, arch_len });

    if (!hparam_u32(m, "block_count", &m->n_layer)) FAIL("missing %s.block_count", m->arch);
    if (!hparam_u32(m, "embedding_length", &m->n_embd)) FAIL("missing %s.embedding_length", m->arch);
    if (!hparam_u32(m, "feed_forward_length", &m->n_ff)) FAIL("missing %s.feed_forward_length", m->arch);
    if (!hparam_u32(m, "attention.head_count", &m->n_head)) FAIL("missing %s.attention.head_count", m->arch);
    m->n_head_kv = m->n_head;
    hparam_u32(m, "attention.head_count_kv", &m->n_head_kv);
    m->n_ctx = 4096;
    hparam_u32(m, "context_length", &m->n_ctx);
    if (m->n_head == 0)
        FAIL("attention.head_count is 0");
    /* head_dim is decoupled from embedding_length/head_count on some
       archs (Qwen3: head_dim=128 regardless of hidden size → q_dim =
       n_head*head_dim != n_embd); prefer explicit attention.key_length
       metadata when present. */
    m->head_dim = (m->n_embd % m->n_head == 0) ? m->n_embd / m->n_head : 0;
    {
        uint32_t key_len = 0;
        if (hparam_u32(m, "attention.key_length", &key_len) && key_len > 0)
            m->head_dim = key_len;
    }
    if (m->head_dim == 0)
        FAIL("cannot determine head_dim (no attention.key_length and "
             "embedding_length %u not divisible by head_count %u)",
             m->n_embd, m->n_head);
    m->rope_dim = m->head_dim;
    hparam_u32(m, "rope.dimension_count", &m->rope_dim);
    if (m->rope_dim > m->head_dim) m->rope_dim = m->head_dim;
    m->rope_freq_base = 10000.0f;
    hparam_f32(m, "rope.freq_base", &m->rope_freq_base);
    m->rms_eps = 1e-5f;
    hparam_f32(m, "attention.layer_norm_rms_epsilon", &m->rms_eps);
    m->n_expert = 0; m->n_expert_used = 0; m->expert_w_scale = 1.0f;
    hparam_u32(m, "expert_count", &m->n_expert);
    if (m->n_expert > 0) {
        if (!hparam_u32(m, "expert_used_count", &m->n_expert_used) ||
            m->n_expert_used == 0)
            FAIL("missing %s.expert_used_count for MoE model", m->arch);
        hparam_f32(m, "expert_weights_scale", &m->expert_w_scale);
    }

    /* ---- tokenizer metadata ---- */
    m->tok_embd = bood_find_tensor(m, "token_embd.weight");
    m->output = bood_find_tensor(m, "output.weight");
    m->output_norm = bood_find_tensor(m, "output_norm.weight");
    if (!m->tok_embd) FAIL("missing token_embd.weight");
    if (!m->output_norm) FAIL("missing output_norm.weight");
    if (m->tok_embd->n_dims < 2) FAIL("token_embd.weight is not 2D");
    m->vocab_size = (uint32_t)m->tok_embd->dims[1];

    const char *sptr; uint32_t slen;
    if (bood_kv_str(m, "tokenizer.ggml.model", &sptr, &slen))
        copy_str(m->tok_model, sizeof m->tok_model, (bood_str_t){ sptr, slen });
    if (bood_kv_str(m, "tokenizer.ggml.pre", &sptr, &slen))
        copy_str(m->tok_pre, sizeof m->tok_pre, (bood_str_t){ sptr, slen });
    m->bos_id = 1; m->eos_id = 2; m->pad_id = 0;
    if (bood_kv_str(m, "tokenizer.ggml.tokens", &sptr, &slen)) (void)sptr; /* via KV below */
    const bood_kv_t *tkv = find_kv(m, "tokenizer.ggml.tokens");
    if (tkv && tkv->type == GGUF_ARRAY) {
        m->tok_n = (uint32_t)tkv->arr.count;
        m->tok_strs = tkv->arr.strs;
    }
    const bood_kv_t *mkv = find_kv(m, "tokenizer.ggml.merges");
    if (mkv && mkv->type == GGUF_ARRAY) {
        m->n_merges = (uint32_t)mkv->arr.count;
        m->merges = mkv->arr.strs;
    }
    const bood_kv_t *tykv = find_kv(m, "tokenizer.ggml.token_type");
    if (tykv && tykv->type == GGUF_ARRAY && tykv->arr.data && m->tok_n) {
        m->tok_types = (int32_t *)calloc(m->tok_n, sizeof(int32_t));
        uint32_t es = tykv->arr.elem_type; /* usually INT32 */
        for (uint32_t i = 0; i < m->tok_n && i < tykv->arr.count; i++) {
            const uint8_t *p = (const uint8_t *)tykv->arr.data + (size_t)i * gguf_elem_size(es);
            if (es == GGUF_INT32) { int32_t v; memcpy(&v, p, 4); m->tok_types[i] = v; }
            else if (es == GGUF_UINT8) m->tok_types[i] = *p;
            else m->tok_types[i] = 1;
        }
    }
    uint64_t v64;
    if (bood_kv_u64(m, "tokenizer.ggml.bos_token_id", &v64)) m->bos_id = (int32_t)v64;
    if (bood_kv_u64(m, "tokenizer.ggml.eos_token_id", &v64)) m->eos_id = (int32_t)v64;
    if (bood_kv_u64(m, "tokenizer.ggml.padding_token_id", &v64)) m->pad_id = (int32_t)v64;
    if (m->tok_n == 0) { m->tok_n = m->vocab_size; } /* no tokenizer metadata: ids only */

    /* ---- resolve per-layer tensors ---- */
    m->layers = (bood_layer_t *)calloc(m->n_layer, sizeof(bood_layer_t));
    for (uint32_t i = 0; i < m->n_layer; i++) {
        bood_layer_t *L = &m->layers[i];
        char name[128];
        #define NEED(field, suffix) do { \
            snprintf(name, sizeof name, "blk.%u.%s", i, suffix); \
            L->field = bood_find_tensor(m, name); \
            if (!L->field) FAIL("missing tensor %s", name); } while (0)
        #define OPT(field, suffix) do { \
            snprintf(name, sizeof name, "blk.%u.%s", i, suffix); \
            L->field = bood_find_tensor(m, name); } while (0)
        NEED(attn_norm, "attn_norm.weight");
        NEED(attn_q, "attn_q.weight");
        NEED(attn_k, "attn_k.weight");
        NEED(attn_v, "attn_v.weight");
        NEED(attn_out, "attn_output.weight");
        NEED(ffn_norm, "ffn_norm.weight");
        if (m->n_expert > 0) {
            NEED(ffn_gate_inp, "ffn_gate_inp.weight");
            NEED(ffn_gate_exps, "ffn_gate_exps.weight");
            NEED(ffn_up_exps, "ffn_up_exps.weight");
            NEED(ffn_down_exps, "ffn_down_exps.weight");
            OPT(ffn_gate_shexp, "ffn_gate_shexp.weight");
            OPT(ffn_up_shexp, "ffn_up_shexp.weight");
            OPT(ffn_down_shexp, "ffn_down_shexp.weight");
            OPT(ffn_gate, "ffn_gate.weight");
            OPT(ffn_up, "ffn_up.weight");
            OPT(ffn_down, "ffn_down.weight");
        } else {
            NEED(ffn_gate, "ffn_gate.weight");
            NEED(ffn_up, "ffn_up.weight");
            NEED(ffn_down, "ffn_down.weight");
        }
        OPT(attn_q_norm, "attn_q_norm.weight");
        OPT(attn_k_norm, "attn_k_norm.weight");
        OPT(q_bias, "attn_q.bias");
        OPT(k_bias, "attn_k.bias");
        OPT(v_bias, "attn_v.bias");
        #undef NEED
        #undef OPT
    }

    /* every weight we will actually read must be a supported type */
    const bood_tensor_t *out_w = m->output ? m->output : m->tok_embd;
    if (!bood_ggml_supported(out_w->type)) {
        FAIL("unsupported tensor type %u for '%s' (supported: F32/F16/BF16, "
             "Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K, IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/IQ2_K..IQ6_K/TQK6/TQK7/TQ2_T/TQP5..7)", out_w->type, out_w->name);
    }
    for (uint32_t i = 0; i < m->n_layer; i++) {
        const bood_layer_t *L = &m->layers[i];
        const bood_tensor_t *ws[] = { L->attn_q, L->attn_k, L->attn_v, L->attn_out,
                                      L->ffn_gate, L->ffn_up, L->ffn_down,
                                      L->ffn_gate_inp, L->ffn_gate_exps,
                                      L->ffn_up_exps, L->ffn_down_exps,
                                      L->ffn_gate_shexp, L->ffn_up_shexp,
                                      L->ffn_down_shexp };
        for (size_t j = 0; j < sizeof(ws)/sizeof(ws[0]); j++) {
            if (!ws[j]) continue;
            if (!bood_ggml_supported(ws[j]->type)) {
                FAIL("unsupported tensor type %u for '%s' (supported: F32/F16/BF16, "
                     "Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K, IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS/IQ2_K..IQ6_K/TQK6/TQK7/TQ2_T/TQP5..7)", ws[j]->type, ws[j]->name);
            }
        }
        /* shared-expert scratch buffers are sized by n_ff; reject
           models whose shared expert intermediate differs rather
           than silently overflowing them */
        if (L->ffn_gate_shexp && L->ffn_gate_shexp->n_dims >= 2 &&
            L->ffn_gate_shexp->dims[1] != m->n_ff)
            FAIL("shared-expert intermediate (%llu) != feed_forward_length (%u)",
                 (unsigned long long)L->ffn_gate_shexp->dims[1], m->n_ff);
    }

    /* grouped repack for the hot matvec/matmat types (quant.c) */
    bood_pack_grouped(m);
    bood_calibrate_kernels(m); /* once-per-process kernel selection */

    *out = m;
    return 0;

fail:
    if (m) {
        if (m->kvs) {
            for (uint32_t i = 0; i < m->n_kvs; i++) free(m->kvs[i].arr.strs);
            free(m->kvs);
        }
        for (uint32_t i = 0; i < m->n_tensors; i++) {
            free(m->tensors[i].packed);
            free(m->tensors[i].packed_sc);
            free(m->tensors[i].packed_g);
            free(m->tensors[i].packed_gs);
        }
        free(m->tensors);
        free(m->layers);
        free(m->tok_types);
        if (m->map) munmap(m->map, m->map_size);
        if (m->fd >= 0) close(m->fd);
        free(m);
    }
    return -1;
}

void bood_model_free(bood_model_t *m) {
    if (!m) return;
    if (m->kvs) {
        for (uint32_t i = 0; i < m->n_kvs; i++) free(m->kvs[i].arr.strs);
        free(m->kvs);
    }
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        free(m->tensors[i].packed);
        free(m->tensors[i].packed_sc);
        free(m->tensors[i].packed_g);
        free(m->tensors[i].packed_gs);
    }
    free(m->tensors);
    free(m->layers);
    free(m->tok_types);
    bood_tokenizer_dispose(m->tokenizer_state);
    if (m->map) munmap(m->map, m->map_size);
    if (m->fd) close(m->fd);
    free(m);
}
#undef FAIL
