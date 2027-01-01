"""Generate tiny deterministic GGUF test models (F32 / Q8_0 / Q4_0).

    python3 make_tiny_gguf.py --quant f32  --out tiny-f32.gguf
    python3 make_tiny_gguf.py --quant q8_0 --out tiny-q8_0.gguf
    python3 make_tiny_gguf.py --quant q4_0 --out tiny-q4_0.gguf

Config: 4 layers, d=128, ff=256, 4 heads / 2 KV heads, vocab 320
(256 byte tokens + <bos>/<eos> + filler). Random-but-seeded weights:
good enough to verify the forward math against reference.py, and to
exercise the tokenizer's byte-token path.
"""
import argparse
import struct

import numpy as np

ARCH = "qwen2"  # -> C engine AUTO rope = neox (matches reference.py)
NL, D, FF, NH, NKV, VOCAB, CTX = 4, 128, 256, 4, 2, 320, 512
HEAD_DIM = D // NH
T_F32, T_Q4_0, T_Q8_0 = 0, 2, 8


def byte_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    present = set(bs)
    for b in range(256):
        if b not in present:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(cs[bs.index(b)]) for b in range(256)]


def quantize_q8_0(w):  # w: (rows, cols), cols % 32 == 0
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    scales = np.max(np.abs(blocks), axis=2) / 127.0
    scales[scales == 0] = 1.0
    qs = np.round(blocks / scales[:, :, None]).clip(-127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, 0:2] = scales.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(w):
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    scales = np.max(np.abs(blocks), axis=2) / 7.0
    scales[scales == 0] = 1.0
    qs = np.round(blocks / scales[:, :, None]).clip(-8, 7).astype(np.int32) + 8
    out = np.empty((rows, cols // 32, 18), dtype=np.uint8)
    out[:, :, 0:2] = scales.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:18] = qs[:, :, :16].astype(np.uint8) | (qs[:, :, 16:].astype(np.uint8) << 4)
    return out.tobytes()


def build_tensors(rng, quant):
    tensors = []

    def mat(r, c, scale=None):
        s = scale if scale else 0.8 / np.sqrt(c)
        return (rng.standard_normal((r, c)) * s).astype(np.float32)

    def add_mat(name, w):
        if quant == "f32":
            tensors.append((name, [w.shape[1], w.shape[0]], T_F32, w.astype("<f4").tobytes()))
        elif quant == "q8_0":
            tensors.append((name, [w.shape[1], w.shape[0]], T_Q8_0, quantize_q8_0(w)))
        else:
            tensors.append((name, [w.shape[1], w.shape[0]], T_Q4_0, quantize_q4_0(w)))

    def add_vec(name, v):
        tensors.append((name, [len(v)], T_F32, v.astype("<f4").tobytes()))

    def norm_w():
        return (1.0 + 0.05 * rng.standard_normal(D)).astype(np.float32)

    add_mat("token_embd.weight", mat(VOCAB, D, 0.05))
    add_mat("output.weight", mat(VOCAB, D, 0.05))
    add_vec("output_norm.weight", norm_w())
    kv_dim = NKV * HEAD_DIM
    for i in range(NL):
        p = f"blk.{i}."
        add_vec(p + "attn_norm.weight", norm_w())
        add_mat(p + "attn_q.weight", mat(D, D))
        add_mat(p + "attn_k.weight", mat(kv_dim, D))
        add_mat(p + "attn_v.weight", mat(kv_dim, D))
        add_mat(p + "attn_output.weight", mat(D, D))
        add_vec(p + "ffn_norm.weight", norm_w())
        add_mat(p + "ffn_gate.weight", mat(FF, D))
        add_mat(p + "ffn_up.weight", mat(FF, D))
        add_mat(p + "ffn_down.weight", mat(D, FF))
    return tensors


def write_gguf(path, tensors, tokens, types):
    out = bytearray()
    nkv = [0]

    def w_str(s):
        b = s.encode("utf-8")
        out.extend(struct.pack("<Q", len(b)))
        out.extend(b)

    def kv(k):
        nkv[0] += 1
        w_str(k)

    def w_kv_str(k, v):
        kv(k); out.extend(struct.pack("<I", 8)); w_str(v)

    def w_kv_u32(k, v):
        kv(k); out.extend(struct.pack("<I", 4)); out.extend(struct.pack("<I", v))

    def w_kv_f32(k, v):
        kv(k); out.extend(struct.pack("<I", 6)); out.extend(struct.pack("<f", v))

    def w_kv_bool(k, v):
        kv(k); out.extend(struct.pack("<I", 7)); out.extend(struct.pack("<B", 1 if v else 0))

    def w_kv_str_arr(k, arr):
        kv(k); out.extend(struct.pack("<I", 9)); out.extend(struct.pack("<IQ", 8, len(arr)))
        for s in arr:
            w_str(s)

    def w_kv_i32_arr(k, arr):
        kv(k); out.extend(struct.pack("<I", 9)); out.extend(struct.pack("<IQ", 5, len(arr)))
        out.extend(struct.pack(f"<{len(arr)}i", *arr))

    out.extend(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, len(tensors), 0))  # kv count patched below

    w_kv_str("general.architecture", ARCH)
    w_kv_str("general.name", "tiny")
    w_kv_u32(f"{ARCH}.block_count", NL)
    w_kv_u32(f"{ARCH}.context_length", CTX)
    w_kv_u32(f"{ARCH}.embedding_length", D)
    w_kv_u32(f"{ARCH}.feed_forward_length", FF)
    w_kv_u32(f"{ARCH}.attention.head_count", NH)
    w_kv_u32(f"{ARCH}.attention.head_count_kv", NKV)
    w_kv_u32(f"{ARCH}.rope.dimension_count", HEAD_DIM)
    w_kv_f32(f"{ARCH}.rope.freq_base", 10000.0)
    w_kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", 1e-5)
    w_kv_u32("general.alignment", 32)
    w_kv_str("tokenizer.ggml.model", "gpt2")
    w_kv_str("tokenizer.ggml.pre", "qwen2")
    w_kv_str_arr("tokenizer.ggml.tokens", tokens)
    w_kv_str_arr("tokenizer.ggml.merges", [])
    w_kv_i32_arr("tokenizer.ggml.token_type", types)
    w_kv_u32("tokenizer.ggml.bos_token_id", 256)
    w_kv_u32("tokenizer.ggml.eos_token_id", 257)
    w_kv_u32("tokenizer.ggml.padding_token_id", 258)
    w_kv_bool("tokenizer.ggml.add_bos_token", False)
    struct.pack_into("<Q", out, 16, nkv[0])

    offsets = []
    off = 0
    for name, dims, tp, blob in tensors:
        offsets.append(off)
        off += len(blob)
        off = (off + 31) // 32 * 32
    for (name, dims, tp, blob), o in zip(tensors, offsets):
        w_str(name)
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<I", tp))
        out.extend(struct.pack("<Q", o))

    out.extend(b"\x00" * ((-len(out)) % 32))
    data_start = len(out)
    for (name, dims, tp, blob), o in zip(tensors, offsets):
        want = data_start + o
        assert len(out) <= want
        out.extend(b"\x00" * (want - len(out)))
        out.extend(blob)

    open(path, "wb").write(bytes(out))
    print(f"wrote {path} tensors={len(tensors)} kv={nkv[0]} bytes={len(out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=["f32", "q8_0", "q4_0"], default="f32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="output model name (default: quant)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tensors = build_tensors(rng, args.quant)
    b2u = byte_to_unicode()
    tokens = [b2u[b] for b in range(256)] + ["<bos>", "<eos>"] + \
             [f"tok{i}" for i in range(258, VOCAB)]
    types = [1] * 256 + [3, 3] + [1] * (VOCAB - 258)
    write_gguf(args.out, tensors, tokens, types)


if __name__ == "__main__":
    main()
