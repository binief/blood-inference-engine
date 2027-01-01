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
QK_NORM = False  # --qk-norm: emit attn_q_norm/attn_k_norm (Qwen3-style)
NL, D, FF, NH, NKV, VOCAB, CTX = 4, 128, 256, 4, 2, 320, 512
N_EXPERT, N_EXPERT_USED, SHARED_EXP = 0, 2, False  # --moe N / --moe-used K / --shared-expert
HEAD_DIM = D // NH
T_F32, T_F16, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0 = 0, 1, 2, 3, 6, 7, 8
T_BF16 = 30
T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K = 10, 11, 12, 13, 14
T_IQ2_XXS, T_IQ2_XS, T_IQ3_XXS, T_IQ1_S = 16, 17, 18, 19
T_IQ4_NL, T_IQ3_S, T_IQ2_S, T_IQ4_XS, T_IQ1_M = 20, 21, 22, 23, 29
T_IQ2_K, T_IQ3_K, T_IQ4_K, T_IQ5_K, T_IQ6_K = 137, 138, 139, 140, 141
K_QUANTS = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k")
IQ_SUPER = ("iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
            "iq1_s", "iq1_m", "iq4_xs")  # 256-elem super-blocks
IQ_RANDOM = {"iq2_xxs": T_IQ2_XXS, "iq2_xs": T_IQ2_XS, "iq3_xxs": T_IQ3_XXS,
             "iq3_s": T_IQ3_S, "iq1_s": T_IQ1_S, "iq1_m": T_IQ1_M,
             "iq2_k": T_IQ2_K, "iq3_k": T_IQ3_K, "iq4_k": T_IQ4_K,
             "iq5_k": T_IQ5_K, "iq6_k": T_IQ6_K}
# Agention trellis: ON-DISK ids (collide with ik IQ4_KS/IQ2_KS/IQ4_KSS/
# Q8_K16/Q8_K32/Q8_KR8); files carry agention.trellis.state_bits=15.
TQ_RANDOM = {"tq2_t": 144, "tqk6": 145, "tqk7": 146,
             "tqp5": 147, "tqp6": 148, "tqp7": 149}
TRELLIS = False

import iq_tables as _iq  # noqa: E402  (ggml grid/codebook tables)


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


def _pack_q5_qh(q):  # q: (..., 32) values 0..31 -> (...,) uint32 high bits
    bits = ((q >> 4) & 1).astype(np.uint64)
    return (bits * (np.uint64(1) << np.arange(32, dtype=np.uint64))).sum(axis=-1).astype("<u4")


def quantize_q4_1(w):  # value = d*q + m, q in 0..15 (affine min/max)
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    mn = blocks.min(axis=2)
    mx = blocks.max(axis=2)
    d = (mx - mn) / 15.0
    q = np.round((blocks - mn[:, :, None]) / np.where(d == 0, 1.0, d)[:, :, None])
    qs = q.clip(0, 15).astype(np.uint8)
    out = np.empty((rows, cols // 32, 20), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:4] = mn.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 4:20] = qs[:, :, :16] | (qs[:, :, 16:] << 4)
    return out.tobytes()


def quantize_q5_0(w):  # value = d*(q-16), q in 0..31 (symmetric)
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(blocks), axis=2)
    d = amax / 15.0
    qs = np.round(blocks / np.where(d == 0, 1.0, d)[:, :, None]).clip(-15, 15).astype(np.int32) + 16
    qs = qs.astype(np.uint8)
    out = np.empty((rows, cols // 32, 22), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:6] = _pack_q5_qh(qs).view(np.uint8).reshape(rows, cols // 32, 4)
    out[:, :, 6:22] = qs[:, :, :16] & 0x0F | ((qs[:, :, 16:] & 0x0F) << 4)
    return out.tobytes()


def quantize_q5_1(w):  # value = d*q + m, q in 0..31 (affine min/max)
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    mn = blocks.min(axis=2)
    mx = blocks.max(axis=2)
    d = (mx - mn) / 31.0
    q = np.round((blocks - mn[:, :, None]) / np.where(d == 0, 1.0, d)[:, :, None])
    qs = q.clip(0, 31).astype(np.uint8)
    out = np.empty((rows, cols // 32, 24), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:4] = mn.astype("<f2").view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 4:8] = _pack_q5_qh(qs).view(np.uint8).reshape(rows, cols // 32, 4)
    out[:, :, 8:24] = qs[:, :, :16] & 0x0F | ((qs[:, :, 16:] & 0x0F) << 4)
    return out.tobytes()


def quantize_q4_k(w, qmax=15):
    """Q4_K (qmax=15) / Q5_K (qmax=31): 8 sub-blocks of 32 per 256-block.

    w: x = A*q - B per sub-block, A=d*sc, B=dmin*mn with 6-bit sc/mn.
    Returns (bytes, blocksize). Q5_K needs an extra high-bit plane,
    handled by quantize_q5_k via the same sub-block values.
    """
    rows, cols = w.shape
    assert cols % 256 == 0
    x = w.reshape(rows, cols // 256, 8, 32)
    lo = x.min(axis=3)
    hi = x.max(axis=3)
    Bsub = np.where(lo < 0, -lo, 0.0)
    Asub = np.where(lo < 0, (hi - lo) / qmax, hi / qmax)
    d = Asub.max(axis=2) / 63.0
    dm = Bsub.max(axis=2) / 63.0
    sc = np.clip(np.round(Asub / np.where(d[:, :, None] == 0, 1, d[:, :, None])), 0, 63)
    mn = np.clip(np.round(Bsub / np.where(dm[:, :, None] == 0, 1, dm[:, :, None])), 0, 63)
    A = d[:, :, None] * sc
    B = dm[:, :, None] * mn
    q = np.where(A[:, :, :, None] == 0, 0,
                 np.round((x + B[:, :, :, None]) / np.where(A[:, :, :, None] == 0, 1, A[:, :, :, None])))
    q = np.clip(q, 0, qmax).astype(np.uint8)
    # pack scale/min bytes (inverse of ggml get_scale_min_k4)
    sb = np.zeros((rows, cols // 256, 12), dtype=np.uint8)
    sci = sc.astype(np.uint8)
    mni = mn.astype(np.uint8)
    for j in range(4):
        sb[:, :, j] = sci[:, :, j]
        sb[:, :, j + 4] = mni[:, :, j]
    for j in range(4, 8):
        sb[:, :, j + 4] = (sci[:, :, j] & 0x0F) | ((mni[:, :, j] & 0x0F) << 4)
        sb[:, :, j - 4] |= (sci[:, :, j] >> 4) << 6
        sb[:, :, j] |= (mni[:, :, j] >> 4) << 6
    # pack nibbles: sub-block pairs (2g, 2g+1) share 32 bytes (low/high)
    qp = q.reshape(rows, cols // 256, 4, 2, 32)
    packed = (qp[:, :, :, 0, :] | (qp[:, :, :, 1, :] << 4)).astype(np.uint8)
    return d, dm, sb, packed, q


def quantize_q4_k_bytes(w):
    d, dm, sb, packed, _q = quantize_q4_k(w, 15)
    rows, cols = w.shape
    out = np.empty((rows, cols // 256, 144), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, cols // 256, 2)
    out[:, :, 2:4] = dm.astype("<f2").view(np.uint8).reshape(rows, cols // 256, 2)
    out[:, :, 4:16] = sb
    out[:, :, 16:144] = packed.reshape(rows, cols // 256, 128)
    return out.tobytes()


def quantize_q5_k(w):
    d, dm, sb, packed, q = quantize_q4_k(w, 31)
    rows, cols = w.shape
    nsb = cols // 256
    qh = np.zeros((rows, nsb, 32), dtype=np.uint8)
    qhigh = (q >> 4) & 1
    for g in range(4):
        qh |= qhigh[:, :, 2 * g] << (2 * g)
        qh |= qhigh[:, :, 2 * g + 1] << (2 * g + 1)
    out = np.empty((rows, nsb, 176), dtype=np.uint8)
    out[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    out[:, :, 2:4] = dm.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    out[:, :, 4:16] = sb
    out[:, :, 16:48] = qh
    out[:, :, 48:176] = packed.reshape(rows, nsb, 128)
    return out.tobytes()


def quantize_q6_k(w):
    rows, cols = w.shape
    assert cols % 256 == 0
    nsb = cols // 256
    x = w.reshape(rows, nsb, 16, 16)
    scale = np.max(np.abs(x), axis=3) / 32.0
    d = scale.max(axis=2) / 127.0
    sc = np.clip(np.round(scale / np.where(d[:, :, None] == 0, 1, d[:, :, None])), 0, 127)
    A = d[:, :, None] * sc
    q = np.where(A[:, :, :, None] == 0, 0,
                 np.round(x / np.where(A[:, :, :, None] == 0, 1, A[:, :, :, None])))
    packed6 = (np.clip(q, -32, 31) + 32).astype(np.uint8).reshape(rows, nsb, 2, 4, 2, 16)
    ql = np.zeros((rows, nsb, 128), dtype=np.uint8)
    qh = np.zeros((rows, nsb, 64), dtype=np.uint8)
    for h in range(2):
        qlh = ql[:, :, h * 64:(h + 1) * 64]
        qhh = qh[:, :, h * 32:(h + 1) * 32]
        for gg in range(4):
            elem32 = np.concatenate([packed6[:, :, h, gg, 0, :],
                                     packed6[:, :, h, gg, 1, :]], axis=2)
            seg = slice((gg % 2) * 32, (gg % 2) * 32 + 32)
            if gg < 2:
                qlh[:, :, seg] |= elem32 & 0x0F
            else:
                qlh[:, :, seg] |= (elem32 & 0x0F) << 4
            qhh |= ((elem32 >> 4) & 3) << (2 * gg)
        ql[:, :, h * 64:(h + 1) * 64] = qlh
        qh[:, :, h * 32:(h + 1) * 32] = qhh
    out = np.empty((rows, nsb, 210), dtype=np.uint8)
    out[:, :, 0:128] = ql
    out[:, :, 128:192] = qh
    out[:, :, 192:208] = sc.astype(np.int8).view(np.uint8)
    out[:, :, 208:210] = d.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    return out.tobytes()


def quantize_q3_k(w):
    rows, cols = w.shape
    assert cols % 256 == 0
    nsb = cols // 256
    x = w.reshape(rows, nsb, 16, 16)
    lo = x.min(axis=3)
    hi = x.max(axis=3)
    Asub = np.maximum(np.abs(lo) / 4.0, np.abs(hi) / 3.0)
    d = Asub.max(axis=2) / 31.0
    f = np.clip(np.round(Asub / np.where(d[:, :, None] == 0, 1, d[:, :, None])), 0, 31)
    sbyte = (f + 32).astype(np.uint8)
    A = d[:, :, None] * f
    vals = np.where(A[:, :, :, None] == 0, 0,
                    np.round(x / np.where(A[:, :, :, None] == 0, 1, A[:, :, :, None])))
    vals = np.clip(vals, -4, 3).astype(np.int32)
    qs = np.zeros((rows, nsb, 2, 32), dtype=np.uint8)
    hm = np.zeros((rows, nsb, 32), dtype=np.uint8)
    vseg = vals.reshape(rows, nsb, 2, 4, 2, 16)
    for n in range(2):
        for j in range(4):
            for seg in range(2):
                v = vseg[:, :, n, j, seg, :]
                idx = slice(seg * 16, seg * 16 + 16)
                qs[:, :, n, idx] |= ((v & 3) << (2 * j)).astype(np.uint8)
                # 32 hmask bytes serve both 128-halves; bit plane continues
                hm[:, :, idx] |= (((v >= 0).astype(np.uint8)) << (4 * n + j))
    b = np.zeros((rows, nsb, 12), dtype=np.uint8)
    for i in range(4):
        b[:, :, i] = (sbyte[:, :, i] & 0x0F) | ((sbyte[:, :, 8 + i] & 0x0F) << 4)
        b[:, :, 4 + i] = (sbyte[:, :, 4 + i] & 0x0F) | ((sbyte[:, :, 12 + i] & 0x0F) << 4)
        b[:, :, 8 + i] = ((sbyte[:, :, i] >> 4) & 3) | (((sbyte[:, :, 4 + i] >> 4) & 3) << 2) | \
                         (((sbyte[:, :, 8 + i] >> 4) & 3) << 4) | (((sbyte[:, :, 12 + i] >> 4) & 3) << 6)
    out = np.empty((rows, nsb, 110), dtype=np.uint8)
    out[:, :, 0:32] = hm
    out[:, :, 32:96] = qs.reshape(rows, nsb, 64)
    out[:, :, 96:108] = b
    out[:, :, 108:110] = d.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    return out.tobytes()


def quantize_q2_k(w):
    rows, cols = w.shape
    assert cols % 256 == 0
    nsb = cols // 256
    x = w.reshape(rows, nsb, 16, 16)
    lo = x.min(axis=3)
    hi = x.max(axis=3)
    Bsub = np.where(lo < 0, -lo, 0.0)
    Asub = np.where(lo < 0, (hi - lo) / 3.0, hi / 3.0)
    d = Asub.max(axis=2) / 15.0
    dm = Bsub.max(axis=2) / 15.0
    sc = np.clip(np.round(Asub / np.where(d[:, :, None] == 0, 1, d[:, :, None])), 0, 15)
    mn = np.clip(np.round(Bsub / np.where(dm[:, :, None] == 0, 1, dm[:, :, None])), 0, 15)
    A = d[:, :, None] * sc
    B = dm[:, :, None] * mn
    q = np.where(A[:, :, :, None] == 0, 0,
                 np.round((x + B[:, :, :, None]) / np.where(A[:, :, :, None] == 0, 1, A[:, :, :, None])))
    q = np.clip(q, 0, 3).astype(np.uint8).reshape(rows, nsb, 2, 4, 2, 16)
    qs = np.zeros((rows, nsb, 2, 32), dtype=np.uint8)
    for n in range(2):
        for j in range(4):
            for seg in range(2):
                idx = slice(seg * 16, seg * 16 + 16)
                qs[:, :, n, idx] |= (q[:, :, n, j, seg, :] << (2 * j)).astype(np.uint8)
    scales = (sc.astype(np.uint8) | (mn.astype(np.uint8) << 4))
    out = np.empty((rows, nsb, 84), dtype=np.uint8)
    out[:, :, 0:16] = scales
    out[:, :, 16:80] = qs.reshape(rows, nsb, 64)
    out[:, :, 80:82] = d.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    out[:, :, 82:84] = dm.astype("<f2").view(np.uint8).reshape(rows, nsb, 2)
    return out.tobytes()


def _nearest_nibbles_iq4(blocks32, d):
    """blocks32 (..., 32) -> (idx (...,32) nearest kvalues_iq4nl under d)."""
    tab = _iq.kvalues_iq4nl.astype(np.float32)
    err = np.abs(blocks32[..., None] - d[..., None, None] * tab)
    return np.argmin(err, axis=-1).astype(np.uint8)


def quantize_iq4_nl(w):
    rows, cols = w.shape
    blk = w.reshape(-1, 32)
    amax = np.max(np.abs(blk), axis=1)
    d = (amax / 127.0).astype(np.float16).astype(np.float32)
    d = np.where(d == 0, np.float16(1e-4).astype(np.float32), d)
    idx = _nearest_nibbles_iq4(blk, d)
    qs = idx[:, :16] | (idx[:, 16:] << 4)
    out = np.empty((len(blk), 18), dtype=np.uint8)
    out[:, 0:2] = np.asarray(d, dtype="<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:18] = qs
    return out.reshape(rows, cols // 32, 18).tobytes()


def quantize_iq4_xs(w):
    rows, cols = w.shape
    sb = w.reshape(-1, 256)
    tab = _iq.kvalues_iq4nl.astype(np.float32)
    amax = np.max(np.abs(sb), axis=1)
    d = (amax / (31.0 * 113.0)).astype(np.float16).astype(np.float32)
    d = np.where(d == 0, np.float16(1e-4).astype(np.float32), d)
    out = np.zeros((len(sb), 136), dtype=np.uint8)
    out[:, 0:2] = np.asarray(d, dtype="<f2").view(np.uint8).reshape(-1, 2)
    scales_h = np.zeros(len(sb), dtype=np.uint32)
    scales_l = np.zeros((len(sb), 4), dtype=np.uint8)
    qs_all = np.zeros((len(sb), 128), dtype=np.uint8)
    sub = sb.reshape(-1, 8, 32)
    for ib in range(8):
        blk = sub[:, ib]                       # (nsb, 32)
        best_err = np.full(len(sb), np.inf)
        best_idx = np.zeros((len(sb), 32), dtype=np.uint8)
        best_ls = np.zeros(len(sb), dtype=np.int32)
        for ls in range(64):
            dl = d * (ls - 32)
            idx = _nearest_nibbles_iq4(blk, dl)
            err = np.sum((blk - dl[:, None] *
                          tab[idx].astype(np.float32)) ** 2, axis=1)
            m = err < best_err
            best_err[m], best_idx[m], best_ls[m] = err[m], idx[m], ls
        qs_all[:, ib * 16:(ib + 1) * 16] = best_idx[:, :16] | (best_idx[:, 16:] << 4)
        scales_l[:, ib // 2] |= (best_ls & 0xF).astype(np.uint8) << (4 * (ib % 2))
        scales_h |= ((best_ls >> 4) & 3).astype(np.uint32) << (2 * ib)
    out[:, 2:4] = scales_h.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = scales_l
    out[:, 8:136] = qs_all
    return out.reshape(rows, cols // 256, 136).tobytes()


def quantize_iq2_s(w):
    rows, cols = w.shape
    sb = w.reshape(-1, 256)
    grids = _iq.iq2s_grid_bytes.astype(np.float32)      # (1024, 8)
    gnorm2 = np.sum(grids ** 2, axis=1)                  # (1024,)
    gmax = float(grids.max())
    amax = np.max(np.abs(sb), axis=1)
    d = (amax / (0.25 * 15.5 * gmax)).astype(np.float16).astype(np.float32)
    d = np.where(d == 0, np.float16(1e-4).astype(np.float32), d)
    groups = sb.reshape(-1, 8, 4, 8)                     # (nsb, ib32, l, 8)
    # per (nsb, ib32, half): choose nibble s so dl*gmax ~ half amax
    half = groups.reshape(-1, 8, 2, 2, 8)                # (nsb, ib32, half, lg, 8)
    hamax = np.max(np.abs(half), axis=(3, 4))            # (nsb, ib32, half)
    s_est = np.clip(np.round(hamax / (d[:, None, None] * 0.25 * gmax)
                             - 0.5), 0, 15).astype(np.int32)
    dl = d[:, None, None] * (0.5 + s_est) * 0.25         # (nsb, ib32, half)
    dl_g = np.repeat(dl, 2, axis=2).reshape(-1, 8, 4)    # (nsb, ib32, l)
    tgt = np.abs(groups) / dl_g[..., None]               # (nsb, ib32, l, 8)
    flat_t = tgt.reshape(-1, 8)
    scores = flat_t @ grids.T                            # (ngroups, 1024)
    err = -2.0 * scores + gnorm2[None, :]
    gidx = np.argmin(err, axis=1).reshape(tgt.shape[:-1])  # (nsb, ib32, l)
    signb = np.sum((groups < 0).astype(np.uint8) << np.arange(8), axis=-1)
    out = np.zeros((len(sb), 82), dtype=np.uint8)
    out[:, 0:2] = np.asarray(d, dtype="<f2").view(np.uint8).reshape(-1, 2)
    qs = out[:, 2:66]
    qs[:, :32] = (gidx & 0xFF).astype(np.uint8).reshape(len(sb), 32)
    qs[:, 32:64] = signb.astype(np.uint8).reshape(len(sb), 32)
    qh = np.zeros((len(sb), 8), dtype=np.uint8)
    for l in range(4):
        qh |= (((gidx[:, :, l] >> 8) & 3).astype(np.uint8) << (2 * l))
    out[:, 66:74] = qh
    slo = s_est[:, :, 0].astype(np.uint8)
    shi = s_est[:, :, 1].astype(np.uint8)
    out[:, 74:82] = slo | (shi << 4)
    return out.reshape(rows, cols // 256, 82).tobytes()


def quantize_iq_random(w, q, rng):
    """Valid-format blocks with constrained scales (garbage values):
    exercises the dequant path; engine vs reference must still agree."""
    rows, cols = w.shape
    bsz = {"iq2_xxs": 66, "iq2_xs": 74, "iq3_xxs": 98, "iq3_s": 110,
           "iq1_s": 50, "iq1_m": 56,
           "iq2_k": 76, "iq3_k": 110, "iq4_k": 144, "iq5_k": 176,
           "iq6_k": 212,
           "tqk6": 26, "tqk7": 30, "tq2_t": 34,
           "tqp5": 42, "tqp6": 50, "tqp7": 58}[q]
    eb = 128 if q in TQ_RANDOM else 256  # elems per block
    nblk = rows * (cols // eb)
    out = rng.integers(0, 256, size=(nblk, bsz), dtype=np.uint8)
    if q == "iq1_m":
        # assembled fp16 scale := 0.03, dl nibbles := 0
        s_bits = int(np.float16(0.03).view(np.uint16))
        sc = [((s_bits >> (4 * i)) & 0xF) << 12 for i in range(4)]
        out[:, 48:56] = np.asarray(sc, dtype="<u2").view(np.uint8).reshape(1, 8)
    elif q == "iq6_k":
        # int8 sub-scales x poly (~130) need a small d to stay sane
        out[:, 0:2] = np.asarray([0.002], dtype="<f2").view(np.uint8)
    else:
        out[:, 0:2] = np.asarray([0.02], dtype="<f2").view(np.uint8)
    return out.reshape(rows, cols // eb, bsz).tobytes()


def build_tensors(rng, quant):
    tensors = []

    def mat(r, c, scale=None):
        s = scale if scale else 0.8 / np.sqrt(c)
        return (rng.standard_normal((r, c)) * s).astype(np.float32)

    def encode_mat(w, q):
        # Like real GGUF converters: K-quants need cols % 256 == 0,
        # other rows fall back to Q8_0.
        if q in TQ_RANDOM and w.shape[1] % 128 != 0:
            q = "q8_0"
        if (q in K_QUANTS or q in ("iq2_k", "iq3_k", "iq4_k", "iq5_k", "iq6_k")) \
                and w.shape[1] % 256 != 0:
            q = "q8_0"
        if q in IQ_SUPER and w.shape[1] % 256 != 0:
            q = "q8_0"
        if q == "iq4_nl" and w.shape[1] % 32 != 0:
            q = "q8_0"
        if q == "f32":
            return T_F32, w.astype("<f4").tobytes()
        if q == "f16":
            return T_F16, w.astype("<f2").tobytes()
        if q == "bf16":
            return T_BF16, (w.view(np.uint32) >> 16).astype("<u2").tobytes()
        if q == "q8_0":
            return T_Q8_0, quantize_q8_0(w)
        if q == "q4_0":
            return T_Q4_0, quantize_q4_0(w)
        if q == "q4_1":
            return T_Q4_1, quantize_q4_1(w)
        if q == "q5_0":
            return T_Q5_0, quantize_q5_0(w)
        if q == "q5_1":
            return T_Q5_1, quantize_q5_1(w)
        if q == "q4_k":
            return T_Q4_K, quantize_q4_k_bytes(w)
        if q == "q5_k":
            return T_Q5_K, quantize_q5_k(w)
        if q == "q6_k":
            return T_Q6_K, quantize_q6_k(w)
        if q == "q3_k":
            return T_Q3_K, quantize_q3_k(w)
        if q == "q2_k":
            return T_Q2_K, quantize_q2_k(w)
        if q == "iq4_nl":
            return T_IQ4_NL, quantize_iq4_nl(w)
        if q == "iq4_xs":
            return T_IQ4_XS, quantize_iq4_xs(w)
        if q == "iq2_s":
            return T_IQ2_S, quantize_iq2_s(w)
        if q in IQ_RANDOM:
            return IQ_RANDOM[q], quantize_iq_random(w, q, rng)
        if q in TQ_RANDOM:
            return TQ_RANDOM[q], quantize_iq_random(w, q, rng)
        raise ValueError(q)

    def add_mat(name, w):
        tp, blob = encode_mat(w, quant)
        tensors.append((name, [w.shape[1], w.shape[0]], tp, blob))

    def add_mat3(name, w3):
        # w3: (n_expert, rows, cols); GGUF dims [cols, rows, n_expert]
        # with expert slabs concatenated in order.
        blobs, tp = [], None
        for e in range(w3.shape[0]):
            t_e, b_e = encode_mat(w3[e], quant)
            tp = tp if tp is not None else t_e
            blobs.append(b_e)
        tensors.append((name, [w3.shape[2], w3.shape[1], w3.shape[0]], tp,
                        b"".join(blobs)))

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
        add_mat(p + "attn_q.weight", mat(NH * HEAD_DIM, D))
        add_mat(p + "attn_k.weight", mat(kv_dim, D))
        add_mat(p + "attn_v.weight", mat(kv_dim, D))
        if QK_NORM:
            hw = (1.0 + 0.05 * rng.standard_normal(HEAD_DIM)).astype(np.float32)
            add_vec(p + "attn_q_norm.weight", hw)
            hw = (1.0 + 0.05 * rng.standard_normal(HEAD_DIM)).astype(np.float32)
            add_vec(p + "attn_k_norm.weight", hw)
        add_mat(p + "attn_output.weight", mat(D, NH * HEAD_DIM))
        add_vec(p + "ffn_norm.weight", norm_w())
        if N_EXPERT:
            add_mat(p + "ffn_gate_inp.weight", mat(N_EXPERT, D))
            add_mat3(p + "ffn_gate_exps.weight",
                     (rng.standard_normal((N_EXPERT, FF, D)) *
                      (0.8 / np.sqrt(D))).astype(np.float32))
            add_mat3(p + "ffn_up_exps.weight",
                     (rng.standard_normal((N_EXPERT, FF, D)) *
                      (0.8 / np.sqrt(D))).astype(np.float32))
            add_mat3(p + "ffn_down_exps.weight",
                     (rng.standard_normal((N_EXPERT, D, FF)) *
                      (0.8 / np.sqrt(FF))).astype(np.float32))
            if SHARED_EXP:
                add_mat(p + "ffn_gate_shexp.weight", mat(FF, D))
                add_mat(p + "ffn_up_shexp.weight", mat(FF, D))
                add_mat(p + "ffn_down_shexp.weight", mat(D, FF))
        else:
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
    if N_EXPERT:
        w_kv_u32(f"{ARCH}.expert_count", N_EXPERT)
        w_kv_u32(f"{ARCH}.expert_used_count", N_EXPERT_USED)
    w_kv_u32(f"{ARCH}.attention.head_count", NH)
    w_kv_u32(f"{ARCH}.attention.head_count_kv", NKV)
    w_kv_u32(f"{ARCH}.attention.key_length", HEAD_DIM)
    w_kv_u32(f"{ARCH}.attention.value_length", HEAD_DIM)
    w_kv_u32(f"{ARCH}.rope.dimension_count", HEAD_DIM)
    w_kv_f32(f"{ARCH}.rope.freq_base", 10000.0)
    w_kv_f32(f"{ARCH}.attention.layer_norm_rms_epsilon", 1e-5)
    w_kv_u32("general.alignment", 32)
    if TRELLIS:
        w_kv_u32("agention.trellis.state_bits", 15)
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
    global D, FF, HEAD_DIM, NH, NKV, CTX, ARCH, QK_NORM, N_EXPERT, N_EXPERT_USED, SHARED_EXP, TRELLIS
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"] + list(K_QUANTS) +
                    ["iq4_nl", "iq4_xs", "iq2_s", "iq2_xxs", "iq2_xs",
                     "iq3_xxs", "iq3_s", "iq1_s", "iq1_m",
                     "iq2_k", "iq3_k", "iq4_k", "iq5_k", "iq6_k",
                     "tqk6", "tqk7", "tq2_t", "tqp5", "tqp6", "tqp7"],
                    default="f32")
    ap.add_argument("--arch", choices=["qwen2", "qwen3", "llama"], default="qwen2",
                    help="architecture string (llama -> AUTO interleaved RoPE)")
    ap.add_argument("--qk-norm", action="store_true",
                    help="emit attn_q_norm/attn_k_norm tensors (Qwen3-style)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=None,
                    help="embedding dim override (K-quants need d %% 256 == 0 "
                         "for every matrix to be stored as K; else Q8_0 fallback)")
    ap.add_argument("--ff", type=int, default=None, help="feed-forward dim override")
    ap.add_argument("--nh", type=int, default=None, help="attention head count override")
    ap.add_argument("--nkv", type=int, default=None,
                    help="KV head count override (GQA shape, e.g. 8 for a "
                         "Qwen3-4B-shaped fixture; default 2)")
    ap.add_argument("--ctx", type=int, default=None,
                    help="context_length override (default 512)")
    ap.add_argument("--hd", type=int, default=None,
                    help="head_dim override (decoupled q_dim = nh*hd != d, Qwen3-style)")
    ap.add_argument("--name", default=None, help="output model name (default: quant)")
    ap.add_argument("--moe", type=int, default=0, help="expert count (0 = dense FFN)")
    ap.add_argument("--moe-used", type=int, default=2, help="experts per token (top-k)")
    ap.add_argument("--shared-expert", action="store_true",
                    help="emit a shared expert (MoE only)")
    args = ap.parse_args()
    ARCH = args.arch
    TRELLIS = args.quant in TQ_RANDOM
    QK_NORM = args.qk_norm
    N_EXPERT = args.moe
    N_EXPERT_USED = args.moe_used
    SHARED_EXP = args.shared_expert
    if args.nh:
        NH = args.nh
    if args.nkv:
        NKV = args.nkv
    if args.ctx:
        CTX = args.ctx
    if args.d:
        D = args.d
    HEAD_DIM = args.hd if args.hd else D // NH
    if args.ff:
        FF = args.ff
    rng = np.random.default_rng(args.seed)
    tensors = build_tensors(rng, args.quant)
    b2u = byte_to_unicode()
    tokens = [b2u[b] for b in range(256)] + ["<bos>", "<eos>"] + \
             [f"tok{i}" for i in range(258, VOCAB)]
    types = [1] * 256 + [3, 3] + [1] * (VOCAB - 258)
    write_gguf(args.out, tensors, tokens, types)


if __name__ == "__main__":
    main()
