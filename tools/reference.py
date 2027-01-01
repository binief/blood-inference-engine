"""NumPy reference forward pass for tiny GGUF models.

Independent implementation (reads weights via gguf_reader.py, does the
math in float64/float32 NumPy) to cross-check the C engine:

    python3 make_tiny_gguf.py --quant f32 --out /tmp/tiny-f32.gguf
    python3 reference.py /tmp/tiny-f32.gguf --tokens 10,20,30,40,50 \
        --bood ../bood

Compares final-position logits (C engine dumps them via
BOOD_DUMP_LOGITS) with the NumPy result: max abs diff + cosine sim.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import GGUF  # noqa: E402


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps) * w


def rope(v, pos, rope_dim, base, mode, head_dim):
    v = v.copy()
    half = rope_dim // 2
    for i in range(half):
        theta = pos * base ** (-2.0 * i / rope_dim)
        c, s = np.cos(theta), np.sin(theta)
        if mode == "neox":
            i0, i1 = i, i + half
        else:
            i0, i1 = 2 * i, 2 * i + 1
        a, b = v[i0], v[i1]
        v[i0] = a * c - b * s
        v[i1] = a * s + b * c
    return v


def forward(g, tokens, rope_mode="neox"):
    kv = g.kv
    arch = kv["general.architecture"]
    nl, d = kv[f"{arch}.block_count"], kv[f"{arch}.embedding_length"]
    nh, nkv = kv[f"{arch}.attention.head_count"], kv[f"{arch}.attention.head_count_kv"]
    hd = kv.get(f"{arch}.attention.key_length", d // nh)  # decoupled head_dim
    eps = kv[f"{arch}.attention.layer_norm_rms_epsilon"]
    base = kv[f"{arch}.rope.freq_base"]
    rope_dim = kv.get(f"{arch}.rope.dimension_count", hd)
    group = nh // nkv
    n_exp = kv.get(f"{arch}.expert_count", 0)
    exp_used = kv.get(f"{arch}.expert_used_count", 0)
    exp_wscale = kv.get(f"{arch}.expert_weights_scale", 1.0)

    embd = g.dequant("token_embd.weight")
    # cache per-layer weights (dequantized once)
    layers = []
    for i in range(nl):
        p = f"blk.{i}."
        names = ["attn_norm.weight", "attn_q.weight", "attn_k.weight",
                 "attn_v.weight", "attn_output.weight", "ffn_norm.weight"]
        if n_exp:
            names += ["ffn_gate_inp.weight", "ffn_gate_exps.weight",
                      "ffn_up_exps.weight", "ffn_down_exps.weight"]
            for sh in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                       "ffn_down_shexp.weight"]:
                if p + sh in g.tensors:
                    names.append(sh)
        else:
            names += ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]
        L = {k: g.dequant(p + k) for k in names}
        for bname in ["attn_q.bias", "attn_k.bias", "attn_v.bias",
                      "attn_q_norm.weight", "attn_k_norm.weight"]:
            if p + bname in g.tensors:
                L[bname] = g.dequant(p + bname)
        layers.append(L)
    out_w = g.dequant("output.weight") if "output.weight" in g.tensors else embd
    out_norm = g.dequant("output_norm.weight")

    k_cache = [[] for _ in range(nl)]
    v_cache = [[] for _ in range(nl)]
    logits = None
    for pos, tok in enumerate(tokens):
        x = embd[tok].astype(np.float64)
        for li, L in enumerate(layers):
            h = rmsnorm(x, L["attn_norm.weight"], eps)
            q = L["attn_q.weight"].astype(np.float64) @ h
            k = L["attn_k.weight"].astype(np.float64) @ h
            v = L["attn_v.weight"].astype(np.float64) @ h
            if "attn_q.bias" in L: q = q + L["attn_q.bias"]
            if "attn_k.bias" in L: k = k + L["attn_k.bias"]
            if "attn_v.bias" in L: v = v + L["attn_v.bias"]
            if "attn_q_norm.weight" in L:  # Qwen3 per-head q/k RMSNorm
                for hh in range(nh):
                    q[hh * hd:(hh + 1) * hd] = rmsnorm(
                        q[hh * hd:(hh + 1) * hd], L["attn_q_norm.weight"], eps)
            if "attn_k_norm.weight" in L:
                for hh in range(nkv):
                    k[hh * hd:(hh + 1) * hd] = rmsnorm(
                        k[hh * hd:(hh + 1) * hd], L["attn_k_norm.weight"], eps)
            for hh in range(nh):
                q[hh * hd:(hh + 1) * hd] = rope(q[hh * hd:(hh + 1) * hd], pos, rope_dim, base, rope_mode, hd)
            for hh in range(nkv):
                k[hh * hd:(hh + 1) * hd] = rope(k[hh * hd:(hh + 1) * hd], pos, rope_dim, base, rope_mode, hd)
            k_cache[li].append(k)
            v_cache[li].append(v)
            attn = np.zeros(nh * hd)  # q_dim may differ from d (Qwen3)
            K = np.stack(k_cache[li])   # (T, kv_dim)
            V = np.stack(v_cache[li])
            for hh in range(nh):
                kvh = hh // group
                qh = q[hh * hd:(hh + 1) * hd]
                scores = K[:, kvh * hd:(kvh + 1) * hd] @ qh / np.sqrt(hd)
                scores = scores - scores.max()
                p = np.exp(scores); p /= p.sum()
                attn[hh * hd:(hh + 1) * hd] = p @ V[:, kvh * hd:(kvh + 1) * hd]
            x = x + L["attn_output.weight"].astype(np.float64) @ attn
            h = rmsnorm(x, L["ffn_norm.weight"], eps)
            if n_exp:
                # llama.cpp build_moe_ffn: softmax over all experts,
                # top-k by prob, weights renormalized (clamp 6.1e-5)
                rlog = L["ffn_gate_inp.weight"].astype(np.float64) @ h
                pr = np.exp(rlog - rlog.max())
                pr /= pr.sum()
                idx = np.argsort(-pr, kind="stable")[:exp_used]
                wts = pr[idx]
                wts = wts / max(wts.sum(), 6.103515625e-5) * exp_wscale
                acc = np.zeros_like(x)
                for wi, e in zip(wts, idx):
                    ge = L["ffn_gate_exps.weight"][e].astype(np.float64) @ h
                    ue = L["ffn_up_exps.weight"][e].astype(np.float64) @ h
                    mide = (ge / (1.0 + np.exp(-ge))) * ue
                    acc += wi * (L["ffn_down_exps.weight"][e].astype(np.float64) @ mide)
                if "ffn_gate_shexp.weight" in L:
                    gs = L["ffn_gate_shexp.weight"].astype(np.float64) @ h
                    us = L["ffn_up_shexp.weight"].astype(np.float64) @ h
                    mids = (gs / (1.0 + np.exp(-gs))) * us
                    acc += L["ffn_down_shexp.weight"].astype(np.float64) @ mids
                x = x + acc
            else:
                gate = L["ffn_gate.weight"].astype(np.float64) @ h
                up = L["ffn_up.weight"].astype(np.float64) @ h
                mid = (gate / (1.0 + np.exp(-gate))) * up
                x = x + L["ffn_down.weight"].astype(np.float64) @ mid
        logits = out_w.astype(np.float64) @ rmsnorm(x, out_norm, eps)
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", default="10,20,30,40,50")
    ap.add_argument("--rope", choices=["neox", "interleaved", "auto"], default="neox")
    ap.add_argument("--bood", default="./bood")
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--min-cos", type=float, default=0.999,
                    help="cosine floor (lower it for lossy KV-cache modes, "
                         "e.g. BOOD_KV_Q4=1 where 4-bit K/V costs ~1-2%)")
    args = ap.parse_args()

    toks = [int(t) for t in args.tokens.split(",")]
    g = GGUF(args.model)
    rope_mode = args.rope
    if rope_mode == "auto":  # mirror engine.c: llama-arch -> interleaved
        rope_mode = ("interleaved" if g.kv["general.architecture"] == "llama"
                     else "neox")
    ref = forward(g, toks, rope_mode)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        dump = tf.name
    env = dict(os.environ, BOOD_DUMP_LOGITS=dump)
    # NOTE: raw bytes (not text=True) — generated tokens can be arbitrary
    # bytes with the tiny tokenizer, which is not valid UTF-8.
    r = subprocess.run(
        [args.bood, "run", "-m", args.model, "--prompt-tokens", args.tokens,
         "--rope", args.rope, "-n", "1", "--greedy"],
        capture_output=True, env=env, timeout=120)
    if r.returncode != 0:
        print("bood failed:",
              r.stdout[-2000:].decode("utf-8", "replace"),
              r.stderr[-2000:].decode("utf-8", "replace"))
        sys.exit(1)
    got = np.fromfile(dump, dtype=np.float32).astype(np.float64)
    os.unlink(dump)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    maxdiff = float(np.max(np.abs(got - ref)))
    denom = np.linalg.norm(got) * np.linalg.norm(ref)
    cos = float(got @ ref / denom) if denom else 1.0
    arg_ok = int(np.argmax(got)) == int(np.argmax(ref))
    print(f"max|diff|={maxdiff:.3e}  cosine={cos:.8f}  argmax_match={arg_ok}  "
          f"ref_argmax={int(np.argmax(ref))} got_argmax={int(np.argmax(got))}")
    ok = maxdiff <= args.tol and cos > args.min_cos  # quantized runs: --tol 0.05
    print("PASS" if ok else f"FAIL (tol={args.tol})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
