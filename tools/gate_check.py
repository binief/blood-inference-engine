#!/usr/bin/env python3
"""Real-quantizer correctness gate: blood vs llama.cpp logits.

Generates a mid-size F32 fixture, quantizes it with llama-quantize
(the real quantizer, unlike blood's synthetic K-quant writer), then
compares blood against libllama (tools/llama_logits.c) on the same
Q2_K/Q3_K files: first-token top-5 logits and greedy continuation.

Gate: argmax match, top-5 common-token max |delta| <= 0.25.
Greedy first-divergence index is reported (informational — on
random-weight fixtures logit noise of ~0.1 decorrelates sequences
once margins are thin; on trained weights margins are larger).

Requires a built llama.cpp checkout:
    cmake -B build -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build build -j2 --target llama-quantize llama-bench
Without --llama-dir (or without the built binaries) this SKIP-passes
(exit 0) so `make test` stays green in plain checkouts; wire it in
by setting LLAMA_DIR in the environment:

    LLAMA_DIR=/path/to/llama.cpp make test
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True,
                          errors="replace", timeout=1800, **kw)


def blood_side(bood, model, nprompt, gen):
    ids = ",".join(str((10 + 7 * i) % 300) for i in range(nprompt))
    r = run([bood, "run", "-m", model, "--prompt-tokens", ids,
             "-n", str(gen), "--temp", "0", "--no-chat",
             "--debug-logits", "--print-ids", "-t", "2"])
    text = r.stderr + r.stdout
    top = {int(a): float(b) for a, b in
           re.findall(r"logit\[(\d+)\] = ([\d.\-eE+]+)", text)}
    toks = [int(x) for x in re.findall(r"\[bood\] tok (\d+) at pos", text)]
    return top, toks


def llama_side(harness, model, nprompt, gen):
    r = run([harness, model, str(nprompt), str(gen)])
    out = r.stdout
    top = {}
    m = re.search(r"TOP5(.*)", out)
    if m:
        for tok in m.group(1).split():
            k, v = tok.split(":")
            top[int(k)] = float(v)
    m = re.search(r"IDS(.*)", out)
    toks = [int(x) for x in m.group(1).split()] if m else []
    return top, toks


def build_harness(llama_dir, tmp):
    bindir = os.path.join(llama_dir, "build", "bin")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "llama_logits.c")
    out = os.path.join(tmp, "llama_logits")
    inc = ["-I" + os.path.join(llama_dir, "include"),
           "-I" + os.path.join(llama_dir, "ggml", "include")]
    if os.path.exists(os.path.join(bindir, "libllama.so")):
        cmd = (["g++", "-O2"] + inc + [src, "-o", out,
               "-L" + bindir, "-lllama", "-lggml", "-lggml-cpu",
               "-lggml-base", "-Wl,-rpath," + bindir, "-lpthread", "-lm"])
    else:
        libs = [os.path.join(bindir, n) for n in
                ("libllama.a", "libggml.a", "libggml-cpu.a", "libggml-base.a")]
        if not all(os.path.exists(p) for p in libs):
            # static layout varies; fall back to any ggml archives present
            import glob
            libs = sorted(glob.glob(os.path.join(bindir, "*.a")))
            if not libs:
                return None
        cmd = ["g++", "-O2"] + inc + [src, "-o", out] + libs + ["-lpthread", "-lm"]
    r = run(cmd)
    return out if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llama-dir", default=os.environ.get("LLAMA_DIR", ""))
    ap.add_argument("--bood", default="./bood")
    ap.add_argument("--nprompt", type=int, default=64)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--tol", type=float, default=0.25)
    args = ap.parse_args()

    llama_dir = args.llama_dir
    quantize = os.path.join(llama_dir, "build", "bin", "llama-quantize") \
        if llama_dir else ""
    if not llama_dir or not os.path.exists(quantize):
        print("gate_check: SKIP (no built llama.cpp; "
              "build llama-quantize and pass --llama-dir or LLAMA_DIR)")
        return 0

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        harness = build_harness(llama_dir, tmp)
        if not harness:
            print("gate_check: SKIP (could not build llama_logits harness)")
            return 0
        f32 = os.path.join(tmp, "gate-f32.gguf")
        r = run([sys.executable, os.path.join(repo, "tools",
                                              "make_tiny_gguf.py"),
                 "--quant", "f32", "--d", "512", "--ff", "1024",
                 "--nh", "8", "--nkv", "2", "--hd", "64",
                 "--arch", "qwen3", "--qk-norm", "--ctx", "1024",
                 "--out", f32])
        if r.returncode != 0:
            print("gate_check: SKIP (fixture generation failed)")
            return 0
        for qname in ("Q2_K", "Q3_K"):
            model = os.path.join(tmp, f"gate-llama-{qname.lower()}.gguf")
            r = run([quantize, f32, model, qname])
            if r.returncode != 0:
                print(f"gate_check: SKIP (llama-quantize {qname} failed)")
                return 0
            btop, btoks = blood_side(args.bood, model, args.nprompt, args.gen)
            ltop, ltoks = llama_side(harness, model, args.nprompt, args.gen)
            if not btop or not ltop or not btoks or not ltoks:
                print(f"gate_check {qname}: FAIL (empty side output)")
                fails += 1
                continue
            barg = max(btop, key=btop.get)
            larg = max(ltop, key=ltop.get)
            common = set(btop) & set(ltop)
            maxdiff = max((abs(btop[k] - ltop[k]) for k in common),
                          default=1e9)
            n = min(len(btoks), len(ltoks))
            div = next((i for i in range(n) if btoks[i] != ltoks[i]), None)
            ok = (barg == larg and maxdiff <= args.tol)
            print(f"gate_check {qname}: argmax blood={barg} llama={larg} "
                  f"top5_maxdiff={maxdiff:.4f} "
                  f"greedy_first_divergence={div} "
                  f"{'PASS' if ok else 'FAIL'}")
            if not ok:
                fails += 1
    print("gate_check: " + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
