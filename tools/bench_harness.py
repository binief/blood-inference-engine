#!/usr/bin/env python3
"""Benchmark harness: blood vs llama.cpp on the same GGUF, recording
the environment in JSON. Runnable standalone or in a Kaggle notebook:

    import subprocess, sys
    subprocess.run([sys.executable, "tools/bench_harness.py",
                    "--model", "model-q2_k.gguf", "--llama", "./llama-bench",
                    "--llama-dir", "/path/to/llama.cpp",
                    "--out", "bench-results.json"], check=True)

Runs blood at -t THREADS for each requested ISA path
(--isa avx2,avx512,vnni; BOOD_ISA is clamped to what the CPU has, and
the effective and detected levels are parsed from blood's stderr
and recorded; rows whose effective level differs from the
requested one are kept but marked invalid) interleaved rep-by-rep
with llama-bench. Reports medians over --reps runs.

Prompt token ids are derived from the model's vocab size (read via
`bood info`) so the same script works on synthetic and real GGUFs.
Stdlib only.
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time


def cpu_info():
    info = {"model": "unknown", "machine": platform.machine(),
            "logical_cpus": os.cpu_count() or 0, "flags": {}}
    try:
        text = open("/proc/cpuinfo").read()
    except OSError:
        return info
    m = re.search(r"model name\s*:\s*(.+)", text)
    if m:
        info["model"] = m.group(1).strip()
    flags = ""
    m = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
    if m:
        flags = m.group(1)
    for f in ("avx2", "avx512f", "avx512bw", "avx512vl",
              "avx512_vnni", "fma", "f16c", "bmi2"):
        info["flags"][f] = f in flags.split()
    return info


def git_commit(path):
    try:
        out = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def blood_vocab(bood, model):
    try:
        out = subprocess.run([bood, "info", "-m", model],
                             capture_output=True, text=True, errors="replace", timeout=60)
        m = re.search(r"vocab=(\d+)", out.stdout + out.stderr)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 300


def prompt_ids(vocab, n):
    v = vocab if vocab > 32 else 300
    return ",".join(str((10 + 7 * i) % v) for i in range(n))


_BLOOD_RE = re.compile(
    r"prefill=([\d.]+) tok/s.*decode=([\d.]+) tok/s")
_ISA_RE = re.compile(r"effective ISA level (\d+)")
_DETECTED_RE = re.compile(r"ISA detected level (\d+)")
ISA_LEVELS = {"avx2": 1, "avx512": 2, "vnni": 3}
_KERNELS_RE = re.compile(
    r"kernels: Q2_K prefill=(\w+) decode=(\w+) \| "
    r"Q3_K prefill=(\w+) decode=(\w+)")
_KLEVEL = {"scalar": 0, "avx2": 1, "bw": 2, "vnni": 3}


def model_kquant(model):
    """Q2_K/Q3_K from the model filename, or None (kernel fields
    in the JSON are then left null; validity uses ISA only)."""
    b = os.path.basename(model).lower()
    if "q2_k" in b:
        return "Q2_K"
    if "q3_k" in b:
        return "Q3_K"
    return None


def run_blood_once(bood, model, ids, gen, threads, isa):
    env = dict(os.environ)
    if isa:
        env["BOOD_ISA"] = isa
    # measure pure kernel paths; the level-3 prefill calibration pick
    # is a runtime default, not a kernel property
    env["BOOD_NO_CALIB"] = "1"
    out = subprocess.run(
        [bood, "bench", "-m", model, "--prompt-tokens", ids,
         "-n", str(gen), "-t", str(threads)],
        capture_output=True, text=True, errors="replace", timeout=3600, env=env)
    text = out.stdout + out.stderr
    m = _BLOOD_RE.search(text)
    if not m:
        raise RuntimeError(f"could not parse blood bench output:\n{text[-2000:]}")
    mi = _ISA_RE.search(text)
    md = _DETECTED_RE.search(text)
    mk = _KERNELS_RE.search(text)
    kernels = None
    if mk:
        kernels = {"Q2_K": {"prefill": mk.group(1), "decode": mk.group(2)},
                   "Q3_K": {"prefill": mk.group(3), "decode": mk.group(4)}}
    return (float(m.group(1)), float(m.group(2)),
            (int(mi.group(1)) if mi else None),
            (int(md.group(1)) if md else None), kernels)


def run_llama_once(llama_bench, model, pp, gen, threads):
    out = subprocess.run(
        [llama_bench, "-m", model, "-t", str(threads),
         "-p", str(pp), "-n", str(gen), "-r", "1"],
        capture_output=True, text=True, errors="replace", timeout=3600)
    text = out.stdout + out.stderr
    mp = re.search(r"pp%d[^|]*\|\s*([\d.]+)" % pp, text)
    mg = re.search(r"tg%d[^|]*\|\s*([\d.]+)" % gen, text)
    if not mp or not mg:
        raise RuntimeError(f"could not parse llama-bench output:\n{text[-2000:]}")
    return float(mp.group(1)), float(mg.group(1))


def median(xs):
    return statistics.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", required=True,
                    help="GGUF model path (repeatable)")
    ap.add_argument("--bood", default="./bood")
    ap.add_argument("--llama", default=None, help="path to llama-bench")
    ap.add_argument("--llama-dir", default=None,
                    help="llama.cpp checkout (for its commit hash)")
    ap.add_argument("--llama-commit", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--pp", type=int, default=768, help="prompt tokens")
    ap.add_argument("--gen", type=int, default=128, help="generated tokens")
    ap.add_argument("--isa", default="avx2,avx512,vnni",
                    help="comma-separated BOOD_ISA values for blood")
    ap.add_argument("--out", default="bench-results.json")
    args = ap.parse_args()

    blood_commit = git_commit(os.path.dirname(os.path.abspath(__file__)))
    llama_commit = args.llama_commit or (
        git_commit(args.llama_dir) if args.llama_dir else "unknown")
    isas = [s.strip() for s in args.isa.split(",") if s.strip()]
    results = []
    blood_detected = None
    for model in args.model:
        vocab = blood_vocab(args.bood, model)
        ids = prompt_ids(vocab, args.pp)
        # Interleave: reps are the outer loop, ISAs (and llama.cpp,
        # if given) run inside each rep, so host drift affects
        # every configuration about equally.
        acc = {isa: {"pres": [], "decs": [], "eff": None, "det": None,
                     "kernels": None}
               for isa in isas}
        llama_pres, llama_decs = [], []
        for _rep in range(args.reps):
            for isa in isas:
                p, d, e, det, kern = run_blood_once(
                    args.bood, model, ids, args.gen, args.threads, isa)
                a = acc[isa]
                a["pres"].append(p)
                a["decs"].append(d)
                a["eff"] = e
                a["det"] = det
                a["kernels"] = kern
                if det is not None:
                    blood_detected = det
            if args.llama:
                p, d = run_llama_once(args.llama, model, args.pp,
                                      args.gen, args.threads)
                llama_pres.append(p)
                llama_decs.append(d)
        for isa in isas:
            a = acc[isa]
            want = ISA_LEVELS.get(isa)
            valid = want is not None and a["eff"] == want
            kern = (a["kernels"] or {}).get(model_kquant(model))
            kernel_bad = False
            if kern and want is not None:
                kp = _KLEVEL.get(kern["prefill"], -1)
                kd = _KLEVEL.get(kern["decode"], -1)
                kernel_bad = (kp < 0 or kd < 0 or kp > want or kd > want
                              or (want >= 1 and (kp == 0 or kd == 0)))
                if kernel_bad:
                    valid = False
            results.append({
                "model": model, "engine": "blood",
                "isa_requested": isa, "isa_detected": a["det"],
                "isa_effective": a["eff"], "valid": valid,
                "kernel_prefill": kern["prefill"] if kern else None,
                "kernel_decode": kern["decode"] if kern else None,
                "prefill_tok_s_median": median(a["pres"]),
                "decode_tok_s_median": median(a["decs"]),
                "prefill_runs": a["pres"], "decode_runs": a["decs"],
            })
            print(f"blood  {model} ISA={isa} (eff {a['eff']}) "
                  f"pp{args.pp}={median(a['pres']):.1f} "
                  f"tg={median(a['decs']):.1f} tok/s")
            if not valid:
                extra = ""
                if kernel_bad:
                    extra = (f" kernels prefill={kern['prefill']} "
                             f"decode={kern['decode']} inconsistent "
                             f"with requested level {want};")
                print(f"warning: blood ISA={isa} requested level "
                      f"{want}, effective level {a['eff']} "
                      f"(detected {a['det']});{extra} row kept in "
                      f"JSON but marked invalid")
        if args.llama:
            results.append({
                "model": model, "engine": "llama.cpp",
                "prefill_tok_s_median": median(llama_pres),
                "decode_tok_s_median": median(llama_decs),
                "prefill_runs": llama_pres, "decode_runs": llama_decs,
            })
            print(f"llama  {model} pp{args.pp}={median(llama_pres):.1f} "
                  f"tg={median(llama_decs):.1f} tok/s")

    cpu = cpu_info()
    cpu["isa_detected"] = blood_detected
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu": cpu,
        "blood_commit": blood_commit,
        "llama_commit": llama_commit,
        "threads": args.threads,
        "reps": args.reps,
        "prompt_tokens": args.pp,
        "gen_tokens": args.gen,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
