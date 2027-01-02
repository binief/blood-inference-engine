#!/usr/bin/env python3
"""Repeated interleaved A/B kernel measurement (Step A).

For each model and each phase (prefill at pp768, decode at
tg128), forces each kernel via BOOD_PREFILL_KERNEL /
BOOD_DECODE_KERNEL (+ BOOD_NO_CALIB=1) and interleaves the
candidates within each rep (rep-major, kernel order rotated per
rep), N=7 reps by default. Records every rep value, median/min/
max/IQR, paired per-rep differences against the level-order
default (VNNI), and win counts.

Decision gate per (type, phase): a challenger is a "real winner"
iff its median beats the default's median by >= 5% AND it wins
in at least reps-1 of the paired reps (6 of 7 by default).

Prefill runs use -n 1 (the prefill number is what matters);
decode runs use a shorter prompt (--pp-decode, default 256) to
keep the sweep affordable — the decode tok/s is what matters.
Both phases are forced explicitly in every run (the other phase
pinned to the default kernel) so nothing is left to calibration.

Stdlib only; runnable in a Kaggle notebook:

    python3 tools/kernel_ab_bench.py \
        --model model-q2_k.gguf --model model-q3_k.gguf \
        --bood ./bood --out kernel-ab.json --summary kernel-ab.txt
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

PREFILL_RE = re.compile(r"prefill=([\d.]+) tok/s")
DECODE_RE = re.compile(r"decode=([\d.]+) tok/s")
KERNELS_RE = re.compile(r"\[bood\] kernels: (.+)")
VOCAB_RE = re.compile(r"vocab=(\d+)")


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


def run_cmd(cmd, env_extra, timeout=900):
    env = dict(os.environ)
    env.update(env_extra)
    env["BOOD_NO_CALIB"] = "1"
    r = subprocess.run(cmd, capture_output=True, text=True,
                       errors="replace", timeout=timeout, env=env)
    return r.returncode, r.stdout + r.stderr


def blood_vocab(bood, model):
    try:
        rc, text = run_cmd([bood, "info", "-m", model], {}, timeout=120)
        m = VOCAB_RE.search(text)
        if m:
            return int(m.group(1)), text
    except Exception:
        pass
    return 300, ""


def bench_once(bood, model, ids, gen, threads, prefill_k, decode_k):
    rc, text = run_cmd(
        [bood, "bench", "-m", model, "--prompt-tokens", ids,
         "-n", str(gen), "-t", str(threads)],
        {"BOOD_PREFILL_KERNEL": prefill_k,
         "BOOD_DECODE_KERNEL": decode_k})
    mp = PREFILL_RE.search(text)
    md = DECODE_RE.search(text)
    if rc != 0 or not mp or not md:
        return None, None, text[-500:]
    return float(mp.group(1)), float(md.group(1)), ""


def stats(values):
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return {"values": values, "n": 0, "median": None, "min": None,
                "max": None, "q1": None, "q3": None, "iqr": None}
    qs = statistics.quantiles(xs, n=4, method="inclusive") \
        if len(xs) >= 2 else [xs[0], xs[0], xs[0]]
    return {"values": values, "n": len(xs),
            "median": statistics.median(xs), "min": xs[0],
            "max": xs[-1], "q1": qs[0], "q3": qs[2],
            "iqr": qs[2] - qs[0]}


def paired(cand, default):
    diffs, wins = [], 0
    for c, d in zip(cand, default):
        if c is None or d is None:
            diffs.append(None)
            continue
        diffs.append(100.0 * (c - d) / d if d else None)
        if c > d:
            wins += 1
    valid = [x for x in diffs if x is not None]
    return {"diffs_pct": diffs, "wins": wins,
            "median_diff_pct": statistics.median(valid) if valid else None}


def decide(kernels_stats, pairs, default_k, reps):
    """Real-winner gate: median beats default by >=5% AND wins
    at least reps-1 paired reps. Returns (winner_or_None, detail)."""
    dmed = kernels_stats[default_k]["median"]
    need_wins = max(1, reps - 1)
    detail = {"default": default_k, "needed_wins": need_wins,
              "challengers": {}}
    best, best_med = None, None
    for k, st in kernels_stats.items():
        if k == default_k:
            continue
        beat = (100.0 * (st["median"] - dmed) / dmed
                if st["median"] is not None and dmed else None)
        wins = pairs[k]["wins"] if k in pairs else 0
        qualifies = (beat is not None and beat >= 5.0
                     and wins >= need_wins)
        detail["challengers"][k] = {
            "median_beat_pct": beat, "wins": wins,
            "qualifies": qualifies}
        if qualifies and (best_med is None or st["median"] > best_med):
            best, best_med = k, st["median"]
    detail["winner"] = best
    return best, detail


def fmt(x, nd=1):
    return f"{x:.{nd}f}" if x is not None else "-"


def summarize(report):
    lines = []
    lines.append(f"Step A kernel A/B: {report['timestamp_utc']}")
    lines.append(f"cpu: {report['cpu']['model']} "
                 f"(logical={report['cpu']['logical_cpus']}) "
                 f"blood={report['blood_commit'][:12]} "
                 f"reps={report['reps']} pp={report['prompt_tokens']} "
                 f"pp_decode={report['pp_decode']} gen={report['gen_tokens']}")
    for path, m in report["models"].items():
        lines.append(f"\nmodel: {path}  vocab={m['vocab']}")
        lines.append(f"  startup kernels line: {m['kernel_table']!r}")
        for phase in ("prefill", "decode"):
            ph = m["phases"][phase]
            lines.append(f"  [{phase}] default={ph['default']}")
            lines.append(f"    {'kernel':<8} {'median':>9} "
                         f"{'min':>9} {'max':>9} {'iqr':>8} "
                         f"{'beat%':>7} {'wins':>5}")
            for k, st in ph["kernels"].items():
                det = ph["decision"]["challengers"].get(k)
                beat = det["median_beat_pct"] if det else 0.0
                wins = det["wins"] if det else "-"
                lines.append(
                    f"    {k:<8} {fmt(st['median']):>9} "
                    f"{fmt(st['min']):>9} {fmt(st['max']):>9} "
                    f"{fmt(st['iqr']):>8} {fmt(beat):>7} {wins!s:>5}")
            w = ph["decision"]["winner"]
            lines.append(f"    decision: "
                         f"{('REAL WINNER: ' + w) if w else 'no challenger qualifies (default stands)'}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", required=True,
                    help="GGUF model path (repeatable)")
    ap.add_argument("--bood", default="./bood")
    ap.add_argument("--kernels", default="vnni,bw,avx2",
                    help="comma-separated kernels to force")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--pp", type=int, default=768,
                    help="prompt tokens for prefill runs")
    ap.add_argument("--pp-decode", type=int, default=256,
                    help="prompt tokens for decode runs")
    ap.add_argument("--gen", type=int, default=128,
                    help="generated tokens for decode runs")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="kernel-ab-results.json")
    ap.add_argument("--summary", default=None,
                    help="also write the text summary to this file")
    args = ap.parse_args()

    kernels = [s.strip() for s in args.kernels.split(",") if s.strip()]
    default_k = "vnni" if "vnni" in kernels else kernels[0]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu": cpu_info(),
        "blood_commit": git_commit(script_dir),
        "bood": os.path.abspath(args.bood),
        "reps": args.reps,
        "prompt_tokens": args.pp,
        "pp_decode": args.pp_decode,
        "gen_tokens": args.gen,
        "threads": args.threads,
        "kernels_tested": kernels,
        "models": {},
    }
    for model in args.model:
        vocab, info_text = blood_vocab(args.bood, model)
        km = KERNELS_RE.search(info_text)
        entry = {"vocab": vocab,
                 "kernel_table": km.group(1) if km else None,
                 "phases": {}}
        ids_pp = ",".join(str((10 + 7 * i) % vocab)
                          for i in range(args.pp))
        ids_pd = ",".join(str((10 + 7 * i) % vocab)
                          for i in range(args.pp_decode))
        # values[phase][kernel] = per-rep tok/s (None on failure)
        values = {"prefill": {k: [] for k in kernels},
                  "decode": {k: [] for k in kernels}}
        errors = []
        for rep in range(args.reps):
            order = kernels[rep % len(kernels):] + kernels[:rep % len(kernels)]
            for k in order:
                p, _, err = bench_once(args.bood, model, ids_pp, 1,
                                       args.threads, k, default_k)
                values["prefill"][k].append(p)
                if err:
                    errors.append(f"prefill {k} rep{rep}: {err}")
            for k in order:
                _, d, err = bench_once(args.bood, model, ids_pd, args.gen,
                                       args.threads, default_k, k)
                values["decode"][k].append(d)
                if err:
                    errors.append(f"decode {k} rep{rep}: {err}")
            print(f"[{os.path.basename(model)}] rep {rep + 1}/{args.reps} done",
                  flush=True)
        if errors:
            entry["run_errors"] = errors
        for phase in ("prefill", "decode"):
            kstats = {k: stats(values[phase][k]) for k in kernels}
            pairs = {}
            for k in kernels:
                if k != default_k:
                    pairs[k] = paired(values[phase][k],
                                      values[phase][default_k])
            winner, detail = decide(kstats, pairs, default_k, args.reps)
            entry["phases"][phase] = {
                "default": default_k,
                "kernels": kstats,
                "pairs_vs_default": pairs,
                "decision": detail,
            }
        report["models"][model] = entry
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    text = summarize(report)
    print(text)
    if args.summary:
        with open(args.summary, "w") as f:
            f.write(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
