#!/usr/bin/env python3
"""Cross-kernel logit agreement test for Q2_K/Q3_K selection.

Runs the engine on tiny synthetic fixtures with each kernel forced
for both phases (BOOD_PREFILL_KERNEL=BOOD_DECODE_KERNEL=<k>),
dumps the full post-prompt logit vector (BOOD_DUMP_LOGITS), and
checks the maximum absolute logit difference against the avx2
baseline. Also checks that -t 1 vs -t 2 is bitwise identical
within one kernel (logits and generated token ids).

Tolerance baseline, measured 2027-01-02 on the sandbox Xeon
(2 vCPU) with the fixtures/prompt below (d=256, ff=512, NL=4,
vocab 320; prompt ids (10+7i)%300, 16 tokens):
    Q2_K: bw vs avx2 max|d| = 1e-6,  vnni vs avx2 = 0.0
    Q3_K: bw vs avx2 max|d| = 0.0241, vnni vs avx2 = 0.0
The Q3_K bw figure is float accumulation-order noise in the
zmm kernel (mean|d| = 0.006 over logits of range +-2.3; the
independent NumPy reference check passes at tol 0.08 with
cosine 0.99994 for the same kernel). TOL = 0.06 gives ~2.5x
headroom over the worst measured value while staying below
the reference-test tolerance. Argmax equality is NOT asserted:
near-tied top logits legitimately flip under ~0.02 noise.

Note first-token logits exercise the prefill kernel end-to-end
plus the output-projection matvec; decode-kernel math per se is
covered against the NumPy reference in `make test` proper.

Real-model mode (Step C): when BOOD_REAL_Q2K and/or
BOOD_REAL_Q3K point at real GGUFs, the same cross-kernel
max|dlogit| check runs on them (no -t1/-t2 bitwise). Real
logits span a much wider range, so accumulation-order noise
scales up: the PR #13 real-model gate measured top-5
cross-checks of Q2_K <= 0.062 and Q3_K <= 0.099 against a
0.25 tolerance, hence REAL_TOL = 0.25 (override --real-tol).
When neither env var is set the real check is skipped with a
message and the script still exits 0 on the tiny fixtures:
it never fails a build just because no real model is around.
"""
import argparse
import array
import os
import re
import subprocess
import sys
import tempfile

TOL = 0.06
REAL_TOL = 0.25
KERNELS = ("avx2", "bw", "vnni")
PROMPT = ",".join(str((10 + 7 * i) % 300) for i in range(16))


def run_once(bood, model, kern, threads, dump):
    env = dict(os.environ)
    env.update(BOOD_PREFILL_KERNEL=kern, BOOD_DECODE_KERNEL=kern,
               BOOD_NO_CALIB="1", BOOD_DUMP_LOGITS=dump)
    r = subprocess.run(
        [bood, "run", "-m", model, "--prompt-tokens", PROMPT, "-n", "4",
         "--temp", "0", "--no-chat", "--print-ids", "-t", str(threads)],
        capture_output=True, text=True, errors="replace", timeout=300,
        env=env)
    text = r.stderr + r.stdout
    if not os.path.exists(dump):
        raise RuntimeError(f"no logit dump for {kern}:\n{text[-1500:]}")
    a = array.array("f")
    a.frombytes(open(dump, "rb").read())
    toks = [int(x) for x in re.findall(r"\[bood\] tok (\d+) at pos", text)]
    m = re.search(r"kernels: (.+)", text)
    return a, toks, (m.group(1) if m else "?")


def check_model(bood, model, td, tol, bitwise):
    """Cross-kernel max|dlogit| vs the avx2 baseline; returns fails."""
    fails = 0
    name = os.path.basename(model)
    results = {}
    for kern in KERNELS:
        dump = os.path.join(td, f"{name}.{kern}.bin")
        results[kern] = run_once(bood, model, kern, 2, dump)
    base = results["avx2"][0]
    print(f"kernel_logit_test {name} (avx2 kernels: "
          f"{results['avx2'][2]})")
    for kern in ("bw", "vnni"):
        arr = results[kern][0]
        if len(arr) != len(base):
            print(f"  {kern}: FAIL (logit count {len(arr)} "
                  f"!= {len(base)})")
            fails += 1
            continue
        md = max(abs(x - y) for x, y in zip(base, arr))
        ok = md <= tol
        print(f"  {kern} vs avx2: max|dlogit|={md:.6f} "
              f"(tol {tol}) {'PASS' if ok else 'FAIL'} "
              f"[kernels: {results[kern][2]}]")
        if not ok:
            fails += 1
    if bitwise:
        # bitwise -t 1 vs -t 2 within one kernel (avx2)
        dump1 = os.path.join(td, f"{name}.t1.bin")
        a1, t1, _ = run_once(bood, model, "avx2", 1, dump1)
        a2, t2, _ = results["avx2"]
        same = (a1.tobytes() == a2.tobytes() and t1 == t2)
        print(f"  avx2 -t1 vs -t2 bitwise: "
              f"{'PASS' if same else 'FAIL'}")
        if not same:
            fails += 1
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bood", default="./bood")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--real-tol", type=float, default=REAL_TOL)
    ap.add_argument("models", nargs="*", help="Q2_K/Q3_K tiny fixtures")
    args = ap.parse_args()
    fails = 0
    real_models = [os.environ[v] for v in ("BOOD_REAL_Q2K", "BOOD_REAL_Q3K")
                   if os.environ.get(v)]
    with tempfile.TemporaryDirectory() as td:
        for model in args.models:
            fails += check_model(args.bood, model, td, args.tol,
                                 bitwise=True)
        if not real_models:
            print("kernel_logit_test: real-model check SKIP "
                  "(BOOD_REAL_Q2K/BOOD_REAL_Q3K unset)")
        for model in real_models:
            if not os.path.exists(model):
                print(f"kernel_logit_test: FAIL real model not found: "
                      f"{model}")
                fails += 1
                continue
            fails += check_model(args.bood, model, td, args.real_tol,
                                 bitwise=False)
    print("kernel_logit_test: " + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
