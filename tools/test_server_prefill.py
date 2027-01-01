"""Chunked-prefill test: while client B's long prompt is prefilled,
client A's stream must keep advancing (prefill runs in
BOOD_PREFILL_CHUNK slices interleaved with decode steps, instead of
blocking the scheduler loop for the whole prompt).

Needs a model slow enough that a ~200-token prompt takes >1 s to
prefill (e.g. a 4B-shape synthetic or a real model); on fast models
the test reports SKIP. Not wired into `make test` (which uses tiny
models) — run manually:

    python3 tools/test_server_prefill.py MODEL.gguf [BOOD_BINARY]
"""
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qwen3-4bshape-q4_0.gguf"
BOOD = sys.argv[2] if len(sys.argv) > 2 else "./bood"
A_TOKENS = 160
B_PROMPT_CHARS = 192


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def post_stream(base, prompt, max_tokens, events):
    """Append (timestamp) per non-empty text delta to events; return text."""
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=180) as r:
        assert r.status == 200
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0]["text"]
            if delta:
                events.append(time.time())
                text += delta
    return text


def main():
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [BOOD, "serve", "-m", MODEL, "--host", "127.0.0.1", "--port", str(port), "-t", "2"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 30
        while True:
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    assert r.status == 200
                break
            except Exception:
                if time.time() > deadline:
                    raise RuntimeError("server did not come up")
                time.sleep(0.2)

        a_events, b_events = [], []
        result = {}

        def run_a():
            try:
                result["A"] = post_stream(base, "hello", A_TOKENS, a_events)
            except Exception as e:  # noqa: BLE001
                result["A"] = f"ERROR {e!r}"

        ta = threading.Thread(target=run_a)
        ta.start()
        # Wait until A is streaming, then send B with a long prompt.
        deadline = time.time() + 60
        while len(a_events) < 3:
            assert time.time() < deadline, "A never started streaming"
            time.sleep(0.02)

        b_sent = time.time()

        def run_b():
            try:
                result["B"] = post_stream(base, "a" * B_PROMPT_CHARS, 8, b_events)
            except Exception as e:  # noqa: BLE001
                result["B"] = f"ERROR {e!r}"

        tb = threading.Thread(target=run_b)
        tb.start()
        tb.join(180)
        ta.join(180)
        assert not tb.is_alive() and not ta.is_alive(), "streams did not finish"
        assert result["A"] and "ERROR" not in result["A"], result["A"]
        assert result["B"] and "ERROR" not in result["B"], result["B"]
        assert b_events, "B produced no tokens"

        b_first = b_events[0]
        window = b_first - b_sent
        during = sum(1 for ts in a_events if b_sent < ts < b_first)
        print(f"B prefill window: {window:.2f}s, A tokens during it: {during}, "
              f"A total events: {len(a_events)}")
        if window < 1.0:
            print("server chunked-prefill test: SKIP (model too fast to observe blocking)")
            return
        assert during >= 3, \
            f"A stalled during B's prefill ({during} tokens in {window:.2f}s window)"
        print("server chunked-prefill test: PASS")
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
