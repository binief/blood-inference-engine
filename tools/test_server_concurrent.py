"""Concurrency test for the continuous-batching server: two
overlapping SSE streams must interleave (B's first token arrives
before A finishes), and a non-streaming request must complete in
parallel. Uses a long generation so the overlap window is wide.

Usage: python3 tools/test_server_concurrent.py MODEL.gguf [BOOD_BINARY]
"""
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-q4_0.gguf"
BOOD = sys.argv[2] if len(sys.argv) > 2 else "./bood"
MAX_TOKENS = 1200


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def post_stream(base, prompt, tag, log):
    body = json.dumps({"prompt": prompt, "max_tokens": MAX_TOKENS,
                       "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(base + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 200
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0]["text"]
            if delta and not any(t == tag for t, _, _ in log):
                log.append((tag, "first", time.time()))
            text += delta
    log.append((tag, "done", time.time()))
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

        log = []
        results = {}

        def worker(tag):
            try:
                results[tag] = post_stream(base, "The capital of France is", tag, log)
            except Exception as e:  # noqa: BLE001
                results[tag] = f"ERROR {e!r}"

        ta = threading.Thread(target=worker, args=("A",))
        tb = threading.Thread(target=worker, args=("B",))
        ta.start()
        # Start B as soon as A's first token streams. (A fixed sleep
        # raced A's whole ~70ms generation on fast machines, making
        # the interleave assertion a coin flip; starting on A's first
        # token leaves B a wide margin to land mid-generation.)
        deadline = time.time() + 10
        while not any(t == "A" for t, _, _ in log):
            if time.time() > deadline:
                raise RuntimeError("request A produced no first token")
            time.sleep(0.002)
        tb.start()

        with urllib.request.urlopen(base + "/health", timeout=10) as r:
            assert r.status == 200  # still responsive while generating

        body = json.dumps({"messages": [{"role": "user", "content": "Say hi"}],
                           "max_tokens": 24, "temperature": 0}).encode()
        req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            chat = json.loads(r.read())
        ta.join(); tb.join()

        order = [(t, e) for t, e, _ in sorted(log, key=lambda x: x[2])]
        pos = {f"{t}:{e}": i for i, (t, e) in enumerate(order)}
        assert results["A"] and "ERROR" not in results["A"], results["A"]
        assert results["B"] and "ERROR" not in results["B"], results["B"]
        assert chat["choices"][0]["message"]["content"], "empty chat completion"
        assert pos["B:first"] < pos["A:done"], f"no interleaving: {order}"
        print("server concurrent smoke: PASS")
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
