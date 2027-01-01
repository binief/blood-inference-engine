"""Server smoke test: non-streaming regression + SSE streaming +
error handling, against a tiny GGUF. Run by `make test`.

Usage: python3 tools/test_server.py MODEL.gguf [BOOD_BINARY]
"""
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-q4_0.gguf"
BOOD = sys.argv[2] if len(sys.argv) > 2 else "./bood"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main():
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [BOOD, "serve", "-m", MODEL, "--host", "127.0.0.1", "--port", str(port), "-t", "2"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        # wait for /health
        deadline = time.time() + 15
        while True:
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    assert r.status == 200
                    assert json.loads(r.read())["status"] == "ok"
                break
            except Exception:
                if time.time() > deadline or srv.poll() is not None:
                    raise AssertionError("server did not come up")
                time.sleep(0.2)

        def post(path, payload):
            req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.headers.get_content_type(), r.read().decode()

        def post_stream(path, payload):
            req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            chunks, done = [], False
            with urllib.request.urlopen(req, timeout=60) as r:
                assert r.headers.get_content_type() == "text/event-stream"
                for raw in r:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    chunks.append(json.loads(data))
            return chunks, done

        chat = {"messages": [{"role": "user", "content": "Hello there"}],
                "temperature": 0, "max_tokens": 16}
        ct, body = post("/v1/chat/completions", chat)
        assert ct == "application/json", ct
        ref = json.loads(body)["choices"][0]["message"]["content"]

        chunks, done = post_stream("/v1/chat/completions", {**chat, "stream": True})
        assert done, "missing [DONE]"
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant", "first chunk must carry role"
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert text == ref, f"stream reassembly mismatch:\nstream={text!r}\nnonstream={ref!r}"
        assert any(c["choices"][0].get("finish_reason") for c in chunks), "no finish_reason chunk"

        chunks, done = post_stream("/v1/completions",
                                   {"prompt": "The cat sat", "temperature": 0,
                                    "max_tokens": 16, "stream": True})
        assert done
        assert "".join(c["choices"][0].get("text", "") for c in chunks), "empty completion stream"

        # stream:false stays plain JSON; empty messages -> 400
        ct, _ = post("/v1/chat/completions", {**chat, "stream": False})
        assert ct == "application/json", ct
        try:
            post("/v1/chat/completions", {"messages": [], "max_tokens": 4})
            raise AssertionError("empty messages unexpectedly succeeded")
        except urllib.error.HTTPError as e:
            assert e.code == 400, e.code
        print("server smoke: PASS")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
