#!/usr/bin/env python3
"""Pre-tokenizer oracle: Bood's chunk splits vs the canonical regex.

The reference pattern is the Qwen2/GPT-4-style split regex

    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|
    ?[^\\r\\n\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+

evaluated with the third-party `regex` module (which supports
\\p{L}/\\p{N}). Bood's splits are read back via BOOD_DEBUG_PRETOK=1
(`PRETOK <offset> <len>` lines on stderr from `bood tokens`).

Usage: test_pretok.py <model.gguf> [bood-binary]
Skipped (exit 0) when the `regex` module is not installed.
"""
import os
import subprocess
import sys

try:
    import regex
except ImportError:
    print("pretok oracle: SKIP (python 'regex' module not installed)")
    sys.exit(0)

PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\r\n\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
RX = regex.compile(PAT)

CORPUS = [
    "Hello world, this is a test.",
    "don't we're they've I'll",
    "The price is 1,000,000 dollars and 42 cents.",
    "abc123def456",
    "١٢٣٤٥ Arabic-Indic digits ٦٧٨",
    "१२३४५ Devanagari digits ६७८९",
    "൧൨൩൪ Malayalam digits",
    "１２３４５ fullwidth digits ６７８",
    "๑๒๓ Thai digits",
    "你好，世界。这是一个测试！你好吗？",
    "こんにちは。世界です、はい！",
    "안녕하세요 세계",
    "Γειά σου κόσμε 123",
    "Привет мир 456",
    "שלום עולם",
    "السلام عليكم ورحمة الله",
    "café résumé naïve",
    "e\u0301 combining acute marks a\u0300",
    "hello 👋 world 🌍!",
    "x² + y² = ½ + ¼",
    "Ⅻ Roman numerals Ⅳ",
    "①②③ enclosed numbers",
    "नमस्ते दुनिया १२३",
    "∑∫π ≈ √∞ math symbols",
    "Hello   \n\n  world  \n",
    "...!? punct runs ---",
    "₹1,000 ₹500 prices",
    "email@test.com and https://x.y/z?q=1&r=2",
    "COVID-19 in 2024, file_name-v2.0.tar.gz",
    "  leading spaces and trailing  ",
    "\t tabs\tand\nnewlines\n\n",
    "MiXeD123CaSe456",
    "Ω≈ç√∫˜µ≤≥÷",
    "©®™ symbols and © 2024",
    "«bonjour» „Hallo“",
    "a\u0301b\u0301c e\u0301e\u0301",
    "१२३abc४५६def",
    "test١٢٣test",
    "１２３abc４５６",
    # CRLF / alt4-alt5 seam cases
    " \n x",
    "\r\n x",
    "a \n\nb",
    "x\r\ny",
    "   ",
    "\n\n\n",
    "word\r\n\r\nword2",
    "a  \n  b",
]


def bood_chunks(bood, model, text):
    env = dict(os.environ, BOOD_DEBUG_PRETOK="1")
    p = subprocess.run([bood, "tokens", "-m", model, "-p", text],
                       capture_output=True, env=env, timeout=30)
    raw = text.encode("utf-8")
    chunks = []
    for line in p.stderr.decode("utf-8", "replace").splitlines():
        if line.startswith("PRETOK"):
            _, off, ln = line.split()
            chunks.append(raw[int(off):int(off) + int(ln)].decode("utf-8", "replace"))
    return chunks


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tt/tiny-f32.gguf"
    bood = sys.argv[2] if len(sys.argv) > 2 else "./bood"
    fails = 0
    for t in CORPUS:
        want = RX.findall(t)
        got = bood_chunks(bood, model, t)
        if want != got:
            fails += 1
            print("MISMATCH:", repr(t))
            print("  want:", want)
            print("  got :", got)
    print(f"pretok oracle: {len(CORPUS) - fails}/{len(CORPUS)} match")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
