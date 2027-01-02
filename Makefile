# Bood build — CPU engine. For GPU backends see gpu/README.md.
CC      ?= cc
PYTHON  ?= python3
CFLAGS  ?= -O3 -march=native -fno-math-errno -Wall -Wextra -Wno-unused-parameter
CFLAGS  += -std=c11 -D_POSIX_C_SOURCE=200809L -fopenmp
LDLIBS  := -lm -lpthread

SRCS := src/gguf.c src/quant.c src/tokenizer.c src/engine.c src/server.c src/main.c
HDRS := src/bood.h

all: bood libbood.so

bood: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDLIBS)

# Shared library with the C ABI in src/bood.h — this is what the Blood
# FFI wrapper (blood/) links against.
libbood.so: src/gguf.c src/quant.c src/tokenizer.c src/engine.c src/blood_api.c
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $^ $(LDLIBS)

# Portable build (no -march=native): works on any x86-64 / arm64.
# NOTE: deliberately writes bood-portable, never clobbers ./bood.
portable: bood-portable

bood-portable: $(SRCS) $(HDRS)
	$(CC) -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -fopenmp -o $@ $(SRCS) $(LDLIBS)

# Correctness: tiny synthetic GGUFs vs the independent NumPy reference
# (tools/reference.py), plus a batched-prefill generation smoke run.
# Requires: $(PYTHON) with numpy installed (pip install numpy). The
# pre-tokenizer oracle additionally uses the 'regex' module if present
# (pip install regex); it is skipped when the module is absent.
test: bood
	@set -e; \
	tmp=$$(mktemp -d); \
	trap 'rm -rf $$tmp' EXIT; \
	T16=$$(seq -s, 10 10 160); \
	T40=$$(seq -s, 10 7 283); \
	for q in f32 f16 q8_0 q4_0 q4_1 q5_0 q5_1; do \
		$(PYTHON) tools/make_tiny_gguf.py --quant $$q --out $$tmp/tiny-$$q.gguf; \
	done; \
	$(PYTHON) tools/make_tiny_gguf.py --quant f32 --arch llama --out $$tmp/tiny-llama-f32.gguf; \
	$(PYTHON) tools/make_tiny_gguf.py --quant f32 --arch qwen3 --qk-norm --out $$tmp/tiny-qwen3-f32.gguf; \
	$(PYTHON) tools/make_tiny_gguf.py --quant f32 --arch qwen3 --qk-norm --d 256 --nh 6 --hd 64 --out $$tmp/tiny-qwen3dec-f32.gguf; \
	for q in q2_k q3_k q4_k q5_k q6_k; do \
		$(PYTHON) tools/make_tiny_gguf.py --quant $$q --d 256 --ff 512 --out $$tmp/tiny-$$q.gguf; \
	done; \
	$(PYTHON) tools/reference.py $$tmp/tiny-f32.gguf --bood ./bood; \
	$(PYTHON) tools/reference.py $$tmp/tiny-f16.gguf --bood ./bood --tol 0.01; \
	$(PYTHON) tools/reference.py $$tmp/tiny-llama-f32.gguf --bood ./bood --rope auto; \
	$(PYTHON) tools/reference.py $$tmp/tiny-qwen3-f32.gguf --bood ./bood --rope auto; \
	$(PYTHON) tools/reference.py $$tmp/tiny-qwen3dec-f32.gguf --bood ./bood --rope auto; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q8_0.gguf --bood ./bood --tol 0.05; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q4_0.gguf --bood ./bood --tol 0.05; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q4_1.gguf --bood ./bood --tol 0.05; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q5_0.gguf --bood ./bood --tol 0.05; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q5_1.gguf --bood ./bood --tol 0.05; \
	for q in q2_k q3_k q4_k q5_k q6_k; do \
		$(PYTHON) tools/reference.py $$tmp/tiny-$$q.gguf --bood ./bood --tol 0.08; \
	done; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q2_k.gguf --bood ./bood --tol 0.08 --tokens $$T40; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q3_k.gguf --bood ./bood --tol 0.08 --tokens $$T40; \
	$(PYTHON) tools/reference.py $$tmp/tiny-f32.gguf --bood ./bood --tokens $$T40; \
	$(PYTHON) tools/reference.py $$tmp/tiny-qwen3dec-f32.gguf --bood ./bood --rope auto --tokens $$T40; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q8_0.gguf --bood ./bood --tol 0.05 --tokens $$T16; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q8_0.gguf --bood ./bood --tol 0.05 --tokens $$T40; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q4_0.gguf --bood ./bood --tol 0.05 --tokens $$T16; \
	$(PYTHON) tools/reference.py $$tmp/tiny-q4_0.gguf --bood ./bood --tol 0.05 --tokens $$T40; \
	BOOD_KV_Q8=1 $(PYTHON) tools/reference.py $$tmp/tiny-q4_0.gguf --bood ./bood --tol 0.08 --tokens $$T40; \
	BOOD_KV_Q4=1 $(PYTHON) tools/reference.py $$tmp/tiny-q4_0.gguf --bood ./bood --tol 0.5 --min-cos 0.975 --tokens $$T40; \
	./bood run -m $$tmp/tiny-q4_0.gguf --prompt-tokens 10,20,30,40,50 \
		-n 8 --greedy --no-chat -t 2 >/dev/null; \
	$(PYTHON) tools/test_server.py $$tmp/tiny-q4_0.gguf ./bood; \
	$(PYTHON) tools/test_server_concurrent.py $$tmp/tiny-q4_0.gguf ./bood; \
	$(PYTHON) tools/test_pretok.py $$tmp/tiny-f32.gguf ./bood; \
	$(CC) $(CFLAGS) -I. -o $$tmp/isa_test tools/isa_test.c \
		src/gguf.c src/tokenizer.c -lm; \
	$$tmp/isa_test || exit 1; \
	$(CC) $(CFLAGS) -I. -o $$tmp/isa_detect_test tools/isa_detect_test.c \
		src/gguf.c src/tokenizer.c -lm; \
	$$tmp/isa_detect_test || exit 1; \
	$(CC) $(CFLAGS) -I. -o $$tmp/kernel_select_test tools/kernel_select_test.c \
		src/gguf.c src/tokenizer.c -lm; \
	$$tmp/kernel_select_test || exit 1; \
	$(CC) $(CFLAGS) -I. -o $$tmp/overflow_test tools/overflow_test.c \
		src/gguf.c src/tokenizer.c -lm; \
	for isa in avx2 avx512 vnni; do \
		BOOD_ISA=$$isa $$tmp/overflow_test || exit 1; \
	done; \
	$(PYTHON) tools/kernel_logit_test.py --bood ./bood \
		$$tmp/tiny-q2_k.gguf $$tmp/tiny-q3_k.gguf || exit 1; \
	$(PYTHON) tools/gate_check.py --llama-dir "$${LLAMA_DIR:-}" || exit 1; \
	echo "make test: all passed"

clean:
	rm -f bood bood-portable libbood.so

.PHONY: all clean portable test
