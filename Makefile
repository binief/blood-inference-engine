# Bood build — CPU engine. For GPU backends see gpu/README.md.
CC      ?= cc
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

clean:
	rm -f bood bood-portable libbood.so

.PHONY: all clean portable
