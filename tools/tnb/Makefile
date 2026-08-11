CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -Werror

RKNN_DIR := ../../ggml/src/ggml-rknpu2/libs

all: matmul chain reset

matmul: matmul.c
	$(CC) $(CFLAGS) -I$(RKNN_DIR)/include $< -L$(RKNN_DIR) \
		-Wl,-rpath,$(abspath $(RKNN_DIR)) -lrknnrt -o $@

chain: chain.c ../../build-llmtz/bin/libggml-rknpu2.so
	$(CC) $(CFLAGS) -I../../ggml/src/ggml-rknpu2/llm-tz \
		$< -L../../build-llmtz/bin \
		-Wl,-rpath,$(abspath ../../build-llmtz/bin) \
		-lggml-rknpu2 -lm -o $@

reset: reset.c
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f matmul chain reset

.PHONY: all clean
