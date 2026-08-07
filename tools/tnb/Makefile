CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -Werror

RKNN_DIR := ../../ggml/src/ggml-rknpu2/libs
OPTEE_DIR ?= ../../../tnb-platform/optee_os
TEEC_EXPORT ?= ../../../darknetz-work/sdk_bundle/teec_export_usr

all: matmul probe chain reset

matmul: matmul.c
	$(CC) $(CFLAGS) -I$(RKNN_DIR)/include $< -L$(RKNN_DIR) \
		-Wl,-rpath,$(abspath $(RKNN_DIR)) -lrknnrt -o $@

probe: probe.c
	$(CC) $(CFLAGS) -I$(TEEC_EXPORT)/include \
		-I$(OPTEE_DIR)/lib/libutee/include \
		$< -L$(TEEC_EXPORT)/lib \
		-Wl,-rpath,$(abspath $(TEEC_EXPORT)/lib) -lteec -o $@

chain: chain.c ../../build-llmtz/bin/libggml-rknpu2.so
	$(CC) $(CFLAGS) -I../../ggml/src/ggml-rknpu2/llm-tz \
		$< -L../../build-llmtz/bin \
		-Wl,-rpath,$(abspath ../../build-llmtz/bin) \
		-lggml-rknpu2 -lm -o $@

reset: reset.c
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f matmul probe chain reset

.PHONY: all clean
