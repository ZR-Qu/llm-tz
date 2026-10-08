CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -Werror

RKNN_DIR := ../../ggml/src/ggml-rknpu2/libs

all: matmul reset

matmul: matmul.c
	$(CC) $(CFLAGS) -I$(RKNN_DIR)/include $< -L$(RKNN_DIR) \
		-Wl,-rpath,$(abspath $(RKNN_DIR)) -lrknnrt -o $@

reset: reset.c
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f matmul reset

.PHONY: all clean
