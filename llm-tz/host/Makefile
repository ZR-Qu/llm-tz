CC ?= $(CROSS_COMPILE)gcc

TEEC_INCLUDE_DIR ?=
TEEC_LIB_DIR ?=
TEEC_LIB ?= -lteec

ifneq ($(TEEC_EXPORT),)
TEEC_INCLUDE_DIR := $(if $(TEEC_INCLUDE_DIR),$(TEEC_INCLUDE_DIR),$(TEEC_EXPORT)/include)
TEEC_LIB_DIR := $(if $(TEEC_LIB_DIR),$(TEEC_LIB_DIR),$(TEEC_EXPORT)/lib)
endif

CFLAGS += -Wall -Wextra -std=c11
CFLAGS += -I../ta/include
CFLAGS += -I../common
CFLAGS += -I../../examples/gguf-hash/deps
CFLAGS += -I../../examples/gguf-hash/deps/sha256
ifneq ($(TEEC_INCLUDE_DIR),)
CFLAGS += -I$(TEEC_INCLUDE_DIR)
endif

ifeq ($(CFG_LLM_TZ_SECURE_RAM_TEST),y)
CFLAGS += -DLLM_TZ_SECURE_RAM_TEST=1
endif

LDLIBS += $(TEEC_LIB)
ifneq ($(TEEC_LIB_DIR),)
LDFLAGS += -L$(TEEC_LIB_DIR)
endif

BINARY = llm_tz_host

.PHONY: all clean

all: $(BINARY)

$(BINARY): main.o hmac_sha256.o sha256.o
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

main.o: main.c ../common/teec_dma_buf.h ../common/tnb_trace.h \
	../ta/include/layer_common.h \
	../ta/include/ta_uuid.h ../tnb/include/tnb_ta.h
	$(CC) $(CFLAGS) -c $< -o $@

hmac_sha256.o: ../common/hmac_sha256.c ../common/hmac_sha256.h
	$(CC) $(CFLAGS) -c $< -o $@

sha256.o: ../../examples/gguf-hash/deps/sha256/sha256.c ../../examples/gguf-hash/deps/sha256/sha256.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f main.o hmac_sha256.o sha256.o $(BINARY)
