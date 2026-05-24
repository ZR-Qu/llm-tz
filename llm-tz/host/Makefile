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
ifneq ($(TEEC_INCLUDE_DIR),)
CFLAGS += -I$(TEEC_INCLUDE_DIR)
endif

LDLIBS += $(TEEC_LIB)
ifneq ($(TEEC_LIB_DIR),)
LDFLAGS += -L$(TEEC_LIB_DIR)
endif

BINARY = llm_tz_host

.PHONY: all clean

all: $(BINARY)

$(BINARY): main.o
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

main.o: main.c ../ta/include/layer_common.h ../ta/include/ta_uuid.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f main.o $(BINARY)
