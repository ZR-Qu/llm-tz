global-incdirs-y += include
global-incdirs-y += ../tnb/include

srcs-y += layer_ta.c
srcs-y += matmul.c
srcs-y += weight_loader.c
srcs-y += ffn_store.c
srcs-y += act_perm_store.c
srcs-y += act_group_perm_store.c
srcs-y += act_orthmix_store.c
srcs-y += policy_store.c
srcs-y += tnb_client.c
srcs-y += tnb_core_client.c
srcs-y += secure_tensor.c

ifeq ($(CFG_LLM_TZ_RESIDENCY_TEST),y)
cflags-layer_ta.c-y += -DLLM_TZ_RESIDENCY_TEST=1
endif

ifeq ($(CFG_LLM_TZ_SECURE_RAM_TEST),y)
cflags-layer_ta.c-y += -DLLM_TZ_SECURE_RAM_TEST=1
cflags-tnb_core_client.c-y += -DLLM_TZ_SECURE_RAM_TEST=1
endif

cflags-remove-ffn_store.c-y += -Os
cflags-ffn_store.c-y += -O3
