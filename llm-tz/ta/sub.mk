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
srcs-y += secure_tensor.c



# RK3588 disables SCTLR alignment checks. These kernels access Normal memory;
# allow native SIMD loads instead of scalar assembly of each vector.
cflags-remove-ffn_store.c-y += -Os -mstrict-align
cflags-ffn_store.c-y += -O3

srcs-y += tnb_ffn.c
cflags-remove-tnb_ffn.c-y += -Os -mstrict-align
cflags-tnb_ffn.c-y += -O3
