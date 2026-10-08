#ifndef LLM_TZ_SECURE_TENSOR_H
#define LLM_TZ_SECURE_TENSOR_H

#include <tee_internal_api.h>

#include "include/layer_common.h"

#define LLM_TZ_SECURE_TENSOR_SLOTS 8
#define LLM_TZ_SECURE_TENSOR_POOL_BYTES (1024u * 1024u)

#define LLM_TZ_TENSOR_USE_NONE 0
#define LLM_TZ_TENSOR_USE_GEMM_A 1
#define LLM_TZ_TENSOR_USE_GEMM_C 2

struct llm_tz_secure_tensor {
    struct llm_tz_tensor_desc desc;
    void *data;
    llm_tz_tensor_handle handle;
    uint32_t generation;
    uint32_t use;
    float scale;
    float row_scales[LLM_TZ_TNB_MAX_BATCH_ROWS];
    uint32_t row_scale_count;
};

struct llm_tz_secure_tensor_pool {
    struct llm_tz_secure_tensor slots[LLM_TZ_SECURE_TENSOR_SLOTS];
    size_t bytes_used;
};

void llm_tz_secure_tensor_reset(struct llm_tz_secure_tensor_pool *pool);
TEE_Result llm_tz_secure_tensor_create(struct llm_tz_secure_tensor_pool *pool,
                                       uint32_t param_types,
                                       TEE_Param params[4]);
TEE_Result llm_tz_secure_tensor_import(struct llm_tz_secure_tensor_pool *pool,
                                       uint32_t param_types,
                                       TEE_Param params[4]);
TEE_Result llm_tz_secure_tensor_export(struct llm_tz_secure_tensor_pool *pool,
                                       uint32_t param_types,
                                       TEE_Param params[4]);
TEE_Result llm_tz_secure_tensor_destroy(struct llm_tz_secure_tensor_pool *pool,
                                        uint32_t param_types,
                                        TEE_Param params[4]);
TEE_Result llm_tz_secure_tensor_get_info(struct llm_tz_secure_tensor_pool *pool,
                                         uint32_t param_types,
                                         TEE_Param params[4]);
TEE_Result llm_tz_secure_tensor_create_internal(
    struct llm_tz_secure_tensor_pool *pool,
    const struct llm_tz_tensor_desc *desc,
    struct llm_tz_secure_tensor **out);
void llm_tz_secure_tensor_destroy_internal(
    struct llm_tz_secure_tensor_pool *pool,
    struct llm_tz_secure_tensor *tensor);
TEE_Result llm_tz_secure_tensor_lookup(
    struct llm_tz_secure_tensor_pool *pool,
    llm_tz_tensor_handle handle, uint32_t generation,
    uint32_t required_flags, struct llm_tz_secure_tensor **out);

#endif
