#include <string.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include "include/layer_ta.h"

TEE_Result TA_CreateEntryPoint(void)
{
    return TEE_SUCCESS;
}

void TA_DestroyEntryPoint(void)
{
}

TEE_Result TA_OpenSessionEntryPoint(uint32_t param_types,
                                    TEE_Param params[4],
                                    void **sess_ctx)
{
    (void)param_types;
    (void)params;
    *sess_ctx = NULL;
    return TEE_SUCCESS;
}

void TA_CloseSessionEntryPoint(void *sess_ctx)
{
    (void)sess_ctx;
}

static TEE_Result cmd_provision_begin(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_layer_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_store_begin((const struct llm_tz_layer_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_provision_write(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_store_write(params[0].value.a,
                              params[1].memref.buffer,
                              params[1].memref.size);
}

static TEE_Result cmd_get_info(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size < sizeof(struct llm_tz_layer_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    params[0].memref.size = sizeof(struct llm_tz_layer_meta);
    return llm_tz_store_read_meta((struct llm_tz_layer_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_matmul(uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_layer_meta meta;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }

    res = llm_tz_store_read_meta(&meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    return llm_tz_q8_0_matmul(&meta,
                              (const float *)params[0].memref.buffer,
                              params[0].memref.size,
                              (float *)params[1].memref.buffer,
                              params[1].memref.size,
                              params[2].value.a);
}

TEE_Result TA_InvokeCommandEntryPoint(void *sess_ctx,
                                      uint32_t cmd_id,
                                      uint32_t param_types,
                                      TEE_Param params[4])
{
    (void)sess_ctx;

    switch (cmd_id) {
    case LLM_TZ_CMD_PROVISION_BEGIN:
        return cmd_provision_begin(param_types, params);
    case LLM_TZ_CMD_PROVISION_WRITE:
        return cmd_provision_write(param_types, params);
    case LLM_TZ_CMD_PROVISION_COMMIT:
        return llm_tz_store_commit();
    case LLM_TZ_CMD_GET_INFO:
        return cmd_get_info(param_types, params);
    case LLM_TZ_CMD_MATMUL:
        return cmd_matmul(param_types, params);
    default:
        return TEE_ERROR_NOT_SUPPORTED;
    }
}
