#include <string.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include "act_group_perm_store.h"
#include "act_perm_store.h"
#include "ffn_store.h"
#include "include/layer_ta.h"
#include "policy_store.h"

struct llm_tz_ta_session_ctx {
    uint32_t policy_active;
    struct llm_tz_policy_binding policy;
    uint8_t nonce[LLM_TZ_POLICY_SESSION_NONCE_SIZE];
};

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
    struct llm_tz_ta_session_ctx *ctx;

    (void)param_types;
    (void)params;
    ctx = TEE_Malloc(sizeof(*ctx), TEE_MALLOC_FILL_ZERO);
    if (!ctx) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    *sess_ctx = ctx;
    return TEE_SUCCESS;
}

void TA_CloseSessionEntryPoint(void *sess_ctx)
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;

    if (ctx) {
        TEE_MemFill(ctx, 0, sizeof(*ctx));
        TEE_Free(ctx);
    }
}

static TEE_Result require_policy_session(void *sess_ctx)
{
    const struct llm_tz_ta_session_ctx *ctx = (const struct llm_tz_ta_session_ctx *)sess_ctx;

    if (!ctx || ctx->policy_active != 1) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    return TEE_SUCCESS;
}

static int cmd_requires_policy_session(uint32_t cmd_id)
{
    switch (cmd_id) {
    case LLM_TZ_CMD_MATMUL:
    case LLM_TZ_CMD_RESTORE_SWIGLU:
    case LLM_TZ_CMD_RESTORE_DOWN:
    case LLM_TZ_CMD_ACT_INVERSE_CHANNELS:
    case LLM_TZ_CMD_ACT_FORWARD_CHANNEL_PERM:
    case LLM_TZ_CMD_ACT_FORWARD_GROUPS:
        return 1;
    default:
        return 0;
    }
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

static TEE_Result cmd_provision_ffn_begin(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_ffn_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_ffn_store_begin((const struct llm_tz_ffn_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_provision_ffn_write(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_ffn_store_write(params[0].value.a,
                                  params[1].memref.buffer,
                                  params[1].memref.size);
}

static TEE_Result cmd_provision_ffn_fm_begin(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_ffn_fm_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_ffn_fm_store_begin((const struct llm_tz_ffn_fm_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_provision_ffn_fm_write(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_ffn_fm_store_write(params[0].value.a,
                                     params[1].memref.buffer,
                                     params[1].memref.size);
}

static TEE_Result cmd_get_ffn_info(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[1].memref.size < sizeof(struct llm_tz_ffn_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    params[1].memref.size = sizeof(struct llm_tz_ffn_meta);
    return llm_tz_ffn_store_read_meta(params[0].value.a, (struct llm_tz_ffn_meta *)params[1].memref.buffer);
}

static TEE_Result cmd_restore_swiglu(uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    uint32_t half_size;
    const float *gate_public;
    const float *up_public;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if ((params[2].memref.size % (2 * sizeof(float))) != 0) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = llm_tz_ffn_store_read_meta(params[0].value.a, &meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    half_size = params[2].memref.size / 2;
    gate_public = (const float *)params[2].memref.buffer;
    up_public = gate_public + half_size / sizeof(float);
    return llm_tz_ffn_restore_swiglu(&meta,
                                     (const float *)params[1].memref.buffer,
                                     params[1].memref.size,
                                     gate_public,
                                     half_size,
                                     up_public,
                                     half_size,
                                     (float *)params[3].memref.buffer,
                                     params[3].memref.size);
}

static TEE_Result cmd_restore_down(uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = llm_tz_ffn_store_read_meta(params[0].value.a, &meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    return llm_tz_ffn_restore_down(&meta,
                                   (const float *)params[1].memref.buffer,
                                   params[1].memref.size,
                                   (const float *)params[2].memref.buffer,
                                   params[2].memref.size,
                                   (float *)params[3].memref.buffer,
                                   params[3].memref.size);
}

static TEE_Result cmd_provision_act_perm_begin(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_act_perm_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_perm_store_begin((const struct llm_tz_act_perm_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_provision_act_perm_write(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_perm_store_write(params[0].value.a,
                                       params[1].memref.buffer,
                                       params[1].memref.size);
}

static TEE_Result cmd_get_act_perm_info(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[1].memref.size < sizeof(struct llm_tz_act_perm_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    params[1].memref.size = sizeof(struct llm_tz_act_perm_meta);
    return llm_tz_act_perm_store_read_meta(params[0].value.a,
                                           params[0].value.b,
                                           (struct llm_tz_act_perm_meta *)params[1].memref.buffer);
}

static TEE_Result cmd_act_inverse_channels(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_perm_inverse_channels(params[0].value.a,
                                            params[0].value.b,
                                            params[1].value.a,
                                            params[1].value.b,
                                            (const float *)params[2].memref.buffer,
                                            params[2].memref.size,
                                            (float *)params[3].memref.buffer,
                                            params[3].memref.size);
}

static TEE_Result cmd_act_forward_channel_perm(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_perm_forward_channels(params[0].value.a,
                                            params[0].value.b,
                                            (uint32_t *)params[1].memref.buffer,
                                            params[1].memref.size);
}

static TEE_Result cmd_provision_act_group_perm_begin(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_act_group_perm_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_group_perm_store_begin((const struct llm_tz_act_group_perm_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_provision_act_group_perm_write(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_group_perm_store_write(params[0].value.a,
                                             params[1].memref.buffer,
                                             params[1].memref.size);
}

static TEE_Result cmd_get_act_group_perm_info(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[1].memref.size < sizeof(struct llm_tz_act_group_perm_meta)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    params[1].memref.size = sizeof(struct llm_tz_act_group_perm_meta);
    return llm_tz_act_group_perm_store_read_meta(params[0].value.a,
                                                 params[0].value.b,
                                                 (struct llm_tz_act_group_perm_meta *)params[1].memref.buffer);
}

static TEE_Result cmd_act_forward_groups(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_act_group_perm_forward_groups(params[0].value.a,
                                                params[0].value.b,
                                                params[1].value.a,
                                                params[1].value.b,
                                                (const float *)params[2].memref.buffer,
                                                params[2].memref.size,
                                                (float *)params[3].memref.buffer,
                                                params[3].memref.size);
}

static TEE_Result cmd_provision_policy_binding(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_policy_binding)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_policy_store_write((const struct llm_tz_policy_binding *)params[0].memref.buffer);
}

static TEE_Result cmd_verify_policy_binding(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_policy_binding)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_policy_store_verify((const struct llm_tz_policy_binding *)params[0].memref.buffer);
}

static TEE_Result cmd_open_policy_session(void *sess_ctx,
                                          uint32_t param_types,
                                          TEE_Param params[4])
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const struct llm_tz_policy_binding *binding;
    struct llm_tz_policy_session_info *info;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (!ctx || param_types != expected ||
        params[0].memref.size != sizeof(struct llm_tz_policy_binding) ||
        params[1].memref.size < sizeof(struct llm_tz_policy_session_info)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (ctx->policy_active) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    binding = (const struct llm_tz_policy_binding *)params[0].memref.buffer;
    res = llm_tz_policy_store_verify(binding);
    if (res != TEE_SUCCESS) {
        return res;
    }

    TEE_MemMove(&ctx->policy, binding, sizeof(ctx->policy));
    TEE_GenerateRandom(ctx->nonce, sizeof(ctx->nonce));
    ctx->policy_active = 1;

    info = (struct llm_tz_policy_session_info *)params[1].memref.buffer;
    TEE_MemFill(info, 0, sizeof(*info));
    info->version = 1;
    TEE_MemMove(info->nonce, ctx->nonce, sizeof(info->nonce));
    TEE_MemMove(info->policy_id, ctx->policy.policy_id, sizeof(info->policy_id));
    params[1].memref.size = sizeof(*info);
    return TEE_SUCCESS;
}

static TEE_Result cmd_close_policy_session(void *sess_ctx,
                                           uint32_t param_types,
                                           TEE_Param params[4])
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    (void)params;
    if (!ctx || param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!ctx->policy_active) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    TEE_MemFill(&ctx->policy, 0, sizeof(ctx->policy));
    TEE_MemFill(ctx->nonce, 0, sizeof(ctx->nonce));
    ctx->policy_active = 0;
    return TEE_SUCCESS;
}

TEE_Result TA_InvokeCommandEntryPoint(void *sess_ctx,
                                      uint32_t cmd_id,
                                      uint32_t param_types,
                                      TEE_Param params[4])
{
    if (cmd_requires_policy_session(cmd_id)) {
        TEE_Result res = require_policy_session(sess_ctx);
        if (res != TEE_SUCCESS) {
            return res;
        }
    }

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
    case LLM_TZ_CMD_PROVISION_FFN_BEGIN:
        return cmd_provision_ffn_begin(param_types, params);
    case LLM_TZ_CMD_PROVISION_FFN_WRITE:
        return cmd_provision_ffn_write(param_types, params);
    case LLM_TZ_CMD_PROVISION_FFN_COMMIT:
        return llm_tz_ffn_store_commit();
    case LLM_TZ_CMD_PROVISION_FFN_FM_BEGIN:
        return cmd_provision_ffn_fm_begin(param_types, params);
    case LLM_TZ_CMD_PROVISION_FFN_FM_WRITE:
        return cmd_provision_ffn_fm_write(param_types, params);
    case LLM_TZ_CMD_PROVISION_FFN_FM_COMMIT:
        return llm_tz_ffn_fm_store_commit();
    case LLM_TZ_CMD_GET_FFN_INFO:
        return cmd_get_ffn_info(param_types, params);
    case LLM_TZ_CMD_RESTORE_SWIGLU:
        return cmd_restore_swiglu(param_types, params);
    case LLM_TZ_CMD_RESTORE_DOWN:
        return cmd_restore_down(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_PERM_BEGIN:
        return cmd_provision_act_perm_begin(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_PERM_WRITE:
        return cmd_provision_act_perm_write(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_PERM_COMMIT:
        return llm_tz_act_perm_store_commit();
    case LLM_TZ_CMD_GET_ACT_PERM_INFO:
        return cmd_get_act_perm_info(param_types, params);
    case LLM_TZ_CMD_ACT_INVERSE_CHANNELS:
        return cmd_act_inverse_channels(param_types, params);
    case LLM_TZ_CMD_ACT_FORWARD_CHANNEL_PERM:
        return cmd_act_forward_channel_perm(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_BEGIN:
        return cmd_provision_act_group_perm_begin(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_WRITE:
        return cmd_provision_act_group_perm_write(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_COMMIT:
        return llm_tz_act_group_perm_store_commit();
    case LLM_TZ_CMD_GET_ACT_GROUP_PERM_INFO:
        return cmd_get_act_group_perm_info(param_types, params);
    case LLM_TZ_CMD_ACT_FORWARD_GROUPS:
        return cmd_act_forward_groups(param_types, params);
    case LLM_TZ_CMD_PROVISION_POLICY_BINDING:
        return cmd_provision_policy_binding(param_types, params);
    case LLM_TZ_CMD_VERIFY_POLICY_BINDING:
        return cmd_verify_policy_binding(param_types, params);
    case LLM_TZ_CMD_OPEN_POLICY_SESSION:
        return cmd_open_policy_session(sess_ctx, param_types, params);
    case LLM_TZ_CMD_CLOSE_POLICY_SESSION:
        return cmd_close_policy_session(sess_ctx, param_types, params);
    default:
        return TEE_ERROR_NOT_SUPPORTED;
    }
}
