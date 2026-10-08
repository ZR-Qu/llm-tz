#include <stdint.h>
#include <string.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include "act_group_perm_store.h"
#include "act_orthmix_store.h"
#include "act_perm_store.h"
#include "ffn_store.h"
#include "include/layer_ta.h"
#include "policy_store.h"
#include "secure_tensor.h"
#include "tnb_client.h"
#include "tnb_ffn.h"
#include "tnb_ta.h"

#define TNB_SAMPLE_M 4
#define TNB_SAMPLE_K 6176

struct llm_tz_ta_session_ctx {
    uint32_t policy_active;
    uint32_t challenge_pending;
    uint32_t auth_failed;
    struct llm_tz_policy_binding policy;
    struct llm_tz_secure_tensor_pool tensors;
    struct llm_tz_act_orthmix_session_state orthmix;
    uint8_t nonce[LLM_TZ_POLICY_SESSION_NONCE_SIZE];
    uint8_t session_instance_id[LLM_TZ_POLICY_SESSION_INSTANCE_SIZE];
    struct llm_tz_tnb_client tnb;
};

static uint64_t g_profile_cmd_swiglu_calls;
static uint64_t g_profile_cmd_swiglu_total_us;
static uint64_t g_profile_cmd_swiglu_read_meta_us;
static uint64_t g_profile_cmd_down_calls;
static uint64_t g_profile_cmd_down_total_us;
static uint64_t g_profile_cmd_down_read_meta_us;
static uint64_t g_profile_tnb_matmul_calls;
static uint64_t g_profile_tnb_matmul_total_us;
static uint64_t g_profile_tnb_matmul_quantize_us;
static uint64_t g_profile_tnb_matmul_child_calls;
static uint64_t g_profile_tnb_matmul_child_us;
static uint64_t g_profile_tnb_direct_ffn_calls;
static uint64_t g_profile_tnb_direct_ffn_total_us;
static uint64_t g_profile_tnb_direct_projection_calls;
static uint64_t g_profile_tnb_direct_slot_set_us;
static uint64_t g_profile_tnb_direct_gate_up_prep_us;
static uint64_t g_profile_tnb_direct_gate_up_us;
static uint64_t g_profile_tnb_direct_swiglu_us;
static uint64_t g_profile_tnb_direct_down_prep_us;
static uint64_t g_profile_tnb_direct_down_us;
static uint64_t g_profile_tnb_direct_restore_down_us;

static uint64_t ta_time_us(void)
{
    TEE_Time now;

    TEE_GetSystemTime(&now);
    return (uint64_t)now.seconds * 1000000ull + (uint64_t)now.millis * 1000ull;
}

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
        llm_tz_tnb_close(&ctx->tnb);
        llm_tz_secure_tensor_reset(&ctx->tensors);
        llm_tz_act_orthmix_session_clear(&ctx->orthmix);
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
    case LLM_TZ_CMD_PRELOAD_FFN_FM_SHAPES:
    case LLM_TZ_CMD_ACT_INVERSE_CHANNELS:
    case LLM_TZ_CMD_ACT_FORWARD_CHANNEL_PERM:
    case LLM_TZ_CMD_ACT_FORWARD_GROUPS:
    case LLM_TZ_CMD_ACT_FORWARD_ORTHMIX:
    case LLM_TZ_CMD_PREPARE_ACT_ORTHMIX_SESSION:
    case LLM_TZ_CMD_TNB_SAMPLE_A:
    case LLM_TZ_CMD_TNB_GEMM:
    case LLM_TZ_CMD_TNB_PAIR:
    case LLM_TZ_CMD_TNB_REPEAT:
    case LLM_TZ_CMD_TNB_REPEAT_RUN:
    case LLM_TZ_CMD_TNB_REPEAT_MAPPED:
    case LLM_TZ_CMD_TNB_REPEAT_PREPARE:
    case LLM_TZ_CMD_TNB_REPEAT_CHECK:
    case LLM_TZ_CMD_TNB_REPEAT_COMMAND:
    case LLM_TZ_CMD_TNB_REPEAT_HANDOFF:
    case LLM_TZ_CMD_TNB_REPEAT_IRQ:
    case LLM_TZ_CMD_TNB_REPEAT_IOMMU:
    case LLM_TZ_CMD_TNB_REPEAT_CLEAR:
    case LLM_TZ_CMD_TNB_REPEAT_PAGING:
    case LLM_TZ_CMD_TNB_REPEAT_ZAP:
    case LLM_TZ_CMD_TNB_REPEAT_ZAP_ON:
    case LLM_TZ_CMD_TNB_REPEAT_ZAP0:
    case LLM_TZ_CMD_TNB_REPEAT_ZAP1:
    case LLM_TZ_CMD_TNB_REPEAT_ZAP_CMD:
    case LLM_TZ_CMD_TNB_FFN:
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

static TEE_Result cmd_get_ffn_profile(uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_ffn_profile *profile;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size < sizeof(struct llm_tz_ffn_profile)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    profile = (struct llm_tz_ffn_profile *)params[0].memref.buffer;
    llm_tz_ffn_profile_snapshot(profile);
    profile->cmd_swiglu_calls = g_profile_cmd_swiglu_calls;
    profile->cmd_swiglu_total_us = g_profile_cmd_swiglu_total_us;
    profile->cmd_swiglu_read_meta_us = g_profile_cmd_swiglu_read_meta_us;
    profile->cmd_down_calls = g_profile_cmd_down_calls;
    profile->cmd_down_total_us = g_profile_cmd_down_total_us;
    profile->cmd_down_read_meta_us = g_profile_cmd_down_read_meta_us;
    profile->tnb_matmul_calls = g_profile_tnb_matmul_calls;
    profile->tnb_matmul_total_us = g_profile_tnb_matmul_total_us;
    profile->tnb_matmul_quantize_us = g_profile_tnb_matmul_quantize_us;
    profile->tnb_matmul_child_calls = g_profile_tnb_matmul_child_calls;
    profile->tnb_matmul_child_us = g_profile_tnb_matmul_child_us;
    profile->tnb_direct_ffn_calls = g_profile_tnb_direct_ffn_calls;
    profile->tnb_direct_ffn_total_us = g_profile_tnb_direct_ffn_total_us;
    profile->tnb_direct_projection_calls =
        g_profile_tnb_direct_projection_calls;
    profile->tnb_direct_slot_set_us = g_profile_tnb_direct_slot_set_us;
    profile->tnb_direct_gate_up_prep_us =
        g_profile_tnb_direct_gate_up_prep_us;
    profile->tnb_direct_gate_up_us = g_profile_tnb_direct_gate_up_us;
    profile->tnb_direct_swiglu_us = g_profile_tnb_direct_swiglu_us;
    profile->tnb_direct_down_prep_us = g_profile_tnb_direct_down_prep_us;
    profile->tnb_direct_down_us = g_profile_tnb_direct_down_us;
    profile->tnb_direct_restore_down_us =
        g_profile_tnb_direct_restore_down_us;
    params[0].memref.size = sizeof(struct llm_tz_ffn_profile);
    return TEE_SUCCESS;
}

static TEE_Result cmd_preload_ffn_fm_shapes(uint32_t param_types)
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_ffn_fm_preload_shapes();
}

static TEE_Result cmd_restore_swiglu(uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    uint32_t half_size;
    const float *gate_public;
    const float *up_public;
    uint32_t profile;
    uint64_t cmd_start_us = 0;
    uint64_t read_start_us = 0;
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
    profile = params[0].value.b;
    if (profile) {
        g_profile_cmd_swiglu_calls++;
        cmd_start_us = ta_time_us();
        read_start_us = cmd_start_us;
    }
    res = llm_tz_ffn_store_read_meta(params[0].value.a, &meta);
    if (profile) {
        g_profile_cmd_swiglu_read_meta_us += ta_time_us() - read_start_us;
    }
    if (res != TEE_SUCCESS) {
        if (profile) {
            g_profile_cmd_swiglu_total_us += ta_time_us() - cmd_start_us;
        }
        return res;
    }
    half_size = params[2].memref.size / 2;
    gate_public = (const float *)params[2].memref.buffer;
    up_public = gate_public + half_size / sizeof(float);
    res = llm_tz_ffn_restore_swiglu(&meta,
                                    (const float *)params[1].memref.buffer,
                                    params[1].memref.size,
                                    gate_public,
                                    half_size,
                                    up_public,
                                    half_size,
                                    (float *)params[3].memref.buffer,
                                    params[3].memref.size,
                                    profile);
    if (profile) {
        g_profile_cmd_swiglu_total_us += ta_time_us() - cmd_start_us;
    }
    return res;
}

static TEE_Result cmd_restore_down(uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    uint32_t profile;
    uint64_t cmd_start_us = 0;
    uint64_t read_start_us = 0;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    profile = params[0].value.b;
    if (profile) {
        g_profile_cmd_down_calls++;
        cmd_start_us = ta_time_us();
        read_start_us = cmd_start_us;
    }
    res = llm_tz_ffn_store_read_meta(params[0].value.a, &meta);
    if (profile) {
        g_profile_cmd_down_read_meta_us += ta_time_us() - read_start_us;
    }
    if (res != TEE_SUCCESS) {
        if (profile) {
            g_profile_cmd_down_total_us += ta_time_us() - cmd_start_us;
        }
        return res;
    }
    res = llm_tz_ffn_restore_down(&meta,
                                  (const float *)params[1].memref.buffer,
                                  params[1].memref.size,
                                  (const float *)params[2].memref.buffer,
                                  params[2].memref.size,
                                  (float *)params[3].memref.buffer,
                                  params[3].memref.size,
                                  profile);
    if (profile) {
        g_profile_cmd_down_total_us += ta_time_us() - cmd_start_us;
    }
    return res;
}

#ifdef LLM_TZ_RESIDENCY_TEST
static uint64_t residency_canary_seed(uint32_t stage)
{
    return UINT64_C(0x746e627265736964) ^
           ((uint64_t)stage * UINT64_C(0x9e3779b97f4a7c15));
}

#endif




#ifdef LLM_TZ_SECURE_RAM_TEST


#endif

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

static TEE_Result cmd_provision_act_orthmix_begin(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_act_orthmix_meta)) return TEE_ERROR_BAD_PARAMETERS;
    return llm_tz_act_orthmix_store_begin((const struct llm_tz_act_orthmix_meta *)params[0].memref.buffer);
}

static TEE_Result cmd_provision_act_orthmix_write(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    if (param_types != expected) return TEE_ERROR_BAD_PARAMETERS;
    return llm_tz_act_orthmix_store_write(params[0].value.a, params[1].memref.buffer, params[1].memref.size);
}

static TEE_Result cmd_get_act_orthmix_info(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[1].memref.size < sizeof(struct llm_tz_act_orthmix_meta)) return TEE_ERROR_BAD_PARAMETERS;
    params[1].memref.size = sizeof(struct llm_tz_act_orthmix_meta);
    return llm_tz_act_orthmix_store_read_meta(params[0].value.a, params[0].value.b,
                                              (struct llm_tz_act_orthmix_meta *)params[1].memref.buffer);
}

static TEE_Result cmd_act_forward_orthmix(void *sess_ctx, uint32_t param_types, TEE_Param params[4])
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
    if (param_types != expected || !ctx) return TEE_ERROR_BAD_PARAMETERS;
    return llm_tz_act_orthmix_forward(params[0].value.a, params[0].value.b, params[1].value.a, params[1].value.b,
                                      (const float *)params[2].memref.buffer, params[2].memref.size,
                                      (float *)params[3].memref.buffer, params[3].memref.size, &ctx->policy,
                                      &ctx->orthmix);
}

static TEE_Result cmd_prepare_act_orthmix_session(void *sess_ctx,
                                                  uint32_t param_types)
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || !ctx) return TEE_ERROR_BAD_PARAMETERS;
    return llm_tz_act_orthmix_session_prepare(&ctx->orthmix, &ctx->policy);
}

static TEE_Result cmd_provision_act_orthmix_runtime_meta(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    if (param_types != expected) return TEE_ERROR_BAD_PARAMETERS;
    return llm_tz_act_orthmix_store_provision_runtime_meta(params[0].memref.buffer, params[0].memref.size);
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

static TEE_Result cmd_provision_runner_auth_key(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected || params[0].memref.size != sizeof(struct llm_tz_runner_auth_key)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_policy_store_write_runner_auth_key((const struct llm_tz_runner_auth_key *)params[0].memref.buffer);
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

static void build_policy_auth_message(struct llm_tz_policy_auth_message *msg,
                                      const struct llm_tz_policy_binding *binding,
                                      const uint8_t session_instance_id[LLM_TZ_POLICY_SESSION_INSTANCE_SIZE],
                                      const uint8_t nonce[LLM_TZ_POLICY_SESSION_NONCE_SIZE])
{
    static const uint8_t domain[LLM_TZ_RUNNER_AUTH_DOMAIN_SIZE] = {
        'L', 'L', 'M', '-', 'T', 'Z', '-', 'A',
        'U', 'T', 'H', '-', 'v', '1', 0, 0
    };
    static const uint8_t ta_uuid[16] = {
        0x8a, 0xaa, 0xf2, 0x00, 0x24, 0x50, 0x4d, 0x0e,
        0x8f, 0x0b, 0x2b, 0x55, 0x56, 0x6d, 0x11, 0x01
    };

    TEE_MemFill(msg, 0, sizeof(*msg));
    TEE_MemMove(msg->domain, domain, sizeof(msg->domain));
    TEE_MemMove(msg->ta_uuid, ta_uuid, sizeof(msg->ta_uuid));
    msg->version = LLM_TZ_RUNNER_AUTH_VERSION;
    msg->key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
    TEE_MemMove(msg->policy_id, binding->policy_id, sizeof(msg->policy_id));
    TEE_MemMove(msg->public_model_sha256, binding->public_model_sha256, sizeof(msg->public_model_sha256));
    TEE_MemMove(msg->runtime_meta_sha256, binding->runtime_meta_sha256, sizeof(msg->runtime_meta_sha256));
    TEE_MemMove(msg->session_instance_id, session_instance_id, sizeof(msg->session_instance_id));
    TEE_MemMove(msg->nonce, nonce, sizeof(msg->nonce));
}

static TEE_Result compare_policy_auth_mac(const struct llm_tz_runner_auth_key *auth_key,
                                          const struct llm_tz_policy_auth_message *msg,
                                          const uint8_t mac[LLM_TZ_RUNNER_AUTH_MAC_SIZE])
{
    TEE_OperationHandle op = TEE_HANDLE_NULL;
    TEE_ObjectHandle key = TEE_HANDLE_NULL;
    TEE_Attribute attr;
    TEE_Result res;

    res = TEE_AllocateOperation(&op, TEE_ALG_HMAC_SHA256, TEE_MODE_MAC,
                                LLM_TZ_RUNNER_AUTH_KEY_SIZE * 8);
    if (res != TEE_SUCCESS) {
        goto out;
    }
    res = TEE_AllocateTransientObject(TEE_TYPE_HMAC_SHA256,
                                      LLM_TZ_RUNNER_AUTH_KEY_SIZE * 8,
                                      &key);
    if (res != TEE_SUCCESS) {
        goto out;
    }
    TEE_InitRefAttribute(&attr, TEE_ATTR_SECRET_VALUE,
                         (void *)auth_key->key, sizeof(auth_key->key));
    res = TEE_PopulateTransientObject(key, &attr, 1);
    if (res != TEE_SUCCESS) {
        goto out;
    }
    res = TEE_SetOperationKey(op, key);
    if (res != TEE_SUCCESS) {
        goto out;
    }
    TEE_MACInit(op, NULL, 0);
    res = TEE_MACCompareFinal(op, (void *)msg, sizeof(*msg),
                              (void *)mac, LLM_TZ_RUNNER_AUTH_MAC_SIZE);

out:
    if (op != TEE_HANDLE_NULL) {
        TEE_FreeOperation(op);
    }
    if (key != TEE_HANDLE_NULL) {
        TEE_FreeTransientObject(key);
    }
    return res;
}

static TEE_Result cmd_open_policy_session_begin(void *sess_ctx,
                                                uint32_t param_types,
                                                TEE_Param params[4])
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const struct llm_tz_policy_binding *binding;
    struct llm_tz_policy_session_challenge *challenge;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (!ctx || param_types != expected ||
        params[0].memref.size != sizeof(struct llm_tz_policy_binding) ||
        params[1].memref.size < sizeof(struct llm_tz_policy_session_challenge)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (ctx->policy_active || ctx->challenge_pending || ctx->auth_failed) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    binding = (const struct llm_tz_policy_binding *)params[0].memref.buffer;
    res = llm_tz_policy_store_verify(binding);
    if (res != TEE_SUCCESS) {
        return res;
    }

    TEE_MemMove(&ctx->policy, binding, sizeof(ctx->policy));
    TEE_GenerateRandom(ctx->nonce, sizeof(ctx->nonce));
    TEE_GenerateRandom(ctx->session_instance_id, sizeof(ctx->session_instance_id));
    ctx->policy_active = 0;
    ctx->challenge_pending = 1;

    challenge = (struct llm_tz_policy_session_challenge *)params[1].memref.buffer;
    TEE_MemFill(challenge, 0, sizeof(*challenge));
    challenge->version = LLM_TZ_RUNNER_AUTH_VERSION;
    challenge->key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
    TEE_MemMove(challenge->nonce, ctx->nonce, sizeof(challenge->nonce));
    TEE_MemMove(challenge->session_instance_id, ctx->session_instance_id,
                sizeof(challenge->session_instance_id));
    TEE_MemMove(challenge->policy_id, ctx->policy.policy_id, sizeof(challenge->policy_id));
    params[1].memref.size = sizeof(*challenge);
    return TEE_SUCCESS;
}

static TEE_Result cmd_open_policy_session_finish(void *sess_ctx,
                                                 uint32_t param_types,
                                                 TEE_Param params[4])
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const struct llm_tz_policy_session_finish *finish;
    struct llm_tz_runner_auth_key auth_key;
    struct llm_tz_policy_auth_message msg;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (!ctx || param_types != expected ||
        params[0].memref.size != sizeof(struct llm_tz_policy_session_finish)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (!ctx->challenge_pending || ctx->policy_active) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    finish = (const struct llm_tz_policy_session_finish *)params[0].memref.buffer;
    if (finish->version != LLM_TZ_RUNNER_AUTH_VERSION ||
        finish->key_id != LLM_TZ_RUNNER_AUTH_KEY_ID) {
        res = LLM_TZ_ERR_BAD_FORMAT;
        goto fail;
    }

    res = llm_tz_policy_store_read_runner_auth_key(&auth_key);
    if (res != TEE_SUCCESS) {
        goto fail;
    }
    build_policy_auth_message(&msg, &ctx->policy, ctx->session_instance_id, ctx->nonce);
    res = compare_policy_auth_mac(&auth_key, &msg, finish->mac);
    TEE_MemFill(&auth_key, 0, sizeof(auth_key));
    TEE_MemFill(&msg, 0, sizeof(msg));
    if (res != TEE_SUCCESS) {
        goto fail;
    }

    ctx->challenge_pending = 0;
    TEE_MemFill(ctx->nonce, 0, sizeof(ctx->nonce));
    ctx->policy_active = 1;
    ctx->auth_failed = 0;
    return TEE_SUCCESS;

fail:
    TEE_MemFill(&ctx->policy, 0, sizeof(ctx->policy));
    TEE_MemFill(ctx->nonce, 0, sizeof(ctx->nonce));
    TEE_MemFill(ctx->session_instance_id, 0, sizeof(ctx->session_instance_id));
    ctx->challenge_pending = 0;
    ctx->policy_active = 0;
    ctx->auth_failed = 1;
    return res;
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
    llm_tz_ffn_profile_print();
    llm_tz_tnb_close(&ctx->tnb);
    llm_tz_secure_tensor_reset(&ctx->tensors);
    TEE_MemFill(&ctx->policy, 0, sizeof(ctx->policy));
    TEE_MemFill(ctx->nonce, 0, sizeof(ctx->nonce));
    TEE_MemFill(ctx->session_instance_id, 0, sizeof(ctx->session_instance_id));
    ctx->challenge_pending = 0;
    ctx->policy_active = 0;
    ctx->auth_failed = 0;
    return TEE_SUCCESS;
}

static TEE_Result cmd_tnb_sample_a(struct llm_tz_ta_session_ctx *ctx,
                                   uint32_t param_types,
                                   TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    const struct llm_tz_tensor_desc desc = {
        .version = LLM_TZ_TENSOR_DESC_VERSION,
        .flags = LLM_TZ_TENSOR_FLAG_READ,
        .type = LLM_TZ_TENSOR_TYPE_I8,
        .dims = 2,
        .shape = { TNB_SAMPLE_M, TNB_SAMPLE_K },
        .size_bytes = (uint64_t)TNB_SAMPLE_M * TNB_SAMPLE_K,
    };
    struct llm_tz_secure_tensor *tensor = NULL;
    TEE_Result res;

    if (!ctx || param_types != expected)
        return TEE_ERROR_BAD_PARAMETERS;
    res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &desc,
                                               &tensor);
    if (res)
        return res;
    TEE_MemFill(tensor->data, 1, (size_t)desc.size_bytes);
    tensor->use = LLM_TZ_TENSOR_USE_GEMM_A;
    params[0].value.a = tensor->handle;
    params[0].value.b = tensor->generation;
    return TEE_SUCCESS;
}

static TEE_Result cmd_tnb_gemm(struct llm_tz_ta_session_ctx *ctx,
                               uint32_t param_types,
                               TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_VALUE_INPUT,
                                             TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_VALUE_OUTPUT);
    struct llm_tz_secure_tensor *a = NULL;
    struct llm_tz_secure_tensor *c = NULL;
    struct llm_tz_tensor_desc c_desc = { 0 };
    struct tnb_ta_gemm desc = {
        .abi_version = TNB_TA_ABI_VERSION,
        .mode = TNB_TA_GEMM_W8A8_SINGLE,
    };
    TEE_Param tnb[4] = { 0 };
    uint32_t n;
    uint64_t b_size;
    uint64_t c_size;
    TEE_Result res;

    if (!ctx || param_types != expected || !params[2].memref.buffer)
        return TEE_ERROR_BAD_PARAMETERS;
    n = params[1].value.a;
    if (!n)
        return TEE_ERROR_BAD_PARAMETERS;
    res = llm_tz_secure_tensor_lookup(&ctx->tensors,
                                     params[0].value.a,
                                     params[0].value.b,
                                     LLM_TZ_TENSOR_FLAG_READ, &a);
    if (res)
        return res;
    if (a->use != LLM_TZ_TENSOR_USE_GEMM_A ||
        a->desc.type != LLM_TZ_TENSOR_TYPE_I8 || a->desc.dims != 2)
        return TEE_ERROR_ACCESS_DENIED;

    desc.m = a->desc.shape[0];
    desc.k = a->desc.shape[1];
    desc.n = n;
    b_size = (uint64_t)desc.k * n;
    c_size = (uint64_t)desc.m * n;
    if (b_size / n != desc.k || c_size / n != desc.m ||
        c_size > UINT64_MAX / sizeof(int32_t))
        return LLM_TZ_ERR_BAD_SHAPE;
    c_size *= sizeof(int32_t);
    if (params[2].memref.size != b_size ||
        c_size > LLM_TZ_SECURE_TENSOR_MAX_BYTES)
        return LLM_TZ_ERR_BAD_SHAPE;

    c_desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    c_desc.flags = LLM_TZ_TENSOR_FLAG_WRITE;
    c_desc.type = LLM_TZ_TENSOR_TYPE_I32;
    c_desc.dims = 2;
    c_desc.shape[0] = desc.m;
    c_desc.shape[1] = desc.n;
    c_desc.size_bytes = c_size;
    res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &c_desc, &c);
    if (res)
        return res;
    c->use = LLM_TZ_TENSOR_USE_GEMM_C;

    tnb[0].memref.buffer = &desc;
    tnb[0].memref.size = sizeof(desc);
    tnb[1].memref.buffer = a->data;
    tnb[1].memref.size = (size_t)a->desc.size_bytes;
    tnb[2] = params[2];
    tnb[3].memref.buffer = c->data;
    tnb[3].memref.size = (size_t)c_desc.size_bytes;
    res = llm_tz_tnb_gemm(&ctx->tnb,
                          TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                          TEE_PARAM_TYPE_MEMREF_INPUT,
                                          TEE_PARAM_TYPE_MEMREF_INPUT,
                                          TEE_PARAM_TYPE_MEMREF_OUTPUT),
                          tnb);
    if (res)
        return res;
    params[3].value.a = c->handle;
    params[3].value.b = c->generation;
    return TEE_SUCCESS;
}

/* Lifecycle acceptance: two approved jobs, one ACTIVE window; no tensor export. */
static TEE_Result cmd_tnb_pair(struct llm_tz_ta_session_ctx *ctx,
                               uint32_t types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                              TEE_PARAM_TYPE_MEMREF_INPUT,
                                              TEE_PARAM_TYPE_VALUE_OUTPUT,
                                              TEE_PARAM_TYPE_NONE);
    struct llm_tz_tensor_desc a_desc = {
        .version = LLM_TZ_TENSOR_DESC_VERSION,
        .flags = LLM_TZ_TENSOR_FLAG_READ,
        .type = LLM_TZ_TENSOR_TYPE_I8,
        .dims = 2, .shape = { 2, 2048 }, .size_bytes = 2u * 2048u,
    };
    struct llm_tz_tensor_desc c_desc = {
        .version = LLM_TZ_TENSOR_DESC_VERSION,
        .flags = LLM_TZ_TENSOR_FLAG_WRITE,
        .type = LLM_TZ_TENSOR_TYPE_I32,
        .dims = 2, .shape = { 2, 2048 },
        .size_bytes = 2u * 2048u * sizeof(int32_t),
    };
    struct llm_tz_secure_tensor *a = NULL;
    struct llm_tz_secure_tensor *c = NULL;
    struct tnb_ta_batch batch = { .job_count = 2, .b_count = 2 };
    TEE_Param b[3] = { params[0], params[1] };
    TEE_Result res;
    bool active = false;
    uint32_t job, row, col;

    if (!ctx || types != expected || !params[0].memref.buffer ||
        !params[1].memref.buffer || params[0].memref.size != 2048u * 2048u ||
        params[1].memref.size != 2048u * 1024u)
        return TEE_ERROR_BAD_PARAMETERS;
    params[2].value.a = 0;
    params[2].value.b = 0;
    res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &a_desc, &a);
    if (res)
        goto out;
    a->use = LLM_TZ_TENSOR_USE_GEMM_A;
    TEE_MemFill(a->data, 1, 2048);
    TEE_MemFill((uint8_t *)a->data + 2048, 0xff, 2048);
    for (job = 0; job < 2; job++) {
        batch.job[job].b_index = job;
        batch.job[job].gemm.abi_version = TNB_TA_ABI_VERSION;
        batch.job[job].gemm.mode = TNB_TA_GEMM_W8A8_SINGLE;
        batch.job[job].gemm.m = a->desc.shape[0];
        batch.job[job].gemm.k = a->desc.shape[1];
        batch.job[job].gemm.n = job ? 1024 : 2048;
    }
    res = llm_tz_tnb_begin(&ctx->tnb, &batch, b);
    if (res)
        goto out;
    active = true;
    for (job = 0; job < 2; job++) {
        uint32_t n = batch.job[job].gemm.n;
        int32_t *values;

        c_desc.shape[1] = n;
        c_desc.size_bytes = (uint64_t)a->desc.shape[0] * n * sizeof(int32_t);
        res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &c_desc, &c);
        if (res)
            goto out;
        c->use = LLM_TZ_TENSOR_USE_GEMM_C;
        res = llm_tz_tnb_step(&ctx->tnb, job, 2, a->data, a->desc.size_bytes,
                              c->data, c->desc.size_bytes);
        if (res)
            goto out;
        values = c->data;
        for (row = 0; row < a->desc.shape[0]; row++)
            for (col = 0; col < n; col++)
                if (values[row * n + col] !=
                    (row ? -1 : 1) * (int32_t)(2048u * (job + 1))) {
                    res = TEE_ERROR_GENERIC;
                    goto out;
                }
        params[2].value.a++;
        llm_tz_secure_tensor_destroy_internal(&ctx->tensors, c);
        c = NULL;
    }
out:
    if (active && res != TEE_ERROR_SECURITY) {
        TEE_Result close_res = llm_tz_tnb_end(&ctx->tnb);

        if (close_res)
            res = close_res;
    }
    params[2].value.b = ctx->tnb.state;
    if (c)
        llm_tz_secure_tensor_destroy_internal(&ctx->tensors, c);
    if (a)
        llm_tz_secure_tensor_destroy_internal(&ctx->tensors, a);
    return res;
}

static TEE_Result cmd_tnb_repeat(struct llm_tz_ta_session_ctx *ctx,
                                uint32_t types, TEE_Param params[4],
                                uint32_t tnb_command)
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                                              TEE_PARAM_TYPE_MEMREF_INPUT,
                                              TEE_PARAM_TYPE_NONE,
                                              TEE_PARAM_TYPE_NONE);
    struct llm_tz_tnb_repeat *result = params[0].memref.buffer;
    struct tnb_ta_gemm desc = {
        .abi_version = TNB_TA_ABI_VERSION,
        .mode = TNB_TA_GEMM_W8A8_SINGLE,
        .m = 2,
        .k = 2048,
        .n = 2048,
    };
    struct tnb_ta_repeat_run repeated = { .gemm = desc };
    TEE_Param gemm[4] = { 0 };
    uint8_t *a = NULL;
    int32_t *c = NULL;
    TEE_Result res = TEE_SUCCESS;
    uint32_t i;

    if (!ctx || types != expected || !result ||
        params[0].memref.size != sizeof(*result) ||
        !params[1].memref.buffer || params[1].memref.size != 2048u * 2048u)
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemFill(result, 0, sizeof(*result));
    a = TEE_Malloc(2u * 2048u, 0);
    c = TEE_Malloc(2u * 2048u * sizeof(*c), 0);
    if (!a || !c) {
        res = TEE_ERROR_OUT_OF_MEMORY;
        goto out;
    }
    TEE_MemFill(a, 1, 2u * 2048u);
    gemm[0].memref.buffer = &desc;
    gemm[0].memref.size = sizeof(desc);
    gemm[1].memref.buffer = a;
    gemm[1].memref.size = 2u * 2048u;
    gemm[2] = params[1];
    gemm[3].memref.buffer = c;
    gemm[3].memref.size = 2u * 2048u * sizeof(*c);
    if (tnb_command) {
        gemm[0].memref.buffer = &repeated;
        gemm[0].memref.size = sizeof(repeated);
        res = llm_tz_tnb_repeat(&ctx->tnb, tnb_command,
            TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                            TEE_PARAM_TYPE_MEMREF_INPUT,
                            TEE_PARAM_TYPE_MEMREF_INPUT,
                            TEE_PARAM_TYPE_MEMREF_OUTPUT), gemm);
        result->completed = repeated.completed;
        result->pre_run_checked = repeated.pre_run_checked;
        result->difference = repeated.difference;
        result->cycle = repeated.cycle;
        result->boundary = repeated.boundary;
        result->reg = repeated.reg;
        result->expected = repeated.expected;
        result->actual = repeated.actual;
        result->memory_area = repeated.memory_area;
        result->memory_index = repeated.memory_index;
        result->work_checked = repeated.work_checked;
        result->backing_changes = repeated.backing_changes;
        result->last_backing_change = repeated.last_backing_change;
        goto out;
    }
    for (i = 0; i < TNB_TA_REPEAT_COUNT; i++) {
        res = llm_tz_tnb_gemm(&ctx->tnb,
            TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                            TEE_PARAM_TYPE_MEMREF_INPUT,
                            TEE_PARAM_TYPE_MEMREF_INPUT,
                            TEE_PARAM_TYPE_MEMREF_OUTPUT), gemm);
        if (res)
            break;
        result->completed++;
    }
out:
    if (res) {
        result->state = ctx->tnb.state;
        result->stage = ctx->tnb.stage;
        result->fault = ctx->tnb.fault;
        result->diag = ctx->tnb.diag;
        TEE_MemMove(result->bank1, ctx->tnb.bank1, sizeof(result->bank1));
    }
    TEE_Free(c);
    TEE_Free(a);
    return res;
}

static TEE_Result cmd_tnb_ffn(void *sess_ctx, uint32_t param_types,
			      TEE_Param params[4])
{
	struct llm_tz_ta_session_ctx *ctx = sess_ctx;

	if (!ctx)
		return TEE_ERROR_BAD_PARAMETERS;
	return llm_tz_tnb_ffn(&ctx->tensors, &ctx->tnb, param_types, params);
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
    case LLM_TZ_CMD_GET_FFN_PROFILE:
        return cmd_get_ffn_profile(param_types, params);
    case LLM_TZ_CMD_PRELOAD_FFN_FM_SHAPES:
        return cmd_preload_ffn_fm_shapes(param_types);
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
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_BEGIN:
        return cmd_provision_act_orthmix_begin(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_WRITE:
        return cmd_provision_act_orthmix_write(param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_COMMIT:
        return llm_tz_act_orthmix_store_commit();
    case LLM_TZ_CMD_GET_ACT_ORTHMIX_INFO:
        return cmd_get_act_orthmix_info(param_types, params);
    case LLM_TZ_CMD_ACT_FORWARD_ORTHMIX:
        return cmd_act_forward_orthmix(sess_ctx, param_types, params);
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_RUNTIME_META:
        return cmd_provision_act_orthmix_runtime_meta(param_types, params);
    case LLM_TZ_CMD_PREPARE_ACT_ORTHMIX_SESSION:
        return cmd_prepare_act_orthmix_session(sess_ctx, param_types);
    case LLM_TZ_CMD_PROVISION_POLICY_BINDING:
        return cmd_provision_policy_binding(param_types, params);
    case LLM_TZ_CMD_PROVISION_RUNNER_AUTH_KEY:
        return cmd_provision_runner_auth_key(param_types, params);
    case LLM_TZ_CMD_VERIFY_POLICY_BINDING:
        return cmd_verify_policy_binding(param_types, params);
    case LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN:
        return cmd_open_policy_session_begin(sess_ctx, param_types, params);
    case LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH:
        return cmd_open_policy_session_finish(sess_ctx, param_types, params);
    case LLM_TZ_CMD_CLOSE_POLICY_SESSION:
        return cmd_close_policy_session(sess_ctx, param_types, params);
    case LLM_TZ_CMD_TNB_SAMPLE_A:
        return cmd_tnb_sample_a(sess_ctx, param_types, params);
    case LLM_TZ_CMD_TNB_GET_CAPS:
        return llm_tz_tnb_get_caps(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tnb,
            param_types, params);
    case LLM_TZ_CMD_TNB_GEMM:
        return cmd_tnb_gemm(sess_ctx, param_types, params);
    case LLM_TZ_CMD_TNB_PAIR:
        return cmd_tnb_pair(sess_ctx, param_types, params);
    case LLM_TZ_CMD_TNB_REPEAT:
        return cmd_tnb_repeat(sess_ctx, param_types, params, 0);
    case LLM_TZ_CMD_TNB_REPEAT_RUN:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_RUN);
    case LLM_TZ_CMD_TNB_REPEAT_MAPPED:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_FULL);
    case LLM_TZ_CMD_TNB_REPEAT_PREPARE:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_PREPARE);
    case LLM_TZ_CMD_TNB_REPEAT_CHECK:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_CHECK);
    case LLM_TZ_CMD_TNB_REPEAT_COMMAND:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_COMMAND);
    case LLM_TZ_CMD_TNB_REPEAT_HANDOFF:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_HANDOFF);
    case LLM_TZ_CMD_TNB_REPEAT_IRQ:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_IRQ);
    case LLM_TZ_CMD_TNB_REPEAT_IOMMU:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_IOMMU);
    case LLM_TZ_CMD_TNB_REPEAT_CLEAR:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_CLEAR);
    case LLM_TZ_CMD_TNB_REPEAT_PAGING:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_PAGING);
    case LLM_TZ_CMD_TNB_REPEAT_ZAP:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_ZAP);
    case LLM_TZ_CMD_TNB_REPEAT_ZAP_ON:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_ZAP_ON);
    case LLM_TZ_CMD_TNB_REPEAT_ZAP0:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_ZAP0);
    case LLM_TZ_CMD_TNB_REPEAT_ZAP1:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_ZAP1);
    case LLM_TZ_CMD_TNB_REPEAT_ZAP_CMD:
        return cmd_tnb_repeat(sess_ctx, param_types, params,
                              TNB_TA_CMD_REPEAT_ZAP_CMD);
    case LLM_TZ_CMD_TNB_FFN:
	return cmd_tnb_ffn(sess_ctx, param_types, params);
    default:
        return TEE_ERROR_NOT_SUPPORTED;
    }
}
