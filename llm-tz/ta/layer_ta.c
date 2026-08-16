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
#include "tnb_core_client.h"
#include "tnb_ta.h"

#define LLM_TZ_TNB_MATMUL_FLAG_DIRECT_CORE (1u << 31)

_Static_assert(LLM_TZ_TNB_FAILURE_CORE_COUNT == TNB_TA_FAILURE_CORE_COUNT,
               "TNB failure diagnostics must cover the same cores");

struct llm_tz_ta_session_ctx {
    uint32_t policy_active;
    uint32_t driver_integrity_active;
    uint32_t challenge_pending;
    uint32_t auth_failed;
    struct llm_tz_policy_binding policy;
    struct llm_tz_act_orthmix_session_state orthmix;
    uint8_t driver_session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE];
    uint8_t nonce[LLM_TZ_POLICY_SESSION_NONCE_SIZE];
    uint8_t session_instance_id[LLM_TZ_POLICY_SESSION_INSTANCE_SIZE];
    struct llm_tz_secure_tensor_pool tensors;
    struct llm_tz_tnb_client tnb;
    struct llm_tz_tnb_core_client tnb_core;
    uint32_t tnb_weight_cookie;
#ifdef LLM_TZ_RESIDENCY_TEST
    uint32_t residency_probed;
#endif
};

_Static_assert(LLM_TZ_TNB_MAX_BATCH_ROWS * 24576u <=
               LLM_TZ_SECURE_TENSOR_MAX_BYTES,
               "TNB batch output exceeds the secure tensor limit");
_Static_assert(LLM_TZ_TNB_MAX_BATCH_ROWS * 98304u <=
               LLM_TZ_SECURE_TENSOR_POOL_BYTES,
               "TNB protected-linear chain exceeds the secure tensor pool");
_Static_assert(LLM_TZ_SECURE_TENSOR_SLOTS >= 6,
               "TNB protected-linear chain requires six tensor slots");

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
        llm_tz_tnb_core_close(&ctx->tnb_core);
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

    if (!ctx || ctx->policy_active != 1 || ctx->driver_integrity_active != 1) {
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
    case LLM_TZ_CMD_TNB_SELFTEST:
    case LLM_TZ_CMD_TNB_TENSOR_CREATE:
    case LLM_TZ_CMD_TNB_TENSOR_IMPORT:
    case LLM_TZ_CMD_TNB_TENSOR_EXPORT:
    case LLM_TZ_CMD_TNB_TENSOR_DESTROY:
    case LLM_TZ_CMD_TNB_TENSOR_GET_INFO:
    case LLM_TZ_CMD_TNB_MATMUL:
    case LLM_TZ_CMD_TNB_RECOVER_SWIGLU:
    case LLM_TZ_CMD_TNB_RECOVER_DOWN:
    case LLM_TZ_CMD_TNB_ABORT:
    case LLM_TZ_CMD_TNB_DIAG_SINGLE_LINEAR:
    case LLM_TZ_CMD_TNB_GET_PROFILE:
    case LLM_TZ_CMD_TNB_FFN:
    case LLM_TZ_CMD_TNB_FFN_IO:
    case LLM_TZ_CMD_ACT_FORWARD_ORTHMIX:
    case LLM_TZ_CMD_PREPARE_ACT_ORTHMIX_SESSION:
        return 1;
#ifdef LLM_TZ_SECURE_RAM_TEST
    case LLM_TZ_CMD_TNB_SECURE_RAM_TEST_BEGIN:
    case LLM_TZ_CMD_TNB_SECURE_RAM_TEST_CHECK:
    case LLM_TZ_CMD_TNB_SECURE_RAM_TEST_END:
        return 1;
#endif
    default:
        return 0;
    }
}

static int cmd_is_provisioning(uint32_t cmd_id)
{
    switch (cmd_id) {
    case LLM_TZ_CMD_PROVISION_BEGIN:
    case LLM_TZ_CMD_PROVISION_WRITE:
    case LLM_TZ_CMD_PROVISION_COMMIT:
    case LLM_TZ_CMD_PROVISION_FFN_BEGIN:
    case LLM_TZ_CMD_PROVISION_FFN_WRITE:
    case LLM_TZ_CMD_PROVISION_FFN_COMMIT:
    case LLM_TZ_CMD_PROVISION_FFN_FM_BEGIN:
    case LLM_TZ_CMD_PROVISION_FFN_FM_WRITE:
    case LLM_TZ_CMD_PROVISION_FFN_FM_COMMIT:
    case LLM_TZ_CMD_PROVISION_ACT_PERM_BEGIN:
    case LLM_TZ_CMD_PROVISION_ACT_PERM_WRITE:
    case LLM_TZ_CMD_PROVISION_ACT_PERM_COMMIT:
    case LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_BEGIN:
    case LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_WRITE:
    case LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_COMMIT:
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_BEGIN:
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_WRITE:
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_COMMIT:
    case LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_RUNTIME_META:
    case LLM_TZ_CMD_PROVISION_POLICY_BINDING:
    case LLM_TZ_CMD_PROVISION_RUNNER_AUTH_KEY:
    case LLM_TZ_CMD_PROVISION_RKNPU_MEASUREMENT:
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

static int tnb_scale_is_finite(float scale)
{
    uint32_t bits;

    TEE_MemMove(&bits, &scale, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static TEE_Result tnb_check_scales(
    const struct llm_tz_tnb_scale_segment *scales,
    uint32_t scale_count, uint32_t n)
{
    uint32_t total = 0;
    uint32_t i;

    if (scale_count == 0 || scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    for (i = 0; i < scale_count; ++i) {
        float scale = scales[i].scale;
        if (!scales[i].n || total > UINT32_MAX - scales[i].n ||
            !tnb_scale_is_finite(scale) || !(scale > 0.0f) || scale >= 1.0e20f) {
            return LLM_TZ_ERR_BAD_SHAPE;
        }
        total += scales[i].n;
    }
    for (; i < LLM_TZ_TNB_MAX_SCALE_SEGMENTS; ++i) {
        float scale = scales[i].scale;
        if (scales[i].n || !tnb_scale_is_finite(scale) ||
            scale > 0.0f || scale < 0.0f) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
    }
    return total == n ? TEE_SUCCESS : LLM_TZ_ERR_BAD_SHAPE;
}

static void tnb_dequantize_i32_inplace(
    struct llm_tz_secure_tensor *raw,
    const struct llm_tz_tnb_scale_segment *scales,
    uint32_t scale_count, uint32_t m, uint32_t n, uint32_t flags)
{
    union tnb_i32_f32_word {
        uint32_t bits;
        int32_t quantized;
        float value;
    } word;
    uint32_t *words = raw->data;
    size_t row;
    uint32_t segment;
    uint32_t offset = 0;

    for (row = 0; row < m; ++row) {
        float input_scale = raw->row_scale_count == m ?
                            raw->row_scales[row] : raw->scale;

        offset = 0;
        for (segment = 0; segment < scale_count; ++segment) {
            uint32_t column;
            float scale = input_scale * scales[segment].scale;
            for (column = 0; column < scales[segment].n; ++column) {
                size_t index = row * n + offset + column;

                word.bits = words[index];
                word.value = (float)word.quantized * scale;
                words[index] = word.bits;
            }
            offset += scales[segment].n;
        }
    }
    raw->desc.type = LLM_TZ_TENSOR_TYPE_F32;
    raw->desc.flags = flags;
    TEE_MemFill(raw->row_scales, 0, sizeof(raw->row_scales));
    raw->row_scale_count = 0;
    raw->scale = 1.0f;
}

static void tnb_destroy_output(struct llm_tz_secure_tensor_pool *pool,
                               struct llm_tz_secure_tensor *output)
{
    TEE_Param params[4] = { 0 };

    if (!output)
        return;
    params[0].value.a = output->handle;
    params[0].value.b = output->generation;
    (void)llm_tz_secure_tensor_destroy(
        pool, TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                              TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
                              TEE_PARAM_TYPE_NONE), params);
}

static TEE_Result cmd_tnb_recover_swiglu(
    struct llm_tz_ta_session_ctx *ctx, uint32_t param_types,
    TEE_Param params[4], uint32_t profile)
{
    const struct llm_tz_tnb_recover_request *request = params[0].memref.buffer;
    struct llm_tz_secure_tensor *x = NULL;
    struct llm_tz_secure_tensor *gate = NULL;
    struct llm_tz_secure_tensor *up = NULL;
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_VALUE_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);

    if (param_types != expected || !request ||
        params[0].memref.size != sizeof(*request) || request->version != 1 ||
        request->flags ||
        request->reserved[0] || request->reserved[1] || request->reserved[2] ||
        request->reserved[3] || request->m == 0 || request->k == 0 ||
        request->n == 0)
        return TEE_ERROR_BAD_PARAMETERS;
    res = tnb_check_scales(request->first_scales,
                           request->first_scale_count, request->n);
    if (res != TEE_SUCCESS)
        return res;
    res = tnb_check_scales(request->second_scales,
                           request->second_scale_count, request->n);
    if (res != TEE_SUCCESS)
        return res;
    res = llm_tz_secure_tensor_lookup(&ctx->tensors, request->first,
                                      request->first_generation,
                                      LLM_TZ_TENSOR_FLAG_READ, &x);
    if (res != TEE_SUCCESS)
        return res;
    if (x->desc.type != LLM_TZ_TENSOR_TYPE_F32 ||
        x->desc.size_bytes != (uint64_t)request->m * request->k * sizeof(float))
        return LLM_TZ_ERR_BAD_SHAPE;
    res = llm_tz_secure_tensor_lookup(&ctx->tensors, request->second,
                                      request->second_generation,
                                      LLM_TZ_TENSOR_FLAG_READ, &gate);
    if (res != TEE_SUCCESS)
        return res;
    if (gate->desc.type != LLM_TZ_TENSOR_TYPE_I32 ||
        gate->desc.size_bytes != (uint64_t)request->m * request->n * sizeof(int32_t))
        return LLM_TZ_ERR_BAD_SHAPE;
    res = llm_tz_secure_tensor_lookup(&ctx->tensors, request->third,
                                      request->third_generation,
                                      LLM_TZ_TENSOR_FLAG_READ, &up);
    if (res != TEE_SUCCESS)
        return res;
    if (up->desc.type != LLM_TZ_TENSOR_TYPE_I32 ||
        up->desc.size_bytes != (uint64_t)request->m * request->n * sizeof(int32_t))
        return LLM_TZ_ERR_BAD_SHAPE;
    res = llm_tz_ffn_store_read_meta(request->block_index, &meta);
    if (res != TEE_SUCCESS)
        return res;
    tnb_dequantize_i32_inplace(
        gate, request->first_scales, request->first_scale_count,
        request->m, request->n,
        LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_WRITE);
    tnb_dequantize_i32_inplace(
        up, request->second_scales, request->second_scale_count,
        request->m, request->n,
        LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_WRITE);
    res = llm_tz_ffn_restore_swiglu_inplace(
        &meta, x->data, x->desc.size_bytes,
        gate->data, gate->desc.size_bytes,
        up->data, up->desc.size_bytes, profile);
    if (res != TEE_SUCCESS)
        return res;
    params[1].value.a = gate->handle;
    params[1].value.b = gate->generation;
    return res;
}

static TEE_Result cmd_tnb_recover_down(
    struct llm_tz_ta_session_ctx *ctx, uint32_t param_types,
    TEE_Param params[4], uint32_t profile)
{
    const struct llm_tz_tnb_recover_request *request = params[0].memref.buffer;
    struct llm_tz_secure_tensor *hidden = NULL;
    struct llm_tz_secure_tensor *down = NULL;
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_VALUE_OUTPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);

    if (param_types != expected || !request ||
        params[0].memref.size != sizeof(*request) || request->version != 1 ||
        request->flags & ~TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT ||
        request->third || request->third_generation ||
        request->first_scale_count ||
        request->reserved[0] || request->reserved[1] || request->reserved[2] ||
        request->reserved[3] || request->m == 0 || request->k == 0 ||
        request->n == 0)
        return TEE_ERROR_BAD_PARAMETERS;
    res = tnb_check_scales(request->second_scales,
                           request->second_scale_count, request->n);
    if (res != TEE_SUCCESS)
        return res;
    res = llm_tz_secure_tensor_lookup(&ctx->tensors, request->first,
                                      request->first_generation,
                                      LLM_TZ_TENSOR_FLAG_READ, &hidden);
    if (res != TEE_SUCCESS)
        return res;
    if (hidden->desc.type != LLM_TZ_TENSOR_TYPE_F32 ||
        hidden->desc.size_bytes != (uint64_t)request->m * request->k * sizeof(float))
        return LLM_TZ_ERR_BAD_SHAPE;
    res = llm_tz_secure_tensor_lookup(&ctx->tensors, request->second,
                                      request->second_generation,
                                      LLM_TZ_TENSOR_FLAG_READ, &down);
    if (res != TEE_SUCCESS)
        return res;
    if (down->desc.type != LLM_TZ_TENSOR_TYPE_I32 ||
        down->desc.size_bytes != (uint64_t)request->m * request->n * sizeof(int32_t))
        return LLM_TZ_ERR_BAD_SHAPE;
    res = llm_tz_ffn_store_read_meta(request->block_index, &meta);
    if (res != TEE_SUCCESS)
        return res;
    tnb_dequantize_i32_inplace(
        down, request->second_scales, request->second_scale_count,
        request->m, request->n,
        LLM_TZ_TENSOR_FLAG_WRITE |
        ((request->flags & TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT) ?
         LLM_TZ_TENSOR_FLAG_EXPORT : 0));
    res = llm_tz_ffn_restore_down(
        &meta, hidden->data, hidden->desc.size_bytes,
        down->data, down->desc.size_bytes,
        down->data, down->desc.size_bytes, profile);
    if (res == TEE_SUCCESS) {
        params[1].value.a = down->handle;
        params[1].value.b = down->generation;
    }
    return res;
}

static void cmd_tnb_destroy_tensor(struct llm_tz_ta_session_ctx *ctx,
                                    llm_tz_tensor_handle handle,
                                    uint32_t generation)
{
    TEE_Param params[4] = { 0 };

    if (!handle || !generation)
        return;
    params[0].value.a = handle;
    params[0].value.b = generation;
    (void)llm_tz_secure_tensor_destroy(
        &ctx->tensors,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE), params);
}

static TEE_Result tnb_create_i32_tensor(
    struct llm_tz_ta_session_ctx *ctx, uint32_t columns, uint32_t rows,
    const float row_scales[LLM_TZ_TNB_MAX_BATCH_ROWS],
    struct llm_tz_secure_tensor **output)
{
    struct llm_tz_tensor_desc desc;
    TEE_Result res;

    if (!ctx || !columns || !rows || rows > LLM_TZ_TNB_MAX_BATCH_ROWS ||
        !row_scales || !output)
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemFill(&desc, 0, sizeof(desc));
    desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    desc.flags = LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_WRITE;
    desc.type = LLM_TZ_TENSOR_TYPE_I32;
    desc.dims = 2;
    desc.shape[0] = columns;
    desc.shape[1] = rows;
    desc.size_bytes = (uint64_t)columns * rows * sizeof(int32_t);
    res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &desc, output);
    if (res != TEE_SUCCESS)
        return res;
    TEE_MemMove((*output)->row_scales, row_scales,
                rows * sizeof(row_scales[0]));
    (*output)->row_scale_count = rows;
    (*output)->scale = row_scales[rows - 1];
    return TEE_SUCCESS;
}

static TEE_Result tnb_quantize_f32_tensor(
    const struct llm_tz_secure_tensor *input, uint32_t rows,
    uint32_t row_elements, bool profile, int8_t **quantized,
    size_t *quantized_size,
    float row_scales[LLM_TZ_TNB_MAX_BATCH_ROWS])
{
    const float *source = NULL;
    uint64_t quantize_start_us = 0;
    size_t elements = 0;
    size_t row = 0;

    if (!input || input->desc.type != LLM_TZ_TENSOR_TYPE_F32 || !rows ||
        rows > LLM_TZ_TNB_MAX_BATCH_ROWS || !row_elements || !quantized ||
        !quantized_size || !row_scales ||
        input->desc.size_bytes !=
            (uint64_t)rows * row_elements * sizeof(float))
        return LLM_TZ_ERR_BAD_SHAPE;
    elements = (size_t)rows * row_elements;
    *quantized = TEE_Malloc(elements, TEE_MALLOC_FILL_ZERO);
    if (!*quantized)
        return TEE_ERROR_OUT_OF_MEMORY;
    *quantized_size = elements;
    source = input->data;
    if (profile)
        quantize_start_us = ta_time_us();
    for (row = 0; row < rows; ++row) {
        size_t begin = row * row_elements;
        size_t end = begin + row_elements;
        size_t i = 0;
        float amax = 0.0f;
        float scale = 1.0f;

        for (i = begin; i < end; ++i) {
            float value = source[i] < 0.0f ? -source[i] : source[i];

            if (value > amax)
                amax = value;
        }
        scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        row_scales[row] = scale;
        for (i = begin; i < end; ++i) {
            float value = source[i] * (1.0f / scale);

            value += value >= 0.0f ? 0.5f : -0.5f;
            if (value > 127.0f)
                value = 127.0f;
            if (value < -128.0f)
                value = -128.0f;
            (*quantized)[i] = (int8_t)value;
        }
    }
    if (profile)
        g_profile_tnb_matmul_quantize_us += ta_time_us() - quantize_start_us;
    return TEE_SUCCESS;
}

static void tnb_free_quantized(int8_t **buffer, size_t *size)
{
    if (!buffer || !*buffer)
        return;
    TEE_MemFill(*buffer, 0, size ? *size : 0);
    TEE_Free(*buffer);
    *buffer = NULL;
    if (size)
        *size = 0;
}

#ifdef LLM_TZ_RESIDENCY_TEST
static uint64_t residency_canary_seed(uint32_t stage)
{
    return UINT64_C(0x746e627265736964) ^
           ((uint64_t)stage * UINT64_C(0x9e3779b97f4a7c15));
}

static TEE_Result tnb_residency_probe(
    struct llm_tz_ta_session_ctx *ctx,
    struct llm_tz_tnb_ffn_request *request,
    struct llm_tz_secure_tensor *tensor, uint32_t stage)
{
    uint32_t requested_stage;
    uint8_t *backup;
    uint8_t *data;
    uint64_t state;
    size_t size;
    size_t i;
    TEE_Result res;

    if (!(request->profile & LLM_TZ_TNB_RESIDENCY_TEST))
        return TEE_SUCCESS;
    requested_stage = (request->profile & LLM_TZ_TNB_RESIDENCY_STAGE_MASK) >>
                      LLM_TZ_TNB_RESIDENCY_STAGE_SHIFT;
    if (requested_stage != stage)
        return TEE_SUCCESS;
    if (ctx->residency_probed & (1u << stage))
        return TEE_SUCCESS;
    if (!tensor || !tensor->data ||
        tensor->desc.size_bytes < LLM_TZ_TNB_RESIDENCY_CANARY_BYTES)
        return TEE_ERROR_BAD_STATE;

    size = LLM_TZ_TNB_RESIDENCY_CANARY_BYTES;
    backup = TEE_Malloc(size, 0);
    if (!backup)
        return TEE_ERROR_OUT_OF_MEMORY;
    ctx->residency_probed |= 1u << stage;
    data = tensor->data;
    TEE_MemMove(backup, data, size);
    state = residency_canary_seed(stage);
    for (i = 0; i < size; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        data[i] = (uint8_t)(state >> 56);
    }
    IMSG("LLM_TZ_RESIDENCY stage=%u block=%u state=holding bytes=%zu",
         stage, request->block_index, size);
    res = TEE_Wait(30000);
    TEE_MemMove(data, backup, size);
    TEE_MemFill(backup, 0, size);
    TEE_Free(backup);
    if (res != TEE_SUCCESS)
        return res;
    request->reserved[0] = LLM_TZ_TNB_RESIDENCY_RESULT_MAGIC | stage;
    return TEE_SUCCESS;
}
#endif

static TEE_Result cmd_tnb_ffn_matmul(
    struct llm_tz_ta_session_ctx *ctx, uint32_t profile,
    llm_tz_tensor_handle input, uint32_t input_generation,
    uint32_t template_id, uint32_t flags, uint32_t weight_slot,
    uint32_t weight_cookie, bool direct_core, TEE_Param *weight,
    llm_tz_tensor_handle *output, uint32_t *output_generation,
    struct llm_tz_tnb_failure *failure)
{
    struct llm_tz_tnb_matmul_request request;
    TEE_Param child[4];
    TEE_Result res;

    if (!failure)
        return TEE_ERROR_BAD_PARAMETERS;

    TEE_MemFill(&request, 0, sizeof(request));
    request.version = 1;
    request.template_id = template_id;
    request.flags = flags |
        (direct_core ? LLM_TZ_TNB_MATMUL_FLAG_DIRECT_CORE : 0);
    request.input = input;
    request.input_generation = input_generation;
    request.profile = profile;
    request.weight_slot = weight_slot;
    request.weight_cookie = weight_cookie;
    TEE_MemFill(failure, 0, sizeof(*failure));
    TEE_MemFill(child, 0, sizeof(child));
    child[0].memref.buffer = &request;
    child[0].memref.size = sizeof(request);
    child[1] = *weight;
    child[3].memref.buffer = failure;
    child[3].memref.size = sizeof(*failure);
    res = TA_InvokeCommandEntryPoint(
        ctx, LLM_TZ_CMD_TNB_MATMUL,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT), child);
    if (res == TEE_SUCCESS) {
        *output = child[2].value.a;
        *output_generation = child[2].value.b;
    }
    return res;
}

static TEE_Result cmd_tnb_ffn(struct llm_tz_ta_session_ctx *ctx,
                               uint32_t param_types, TEE_Param params[4],
                               bool direct_core)
{
    struct llm_tz_tnb_ffn_request *request = params[0].memref.buffer;
    struct llm_tz_tnb_recover_request recover_request;
    TEE_Param child[4];
    llm_tz_tensor_handle matmul_output = 0;
    llm_tz_tensor_handle output = 0;
    llm_tz_tensor_handle hidden = 0;
    uint32_t matmul_output_generation = 0;
    uint32_t output_generation = 0;
    uint32_t hidden_generation = 0;
    struct llm_tz_tnb_failure failure;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                                              TEE_PARAM_TYPE_MEMREF_INPUT,
                                              TEE_PARAM_TYPE_NONE,
                                              TEE_PARAM_TYPE_NONE);
    const uint32_t expected_full =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                        TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_INPUT);
    const uint32_t expected_full_cached =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE);

    TEE_MemFill(&failure, 0, sizeof(failure));

#ifdef LLM_TZ_RESIDENCY_TEST
    if (request &&
        (request->profile & ~(LLM_TZ_TNB_PROFILE_TIMING |
                              LLM_TZ_TNB_RESIDENCY_TEST |
                              LLM_TZ_TNB_RESIDENCY_STAGE_MASK)))
        return TEE_ERROR_BAD_PARAMETERS;
    if (request && (request->profile & LLM_TZ_TNB_RESIDENCY_TEST)) {
        uint32_t test_stage =
            (request->profile & LLM_TZ_TNB_RESIDENCY_STAGE_MASK) >>
            LLM_TZ_TNB_RESIDENCY_STAGE_SHIFT;

        if (test_stage < LLM_TZ_TNB_RESIDENCY_STAGE_GATE ||
            test_stage > LLM_TZ_TNB_RESIDENCY_STAGE_DOWN)
            return TEE_ERROR_BAD_PARAMETERS;
    }
#else
    if (request && request->profile & ~LLM_TZ_TNB_PROFILE_TIMING)
        return TEE_ERROR_BAD_PARAMETERS;
#endif

    if (param_types == expected_full || param_types == expected_full_cached) {
        uint32_t weight_cookie[LLM_TZ_FFN_TENSOR_COUNT] = { 0 };
        void *weight[LLM_TZ_FFN_TENSOR_COUNT] = { 0 };
        size_t weight_size[LLM_TZ_FFN_TENSOR_COUNT] = { 0 };
        struct llm_tz_secure_tensor *input_tensor = NULL;
        struct llm_tz_secure_tensor *gate_tensor = NULL;
        struct llm_tz_secure_tensor *up_tensor = NULL;
        struct llm_tz_secure_tensor *hidden_tensor = NULL;
        struct llm_tz_secure_tensor *down_tensor = NULL;
        struct tnb_ta_failure core_failure = { 0 };
        float input_row_scales[LLM_TZ_TNB_MAX_BATCH_ROWS] = { 0 };
        float hidden_row_scales[LLM_TZ_TNB_MAX_BATCH_ROWS] = { 0 };
        int8_t *quantized_input = NULL;
        int8_t *quantized_hidden = NULL;
        size_t quantized_input_size = 0;
        size_t quantized_hidden_size = 0;
        uint32_t failure_stage = 0;
        uint64_t direct_start_us = 0;
        uint64_t phase_start_us = 0;
        bool cached_weights = param_types == expected_full_cached;
        bool timing_profile =
            (request->profile & LLM_TZ_TNB_PROFILE_TIMING) != 0;
        size_t n = 0;

        if (!request || params[0].memref.size != sizeof(*request) ||
            request->version != 1 ||
            request->stage != LLM_TZ_TNB_FFN_STAGE_FULL ||
            request->block_index >= LLM_TZ_MAX_FFN_BLOCKS ||
            !request->input || !request->input_generation || !request->m ||
            request->m > LLM_TZ_TNB_MAX_BATCH_ROWS ||
            request->intermediate || request->intermediate_generation ||
            request->weight_slot || request->weight_cookie ||
            request->output || request->output_generation ||
            !request->gate_scale_count || !request->up_scale_count ||
            !request->down_scale_count ||
            request->gate_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
            request->up_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
            request->down_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS)
            return TEE_ERROR_BAD_PARAMETERS;
        if (request->reserved[0] || request->reserved[1])
            return TEE_ERROR_BAD_PARAMETERS;
        res = tnb_check_scales(request->gate_scales,
                               request->gate_scale_count, 6144);
        if (res != TEE_SUCCESS)
            return res;
        res = tnb_check_scales(request->up_scales,
                               request->up_scale_count, 6144);
        if (res != TEE_SUCCESS)
            return res;
        res = tnb_check_scales(request->down_scales,
                               request->down_scale_count, 2048);
        if (res != TEE_SUCCESS)
            return res;
        if (!cached_weights) {
            for (n = 1; n < TEE_NUM_PARAMS; n++) {
                if (!params[n].memref.buffer ||
                    params[n].memref.size != 12582912 ||
                    ((vaddr_t)params[n].memref.buffer & 4095))
                    return TEE_ERROR_BAD_PARAMETERS;
                weight[n - 1] = params[n].memref.buffer;
                weight_size[n - 1] = params[n].memref.size;
            }
        }
        res = llm_tz_secure_tensor_lookup(
            &ctx->tensors, request->input, request->input_generation,
            LLM_TZ_TENSOR_FLAG_READ, &input_tensor);
        if (res != TEE_SUCCESS)
            return res;
        if (input_tensor->desc.type != LLM_TZ_TENSOR_TYPE_F32 ||
            input_tensor->desc.size_bytes !=
                (uint64_t)request->m * 2048 * sizeof(float))
            return LLM_TZ_ERR_BAD_SHAPE;
        if (timing_profile) {
            g_profile_tnb_direct_ffn_calls++;
            g_profile_tnb_direct_projection_calls += 3;
            direct_start_us = ta_time_us();
        }
        for (n = 0; n < LLM_TZ_FFN_TENSOR_COUNT; n++) {
            weight_cookie[n] = request->block_index *
                LLM_TZ_FFN_TENSOR_COUNT + (uint32_t)n + 1;
        }

        failure_stage = 1;
        if (timing_profile)
            phase_start_us = ta_time_us();
		res = cached_weights ? TEE_SUCCESS :
		    llm_tz_tnb_core_prepare_ffn_slot_set(
				&ctx->tnb_core, weight_cookie, weight, weight_size);
        if (timing_profile)
            g_profile_tnb_direct_slot_set_us += ta_time_us() - phase_start_us;
        if (res != TEE_SUCCESS)
            goto full_fail;
        if (timing_profile)
            phase_start_us = ta_time_us();
        res = tnb_quantize_f32_tensor(
            input_tensor, request->m, 2048, timing_profile,
            &quantized_input, &quantized_input_size, input_row_scales);
        if (res != TEE_SUCCESS)
            goto full_fail;
        res = tnb_create_i32_tensor(ctx, 6144, request->m,
                                    input_row_scales, &gate_tensor);
        if (res != TEE_SUCCESS)
            goto full_fail;
        res = tnb_create_i32_tensor(ctx, 6144, request->m,
                                    input_row_scales, &up_tensor);
        if (res != TEE_SUCCESS)
            goto full_fail;
        if (timing_profile) {
            g_profile_tnb_direct_gate_up_prep_us +=
                ta_time_us() - phase_start_us;
            phase_start_us = ta_time_us();
        }
        failure_stage = 2;
        TEE_MemFill(&core_failure, 0, sizeof(core_failure));
		res = llm_tz_tnb_core_exec_gate_up(
		    &ctx->tnb_core, request->m, weight_cookie,
		    cached_weights, quantized_input, quantized_input_size,
            gate_tensor->data, gate_tensor->desc.size_bytes,
            up_tensor->data, up_tensor->desc.size_bytes, &core_failure);
        tnb_free_quantized(&quantized_input, &quantized_input_size);
        if (timing_profile)
            g_profile_tnb_direct_gate_up_us += ta_time_us() - phase_start_us;
        if (res != TEE_SUCCESS)
            goto full_fail;
#ifdef LLM_TZ_RESIDENCY_TEST
        res = tnb_residency_probe(
            ctx, request, gate_tensor, LLM_TZ_TNB_RESIDENCY_STAGE_GATE);
        if (res == TEE_SUCCESS)
            res = tnb_residency_probe(
                ctx, request, up_tensor, LLM_TZ_TNB_RESIDENCY_STAGE_UP);
        if (res != TEE_SUCCESS)
            goto full_fail;
#endif

        failure_stage = 3;
        if (timing_profile)
            phase_start_us = ta_time_us();
        TEE_MemFill(&recover_request, 0, sizeof(recover_request));
        recover_request.version = 1;
        recover_request.block_index = request->block_index;
        recover_request.m = request->m;
        recover_request.k = 2048;
        recover_request.n = 6144;
        recover_request.first_scale_count = request->gate_scale_count;
        recover_request.second_scale_count = request->up_scale_count;
        recover_request.first = request->input;
        recover_request.first_generation = request->input_generation;
        recover_request.second = gate_tensor->handle;
        recover_request.second_generation = gate_tensor->generation;
        recover_request.third = up_tensor->handle;
        recover_request.third_generation = up_tensor->generation;
        TEE_MemMove(recover_request.first_scales, request->gate_scales,
                    sizeof(recover_request.first_scales));
        TEE_MemMove(recover_request.second_scales, request->up_scales,
                    sizeof(recover_request.second_scales));
        TEE_MemFill(child, 0, sizeof(child));
        child[0].memref.buffer = &recover_request;
        child[0].memref.size = sizeof(recover_request);
        res = cmd_tnb_recover_swiglu(
            ctx, TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                 TEE_PARAM_TYPE_VALUE_OUTPUT,
                                 TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
            child, timing_profile);
        if (res != TEE_SUCCESS)
            goto full_fail;
        hidden = child[1].value.a;
        hidden_generation = child[1].value.b;
        if (!gate_tensor || hidden != gate_tensor->handle ||
            hidden_generation != gate_tensor->generation)
            tnb_destroy_output(&ctx->tensors, gate_tensor);
        gate_tensor = NULL;
        tnb_destroy_output(&ctx->tensors, up_tensor);
        up_tensor = NULL;
        res = llm_tz_secure_tensor_lookup(
            &ctx->tensors, hidden, hidden_generation,
            LLM_TZ_TENSOR_FLAG_READ, &hidden_tensor);
        if (res != TEE_SUCCESS)
            goto full_fail;
#ifdef LLM_TZ_RESIDENCY_TEST
        res = tnb_residency_probe(
            ctx, request, hidden_tensor,
            LLM_TZ_TNB_RESIDENCY_STAGE_HIDDEN);
        if (res != TEE_SUCCESS)
            goto full_fail;
#endif
        if (timing_profile) {
            g_profile_tnb_direct_swiglu_us += ta_time_us() - phase_start_us;
            phase_start_us = ta_time_us();
        }
        res = tnb_quantize_f32_tensor(
            hidden_tensor, request->m, 6144, timing_profile,
            &quantized_hidden, &quantized_hidden_size, hidden_row_scales);
        if (res != TEE_SUCCESS)
            goto full_fail;
        res = tnb_create_i32_tensor(ctx, 2048, request->m,
                                    hidden_row_scales, &down_tensor);
        if (res != TEE_SUCCESS)
            goto full_fail;
        if (timing_profile) {
            g_profile_tnb_direct_down_prep_us +=
                ta_time_us() - phase_start_us;
            phase_start_us = ta_time_us();
        }
        failure_stage = 4;
        TEE_MemFill(&core_failure, 0, sizeof(core_failure));
        res = llm_tz_tnb_core_exec_down(
            &ctx->tnb_core, request->m, weight_cookie[2],
            quantized_hidden, quantized_hidden_size,
            down_tensor->data, down_tensor->desc.size_bytes, &core_failure);
        tnb_free_quantized(&quantized_hidden, &quantized_hidden_size);
        if (timing_profile)
            g_profile_tnb_direct_down_us += ta_time_us() - phase_start_us;
        if (res != TEE_SUCCESS)
            goto full_fail;
#ifdef LLM_TZ_RESIDENCY_TEST
        res = tnb_residency_probe(
            ctx, request, down_tensor, LLM_TZ_TNB_RESIDENCY_STAGE_DOWN);
        if (res != TEE_SUCCESS)
            goto full_fail;
#endif

        failure_stage = 5;
        if (timing_profile)
            phase_start_us = ta_time_us();
        TEE_MemFill(&recover_request, 0, sizeof(recover_request));
        recover_request.version = 1;
        recover_request.flags = TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT;
        recover_request.block_index = request->block_index;
        recover_request.m = request->m;
        recover_request.k = 6144;
        recover_request.n = 2048;
        recover_request.second_scale_count = request->down_scale_count;
        recover_request.first = hidden;
        recover_request.first_generation = hidden_generation;
        recover_request.second = down_tensor->handle;
        recover_request.second_generation = down_tensor->generation;
        TEE_MemMove(recover_request.second_scales, request->down_scales,
                    sizeof(recover_request.second_scales));
        TEE_MemFill(child, 0, sizeof(child));
        child[0].memref.buffer = &recover_request;
        child[0].memref.size = sizeof(recover_request);
        res = cmd_tnb_recover_down(
            ctx, TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                 TEE_PARAM_TYPE_VALUE_OUTPUT,
                                 TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
            child, timing_profile);
        if (res != TEE_SUCCESS)
            goto full_fail;
        output = child[1].value.a;
        output_generation = child[1].value.b;
        cmd_tnb_destroy_tensor(ctx, hidden, hidden_generation);
        hidden = 0;
        hidden_generation = 0;
        hidden_tensor = NULL;
        if (!down_tensor || output != down_tensor->handle ||
            output_generation != down_tensor->generation)
            tnb_destroy_output(&ctx->tensors, down_tensor);
        down_tensor = NULL;
        request->output = output;
        request->output_generation = output_generation;
        if (timing_profile) {
            g_profile_tnb_direct_restore_down_us +=
                ta_time_us() - phase_start_us;
            g_profile_tnb_direct_ffn_total_us +=
                ta_time_us() - direct_start_us;
        }
        return TEE_SUCCESS;
full_fail:
        tnb_free_quantized(&quantized_input, &quantized_input_size);
        tnb_free_quantized(&quantized_hidden, &quantized_hidden_size);
        tnb_destroy_output(&ctx->tensors, down_tensor);
        tnb_destroy_output(&ctx->tensors, up_tensor);
        tnb_destroy_output(&ctx->tensors, gate_tensor);
        cmd_tnb_destroy_tensor(ctx, hidden, hidden_generation);
        cmd_tnb_destroy_tensor(ctx, output, output_generation);
        request->reserved[0] = 0x40000000u |
            ((failure_stage & 0x3fu) << 24);
        request->reserved[1] = res;
        if (core_failure.version == TNB_TA_FAILURE_VERSION) {
            request->reserved[0] |=
                (core_failure.phase & 0xffu) << 16 |
                (core_failure.state & 0xffu) << 8 |
                (core_failure.fault & 0xffu);
            request->reserved[1] = core_failure.npu_raw_status;
        }
        request->stage = LLM_TZ_TNB_FFN_STAGE_FULL;
        request->intermediate = 0;
        request->intermediate_generation = 0;
        request->weight_slot = 0;
        request->weight_cookie = 0;
        request->output = 0;
        request->output_generation = 0;
        if (timing_profile)
            g_profile_tnb_direct_ffn_total_us +=
                ta_time_us() - direct_start_us;
        (void)llm_tz_tnb_core_abort(&ctx->tnb_core);
        (void)llm_tz_tnb_abort(&ctx->tnb);
        return res;
    }

    if (param_types != expected || !request ||
        params[0].memref.size != sizeof(*request) || request->version != 1 ||
        request->stage < LLM_TZ_TNB_FFN_STAGE_GATE ||
        request->stage > LLM_TZ_TNB_FFN_STAGE_DOWN ||
        request->reserved[0] || request->reserved[1] || !request->input ||
        !request->input_generation || !request->m ||
        request->m > LLM_TZ_TNB_MAX_BATCH_ROWS ||
        request->gate_scale_count == 0 || request->up_scale_count == 0 ||
        request->down_scale_count == 0 ||
        request->gate_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
        request->up_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
        request->down_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
        request->weight_slot > LLM_TZ_FFN_TENSOR_COUNT ||
        ((!request->weight_slot) != (!request->weight_cookie)) ||
        request->output || request->output_generation ||
        !params[1].memref.buffer || params[1].memref.size != 12582912 ||
        ((vaddr_t)params[1].memref.buffer & 4095) ||
        (request->stage == LLM_TZ_TNB_FFN_STAGE_GATE &&
         (request->intermediate || request->intermediate_generation)) ||
        (request->stage != LLM_TZ_TNB_FFN_STAGE_GATE &&
         (!request->intermediate || !request->intermediate_generation))) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    request->output = 0;
    request->output_generation = 0;

    if (request->stage == LLM_TZ_TNB_FFN_STAGE_GATE) {
        res = cmd_tnb_ffn_matmul(
            ctx, request->profile, request->input,
            request->input_generation, TNB_TA_TEMPLATE_LINEAR_2048X6144,
            TNB_TA_MATMUL_FLAG_CHAIN_BEGIN, request->weight_slot,
            request->weight_cookie, direct_core, &params[1], &output,
            &output_generation, &failure);
        if (res != TEE_SUCCESS)
            goto fail;
    } else if (request->stage == LLM_TZ_TNB_FFN_STAGE_UP) {
        res = tnb_check_scales(request->gate_scales,
                               request->gate_scale_count, 6144);
        if (res != TEE_SUCCESS)
            goto fail;
        res = tnb_check_scales(request->up_scales,
                               request->up_scale_count, 6144);
        if (res != TEE_SUCCESS)
            goto fail;
        res = cmd_tnb_ffn_matmul(
            ctx, request->profile, request->input,
            request->input_generation, TNB_TA_TEMPLATE_LINEAR_2048X6144,
            TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE, request->weight_slot,
            request->weight_cookie, direct_core, &params[1], &matmul_output,
            &matmul_output_generation, &failure);
        if (res != TEE_SUCCESS)
            goto fail;
        TEE_MemFill(&recover_request, 0, sizeof(recover_request));
        recover_request.version = 1;
        recover_request.block_index = request->block_index;
        recover_request.m = request->m;
        recover_request.k = 2048;
        recover_request.n = 6144;
        recover_request.first_scale_count = request->gate_scale_count;
        recover_request.second_scale_count = request->up_scale_count;
        recover_request.first = request->input;
        recover_request.first_generation = request->input_generation;
        recover_request.second = request->intermediate;
        recover_request.second_generation = request->intermediate_generation;
        recover_request.third = matmul_output;
        recover_request.third_generation = matmul_output_generation;
        TEE_MemMove(recover_request.first_scales, request->gate_scales,
                    sizeof(recover_request.first_scales));
        TEE_MemMove(recover_request.second_scales, request->up_scales,
                    sizeof(recover_request.second_scales));
        TEE_MemFill(child, 0, sizeof(child));
        child[0].memref.buffer = &recover_request;
        child[0].memref.size = sizeof(recover_request);
        res = cmd_tnb_recover_swiglu(
            ctx, TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                 TEE_PARAM_TYPE_VALUE_OUTPUT,
                                 TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
            child, request->profile);
        if (res != TEE_SUCCESS)
            goto fail;
        output = child[1].value.a;
        output_generation = child[1].value.b;
    } else {
        res = tnb_check_scales(request->down_scales,
                               request->down_scale_count, 2048);
        if (res != TEE_SUCCESS)
            goto fail;
        res = cmd_tnb_ffn_matmul(
            ctx, request->profile, request->intermediate,
            request->intermediate_generation,
            TNB_TA_TEMPLATE_LINEAR_6144X2048,
            TNB_TA_MATMUL_FLAG_CHAIN_END, request->weight_slot,
            request->weight_cookie, direct_core, &params[1], &matmul_output,
            &matmul_output_generation, &failure);
        if (res != TEE_SUCCESS)
            goto fail;
        TEE_MemFill(&recover_request, 0, sizeof(recover_request));
        recover_request.version = 1;
        recover_request.flags = TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT;
        recover_request.block_index = request->block_index;
        recover_request.m = request->m;
        recover_request.k = 6144;
        recover_request.n = 2048;
        recover_request.second_scale_count = request->down_scale_count;
        recover_request.first = request->intermediate;
        recover_request.first_generation = request->intermediate_generation;
        recover_request.second = matmul_output;
        recover_request.second_generation = matmul_output_generation;
        TEE_MemMove(recover_request.second_scales, request->down_scales,
                    sizeof(recover_request.second_scales));
        TEE_MemFill(child, 0, sizeof(child));
        child[0].memref.buffer = &recover_request;
        child[0].memref.size = sizeof(recover_request);
        res = cmd_tnb_recover_down(
            ctx, TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                 TEE_PARAM_TYPE_VALUE_OUTPUT,
                                 TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
            child, request->profile);
        if (res != TEE_SUCCESS)
            goto fail;
        output = child[1].value.a;
        output_generation = child[1].value.b;
    }
    if (output == matmul_output &&
        output_generation == matmul_output_generation) {
        matmul_output = 0;
        matmul_output_generation = 0;
    }
    cmd_tnb_destroy_tensor(ctx, matmul_output, matmul_output_generation);
    request->output = output;
    request->output_generation = output_generation;
    return TEE_SUCCESS;

fail:
    request->reserved[0] = 0x80000000u |
        ((request->stage & 0x7fu) << 24);
    request->reserved[1] = res;
    if (failure.version == LLM_TZ_TNB_FAILURE_VERSION) {
        request->reserved[0] |= (failure.phase & 0xffu) << 16 |
            (failure.state & 0xffu) << 8 | (failure.fault & 0xffu);
        request->reserved[1] = failure.npu_raw_status;
    }
    cmd_tnb_destroy_tensor(ctx, output, output_generation);
    cmd_tnb_destroy_tensor(ctx, matmul_output, matmul_output_generation);
    if (direct_core)
        (void)llm_tz_tnb_core_abort(&ctx->tnb_core);
    (void)llm_tz_tnb_abort(&ctx->tnb);
    return res;
}

static TEE_Result cmd_tnb_ffn_io(struct llm_tz_ta_session_ctx *ctx,
                                 uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                        TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE);
    struct llm_tz_tnb_ffn_request *request = params[0].memref.buffer;
    struct llm_tz_secure_tensor *input = NULL;
    struct llm_tz_secure_tensor *output = NULL;
    struct llm_tz_tensor_desc desc;
    TEE_Param child[4] = { 0 };
    TEE_Result res = TEE_SUCCESS;
    size_t input_size = 0;
    size_t output_size = 0;

    if (!ctx || param_types != expected || !request ||
        params[0].memref.size != sizeof(*request) ||
        request->version != 1 ||
        request->stage != LLM_TZ_TNB_FFN_STAGE_FULL ||
        !request->m || request->m > LLM_TZ_TNB_MAX_BATCH_ROWS ||
        request->input || request->input_generation ||
        request->intermediate || request->intermediate_generation ||
        request->output || request->output_generation ||
        request->weight_slot || request->weight_cookie ||
        request->reserved[0] || request->reserved[1] ||
        !params[1].memref.buffer || !params[2].memref.buffer)
        return TEE_ERROR_BAD_PARAMETERS;
    input_size = (size_t)request->m * 2048u * sizeof(float);
    output_size = input_size;
    if (params[1].memref.size != input_size ||
        params[2].memref.size != output_size)
        return TEE_ERROR_BAD_PARAMETERS;

    TEE_MemFill(&desc, 0, sizeof(desc));
    desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    desc.flags = LLM_TZ_TENSOR_FLAG_READ;
    desc.type = LLM_TZ_TENSOR_TYPE_F32;
    desc.dims = 2;
    desc.shape[0] = 2048;
    desc.shape[1] = request->m;
    desc.size_bytes = input_size;
    res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &desc, &input);
    if (res)
        goto out;
    TEE_MemMove(input->data, params[1].memref.buffer, input_size);
    request->input = input->handle;
    request->input_generation = input->generation;

    child[0] = params[0];
    res = cmd_tnb_ffn(ctx,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE), child, false);
    if (res)
        goto out;
    res = llm_tz_secure_tensor_lookup(
        &ctx->tensors, request->output, request->output_generation,
        LLM_TZ_TENSOR_FLAG_EXPORT, &output);
    if (res)
        goto out;
    if (output->desc.type != LLM_TZ_TENSOR_TYPE_F32 ||
        output->desc.size_bytes != output_size) {
        res = LLM_TZ_ERR_BAD_SHAPE;
        goto out;
    }
    TEE_MemMove(params[2].memref.buffer, output->data, output_size);
    params[2].memref.size = output_size;

out:
    cmd_tnb_destroy_tensor(ctx, request ? request->output : 0,
                           request ? request->output_generation : 0);
    tnb_destroy_output(&ctx->tensors, input);
    if (request) {
        request->input = 0;
        request->input_generation = 0;
        request->output = 0;
        request->output_generation = 0;
    }
    return res;
}

#ifdef LLM_TZ_SECURE_RAM_TEST
static TEE_Result cmd_tnb_secure_ram_test_begin(
	struct llm_tz_ta_session_ctx *ctx, uint32_t param_types,
	TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE,
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

	if (!ctx || param_types != expected || !params[0].memref.buffer ||
		params[0].memref.size < sizeof(struct llm_tz_secure_ram_test_info))
		return TEE_ERROR_BAD_PARAMETERS;
	params[0].memref.size = sizeof(struct llm_tz_secure_ram_test_info);
	return llm_tz_tnb_core_secure_ram_test_begin(
		&ctx->tnb_core,
		(struct llm_tz_secure_ram_test_info *)params[0].memref.buffer);
}

static TEE_Result cmd_tnb_secure_ram_test_check(
	struct llm_tz_ta_session_ctx *ctx, uint32_t param_types,
	TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE,
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

	if (!ctx || param_types != expected || !params[0].memref.buffer ||
		params[0].memref.size < sizeof(struct llm_tz_secure_ram_test_check))
		return TEE_ERROR_BAD_PARAMETERS;
	params[0].memref.size = sizeof(struct llm_tz_secure_ram_test_check);
	return llm_tz_tnb_core_secure_ram_test_check(
		&ctx->tnb_core,
		(struct llm_tz_secure_ram_test_check *)params[0].memref.buffer);
}

static TEE_Result cmd_tnb_secure_ram_test_end(
	struct llm_tz_ta_session_ctx *ctx, uint32_t param_types)
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

	if (!ctx || param_types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	return llm_tz_tnb_core_secure_ram_test_end(&ctx->tnb_core);
}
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

static TEE_Result cmd_provision_rknpu_measurement(uint32_t param_types, TEE_Param params[4])
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected ||
        params[0].memref.size != sizeof(struct llm_tz_rknpu_measurement_baseline)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_policy_store_write_rknpu_measurement(
        (const struct llm_tz_rknpu_measurement_baseline *)params[0].memref.buffer);
}

static TEE_Result cmd_seal_provisioning(uint32_t param_types)
{
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    return llm_tz_policy_store_seal();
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

static TEE_Result cmd_verify_rknpu_measurement(void *sess_ctx,
                                               uint32_t param_types,
                                               TEE_Param params[4])
{
    struct llm_tz_ta_session_ctx *ctx = (struct llm_tz_ta_session_ctx *)sess_ctx;
    const struct llm_tz_rknpu_measurement *measurement;
    struct llm_tz_rknpu_measurement_baseline baseline;
    size_t i;
    TEE_Result res;
    const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE,
                                             TEE_PARAM_TYPE_NONE);
    if (!ctx || param_types != expected ||
        params[0].memref.size != sizeof(struct llm_tz_rknpu_measurement)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (ctx->policy_active != 1 || ctx->driver_integrity_active != 0) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    measurement = (const struct llm_tz_rknpu_measurement *)params[0].memref.buffer;
    if (measurement->version != LLM_TZ_RKNPU_MEASUREMENT_VERSION ||
        measurement->flags != 0 ||
        measurement->reserved0 != 0 ||
        measurement->driver_version_code == 0 ||
        measurement->text_start == 0 ||
        measurement->text_size == 0) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    for (i = 0; i < sizeof(measurement->reserved) / sizeof(measurement->reserved[0]); i++) {
        if (measurement->reserved[i] != 0) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
    }

    res = llm_tz_policy_store_read_rknpu_measurement(&baseline);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (measurement->driver_version_code != baseline.driver_version_code ||
        measurement->text_size != baseline.text_size ||
        TEE_MemCompare(measurement->text_sha256, baseline.text_sha256,
                       sizeof(measurement->text_sha256)) != 0) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    TEE_MemMove(ctx->driver_session_id, measurement->driver_session_id,
                sizeof(ctx->driver_session_id));
    ctx->driver_integrity_active = 1;
    return TEE_SUCCESS;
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
    ctx->driver_integrity_active = 0;
    TEE_MemFill(ctx->driver_session_id, 0, sizeof(ctx->driver_session_id));
    ctx->auth_failed = 0;
    return TEE_SUCCESS;

fail:
    TEE_MemFill(&ctx->policy, 0, sizeof(ctx->policy));
    TEE_MemFill(ctx->nonce, 0, sizeof(ctx->nonce));
    TEE_MemFill(ctx->session_instance_id, 0, sizeof(ctx->session_instance_id));
    ctx->challenge_pending = 0;
    ctx->policy_active = 0;
    ctx->driver_integrity_active = 0;
    TEE_MemFill(ctx->driver_session_id, 0, sizeof(ctx->driver_session_id));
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
    (void)llm_tz_tnb_abort(&ctx->tnb);
    llm_tz_secure_tensor_reset(&ctx->tensors);
    TEE_MemFill(&ctx->policy, 0, sizeof(ctx->policy));
    TEE_MemFill(ctx->driver_session_id, 0, sizeof(ctx->driver_session_id));
    TEE_MemFill(ctx->nonce, 0, sizeof(ctx->nonce));
    TEE_MemFill(ctx->session_instance_id, 0, sizeof(ctx->session_instance_id));
    ctx->challenge_pending = 0;
    ctx->policy_active = 0;
    ctx->driver_integrity_active = 0;
    ctx->auth_failed = 0;
    return TEE_SUCCESS;
}

TEE_Result TA_InvokeCommandEntryPoint(void *sess_ctx,
                                      uint32_t cmd_id,
                                      uint32_t param_types,
                                      TEE_Param params[4])
{
    if (cmd_is_provisioning(cmd_id) &&
        llm_tz_policy_store_is_sealed() == TEE_SUCCESS) {
        return LLM_TZ_ERR_BAD_STATE;
    }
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
    case LLM_TZ_CMD_PROVISION_RKNPU_MEASUREMENT:
        return cmd_provision_rknpu_measurement(param_types, params);
    case LLM_TZ_CMD_SEAL_PROVISIONING:
        return cmd_seal_provisioning(param_types);
    case LLM_TZ_CMD_VERIFY_POLICY_BINDING:
        return cmd_verify_policy_binding(param_types, params);
    case LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN:
        return cmd_open_policy_session_begin(sess_ctx, param_types, params);
    case LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH:
        return cmd_open_policy_session_finish(sess_ctx, param_types, params);
    case LLM_TZ_CMD_CLOSE_POLICY_SESSION:
        return cmd_close_policy_session(sess_ctx, param_types, params);
    case LLM_TZ_CMD_VERIFY_RKNPU_MEASUREMENT:
        return cmd_verify_rknpu_measurement(sess_ctx, param_types, params);
    case LLM_TZ_CMD_TNB_GET_CAPS:
        return llm_tz_tnb_get_caps(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tnb,
            param_types, params);
    case LLM_TZ_CMD_TNB_SELFTEST:
        return llm_tz_tnb_selftest(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tnb,
            param_types, params);
    case LLM_TZ_CMD_TNB_TENSOR_CREATE:
        return llm_tz_secure_tensor_create(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tensors,
            param_types, params);
    case LLM_TZ_CMD_TNB_TENSOR_IMPORT:
        return llm_tz_secure_tensor_import(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tensors,
            param_types, params);
    case LLM_TZ_CMD_TNB_TENSOR_EXPORT:
        return llm_tz_secure_tensor_export(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tensors,
            param_types, params);
    case LLM_TZ_CMD_TNB_TENSOR_DESTROY:
        return llm_tz_secure_tensor_destroy(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tensors,
            param_types, params);
    case LLM_TZ_CMD_TNB_TENSOR_GET_INFO:
        return llm_tz_secure_tensor_get_info(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tensors,
            param_types, params);
    case LLM_TZ_CMD_TNB_MATMUL: {
        struct llm_tz_ta_session_ctx *ctx = sess_ctx;
        const struct llm_tz_tnb_matmul_request *request = params[0].memref.buffer;
        struct llm_tz_secure_tensor *input = NULL;
        struct llm_tz_secure_tensor *output = NULL;
        struct llm_tz_tensor_desc desc;
        struct tnb_ta_matmul_request tnb_request;
        struct tnb_ta_matmul_slot_request tnb_slot_request;
        struct tnb_ta_failure child_report;
        struct llm_tz_tnb_failure *failure = params[3].memref.buffer;
        int8_t *quantized = NULL;
        const void *npu_input = NULL;
        size_t npu_input_size = 0;
        size_t input_row_size = 0;
        size_t output_row_size = 0;
        size_t batch_rows = 0;
        float input_scale = 1.0f;
        uint32_t chain_flags = 0;
        uint32_t profile = 0;
        bool slot_mode = false;
        bool direct_core = false;
        uint64_t cmd_start_us = 0;
        uint64_t quantize_start_us = 0;
        TEE_Result res;

        if (param_types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                           TEE_PARAM_TYPE_MEMREF_INPUT,
                                           TEE_PARAM_TYPE_VALUE_OUTPUT,
                                           TEE_PARAM_TYPE_MEMREF_OUTPUT))
            return TEE_ERROR_BAD_PARAMETERS;
        if (!request || params[0].memref.size != sizeof(*request) ||
            request->version != 1 ||
            request->flags & ~(TNB_TA_MATMUL_FLAGS_MASK |
                               LLM_TZ_TNB_MATMUL_FLAG_DIRECT_CORE) ||
            request->reserved || request->weight_slot >
                TNB_TA_FFN_WEIGHT_SLOT_COUNT ||
            ((!request->weight_slot) != (!request->weight_cookie)) ||
            params[1].memref.buffer == NULL ||
            params[1].memref.size == 0 || !failure ||
            params[3].memref.size < sizeof(*failure)) {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        TEE_MemFill(failure, 0, sizeof(*failure));
        params[3].memref.size = sizeof(*failure);
        profile = request->profile != 0;
        slot_mode = request->weight_slot != 0;
        direct_core = (request->flags &
                       LLM_TZ_TNB_MATMUL_FLAG_DIRECT_CORE) != 0;
        if (direct_core && !slot_mode)
            return TEE_ERROR_BAD_PARAMETERS;
        chain_flags = request->flags & TNB_TA_MATMUL_CHAIN_FLAGS;
        if (chain_flags && (chain_flags & (chain_flags - 1)))
            return TEE_ERROR_BAD_PARAMETERS;
        if (profile) {
            if (direct_core)
                g_profile_tnb_direct_projection_calls++;
            else
                g_profile_tnb_matmul_calls++;
            cmd_start_us = ta_time_us();
        }
        res = llm_tz_secure_tensor_lookup(&ctx->tensors,
                                          request->input,
                                          request->input_generation,
                                          LLM_TZ_TENSOR_FLAG_READ, &input);
        if (res != TEE_SUCCESS) {
            return res;
        }
        TEE_MemFill(&desc, 0, sizeof(desc));
        desc.version = LLM_TZ_TENSOR_DESC_VERSION;
        desc.flags = LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_WRITE;
        if (request->flags & TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT)
            desc.flags |= LLM_TZ_TENSOR_FLAG_EXPORT;
        desc.type = LLM_TZ_TENSOR_TYPE_I32;
        desc.dims = 2;
        if (request->template_id == TNB_TA_TEMPLATE_LINEAR_2048X6144) {
            if ((input->desc.type != LLM_TZ_TENSOR_TYPE_I8 &&
                 input->desc.type != LLM_TZ_TENSOR_TYPE_F32) ||
                params[1].memref.size != 12582912)
                return LLM_TZ_ERR_BAD_SHAPE;
            input_row_size = input->desc.type == LLM_TZ_TENSOR_TYPE_F32 ? 8192 : 2048;
            output_row_size = 24576;
            desc.shape[0] = 6144;
        } else if (request->template_id == TNB_TA_TEMPLATE_LINEAR_6144X2048) {
            if ((input->desc.type != LLM_TZ_TENSOR_TYPE_I8 &&
                 input->desc.type != LLM_TZ_TENSOR_TYPE_F32) ||
                params[1].memref.size != 12582912)
                return LLM_TZ_ERR_BAD_SHAPE;
            input_row_size = input->desc.type == LLM_TZ_TENSOR_TYPE_F32 ? 24576 : 6144;
            output_row_size = 8192;
            desc.shape[0] = 2048;
        } else {
            return TEE_ERROR_BAD_PARAMETERS;
        }
        if (input->desc.size_bytes % input_row_size != 0)
            return LLM_TZ_ERR_BAD_SHAPE;
        batch_rows = input->desc.size_bytes / input_row_size;
        if (batch_rows == 0 || batch_rows > LLM_TZ_TNB_MAX_BATCH_ROWS)
            return LLM_TZ_ERR_BAD_SHAPE;
        desc.shape[1] = batch_rows;
        desc.size_bytes = batch_rows * output_row_size;
        res = llm_tz_secure_tensor_create_internal(&ctx->tensors, &desc, &output);
        if (res != TEE_SUCCESS)
            return res;
        if (input->desc.type == LLM_TZ_TENSOR_TYPE_F32) {
            size_t elements = input->desc.size_bytes / sizeof(float);
            size_t row_elements = elements / batch_rows;
            const float *source = input->data;
            size_t row;

            if (profile)
                quantize_start_us = ta_time_us();
            quantized = TEE_Malloc(elements, TEE_MALLOC_FILL_ZERO);
            if (!quantized) {
                res = TEE_ERROR_OUT_OF_MEMORY;
                goto matmul_fail;
            }
            for (row = 0; row < batch_rows; ++row) {
                size_t begin = row * row_elements;
                size_t end = begin + row_elements;
                size_t i;
                float amax = 0.0f;

                for (i = begin; i < end; ++i) {
                    float value = source[i] < 0.0f ? -source[i] : source[i];
                    if (value > amax)
                        amax = value;
                }
                input_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
                output->row_scales[row] = input_scale;
                for (i = begin; i < end; ++i) {
                    float value = source[i] * (1.0f / input_scale);
                    value += value >= 0.0f ? 0.5f : -0.5f;
                    if (value > 127.0f)
                        value = 127.0f;
                    if (value < -128.0f)
                        value = -128.0f;
                    quantized[i] = (int8_t)value;
                }
            }
            output->row_scale_count = batch_rows;
            npu_input = quantized;
            npu_input_size = elements;
            if (profile)
                g_profile_tnb_matmul_quantize_us += ta_time_us() - quantize_start_us;
        } else {
            npu_input = input->data;
            npu_input_size = input->desc.size_bytes;
        }
        output->scale = input_scale;
        {
            size_t row;
            TEE_Param tnb_params[4] = { 0 };
            TEE_MemFill(&tnb_request, 0, sizeof(tnb_request));
            TEE_MemFill(&tnb_slot_request, 0, sizeof(tnb_slot_request));
            tnb_request.version = 1;
            tnb_request.template_id = request->template_id;
            tnb_slot_request.version = 1;
            tnb_slot_request.template_id = request->template_id;
            if (slot_mode) {
                tnb_slot_request.weight_slot = request->weight_slot - 1;
                tnb_slot_request.weight_cookie = request->weight_cookie;
                tnb_params[0].memref.buffer = &tnb_slot_request;
                tnb_params[0].memref.size = sizeof(tnb_slot_request);
            } else {
                ctx->tnb_weight_cookie++;
                if (!ctx->tnb_weight_cookie)
                    ctx->tnb_weight_cookie++;
                tnb_request.weight_cookie = ctx->tnb_weight_cookie;
                tnb_params[0].memref.buffer = &tnb_request;
                tnb_params[0].memref.size = sizeof(tnb_request);
                tnb_params[2].memref.buffer = params[1].memref.buffer;
                tnb_params[2].memref.size = params[1].memref.size;
            }
            for (row = 0; row < batch_rows; ++row) {
                struct tnb_ta_failure *child_failure = NULL;
                uint32_t child_flags = request->flags &
                    TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT;
                uint64_t child_start_us = 0;

                if (chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_BEGIN)
                    child_flags |= row == 0 ?
                        TNB_TA_MATMUL_FLAG_CHAIN_BEGIN :
                        TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE;
                else if (chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE)
                    child_flags |= TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE;
                else if (chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_END)
                    child_flags |= row + 1 == batch_rows ?
                        TNB_TA_MATMUL_FLAG_CHAIN_END :
                        TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE;
                tnb_request.flags = child_flags;
                tnb_slot_request.flags = child_flags;
                tnb_params[1].memref.buffer =
                    (uint8_t *)npu_input + row * (npu_input_size / batch_rows);
                tnb_params[1].memref.size = npu_input_size / batch_rows;
                if (slot_mode) {
                    tnb_params[2].memref.buffer =
                        (uint8_t *)output->data + row * output_row_size;
                    tnb_params[2].memref.size = output_row_size;
                    TEE_MemFill(&child_report, 0, sizeof(child_report));
                    tnb_params[3].memref.buffer = &child_report;
                    tnb_params[3].memref.size = sizeof(child_report);
                } else {
                    tnb_params[3].memref.buffer =
                        (uint8_t *)output->data + row * output_row_size;
                    tnb_params[3].memref.size = output_row_size;
                }
                if (profile && !direct_core) {
                    g_profile_tnb_matmul_child_calls++;
                    child_start_us = ta_time_us();
                }
                if (direct_core) {
                    size_t direct_output_size = output_row_size;

                    res = llm_tz_tnb_core_matmul_slot(
                        &ctx->tnb_core, request->template_id, child_flags,
                        request->weight_slot - 1, request->weight_cookie,
                        tnb_params[1].memref.buffer,
                        tnb_params[1].memref.size,
                        tnb_params[2].memref.buffer, &direct_output_size,
                        &child_report);
                    tnb_params[2].memref.size = direct_output_size;
                    child_failure = &child_report;
                } else if (slot_mode) {
                    res = llm_tz_tnb_matmul_slot(&ctx->tnb,
                        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                        TEE_PARAM_TYPE_MEMREF_INPUT,
                                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                                        TEE_PARAM_TYPE_MEMREF_OUTPUT),
                        tnb_params);
                    child_failure = &child_report;
                } else {
                    res = llm_tz_tnb_matmul(&ctx->tnb,
                        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                                        TEE_PARAM_TYPE_MEMREF_INPUT,
                                        TEE_PARAM_TYPE_MEMREF_INPUT,
                                        TEE_PARAM_TYPE_MEMREF_OUTPUT),
                        tnb_params);
                    child_failure = (struct tnb_ta_failure *)
                        tnb_params[3].memref.buffer;
                }
                if (profile && !direct_core)
                    g_profile_tnb_matmul_child_us += ta_time_us() - child_start_us;
                if (res != TEE_SUCCESS) {
                    if (child_failure->version == TNB_TA_FAILURE_VERSION) {
                        size_t core;

                        failure->version = LLM_TZ_TNB_FAILURE_VERSION;
                        failure->row = row;
                        failure->phase = child_failure->phase;
                        failure->result = child_failure->result;
                        failure->state = child_failure->state;
                        failure->stage = child_failure->stage;
                        failure->fault = child_failure->fault;
                        failure->npu_status = child_failure->npu_status;
                        failure->npu_raw_status =
                            child_failure->npu_raw_status;
                        TEE_MemMove(failure->iommu_status,
                                    child_failure->iommu_status,
                                    sizeof(failure->iommu_status));
                        TEE_MemMove(&failure->last_success,
                                    &child_failure->last_success,
                                    sizeof(failure->last_success));
                        TEE_MemMove(&failure->failure,
                                    &child_failure->failure,
                                    sizeof(failure->failure));
                        for (core = 0;
                             core < LLM_TZ_TNB_FAILURE_CORE_COUNT; core++) {
                            failure->core_int_status[core] =
                                child_failure->core_int_status[core];
                            failure->core_int_raw_status[core] =
                                child_failure->core_int_raw_status[core];
                            failure->core_task_status[core] =
                                child_failure->core_task_status[core];
                            failure->core_data_addr[core] =
                                child_failure->core_data_addr[core];
                        }
                    }
                    EMSG("TNB matmul template=%" PRIu32
                         " row=%zu/%zu flags=%#" PRIx32
                         " failed: %#" PRIx32,
                         request->template_id, row, batch_rows,
                         child_flags, res);
                    break;
                }
            }
        }
        if (res != TEE_SUCCESS) {
matmul_fail:
            if (direct_core)
                (void)llm_tz_tnb_core_abort(&ctx->tnb_core);
            (void)llm_tz_tnb_abort(&ctx->tnb);
            if (quantized) {
                TEE_MemFill(quantized, 0, npu_input_size);
                TEE_Free(quantized);
                quantized = NULL;
            }
            TEE_Param destroy[4] = { 0 };
            destroy[0].value.a = output->handle;
            destroy[0].value.b = output->generation;
            (void)llm_tz_secure_tensor_destroy(&ctx->tensors,
                                               TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                                                               TEE_PARAM_TYPE_NONE,
                                                               TEE_PARAM_TYPE_NONE,
                                                               TEE_PARAM_TYPE_NONE),
                                               destroy);
            return res;
        }
        if (quantized) {
            TEE_MemFill(quantized, 0, npu_input_size);
            TEE_Free(quantized);
        }
        params[2].value.a = output->handle;
        params[2].value.b = output->generation;
        if (profile && !direct_core)
            g_profile_tnb_matmul_total_us += ta_time_us() - cmd_start_us;
        return TEE_SUCCESS;
    }
    case LLM_TZ_CMD_TNB_RECOVER_SWIGLU:
        return cmd_tnb_recover_swiglu(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types, params, 0);
    case LLM_TZ_CMD_TNB_RECOVER_DOWN:
        return cmd_tnb_recover_down(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types, params, 0);
    case LLM_TZ_CMD_TNB_ABORT:
    {
        struct llm_tz_ta_session_ctx *ctx = sess_ctx;
        TEE_Result direct_res = TEE_SUCCESS;
        TEE_Result child_res = TEE_SUCCESS;

        if (param_types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
                                           TEE_PARAM_TYPE_NONE,
                                           TEE_PARAM_TYPE_NONE,
                                           TEE_PARAM_TYPE_NONE))
            return TEE_ERROR_BAD_PARAMETERS;
        direct_res = llm_tz_tnb_core_abort(&ctx->tnb_core);
        child_res = llm_tz_tnb_abort(&ctx->tnb);
        return direct_res ? direct_res : child_res;
    }
    case LLM_TZ_CMD_TNB_DIAG_SINGLE_LINEAR:
        return llm_tz_tnb_diag_single_linear(
            &((struct llm_tz_ta_session_ctx *)sess_ctx)->tnb,
            param_types, params);
    case LLM_TZ_CMD_TNB_GET_PROFILE:
    {
        struct llm_tz_ta_session_ctx *ctx = sess_ctx;
        const uint32_t expected =
            TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
                            TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
                            TEE_PARAM_TYPE_NONE);

        if (param_types != expected || !params[0].memref.buffer ||
            params[0].memref.size < sizeof(struct tnb_ta_profile))
            return TEE_ERROR_BAD_PARAMETERS;
        if (llm_tz_tnb_core_is_open(&ctx->tnb_core)) {
            TEE_Result res = llm_tz_tnb_core_get_profile(
                &ctx->tnb_core, params[0].memref.buffer);

            if (!res)
                params[0].memref.size = sizeof(struct tnb_ta_profile);
            return res;
        }
        return llm_tz_tnb_get_profile(&ctx->tnb, param_types, params);
    }
    case LLM_TZ_CMD_TNB_FFN:
        return cmd_tnb_ffn(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types, params, false);
    case LLM_TZ_CMD_TNB_FFN_IO:
        return cmd_tnb_ffn_io(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types, params);
#ifdef LLM_TZ_SECURE_RAM_TEST
    case LLM_TZ_CMD_TNB_SECURE_RAM_TEST_BEGIN:
        return cmd_tnb_secure_ram_test_begin(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types, params);
    case LLM_TZ_CMD_TNB_SECURE_RAM_TEST_CHECK:
        return cmd_tnb_secure_ram_test_check(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types, params);
    case LLM_TZ_CMD_TNB_SECURE_RAM_TEST_END:
        return cmd_tnb_secure_ram_test_end(
            (struct llm_tz_ta_session_ctx *)sess_ctx,
            param_types);
#endif
    default:
        return TEE_ERROR_NOT_SUPPORTED;
    }
}
