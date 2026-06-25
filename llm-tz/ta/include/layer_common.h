#ifndef LLM_TZ_LAYER_COMMON_H
#define LLM_TZ_LAYER_COMMON_H

#include <stdint.h>

#include "ta_uuid.h"

#define LLM_TZ_CMD_PROVISION_BEGIN  0
#define LLM_TZ_CMD_PROVISION_WRITE  1
#define LLM_TZ_CMD_PROVISION_COMMIT 2
#define LLM_TZ_CMD_GET_INFO         3
#define LLM_TZ_CMD_MATMUL           4
#define LLM_TZ_CMD_PROVISION_FFN_BEGIN  5
#define LLM_TZ_CMD_PROVISION_FFN_WRITE  6
#define LLM_TZ_CMD_PROVISION_FFN_COMMIT 7
#define LLM_TZ_CMD_GET_FFN_INFO         8
#define LLM_TZ_CMD_RESTORE_SWIGLU       9
#define LLM_TZ_CMD_RESTORE_DOWN         10
#define LLM_TZ_CMD_PROVISION_FFN_FM_BEGIN  11
#define LLM_TZ_CMD_PROVISION_FFN_FM_WRITE  12
#define LLM_TZ_CMD_PROVISION_FFN_FM_COMMIT 13
#define LLM_TZ_CMD_PROVISION_ACT_PERM_BEGIN   14
#define LLM_TZ_CMD_PROVISION_ACT_PERM_WRITE   15
#define LLM_TZ_CMD_PROVISION_ACT_PERM_COMMIT  16
#define LLM_TZ_CMD_GET_ACT_PERM_INFO          17
#define LLM_TZ_CMD_ACT_INVERSE_CHANNELS       18
#define LLM_TZ_CMD_ACT_FORWARD_CHANNEL_PERM   19
#define LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_BEGIN   20
#define LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_WRITE   21
#define LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_COMMIT  22
#define LLM_TZ_CMD_GET_ACT_GROUP_PERM_INFO          23
#define LLM_TZ_CMD_ACT_FORWARD_GROUPS               24
#define LLM_TZ_CMD_PROVISION_POLICY_BINDING         25
#define LLM_TZ_CMD_VERIFY_POLICY_BINDING            26
#define LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN        27
#define LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH       28
#define LLM_TZ_CMD_CLOSE_POLICY_SESSION             29
#define LLM_TZ_CMD_PROVISION_RUNNER_AUTH_KEY        30
#define LLM_TZ_CMD_PROVISION_RKNPU_MEASUREMENT      31
#define LLM_TZ_CMD_VERIFY_RKNPU_MEASUREMENT         32
#define LLM_TZ_CMD_GET_FFN_PROFILE                  33
#define LLM_TZ_CMD_SEAL_PROVISIONING                34
#define LLM_TZ_CMD_PRELOAD_FFN_FM_SHAPES            35

#define LLM_TZ_META_VERSION 1
#define LLM_TZ_FFN_META_VERSION 2
#define LLM_TZ_ACT_PERM_META_VERSION 1
#define LLM_TZ_ACT_GROUP_PERM_META_VERSION 1
#define LLM_TZ_TENSOR_NAME_MAX 96
#define LLM_TZ_POLICY_ID_MAX 128
#define LLM_TZ_SHA256_SIZE 32
#define LLM_TZ_POLICY_SESSION_NONCE_SIZE 32
#define LLM_TZ_POLICY_SESSION_INSTANCE_SIZE 16
#define LLM_TZ_RUNNER_AUTH_KEY_SIZE 32
#define LLM_TZ_RUNNER_AUTH_MAC_SIZE 32
#define LLM_TZ_RUNNER_AUTH_DOMAIN_SIZE 16
#define LLM_TZ_RUNNER_AUTH_VERSION 1
#define LLM_TZ_RUNNER_AUTH_KEY_ID 1
#define LLM_TZ_RKNPU_MEASUREMENT_VERSION 1
#define LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE 32
#define LLM_TZ_FFN_TENSOR_COUNT 3
#define LLM_TZ_MAX_FFN_BLOCKS 48
#define LLM_TZ_MAX_ACT_PERM_BLOCKS 48
#define LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS 48
#define LLM_TZ_ACT_PERM_MODE_RANDOM 1
#define LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO 1
#define LLM_TZ_ACT_GROUP_PERM_MODE_RANDOM 1
#define LLM_TZ_ACT_GROUP_PERM_LOCATION_ATTN_OUT_BEFORE_WO 1
#define LLM_TZ_FFN_FACTOR_MODE_LOW_RANK 0
#define LLM_TZ_FFN_FACTOR_MODE_FM       1
#define LLM_TZ_FFN_FM_MAX_SHAPES        4
#define LLM_TZ_FFN_FM_MAX_TERMS         4

#define LLM_TZ_OBJECT_META   "llm_tz_protected_layer_0.meta"
#define LLM_TZ_OBJECT_WEIGHT "llm_tz_protected_layer_0.weight"

#define LLM_TZ_ERR_NOT_PROVISIONED  0xffff0001
#define LLM_TZ_ERR_BAD_SHAPE        0xffff0002
#define LLM_TZ_ERR_BAD_STATE        0xffff0003
#define LLM_TZ_ERR_BAD_FORMAT       0xffff0004

struct llm_tz_layer_meta {
    uint32_t version;
    uint32_t rows;
    uint32_t cols;
    uint32_t row_size_bytes;
    uint64_t data_size_bytes;
    char tensor_name[LLM_TZ_TENSOR_NAME_MAX];
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
    uint32_t provisioned;
};

struct llm_tz_ffn_fm_recipe_term {
    uint32_t a_index;
    uint32_t b_index;
    float alpha;
};

struct llm_tz_ffn_tensor_meta {
    char tensor_name[LLM_TZ_TENSOR_NAME_MAX];
    uint32_t k;
    uint32_t n;
    uint32_t rank;
    uint64_t a_offset;
    uint64_t a_bytes;
    uint64_t b_offset;
    uint64_t b_bytes;
    uint32_t factor_mode;
    uint32_t fm_shape_class;
    uint32_t fm_terms;
    uint64_t recipe_offset;
    uint64_t recipe_bytes;
    struct llm_tz_ffn_fm_recipe_term fm_recipe[LLM_TZ_FFN_FM_MAX_TERMS];
};

struct llm_tz_ffn_meta {
    uint32_t version;
    uint32_t block_index;
    uint32_t rank;
    uint32_t provisioned;
    uint64_t data_size_bytes;
    char swiglu_node[LLM_TZ_TENSOR_NAME_MAX];
    struct llm_tz_ffn_tensor_meta tensors[LLM_TZ_FFN_TENSOR_COUNT];
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
};

struct llm_tz_ffn_fm_shape_meta {
    uint32_t shape_class;
    uint32_t k;
    uint32_t n;
    uint32_t rank;
    uint32_t count;
    uint64_t a_offset;
    uint64_t a_bytes;
    uint64_t b_offset;
    uint64_t b_bytes;
};

struct llm_tz_ffn_fm_meta {
    uint32_t version;
    uint32_t rank;
    uint32_t provisioned;
    uint32_t n_shape_classes;
    uint64_t data_size_bytes;
    struct llm_tz_ffn_fm_shape_meta shapes[LLM_TZ_FFN_FM_MAX_SHAPES];
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
};

struct llm_tz_ffn_profile {
    uint64_t fm_calls;
    uint64_t fm_load_shape_us;
    uint64_t fm_alloc_tmp_us;
    uint64_t fm_copy_public_us;
    uint64_t fm_xa_us;
    uint64_t fm_tmpb_us;
    uint64_t swiglu_calls;
    uint64_t swiglu_alloc_us;
    uint64_t swiglu_silu_us;
    uint64_t cmd_swiglu_calls;
    uint64_t cmd_swiglu_total_us;
    uint64_t cmd_swiglu_read_meta_us;
    uint64_t cmd_down_calls;
    uint64_t cmd_down_total_us;
    uint64_t cmd_down_read_meta_us;
};

struct llm_tz_act_perm_meta {
    uint32_t version;
    uint32_t block_index;
    uint32_t location_id;
    uint32_t channels;
    uint32_t max_runtime_tokens;
    uint32_t mode;
    uint32_t provisioned;
    uint32_t reserved;
    uint64_t data_size_bytes;
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
};

struct llm_tz_act_group_perm_meta {
    uint32_t version;
    uint32_t block_index;
    uint32_t location_id;
    uint32_t channels;
    uint32_t group_size;
    uint32_t n_groups;
    uint32_t max_runtime_tokens;
    uint32_t mode;
    uint32_t provisioned;
    uint32_t reserved;
    uint64_t data_size_bytes;
    char weight_tensor[LLM_TZ_TENSOR_NAME_MAX];
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
};

struct llm_tz_policy_binding {
    uint32_t version;
    uint32_t reserved;
    char policy_id[LLM_TZ_POLICY_ID_MAX];
    uint8_t public_model_sha256[LLM_TZ_SHA256_SIZE];
    uint8_t runtime_meta_sha256[LLM_TZ_SHA256_SIZE];
};

struct llm_tz_policy_session_challenge {
    uint32_t version;
    uint32_t key_id;
    uint8_t nonce[LLM_TZ_POLICY_SESSION_NONCE_SIZE];
    uint8_t session_instance_id[LLM_TZ_POLICY_SESSION_INSTANCE_SIZE];
    char policy_id[LLM_TZ_POLICY_ID_MAX];
};

struct llm_tz_policy_session_finish {
    uint32_t version;
    uint32_t key_id;
    uint8_t mac[LLM_TZ_RUNNER_AUTH_MAC_SIZE];
};

struct llm_tz_runner_auth_key {
    uint32_t version;
    uint32_t key_id;
    uint8_t key[LLM_TZ_RUNNER_AUTH_KEY_SIZE];
};

struct llm_tz_policy_auth_message {
    uint8_t domain[LLM_TZ_RUNNER_AUTH_DOMAIN_SIZE];
    uint8_t ta_uuid[16];
    uint32_t version;
    uint32_t key_id;
    char policy_id[LLM_TZ_POLICY_ID_MAX];
    uint8_t public_model_sha256[LLM_TZ_SHA256_SIZE];
    uint8_t runtime_meta_sha256[LLM_TZ_SHA256_SIZE];
    uint8_t session_instance_id[LLM_TZ_POLICY_SESSION_INSTANCE_SIZE];
    uint8_t nonce[LLM_TZ_POLICY_SESSION_NONCE_SIZE];
};

struct llm_tz_rknpu_measurement {
    uint32_t version;
    uint32_t flags;
    uint8_t driver_session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE];
    uint32_t driver_version_code;
    uint32_t reserved0;
    uint64_t text_start;
    uint64_t text_size;
    uint8_t text_sha256[LLM_TZ_SHA256_SIZE];
    uint32_t reserved[8];
};

struct llm_tz_rknpu_measurement_baseline {
    uint32_t version;
    uint32_t flags;
    uint32_t driver_version_code;
    uint32_t reserved0;
    uint64_t text_size;
    uint8_t text_sha256[LLM_TZ_SHA256_SIZE];
    uint32_t reserved[8];
};

#endif
