#ifndef LLM_TZ_LAYER_COMMON_H
#define LLM_TZ_LAYER_COMMON_H

#include <stdint.h>

#include "ta_uuid.h"
#include "../../common/tnb_trace.h"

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
/* Command IDs 31 and 32 are reserved. */
#define LLM_TZ_CMD_GET_FFN_PROFILE                  33
/* Command ID 34 is reserved. */
#define LLM_TZ_CMD_PRELOAD_FFN_FM_SHAPES            35
#define LLM_TZ_CMD_TNB_GET_CAPS                      36
#define LLM_TZ_CMD_TNB_SELFTEST                      37
#define LLM_TZ_CMD_TNB_TENSOR_CREATE                 38
#define LLM_TZ_CMD_TNB_TENSOR_IMPORT                 39
#define LLM_TZ_CMD_TNB_TENSOR_EXPORT                 40
#define LLM_TZ_CMD_TNB_TENSOR_DESTROY                41
#define LLM_TZ_CMD_TNB_TENSOR_GET_INFO               42
#define LLM_TZ_CMD_TNB_MATMUL                        43
#define LLM_TZ_CMD_TNB_RECOVER_SWIGLU                44
#define LLM_TZ_CMD_TNB_RECOVER_DOWN                   45
#define LLM_TZ_CMD_TNB_ABORT                          46
#define LLM_TZ_CMD_TNB_DIAG_SINGLE_LINEAR             47
#define LLM_TZ_CMD_TNB_GET_PROFILE                    48
#define LLM_TZ_CMD_TNB_FFN                            49
#define LLM_TZ_CMD_TNB_FFN_IO                         50
#define LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_BEGIN        51
#define LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_WRITE        52
#define LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_COMMIT       53
#define LLM_TZ_CMD_GET_ACT_ORTHMIX_INFO               54
#define LLM_TZ_CMD_ACT_FORWARD_ORTHMIX                55
#define LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_RUNTIME_META 56
#define LLM_TZ_CMD_PREPARE_ACT_ORTHMIX_SESSION        57
#define LLM_TZ_CMD_TNB_GENERIC_CHECK                 63
#define LLM_TZ_CMD_TNB_GENERIC_PAIR_CHECK            64

#define LLM_TZ_CMD_TNB_SECURE_RAM_TEST_BEGIN          60
#define LLM_TZ_CMD_TNB_SECURE_RAM_TEST_CHECK         61
#define LLM_TZ_CMD_TNB_SECURE_RAM_TEST_END           62

#define LLM_TZ_SECURE_RAM_TEST_VERSION 1
#define LLM_TZ_SECURE_RAM_TEST_PAGE_SIZE 4096u
#define LLM_TZ_SECURE_RAM_TEST_PATTERN_SIZE 32u

/* Must remain byte-compatible with pta_tnb_secure_ram_test_{info,check}. */
struct llm_tz_secure_ram_test_info {
    uint32_t version;
    uint32_t page_size;
    uint64_t physical_address;
    uint64_t token;
    uint8_t pattern[LLM_TZ_SECURE_RAM_TEST_PATTERN_SIZE];
};

struct llm_tz_secure_ram_test_check {
    uint32_t version;
    uint32_t active;
    uint32_t unchanged;
    uint32_t changed_bytes;
};

#define LLM_TZ_META_VERSION 1
#define LLM_TZ_FFN_META_VERSION 2
#define LLM_TZ_ACT_PERM_META_VERSION 1
#define LLM_TZ_ACT_GROUP_PERM_META_VERSION 1
#define LLM_TZ_ACT_ORTHMIX_META_VERSION 2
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
#define LLM_TZ_RKNPU_UAPI_VERSION 1
#define LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE 32
#define LLM_TZ_FFN_TENSOR_COUNT 3
#define LLM_TZ_MAX_FFN_BLOCKS 48
#define LLM_TZ_MAX_ACT_PERM_BLOCKS 48
#define LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS 48
#define LLM_TZ_ACT_PERM_MODE_RANDOM 1
#define LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO 1
#define LLM_TZ_ACT_GROUP_PERM_MODE_RANDOM 1
#define LLM_TZ_ACT_GROUP_PERM_LOCATION_ATTN_OUT_BEFORE_WO 1
#define LLM_TZ_ACT_ORTHMIX_MODE_GROUP_ORTHOGONAL_MIX 1
#define LLM_TZ_ACT_ORTHMIX_LOCATION_ATTN_OUT_BEFORE_WO 1
#define LLM_TZ_ACT_ORTHMIX_ROTATION_DTYPE_FP32 1
#define LLM_TZ_ACT_ORTHMIX_MATRIX_LAYOUT_ROW_MAJOR 1
#define LLM_TZ_ACT_ORTHMIX_RUNTIME_META_MAX_BYTES (64u * 1024u)
#define LLM_TZ_ACT_ORTHMIX_GROUP_SIZE 32u
#define LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_1_7B 2048u
#define LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_4B 4096u
static inline int llm_tz_orthmix_channels(uint64_t channels)
{
    return channels && channels <= 4096u && channels % 32u == 0;
}

struct llm_tz_act_orthmix_runtime_meta {
    uint32_t version;
    uint32_t generation;
    uint32_t n_blocks;
    uint32_t reserved;
    uint8_t policy_model_hash[LLM_TZ_SHA256_SIZE];
    uint8_t runtime_meta_sha256[LLM_TZ_SHA256_SIZE];
    uint8_t policy_binding[LLM_TZ_SHA256_SIZE];
    uint8_t bundle_sha256[3][LLM_TZ_SHA256_SIZE];
    uint32_t block_index[3];
};
#ifdef __cplusplus
static_assert(sizeof(struct llm_tz_act_orthmix_runtime_meta) == 220,
              "llm_tz_act_orthmix_runtime_meta ABI changed");
#else
_Static_assert(sizeof(struct llm_tz_act_orthmix_runtime_meta) == 220,
               "llm_tz_act_orthmix_runtime_meta ABI changed");
#endif

#define LLM_TZ_FFN_FACTOR_MODE_LOW_RANK 0
#define LLM_TZ_FFN_FACTOR_MODE_FM       1
#define LLM_TZ_FFN_FACTOR_MODE_ORIGINAL 2
#define LLM_TZ_FFN_FM_MAX_SHAPES        4
#define LLM_TZ_FFN_FM_MAX_TERMS         4

#define LLM_TZ_OBJECT_META   "llm_tz_protected_layer_0.meta"
#define LLM_TZ_OBJECT_WEIGHT "llm_tz_protected_layer_0.weight"

#define LLM_TZ_ERR_NOT_PROVISIONED  0xffff0001
#define LLM_TZ_ERR_BAD_SHAPE        0xffff0002
#define LLM_TZ_ERR_BAD_STATE        0xffff0003
#define LLM_TZ_ERR_BAD_FORMAT       0xffff0004
#define LLM_TZ_ERR_BAD_HANDLE       0xffff0005

#define LLM_TZ_TENSOR_DESC_VERSION 1
#define LLM_TZ_TENSOR_MAX_DIMS 4
#define LLM_TZ_TENSOR_FLAG_READ   (1u << 0)
#define LLM_TZ_TENSOR_FLAG_WRITE  (1u << 1)
#define LLM_TZ_TENSOR_FLAG_EXPORT (1u << 2)
#define LLM_TZ_TENSOR_FLAGS_MASK \
    (LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_WRITE | \
     LLM_TZ_TENSOR_FLAG_EXPORT)

#define LLM_TZ_TENSOR_TYPE_U8  1
#define LLM_TZ_TENSOR_TYPE_I8  2
#define LLM_TZ_TENSOR_TYPE_I32 3
#define LLM_TZ_TENSOR_TYPE_F32 4
#define LLM_TZ_SECURE_TENSOR_MAX_BYTES (256u * 1024u)

typedef uint32_t llm_tz_tensor_handle;

struct llm_tz_tensor_desc {
    uint32_t version;
    uint32_t flags;
    uint32_t type;
    uint32_t dims;
    uint32_t shape[LLM_TZ_TENSOR_MAX_DIMS];
    uint64_t size_bytes;
    uint32_t reserved[4];
};

struct llm_tz_tensor_info {
    struct llm_tz_tensor_desc desc;
    llm_tz_tensor_handle handle;
    uint32_t generation;
};

struct llm_tz_tnb_matmul_request {
    uint32_t version;
    uint32_t template_id;
    uint32_t flags;
	llm_tz_tensor_handle input;
	uint32_t input_generation;
	uint32_t profile;
	uint32_t weight_slot;
	uint32_t weight_cookie;
	uint32_t reserved;
};

#define LLM_TZ_TNB_FAILURE_VERSION 6
#define LLM_TZ_TNB_FAILURE_CORE_COUNT 3

struct llm_tz_tnb_failure {
    uint32_t version;
    uint32_t row;
    uint32_t phase;
    uint32_t result;
    uint32_t state;
    uint32_t stage;
    uint32_t fault;
    uint32_t npu_status;
    uint32_t npu_raw_status;
    uint32_t iommu_status[4];
    uint32_t core_int_status[LLM_TZ_TNB_FAILURE_CORE_COUNT];
    uint32_t core_int_raw_status[LLM_TZ_TNB_FAILURE_CORE_COUNT];
    uint32_t core_task_status[LLM_TZ_TNB_FAILURE_CORE_COUNT];
    uint32_t core_data_addr[LLM_TZ_TNB_FAILURE_CORE_COUNT];
    struct tnb_trace last_success;
    struct tnb_trace failure;
    struct tnb_run_debug debug;
    struct tnb_completed_step previous;
};

#define LLM_TZ_TNB_MAX_SCALE_SEGMENTS 8
#define LLM_TZ_TNB_MAX_BATCH_ROWS 32
/* K-major native weights. Segment starts align B to a page for N % 32 == 0. */
#define LLM_TZ_TNB_K_TILE_MAX 6144u
static inline uint32_t llm_tz_tnb_k_count(uint32_t k)
{
    return (k + LLM_TZ_TNB_K_TILE_MAX - 1) / LLM_TZ_TNB_K_TILE_MAX;
}
static inline uint32_t llm_tz_tnb_k_size(uint32_t k, uint32_t index)
{
    uint32_t count = llm_tz_tnb_k_count(k);
    uint32_t base = k / count / 128 * 128;
    uint32_t extra = k / 128 - base / 128 * count;
    return base + (index < extra ? 128 : 0) + (index + 1 == count ? k % 128 : 0);
}
/* Common row bound for Gate/Up and all packed Down K partitions. */
static inline uint32_t llm_tz_tnb_row_limit(uint32_t input_k, uint32_t hidden_n,
                                          uint32_t max_rows, uint32_t input_capacity)
{
    uint32_t dims[2] = { input_k, hidden_n };
    for (uint32_t i = 0; i < 2; i++)
        for (uint32_t part = 0; part < llm_tz_tnb_k_count(dims[i]); part++) {
            uint32_t limit = input_capacity / llm_tz_tnb_k_size(dims[i], part);
            if (max_rows > limit)
                max_rows = limit;
        }
    return max_rows;
}
struct llm_tz_tnb_scale_segment {
    uint32_t n;
    float scale;
};

#define LLM_TZ_CMD_TNB_GENERIC_FFN 65
#define LLM_TZ_CMD_TNB_GENERIC_WEIGHTS 66
#define LLM_TZ_CMD_TNB_REGISTERED_FFN 67
/* F32 payload follows this header; public B supplied in three memrefs. */
struct llm_tz_tnb_ffn_call {
    uint32_t block_index, rows;
    uint32_t gate_count, up_count, down_count;
    uint32_t fail_step, fail_chunk;
    uint32_t fail_job, cleanup_result;
    uint32_t fail_m, fail_k, fail_n, fail_b, fail_offset;
    struct llm_tz_tnb_failure fault;
    /* This header is followed by Gate, Up, Down scales and the F32 payload. */
};

#define LLM_TZ_TNB_FFN_STAGE_GATE 1
#define LLM_TZ_TNB_FFN_STAGE_UP 2
#define LLM_TZ_TNB_FFN_STAGE_DOWN 3
#define LLM_TZ_TNB_FFN_STAGE_FULL 4

#define LLM_TZ_TNB_PROFILE_TIMING              (1u << 0)
#define LLM_TZ_TNB_RESIDENCY_TEST              (1u << 31)
#define LLM_TZ_TNB_RESIDENCY_STAGE_SHIFT       24
#define LLM_TZ_TNB_RESIDENCY_STAGE_MASK        (7u << LLM_TZ_TNB_RESIDENCY_STAGE_SHIFT)
#define LLM_TZ_TNB_RESIDENCY_STAGE_GATE        1u
#define LLM_TZ_TNB_RESIDENCY_STAGE_UP          2u
#define LLM_TZ_TNB_RESIDENCY_STAGE_HIDDEN      3u
#define LLM_TZ_TNB_RESIDENCY_STAGE_DOWN        4u
#define LLM_TZ_TNB_RESIDENCY_CANARY_BYTES      4096u
#define LLM_TZ_TNB_RESIDENCY_RESULT_MAGIC      0x52530000u

struct llm_tz_tnb_ffn_request {
    uint32_t version;
    uint32_t stage;
    uint32_t profile;
    uint32_t block_index;
    uint32_t m;
    llm_tz_tensor_handle input;
    uint32_t input_generation;
    llm_tz_tensor_handle intermediate;
    uint32_t intermediate_generation;
    uint32_t gate_scale_count;
    uint32_t up_scale_count;
    uint32_t down_scale_count;
	llm_tz_tensor_handle output;
	uint32_t output_generation;
	uint32_t weight_slot;
	uint32_t weight_cookie;
	struct llm_tz_tnb_scale_segment gate_scales[LLM_TZ_TNB_MAX_SCALE_SEGMENTS];
    struct llm_tz_tnb_scale_segment up_scales[LLM_TZ_TNB_MAX_SCALE_SEGMENTS];
    struct llm_tz_tnb_scale_segment down_scales[LLM_TZ_TNB_MAX_SCALE_SEGMENTS];
	uint32_t reserved[2];
};

struct llm_tz_tnb_recover_request {
    uint32_t version;
    uint32_t flags;
    uint32_t block_index;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t first_scale_count;
    uint32_t second_scale_count;
    llm_tz_tensor_handle first;
    uint32_t first_generation;
    llm_tz_tensor_handle second;
    uint32_t second_generation;
    llm_tz_tensor_handle third;
    uint32_t third_generation;
    struct llm_tz_tnb_scale_segment first_scales[LLM_TZ_TNB_MAX_SCALE_SEGMENTS];
    struct llm_tz_tnb_scale_segment second_scales[LLM_TZ_TNB_MAX_SCALE_SEGMENTS];
    uint32_t reserved[4];
};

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
    uint64_t tnb_matmul_calls;
    uint64_t tnb_matmul_total_us;
    uint64_t tnb_matmul_quantize_us;
    uint64_t tnb_matmul_child_calls;
    uint64_t tnb_matmul_child_us;
    uint64_t tnb_direct_ffn_calls;
    uint64_t tnb_direct_ffn_total_us;
    uint64_t tnb_direct_projection_calls;
    uint64_t tnb_direct_slot_set_us;
    uint64_t tnb_direct_gate_up_prep_us;
    uint64_t tnb_direct_gate_up_us;
    uint64_t tnb_direct_swiglu_us;
    uint64_t tnb_direct_down_prep_us;
    uint64_t tnb_direct_down_us;
    uint64_t tnb_direct_restore_down_us;
    uint64_t generic_calls;
    uint64_t generic_total_us;
    uint64_t generic_meta_us;
    uint64_t generic_begin_us;
    uint64_t generic_step_us;
    uint64_t generic_quant_us;
    uint64_t generic_swiglu_us;
    uint64_t generic_down_us;
    uint64_t generic_end_us;
    uint64_t generic_xy_alloc_us;
    uint64_t generic_chunk_alloc_us;
    uint64_t generic_xy_wipe_us;
    uint64_t generic_chunk_wipe_us;
    uint64_t generic_dequant_us;
    uint64_t generic_chunk_calls;
    uint64_t generic_xy_bytes;
    uint64_t generic_chunk_bytes;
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

/* v2 group_orthogonal_mix meta. Bundle bytes are always decoded explicitly
 * little-endian; this ABI struct is exchanged only between the local Host and
 * TA and is guarded against accidental layout changes below. */
struct llm_tz_act_orthmix_meta {
    uint32_t version;
    uint32_t block_index;
    uint32_t location_id;
    uint32_t mode;
    uint32_t channels;
    uint32_t group_size;
    uint32_t n_groups;
    uint32_t rotation_dtype;
    uint32_t matrix_layout;
    uint32_t provisioned;
    uint64_t bundle_size_bytes;
    char weight_tensor[LLM_TZ_TENSOR_NAME_MAX];
    uint8_t bundle_sha256[LLM_TZ_SHA256_SIZE];
    uint8_t model_hash[LLM_TZ_SHA256_SIZE];
    uint8_t policy_binding[LLM_TZ_SHA256_SIZE];
    uint8_t runtime_meta_sha256[LLM_TZ_SHA256_SIZE];
    uint32_t generation;
    uint32_t reserved;
};

#ifdef __cplusplus
static_assert(sizeof(struct llm_tz_act_orthmix_meta) == 280,
              "llm_tz_act_orthmix_meta ABI changed");
#else
_Static_assert(sizeof(struct llm_tz_act_orthmix_meta) == 280,
               "llm_tz_act_orthmix_meta ABI changed");
#endif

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

#endif
