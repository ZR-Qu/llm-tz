#ifndef TNB_TA_H
#define TNB_TA_H

#include <stdint.h>

#include "../../common/tnb_trace.h"

#define TNB_TA_UUID \
	{ 0x96d83ee6, 0x5ca4, 0x427e, \
	  { 0xb3, 0xea, 0x90, 0xa7, 0x85, 0xd2, 0xe8, 0xa3 } }

#define TNB_TA_ABI_VERSION 28

#define TNB_TA_CMD_GET_CAPS 0
#define TNB_TA_CMD_GET_PROFILE 5
#define TNB_TA_CMD_GEMM_END 12
#define TNB_TA_CMD_REGISTER_WEIGHT 13
#define TNB_TA_CMD_REGISTERED_BEGIN 14
#define TNB_TA_CMD_GEMM_GROUP 15

#define TNB_TA_GEMM_W8A8 1u
struct tnb_ta_gemm_request {
	uint32_t version;
	uint32_t mode;
	uint32_t m;
	uint32_t k;
	uint32_t n;
	uint32_t reserved[3];
};

#define TNB_TA_MAX_JOBS 16u
#define TNB_TA_GEMM_M_MAX 4u
#define TNB_TA_GEMM_N_MIN 672u
#define TNB_TA_GEMM_N_MAX 2048u
#define TNB_TA_GEMM_N_ALIGN 32u
#define TNB_TA_GEMM_B_MAX 4545536u
struct tnb_ta_job {
	struct tnb_ta_gemm_request gemm;
	uint32_t b_index;
	uint32_t b_offset;
};
struct tnb_ta_batch {
	uint32_t count;
	uint32_t reserved;
	struct tnb_ta_job job[TNB_TA_MAX_JOBS];
};

#define TNB_TA_CAP_CALLER_BOUND (1u << 0)
#define TNB_TA_CAP_CORE_BACKEND (1u << 1)
#define TNB_TA_CAP_SELFTEST (1u << 2)
#define TNB_TA_CAP_FIXED_TRAILER (1u << 3)
#define TNB_TA_CAP_RESULT_DIAGNOSTICS (1u << 4)
#define TNB_TA_CAP_CONSTANT_TIME_VERIFY (1u << 5)
#define TNB_TA_CAP_SINGLE_PASS_VERIFY_DIAG (1u << 6)
#define TNB_TA_CAP_VERIFY_STATUS_DIAG (1u << 7)
#define TNB_TA_CAP_NONSECURE_WEIGHT_DIAG (1u << 8)
#define TNB_TA_CAP_REAL_TEMPLATES (1u << 9)
#define TNB_TA_CAP_CHAINED_MATMUL (1u << 10)
#define TNB_TA_CAP_MULTI_CORE (1u << 11)
#define TNB_TA_CAP_STALLED_WEIGHT_REMAP (1u << 12)
#define TNB_TA_CAP_FIXED_WEIGHT_PTES (1u << 13)
#define TNB_TA_CAP_FAILURE_DIAGNOSTICS (1u << 14)
#define TNB_TA_CAP_WEIGHT_REOPEN (1u << 15)
#define TNB_TA_CAP_DIAG_SINGLE_LINEAR (1u << 16)
#define TNB_TA_CAP_PROFILE (1u << 17)
#define TNB_TA_CAP_FFN_WEIGHT_SLOTS (1u << 18)
#define TNB_TA_CAP_GENERIC_GEMM (1u << 19)

#define TNB_TA_PROFILE_VERSION 10

struct tnb_ta_profile {
	uint32_t version;
	uint32_t counter_frequency;
	uint64_t prepare_calls;
	uint64_t prepare_ticks;
	uint64_t reprepare_calls;
	uint64_t reprepare_ticks;
	uint64_t activate_calls;
	uint64_t activate_ticks;
	uint64_t run_calls;
	uint64_t run_ticks;
	uint64_t poll_calls;
	uint64_t poll_ticks;
	uint64_t close_calls;
	uint64_t close_ticks;
	uint64_t weight_remap_calls;
	uint64_t weight_remap_ticks;
	uint64_t slot_prepare_calls;
	uint64_t slot_prepare_ticks;
	uint64_t slot_prepare_cold_calls;
	uint64_t slot_prepare_cached_calls;
	uint64_t slot_repatch_calls;
	uint64_t slot_repatch_ticks;
	uint64_t slot_set_calls;
	uint64_t slot_set_ticks;
	uint64_t slot_select_calls;
	uint64_t slot_select_ticks;
	uint64_t fused_slot_select_calls;
	uint64_t fused_slot_select_ticks;
	uint64_t chain_calls;
	uint64_t chain_ticks;
	uint64_t chain_jobs;
	uint64_t chain_rows;
	uint64_t batch_calls;
	uint64_t batch_ticks;
	uint64_t batch_setup_ticks;
	uint64_t batch_map_ticks;
	uint64_t batch_cache_ticks;
	uint64_t batch_cache_bytes;
	uint64_t batch_map_pages;
	uint64_t batch_register_calls;
	uint64_t batch_register_ticks;
	uint64_t batch_register_pages;
	uint64_t batch_register_cache_bytes;
    uint64_t group_calls;
    uint64_t group_jobs;
    uint64_t core_group_calls;
    uint64_t core_group_jobs;
    uint64_t begin_clear_ticks;
    uint64_t begin_clean_ticks;
    uint64_t close_mmu_ticks;
    uint64_t close_clear_ticks;
    uint64_t close_restore_ticks;
    uint64_t config_ticks;
    uint64_t input_ticks;
    uint64_t output_ticks;


};

#define TNB_TA_FAILURE_VERSION 6
#define TNB_TA_FAILURE_CORE_COUNT 3

enum tnb_ta_failure_phase {
	TNB_TA_FAILURE_PHASE_NONE = 0,
	TNB_TA_FAILURE_PHASE_VALIDATE = 1,
	TNB_TA_FAILURE_PHASE_PREPARE = 2,
	TNB_TA_FAILURE_PHASE_REPREPARE = 3,
	TNB_TA_FAILURE_PHASE_ACTIVATE = 4,
	TNB_TA_FAILURE_PHASE_RUN = 5,
	TNB_TA_FAILURE_PHASE_CLOSE = 6,
};

struct tnb_ta_failure {
	uint32_t version;
	uint32_t phase;
	uint32_t result;
	uint32_t state;
	uint32_t stage;
	uint32_t fault;
	uint32_t npu_status;
	uint32_t npu_raw_status;
	uint32_t iommu_status[4];
	uint32_t core_int_status[TNB_TA_FAILURE_CORE_COUNT];
	uint32_t core_int_raw_status[TNB_TA_FAILURE_CORE_COUNT];
	uint32_t core_task_status[TNB_TA_FAILURE_CORE_COUNT];
	uint32_t core_data_addr[TNB_TA_FAILURE_CORE_COUNT];
	struct tnb_trace last_success;
	struct tnb_trace failure;
	struct tnb_run_debug debug;
    struct tnb_completed_step previous;
};

struct tnb_ta_caps {
	uint32_t abi_version;
	uint32_t features;
	uint32_t core_abi_version;
	uint32_t max_templates;
	uint32_t max_tensors;
	/* Core build ID, GEMM maximum rows, GEMM input capacity in bytes. */
	uint32_t reserved[3];
};

#endif
