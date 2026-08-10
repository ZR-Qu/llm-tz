#ifndef TNB_TA_H
#define TNB_TA_H

#include <stdint.h>

#include "../../common/tnb_trace.h"

#define TNB_TA_UUID \
	{ 0x96d83ee6, 0x5ca4, 0x427e, \
	  { 0xb3, 0xea, 0x90, 0xa7, 0x85, 0xd2, 0xe8, 0xa3 } }

#define TNB_TA_ABI_VERSION 22

#define TNB_TA_CMD_GET_CAPS 0
#define TNB_TA_CMD_SELFTEST 1
#define TNB_TA_CMD_MATMUL 2
#define TNB_TA_CMD_ABORT 3
#define TNB_TA_CMD_DIAG_SINGLE_LINEAR 4
#define TNB_TA_CMD_GET_PROFILE 5
#define TNB_TA_CMD_BEGIN_FFN_SLOT 6
#define TNB_TA_CMD_MATMUL_SLOT 7

#define TNB_TA_DIAG_SINGLE_INPUT_SIZE 2048u
#define TNB_TA_DIAG_SINGLE_WEIGHT_SIZE 4194304u
#define TNB_TA_DIAG_SINGLE_OUTPUT_SIZE 8192u

#define TNB_TA_SELFTEST_FLAG_SECURE_PTE (1u << 0)
#define TNB_TA_SELFTEST_FLAG_FULL_SECURITY (1u << 1)
#define TNB_TA_SELFTEST_FLAG_DIRECT_PHYS (1u << 2)
#define TNB_TA_SELFTEST_FLAG_TRACE_STEPS (1u << 3)
#define TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND (1u << 4)
#define TNB_TA_SELFTEST_FLAG_PREPARE_ONLY (1u << 5)
#define TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT (1u << 6)
#define TNB_TA_SELFTEST_FLAGS_MASK \
	(TNB_TA_SELFTEST_FLAG_SECURE_PTE | \
	 TNB_TA_SELFTEST_FLAG_FULL_SECURITY | \
	 TNB_TA_SELFTEST_FLAG_DIRECT_PHYS | \
	 TNB_TA_SELFTEST_FLAG_TRACE_STEPS | \
	 TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND | \
	 TNB_TA_SELFTEST_FLAG_PREPARE_ONLY | \
	 TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT)
#define TNB_TA_TEMPLATE_LINEAR_2048X6144 2
#define TNB_TA_TEMPLATE_LINEAR_6144X2048 3
#define TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT (1u << 0)
#define TNB_TA_MATMUL_FLAG_CHAIN_BEGIN (1u << 1)
#define TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE (1u << 2)
#define TNB_TA_MATMUL_FLAG_CHAIN_END (1u << 3)
#define TNB_TA_MATMUL_CHAIN_FLAGS \
	(TNB_TA_MATMUL_FLAG_CHAIN_BEGIN | \
	 TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE | \
	 TNB_TA_MATMUL_FLAG_CHAIN_END)
#define TNB_TA_MATMUL_FLAGS_MASK \
	(TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT | TNB_TA_MATMUL_CHAIN_FLAGS)

struct tnb_ta_matmul_request {
	uint32_t version;
	uint32_t template_id;
	uint32_t flags;
	uint32_t weight_cookie;
	uint32_t reserved[4];
};

#define TNB_TA_FFN_WEIGHT_SLOT_COUNT 3
#define TNB_TA_FFN_WEIGHT_SLOT_GATE 0
#define TNB_TA_FFN_WEIGHT_SLOT_UP 1
#define TNB_TA_FFN_WEIGHT_SLOT_DOWN 2

struct tnb_ta_ffn_slot_request {
	uint32_t version;
	uint32_t weight_slot;
	uint32_t weight_cookie;
	uint32_t reserved[5];
};

struct tnb_ta_matmul_slot_request {
	uint32_t version;
	uint32_t template_id;
	uint32_t flags;
	uint32_t weight_slot;
	uint32_t weight_cookie;
	uint32_t reserved[3];
};
#define TNB_TA_DEBUG_WORDS 76

struct tnb_ta_selftest_request {
	uint32_t flags;
	uint32_t reserved[3];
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

#define TNB_TA_PROFILE_VERSION 4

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
};

#define TNB_TA_FAILURE_VERSION 2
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
};

struct tnb_ta_caps {
	uint32_t abi_version;
	uint32_t features;
	uint32_t core_abi_version;
	uint32_t max_templates;
	uint32_t max_tensors;
	uint32_t reserved[3];
};

struct tnb_ta_selftest {
	uint32_t passed;
	uint32_t core_state;
	uint32_t stage;
	uint32_t fault;
	uint32_t npu_status;
	uint32_t npu_raw_status;
	uint32_t iommu_status[4];
	uint32_t reserved[4];
	uint32_t debug[TNB_TA_DEBUG_WORDS];
	uint32_t mismatch_first;
	uint32_t mismatch_last;
	uint32_t mismatch_count;
	uint32_t mismatch_sample_offset;
	uint32_t mismatch_actual[4];
	uint32_t mismatch_expected[4];
};

#endif
