#ifndef TNB_TA_H
#define TNB_TA_H

#include <stdint.h>

#define TNB_TA_UUID \
	{ 0x96d83ee6, 0x5ca4, 0x427e, \
	  { 0xb3, 0xea, 0x90, 0xa7, 0x85, 0xd2, 0xe8, 0xa3 } }

#define TNB_TA_ABI_VERSION 42
#define TNB_TA_CMD_GET_CAPS 0
#define TNB_TA_CMD_GEMM 1
#define TNB_TA_CMD_GET_STATUS 2
#define TNB_TA_CMD_REPEAT_RUN 3
#define TNB_TA_CMD_REPEAT_FULL 4
#define TNB_TA_CMD_REPEAT_PREPARE 5
#define TNB_TA_CMD_REPEAT_CHECK 6
#define TNB_TA_CMD_REPEAT_COMMAND 7
#define TNB_TA_CMD_REPEAT_HANDOFF 8
#define TNB_TA_CMD_REPEAT_IRQ 9
#define TNB_TA_CMD_REPEAT_IOMMU 10
#define TNB_TA_CMD_REPEAT_CLEAR 11
#define TNB_TA_CMD_REPEAT_PAGING 12
#define TNB_TA_CMD_REPEAT_ZAP 13
#define TNB_TA_CMD_REPEAT_ZAP_ON 14
#define TNB_TA_CMD_REPEAT_ZAP0 15
#define TNB_TA_CMD_REPEAT_ZAP1 16
#define TNB_TA_CMD_REPEAT_ZAP_CMD 17
#define TNB_TA_CMD_BEGIN 18
#define TNB_TA_CMD_STEP 19
#define TNB_TA_CMD_END 20
#define TNB_TA_GEMM_W8A8_SINGLE 1
#define TNB_TA_REPEAT_COUNT 1000u

#define TNB_TA_CAP_CALLER_BOUND (1u << 0)
#define TNB_TA_CAP_CORE_BACKEND (1u << 1)
#define TNB_TA_CAP_GEMM (1u << 2)

struct tnb_ta_caps {
	uint32_t abi_version;
	uint32_t features;
	uint32_t core_abi_version;
	uint32_t max_modes;
	uint32_t max_tensors;
	uint32_t mode;
	uint32_t n_min;
	uint32_t n_max;
	uint32_t n_align;
	uint32_t b_max;
};

struct tnb_ta_gemm {
	uint32_t abi_version;
	uint32_t mode;
	uint32_t m;
	uint32_t k;
	uint32_t n;
};

#define TNB_TA_MAX_JOBS 16
#define TNB_TA_MAX_B_INPUTS 3

struct tnb_ta_job {
	/* Maximum execution rows at BEGIN; STEP supplies the current m. */
	struct tnb_ta_gemm gemm;
	uint32_t b_index;
	uint32_t b_offset;
};

struct tnb_ta_batch {
	/* BEGIN failure diagnostic: call setup or exact PTA allocation. */
	uint32_t oom_stage;
	uint32_t oom_size;
	uint32_t job_count;
	uint32_t b_count;
	struct tnb_ta_job job[TNB_TA_MAX_JOBS];
};

struct tnb_ta_repeat_run {
	struct tnb_ta_gemm gemm;
	uint32_t completed;
	uint32_t pre_run_checked;
	uint32_t difference;
	uint32_t cycle;
	uint32_t boundary;
	uint32_t reg;
	uint32_t expected;
	uint32_t actual;
	uint32_t memory_area;
	uint32_t memory_index;
	uint32_t work_checked;
	uint32_t backing_changes;
	uint32_t last_backing_change;
};

#define TNB_TA_BOUNDARY_ACTIVATE 1
#define TNB_TA_BOUNDARY_RUN 2
#define TNB_TA_BOUNDARY_CLOSE 3

#endif
