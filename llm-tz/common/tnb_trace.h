#ifndef LLM_TZ_TNB_TRACE_H
#define LLM_TZ_TNB_TRACE_H

#include <stdint.h>

#define TNB_TRACE_CORE_COUNT 3

struct tnb_core_snapshot {
    uint32_t int_status;
    uint32_t int_raw_status;
    uint32_t task_status;
    uint32_t data_addr;
    uint32_t data_amount;
    uint32_t task_control;
    uint32_t cna_pointer;
    uint32_t core_pointer;
};

struct tnb_trace {
    uint32_t valid;
    uint32_t sequence;
    uint32_t template_id;
    uint32_t prepare_flags;
    uint32_t core_count;
    uint32_t complete_mask;
    struct tnb_core_snapshot core[TNB_TRACE_CORE_COUNT];
};

/* Last successful RUN return, after completion handling/interrupt clear.
 * This is not a hardware progress marker for the next job. */
struct tnb_completed_step {
    uint32_t valid, job, m, k, n, b, offset;
    uint32_t state, stage, task, amount, control;
};

/* Saved PTA samples only; no tensor contents or physical backing addresses.
 * Sample words: INT_STATUS, INT_RAW_STATUS, TASK_STATUS, DATA_AMOUNT, TASK_CONTROL.
 */
struct tnb_run_debug {
    /* A/B/C config samples; differing B can distinguish adjacent jobs.
     * These are not completion or computation-progress indicators. */
    uint32_t command_valid;
    uint32_t command_expected[3], command_pre[3], command_failure[3];
    uint32_t pre[5];
    uint32_t launch[5];
    uint32_t pre_mask;
    uint32_t op_enable;
    uint32_t iommu_raw[4];
    uint32_t iommu_irq[4];
    uint32_t iommu_fault_iova[4];
    /* NXR7 slots: pre, prepared-before-OP_EN, launch; six PC words each. */
    uint32_t pc[3][6];
    uint32_t bank[5][3], bank_valid, enable[5];
    uint32_t poll_count, poll[8][3];
    uint32_t first_valid, first_sequence, first_m, first_k, first_n;
    uint32_t first_pc[3][6], first_bank[5][3], first_bank_valid;
    uint32_t first_command[3];
    uint32_t probe[8];
    uint32_t install_dte_xor[4];
    uint64_t selected_command[112];
    uint32_t address_regs[4][6], address_valid, failure_dte[4];
    uint32_t first_address_regs[6], install_dte_expected;
};

#endif
