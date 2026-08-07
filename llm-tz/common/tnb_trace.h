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

#endif
