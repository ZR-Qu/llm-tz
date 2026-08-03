#ifndef LLM_TZ_ACT_ORTHMIX_STORE_H
#define LLM_TZ_ACT_ORTHMIX_STORE_H

#include <tee_internal_api.h>

#include "include/layer_common.h"

struct llm_tz_act_orthmix_session_state {
    uint32_t ready;
    uint32_t reserved;
    struct llm_tz_act_orthmix_runtime_meta runtime_meta;
    struct llm_tz_act_orthmix_meta block_meta[3];
};

TEE_Result llm_tz_act_orthmix_store_begin(const struct llm_tz_act_orthmix_meta *meta);
TEE_Result llm_tz_act_orthmix_store_write(uint32_t offset, const void *data, uint32_t size);
TEE_Result llm_tz_act_orthmix_store_commit(void);
TEE_Result llm_tz_act_orthmix_store_read_meta(uint32_t block_index, uint32_t location_id,
                                               struct llm_tz_act_orthmix_meta *meta);
TEE_Result llm_tz_act_orthmix_forward(uint32_t block_index, uint32_t location_id,
                                       uint32_t n_tokens, uint32_t channels,
                                       const float *input, uint32_t input_size,
                                       float *output, uint32_t output_size,
                                       const struct llm_tz_policy_binding *policy,
                                       const struct llm_tz_act_orthmix_session_state *session_state);
TEE_Result llm_tz_act_orthmix_session_prepare(
    struct llm_tz_act_orthmix_session_state *session_state,
    const struct llm_tz_policy_binding *policy);
void llm_tz_act_orthmix_session_clear(
    struct llm_tz_act_orthmix_session_state *session_state);
uint64_t llm_tz_act_orthmix_store_read_count(void);
TEE_Result llm_tz_act_orthmix_store_provision_runtime_meta(const void *data, size_t size);

#endif
