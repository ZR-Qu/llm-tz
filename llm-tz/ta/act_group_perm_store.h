#ifndef LLM_TZ_ACT_GROUP_PERM_STORE_H
#define LLM_TZ_ACT_GROUP_PERM_STORE_H

#include <stdint.h>
#include <tee_internal_api.h>

#include "include/layer_common.h"

TEE_Result llm_tz_act_group_perm_store_begin(const struct llm_tz_act_group_perm_meta *meta);
TEE_Result llm_tz_act_group_perm_store_write(uint32_t offset, const void *data, uint32_t size);
TEE_Result llm_tz_act_group_perm_store_commit(void);
TEE_Result llm_tz_act_group_perm_store_read_meta(uint32_t block_index,
                                                 uint32_t location_id,
                                                 struct llm_tz_act_group_perm_meta *meta);
TEE_Result llm_tz_act_group_perm_forward_groups(uint32_t block_index,
                                                uint32_t location_id,
                                                uint32_t n_tokens,
                                                uint32_t channels,
                                                const float *input,
                                                uint32_t input_size,
                                                float *output,
                                                uint32_t output_size);

#endif
