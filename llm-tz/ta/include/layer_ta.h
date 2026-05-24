#ifndef LLM_TZ_LAYER_TA_H
#define LLM_TZ_LAYER_TA_H

#include <tee_internal_api.h>

#include "layer_common.h"

TEE_Result llm_tz_store_begin(const struct llm_tz_layer_meta *meta);
TEE_Result llm_tz_store_write(uint32_t offset, const void *data, uint32_t size);
TEE_Result llm_tz_store_commit(void);
TEE_Result llm_tz_store_read_meta(struct llm_tz_layer_meta *meta);
TEE_Result llm_tz_q8_0_matmul(const struct llm_tz_layer_meta *meta,
                              const float *input, uint32_t input_size,
                              float *output, uint32_t output_size,
                              uint32_t m);

#endif
