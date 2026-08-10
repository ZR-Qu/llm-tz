#ifndef LLM_TZ_FFN_STORE_H
#define LLM_TZ_FFN_STORE_H

#include <stdint.h>

#include <tee_internal_api.h>

#include "include/layer_common.h"

TEE_Result llm_tz_ffn_store_begin(const struct llm_tz_ffn_meta *meta);
TEE_Result llm_tz_ffn_store_write(uint32_t offset, const void *data, uint32_t size);
TEE_Result llm_tz_ffn_store_commit(void);
TEE_Result llm_tz_ffn_fm_store_begin(const struct llm_tz_ffn_fm_meta *meta);
TEE_Result llm_tz_ffn_fm_store_write(uint32_t offset, const void *data, uint32_t size);
TEE_Result llm_tz_ffn_fm_store_commit(void);
TEE_Result llm_tz_ffn_fm_preload_shapes(void);
TEE_Result llm_tz_ffn_store_read_meta(uint32_t block_index, struct llm_tz_ffn_meta *meta);
TEE_Result llm_tz_ffn_restore_swiglu(const struct llm_tz_ffn_meta *meta,
                                     const float *x, uint32_t x_size,
                                     const float *gate_public, uint32_t gate_size,
                                     const float *up_public, uint32_t up_size,
                                     float *hidden, uint32_t hidden_size,
                                     uint32_t profile);
TEE_Result llm_tz_ffn_restore_swiglu_inplace(
    const struct llm_tz_ffn_meta *meta,
    const float *x, uint32_t x_size,
    float *gate, uint32_t gate_size,
    float *up, uint32_t up_size,
    uint32_t profile);
TEE_Result llm_tz_ffn_restore_down(const struct llm_tz_ffn_meta *meta,
                                   const float *hidden, uint32_t hidden_size,
                                   const float *down_public, uint32_t down_size,
                                   float *out, uint32_t out_size,
                                   uint32_t profile);
void llm_tz_ffn_profile_print(void);
void llm_tz_ffn_profile_snapshot(struct llm_tz_ffn_profile *profile);

#endif
