#ifndef LLM_TZ_MATMUL_CLIENT_H
#define LLM_TZ_MATMUL_CLIENT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int llm_tz_client_configured(void);
int llm_tz_client_init(void);
int llm_tz_client_matches(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_matmul(const float *input, float *output, uint32_t m, uint32_t k, uint32_t n);
int llm_tz_client_ffn_gate_block(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_ffn_up_block(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_ffn_down_block(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_restore_swiglu(const float *x, const float *gate_public, const float *up_public,
                                 float *hidden, uint32_t block_index, uint32_t m, uint32_t k, uint32_t n);
int llm_tz_client_restore_down(const float *hidden, const float *down_public, float *out,
                               uint32_t block_index, uint32_t m, uint32_t k, uint32_t n);
int llm_tz_client_act_perm_match(const char *tensor_name,
                                 uint32_t *block_index,
                                 uint32_t *location_id,
                                 uint32_t *max_tokens,
                                 uint32_t *channels);
int llm_tz_client_act_forward_channel_perm(uint32_t block_index,
                                           uint32_t location_id,
                                           int32_t *perm,
                                           uint32_t perm_len);
int llm_tz_client_act_inverse_channels(const float *input,
                                       float *output,
                                       uint32_t block_index,
                                       uint32_t location_id,
                                       uint32_t n_tokens,
                                       uint32_t channels);
int llm_tz_client_act_group_perm_match(const char *tensor_name,
                                       uint32_t *block_index,
                                       uint32_t *location_id,
                                       uint32_t *max_tokens,
                                       uint32_t *channels,
                                       uint32_t *group_size);
int llm_tz_client_act_forward_groups(const float *input,
                                     float *output,
                                     uint32_t block_index,
                                     uint32_t location_id,
                                     uint32_t n_tokens,
                                     uint32_t channels,
                                     uint32_t group_size);

#ifdef __cplusplus
}
#endif

#endif
