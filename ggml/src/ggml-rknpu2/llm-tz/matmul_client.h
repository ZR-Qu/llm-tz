#ifndef LLM_TZ_MATMUL_CLIENT_H
#define LLM_TZ_MATMUL_CLIENT_H

#include <stddef.h>
#include <stdint.h>

#include "../../../../llm-tz/ta/include/layer_common.h"
#include "../../../../llm-tz/tnb/include/tnb_ta.h"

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
int llm_tz_client_act_orthmix_match(const char *tensor_name,
                                    uint32_t *block_index,
                                    uint32_t *location_id,
                                    uint32_t *channels,
                                    uint32_t *group_size);
int llm_tz_client_act_forward_orthmix(const float *input,
                                      float *output,
                                      uint32_t block_index,
                                      uint32_t location_id,
                                      uint32_t n_tokens,
                                      uint32_t channels,
                                      uint32_t group_size);

int llm_tz_client_tnb_import_f32(const float *input, uint32_t elements,
                                  llm_tz_tensor_handle *handle,
                                  uint32_t *generation);
int llm_tz_client_tnb_matmul(llm_tz_tensor_handle input,
                              uint32_t input_generation,
                              const void *weight, size_t weight_size,
                              uint32_t template_id, uint32_t flags,
                              llm_tz_tensor_handle *output,
                              uint32_t *output_generation);
int llm_tz_client_tnb_ffn(
    uint32_t mode, uint32_t block_index, uint32_t rows,
    llm_tz_tensor_handle input, uint32_t input_generation,
    const void *gate_weight, size_t gate_weight_size,
    const struct llm_tz_tnb_scale_segment *gate_scales,
    uint32_t gate_scale_count,
    const void *up_weight, size_t up_weight_size,
    const struct llm_tz_tnb_scale_segment *up_scales,
    uint32_t up_scale_count,
    const void *down_weight, size_t down_weight_size,
    const struct llm_tz_tnb_scale_segment *down_scales,
    uint32_t down_scale_count,
    float *output, size_t output_size);
int llm_tz_client_tnb_ffn_io(
    uint32_t mode, uint32_t block_index, uint32_t rows,
    const float *input,
    const void *gate_weight, size_t gate_weight_size,
    const struct llm_tz_tnb_scale_segment *gate_scales,
    uint32_t gate_scale_count,
    const void *up_weight, size_t up_weight_size,
    const struct llm_tz_tnb_scale_segment *up_scales,
    uint32_t up_scale_count,
    const void *down_weight, size_t down_weight_size,
    const struct llm_tz_tnb_scale_segment *down_scales,
    uint32_t down_scale_count,
    float *output, size_t output_size);
int llm_tz_client_tnb_abort(void);
int llm_tz_client_tnb_recover_swiglu(
    uint32_t block_index, uint32_t m, uint32_t k, uint32_t n,
    llm_tz_tensor_handle x, uint32_t x_generation,
    llm_tz_tensor_handle gate, uint32_t gate_generation,
    llm_tz_tensor_handle up, uint32_t up_generation,
    const struct llm_tz_tnb_scale_segment *gate_scales, uint32_t gate_scale_count,
    const struct llm_tz_tnb_scale_segment *up_scales, uint32_t up_scale_count,
    llm_tz_tensor_handle *hidden, uint32_t *hidden_generation);
int llm_tz_client_tnb_recover_down(
    uint32_t block_index, uint32_t m, uint32_t k, uint32_t n,
    llm_tz_tensor_handle hidden, uint32_t hidden_generation,
    llm_tz_tensor_handle down, uint32_t down_generation,
    const struct llm_tz_tnb_scale_segment *down_scales, uint32_t down_scale_count,
    int export_output, float *output, size_t output_size);
int llm_tz_client_tnb_destroy(llm_tz_tensor_handle handle,
                              uint32_t generation);

#ifdef __cplusplus
}
#endif

#endif
