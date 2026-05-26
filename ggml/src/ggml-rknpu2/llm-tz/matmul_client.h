#ifndef LLM_TZ_MATMUL_CLIENT_H
#define LLM_TZ_MATMUL_CLIENT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int llm_tz_client_configured(void);
int llm_tz_client_configured_ffn(void);
int llm_tz_client_init(void);
int llm_tz_client_matches(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_matmul(const float *input, float *output, uint32_t m, uint32_t k, uint32_t n);
int llm_tz_client_is_ffn_gate(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_is_ffn_up(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_is_ffn_down(const char *tensor_name, int64_t k, int64_t n);
int llm_tz_client_is_ffn_swiglu(const char *node_name);
int llm_tz_client_restore_swiglu(const float *x, const float *gate_public, const float *up_public,
                                 float *hidden, uint32_t m, uint32_t k, uint32_t n);
int llm_tz_client_restore_down(const float *hidden, const float *down_public, float *out,
                               uint32_t m, uint32_t k, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif
