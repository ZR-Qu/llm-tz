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

#ifdef __cplusplus
}
#endif

#endif
