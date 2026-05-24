#ifndef LLM_TZ_MATMUL_H
#define LLM_TZ_MATMUL_H

#include <stdint.h>

float llm_tz_dot_q8_0_row(const float *input, const uint8_t *row, uint32_t cols);

#endif
