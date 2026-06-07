#ifndef LLM_TZ_HMAC_SHA256_H
#define LLM_TZ_HMAC_SHA256_H

#include <stddef.h>
#include <stdint.h>

int llm_tz_hmac_sha256(const uint8_t *key, size_t key_len,
                       const uint8_t *data, size_t data_len,
                       uint8_t out[32]);

#endif
