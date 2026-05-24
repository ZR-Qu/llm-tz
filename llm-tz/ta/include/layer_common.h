#ifndef LLM_TZ_LAYER_COMMON_H
#define LLM_TZ_LAYER_COMMON_H

#include <stdint.h>

#include "ta_uuid.h"

#define LLM_TZ_CMD_PROVISION_BEGIN  0
#define LLM_TZ_CMD_PROVISION_WRITE  1
#define LLM_TZ_CMD_PROVISION_COMMIT 2
#define LLM_TZ_CMD_GET_INFO         3
#define LLM_TZ_CMD_MATMUL           4

#define LLM_TZ_META_VERSION 1
#define LLM_TZ_TENSOR_NAME_MAX 96
#define LLM_TZ_SHA256_SIZE 32

#define LLM_TZ_OBJECT_META   "llm_tz_protected_layer_0.meta"
#define LLM_TZ_OBJECT_WEIGHT "llm_tz_protected_layer_0.weight"

#define LLM_TZ_ERR_NOT_PROVISIONED  0xffff0001
#define LLM_TZ_ERR_BAD_SHAPE        0xffff0002
#define LLM_TZ_ERR_BAD_STATE        0xffff0003
#define LLM_TZ_ERR_BAD_FORMAT       0xffff0004

struct llm_tz_layer_meta {
    uint32_t version;
    uint32_t rows;
    uint32_t cols;
    uint32_t row_size_bytes;
    uint64_t data_size_bytes;
    char tensor_name[LLM_TZ_TENSOR_NAME_MAX];
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
    uint32_t provisioned;
};

#endif
