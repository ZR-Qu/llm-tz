#ifndef LLM_TZ_LAYER_COMMON_H
#define LLM_TZ_LAYER_COMMON_H

#include <stdint.h>

#include "ta_uuid.h"

#define LLM_TZ_CMD_PROVISION_BEGIN  0
#define LLM_TZ_CMD_PROVISION_WRITE  1
#define LLM_TZ_CMD_PROVISION_COMMIT 2
#define LLM_TZ_CMD_GET_INFO         3
#define LLM_TZ_CMD_MATMUL           4
#define LLM_TZ_CMD_PROVISION_FFN_BEGIN  5
#define LLM_TZ_CMD_PROVISION_FFN_WRITE  6
#define LLM_TZ_CMD_PROVISION_FFN_COMMIT 7
#define LLM_TZ_CMD_GET_FFN_INFO         8
#define LLM_TZ_CMD_RESTORE_SWIGLU       9
#define LLM_TZ_CMD_RESTORE_DOWN         10

#define LLM_TZ_META_VERSION 1
#define LLM_TZ_FFN_META_VERSION 2
#define LLM_TZ_TENSOR_NAME_MAX 96
#define LLM_TZ_SHA256_SIZE 32
#define LLM_TZ_FFN_TENSOR_COUNT 3

#define LLM_TZ_OBJECT_META   "llm_tz_protected_layer_0.meta"
#define LLM_TZ_OBJECT_WEIGHT "llm_tz_protected_layer_0.weight"
#define LLM_TZ_OBJECT_FFN_META   "llm_tz_ffn_0.meta"
#define LLM_TZ_OBJECT_FFN_SECRET "llm_tz_ffn_0.secret"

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

struct llm_tz_ffn_tensor_meta {
    char tensor_name[LLM_TZ_TENSOR_NAME_MAX];
    uint32_t k;
    uint32_t n;
    uint32_t rank;
    uint64_t a_offset;
    uint64_t a_bytes;
    uint64_t b_offset;
    uint64_t b_bytes;
};

struct llm_tz_ffn_meta {
    uint32_t version;
    uint32_t block_index;
    uint32_t rank;
    uint32_t provisioned;
    uint64_t data_size_bytes;
    char swiglu_node[LLM_TZ_TENSOR_NAME_MAX];
    struct llm_tz_ffn_tensor_meta tensors[LLM_TZ_FFN_TENSOR_COUNT];
    uint8_t data_sha256[LLM_TZ_SHA256_SIZE];
};

#endif
