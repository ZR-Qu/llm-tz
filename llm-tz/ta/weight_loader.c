#include <string.h>
#include <stdio.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include "include/layer_ta.h"
#include "matmul.h"

static struct llm_tz_layer_meta g_pending_meta;
static uint32_t g_write_offset;
static uint32_t g_in_progress;

#define LLM_TZ_ROWS_PER_SHARD 128

static uint32_t shard_count_for_rows(uint32_t rows)
{
    return (rows + LLM_TZ_ROWS_PER_SHARD - 1) / LLM_TZ_ROWS_PER_SHARD;
}

static void make_weight_object_id(uint32_t shard, char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "%s.%03u", LLM_TZ_OBJECT_WEIGHT, shard);
}

static TEE_Result delete_object_if_exists(const char *object_id)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                              object_id, strlen(object_id),
                                              TEE_DATA_FLAG_ACCESS_WRITE_META,
                                              &obj);
    if (res == TEE_ERROR_ITEM_NOT_FOUND) {
        return TEE_SUCCESS;
    }
    if (res != TEE_SUCCESS) {
        return res;
    }
    TEE_CloseAndDeletePersistentObject1(obj);
    return TEE_SUCCESS;
}

static TEE_Result delete_weight_shards(uint32_t shards)
{
    char object_id[80];
    TEE_Result first_error = TEE_SUCCESS;

    for (uint32_t i = 0; i < shards; ++i) {
        make_weight_object_id(i, object_id, sizeof(object_id));
        TEE_Result res = delete_object_if_exists(object_id);
        if (res != TEE_SUCCESS && first_error == TEE_SUCCESS) {
            first_error = res;
        }
    }
    return first_error;
}

static TEE_Result open_or_create_weight_shard(uint32_t shard, TEE_ObjectHandle *obj)
{
    char object_id[80];
    TEE_Result res;

    make_weight_object_id(shard, object_id, sizeof(object_id));
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   object_id, strlen(object_id),
                                   TEE_DATA_FLAG_ACCESS_READ |
                                       TEE_DATA_FLAG_ACCESS_WRITE,
                                   obj);
    if (res == TEE_SUCCESS) {
        return TEE_SUCCESS;
    }
    if (res != TEE_ERROR_ITEM_NOT_FOUND) {
        return res;
    }
    return TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                      object_id, strlen(object_id),
                                      TEE_DATA_FLAG_ACCESS_READ |
                                          TEE_DATA_FLAG_ACCESS_WRITE |
                                          TEE_DATA_FLAG_ACCESS_WRITE_META |
                                          TEE_DATA_FLAG_OVERWRITE,
                                      TEE_HANDLE_NULL, NULL, 0,
                                      obj);
}

TEE_Result llm_tz_store_begin(const struct llm_tz_layer_meta *meta)
{
    TEE_Result res;

    if (!meta || meta->version != LLM_TZ_META_VERSION || meta->cols == 0 || meta->rows == 0) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (meta->cols % 32 != 0 || meta->row_size_bytes != (meta->cols / 32) * 34) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (meta->data_size_bytes != (uint64_t)meta->rows * meta->row_size_bytes) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    res = delete_object_if_exists(LLM_TZ_OBJECT_META);
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = delete_object_if_exists(LLM_TZ_OBJECT_WEIGHT);
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = delete_weight_shards(shard_count_for_rows(meta->rows));
    if (res != TEE_SUCCESS) {
        return res;
    }

    TEE_MemMove(&g_pending_meta, meta, sizeof(g_pending_meta));
    g_pending_meta.provisioned = 0;
    g_write_offset = 0;
    g_in_progress = 1;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_store_write(uint32_t offset, const void *data, uint32_t size)
{
    if (!g_in_progress) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if (offset != g_write_offset) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if ((uint64_t)g_write_offset + size > g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    const uint8_t *src = (const uint8_t *)data;
    uint32_t cur = offset;
    uint32_t remaining = size;

    while (remaining > 0) {
        uint32_t row = cur / g_pending_meta.row_size_bytes;
        uint32_t in_row = cur % g_pending_meta.row_size_bytes;
        uint32_t shard = row / LLM_TZ_ROWS_PER_SHARD;
        uint32_t shard_row = row % LLM_TZ_ROWS_PER_SHARD;
        uint32_t shard_off = shard_row * g_pending_meta.row_size_bytes + in_row;
        uint32_t shard_left = (LLM_TZ_ROWS_PER_SHARD - shard_row) * g_pending_meta.row_size_bytes - in_row;
        uint32_t n = remaining < shard_left ? remaining : shard_left;
        TEE_ObjectHandle obj = TEE_HANDLE_NULL;
        TEE_Result res;

        if (row >= g_pending_meta.rows) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }

        res = open_or_create_weight_shard(shard, &obj);
        if (res != TEE_SUCCESS) {
            return res;
        }

        res = TEE_SeekObjectData(obj, shard_off, TEE_DATA_SEEK_SET);
        if (res == TEE_SUCCESS) {
            res = TEE_WriteObjectData(obj, src, n);
        }
        TEE_CloseObject(obj);
        if (res != TEE_SUCCESS) {
            return res;
        }

        src += n;
        cur += n;
        remaining -= n;
    }

    g_write_offset += size;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_store_commit(void)
{
    TEE_ObjectHandle meta_obj = TEE_HANDLE_NULL;
    TEE_Result res;

    if (!g_in_progress) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if ((uint64_t)g_write_offset != g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    g_pending_meta.provisioned = 1;
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                     LLM_TZ_OBJECT_META, strlen(LLM_TZ_OBJECT_META),
                                     TEE_DATA_FLAG_ACCESS_WRITE |
                                         TEE_DATA_FLAG_ACCESS_READ |
                                         TEE_DATA_FLAG_ACCESS_WRITE_META |
                                         TEE_DATA_FLAG_OVERWRITE,
                                     TEE_HANDLE_NULL,
                                     &g_pending_meta, sizeof(g_pending_meta),
                                     &meta_obj);
    if (res == TEE_SUCCESS) {
        TEE_CloseObject(meta_obj);
    }

    g_in_progress = 0;
    return res;
}

TEE_Result llm_tz_store_read_meta(struct llm_tz_layer_meta *meta)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read_bytes = 0;
    TEE_Result res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                              LLM_TZ_OBJECT_META, strlen(LLM_TZ_OBJECT_META),
                                              TEE_DATA_FLAG_ACCESS_READ,
                                              &obj);
    if (res != TEE_SUCCESS) {
        return res;
    }

    res = TEE_ReadObjectData(obj, meta, sizeof(*meta), &read_bytes);
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (read_bytes != sizeof(*meta) || meta->provisioned != 1) {
        return LLM_TZ_ERR_NOT_PROVISIONED;
    }
    return TEE_SUCCESS;
}

TEE_Result llm_tz_q8_0_matmul(const struct llm_tz_layer_meta *meta,
                              const float *input, uint32_t input_size,
                              float *output, uint32_t output_size,
                              uint32_t m)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    uint8_t *row = NULL;
    TEE_Result res = TEE_SUCCESS;

    if (!meta || !input || !output) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (m == 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    if (input_size != (uint64_t)m * meta->cols * sizeof(float) ||
        output_size != (uint64_t)m * meta->rows * sizeof(float)) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }

    row = TEE_Malloc(meta->row_size_bytes, 0);
    if (!row) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    for (uint32_t r = 0; r < meta->rows; ++r) {
        size_t read_bytes = 0;
        uint32_t shard = r / LLM_TZ_ROWS_PER_SHARD;
        uint32_t shard_row = r % LLM_TZ_ROWS_PER_SHARD;
        uint32_t offset = shard_row * meta->row_size_bytes;
        char object_id[80];

        make_weight_object_id(shard, object_id, sizeof(object_id));
        res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                       object_id, strlen(object_id),
                                       TEE_DATA_FLAG_ACCESS_READ,
                                       &obj);
        if (res != TEE_SUCCESS) {
            break;
        }
        res = TEE_SeekObjectData(obj, offset, TEE_DATA_SEEK_SET);
        if (res != TEE_SUCCESS) {
            TEE_CloseObject(obj);
            obj = TEE_HANDLE_NULL;
            break;
        }
        res = TEE_ReadObjectData(obj, row, meta->row_size_bytes, &read_bytes);
        TEE_CloseObject(obj);
        obj = TEE_HANDLE_NULL;
        if (res != TEE_SUCCESS) {
            break;
        }
        if (read_bytes != meta->row_size_bytes) {
            res = LLM_TZ_ERR_BAD_FORMAT;
            break;
        }
        for (uint32_t mi = 0; mi < m; ++mi) {
            const float *input_row = input + (size_t)mi * meta->cols;
            output[(size_t)mi * meta->rows + r] = llm_tz_dot_q8_0_row(input_row, row, meta->cols);
        }
    }

    TEE_Free(row);
    return res;
}
