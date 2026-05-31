#include <stdio.h>
#include <string.h>

#include <tee_internal_api.h>

#include "act_perm_store.h"

#define LLM_TZ_ACT_PERM_C2_BLOCK      0
#define LLM_TZ_ACT_PERM_C2_CHANNELS   2048
#define LLM_TZ_ACT_PERM_C2_TOKENS     64
#define LLM_TZ_ACT_PERM_BLOB_MAGIC    0x31504341u
#define LLM_TZ_ACT_PERM_BLOB_VERSION  1u
#define LLM_TZ_ACT_PERM_SEED_SIZE     32u

struct llm_tz_act_perm_blob_header {
    uint32_t magic;
    uint32_t version;
    uint32_t block_index;
    uint32_t location_id;
    uint32_t channels;
    uint32_t max_runtime_tokens;
    uint32_t mode;
    uint32_t seed_size;
    uint8_t seed[LLM_TZ_ACT_PERM_SEED_SIZE];
};

static struct llm_tz_act_perm_meta g_pending_meta;
static uint32_t g_write_offset;
static uint32_t g_in_progress;

static uint64_t expected_data_size(uint32_t channels)
{
    return sizeof(struct llm_tz_act_perm_blob_header) + (uint64_t)channels * 2 * sizeof(uint16_t);
}

static void make_act_perm_object_id(uint32_t block_index, uint32_t location_id, const char *suffix,
                                    char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "llm_tz_act_perm_%u_%u.%s", block_index, location_id, suffix);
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

static TEE_Result validate_act_perm_meta(const struct llm_tz_act_perm_meta *meta)
{
    if (!meta || meta->version != LLM_TZ_ACT_PERM_META_VERSION ||
        meta->block_index != LLM_TZ_ACT_PERM_C2_BLOCK ||
        meta->location_id != LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO ||
        meta->channels != LLM_TZ_ACT_PERM_C2_CHANNELS ||
        meta->max_runtime_tokens != LLM_TZ_ACT_PERM_C2_TOKENS ||
        meta->mode != LLM_TZ_ACT_PERM_MODE_RANDOM ||
        meta->data_size_bytes != expected_data_size(meta->channels)) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return TEE_SUCCESS;
}

static TEE_Result read_perm_data(uint32_t block_index, uint32_t location_id, void *data, uint32_t size_bytes)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    size_t read_bytes = 0;
    char data_id[64];

    make_act_perm_object_id(block_index, location_id, "data", data_id, sizeof(data_id));
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   data_id, strlen(data_id),
                                   TEE_DATA_FLAG_ACCESS_READ,
                                   &obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_ReadObjectData(obj, data, size_bytes, &read_bytes);
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    return read_bytes == size_bytes ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static TEE_Result validate_perm_bijection(const struct llm_tz_act_perm_meta *meta)
{
    TEE_Result res;
    uint32_t bytes = (uint32_t)meta->data_size_bytes;
    void *data = TEE_Malloc(bytes, 0);
    uint8_t *seen_perm = TEE_Malloc(meta->channels, 0);
    uint8_t *seen_inv = TEE_Malloc(meta->channels, 0);
    const struct llm_tz_act_perm_blob_header *header;
    const uint16_t *perm;
    const uint16_t *inv_perm;

    if (!data || !seen_perm || !seen_inv) {
        TEE_Free(data);
        TEE_Free(seen_perm);
        TEE_Free(seen_inv);
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    TEE_MemFill(seen_perm, 0, meta->channels);
    TEE_MemFill(seen_inv, 0, meta->channels);

    res = read_perm_data(meta->block_index, meta->location_id, data, bytes);
    if (res != TEE_SUCCESS) {
        goto out;
    }
    header = (const struct llm_tz_act_perm_blob_header *)data;
    if (header->magic != LLM_TZ_ACT_PERM_BLOB_MAGIC ||
        header->version != LLM_TZ_ACT_PERM_BLOB_VERSION ||
        header->block_index != meta->block_index ||
        header->location_id != meta->location_id ||
        header->channels != meta->channels ||
        header->max_runtime_tokens != meta->max_runtime_tokens ||
        header->mode != meta->mode ||
        header->seed_size != LLM_TZ_ACT_PERM_SEED_SIZE) {
        res = LLM_TZ_ERR_BAD_FORMAT;
        goto out;
    }

    perm = (const uint16_t *)(header + 1);
    inv_perm = perm + meta->channels;
    for (uint32_t i = 0; i < meta->channels; ++i) {
        if (perm[i] >= meta->channels || inv_perm[i] >= meta->channels ||
            seen_perm[perm[i]] || seen_inv[inv_perm[i]]) {
            res = LLM_TZ_ERR_BAD_FORMAT;
            goto out;
        }
        seen_perm[perm[i]] = 1;
        seen_inv[inv_perm[i]] = 1;
    }
    for (uint32_t i = 0; i < meta->channels; ++i) {
        if (perm[inv_perm[i]] != i || inv_perm[perm[i]] != i) {
            res = LLM_TZ_ERR_BAD_FORMAT;
            goto out;
        }
    }
    res = TEE_SUCCESS;

out:
    TEE_Free(data);
    TEE_Free(seen_perm);
    TEE_Free(seen_inv);
    return res;
}

TEE_Result llm_tz_act_perm_store_begin(const struct llm_tz_act_perm_meta *meta)
{
    TEE_Result res = validate_act_perm_meta(meta);
    char meta_id[64];
    char data_id[64];

    if (res != TEE_SUCCESS) {
        return res;
    }
    make_act_perm_object_id(meta->block_index, meta->location_id, "meta", meta_id, sizeof(meta_id));
    make_act_perm_object_id(meta->block_index, meta->location_id, "data", data_id, sizeof(data_id));

    res = delete_object_if_exists(meta_id);
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = delete_object_if_exists(data_id);
    if (res != TEE_SUCCESS) {
        return res;
    }

    TEE_MemMove(&g_pending_meta, meta, sizeof(g_pending_meta));
    g_pending_meta.provisioned = 0;
    g_write_offset = 0;
    g_in_progress = 1;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_act_perm_store_write(uint32_t offset, const void *data, uint32_t size)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char data_id[64];

    if (!g_in_progress || offset != g_write_offset) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if ((uint64_t)offset + size > g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    make_act_perm_object_id(g_pending_meta.block_index, g_pending_meta.location_id, "data", data_id, sizeof(data_id));
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   data_id, strlen(data_id),
                                   TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ,
                                   &obj);
    if (res == TEE_ERROR_ITEM_NOT_FOUND) {
        if (offset != 0) {
            return LLM_TZ_ERR_BAD_STATE;
        }
        res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                         data_id, strlen(data_id),
                                         TEE_DATA_FLAG_ACCESS_WRITE |
                                             TEE_DATA_FLAG_ACCESS_READ |
                                             TEE_DATA_FLAG_ACCESS_WRITE_META |
                                             TEE_DATA_FLAG_OVERWRITE,
                                         TEE_HANDLE_NULL, NULL, 0,
                                         &obj);
    }
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_SeekObjectData(obj, offset, TEE_DATA_SEEK_SET);
    if (res == TEE_SUCCESS) {
        res = TEE_WriteObjectData(obj, data, size);
    }
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    g_write_offset += size;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_act_perm_store_commit(void)
{
    TEE_ObjectHandle meta_obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char meta_id[64];

    if (!g_in_progress || (uint64_t)g_write_offset != g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    res = validate_perm_bijection(&g_pending_meta);
    if (res != TEE_SUCCESS) {
        return res;
    }

    g_pending_meta.provisioned = 1;
    make_act_perm_object_id(g_pending_meta.block_index, g_pending_meta.location_id, "meta", meta_id, sizeof(meta_id));
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                     meta_id, strlen(meta_id),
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

TEE_Result llm_tz_act_perm_store_read_meta(uint32_t block_index,
                                           uint32_t location_id,
                                           struct llm_tz_act_perm_meta *meta)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    size_t read_bytes = 0;
    char meta_id[64];

    if (!meta) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    make_act_perm_object_id(block_index, location_id, "meta", meta_id, sizeof(meta_id));
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   meta_id, strlen(meta_id),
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
    return validate_act_perm_meta(meta);
}

TEE_Result llm_tz_act_perm_inverse_channels(uint32_t block_index,
                                            uint32_t location_id,
                                            uint32_t n_tokens,
                                            uint32_t channels,
                                            const float *input,
                                            uint32_t input_size,
                                            float *output,
                                            uint32_t output_size)
{
    struct llm_tz_act_perm_meta meta;
    TEE_Result res;
    uint32_t bytes;
    uint32_t bytes_data;
    void *data;
    const struct llm_tz_act_perm_blob_header *header;
    const uint16_t *perm;

    if (!input || !output || n_tokens == 0) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = llm_tz_act_perm_store_read_meta(block_index, location_id, &meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (n_tokens > meta.max_runtime_tokens || channels != meta.channels) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    bytes = n_tokens * channels * sizeof(float);
    if (input_size != bytes || output_size != bytes) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }

    bytes_data = (uint32_t)meta.data_size_bytes;
    data = TEE_Malloc(bytes_data, 0);
    if (!data) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    res = read_perm_data(block_index, location_id, data, bytes_data);
    if (res != TEE_SUCCESS) {
        TEE_Free(data);
        return res;
    }
    header = (const struct llm_tz_act_perm_blob_header *)data;
    perm = (const uint16_t *)(header + 1);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t old_c = 0; old_c < channels; ++old_c) {
            output[(size_t)t * channels + old_c] = input[(size_t)t * channels + perm[old_c]];
        }
    }
    TEE_Free(data);
    return TEE_SUCCESS;
}

TEE_Result llm_tz_act_perm_forward_channels(uint32_t block_index,
                                            uint32_t location_id,
                                            uint32_t *output,
                                            uint32_t output_size)
{
    struct llm_tz_act_perm_meta meta;
    TEE_Result res;
    uint32_t bytes_data;
    void *data;
    const struct llm_tz_act_perm_blob_header *header;
    const uint16_t *inv_perm;

    if (!output) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = llm_tz_act_perm_store_read_meta(block_index, location_id, &meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (output_size != meta.channels * sizeof(uint32_t)) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    bytes_data = (uint32_t)meta.data_size_bytes;
    data = TEE_Malloc(bytes_data, 0);
    if (!data) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    res = read_perm_data(block_index, location_id, data, bytes_data);
    if (res != TEE_SUCCESS) {
        TEE_Free(data);
        return res;
    }
    header = (const struct llm_tz_act_perm_blob_header *)data;
    inv_perm = (const uint16_t *)(header + 1) + meta.channels;
    for (uint32_t i = 0; i < meta.channels; ++i) {
        output[i] = inv_perm[i];
    }
    TEE_Free(data);
    return TEE_SUCCESS;
}
