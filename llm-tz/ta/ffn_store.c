#include <arm_neon.h>
#include <stdio.h>
#include <string.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include "ffn_store.h"

static struct llm_tz_ffn_meta g_pending_meta;
static uint32_t g_write_offset;
static uint32_t g_in_progress;
static struct llm_tz_ffn_fm_meta g_pending_fm_meta;
static uint32_t g_fm_write_offset;
static uint32_t g_fm_in_progress;

#define LLM_TZ_FFN_SECRET_SHARD_BYTES (768u * 1024u)
#define LLM_TZ_FFN_MAX_SECRET_SHARDS  64u

struct ffn_fm_cache_entry {
    uint32_t valid;
    struct llm_tz_ffn_fm_shape_meta shape;
    float *a;
    float *b;
};

struct ffn_meta_cache_entry {
    uint32_t valid;
    struct llm_tz_ffn_meta meta;
};

static struct ffn_fm_cache_entry g_fm_cache[LLM_TZ_FFN_FM_MAX_SHAPES];
static struct ffn_meta_cache_entry g_meta_cache[LLM_TZ_MAX_FFN_BLOCKS];
static float *g_swiglu_up_scratch;
static uint32_t g_swiglu_up_scratch_bytes;
static float g_silu_sigmoid_lut[4097];
static uint32_t g_silu_sigmoid_lut_ready;

static uint64_t g_profile_fm_calls;
static uint64_t g_profile_fm_load_shape_us;
static uint64_t g_profile_fm_alloc_tmp_us;
static uint64_t g_profile_fm_copy_public_us;
static uint64_t g_profile_fm_xa_us;
static uint64_t g_profile_fm_tmpb_us;
static uint64_t g_profile_swiglu_calls;
static uint64_t g_profile_swiglu_alloc_us;
static uint64_t g_profile_swiglu_silu_us;

static uint64_t tee_time_us(void)
{
    TEE_Time now;

    TEE_GetSystemTime(&now);
    return (uint64_t)now.seconds * 1000000ull + (uint64_t)now.millis * 1000ull;
}

void llm_tz_ffn_profile_print(void)
{
    if (g_profile_fm_calls) {
        printf("LLM_TZ_PROFILE_TA\tfm_calls=%llu\tload_shape_ms=%.3f\talloc_tmp_ms=%.3f\tcopy_public_ms=%.3f\txa_ms=%.3f\ttmpb_ms=%.3f\n",
               (unsigned long long)g_profile_fm_calls,
               (double)g_profile_fm_load_shape_us / 1000.0,
               (double)g_profile_fm_alloc_tmp_us / 1000.0,
               (double)g_profile_fm_copy_public_us / 1000.0,
               (double)g_profile_fm_xa_us / 1000.0,
               (double)g_profile_fm_tmpb_us / 1000.0);
    }
    if (g_profile_swiglu_calls) {
        printf("LLM_TZ_PROFILE_TA\tswiglu_calls=%llu\talloc_ms=%.3f\tsilu_ms=%.3f\n",
               (unsigned long long)g_profile_swiglu_calls,
               (double)g_profile_swiglu_alloc_us / 1000.0,
               (double)g_profile_swiglu_silu_us / 1000.0);
    }
}

void llm_tz_ffn_profile_snapshot(struct llm_tz_ffn_profile *profile)
{
    if (!profile) {
        return;
    }
    profile->fm_calls = g_profile_fm_calls;
    profile->fm_load_shape_us = g_profile_fm_load_shape_us;
    profile->fm_alloc_tmp_us = g_profile_fm_alloc_tmp_us;
    profile->fm_copy_public_us = g_profile_fm_copy_public_us;
    profile->fm_xa_us = g_profile_fm_xa_us;
    profile->fm_tmpb_us = g_profile_fm_tmpb_us;
    profile->swiglu_calls = g_profile_swiglu_calls;
    profile->swiglu_alloc_us = g_profile_swiglu_alloc_us;
    profile->swiglu_silu_us = g_profile_swiglu_silu_us;
}

static void make_ffn_object_id(uint32_t block_index, const char *suffix, char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "llm_tz_ffn_%u.%s", block_index, suffix);
}

static void make_ffn_secret_shard_id(uint32_t block_index, uint32_t shard_index,
                                     char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "llm_tz_ffn_%u.secret.%u", block_index, shard_index);
}

static void make_ffn_fm_object_id(const char *suffix, char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "llm_tz_ffn_fm.%s", suffix);
}

static void make_ffn_fm_secret_shard_id(uint32_t shard_index, char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "llm_tz_ffn_fm.secret.%u", shard_index);
}

static void clear_fm_cache(void)
{
    for (uint32_t i = 0; i < LLM_TZ_FFN_FM_MAX_SHAPES; ++i) {
        TEE_Free(g_fm_cache[i].a);
        TEE_Free(g_fm_cache[i].b);
        TEE_MemFill(&g_fm_cache[i], 0, sizeof(g_fm_cache[i]));
    }
    TEE_Free(g_swiglu_up_scratch);
    g_swiglu_up_scratch = NULL;
    g_swiglu_up_scratch_bytes = 0;
}

static TEE_Result ensure_swiglu_up_scratch(uint32_t size, float **scratch, uint32_t profile)
{
    uint64_t start_us = 0;
    float *buf;

    if (!scratch || size == 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    if (g_swiglu_up_scratch && g_swiglu_up_scratch_bytes >= size) {
        *scratch = g_swiglu_up_scratch;
        return TEE_SUCCESS;
    }

    if (profile) {
        start_us = tee_time_us();
    }
    buf = TEE_Malloc(size, 0);
    if (profile) {
        g_profile_swiglu_alloc_us += tee_time_us() - start_us;
    }
    if (!buf) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    TEE_Free(g_swiglu_up_scratch);
    g_swiglu_up_scratch = buf;
    g_swiglu_up_scratch_bytes = size;
    *scratch = g_swiglu_up_scratch;
    return TEE_SUCCESS;
}

static void invalidate_meta_cache(uint32_t block_index)
{
    if (block_index < LLM_TZ_MAX_FFN_BLOCKS) {
        TEE_MemFill(&g_meta_cache[block_index], 0, sizeof(g_meta_cache[block_index]));
    }
}

static void update_meta_cache(const struct llm_tz_ffn_meta *meta)
{
    if (meta && meta->block_index < LLM_TZ_MAX_FFN_BLOCKS && meta->provisioned == 1) {
        g_meta_cache[meta->block_index].meta = *meta;
        g_meta_cache[meta->block_index].valid = 1;
    }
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

static TEE_Result validate_tensor_meta(const struct llm_tz_ffn_tensor_meta *t, uint32_t rank)
{
    if (!t || t->k == 0 || t->n == 0 || t->rank != rank) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (t->factor_mode == LLM_TZ_FFN_FACTOR_MODE_ORIGINAL) {
        return !rank && !t->a_bytes && !t->b_bytes && !t->fm_terms ?
            TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
    }
    if (!rank)
        return LLM_TZ_ERR_BAD_FORMAT;
    if (t->factor_mode == LLM_TZ_FFN_FACTOR_MODE_FM) {
        if (t->fm_shape_class >= LLM_TZ_FFN_FM_MAX_SHAPES ||
            t->fm_terms == 0 || t->fm_terms > LLM_TZ_FFN_FM_MAX_TERMS) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        return TEE_SUCCESS;
    }
    if (t->factor_mode != LLM_TZ_FFN_FACTOR_MODE_LOW_RANK) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (t->a_bytes != (uint64_t)t->k * rank * sizeof(float)) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (t->b_bytes != (uint64_t)rank * t->n * sizeof(float)) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return TEE_SUCCESS;
}

static TEE_Result validate_ffn_meta(const struct llm_tz_ffn_meta *meta)
{
    uint64_t end = 0;
    uint32_t low_rank_tensors = 0;

    if (!meta || meta->version != LLM_TZ_FFN_META_VERSION ||
        meta->block_index >= LLM_TZ_MAX_FFN_BLOCKS) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
        TEE_Result res = validate_tensor_meta(&meta->tensors[i], meta->rank);
        if (res != TEE_SUCCESS) {
            return res;
        }
        if (meta->tensors[i].factor_mode == LLM_TZ_FFN_FACTOR_MODE_FM ||
            meta->tensors[i].factor_mode == LLM_TZ_FFN_FACTOR_MODE_ORIGINAL) {
            continue;
        }
        low_rank_tensors++;
        if (meta->tensors[i].a_offset + meta->tensors[i].a_bytes > meta->data_size_bytes ||
            meta->tensors[i].b_offset + meta->tensors[i].b_bytes > meta->data_size_bytes) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if (meta->tensors[i].a_offset + meta->tensors[i].a_bytes > end) {
            end = meta->tensors[i].a_offset + meta->tensors[i].a_bytes;
        }
        if (meta->tensors[i].b_offset + meta->tensors[i].b_bytes > end) {
            end = meta->tensors[i].b_offset + meta->tensors[i].b_bytes;
        }
    }
    if (low_rank_tensors == 0) {
        return meta->data_size_bytes == 0 ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
    }
    return end == meta->data_size_bytes ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static TEE_Result validate_fm_meta(const struct llm_tz_ffn_fm_meta *meta)
{
    uint64_t end = 0;

    if (!meta || meta->version != LLM_TZ_FFN_META_VERSION ||
        meta->rank == 0 || meta->data_size_bytes == 0 ||
        meta->n_shape_classes == 0 || meta->n_shape_classes > LLM_TZ_FFN_FM_MAX_SHAPES) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    for (uint32_t i = 0; i < meta->n_shape_classes; ++i) {
        const struct llm_tz_ffn_fm_shape_meta *s = &meta->shapes[i];
        if (s->shape_class >= LLM_TZ_FFN_FM_MAX_SHAPES ||
            s->k == 0 || s->n == 0 || s->rank != meta->rank || s->count == 0) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if (s->a_bytes != (uint64_t)s->count * s->k * s->rank * sizeof(float) ||
            s->b_bytes != (uint64_t)s->count * s->rank * s->n * sizeof(float)) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if (s->a_offset + s->a_bytes > meta->data_size_bytes ||
            s->b_offset + s->b_bytes > meta->data_size_bytes) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if (s->a_offset + s->a_bytes > end) {
            end = s->a_offset + s->a_bytes;
        }
        if (s->b_offset + s->b_bytes > end) {
            end = s->b_offset + s->b_bytes;
        }
    }
    return end == meta->data_size_bytes ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

TEE_Result llm_tz_ffn_store_begin(const struct llm_tz_ffn_meta *meta)
{
    TEE_Result res = validate_ffn_meta(meta);
    char meta_id[64];
    char secret_id[64];
    if (res != TEE_SUCCESS) {
        return res;
    }
    invalidate_meta_cache(meta->block_index);
    make_ffn_object_id(meta->block_index, "meta", meta_id, sizeof(meta_id));
    make_ffn_object_id(meta->block_index, "secret", secret_id, sizeof(secret_id));

    res = delete_object_if_exists(meta_id);
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = delete_object_if_exists(secret_id);
    if (res != TEE_SUCCESS) {
        return res;
    }
    for (uint32_t i = 0; i < LLM_TZ_FFN_MAX_SECRET_SHARDS; ++i) {
        make_ffn_secret_shard_id(meta->block_index, i, secret_id, sizeof(secret_id));
        res = delete_object_if_exists(secret_id);
        if (res != TEE_SUCCESS) {
            return res;
        }
    }

    TEE_MemMove(&g_pending_meta, meta, sizeof(g_pending_meta));
    g_pending_meta.provisioned = 0;
    g_write_offset = 0;
    g_in_progress = 1;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_ffn_store_write(uint32_t offset, const void *data, uint32_t size)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char secret_id[64];
    const uint8_t *src = (const uint8_t *)data;

    if (!g_in_progress || offset != g_write_offset) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if ((uint64_t)offset + size > g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    while (size > 0) {
        uint32_t shard_index = offset / LLM_TZ_FFN_SECRET_SHARD_BYTES;
        uint32_t shard_offset = offset % LLM_TZ_FFN_SECRET_SHARD_BYTES;
        uint32_t chunk = LLM_TZ_FFN_SECRET_SHARD_BYTES - shard_offset;

        if (shard_index >= LLM_TZ_FFN_MAX_SECRET_SHARDS) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if (chunk > size) {
            chunk = size;
        }

        make_ffn_secret_shard_id(g_pending_meta.block_index, shard_index, secret_id, sizeof(secret_id));
        res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                       secret_id, strlen(secret_id),
                                       TEE_DATA_FLAG_ACCESS_WRITE |
                                           TEE_DATA_FLAG_ACCESS_READ,
                                       &obj);
        if (res == TEE_ERROR_ITEM_NOT_FOUND) {
            if (shard_offset != 0) {
                return LLM_TZ_ERR_BAD_STATE;
            }
            res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                             secret_id, strlen(secret_id),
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
        res = TEE_SeekObjectData(obj, shard_offset, TEE_DATA_SEEK_SET);
        if (res == TEE_SUCCESS) {
            res = TEE_WriteObjectData(obj, src, chunk);
        }
        TEE_CloseObject(obj);
        if (res != TEE_SUCCESS) {
            return res;
        }

        offset += chunk;
        src += chunk;
        size -= chunk;
    }

    g_write_offset = offset;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_ffn_store_commit(void)
{
    TEE_ObjectHandle meta_obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char meta_id[64];

    if (!g_in_progress || (uint64_t)g_write_offset != g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    g_pending_meta.provisioned = 1;
    make_ffn_object_id(g_pending_meta.block_index, "meta", meta_id, sizeof(meta_id));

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
        update_meta_cache(&g_pending_meta);
    }

    g_in_progress = 0;
    return res;
}

TEE_Result llm_tz_ffn_fm_store_begin(const struct llm_tz_ffn_fm_meta *meta)
{
    TEE_Result res = validate_fm_meta(meta);
    char object_id[64];
    if (res != TEE_SUCCESS) {
        return res;
    }

    clear_fm_cache();

    make_ffn_fm_object_id("meta", object_id, sizeof(object_id));
    res = delete_object_if_exists(object_id);
    if (res != TEE_SUCCESS) {
        return res;
    }
    for (uint32_t i = 0; i < LLM_TZ_FFN_MAX_SECRET_SHARDS; ++i) {
        make_ffn_fm_secret_shard_id(i, object_id, sizeof(object_id));
        res = delete_object_if_exists(object_id);
        if (res != TEE_SUCCESS) {
            return res;
        }
    }

    TEE_MemMove(&g_pending_fm_meta, meta, sizeof(g_pending_fm_meta));
    g_pending_fm_meta.provisioned = 0;
    g_fm_write_offset = 0;
    g_fm_in_progress = 1;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_ffn_fm_store_write(uint32_t offset, const void *data, uint32_t size)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char secret_id[64];
    const uint8_t *src = (const uint8_t *)data;

    if (!g_fm_in_progress || offset != g_fm_write_offset) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if ((uint64_t)offset + size > g_pending_fm_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    while (size > 0) {
        uint32_t shard_index = offset / LLM_TZ_FFN_SECRET_SHARD_BYTES;
        uint32_t shard_offset = offset % LLM_TZ_FFN_SECRET_SHARD_BYTES;
        uint32_t chunk = LLM_TZ_FFN_SECRET_SHARD_BYTES - shard_offset;

        if (shard_index >= LLM_TZ_FFN_MAX_SECRET_SHARDS) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if (chunk > size) {
            chunk = size;
        }

        make_ffn_fm_secret_shard_id(shard_index, secret_id, sizeof(secret_id));
        res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                       secret_id, strlen(secret_id),
                                       TEE_DATA_FLAG_ACCESS_WRITE |
                                           TEE_DATA_FLAG_ACCESS_READ,
                                       &obj);
        if (res == TEE_ERROR_ITEM_NOT_FOUND) {
            if (shard_offset != 0) {
                return LLM_TZ_ERR_BAD_STATE;
            }
            res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                             secret_id, strlen(secret_id),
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
        res = TEE_SeekObjectData(obj, shard_offset, TEE_DATA_SEEK_SET);
        if (res == TEE_SUCCESS) {
            res = TEE_WriteObjectData(obj, src, chunk);
        }
        TEE_CloseObject(obj);
        if (res != TEE_SUCCESS) {
            return res;
        }

        offset += chunk;
        src += chunk;
        size -= chunk;
    }

    g_fm_write_offset = offset;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_ffn_fm_store_commit(void)
{
    TEE_ObjectHandle meta_obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char meta_id[64];

    if (!g_fm_in_progress || (uint64_t)g_fm_write_offset != g_pending_fm_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_STATE;
    }

    g_pending_fm_meta.provisioned = 1;
    make_ffn_fm_object_id("meta", meta_id, sizeof(meta_id));

    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                     meta_id, strlen(meta_id),
                                     TEE_DATA_FLAG_ACCESS_WRITE |
                                         TEE_DATA_FLAG_ACCESS_READ |
                                         TEE_DATA_FLAG_ACCESS_WRITE_META |
                                         TEE_DATA_FLAG_OVERWRITE,
                                     TEE_HANDLE_NULL,
                                     &g_pending_fm_meta, sizeof(g_pending_fm_meta),
                                     &meta_obj);
    if (res == TEE_SUCCESS) {
        TEE_CloseObject(meta_obj);
    }

    g_fm_in_progress = 0;
    return res;
}

TEE_Result llm_tz_ffn_store_read_meta(uint32_t block_index, struct llm_tz_ffn_meta *meta)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read_bytes = 0;
    char meta_id[64];

    if (block_index >= LLM_TZ_MAX_FFN_BLOCKS) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (g_meta_cache[block_index].valid) {
        *meta = g_meta_cache[block_index].meta;
        return TEE_SUCCESS;
    }
    make_ffn_object_id(block_index, "meta", meta_id, sizeof(meta_id));
    TEE_Result res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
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
    res = validate_ffn_meta(meta);
    if (res == TEE_SUCCESS) {
        update_meta_cache(meta);
    }
    return res;
}

static TEE_Result read_secret(uint32_t block_index, uint64_t offset, void *dst, uint64_t size)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char secret_id[64];
    uint8_t *out = (uint8_t *)dst;

    while (size > 0) {
        uint32_t shard_index = (uint32_t)(offset / LLM_TZ_FFN_SECRET_SHARD_BYTES);
        uint32_t shard_offset = (uint32_t)(offset % LLM_TZ_FFN_SECRET_SHARD_BYTES);
        uint32_t chunk = LLM_TZ_FFN_SECRET_SHARD_BYTES - shard_offset;
        size_t read_bytes;

        if (shard_index >= LLM_TZ_FFN_MAX_SECRET_SHARDS) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if ((uint64_t)chunk > size) {
            chunk = (uint32_t)size;
        }

        make_ffn_secret_shard_id(block_index, shard_index, secret_id, sizeof(secret_id));
        res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                       secret_id, strlen(secret_id),
                                       TEE_DATA_FLAG_ACCESS_READ,
                                       &obj);
        if (res == TEE_ERROR_ITEM_NOT_FOUND && shard_index == 0) {
            make_ffn_object_id(block_index, "secret", secret_id, sizeof(secret_id));
            res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                           secret_id, strlen(secret_id),
                                           TEE_DATA_FLAG_ACCESS_READ,
                                           &obj);
        }
        if (res != TEE_SUCCESS) {
            return res;
        }
        res = TEE_SeekObjectData(obj, shard_offset, TEE_DATA_SEEK_SET);
        if (res == TEE_SUCCESS) {
            read_bytes = chunk;
            res = TEE_ReadObjectData(obj, out, read_bytes, &read_bytes);
            if (res == TEE_SUCCESS && read_bytes != chunk) {
                res = LLM_TZ_ERR_BAD_FORMAT;
            }
        }
        TEE_CloseObject(obj);
        if (res != TEE_SUCCESS) {
            return res;
        }

        offset += chunk;
        out += chunk;
        size -= chunk;
    }
    return TEE_SUCCESS;
}

static TEE_Result read_fm_meta(struct llm_tz_ffn_fm_meta *meta)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read_bytes = 0;
    char meta_id[64];

    make_ffn_fm_object_id("meta", meta_id, sizeof(meta_id));
    TEE_Result res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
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
    return validate_fm_meta(meta);
}

static TEE_Result read_fm_secret(uint64_t offset, void *dst, uint64_t size)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res;
    char secret_id[64];
    uint8_t *out = (uint8_t *)dst;

    while (size > 0) {
        uint32_t shard_index = (uint32_t)(offset / LLM_TZ_FFN_SECRET_SHARD_BYTES);
        uint32_t shard_offset = (uint32_t)(offset % LLM_TZ_FFN_SECRET_SHARD_BYTES);
        uint32_t chunk = LLM_TZ_FFN_SECRET_SHARD_BYTES - shard_offset;
        size_t read_bytes;

        if (shard_index >= LLM_TZ_FFN_MAX_SECRET_SHARDS) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
        if ((uint64_t)chunk > size) {
            chunk = (uint32_t)size;
        }

        make_ffn_fm_secret_shard_id(shard_index, secret_id, sizeof(secret_id));
        res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                       secret_id, strlen(secret_id),
                                       TEE_DATA_FLAG_ACCESS_READ,
                                       &obj);
        if (res != TEE_SUCCESS) {
            return res;
        }
        res = TEE_SeekObjectData(obj, shard_offset, TEE_DATA_SEEK_SET);
        if (res == TEE_SUCCESS) {
            read_bytes = chunk;
            res = TEE_ReadObjectData(obj, out, read_bytes, &read_bytes);
            if (res == TEE_SUCCESS && read_bytes != chunk) {
                res = LLM_TZ_ERR_BAD_FORMAT;
            }
        }
        TEE_CloseObject(obj);
        if (res != TEE_SUCCESS) {
            return res;
        }

        offset += chunk;
        out += chunk;
        size -= chunk;
    }
    return TEE_SUCCESS;
}

static TEE_Result load_fm_shape(uint32_t shape_class, const struct llm_tz_ffn_fm_shape_meta **shape,
                                const float **a, const float **b)
{
    struct llm_tz_ffn_fm_meta fm_meta;
    struct ffn_fm_cache_entry *entry = NULL;
    TEE_Result res;

    for (uint32_t i = 0; i < LLM_TZ_FFN_FM_MAX_SHAPES; ++i) {
        if (g_fm_cache[i].valid && g_fm_cache[i].shape.shape_class == shape_class) {
            *shape = &g_fm_cache[i].shape;
            *a = g_fm_cache[i].a;
            *b = g_fm_cache[i].b;
            return TEE_SUCCESS;
        }
    }

    res = read_fm_meta(&fm_meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    for (uint32_t i = 0; i < fm_meta.n_shape_classes; ++i) {
        if (fm_meta.shapes[i].shape_class == shape_class) {
            entry = &g_fm_cache[i];
            entry->shape = fm_meta.shapes[i];
            break;
        }
    }
    if (!entry) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    entry->a = TEE_Malloc((size_t)entry->shape.a_bytes, 0);
    entry->b = TEE_Malloc((size_t)entry->shape.b_bytes, 0);
    if (!entry->a || !entry->b) {
        TEE_Free(entry->a);
        TEE_Free(entry->b);
        TEE_MemFill(entry, 0, sizeof(*entry));
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    res = read_fm_secret(entry->shape.a_offset, entry->a, entry->shape.a_bytes);
    if (res == TEE_SUCCESS) {
        res = read_fm_secret(entry->shape.b_offset, entry->b, entry->shape.b_bytes);
    }
    if (res != TEE_SUCCESS) {
        TEE_Free(entry->a);
        TEE_Free(entry->b);
        TEE_MemFill(entry, 0, sizeof(*entry));
        return res;
    }
    entry->valid = 1;
    *shape = &entry->shape;
    *a = entry->a;
    *b = entry->b;
    return TEE_SUCCESS;
}

static TEE_Result load_factors(uint32_t block_index, const struct llm_tz_ffn_tensor_meta *tm,
                               float **a, float **b, uint32_t profile)
{
    TEE_Result res;
    uint64_t start_us = 0;

    if (profile) {
        start_us = tee_time_us();
    }

    *a = TEE_Malloc((size_t)tm->a_bytes, 0);
    *b = TEE_Malloc((size_t)tm->b_bytes, 0);
    if (!*a || !*b) {
        TEE_Free(*a);
        TEE_Free(*b);
        *a = NULL;
        *b = NULL;
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    res = read_secret(block_index, tm->a_offset, *a, tm->a_bytes);
    if (res == TEE_SUCCESS) {
        res = read_secret(block_index, tm->b_offset, *b, tm->b_bytes);
    }
    if (res != TEE_SUCCESS) {
        TEE_Free(*a);
        TEE_Free(*b);
        *a = NULL;
        *b = NULL;
    }
    if (profile) {
        printf("LLM_TZ_PROFILE_TA\tload_factors_block=%u\ttensor=%s\tstatus=0x%x\ta_bytes=%llu\tb_bytes=%llu\telapsed_us=%llu\n",
               block_index,
               tm->tensor_name,
               res,
               (unsigned long long)tm->a_bytes,
               (unsigned long long)tm->b_bytes,
               (unsigned long long)(tee_time_us() - start_us));
    }
    return res;
}

TEE_Result llm_tz_ffn_fm_preload_shapes(void)
{
    struct llm_tz_ffn_fm_meta fm_meta;
    TEE_Result res;

    res = read_fm_meta(&fm_meta);
    if (res != TEE_SUCCESS) {
        return res;
    }
    for (uint32_t i = 0; i < fm_meta.n_shape_classes; ++i) {
        const struct llm_tz_ffn_fm_shape_meta *shape = NULL;
        const float *a = NULL;
        const float *b = NULL;

        res = load_fm_shape(fm_meta.shapes[i].shape_class, &shape, &a, &b);
        if (res != TEE_SUCCESS) {
            return res;
        }
    }
    return TEE_SUCCESS;
}

/* Vectorize independent rank lanes; each lane retains the K reduction order. */
static void fm_xa_rank8_decode(const float *input, const float *a, float *tmp, uint32_t k)
{
    float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);
    for (uint32_t ki = 0; ki < k; ++ki) {
        const float *ar = a + (size_t)ki * 8u;
        lo = vfmaq_n_f32(lo, vld1q_f32(ar), input[ki]);
        hi = vfmaq_n_f32(hi, vld1q_f32(ar + 4), input[ki]);
    }
    vst1q_f32(tmp, lo);
    vst1q_f32(tmp + 4, hi);
}

/* The former O1 prefill used separate multiply/add rounding. */
static void __attribute__((optimize("fp-contract=off")))
fm_xa_rank8_prefill(const float *input, const float *a, float *tmp, uint32_t m, uint32_t k)
{
    uint32_t mi = 0;
    for (; mi + 1 < m; mi += 2) {
        const float *x0 = input + (size_t)mi * k, *x1 = x0 + k;
        float32x4_t lo0 = vdupq_n_f32(0), hi0 = vdupq_n_f32(0);
        float32x4_t lo1 = vdupq_n_f32(0), hi1 = vdupq_n_f32(0);
        for (uint32_t ki = 0; ki < k; ++ki) {
            const float *ar = a + (size_t)ki * 8u;
            float32x4_t lo = vld1q_f32(ar), hi = vld1q_f32(ar + 4);
            lo0 = vaddq_f32(lo0, vmulq_n_f32(lo, x0[ki]));
            hi0 = vaddq_f32(hi0, vmulq_n_f32(hi, x0[ki]));
            lo1 = vaddq_f32(lo1, vmulq_n_f32(lo, x1[ki]));
            hi1 = vaddq_f32(hi1, vmulq_n_f32(hi, x1[ki]));
        }
        vst1q_f32(tmp + (size_t)mi * 8u, lo0);
        vst1q_f32(tmp + (size_t)mi * 8u + 4, hi0);
        vst1q_f32(tmp + (size_t)(mi + 1) * 8u, lo1);
        vst1q_f32(tmp + (size_t)(mi + 1) * 8u + 4, hi1);
    }
    for (; mi < m; ++mi) {
        const float *x = input + (size_t)mi * k;
        float32x4_t lo = vdupq_n_f32(0), hi = vdupq_n_f32(0);
        for (uint32_t ki = 0; ki < k; ++ki) {
            const float *ar = a + (size_t)ki * 8u;
            lo = vaddq_f32(lo, vmulq_n_f32(vld1q_f32(ar), x[ki]));
            hi = vaddq_f32(hi, vmulq_n_f32(vld1q_f32(ar + 4), x[ki]));
        }
        vst1q_f32(tmp + (size_t)mi * 8u, lo);
        vst1q_f32(tmp + (size_t)mi * 8u + 4, hi);
    }
}

static void fm_xa_rank8(const float *input, const float *a, float *tmp, uint32_t m, uint32_t k)
{
    if (m == 1) {
        fm_xa_rank8_decode(input, a, tmp, k);
        return;
    }
    fm_xa_rank8_prefill(input, a, tmp, m, k);
}

/* Four independent output columns, without changing rank reduction order. */
static void fm_tmpb_rank8_decode(const float *tmp, const float *b, const float *public_out, float alpha,
                                 float *real_out, uint32_t n, uint32_t first_term)
{
    float t[8];
    for (uint32_t r = 0; r < 8; ++r)
        t[r] = alpha * tmp[r];
    const float *base = first_term ? public_out : real_out;
    uint32_t ni = 0;
    for (; ni + 3u < n; ni += 4u) {
        /* Preserve the scalar O3 code's initial fused pair. */
        float32x4_t corr = vmulq_n_f32(vld1q_f32(b + n + ni), t[1]);
        corr = vfmaq_n_f32(corr, vld1q_f32(b + ni), t[0]);
        for (uint32_t r = 2; r < 8; ++r)
            corr = vfmaq_n_f32(corr, vld1q_f32(b + (size_t)r * n + ni), t[r]);
        vst1q_f32(real_out + ni, vsubq_f32(vld1q_f32(base + ni), corr));
    }
    for (; ni < n; ++ni) {
        float corr = t[1] * b[n + ni];
        corr = __builtin_fmaf(t[0], b[ni], corr);
        for (uint32_t r = 2; r < 8; ++r)
            corr = __builtin_fmaf(t[r], b[(size_t)r * n + ni], corr);
        real_out[ni] = base[ni] - corr;
    }
}

static void __attribute__((optimize("fp-contract=off")))
fm_tmpb_rank8_prefill(const float *tmp, const float *b, const float *public_out, float alpha,
                      float *real_out, uint32_t m, uint32_t n, uint32_t first_term)
{
    uint32_t mi = 0;
    for (; mi + 1 < m; mi += 2) {
        float t0[8], t1[8];
        for (uint32_t r = 0; r < 8; ++r) {
            t0[r] = alpha * tmp[(size_t)mi * 8u + r];
            t1[r] = alpha * tmp[(size_t)(mi + 1) * 8u + r];
        }
        float *out0 = real_out + (size_t)mi * n, *out1 = out0 + n;
        const float *base0 = first_term ? public_out + (size_t)mi * n : out0;
        const float *base1 = first_term ? public_out + (size_t)(mi + 1) * n : out1;
        uint32_t ni = 0;
        for (; ni + 3u < n; ni += 4u) {
            float32x4_t br = vld1q_f32(b + ni);
            float32x4_t corr0 = vmulq_n_f32(br, t0[0]), corr1 = vmulq_n_f32(br, t1[0]);
            for (uint32_t r = 1; r < 8; ++r) {
                br = vld1q_f32(b + (size_t)r * n + ni);
                corr0 = vaddq_f32(corr0, vmulq_n_f32(br, t0[r]));
                corr1 = vaddq_f32(corr1, vmulq_n_f32(br, t1[r]));
            }
            vst1q_f32(out0 + ni, vsubq_f32(vld1q_f32(base0 + ni), corr0));
            vst1q_f32(out1 + ni, vsubq_f32(vld1q_f32(base1 + ni), corr1));
        }
        for (; ni < n; ++ni) {
            float corr0 = t0[0] * b[ni], corr1 = t1[0] * b[ni];
            for (uint32_t r = 1; r < 8; ++r) {
                float br = b[(size_t)r * n + ni];
                corr0 += t0[r] * br;
                corr1 += t1[r] * br;
            }
            out0[ni] = base0[ni] - corr0;
            out1[ni] = base1[ni] - corr1;
        }
    }
    for (; mi < m; ++mi) {
        float t[8];
        for (uint32_t r = 0; r < 8; ++r)
            t[r] = alpha * tmp[(size_t)mi * 8u + r];
        float *out = real_out + (size_t)mi * n;
        const float *base = first_term ? public_out + (size_t)mi * n : out;
        uint32_t ni = 0;
        for (; ni + 3u < n; ni += 4u) {
            float32x4_t corr = vmulq_n_f32(vld1q_f32(b + ni), t[0]);
            for (uint32_t r = 1; r < 8; ++r)
                corr = vaddq_f32(corr, vmulq_n_f32(vld1q_f32(b + (size_t)r * n + ni), t[r]));
            vst1q_f32(out + ni, vsubq_f32(vld1q_f32(base + ni), corr));
        }
        for (; ni < n; ++ni) {
            float corr = t[0] * b[ni];
            for (uint32_t r = 1; r < 8; ++r)
                corr += t[r] * b[(size_t)r * n + ni];
            out[ni] = base[ni] - corr;
        }
    }
}

static void fm_tmpb_rank8(const float *tmp, const float *b, const float *public_out, float alpha,
                          float *real_out, uint32_t m, uint32_t n, uint32_t first_term)
{
    if (m == 1) {
        fm_tmpb_rank8_decode(tmp, b, public_out, alpha, real_out, n, first_term);
        return;
    }
    fm_tmpb_rank8_prefill(tmp, b, public_out, alpha, real_out, m, n, first_term);
}

static TEE_Result restore_linear_fm(const struct llm_tz_ffn_tensor_meta *tm,
                                    const float *input, uint32_t input_size,
                                    const float *public_out, uint32_t public_size,
                                    float *real_out, uint32_t real_size,
                                    uint32_t profile)
{
    const struct llm_tz_ffn_fm_shape_meta *shape = NULL;
    const float *a_pool = NULL;
    const float *b_pool = NULL;
    float *tmp = NULL;
    TEE_Result res;
    uint32_t m;
    uint64_t start_us = 0;

    if (!tm || !input || !public_out || !real_out) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (input_size % (tm->k * sizeof(float)) != 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    m = input_size / (tm->k * sizeof(float));
    if (m == 0 ||
        public_size != (uint64_t)m * tm->n * sizeof(float) ||
        real_size != (uint64_t)m * tm->n * sizeof(float) ||
        tm->fm_terms == 0 || tm->fm_terms > LLM_TZ_FFN_FM_MAX_TERMS) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }

    if (profile) {
        g_profile_fm_calls++;
        start_us = tee_time_us();
    }
    res = load_fm_shape(tm->fm_shape_class, &shape, &a_pool, &b_pool);
    if (profile) {
        g_profile_fm_load_shape_us += tee_time_us() - start_us;
    }
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (shape->k != tm->k || shape->n != tm->n || shape->rank != tm->rank) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    for (uint32_t term = 0; term < tm->fm_terms; ++term) {
        if (tm->fm_recipe[term].a_index >= shape->count ||
            tm->fm_recipe[term].b_index >= shape->count) {
            return LLM_TZ_ERR_BAD_FORMAT;
        }
    }

    if (profile) {
        start_us = tee_time_us();
    }
    tmp = TEE_Malloc((size_t)m * tm->rank * sizeof(float), 0);
    if (profile) {
        g_profile_fm_alloc_tmp_us += tee_time_us() - start_us;
    }
    if (!tmp) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    for (uint32_t term = 0; term < tm->fm_terms; ++term) {
        const struct llm_tz_ffn_fm_recipe_term *recipe = &tm->fm_recipe[term];
        const float *a = a_pool + (size_t)recipe->a_index * tm->k * tm->rank;
        const float *b = b_pool + (size_t)recipe->b_index * tm->rank * tm->n;
        float alpha = recipe->alpha;

        if (profile) {
            start_us = tee_time_us();
        }
        if (tm->rank == 8) {
            fm_xa_rank8(input, a, tmp, m, tm->k);
        } else {
            for (uint32_t mi = 0; mi < m; ++mi) {
                for (uint32_t ri = 0; ri < tm->rank; ++ri) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < tm->k; ++k) {
                        acc += input[(size_t)mi * tm->k + k] * a[(size_t)k * tm->rank + ri];
                    }
                    tmp[(size_t)mi * tm->rank + ri] = acc;
                }
            }
        }
        if (profile) {
            g_profile_fm_xa_us += tee_time_us() - start_us;
            start_us = tee_time_us();
        }

        if (tm->rank == 8) {
            fm_tmpb_rank8(tmp, b, public_out, alpha, real_out, m, tm->n, term == 0);
        } else {
            for (uint32_t mi = 0; mi < m; ++mi) {
                for (uint32_t ni = 0; ni < tm->n; ++ni) {
                    float corr = 0.0f;
                    for (uint32_t ri = 0; ri < tm->rank; ++ri) {
                        corr += tmp[(size_t)mi * tm->rank + ri] * b[(size_t)ri * tm->n + ni];
                    }
                    if (term == 0) {
                        real_out[(size_t)mi * tm->n + ni] = public_out[(size_t)mi * tm->n + ni] - alpha * corr;
                    } else {
                        real_out[(size_t)mi * tm->n + ni] -= alpha * corr;
                    }
                }
            }
        }
        if (profile) {
            g_profile_fm_tmpb_us += tee_time_us() - start_us;
        }
    }

    TEE_Free(tmp);
    return TEE_SUCCESS;
}

static TEE_Result restore_linear(const struct llm_tz_ffn_tensor_meta *tm,
                                 uint32_t block_index,
                                 const float *input, uint32_t input_size,
                                 const float *public_out, uint32_t public_size,
                                 float *real_out, uint32_t real_size,
                                 uint32_t profile)
{
    float *a = NULL;
    float *b = NULL;
    float *tmp = NULL;
    TEE_Result res;
    uint32_t m;

    if (!tm || !input || !public_out || !real_out) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (tm->factor_mode == LLM_TZ_FFN_FACTOR_MODE_FM) {
        return restore_linear_fm(tm, input, input_size, public_out, public_size, real_out, real_size, profile);
    }
    if (input_size % (tm->k * sizeof(float)) != 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    m = input_size / (tm->k * sizeof(float));
    if (m == 0 ||
        public_size != (uint64_t)m * tm->n * sizeof(float) ||
        real_size != (uint64_t)m * tm->n * sizeof(float)) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }

    if (tm->factor_mode == LLM_TZ_FFN_FACTOR_MODE_ORIGINAL) {
        if (real_out != public_out)
            TEE_MemMove(real_out, public_out, real_size);
        return TEE_SUCCESS;
    }

    tmp = TEE_Malloc((size_t)m * tm->rank * sizeof(float), 0);
    if (!tmp) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    res = load_factors(block_index, tm, &a, &b, profile);
    if (res != TEE_SUCCESS) {
        TEE_Free(tmp);
        return res;
    }

    for (uint32_t mi = 0; mi < m; ++mi) {
        for (uint32_t ri = 0; ri < tm->rank; ++ri) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < tm->k; ++k) {
                acc += input[(size_t)mi * tm->k + k] * a[(size_t)k * tm->rank + ri];
            }
            tmp[(size_t)mi * tm->rank + ri] = acc;
        }
    }

    for (uint32_t mi = 0; mi < m; ++mi) {
        for (uint32_t ni = 0; ni < tm->n; ++ni) {
            float corr = 0.0f;
            for (uint32_t ri = 0; ri < tm->rank; ++ri) {
                corr += tmp[(size_t)mi * tm->rank + ri] * b[(size_t)ri * tm->n + ni];
            }
            real_out[(size_t)mi * tm->n + ni] = public_out[(size_t)mi * tm->n + ni] - corr;
        }
    }

    TEE_Free(tmp);
    TEE_Free(a);
    TEE_Free(b);
    return TEE_SUCCESS;
}

static float local_expf(float x)
{
    if (x < -20.0f) {
        return 0.0f;
    }
    if (x > 20.0f) {
        x = 20.0f;
    }

    float y = 1.0f + x / 256.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        y *= y;
    }
    return y;
}

static float silu(float x)
{
    return x / (1.0f + local_expf(-x));
}

static void init_silu_sigmoid_lut(void)
{
    if (g_silu_sigmoid_lut_ready) {
        return;
    }
    for (uint32_t i = 0; i < 4097u; ++i) {
        float x = -20.0f + (float)i * (40.0f / 4096.0f);
        g_silu_sigmoid_lut[i] = 1.0f / (1.0f + local_expf(-x));
    }
    g_silu_sigmoid_lut_ready = 1;
}

static float silu_fast(float x)
{
    float pos;
    uint32_t idx;
    float frac;
    float a;
    float b;

    if (x <= -20.0f) {
        return 0.0f;
    }
    if (x >= 20.0f) {
        return x;
    }

    pos = (x + 20.0f) * (4096.0f / 40.0f);
    idx = (uint32_t)pos;
    frac = pos - (float)idx;
    a = g_silu_sigmoid_lut[idx];
    b = g_silu_sigmoid_lut[idx + 1u];
    return x * (a + (b - a) * frac);
}

static int swiglu_fm_rank8_supported(const struct llm_tz_ffn_tensor_meta *gate,
                                     const struct llm_tz_ffn_tensor_meta *up)
{
    return gate && up &&
           gate->factor_mode == LLM_TZ_FFN_FACTOR_MODE_FM &&
           up->factor_mode == LLM_TZ_FFN_FACTOR_MODE_FM &&
           gate->rank == 8 && up->rank == 8 &&
           gate->fm_terms == 2 && up->fm_terms == 2 &&
           gate->k == up->k && gate->n == up->n &&
           gate->fm_shape_class == up->fm_shape_class;
}

static TEE_Result restore_swiglu_fm_rank8(const struct llm_tz_ffn_tensor_meta *gate,
                                          const struct llm_tz_ffn_tensor_meta *up,
                                          uint32_t block_index,
                                          const float *x, uint32_t x_size,
                                          const float *gate_public, uint32_t gate_size,
                                          const float *up_public, uint32_t up_size,
                                          float *hidden, uint32_t hidden_size,
                                          float *up_real_override,
                                          uint32_t profile)
{
    uint32_t m;
    uint64_t start_us = 0;
    float *up_real = NULL;
    TEE_Result res;

    if (!swiglu_fm_rank8_supported(gate, up)) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (x_size % (gate->k * sizeof(float)) != 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    m = x_size / (gate->k * sizeof(float));
    if (m == 0 ||
        gate_size != (uint64_t)m * gate->n * sizeof(float) ||
        up_size != (uint64_t)m * up->n * sizeof(float) ||
        hidden_size != (uint64_t)m * gate->n * sizeof(float)) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }

    if (up_real_override) {
        up_real = up_real_override;
    } else {
        res = ensure_swiglu_up_scratch(up_size, &up_real, profile);
        if (res != TEE_SUCCESS) {
            return res;
        }
    }

    res = restore_linear(gate, block_index, x, x_size, gate_public, gate_size, hidden, hidden_size, profile);
    if (res == TEE_SUCCESS) {
        res = restore_linear(up, block_index, x, x_size, up_public, up_size, up_real, up_size, profile);
    }
    if (res == TEE_SUCCESS) {
        if (profile) {
            start_us = tee_time_us();
        }
        init_silu_sigmoid_lut();
        for (uint32_t i = 0; i < (uint32_t)m * gate->n; ++i) {
            hidden[i] = silu_fast(hidden[i]) * up_real[i];
        }
        if (profile) {
            g_profile_swiglu_silu_us += tee_time_us() - start_us;
        }
    }

    return res;
}

TEE_Result llm_tz_ffn_restore_swiglu(const struct llm_tz_ffn_meta *meta,
                                     const float *x, uint32_t x_size,
                                     const float *gate_public, uint32_t gate_size,
                                     const float *up_public, uint32_t up_size,
                                     float *hidden, uint32_t hidden_size,
                                     uint32_t profile)
{
    const struct llm_tz_ffn_tensor_meta *gate = &meta->tensors[0];
    const struct llm_tz_ffn_tensor_meta *up = &meta->tensors[1];
    float *gate_real = NULL;
    float *up_real = NULL;
    uint32_t m;
    TEE_Result res;
    uint64_t start_us = 0;

    if (!meta || !x || !gate_public || !up_public || !hidden) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (gate->k != up->k || gate->n != up->n || x_size % (gate->k * sizeof(float)) != 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    m = x_size / (gate->k * sizeof(float));
    if (gate_size != (uint64_t)m * gate->n * sizeof(float) ||
        up_size != (uint64_t)m * up->n * sizeof(float) ||
        hidden_size != (uint64_t)m * gate->n * sizeof(float)) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }

    if (profile) {
        g_profile_swiglu_calls++;
        start_us = tee_time_us();
    }
    if (swiglu_fm_rank8_supported(gate, up)) {
        return restore_swiglu_fm_rank8(gate, up,
                                       meta->block_index,
                                       x, x_size,
                                       gate_public, gate_size,
                                       up_public, up_size,
                                       hidden, hidden_size,
                                       NULL,
                                       profile);
    }
    gate_real = TEE_Malloc(gate_size, 0);
    up_real = TEE_Malloc(up_size, 0);
    if (profile) {
        g_profile_swiglu_alloc_us += tee_time_us() - start_us;
    }
    if (!gate_real || !up_real) {
        TEE_Free(gate_real);
        TEE_Free(up_real);
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    res = restore_linear(gate, meta->block_index, x, x_size, gate_public, gate_size, gate_real, gate_size, profile);
    if (res == TEE_SUCCESS) {
        res = restore_linear(up, meta->block_index, x, x_size, up_public, up_size, up_real, up_size, profile);
    }
    if (res == TEE_SUCCESS) {
        if (profile) {
            start_us = tee_time_us();
        }
        for (uint32_t i = 0; i < m * gate->n; ++i) {
            hidden[i] = silu(gate_real[i]) * up_real[i];
        }
        if (profile) {
            g_profile_swiglu_silu_us += tee_time_us() - start_us;
        }
    }

    TEE_Free(gate_real);
    TEE_Free(up_real);
    return res;
}

TEE_Result llm_tz_ffn_restore_swiglu_inplace(
    const struct llm_tz_ffn_meta *meta,
    const float *x, uint32_t x_size,
    float *gate, uint32_t gate_size,
    float *up, uint32_t up_size,
    uint32_t profile)
{
    const struct llm_tz_ffn_tensor_meta *gate_meta;
    const struct llm_tz_ffn_tensor_meta *up_meta;
    uint32_t m;
    uint64_t start_us = 0;
    TEE_Result res;

    if (!meta || !x || !gate || !up) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    gate_meta = &meta->tensors[0];
    up_meta = &meta->tensors[1];
    if (profile) {
        g_profile_swiglu_calls++;
    }
    if (swiglu_fm_rank8_supported(gate_meta, up_meta)) {
        return restore_swiglu_fm_rank8(gate_meta, up_meta,
                                       meta->block_index,
                                       x, x_size,
                                       gate, gate_size,
                                       up, up_size,
                                       gate, gate_size,
                                       up,
                                       profile);
    }
    if (gate_meta->k != up_meta->k || gate_meta->n != up_meta->n ||
        x_size % (gate_meta->k * sizeof(float)) != 0) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    m = x_size / (gate_meta->k * sizeof(float));
    if (!m || gate_size != (uint64_t)m * gate_meta->n * sizeof(float) ||
        up_size != (uint64_t)m * up_meta->n * sizeof(float)) {
        return LLM_TZ_ERR_BAD_SHAPE;
    }
    res = restore_linear(gate_meta, meta->block_index,
                         x, x_size, gate, gate_size,
                         gate, gate_size, profile);
    if (res == TEE_SUCCESS) {
        res = restore_linear(up_meta, meta->block_index,
                             x, x_size, up, up_size,
                             up, up_size, profile);
    }
    if (res == TEE_SUCCESS) {
        if (profile) {
            start_us = tee_time_us();
        }
        for (uint32_t i = 0; i < m * gate_meta->n; ++i) {
            gate[i] = silu(gate[i]) * up[i];
        }
        if (profile) {
            g_profile_swiglu_silu_us += tee_time_us() - start_us;
        }
    }
    return res;
}

TEE_Result llm_tz_ffn_restore_down(const struct llm_tz_ffn_meta *meta,
                                   const float *hidden, uint32_t hidden_size,
                                   const float *down_public, uint32_t down_size,
                                   float *out, uint32_t out_size,
                                   uint32_t profile)
{
    if (!meta || !hidden || !down_public || !out) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return restore_linear(&meta->tensors[2], meta->block_index, hidden, hidden_size, down_public, down_size, out, out_size, profile);
}
