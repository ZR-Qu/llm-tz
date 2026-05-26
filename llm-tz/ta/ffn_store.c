#include <stdio.h>
#include <string.h>

#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>

#include "ffn_store.h"

static struct llm_tz_ffn_meta g_pending_meta;
static uint32_t g_write_offset;
static uint32_t g_in_progress;

static void make_ffn_object_id(uint32_t block_index, const char *suffix, char *object_id, size_t object_id_size)
{
    snprintf(object_id, object_id_size, "llm_tz_ffn_%u.%s", block_index, suffix);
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

    if (!meta || meta->version != LLM_TZ_FFN_META_VERSION ||
        meta->block_index >= LLM_TZ_MAX_FFN_BLOCKS || meta->rank == 0 || meta->data_size_bytes == 0) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
        TEE_Result res = validate_tensor_meta(&meta->tensors[i], meta->rank);
        if (res != TEE_SUCCESS) {
            return res;
        }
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

    if (!g_in_progress || offset != g_write_offset) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    if ((uint64_t)offset + size > g_pending_meta.data_size_bytes) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }

    make_ffn_object_id(g_pending_meta.block_index, "secret", secret_id, sizeof(secret_id));

    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   secret_id, strlen(secret_id),
                                   TEE_DATA_FLAG_ACCESS_WRITE |
                                       TEE_DATA_FLAG_ACCESS_READ,
                                   &obj);
    if (res == TEE_ERROR_ITEM_NOT_FOUND) {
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
    }

    g_in_progress = 0;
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
    return validate_ffn_meta(meta);
}

static TEE_Result read_secret(uint32_t block_index, uint64_t offset, void *dst, uint64_t size)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read_bytes = 0;
    char secret_id[64];

    make_ffn_object_id(block_index, "secret", secret_id, sizeof(secret_id));
    TEE_Result res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                              secret_id, strlen(secret_id),
                                              TEE_DATA_FLAG_ACCESS_READ,
                                              &obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_SeekObjectData(obj, (int32_t)offset, TEE_DATA_SEEK_SET);
    if (res == TEE_SUCCESS) {
        res = TEE_ReadObjectData(obj, dst, (size_t)size, &read_bytes);
    }
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    return read_bytes == size ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static TEE_Result load_factors(uint32_t block_index, const struct llm_tz_ffn_tensor_meta *tm, float **a, float **b)
{
    TEE_Result res;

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
    return res;
}

static TEE_Result restore_linear(const struct llm_tz_ffn_tensor_meta *tm,
                                 uint32_t block_index,
                                 const float *input, uint32_t input_size,
                                 const float *public_out, uint32_t public_size,
                                 float *real_out, uint32_t real_size)
{
    float *a = NULL;
    float *b = NULL;
    float *tmp = NULL;
    TEE_Result res;
    uint32_t m;

    if (!tm || !input || !public_out || !real_out) {
        return LLM_TZ_ERR_BAD_FORMAT;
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

    tmp = TEE_Malloc((size_t)m * tm->rank * sizeof(float), 0);
    if (!tmp) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    res = load_factors(block_index, tm, &a, &b);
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

TEE_Result llm_tz_ffn_restore_swiglu(const struct llm_tz_ffn_meta *meta,
                                     const float *x, uint32_t x_size,
                                     const float *gate_public, uint32_t gate_size,
                                     const float *up_public, uint32_t up_size,
                                     float *hidden, uint32_t hidden_size)
{
    const struct llm_tz_ffn_tensor_meta *gate = &meta->tensors[0];
    const struct llm_tz_ffn_tensor_meta *up = &meta->tensors[1];
    float *gate_real = NULL;
    float *up_real = NULL;
    uint32_t m;
    TEE_Result res;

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

    gate_real = TEE_Malloc(gate_size, 0);
    up_real = TEE_Malloc(up_size, 0);
    if (!gate_real || !up_real) {
        TEE_Free(gate_real);
        TEE_Free(up_real);
        return TEE_ERROR_OUT_OF_MEMORY;
    }

    res = restore_linear(gate, meta->block_index, x, x_size, gate_public, gate_size, gate_real, gate_size);
    if (res == TEE_SUCCESS) {
        res = restore_linear(up, meta->block_index, x, x_size, up_public, up_size, up_real, up_size);
    }
    if (res == TEE_SUCCESS) {
        for (uint32_t i = 0; i < m * gate->n; ++i) {
            hidden[i] = silu(gate_real[i]) * up_real[i];
        }
    }

    TEE_Free(gate_real);
    TEE_Free(up_real);
    return res;
}

TEE_Result llm_tz_ffn_restore_down(const struct llm_tz_ffn_meta *meta,
                                   const float *hidden, uint32_t hidden_size,
                                   const float *down_public, uint32_t down_size,
                                   float *out, uint32_t out_size)
{
    if (!meta || !hidden || !down_public || !out) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return restore_linear(&meta->tensors[2], meta->block_index, hidden, hidden_size, down_public, down_size, out, out_size);
}
