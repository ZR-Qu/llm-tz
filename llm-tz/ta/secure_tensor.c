#include <limits.h>
#include <string.h>

#include "secure_tensor.h"

static size_t tensor_type_size(uint32_t type)
{
    switch (type) {
    case LLM_TZ_TENSOR_TYPE_U8:
    case LLM_TZ_TENSOR_TYPE_I8:
        return 1;
    case LLM_TZ_TENSOR_TYPE_I32:
    case LLM_TZ_TENSOR_TYPE_F32:
        return 4;
    default:
        return 0;
    }
}

static bool zero_words(const uint32_t *words, size_t count)
{
    size_t i;

    for (i = 0; i < count; ++i) {
        if (words[i]) {
            return false;
        }
    }
    return true;
}

static bool valid_desc(const struct llm_tz_tensor_desc *desc)
{
    size_t element_size;
    uint64_t elements = 1;
    uint32_t i;

    if (!desc || desc->version != LLM_TZ_TENSOR_DESC_VERSION ||
        !desc->flags || (desc->flags & ~LLM_TZ_TENSOR_FLAGS_MASK) ||
        desc->dims == 0 || desc->dims > LLM_TZ_TENSOR_MAX_DIMS ||
        desc->size_bytes == 0 ||
        desc->size_bytes > LLM_TZ_SECURE_TENSOR_MAX_BYTES ||
        !zero_words(desc->reserved, sizeof(desc->reserved) / sizeof(desc->reserved[0]))) {
        return false;
    }
    element_size = tensor_type_size(desc->type);
    if (!element_size) {
        return false;
    }
    for (i = 0; i < LLM_TZ_TENSOR_MAX_DIMS; ++i) {
        if (i >= desc->dims) {
            if (desc->shape[i]) {
                return false;
            }
            continue;
        }
        if (!desc->shape[i] || elements > UINT64_MAX / desc->shape[i]) {
            return false;
        }
        elements *= desc->shape[i];
    }
    return elements <= UINT64_MAX / element_size &&
           elements * element_size == desc->size_bytes;
}

static struct llm_tz_secure_tensor *find_tensor(
    struct llm_tz_secure_tensor_pool *pool, llm_tz_tensor_handle handle)
{
    size_t i;

    if (!pool || !handle) {
        return NULL;
    }
    for (i = 0; i < LLM_TZ_SECURE_TENSOR_SLOTS; ++i) {
        if (pool->slots[i].data && pool->slots[i].handle == handle) {
            return &pool->slots[i];
        }
    }
    return NULL;
}

static llm_tz_tensor_handle new_handle(struct llm_tz_secure_tensor_pool *pool)
{
    llm_tz_tensor_handle handle;

    do {
        TEE_GenerateRandom(&handle, sizeof(handle));
    } while (!handle || find_tensor(pool, handle));
    return handle;
}

static void release_tensor(struct llm_tz_secure_tensor_pool *pool,
                           struct llm_tz_secure_tensor *tensor)
{
    size_t size;
    uint32_t generation;

    if (!tensor || !tensor->data) {
        return;
    }
    size = (size_t)tensor->desc.size_bytes;
    generation = tensor->generation + 1;
    if (!generation) {
        generation = 1;
    }
    TEE_MemFill(tensor->data, 0, size);
    TEE_Free(tensor->data);
    if (pool->bytes_used >= size) {
        pool->bytes_used -= size;
    } else {
        pool->bytes_used = 0;
    }
    TEE_MemFill(tensor, 0, sizeof(*tensor));
    tensor->generation = generation;
}

static TEE_Result allocate_tensor(struct llm_tz_secure_tensor_pool *pool,
                                  const struct llm_tz_tensor_desc *desc,
                                  struct llm_tz_secure_tensor **out)
{
    struct llm_tz_secure_tensor *tensor = NULL;
    size_t i;
    uint32_t generation;

    if (!pool || !valid_desc(desc) || !out) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    if (desc->size_bytes > LLM_TZ_SECURE_TENSOR_POOL_BYTES - pool->bytes_used) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    for (i = 0; i < LLM_TZ_SECURE_TENSOR_SLOTS; ++i) {
        if (!pool->slots[i].data) {
            tensor = &pool->slots[i];
            break;
        }
    }
    if (!tensor) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    generation = tensor->generation ? tensor->generation : 1;
    tensor->data = TEE_Malloc((size_t)desc->size_bytes, TEE_MALLOC_FILL_ZERO);
    if (!tensor->data) {
        return TEE_ERROR_OUT_OF_MEMORY;
    }
    tensor->desc = *desc;
    tensor->generation = generation;
    tensor->handle = new_handle(pool);
    pool->bytes_used += (size_t)desc->size_bytes;
    *out = tensor;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_secure_tensor_create_internal(
    struct llm_tz_secure_tensor_pool *pool,
    const struct llm_tz_tensor_desc *desc,
    struct llm_tz_secure_tensor **out)
{
    return allocate_tensor(pool, desc, out);
}

void llm_tz_secure_tensor_destroy_internal(
    struct llm_tz_secure_tensor_pool *pool,
    struct llm_tz_secure_tensor *tensor)
{
    release_tensor(pool, tensor);
}

TEE_Result llm_tz_secure_tensor_lookup(
    struct llm_tz_secure_tensor_pool *pool,
    llm_tz_tensor_handle handle, uint32_t generation,
    uint32_t required_flags, struct llm_tz_secure_tensor **out)
{
    struct llm_tz_secure_tensor *tensor = find_tensor(pool, handle);

    if (!tensor || tensor->generation != generation ||
        (tensor->desc.flags & required_flags) != required_flags || !out) {
        return LLM_TZ_ERR_BAD_HANDLE;
    }
    *out = tensor;
    return TEE_SUCCESS;
}

void llm_tz_secure_tensor_reset(struct llm_tz_secure_tensor_pool *pool)
{
    size_t i;

    if (!pool) {
        return;
    }
    for (i = 0; i < LLM_TZ_SECURE_TENSOR_SLOTS; ++i) {
        release_tensor(pool, &pool->slots[i]);
    }
    pool->bytes_used = 0;
}

TEE_Result llm_tz_secure_tensor_create(struct llm_tz_secure_tensor_pool *pool,
                                       uint32_t param_types,
                                       TEE_Param params[4])
{
    const uint32_t expected =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    const struct llm_tz_tensor_desc *desc = params[0].memref.buffer;
    struct llm_tz_secure_tensor *tensor = NULL;
    TEE_Result res;

    if (param_types != expected || !desc ||
        params[0].memref.size != sizeof(*desc)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = allocate_tensor(pool, desc, &tensor);
    if (res) {
        return res;
    }
    params[1].value.a = tensor->handle;
    params[1].value.b = tensor->generation;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_secure_tensor_import(struct llm_tz_secure_tensor_pool *pool,
                                       uint32_t param_types,
                                       TEE_Param params[4])
{
    const uint32_t expected =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_MEMREF_INPUT,
                        TEE_PARAM_TYPE_VALUE_OUTPUT, TEE_PARAM_TYPE_NONE);
    const struct llm_tz_tensor_desc *desc = params[0].memref.buffer;
    struct llm_tz_secure_tensor *tensor = NULL;
    TEE_Result res;

    if (param_types != expected || !desc ||
        params[0].memref.size != sizeof(*desc) ||
        !params[1].memref.buffer || !valid_desc(desc) ||
        params[1].memref.size != desc->size_bytes ||
        !(desc->flags & LLM_TZ_TENSOR_FLAG_READ)) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = allocate_tensor(pool, desc, &tensor);
    if (res) {
        return res;
    }
    TEE_MemMove(tensor->data, params[1].memref.buffer,
                (size_t)desc->size_bytes);
    params[2].value.a = tensor->handle;
    params[2].value.b = tensor->generation;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_secure_tensor_export(struct llm_tz_secure_tensor_pool *pool,
                                       uint32_t param_types,
                                       TEE_Param params[4])
{
    const uint32_t expected =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    struct llm_tz_secure_tensor *tensor;

    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    tensor = find_tensor(pool, params[0].value.a);
    if (!tensor || params[0].value.b != tensor->generation) {
        return LLM_TZ_ERR_BAD_HANDLE;
    }
    if (!(tensor->desc.flags & LLM_TZ_TENSOR_FLAG_EXPORT)) {
        return TEE_ERROR_ACCESS_DENIED;
    }
    if (params[1].memref.size < tensor->desc.size_bytes) {
        params[1].memref.size = (size_t)tensor->desc.size_bytes;
        return TEE_ERROR_SHORT_BUFFER;
    }
    TEE_MemMove(params[1].memref.buffer, tensor->data,
                (size_t)tensor->desc.size_bytes);
    params[1].memref.size = (size_t)tensor->desc.size_bytes;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_secure_tensor_destroy(struct llm_tz_secure_tensor_pool *pool,
                                        uint32_t param_types,
                                        TEE_Param params[4])
{
    const uint32_t expected =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
                        TEE_PARAM_TYPE_NONE);
    struct llm_tz_secure_tensor *tensor;

    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    tensor = find_tensor(pool, params[0].value.a);
    if (!tensor || params[0].value.b != tensor->generation) {
        return LLM_TZ_ERR_BAD_HANDLE;
    }
    release_tensor(pool, tensor);
    return TEE_SUCCESS;
}

TEE_Result llm_tz_secure_tensor_get_info(struct llm_tz_secure_tensor_pool *pool,
                                         uint32_t param_types,
                                         TEE_Param params[4])
{
    const uint32_t expected =
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
                        TEE_PARAM_TYPE_MEMREF_OUTPUT,
                        TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
    struct llm_tz_secure_tensor *tensor;
    struct llm_tz_tensor_info info;

    if (param_types != expected) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    tensor = find_tensor(pool, params[0].value.a);
    if (!tensor || params[0].value.b != tensor->generation) {
        return LLM_TZ_ERR_BAD_HANDLE;
    }
    if (params[1].memref.size < sizeof(info)) {
        params[1].memref.size = sizeof(info);
        return TEE_ERROR_SHORT_BUFFER;
    }
    TEE_MemFill(&info, 0, sizeof(info));
    info.desc = tensor->desc;
    info.handle = tensor->handle;
    info.generation = tensor->generation;
    TEE_MemMove(params[1].memref.buffer, &info, sizeof(info));
    params[1].memref.size = sizeof(info);
    return TEE_SUCCESS;
}
