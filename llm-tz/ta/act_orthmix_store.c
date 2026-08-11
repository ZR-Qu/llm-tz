#include <stdio.h>
#include <stddef.h>
#include <string.h>

#include <tee_internal_api.h>

#include "act_orthmix_store.h"
#include "policy_store.h"

#define ORTHMIX_MAGIC 0x324d4f47u /* little-endian "GOM2" */
#define ORTHMIX_HEADER_BYTES 144u
#define ORTHMIX_MAX_BUNDLE_BYTES (16u * 1024u * 1024u)
/* The domain separator is exactly one trailing NUL, matching the offline
 * policy_binding construction.  Do not use a string literal with an explicit
 * '\0' and sizeof(): that would include the compiler-added terminator too. */
static const uint8_t k_orthmix_policy_domain[] = {
    'l', 'l', 'm', '-', 't', 'z', '-', 'p', 'o', 'l', 'i', 'c', 'y', '-',
    'i', 'd', '-', 'v', '1', 0,
};

struct orthmix_cache {
    uint32_t valid;
    uint32_t block_index;
    uint32_t generation;
    uint8_t bundle_sha256[LLM_TZ_SHA256_SIZE];
    uint8_t model_hash[LLM_TZ_SHA256_SIZE];
    uint8_t policy_binding[LLM_TZ_SHA256_SIZE];
    uint8_t runtime_meta_sha256[LLM_TZ_SHA256_SIZE];
    uint32_t *perm;
    float *rotations;
};

static struct llm_tz_act_orthmix_meta g_pending_meta;
static uint32_t g_write_offset;
static uint32_t g_in_progress;
static struct orthmix_cache g_cache[LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS];
static volatile uint32_t g_lock;
static uint64_t g_secure_storage_reads;

static void lock_store(void) { while (__sync_lock_test_and_set(&g_lock, 1)) {} }
static void unlock_store(void) { __sync_lock_release(&g_lock); }

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t read_le64(const uint8_t *p) {
    uint64_t lo = read_le32(p), hi = read_le32(p + 4);
    return lo | (hi << 32);
}
static float read_le_f32(const uint8_t *p) {
    uint32_t u = read_le32(p);
    float value;
    TEE_MemMove(&value, &u, sizeof(value));
    return value;
}
static int finite_f32(float value) {
    uint32_t bits;
    TEE_MemMove(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}
static float abs_f32(float value) { return value < 0.0f ? -value : value; }

static void make_id(uint32_t block, uint32_t location, const char *suffix, char *id, size_t size) {
    snprintf(id, size, "llm_tz_act_orthmix_%u_%u.%s", block, location, suffix);
}

static void make_data_id(uint32_t block, uint32_t location, uint32_t generation,
                         char *id, size_t size) {
    snprintf(id, size, "llm_tz_act_orthmix_%u_%u.data.%u", block, location, generation);
}

static uint64_t expected_bundle_size(uint32_t groups, uint32_t group_size) {
    uint64_t matrices = (uint64_t)groups * group_size * group_size * sizeof(float);
    return ORTHMIX_HEADER_BYTES + (uint64_t)groups * sizeof(uint32_t) + matrices;
}

static int supported_profile(uint32_t channels, uint32_t group_size, uint32_t n_groups) {
    return group_size == LLM_TZ_ACT_ORTHMIX_GROUP_SIZE &&
           (channels == LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_1_7B ||
            channels == LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_4B) &&
           n_groups == channels / group_size;
}

static TEE_Result digest_sha256(const void *data, size_t size, uint8_t out[LLM_TZ_SHA256_SIZE]) {
    TEE_OperationHandle op = TEE_HANDLE_NULL;
    size_t out_len = LLM_TZ_SHA256_SIZE;
    TEE_Result res = TEE_AllocateOperation(&op, TEE_ALG_SHA256, TEE_MODE_DIGEST, 0);
    if (res == TEE_SUCCESS) {
        res = TEE_DigestDoFinal(op, data, size, out, &out_len);
    }
    if (op != TEE_HANDLE_NULL) TEE_FreeOperation(op);
    return res == TEE_SUCCESS && out_len == LLM_TZ_SHA256_SIZE ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static TEE_Result digest_policy_id(const char *policy_id, uint8_t out[LLM_TZ_SHA256_SIZE]) {
    TEE_OperationHandle op = TEE_HANDLE_NULL;
    size_t out_len = LLM_TZ_SHA256_SIZE;
    TEE_Result res;
    if (!policy_id || !memchr(policy_id, '\0', LLM_TZ_POLICY_ID_MAX)) return LLM_TZ_ERR_BAD_FORMAT;
    res = TEE_AllocateOperation(&op, TEE_ALG_SHA256, TEE_MODE_DIGEST, 0);
    if (res == TEE_SUCCESS) TEE_DigestUpdate(op, k_orthmix_policy_domain,
                                              sizeof(k_orthmix_policy_domain));
    if (res == TEE_SUCCESS) res = TEE_DigestDoFinal(op, policy_id, strlen(policy_id), out, &out_len);
    if (op != TEE_HANDLE_NULL) TEE_FreeOperation(op);
    return res == TEE_SUCCESS && out_len == LLM_TZ_SHA256_SIZE ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static TEE_Result validate_meta(const struct llm_tz_act_orthmix_meta *meta) {
    char expected[LLM_TZ_TENSOR_NAME_MAX];
    if (!meta || meta->version != LLM_TZ_ACT_ORTHMIX_META_VERSION ||
        meta->block_index >= LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS ||
        meta->location_id != LLM_TZ_ACT_ORTHMIX_LOCATION_ATTN_OUT_BEFORE_WO ||
        meta->mode != LLM_TZ_ACT_ORTHMIX_MODE_GROUP_ORTHOGONAL_MIX ||
        !supported_profile(meta->channels, meta->group_size, meta->n_groups) ||
        meta->rotation_dtype != LLM_TZ_ACT_ORTHMIX_ROTATION_DTYPE_FP32 ||
        meta->matrix_layout != LLM_TZ_ACT_ORTHMIX_MATRIX_LAYOUT_ROW_MAJOR ||
        meta->bundle_size_bytes != expected_bundle_size(meta->n_groups, meta->group_size) ||
        meta->bundle_size_bytes > ORTHMIX_MAX_BUNDLE_BYTES) return LLM_TZ_ERR_BAD_FORMAT;
    snprintf(expected, sizeof(expected), "blk.%u.attn_output.weight", meta->block_index);
    return strcmp(meta->weight_tensor, expected) == 0 ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static TEE_Result read_data(uint32_t block, uint32_t location, uint32_t generation,
                            void *data, uint32_t size) {
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read = 0;
    char id[64];
    TEE_Result res;
    make_data_id(block, location, generation, id, sizeof(id));
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_READ, &obj);
    if (res != TEE_SUCCESS) return res;
    res = TEE_ReadObjectData(obj, data, size, &read);
    TEE_CloseObject(obj);
    g_secure_storage_reads++;
    return res == TEE_SUCCESS && read == size ? TEE_SUCCESS : LLM_TZ_ERR_BAD_FORMAT;
}

static int hash_is_zero(const uint8_t hash[LLM_TZ_SHA256_SIZE]) {
    uint8_t zero[LLM_TZ_SHA256_SIZE] = { 0 };
    return TEE_MemCompare(hash, zero, sizeof(zero)) == 0;
}

static int state_identity_equal(const struct llm_tz_act_orthmix_runtime_meta *a,
                                const struct llm_tz_act_orthmix_runtime_meta *b) {
    struct llm_tz_act_orthmix_runtime_meta aa = *a, bb = *b;
    aa.generation = 0;
    bb.generation = 0;
    return TEE_MemCompare(&aa, &bb, sizeof(aa)) == 0;
}

static void invalidate_cache(uint32_t block) {
    struct orthmix_cache *cache = &g_cache[block];
    TEE_Free(cache->perm); TEE_Free(cache->rotations);
    TEE_MemFill(cache, 0, sizeof(*cache));
}

static TEE_Result read_runtime_meta(struct llm_tz_act_orthmix_runtime_meta *state)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    char id[] = "llm_tz_act_orthmix.runtime_meta";
    size_t read = 0;
    TEE_Result res;
    if (!state) return TEE_ERROR_BAD_PARAMETERS;
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_READ, &obj);
    if (res != TEE_SUCCESS) return res;
    res = TEE_ReadObjectData(obj, state, sizeof(*state), &read);
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS || read != sizeof(*state) || state->version != 1 || state->n_blocks != 3 ||
        state->reserved != 0 || state->generation == 0 ||
        hash_is_zero(state->policy_model_hash) || hash_is_zero(state->runtime_meta_sha256) ||
        hash_is_zero(state->policy_binding) || hash_is_zero(state->bundle_sha256[0]) ||
        hash_is_zero(state->bundle_sha256[1]) || hash_is_zero(state->bundle_sha256[2]) ||
        state->block_index[0] != 0 || state->block_index[1] != 13 || state->block_index[2] != 27)
        return LLM_TZ_ERR_BAD_STATE;
    return TEE_SUCCESS;
}

static int runtime_bundle_index(const struct llm_tz_act_orthmix_runtime_meta *state, uint32_t block)
{
    for (uint32_t i = 0; i < state->n_blocks; ++i) if (state->block_index[i] == block) return (int)i;
    return -1;
}

void llm_tz_act_orthmix_session_clear(
    struct llm_tz_act_orthmix_session_state *session_state)
{
    if (session_state) TEE_MemFill(session_state, 0, sizeof(*session_state));
}

static TEE_Result validate_session_meta(const struct llm_tz_act_orthmix_runtime_meta *state,
                                        const struct llm_tz_act_orthmix_meta *meta,
                                        uint32_t state_index,
                                        const struct llm_tz_policy_binding *policy)
{
    if (!state || !meta || !policy || state_index >= state->n_blocks ||
        meta->block_index != state->block_index[state_index] ||
        meta->generation != state->generation ||
        TEE_MemCompare(meta->runtime_meta_sha256, state->runtime_meta_sha256, 32) != 0 ||
        TEE_MemCompare(meta->bundle_sha256, state->bundle_sha256[state_index], 32) != 0 ||
        TEE_MemCompare(meta->model_hash, state->policy_model_hash, 32) != 0 ||
        TEE_MemCompare(meta->policy_binding, state->policy_binding, 32) != 0 ||
        TEE_MemCompare(meta->model_hash, policy->public_model_sha256, 32) != 0) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    return TEE_SUCCESS;
}

TEE_Result llm_tz_act_orthmix_session_prepare(
    struct llm_tz_act_orthmix_session_state *session_state,
    const struct llm_tz_policy_binding *policy)
{
    struct llm_tz_act_orthmix_runtime_meta state;
    struct llm_tz_act_orthmix_meta meta;
    uint8_t binding[LLM_TZ_SHA256_SIZE];
    TEE_Result res;

    if (!session_state || !policy) return TEE_ERROR_BAD_PARAMETERS;
    llm_tz_act_orthmix_session_clear(session_state);
    /* The snapshot belongs solely to this authenticated TEEC session.  A
     * later Provision affects newly opened sessions; it cannot alter this
     * session's already authenticated policy and Meta identity. */
    lock_store();
    res = read_runtime_meta(&state);
    if (res == TEE_SUCCESS &&
        (TEE_MemCompare(state.policy_model_hash, policy->public_model_sha256, 32) != 0 ||
         TEE_MemCompare(state.runtime_meta_sha256, policy->runtime_meta_sha256, 32) != 0)) {
        res = LLM_TZ_ERR_BAD_STATE;
    }
    if (res == TEE_SUCCESS) res = digest_policy_id(policy->policy_id, binding);
    if (res == TEE_SUCCESS && TEE_MemCompare(state.policy_binding, binding, 32) != 0) {
        res = LLM_TZ_ERR_BAD_STATE;
    }
    for (uint32_t i = 0; res == TEE_SUCCESS && i < 3; ++i) {
        res = llm_tz_act_orthmix_store_read_meta(state.block_index[i],
                                                  LLM_TZ_ACT_ORTHMIX_LOCATION_ATTN_OUT_BEFORE_WO,
                                                  &meta);
        if (res == TEE_SUCCESS) res = validate_session_meta(&state, &meta, i, policy);
        if (res == TEE_SUCCESS) session_state->block_meta[i] = meta;
    }
    if (res == TEE_SUCCESS) {
        session_state->runtime_meta = state;
        session_state->ready = 1;
    } else {
        llm_tz_act_orthmix_session_clear(session_state);
    }
    unlock_store();
    return res;
}

static TEE_Result validate_bundle(const uint8_t *blob, uint32_t size,
                                  const struct llm_tz_act_orthmix_meta *meta,
                                  uint32_t *perm_out, float *rot_out) {
    uint32_t i, dst, src;
    uint64_t payload_bytes;
    const uint8_t *payload;
    uint8_t digest[LLM_TZ_SHA256_SIZE];
    uint8_t *seen = NULL;
    TEE_Result res;
    if (!blob || size != meta->bundle_size_bytes || size < ORTHMIX_HEADER_BYTES) return LLM_TZ_ERR_BAD_FORMAT;
    if (read_le32(blob) != ORTHMIX_MAGIC || read_le32(blob + 4) != 2 ||
        read_le32(blob + 8) != meta->mode || read_le32(blob + 12) != meta->block_index ||
        read_le32(blob + 16) != meta->channels || read_le32(blob + 20) != meta->group_size ||
        read_le32(blob + 24) != meta->n_groups || read_le32(blob + 28) != meta->rotation_dtype ||
        read_le32(blob + 32) != meta->matrix_layout || read_le32(blob + 36) != meta->n_groups) return LLM_TZ_ERR_BAD_FORMAT;
    payload_bytes = read_le64(blob + 40);
    if (payload_bytes != size - ORTHMIX_HEADER_BYTES ||
        TEE_MemCompare(blob + 48, meta->model_hash, LLM_TZ_SHA256_SIZE) != 0 ||
        TEE_MemCompare(blob + 80, meta->policy_binding, LLM_TZ_SHA256_SIZE) != 0) return LLM_TZ_ERR_BAD_FORMAT;
    payload = blob + ORTHMIX_HEADER_BYTES;
    res = digest_sha256(payload, (size_t)payload_bytes, digest);
    if (res != TEE_SUCCESS || TEE_MemCompare(digest, blob + 112, LLM_TZ_SHA256_SIZE) != 0) return LLM_TZ_ERR_BAD_FORMAT;
    seen = TEE_Malloc(meta->n_groups, 0);
    if (!seen) return TEE_ERROR_OUT_OF_MEMORY;
    TEE_MemFill(seen, 0, meta->n_groups);
    for (dst = 0; dst < meta->n_groups; ++dst) {
        src = read_le32(payload + dst * 4);
        if (src >= meta->n_groups || seen[src]) { TEE_Free(seen); return LLM_TZ_ERR_BAD_FORMAT; }
        seen[src] = 1;
        if (perm_out) perm_out[dst] = src;
    }
    TEE_Free(seen);
    for (dst = 0; dst < meta->n_groups; ++dst) {
        const uint8_t *matrix = payload + meta->n_groups * 4 + (size_t)dst * 32 * 32 * 4;
        for (i = 0; i < 32 * 32; ++i) {
            float value = read_le_f32(matrix + i * 4);
            if (!finite_f32(value)) return LLM_TZ_ERR_BAD_FORMAT;
            if (rot_out) rot_out[(size_t)dst * 32 * 32 + i] = value;
        }
        for (uint32_t row = 0; row < 32; ++row) for (uint32_t col = 0; col < 32; ++col) {
            float dot = 0.0f, expected = row == col ? 1.0f : 0.0f;
            for (uint32_t k = 0; k < 32; ++k) dot += read_le_f32(matrix + (k * 32 + row) * 4) * read_le_f32(matrix + (k * 32 + col) * 4);
            if (!finite_f32(dot) || abs_f32(dot - expected) > 0.00032f) return LLM_TZ_ERR_BAD_FORMAT;
        }
    }
    return TEE_SUCCESS;
}

TEE_Result llm_tz_act_orthmix_store_begin(const struct llm_tz_act_orthmix_meta *meta) {
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    char pending[64];
    TEE_Result res = validate_meta(meta);
    if (res != TEE_SUCCESS) return res;
    /* Bundle identity comes exclusively from trusted Runtime Meta at Commit. */
    if (meta->provisioned != 0 || meta->generation != 0 ||
        !hash_is_zero(meta->bundle_sha256) || !hash_is_zero(meta->model_hash) ||
        !hash_is_zero(meta->policy_binding) || !hash_is_zero(meta->runtime_meta_sha256))
        return LLM_TZ_ERR_BAD_FORMAT;
    lock_store();
    if (g_in_progress) { unlock_store(); return LLM_TZ_ERR_BAD_STATE; }
    make_id(meta->block_index, meta->location_id, "pending", pending, sizeof(pending));
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE, pending, strlen(pending),
                                     TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ |
                                     TEE_DATA_FLAG_ACCESS_WRITE_META | TEE_DATA_FLAG_OVERWRITE,
                                     TEE_HANDLE_NULL, NULL, 0, &obj);
    if (res == TEE_SUCCESS) TEE_CloseObject(obj);
    if (res == TEE_SUCCESS) {
        g_pending_meta = *meta;
        g_pending_meta.provisioned = 0;
        g_write_offset = 0;
        g_in_progress = 1;
    }
    unlock_store(); return res;
}

TEE_Result llm_tz_act_orthmix_store_write(uint32_t offset, const void *data, uint32_t size) {
    TEE_ObjectHandle obj = TEE_HANDLE_NULL; char id[64]; TEE_Result res;
    if (!data) return TEE_ERROR_BAD_PARAMETERS;
    lock_store();
    if (!g_in_progress || offset != g_write_offset || (uint64_t)offset + size > g_pending_meta.bundle_size_bytes) { unlock_store(); return LLM_TZ_ERR_BAD_STATE; }
    make_id(g_pending_meta.block_index, g_pending_meta.location_id, "pending", id, sizeof(id));
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ, &obj);
    if (res == TEE_ERROR_ITEM_NOT_FOUND && offset == 0) res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ | TEE_DATA_FLAG_ACCESS_WRITE_META | TEE_DATA_FLAG_OVERWRITE, TEE_HANDLE_NULL, NULL, 0, &obj);
    if (res == TEE_SUCCESS) { res = TEE_SeekObjectData(obj, offset, TEE_DATA_SEEK_SET); if (res == TEE_SUCCESS) res = TEE_WriteObjectData(obj, data, size); TEE_CloseObject(obj); }
    if (res == TEE_SUCCESS) g_write_offset += size;
    unlock_store(); return res;
}

TEE_Result llm_tz_act_orthmix_store_commit(void) {
    uint8_t *blob = NULL, hash[LLM_TZ_SHA256_SIZE];
    char pending[64], data_id[80], meta_id[64];
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    struct llm_tz_act_orthmix_runtime_meta state;
    int state_index;
    TEE_Result res;
    lock_store();
    if (!g_in_progress || (uint64_t)g_write_offset != g_pending_meta.bundle_size_bytes) { unlock_store(); return LLM_TZ_ERR_BAD_STATE; }
    res = read_runtime_meta(&state);
    state_index = res == TEE_SUCCESS ? runtime_bundle_index(&state, g_pending_meta.block_index) : -1;
    if (res != TEE_SUCCESS || state_index < 0) { res = LLM_TZ_ERR_BAD_STATE; goto out; }

    /* These fields are a snapshot of TA-verified Runtime Meta, never Host input. */
    TEE_MemMove(g_pending_meta.bundle_sha256, state.bundle_sha256[state_index], 32);
    TEE_MemMove(g_pending_meta.model_hash, state.policy_model_hash, 32);
    TEE_MemMove(g_pending_meta.policy_binding, state.policy_binding, 32);
    TEE_MemMove(g_pending_meta.runtime_meta_sha256, state.runtime_meta_sha256, 32);
    g_pending_meta.generation = state.generation;
    blob = TEE_Malloc((size_t)g_pending_meta.bundle_size_bytes, 0);
    if (!blob) { res = TEE_ERROR_OUT_OF_MEMORY; goto out; }
    make_id(g_pending_meta.block_index, g_pending_meta.location_id, "pending", pending, sizeof(pending));
    { size_t read = 0; res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, pending, strlen(pending), TEE_DATA_FLAG_ACCESS_READ, &obj);
      if (res == TEE_SUCCESS) { res = TEE_ReadObjectData(obj, blob, (size_t)g_pending_meta.bundle_size_bytes, &read); TEE_CloseObject(obj); if (read != g_pending_meta.bundle_size_bytes) res = LLM_TZ_ERR_BAD_FORMAT; }
    }
    if (res == TEE_SUCCESS) res = digest_sha256(blob, (size_t)g_pending_meta.bundle_size_bytes, hash);
    if (res == TEE_SUCCESS && TEE_MemCompare(hash, g_pending_meta.bundle_sha256, LLM_TZ_SHA256_SIZE) != 0) res = LLM_TZ_ERR_BAD_FORMAT;
    if (res == TEE_SUCCESS) res = validate_bundle(blob, (uint32_t)g_pending_meta.bundle_size_bytes, &g_pending_meta, NULL, NULL);
    if (res == TEE_SUCCESS && (read_runtime_meta(&state) != TEE_SUCCESS || state.generation != g_pending_meta.generation ||
                               TEE_MemCompare(state.runtime_meta_sha256, g_pending_meta.runtime_meta_sha256, 32) != 0)) res = LLM_TZ_ERR_BAD_STATE;
    if (res == TEE_SUCCESS) {
        struct llm_tz_act_orthmix_meta existing;
        /* An identical Commit is idempotent.  In particular, avoid replacing
         * the data object the current valid metadata already points to. */
        if (llm_tz_act_orthmix_store_read_meta(g_pending_meta.block_index,
                                               g_pending_meta.location_id,
                                               &existing) == TEE_SUCCESS &&
            existing.generation == g_pending_meta.generation &&
            TEE_MemCompare(existing.bundle_sha256, g_pending_meta.bundle_sha256, 32) == 0 &&
            TEE_MemCompare(existing.model_hash, g_pending_meta.model_hash, 32) == 0 &&
            TEE_MemCompare(existing.policy_binding, g_pending_meta.policy_binding, 32) == 0 &&
            TEE_MemCompare(existing.runtime_meta_sha256, g_pending_meta.runtime_meta_sha256, 32) == 0) {
            res = TEE_SUCCESS;
            goto out;
        }
        /* Generation-qualified data keeps the last valid object readable if
         * the final metadata replacement fails. */
        make_data_id(g_pending_meta.block_index, g_pending_meta.location_id,
                     g_pending_meta.generation, data_id, sizeof(data_id));
        make_id(g_pending_meta.block_index, g_pending_meta.location_id, "meta", meta_id, sizeof(meta_id));
        res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE, data_id, strlen(data_id), TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ | TEE_DATA_FLAG_ACCESS_WRITE_META | TEE_DATA_FLAG_OVERWRITE, TEE_HANDLE_NULL, blob, (size_t)g_pending_meta.bundle_size_bytes, &obj);
        if (res == TEE_SUCCESS) { TEE_CloseObject(obj); g_pending_meta.provisioned = 1; res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE, meta_id, strlen(meta_id), TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ | TEE_DATA_FLAG_ACCESS_WRITE_META | TEE_DATA_FLAG_OVERWRITE, TEE_HANDLE_NULL, &g_pending_meta, sizeof(g_pending_meta), &obj); if (res == TEE_SUCCESS) TEE_CloseObject(obj); }
        if (res == TEE_SUCCESS) invalidate_cache(g_pending_meta.block_index);
    }
out:
    TEE_Free(blob);
    g_in_progress = 0;
    unlock_store();
    return res;
}

TEE_Result llm_tz_act_orthmix_store_read_meta(uint32_t block, uint32_t location, struct llm_tz_act_orthmix_meta *meta) {
    TEE_ObjectHandle obj = TEE_HANDLE_NULL; size_t read = 0; char id[64]; TEE_Result res;
    if (!meta) return TEE_ERROR_BAD_PARAMETERS;
    make_id(block, location, "meta", id, sizeof(id)); res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_READ, &obj);
    if (res != TEE_SUCCESS) return res;
    res = TEE_ReadObjectData(obj, meta, sizeof(*meta), &read);
    TEE_CloseObject(obj);
    return res == TEE_SUCCESS && read == sizeof(*meta) && meta->provisioned == 1 ? validate_meta(meta) : LLM_TZ_ERR_NOT_PROVISIONED;
}

static TEE_Result load_cache(const struct llm_tz_act_orthmix_meta *meta,
                             struct orthmix_cache **out) {
    struct orthmix_cache *cache = &g_cache[meta->block_index];
    uint8_t *blob;
    TEE_Result res;
    if (cache->valid && cache->generation == meta->generation &&
        TEE_MemCompare(cache->bundle_sha256, meta->bundle_sha256, LLM_TZ_SHA256_SIZE) == 0 &&
        TEE_MemCompare(cache->model_hash, meta->model_hash, LLM_TZ_SHA256_SIZE) == 0 &&
        TEE_MemCompare(cache->policy_binding, meta->policy_binding, LLM_TZ_SHA256_SIZE) == 0 &&
        TEE_MemCompare(cache->runtime_meta_sha256, meta->runtime_meta_sha256, LLM_TZ_SHA256_SIZE) == 0) {
        *out = cache;
        return TEE_SUCCESS;
    }
    invalidate_cache(meta->block_index);
    blob = TEE_Malloc((size_t)meta->bundle_size_bytes, 0);
    if (!blob) return TEE_ERROR_OUT_OF_MEMORY;
    res = read_data(meta->block_index, meta->location_id, meta->generation, blob, (uint32_t)meta->bundle_size_bytes);
    if (res == TEE_SUCCESS) { cache->perm = TEE_Malloc(meta->n_groups * sizeof(uint32_t), 0); cache->rotations = TEE_Malloc((size_t)meta->n_groups * 32 * 32 * sizeof(float), 0); if (!cache->perm || !cache->rotations) res = TEE_ERROR_OUT_OF_MEMORY; }
    if (res == TEE_SUCCESS) res = validate_bundle(blob, (uint32_t)meta->bundle_size_bytes, meta, cache->perm, cache->rotations);
    TEE_Free(blob);
    if (res != TEE_SUCCESS) { invalidate_cache(meta->block_index); return res; }
    cache->valid = 1; cache->block_index = meta->block_index; cache->generation = meta->generation;
    TEE_MemMove(cache->bundle_sha256, meta->bundle_sha256, 32);
    TEE_MemMove(cache->model_hash, meta->model_hash, 32);
    TEE_MemMove(cache->policy_binding, meta->policy_binding, 32);
    TEE_MemMove(cache->runtime_meta_sha256, meta->runtime_meta_sha256, 32);
    *out = cache;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_act_orthmix_forward(uint32_t block, uint32_t location, uint32_t tokens, uint32_t channels, const float *input, uint32_t input_size, float *output, uint32_t output_size, const struct llm_tz_policy_binding *policy, const struct llm_tz_act_orthmix_session_state *session_state) {
    struct llm_tz_act_orthmix_meta meta;
    struct orthmix_cache *cache = NULL;
    float *row;
    uint8_t binding[32];
    TEE_Result res;
    int state_index;
    if (!input || !output || !policy || !tokens) return TEE_ERROR_BAD_PARAMETERS;
    if ((uint64_t)tokens * channels * sizeof(float) != input_size || input_size != output_size) return LLM_TZ_ERR_BAD_SHAPE;
    lock_store();
    if (session_state && session_state->ready) {
        state_index = runtime_bundle_index(&session_state->runtime_meta, block);
        if (state_index < 0) {
            res = LLM_TZ_ERR_BAD_STATE;
        } else {
            meta = session_state->block_meta[state_index];
            res = validate_session_meta(&session_state->runtime_meta, &meta,
                                        (uint32_t)state_index, policy);
        }
    } else {
        res = llm_tz_act_orthmix_store_read_meta(block, location, &meta);
        { struct llm_tz_act_orthmix_runtime_meta state; int i = read_runtime_meta(&state) == TEE_SUCCESS ? runtime_bundle_index(&state, block) : -1;
          if (res == TEE_SUCCESS && (i < 0 || validate_session_meta(&state, &meta, (uint32_t)i, policy) != TEE_SUCCESS || channels != meta.channels)) res = LLM_TZ_ERR_BAD_STATE; }
    }
    if (res == TEE_SUCCESS &&
        (channels != meta.channels || location != meta.location_id)) {
        res = LLM_TZ_ERR_BAD_STATE;
    }
    if (res == TEE_SUCCESS) res = digest_policy_id(policy->policy_id, binding);
    if (res == TEE_SUCCESS && TEE_MemCompare(meta.policy_binding, binding, 32) != 0) res = LLM_TZ_ERR_BAD_STATE;
    if (res == TEE_SUCCESS) res = load_cache(&meta, &cache);
    row = res == TEE_SUCCESS ? TEE_Malloc((size_t)channels * sizeof(float), 0) : NULL;
    if (res == TEE_SUCCESS && !row) res = TEE_ERROR_OUT_OF_MEMORY;
    for (uint32_t t = 0; res == TEE_SUCCESS && t < tokens; ++t) {
        TEE_MemMove(row, input + (size_t)t * channels, (size_t)channels * sizeof(float));
        for (uint32_t dst = 0; dst < meta.n_groups; ++dst) for (uint32_t j = 0; j < 32; ++j) {
            float sum = 0;
            uint32_t src = cache->perm[dst];
            for (uint32_t i = 0; i < 32; ++i) sum += row[src * 32 + i] * cache->rotations[(size_t)dst * 32 * 32 + i * 32 + j];
            output[(size_t)t * channels + dst * 32 + j] = sum;
        }
    }
    TEE_Free(row);
    unlock_store(); return res;
}

uint64_t llm_tz_act_orthmix_store_read_count(void) { return g_secure_storage_reads; }

static int hex_nibble(char c) { if (c >= '0' && c <= '9') return c - '0'; if (c >= 'a' && c <= 'f') return c - 'a' + 10; return -1; }
static int parse_hex_hash(const char *p, uint8_t out[32]) {
    for (uint32_t i = 0; i < 32; ++i) { int hi = hex_nibble(p[i * 2]), lo = hex_nibble(p[i * 2 + 1]); if (hi < 0 || lo < 0) return -1; out[i] = (uint8_t)((hi << 4) | lo); }
    return p[64] == '"' ? 0 : -1;
}
static const char *json_field_value_in(const char *start, const char *end, const char *key) {
    const char *p = start;
    const char *value;
    while ((p = strstr(p, key)) != NULL && p < end) {
        value = p + strlen(key);
        while (value < end && (*value == ' ' || *value == '\n' ||
                               *value == '\r' || *value == '\t')) value++;
        if (value < end && *value == ':') {
            value++;
            while (value < end && (*value == ' ' || *value == '\n' ||
                                   *value == '\r' || *value == '\t')) value++;
            return value < end ? value : NULL;
        }
        p += strlen(key);
    }
    return NULL;
}

static int json_u32_field_in(const char *start, const char *end, const char *key, uint32_t *value) {
    const char *p = json_field_value_in(start, end, key);
    uint64_t out = 0;
    if (!p || p >= end || *p < '0' || *p > '9') return -1;
    while (p < end && *p >= '0' && *p <= '9') {
        out = out * 10 + (uint32_t)(*p - '0');
        if (out > UINT32_MAX) return -1;
        p++;
    }
    *value = (uint32_t)out;
    return 0;
}

static int json_string_field_equals(const char *start, const char *end,
                                    const char *key, const char *expected) {
    const char *p = json_field_value_in(start, end, key);
    size_t len = strlen(expected);
    return p && *p == '"' && (size_t)(end - (p + 1)) >= len + 1 &&
           TEE_MemCompare(p + 1, expected, len) == 0 && p[1 + len] == '"' ? 0 : -1;
}

static int json_object_bool_equals(const char *start, const char *end, const char *object_key,
                                   const char *bool_key, int expected) {
    const char *object = json_field_value_in(start, end, object_key);
    const char *object_end;
    const char *value;
    if (!object || *object != '{' || !(object_end = strchr(object, '}')) || object_end >= end) return -1;
    value = json_field_value_in(object, object_end, bool_key);
    if (!value) return -1;
    if (expected) return strncmp(value, "true", 4) == 0 ? 0 : -1;
    return strncmp(value, "false", 5) == 0 ? 0 : -1;
}

static int json_hash_field_in(const char *start, const char *end, const char *key,
                              uint8_t out[LLM_TZ_SHA256_SIZE]) {
    const char *p = json_field_value_in(start, end, key);
    return !p || *p != '"' || (size_t)(end - (p + 1)) < 65 ||
           parse_hex_hash(p + 1, out) != 0 ? -1 : 0;
}
TEE_Result llm_tz_act_orthmix_store_provision_runtime_meta(const void *data, size_t size)
{
    const uint8_t *raw = data; char *json = NULL; struct llm_tz_policy_binding policy; struct llm_tz_act_orthmix_runtime_meta next, old;
    uint8_t meta_hash[32]; const char *cursor; char id[] = "llm_tz_act_orthmix.runtime_meta"; TEE_ObjectHandle obj = TEE_HANDLE_NULL; size_t read = 0; uint32_t version; int pure_orthmix; int hybrid; TEE_Result res;
    if (!data || size == 0 || size > LLM_TZ_ACT_ORTHMIX_RUNTIME_META_MAX_BYTES) return TEE_ERROR_BAD_PARAMETERS;
    res = llm_tz_policy_store_read(&policy); if (res != TEE_SUCCESS) return res;
    res = digest_sha256(raw, size, meta_hash); if (res != TEE_SUCCESS || TEE_MemCompare(meta_hash, policy.runtime_meta_sha256, 32) != 0) return LLM_TZ_ERR_BAD_FORMAT;
    json = TEE_Malloc(size + 1, 0); if (!json) return TEE_ERROR_OUT_OF_MEMORY; TEE_MemMove(json, raw, size); json[size] = '\0';
    pure_orthmix = json_string_field_equals(json, json + size, "\"mode\"",
                                             "group_orthogonal_mix") == 0;
    hybrid = json_string_field_equals(json, json + size, "\"mode\"",
                                      "ffn_and_group_orthogonal_mix") == 0;
    if (json_u32_field_in(json, json + size, "\"version\"", &version) ||
        (!pure_orthmix && !hybrid) ||
        !strstr(json, "\"activation_group_permutations\": []") ||
        (pure_orthmix &&
         (version != 2 || !strstr(json, "\"protected_linear_blocks\": []") ||
          json_object_bool_equals(json, json + size, "\"protected_linear\"", "\"enabled\"", 0) ||
          json_object_bool_equals(json, json + size, "\"factor_multiplexing\"", "\"enabled\"", 0))) ||
        (hybrid &&
         (version != 3 ||
          json_object_bool_equals(json, json + size, "\"protected_linear\"", "\"enabled\"", 1) ||
          !strstr(json, "\"protected_linear_blocks\":")))) {
        TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT;
    }
    TEE_MemFill(&next, 0, sizeof(next)); next.version = 1; next.n_blocks = 3; TEE_MemMove(next.policy_model_hash, policy.public_model_sha256, 32); TEE_MemMove(next.runtime_meta_sha256, meta_hash, 32);
    if (digest_policy_id(policy.policy_id, next.policy_binding) != TEE_SUCCESS) { TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT; }
    if (json_hash_field_in(json, json + size, "\"public_model_sha256\"", meta_hash) ||
        TEE_MemCompare(meta_hash, policy.public_model_sha256, 32) != 0 ||
        json_hash_field_in(json, json + size, "\"policy_binding\"", meta_hash) ||
        TEE_MemCompare(meta_hash, next.policy_binding, 32) != 0 ||
        json_string_field_equals(json, json + size, "\"policy_id\"", policy.policy_id)) {
        TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT;
    }
    cursor = strstr(json, "\"activation_group_orthogonal_mixes\"");
    if (!cursor) { TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT; }
    for (uint32_t i = 0; i < 3; ++i) {
        const char *b = strstr(cursor, "\"block_index\"");
        const char *end;
        char tensor[LLM_TZ_TENSOR_NAME_MAX];
        uint32_t channels, group_size, n_groups;
        if (!b || !(end = strchr(b, '}')) ||
            json_u32_field_in(b, end, "\"block_index\"", &next.block_index[i]) ||
            json_u32_field_in(b, end, "\"channels\"", &channels) ||
            json_u32_field_in(b, end, "\"group_size\"", &group_size) ||
            json_u32_field_in(b, end, "\"n_groups\"", &n_groups) ||
            !supported_profile(channels, group_size, n_groups) ||
            json_string_field_equals(b, end, "\"location\"", "attn_output_before_wo") ||
            json_string_field_equals(b, end, "\"mode\"", "group_orthogonal_mix") ||
            json_string_field_equals(b, end, "\"permutation_semantics\"", "perm[dst]=src") ||
            json_hash_field_in(b, end, "\"secret_bundle_sha256\"", next.bundle_sha256[i])) {
            TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT;
        }
        snprintf(tensor, sizeof(tensor), "blk.%u.attn_output.weight", next.block_index[i]);
        if (json_string_field_equals(b, end, "\"weight_tensor\"", tensor)) {
            TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT;
        }
        cursor = end + 1;
    }
    if (next.block_index[0] != 0 || next.block_index[1] != 13 || next.block_index[2] != 27 || strstr(cursor, "\"block_index\"")) { TEE_Free(json); return LLM_TZ_ERR_BAD_FORMAT; }
    TEE_Free(json);
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_READ, &obj);
    if (res == TEE_SUCCESS) {
        res = TEE_ReadObjectData(obj, &old, sizeof(old), &read);
        TEE_CloseObject(obj);
        if (res != TEE_SUCCESS || read != sizeof(old) ||
            read_runtime_meta(&old) != TEE_SUCCESS) return LLM_TZ_ERR_BAD_STATE;
        if (state_identity_equal(&old, &next)) return TEE_SUCCESS;
        if (old.generation == UINT32_MAX) return LLM_TZ_ERR_BAD_STATE;
        next.generation = old.generation + 1;
    } else if (res == TEE_ERROR_ITEM_NOT_FOUND) {
        next.generation = 1;
    } else {
        return res;
    }
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE, id, strlen(id), TEE_DATA_FLAG_ACCESS_WRITE | TEE_DATA_FLAG_ACCESS_READ | TEE_DATA_FLAG_ACCESS_WRITE_META | TEE_DATA_FLAG_OVERWRITE, TEE_HANDLE_NULL, &next, sizeof(next), &obj);
    if (res == TEE_SUCCESS) { TEE_CloseObject(obj); for (uint32_t i = 0; i < 3; ++i) invalidate_cache(next.block_index[i]); }
    return res;
}
