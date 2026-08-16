#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/types.h>
#include <unistd.h>

#include <tee_client_api.h>

#include "../common/hmac_sha256.h"
#include "../common/teec_dma_buf.h"
#include "../ta/include/layer_common.h"
#include "../tnb/include/tnb_ta.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-const-variable"
#include "../tnb/ta/tnb_selftest_vector.h"
#pragma GCC diagnostic pop

#define DEFAULT_CHUNK_SIZE (64 * 1024)
#define LLM_TZ_RUNNER_AUTH_KEY_PATH "/etc/llm-tz/credentials/runner_auth.key"
#define DRM_COMMAND_BASE 0x40
#define RKNPU_LLM_TZ_PREPARE_SESSION 0x06
#define RKNPU_LLM_TZ_GET_MEASUREMENT 0x07
#define RKNPU_LLM_TZ_ACTIVATE_SESSION 0x08
#define RKNPU_LLM_TZ_CLOSE_SESSION 0x09
#define TNB_VERIFY_DEBUG_MAGIC 0x56455238u
#define TNB_MEMORY_CANARY_BYTES (16u * 1024u)
#define TNB_MEMORY_CANARY_SEED UINT64_C(0x6c6c6d747a746e62)

static volatile sig_atomic_t g_memory_test_stop;

static void memory_test_signal(int signo)
{
    (void)signo;
    g_memory_test_stop = 1;
}

static void fill_memory_canary(uint8_t *buffer, size_t size)
{
    uint64_t state = TNB_MEMORY_CANARY_SEED;
    size_t i;

    for (i = 0; i < size; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        buffer[i] = (uint8_t)(state >> 56);
    }
}

static void wipe_memory_canary(void *buffer, size_t size)
{
    volatile uint8_t *p = buffer;

    while (size--)
        *p++ = 0;
}

struct rknpu_llm_tz_prepare_session {
    uint32_t version;
    uint32_t flags;
    uint8_t driver_session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE];
    uint32_t reserved[8];
};

struct rknpu_llm_tz_session_control {
    uint32_t version;
    uint32_t flags;
    uint8_t driver_session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE];
    uint32_t reserved[8];
};

#define DRM_IOCTL_RKNPU_LLM_TZ_PREPARE_SESSION \
    _IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_PREPARE_SESSION, \
          struct rknpu_llm_tz_prepare_session)
#define DRM_IOCTL_RKNPU_LLM_TZ_GET_MEASUREMENT \
    _IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_GET_MEASUREMENT, \
          struct llm_tz_rknpu_measurement)
#define DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION \
    _IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_ACTIVATE_SESSION, \
          struct rknpu_llm_tz_session_control)
#define DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION \
    _IOWR('d', DRM_COMMAND_BASE + RKNPU_LLM_TZ_CLOSE_SESSION, \
          struct rknpu_llm_tz_session_control)

static char *read_text_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *buf;
    long size;

    if (!f) {
        perror(path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    size = ftell(f);
    if (size < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);

    buf = (char *)calloc((size_t)size + 1, 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return buf;
}

static const char *find_json_key(const char *json, const char *key)
{
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    return strstr(json, pattern);
}

static int json_get_u64(const char *json, const char *key, uint64_t *out)
{
    const char *p = find_json_key(json, key);
    if (!p) {
        return -1;
    }
    p = strchr(p, ':');
    if (!p) {
        return -1;
    }
    p++;
    while (isspace((unsigned char)*p)) {
        p++;
    }
    *out = strtoull(p, NULL, 10);
    return 0;
}

static int json_get_string(const char *json, const char *key, char *out, size_t out_size)
{
    const char *p = find_json_key(json, key);
    size_t n = 0;
    if (!p) {
        return -1;
    }
    p = strchr(p, ':');
    if (!p) {
        return -1;
    }
    p++;
    while (isspace((unsigned char)*p)) {
        p++;
    }
    if (*p != '"') {
        return -1;
    }
    p++;
    while (*p && *p != '"' && n + 1 < out_size) {
        out[n++] = *p++;
    }
    out[n] = '\0';
    return *p == '"' ? 0 : -1;
}

static int json_get_empty_array(const char *json, const char *key)
{
    const char *p = find_json_key(json, key);

    if (!p) {
        return -1;
    }
    p = strchr(p, ':');
    if (!p) {
        return -1;
    }
    p++;
    while (isspace((unsigned char)*p)) {
        p++;
    }
    if (*p != '[') {
        return -1;
    }
    p++;
    while (isspace((unsigned char)*p)) {
        p++;
    }
    return *p == ']' ? 0 : -1;
}

static int policy_declares_null_activation_group_permutation(const char *json)
{
    const char *section = find_json_key(json, "activation_group_permutation");
    char scheme[32];

    return section &&
           json_get_string(section, "scheme", scheme, sizeof(scheme)) == 0 &&
           strcmp(scheme, "null") == 0 &&
           json_get_empty_array(section, "blocks") == 0;
}

static int json_get_u64_from(const char *json, const char *key, uint64_t *out)
{
    return json_get_u64(json, key, out);
}

static int json_get_f32_array_from(const char *json, const char *key, float *out, uint32_t count)
{
    const char *p = find_json_key(json, key);
    char *end = NULL;
    if (!p) {
        return -1;
    }
    p = strchr(p, '[');
    if (!p) {
        return -1;
    }
    p++;
    for (uint32_t i = 0; i < count; ++i) {
        while (isspace((unsigned char)*p) || *p == ',') {
            p++;
        }
        out[i] = strtof(p, &end);
        if (end == p) {
            return -1;
        }
        p = end;
    }
    return 0;
}

static int json_get_u32_array_from(const char *json, const char *key, uint32_t *out, uint32_t count)
{
    const char *p = find_json_key(json, key);
    char *end = NULL;
    if (!p) {
        return -1;
    }
    p = strchr(p, '[');
    if (!p) {
        return -1;
    }
    p++;
    for (uint32_t i = 0; i < count; ++i) {
        while (isspace((unsigned char)*p) || *p == ',') {
            p++;
        }
        unsigned long value = strtoul(p, &end, 10);
        if (end == p) {
            return -1;
        }
        out[i] = (uint32_t)value;
        p = end;
    }
    return 0;
}

static int hex_value(char c)
{
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

static int parse_sha256_hex(const char *hex, uint8_t out[LLM_TZ_SHA256_SIZE])
{
    if (strlen(hex) != LLM_TZ_SHA256_SIZE * 2) {
        return -1;
    }
    for (size_t i = 0; i < LLM_TZ_SHA256_SIZE; ++i) {
        int hi = hex_value(hex[i * 2]);
        int lo = hex_value(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) {
            return -1;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

static int parse_ffn_meta_json(const char *json, struct llm_tz_ffn_meta *meta, uint32_t block_index)
{
    char tensor_name[LLM_TZ_TENSOR_NAME_MAX];
    char sha_hex[LLM_TZ_SHA256_SIZE * 2 + 1];
    uint64_t value;

    memset(meta, 0, sizeof(*meta));
    if (json_get_u64(json, "rank", &value) != 0) {
        return -1;
    }
    meta->version = LLM_TZ_FFN_META_VERSION;
    meta->block_index = block_index;
    meta->rank = (uint32_t)value;
    if (json_get_string(json, "swiglu_node", meta->swiglu_node, sizeof(meta->swiglu_node)) != 0) {
        return -1;
    }
    if (json_get_string(json, "secret_bin_sha256", sha_hex, sizeof(sha_hex)) != 0) {
        return -1;
    }
    if (parse_sha256_hex(sha_hex, meta->data_sha256) != 0) {
        return -1;
    }

    for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
        const char *p;
        struct llm_tz_ffn_tensor_meta *tm = &meta->tensors[i];
        snprintf(tensor_name, sizeof(tensor_name), "blk.%u.ffn_%s.weight", block_index,
                 i == 0 ? "gate" : (i == 1 ? "up" : "down"));
        p = strstr(json, tensor_name);
        if (!p) {
            return -1;
        }
        snprintf(tm->tensor_name, sizeof(tm->tensor_name), "%s", tensor_name);
        if (json_get_u64_from(p, "k", &value) != 0) {
            return -1;
        }
        tm->k = (uint32_t)value;
        if (json_get_u64_from(p, "n", &value) != 0) {
            return -1;
        }
        tm->n = (uint32_t)value;
        if (json_get_u64_from(p, "rank", &value) != 0) {
            return -1;
        }
        tm->rank = (uint32_t)value;
        if (json_get_u64_from(p, "factor_mode", &value) == 0) {
            tm->factor_mode = (uint32_t)value;
        } else {
            tm->factor_mode = LLM_TZ_FFN_FACTOR_MODE_LOW_RANK;
        }
        if (tm->factor_mode == LLM_TZ_FFN_FACTOR_MODE_FM) {
            uint32_t a_indices[LLM_TZ_FFN_FM_MAX_TERMS];
            uint32_t b_indices[LLM_TZ_FFN_FM_MAX_TERMS];
            float alphas[LLM_TZ_FFN_FM_MAX_TERMS];
            if (json_get_u64_from(p, "fm_shape_class", &value) != 0) {
                return -1;
            }
            tm->fm_shape_class = (uint32_t)value;
            if (json_get_u64_from(p, "fm_terms", &value) != 0 ||
                value == 0 || value > LLM_TZ_FFN_FM_MAX_TERMS) {
                return -1;
            }
            tm->fm_terms = (uint32_t)value;
            if (json_get_u32_array_from(p, "fm_a_indices", a_indices, tm->fm_terms) != 0 ||
                json_get_u32_array_from(p, "fm_b_indices", b_indices, tm->fm_terms) != 0 ||
                json_get_f32_array_from(p, "fm_alphas", alphas, tm->fm_terms) != 0) {
                return -1;
            }
            for (uint32_t term = 0; term < tm->fm_terms; ++term) {
                tm->fm_recipe[term].a_index = a_indices[term];
                tm->fm_recipe[term].b_index = b_indices[term];
                tm->fm_recipe[term].alpha = alphas[term];
            }
        } else {
            if (json_get_u64_from(p, "a_offset", &tm->a_offset) != 0 ||
                json_get_u64_from(p, "a_bytes", &tm->a_bytes) != 0 ||
                json_get_u64_from(p, "b_offset", &tm->b_offset) != 0 ||
                json_get_u64_from(p, "b_bytes", &tm->b_bytes) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int parse_ffn_fm_meta_json(const char *json, struct llm_tz_ffn_fm_meta *meta)
{
    char sha_hex[LLM_TZ_SHA256_SIZE * 2 + 1];
    uint64_t value;
    const char *cursor;

    memset(meta, 0, sizeof(*meta));
    meta->version = LLM_TZ_FFN_META_VERSION;
    if (json_get_u64(json, "rank", &value) != 0) {
        return -1;
    }
    meta->rank = (uint32_t)value;
    if (json_get_string(json, "fm_factor_bin_sha256", sha_hex, sizeof(sha_hex)) != 0) {
        return -1;
    }
    if (parse_sha256_hex(sha_hex, meta->data_sha256) != 0) {
        return -1;
    }

    cursor = json;
    while ((cursor = find_json_key(cursor, "shape_class_index")) != NULL) {
        struct llm_tz_ffn_fm_shape_meta *shape;
        if (meta->n_shape_classes >= LLM_TZ_FFN_FM_MAX_SHAPES) {
            return -1;
        }
        shape = &meta->shapes[meta->n_shape_classes];
        if (json_get_u64_from(cursor, "shape_class_index", &value) != 0) {
            return -1;
        }
        shape->shape_class = (uint32_t)value;
        if (json_get_u64_from(cursor, "k", &value) != 0) {
            return -1;
        }
        shape->k = (uint32_t)value;
        if (json_get_u64_from(cursor, "n", &value) != 0) {
            return -1;
        }
        shape->n = (uint32_t)value;
        if (json_get_u64_from(cursor, "rank", &value) != 0) {
            return -1;
        }
        shape->rank = (uint32_t)value;
        if (json_get_u64_from(cursor, "count", &value) != 0) {
            return -1;
        }
        shape->count = (uint32_t)value;
        if (json_get_u64_from(cursor, "a_offset", &shape->a_offset) != 0 ||
            json_get_u64_from(cursor, "a_bytes", &shape->a_bytes) != 0 ||
            json_get_u64_from(cursor, "b_offset", &shape->b_offset) != 0 ||
            json_get_u64_from(cursor, "b_bytes", &shape->b_bytes) != 0) {
            return -1;
        }
        meta->n_shape_classes++;
        cursor++;
    }
    return meta->n_shape_classes > 0 ? 0 : -1;
}

static int parse_act_perm_meta_json(const char *json, struct llm_tz_act_perm_meta *meta)
{
    char sha_hex[LLM_TZ_SHA256_SIZE * 2 + 1];
    char location[64];
    char mode[32];
    uint64_t value;

    memset(meta, 0, sizeof(*meta));
    meta->version = LLM_TZ_ACT_PERM_META_VERSION;
    if (json_get_u64_from(json, "block_index", &value) != 0) {
        return -1;
    }
    meta->block_index = (uint32_t)value;
    if (json_get_string(json, "location", location, sizeof(location)) != 0 ||
        strcmp(location, "attn_output_before_wo") != 0) {
        return -1;
    }
    meta->location_id = LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
    if (json_get_u64_from(json, "channels", &value) != 0) {
        return -1;
    }
    meta->channels = (uint32_t)value;
    if (json_get_u64_from(json, "max_runtime_tokens", &value) != 0) {
        return -1;
    }
    meta->max_runtime_tokens = (uint32_t)value;
    if (json_get_string(json, "mode", mode, sizeof(mode)) != 0 ||
        strcmp(mode, "random") != 0) {
        return -1;
    }
    meta->mode = LLM_TZ_ACT_PERM_MODE_RANDOM;
    if (json_get_u64_from(json, "data_size_bytes", &meta->data_size_bytes) != 0) {
        return -1;
    }
    if (json_get_string(json, "secret_bin_sha256", sha_hex, sizeof(sha_hex)) != 0) {
        return -1;
    }
    return parse_sha256_hex(sha_hex, meta->data_sha256);
}

static int parse_act_group_perm_meta_json(const char *json, struct llm_tz_act_group_perm_meta *meta)
{
    char expected_tensor[LLM_TZ_TENSOR_NAME_MAX];
    char sha_hex[LLM_TZ_SHA256_SIZE * 2 + 1];
    char location[64];
    char mode[32];
    char axis[32];
    char weight_transform[64];
    char runtime_transform[64];
    uint64_t value;

    memset(meta, 0, sizeof(*meta));
    meta->version = LLM_TZ_ACT_GROUP_PERM_META_VERSION;
    if (json_get_u64_from(json, "block_index", &value) != 0) {
        return -1;
    }
    meta->block_index = (uint32_t)value;
    if (meta->block_index >= LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS) {
        return -1;
    }
    snprintf(expected_tensor, sizeof(expected_tensor), "blk.%u.attn_output.weight", meta->block_index);
    if (json_get_string(json, "location", location, sizeof(location)) != 0 ||
        strcmp(location, "attn_output_before_wo") != 0) {
        return -1;
    }
    meta->location_id = LLM_TZ_ACT_GROUP_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
    if (json_get_string(json, "weight_tensor", meta->weight_tensor, sizeof(meta->weight_tensor)) != 0 ||
        strcmp(meta->weight_tensor, expected_tensor) != 0) {
        return -1;
    }
    if (json_get_string(json, "axis", axis, sizeof(axis)) != 0 ||
        strcmp(axis, "channel_group") != 0) {
        return -1;
    }
    if (json_get_u64_from(json, "channels", &value) != 0) {
        return -1;
    }
    meta->channels = (uint32_t)value;
    if (json_get_u64_from(json, "group_size", &value) != 0) {
        return -1;
    }
    meta->group_size = (uint32_t)value;
    if (json_get_u64_from(json, "n_groups", &value) != 0) {
        return -1;
    }
    meta->n_groups = (uint32_t)value;
    if (json_get_u64_from(json, "max_runtime_tokens", &value) != 0) {
        return -1;
    }
    meta->max_runtime_tokens = (uint32_t)value;
    if (json_get_string(json, "mode", mode, sizeof(mode)) != 0 ||
        strcmp(mode, "random") != 0) {
        return -1;
    }
    meta->mode = LLM_TZ_ACT_GROUP_PERM_MODE_RANDOM;
    if (json_get_string(json, "weight_transform", weight_transform, sizeof(weight_transform)) != 0 ||
        strcmp(weight_transform, "input_group_inverse_permutation") != 0) {
        return -1;
    }
    if (json_get_string(json, "runtime_transform", runtime_transform, sizeof(runtime_transform)) != 0 ||
        strcmp(runtime_transform, "tee_forward_group_permutation") != 0) {
        return -1;
    }
    if (json_get_u64_from(json, "data_size_bytes", &meta->data_size_bytes) != 0) {
        return -1;
    }
    if (json_get_string(json, "secret_bin_sha256", sha_hex, sizeof(sha_hex)) != 0) {
        return -1;
    }
    return parse_sha256_hex(sha_hex, meta->data_sha256);
}

static int load_meta(const char *path, struct llm_tz_layer_meta *meta)
{
    char *json = read_text_file(path);
    char sha_hex[LLM_TZ_SHA256_SIZE * 2 + 1];
    uint64_t value;

    if (!json) {
        return -1;
    }
    memset(meta, 0, sizeof(*meta));

    if (json_get_u64(json, "version", &value) != 0) {
        goto fail;
    }
    meta->version = (uint32_t)value;
    if (json_get_u64(json, "rows", &value) != 0) {
        goto fail;
    }
    meta->rows = (uint32_t)value;
    if (json_get_u64(json, "cols", &value) != 0) {
        goto fail;
    }
    meta->cols = (uint32_t)value;
    if (json_get_u64(json, "row_size_bytes", &value) != 0) {
        goto fail;
    }
    meta->row_size_bytes = (uint32_t)value;
    if (json_get_u64(json, "data_size_bytes", &value) != 0) {
        goto fail;
    }
    meta->data_size_bytes = value;
    if (json_get_string(json, "tensor_name", meta->tensor_name, sizeof(meta->tensor_name)) != 0) {
        goto fail;
    }
    if (json_get_string(json, "data_sha256", sha_hex, sizeof(sha_hex)) != 0) {
        goto fail;
    }
    if (parse_sha256_hex(sha_hex, meta->data_sha256) != 0) {
        goto fail;
    }
    free(json);
    return 0;

fail:
    fprintf(stderr, "failed to parse meta: %s\n", path);
    free(json);
    return -1;
}

static int load_ffn_meta(const char *path, struct llm_tz_ffn_meta *meta)
{
    char *json = read_text_file(path);
    uint64_t value;
    uint32_t block_index;

    if (!json) {
        return -1;
    }
    if (json_get_u64(json, "block_index", &value) != 0) {
        goto fail;
    }
    block_index = (uint32_t)value;
    if (parse_ffn_meta_json(json, meta, block_index) != 0) {
        goto fail;
    }
    free(json);
    return 0;

fail:
    fprintf(stderr, "failed to parse FFN meta: %s\n", path);
    free(json);
    return -1;
}

static int file_size_u64(const char *path, uint64_t *size)
{
    FILE *f = fopen(path, "rb");
    long pos;
    if (!f) {
        perror(path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    pos = ftell(f);
    fclose(f);
    if (pos < 0) {
        return -1;
    }
    *size = (uint64_t)pos;
    return 0;
}

static int open_session(TEEC_Context *ctx, TEEC_Session *sess)
{
    TEEC_UUID uuid = TA_LLM_TZ_UUID;
    uint32_t origin = 0;
    TEEC_Result res = TEEC_InitializeContext(NULL, ctx);

    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "TEEC_InitializeContext failed: 0x%x\n", res);
        return -1;
    }

    res = TEEC_OpenSession(ctx, sess, &uuid, TEEC_LOGIN_PUBLIC, NULL, NULL, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "TEEC_OpenSession failed: 0x%x origin=0x%x\n", res, origin);
        TEEC_FinalizeContext(ctx);
        return -1;
    }
    return 0;
}

static int invoke_simple(TEEC_Session *sess, uint32_t cmd, TEEC_Operation *op)
{
    uint32_t origin = 0;
    TEEC_Result res = TEEC_InvokeCommand(sess, cmd, op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "TEEC_InvokeCommand cmd=%u failed: 0x%x origin=0x%x\n", cmd, res, origin);
        return -1;
    }
    return 0;
}

/* Sends the exact bytes whose SHA-256 is recorded in policy.json.  Host JSON
 * parsing is deliberately not used as a trust input for command 42. */
static int provision_act_orthmix_runtime_meta_raw(const char *runtime_meta_path)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    uint64_t size_u64;
    char *bytes;
    int rc = -1;

    if (file_size_u64(runtime_meta_path, &size_u64) != 0 || size_u64 == 0 ||
        size_u64 > LLM_TZ_ACT_ORTHMIX_RUNTIME_META_MAX_BYTES || size_u64 > SIZE_MAX) return -1;
    bytes = read_text_file(runtime_meta_path);
    if (!bytes) return -1;
    if (open_session(&ctx, &sess) != 0) goto out;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = bytes;
    op.params[0].tmpref.size = (size_t)size_u64;
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_RUNTIME_META, &op) == 0) rc = 0;
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
out:
    free(bytes);
    return rc;
}

static int provision_act_orthmix_bundle(const struct llm_tz_act_orthmix_meta *meta,
                                        const char *bin_path, size_t chunk_size)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    FILE *bin = NULL;
    uint8_t *chunk = NULL;
    uint32_t offset = 0;
    int rc = -1;

    if (!meta || !bin_path || chunk_size == 0 || meta->bundle_size_bytes > UINT32_MAX) return -1;
    bin = fopen(bin_path, "rb");
    if (!bin) { perror(bin_path); return -1; }
    chunk = malloc(chunk_size);
    if (!chunk || open_session(&ctx, &sess) != 0) goto out;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)meta;
    op.params[0].tmpref.size = sizeof(*meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_BEGIN, &op) != 0) goto out_session;

    while ((uint64_t)offset < meta->bundle_size_bytes) {
        size_t want = chunk_size, got;
        if ((uint64_t)offset + want > meta->bundle_size_bytes) want = (size_t)(meta->bundle_size_bytes - offset);
        got = fread(chunk, 1, want, bin);
        if (got != want) { fprintf(stderr, "short read from orthmix Bundle: %s\n", bin_path); goto out_session; }
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = offset;
        op.params[1].tmpref.buffer = chunk;
        op.params[1].tmpref.size = got;
        if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_WRITE, &op) != 0) goto out_session;
        offset += (uint32_t)got;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_ORTHMIX_COMMIT, &op) != 0) goto out_session;
    printf("provisioned group_orthogonal_mix block=%u (%llu bytes)\n",
           meta->block_index, (unsigned long long)meta->bundle_size_bytes);
    rc = 0;
out_session:
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
out:
    free(chunk);
    fclose(bin);
    return rc;
}

static int command_provision(const char *meta_path, const char *bin_path, size_t chunk_size)
{
    struct llm_tz_layer_meta meta;
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    FILE *bin;
    uint8_t *chunk;
    uint32_t offset = 0;
    int rc = -1;

    if (load_meta(meta_path, &meta) != 0) {
        return -1;
    }

    bin = fopen(bin_path, "rb");
    if (!bin) {
        perror(bin_path);
        return -1;
    }
    chunk = (uint8_t *)malloc(chunk_size);
    if (!chunk) {
        fclose(bin);
        return -1;
    }
    if (open_session(&ctx, &sess) != 0) {
        free(chunk);
        fclose(bin);
        return -1;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &meta;
    op.params[0].tmpref.size = sizeof(meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_BEGIN, &op) != 0) {
        goto out;
    }

    while (offset < meta.data_size_bytes) {
        size_t want = chunk_size;
        size_t got;
        if ((uint64_t)offset + want > meta.data_size_bytes) {
            want = (size_t)(meta.data_size_bytes - offset);
        }
        got = fread(chunk, 1, want, bin);
        if (got != want) {
            fprintf(stderr, "short read from protected bin\n");
            goto out;
        }

        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = offset;
        op.params[1].tmpref.buffer = chunk;
        op.params[1].tmpref.size = got;
        if (offset == 0 || (offset % (1024 * 1024)) == 0) {
            fprintf(stderr, "provision write offset=%u size=%zu\n", offset, got);
        }
        if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_WRITE, &op) != 0) {
            goto out;
        }
        offset += (uint32_t)got;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_COMMIT, &op) != 0) {
        goto out;
    }

    printf("provisioned %s (%llu bytes)\n", meta.tensor_name, (unsigned long long)meta.data_size_bytes);
    rc = 0;

out:
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    free(chunk);
    fclose(bin);
    return rc;
}

static int provision_ffn_meta(const struct llm_tz_ffn_meta *meta, const char *bin_path, size_t chunk_size)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    FILE *bin;
    uint8_t *chunk;
    uint32_t offset = 0;
    int rc = -1;

    bin = fopen(bin_path, "rb");
    if (!bin) {
        perror(bin_path);
        return -1;
    }
    chunk = (uint8_t *)malloc(chunk_size);
    if (!chunk) {
        fclose(bin);
        return -1;
    }
    if (open_session(&ctx, &sess) != 0) {
        free(chunk);
        fclose(bin);
        return -1;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)meta;
    op.params[0].tmpref.size = sizeof(*meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_FFN_BEGIN, &op) != 0) {
        goto out;
    }

    while ((uint64_t)offset < meta->data_size_bytes) {
        size_t want = chunk_size;
        size_t got;
        if ((uint64_t)offset + want > meta->data_size_bytes) {
            want = (size_t)(meta->data_size_bytes - offset);
        }
        got = fread(chunk, 1, want, bin);
        if (got != want) {
            fprintf(stderr, "short read from FFN secret bin\n");
            goto out;
        }

        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = offset;
        op.params[1].tmpref.buffer = chunk;
        op.params[1].tmpref.size = got;
        if (offset == 0 || (offset % (1024 * 1024)) == 0) {
            fprintf(stderr, "provision-protected-linear write offset=%u size=%zu\n", offset, got);
        }
        if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_FFN_WRITE, &op) != 0) {
            goto out;
        }
        offset += (uint32_t)got;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_FFN_COMMIT, &op) != 0) {
        goto out;
    }

    printf("provisioned protected-linear block %u rank=%u (%llu bytes)\n",
           meta->block_index, meta->rank, (unsigned long long)meta->data_size_bytes);
    rc = 0;

out:
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    free(chunk);
    fclose(bin);
    return rc;
}

static int provision_ffn_fm_meta(const struct llm_tz_ffn_fm_meta *meta, const char *bin_path, size_t chunk_size)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    FILE *bin;
    uint8_t *chunk;
    uint32_t offset = 0;
    int rc = -1;

    bin = fopen(bin_path, "rb");
    if (!bin) {
        perror(bin_path);
        return -1;
    }
    chunk = (uint8_t *)malloc(chunk_size);
    if (!chunk) {
        fclose(bin);
        return -1;
    }
    if (open_session(&ctx, &sess) != 0) {
        free(chunk);
        fclose(bin);
        return -1;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)meta;
    op.params[0].tmpref.size = sizeof(*meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_FFN_FM_BEGIN, &op) != 0) {
        goto out;
    }

    while ((uint64_t)offset < meta->data_size_bytes) {
        size_t want = chunk_size;
        size_t got;
        if ((uint64_t)offset + want > meta->data_size_bytes) {
            want = (size_t)(meta->data_size_bytes - offset);
        }
        got = fread(chunk, 1, want, bin);
        if (got != want) {
            fprintf(stderr, "short read from FFN FM factor bin\n");
            goto out;
        }

        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = offset;
        op.params[1].tmpref.buffer = chunk;
        op.params[1].tmpref.size = got;
        if (offset == 0 || (offset % (1024 * 1024)) == 0) {
            fprintf(stderr, "provision-protected-linear-fm write offset=%u size=%zu\n", offset, got);
        }
        if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_FFN_FM_WRITE, &op) != 0) {
            goto out;
        }
        offset += (uint32_t)got;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_FFN_FM_COMMIT, &op) != 0) {
        goto out;
    }

    printf("provisioned protected-linear FM factors shapes=%u rank=%u (%llu bytes)\n",
           meta->n_shape_classes, meta->rank, (unsigned long long)meta->data_size_bytes);
    rc = 0;

out:
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    free(chunk);
    fclose(bin);
    return rc;
}

static int command_provision_ffn(const char *meta_path, const char *bin_path, size_t chunk_size)
{
    struct llm_tz_ffn_meta meta;

    if (load_ffn_meta(meta_path, &meta) != 0 || file_size_u64(bin_path, &meta.data_size_bytes) != 0) {
        return -1;
    }
    return provision_ffn_meta(&meta, bin_path, chunk_size);
}

static int path_join(char *out, size_t out_size, const char *dir, const char *file)
{
    int n = snprintf(out, out_size, "%s/%s", dir, file);
    return n > 0 && (size_t)n < out_size ? 0 : -1;
}

static int path_dirname(char *out, size_t out_size, const char *path)
{
    const char *slash = strrchr(path, '/');
    size_t len;

    if (!slash) {
        return snprintf(out, out_size, ".") > 0 ? 0 : -1;
    }
    if (slash == path) {
        return snprintf(out, out_size, "/") > 0 ? 0 : -1;
    }
    len = (size_t)(slash - path);
    if (len + 1 > out_size) {
        return -1;
    }
    memcpy(out, path, len);
    out[len] = '\0';
    return 0;
}

static int path_resolve_ref(char *out, size_t out_size, const char *base_dir, const char *ref)
{
    if (ref[0] == '/') {
        int n = snprintf(out, out_size, "%s", ref);
        return n > 0 && (size_t)n < out_size ? 0 : -1;
    }
    return path_join(out, out_size, base_dir, ref);
}

static int path_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        return 0;
    }
    fclose(f);
    return 1;
}

static int shell_quote(char *out, size_t out_size, const char *s)
{
    size_t n = 0;

    if (n + 1 >= out_size) {
        return -1;
    }
    out[n++] = '\'';
    while (*s) {
        if (*s == '\'') {
            const char *q = "'\\''";
            while (*q) {
                if (n + 1 >= out_size) {
                    return -1;
                }
                out[n++] = *q++;
            }
        } else {
            if (n + 1 >= out_size) {
                return -1;
            }
            out[n++] = *s;
        }
        s++;
    }
    if (n + 1 >= out_size) {
        return -1;
    }
    out[n++] = '\'';
    out[n] = '\0';
    return 0;
}

static int verify_file_sha256(const char *path, const char *expected_hex)
{
    char quoted[768];
    char cmd[900];
    char got[LLM_TZ_SHA256_SIZE * 2 + 1];
    FILE *p;

    if (strlen(expected_hex) != LLM_TZ_SHA256_SIZE * 2) {
        fprintf(stderr, "bad SHA256 length for %s\n", path);
        return -1;
    }
    if (shell_quote(quoted, sizeof(quoted), path) != 0 ||
        snprintf(cmd, sizeof(cmd), "sha256sum -- %s", quoted) >= (int)sizeof(cmd)) {
        fprintf(stderr, "failed to build sha256sum command for %s\n", path);
        return -1;
    }
    p = popen(cmd, "r");
    if (!p) {
        perror("sha256sum");
        return -1;
    }
    if (fscanf(p, "%64s", got) != 1) {
        pclose(p);
        fprintf(stderr, "failed to read sha256sum for %s\n", path);
        return -1;
    }
    if (pclose(p) != 0) {
        fprintf(stderr, "sha256sum failed for %s\n", path);
        return -1;
    }
    if (strcmp(got, expected_hex) != 0) {
        fprintf(stderr, "policy hash mismatch for %s\nexpected=%s\nactual  =%s\n",
                path, expected_hex, got);
        return -1;
    }
    return 0;
}

static int verify_policy_file_hash(const char *json, const char *policy_dir,
                                   const char *path_key, const char *hash_key)
{
    char ref[512];
    char path[512];
    char expected[LLM_TZ_SHA256_SIZE * 2 + 1];

    if (json_get_string(json, path_key, ref, sizeof(ref)) != 0 ||
        json_get_string(json, hash_key, expected, sizeof(expected)) != 0 ||
        path_resolve_ref(path, sizeof(path), policy_dir, ref) != 0) {
        fprintf(stderr, "failed to parse policy hash entry: %s / %s\n", path_key, hash_key);
        return -1;
    }
    return verify_file_sha256(path, expected);
}

static int parse_policy_binding_json(const char *json, struct llm_tz_policy_binding *binding)
{
    char public_model_sha[LLM_TZ_SHA256_SIZE * 2 + 1];
    char runtime_meta_sha[LLM_TZ_SHA256_SIZE * 2 + 1];

    memset(binding, 0, sizeof(*binding));
    binding->version = 1;
    if (json_get_string(json, "policy_id", binding->policy_id, sizeof(binding->policy_id)) != 0 ||
        json_get_string(json, "public_model_sha256", public_model_sha, sizeof(public_model_sha)) != 0 ||
        json_get_string(json, "runtime_meta_sha256", runtime_meta_sha, sizeof(runtime_meta_sha)) != 0 ||
        parse_sha256_hex(public_model_sha, binding->public_model_sha256) != 0 ||
        parse_sha256_hex(runtime_meta_sha, binding->runtime_meta_sha256) != 0) {
        return -1;
    }
    return 0;
}

static int read_runner_auth_key_file(struct llm_tz_runner_auth_key *auth_key)
{
    FILE *f = fopen(LLM_TZ_RUNNER_AUTH_KEY_PATH, "rb");

    if (!f) {
        perror(LLM_TZ_RUNNER_AUTH_KEY_PATH);
        return -1;
    }
    memset(auth_key, 0, sizeof(*auth_key));
    auth_key->version = LLM_TZ_RUNNER_AUTH_VERSION;
    auth_key->key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
    if (fread(auth_key->key, 1, sizeof(auth_key->key), f) != sizeof(auth_key->key)) {
        fclose(f);
        fprintf(stderr, "failed to read 32-byte runner auth key: %s\n", LLM_TZ_RUNNER_AUTH_KEY_PATH);
        return -1;
    }
    fclose(f);
    return 0;
}

static void build_policy_auth_message(struct llm_tz_policy_auth_message *msg,
                                      const struct llm_tz_policy_binding *binding,
                                      const struct llm_tz_policy_session_challenge *challenge)
{
    static const uint8_t domain[LLM_TZ_RUNNER_AUTH_DOMAIN_SIZE] = {
        'L', 'L', 'M', '-', 'T', 'Z', '-', 'A',
        'U', 'T', 'H', '-', 'v', '1', 0, 0
    };
    static const uint8_t ta_uuid[16] = {
        0x8a, 0xaa, 0xf2, 0x00, 0x24, 0x50, 0x4d, 0x0e,
        0x8f, 0x0b, 0x2b, 0x55, 0x56, 0x6d, 0x11, 0x01
    };

    memset(msg, 0, sizeof(*msg));
    memcpy(msg->domain, domain, sizeof(msg->domain));
    memcpy(msg->ta_uuid, ta_uuid, sizeof(msg->ta_uuid));
    msg->version = LLM_TZ_RUNNER_AUTH_VERSION;
    msg->key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
    memcpy(msg->policy_id, binding->policy_id, sizeof(msg->policy_id));
    memcpy(msg->public_model_sha256, binding->public_model_sha256, sizeof(msg->public_model_sha256));
    memcpy(msg->runtime_meta_sha256, binding->runtime_meta_sha256, sizeof(msg->runtime_meta_sha256));
    memcpy(msg->session_instance_id, challenge->session_instance_id, sizeof(msg->session_instance_id));
    memcpy(msg->nonce, challenge->nonce, sizeof(msg->nonce));
}

static int compute_policy_auth_mac(const struct llm_tz_runner_auth_key *auth_key,
                                   const struct llm_tz_policy_binding *binding,
                                   const struct llm_tz_policy_session_challenge *challenge,
                                   uint8_t mac[LLM_TZ_RUNNER_AUTH_MAC_SIZE])
{
    struct llm_tz_policy_auth_message msg;
    int rc;

    build_policy_auth_message(&msg, binding, challenge);
    rc = llm_tz_hmac_sha256(auth_key->key, sizeof(auth_key->key),
                            (const uint8_t *)&msg, sizeof(msg), mac);
    memset(&msg, 0, sizeof(msg));
    return rc;
}

static int provision_policy_binding(const struct llm_tz_policy_binding *binding)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    int rc = -1;

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)binding;
    op.params[0].tmpref.size = sizeof(*binding);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_POLICY_BINDING, &op) == 0) {
        rc = 0;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int provision_runner_auth_key(const struct llm_tz_runner_auth_key *auth_key)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    int rc = -1;

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)auth_key;
    op.params[0].tmpref.size = sizeof(*auth_key);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_RUNNER_AUTH_KEY, &op) == 0) {
        rc = 0;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int provision_rknpu_measurement(
    const struct llm_tz_rknpu_measurement_baseline *baseline)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    int rc = -1;

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)baseline;
    op.params[0].tmpref.size = sizeof(*baseline);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_RKNPU_MEASUREMENT, &op) == 0) {
        rc = 0;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int command_seal_provisioning(void)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    int rc = -1;

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_SEAL_PROVISIONING, &op) == 0) {
        rc = 0;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    if (rc == 0) {
        printf("sealed LLM-TZ provisioning state\n");
    }
    return rc;
}

static int command_provision_rknpu_measurement(const char *driver_version_code,
                                               const char *text_size,
                                               const char *text_sha256)
{
    struct llm_tz_rknpu_measurement_baseline baseline;

    memset(&baseline, 0, sizeof(baseline));
    baseline.version = LLM_TZ_RKNPU_MEASUREMENT_VERSION;
    baseline.driver_version_code = (uint32_t)strtoul(driver_version_code, NULL, 0);
    baseline.text_size = strtoull(text_size, NULL, 0);
    if (parse_sha256_hex(text_sha256, baseline.text_sha256) != 0 ||
        baseline.driver_version_code == 0 ||
        baseline.text_size == 0) {
        fprintf(stderr, "bad RKNPU measurement baseline\n");
        return -1;
    }
    if (provision_rknpu_measurement(&baseline) != 0) {
        return -1;
    }
    printf("provisioned RKNPU measurement baseline: driver_version_code=%u text_size=%llu\n",
           baseline.driver_version_code,
           (unsigned long long)baseline.text_size);
    return 0;
}

static int command_provision_act_group_perm_bundle(const char *bundle_dir, size_t chunk_size,
                                                   int allow_empty);
static int command_provision_act_orthmix_bundle(const char *manifest_path, size_t chunk_size);

static int command_provision_ffn_bundle(const char *bundle_dir, size_t chunk_size)
{
    char manifest_path[512];
    char secret_path[512];
    char secret_file[128];
    char fm_factor_file[128];
    char *json;
    const char *cursor;
    uint32_t n_blocks = 0;
    int rc = -1;

    if (path_join(manifest_path, sizeof(manifest_path), bundle_dir, "manifest.json") != 0) {
        return -1;
    }
    json = read_text_file(manifest_path);
    if (!json) {
        return -1;
    }

    if (json_get_string(json, "fm_factor_file", fm_factor_file, sizeof(fm_factor_file)) == 0) {
        struct llm_tz_ffn_fm_meta fm_meta;
        uint64_t factor_size;

        if (parse_ffn_fm_meta_json(json, &fm_meta) != 0 ||
            path_join(secret_path, sizeof(secret_path), bundle_dir, fm_factor_file) != 0 ||
            file_size_u64(secret_path, &factor_size) != 0) {
            fprintf(stderr, "failed to parse protected-linear FM factors in bundle manifest: %s\n", manifest_path);
            goto out;
        }
        fm_meta.data_size_bytes = factor_size;
        if (provision_ffn_fm_meta(&fm_meta, secret_path, chunk_size) != 0) {
            goto out;
        }
    }

    cursor = json;
    while ((cursor = find_json_key(cursor, "block_index")) != NULL) {
        struct llm_tz_ffn_meta meta;
        uint64_t secret_size;
        uint64_t block_index;

        if (json_get_u64(cursor, "block_index", &block_index) != 0 ||
            block_index >= LLM_TZ_MAX_FFN_BLOCKS ||
            parse_ffn_meta_json(cursor, &meta, (uint32_t)block_index) != 0 ||
            json_get_string(cursor, "secret_file", secret_file, sizeof(secret_file)) != 0) {
            fprintf(stderr, "failed to parse block in bundle manifest: %s\n", manifest_path);
            goto out;
        }
        if (path_join(secret_path, sizeof(secret_path), bundle_dir, secret_file) != 0 ||
            file_size_u64(secret_path, &secret_size) != 0) {
            goto out;
        }
        meta.data_size_bytes = secret_size;
        if (provision_ffn_meta(&meta, secret_path, chunk_size) != 0) {
            goto out;
        }
        n_blocks++;
        cursor++;
    }
    if (n_blocks == 0) {
        fprintf(stderr, "no blocks found in bundle manifest: %s\n", manifest_path);
        goto out;
    }
    rc = 0;

out:
    free(json);
    return rc;
}

static int command_provision_policy(const char *policy_path, size_t chunk_size)
{
    char policy_dir[512];
    char secret_ref[512];
    char secret_dir[512];
    char manifest_path[512];
    char act_group_manifest_path[512];
    char orthmix_manifest_path[512];
    struct llm_tz_policy_binding binding;
    struct llm_tz_runner_auth_key auth_key;
    char mode[64];
    const char *orthmix_section;
    char *json;
    int did_any = 0;
    int rc = -1;

    json = read_text_file(policy_path);
    if (!json) {
        return -1;
    }
    if (path_dirname(policy_dir, sizeof(policy_dir), policy_path) != 0 ||
        json_get_string(json, "secret_dir", secret_ref, sizeof(secret_ref)) != 0 ||
        path_resolve_ref(secret_dir, sizeof(secret_dir), policy_dir, secret_ref) != 0) {
        fprintf(stderr, "failed to parse policy package paths: %s\n", policy_path);
        goto out;
    }

    if (verify_policy_file_hash(json, policy_dir, "model", "public_model_sha256") != 0 ||
        verify_policy_file_hash(json, policy_dir, "runtime_meta", "runtime_meta_sha256") != 0 ||
        verify_policy_file_hash(json, policy_dir, "secret_manifest", "secret_manifest_sha256") != 0) {
        goto out;
    }

    orthmix_section = find_json_key(json, "activation_group_orthogonal_mix");
    if (orthmix_section && json_get_string(orthmix_section, "scheme", mode, sizeof(mode)) == 0 &&
        strcmp(mode, "group_orthogonal_mix") == 0) {
        char runtime_ref[512];
        char manifest_ref[512];
        char orthmix_manifest_ref[512];

        if (strstr(json, "\"protected_linear\": {\n    \"enabled\": true") &&
            strstr(json, "\"activation_group_permutation\": {\n    \"enabled\": false") &&
            json_get_string(json, "runtime_meta", runtime_ref, sizeof(runtime_ref)) == 0 &&
            json_get_string(json, "orthmix_manifest", orthmix_manifest_ref,
                            sizeof(orthmix_manifest_ref)) == 0 &&
            verify_policy_file_hash(json, policy_dir, "orthmix_manifest",
                                    "orthmix_manifest_sha256") == 0 &&
            path_resolve_ref(act_group_manifest_path, sizeof(act_group_manifest_path), policy_dir,
                             runtime_ref) == 0 &&
            path_resolve_ref(orthmix_manifest_path, sizeof(orthmix_manifest_path), policy_dir,
                             orthmix_manifest_ref) == 0 &&
            path_join(manifest_path, sizeof(manifest_path), secret_dir, "manifest.json") == 0 &&
            path_exists(manifest_path) && path_exists(orthmix_manifest_path)) {
            if (parse_policy_binding_json(json, &binding) != 0 ||
                read_runner_auth_key_file(&auth_key) != 0 ||
                provision_policy_binding(&binding) != 0 ||
                provision_runner_auth_key(&auth_key) != 0) goto out;
            memset(&auth_key, 0, sizeof(auth_key));
            if (command_provision_ffn_bundle(secret_dir, chunk_size) != 0 ||
                provision_act_orthmix_runtime_meta_raw(act_group_manifest_path) != 0 ||
                command_provision_act_orthmix_bundle(orthmix_manifest_path, chunk_size) != 0) goto out;
            printf("provisioned v3 ffn_and_group_orthogonal_mix policy binding: %s\n",
                   binding.policy_id);
            rc = 0;
            goto out;
        }

        if (strstr(json, "\"protected_linear\": {\n    \"enabled\": true") ||
            strstr(json, "\"activation_group_permutation\": {\n    \"enabled\": true") ||
            json_get_string(json, "runtime_meta", runtime_ref, sizeof(runtime_ref)) != 0 ||
            json_get_string(json, "secret_manifest", manifest_ref, sizeof(manifest_ref)) != 0 ||
            path_resolve_ref(manifest_path, sizeof(manifest_path), policy_dir, manifest_ref) != 0 ||
            !path_exists(manifest_path)) {
            fprintf(stderr, "invalid v2 group_orthogonal_mix policy layout\n");
            goto out;
        }
        if (parse_policy_binding_json(json, &binding) != 0 ||
            read_runner_auth_key_file(&auth_key) != 0 ||
            provision_policy_binding(&binding) != 0 ||
            provision_runner_auth_key(&auth_key) != 0) goto out;
        memset(&auth_key, 0, sizeof(auth_key));
        if (path_resolve_ref(act_group_manifest_path, sizeof(act_group_manifest_path), policy_dir, runtime_ref) != 0 ||
            provision_act_orthmix_runtime_meta_raw(act_group_manifest_path) != 0 ||
            command_provision_act_orthmix_bundle(manifest_path, chunk_size) != 0) goto out;
        printf("provisioned v2 group_orthogonal_mix policy binding: %s\n", binding.policy_id);
        rc = 0;
        goto out;
    }

    if (verify_policy_file_hash(json, policy_dir, "act_group_perm_manifest", "act_group_perm_manifest_sha256") != 0) {
        goto out;
    }
    if (parse_policy_binding_json(json, &binding) != 0 ||
        read_runner_auth_key_file(&auth_key) != 0 ||
        provision_policy_binding(&binding) != 0 ||
        provision_runner_auth_key(&auth_key) != 0) {
        goto out;
    }
    printf("provisioned policy binding: %s\n", binding.policy_id);
    printf("provisioned runner auth key: key_id=%u\n", auth_key.key_id);
    memset(&auth_key, 0, sizeof(auth_key));

    if (path_join(manifest_path, sizeof(manifest_path), secret_dir, "manifest.json") != 0 ||
        path_join(act_group_manifest_path, sizeof(act_group_manifest_path), secret_dir, "act_group_perm_manifest.json") != 0) {
        goto out;
    }

    if (path_exists(manifest_path)) {
        if (command_provision_ffn_bundle(secret_dir, chunk_size) != 0) {
            goto out;
        }
        did_any = 1;
    }
    if (path_exists(act_group_manifest_path)) {
        if (command_provision_act_group_perm_bundle(
                secret_dir, chunk_size,
                policy_declares_null_activation_group_permutation(json)) != 0) {
            goto out;
        }
        did_any = 1;
    }
    if (!did_any) {
        fprintf(stderr, "policy has no provisionable secret manifests under: %s\n", secret_dir);
        goto out;
    }
    rc = 0;

out:
    free(json);
    return rc;
}

static int open_policy_session_begin(TEEC_Session *sess,
                                     const struct llm_tz_policy_binding *binding,
                                     struct llm_tz_policy_session_challenge *challenge)
{
    TEEC_Operation op;

    memset(challenge, 0, sizeof(*challenge));
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)binding;
    op.params[0].tmpref.size = sizeof(*binding);
    op.params[1].tmpref.buffer = challenge;
    op.params[1].tmpref.size = sizeof(*challenge);
    return invoke_simple(sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN, &op);
}

static int open_policy_session_finish(TEEC_Session *sess,
                                      const struct llm_tz_policy_session_finish *finish)
{
    TEEC_Operation op;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)finish;
    op.params[0].tmpref.size = sizeof(*finish);
    return invoke_simple(sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH, &op);
}

static int open_policy_session(TEEC_Session *sess,
                               const struct llm_tz_policy_binding *binding)
{
    struct llm_tz_runner_auth_key auth_key;
    struct llm_tz_policy_session_challenge challenge;
    struct llm_tz_policy_session_finish finish;
    int rc = -1;

    if (read_runner_auth_key_file(&auth_key) != 0 ||
        open_policy_session_begin(sess, binding, &challenge) != 0) {
        goto out;
    }
    if (challenge.version != LLM_TZ_RUNNER_AUTH_VERSION ||
        challenge.key_id != LLM_TZ_RUNNER_AUTH_KEY_ID ||
        strcmp(challenge.policy_id, binding->policy_id) != 0) {
        fprintf(stderr, "policy session challenge mismatch\n");
        goto out;
    }
    memset(&finish, 0, sizeof(finish));
    finish.version = LLM_TZ_RUNNER_AUTH_VERSION;
    finish.key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
    if (compute_policy_auth_mac(&auth_key, binding, &challenge, finish.mac) != 0 ||
        open_policy_session_finish(sess, &finish) != 0) {
        goto out;
    }
    rc = 0;

out:
    memset(&auth_key, 0, sizeof(auth_key));
    memset(&challenge, 0, sizeof(challenge));
    memset(&finish, 0, sizeof(finish));
    return rc;
}

static int close_policy_session(TEEC_Session *sess)
{
    TEEC_Operation op;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    return invoke_simple(sess, LLM_TZ_CMD_CLOSE_POLICY_SESSION, &op);
}

static int open_policy_session_from_env(TEEC_Session *sess)
{
    const char *policy_path = getenv("LLM_TZ_POLICY");
    struct llm_tz_policy_binding binding;
    char *json;
    int rc;

    if (!policy_path || policy_path[0] == '\0') {
        fprintf(stderr, "LLM_TZ_POLICY is required for policy-session protected selftest\n");
        return -1;
    }
    json = read_text_file(policy_path);
    if (!json) {
        return -1;
    }
    rc = parse_policy_binding_json(json, &binding);
    free(json);
    if (rc != 0) {
        fprintf(stderr, "failed to parse policy binding JSON: %s\n", policy_path);
        return -1;
    }
    return open_policy_session(sess, &binding);
}

static int expect_command_result(TEEC_Session *sess, uint32_t cmd,
                                 TEEC_Operation *op, TEEC_Result expected)
{
    uint32_t origin = 0;
    TEEC_Result res = TEEC_InvokeCommand(sess, cmd, op, &origin);

    if (res != expected) {
        fprintf(stderr, "TEEC_InvokeCommand cmd=%u expected 0x%x, got 0x%x origin=0x%x\n",
                cmd, expected, res, origin);
        return -1;
    }
    return 0;
}

static int command_policy_session_selftest(const char *policy_path)
{
    char policy_dir[512];
    struct llm_tz_policy_binding binding;
    struct llm_tz_policy_binding tampered;
    struct llm_tz_runner_auth_key auth_key;
    struct llm_tz_policy_session_challenge challenge;
    struct llm_tz_policy_session_finish finish;
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    char *json;
    int rc = -1;

    json = read_text_file(policy_path);
    if (!json) {
        return -1;
    }
    if (path_dirname(policy_dir, sizeof(policy_dir), policy_path) != 0 ||
        verify_policy_file_hash(json, policy_dir, "model", "public_model_sha256") != 0 ||
        verify_policy_file_hash(json, policy_dir, "runtime_meta", "runtime_meta_sha256") != 0 ||
        parse_policy_binding_json(json, &binding) != 0) {
        goto out_json;
    }

    if (open_session(&ctx, &sess) != 0) {
        goto out_json;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (expect_command_result(&sess, LLM_TZ_CMD_MATMUL, &op, LLM_TZ_ERR_BAD_STATE) != 0) {
        goto out_session;
    }

    if (read_runner_auth_key_file(&auth_key) != 0) {
        goto out_session;
    }

    tampered = binding;
    tampered.runtime_meta_sha256[0] ^= 0x01;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &tampered;
    op.params[0].tmpref.size = sizeof(tampered);
    op.params[1].tmpref.buffer = &challenge;
    op.params[1].tmpref.size = sizeof(challenge);
    if (expect_command_result(&sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN, &op, LLM_TZ_ERR_BAD_STATE) != 0) {
        goto out_session;
    }

    if (open_policy_session_begin(&sess, &binding, &challenge) != 0) {
        goto out_session;
    }
    memset(&finish, 0, sizeof(finish));
    finish.version = LLM_TZ_RUNNER_AUTH_VERSION;
    finish.key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
    if (compute_policy_auth_mac(&auth_key, &binding, &challenge, finish.mac) != 0 ||
        open_policy_session_finish(&sess, &finish) != 0) {
        goto out_session;
    }
    if (close_policy_session(&sess) != 0) {
        goto out_session;
    }

    if (open_policy_session_begin(&sess, &binding, &challenge) != 0) {
        goto out_session;
    }
    finish.mac[0] ^= 0x01;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &finish;
    op.params[0].tmpref.size = sizeof(finish);
    if (expect_command_result(&sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH, &op, TEE_ERROR_MAC_INVALID) != 0) {
        goto out_session;
    }
    if (expect_command_result(&sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH, &op, LLM_TZ_ERR_BAD_STATE) != 0) {
        goto out_session;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &binding;
    op.params[0].tmpref.size = sizeof(binding);
    op.params[1].tmpref.buffer = &challenge;
    op.params[1].tmpref.size = sizeof(challenge);
    if (expect_command_result(&sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN, &op, LLM_TZ_ERR_BAD_STATE) != 0) {
        goto out_session;
    }

    printf("policy session selftest ok policy_id=%s\n", binding.policy_id);
    rc = 0;

out_session:
    memset(&auth_key, 0, sizeof(auth_key));
    memset(&challenge, 0, sizeof(challenge));
    memset(&finish, 0, sizeof(finish));
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
out_json:
    free(json);
    return rc;
}

static int provision_act_perm_meta(const struct llm_tz_act_perm_meta *meta,
                                   const char *bin_path,
                                   size_t chunk_size)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    FILE *bin;
    uint8_t *chunk;
    uint32_t offset = 0;
    int rc = -1;

    bin = fopen(bin_path, "rb");
    if (!bin) {
        perror(bin_path);
        return -1;
    }
    chunk = (uint8_t *)malloc(chunk_size);
    if (!chunk) {
        fclose(bin);
        return -1;
    }
    if (open_session(&ctx, &sess) != 0) {
        free(chunk);
        fclose(bin);
        return -1;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)meta;
    op.params[0].tmpref.size = sizeof(*meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_PERM_BEGIN, &op) != 0) {
        goto out;
    }

    while ((uint64_t)offset < meta->data_size_bytes) {
        size_t want = chunk_size;
        size_t got;
        if ((uint64_t)offset + want > meta->data_size_bytes) {
            want = (size_t)(meta->data_size_bytes - offset);
        }
        got = fread(chunk, 1, want, bin);
        if (got != want) {
            fprintf(stderr, "short read from activation permutation bin\n");
            goto out;
        }

        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = offset;
        op.params[1].tmpref.buffer = chunk;
        op.params[1].tmpref.size = got;
        fprintf(stderr, "provision-act-perm write offset=%u size=%zu\n", offset, got);
        if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_PERM_WRITE, &op) != 0) {
            goto out;
        }
        offset += (uint32_t)got;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_PERM_COMMIT, &op) != 0) {
        goto out;
    }

    printf("provisioned activation permutation block %u location=%u channels=%u max_tokens=%u (%llu bytes)\n",
           meta->block_index, meta->location_id, meta->channels, meta->max_runtime_tokens,
           (unsigned long long)meta->data_size_bytes);
    rc = 0;

out:
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    free(chunk);
    fclose(bin);
    return rc;
}

static int command_provision_act_perm_bundle(const char *bundle_dir, size_t chunk_size)
{
    char manifest_path[512];
    char secret_path[512];
    char secret_file[128];
    char *json;
    const char *cursor;
    struct llm_tz_act_perm_meta meta;
    uint64_t secret_size;
    int rc = -1;

    if (path_join(manifest_path, sizeof(manifest_path), bundle_dir, "act_perm_manifest.json") != 0) {
        return -1;
    }
    json = read_text_file(manifest_path);
    if (!json) {
        return -1;
    }
    cursor = find_json_key(json, "block_index");
    if (!cursor ||
        parse_act_perm_meta_json(cursor, &meta) != 0 ||
        json_get_string(cursor, "secret", secret_file, sizeof(secret_file)) != 0) {
        fprintf(stderr, "failed to parse activation permutation manifest: %s\n", manifest_path);
        goto out;
    }
    if (meta.block_index >= LLM_TZ_MAX_ACT_PERM_BLOCKS ||
        meta.location_id != LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO ||
        meta.channels == 0 ||
        meta.max_runtime_tokens == 0) {
        fprintf(stderr, "activation permutation provision requires channels>0 max_runtime_tokens>0\n");
        goto out;
    }
    if (path_join(secret_path, sizeof(secret_path), bundle_dir, secret_file) != 0 ||
        file_size_u64(secret_path, &secret_size) != 0 ||
        secret_size != meta.data_size_bytes) {
        goto out;
    }
    rc = provision_act_perm_meta(&meta, secret_path, chunk_size);

out:
    free(json);
    return rc;
}

static int command_act_perm_selftest(uint32_t block_index, uint32_t n_tokens, uint32_t channels)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    uint32_t *perm = NULL;
    float *original = NULL;
    float *permuted = NULL;
    float *restored = NULL;
    int policy_open = 0;
    int rc = -1;

    if (n_tokens == 0 || n_tokens > 64) {
        fprintf(stderr, "n_tokens must be in [1,64]\n");
        return -1;
    }
    perm = (uint32_t *)calloc(channels, sizeof(uint32_t));
    original = (float *)malloc((size_t)n_tokens * channels * sizeof(float));
    permuted = (float *)malloc((size_t)n_tokens * channels * sizeof(float));
    restored = (float *)malloc((size_t)n_tokens * channels * sizeof(float));
    if (!perm || !original || !permuted || !restored) {
        goto out_free;
    }
    if (open_session(&ctx, &sess) != 0) {
        goto out_free;
    }
    if (open_policy_session_from_env(&sess) != 0) {
        goto out_session;
    }
    policy_open = 1;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = block_index;
    op.params[0].value.b = LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
    op.params[1].tmpref.buffer = perm;
    op.params[1].tmpref.size = (size_t)channels * sizeof(uint32_t);
    if (invoke_simple(&sess, LLM_TZ_CMD_ACT_FORWARD_CHANNEL_PERM, &op) != 0) {
        goto out_session;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < channels; ++c) {
            original[(size_t)t * channels + c] = (float)((t + 1) * 100000 + c);
        }
    }
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t new_c = 0; new_c < channels; ++new_c) {
            if (perm[new_c] >= channels) {
                fprintf(stderr, "bad channel perm[%u]=%u\n", new_c, perm[new_c]);
                goto out_session;
            }
            permuted[(size_t)t * channels + new_c] = original[(size_t)t * channels + perm[new_c]];
        }
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
    op.params[1].value.a = n_tokens;
    op.params[1].value.b = channels;
    op.params[2].tmpref.buffer = permuted;
    op.params[2].tmpref.size = (size_t)n_tokens * channels * sizeof(float);
    op.params[3].tmpref.buffer = restored;
    op.params[3].tmpref.size = (size_t)n_tokens * channels * sizeof(float);
    if (invoke_simple(&sess, LLM_TZ_CMD_ACT_INVERSE_CHANNELS, &op) != 0) {
        goto out_session;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < channels; ++c) {
            const size_t idx = (size_t)t * channels + c;
            if (restored[idx] != original[idx]) {
                fprintf(stderr, "act perm selftest mismatch token=%u channel=%u got=%.1f expected=%.1f\n",
                        t, c, restored[idx], original[idx]);
                goto out_session;
            }
        }
    }
    printf("activation perm selftest ok block=%u n_tokens=%u channels=%u\n",
           block_index, n_tokens, channels);
    rc = 0;

out_session:
    if (policy_open) {
        close_policy_session(&sess);
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
out_free:
    free(perm);
    free(original);
    free(permuted);
    free(restored);
    return rc;
}

static int provision_act_group_perm_meta(const struct llm_tz_act_group_perm_meta *meta,
                                         const char *bin_path,
                                         size_t chunk_size)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    FILE *bin;
    uint8_t *chunk;
    uint32_t offset = 0;
    int rc = -1;

    bin = fopen(bin_path, "rb");
    if (!bin) {
        perror(bin_path);
        return -1;
    }
    chunk = (uint8_t *)malloc(chunk_size);
    if (!chunk) {
        fclose(bin);
        return -1;
    }
    if (open_session(&ctx, &sess) != 0) {
        free(chunk);
        fclose(bin);
        return -1;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)meta;
    op.params[0].tmpref.size = sizeof(*meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_BEGIN, &op) != 0) {
        goto out;
    }

    while ((uint64_t)offset < meta->data_size_bytes) {
        size_t want = chunk_size;
        size_t got;
        if ((uint64_t)offset + want > meta->data_size_bytes) {
            want = (size_t)(meta->data_size_bytes - offset);
        }
        got = fread(chunk, 1, want, bin);
        if (got != want) {
            fprintf(stderr, "short read from activation group permutation bin\n");
            goto out;
        }

        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_INPUT, TEEC_NONE, TEEC_NONE);
        op.params[0].value.a = offset;
        op.params[1].tmpref.buffer = chunk;
        op.params[1].tmpref.size = got;
        fprintf(stderr, "provision-act-group-perm write offset=%u size=%zu\n", offset, got);
        if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_WRITE, &op) != 0) {
            goto out;
        }
        offset += (uint32_t)got;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_PROVISION_ACT_GROUP_PERM_COMMIT, &op) != 0) {
        goto out;
    }

    printf("provisioned activation group permutation block %u location=%u channels=%u group_size=%u max_tokens=%u (%llu bytes)\n",
           meta->block_index, meta->location_id, meta->channels, meta->group_size,
           meta->max_runtime_tokens, (unsigned long long)meta->data_size_bytes);
    rc = 0;

out:
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    free(chunk);
    fclose(bin);
    return rc;
}

static int command_provision_act_group_perm_bundle(const char *bundle_dir, size_t chunk_size,
                                                   int allow_empty)
{
    char manifest_path[512];
    char secret_path[512];
    char secret_file[128];
    char *json;
    const char *cursor;
    uint32_t n_blocks = 0;
    int rc = -1;

    if (path_join(manifest_path, sizeof(manifest_path), bundle_dir, "act_group_perm_manifest.json") != 0) {
        return -1;
    }
    json = read_text_file(manifest_path);
    if (!json) {
        return -1;
    }
    cursor = json;
    while ((cursor = find_json_key(cursor, "block_index")) != NULL) {
        struct llm_tz_act_group_perm_meta meta;
        uint64_t secret_size;

        if (parse_act_group_perm_meta_json(cursor, &meta) != 0 ||
            json_get_string(cursor, "secret", secret_file, sizeof(secret_file)) != 0) {
            fprintf(stderr, "failed to parse activation group permutation manifest: %s\n", manifest_path);
            goto out;
        }
        if (meta.location_id != LLM_TZ_ACT_GROUP_PERM_LOCATION_ATTN_OUT_BEFORE_WO ||
            meta.channels == 0 || meta.group_size == 0 ||
            meta.channels % meta.group_size != 0 ||
            meta.n_groups != meta.channels / meta.group_size) {
            fprintf(stderr, "activation group permutation provision requires channels%%group_size==0 (got channels=%u group_size=%u)\n",
                    meta.channels, meta.group_size);
            goto out;
        }
        if (path_join(secret_path, sizeof(secret_path), bundle_dir, secret_file) != 0 ||
            file_size_u64(secret_path, &secret_size) != 0 ||
            secret_size != meta.data_size_bytes) {
            goto out;
        }
        if (provision_act_group_perm_meta(&meta, secret_path, chunk_size) != 0) {
            goto out;
        }
        n_blocks++;
        cursor++;
    }
    if (n_blocks == 0) {
        if (allow_empty) {
            rc = 0;
            goto out;
        }
        fprintf(stderr, "no activation group permutation entries in manifest: %s\n", manifest_path);
        goto out;
    }
    rc = 0;

out:
    free(json);
    return rc;
}

static uint64_t orthmix_expected_bundle_size(uint32_t n_groups, uint32_t group_size)
{
    return 144 + (uint64_t)n_groups * sizeof(uint32_t) +
           (uint64_t)n_groups * group_size * group_size * sizeof(float);
}

static int orthmix_profile_supported(uint64_t channels, uint64_t group_size,
                                     uint64_t n_groups)
{
    return group_size == LLM_TZ_ACT_ORTHMIX_GROUP_SIZE &&
           (channels == LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_1_7B ||
            channels == LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_4B) &&
           n_groups == channels / group_size;
}

static int parse_orthmix_manifest_entry(const char *json,
                                        uint32_t expected_block,
                                        struct llm_tz_act_orthmix_meta *meta,
                                        char *secret_file, size_t secret_file_size)
{
    uint64_t value, channels, group_size, n_groups;
    char expected_tensor[LLM_TZ_TENSOR_NAME_MAX];

    if (!json || !meta || !secret_file ||
        json_get_u64(json, "block_index", &value) != 0 || value != expected_block ||
        json_get_string(json, "secret", secret_file, secret_file_size) != 0 ||
        json_get_u64(json, "bundle_bytes", &value) != 0) return -1;
    if (json_get_u64(json, "channels", &channels) != 0) {
        channels = LLM_TZ_ACT_ORTHMIX_CHANNELS_QWEN3_1_7B;
        group_size = LLM_TZ_ACT_ORTHMIX_GROUP_SIZE;
        n_groups = channels / group_size;
    } else if (json_get_u64(json, "group_size", &group_size) != 0 ||
               json_get_u64(json, "n_groups", &n_groups) != 0) {
        return -1;
    }
    if (!orthmix_profile_supported(channels, group_size, n_groups) ||
        value != orthmix_expected_bundle_size((uint32_t)n_groups, (uint32_t)group_size)) return -1;
    memset(meta, 0, sizeof(*meta));
    meta->version = LLM_TZ_ACT_ORTHMIX_META_VERSION;
    meta->block_index = expected_block;
    meta->location_id = LLM_TZ_ACT_ORTHMIX_LOCATION_ATTN_OUT_BEFORE_WO;
    meta->mode = LLM_TZ_ACT_ORTHMIX_MODE_GROUP_ORTHOGONAL_MIX;
    meta->channels = (uint32_t)channels;
    meta->group_size = (uint32_t)group_size;
    meta->n_groups = (uint32_t)n_groups;
    meta->rotation_dtype = LLM_TZ_ACT_ORTHMIX_ROTATION_DTYPE_FP32;
    meta->matrix_layout = LLM_TZ_ACT_ORTHMIX_MATRIX_LAYOUT_ROW_MAJOR;
    meta->bundle_size_bytes = value;
    snprintf(expected_tensor, sizeof(expected_tensor), "blk.%u.attn_output.weight", expected_block);
    snprintf(meta->weight_tensor, sizeof(meta->weight_tensor), "%s", expected_tensor);
    return 0;
}

/* Host reads the manifest solely to select local paths and transfer bytes.
 * The TA derives every Bundle hash and identity value from authenticated
 * Runtime Meta; this function deliberately does not populate those fields. */
static int command_provision_act_orthmix_bundle(const char *manifest_path, size_t chunk_size)
{
    static const uint32_t expected_blocks[3] = { 0, 13, 27 };
    char manifest_dir[512], secret_path[512], secret_file[256];
    const char *cursor;
    char *json = NULL;
    int rc = -1;

    if (path_dirname(manifest_dir, sizeof(manifest_dir), manifest_path) != 0 ||
        !(json = read_text_file(manifest_path))) return -1;
    cursor = json;
    for (uint32_t i = 0; i < 3; ++i) {
        struct llm_tz_act_orthmix_meta meta;
        const char *entry = find_json_key(cursor, "block_index");
        uint64_t size;
        if (!entry || parse_orthmix_manifest_entry(entry, expected_blocks[i], &meta,
                                                   secret_file, sizeof(secret_file)) != 0 ||
            path_resolve_ref(secret_path, sizeof(secret_path), manifest_dir, secret_file) != 0 ||
            file_size_u64(secret_path, &size) != 0 || size != meta.bundle_size_bytes ||
            provision_act_orthmix_bundle(&meta, secret_path, chunk_size) != 0) {
            fprintf(stderr, "invalid or rejected group_orthogonal_mix Bundle for block %u\n", expected_blocks[i]);
            goto out;
        }
        cursor = entry + 1;
    }
    if (find_json_key(cursor, "block_index") != NULL) {
        fprintf(stderr, "group_orthogonal_mix manifest has extra or duplicate blocks\n");
        goto out;
    }
    rc = 0;
out:
    free(json);
    return rc;
}

static int command_act_group_perm_selftest(uint32_t block_index, uint32_t n_tokens, uint32_t channels)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    float *original = NULL;
    float *forward = NULL;
    const uint32_t group_size = 32;
    int policy_open = 0;
    int rc = -1;

    if (n_tokens == 0 || n_tokens > 64) {
        fprintf(stderr, "n_tokens must be in [1,64]\n");
        return -1;
    }
    original = (float *)malloc((size_t)n_tokens * channels * sizeof(float));
    forward = (float *)malloc((size_t)n_tokens * channels * sizeof(float));
    if (!original || !forward) {
        goto out_free;
    }
    if (open_session(&ctx, &sess) != 0) {
        goto out_free;
    }
    if (open_policy_session_from_env(&sess) != 0) {
        goto out_session;
    }
    policy_open = 1;

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < channels; ++c) {
            original[(size_t)t * channels + c] = (float)((t + 1) * 100000 + c);
        }
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = LLM_TZ_ACT_GROUP_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
    op.params[1].value.a = n_tokens;
    op.params[1].value.b = channels;
    op.params[2].tmpref.buffer = original;
    op.params[2].tmpref.size = (size_t)n_tokens * channels * sizeof(float);
    op.params[3].tmpref.buffer = forward;
    op.params[3].tmpref.size = (size_t)n_tokens * channels * sizeof(float);
    if (invoke_simple(&sess, LLM_TZ_CMD_ACT_FORWARD_GROUPS, &op) != 0) {
        goto out_session;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        uint32_t different_groups = 0;
        for (uint32_t g = 0; g < channels / group_size; ++g) {
            const size_t off = (size_t)t * channels + (size_t)g * group_size;
            if (forward[off] != original[off]) {
                different_groups++;
            }
        }
        if (different_groups == 0) {
            fprintf(stderr, "act group perm selftest did not move any group for token=%u\n", t);
            goto out_session;
        }
    }
    printf("activation group perm selftest ok block=%u n_tokens=%u channels=%u group_size=%u\n",
           block_index, n_tokens, channels, group_size);
    rc = 0;

out_session:
    if (policy_open) {
        close_policy_session(&sess);
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
out_free:
    free(original);
    free(forward);
    return rc;
}

static int command_info(void)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    struct llm_tz_layer_meta meta;
    int rc = -1;

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    memset(&meta, 0, sizeof(meta));
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &meta;
    op.params[0].tmpref.size = sizeof(meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_GET_INFO, &op) == 0) {
        printf("tensor=%s rows=%u cols=%u row_size=%u bytes=%llu\n",
               meta.tensor_name, meta.rows, meta.cols, meta.row_size_bytes,
               (unsigned long long)meta.data_size_bytes);
        rc = 0;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int command_ffn_info(uint32_t block_index)
{
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    struct llm_tz_ffn_meta meta;
    int rc = -1;

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    memset(&meta, 0, sizeof(meta));
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = block_index;
    op.params[1].tmpref.buffer = &meta;
    op.params[1].tmpref.size = sizeof(meta);
    if (invoke_simple(&sess, LLM_TZ_CMD_GET_FFN_INFO, &op) == 0) {
        printf("protected-linear block=%u rank=%u swiglu=%s bytes=%llu\n",
               meta.block_index, meta.rank, meta.swiglu_node,
               (unsigned long long)meta.data_size_bytes);
        for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
            printf("  tensor=%s k=%u n=%u rank=%u\n",
                   meta.tensors[i].tensor_name, meta.tensors[i].k,
                   meta.tensors[i].n, meta.tensors[i].rank);
        }
        rc = 0;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int command_matmul_test(const char *meta_path)
{
    struct llm_tz_layer_meta meta;
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    float *input;
    float *output;
    int policy_open = 0;
    int rc = -1;

    if (load_meta(meta_path, &meta) != 0) {
        return -1;
    }
    input = (float *)malloc((size_t)meta.cols * sizeof(float));
    output = (float *)calloc(meta.rows, sizeof(float));
    if (!input || !output) {
        free(input);
        free(output);
        return -1;
    }
    for (uint32_t i = 0; i < meta.cols; ++i) {
        input[i] = 1.0f;
    }

    if (open_session(&ctx, &sess) != 0) {
        goto out_free;
    }
    if (open_policy_session_from_env(&sess) != 0) {
        goto out_session;
    }
    policy_open = 1;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_VALUE_INPUT,
                                     TEEC_NONE);
    op.params[0].tmpref.buffer = input;
    op.params[0].tmpref.size = (size_t)meta.cols * sizeof(float);
    op.params[1].tmpref.buffer = output;
    op.params[1].tmpref.size = (size_t)meta.rows * sizeof(float);
    op.params[2].value.a = 1;
    if (invoke_simple(&sess, LLM_TZ_CMD_MATMUL, &op) == 0) {
        uint32_t limit = meta.rows < 8 ? meta.rows : 8;
        for (uint32_t i = 0; i < limit; ++i) {
            printf("out[%u]=%.8f\n", i, output[i]);
        }
        rc = 0;
    }
out_session:
    if (policy_open) {
        close_policy_session(&sess);
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);

out_free:
    free(input);
    free(output);
    return rc;
}

static int command_tnb_caps(void)
{
    struct tnb_ta_caps caps = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op = { 0 };
    int rc = -1;

    {
        const TEEC_UUID tnb_uuid = TNB_TA_UUID;
        TEEC_Context direct_ctx;
        TEEC_Session direct_sess;
        uint32_t origin = 0;
        TEEC_Result res = TEEC_InitializeContext(NULL, &direct_ctx);

        if (res != TEEC_SUCCESS) {
            return -1;
        }
        res = TEEC_OpenSession(&direct_ctx, &direct_sess, &tnb_uuid,
                               TEEC_LOGIN_PUBLIC, NULL, NULL, &origin);
        if (res == TEEC_SUCCESS) {
            TEEC_CloseSession(&direct_sess);
            TEEC_FinalizeContext(&direct_ctx);
            fprintf(stderr, "normal-world client opened TNB TA directly\n");
            return -1;
        }
        TEEC_FinalizeContext(&direct_ctx);
        if (res != TEEC_ERROR_ACCESS_DENIED) {
            fprintf(stderr, "direct TNB open expected ACCESS_DENIED, got 0x%x origin=0x%x\n",
                    res, origin);
            return -1;
        }
        puts("direct normal-world access to TNB TA denied");
    }

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }

    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &caps;
    op.params[0].tmpref.size = sizeof(caps);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_GET_CAPS, &op) == 0) {
        printf("TNB TA: abi=%u features=%#x core_abi=%u "
               "core_build=%#x templates=%u tensors=%u\n",
               caps.abi_version, caps.features, caps.core_abi_version,
               caps.reserved[0], caps.max_templates, caps.max_tensors);
        rc = caps.abi_version == TNB_TA_ABI_VERSION &&
             (caps.features & (TNB_TA_CAP_CALLER_BOUND |
                               TNB_TA_CAP_MULTI_CORE)) ==
                 (TNB_TA_CAP_CALLER_BOUND | TNB_TA_CAP_MULTI_CORE) ? 0 : -1;
    }

    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int command_tnb_dmabuf_selftest(void)
{
    const size_t size = 12582912;
    struct llm_tz_teec_dma_buffer buffer = { .fd = -1 };
    TEEC_Context ctx;
    TEEC_Result res;
    uint8_t *source = NULL;
    int context_open = 0;
    int rc = -1;

    source = calloc(1, size);
    if (!source)
        return -1;
    res = TEEC_InitializeContext(NULL, &ctx);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "TNB DMA-BUF context initialization failed: 0x%x\n",
                res);
        goto out;
    }
    context_open = 1;
    printf("TNB TEEC capabilities: registered-memory=%u memref-null=%u\n",
           ctx.imp.reg_mem, ctx.imp.memref_null);
    if (llm_tz_teec_dma_buffer_allocate(&ctx, size, TEEC_MEM_INPUT,
                                        &buffer, &res) != 0) {
        fprintf(stderr, "TNB shared weight registration failed: "
                        "teec=0x%x errno=%d\n", res, errno);
        goto out;
    }
    if (llm_tz_teec_dma_buffer_write(&buffer, source, size) != 0) {
        perror("TNB DMA-BUF write");
        goto out;
    }
    printf("TNB shared weight transport: PASS size=%zu registered=%zu "
           "backend=%s\n", size, buffer.shared_memory.size,
           buffer.fd >= 0 ? "dma-buf-fd" : "registered-pages");
    rc = 0;
out:
    llm_tz_teec_dma_buffer_release(&buffer);
    if (context_open)
        TEEC_FinalizeContext(&ctx);
    free(source);
    return rc;
}

static int tnb_driver_prepare(struct llm_tz_rknpu_measurement *measurement,
                              uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE])
{
    struct rknpu_llm_tz_prepare_session prepare;
    int fd = open("/dev/dri/renderD130", O_RDWR | O_CLOEXEC);

    if (fd < 0) {
        perror("/dev/dri/renderD130");
        return -1;
    }
    memset(&prepare, 0, sizeof(prepare));
    prepare.version = LLM_TZ_RKNPU_MEASUREMENT_VERSION;
    if (ioctl(fd, DRM_IOCTL_RKNPU_LLM_TZ_PREPARE_SESSION, &prepare) != 0) {
        perror("RKNPU PREPARE_SESSION");
        close(fd);
        return -1;
    }
    memset(measurement, 0, sizeof(*measurement));
    measurement->version = LLM_TZ_RKNPU_MEASUREMENT_VERSION;
    if (ioctl(fd, DRM_IOCTL_RKNPU_LLM_TZ_GET_MEASUREMENT, measurement) != 0) {
        perror("RKNPU GET_MEASUREMENT");
        close(fd);
        return -1;
    }
    if (memcmp(prepare.driver_session_id, measurement->driver_session_id,
               sizeof(prepare.driver_session_id)) != 0) {
        fprintf(stderr, "RKNPU measurement session id mismatch\n");
        close(fd);
        return -1;
    }
    memcpy(session_id, prepare.driver_session_id,
           sizeof(prepare.driver_session_id));
    return fd;
}

static int tnb_driver_control(int fd,
                              const uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE],
                              unsigned long request, const char *name)
{
    struct rknpu_llm_tz_session_control control;

    memset(&control, 0, sizeof(control));
    control.version = LLM_TZ_RKNPU_MEASUREMENT_VERSION;
    memcpy(control.driver_session_id, session_id,
           sizeof(control.driver_session_id));
    if (ioctl(fd, request, &control) != 0) {
        fprintf(stderr, "RKNPU %s: %s\n", name, strerror(errno));
        return -1;
    }
    return 0;
}

static int command_tnb_selftest(uint32_t flags, int tamper_weight,
                                uint32_t iterations)
{
	struct llm_tz_rknpu_measurement measurement;
	struct tnb_ta_selftest_request request = { .flags = flags };
	struct tnb_ta_selftest value;
    TEEC_SharedMemory weight = { 0 };
    uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    int policy_open = 0;
    int weight_allocated = 0;
    int activated = 0;
    int tnb_locked = 0;
    int fd = -1;
    int rc = -1;
    uint32_t iteration;

    printf("TNB mode: secure_pte=%u full_security=%u iommu=%u "
           "pingpong=1 trace_steps=%u uncached_command=%u prepare_only=%u "
           "nonsecure_weight=%u tamper_weight=%u iterations=%u\n",
           !!(flags & TNB_TA_SELFTEST_FLAG_SECURE_PTE),
           !!(flags & TNB_TA_SELFTEST_FLAG_FULL_SECURITY),
           !(flags & TNB_TA_SELFTEST_FLAG_DIRECT_PHYS),
           !!(flags & TNB_TA_SELFTEST_FLAG_TRACE_STEPS),
           !!(flags & TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND),
           !!(flags & TNB_TA_SELFTEST_FLAG_PREPARE_ONLY),
           !!(flags & TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT),
           tamper_weight, iterations);

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    if (open_policy_session_from_env(&sess) != 0) {
        goto out_session;
    }
    policy_open = 1;
    if (flags & TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT) {
        weight.size = TNB_B_SIZE;
        weight.flags = TEEC_MEM_INPUT;
        res = TEEC_AllocateSharedMemory(&ctx, &weight);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "TNB mixed selftest shared weight allocation: "
                    "0x%x\n", res);
            goto out_policy;
        }
        weight_allocated = 1;
        memcpy(weight.buffer, tnb_b, TNB_B_SIZE);
        if (tamper_weight)
            ((uint8_t *)weight.buffer)[0] ^= 1;
    }
    fd = tnb_driver_prepare(&measurement, session_id);
    if (fd < 0) {
        goto out_policy;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &measurement;
    op.params[0].tmpref.size = sizeof(measurement);
    if (invoke_simple(&sess, LLM_TZ_CMD_VERIFY_RKNPU_MEASUREMENT, &op) != 0) {
        goto out_driver;
    }
    memset(&measurement, 0, sizeof(measurement));
    if (tnb_driver_control(fd, session_id,
                           DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                           "ACTIVATE_SESSION") != 0) {
        goto out_driver;
    }
    activated = 1;

    for (iteration = 1; iteration <= iterations; ++iteration) {
        memset(&value, 0, sizeof(value));
	memset(&op, 0, sizeof(op));
	op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
	                                 TEEC_MEMREF_TEMP_OUTPUT,
	                                 (flags & TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT) ?
	                                 TEEC_MEMREF_WHOLE : TEEC_NONE,
	                                 TEEC_NONE);
	op.params[0].tmpref.buffer = &request;
	op.params[0].tmpref.size = sizeof(request);
	op.params[1].tmpref.buffer = &value;
	op.params[1].tmpref.size = sizeof(value);
        if (flags & TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT)
            op.params[2].memref.parent = &weight;
        res = TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_SELFTEST, &op,
                                 &origin);
        printf("TNB selftest: iteration=%u/%u result=0x%x origin=0x%x "
               "pass=%u state=%u stage=%u fault=%u npu=%#x raw=%#x "
               "iommu=%#x,%#x,%#x,%#x task=%#x data=%#x amount=%#x "
               "control=%#x\n",
               iteration, iterations, res, origin, value.passed,
               value.core_state, value.stage, value.fault,
               value.npu_status, value.npu_raw_status,
               value.iommu_status[0], value.iommu_status[1],
               value.iommu_status[2], value.iommu_status[3],
               value.reserved[0], value.reserved[1],
               value.reserved[2], value.reserved[3]);
        if (iterations == 1 || res != TEEC_SUCCESS || value.passed != 1) {
            size_t i;

            for (i = 0; i < TNB_TA_DEBUG_WORDS; ++i)
                printf(" debug[%zu]=%#x", i, value.debug[i]);
            putchar('\n');
        }
        if (value.debug[40] == TNB_VERIFY_DEBUG_MAGIC) {
            printf("TNB verify snapshot: diff=%#x count=%u first=%u "
                   "last=%u\n",
                   value.debug[41], value.debug[42], value.debug[43],
                   value.debug[44]);
            printf(" first_actual=%#x first_expected=%#x "
                   "second=%u second_actual=%#x second_expected=%#x\n",
                   value.debug[45], value.debug[46], value.debug[47],
                   value.debug[48], value.debug[49]);
        }
        if (value.mismatch_count) {
            printf("TNB result mismatch: first=%u last=%u count=%u "
                   "sample_offset=%u\n",
                   value.mismatch_first, value.mismatch_last,
                   value.mismatch_count, value.mismatch_sample_offset);
            printf(" actual=%#010x,%#010x,%#010x,%#010x\n",
                   value.mismatch_actual[0], value.mismatch_actual[1],
                   value.mismatch_actual[2], value.mismatch_actual[3]);
            printf(" expected=%#010x,%#010x,%#010x,%#010x\n",
                   value.mismatch_expected[0], value.mismatch_expected[1],
                   value.mismatch_expected[2], value.mismatch_expected[3]);
        }
        fflush(stdout);
        if (res == TEEC_ERROR_SECURITY) {
            fprintf(stderr,
                    "TNB is LOCKED; retaining the RKNPU power reference. "
                    "Reboot the board before another TNB run.\n");
            fflush(stderr);
            tnb_locked = 1;
            goto out_driver;
        }
        if (res != TEEC_SUCCESS || value.passed != 1)
            goto out_driver;
    }
    rc = 0;

out_driver:
    if (activated && !tnb_locked) {
        (void)tnb_driver_control(fd, session_id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    }
    if (fd >= 0) {
        close(fd);
    }
    memset(session_id, 0, sizeof(session_id));
out_policy:
    if (policy_open) {
        (void)close_policy_session(&sess);
    }
out_session:
    if (weight_allocated)
        TEEC_ReleaseSharedMemory(&weight);
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static TEEC_Result tensor_export(TEEC_Session *sess,
                                 llm_tz_tensor_handle handle,
                                 uint32_t generation, void *buffer,
                                 size_t *size)
{
    TEEC_Operation op;
    uint32_t origin = 0;
    TEEC_Result res;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = handle;
    op.params[0].value.b = generation;
    op.params[1].tmpref.buffer = buffer;
    op.params[1].tmpref.size = *size;
    res = TEEC_InvokeCommand(sess, LLM_TZ_CMD_TNB_TENSOR_EXPORT,
                             &op, &origin);
    *size = op.params[1].tmpref.size;
    return res;
}

static TEEC_Result tensor_destroy(TEEC_Session *sess,
                                  llm_tz_tensor_handle handle,
                                  uint32_t generation)
{
    TEEC_Operation op;
    uint32_t origin = 0;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = handle;
    op.params[0].value.b = generation;
    return TEEC_InvokeCommand(sess, LLM_TZ_CMD_TNB_TENSOR_DESTROY,
                              &op, &origin);
}

static int verify_measurement(TEEC_Session *sess,
                              const struct llm_tz_rknpu_measurement *measurement)
{
    TEEC_Operation op;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)measurement;
    op.params[0].tmpref.size = sizeof(*measurement);
    return invoke_simple(sess, LLM_TZ_CMD_VERIFY_RKNPU_MEASUREMENT, &op);
}

static int command_tnb_tensor_selftest(void)
{
    struct llm_tz_rknpu_measurement measurement;
    struct llm_tz_tensor_desc desc;
    struct llm_tz_tensor_info info;
    uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    uint8_t input[4096];
    uint8_t output[4096];
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Session foreign_sess;
    TEEC_Operation op;
    llm_tz_tensor_handle handle = 0;
    llm_tz_tensor_handle second_handle = 0;
    uint32_t generation = 0;
    uint32_t second_generation = 0;
    TEEC_Result res;
    size_t output_size;
    int foreign_open = 0;
    int foreign_policy_open = 0;
    int policy_open = 0;
    int activated = 0;
    int fd = -1;
    int rc = -1;

    for (size_t i = 0; i < sizeof(input); ++i) {
        input[i] = (uint8_t)(i * 17u + 3u);
    }
    memset(output, 0, sizeof(output));
    memset(&desc, 0, sizeof(desc));
    desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    desc.flags = LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_EXPORT;
    desc.type = LLM_TZ_TENSOR_TYPE_F32;
    desc.dims = 2;
    desc.shape[0] = 1024;
    desc.shape[1] = 1;
    desc.size_bytes = sizeof(input);

    if (open_session(&ctx, &sess) != 0) {
        return -1;
    }
    if (open_policy_session_from_env(&sess) != 0) {
        goto out;
    }
    policy_open = 1;
    fd = tnb_driver_prepare(&measurement, session_id);
    if (fd < 0 || verify_measurement(&sess, &measurement) != 0) {
        goto out;
    }
    if (tnb_driver_control(fd, session_id,
                           DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                           "ACTIVATE_SESSION") != 0) {
        goto out;
    }
    activated = 1;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE);
    op.params[0].tmpref.buffer = &desc;
    op.params[0].tmpref.size = sizeof(desc);
    op.params[1].tmpref.buffer = input;
    op.params[1].tmpref.size = sizeof(input);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_TENSOR_IMPORT, &op) != 0) {
        goto out;
    }
    handle = op.params[2].value.a;
    generation = op.params[2].value.b;
    if (!handle || !generation) {
        fprintf(stderr, "secure tensor import returned an invalid handle\n");
        goto out;
    }

    memset(&info, 0, sizeof(info));
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = handle;
    op.params[0].value.b = generation;
    op.params[1].tmpref.buffer = &info;
    op.params[1].tmpref.size = sizeof(info);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_TENSOR_GET_INFO, &op) != 0 ||
        info.handle != handle || info.generation != generation ||
        memcmp(&info.desc, &desc, sizeof(desc)) != 0) {
        fprintf(stderr, "secure tensor info mismatch\n");
        goto out;
    }

    output_size = 1;
    res = tensor_export(&sess, handle, generation, output, &output_size);
    if (res != TEEC_ERROR_SHORT_BUFFER || output_size != sizeof(output)) {
        fprintf(stderr, "short export expected 0x%x/size=%zu, got 0x%x/size=%zu\n",
                TEEC_ERROR_SHORT_BUFFER, sizeof(output), res, output_size);
        goto out;
    }
    output_size = sizeof(output);
    res = tensor_export(&sess, handle, generation, output, &output_size);
    if (res != TEEC_SUCCESS || output_size != sizeof(output) ||
        memcmp(input, output, sizeof(input)) != 0) {
        fprintf(stderr, "secure tensor import/export mismatch: 0x%x\n", res);
        goto out;
    }

    desc.flags = LLM_TZ_TENSOR_FLAG_WRITE;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &desc;
    op.params[0].tmpref.size = sizeof(desc);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_TENSOR_CREATE, &op) != 0) {
        goto out;
    }
    second_handle = op.params[1].value.a;
    second_generation = op.params[1].value.b;
    output_size = sizeof(output);
    res = tensor_export(&sess, second_handle, second_generation,
                        output, &output_size);
    if (res != TEEC_ERROR_ACCESS_DENIED) {
        fprintf(stderr, "non-exportable tensor returned 0x%x\n", res);
        goto out;
    }
    if (tensor_destroy(&sess, second_handle, second_generation) != TEEC_SUCCESS) {
        goto out;
    }
    second_handle = 0;

    {
        TEEC_UUID uuid = TA_LLM_TZ_UUID;
        uint32_t origin = 0;

        res = TEEC_OpenSession(&ctx, &foreign_sess, &uuid,
                               TEEC_LOGIN_PUBLIC, NULL, NULL, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "foreign TEEC_OpenSession failed: 0x%x\n", res);
            goto out;
        }
        foreign_open = 1;
    }
    if (open_policy_session_from_env(&foreign_sess) != 0 ||
        verify_measurement(&foreign_sess, &measurement) != 0) {
        goto out;
    }
    foreign_policy_open = 1;
    output_size = sizeof(output);
    res = tensor_export(&foreign_sess, handle, generation,
                        output, &output_size);
    if (res != LLM_TZ_ERR_BAD_HANDLE) {
        fprintf(stderr, "cross-session export expected 0x%x, got 0x%x\n",
                LLM_TZ_ERR_BAD_HANDLE, res);
        goto out;
    }
    (void)close_policy_session(&foreign_sess);
    foreign_policy_open = 0;
    TEEC_CloseSession(&foreign_sess);
    foreign_open = 0;

    if (tensor_destroy(&sess, handle, generation) != TEEC_SUCCESS) {
        goto out;
    }
    output_size = sizeof(output);
    if (tensor_export(&sess, handle, generation, output, &output_size) !=
        LLM_TZ_ERR_BAD_HANDLE ||
        tensor_destroy(&sess, handle, generation) != LLM_TZ_ERR_BAD_HANDLE) {
        fprintf(stderr, "stale handle or double destroy was accepted\n");
        goto out;
    }

    desc.flags = LLM_TZ_TENSOR_FLAG_READ | LLM_TZ_TENSOR_FLAG_EXPORT;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE);
    op.params[0].tmpref.buffer = &desc;
    op.params[0].tmpref.size = sizeof(desc);
    op.params[1].tmpref.buffer = input;
    op.params[1].tmpref.size = sizeof(input);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_TENSOR_IMPORT, &op) != 0) {
        goto out;
    }
    second_handle = op.params[2].value.a;
    second_generation = op.params[2].value.b;
    if (second_handle == handle) {
        fprintf(stderr, "destroyed handle was reused\n");
        goto out;
    }
    if (close_policy_session(&sess) != 0) {
        goto out;
    }
    policy_open = 0;
    if (open_policy_session_from_env(&sess) != 0 ||
        verify_measurement(&sess, &measurement) != 0) {
        goto out;
    }
    policy_open = 1;
    output_size = sizeof(output);
    if (tensor_export(&sess, second_handle, second_generation,
                      output, &output_size) != LLM_TZ_ERR_BAD_HANDLE) {
        fprintf(stderr, "policy-close did not invalidate secure tensors\n");
        goto out;
    }

    printf("TNB secure tensor lifecycle: PASS handle=%#x generation=%u\n",
           handle, generation);
    rc = 0;

out:
    if (foreign_policy_open) {
        (void)close_policy_session(&foreign_sess);
    }
    if (foreign_open) {
        TEEC_CloseSession(&foreign_sess);
    }
    if (policy_open) {
        (void)close_policy_session(&sess);
    }
    if (activated) {
        (void)tnb_driver_control(fd, session_id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    }
    if (fd >= 0) {
        close(fd);
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    memset(&measurement, 0, sizeof(measurement));
    memset(session_id, 0, sizeof(session_id));
    memset(input, 0, sizeof(input));
    memset(output, 0, sizeof(output));
    return rc;
}

static int write_memory_test_state(const char *path, const char *phase)
{
    char temporary[1024];
    FILE *file;
    int failed = 0;

    if (snprintf(temporary, sizeof(temporary), "%s.%ld", path,
                 (long)getpid()) >= (int)sizeof(temporary)) {
        fprintf(stderr, "memory-test state path is too long\n");
        return -1;
    }
    file = fopen(temporary, "w");
    if (!file) {
        perror(temporary);
        return -1;
    }
    if (fprintf(file, "pid=%ld\nphase=%s\ncanary_bytes=%u\n",
                (long)getpid(), phase, TNB_MEMORY_CANARY_BYTES) < 0)
        failed = 1;
    if (fclose(file) != 0)
        failed = 1;
    if (!failed && rename(temporary, path) != 0)
        failed = 1;
    if (failed) {
        perror(path);
        unlink(temporary);
        return -1;
    }
    return 0;
}

static int wait_for_memory_test_file(const char *path, unsigned int seconds)
{
    unsigned int elapsed;

    for (elapsed = 0; elapsed < seconds && !g_memory_test_stop; ++elapsed) {
        if (access(path, F_OK) == 0)
            return 0;
        sleep(1);
    }
    return g_memory_test_stop ? 1 : -1;
}

#ifdef LLM_TZ_SECURE_RAM_TEST
static int write_secure_ram_test_state(
    const char *path, const char *phase,
    const struct llm_tz_secure_ram_test_info *info,
    const struct llm_tz_secure_ram_test_check *check)
{
    char temporary[1024];
    char pattern[LLM_TZ_SECURE_RAM_TEST_PATTERN_SIZE * 2 + 1];
    FILE *file;
    size_t i;

    if (!path || !phase || !info ||
        snprintf(temporary, sizeof(temporary), "%s.%ld", path,
                 (long)getpid()) >= (int)sizeof(temporary)) {
        fprintf(stderr, "secure RAM test state path is too long\n");
        return -1;
    }
    for (i = 0; i < sizeof(info->pattern); ++i)
        snprintf(pattern + i * 2, sizeof(pattern) - i * 2,
                 "%02x", info->pattern[i]);
    pattern[sizeof(pattern) - 1] = '\0';
    file = fopen(temporary, "w");
    if (!file) {
        perror(temporary);
        return -1;
    }
    if (fprintf(file,
                "pid=%ld\nphase=%s\nversion=%u\nsecure_pa=0x%llx\n"
                "secure_size=%u\ntoken=0x%llx\npattern=%s\n",
                (long)getpid(), phase, info->version,
                (unsigned long long)info->physical_address, info->page_size,
                (unsigned long long)info->token, pattern) < 0) {
        fclose(file);
        unlink(temporary);
        return -1;
    }
    if (check && fprintf(file,
                         "check_active=%u\ncheck_unchanged=%u\n"
                         "check_changed_bytes=%u\n",
                         check->active, check->unchanged,
                         check->changed_bytes) < 0) {
        fclose(file);
        unlink(temporary);
        return -1;
    }
    if (fclose(file) != 0 || rename(temporary, path) != 0) {
        perror(path);
        unlink(temporary);
        return -1;
    }
    return 0;
}

static int command_tnb_secure_ram_victim(const char *state_path,
                                          const char *stop_path,
                                          unsigned int timeout_seconds)
{
    struct llm_tz_rknpu_measurement measurement;
    struct llm_tz_secure_ram_test_info info;
    struct llm_tz_secure_ram_test_check check;
    uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    int session_open = 0;
    int policy_open = 0;
    int canary_active = 0;
    int fd = -1;
    int rc = -1;

    if (!state_path || !stop_path || !timeout_seconds)
        return -1;
    signal(SIGINT, memory_test_signal);
    signal(SIGTERM, memory_test_signal);
    unlink(state_path);
    unlink(stop_path);
    memset(&measurement, 0, sizeof(measurement));
    memset(&info, 0, sizeof(info));
    memset(&check, 0, sizeof(check));

    if (open_session(&ctx, &sess) != 0)
        goto out;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out;
    policy_open = 1;
    fd = tnb_driver_prepare(&measurement, session_id);
    if (fd < 0 || verify_measurement(&sess, &measurement) != 0)
        goto out;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &info;
    op.params[0].tmpref.size = sizeof(info);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_SECURE_RAM_TEST_BEGIN, &op) != 0 ||
        info.version != LLM_TZ_SECURE_RAM_TEST_VERSION ||
        info.page_size != LLM_TZ_SECURE_RAM_TEST_PAGE_SIZE ||
        !info.physical_address ||
        (info.physical_address & (info.page_size - 1)) ||
        info.token == 0) {
        fprintf(stderr, "Secure RAM canary BEGIN returned invalid info\n");
        goto out;
    }
    canary_active = 1;
    printf("SECURE_RAM_TEE phase=ready pa=0x%llx size=%u token=0x%llx\n",
           (unsigned long long)info.physical_address, info.page_size,
           (unsigned long long)info.token);
    fflush(stdout);
    if (write_secure_ram_test_state(state_path, "ready", &info, NULL) != 0 ||
        wait_for_memory_test_file(stop_path, timeout_seconds) != 0)
        goto out;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &check;
    op.params[0].tmpref.size = sizeof(check);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_SECURE_RAM_TEST_CHECK, &op) != 0 ||
        check.version != LLM_TZ_SECURE_RAM_TEST_VERSION ||
        check.active != 1) {
        fprintf(stderr, "Secure RAM canary CHECK failed\n");
        goto out;
    }
    printf("SECURE_RAM_TEE phase=checked active=%u unchanged=%u "
           "changed_bytes=%u\n", check.active, check.unchanged,
           check.changed_bytes);
    fflush(stdout);
    if (write_secure_ram_test_state(state_path, "checked", &info, &check) != 0)
        goto out;
    if (check.unchanged != 1)
        goto out;
    rc = 0;

out:
    if (canary_active) {
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE,
                                         TEEC_NONE, TEEC_NONE);
        if (invoke_simple(&sess, LLM_TZ_CMD_TNB_SECURE_RAM_TEST_END, &op) != 0)
            rc = -1;
    }
    if (policy_open)
        (void)close_policy_session(&sess);
    if (fd >= 0)
        close(fd);
    if (session_open) {
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    memset(&measurement, 0, sizeof(measurement));
    memset(&info, 0, sizeof(info));
    memset(&check, 0, sizeof(check));
    memset(session_id, 0, sizeof(session_id));
    return rc;
}
#endif

static int command_tnb_memory_victim(const char *state_path,
                                     const char *continue_path,
                                     const char *stop_path,
                                     unsigned int timeout_seconds)
{
    struct llm_tz_rknpu_measurement measurement;
    struct llm_tz_tensor_desc desc;
    uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    uint8_t *canary = NULL;
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    llm_tz_tensor_handle handle = 0;
    uint32_t generation = 0;
    int session_open = 0;
    int policy_open = 0;
    int activated = 0;
    int fd = -1;
    int rc = -1;

    if (!state_path || !continue_path || !stop_path || !timeout_seconds)
        return -1;
    signal(SIGINT, memory_test_signal);
    signal(SIGTERM, memory_test_signal);
    unlink(state_path);
    unlink(continue_path);
    unlink(stop_path);

    canary = malloc(TNB_MEMORY_CANARY_BYTES);
    if (!canary)
        goto out;
    fill_memory_canary(canary, TNB_MEMORY_CANARY_BYTES);
    memset(&measurement, 0, sizeof(measurement));
    memset(&desc, 0, sizeof(desc));
    desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    desc.flags = LLM_TZ_TENSOR_FLAG_READ;
    desc.type = LLM_TZ_TENSOR_TYPE_U8;
    desc.dims = 1;
    desc.shape[0] = TNB_MEMORY_CANARY_BYTES;
    desc.size_bytes = TNB_MEMORY_CANARY_BYTES;

    if (open_session(&ctx, &sess) != 0)
        goto out;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out;
    policy_open = 1;
    fd = tnb_driver_prepare(&measurement, session_id);
    if (fd < 0 || verify_measurement(&sess, &measurement) != 0)
        goto out;
    if (tnb_driver_control(fd, session_id,
                           DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                           "ACTIVATE_SESSION") != 0)
        goto out;
    activated = 1;

    if (write_memory_test_state(state_path, "control") != 0 ||
        wait_for_memory_test_file(continue_path, timeout_seconds) != 0)
        goto out;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE);
    op.params[0].tmpref.buffer = &desc;
    op.params[0].tmpref.size = sizeof(desc);
    op.params[1].tmpref.buffer = canary;
    op.params[1].tmpref.size = TNB_MEMORY_CANARY_BYTES;
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_TENSOR_IMPORT, &op) != 0)
        goto out;
    handle = op.params[2].value.a;
    generation = op.params[2].value.b;
    if (!handle || !generation)
        goto out;

    wipe_memory_canary(canary, TNB_MEMORY_CANARY_BYTES);
    if (write_memory_test_state(state_path, "secure") != 0)
        goto out;
    if (wait_for_memory_test_file(stop_path, timeout_seconds) != 0)
        goto out;

    printf("TNB memory isolation victim: PASS pid=%ld bytes=%u\n",
           (long)getpid(), TNB_MEMORY_CANARY_BYTES);
    rc = 0;

out:
    if (canary)
        wipe_memory_canary(canary, TNB_MEMORY_CANARY_BYTES);
    if (handle && session_open)
        (void)tensor_destroy(&sess, handle, generation);
    if (policy_open)
        (void)close_policy_session(&sess);
    if (activated)
        (void)tnb_driver_control(fd, session_id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    if (fd >= 0)
        close(fd);
    if (session_open) {
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    memset(&measurement, 0, sizeof(measurement));
    memset(session_id, 0, sizeof(session_id));
    free(canary);
    return rc;
}

static int read_binary_exact(const char *path, void *buffer, size_t size)
{
    FILE *file = fopen(path, "rb");
    int rc = -1;

    if (!file) {
        perror(path);
        return -1;
    }
    if (fread(buffer, 1, size, file) == size && fgetc(file) == EOF) {
        rc = 0;
    } else {
        fprintf(stderr, "unexpected size for %s\n", path);
    }
    fclose(file);
    return rc;
}

static void print_tnb_trace(const char *label, const struct tnb_trace *trace)
{
    uint32_t core;

    fprintf(stderr,
            "TNB trace %s: valid=%u seq=%u template=%u flags=%#x "
            "cores=%u complete=%#x\n",
            label, trace->valid, trace->sequence, trace->template_id,
            trace->prepare_flags, trace->core_count, trace->complete_mask);
    if (!trace->valid)
        return;
    for (core = 0; core < TNB_TRACE_CORE_COUNT; ++core) {
        const struct tnb_core_snapshot *snapshot = &trace->core[core];

        fprintf(stderr,
                "TNB trace %s core=%u int=%#x raw=%#x task=%#x "
                "data=%#x amount=%#x control=%#x cna=%#x core_ptr=%#x\n",
                label, core, snapshot->int_status,
                snapshot->int_raw_status, snapshot->task_status,
                snapshot->data_addr, snapshot->data_amount,
                snapshot->task_control, snapshot->cna_pointer,
                snapshot->core_pointer);
    }
}

static int command_tnb_single_linear_stress(uint32_t iterations)
{
    const char *dir = getenv("LLM_TNB_CAPTURE_DIR");
    char path[512];
    uint8_t *input = NULL;
    uint8_t *weight = NULL;
    uint8_t *expected_output = NULL;
    uint8_t *actual_output = NULL;
    struct llm_tz_rknpu_measurement measurement;
    struct llm_tz_teec_dma_buffer weight_dma = { .fd = -1 };
    struct tnb_ta_failure failure;
    uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint32_t iteration;
    int policy_open = 0;
    int session_open = 0;
    int activated = 0;
    int tnb_locked = 0;
    int fd = -1;
    int rc = -1;

    if (!iterations)
        return -1;
    if (!dir || !dir[0])
        dir = "/tmp/tnb-linear";
    input = malloc(TNB_TA_DIAG_SINGLE_INPUT_SIZE);
    weight = malloc(12582912);
    expected_output = malloc(24576);
    actual_output = malloc(TNB_TA_DIAG_SINGLE_OUTPUT_SIZE);
    if (!input || !weight || !expected_output || !actual_output)
        goto out_memory;
    if (snprintf(path, sizeof(path), "%s/a.bin", dir) >= (int)sizeof(path) ||
        read_binary_exact(path, input, TNB_TA_DIAG_SINGLE_INPUT_SIZE) != 0 ||
        snprintf(path, sizeof(path), "%s/b.bin", dir) >= (int)sizeof(path) ||
        read_binary_exact(path, weight, 12582912) != 0 ||
        snprintf(path, sizeof(path), "%s/c.bin", dir) >= (int)sizeof(path) ||
        read_binary_exact(path, expected_output, 24576) != 0)
        goto out_memory;

    if (open_session(&ctx, &sess) != 0)
        goto out_session;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out_session;
    policy_open = 1;
    if (llm_tz_teec_dma_buffer_allocate(&ctx,
                                        TNB_TA_DIAG_SINGLE_WEIGHT_SIZE,
                                        TEEC_MEM_INPUT,
                                        &weight_dma, &res) != 0) {
        fprintf(stderr, "TNB single-linear weight allocation failed: "
                        "teec=0x%x errno=%d\n", res, errno);
        goto out_session;
    }
    if (llm_tz_teec_dma_buffer_write(&weight_dma, weight,
                                     TNB_TA_DIAG_SINGLE_WEIGHT_SIZE) != 0) {
        perror("TNB single-linear weight write");
        goto out_session;
    }
    fd = tnb_driver_prepare(&measurement, session_id);
    if (fd < 0 || verify_measurement(&sess, &measurement) != 0 ||
        tnb_driver_control(fd, session_id,
                           DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                           "ACTIVATE_SESSION") != 0)
        goto out_session;
    activated = 1;

    for (iteration = 1; iteration <= iterations; ++iteration) {
        memset(actual_output, 0, TNB_TA_DIAG_SINGLE_OUTPUT_SIZE);
        memset(&failure, 0, sizeof(failure));
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                         TEEC_MEMREF_PARTIAL_INPUT,
                                         TEEC_MEMREF_TEMP_OUTPUT,
                                         TEEC_MEMREF_TEMP_OUTPUT);
        op.params[0].tmpref.buffer = input;
        op.params[0].tmpref.size = TNB_TA_DIAG_SINGLE_INPUT_SIZE;
        op.params[1].memref.parent = &weight_dma.shared_memory;
        op.params[1].memref.size = TNB_TA_DIAG_SINGLE_WEIGHT_SIZE;
        op.params[2].tmpref.buffer = actual_output;
        op.params[2].tmpref.size = TNB_TA_DIAG_SINGLE_OUTPUT_SIZE;
        op.params[3].tmpref.buffer = &failure;
        op.params[3].tmpref.size = sizeof(failure);
        res = TEEC_InvokeCommand(&sess,
                                 LLM_TZ_CMD_TNB_DIAG_SINGLE_LINEAR,
                                 &op, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr,
                    "TNB single-linear iteration=%u/%u failed: "
                    "0x%x origin=0x%x\n",
                    iteration, iterations, res, origin);
            if (failure.version == TNB_TA_FAILURE_VERSION) {
                fprintf(stderr,
                        "TNB failure phase=%u state=%u stage=%u fault=%u "
                        "npu=%#x raw=%#x core_int=%#x,%#x,%#x "
                        "core_raw=%#x,%#x,%#x core_task=%#x,%#x,%#x "
                        "core_data=%#x,%#x,%#x\n",
                        failure.phase, failure.state, failure.stage,
                        failure.fault, failure.npu_status,
                        failure.npu_raw_status,
                        failure.core_int_status[0],
                        failure.core_int_status[1],
                        failure.core_int_status[2],
                        failure.core_int_raw_status[0],
                        failure.core_int_raw_status[1],
                        failure.core_int_raw_status[2],
                        failure.core_task_status[0],
                        failure.core_task_status[1],
                        failure.core_task_status[2],
                        failure.core_data_addr[0],
                        failure.core_data_addr[1],
                        failure.core_data_addr[2]);
                print_tnb_trace("last-success", &failure.last_success);
                print_tnb_trace("failure", &failure.failure);
            }
            if (res == TEEC_ERROR_SECURITY)
                tnb_locked = 1;
            goto out_session;
        }
        if (op.params[2].tmpref.size != TNB_TA_DIAG_SINGLE_OUTPUT_SIZE ||
            memcmp(actual_output, expected_output,
                   TNB_TA_DIAG_SINGLE_OUTPUT_SIZE) != 0) {
            fprintf(stderr,
                    "TNB single-linear result mismatch iteration=%u/%u\n",
                    iteration, iterations);
            goto out_session;
        }
        printf("TNB single-linear: PASS iteration=%u/%u\n",
               iteration, iterations);
        fflush(stdout);
    }
    rc = 0;

out_session:
    if (activated && !tnb_locked) {
        (void)tnb_driver_control(fd, session_id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    }
    if (fd >= 0)
        close(fd);
    if (policy_open)
        (void)close_policy_session(&sess);
    llm_tz_teec_dma_buffer_release(&weight_dma);
    if (session_open) {
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    memset(&measurement, 0, sizeof(measurement));
    memset(session_id, 0, sizeof(session_id));
out_memory:
    free(input);
    free(weight);
    free(expected_output);
    free(actual_output);
    return rc;
}

static int command_tnb_linear_selftest(int reverse, uint32_t rows)
{
    const char *dir = getenv("LLM_TNB_CAPTURE_DIR");
    char path[512];
    uint32_t template_id = reverse ? TNB_TA_TEMPLATE_LINEAR_6144X2048 :
                                     TNB_TA_TEMPLATE_LINEAR_2048X6144;
    size_t input_row_size = reverse ? 6144 : 2048;
    size_t output_row_size = reverse ? 8192 : 24576;
    size_t input_size = input_row_size * rows;
    size_t output_size = output_row_size * rows;
    uint8_t *input = NULL;
    uint8_t *weight = NULL;
    uint8_t *expected_output = NULL;
    uint8_t *actual_output = NULL;
    struct llm_tz_tensor_desc desc;
    struct llm_tz_tnb_matmul_request request;
    struct llm_tz_tnb_failure failure;
    struct llm_tz_rknpu_measurement measurement;
    struct llm_tz_teec_dma_buffer weight_dma = { .fd = -1 };
    uint8_t session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op;
    TEEC_Result res;
    llm_tz_tensor_handle input_handle = 0;
    llm_tz_tensor_handle output_handle = 0;
    uint32_t input_generation = 0;
    uint32_t output_generation = 0;
    uint32_t origin = 0;
    int policy_open = 0;
    int session_open = 0;
    int activated = 0;
    int fd = -1;
    int rc = -1;

    if (rows == 0 || rows > LLM_TZ_TNB_MAX_BATCH_ROWS) {
        fprintf(stderr, "TNB linear rows must be between 1 and %u\n",
                LLM_TZ_TNB_MAX_BATCH_ROWS);
        return -1;
    }
    if (!dir || !dir[0]) {
        dir = "/tmp/tnb-linear";
    }
    input = malloc(input_size);
    weight = malloc(12582912);
    expected_output = malloc(output_size);
    actual_output = malloc(output_size);
    if (!input || !weight || !expected_output || !actual_output) {
        goto out_memory;
    }
    if (snprintf(path, sizeof(path), "%s/a.bin", dir) >= (int)sizeof(path) ||
        read_binary_exact(path, input, input_row_size) != 0 ||
        snprintf(path, sizeof(path), "%s/b.bin", dir) >= (int)sizeof(path) ||
        read_binary_exact(path, weight, 12582912) != 0 ||
        snprintf(path, sizeof(path), "%s/c.bin", dir) >= (int)sizeof(path) ||
        read_binary_exact(path, expected_output, output_row_size) != 0) {
        goto out_memory;
    }
    for (uint32_t row = 1; row < rows; ++row) {
        memcpy(input + (size_t)row * input_row_size, input, input_row_size);
        memcpy(expected_output + (size_t)row * output_row_size,
               expected_output, output_row_size);
    }
    memset(&desc, 0, sizeof(desc));
    desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    desc.flags = LLM_TZ_TENSOR_FLAG_READ;
    desc.type = LLM_TZ_TENSOR_TYPE_I8;
    desc.dims = 2;
    desc.shape[0] = (uint32_t)input_row_size;
    desc.shape[1] = rows;
    desc.size_bytes = input_size;
    memset(&request, 0, sizeof(request));
    request.version = 1;
    request.template_id = template_id;
    request.flags = TNB_TA_MATMUL_FLAG_EXPORT_OUTPUT;

    if (open_session(&ctx, &sess) != 0) {
        goto out_session;
    }
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0) {
        goto out_session;
    }
    policy_open = 1;
    if (llm_tz_teec_dma_buffer_allocate(&ctx, 12582912, TEEC_MEM_INPUT,
                                        &weight_dma, &res) != 0) {
        fprintf(stderr, "TNB linear shared weight registration failed: "
                        "teec=0x%x errno=%d\n", res, errno);
        goto out_session;
    }
    if (llm_tz_teec_dma_buffer_write(&weight_dma, weight, 12582912) != 0) {
        perror("TNB linear shared weight write");
        goto out_session;
    }
    fd = tnb_driver_prepare(&measurement, session_id);
    if (fd < 0 || verify_measurement(&sess, &measurement) != 0 ||
        tnb_driver_control(fd, session_id,
                           DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                           "ACTIVATE_SESSION") != 0) {
        goto out_session;
    }
    activated = 1;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE);
    op.params[0].tmpref.buffer = &desc;
    op.params[0].tmpref.size = sizeof(desc);
    op.params[1].tmpref.buffer = input;
    op.params[1].tmpref.size = input_size;
    if (TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_TENSOR_IMPORT,
                           &op, &origin) != TEEC_SUCCESS) {
        goto out_session;
    }
    input_handle = op.params[2].value.a;
    input_generation = op.params[2].value.b;
    request.input = input_handle;
    request.input_generation = input_generation;

    memset(&op, 0, sizeof(op));
    memset(&failure, 0, sizeof(failure));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_PARTIAL_INPUT,
                                     TEEC_VALUE_OUTPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].tmpref.buffer = &request;
    op.params[0].tmpref.size = sizeof(request);
    op.params[1].memref.parent = &weight_dma.shared_memory;
    op.params[1].memref.size = 12582912;
    op.params[3].tmpref.buffer = &failure;
    op.params[3].tmpref.size = sizeof(failure);
    res = TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_MATMUL,
                             &op, &origin);
    if (res != TEEC_SUCCESS) {
            fprintf(stderr, "TNB linear %s EXEC failed: 0x%x origin=0x%x\n",
                reverse ? "6144x2048" : "2048x6144", res, origin);
        if (failure.version == LLM_TZ_TNB_FAILURE_VERSION) {
            fprintf(stderr, "TNB failure phase=%u row=%u state=%u stage=%u "
                    "fault=%u core_int=%#x,%#x,%#x core_task=%#x,%#x,%#x\n",
                    failure.phase, failure.row, failure.state, failure.stage,
                    failure.fault, failure.core_int_status[0],
                    failure.core_int_status[1], failure.core_int_status[2],
                    failure.core_task_status[0], failure.core_task_status[1],
                    failure.core_task_status[2]);
            print_tnb_trace("last-success", &failure.last_success);
            print_tnb_trace("failure", &failure.failure);
        }
        goto out_session;
    }
    output_handle = op.params[2].value.a;
    output_generation = op.params[2].value.b;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = output_handle;
    op.params[0].value.b = output_generation;
    op.params[1].tmpref.buffer = actual_output;
    op.params[1].tmpref.size = output_size;
    res = TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_TENSOR_EXPORT,
                             &op, &origin);
    if (res != TEEC_SUCCESS || op.params[1].tmpref.size != output_size ||
        memcmp(actual_output, expected_output, output_size) != 0) {
        fprintf(stderr, "TNB linear %s result mismatch: 0x%x origin=0x%x\n",
                reverse ? "6144x2048" : "2048x6144", res, origin);
        goto out_session;
    }
    printf("TNB linear %s template: PASS rows=%u input=%zu weight=%u output=%zu\n",
           reverse ? "6144x2048" : "2048x6144", rows, input_size,
           12582912u, output_size);
    rc = 0;

out_session:
    if (activated) {
        (void)tnb_driver_control(fd, session_id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    }
    if (fd >= 0) {
        close(fd);
    }
    if (input_handle) {
        TEEC_Operation destroy = { 0 };
        destroy.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_NONE,
                                              TEEC_NONE, TEEC_NONE);
        destroy.params[0].value.a = input_handle;
        destroy.params[0].value.b = input_generation;
        (void)TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_TENSOR_DESTROY,
                                 &destroy, &origin);
    }
    if (output_handle) {
        TEEC_Operation destroy = { 0 };
        destroy.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_NONE,
                                              TEEC_NONE, TEEC_NONE);
        destroy.params[0].value.a = output_handle;
        destroy.params[0].value.b = output_generation;
        (void)TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_TENSOR_DESTROY,
                                 &destroy, &origin);
    }
    if (policy_open) {
        (void)close_policy_session(&sess);
    }
    llm_tz_teec_dma_buffer_release(&weight_dma);
    if (fd >= 0) {
        memset(session_id, 0, sizeof(session_id));
    }
    if (session_open) {
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
out_memory:
    free(input);
    free(weight);
    free(expected_output);
    free(actual_output);
    return rc;
}

static void usage(const char *argv0)
{
    fprintf(stderr, "usage:\n");
    fprintf(stderr, "  %s provision protected_layer.meta.json protected_layer.bin [chunk_size]\n", argv0);
    fprintf(stderr, "  %s provision-protected-linear protected_linear.meta.json protected_linear.bin [chunk_size]\n", argv0);
    fprintf(stderr, "  %s provision-protected-linear-bundle secrets_dir [chunk_size]\n", argv0);
    fprintf(stderr, "  %s provision-act-perm-bundle secrets_dir [chunk_size]\n", argv0);
    fprintf(stderr, "  %s act-perm-selftest block_index n_tokens [channels]\n", argv0);
    fprintf(stderr, "  %s provision-act-group-perm-bundle secrets_dir [chunk_size]\n", argv0);
    fprintf(stderr, "  %s provision-policy policy.json [chunk_size]\n", argv0);
    fprintf(stderr, "  %s seal-provisioning\n", argv0);
    fprintf(stderr, "  %s provision-rknpu-measurement driver_version_code text_size text_sha256\n", argv0);
    fprintf(stderr, "  %s policy-session-selftest policy.json\n", argv0);
    fprintf(stderr, "  %s act-group-perm-selftest block_index n_tokens [channels]\n", argv0);
    fprintf(stderr, "  %s info\n", argv0);
    fprintf(stderr, "  %s protected-linear-info [block_index]\n", argv0);
    fprintf(stderr, "  %s matmul-test protected_layer.meta.json\n", argv0);
    fprintf(stderr, "  %s tnb-caps\n", argv0);
    fprintf(stderr, "  %s tnb-dmabuf-selftest\n", argv0);
    fprintf(stderr, "  %s tnb-tensor-selftest\n", argv0);
    fprintf(stderr, "  %s tnb-memory-victim STATE CONTINUE STOP [timeout_seconds]\n",
            argv0);
#ifdef LLM_TZ_SECURE_RAM_TEST
    fprintf(stderr, "  %s tnb-secure-ram-victim STATE STOP [timeout_seconds]\n",
            argv0);
#endif
    fprintf(stderr, "  %s tnb-linear-selftest [--shape=6144x2048] [--rows=1..%u]\n",
            argv0, LLM_TZ_TNB_MAX_BATCH_ROWS);
    fprintf(stderr, "  %s tnb-single-linear-stress [--iterations=N]\n",
            argv0);
    fprintf(stderr, "  %s tnb-selftest [--secure-pte=0|1] "
                    "[--full-security=0|1] [--iommu=0|1] "
                    "[--trace-steps=0|1] [--uncached-command=0|1] "
                    "[--prepare-only=0|1] [--nonsecure-weight=0|1] "
                    "[--tamper-weight=0|1] [--iterations=N]\n",
                    argv0);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "provision") == 0) {
        size_t chunk_size = DEFAULT_CHUNK_SIZE;
        if (argc < 4 || argc > 5) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 5) {
            chunk_size = (size_t)strtoul(argv[4], NULL, 10);
        }
        return command_provision(argv[2], argv[3], chunk_size) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "info") == 0) {
        return command_info() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "provision-protected-linear") == 0) {
        size_t chunk_size = DEFAULT_CHUNK_SIZE;
        if (argc < 4 || argc > 5) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 5) {
            chunk_size = (size_t)strtoul(argv[4], NULL, 10);
        }
        return command_provision_ffn(argv[2], argv[3], chunk_size) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "provision-protected-linear-bundle") == 0) {
        size_t chunk_size = DEFAULT_CHUNK_SIZE;
        if (argc < 3 || argc > 4) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 4) {
            chunk_size = (size_t)strtoul(argv[3], NULL, 10);
        }
        return command_provision_ffn_bundle(argv[2], chunk_size) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "provision-act-perm-bundle") == 0) {
        size_t chunk_size = DEFAULT_CHUNK_SIZE;
        if (argc < 3 || argc > 4) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 4) {
            chunk_size = (size_t)strtoul(argv[3], NULL, 10);
        }
        return command_provision_act_perm_bundle(argv[2], chunk_size) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "act-perm-selftest") == 0) {
        uint32_t channels = 2048;
        if (argc < 4 || argc > 5) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 5) {
            channels = (uint32_t)strtoul(argv[4], NULL, 10);
        }
        return command_act_perm_selftest((uint32_t)strtoul(argv[2], NULL, 10),
                                         (uint32_t)strtoul(argv[3], NULL, 10),
                                         channels) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "provision-act-group-perm-bundle") == 0) {
        size_t chunk_size = DEFAULT_CHUNK_SIZE;
        if (argc < 3 || argc > 4) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 4) {
            chunk_size = (size_t)strtoul(argv[3], NULL, 10);
        }
        return command_provision_act_group_perm_bundle(argv[2], chunk_size, 0) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "act-group-perm-selftest") == 0) {
        uint32_t channels = 2048;
        if (argc < 4 || argc > 5) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 5) {
            channels = (uint32_t)strtoul(argv[4], NULL, 10);
        }
        return command_act_group_perm_selftest((uint32_t)strtoul(argv[2], NULL, 10),
                                               (uint32_t)strtoul(argv[3], NULL, 10),
                                               channels) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "provision-policy") == 0) {
        size_t chunk_size = DEFAULT_CHUNK_SIZE;
        if (argc < 3 || argc > 4) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 4) {
            chunk_size = (size_t)strtoul(argv[3], NULL, 10);
        }
        return command_provision_policy(argv[2], chunk_size) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "provision-rknpu-measurement") == 0) {
        if (argc != 5) {
            usage(argv[0]);
            return 1;
        }
        return command_provision_rknpu_measurement(argv[2], argv[3], argv[4]) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "seal-provisioning") == 0) {
        if (argc != 2) {
            usage(argv[0]);
            return 1;
        }
        return command_seal_provisioning() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "policy-session-selftest") == 0) {
        if (argc != 3) {
            usage(argv[0]);
            return 1;
        }
        return command_policy_session_selftest(argv[2]) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "protected-linear-info") == 0) {
        uint32_t block_index = 0;
        if (argc > 3) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 3) {
            block_index = (uint32_t)strtoul(argv[2], NULL, 10);
        }
        return command_ffn_info(block_index) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "matmul-test") == 0) {
        if (argc != 3) {
            usage(argv[0]);
            return 1;
        }
        return command_matmul_test(argv[2]) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-caps") == 0) {
        if (argc != 2) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_caps() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-dmabuf-selftest") == 0) {
        if (argc != 2) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_dmabuf_selftest() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-tensor-selftest") == 0) {
        if (argc != 2) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_tensor_selftest() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-memory-victim") == 0) {
        unsigned long timeout_seconds = 60;
        char *end = NULL;

        if (argc < 5 || argc > 6) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 6) {
            errno = 0;
            timeout_seconds = strtoul(argv[5], &end, 10);
            if (errno || !end || *end || timeout_seconds == 0 ||
                timeout_seconds > UINT32_MAX) {
                usage(argv[0]);
                return 1;
            }
        }
        return command_tnb_memory_victim(argv[2], argv[3], argv[4],
                                         (unsigned int)timeout_seconds) == 0 ?
               0 : 1;
    }
#ifdef LLM_TZ_SECURE_RAM_TEST
    if (strcmp(argv[1], "tnb-secure-ram-victim") == 0) {
        unsigned long timeout_seconds = 60;
        char *end = NULL;

        if (argc < 4 || argc > 5) {
            usage(argv[0]);
            return 1;
        }
        if (argc == 5) {
            errno = 0;
            timeout_seconds = strtoul(argv[4], &end, 10);
            if (errno || !end || *end || timeout_seconds == 0 ||
                timeout_seconds > UINT32_MAX) {
                usage(argv[0]);
                return 1;
            }
        }
        return command_tnb_secure_ram_victim(
                   argv[2], argv[3], (unsigned int)timeout_seconds) == 0 ?
               0 : 1;
    }
#endif
    if (strcmp(argv[1], "tnb-linear-selftest") == 0) {
        int reverse = 0;
        uint32_t rows = 1;
        int i;

        for (i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--shape=6144x2048") == 0) {
                reverse = 1;
            } else if (strncmp(argv[i], "--rows=", 7) == 0) {
                char *end = NULL;
                unsigned long value;

                errno = 0;
                value = strtoul(argv[i] + 7, &end, 10);
                if (errno || !end || *end || value == 0 ||
                    value > LLM_TZ_TNB_MAX_BATCH_ROWS) {
                    usage(argv[0]);
                    return 1;
                }
                rows = (uint32_t)value;
            } else {
                usage(argv[0]);
                return 1;
            }
        }
        return command_tnb_linear_selftest(reverse, rows) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-single-linear-stress") == 0) {
        uint32_t iterations = 200;
        int i;

        for (i = 2; i < argc; ++i) {
            if (strncmp(argv[i], "--iterations=", 13) == 0) {
                char *end = NULL;
                unsigned long value;

                errno = 0;
                value = strtoul(argv[i] + 13, &end, 10);
                if (errno || !end || *end || value == 0 ||
                    value > UINT32_MAX) {
                    usage(argv[0]);
                    return 1;
                }
                iterations = (uint32_t)value;
            } else {
                usage(argv[0]);
                return 1;
            }
        }
        return command_tnb_single_linear_stress(iterations) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-selftest") == 0) {
        uint32_t flags = TNB_TA_SELFTEST_FLAG_FULL_SECURITY |
                         TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND;
        uint32_t iterations = 1;
        int tamper_weight = 0;
        int i;

        for (i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--secure-pte=0") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_SECURE_PTE;
            else if (strcmp(argv[i], "--secure-pte=1") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_SECURE_PTE;
            else if (strcmp(argv[i], "--full-security=0") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_FULL_SECURITY;
            else if (strcmp(argv[i], "--full-security=1") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_FULL_SECURITY;
            else if (strcmp(argv[i], "--iommu=0") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_DIRECT_PHYS;
            else if (strcmp(argv[i], "--iommu=1") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_DIRECT_PHYS;
            else if (strcmp(argv[i], "--trace-steps=0") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_TRACE_STEPS;
            else if (strcmp(argv[i], "--trace-steps=1") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_TRACE_STEPS;
            else if (strcmp(argv[i], "--uncached-command=0") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND;
            else if (strcmp(argv[i], "--uncached-command=1") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND;
            else if (strcmp(argv[i], "--prepare-only=0") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_PREPARE_ONLY;
            else if (strcmp(argv[i], "--prepare-only=1") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_PREPARE_ONLY;
            else if (strcmp(argv[i], "--nonsecure-weight=0") == 0)
                flags &= ~TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT;
            else if (strcmp(argv[i], "--nonsecure-weight=1") == 0)
                flags |= TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT;
            else if (strcmp(argv[i], "--tamper-weight=0") == 0)
                tamper_weight = 0;
            else if (strcmp(argv[i], "--tamper-weight=1") == 0)
                tamper_weight = 1;
            else if (strncmp(argv[i], "--iterations=", 13) == 0) {
                char *end = NULL;
                unsigned long value;

                errno = 0;
                value = strtoul(argv[i] + 13, &end, 10);
                if (errno || !end || *end || value == 0 ||
                    value > UINT32_MAX) {
                    usage(argv[0]);
                    return 1;
                }
                iterations = (uint32_t)value;
            }
            else {
                usage(argv[0]);
                return 1;
            }
        }
        if (tamper_weight &&
            !(flags & TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT)) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_selftest(flags, tamper_weight, iterations) == 0 ?
               0 : 1;
    }

    usage(argv[0]);
    return 1;
}
