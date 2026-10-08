#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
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

#define DEFAULT_CHUNK_SIZE (64 * 1024)
#define LLM_TZ_RUNNER_AUTH_KEY_PATH "/etc/llm-tz/credentials/runner_auth.key"
#define DRM_COMMAND_BASE 0x40
#define RKNPU_LLM_TZ_PREPARE_SESSION 0x06
#define RKNPU_LLM_TZ_ACTIVATE_SESSION 0x08
#define RKNPU_LLM_TZ_CLOSE_SESSION 0x09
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
        fprintf(stderr, "LLM_TZ_POLICY is required\n");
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

static uint8_t *read_binary(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    uint8_t *buffer;
    long length;

    if (!file) {
        perror(path);
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) <= 0) {
        fclose(file);
        return NULL;
    }
    rewind(file);
    buffer = malloc((size_t)length);
    if (!buffer || fread(buffer, 1, (size_t)length, file) != (size_t)length) {
        free(buffer);
        fclose(file);
        return NULL;
    }
    fclose(file);
    *size = (size_t)length;
    return buffer;
}

static int tnb_driver_prepare(
    uint8_t id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE])
{
    struct rknpu_llm_tz_prepare_session prepare = { 0 };
    int fd = open("/dev/dri/renderD130", O_RDWR | O_CLOEXEC);

    if (fd < 0) {
        perror("/dev/dri/renderD130");
        return -1;
    }
    prepare.version = LLM_TZ_RKNPU_UAPI_VERSION;
    if (ioctl(fd, DRM_IOCTL_RKNPU_LLM_TZ_PREPARE_SESSION, &prepare) != 0) {
        perror("RKNPU PREPARE_SESSION");
        close(fd);
        return -1;
    }
    memcpy(id, prepare.driver_session_id, sizeof(prepare.driver_session_id));
    return fd;
}

static int tnb_driver_control(
    int fd, const uint8_t id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE],
    unsigned long request, const char *name)
{
    struct rknpu_llm_tz_session_control control = { 0 };

    control.version = LLM_TZ_RKNPU_UAPI_VERSION;
    memcpy(control.driver_session_id, id, sizeof(control.driver_session_id));
    if (ioctl(fd, request, &control) != 0) {
        fprintf(stderr, "RKNPU %s: %s\n", name, strerror(errno));
        return -1;
    }
    return 0;
}

static int command_tnb_caps(void)
{
    struct tnb_ta_caps caps = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op = { 0 };
    int rc = -1;

    {
        const TEEC_UUID uuid = TNB_TA_UUID;
        TEEC_Context direct_ctx;
        TEEC_Session direct_sess;
        uint32_t origin = 0;
        TEEC_Result res = TEEC_InitializeContext(NULL, &direct_ctx);

        if (res != TEEC_SUCCESS)
            return -1;
        res = TEEC_OpenSession(&direct_ctx, &direct_sess, &uuid,
                               TEEC_LOGIN_PUBLIC, NULL, NULL, &origin);
        if (res == TEEC_SUCCESS) {
            TEEC_CloseSession(&direct_sess);
            TEEC_FinalizeContext(&direct_ctx);
            fprintf(stderr, "normal-world client opened TNB TA directly\n");
            return -1;
        }
        TEEC_FinalizeContext(&direct_ctx);
        if (res != TEEC_ERROR_ACCESS_DENIED) {
            fprintf(stderr, "TNB direct open expected ACCESS_DENIED, got 0x%x origin=0x%x\n",
                    res, origin);
            return -1;
        }
    }
    if (open_session(&ctx, &sess) != 0)
        return -1;
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &caps;
    op.params[0].tmpref.size = sizeof(caps);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_GET_CAPS, &op) == 0) {
        printf("TNB ABI=%u core ABI=%u modes=%u tensors=%u features=%#x mode=%u N=%u..%u/%u B_max=%u\n",
               caps.abi_version, caps.core_abi_version, caps.max_modes,
               caps.max_tensors, caps.features, caps.mode, caps.n_min,
               caps.n_max, caps.n_align, caps.b_max);
        rc = caps.abi_version == TNB_TA_ABI_VERSION &&
             (caps.features & (TNB_TA_CAP_CALLER_BOUND | TNB_TA_CAP_CORE_BACKEND |
                               TNB_TA_CAP_GEMM)) ==
                 (TNB_TA_CAP_CALLER_BOUND | TNB_TA_CAP_CORE_BACKEND |
                  TNB_TA_CAP_GEMM) ? 0 : -1;
    }
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);
    return rc;
}

static int command_tnb_gemm(uint32_t n, const char *b_path)
{
    uint8_t *src = NULL;
    size_t b_size = 0;
    struct llm_tz_teec_dma_buffer b = { .fd = -1 };
    uint8_t id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    uint32_t a_handle = 0;
    uint32_t a_generation = 0;
    uint32_t c_handle = 0;
    uint32_t c_generation = 0;
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op = { 0 };
    TEEC_Result res;
    uint32_t origin = 0;
    int fd = -1;
    int session_open = 0;
    int policy_open = 0;
    int active = 0;
    int rc = -1;

    if (!n || !(src = read_binary(b_path, &b_size)))
        goto out;
    if (open_session(&ctx, &sess) != 0)
        goto out;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out;
    policy_open = 1;
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_OUTPUT,
                                     TEEC_NONE, TEEC_NONE, TEEC_NONE);
    if (invoke_simple(&sess, LLM_TZ_CMD_TNB_SAMPLE_A, &op) != 0)
        goto out;
    a_handle = op.params[0].value.a;
    a_generation = op.params[0].value.b;
    if (llm_tz_teec_dma_buffer_allocate(&ctx, b_size, TEEC_MEM_INPUT,
                                        &b, &res) != 0) {
        fprintf(stderr, "B buffer allocation failed: 0x%x\n", res);
        goto out;
    }
    if (llm_tz_teec_dma_buffer_write(&b, src, b_size) != 0)
        goto out;
    fd = tnb_driver_prepare(id);
    if (fd < 0 || tnb_driver_control(fd, id,
                                     DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                                     "ACTIVATE_SESSION") != 0)
        goto out;
    active = 1;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_PARTIAL_INPUT,
                                     TEEC_VALUE_OUTPUT);
    op.params[0].value.a = a_handle;
    op.params[0].value.b = a_generation;
    op.params[1].value.a = n;
    op.params[2].memref.parent = &b.shared_memory;
    op.params[2].memref.size = b_size;
    res = TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_GEMM, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "TNB GEMM failed: 0x%x origin=0x%x\n", res, origin);
        goto out;
    }
    c_handle = op.params[3].value.a;
    c_generation = op.params[3].value.b;
    printf("Authorized TNB GEMM EXECUTED N=%u C=%u/%u\n",
           n, c_handle, c_generation);
    rc = 0;
out:
    if (active)
        (void)tnb_driver_control(fd, id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    if (fd >= 0)
        close(fd);
    llm_tz_teec_dma_buffer_release(&b);
    if (session_open) {
        if (policy_open)
            (void)close_policy_session(&sess);
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    free(src);
    return rc;
}

static int command_tnb_pair(void)
{
    struct llm_tz_teec_dma_buffer b[2] = { { .fd = -1 }, { .fd = -1 } };
    const size_t sizes[2] = { 2048u * 2048u, 2048u * 1024u };
    uint8_t *src = NULL;
    uint8_t id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op = { 0 };
    TEEC_Result res = TEEC_SUCCESS;
    uint32_t origin = 0;
    int fd = -1, active = 0, session_open = 0, policy_open = 0, rc = -1;
    uint32_t i;

    if (open_session(&ctx, &sess) != 0)
        goto out;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out;
    policy_open = 1;
    src = malloc(sizes[0]);
    if (!src)
        goto out;
    for (i = 0; i < 2; i++) {
        if (llm_tz_teec_dma_buffer_allocate(&ctx, sizes[i], TEEC_MEM_INPUT,
                                            &b[i], &res) != 0)
            goto out;
        /* Constant B has identical bytes in normal and native layouts. */
        memset(src, i + 1, sizes[i]);
        if (llm_tz_teec_dma_buffer_write(&b[i], src, sizes[i]) != 0)
            goto out;
        op.params[i].memref.parent = &b[i].shared_memory;
        op.params[i].memref.size = sizes[i];
    }
    fd = tnb_driver_prepare(id);
    if (fd < 0 || tnb_driver_control(fd, id,
                                     DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                                     "ACTIVATE_SESSION") != 0)
        goto out;
    active = 1;
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_PARTIAL_INPUT,
                                     TEEC_MEMREF_PARTIAL_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE);
    res = TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_PAIR, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "TNB pair failed after %u/2: 0x%x origin=0x%x state=%u\n",
                op.params[2].value.a, res, origin, op.params[2].value.b);
        goto out;
    }
    printf("TNB pair PASS: M=2 K=2048 N=2048/1024, B=1/2, one ACTIVE\n");
    rc = 0;
out:
    if (active && op.params[2].value.b != LLM_TZ_TNB_STATE_LOCKED) {
        if (tnb_driver_control(fd, id, DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                               "CLOSE_SESSION") != 0)
            rc = -1;
    }
    if (fd >= 0)
        close(fd);
    for (i = 0; i < 2; i++)
        llm_tz_teec_dma_buffer_release(&b[i]);
    if (session_open) {
        if (policy_open)
            (void)close_policy_session(&sess);
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    free(src);
    return rc;
}

static int command_tnb_repeat(const char *b_path, uint32_t command)
{
	static const char *const npu_registers[] = {
		"INT_STATUS", "INT_RAW", "PC_TASK_STATUS",
		"PC_DATA_ADDR", "PC_DATA_AMOUNT", "PC_TASK_CONTROL",
		"PC_DMA_BASE", "PC_OP_EN", "CNA_POINTER", "CORE_POINTER",
	};
	static const char *const iommu_registers[] = {
		"DTE", "STATUS", "INT_RAW", "INT_STATUS",
		"INT_MASK", "AUTO_GATING",
	};
    uint8_t *src = NULL;
    size_t b_size = 0;
    struct llm_tz_teec_dma_buffer b = { .fd = -1 };
    struct llm_tz_tnb_repeat result = { 0 };
    uint8_t id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op = { 0 };
    TEEC_Result res;
    uint32_t origin = 0;
    int fd = -1;
    int session_open = 0;
    int policy_open = 0;
    int active = 0;
    int rc = -1;

    src = read_binary(b_path, &b_size);
    if (!src || b_size != 2048u * 2048u) {
        fprintf(stderr, "B must contain 2048*2048 native INT8 bytes\n");
        goto out;
    }
    if (open_session(&ctx, &sess) != 0)
        goto out;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out;
    policy_open = 1;
    if (llm_tz_teec_dma_buffer_allocate(&ctx, b_size, TEEC_MEM_INPUT,
                                        &b, &res) != 0) {
        fprintf(stderr, "B buffer allocation failed: 0x%x\n", res);
        goto out;
    }
    if (llm_tz_teec_dma_buffer_write(&b, src, b_size) != 0)
        goto out;
    fd = tnb_driver_prepare(id);
    if (fd < 0 || tnb_driver_control(fd, id,
                                     DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                                     "ACTIVATE_SESSION") != 0)
        goto out;
    active = 1;
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INOUT,
                                     TEEC_MEMREF_PARTIAL_INPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &result;
    op.params[0].tmpref.size = sizeof(result);
    op.params[1].memref.parent = &b.shared_memory;
    op.params[1].memref.size = b_size;
    res = TEEC_InvokeCommand(&sess, command, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr,
                "TNB repeat failed after %u/%u: 0x%x origin=0x%x tnb=%u/%u/%u irq=%#x raw=%#x task=%#x prev=%u\n",
                result.completed, TNB_TA_REPEAT_COUNT, res, origin,
                result.state, result.stage,
                result.fault, result.diag.irq, result.diag.raw,
                result.diag.task, result.diag.prev_seq);
        if (result.diag.valid)
            fprintf(stderr,
                    "TNB bank1: status=%#x raw=%#x irq=%#x fault_iova=%#x\n",
                    result.bank1[0], result.bank1[1],
                    result.bank1[2], result.bank1[3]);
	if (result.difference) {
		const char *boundary = result.boundary == TNB_TA_BOUNDARY_RUN ?
			"run" : result.boundary == TNB_TA_BOUNDARY_CLOSE ?
			"close" : "next_activate";

		if (result.memory_area) {
			const char *area = result.memory_area == 1 ? "command" :
				result.memory_area == 2 ? "directory" : "pte";

			fprintf(stderr,
				"TNB work mismatch: cycle=%u boundary=%s area=%s word=%u\n",
				result.cycle, boundary, area, result.memory_index);
			/* Mapping words include physical addresses; keep them trusted. */
			if (result.memory_area == 1)
				fprintf(stderr, "TNB command: expected=%#x actual=%#x\n",
					result.expected, result.actual);
		} else if (result.reg < 10) {
			fprintf(stderr,
				"TNB first divergence: cycle=%u boundary=%s reg=npu.%s baseline=%#x actual=%#x\n",
				result.cycle, boundary, npu_registers[result.reg],
				result.expected, result.actual);
		} else if (result.reg < 34) {
			uint32_t index = result.reg - 10;

			fprintf(stderr,
				"TNB first divergence: cycle=%u boundary=%s reg=iommu%u.%s baseline=%#x actual=%#x\n",
				result.cycle, boundary, index / 6,
				iommu_registers[index % 6], result.expected,
				result.actual);
		}
	} else if ((command == LLM_TZ_CMD_TNB_REPEAT_CHECK ||
		    command == LLM_TZ_CMD_TNB_REPEAT_COMMAND ||
		    command == LLM_TZ_CMD_TNB_REPEAT_HANDOFF ||
		    command == LLM_TZ_CMD_TNB_REPEAT_IRQ ||
		    command == LLM_TZ_CMD_TNB_REPEAT_IOMMU ||
		    command == LLM_TZ_CMD_TNB_REPEAT_CLEAR ||
		    command == LLM_TZ_CMD_TNB_REPEAT_PAGING ||
		    command == LLM_TZ_CMD_TNB_REPEAT_ZAP ||
		    command == LLM_TZ_CMD_TNB_REPEAT_ZAP_ON ||
		    command == LLM_TZ_CMD_TNB_REPEAT_ZAP0 ||
		    command == LLM_TZ_CMD_TNB_REPEAT_ZAP1 ||
		    command == LLM_TZ_CMD_TNB_REPEAT_ZAP_CMD) &&
		   result.pre_run_checked > 2 &&
		   result.pre_run_checked == result.completed + 1) {
		fprintf(stderr,
			"TNB checker: no visible pre-run divergence through cycle=%u\n",
			result.pre_run_checked);
	}
        goto out;
    }
    printf("TNB repeat completed %u/%u\n", result.completed,
           TNB_TA_REPEAT_COUNT);
    if (command == LLM_TZ_CMD_TNB_REPEAT_CHECK ||
        command == LLM_TZ_CMD_TNB_REPEAT_COMMAND ||
        command == LLM_TZ_CMD_TNB_REPEAT_HANDOFF ||
        command == LLM_TZ_CMD_TNB_REPEAT_IRQ ||
        command == LLM_TZ_CMD_TNB_REPEAT_IOMMU ||
        command == LLM_TZ_CMD_TNB_REPEAT_CLEAR ||
        command == LLM_TZ_CMD_TNB_REPEAT_PAGING ||
        command == LLM_TZ_CMD_TNB_REPEAT_ZAP ||
        command == LLM_TZ_CMD_TNB_REPEAT_ZAP_ON ||
        command == LLM_TZ_CMD_TNB_REPEAT_ZAP0 ||
        command == LLM_TZ_CMD_TNB_REPEAT_ZAP1 ||
        command == LLM_TZ_CMD_TNB_REPEAT_ZAP_CMD)
        printf("TNB checker: no visible divergence through %u cycles\n",
               result.completed);
    rc = result.completed == TNB_TA_REPEAT_COUNT ? 0 : -1;
out:
    if ((command == LLM_TZ_CMD_TNB_REPEAT_CHECK ||
         command == LLM_TZ_CMD_TNB_REPEAT_COMMAND ||
         command == LLM_TZ_CMD_TNB_REPEAT_HANDOFF ||
         command == LLM_TZ_CMD_TNB_REPEAT_IRQ ||
         command == LLM_TZ_CMD_TNB_REPEAT_IOMMU ||
         command == LLM_TZ_CMD_TNB_REPEAT_CLEAR ||
         command == LLM_TZ_CMD_TNB_REPEAT_PAGING ||
         command == LLM_TZ_CMD_TNB_REPEAT_ZAP ||
         command == LLM_TZ_CMD_TNB_REPEAT_ZAP_ON ||
         command == LLM_TZ_CMD_TNB_REPEAT_ZAP0 ||
         command == LLM_TZ_CMD_TNB_REPEAT_ZAP1 ||
         command == LLM_TZ_CMD_TNB_REPEAT_ZAP_CMD) && result.work_checked)
        printf("TNB work check: through cycle=%u A/C backing changes=%u last_change=%u\n",
               result.work_checked, result.backing_changes,
               result.last_backing_change);
    if (active && result.state != LLM_TZ_TNB_STATE_LOCKED)
        (void)tnb_driver_control(fd, id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    if (fd >= 0)
        close(fd);
    llm_tz_teec_dma_buffer_release(&b);
    if (session_open) {
        if (policy_open)
            (void)close_policy_session(&sess);
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    free(src);
    return rc;
}

static int command_tnb_ffn(void)
{
    const size_t b_size = 2048u * 6144u;
    const uint32_t rows[] = { 2, 9 };
    TEEC_SharedMemory b[3] = { 0 };
    void *weights[3] = { 0 };
    uint8_t id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE] = { 0 };
    struct llm_tz_tnb_ffn_call *call;
    TEEC_Context ctx;
    TEEC_Session sess;
    TEEC_Operation op = { 0 };
    TEEC_Result res = TEEC_SUCCESS;
    uint32_t origin = 0;
    uint8_t *buffer = NULL;
    int fd = -1;
    int session_open = 0;
    int policy_open = 0;
    int active = 0;
    int rc = -1;
    size_t registered = 0;
    size_t i;

    buffer = calloc(1, sizeof(*call) + 9u * 2048u * sizeof(float));
    if (!buffer)
        goto out;
    if (open_session(&ctx, &sess) != 0)
        goto out;
    session_open = 1;
    if (open_policy_session_from_env(&sess) != 0)
        goto out;
    policy_open = 1;
    for (i = 0; i < 3; ++i) {
        weights[i] = aligned_alloc(4096, b_size);
        if (!weights[i]) {
            fprintf(stderr, "B buffer %zu allocation failed\n", i);
            goto out;
        }
        memset(weights[i], 0, b_size);
        b[i].buffer = weights[i];
        b[i].size = b_size;
        b[i].flags = TEEC_MEM_INPUT;
        res = TEEC_RegisterSharedMemory(&ctx, &b[i]);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "B buffer %zu registration failed: 0x%x\n", i, res);
            goto out;
        }
        registered++;
    }
    fd = tnb_driver_prepare(id);
    if (fd < 0 || tnb_driver_control(fd, id,
                                    DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                                    "ACTIVATE_SESSION") != 0)
        goto out;
    active = 1;

    for (i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        call = (struct llm_tz_tnb_ffn_call *)buffer;
        memset(buffer, 0, sizeof(*call) + rows[i] * 2048u * sizeof(float));
        call->block_index = 0;
        call->rows = rows[i];
        call->gate_count = 3;
        call->up_count = 3;
        call->down_count = 3;
        call->gate[0] = (struct llm_tz_tnb_scale_segment){ 2048, 1.0f };
        call->gate[1] = call->gate[0];
        call->gate[2] = call->gate[0];
        call->up[0] = call->gate[0];
        call->up[1] = call->gate[0];
        call->up[2] = call->gate[0];
        call->down[0] = (struct llm_tz_tnb_scale_segment){ 704, 1.0f };
        call->down[1] = (struct llm_tz_tnb_scale_segment){ 672, 1.0f };
        call->down[2] = call->down[1];

        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INOUT,
                                         TEEC_MEMREF_PARTIAL_INPUT,
                                         TEEC_MEMREF_PARTIAL_INPUT,
                                         TEEC_MEMREF_PARTIAL_INPUT);
        op.params[0].tmpref.buffer = buffer;
        op.params[0].tmpref.size = sizeof(*call) + rows[i] * 2048u * sizeof(float);
        for (size_t j = 0; j < 3; ++j) {
            op.params[j + 1].memref.parent = &b[j];
            op.params[j + 1].memref.size = b_size;
        }
        res = TEEC_InvokeCommand(&sess, LLM_TZ_CMD_TNB_FFN, &op, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "FFN rows=%u failed: 0x%x origin=0x%x chunk=%u step=%u tnb=%u/%u/%u\n",
                    rows[i], res, origin, call->fail_chunk, call->fail_step, call->tnb_state,
                    call->tnb_stage, call->tnb_fault);
            goto out;
        }
        printf("FFN rows=%u executed\n", rows[i]);
    }
    rc = 0;
out:
    if (active)
        (void)tnb_driver_control(fd, id,
                                 DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION");
    if (fd >= 0)
        close(fd);
    for (i = 0; i < registered; ++i)
        TEEC_ReleaseSharedMemory(&b[i]);
    for (i = 0; i < 3; ++i)
        free(weights[i]);
    if (session_open) {
        if (policy_open)
            (void)close_policy_session(&sess);
        TEEC_CloseSession(&sess);
        TEEC_FinalizeContext(&ctx);
    }
    free(buffer);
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
    fprintf(stderr, "  %s policy-session-selftest policy.json\n", argv0);
    fprintf(stderr, "  %s act-group-perm-selftest block_index n_tokens [channels]\n", argv0);
    fprintf(stderr, "  %s info\n", argv0);
    fprintf(stderr, "  %s protected-linear-info [block_index]\n", argv0);
    fprintf(stderr, "  %s matmul-test protected_layer.meta.json\n", argv0);
    fprintf(stderr, "  %s tnb-caps\n", argv0);
    fprintf(stderr, "  %s tnb-gemm N B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-pair\n", argv0);
    fprintf(stderr, "  %s tnb-repeat B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-run B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-mapped B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-prepare B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-check B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-command B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-handoff B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-irq B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-iommu B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-clear B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-paging B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-zap B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-zap-on B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-zap0 B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-zap1 B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-repeat-zap-cmd B.bin\n", argv0);
    fprintf(stderr, "  %s tnb-ffn\n", argv0);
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
    if (strcmp(argv[1], "tnb-gemm") == 0) {
        if (argc != 4) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_gemm((uint32_t)strtoul(argv[2], NULL, 10),
                                argv[3]) == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-pair") == 0) {
        if (argc != 2) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_pair() == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-repeat") == 0 ||
        strcmp(argv[1], "tnb-repeat-run") == 0 ||
        strcmp(argv[1], "tnb-repeat-mapped") == 0 ||
        strcmp(argv[1], "tnb-repeat-prepare") == 0 ||
        strcmp(argv[1], "tnb-repeat-check") == 0 ||
        strcmp(argv[1], "tnb-repeat-command") == 0 ||
        strcmp(argv[1], "tnb-repeat-handoff") == 0 ||
        strcmp(argv[1], "tnb-repeat-irq") == 0 ||
        strcmp(argv[1], "tnb-repeat-iommu") == 0 ||
        strcmp(argv[1], "tnb-repeat-clear") == 0 ||
        strcmp(argv[1], "tnb-repeat-paging") == 0 ||
        strcmp(argv[1], "tnb-repeat-zap") == 0 ||
        strcmp(argv[1], "tnb-repeat-zap-on") == 0 ||
        strcmp(argv[1], "tnb-repeat-zap0") == 0 ||
        strcmp(argv[1], "tnb-repeat-zap1") == 0 ||
        strcmp(argv[1], "tnb-repeat-zap-cmd") == 0) {
        if (argc != 3) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_repeat(
                   argv[2],
                   strcmp(argv[1], "tnb-repeat-run") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_RUN :
                   strcmp(argv[1], "tnb-repeat-mapped") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_MAPPED :
                   strcmp(argv[1], "tnb-repeat-prepare") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_PREPARE :
                   strcmp(argv[1], "tnb-repeat-check") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_CHECK :
                   strcmp(argv[1], "tnb-repeat-command") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_COMMAND :
                   strcmp(argv[1], "tnb-repeat-handoff") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_HANDOFF :
                   strcmp(argv[1], "tnb-repeat-irq") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_IRQ :
                   strcmp(argv[1], "tnb-repeat-iommu") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_IOMMU :
                   strcmp(argv[1], "tnb-repeat-clear") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_CLEAR :
                   strcmp(argv[1], "tnb-repeat-paging") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_PAGING :
                   strcmp(argv[1], "tnb-repeat-zap") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_ZAP :
                   strcmp(argv[1], "tnb-repeat-zap-on") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_ZAP_ON :
                   strcmp(argv[1], "tnb-repeat-zap0") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_ZAP0 :
                   strcmp(argv[1], "tnb-repeat-zap1") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_ZAP1 :
                   strcmp(argv[1], "tnb-repeat-zap-cmd") == 0 ?
                       LLM_TZ_CMD_TNB_REPEAT_ZAP_CMD :
                       LLM_TZ_CMD_TNB_REPEAT)
                   == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "tnb-ffn") == 0) {
        if (argc != 2) {
            usage(argv[0]);
            return 1;
        }
        return command_tnb_ffn() == 0 ? 0 : 1;
    }

    usage(argv[0]);
    return 1;
}
