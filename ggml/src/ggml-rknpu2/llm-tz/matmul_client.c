#include "matmul_client.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tee_client_api.h>

#include "../../../../llm-tz/ta/include/layer_common.h"

static TEEC_Context g_ctx;
static TEEC_Session g_sess;
static struct llm_tz_layer_meta g_meta;
static struct llm_tz_ffn_meta g_ffn_meta;
static int g_state;
static int g_mode;
static uint32_t g_probe_last_m;
static int g_configured_ffn = -1;
static char g_configured_path[512];

#define LLM_TZ_MODE_LAYER 1
#define LLM_TZ_MODE_FFN   2
#define LLM_TZ_FFN_DEFAULT_CHUNK_M 4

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

static int load_meta_json(const char *path, struct llm_tz_layer_meta *meta)
{
    char *json = read_text_file(path);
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
    free(json);
    return 0;

fail:
    fprintf(stderr, "LLM-TZ: failed to parse meta JSON: %s\n", path);
    free(json);
    return -1;
}

static int load_ffn_runtime_meta_json(const char *path, struct llm_tz_ffn_meta *meta)
{
    static const char *tensor_names[LLM_TZ_FFN_TENSOR_COUNT] = {
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    };
    char *json = read_text_file(path);
    uint64_t value;

    if (!json) {
        return -1;
    }
    memset(meta, 0, sizeof(*meta));
    if (json_get_u64(json, "version", &value) != 0) {
        goto fail;
    }
    meta->version = (uint32_t)value;
    if (json_get_u64(json, "block_index", &value) != 0) {
        goto fail;
    }
    meta->block_index = (uint32_t)value;
    if (json_get_u64(json, "rank", &value) != 0) {
        goto fail;
    }
    meta->rank = (uint32_t)value;
    if (json_get_string(json, "ffn_swiglu_node", meta->swiglu_node, sizeof(meta->swiglu_node)) != 0) {
        goto fail;
    }
    for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
        const char *p = strstr(json, tensor_names[i]);
        struct llm_tz_ffn_tensor_meta *tm = &meta->tensors[i];
        if (!p) {
            goto fail;
        }
        snprintf(tm->tensor_name, sizeof(tm->tensor_name), "%s", tensor_names[i]);
        if (json_get_u64(p, "k", &value) != 0) {
            goto fail;
        }
        tm->k = (uint32_t)value;
        if (json_get_u64(p, "n", &value) != 0) {
            goto fail;
        }
        tm->n = (uint32_t)value;
        tm->rank = meta->rank;
    }
    free(json);
    return 0;

fail:
    fprintf(stderr, "LLM-TZ: failed to parse FFN runtime meta JSON: %s\n", path);
    free(json);
    return -1;
}

static void close_session(void)
{
    if (g_state == 1) {
        TEEC_CloseSession(&g_sess);
        TEEC_FinalizeContext(&g_ctx);
        g_state = -1;
    }
}

int llm_tz_client_configured(void)
{
    const char *path = getenv("LLM_TZ_META");
    return path && path[0] != '\0';
}

int llm_tz_client_configured_ffn(void)
{
    const char *path = getenv("LLM_TZ_META");
    char *json;
    uint64_t version = 0;

    if (!path || path[0] == '\0') {
        g_configured_ffn = 0;
        g_configured_path[0] = '\0';
        return 0;
    }
    if (g_configured_ffn >= 0 && strcmp(g_configured_path, path) == 0) {
        return g_configured_ffn;
    }

    snprintf(g_configured_path, sizeof(g_configured_path), "%s", path);
    json = read_text_file(path);
    if (!json) {
        g_configured_ffn = 0;
        return 0;
    }
    if (json_get_u64(json, "version", &version) == 0 && version == LLM_TZ_FFN_META_VERSION) {
        g_configured_ffn = 1;
    } else {
        g_configured_ffn = 0;
    }
    free(json);
    return g_configured_ffn;
}

int llm_tz_client_init(void)
{
    const char *path;
    TEEC_UUID uuid = TA_LLM_TZ_UUID;
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    struct llm_tz_layer_meta ta_meta;
    struct llm_tz_ffn_meta ta_ffn_meta;
    uint64_t version = 0;
    char *json = NULL;

    if (g_state == 1) {
        return 0;
    }
    if (g_state == -1) {
        return llm_tz_client_configured() ? -1 : 1;
    }

    path = getenv("LLM_TZ_META");
    if (!path || path[0] == '\0') {
        g_state = -1;
        return 1;
    }
    json = read_text_file(path);
    if (!json || json_get_u64(json, "version", &version) != 0) {
        fprintf(stderr, "LLM-TZ: failed to read runtime meta version: %s\n", path);
        free(json);
        g_state = -1;
        return -1;
    }
    free(json);

    if (version == LLM_TZ_META_VERSION) {
        if (load_meta_json(path, &g_meta) != 0) {
            g_state = -1;
            return -1;
        }
        g_mode = LLM_TZ_MODE_LAYER;
    } else if (version == LLM_TZ_FFN_META_VERSION) {
        if (load_ffn_runtime_meta_json(path, &g_ffn_meta) != 0) {
            g_state = -1;
            return -1;
        }
        g_mode = LLM_TZ_MODE_FFN;
    } else {
        fprintf(stderr, "LLM-TZ: unsupported runtime meta version: %llu\n", (unsigned long long)version);
        g_state = -1;
        return -1;
    }

    res = TEEC_InitializeContext(NULL, &g_ctx);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: TEEC_InitializeContext failed: 0x%x\n", res);
        g_state = -1;
        return -1;
    }
    res = TEEC_OpenSession(&g_ctx, &g_sess, &uuid, TEEC_LOGIN_PUBLIC, NULL, NULL, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: TEEC_OpenSession failed: 0x%x origin=0x%x\n", res, origin);
        TEEC_FinalizeContext(&g_ctx);
        g_state = -1;
        return -1;
    }

    if (g_mode == LLM_TZ_MODE_LAYER) {
        memset(&ta_meta, 0, sizeof(ta_meta));
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
        op.params[0].tmpref.buffer = &ta_meta;
        op.params[0].tmpref.size = sizeof(ta_meta);
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_INFO, &op, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: TA is not provisioned or unavailable: 0x%x origin=0x%x\n", res, origin);
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        if (strcmp(ta_meta.tensor_name, g_meta.tensor_name) != 0 ||
            ta_meta.rows != g_meta.rows ||
            ta_meta.cols != g_meta.cols ||
            ta_meta.row_size_bytes != g_meta.row_size_bytes ||
            ta_meta.data_size_bytes != g_meta.data_size_bytes) {
            fprintf(stderr, "LLM-TZ: runtime meta does not match provisioned TA meta\n");
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
    } else {
        memset(&ta_ffn_meta, 0, sizeof(ta_ffn_meta));
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
        op.params[0].tmpref.buffer = &ta_ffn_meta;
        op.params[0].tmpref.size = sizeof(ta_ffn_meta);
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_FFN_INFO, &op, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: TA FFN secret is not provisioned or unavailable: 0x%x origin=0x%x\n", res, origin);
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        if (ta_ffn_meta.block_index != g_ffn_meta.block_index ||
            ta_ffn_meta.rank != g_ffn_meta.rank ||
            strcmp(ta_ffn_meta.swiglu_node, g_ffn_meta.swiglu_node) != 0) {
            fprintf(stderr, "LLM-TZ: runtime FFN meta does not match provisioned TA meta\n");
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
            if (strcmp(ta_ffn_meta.tensors[i].tensor_name, g_ffn_meta.tensors[i].tensor_name) != 0 ||
                ta_ffn_meta.tensors[i].k != g_ffn_meta.tensors[i].k ||
                ta_ffn_meta.tensors[i].n != g_ffn_meta.tensors[i].n ||
                ta_ffn_meta.tensors[i].rank != g_ffn_meta.rank) {
                fprintf(stderr, "LLM-TZ: runtime FFN tensor meta does not match provisioned TA meta\n");
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
        }
    }

    g_state = 1;
    atexit(close_session);
    if (g_mode == LLM_TZ_MODE_LAYER) {
        fprintf(stderr, "LLM-TZ: enabled protected tensor %s rows=%u cols=%u\n",
                g_meta.tensor_name, g_meta.rows, g_meta.cols);
    } else {
        fprintf(stderr, "LLM-TZ: enabled FFN low-rank offload block=%u rank=%u\n",
                g_ffn_meta.block_index, g_ffn_meta.rank);
    }
    return 0;
}

int llm_tz_client_matches(const char *tensor_name, int64_t k, int64_t n)
{
    if (g_state != 1 || g_mode != LLM_TZ_MODE_LAYER || !tensor_name) {
        return 0;
    }
    return strcmp(tensor_name, g_meta.tensor_name) == 0 &&
           k == (int64_t)g_meta.cols &&
           n == (int64_t)g_meta.rows;
}

int llm_tz_client_matmul(const float *input, float *output, uint32_t m, uint32_t k, uint32_t n)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;

    if (g_state != 1 || g_mode != LLM_TZ_MODE_LAYER) {
        return -1;
    }
    if (m == 0 || k != g_meta.cols || n != g_meta.rows) {
        fprintf(stderr, "LLM-TZ: bad protected matmul shape M=%u K=%u N=%u\n", m, k, n);
        return -1;
    }
    if (g_probe_last_m != m) {
        fprintf(stderr, "LLM-TZ: observed protected matmul M=%u K=%u N=%u\n", m, k, n);
        g_probe_last_m = m;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_VALUE_INPUT,
                                     TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)(uintptr_t)input;
    op.params[0].tmpref.size = (size_t)m * k * sizeof(float);
    op.params[1].tmpref.buffer = output;
    op.params[1].tmpref.size = (size_t)m * n * sizeof(float);
    op.params[2].value.a = m;

    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_MATMUL, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: protected matmul failed: 0x%x origin=0x%x\n", res, origin);
        return -1;
    }
    return 0;
}

static int ffn_tensor_matches(uint32_t idx, const char *tensor_name, int64_t k, int64_t n)
{
    if (g_state != 1 || g_mode != LLM_TZ_MODE_FFN || !tensor_name || idx >= LLM_TZ_FFN_TENSOR_COUNT) {
        return 0;
    }
    return strcmp(tensor_name, g_ffn_meta.tensors[idx].tensor_name) == 0 &&
           k == (int64_t)g_ffn_meta.tensors[idx].k &&
           n == (int64_t)g_ffn_meta.tensors[idx].n;
}

int llm_tz_client_is_ffn_gate(const char *tensor_name, int64_t k, int64_t n)
{
    return ffn_tensor_matches(0, tensor_name, k, n);
}

int llm_tz_client_is_ffn_up(const char *tensor_name, int64_t k, int64_t n)
{
    return ffn_tensor_matches(1, tensor_name, k, n);
}

int llm_tz_client_is_ffn_down(const char *tensor_name, int64_t k, int64_t n)
{
    return ffn_tensor_matches(2, tensor_name, k, n);
}

int llm_tz_client_is_ffn_swiglu(const char *node_name)
{
    return g_state == 1 && g_mode == LLM_TZ_MODE_FFN &&
           node_name && strcmp(node_name, g_ffn_meta.swiglu_node) == 0;
}

static uint32_t ffn_chunk_m(void)
{
    const char *env = getenv("LLM_TZ_FFN_CHUNK_M");
    unsigned long v = 0;
    if (env && env[0] != '\0') {
        v = strtoul(env, NULL, 10);
    }
    if (v == 0 || v > 64) {
        return LLM_TZ_FFN_DEFAULT_CHUNK_M;
    }
    return (uint32_t)v;
}

static int invoke_restore_swiglu_chunk(const float *x, const float *gate_public, const float *up_public,
                                       float *hidden, uint32_t m, uint32_t k, uint32_t n)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].tmpref.buffer = (void *)(uintptr_t)x;
    op.params[0].tmpref.size = (size_t)m * k * sizeof(float);
    op.params[1].tmpref.buffer = (void *)(uintptr_t)gate_public;
    op.params[1].tmpref.size = (size_t)m * n * sizeof(float);
    op.params[2].tmpref.buffer = (void *)(uintptr_t)up_public;
    op.params[2].tmpref.size = (size_t)m * n * sizeof(float);
    op.params[3].tmpref.buffer = hidden;
    op.params[3].tmpref.size = (size_t)m * n * sizeof(float);

    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_RESTORE_SWIGLU, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: restore_swiglu failed: 0x%x origin=0x%x\n", res, origin);
        return -1;
    }
    return 0;
}

int llm_tz_client_restore_swiglu(const float *x, const float *gate_public, const float *up_public,
                                 float *hidden, uint32_t m, uint32_t k, uint32_t n)
{
    uint32_t chunk_m;
    uint32_t off = 0;

    if (g_state != 1 || g_mode != LLM_TZ_MODE_FFN ||
        m == 0 || k != g_ffn_meta.tensors[0].k || n != g_ffn_meta.tensors[0].n) {
        fprintf(stderr, "LLM-TZ: bad restore_swiglu shape M=%u K=%u N=%u\n", m, k, n);
        return -1;
    }

    chunk_m = ffn_chunk_m();
    if (m > chunk_m) {
        fprintf(stderr, "LLM-TZ: restore_swiglu chunking M=%u chunk=%u\n", m, chunk_m);
    }
    while (off < m) {
        uint32_t cur_m = m - off < chunk_m ? m - off : chunk_m;
        if (invoke_restore_swiglu_chunk(x + (size_t)off * k,
                                        gate_public + (size_t)off * n,
                                        up_public + (size_t)off * n,
                                        hidden + (size_t)off * n,
                                        cur_m, k, n) != 0) {
            return -1;
        }
        off += cur_m;
    }
    return 0;
}

static int invoke_restore_down_chunk(const float *hidden, const float *down_public, float *out,
                                     uint32_t m, uint32_t k, uint32_t n)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)(uintptr_t)hidden;
    op.params[0].tmpref.size = (size_t)m * k * sizeof(float);
    op.params[1].tmpref.buffer = (void *)(uintptr_t)down_public;
    op.params[1].tmpref.size = (size_t)m * n * sizeof(float);
    op.params[2].tmpref.buffer = out;
    op.params[2].tmpref.size = (size_t)m * n * sizeof(float);

    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_RESTORE_DOWN, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: restore_down failed: 0x%x origin=0x%x\n", res, origin);
        return -1;
    }
    return 0;
}

int llm_tz_client_restore_down(const float *hidden, const float *down_public, float *out,
                               uint32_t m, uint32_t k, uint32_t n)
{
    uint32_t chunk_m;
    uint32_t off = 0;

    if (g_state != 1 || g_mode != LLM_TZ_MODE_FFN ||
        m == 0 || k != g_ffn_meta.tensors[2].k || n != g_ffn_meta.tensors[2].n) {
        fprintf(stderr, "LLM-TZ: bad restore_down shape M=%u K=%u N=%u\n", m, k, n);
        return -1;
    }

    chunk_m = ffn_chunk_m();
    if (m > chunk_m) {
        fprintf(stderr, "LLM-TZ: restore_down chunking M=%u chunk=%u\n", m, chunk_m);
    }
    while (off < m) {
        uint32_t cur_m = m - off < chunk_m ? m - off : chunk_m;
        if (invoke_restore_down_chunk(hidden + (size_t)off * k,
                                      down_public + (size_t)off * n,
                                      out + (size_t)off * n,
                                      cur_m, k, n) != 0) {
            return -1;
        }
        off += cur_m;
    }
    return 0;
}
