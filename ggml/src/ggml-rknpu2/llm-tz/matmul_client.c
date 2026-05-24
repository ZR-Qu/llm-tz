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
static int g_state;
static uint32_t g_probe_last_m;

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

int llm_tz_client_init(void)
{
    const char *path;
    TEEC_UUID uuid = TA_LLM_TZ_UUID;
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    struct llm_tz_layer_meta ta_meta;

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
    if (load_meta_json(path, &g_meta) != 0) {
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

    g_state = 1;
    atexit(close_session);
    fprintf(stderr, "LLM-TZ: enabled protected tensor %s rows=%u cols=%u\n",
            g_meta.tensor_name, g_meta.rows, g_meta.cols);
    return 0;
}

int llm_tz_client_matches(const char *tensor_name, int64_t k, int64_t n)
{
    if (g_state != 1 || !tensor_name) {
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

    if (g_state != 1) {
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
