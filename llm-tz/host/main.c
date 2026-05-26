#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tee_client_api.h>

#include "../ta/include/layer_common.h"

#define DEFAULT_CHUNK_SIZE (64 * 1024)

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

static int json_get_u64_from(const char *json, const char *key, uint64_t *out)
{
    return json_get_u64(json, key, out);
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

static const char *find_block_json(const char *json, uint32_t block_index)
{
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"block_index\": %u", block_index);
    return strstr(json, pattern);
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
    if (json_get_string(json, "ffn_swiglu_node", meta->swiglu_node, sizeof(meta->swiglu_node)) != 0) {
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
        if (json_get_u64_from(p, "a_offset", &tm->a_offset) != 0 ||
            json_get_u64_from(p, "a_bytes", &tm->a_bytes) != 0 ||
            json_get_u64_from(p, "b_offset", &tm->b_offset) != 0 ||
            json_get_u64_from(p, "b_bytes", &tm->b_bytes) != 0) {
            return -1;
        }
    }
    return 0;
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
            fprintf(stderr, "provision-ffn write offset=%u size=%zu\n", offset, got);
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

    printf("provisioned FFN block %u rank=%u (%llu bytes)\n",
           meta->block_index, meta->rank, (unsigned long long)meta->data_size_bytes);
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

static int command_provision_ffn_bundle(const char *bundle_dir, size_t chunk_size)
{
    char manifest_path[512];
    char secret_path[512];
    char secret_file[128];
    char *json;
    uint64_t first_block;
    uint64_t n_blocks;
    int rc = -1;

    if (path_join(manifest_path, sizeof(manifest_path), bundle_dir, "manifest.json") != 0) {
        return -1;
    }
    json = read_text_file(manifest_path);
    if (!json) {
        return -1;
    }
    if (json_get_u64(json, "first_block", &first_block) != 0 ||
        json_get_u64(json, "n_blocks", &n_blocks) != 0) {
        fprintf(stderr, "failed to parse bundle manifest: %s\n", manifest_path);
        goto out;
    }

    for (uint64_t b = first_block; b < first_block + n_blocks; ++b) {
        const char *block_json = find_block_json(json, (uint32_t)b);
        struct llm_tz_ffn_meta meta;
        uint64_t secret_size;
        if (!block_json ||
            parse_ffn_meta_json(block_json, &meta, (uint32_t)b) != 0 ||
            json_get_string(block_json, "secret_file", secret_file, sizeof(secret_file)) != 0) {
            fprintf(stderr, "failed to parse block %llu in bundle manifest\n", (unsigned long long)b);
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
    }
    rc = 0;

out:
    free(json);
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
        printf("ffn block=%u rank=%u swiglu=%s bytes=%llu\n",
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
    TEEC_CloseSession(&sess);
    TEEC_FinalizeContext(&ctx);

out_free:
    free(input);
    free(output);
    return rc;
}

static void usage(const char *argv0)
{
    fprintf(stderr, "usage:\n");
    fprintf(stderr, "  %s provision protected_layer.meta.json protected_layer.bin [chunk_size]\n", argv0);
    fprintf(stderr, "  %s provision-ffn ffn_secret.meta.json ffn_secret.bin [chunk_size]\n", argv0);
    fprintf(stderr, "  %s provision-ffn-bundle secrets_dir [chunk_size]\n", argv0);
    fprintf(stderr, "  %s info\n", argv0);
    fprintf(stderr, "  %s ffn-info [block_index]\n", argv0);
    fprintf(stderr, "  %s matmul-test protected_layer.meta.json\n", argv0);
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
    if (strcmp(argv[1], "provision-ffn") == 0) {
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
    if (strcmp(argv[1], "provision-ffn-bundle") == 0) {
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
    if (strcmp(argv[1], "ffn-info") == 0) {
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

    usage(argv[0]);
    return 1;
}
