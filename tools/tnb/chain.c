#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "matmul_client.h"

#define INPUT_K 2048u
#define HIDDEN_N 6144u
#define OUTPUT_N 2048u
#define WEIGHT_SIZE 12582912u
#define PAGE_SIZE 4096u

static int read_exact(const char *path, void *buffer, size_t size)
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

static void destroy_tensor(llm_tz_tensor_handle *handle, uint32_t *generation)
{
    if (*handle && *generation) {
        (void)llm_tz_client_tnb_destroy(*handle, *generation);
    }
    *handle = 0;
    *generation = 0;
}

int main(int argc, char **argv)
{
    const char *forward_dir = "/tmp/tnb-linear";
    const char *down_dir = "/tmp/tnb-linear-down";
    uint32_t rows = 2;
    uint32_t iterations = 1;
    int forward_only = 0;
    int standalone_forward = 0;
    int8_t input_row[INPUT_K];
    uint8_t *gate_weight = NULL;
    uint8_t *up_weight = NULL;
    uint8_t *down_weight = NULL;
    float *input = NULL;
    float *output = NULL;
    llm_tz_tensor_handle x = 0;
    llm_tz_tensor_handle gate = 0;
    llm_tz_tensor_handle up = 0;
    llm_tz_tensor_handle hidden = 0;
    llm_tz_tensor_handle down = 0;
    uint32_t x_generation = 0;
    uint32_t gate_generation = 0;
    uint32_t up_generation = 0;
    uint32_t hidden_generation = 0;
    uint32_t down_generation = 0;
    struct llm_tz_tnb_scale_segment hidden_scale = {
        .n = HIDDEN_N,
        .scale = 1.0f,
    };
    struct llm_tz_tnb_scale_segment output_scale = {
        .n = OUTPUT_N,
        .scale = 1.0f,
    };
    char path[512];
    int rc = 1;

    for (int arg = 1; arg < argc; ++arg) {
        char *end = NULL;
        unsigned long value;

        if (strcmp(argv[arg], "--forward-only") == 0) {
            forward_only = 1;
            continue;
        }
        if (strcmp(argv[arg], "--standalone-forward") == 0) {
            standalone_forward = 1;
            continue;
        }
        if (arg + 1 >= argc ||
            (strcmp(argv[arg], "--rows") != 0 &&
             strcmp(argv[arg], "--iterations") != 0)) {
            fprintf(stderr,
                    "usage: %s [--rows 1..%u] [--iterations N] "
                    "[--forward-only | --standalone-forward]\n",
                    argv[0], LLM_TZ_TNB_MAX_BATCH_ROWS);
            return 2;
        }
        errno = 0;
        value = strtoul(argv[++arg], &end, 10);
        if (errno || !end || *end || value == 0 || value > UINT32_MAX) {
            fprintf(stderr, "rows and iterations must be positive integers\n");
            return 2;
        }
        if (strcmp(argv[arg - 1], "--rows") == 0) {
            if (value > LLM_TZ_TNB_MAX_BATCH_ROWS) {
                fprintf(stderr, "rows must be between 1 and %u\n",
                        LLM_TZ_TNB_MAX_BATCH_ROWS);
                return 2;
            }
            rows = (uint32_t)value;
        } else {
            iterations = (uint32_t)value;
        }
    }
    if (forward_only && standalone_forward) {
        fprintf(stderr,
                "--forward-only and --standalone-forward are mutually exclusive\n");
        return 2;
    }

    gate_weight = aligned_alloc(PAGE_SIZE, WEIGHT_SIZE);
    up_weight = aligned_alloc(PAGE_SIZE, WEIGHT_SIZE);
    down_weight = aligned_alloc(PAGE_SIZE, WEIGHT_SIZE);
    input = malloc((size_t)rows * INPUT_K * sizeof(*input));
    output = malloc((size_t)rows * OUTPUT_N * sizeof(*output));
    if (!gate_weight || !up_weight || !down_weight || !input || !output) {
        fprintf(stderr, "allocation failed\n");
        goto out;
    }
    if (snprintf(path, sizeof(path), "%s/a.bin", forward_dir) >= (int)sizeof(path) ||
        read_exact(path, input_row, sizeof(input_row)) != 0 ||
        snprintf(path, sizeof(path), "%s/b.bin", forward_dir) >= (int)sizeof(path) ||
        read_exact(path, gate_weight, WEIGHT_SIZE) != 0 ||
        read_exact(path, up_weight, WEIGHT_SIZE) != 0 ||
        snprintf(path, sizeof(path), "%s/b.bin", down_dir) >= (int)sizeof(path) ||
        read_exact(path, down_weight, WEIGHT_SIZE) != 0) {
        goto out;
    }
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t column = 0; column < INPUT_K; ++column) {
            input[(size_t)row * INPUT_K + column] =
                (float)input_row[column] / 127.0f;
        }
    }

    if (llm_tz_client_init() != 0) {
        fprintf(stderr, "protected runtime initialization failed\n");
        goto out;
    }
    if (llm_tz_client_tnb_import_f32(input, rows * INPUT_K,
                                     &x, &x_generation) != 0) {
        fprintf(stderr, "input import failed\n");
        goto out;
    }
    for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
        float max_abs = 0.0f;

        if (standalone_forward) {
            if (llm_tz_client_tnb_matmul(x, x_generation,
                                         gate_weight, WEIGHT_SIZE,
                                         TNB_TA_TEMPLATE_LINEAR_2048X6144,
                                         0, &gate, &gate_generation) != 0) {
                fprintf(stderr,
                        "standalone forward matmul failed at iteration %u\n",
                        iteration + 1);
                goto out;
            }
            printf("TNB standalone forward: PASS iteration=%u/%u rows=%u\n",
                   iteration + 1, iterations, rows);
            destroy_tensor(&gate, &gate_generation);
            continue;
        }
        if (llm_tz_client_tnb_matmul(x, x_generation,
                                     gate_weight, WEIGHT_SIZE,
                                     TNB_TA_TEMPLATE_LINEAR_2048X6144,
                                     TNB_TA_MATMUL_FLAG_CHAIN_BEGIN,
                                     &gate, &gate_generation) != 0) {
            fprintf(stderr, "gate matmul failed at iteration %u\n",
                    iteration + 1);
            goto out;
        }
        if (llm_tz_client_tnb_matmul(x, x_generation,
                                     up_weight, WEIGHT_SIZE,
                                     TNB_TA_TEMPLATE_LINEAR_2048X6144,
                                     forward_only ?
                                         TNB_TA_MATMUL_FLAG_CHAIN_END :
                                         TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE,
                                     &up, &up_generation) != 0) {
            fprintf(stderr, "up matmul failed at iteration %u\n",
                    iteration + 1);
            goto out;
        }
        if (forward_only) {
            printf("TNB forward chain: PASS iteration=%u/%u rows=%u\n",
                   iteration + 1, iterations, rows);
            destroy_tensor(&up, &up_generation);
            destroy_tensor(&gate, &gate_generation);
            continue;
        }
        if (llm_tz_client_tnb_recover_swiglu(
                0, rows, INPUT_K, HIDDEN_N,
                x, x_generation, gate, gate_generation, up, up_generation,
                &hidden_scale, 1, &hidden_scale, 1,
                &hidden, &hidden_generation) != 0) {
            fprintf(stderr, "SwiGLU recovery failed at iteration %u\n",
                    iteration + 1);
            goto out;
        }
        if (llm_tz_client_tnb_matmul(hidden, hidden_generation,
                                     down_weight, WEIGHT_SIZE,
                                     TNB_TA_TEMPLATE_LINEAR_6144X2048,
                                     TNB_TA_MATMUL_FLAG_CHAIN_END,
                                     &down, &down_generation) != 0) {
            fprintf(stderr, "down matmul failed at iteration %u\n",
                    iteration + 1);
            goto out;
        }
        if (llm_tz_client_tnb_recover_down(
                0, rows, HIDDEN_N, OUTPUT_N,
                hidden, hidden_generation, down, down_generation,
                &output_scale, 1, 1, output,
                (size_t)rows * OUTPUT_N * sizeof(*output)) != 0) {
            fprintf(stderr, "down recovery/export failed at iteration %u\n",
                    iteration + 1);
            goto out;
        }
        for (size_t i = 0; i < (size_t)rows * OUTPUT_N; ++i) {
            float value;

            if (!isfinite(output[i])) {
                fprintf(stderr, "non-finite output at index %zu iteration %u\n",
                        i, iteration + 1);
                goto out;
            }
            value = fabsf(output[i]);
            if (value > max_abs) {
                max_abs = value;
            }
        }
        printf("TNB protected-linear chain: PASS iteration=%u/%u rows=%u output=%u max_abs=%g\n",
               iteration + 1, iterations, rows, rows * OUTPUT_N, max_abs);
        destroy_tensor(&down, &down_generation);
        destroy_tensor(&hidden, &hidden_generation);
        destroy_tensor(&up, &up_generation);
        destroy_tensor(&gate, &gate_generation);
    }
    rc = 0;

out:
    if (rc != 0) {
        (void)llm_tz_client_tnb_abort();
    }
    destroy_tensor(&down, &down_generation);
    destroy_tensor(&hidden, &hidden_generation);
    destroy_tensor(&up, &up_generation);
    destroy_tensor(&gate, &gate_generation);
    destroy_tensor(&x, &x_generation);
    if (input) {
        memset(input, 0, (size_t)rows * INPUT_K * sizeof(*input));
    }
    if (output) {
        memset(output, 0, (size_t)rows * OUTPUT_N * sizeof(*output));
    }
    free(output);
    free(input);
    free(down_weight);
    free(up_weight);
    free(gate_weight);
    return rc;
}
