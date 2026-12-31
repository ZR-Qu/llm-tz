#include "matmul_client.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include <tee_client_api.h>

#include "hmac_sha256.h"
#include "../../../../llm-tz/common/teec_dma_buf.h"
#include "../../../../llm-tz/ta/include/layer_common.h"
#include "../../../../llm-tz/tnb/include/tnb_ta.h"

#define LLM_TZ_RUNNER_AUTH_KEY_PATH "/etc/llm-tz/credentials/runner_auth.key"
#define DRM_COMMAND_BASE 0x40
#define RKNPU_ACT_RESET 6
#define RKNPU_LLM_TZ_PREPARE_SESSION 0x06
#define RKNPU_LLM_TZ_ACTIVATE_SESSION 0x08
#define RKNPU_LLM_TZ_CLOSE_SESSION 0x09
#define RKNPU_LLM_TZ_CLOSE_FATAL (1u << 0)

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

struct rknpu_action {
    uint32_t flags;
    uint32_t value;
};

#define DRM_IOCTL_RKNPU_ACTION \
    _IOWR('d', DRM_COMMAND_BASE, struct rknpu_action)

static TEEC_Context g_ctx;
static TEEC_Session g_sess;
static struct llm_tz_layer_meta g_meta;
static struct llm_tz_ffn_meta g_ffn_blocks[LLM_TZ_MAX_FFN_BLOCKS];
static uint32_t g_ffn_n_blocks;
static const struct llm_tz_ffn_meta *ffn_meta_for_block(uint32_t block_index);
static struct llm_tz_act_perm_meta g_act_perms[LLM_TZ_MAX_ACT_PERM_BLOCKS];
static uint32_t g_act_n_perms;
static struct llm_tz_act_group_perm_meta g_act_group_perms[LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS];
static uint32_t g_act_group_n_perms;
static struct llm_tz_act_orthmix_meta g_act_orthmix[3];
static uint32_t g_act_orthmix_n_blocks;
static struct llm_tz_policy_binding g_policy_binding;
static uint8_t g_policy_id_binding[LLM_TZ_SHA256_SIZE];
static int g_have_policy_binding;
static int g_state;
static int g_mode;
static int g_rknpu_fd = -1;
static int g_rknpu_fatal;
static int g_tnb_test_released;
static uint32_t g_tnb_max_rows, g_tnb_input_capacity;
static uint8_t g_rknpu_session_id[LLM_TZ_RKNPU_DRIVER_SESSION_ID_SIZE];
static uint32_t g_probe_last_m;
static uint64_t g_profile_restore_swiglu_calls;
static uint64_t g_profile_restore_swiglu_ns;
static uint64_t g_profile_restore_down_calls;
static uint64_t g_profile_restore_down_ns;
static uint64_t g_profile_orthmix_calls;
static uint64_t g_profile_orthmix_failures;
static uint64_t g_profile_orthmix_rows;
static uint64_t g_profile_orthmix_ns;
static uint64_t g_profile_orthmix_block_calls[3];
static uint64_t g_tnb_weight_register_ns;
static uint64_t g_tnb_import_calls;
static uint64_t g_tnb_import_ns;
static uint64_t g_tnb_matmul_calls;
static uint64_t g_tnb_matmul_ns;
static uint64_t g_tnb_ffn_calls;
static uint64_t g_tnb_ffn_ns;
static uint64_t g_tnb_recover_calls;
static uint64_t g_tnb_recover_ns;
static uint64_t g_tnb_export_calls;
static uint64_t g_tnb_export_ns;
static uint64_t g_tnb_destroy_calls;
static uint64_t g_tnb_destroy_ns;
static uint64_t g_tnb_chain_begin_calls;
static uint64_t g_tnb_chain_continue_calls;
static uint64_t g_tnb_chain_end_calls;

struct llm_tz_tnb_registered_weight {
    TEEC_SharedMemory memory;
    const void *buffer;
    size_t size;
    int active;
};

static struct llm_tz_tnb_registered_weight
    g_tnb_registered_weights[LLM_TZ_MAX_FFN_BLOCKS * LLM_TZ_FFN_TENSOR_COUNT];
static uint8_t g_tnb_ffn_weight_seeded[LLM_TZ_MAX_FFN_BLOCKS];
static uint8_t g_tnb_generic_weight_ready[LLM_TZ_MAX_FFN_BLOCKS];
static int g_tnb_m9_prompt_logged;

static uint64_t monotonic_ns(void);

static void log_tnb_batch_prompt(uint32_t rows)
{
    if (rows == 9 && !g_tnb_m9_prompt_logged) {
        fprintf(stderr,
                "LLM-TZ: TNB M=9 batched prompt template active\n");
        g_tnb_m9_prompt_logged = 1;
    }
}

static int tnb_trace_enabled(void)
{
    const char *value = getenv("LLM_TZ_TNB_TRACE_CALLS");

    return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

static int tnb_reset_after_chain_enabled(void)
{
    const char *value = getenv("LLM_TZ_TNB_RESET_AFTER_CHAIN");

    return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

static int close_rknpu_session(void);

static int reset_rknpu_after_chain(void)
{
    struct rknpu_action action = { .flags = RKNPU_ACT_RESET };

    if (g_rknpu_fd < 0) {
        fprintf(stderr, "LLM-TZ: RKNPU reset requested without active fd\n");
        return -1;
    }
    if (ioctl(g_rknpu_fd, DRM_IOCTL_RKNPU_ACTION, &action) != 0) {
        fprintf(stderr, "LLM-TZ: RKNPU reset after chain failed: %s\n",
                strerror(errno));
        return -1;
    }
    fprintf(stderr, "LLM-TZ: RKNPU reset after completed TNB chain\n");
    return 0;
}
static uint64_t g_profile_teec_session_open_calls;
static uint64_t g_profile_teec_session_close_calls;

#define LLM_TZ_MODE_LAYER 1
#define LLM_TZ_MODE_FFN   2
#define LLM_TZ_MODE_ACT_PERM 4
#define LLM_TZ_MODE_ACT_GROUP_PERM 8
#define LLM_TZ_MODE_ACT_ORTHMIX 16
#define LLM_TZ_HYBRID_META_VERSION 3
#define LLM_TZ_FFN_DEFAULT_CHUNK_M 64
#define LLM_TZ_FFN_MAX_CHUNK_M 64
#define LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M 64
#define LLM_TZ_TNB_PAGE_SIZE 4096u

static uint64_t act_perm_expected_size(uint32_t channels)
{
    return 64 + (uint64_t)channels * 2 * sizeof(uint16_t);
}

static uint64_t act_group_perm_expected_size(uint32_t n_groups)
{
    return 72 + (uint64_t)n_groups * 2 * sizeof(uint16_t);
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
           llm_tz_orthmix_channels(channels) &&
           n_groups == channels / group_size;
}

static int llm_tz_profile_enabled(void)
{
    const char *env = getenv("LLM_TZ_PROFILE");
    return env && env[0] != '\0' && strcmp(env, "0") != 0;
}

static int llm_tz_tnb_layer_profile_enabled(void)
{
    const char *env = getenv("LLM_TZ_TNB_LAYER_PROFILE");
    return env && env[0] != '\0' && strcmp(env, "0") != 0;
}

static int llm_tz_tnb_layer_profile_requested(void)
{
    return llm_tz_profile_enabled() || llm_tz_tnb_layer_profile_enabled();
}

static uint32_t llm_tz_tnb_residency_profile(uint32_t block_index)
{
    const char *stage_env = getenv("LLM_TZ_TNB_RESIDENCY_STAGE");
    const char *block_env = getenv("LLM_TZ_TNB_RESIDENCY_BLOCK");
    uint32_t stage = 0;
    unsigned long target_block = 0;
    char *end = NULL;

    if (!stage_env || !stage_env[0])
        return 0;
    if (strcmp(stage_env, "gate") == 0)
        stage = LLM_TZ_TNB_RESIDENCY_STAGE_GATE;
    else if (strcmp(stage_env, "up") == 0)
        stage = LLM_TZ_TNB_RESIDENCY_STAGE_UP;
    else if (strcmp(stage_env, "hidden") == 0)
        stage = LLM_TZ_TNB_RESIDENCY_STAGE_HIDDEN;
    else if (strcmp(stage_env, "down") == 0)
        stage = LLM_TZ_TNB_RESIDENCY_STAGE_DOWN;
    else
        return 0;
    if (block_env && block_env[0]) {
        errno = 0;
        target_block = strtoul(block_env, &end, 10);
        if (errno || !end || *end || target_block >= LLM_TZ_MAX_FFN_BLOCKS)
            return 0;
    }
    if (block_index != (uint32_t)target_block)
        return 0;
    return LLM_TZ_TNB_RESIDENCY_TEST |
           (stage << LLM_TZ_TNB_RESIDENCY_STAGE_SHIFT);
}

static int llm_tz_tnb_residency_notify(uint32_t profile)
{
    const char *path;
    static const char ready[] = "ready\n";
    int fd;
    ssize_t written;

    if (!(profile & LLM_TZ_TNB_RESIDENCY_TEST))
        return 0;
    path = getenv("LLM_TZ_TNB_RESIDENCY_READY_FILE");
    if (!path || !path[0])
        return 0;
    fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0)
        return -1;
    written = write(fd, ready, sizeof(ready) - 1);
    if (written == (ssize_t)(sizeof(ready) - 1))
        (void)fsync(fd);
    close(fd);
    return written == (ssize_t)(sizeof(ready) - 1) ? 0 : -1;
}

static int llm_tz_tnb_residency_calibrate(uint32_t profile)
{
    const char *control_path;
    const char *continue_path;
    uint32_t stage;
    uint64_t state;
    volatile uint8_t *canary;
    struct timespec delay = { 0, 100000000L };
    size_t i;
    int fd;
    int attempt;
    static int calibrated;
    static const char control[] = "control\n";

    if (!(profile & LLM_TZ_TNB_RESIDENCY_TEST) || calibrated)
        return 0;
    control_path = getenv("LLM_TZ_TNB_RESIDENCY_CONTROL_FILE");
    continue_path = getenv("LLM_TZ_TNB_RESIDENCY_CONTINUE_FILE");
    if (!control_path || !control_path[0] ||
        !continue_path || !continue_path[0])
        return 0;
    stage = (profile & LLM_TZ_TNB_RESIDENCY_STAGE_MASK) >>
            LLM_TZ_TNB_RESIDENCY_STAGE_SHIFT;
    canary = malloc(LLM_TZ_TNB_RESIDENCY_CANARY_BYTES);
    if (!canary)
        return -1;
    state = UINT64_C(0x746e627265736964) ^
            ((uint64_t)stage * UINT64_C(0x9e3779b97f4a7c15));
    for (i = 0; i < LLM_TZ_TNB_RESIDENCY_CANARY_BYTES; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        canary[i] = (uint8_t)(state >> 56);
    }
    fd = open(control_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0 || write(fd, control, sizeof(control) - 1) !=
                      (ssize_t)(sizeof(control) - 1)) {
        if (fd >= 0)
            close(fd);
        goto fail;
    }
    (void)fsync(fd);
    close(fd);
    for (attempt = 0; attempt < 600; ++attempt) {
        if (access(continue_path, F_OK) == 0)
            break;
        (void)nanosleep(&delay, NULL);
    }
    if (attempt == 600)
        goto fail;
    for (i = 0; i < LLM_TZ_TNB_RESIDENCY_CANARY_BYTES; ++i)
        canary[i] = 0;
    free((void *)(uintptr_t)canary);
    calibrated = 1;
    return 0;

fail:
    for (i = 0; i < LLM_TZ_TNB_RESIDENCY_CANARY_BYTES; ++i)
        canary[i] = 0;
    free((void *)(uintptr_t)canary);
    return -1;
}

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void release_tnb_registered_weights(void)
{
    size_t i;
    g_tnb_max_rows = g_tnb_input_capacity = 0;

    for (i = 0; i < sizeof(g_tnb_registered_weights) /
                    sizeof(g_tnb_registered_weights[0]); ++i) {
        struct llm_tz_tnb_registered_weight *entry =
            &g_tnb_registered_weights[i];

        if (entry->active)
            TEEC_ReleaseSharedMemory(&entry->memory);
        memset(entry, 0, sizeof(*entry));
    }
    memset(g_tnb_ffn_weight_seeded, 0, sizeof(g_tnb_ffn_weight_seeded));
    memset(g_tnb_generic_weight_ready, 0, sizeof(g_tnb_generic_weight_ready));
}

static TEEC_Result get_tnb_registered_weight(
    uint32_t block_index, size_t tensor_index, const void *buffer, size_t size,
    TEEC_SharedMemory **memory)
{
    struct llm_tz_tnb_registered_weight *entry;
    uint64_t start_ns;
    size_t index;
    TEEC_Result res;

    if (block_index >= LLM_TZ_MAX_FFN_BLOCKS ||
        tensor_index >= LLM_TZ_FFN_TENSOR_COUNT || !buffer || !size ||
        !memory)
        return TEEC_ERROR_BAD_PARAMETERS;
    index = (size_t)block_index * LLM_TZ_FFN_TENSOR_COUNT + tensor_index;
    entry = &g_tnb_registered_weights[index];
    if (entry->active && entry->buffer == buffer && entry->size == size) {
        *memory = &entry->memory;
        return TEEC_SUCCESS;
    }
    if (entry->active && g_tnb_generic_weight_ready[block_index])
        return TEEC_ERROR_BAD_STATE;
    if (entry->active) {
        TEEC_ReleaseSharedMemory(&entry->memory);
        memset(entry, 0, sizeof(*entry));
    }
    entry->memory.buffer = (void *)(uintptr_t)buffer;
    entry->memory.size = size;
    entry->memory.flags = TEEC_MEM_INPUT;
    start_ns = monotonic_ns();
    res = TEEC_RegisterSharedMemory(&g_ctx, &entry->memory);
    g_tnb_weight_register_ns += monotonic_ns() - start_ns;
    if (res != TEEC_SUCCESS) {
        memset(entry, 0, sizeof(*entry));
        return res;
    }
    entry->buffer = buffer;
    entry->size = size;
    entry->active = 1;
    *memory = &entry->memory;
    return TEEC_SUCCESS;
}

static void print_tnb_trace(const char *label, const struct tnb_trace *trace,
                            int full_snapshot)
{
    uint32_t core;

    fprintf(stderr,
            "LLM-TZ: TNB trace %s valid=%u seq=%u template=%u flags=%#x "
            "cores=%u complete=%#x\n",
            label, trace->valid, trace->sequence, trace->template_id,
            trace->prepare_flags, trace->core_count, trace->complete_mask);
    if (!trace->valid)
        return;
    for (core = 0; core < TNB_TRACE_CORE_COUNT; ++core) {
        const struct tnb_core_snapshot *snapshot = &trace->core[core];

        if (full_snapshot) {
            fprintf(stderr,
                    "LLM-TZ: TNB trace %s core=%u int=%#x raw=%#x "
                    "task=%#x data=%#x amount=%#x control=%#x cna=%#x "
                    "core_ptr=%#x\n",
                    label, core, snapshot->int_status,
                    snapshot->int_raw_status, snapshot->task_status,
                    snapshot->data_addr, snapshot->data_amount,
                    snapshot->task_control, snapshot->cna_pointer,
                    snapshot->core_pointer);
        } else {
            fprintf(stderr,
                    "LLM-TZ: TNB trace %s core=%u int=%#x raw=%#x "
                    "task=%#x data=%#x extended=not-sampled\n",
                    label, core, snapshot->int_status,
                    snapshot->int_raw_status, snapshot->task_status,
                    snapshot->data_addr);
        }
    }
}

static void print_tnb_timings(void)
{
    if (g_tnb_matmul_calls || g_tnb_ffn_calls) {
		TEEC_Operation op;
		TEEC_Result res;
		uint32_t origin = 0;
		struct tnb_ta_profile profile;

        fprintf(stderr,
                "LLM-TZ: TNB timings register=%.3fms import=%llu/%.3fms matmul=%llu/%.3fms ffn=%llu/%.3fms chain=%llu/%llu/%llu recover=%llu/%.3fms export=%llu/%.3fms destroy=%llu/%.3fms\n",
                (double)g_tnb_weight_register_ns / 1000000.0,
                (unsigned long long)g_tnb_import_calls,
                (double)g_tnb_import_ns / 1000000.0,
                (unsigned long long)g_tnb_matmul_calls,
                (double)g_tnb_matmul_ns / 1000000.0,
                (unsigned long long)g_tnb_ffn_calls,
                (double)g_tnb_ffn_ns / 1000000.0,
                (unsigned long long)g_tnb_chain_begin_calls,
                (unsigned long long)g_tnb_chain_continue_calls,
                (unsigned long long)g_tnb_chain_end_calls,
                (unsigned long long)g_tnb_recover_calls,
                (double)g_tnb_recover_ns / 1000000.0,
                (unsigned long long)g_tnb_export_calls,
                (double)g_tnb_export_ns / 1000000.0,
                (unsigned long long)g_tnb_destroy_calls,
                (double)g_tnb_destroy_ns / 1000000.0);
		memset(&profile, 0, sizeof(profile));
		memset(&op, 0, sizeof(op));
		op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT,
						 TEEC_NONE, TEEC_NONE, TEEC_NONE);
		op.params[0].tmpref.buffer = &profile;
		op.params[0].tmpref.size = sizeof(profile);
		res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_GET_PROFILE,
					 &op, &origin);
		if (res == TEEC_SUCCESS &&
		    profile.version == TNB_TA_PROFILE_VERSION &&
		    profile.counter_frequency) {
			const double ticks_per_ms =
				(double)profile.counter_frequency / 1000.0;
            fprintf(stderr, "LLM_TZ_PROFILE_CORE_GROUP calls=%llu jobs=%llu\n",
                (unsigned long long)profile.core_group_calls,
                (unsigned long long)profile.core_group_jobs);
            fprintf(stderr, "LLM_TZ_PROFILE_GROUP calls=%llu jobs=%llu\n",
                (unsigned long long)profile.group_calls,
                (unsigned long long)profile.group_jobs);
			fprintf(stderr, "LLM_TZ_PROFILE_REGISTRATION calls=%llu total_ms=%.3f pages=%llu cache_bytes=%llu\n",
                (unsigned long long)profile.batch_register_calls,
                (double)profile.batch_register_ticks / ticks_per_ms,
                (unsigned long long)profile.batch_register_pages,
                (unsigned long long)profile.batch_register_cache_bytes);
			fprintf(stderr, "LLM_TZ_PROFILE_BATCH calls=%llu total_ms=%.3f setup_ms=%.3f map_ms=%.3f cache_ms=%.3f cache_bytes=%llu map_pages=%llu\n",
				(unsigned long long)profile.batch_calls,
				(double)profile.batch_ticks / ticks_per_ms,
				(double)profile.batch_setup_ticks / ticks_per_ms,
				(double)profile.batch_map_ticks / ticks_per_ms,
				(double)profile.batch_cache_ticks / ticks_per_ms,
				(unsigned long long)profile.batch_cache_bytes,
				(unsigned long long)profile.batch_map_pages);

            fprintf(stderr, "LLM_TZ_PROFILE_COST begin_clear_ms=%.3f begin_clean_ms=%.3f close_mmu_ms=%.3f close_clear_ms=%.3f close_restore_ms=%.3f\n",
                (double)profile.begin_clear_ticks / ticks_per_ms,
                (double)profile.begin_clean_ticks / ticks_per_ms,
                (double)profile.close_mmu_ticks / ticks_per_ms,
                (double)profile.close_clear_ticks / ticks_per_ms,
                (double)profile.close_restore_ticks / ticks_per_ms);
            fprintf(stderr, "LLM_TZ_PROFILE_WAVE config_ms=%.3f input_ms=%.3f output_ms=%.3f\n",
                (double)profile.config_ticks / ticks_per_ms,
                (double)profile.input_ticks / ticks_per_ms,
                (double)profile.output_ticks / ticks_per_ms);

			fprintf(stderr,
				"LLM-TZ: TNB core timings prepare=%llu/%.3fms "
				"reprepare=%llu/%.3fms activate=%llu/%.3fms "
				"run=%llu/%.3fms poll=%llu/%.3fms close=%llu/%.3fms "
				"weight_remap=%llu/%.3fms slot_prepare=%llu/%.3fms "
				"slot_prepare_cold=%llu slot_prepare_cached=%llu "
				"slot_repatch=%llu/%.3fms slot_set=%llu/%.3fms "
				"slot_select=%llu/%.3fms "
				"fused_slot_select=%llu/%.3fms "
				"chain=%llu/%.3fms chain_jobs=%llu chain_rows=%llu "
				"pta_commands=%llu\n",
				(unsigned long long)profile.prepare_calls,
				(double)profile.prepare_ticks / ticks_per_ms,
				(unsigned long long)profile.reprepare_calls,
				(double)profile.reprepare_ticks / ticks_per_ms,
				(unsigned long long)profile.activate_calls,
				(double)profile.activate_ticks / ticks_per_ms,
				(unsigned long long)profile.run_calls,
				(double)profile.run_ticks / ticks_per_ms,
				(unsigned long long)profile.poll_calls,
				(double)profile.poll_ticks / ticks_per_ms,
				(unsigned long long)profile.close_calls,
				(double)profile.close_ticks / ticks_per_ms,
				(unsigned long long)profile.weight_remap_calls,
				(double)profile.weight_remap_ticks / ticks_per_ms,
				(unsigned long long)profile.slot_prepare_calls,
				(double)profile.slot_prepare_ticks / ticks_per_ms,
				(unsigned long long)profile.slot_prepare_cold_calls,
				(unsigned long long)profile.slot_prepare_cached_calls,
				(unsigned long long)profile.slot_repatch_calls,
				(double)profile.slot_repatch_ticks / ticks_per_ms,
				(unsigned long long)profile.slot_set_calls,
				(double)profile.slot_set_ticks / ticks_per_ms,
				(unsigned long long)profile.slot_select_calls,
				(double)profile.slot_select_ticks / ticks_per_ms,
				(unsigned long long)profile.fused_slot_select_calls,
				(double)profile.fused_slot_select_ticks /
					ticks_per_ms,
				(unsigned long long)profile.chain_calls,
				(double)profile.chain_ticks / ticks_per_ms,
				(unsigned long long)profile.chain_jobs,
				(unsigned long long)profile.chain_rows,
				(unsigned long long)(profile.slot_set_calls +
						 profile.slot_select_calls +
						 profile.chain_calls));
		} else {
			fprintf(stderr,
				"LLM-TZ: TNB core profile unavailable: 0x%x origin=0x%x\n",
				res, origin);
		}
    }
    g_tnb_weight_register_ns = 0;
    g_tnb_import_calls = 0;
    g_tnb_import_ns = 0;
    g_tnb_matmul_calls = 0;
    g_tnb_matmul_ns = 0;
    g_tnb_ffn_calls = 0;
    g_tnb_ffn_ns = 0;
    g_tnb_recover_calls = 0;
    g_tnb_recover_ns = 0;
    g_tnb_export_calls = 0;
    g_tnb_export_ns = 0;
    g_tnb_destroy_calls = 0;
    g_tnb_destroy_ns = 0;
    g_tnb_chain_begin_calls = 0;
    g_tnb_chain_continue_calls = 0;
    g_tnb_chain_end_calls = 0;
}

static void print_profile_summary(void)
{
    if (!llm_tz_profile_enabled()) {
        return;
    }
    if (g_profile_restore_swiglu_calls) {
        fprintf(stderr,
                "LLM_TZ_PROFILE\trestore_swiglu_calls=%llu\trestore_swiglu_total_ms=%.3f\trestore_swiglu_avg_us=%.3f\n",
                (unsigned long long)g_profile_restore_swiglu_calls,
                (double)g_profile_restore_swiglu_ns / 1000000.0,
                (double)g_profile_restore_swiglu_ns / (double)g_profile_restore_swiglu_calls / 1000.0);
    }
    if (g_profile_restore_down_calls) {
        fprintf(stderr,
                "LLM_TZ_PROFILE\trestore_down_calls=%llu\trestore_down_total_ms=%.3f\trestore_down_avg_us=%.3f\n",
                (unsigned long long)g_profile_restore_down_calls,
                (double)g_profile_restore_down_ns / 1000000.0,
                (double)g_profile_restore_down_ns / (double)g_profile_restore_down_calls / 1000.0);
    }
    if (g_profile_orthmix_calls || g_profile_orthmix_failures) {
        fprintf(stderr,
                "LLM_TZ_PROFILE\torthmix_calls=%llu\torthmix_failures=%llu\torthmix_rows=%llu\torthmix_total_ms=%.3f\torthmix_avg_us=%.3f\torthmix_block0_calls=%llu\torthmix_block13_calls=%llu\torthmix_block27_calls=%llu\n",
                (unsigned long long)g_profile_orthmix_calls,
                (unsigned long long)g_profile_orthmix_failures,
                (unsigned long long)g_profile_orthmix_rows,
                (double)g_profile_orthmix_ns / 1000000.0,
                g_profile_orthmix_calls ?
                    (double)g_profile_orthmix_ns / (double)g_profile_orthmix_calls / 1000.0 : 0.0,
                (unsigned long long)g_profile_orthmix_block_calls[0],
                (unsigned long long)g_profile_orthmix_block_calls[1],
                (unsigned long long)g_profile_orthmix_block_calls[2]);
    }
}

static void print_ta_profile_summary(void)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    struct llm_tz_ffn_profile profile;

    if (!llm_tz_tnb_layer_profile_requested()) {
        return;
    }
    memset(&profile, 0, sizeof(profile));
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &profile;
    op.params[0].tmpref.size = sizeof(profile);
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_FFN_PROFILE, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM_TZ_PROFILE_TA\tget_profile_failed=0x%x\torigin=0x%x\n", res, origin);
        return;
    }
    if (profile.fm_calls) {
        fprintf(stderr,
                "LLM_TZ_PROFILE_TA\tfm_calls=%llu\tload_shape_ms=%.3f\talloc_tmp_ms=%.3f\tcopy_public_ms=%.3f\txa_ms=%.3f\ttmpb_ms=%.3f\n",
                (unsigned long long)profile.fm_calls,
                (double)profile.fm_load_shape_us / 1000.0,
                (double)profile.fm_alloc_tmp_us / 1000.0,
                (double)profile.fm_copy_public_us / 1000.0,
                (double)profile.fm_xa_us / 1000.0,
                (double)profile.fm_tmpb_us / 1000.0);
    }
    if (profile.swiglu_calls) {
        fprintf(stderr,
                "LLM_TZ_PROFILE_TA\tswiglu_calls=%llu\talloc_ms=%.3f\tsilu_ms=%.3f\n",
                (unsigned long long)profile.swiglu_calls,
                (double)profile.swiglu_alloc_us / 1000.0,
                (double)profile.swiglu_silu_us / 1000.0);
    }
    if (profile.cmd_swiglu_calls || profile.cmd_down_calls) {
        fprintf(stderr,
                "LLM_TZ_PROFILE_TA\tcmd_swiglu_calls=%llu\tcmd_swiglu_total_ms=%.3f\tcmd_swiglu_read_meta_ms=%.3f\tcmd_down_calls=%llu\tcmd_down_total_ms=%.3f\tcmd_down_read_meta_ms=%.3f\n",
                (unsigned long long)profile.cmd_swiglu_calls,
                (double)profile.cmd_swiglu_total_us / 1000.0,
                (double)profile.cmd_swiglu_read_meta_us / 1000.0,
                (unsigned long long)profile.cmd_down_calls,
                (double)profile.cmd_down_total_us / 1000.0,
                (double)profile.cmd_down_read_meta_us / 1000.0);
    }
    if (profile.tnb_matmul_calls) {
        fprintf(stderr,
                "LLM_TZ_PROFILE_TA\ttnb_matmul_calls=%llu\ttnb_matmul_total_ms=%.3f\ttnb_matmul_quantize_ms=%.3f\ttnb_matmul_child_calls=%llu\ttnb_matmul_child_ms=%.3f\n",
                (unsigned long long)profile.tnb_matmul_calls,
                (double)profile.tnb_matmul_total_us / 1000.0,
                (double)profile.tnb_matmul_quantize_us / 1000.0,
                (unsigned long long)profile.tnb_matmul_child_calls,
                (double)profile.tnb_matmul_child_us / 1000.0);
    }
    if (profile.generic_calls) fprintf(stderr, "LLM_TZ_PROFILE_GENERIC calls=%llu total_us=%llu meta_us=%llu begin_us=%llu step_us=%llu quant_us=%llu swiglu_us=%llu down_us=%llu end_us=%llu\n",
        (unsigned long long)profile.generic_calls,
        (unsigned long long)profile.generic_total_us,
        (unsigned long long)profile.generic_meta_us,
        (unsigned long long)profile.generic_begin_us,
        (unsigned long long)profile.generic_step_us,
        (unsigned long long)profile.generic_quant_us,
        (unsigned long long)profile.generic_swiglu_us,
        (unsigned long long)profile.generic_down_us,
        (unsigned long long)profile.generic_end_us);
    if (profile.generic_calls) fprintf(stderr, "LLM_TZ_PROFILE_MEMORY xy_alloc_us=%llu chunk_alloc_us=%llu xy_wipe_us=%llu chunk_wipe_us=%llu dequant_us=%llu chunk_calls=%llu xy_bytes=%llu chunk_bytes=%llu\n",
        (unsigned long long)profile.generic_xy_alloc_us,
        (unsigned long long)profile.generic_chunk_alloc_us,
        (unsigned long long)profile.generic_xy_wipe_us,
        (unsigned long long)profile.generic_chunk_wipe_us,
        (unsigned long long)profile.generic_dequant_us,
        (unsigned long long)profile.generic_chunk_calls,
        (unsigned long long)profile.generic_xy_bytes,
        (unsigned long long)profile.generic_chunk_bytes);
    if (profile.tnb_direct_ffn_calls) {
        uint64_t accounted_us = profile.tnb_direct_slot_set_us +
            profile.tnb_direct_gate_up_prep_us +
            profile.tnb_direct_gate_up_us +
            profile.tnb_direct_swiglu_us +
            profile.tnb_direct_down_prep_us +
            profile.tnb_direct_down_us +
            profile.tnb_direct_restore_down_us;
        uint64_t other_us = profile.tnb_direct_ffn_total_us > accounted_us ?
            profile.tnb_direct_ffn_total_us - accounted_us : 0;

        fprintf(stderr,
                "LLM_TZ_PROFILE_TA\ttnb_direct_ffn_calls=%llu\ttnb_direct_ffn_total_ms=%.3f\ttnb_direct_projection_calls=%llu\n",
                (unsigned long long)profile.tnb_direct_ffn_calls,
                (double)profile.tnb_direct_ffn_total_us / 1000.0,
                (unsigned long long)profile.tnb_direct_projection_calls);
        fprintf(stderr,
                "LLM_TZ_PROFILE_TA\ttnb_direct_slot_set_ms=%.3f\t"
                "tnb_direct_gate_up_prep_ms=%.3f\t"
                "tnb_direct_gate_up_ms=%.3f\t"
                "tnb_direct_swiglu_ms=%.3f\t"
                "tnb_direct_down_prep_ms=%.3f\t"
                "tnb_direct_down_ms=%.3f\t"
                "tnb_direct_restore_down_ms=%.3f\t"
                "tnb_direct_other_ms=%.3f\n",
                (double)profile.tnb_direct_slot_set_us / 1000.0,
                (double)profile.tnb_direct_gate_up_prep_us / 1000.0,
                (double)profile.tnb_direct_gate_up_us / 1000.0,
                (double)profile.tnb_direct_swiglu_us / 1000.0,
                (double)profile.tnb_direct_down_prep_us / 1000.0,
                (double)profile.tnb_direct_down_us / 1000.0,
                (double)profile.tnb_direct_restore_down_us / 1000.0,
                (double)other_us / 1000.0);
    }
}

static int prepare_orthmix_session_snapshot(void)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;

    if (!(g_mode & LLM_TZ_MODE_ACT_ORTHMIX)) {
        return 0;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_PREPARE_ACT_ORTHMIX_SESSION,
                             &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr,
                "LLM-TZ: failed to prepare authenticated group_orthogonal_mix Session Meta: 0x%x origin=0x%x\n",
                res, origin);
        return -1;
    }
    fprintf(stderr,
            "LLM-TZ: pinned authenticated group_orthogonal_mix Meta to this Session\n");
    return 0;
}

static int preload_ffn_fm_shapes(void)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_PRELOAD_FFN_FM_SHAPES, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: preload FFN FM shapes failed: 0x%x origin=0x%x\n", res, origin);
        return -1;
    }
    return 0;
}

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
    const char *p = json;
    const char *after;
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    while ((p = strstr(p, pattern)) != NULL) {
        after = p + strlen(pattern);
        while (isspace((unsigned char)*after)) {
            after++;
        }
        if (*after == ':') {
            return p;
        }
        p = after;
    }
    return NULL;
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

static int json_get_bool(const char *json, const char *key, int *out)
{
    const char *p = find_json_key(json, key);
    if (!p || !out || !(p = strchr(p, ':'))) {
        return -1;
    }
    p++;
    while (isspace((unsigned char)*p)) {
        p++;
    }
    if (strncmp(p, "true", 4) == 0) {
        *out = 1;
        return 0;
    }
    if (strncmp(p, "false", 5) == 0) {
        *out = 0;
        return 0;
    }
    return -1;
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

static int load_policy_binding_json(const char *path)
{
    char *json = read_text_file(path);
    char public_model_sha[LLM_TZ_SHA256_SIZE * 2 + 1];
    char runtime_meta_sha[LLM_TZ_SHA256_SIZE * 2 + 1];
    char policy_binding[LLM_TZ_SHA256_SIZE * 2 + 1];

    if (!json) {
        return -1;
    }
    memset(&g_policy_binding, 0, sizeof(g_policy_binding));
    g_policy_binding.version = 1;
    if (json_get_string(json, "policy_id", g_policy_binding.policy_id, sizeof(g_policy_binding.policy_id)) != 0 ||
        json_get_string(json, "public_model_sha256", public_model_sha, sizeof(public_model_sha)) != 0 ||
        json_get_string(json, "runtime_meta_sha256", runtime_meta_sha, sizeof(runtime_meta_sha)) != 0 ||
        parse_sha256_hex(public_model_sha, g_policy_binding.public_model_sha256) != 0 ||
        parse_sha256_hex(runtime_meta_sha, g_policy_binding.runtime_meta_sha256) != 0) {
        fprintf(stderr, "LLM-TZ: failed to parse policy binding JSON: %s\n", path);
        free(json);
        return -1;
    }
    /* policy_binding is required by v2 orthmix Meta and optional for legacy modes. */
    if (json_get_string(json, "policy_binding", policy_binding, sizeof(policy_binding)) == 0) {
        if (parse_sha256_hex(policy_binding, g_policy_id_binding) != 0) {
            free(json);
            return -1;
        }
    }
    free(json);
    g_have_policy_binding = 1;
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
        fprintf(stderr, "LLM-TZ: failed to read 32-byte runner auth key: %s\n", LLM_TZ_RUNNER_AUTH_KEY_PATH);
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

static void close_rknpu_fd(void)
{
    if (g_rknpu_fd >= 0) {
        if (close_rknpu_session() != 0) {
            fprintf(stderr, "LLM-TZ: RKNPU session close failed during cleanup\n");
        }
        close(g_rknpu_fd);
        g_rknpu_fd = -1;
    }
    memset(g_rknpu_session_id, 0, sizeof(g_rknpu_session_id));
}

static int control_rknpu_session(unsigned long request, const char *name, uint32_t flags)
{
    struct rknpu_llm_tz_session_control control;

    if (g_rknpu_fd < 0) {
        fprintf(stderr, "LLM-TZ: RKNPU %s requested without active fd\n", name);
        return -1;
    }

    memset(&control, 0, sizeof(control));
    control.version = LLM_TZ_RKNPU_UAPI_VERSION;
    control.flags = flags;
    memcpy(control.driver_session_id, g_rknpu_session_id,
           sizeof(control.driver_session_id));
    if (ioctl(g_rknpu_fd, request, &control) != 0) {
        fprintf(stderr, "LLM-TZ: RKNPU %s failed: %s\n", name, strerror(errno));
        return -1;
    }
    return 0;
}

static int activate_rknpu_session(void)
{
    return control_rknpu_session(DRM_IOCTL_RKNPU_LLM_TZ_ACTIVATE_SESSION,
                                 "ACTIVATE_SESSION", 0);
}

static int close_rknpu_session(void)
{
    if (g_rknpu_fatal || g_tnb_test_released)
        return 0;
    return control_rknpu_session(DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                                 "CLOSE_SESSION", 0);
}

static int open_rknpu_session(void)
{
    DIR *dir;
    struct dirent *ent;
    char path[128];

    dir = opendir("/dev/dri");
    if (!dir) {
        perror("/dev/dri");
        return -1;
    }

    while ((ent = readdir(dir)) != NULL) {
        struct rknpu_llm_tz_prepare_session prepare;
        int fd;

        if (strncmp(ent->d_name, "renderD", 7) != 0) {
            continue;
        }
        if (strlen(ent->d_name) + strlen("/dev/dri/") >= sizeof(path)) {
            continue;
        }
        snprintf(path, sizeof(path), "/dev/dri/%s", ent->d_name);
        fd = open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            continue;
        }

        memset(&prepare, 0, sizeof(prepare));
        prepare.version = LLM_TZ_RKNPU_UAPI_VERSION;
        if (ioctl(fd, DRM_IOCTL_RKNPU_LLM_TZ_PREPARE_SESSION, &prepare) != 0) {
            int saved_errno = errno;
            close(fd);
            if (saved_errno == ENOTTY) {
                continue;
            }
            fprintf(stderr, "LLM-TZ: RKNPU PREPARE_SESSION failed on %s: %s\n",
                    path, strerror(saved_errno));
            closedir(dir);
            return -1;
        }

        memcpy(g_rknpu_session_id, prepare.driver_session_id,
               sizeof(g_rknpu_session_id));
        g_rknpu_fd = fd;
        g_rknpu_fatal = 0;
        fprintf(stderr, "LLM-TZ: RKNPU session prepared on %s\n", path);
        closedir(dir);
        return 0;
    }

    closedir(dir);
    fprintf(stderr, "LLM-TZ: no RKNPU render node accepted PREPARE_SESSION\n");
    return -1;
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

static int load_orthmix_runtime_meta_json(const char *path, uint64_t expected_version,
                                          const char *expected_mode, int hybrid)
{
    static const uint32_t expected_blocks[3] = { 0, 13, 27 };
    char *json = read_text_file(path);
    const char *cursor;
    uint64_t value;
    char mode[32];
    char public_model_sha[LLM_TZ_SHA256_SIZE * 2 + 1];
    char policy_binding[LLM_TZ_SHA256_SIZE * 2 + 1];
    uint8_t parsed_hash[LLM_TZ_SHA256_SIZE];
    const char *protected_linear;
    const char *factor_multiplexing;
    int protected_linear_enabled;
    int factor_multiplexing_enabled;

    if (!json || json_get_u64(json, "version", &value) != 0 || value != expected_version ||
        json_get_string(json, "mode", mode, sizeof(mode)) != 0 ||
        strcmp(mode, expected_mode) != 0 ||
        !strstr(json, "\"activation_group_permutations\": []") ||
        json_get_string(json, "public_model_sha256", public_model_sha, sizeof(public_model_sha)) != 0 ||
        json_get_string(json, "policy_binding", policy_binding, sizeof(policy_binding)) != 0 ||
        parse_sha256_hex(public_model_sha, parsed_hash) != 0 ||
        memcmp(parsed_hash, g_policy_binding.public_model_sha256, sizeof(parsed_hash)) != 0 ||
        parse_sha256_hex(policy_binding, parsed_hash) != 0 ||
        memcmp(parsed_hash, g_policy_id_binding, sizeof(parsed_hash)) != 0 ||
        !find_json_key(json, "activation_group_orthogonal_mixes")) goto fail;
    protected_linear = find_json_key(json, "protected_linear");
    factor_multiplexing = find_json_key(json, "factor_multiplexing");
    if (!protected_linear || !factor_multiplexing ||
        json_get_bool(protected_linear, "enabled", &protected_linear_enabled) != 0 ||
        json_get_bool(factor_multiplexing, "enabled", &factor_multiplexing_enabled) != 0 ||
        (!hybrid && (!strstr(json, "\"protected_linear_blocks\": []") ||
                     protected_linear_enabled || factor_multiplexing_enabled)) ||
        (hybrid && (!protected_linear_enabled ||
                    !find_json_key(json, "protected_linear_blocks")))) goto fail;
    memset(g_act_orthmix, 0, sizeof(g_act_orthmix));
    g_act_orthmix_n_blocks = 0;
    cursor = find_json_key(json, "activation_group_orthogonal_mixes");
    while ((cursor = find_json_key(cursor, "block_index")) != NULL) {
        struct llm_tz_act_orthmix_meta *meta;
        char tensor[LLM_TZ_TENSOR_NAME_MAX], entry_mode[32], semantics[32];
        char entry_hash[LLM_TZ_SHA256_SIZE * 2 + 1];
        if (g_act_orthmix_n_blocks >= 3 || json_get_u64(cursor, "block_index", &value) != 0 ||
            (uint32_t)value != expected_blocks[g_act_orthmix_n_blocks]) goto fail;
        meta = &g_act_orthmix[g_act_orthmix_n_blocks];
        meta->version = LLM_TZ_ACT_ORTHMIX_META_VERSION;
        meta->block_index = (uint32_t)value;
        meta->location_id = LLM_TZ_ACT_ORTHMIX_LOCATION_ATTN_OUT_BEFORE_WO;
        meta->mode = LLM_TZ_ACT_ORTHMIX_MODE_GROUP_ORTHOGONAL_MIX;
        meta->rotation_dtype = LLM_TZ_ACT_ORTHMIX_ROTATION_DTYPE_FP32;
        meta->matrix_layout = LLM_TZ_ACT_ORTHMIX_MATRIX_LAYOUT_ROW_MAJOR;
        if (json_get_string(cursor, "weight_tensor", tensor, sizeof(tensor)) != 0 ||
            json_get_string(cursor, "mode", entry_mode, sizeof(entry_mode)) != 0 ||
            json_get_string(cursor, "permutation_semantics", semantics, sizeof(semantics)) != 0 ||
            json_get_string(cursor, "secret_bundle_sha256", entry_hash, sizeof(entry_hash)) != 0 ||
            strcmp(entry_mode, "group_orthogonal_mix") || strcmp(semantics, "perm[dst]=src") ||
            json_get_u64(cursor, "channels", &value) != 0) goto fail;
        meta->channels = (uint32_t)value;
        if (json_get_u64(cursor, "group_size", &value) != 0) goto fail;
        meta->group_size = (uint32_t)value;
        if (json_get_u64(cursor, "n_groups", &value) != 0 ||
            !orthmix_profile_supported(meta->channels, meta->group_size, value) ||
            parse_sha256_hex(entry_hash, meta->bundle_sha256) != 0) goto fail;
        meta->n_groups = (uint32_t)value;
        meta->bundle_size_bytes = orthmix_expected_bundle_size(meta->n_groups, meta->group_size);
        snprintf(meta->weight_tensor, sizeof(meta->weight_tensor), "blk.%u.attn_output.weight", meta->block_index);
        if (strcmp(tensor, meta->weight_tensor)) goto fail;
        memcpy(meta->model_hash, g_policy_binding.public_model_sha256, sizeof(meta->model_hash));
        memcpy(meta->policy_binding, g_policy_id_binding, sizeof(meta->policy_binding));
        memcpy(meta->runtime_meta_sha256, g_policy_binding.runtime_meta_sha256,
               sizeof(meta->runtime_meta_sha256));
        g_act_orthmix_n_blocks++; cursor++;
    }
    if (g_act_orthmix_n_blocks != 3) goto fail;
    free(json); return 0;
fail:
    fprintf(stderr, "LLM-TZ: failed to parse group_orthogonal_mix Runtime Meta: %s\n", path);
    free(json); return -1;
}

static int load_ffn_runtime_meta_json(const char *path, uint64_t expected_version)
{
    char *json = read_text_file(path);
    uint64_t value;
    uint32_t rank;
    const char *cursor;
    const char *stop;

    if (!json) {
        return -1;
    }
    if (json_get_u64(json, "version", &value) != 0) {
        goto fail;
    }
    if (value != expected_version) {
        goto fail;
    }
    rank = json_get_u64(json, "rank", &value) == 0 ? (uint32_t)value : 0;
    char scheme[64] = {0};
    json_get_string(json, "scheme", scheme, sizeof(scheme));
    const int original = strcmp(scheme, "original_tnb") == 0;
    if (original && rank != 0)
        goto fail;

    memset(g_ffn_blocks, 0, sizeof(g_ffn_blocks));
    g_ffn_n_blocks = 0;
    memset(g_act_perms, 0, sizeof(g_act_perms));
    g_act_n_perms = 0;
    memset(g_act_group_perms, 0, sizeof(g_act_group_perms));
    g_act_group_n_perms = 0;

    cursor = find_json_key(json, "protected_linear_blocks");
    stop = find_json_key(json, "activation_permutations");
    if (!stop || (find_json_key(json, "activation_group_permutations") &&
                  find_json_key(json, "activation_group_permutations") < stop)) {
        stop = find_json_key(json, "activation_group_permutations");
    }
    if (!stop || (find_json_key(json, "activation_group_orthogonal_mixes") &&
                  find_json_key(json, "activation_group_orthogonal_mixes") < stop)) {
        stop = find_json_key(json, "activation_group_orthogonal_mixes");
    }
    if (cursor) {
    while ((cursor = find_json_key(cursor, "block_index")) != NULL) {
        uint32_t block_index;
        struct llm_tz_ffn_meta *meta;

        if (stop && cursor > stop) {
            break;
        }
        if ((!rank && !original) ||
            g_ffn_n_blocks >= LLM_TZ_MAX_FFN_BLOCKS ||
            json_get_u64(cursor, "block_index", &value) != 0) {
            goto fail;
        }
        block_index = (uint32_t)value;
        if (block_index >= LLM_TZ_MAX_FFN_BLOCKS) {
            goto fail;
        }
        for (uint32_t prev = 0; prev < g_ffn_n_blocks; ++prev) {
            if (g_ffn_blocks[prev].block_index == block_index) {
                goto fail;
            }
        }

        meta = &g_ffn_blocks[g_ffn_n_blocks];
        meta->version = LLM_TZ_FFN_META_VERSION;
        meta->block_index = block_index;
        meta->rank = rank;
        if (json_get_string(cursor, "swiglu_node", meta->swiglu_node, sizeof(meta->swiglu_node)) != 0) {
            goto fail;
        }

        for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
            char tensor_name[LLM_TZ_TENSOR_NAME_MAX];
            const char *p;
            struct llm_tz_ffn_tensor_meta *tm = &meta->tensors[i];
            snprintf(tensor_name, sizeof(tensor_name), "blk.%u.ffn_%s.weight", block_index,
                     i == 0 ? "gate" : (i == 1 ? "up" : "down"));
            p = strstr(cursor, tensor_name);
            if (!p) {
                goto fail;
            }
            snprintf(tm->tensor_name, sizeof(tm->tensor_name), "%s", tensor_name);
            if (json_get_u64(p, "k", &value) != 0) {
                goto fail;
            }
            tm->k = (uint32_t)value;
            if (json_get_u64(p, "n", &value) != 0) {
                goto fail;
            }
            tm->n = (uint32_t)value;
            tm->rank = rank;
            if (original)
                tm->factor_mode = LLM_TZ_FFN_FACTOR_MODE_ORIGINAL;
        }
        g_ffn_n_blocks++;
        cursor++;
    }
    }

    cursor = find_json_key(json, "activation_permutations");
    stop = find_json_key(json, "activation_group_permutations");
    if (!stop || (find_json_key(json, "activation_group_orthogonal_mixes") &&
                  find_json_key(json, "activation_group_orthogonal_mixes") < stop)) {
        stop = find_json_key(json, "activation_group_orthogonal_mixes");
    }
    if (cursor) {
        while ((cursor = find_json_key(cursor, "block_index")) != NULL) {
            struct llm_tz_act_perm_meta *meta;
            char location[64];
            char mode[32];

            if ((stop && cursor > stop) ||
                g_act_n_perms >= LLM_TZ_MAX_ACT_PERM_BLOCKS ||
                json_get_u64(cursor, "block_index", &value) != 0) {
                goto fail;
            }
            meta = &g_act_perms[g_act_n_perms];
            memset(meta, 0, sizeof(*meta));
            meta->version = LLM_TZ_ACT_PERM_META_VERSION;
            meta->block_index = (uint32_t)value;
            if (meta->block_index != 0) {
                goto fail;
            }
            if (json_get_string(cursor, "location", location, sizeof(location)) != 0 ||
                strcmp(location, "attn_output_before_wo") != 0) {
                goto fail;
            }
            meta->location_id = LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
            if (json_get_u64(cursor, "channels", &value) != 0) {
                goto fail;
            }
            meta->channels = (uint32_t)value;
            if (json_get_u64(cursor, "max_runtime_tokens", &value) != 0) {
                goto fail;
            }
            meta->max_runtime_tokens = (uint32_t)value;
            if (json_get_string(cursor, "mode", mode, sizeof(mode)) != 0 ||
                strcmp(mode, "random") != 0) {
                goto fail;
            }
            meta->mode = LLM_TZ_ACT_PERM_MODE_RANDOM;
            if (meta->channels != 2048 || meta->max_runtime_tokens != 64) {
                goto fail;
            }
            meta->data_size_bytes = act_perm_expected_size(meta->channels);
            g_act_n_perms++;
            cursor++;
        }
    }

    cursor = find_json_key(json, "activation_group_permutations");
    stop = find_json_key(json, "activation_group_orthogonal_mixes");
    if (cursor) {
        while ((cursor = find_json_key(cursor, "block_index")) != NULL) {
            struct llm_tz_act_group_perm_meta *meta;
            char expected_tensor[LLM_TZ_TENSOR_NAME_MAX];
            char location[64];
            char mode[32];
            char axis[32];
            char weight_transform[64];
            char runtime_transform[64];

            if (stop && cursor > stop) {
                break;
            }
            if (g_act_group_n_perms >= LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS ||
                json_get_u64(cursor, "block_index", &value) != 0) {
                goto fail;
            }
            meta = &g_act_group_perms[g_act_group_n_perms];
            memset(meta, 0, sizeof(*meta));
            meta->version = LLM_TZ_ACT_GROUP_PERM_META_VERSION;
            meta->block_index = (uint32_t)value;
            if (meta->block_index >= LLM_TZ_MAX_ACT_GROUP_PERM_BLOCKS) {
                goto fail;
            }
            for (uint32_t prev = 0; prev < g_act_group_n_perms; ++prev) {
                if (g_act_group_perms[prev].block_index == meta->block_index) {
                    goto fail;
                }
            }
            snprintf(expected_tensor, sizeof(expected_tensor), "blk.%u.attn_output.weight", meta->block_index);
            if (json_get_string(cursor, "location", location, sizeof(location)) != 0 ||
                strcmp(location, "attn_output_before_wo") != 0) {
                goto fail;
            }
            meta->location_id = LLM_TZ_ACT_GROUP_PERM_LOCATION_ATTN_OUT_BEFORE_WO;
            if (json_get_string(cursor, "weight_tensor", meta->weight_tensor, sizeof(meta->weight_tensor)) != 0 ||
                strcmp(meta->weight_tensor, expected_tensor) != 0) {
                goto fail;
            }
            if (json_get_string(cursor, "axis", axis, sizeof(axis)) != 0 ||
                strcmp(axis, "channel_group") != 0) {
                goto fail;
            }
            if (json_get_u64(cursor, "channels", &value) != 0) {
                goto fail;
            }
            meta->channels = (uint32_t)value;
            if (json_get_u64(cursor, "group_size", &value) != 0) {
                goto fail;
            }
            meta->group_size = (uint32_t)value;
            if (json_get_u64(cursor, "n_groups", &value) != 0) {
                goto fail;
            }
            meta->n_groups = (uint32_t)value;
            if (json_get_u64(cursor, "max_runtime_tokens", &value) != 0) {
                goto fail;
            }
            meta->max_runtime_tokens = (uint32_t)value;
            if (json_get_string(cursor, "mode", mode, sizeof(mode)) != 0 ||
                strcmp(mode, "random") != 0) {
                goto fail;
            }
            meta->mode = LLM_TZ_ACT_GROUP_PERM_MODE_RANDOM;
            if (json_get_string(cursor, "weight_transform", weight_transform, sizeof(weight_transform)) != 0 ||
                strcmp(weight_transform, "input_group_inverse_permutation") != 0) {
                goto fail;
            }
            if (json_get_string(cursor, "runtime_transform", runtime_transform, sizeof(runtime_transform)) != 0 ||
                strcmp(runtime_transform, "tee_forward_group_permutation") != 0) {
                goto fail;
            }
            if (meta->group_size != 32 ||
                meta->channels % meta->group_size != 0 ||
                meta->n_groups != meta->channels / meta->group_size) {
                goto fail;
            }
            meta->data_size_bytes = act_group_perm_expected_size(meta->n_groups);
            g_act_group_n_perms++;
            cursor++;
        }
    }

    if (g_ffn_n_blocks == 0 && g_act_n_perms == 0 && g_act_group_n_perms == 0) {
        goto fail;
    }
    free(json);
    return 0;

fail:
    fprintf(stderr, "LLM-TZ: failed to parse protected-linear runtime meta JSON: %s\n", path);
    free(json);
    return -1;
}

static void close_session(void)
{
    if (g_state == 1) {
        TEEC_Operation op;
        TEEC_Result res;
        uint32_t origin = 0;

        print_profile_summary();
        print_ta_profile_summary();
        print_tnb_timings();
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE, TEEC_NONE, TEEC_NONE);
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_CLOSE_POLICY_SESSION, &op, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: policy session close failed: 0x%x origin=0x%x\n", res, origin);
        }
        TEEC_CloseSession(&g_sess);
        release_tnb_registered_weights();
        if (llm_tz_profile_enabled()) g_profile_teec_session_close_calls++;
        TEEC_FinalizeContext(&g_ctx);
        close_rknpu_fd();
        g_state = -1;
        if (llm_tz_profile_enabled()) {
            fprintf(stderr, "LLM_TZ_PROFILE\tteec_session_open=%llu\tteec_session_close=%llu\n",
                    (unsigned long long)g_profile_teec_session_open_calls,
                    (unsigned long long)g_profile_teec_session_close_calls);
        }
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
    const char *policy_path;
    TEEC_UUID uuid = TA_LLM_TZ_UUID;
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    struct llm_tz_layer_meta ta_meta;
    struct llm_tz_ffn_meta ta_ffn_meta;
    struct llm_tz_act_group_perm_meta ta_group_perm_meta;
    struct llm_tz_runner_auth_key auth_key;
    struct llm_tz_policy_session_challenge policy_challenge;
    struct llm_tz_policy_session_finish policy_finish;
    uint64_t version = 0;
    char runtime_mode[32] = { 0 };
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
    (void)json_get_string(json, "mode", runtime_mode, sizeof(runtime_mode));
    free(json);

    policy_path = getenv("LLM_TZ_POLICY");
    if (!policy_path || policy_path[0] == '\0' ||
        load_policy_binding_json(policy_path) != 0) {
        fprintf(stderr, "LLM-TZ: LLM_TZ_POLICY is required for protected runtime\n");
        g_state = -1;
        return -1;
    }

    if (version == LLM_TZ_META_VERSION) {
        if (load_meta_json(path, &g_meta) != 0) {
            g_state = -1;
            return -1;
        }
        g_mode = LLM_TZ_MODE_LAYER;
    } else if (version == LLM_TZ_FFN_META_VERSION && strcmp(runtime_mode, "group_orthogonal_mix") == 0) {
        if (load_orthmix_runtime_meta_json(path, LLM_TZ_FFN_META_VERSION,
                                           "group_orthogonal_mix", 0) != 0) {
            g_state = -1;
            return -1;
        }
        g_mode = LLM_TZ_MODE_ACT_ORTHMIX;
    } else if (version == LLM_TZ_FFN_META_VERSION) {
        if (load_ffn_runtime_meta_json(path, LLM_TZ_FFN_META_VERSION) != 0) {
            g_state = -1;
            return -1;
        }
        g_mode = 0;
        if (g_ffn_n_blocks > 0) {
            g_mode |= LLM_TZ_MODE_FFN;
        }
        if (g_act_n_perms > 0) {
            g_mode |= LLM_TZ_MODE_ACT_PERM;
        }
        if (g_act_group_n_perms > 0) {
            g_mode |= LLM_TZ_MODE_ACT_GROUP_PERM;
        }
    } else if (version == LLM_TZ_HYBRID_META_VERSION &&
               strcmp(runtime_mode, "ffn_and_group_orthogonal_mix") == 0) {
        if (load_ffn_runtime_meta_json(path, LLM_TZ_HYBRID_META_VERSION) != 0 ||
            load_orthmix_runtime_meta_json(path, LLM_TZ_HYBRID_META_VERSION,
                                           "ffn_and_group_orthogonal_mix", 1) != 0 ||
            g_ffn_n_blocks == 0) {
            g_state = -1;
            return -1;
        }
        g_mode = LLM_TZ_MODE_FFN | LLM_TZ_MODE_ACT_ORTHMIX;
        if (g_act_n_perms > 0) {
            g_mode |= LLM_TZ_MODE_ACT_PERM;
        }
        if (g_act_group_n_perms > 0) {
            g_mode |= LLM_TZ_MODE_ACT_GROUP_PERM;
        }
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
    if (llm_tz_profile_enabled()) g_profile_teec_session_open_calls++;

    if (g_have_policy_binding) {
        memset(&auth_key, 0, sizeof(auth_key));
        memset(&policy_challenge, 0, sizeof(policy_challenge));
        memset(&policy_finish, 0, sizeof(policy_finish));
        if (read_runner_auth_key_file(&auth_key) != 0) {
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT,
                                         TEEC_NONE, TEEC_NONE);
        op.params[0].tmpref.buffer = &g_policy_binding;
        op.params[0].tmpref.size = sizeof(g_policy_binding);
        op.params[1].tmpref.buffer = &policy_challenge;
        op.params[1].tmpref.size = sizeof(policy_challenge);
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_BEGIN, &op, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: policy session begin failed: 0x%x origin=0x%x\n", res, origin);
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        if (policy_challenge.version != LLM_TZ_RUNNER_AUTH_VERSION ||
            policy_challenge.key_id != LLM_TZ_RUNNER_AUTH_KEY_ID ||
            strcmp(policy_challenge.policy_id, g_policy_binding.policy_id) != 0) {
            fprintf(stderr, "LLM-TZ: policy session challenge does not match requested policy\n");
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        policy_finish.version = LLM_TZ_RUNNER_AUTH_VERSION;
        policy_finish.key_id = LLM_TZ_RUNNER_AUTH_KEY_ID;
        if (compute_policy_auth_mac(&auth_key, &g_policy_binding,
                                    &policy_challenge, policy_finish.mac) != 0) {
            fprintf(stderr, "LLM-TZ: failed to compute policy session MAC\n");
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        memset(&auth_key, 0, sizeof(auth_key));
        memset(&policy_challenge, 0, sizeof(policy_challenge));
        memset(&op, 0, sizeof(op));
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT, TEEC_NONE,
                                         TEEC_NONE, TEEC_NONE);
        op.params[0].tmpref.buffer = &policy_finish;
        op.params[0].tmpref.size = sizeof(policy_finish);
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_OPEN_POLICY_SESSION_FINISH, &op, &origin);
        memset(&policy_finish, 0, sizeof(policy_finish));
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: policy session finish failed: 0x%x origin=0x%x\n", res, origin);
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }

        if (open_rknpu_session() != 0) {
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        if (activate_rknpu_session() != 0) {
            close_rknpu_fd();
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
        fprintf(stderr, "LLM-TZ: RKNPU protected session active\n");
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
            close_rknpu_fd();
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
            close_rknpu_fd();
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
    } else {
        for (uint32_t bi = 0; bi < g_ffn_n_blocks; ++bi) {
            const struct llm_tz_ffn_meta *rt = &g_ffn_blocks[bi];
            memset(&ta_ffn_meta, 0, sizeof(ta_ffn_meta));
            memset(&op, 0, sizeof(op));
            op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
            op.params[0].value.a = rt->block_index;
            op.params[1].tmpref.buffer = &ta_ffn_meta;
            op.params[1].tmpref.size = sizeof(ta_ffn_meta);
            res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_FFN_INFO, &op, &origin);
            if (res != TEEC_SUCCESS) {
                fprintf(stderr, "LLM-TZ: TA protected-linear block %u is not provisioned or unavailable: 0x%x origin=0x%x\n",
                        rt->block_index, res, origin);
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
            if (ta_ffn_meta.block_index != rt->block_index ||
                ta_ffn_meta.rank != rt->rank ||
                strcmp(ta_ffn_meta.swiglu_node, rt->swiglu_node) != 0) {
                fprintf(stderr, "LLM-TZ: runtime protected-linear meta does not match provisioned TA meta\n");
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
            for (uint32_t i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
                if (strcmp(ta_ffn_meta.tensors[i].tensor_name, rt->tensors[i].tensor_name) != 0 ||
                    ta_ffn_meta.tensors[i].k != rt->tensors[i].k ||
                    ta_ffn_meta.tensors[i].n != rt->tensors[i].n ||
                    ta_ffn_meta.tensors[i].rank != rt->rank ||
                    (!rt->rank && ta_ffn_meta.tensors[i].factor_mode !=
                        LLM_TZ_FFN_FACTOR_MODE_ORIGINAL)) {
                    fprintf(stderr, "LLM-TZ: runtime protected-linear tensor meta does not match provisioned TA meta\n");
                    close_rknpu_fd();
                    TEEC_CloseSession(&g_sess);
                    TEEC_FinalizeContext(&g_ctx);
                    g_state = -1;
                    return -1;
                }
            }
        }
        for (uint32_t pi = 0; pi < g_act_n_perms; ++pi) {
            const struct llm_tz_act_perm_meta *rt = &g_act_perms[pi];
            struct llm_tz_act_perm_meta ta_perm_meta;
            memset(&ta_perm_meta, 0, sizeof(ta_perm_meta));
            memset(&op, 0, sizeof(op));
            op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
            op.params[0].value.a = rt->block_index;
            op.params[0].value.b = rt->location_id;
            op.params[1].tmpref.buffer = &ta_perm_meta;
            op.params[1].tmpref.size = sizeof(ta_perm_meta);
            res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_ACT_PERM_INFO, &op, &origin);
            if (res != TEEC_SUCCESS) {
                fprintf(stderr, "LLM-TZ: TA activation permutation block %u location %u is not provisioned or unavailable: 0x%x origin=0x%x\n",
                        rt->block_index, rt->location_id, res, origin);
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
            if (ta_perm_meta.block_index != rt->block_index ||
                ta_perm_meta.location_id != rt->location_id ||
                ta_perm_meta.channels != rt->channels ||
                ta_perm_meta.max_runtime_tokens != rt->max_runtime_tokens ||
                ta_perm_meta.mode != rt->mode ||
                ta_perm_meta.data_size_bytes != rt->data_size_bytes) {
                fprintf(stderr, "LLM-TZ: runtime activation permutation meta does not match provisioned TA meta\n");
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
        }
        for (uint32_t pi = 0; pi < g_act_group_n_perms; ++pi) {
            const struct llm_tz_act_group_perm_meta *rt = &g_act_group_perms[pi];
            memset(&ta_group_perm_meta, 0, sizeof(ta_group_perm_meta));
            memset(&op, 0, sizeof(op));
            op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
            op.params[0].value.a = rt->block_index;
            op.params[0].value.b = rt->location_id;
            op.params[1].tmpref.buffer = &ta_group_perm_meta;
            op.params[1].tmpref.size = sizeof(ta_group_perm_meta);
            res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_ACT_GROUP_PERM_INFO, &op, &origin);
            if (res != TEEC_SUCCESS) {
                fprintf(stderr, "LLM-TZ: TA activation group permutation block %u location %u is not provisioned or unavailable: 0x%x origin=0x%x\n",
                        rt->block_index, rt->location_id, res, origin);
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
            if (ta_group_perm_meta.block_index != rt->block_index ||
                ta_group_perm_meta.location_id != rt->location_id ||
                ta_group_perm_meta.channels != rt->channels ||
                ta_group_perm_meta.group_size != rt->group_size ||
                ta_group_perm_meta.n_groups != rt->n_groups ||
                ta_group_perm_meta.mode != rt->mode ||
                ta_group_perm_meta.data_size_bytes != rt->data_size_bytes ||
                strcmp(ta_group_perm_meta.weight_tensor, rt->weight_tensor) != 0) {
                fprintf(stderr, "LLM-TZ: runtime activation group permutation meta does not match provisioned TA meta\n");
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
        }
        for (uint32_t oi = 0; oi < g_act_orthmix_n_blocks; ++oi) {
            const struct llm_tz_act_orthmix_meta *rt = &g_act_orthmix[oi];
            struct llm_tz_act_orthmix_meta ta_orthmix_meta;
            memset(&ta_orthmix_meta, 0, sizeof(ta_orthmix_meta));
            memset(&op, 0, sizeof(op));
            op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT,
                                             TEEC_NONE, TEEC_NONE);
            op.params[0].value.a = rt->block_index;
            op.params[0].value.b = rt->location_id;
            op.params[1].tmpref.buffer = &ta_orthmix_meta;
            op.params[1].tmpref.size = sizeof(ta_orthmix_meta);
            res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_GET_ACT_ORTHMIX_INFO, &op, &origin);
            if (res != TEEC_SUCCESS || ta_orthmix_meta.generation == 0 ||
                ta_orthmix_meta.block_index != rt->block_index ||
                ta_orthmix_meta.location_id != rt->location_id ||
                ta_orthmix_meta.mode != LLM_TZ_ACT_ORTHMIX_MODE_GROUP_ORTHOGONAL_MIX ||
                ta_orthmix_meta.channels != rt->channels ||
                ta_orthmix_meta.group_size != rt->group_size ||
                ta_orthmix_meta.n_groups != rt->n_groups ||
                strcmp(ta_orthmix_meta.weight_tensor, rt->weight_tensor) != 0 ||
                memcmp(ta_orthmix_meta.bundle_sha256, rt->bundle_sha256, LLM_TZ_SHA256_SIZE) != 0 ||
                memcmp(ta_orthmix_meta.model_hash, g_policy_binding.public_model_sha256, LLM_TZ_SHA256_SIZE) != 0 ||
                memcmp(ta_orthmix_meta.policy_binding, g_policy_id_binding, LLM_TZ_SHA256_SIZE) != 0 ||
                memcmp(ta_orthmix_meta.runtime_meta_sha256, g_policy_binding.runtime_meta_sha256,
                       LLM_TZ_SHA256_SIZE) != 0) {
                fprintf(stderr, "LLM-TZ: TA group_orthogonal_mix meta mismatch for block %u (res=0x%x origin=0x%x)\n",
                        rt->block_index, res, origin);
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
        }
        if ((g_mode & LLM_TZ_MODE_FFN) && g_ffn_n_blocks > 0 && g_ffn_blocks[0].rank) {
            if (preload_ffn_fm_shapes() != 0) {
                close_rknpu_fd();
                TEEC_CloseSession(&g_sess);
                TEEC_FinalizeContext(&g_ctx);
                g_state = -1;
                return -1;
            }
        }
        if (prepare_orthmix_session_snapshot() != 0) {
            close_rknpu_fd();
            TEEC_CloseSession(&g_sess);
            TEEC_FinalizeContext(&g_ctx);
            g_state = -1;
            return -1;
        }
    }

    g_state = 1;
    atexit(close_session);
    if (g_mode == LLM_TZ_MODE_LAYER) {
        fprintf(stderr, "LLM-TZ: enabled protected tensor %s rows=%u cols=%u\n",
                g_meta.tensor_name, g_meta.rows, g_meta.cols);
    } else {
        if (g_mode & LLM_TZ_MODE_ACT_ORTHMIX) {
            fprintf(stderr, "LLM-TZ: enabled group_orthogonal_mix activation restore blocks=0,13,27\n");
        }
        if (g_mode & LLM_TZ_MODE_FFN) {
            fprintf(stderr, g_ffn_blocks[0].rank ?
                    "LLM-TZ: enabled protected-linear low-rank offload blocks=%u rank=%u\n" :
                    "LLM-TZ: original FFN through TNB blocks=%u rank=%u (no restoration)\n",
                    g_ffn_n_blocks, g_ffn_n_blocks > 0 ? g_ffn_blocks[0].rank : 0);
        }
        if (g_act_n_perms > 0) {
            fprintf(stderr, "LLM-TZ: enabled activation channel permutation restore blocks=%u\n", g_act_n_perms);
        }
        if (g_act_group_n_perms > 0) {
            fprintf(stderr, "LLM-TZ: enabled activation group permutation forward blocks=%u\n", g_act_group_n_perms);
        }
        if (g_mode & (LLM_TZ_MODE_FFN | LLM_TZ_MODE_ACT_PERM |
                      LLM_TZ_MODE_ACT_GROUP_PERM | LLM_TZ_MODE_ACT_ORTHMIX)) {
            fprintf(stderr,
                    g_ffn_n_blocks && !g_ffn_blocks[0].rank ?
                    "LLM-TZ: original FFN execution active: RKNPU session active, FFN blocks=%u, group-permutation blocks=%u, orthmix blocks=%u\n" :
                    "LLM-TZ: protection active: TA secret restore gate, RKNPU session active, FFN blocks=%u, group-permutation blocks=%u, orthmix blocks=%u\n",
                    g_ffn_n_blocks, g_act_group_n_perms, g_act_orthmix_n_blocks);
        }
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

int llm_tz_client_tnb_import_f32(const float *input, uint32_t elements,
                                 llm_tz_tensor_handle *handle,
                                 uint32_t *generation)
{
    struct llm_tz_tensor_desc desc;
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint64_t start_ns;

    if (g_state != 1 || !input || !elements || !handle || !generation ||
        (size_t)elements * sizeof(float) > LLM_TZ_SECURE_TENSOR_MAX_BYTES) {
        return -1;
    }
    memset(&desc, 0, sizeof(desc));
    desc.version = LLM_TZ_TENSOR_DESC_VERSION;
    desc.flags = LLM_TZ_TENSOR_FLAG_READ;
    desc.type = LLM_TZ_TENSOR_TYPE_F32;
    desc.dims = 1;
    desc.shape[0] = elements;
    desc.size_bytes = (uint64_t)elements * sizeof(float);
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE);
    op.params[0].tmpref.buffer = &desc;
    op.params[0].tmpref.size = sizeof(desc);
    op.params[1].tmpref.buffer = (void *)(uintptr_t)input;
    op.params[1].tmpref.size = (size_t)desc.size_bytes;
    start_ns = monotonic_ns();
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_TENSOR_IMPORT,
                             &op, &origin);
    g_tnb_import_calls++;
    g_tnb_import_ns += monotonic_ns() - start_ns;
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: TNB F32 import failed: 0x%x origin=0x%x\n",
                res, origin);
        return -1;
    }
    *handle = op.params[2].value.a;
    *generation = op.params[2].value.b;
    return *handle && *generation ? 0 : -1;
}

int llm_tz_client_tnb_abort(void)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;

    if (g_state != 1) {
        return 0;
    }
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_NONE, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_ABORT, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: TNB abort failed: 0x%x origin=0x%x\n",
                res, origin);
        return -1;
    }
    return 0;
}



static int tnb_export_tensor(llm_tz_tensor_handle handle,
                             uint32_t generation,
                             float *output, size_t output_size)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint64_t start_ns;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = handle;
    op.params[0].value.b = generation;
    op.params[1].tmpref.buffer = output;
    op.params[1].tmpref.size = output_size;
    start_ns = monotonic_ns();
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_TENSOR_EXPORT,
                             &op, &origin);
    g_tnb_export_calls++;
    g_tnb_export_ns += monotonic_ns() - start_ns;
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: TNB final export failed: 0x%x origin=0x%x\n",
                res, origin);
        (void)llm_tz_client_tnb_destroy(handle, generation);
        return -1;
    }
    (void)llm_tz_client_tnb_destroy(handle, generation);
    return 0;
}

int llm_tz_client_tnb_ffn(
    uint32_t mode, uint32_t block_index, uint32_t rows,
    llm_tz_tensor_handle input, uint32_t input_generation,
    const void *gate_weight, size_t gate_weight_size,
    const struct llm_tz_tnb_scale_segment *gate_scales,
    uint32_t gate_scale_count,
    const void *up_weight, size_t up_weight_size,
    const struct llm_tz_tnb_scale_segment *up_scales,
    uint32_t up_scale_count,
    const void *down_weight, size_t down_weight_size,
    const struct llm_tz_tnb_scale_segment *down_scales,
    uint32_t down_scale_count,
    float *output, size_t output_size)
{
    const void *weight[LLM_TZ_FFN_TENSOR_COUNT] = {
        gate_weight, up_weight, down_weight,
    };
    const size_t weight_size[LLM_TZ_FFN_TENSOR_COUNT] = {
        gate_weight_size, up_weight_size, down_weight_size,
    };
    struct llm_tz_tnb_ffn_request request = { 0 };
    TEEC_SharedMemory *weight_registered[LLM_TZ_FFN_TENSOR_COUNT] = { 0 };
    TEEC_Operation op;
    TEEC_Result res = TEEC_ERROR_GENERIC;
    uint32_t origin = 0;
    uint64_t start_ns;
    size_t i;
    int cached_weights;
    llm_tz_tensor_handle gate = 0;
    llm_tz_tensor_handle hidden = 0;
    llm_tz_tensor_handle result = 0;
    uint32_t gate_generation = 0;
    uint32_t hidden_generation = 0;
    uint32_t result_generation = 0;
    static int fused_path_logged;
    static int direct_registration_logged;

    if (g_state != 1 || (mode != 1 && mode != 2) ||
        !input || !input_generation || !rows ||
        rows > LLM_TZ_TNB_MAX_BATCH_ROWS || !gate_scales || !up_scales ||
        !down_scales || !gate_scale_count || !up_scale_count ||
        !down_scale_count || gate_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
        up_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS ||
        down_scale_count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS || !output ||
        output_size < (size_t)rows * 2048u * sizeof(float)) {
        return -1;
    }
    cached_weights = mode == 2 && g_tnb_ffn_weight_seeded[block_index] != 0;
    for (i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
        if (!weight[i] || weight_size[i] != 12582912 ||
            ((uintptr_t)weight[i] & (LLM_TZ_TNB_PAGE_SIZE - 1)) != 0) {
            fprintf(stderr,
                    "LLM-TZ: fused FFN weight %zu is not directly registerable\n",
                    i);
            goto out;
        }
        if (!cached_weights)
            res = get_tnb_registered_weight(block_index, i, weight[i],
                                            weight_size[i],
                                            &weight_registered[i]);
        if (!cached_weights && res != TEEC_SUCCESS) {
            fprintf(stderr,
                    "LLM-TZ: FFN window weight %u/%zu registration "
                    "failed: 0x%x\n", block_index, i, res);
            goto out;
        }
    }
    if (!direct_registration_logged) {
        fprintf(stderr,
                "LLM-TZ: TNB direct registered-weight path active (FFN window)\n");
        direct_registration_logged = 1;
    }

    memset(&request, 0, sizeof(request));
    request.version = 1;
    request.profile = llm_tz_tnb_layer_profile_requested() ?
                      LLM_TZ_TNB_PROFILE_TIMING : 0u;
    request.profile |= llm_tz_tnb_residency_profile(block_index);
    request.block_index = block_index;
    request.m = rows;
    request.input = input;
    request.input_generation = input_generation;
    request.gate_scale_count = gate_scale_count;
    request.up_scale_count = up_scale_count;
    request.down_scale_count = down_scale_count;
    memcpy(request.gate_scales, gate_scales,
           (size_t)gate_scale_count * sizeof(request.gate_scales[0]));
    memcpy(request.up_scales, up_scales,
           (size_t)up_scale_count * sizeof(request.up_scales[0]));
    memcpy(request.down_scales, down_scales,
           (size_t)down_scale_count * sizeof(request.down_scales[0]));
    memset(&op, 0, sizeof(op));
    op.paramTypes = mode == 2 && cached_weights ?
        TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INOUT,
                         TEEC_NONE, TEEC_NONE, TEEC_NONE) :
        mode == 2 ? TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INOUT,
                                    TEEC_MEMREF_PARTIAL_INPUT,
                                    TEEC_MEMREF_PARTIAL_INPUT,
                                    TEEC_MEMREF_PARTIAL_INPUT) :
        TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INOUT,
                         TEEC_MEMREF_PARTIAL_INPUT,
                         TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = &request;
    op.params[0].tmpref.size = sizeof(request);
    if (mode == 2) {
        request.stage = LLM_TZ_TNB_FFN_STAGE_FULL;
        for (i = 0; !cached_weights && i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
            op.params[i + 1].memref.parent =
                weight_registered[i];
            op.params[i + 1].memref.size = weight_size[i];
        }
        if (llm_tz_tnb_residency_calibrate(request.profile) != 0 ||
            llm_tz_tnb_residency_notify(request.profile) != 0) {
            fprintf(stderr, "LLM-TZ: residency ready notification failed\n");
            res = TEEC_ERROR_GENERIC;
            goto out;
        }
        start_ns = monotonic_ns();
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_FFN,
                                 &op, &origin);
        g_tnb_ffn_calls++;
        g_tnb_ffn_ns += monotonic_ns() - start_ns;
        if (res != TEEC_SUCCESS || !request.output ||
            !request.output_generation) {
            fprintf(stderr,
                    "LLM-TZ: single-command FFN block=%u failed: "
                    "0x%x origin=0x%x diag=0x%08x detail=0x%08x\n",
                    block_index, res, origin, request.reserved[0],
                    request.reserved[1]);
            res = res == TEEC_SUCCESS ? TEEC_ERROR_GENERIC : res;
            goto out;
        }
        result = request.output;
        result_generation = request.output_generation;
        if ((request.profile & LLM_TZ_TNB_RESIDENCY_TEST) &&
            (request.reserved[0] & 0xffff0000u) ==
                LLM_TZ_TNB_RESIDENCY_RESULT_MAGIC) {
            fprintf(stderr,
                    "LLM_TZ_RESIDENCY stage=%u block=%u probe=completed\n",
                    request.reserved[0] & 0xffu, block_index);
        }
        g_tnb_ffn_weight_seeded[block_index] = 1;
        log_tnb_batch_prompt(rows);
        g_tnb_chain_begin_calls++;
        g_tnb_chain_continue_calls++;
        g_tnb_chain_end_calls++;
        if (!fused_path_logged) {
            fprintf(stderr,
                    "LLM-TZ: TNB cached slot-select fused into gate/up PTA command active\n");
            fused_path_logged = 1;
        }
        goto out;
    }
    for (i = 0; i < LLM_TZ_FFN_TENSOR_COUNT; ++i) {
        request.stage = (uint32_t)i + 1;
        request.intermediate = i == 1 ? gate : i == 2 ? hidden : 0;
        request.intermediate_generation =
            i == 1 ? gate_generation : i == 2 ? hidden_generation : 0;
        request.output = 0;
        request.output_generation = 0;
        op.params[1].memref.parent = weight_registered[i];
        op.params[1].memref.size = weight_size[i];
        start_ns = monotonic_ns();
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_FFN, &op, &origin);
        g_tnb_ffn_calls++;
        g_tnb_ffn_ns += monotonic_ns() - start_ns;
        if (res != TEEC_SUCCESS || !request.output ||
            !request.output_generation) {
            fprintf(stderr,
                    "LLM-TZ: staged FFN block=%u stage=%zu failed: "
                    "0x%x origin=0x%x\n",
                    block_index, i + 1, res, origin);
            res = res == TEEC_SUCCESS ? TEEC_ERROR_GENERIC : res;
            goto out;
        }
        if (i == 0) {
            gate = request.output;
            gate_generation = request.output_generation;
            g_tnb_chain_begin_calls++;
        } else if (i == 1) {
            hidden = request.output;
            hidden_generation = request.output_generation;
            g_tnb_chain_continue_calls++;
            (void)llm_tz_client_tnb_destroy(gate, gate_generation);
            gate = 0;
            gate_generation = 0;
        } else {
            result = request.output;
            result_generation = request.output_generation;
            g_tnb_chain_end_calls++;
            (void)llm_tz_client_tnb_destroy(hidden, hidden_generation);
            hidden = 0;
            hidden_generation = 0;
        }
    }
    if (!fused_path_logged) {
        fprintf(stderr, "LLM-TZ: TNB staged FFN three-weight window active\n");
        fused_path_logged = 1;
    }

out:
    if (gate && gate_generation)
        (void)llm_tz_client_tnb_destroy(gate, gate_generation);
    if (hidden && hidden_generation)
        (void)llm_tz_client_tnb_destroy(hidden, hidden_generation);
    if (res != TEEC_SUCCESS || !result || !result_generation) {
        if (result && result_generation)
            (void)llm_tz_client_tnb_destroy(result, result_generation);
        (void)llm_tz_client_tnb_abort();
        return -1;
    }
    if (tnb_reset_after_chain_enabled() && reset_rknpu_after_chain() != 0) {
        (void)llm_tz_client_tnb_destroy(result, result_generation);
        (void)llm_tz_client_tnb_abort();
        return -1;
    }
    return tnb_export_tensor(result, result_generation, output, output_size);
}

uint32_t llm_tz_client_tnb_batch_rows(uint32_t block_index, uint32_t total_rows)
{
    const struct llm_tz_ffn_meta *meta = ffn_meta_for_block(block_index);
    if (g_state != 1 || !meta)
        return 0;
    if (!g_tnb_max_rows) {
        struct tnb_ta_caps caps = { 0 };
        TEEC_Operation op = { 0 };
        uint32_t origin = 0;
        op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE, TEEC_NONE);
        op.params[0].tmpref.buffer = &caps;
        op.params[0].tmpref.size = sizeof(caps);
        TEEC_Result res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_GET_CAPS, &op, &origin);
        if (res != TEEC_SUCCESS || !caps.reserved[1] || !caps.reserved[2]) {
            fprintf(stderr, "LLM-TZ: TNB row limits unavailable: 0x%x origin=0x%x\n", res, origin);
            return 0;
        }
        g_tnb_max_rows = caps.reserved[1];
        g_tnb_input_capacity = caps.reserved[2];
    }
    uint32_t rows = llm_tz_tnb_row_limit(meta->tensors[0].k, meta->tensors[0].n,
                                      g_tnb_max_rows < LLM_TZ_TNB_MAX_BATCH_ROWS ?
                                      g_tnb_max_rows : LLM_TZ_TNB_MAX_BATCH_ROWS,
                                      g_tnb_input_capacity);
    if (!rows)
        return 0;
    uint32_t full = total_rows / LLM_TZ_TNB_MAX_BATCH_ROWS;
    uint32_t tail = total_rows % LLM_TZ_TNB_MAX_BATCH_ROWS;
    uint32_t chunks = full * ((LLM_TZ_TNB_MAX_BATCH_ROWS + rows - 1) / rows) +
                      (tail + rows - 1) / rows;
    /* Keep larger host batches when they already use the minimum waves. */
    return chunks == (total_rows + rows - 1) / rows ? LLM_TZ_TNB_MAX_BATCH_ROWS :
           LLM_TZ_TNB_MAX_BATCH_ROWS / rows * rows;
}

int llm_tz_client_tnb_ffn_io(
    uint32_t mode, uint32_t block_index, uint32_t rows,
    const float *input,
    const void *gate_weight, size_t gate_weight_size,
    const struct llm_tz_tnb_scale_segment *gate_scales,
    uint32_t gate_scale_count,
    const void *up_weight, size_t up_weight_size,
    const struct llm_tz_tnb_scale_segment *up_scales,
    uint32_t up_scale_count,
    const void *down_weight, size_t down_weight_size,
    const struct llm_tz_tnb_scale_segment *down_scales,
    uint32_t down_scale_count,
    float *output, size_t output_size)
{
    if (g_tnb_test_released) return -1;

    struct llm_tz_tnb_ffn_call *request = NULL;
    TEEC_SharedMemory *weights[3] = { 0 };
    const void *backing[3] = { gate_weight, up_weight, down_weight };
    const size_t sizes[3] = { gate_weight_size, up_weight_size, down_weight_size };
    TEEC_Operation op = { 0 };
    TEEC_Result res;
    uint32_t origin = 0;
    uint64_t start_ns;
    int trace_fd = -1;
    const char *trace_path = getenv("LLM_TZ_TNB_TRACE_MARKER");
    size_t input_size, scale_size, request_size;
    const struct llm_tz_ffn_meta *meta = ffn_meta_for_block(block_index);
    int rc = -1;
    if (!meta || g_state != 1 || (mode != 1 && mode != 2) ||
        block_index >= LLM_TZ_MAX_FFN_BLOCKS || !rows ||
        rows > LLM_TZ_TNB_MAX_BATCH_ROWS || !input || !gate_weight ||
        gate_weight_size != (size_t)meta->tensors[0].k * meta->tensors[0].n || !gate_scales || !gate_scale_count ||
        !up_weight ||
        up_weight_size != (size_t)meta->tensors[1].k * meta->tensors[1].n || !up_scales || !up_scale_count ||
        !down_weight ||
        down_weight_size != (size_t)meta->tensors[2].k * meta->tensors[2].n || !down_scales || !down_scale_count ||
        !output ||
        output_size < (size_t)rows * meta->tensors[0].k * sizeof(float))
        return -1;

    /* Both historical fused mode selectors now use the same generic route;
     * there is no template dispatch or failure fallback here.
     */
    input_size = (size_t)rows * meta->tensors[0].k * sizeof(float);
    uint64_t scale_count = (uint64_t)gate_scale_count + up_scale_count + down_scale_count;
    if (scale_count > (SIZE_MAX - sizeof(*request) - input_size) / sizeof(*gate_scales))
        return -1;
    scale_size = scale_count * sizeof(*gate_scales);
    request_size = sizeof(*request) + scale_size + input_size;
    const uint64_t prefill_start_ns = rows > 1 && llm_tz_tnb_layer_profile_requested() ?
        monotonic_ns() : 0;
    uint64_t prefill_call_ns = 0;
    request = calloc(1, request_size);
    if (!request)
        return -1;
    request->block_index = block_index;
    request->rows = rows;
    request->gate_count = gate_scale_count;
    request->up_count = up_scale_count;
    request->down_count = down_scale_count;
    struct llm_tz_tnb_scale_segment *scales = (struct llm_tz_tnb_scale_segment *)(request + 1);
    memcpy(scales, gate_scales, gate_scale_count * sizeof(*gate_scales));
    memcpy(scales + gate_scale_count, up_scales, up_scale_count * sizeof(*up_scales));
    memcpy(scales + gate_scale_count + up_scale_count, down_scales, down_scale_count * sizeof(*down_scales));
    memcpy((uint8_t *)(request + 1) + scale_size, input, input_size);
    for (uint32_t i = 0; i < 3; i++) {
        res = get_tnb_registered_weight(block_index, i, backing[i], sizes[i], &weights[i]);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: generic FFN B registration failed: 0x%x\n", res);
            goto out;
        }
    }
    if (!g_tnb_generic_weight_ready[block_index]) {
        TEEC_Operation registration = { 0 };
        registration.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
            TEEC_MEMREF_PARTIAL_INPUT,TEEC_MEMREF_PARTIAL_INPUT,TEEC_MEMREF_PARTIAL_INPUT);
        registration.params[0].value.a = block_index;
        for (uint32_t i = 0; i < 3; i++) {
            registration.params[i + 1].memref.parent = weights[i];
            registration.params[i + 1].memref.size = sizes[i];
        }
        res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_GENERIC_WEIGHTS, &registration, &origin);
        if (res != TEEC_SUCCESS) {
            fprintf(stderr, "LLM-TZ: persistent B registration failed: 0x%x origin=0x%x\n", res, origin);
            goto out;
        }
        g_tnb_generic_weight_ready[block_index] = 1;
    }
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INOUT,TEEC_NONE,TEEC_NONE,TEEC_NONE);
    op.params[0].tmpref.buffer = request;
    op.params[0].tmpref.size = request_size;
    if (trace_path && *trace_path) {
        char marker[128];
        trace_fd = strcmp(trace_path, "fd:3") == 0 ?
            fcntl(3, F_DUPFD_CLOEXEC, 4) : open(trace_path, O_WRONLY | O_CLOEXEC);
        int length = snprintf(marker, sizeof(marker),
            "TNB_FFN_BEGIN block=%u rows=%u\n", block_index, rows);
        if (trace_fd < 0 || write(trace_fd, marker, length) != length) {
            fprintf(stderr, "LLM-TZ: FFN trace marker failed: %s\n", strerror(errno));
            goto out;
        }
    }
    start_ns = monotonic_ns();
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_REGISTERED_FFN, &op, &origin);
    prefill_call_ns = monotonic_ns() - start_ns;
    if (trace_fd >= 0) {
        char marker[128];
        int length = snprintf(marker, sizeof(marker),
            "TNB_FFN_END block=%u rows=%u result=0x%x\n", block_index, rows, res);
        if (write(trace_fd, marker, length) != length) {
            fprintf(stderr, "LLM-TZ: FFN trace marker failed: %s\n", strerror(errno));
            close(trace_fd);
            trace_fd = -1;
            /* Preserve the real TEE result and fatal containment below. */
        }
    }
    g_tnb_ffn_calls++;
    g_tnb_ffn_ns += prefill_call_ns;
    if (res != TEEC_SUCCESS) {
        /* Notify the existing driver session before returning to ggml or
         * releasing any public backing. No hardware reset or normal release. */
        const int recovered = res == TEEC_ERROR_GENERIC &&
            request->cleanup_result == 0x4e585237u;
        int released = 0;
        if (recovered) {
            if (close_rknpu_session() == 0) {
                g_tnb_test_released = 1;
                released = 1;
                fprintf(stderr, "LLM-TZ: TEST recovery COMPLETE: PTA restored, Linux released; failed FFN not retried\n");
            }
        }
        if (!released && ((request->fault.version == LLM_TZ_TNB_FAILURE_VERSION &&
             request->fault.state == 4) || request->cleanup_result)) {
            if (control_rknpu_session(DRM_IOCTL_RKNPU_LLM_TZ_CLOSE_SESSION,
                    "CLOSE_FATAL", RKNPU_LLM_TZ_CLOSE_FATAL) == 0) {
                g_rknpu_fatal = 1;
                fprintf(stderr, "LLM-TZ: RKNPU locked until reboot after TNB fatal\n");
            } else {
                fprintf(stderr, "LLM-TZ: fatal notification failed; NPU containment is not established\n");
            }
        }
        fprintf(stderr, "LLM-TZ: generic FFN failed: 0x%x origin=0x%x block=%u rows=%u chunk=%u step=%u\n",
            res, origin, block_index, rows, request->fail_chunk, request->fail_step);
        if (request->fault.version == LLM_TZ_TNB_FAILURE_VERSION) {
            const struct llm_tz_tnb_failure *f = &request->fault;
            fprintf(stderr, "LLM-TZ: TNB first failure: job=%u phase=%u result=0x%x state=%u stage=%u fault=%u irq=0x%x raw=0x%x task=0x%x iommu=0x%x/0x%x/0x%x/0x%x\n",
                request->fail_job, f->phase, f->result, f->state, f->stage,
                f->fault, f->core_int_status[0], f->core_int_raw_status[0],
                f->core_task_status[0], f->iommu_status[0], f->iommu_status[1],
                f->iommu_status[2], f->iommu_status[3]);
            fprintf(stderr, "LLM-TZ: TNB job: M=%u K=%u N=%u B_slot=%u byte_offset=%u failure_valid=%u completed_mask=0x%x\n",
                request->fail_m, request->fail_k, request->fail_n,
                request->fail_b, request->fail_offset, f->failure.valid,
                f->failure.complete_mask);
            const struct tnb_run_debug *d = &f->debug;
            const char *address_phase[] = { "pre", "launch", "completion", "failure" };
            for (uint32_t phase = 0; phase < 4; phase++)
                if (d->address_valid & (1u << phase))
                    fprintf(stderr, "LLM-TZ: TNB address %s: r1070=%#x r1110=%#x r1040=%#x r3010=%#x r4004=%#x r4020=%#x\n",
                        address_phase[phase], d->address_regs[phase][0], d->address_regs[phase][1],
                        d->address_regs[phase][2], d->address_regs[phase][3],
                        d->address_regs[phase][4], d->address_regs[phase][5]);
            if (d->first_valid)
                fprintf(stderr, "LLM-TZ: TNB successful-first address completion: r1070=%#x r1110=%#x r1040=%#x r3010=%#x r4004=%#x r4020=%#x\n",
                    d->first_address_regs[0], d->first_address_regs[1], d->first_address_regs[2],
                    d->first_address_regs[3], d->first_address_regs[4], d->first_address_regs[5]);
            fprintf(stderr, "LLM-TZ: TNB address failure DTE encoding=%#x/%#x/%#x/%#x installed=%#x\n",
                d->failure_dte[0], d->failure_dte[1], d->failure_dte[2], d->failure_dte[3], d->install_dte_expected);
            for (uint32_t bank = 0; bank < 4; bank++)
                if (d->iommu_raw[bank] & 1u)
                    fprintf(stderr, "LLM-TZ: TNB page fault bank=%u access=%s iova=%#x status=%#x\n",
                        bank, (f->iommu_status[bank] & 0x20u) ? "write" : "read",
                        d->iommu_fault_iova[bank], f->iommu_status[bank]);
            for (uint32_t i = 0; i < 112; i++)
                fprintf(stderr, "LLM-TZ: TNB selected command[%u]=%016llx\n", i,
                    (unsigned long long)d->selected_command[i]);
            const char *names[] = { "pre", "prepared", "launch", "completion", "failure" };
            if (d->probe[4] == 0x43505238)
                fprintf(stderr, "LLM-TZ: TNB command probe: CPU_match_pre/failure=%u/%u PTE_match_pre/failure=%u/%u DTE_bad_mask_pre/failure=0x%x/0x%x DMA_base_pre/failure=0x%x/0x%x (CPU view does not prove NPU fetch)\n",
                    d->probe[5], d->probe[6], d->probe[7] & 1, (d->probe[7] >> 1) & 1,
                    d->probe[0], d->probe[1], d->probe[2], d->probe[3]);
            if (d->probe[4] == 0x43505238)
                fprintf(stderr, "LLM-TZ: TNB DTE install write/read xor=0x%x/0x%x/0x%x/0x%x (NXR8 compares raw encoding, including flags; not an address-only check)\n",
                    d->install_dte_xor[0], d->install_dte_xor[1], d->install_dte_xor[2], d->install_dte_xor[3]);
            for (uint32_t i = 0; i < 3; i++)
                fprintf(stderr, "LLM-TZ: TNB PC %s: irq=0x%x raw=0x%x task=0x%x data=0x%x amount=0x%x control=0x%x\n",
                    names[i], d->pc[i][0], d->pc[i][1], d->pc[i][2],
                    d->pc[i][3], d->pc[i][4], d->pc[i][5]);
            for (uint32_t i = 0; i < 5; i++)
                if (d->bank_valid & (1u << i))
                    fprintf(stderr, "LLM-TZ: TNB bank %s: CNA/CORE/DPU=0x%x/0x%x/0x%x enable=0x%x\n",
                        names[i], d->bank[i][0], d->bank[i][1], d->bank[i][2], d->enable[i]);
            const uint32_t retained = d->poll_count < 8 ? d->poll_count : 8;
            fprintf(stderr, "LLM-TZ: TNB poll transitions: total=%u retained=%u\n", d->poll_count, retained);
            for (uint32_t i = d->poll_count - retained; i < d->poll_count; i++) {
                const uint32_t *p = d->poll[i % 8];
                fprintf(stderr, "LLM-TZ: TNB poll: ordinal=%u irq=0x%x raw=0x%x\n", p[0], p[1], p[2]);
            }
            if (d->first_valid) {
                fprintf(stderr, "LLM-TZ: TNB latest successful first RUN: sequence=%u M=%u K=%u N=%u ABC=0x%x/0x%x/0x%x (earlier window, not immediate predecessor)\n",
                    d->first_sequence, d->first_m, d->first_k, d->first_n,
                    d->first_command[0], d->first_command[1], d->first_command[2]);
                for (uint32_t i = 0; i < 3; i++)
                    fprintf(stderr, "LLM-TZ: TNB successful-first PC %s: irq=0x%x raw=0x%x task=0x%x data=0x%x amount=0x%x control=0x%x\n",
                        names[i], d->first_pc[i][0], d->first_pc[i][1], d->first_pc[i][2],
                        d->first_pc[i][3], d->first_pc[i][4], d->first_pc[i][5]);
                for (uint32_t i = 0; i < 5; i++)
                    if (d->first_bank_valid & (1u << i))
                        fprintf(stderr, "LLM-TZ: TNB successful-first bank %s: CNA/CORE/DPU=0x%x/0x%x/0x%x\n",
                            names[i], d->first_bank[i][0], d->first_bank[i][1], d->first_bank[i][2]);
            }
            if (f->last_success.valid) {
                const struct tnb_core_snapshot *p = &f->last_success.core[0];
                fprintf(stderr, "LLM-TZ: TNB last accepted completion: sequence=%u irq=0x%x raw=0x%x task=0x%x data=0x%x amount=0x%x control=0x%x CNA/CORE=0x%x/0x%x\n",
                    f->last_success.sequence, p->int_status, p->int_raw_status,
                    p->task_status, p->data_addr, p->data_amount, p->task_control,
                    p->cna_pointer, p->core_pointer);
            }
            if (f->failure.valid) {
                fprintf(stderr, "LLM-TZ: TNB saved PC core0: data_iova=0x%x amount=0x%x control=0x%x (pointers reported by bank samples)\n",
                    f->failure.core[0].data_addr, f->failure.core[0].data_amount, f->failure.core[0].task_control);
                if (f->debug.command_valid)
                    fprintf(stderr, "LLM-TZ: TNB saved A/B/C config: expected=0x%x/0x%x/0x%x failure=0x%x/0x%x/0x%x (visibility sample, not execution proof)\n",
                        f->debug.command_expected[0], f->debug.command_expected[1],
                        f->debug.command_expected[2], f->debug.command_failure[0],
                        f->debug.command_failure[1], f->debug.command_failure[2]);
                for (uint32_t bank = 0; bank < 4; bank++)
                    fprintf(stderr, "LLM-TZ: TNB saved IOMMU bank%u: status=0x%x raw=0x%x irq=0x%x fault_iova=0x%x\n",
                        bank, f->iommu_status[bank], f->debug.iommu_raw[bank],
                        f->debug.iommu_irq[bank], f->debug.iommu_fault_iova[bank]);
            }
            fflush(stderr);
        } else if (request->fail_job != UINT32_MAX) {
            fprintf(stderr, "LLM-TZ: TNB failure snapshot unavailable: job=%u\n",
                    request->fail_job);
        }
        if (request->cleanup_result && !recovered)
            fprintf(stderr, "LLM-TZ: TNB END cleanup failed: 0x%x (first error preserved)\n",
                    request->cleanup_result);
        goto out;
    }
    memcpy(output, (uint8_t *)(request + 1) + scale_size, input_size);
    rc = 0;
out:
    if (prefill_start_ns)
        fprintf(stderr, "LLM_TZ_PROFILE_PREFILL block=%u rows=%u call_ms=%.3f host_ms=%.3f result=%d\n",
            block_index, rows, (double)prefill_call_ns / 1000000.0,
            (double)(monotonic_ns() - prefill_start_ns - prefill_call_ns) / 1000000.0, rc);
    if (trace_fd >= 0)
        close(trace_fd);
    free(request);
    return rc;
}

static int tnb_recover(const struct llm_tz_tnb_recover_request *request,
                       llm_tz_tensor_handle *output,
                       uint32_t *output_generation, uint32_t command)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint64_t start_ns;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_VALUE_OUTPUT, TEEC_NONE, TEEC_NONE);
    op.params[0].tmpref.buffer = (void *)(uintptr_t)request;
    op.params[0].tmpref.size = sizeof(*request);
    start_ns = monotonic_ns();
    res = TEEC_InvokeCommand(&g_sess, command, &op, &origin);
    g_tnb_recover_calls++;
    g_tnb_recover_ns += monotonic_ns() - start_ns;
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: TNB secure recovery command=%u failed: 0x%x origin=0x%x\n",
                command, res, origin);
        (void)llm_tz_client_tnb_abort();
        return -1;
    }
    *output = op.params[1].value.a;
    *output_generation = op.params[1].value.b;
    return *output && *output_generation ? 0 : -1;
}





int llm_tz_client_tnb_destroy(llm_tz_tensor_handle handle,
                              uint32_t generation)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint64_t start_ns;

    if (g_state != 1 || !handle || !generation)
        return -1;
    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_NONE,
                                     TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = handle;
    op.params[0].value.b = generation;
    start_ns = monotonic_ns();
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_TNB_TENSOR_DESTROY,
                             &op, &origin);
    g_tnb_destroy_calls++;
    g_tnb_destroy_ns += monotonic_ns() - start_ns;
    return res == TEEC_SUCCESS ? 0 : -1;
}

static int ffn_tensor_block(uint32_t idx, const char *tensor_name, int64_t k, int64_t n)
{
    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_FFN) || !tensor_name || idx >= LLM_TZ_FFN_TENSOR_COUNT) {
        return -1;
    }
    for (uint32_t bi = 0; bi < g_ffn_n_blocks; ++bi) {
        if (strcmp(tensor_name, g_ffn_blocks[bi].tensors[idx].tensor_name) == 0 &&
            k == (int64_t)g_ffn_blocks[bi].tensors[idx].k &&
            n == (int64_t)g_ffn_blocks[bi].tensors[idx].n) {
            return (int)g_ffn_blocks[bi].block_index;
        }
    }
    return -1;
}

int llm_tz_client_ffn_gate_block(const char *tensor_name, int64_t k, int64_t n)
{
    return ffn_tensor_block(0, tensor_name, k, n);
}

int llm_tz_client_ffn_up_block(const char *tensor_name, int64_t k, int64_t n)
{
    return ffn_tensor_block(1, tensor_name, k, n);
}

int llm_tz_client_ffn_down_block(const char *tensor_name, int64_t k, int64_t n)
{
    return ffn_tensor_block(2, tensor_name, k, n);
}

static const struct llm_tz_ffn_meta *ffn_meta_for_block(uint32_t block_index)
{
    for (uint32_t bi = 0; bi < g_ffn_n_blocks; ++bi) {
        if (g_ffn_blocks[bi].block_index == block_index) {
            return &g_ffn_blocks[bi];
        }
    }
    return NULL;
}

static uint32_t ffn_chunk_m(void)
{
    const char *env = getenv("LLM_TZ_FFN_CHUNK_M");
    unsigned long v = 0;

    if (!env || env[0] == '\0') {
        return LLM_TZ_FFN_DEFAULT_CHUNK_M;
    }
    v = strtoul(env, NULL, 10);
    if (v == 0 || v > LLM_TZ_FFN_MAX_CHUNK_M) {
        fprintf(stderr, "LLM-TZ: invalid LLM_TZ_FFN_CHUNK_M=%s, valid range is 1..%u\n",
                env, (unsigned)LLM_TZ_FFN_MAX_CHUNK_M);
        return 0;
    }
    return (uint32_t)v;
}

static int llm_tz_debug_enabled(void)
{
    const char *env = getenv("LLM_TZ_DEBUG");
    return env && env[0] != '\0' && strcmp(env, "0") != 0;
}

static int invoke_restore_swiglu_chunk(const float *x, const float *gate_public, const float *up_public,
                                       float *hidden, uint32_t block_index, uint32_t m, uint32_t k, uint32_t n)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    size_t part_size = (size_t)m * n * sizeof(float);
    float *gate_up = (float *)malloc(part_size * 2);
    uint64_t start_ns = 0;

    if (!gate_up) {
        return -1;
    }
    memcpy(gate_up, gate_public, part_size);
    memcpy((uint8_t *)gate_up + part_size, up_public, part_size);

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = llm_tz_profile_enabled() ? 1u : 0u;
    op.params[1].tmpref.buffer = (void *)(uintptr_t)x;
    op.params[1].tmpref.size = (size_t)m * k * sizeof(float);
    op.params[2].tmpref.buffer = gate_up;
    op.params[2].tmpref.size = part_size * 2;
    op.params[3].tmpref.buffer = hidden;
    op.params[3].tmpref.size = (size_t)m * n * sizeof(float);

    if (llm_tz_profile_enabled()) {
        start_ns = monotonic_ns();
    }
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_RESTORE_SWIGLU, &op, &origin);
    if (start_ns) {
        g_profile_restore_swiglu_calls++;
        g_profile_restore_swiglu_ns += monotonic_ns() - start_ns;
    }
    free(gate_up);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: restore_swiglu block=%u failed: 0x%x origin=0x%x\n",
                block_index, res, origin);
        return -1;
    }
    return 0;
}

int llm_tz_client_restore_swiglu(const float *x, const float *gate_public, const float *up_public,
                                 float *hidden, uint32_t block_index, uint32_t m, uint32_t k, uint32_t n)
{
    const struct llm_tz_ffn_meta *meta = ffn_meta_for_block(block_index);
    uint32_t chunk_m;
    uint32_t off = 0;

    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_FFN) || !meta ||
        m == 0 || k != meta->tensors[0].k || n != meta->tensors[0].n) {
        fprintf(stderr, "LLM-TZ: bad restore_swiglu block=%u shape M=%u K=%u N=%u\n",
                block_index, m, k, n);
        return -1;
    }

    chunk_m = ffn_chunk_m();
    if (chunk_m == 0) {
        return -1;
    }
    if (llm_tz_profile_enabled()) {
        fprintf(stderr,
                "LLM_TZ_PROFILE_SHAPE\tkind=swiglu\tblock=%u\tM=%u\tK=%u\tN=%u\tchunk_m=%u\n",
                block_index, m, k, n, chunk_m);
    }
    if (m > chunk_m && llm_tz_debug_enabled()) {
        fprintf(stderr, "LLM-TZ: restore_swiglu chunking M=%u chunk=%u\n", m, chunk_m);
    }
    while (off < m) {
        uint32_t cur_m = m - off < chunk_m ? m - off : chunk_m;
        if (invoke_restore_swiglu_chunk(x + (size_t)off * k,
                                        gate_public + (size_t)off * n,
                                        up_public + (size_t)off * n,
                                        hidden + (size_t)off * n,
                                        block_index, cur_m, k, n) != 0) {
            return -1;
        }
        off += cur_m;
    }
    return 0;
}

static int invoke_restore_down_chunk(const float *hidden, const float *down_public, float *out,
                                     uint32_t block_index, uint32_t m, uint32_t k, uint32_t n)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint64_t start_ns = 0;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = llm_tz_profile_enabled() ? 1u : 0u;
    op.params[1].tmpref.buffer = (void *)(uintptr_t)hidden;
    op.params[1].tmpref.size = (size_t)m * k * sizeof(float);
    op.params[2].tmpref.buffer = (void *)(uintptr_t)down_public;
    op.params[2].tmpref.size = (size_t)m * n * sizeof(float);
    op.params[3].tmpref.buffer = out;
    op.params[3].tmpref.size = (size_t)m * n * sizeof(float);

    if (llm_tz_profile_enabled()) {
        start_ns = monotonic_ns();
    }
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_RESTORE_DOWN, &op, &origin);
    if (start_ns) {
        g_profile_restore_down_calls++;
        g_profile_restore_down_ns += monotonic_ns() - start_ns;
    }
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: restore_down block=%u failed: 0x%x origin=0x%x\n",
                block_index, res, origin);
        return -1;
    }
    return 0;
}

int llm_tz_client_restore_down(const float *hidden, const float *down_public, float *out,
                               uint32_t block_index, uint32_t m, uint32_t k, uint32_t n)
{
    const struct llm_tz_ffn_meta *meta = ffn_meta_for_block(block_index);
    uint32_t chunk_m;
    uint32_t off = 0;

    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_FFN) || !meta ||
        m == 0 || k != meta->tensors[2].k || n != meta->tensors[2].n) {
        fprintf(stderr, "LLM-TZ: bad restore_down block=%u shape M=%u K=%u N=%u\n",
                block_index, m, k, n);
        return -1;
    }

    chunk_m = ffn_chunk_m();
    if (chunk_m == 0) {
        return -1;
    }
    if (llm_tz_profile_enabled()) {
        fprintf(stderr,
                "LLM_TZ_PROFILE_SHAPE\tkind=down\tblock=%u\tM=%u\tK=%u\tN=%u\tchunk_m=%u\n",
                block_index, m, k, n, chunk_m);
    }
    if (m > chunk_m && llm_tz_debug_enabled()) {
        fprintf(stderr, "LLM-TZ: restore_down chunking M=%u chunk=%u\n", m, chunk_m);
    }
    while (off < m) {
        uint32_t cur_m = m - off < chunk_m ? m - off : chunk_m;
        if (invoke_restore_down_chunk(hidden + (size_t)off * k,
                                      down_public + (size_t)off * n,
                                      out + (size_t)off * n,
                                      block_index, cur_m, k, n) != 0) {
            return -1;
        }
        off += cur_m;
    }
    return 0;
}

int llm_tz_client_act_perm_match(const char *tensor_name,
                                 uint32_t *block_index,
                                 uint32_t *location_id,
                                 uint32_t *max_tokens,
                                 uint32_t *channels)
{
    const char *prefix = "llm_tz_act_perm_attn_out-";
    size_t prefix_len = strlen(prefix);
    const char *name = tensor_name;
    char *end = NULL;
    unsigned long block;

    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_ACT_PERM) || !tensor_name ||
        !block_index || !location_id || !max_tokens || !channels) {
        return 0;
    }
    if (strncmp(name, "RKNPU#", 6) == 0) {
        name += 6;
    }
    if (strncmp(name, prefix, prefix_len) != 0) {
        return 0;
    }
    block = strtoul(name + prefix_len, &end, 10);
    if (!end || (*end != '\0' && *end != '#')) {
        return 0;
    }
    for (uint32_t i = 0; i < g_act_n_perms; ++i) {
        if (g_act_perms[i].block_index == (uint32_t)block) {
            *block_index = g_act_perms[i].block_index;
            *location_id = g_act_perms[i].location_id;
            *max_tokens = g_act_perms[i].max_runtime_tokens;
            *channels = g_act_perms[i].channels;
            return 1;
        }
    }
    return 0;
}

static int invoke_act_inverse_channels(const float *input, float *output,
                                       uint32_t block_index, uint32_t location_id,
                                       uint32_t n_tokens, uint32_t channels)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    size_t bytes = (size_t)n_tokens * channels * sizeof(float);

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = location_id;
    op.params[1].value.a = n_tokens;
    op.params[1].value.b = channels;
    op.params[2].tmpref.buffer = (void *)(uintptr_t)input;
    op.params[2].tmpref.size = bytes;
    op.params[3].tmpref.buffer = output;
    op.params[3].tmpref.size = bytes;

    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_ACT_INVERSE_CHANNELS, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: activation inverse block=%u location=%u failed: 0x%x origin=0x%x\n",
                block_index, location_id, res, origin);
        return -1;
    }
    return 0;
}

int llm_tz_client_act_inverse_channels(const float *input, float *output,
                                       uint32_t block_index, uint32_t location_id,
                                       uint32_t n_tokens, uint32_t channels)
{
    float *tmp = NULL;
    size_t bytes = (size_t)n_tokens * channels * sizeof(float);
    int rc;

    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_ACT_PERM) ||
        !input || !output || block_index != 0 ||
        location_id != LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO ||
        n_tokens == 0 || n_tokens > 64 || channels != 2048) {
        fprintf(stderr, "LLM-TZ: bad activation inverse shape block=%u location=%u tokens=%u channels=%u\n",
                block_index, location_id, n_tokens, channels);
        return -1;
    }

    if (getenv("LLM_TZ_ACT_DEBUG")) {
        fprintf(stderr, "LLM-TZ: activation inverse requested block=%u n_tokens=%u channels=%u\n",
                block_index, n_tokens, channels);
    }
    if (input == output) {
        tmp = (float *)malloc(bytes);
        if (!tmp) {
            return -1;
        }
        rc = invoke_act_inverse_channels(input, tmp, block_index, location_id, n_tokens, channels);
        if (rc == 0) {
            memcpy(output, tmp, bytes);
        }
        free(tmp);
        return rc;
    }
    return invoke_act_inverse_channels(input, output, block_index, location_id, n_tokens, channels);
}

int llm_tz_client_act_forward_channel_perm(uint32_t block_index,
                                           uint32_t location_id,
                                           int32_t *perm,
                                           uint32_t perm_len)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    uint32_t *tmp;

    if (g_state != 1 && llm_tz_client_init() != 0) {
        return -1;
    }
    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_ACT_PERM) ||
        block_index != 0 ||
        location_id != LLM_TZ_ACT_PERM_LOCATION_ATTN_OUT_BEFORE_WO ||
        !perm || perm_len != 2048) {
        fprintf(stderr, "LLM-TZ: bad activation forward channel perm request block=%u location=%u len=%u\n",
                block_index, location_id, perm_len);
        return -1;
    }

    tmp = (uint32_t *)malloc((size_t)perm_len * sizeof(uint32_t));
    if (!tmp) {
        return -1;
    }

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_MEMREF_TEMP_OUTPUT, TEEC_NONE, TEEC_NONE);
    op.params[0].value.a = block_index;
    op.params[0].value.b = location_id;
    op.params[1].tmpref.buffer = tmp;
    op.params[1].tmpref.size = (size_t)perm_len * sizeof(uint32_t);

    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_ACT_FORWARD_CHANNEL_PERM, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: activation forward channel perm block=%u location=%u failed: 0x%x origin=0x%x\n",
                block_index, location_id, res, origin);
        free(tmp);
        return -1;
    }
    for (uint32_t i = 0; i < perm_len; ++i) {
        if (tmp[i] >= perm_len) {
            free(tmp);
            return -1;
        }
        perm[i] = (int32_t)tmp[i];
    }
    free(tmp);
    return 0;
}

int llm_tz_client_act_group_perm_match(const char *tensor_name,
                                       uint32_t *block_index,
                                       uint32_t *location_id,
                                       uint32_t *max_tokens,
                                       uint32_t *channels,
                                       uint32_t *group_size)
{
    const char *prefix = "llm_tz_act_group_perm_attn_out-";
    size_t prefix_len = strlen(prefix);
    const char *name = tensor_name;
    char *end = NULL;
    unsigned long block;

    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_ACT_GROUP_PERM) || !tensor_name ||
        !block_index || !location_id || !max_tokens || !channels || !group_size) {
        return 0;
    }
    if (strncmp(name, "RKNPU#", 6) == 0) {
        name += 6;
    }
    if (strncmp(name, prefix, prefix_len) != 0) {
        return 0;
    }
    block = strtoul(name + prefix_len, &end, 10);
    if (!end || (*end != '\0' && *end != '#')) {
        return 0;
    }
    for (uint32_t i = 0; i < g_act_group_n_perms; ++i) {
        if (g_act_group_perms[i].block_index == (uint32_t)block) {
            *block_index = g_act_group_perms[i].block_index;
            *location_id = g_act_group_perms[i].location_id;
            *max_tokens = g_act_group_perms[i].max_runtime_tokens;
            *channels = g_act_group_perms[i].channels;
            *group_size = g_act_group_perms[i].group_size;
            return 1;
        }
    }
    return 0;
}

int llm_tz_client_act_orthmix_match(const char *tensor_name,
                                    uint32_t *block_index, uint32_t *location_id,
                                    uint32_t *channels, uint32_t *group_size)
{
    const char *prefix = "llm_tz_act_group_orthmix_attn_out-";
    const char *name = tensor_name;
    char *end = NULL;
    unsigned long block;
    if (g_state != 1 || !(g_mode & LLM_TZ_MODE_ACT_ORTHMIX) || !tensor_name ||
        !block_index || !location_id || !channels || !group_size) return 0;
    if (strncmp(name, "RKNPU#", 6) == 0) name += 6;
    if (strncmp(name, prefix, strlen(prefix)) != 0) return 0;
    block = strtoul(name + strlen(prefix), &end, 10);
    if (!end || (*end != '\0' && *end != '#')) return 0;
    for (uint32_t i = 0; i < g_act_orthmix_n_blocks; ++i) {
        if (g_act_orthmix[i].block_index == block) {
            *block_index = g_act_orthmix[i].block_index;
            *location_id = g_act_orthmix[i].location_id;
            *channels = g_act_orthmix[i].channels;
            *group_size = g_act_orthmix[i].group_size;
            return 1;
        }
    }
    return 0;
}

static int invoke_act_forward_groups(const float *input, float *output,
                                     uint32_t block_index, uint32_t location_id,
                                     uint32_t n_tokens, uint32_t channels)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    size_t bytes = (size_t)n_tokens * channels * sizeof(float);

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT,
                                     TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT,
                                     TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = location_id;
    op.params[1].value.a = n_tokens;
    op.params[1].value.b = channels;
    op.params[2].tmpref.buffer = (void *)(uintptr_t)input;
    op.params[2].tmpref.size = bytes;
    op.params[3].tmpref.buffer = output;
    op.params[3].tmpref.size = bytes;

    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_ACT_FORWARD_GROUPS, &op, &origin);
    if (res != TEEC_SUCCESS) {
        fprintf(stderr, "LLM-TZ: activation forward groups block=%u location=%u failed: 0x%x origin=0x%x\n",
                block_index, location_id, res, origin);
        return -1;
    }
    return 0;
}

static int invoke_act_forward_orthmix(const float *input, float *output,
                                      uint32_t block_index, uint32_t location_id,
                                      uint32_t n_tokens, uint32_t channels)
{
    TEEC_Operation op;
    TEEC_Result res;
    uint32_t origin = 0;
    size_t bytes = (size_t)n_tokens * channels * sizeof(float);
    const int profile = llm_tz_profile_enabled();
    uint64_t start_ns = 0;

    memset(&op, 0, sizeof(op));
    op.paramTypes = TEEC_PARAM_TYPES(TEEC_VALUE_INPUT, TEEC_VALUE_INPUT,
                                     TEEC_MEMREF_TEMP_INPUT, TEEC_MEMREF_TEMP_OUTPUT);
    op.params[0].value.a = block_index;
    op.params[0].value.b = location_id;
    op.params[1].value.a = n_tokens;
    op.params[1].value.b = channels;
    op.params[2].tmpref.buffer = (void *)(uintptr_t)input;
    op.params[2].tmpref.size = bytes;
    op.params[3].tmpref.buffer = output;
    op.params[3].tmpref.size = bytes;
    if (profile) {
        start_ns = monotonic_ns();
    }
    res = TEEC_InvokeCommand(&g_sess, LLM_TZ_CMD_ACT_FORWARD_ORTHMIX, &op, &origin);
    if (profile) {
        g_profile_orthmix_ns += monotonic_ns() - start_ns;
    }
    if (res != TEEC_SUCCESS) {
        if (profile) {
            g_profile_orthmix_failures++;
        }
        fprintf(stderr, "LLM-TZ: orthmix activation forward block=%u failed: 0x%x origin=0x%x\n",
                block_index, res, origin);
        return -1;
    }
    if (profile) {
        g_profile_orthmix_calls++;
        g_profile_orthmix_rows += n_tokens;
        if (block_index == 0) {
            g_profile_orthmix_block_calls[0]++;
        } else if (block_index == 13) {
            g_profile_orthmix_block_calls[1]++;
        } else if (block_index == 27) {
            g_profile_orthmix_block_calls[2]++;
        }
    }
    return 0;
}

int llm_tz_client_act_forward_groups(const float *input,
                                     float *output,
                                     uint32_t block_index,
                                     uint32_t location_id,
                                     uint32_t n_tokens,
                                     uint32_t channels,
                                     uint32_t group_size)
{
    const struct llm_tz_act_group_perm_meta *meta = NULL;
    float *tmp = NULL;
    uint32_t off = 0;

    if (g_state == 1 && (g_mode & LLM_TZ_MODE_ACT_GROUP_PERM)) {
        for (uint32_t i = 0; i < g_act_group_n_perms; ++i) {
            if (g_act_group_perms[i].block_index == block_index &&
                g_act_group_perms[i].location_id == location_id) {
                meta = &g_act_group_perms[i];
                break;
            }
        }
    }
    if (!meta || !input || !output ||
        n_tokens == 0 || channels != meta->channels || group_size != meta->group_size) {
        fprintf(stderr, "LLM-TZ: bad activation group forward shape block=%u location=%u tokens=%u channels=%u group_size=%u\n",
                block_index, location_id, n_tokens, channels, group_size);
        return -1;
    }

    if (getenv("LLM_TZ_ACT_GROUP_DEBUG")) {
        fprintf(stderr, "LLM-TZ: activation forward groups requested block=%u n_tokens=%u channels=%u group_size=%u\n",
                block_index, n_tokens, channels, group_size);
    }

    if (input == output) {
        tmp = (float *)malloc((size_t)LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M * channels * sizeof(float));
        if (!tmp) {
            return -1;
        }
    }

    while (off < n_tokens) {
        uint32_t cur_m = n_tokens - off < LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M ?
                         n_tokens - off : LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M;
        const float *cur_in = input + (size_t)off * channels;
        float *cur_out = output + (size_t)off * channels;

        if (tmp) {
            if (invoke_act_forward_groups(cur_in, tmp, block_index, location_id, cur_m, channels) != 0) {
                free(tmp);
                return -1;
            }
            memcpy(cur_out, tmp, (size_t)cur_m * channels * sizeof(float));
        } else if (invoke_act_forward_groups(cur_in, cur_out, block_index, location_id, cur_m, channels) != 0) {
            return -1;
        }
        off += cur_m;
    }

    free(tmp);
    return 0;
}

int llm_tz_client_act_forward_orthmix(const float *input, float *output,
                                      uint32_t block_index, uint32_t location_id,
                                      uint32_t n_tokens, uint32_t channels,
                                      uint32_t group_size)
{
    const struct llm_tz_act_orthmix_meta *meta = NULL;
    float *tmp = NULL;
    uint32_t off = 0;
    for (uint32_t i = 0; i < g_act_orthmix_n_blocks; ++i)
        if (g_act_orthmix[i].block_index == block_index && g_act_orthmix[i].location_id == location_id) meta = &g_act_orthmix[i];
    if (!meta || !input || !output || !n_tokens || channels != meta->channels || group_size != meta->group_size) return -1;
    if (input == output) { tmp = malloc((size_t)LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M * channels * sizeof(float)); if (!tmp) return -1; }
    while (off < n_tokens) {
        uint32_t cur = n_tokens - off < LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M ? n_tokens - off : LLM_TZ_ACT_GROUP_DEFAULT_CHUNK_M;
        const float *in = input + (size_t)off * channels;
        float *out = output + (size_t)off * channels;
        if (invoke_act_forward_orthmix(in, tmp ? tmp : out, block_index, location_id, cur, channels) != 0) { free(tmp); return -1; }
        if (tmp) memcpy(out, tmp, (size_t)cur * channels * sizeof(float));
        off += cur;
    }
    free(tmp);
    return 0;
}
