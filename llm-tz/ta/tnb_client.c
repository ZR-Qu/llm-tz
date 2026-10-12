#include <inttypes.h>
#include <tee_internal_api.h>
#include <pta_tnb.h>

#include "tnb_client.h"
#include "tnb_ta.h"
#include "include/layer_common.h"

static TEE_Result open_core(struct llm_tz_tnb_client *client);

static TEE_Result get_core_status(struct llm_tz_tnb_client *session,
				  struct pta_tnb_status *status);

static TEE_Result core_invoke(struct llm_tz_tnb_client *session, uint32_t command,
			      uint32_t types, TEE_Param params[4])
{
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res = TEE_SUCCESS;

    if (!session)
        return TEE_ERROR_BAD_PARAMETERS;
    if (session->session == TEE_HANDLE_NULL) {
        res = open_core(session);
        if (res)
            return res;
    }
	res = TEE_InvokeTACommand(session->session, TEE_TIMEOUT_INFINITE,
				  command, types, params, &origin);
	if (res)
		EMSG("PTA command=%" PRIu32 " failed: res=%#" PRIx32
		     " origin=%#" PRIx32, command, res, origin);
	return res;
}

static bool valid_core_caps(const struct pta_tnb_caps *caps)
{
    const uint32_t required = PTA_TNB_CAP_CALLER_BOUND | PTA_TNB_CAP_GENERIC_GEMM |
                              PTA_TNB_CAP_MULTI_CORE;
    return caps && caps->abi_version == PTA_TNB_ABI_VERSION &&
           (caps->features & required) == required;
}

TEE_Result llm_tz_tnb_get_caps(struct llm_tz_tnb_client *session, uint32_t types,
			   TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);
	struct tnb_ta_caps caps = {
		.abi_version = TNB_TA_ABI_VERSION,
		.features = TNB_TA_CAP_CALLER_BOUND | TNB_TA_CAP_CORE_BACKEND |
                    TNB_TA_CAP_MULTI_CORE | TNB_TA_CAP_PROFILE |
                    TNB_TA_CAP_FAILURE_DIAGNOSTICS | TNB_TA_CAP_GENERIC_GEMM,
    };
	struct pta_tnb_caps core_caps = { 0 };
	TEE_Result res;

	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	if (params[0].memref.size < sizeof(caps)) {
		params[0].memref.size = sizeof(caps);
		return TEE_ERROR_SHORT_BUFFER;
	}

	{
		TEE_Param core_params[4] = { 0 };
		core_params[0].memref.buffer = &core_caps;
		core_params[0].memref.size = sizeof(core_caps);
		res = core_invoke(session, PTA_TNB_CMD_GET_CAPS,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE),
			core_params);
	}
	if (res)
		return res;
	if (!valid_core_caps(&core_caps))
		return TEE_ERROR_SECURITY;

	caps.core_abi_version = core_caps.abi_version;
	caps.max_templates = 0;
	caps.max_tensors = core_caps.max_tensors;
	caps.reserved[0] = core_caps.reserved[0];
    caps.reserved[1] = PTA_TNB_GEMM_M_MAX;
    caps.reserved[2] = PTA_TNB_GEMM_A_MAX;
	TEE_MemMove(params[0].memref.buffer, &caps, sizeof(caps));
	params[0].memref.size = sizeof(caps);
	return TEE_SUCCESS;
}

TEE_Result llm_tz_tnb_get_profile(struct llm_tz_tnb_client *session, uint32_t types,
			      TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);
	struct pta_tnb_status status = { 0 };
	struct tnb_ta_profile out = { 0 };
	struct pta_tnb_batch_profile batch = { 0 };
	TEE_Param call[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;

	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	if (params[0].memref.size < sizeof(out)) {
		params[0].memref.size = sizeof(out);
		return TEE_ERROR_SHORT_BUFFER;
	}
	res = get_core_status(session, &status);
	if (res)
		return res;
	if (status.profile.version != PTA_TNB_PROFILE_VERSION ||
	    !status.profile.counter_frequency)
		return TEE_ERROR_SECURITY;

	call[0].memref.buffer = &batch;
	call[0].memref.size = sizeof(batch);
	res = core_invoke(session, PTA_TNB_CMD_GET_BATCH_PROFILE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT, 0, 0, 0), call);
	if (res)
		return res;
	if (batch.version != PTA_TNB_BATCH_PROFILE_VERSION ||
	    batch.counter_frequency != status.profile.counter_frequency)
		return TEE_ERROR_BAD_STATE;
	out.batch_calls = batch.calls;
	out.batch_ticks = batch.ticks;
	out.batch_setup_ticks = batch.setup_ticks;
	out.batch_map_ticks = batch.map_ticks;
	out.batch_cache_ticks = batch.cache_ticks;
	out.batch_cache_bytes = batch.cache_bytes;
	out.batch_map_pages = batch.map_pages;
	out.batch_register_calls = batch.register_calls;
	out.batch_register_ticks = batch.register_ticks;
	out.batch_register_pages = batch.register_pages;
	out.batch_register_cache_bytes = batch.register_cache_bytes;
    out.core_group_calls = batch.group_calls;
    out.core_group_jobs = batch.group_jobs;
    out.begin_clear_ticks = batch.begin_clear_ticks;
    out.begin_clean_ticks = batch.begin_clean_ticks;
    out.close_mmu_ticks = batch.close_mmu_ticks;
    out.close_clear_ticks = batch.close_clear_ticks;
    out.close_restore_ticks = batch.close_restore_ticks;
    out.config_ticks = batch.config_ticks;
    out.input_ticks = batch.input_ticks;
    out.output_ticks = batch.output_ticks;


	out.version = TNB_TA_PROFILE_VERSION;
    out.group_calls = batch.group_calls;
    out.group_jobs = batch.group_jobs;
	out.counter_frequency = status.profile.counter_frequency;
	out.prepare_calls = status.profile.prepare_calls;
	out.prepare_ticks = status.profile.prepare_ticks;
	out.reprepare_calls = status.profile.reprepare_calls;
	out.reprepare_ticks = status.profile.reprepare_ticks;
	out.activate_calls = status.profile.activate_calls;
	out.activate_ticks = status.profile.activate_ticks;
	out.run_calls = status.profile.run_calls;
	out.run_ticks = status.profile.run_ticks;
	out.poll_calls = status.profile.poll_calls;
	out.poll_ticks = status.profile.poll_ticks;
	out.close_calls = status.profile.close_calls;
	out.close_ticks = status.profile.close_ticks;
	out.weight_remap_calls = status.profile.weight_remap_calls;
	out.weight_remap_ticks = status.profile.weight_remap_ticks;
	out.slot_prepare_calls = status.profile.slot_prepare_calls;
	out.slot_prepare_ticks = status.profile.slot_prepare_ticks;
	out.slot_prepare_cold_calls = status.profile.slot_prepare_cold_calls;
	out.slot_prepare_cached_calls = status.profile.slot_prepare_cached_calls;
	out.slot_repatch_calls = status.profile.slot_repatch_calls;
	out.slot_repatch_ticks = status.profile.slot_repatch_ticks;
	out.slot_set_calls = status.profile.slot_set_calls;
	out.slot_set_ticks = status.profile.slot_set_ticks;
	out.slot_select_calls = status.profile.slot_select_calls;
	out.slot_select_ticks = status.profile.slot_select_ticks;
	out.fused_slot_select_calls =
		status.profile.fused_slot_select_calls;
	out.fused_slot_select_ticks =
		status.profile.fused_slot_select_ticks;
	out.chain_calls = status.profile.chain_calls;
	out.chain_ticks = status.profile.chain_ticks;
	out.chain_jobs = status.profile.chain_jobs;
	out.chain_rows = status.profile.chain_rows;
	TEE_MemMove(params[0].memref.buffer, &out, sizeof(out));
	params[0].memref.size = sizeof(out);
	return TEE_SUCCESS;
}

static TEE_Result get_core_status(struct llm_tz_tnb_client *session,
				  struct pta_tnb_status *status)
{
	TEE_Param params[4] = { 0 };

	params[0].memref.buffer = status;
	params[0].memref.size = sizeof(*status);
	return core_invoke(session, PTA_TNB_CMD_GET_STATUS,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), params);
}

static TEE_Result generic_failure(struct llm_tz_tnb_client *session,
                                  uint32_t phase, TEE_Result res,
                                  struct llm_tz_tnb_failure *report)
{
    struct pta_tnb_status status = { 0 };
    TEE_MemFill(report, 0, sizeof(*report));
    report->phase = phase;
    report->result = res;
    /* GET_STATUS copies saved state, including the pre-reset snapshot.
     * It does not read MMIO and remains available after LOCKED. */
    if (!get_core_status(session, &status)) {
        report->version = LLM_TZ_TNB_FAILURE_VERSION;
        if (phase == TNB_TA_FAILURE_PHASE_RUN && status.stage == PTA_TNB_STAGE_SUBMITTED &&
            status.failure.valid) {
            report->debug.command_valid = 1;
            for (uint32_t i = 0; i < 3; i++) {
                uint32_t offset = i == 2 ? 5 : i;
                report->debug.command_expected[i] = status.debug[PTA_TNB_DEBUG_PATCH_INPUT + i];
                report->debug.command_pre[i] = status.debug[PTA_TNB_DEBUG_PRE_CMD_INPUT + offset];
                report->debug.command_failure[i] = status.debug[PTA_TNB_DEBUG_POST_CMD_INPUT + offset];
            }
        }
        for (uint32_t i = 0; i < 5; i++) {
            uint32_t offset = i < 3 ? i : i + 1;
            report->debug.pre[i] = status.debug[PTA_TNB_DEBUG_PRE_STATUS + offset];
            report->debug.launch[i] = status.debug[PTA_TNB_DEBUG_POST_STATUS + offset];
        }
        /* Copy already saved samples; no additional MMIO reads. */
        for (uint32_t i = 0; i < 6; i++) {
            report->debug.pc[0][i] = status.debug[PTA_TNB_DEBUG_PRE_STATUS + i];
            report->debug.pc[1][i] = status.debug[PTA_TNB_DEBUG_PRE_CMD_INPUT + i];
            report->debug.pc[2][i] = status.debug[PTA_TNB_DEBUG_POST_STATUS + i];
        }
        for (uint32_t phase_index = 0; phase_index < 5; phase_index++) {
            for (uint32_t i = 0; i < 3; i++)
                report->debug.bank[phase_index][i] = status.debug[PTA_TNB_DEBUG_BANK_PRE + phase_index * 3 + i];
            report->debug.enable[phase_index] = status.debug[PTA_TNB_DEBUG_ENABLE_PRE + phase_index];
        }
        report->debug.bank_valid = status.debug[PTA_TNB_DEBUG_BANK_VALID];
        report->debug.poll_count = status.debug[PTA_TNB_DEBUG_POLL_COUNT];
        for (uint32_t i = 0; i < 8; i++)
            for (uint32_t j = 0; j < 3; j++)
                report->debug.poll[i][j] = status.debug[PTA_TNB_DEBUG_POLL_HISTORY + i * 3 + j];
        for (uint32_t i = 0; i < 8; i++)
            report->debug.probe[i] = status.debug[i < 4 ? 52 + i : 55 + i];
        for (uint32_t i = 0; i < 4; i++)
            report->debug.install_dte_xor[i] = status.debug[PTA_TNB_DEBUG_DTE_READBACK0 + i] ^ status.debug[PTA_TNB_DEBUG_DTE_WRITTEN];
        for (uint32_t i = 0; i < 112; i++)
            report->debug.selected_command[i] = (uint64_t)status.debug[134 + i*2] |
                ((uint64_t)status.debug[135 + i*2] << 32);
        for (uint32_t phase_index = 0; phase_index < 4; phase_index++)
            for (uint32_t i = 0; i < 6; i++)
                report->debug.address_regs[phase_index][i] = status.debug[358 + phase_index*6 + i];
        report->debug.install_dte_expected = status.debug[PTA_TNB_DEBUG_DTE_WRITTEN];
        report->debug.address_valid = status.debug[382];
        for (uint32_t i = 0; i < 4; i++)
            report->debug.failure_dte[i] = status.debug[383+i];
        report->debug.pre_mask = status.debug[PTA_TNB_DEBUG_NPU_MASK];
        report->debug.op_enable = status.debug[PTA_TNB_DEBUG_OP_ENABLE_READBACK];
        for (uint32_t i = 0; i < 4; i++) {
            report->debug.iommu_raw[i] = status.debug[PTA_TNB_DEBUG_IOMMU_RAW0 + i];
            report->debug.iommu_irq[i] = status.debug[PTA_TNB_DEBUG_IOMMU_IRQ0 + i];
            report->debug.iommu_fault_iova[i] = status.debug[PTA_TNB_DEBUG_IOMMU_FAULT_ADDR0 + i];
        }
        report->state = status.state; report->stage = status.stage;
        report->fault = status.fault;
        report->npu_status = status.npu_status;
        report->npu_raw_status = status.npu_raw_status;
        TEE_MemMove(report->iommu_status, status.iommu_status,
                    sizeof(report->iommu_status));
        TEE_MemMove(&report->last_success, &status.last_success,
                    sizeof(report->last_success));
        TEE_MemMove(&report->failure, &status.failure, sizeof(report->failure));
        /* Failure trace captures only IRQ/raw/task/address. On SUBMITTED
         * poll failures, capture_run_status saved amount/control separately
         * before enter_locked; pointer fields were never captured. */
        if (status.stage == PTA_TNB_STAGE_SUBMITTED &&
            status.failure.valid) {
            report->failure.core[0].data_amount = status.reserved[2];
            report->failure.core[0].task_control = status.reserved[3];
        }
        for (uint32_t n = 0; n < LLM_TZ_TNB_FAILURE_CORE_COUNT; n++) {
            report->core_int_status[n] = status.failure.core[n].int_status;
            report->core_int_raw_status[n] = status.failure.core[n].int_raw_status;
            report->core_task_status[n] = status.failure.core[n].task_status;
            report->core_data_addr[n] = status.failure.core[n].data_addr;
        }
    }
    return res;
}

static TEE_Result open_core(struct llm_tz_tnb_client *client)
{
    const TEE_UUID uuid = PTA_TNB_UUID;
    struct pta_tnb_caps caps = { 0 };
    TEE_Param params[4] = { 0 };
    uint32_t origin = TEE_ORIGIN_TEE;
    TEE_Result res;

    res = TEE_OpenTASession(&uuid, TEE_TIMEOUT_INFINITE, 0, NULL,
                          &client->session, &origin);
    if (res)
        return res;
    params[0].memref.buffer = &caps;
    params[0].memref.size = sizeof(caps);
    res = TEE_InvokeTACommand(client->session, TEE_TIMEOUT_INFINITE,
                             PTA_TNB_CMD_GET_CAPS,
                             TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,0,0,0),
                             params, &origin);
    if (res || !valid_core_caps(&caps)) {
        TEE_CloseTASession(client->session);
        client->session = TEE_HANDLE_NULL;
        return res ? res : TEE_ERROR_SECURITY;
    }
    return TEE_SUCCESS;
}

void llm_tz_tnb_close(struct llm_tz_tnb_client *client)
{
	if (!client || client->session == TEE_HANDLE_NULL)
		return;
	TEE_CloseTASession(client->session);
	client->session = TEE_HANDLE_NULL;
}

TEE_Result llm_tz_tnb_register_weight(struct llm_tz_tnb_client *client,
                                      TEE_Param b, uint32_t *handle)
{
    TEE_Param params[4] = { 0 };
    TEE_Result res;
    params[0] = b;
    res = core_invoke(client, PTA_TNB_CMD_REGISTER_WEIGHT,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,TEE_PARAM_TYPE_VALUE_OUTPUT,0,0), params);
    if (!res)
        *handle = params[1].value.a;
    return res;
}

TEE_Result llm_tz_tnb_begin_registered(struct llm_tz_tnb_client *client,
                                      const struct pta_tnb_gemm_batch *batch,
                                      const uint32_t handles[3])
{
    TEE_Param params[4] = { 0 };
    TEE_Result res;

    params[0].memref.buffer = (void *)batch;
    params[0].memref.size = sizeof(*batch) + (size_t)batch->count * sizeof(batch->job[0]);
    for (uint32_t i = 0; i < 3; i++)
        params[i + 1].value.a = handles[i];
    res = core_invoke(client, PTA_TNB_CMD_PREPARE_REGISTERED_BATCH,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,TEE_PARAM_TYPE_VALUE_INPUT,
                       TEE_PARAM_TYPE_VALUE_INPUT,TEE_PARAM_TYPE_VALUE_INPUT), params);
    if (res)
        return res;
    res = core_invoke(client, PTA_TNB_CMD_ACTIVATE, TEE_PARAM_TYPES(0,0,0,0), NULL);
    if (res && core_invoke(client, PTA_TNB_CMD_CLOSE, TEE_PARAM_TYPES(0,0,0,0), NULL))
        return TEE_ERROR_SECURITY;
    return res;
}

/* Success returns only the PTA's compact result; diagnostics are failure-only. */
TEE_Result llm_tz_tnb_group(struct llm_tz_tnb_client *client, uint32_t first,
                           uint32_t count, uint32_t m, void *a, size_t a_size,
                           void *c, size_t c_size, struct llm_tz_tnb_failure *failure,
                           uint32_t *failed_job)
{
    struct pta_tnb_group_result result = { 0 };
    TEE_Param params[4] = { 0 };
    TEE_Result res;

    if (!count || count > PTA_TNB_GEMM_GROUP_MAX_JOBS || !m || m > PTA_TNB_GEMM_M_MAX ||
        !failure || !failed_job)
        return TEE_ERROR_BAD_PARAMETERS;
    *failed_job = first;
    failure->version = 0;
    params[0].value.a = first; params[0].value.b = (count << 16) | m;
    params[1].memref.buffer = a; params[1].memref.size = a_size;
    params[2].memref.buffer = c; params[2].memref.size = c_size;
    params[3].memref.buffer = &result; params[3].memref.size = sizeof(result);
    res = core_invoke(client, PTA_TNB_CMD_EXEC_GEMM_GROUP,
        TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT,
                       TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT), params);
    if (!res)
        return TEE_SUCCESS;
    /* First tile of the failed wave; no failed wave output is consumed. */
    *failed_job = first + result.completed;
    return generic_failure(client,
        result.phase == PTA_TNB_GROUP_RUN ? TNB_TA_FAILURE_PHASE_RUN :
            TNB_TA_FAILURE_PHASE_REPREPARE, res, failure);
}

TEE_Result llm_tz_tnb_end(struct llm_tz_tnb_client *client)
{
    return core_invoke(client, PTA_TNB_CMD_CLOSE, TEE_PARAM_TYPES(0,0,0,0), NULL);
}
