#include <tee_internal_api.h>
#include <pta_tnb.h>

#include "tnb_ta.h"

#define LAYER_TA_UUID \
	{ 0x8aaaf200, 0x2450, 0x4d0e, \
	  { 0x8f, 0x0b, 0x2b, 0x55, 0x56, 0x6d, 0x11, 0x01 } }

struct tnb_session {
	TEE_TASessionHandle core;
};

static TEE_Result check_client(void)
{
	const TEE_UUID allowed = LAYER_TA_UUID;
	TEE_Identity client = { };
	TEE_Result res = TEE_GetPropertyAsIdentity(
		TEE_PROPSET_CURRENT_CLIENT, "gpd.client.identity", &client);

	if (res)
		return res;
	if (client.login != TEE_LOGIN_TRUSTED_APP ||
	    TEE_MemCompare(&client.uuid, &allowed, sizeof(allowed)))
		return TEE_ERROR_ACCESS_DENIED;
	return TEE_SUCCESS;
}

static TEE_Result invoke_core(struct tnb_session *session, uint32_t command,
			      uint32_t types, TEE_Param params[4])
{
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res;

	res = TEE_InvokeTACommand(session->core, TEE_TIMEOUT_INFINITE,
				  command, types, params, &origin);
	if (res == TEE_ERROR_OUT_OF_MEMORY)
		EMSG("TNB core command=%u OOM origin=%u", command, origin);
	return res;
}

static TEE_Result get_caps(struct tnb_session *session, uint32_t types,
			   TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE,
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
	struct pta_tnb_caps core_caps = { };
	struct tnb_ta_caps caps = {
		.abi_version = TNB_TA_ABI_VERSION,
		.features = TNB_TA_CAP_CALLER_BOUND | TNB_TA_CAP_CORE_BACKEND |
			    TNB_TA_CAP_GEMM,
		.core_abi_version = PTA_TNB_ABI_VERSION,
		.max_modes = 1,
		.max_tensors = 3,
	};
	TEE_Param core[4] = { };
	TEE_Result res;

	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	if (params[0].memref.size < sizeof(caps)) {
		params[0].memref.size = sizeof(caps);
		return TEE_ERROR_SHORT_BUFFER;
	}
	core[0].memref.buffer = &core_caps;
	core[0].memref.size = sizeof(core_caps);
	res = invoke_core(session, PTA_TNB_CMD_GET_CAPS,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), core);
	if (res)
		return res;
	if (core_caps.abi_version != PTA_TNB_ABI_VERSION ||
	    !(core_caps.features & PTA_TNB_CAP_GEMM) ||
	    core_caps.mode != PTA_TNB_GEMM_W8A8_SINGLE)
		return TEE_ERROR_SECURITY;
	caps.mode = core_caps.mode;
	caps.n_min = core_caps.n_min;
	caps.n_max = core_caps.n_max;
	caps.n_align = core_caps.n_align;
	caps.b_max = core_caps.b_max;
	TEE_MemMove(params[0].memref.buffer, &caps, sizeof(caps));
	params[0].memref.size = sizeof(caps);
	return TEE_SUCCESS;
}

static TEE_Result begin(struct tnb_session *session, uint32_t types,
			TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INOUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT);
	struct tnb_ta_batch *request = params[0].memref.buffer;
	struct pta_tnb_batch batch = { };
	TEE_Param p[4] = { };
	TEE_Result res;
	uint32_t i;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    !request->job_count || request->job_count > TNB_TA_MAX_JOBS ||
	    !request->b_count || request->b_count > TNB_TA_MAX_B_INPUTS)
		return TEE_ERROR_BAD_PARAMETERS;
	request->oom_stage = 2;
	batch.oom_stage = 2;
	batch.job_count = request->job_count;
	batch.b_count = request->b_count;
	for (i = 0; i < request->job_count; i++) {
		const struct tnb_ta_gemm *g = &request->job[i].gemm;

		if (g->abi_version != TNB_TA_ABI_VERSION)
			return TEE_ERROR_BAD_PARAMETERS;
		batch.job[i].gemm.abi_version = PTA_TNB_ABI_VERSION;
		batch.job[i].gemm.mode = g->mode;
		batch.job[i].gemm.m = g->m;
		batch.job[i].gemm.k = g->k;
		batch.job[i].gemm.n = g->n;
		batch.job[i].b_index = request->job[i].b_index;
		batch.job[i].b_offset = request->job[i].b_offset;
	}
	p[0].memref.buffer = &batch;
	p[0].memref.size = sizeof(batch);
	for (i = 0; i < request->b_count; i++)
		p[i + 1] = params[i + 1];
	res = invoke_core(session, PTA_TNB_CMD_PREPARE_BATCH, types, p);
	request->oom_stage = batch.oom_stage;
	request->oom_size = batch.oom_size;
	if (res)
		return res;
	request->oom_stage = 8;
	res = invoke_core(session, PTA_TNB_CMD_ACTIVATE, 0, p);
	if (res && res != TEE_ERROR_SECURITY) {
		TEE_Result close_res = invoke_core(session, PTA_TNB_CMD_CLOSE, 0, p);

		if (close_res)
			return close_res;
	}
	return res;
}

static TEE_Result step(struct tnb_session *session, uint32_t types,
		       TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_VALUE_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE);
	struct pta_tnb_status status = { };
	TEE_Param p[4] = { };
	TEE_Result res;

	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	p[0] = params[0];
	p[1] = params[1];
	res = invoke_core(session, PTA_TNB_CMD_UPDATE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), p);
	if (res)
		return res;
	TEE_MemFill(p, 0, sizeof(p));
	p[0] = params[2];
	p[1].memref.buffer = &status;
	p[1].memref.size = sizeof(status);
	res = invoke_core(session, PTA_TNB_CMD_RUN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), p);
	params[2].memref.size = p[0].memref.size;
	return res;
}

static TEE_Result gemm_core(struct tnb_session *session,
			    const struct tnb_ta_gemm *request,
			    TEE_Param params[4], uint32_t count,
			    uint32_t *completed)
{
	TEE_Param core[4] = { };
	struct pta_tnb_gemm desc = { };
	struct pta_tnb_status status = { };
	TEE_Result res;
	bool prepared = false;
	uint32_t i;

	if (request->abi_version != TNB_TA_ABI_VERSION ||
	    request->mode != TNB_TA_GEMM_W8A8_SINGLE ||
	    !params[1].memref.buffer || !params[2].memref.buffer ||
	    !params[3].memref.buffer)
		return TEE_ERROR_BAD_PARAMETERS;
	if (params[3].memref.size < sizeof(status))
		return TEE_ERROR_SHORT_BUFFER;

	desc.abi_version = PTA_TNB_ABI_VERSION;
	desc.mode = request->mode;
	desc.m = request->m;
	desc.k = request->k;
	desc.n = request->n;
	core[0].memref.buffer = &desc;
	core[0].memref.size = sizeof(desc);
	core[1] = params[1];
	core[2] = params[2];
	res = invoke_core(session, PTA_TNB_CMD_GEMM,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE), core);
	if (res)
		return res;
	prepared = true;
	res = invoke_core(session, PTA_TNB_CMD_ACTIVATE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), core);
	if (res)
		goto out;

	TEE_MemFill(core, 0, sizeof(core));
	core[0].memref.buffer = params[3].memref.buffer;
	core[0].memref.size = params[3].memref.size;
	core[1].memref.buffer = &status;
	core[1].memref.size = sizeof(status);
	for (i = 0; i < count; i++) {
		res = invoke_core(session, PTA_TNB_CMD_RUN,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
					TEE_PARAM_TYPE_MEMREF_OUTPUT,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), core);
		if (res)
			break;
		if (completed)
			(*completed)++;
	}
	if (!res)
		params[3].memref.size = core[0].memref.size;
out:
	if (prepared && res != TEE_ERROR_SECURITY) {
		TEE_Result close_res;

		TEE_MemFill(core, 0, sizeof(core));
		close_res = invoke_core(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), core);
		if (close_res)
			res = close_res;
	}
	return res;
}

static TEE_Result gemm(struct tnb_session *session, uint32_t types,
		       TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);

	if (types != expected || !params[0].memref.buffer ||
	    params[0].memref.size != sizeof(struct tnb_ta_gemm))
		return TEE_ERROR_BAD_PARAMETERS;
	return gemm_core(session, params[0].memref.buffer, params, 1, NULL);
}

static TEE_Result repeat_run(struct tnb_session *session, uint32_t types,
			     TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INOUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
	struct tnb_ta_repeat_run *request = params[0].memref.buffer;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request))
		return TEE_ERROR_BAD_PARAMETERS;
	request->completed = 0;
	return gemm_core(session, &request->gemm, params,
			 TNB_TA_REPEAT_COUNT, &request->completed);
}

static TEE_Result repeat_full(struct tnb_session *session, uint32_t types,
			      TEE_Param params[4], uint32_t runs)
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INOUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
	struct tnb_ta_repeat_run *request = params[0].memref.buffer;
	TEE_Result res;
	uint32_t i;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request))
		return TEE_ERROR_BAD_PARAMETERS;
	request->completed = 0;
	for (i = 0; i < TNB_TA_REPEAT_COUNT; i++) {
		res = gemm_core(session, &request->gemm, params, runs, NULL);
		if (res)
			return res;
		request->completed++;
	}
	return TEE_SUCCESS;
}

static TEE_Result check_hw(struct tnb_session *session,
			   struct tnb_ta_repeat_run *request,
			   struct pta_tnb_hw_state baseline[3],
			   struct pta_tnb_gemm *desc, TEE_Param *b,
			   uint32_t cycle, uint32_t boundary)
{
	struct pta_tnb_hw_state current = { };
	TEE_Param core[4] = { };
	TEE_Result res;
	size_t n;
	size_t word;
	size_t slot = boundary - 1;

	core[0].memref.buffer = &current;
	core[0].memref.size = sizeof(current);
	core[1].memref.buffer = desc;
	core[1].memref.size = sizeof(*desc);
	core[2] = *b;
	res = invoke_core(session, PTA_TNB_CMD_READ_HW,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE), core);
	if (res)
		return res;
	if (current.memory_area) {
		request->memory_area = current.memory_area;
		request->memory_index = current.memory_index;
		request->expected = current.memory_expected;
		request->actual = current.memory_actual;
		if (current.memory_area != PTA_TNB_WORK_COMMAND) {
			request->expected &= 0xf;
			request->actual &= 0xf;
		}
		goto different;
	}
	if (boundary == TNB_TA_BOUNDARY_ACTIVATE) {
		request->work_checked = cycle;
		if (cycle > 1 &&
		    (TEE_MemCompare(baseline[slot].a_pte, current.a_pte,
				    sizeof(current.a_pte)) ||
		     TEE_MemCompare(baseline[slot].c_pte, current.c_pte,
				    sizeof(current.c_pte)))) {
			request->backing_changes++;
			request->last_backing_change = cycle;
		}
		TEE_MemMove(baseline[slot].a_pte, current.a_pte,
			    sizeof(current.a_pte));
		TEE_MemMove(baseline[slot].c_pte, current.c_pte,
			    sizeof(current.c_pte));
	}
	/* Replace the cold first-cycle snapshot with cycle two's warm state. */
	if (cycle <= 2) {
		baseline[slot] = current;
		return TEE_SUCCESS;
	}
	for (word = 0; word < PTA_TNB_HW_NPU_WORDS; word++) {
		/* RUN reprograms these task pointers before PC_OP_EN. */
		if (word == 8 || word == 9)
			continue;
		if (baseline[slot].npu[word] == current.npu[word])
			continue;
		request->reg = word;
		request->expected = baseline[slot].npu[word];
		request->actual = current.npu[word];
		goto different;
	}
	for (n = 0; n < PTA_TNB_HW_IOMMUS; n++) {
		for (word = 0; word < PTA_TNB_HW_IOMMU_WORDS; word++) {
			if (baseline[slot].iommu[n][word] ==
			    current.iommu[n][word])
				continue;
			request->reg = PTA_TNB_HW_NPU_WORDS +
				n * PTA_TNB_HW_IOMMU_WORDS + word;
			request->expected = baseline[slot].iommu[n][word];
			request->actual = current.iommu[n][word];
			goto different;
		}
	}
	return TEE_SUCCESS;
different:
	request->difference = 1;
	request->cycle = cycle;
	request->boundary = boundary;
	return TEE_ERROR_BAD_STATE;
}

static TEE_Result repeat_check(struct tnb_session *session, uint32_t types,
			       TEE_Param params[4], uint32_t command)
{
	bool fixed_command = command == TNB_TA_CMD_REPEAT_COMMAND;
	bool cycle_zap = command == TNB_TA_CMD_REPEAT_ZAP;
	bool cycle_zap_on = command == TNB_TA_CMD_REPEAT_ZAP_ON;
	bool cycle_zap0 = command == TNB_TA_CMD_REPEAT_ZAP0;
	bool cycle_zap1 = command == TNB_TA_CMD_REPEAT_ZAP1;
	bool cycle_zap_cmd = command == TNB_TA_CMD_REPEAT_ZAP_CMD;
	bool cycle_paging = command == TNB_TA_CMD_REPEAT_PAGING || cycle_zap;
	bool fixed_active = command == TNB_TA_CMD_REPEAT_CLEAR || cycle_paging ||
			    cycle_zap_on || cycle_zap0 || cycle_zap1 || cycle_zap_cmd;
	bool fixed_secure = command == TNB_TA_CMD_REPEAT_IOMMU;
	bool fixed_irq = command == TNB_TA_CMD_REPEAT_IRQ || fixed_secure;
	bool fixed_work = command == TNB_TA_CMD_REPEAT_HANDOFF || fixed_irq ||
			  fixed_active;
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INOUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
	struct tnb_ta_repeat_run *request = params[0].memref.buffer;
	struct pta_tnb_hw_state baseline[3] = { };
	struct pta_tnb_gemm desc = { };
	struct pta_tnb_status status = { };
	TEE_Param core[4] = { };
	TEE_Result res = TEE_SUCCESS;
	uint32_t cycle;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    request->gemm.abi_version != TNB_TA_ABI_VERSION ||
	    request->gemm.mode != TNB_TA_GEMM_W8A8_SINGLE ||
	    !params[1].memref.buffer || !params[2].memref.buffer ||
	    !params[3].memref.buffer ||
	    params[3].memref.size < sizeof(status))
		return TEE_ERROR_BAD_PARAMETERS;
	request->completed = 0;
	request->pre_run_checked = 0;
	request->difference = 0;
	request->memory_area = 0;
	request->work_checked = 0;
	request->backing_changes = 0;
	request->last_backing_change = 0;
	desc.abi_version = PTA_TNB_ABI_VERSION;
	desc.mode = request->gemm.mode;
	desc.m = request->gemm.m;
	desc.k = request->gemm.k;
	desc.n = request->gemm.n;
	for (cycle = 1; cycle <= TNB_TA_REPEAT_COUNT; cycle++) {
		TEE_Result close_res;

		TEE_MemFill(core, 0, sizeof(core));
		core[0].memref.buffer = &desc;
		core[0].memref.size = sizeof(desc);
		core[1] = params[1];
		core[2] = params[2];
		if (!fixed_work || cycle == 1) {
			res = invoke_core(session,
			fixed_command && cycle > 1 ? PTA_TNB_CMD_GEMM_REUSE :
						    PTA_TNB_CMD_GEMM,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
					TEE_PARAM_TYPE_MEMREF_INPUT,
					TEE_PARAM_TYPE_MEMREF_INPUT,
					TEE_PARAM_TYPE_NONE), core);
		}
		if (res)
			return res;
		if (!fixed_active || cycle == 1)
			res = invoke_core(session, PTA_TNB_CMD_ACTIVATE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE), core);
		if (res)
			goto close;
		res = check_hw(session, request, baseline, &desc, &params[2], cycle,
			       TNB_TA_BOUNDARY_ACTIVATE);
		if (res)
			goto close;
		request->pre_run_checked = cycle;
		TEE_MemFill(core, 0, sizeof(core));
		core[0].memref.buffer = params[3].memref.buffer;
		core[0].memref.size = params[3].memref.size;
		core[1].memref.buffer = &status;
		core[1].memref.size = sizeof(status);
		res = invoke_core(session, PTA_TNB_CMD_RUN,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
					TEE_PARAM_TYPE_MEMREF_OUTPUT,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE), core);
		if (res)
			goto close;
		res = check_hw(session, request, baseline, &desc, &params[2], cycle,
			       TNB_TA_BOUNDARY_RUN);
close:
		if (res == TEE_ERROR_SECURITY)
			return res;
		TEE_MemFill(core, 0, sizeof(core));
		close_res = invoke_core(session,
			cycle_zap_cmd && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_ZAP_CMD :
			cycle_zap1 && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_ZAP1 :
			cycle_zap0 && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_ZAP0 :
			cycle_zap_on && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_ZAP_ON :
			cycle_zap && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_ZAP :
			cycle_paging && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_PAGING :
			fixed_active && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CYCLE_IRQ :
			fixed_secure && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_SUSPEND_SECURE :
			fixed_irq && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_SUSPEND_MASKED :
			fixed_work && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_SUSPEND :
			fixed_command && !res && cycle < TNB_TA_REPEAT_COUNT ?
				PTA_TNB_CMD_CLOSE_KEEP : PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE), core);
		if (close_res)
			return close_res;
		if (res)
			return res;
		/* The final real CLOSE has a different MMU baseline than CYCLE_IRQ. */
		if (fixed_active && cycle == TNB_TA_REPEAT_COUNT) {
			request->completed = cycle;
			break;
		}
		res = check_hw(session, request, baseline, &desc, &params[2], cycle,
			       TNB_TA_BOUNDARY_CLOSE);
		if (res) {
			if (fixed_work && cycle < TNB_TA_REPEAT_COUNT) {
				close_res = invoke_core(session, PTA_TNB_CMD_CLOSE,
					TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
							TEE_PARAM_TYPE_NONE,
							TEE_PARAM_TYPE_NONE,
							TEE_PARAM_TYPE_NONE), core);
				if (close_res)
					return close_res;
			}
			return res;
		}
		request->completed = cycle;
	}
	return TEE_SUCCESS;
}

static TEE_Result repeat_prepare(struct tnb_session *session, uint32_t types,
				 TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INOUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
	struct tnb_ta_repeat_run *request = params[0].memref.buffer;
	struct pta_tnb_gemm desc = { };
	TEE_Param core[4] = { };
	TEE_Result res;
	uint32_t i;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request))
		return TEE_ERROR_BAD_PARAMETERS;
	request->completed = 0;
	desc.abi_version = PTA_TNB_ABI_VERSION;
	desc.mode = request->gemm.mode;
	desc.m = request->gemm.m;
	desc.k = request->gemm.k;
	desc.n = request->gemm.n;
	core[0].memref.buffer = &desc;
	core[0].memref.size = sizeof(desc);
	core[1] = params[1];
	core[2] = params[2];
	for (i = 0; i < TNB_TA_REPEAT_COUNT; i++) {
		res = invoke_core(session, PTA_TNB_CMD_GEMM,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
					TEE_PARAM_TYPE_MEMREF_INPUT,
					TEE_PARAM_TYPE_MEMREF_INPUT,
					TEE_PARAM_TYPE_NONE), core);
		if (res)
			return res;
		res = invoke_core(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE), core);
		if (res)
			return res;
		request->completed++;
	}
	return TEE_SUCCESS;
}

static TEE_Result get_status(struct tnb_session *session, uint32_t types,
			     TEE_Param params[4])
{
	return invoke_core(session, PTA_TNB_CMD_GET_STATUS, types, params);
}

TEE_Result TA_CreateEntryPoint(void)
{
	return TEE_SUCCESS;
}

void TA_DestroyEntryPoint(void)
{
}

TEE_Result TA_OpenSessionEntryPoint(uint32_t types, TEE_Param params[4],
				    void **session)
{
	const TEE_UUID uuid = PTA_TNB_UUID;
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
	struct tnb_session *ctx;
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res;

	(void)params;
	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	res = check_client();
	if (res)
		return res;
	ctx = TEE_Malloc(sizeof(*ctx), TEE_MALLOC_FILL_ZERO);
	if (!ctx)
		return TEE_ERROR_OUT_OF_MEMORY;
	res = TEE_OpenTASession(&uuid, TEE_TIMEOUT_INFINITE, 0, NULL,
				&ctx->core, &origin);
	if (res) {
		TEE_Free(ctx);
		return res;
	}
	*session = ctx;
	return TEE_SUCCESS;
}

void TA_CloseSessionEntryPoint(void *session)
{
	struct tnb_session *ctx = session;

	if (!ctx)
		return;
	TEE_CloseTASession(ctx->core);
	TEE_MemFill(ctx, 0, sizeof(*ctx));
	TEE_Free(ctx);
}

TEE_Result TA_InvokeCommandEntryPoint(void *session, uint32_t command,
				      uint32_t types, TEE_Param params[4])
{
	if (!session)
		return TEE_ERROR_BAD_STATE;
	switch (command) {
	case TNB_TA_CMD_GET_CAPS:
		return get_caps(session, types, params);
	case TNB_TA_CMD_GEMM:
		return gemm(session, types, params);
	case TNB_TA_CMD_BEGIN:
		return begin(session, types, params);
	case TNB_TA_CMD_STEP:
		return step(session, types, params);
	case TNB_TA_CMD_END:
		return invoke_core(session, PTA_TNB_CMD_CLOSE, types, params);
	case TNB_TA_CMD_REPEAT_RUN:
		return repeat_run(session, types, params);
	case TNB_TA_CMD_REPEAT_FULL:
		return repeat_full(session, types, params, 1);
	case TNB_TA_CMD_REPEAT_CHECK:
	case TNB_TA_CMD_REPEAT_COMMAND:
	case TNB_TA_CMD_REPEAT_HANDOFF:
	case TNB_TA_CMD_REPEAT_IRQ:
	case TNB_TA_CMD_REPEAT_IOMMU:
	case TNB_TA_CMD_REPEAT_CLEAR:
	case TNB_TA_CMD_REPEAT_PAGING:
	case TNB_TA_CMD_REPEAT_ZAP:
	case TNB_TA_CMD_REPEAT_ZAP_ON:
	case TNB_TA_CMD_REPEAT_ZAP0:
	case TNB_TA_CMD_REPEAT_ZAP1:
	case TNB_TA_CMD_REPEAT_ZAP_CMD:
		return repeat_check(session, types, params, command);
	case TNB_TA_CMD_REPEAT_PREPARE:
		return repeat_prepare(session, types, params);
	case TNB_TA_CMD_GET_STATUS:
		return get_status(session, types, params);
	default:
		return TEE_ERROR_NOT_SUPPORTED;
	}
}
