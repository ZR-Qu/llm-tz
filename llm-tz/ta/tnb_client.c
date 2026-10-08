#include <inttypes.h>
#include <tee_internal_api.h>
#include <pta_tnb.h>
#include "tnb_client.h"
#include "tnb_ta.h"

static TEE_Result invoke(struct llm_tz_tnb_client *client, uint32_t command,
			uint32_t types, TEE_Param params[4])
{
	const TEE_UUID uuid = TNB_TA_UUID;
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res;

	if (!client)
		return TEE_ERROR_BAD_PARAMETERS;
	if (client->session == TEE_HANDLE_NULL) {
		res = TEE_OpenTASession(&uuid, TEE_TIMEOUT_INFINITE, 0, NULL,
					&client->session, &origin);
		if (res) {
			EMSG("TNB open failed: res=%#" PRIx32 " origin=%#" PRIx32,
			     res, origin);
			return res;
		}
	}
	res = TEE_InvokeTACommand(client->session, TEE_TIMEOUT_INFINITE,
				  command, types, params, &origin);
	if (res)
		EMSG("TNB command=%" PRIu32 " failed: res=%#" PRIx32
		     " origin=%#" PRIx32, command, res, origin);
	return res;
}

void llm_tz_tnb_close(struct llm_tz_tnb_client *client)
{
	if (!client || client->session == TEE_HANDLE_NULL)
		return;
	TEE_CloseTASession(client->session);
	client->session = TEE_HANDLE_NULL;
}

TEE_Result llm_tz_tnb_get_caps(struct llm_tz_tnb_client *client,
			       uint32_t types, TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE,
		TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke(client, TNB_TA_CMD_GET_CAPS, types, params);
}

static TEE_Result invoke_gemm(struct llm_tz_tnb_client *client,
			      uint32_t command,
			      const struct tnb_ta_gemm *request,
			      uint32_t types, TEE_Param params[4])
{
	client->state = 0;
	client->stage = 0;
	client->fault = 0;
	TEE_MemFill(&client->diag, 0, sizeof(client->diag));
	TEE_MemFill(client->bank1, 0, sizeof(client->bank1));
	TEE_Result res = invoke(client, command, types, params);

	if (res) {
		struct pta_tnb_status status = { };
		TEE_Param p[4] = { };

		p[0].memref.buffer = &status;
		p[0].memref.size = sizeof(status);
		if (!invoke(client, TNB_TA_CMD_GET_STATUS,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE), p)) {
			client->state = status.state;
			client->stage = status.stage;
			client->fault = status.fault;
			if (status.fault == PTA_TNB_FAULT_TIMEOUT &&
			    status.failure.valid) {
				client->diag.valid = 1;
				client->diag.m = request->m;
				client->diag.k = request->k;
				client->diag.n = request->n;
				client->diag.irq = status.failure.core[0].int_status;
				client->diag.raw = status.failure.core[0].int_raw_status;
				client->diag.task = status.failure.core[0].task_status;
				client->diag.start_task =
					status.debug[PTA_TNB_DEBUG_AFTER_OP_ENABLE_TASK];
				client->diag.amount = status.reserved[2];
				client->diag.prev_seq = status.last_success.sequence;
				client->diag.prev_irq =
					status.last_success.core[0].int_status;
				client->diag.prev_raw =
					status.last_success.core[0].int_raw_status;
				client->diag.prev_task =
					status.last_success.core[0].task_status;
				TEE_MemMove(client->diag.iommu, status.iommu_status,
					    sizeof(client->diag.iommu));
				client->bank1[0] = status.iommu_status[1];
				client->bank1[1] = status.debug[PTA_TNB_DEBUG_IOMMU_RAW0 + 1];
				client->bank1[2] = status.debug[PTA_TNB_DEBUG_IOMMU_IRQ0 + 1];
				client->bank1[3] = status.debug[PTA_TNB_DEBUG_IOMMU_FAULT_ADDR0 + 1];
			}
		}
	}
	return res;
}

TEE_Result llm_tz_tnb_gemm(struct llm_tz_tnb_client *client,
			   uint32_t types, TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);

	if (!client || types != expected || !params[0].memref.buffer ||
	    params[0].memref.size != sizeof(struct tnb_ta_gemm) ||
	    !params[1].memref.buffer || !params[2].memref.buffer ||
	    !params[3].memref.buffer)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_gemm(client, TNB_TA_CMD_GEMM,
			   params[0].memref.buffer, types, params);
}

TEE_Result llm_tz_tnb_begin(struct llm_tz_tnb_client *client,
			    struct tnb_ta_batch *batch, TEE_Param b[3])
{
	TEE_Param p[4] = { };
	TEE_Result res;

	batch->oom_stage = 1;
	batch->oom_size = 0;
	p[0].memref.buffer = batch;
	p[0].memref.size = sizeof(*batch);
	for (uint32_t i = 0; i < batch->b_count; i++)
		p[i + 1] = b[i];
	res = invoke_gemm(client, TNB_TA_CMD_BEGIN, &batch->job[0].gemm,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_INPUT), p);
	if (!res)
		client->batch = *batch;
	return res;
}

TEE_Result llm_tz_tnb_step(struct llm_tz_tnb_client *client, uint32_t index,
			   uint32_t m, void *a, size_t a_size, void *c, size_t c_size)
{
	TEE_Param p[4] = { };
	struct tnb_ta_gemm request;

	if (index >= client->batch.job_count)
		return TEE_ERROR_BAD_PARAMETERS;
	request = client->batch.job[index].gemm;
	request.m = m;
	p[0].value.a = index;
	p[0].value.b = m;
	p[1].memref.buffer = a;
	p[1].memref.size = a_size;
	p[2].memref.buffer = c;
	p[2].memref.size = c_size;
	return invoke_gemm(client, TNB_TA_CMD_STEP, &request,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT, TEE_PARAM_TYPE_NONE), p);
}

TEE_Result llm_tz_tnb_end(struct llm_tz_tnb_client *client)
{
	TEE_Param p[4] = { };

	return invoke_gemm(client, TNB_TA_CMD_END, &client->batch.job[0].gemm, 0, p);
}

TEE_Result llm_tz_tnb_repeat(struct llm_tz_tnb_client *client,
			    uint32_t command, uint32_t types,
			    TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(
		TEE_PARAM_TYPE_MEMREF_INOUT, TEE_PARAM_TYPE_MEMREF_INPUT,
		TEE_PARAM_TYPE_MEMREF_INPUT, TEE_PARAM_TYPE_MEMREF_OUTPUT);
	struct tnb_ta_repeat_run *request = params[0].memref.buffer;

	if (!client || (command != TNB_TA_CMD_REPEAT_RUN &&
			 command != TNB_TA_CMD_REPEAT_FULL &&
			 command != TNB_TA_CMD_REPEAT_PREPARE &&
			 command != TNB_TA_CMD_REPEAT_CHECK &&
			 command != TNB_TA_CMD_REPEAT_COMMAND &&
			 command != TNB_TA_CMD_REPEAT_HANDOFF &&
			 command != TNB_TA_CMD_REPEAT_IRQ &&
			 command != TNB_TA_CMD_REPEAT_IOMMU &&
			 command != TNB_TA_CMD_REPEAT_CLEAR &&
			 command != TNB_TA_CMD_REPEAT_PAGING &&
			 command != TNB_TA_CMD_REPEAT_ZAP &&
			 command != TNB_TA_CMD_REPEAT_ZAP_ON &&
			 command != TNB_TA_CMD_REPEAT_ZAP0 &&
			 command != TNB_TA_CMD_REPEAT_ZAP1 &&
			 command != TNB_TA_CMD_REPEAT_ZAP_CMD) ||
	    types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    !params[1].memref.buffer || !params[2].memref.buffer ||
	    !params[3].memref.buffer)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_gemm(client, command,
			   &request->gemm, types, params);
}
