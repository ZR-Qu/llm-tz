#include <inttypes.h>
#include <tee_internal_api.h>

#include "tnb_client.h"
#include "tnb_ta.h"

static TEE_Result invoke_tnb(struct llm_tz_tnb_client *client,
			     uint32_t command, uint32_t param_types,
			     TEE_Param params[4])
{
	const TEE_UUID uuid = TNB_TA_UUID;
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res = TEE_SUCCESS;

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
				  command, param_types, params, &origin);
	if (res)
		EMSG("TNB command=%" PRIu32 " failed: res=%#" PRIx32
		     " origin=%#" PRIx32, command, res, origin);
	return res;
}

void llm_tz_tnb_close(struct llm_tz_tnb_client *client)
{
	if (!client || client->session == TEE_HANDLE_NULL)
		return;
	(void)llm_tz_tnb_abort(client);
	TEE_CloseTASession(client->session);
	client->session = TEE_HANDLE_NULL;
}

TEE_Result llm_tz_tnb_abort(struct llm_tz_tnb_client *client)
{
	TEE_Param params[4] = { 0 };

	if (!client || client->session == TEE_HANDLE_NULL)
		return TEE_SUCCESS;
	return invoke_tnb(client, TNB_TA_CMD_ABORT,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), params);
}

TEE_Result llm_tz_tnb_get_caps(struct llm_tz_tnb_client *client,
			       uint32_t param_types, TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);

	if (param_types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_GET_CAPS, param_types, params);
}

TEE_Result llm_tz_tnb_get_profile(struct llm_tz_tnb_client *client,
				  uint32_t param_types, TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);

	if (param_types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_GET_PROFILE, param_types, params);
}

TEE_Result llm_tz_tnb_selftest(struct llm_tz_tnb_client *client,
			       uint32_t param_types, TEE_Param params[4])
{
	const struct tnb_ta_selftest_request *request = params[0].memref.buffer;
	uint32_t expected = 0;

	if (!request || params[0].memref.size != sizeof(*request))
		return TEE_ERROR_BAD_PARAMETERS;
	expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				   TEE_PARAM_TYPE_MEMREF_OUTPUT,
				   (request->flags &
				    TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT) ?
				   TEE_PARAM_TYPE_MEMREF_INPUT :
				   TEE_PARAM_TYPE_NONE,
				   TEE_PARAM_TYPE_NONE);
	if (param_types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_SELFTEST, param_types, params);
}

TEE_Result llm_tz_tnb_matmul(struct llm_tz_tnb_client *client,
			     uint32_t param_types, TEE_Param params[4])
{
	const struct tnb_ta_matmul_request *request = params[0].memref.buffer;
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT);

	if (!request || params[0].memref.size != sizeof(*request) ||
		param_types != expected || request->version != 1 ||
		(request->flags & ~TNB_TA_MATMUL_FLAGS_MASK) ||
		!request->weight_cookie ||
		request->reserved[0] || request->reserved[1] ||
		request->reserved[2] || request->reserved[3])
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_MATMUL, param_types, params);
}

TEE_Result llm_tz_tnb_begin_ffn_slot(struct llm_tz_tnb_client *client,
				     uint32_t param_types,
				     TEE_Param params[4])
{
	const struct tnb_ta_ffn_slot_request *request =
		params[0].memref.buffer;
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);

	if (param_types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    request->version != 1 ||
	    request->weight_slot >= TNB_TA_FFN_WEIGHT_SLOT_COUNT ||
	    !request->weight_cookie || request->reserved[0] ||
	    request->reserved[1] || request->reserved[2] ||
	    request->reserved[3] || request->reserved[4] ||
	    !params[1].memref.buffer || params[1].memref.size != 12582912)
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_BEGIN_FFN_SLOT,
			  param_types, params);
}

TEE_Result llm_tz_tnb_matmul_slot(struct llm_tz_tnb_client *client,
				  uint32_t param_types,
				  TEE_Param params[4])
{
	const struct tnb_ta_matmul_slot_request *request =
		params[0].memref.buffer;
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT);

	if (param_types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    request->version != 1 ||
	    request->flags & ~TNB_TA_MATMUL_FLAGS_MASK ||
	    request->weight_slot >= TNB_TA_FFN_WEIGHT_SLOT_COUNT ||
	    !request->weight_cookie || request->reserved[0] ||
	    request->reserved[1] || request->reserved[2])
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_MATMUL_SLOT,
			  param_types, params);
}

TEE_Result llm_tz_tnb_diag_single_linear(struct llm_tz_tnb_client *client,
					 uint32_t param_types,
					 TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT);

	if (param_types != expected ||
	    !params[0].memref.buffer ||
	    params[0].memref.size != TNB_TA_DIAG_SINGLE_INPUT_SIZE ||
	    !params[1].memref.buffer ||
	    params[1].memref.size != TNB_TA_DIAG_SINGLE_WEIGHT_SIZE ||
	    !params[2].memref.buffer ||
	    params[2].memref.size < TNB_TA_DIAG_SINGLE_OUTPUT_SIZE ||
	    !params[3].memref.buffer ||
	    params[3].memref.size < sizeof(struct tnb_ta_failure))
		return TEE_ERROR_BAD_PARAMETERS;
	return invoke_tnb(client, TNB_TA_CMD_DIAG_SINGLE_LINEAR,
			  param_types, params);
}
