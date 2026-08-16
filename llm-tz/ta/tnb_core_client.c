#include <inttypes.h>
#include <pta_tnb.h>
#include <tee_internal_api.h>

#include "tnb_core_client.h"
#include "../tnb/ta/tnb_linear_2048x2048_template.h"
#include "../tnb/ta/tnb_linear_6144x672_template.h"
#include "../tnb/ta/tnb_linear_6144x704_template.h"
#include "../tnb/ta/tnb_linear_m9_2048x2048_template.h"
#include "../tnb/ta/tnb_linear_m9_6144x672_template.h"
#include "../tnb/ta/tnb_linear_m9_6144x704_template.h"

#ifdef LLM_TZ_SECURE_RAM_TEST
_Static_assert(LLM_TZ_SECURE_RAM_TEST_VERSION ==
	       PTA_TNB_SECURE_RAM_TEST_VERSION,
	       "Secure RAM test version mismatch");
_Static_assert(sizeof(struct llm_tz_secure_ram_test_info) ==
	       sizeof(struct pta_tnb_secure_ram_test_info),
	       "Secure RAM test info ABI mismatch");
_Static_assert(sizeof(struct llm_tz_secure_ram_test_check) ==
	       sizeof(struct pta_tnb_secure_ram_test_check),
	       "Secure RAM test check ABI mismatch");
#endif

_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT,
	       "multi-core command blobs must have equal sizes");
_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT,
	       "multi-core command blobs must have equal sizes");
_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_M9_2048X2048_COMMAND_BLOB_COUNT,
	       "M=1 and M=9 command blobs must have equal sizes");
_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_M9_6144X704_COMMAND_BLOB_COUNT,
	       "M=1 and M=9 command blobs must have equal sizes");
_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_M9_6144X672_COMMAND_BLOB_COUNT,
	       "M=1 and M=9 command blobs must have equal sizes");
_Static_assert(3 * TNB_LINEAR_2048X2048_WEIGHT_SIZE ==
	       PTA_TNB_MAX_WEIGHT_SIZE, "up projection must cover all weights");
_Static_assert(TNB_LINEAR_6144X704_WEIGHT_SIZE +
	       2 * TNB_LINEAR_6144X672_WEIGHT_SIZE ==
	       PTA_TNB_MAX_WEIGHT_SIZE,
	       "down projection must cover all weights");
_Static_assert(3 * TNB_LINEAR_M9_2048X2048_WEIGHT_SIZE ==
	       PTA_TNB_MAX_WEIGHT_SIZE,
	       "M=9 up projection must cover all weights");
_Static_assert(TNB_LINEAR_M9_6144X704_WEIGHT_SIZE +
	       2 * TNB_LINEAR_M9_6144X672_WEIGHT_SIZE ==
	       PTA_TNB_MAX_WEIGHT_SIZE,
	       "M=9 down projection must cover all weights");
_Static_assert(TNB_LINEAR_M9_6144X704_INPUT_SIZE <=
	       PTA_TNB_MAX_BATCH_INPUT_SIZE,
	       "M=9 input must fit the PTA batch buffer");
_Static_assert(3 * TNB_LINEAR_M9_2048X2048_OUTPUT_SIZE ==
	       9 * 6144 * sizeof(int32_t),
	       "M=9 output size mismatch");
static void reset_state(struct llm_tz_tnb_core_client *client)
{
	client->chain_active = false;
	client->ffn_slots_active = false;
	client->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	client->ffn_weight_slot_mask = 0;
	TEE_MemFill(client->ffn_weight_cookie, 0,
		    sizeof(client->ffn_weight_cookie));
}

static bool cached_cookie(const struct llm_tz_tnb_core_client *client,
			  uint32_t cookie)
{
	if (!client || !cookie || cookie > 96)
		return false;
	return client->cached_weight_cookie[(cookie - 1) / 32] &
		(1u << ((cookie - 1) % 32));
}

static void remember_cookie(struct llm_tz_tnb_core_client *client,
			    uint32_t cookie)
{
	client->cached_weight_cookie[(cookie - 1) / 32] |=
		1u << ((cookie - 1) % 32);
}

static TEE_Result core_invoke(struct llm_tz_tnb_core_client *client,
			      uint32_t command, uint32_t types,
			      TEE_Param params[4])
{
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res = TEE_SUCCESS;

	res = TEE_InvokeTACommand(client->session, TEE_TIMEOUT_INFINITE,
				 command, types, params, &origin);
	if (res)
		EMSG("TNB PTA command=%" PRIu32 " failed: res=%#" PRIx32
		     " origin=%#" PRIx32, command, res, origin);
	return res;
}

static bool valid_core_caps(const struct pta_tnb_caps *caps)
{
	const uint32_t required = PTA_TNB_CAP_CALLER_BOUND |
		PTA_TNB_CAP_FIXED_TRAILER |
		PTA_TNB_CAP_NONSECURE_WEIGHT |
		PTA_TNB_CAP_MULTI_PAGE_IO |
		PTA_TNB_CAP_REPREPARE |
		PTA_TNB_CAP_MULTI_CORE |
		PTA_TNB_CAP_STALLED_WEIGHT_REMAP |
		PTA_TNB_CAP_FIXED_WEIGHT_PTES |
		PTA_TNB_CAP_PROFILE |
		PTA_TNB_CAP_FFN_WEIGHT_SLOTS |
		PTA_TNB_CAP_MULTI_SLOT_CHAIN |
		PTA_TNB_CAP_CACHED_FFN_SLOT_SET |
		PTA_TNB_CAP_FUSED_SELECT_CHAIN;

	return caps && caps->abi_version == PTA_TNB_ABI_VERSION &&
	       (caps->features & required) == required;
}

static TEE_Result ensure_open(struct llm_tz_tnb_core_client *client)
{
	const TEE_UUID uuid = PTA_TNB_UUID;
	struct pta_tnb_caps caps = { 0 };
	TEE_Param params[4] = { 0 };
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res = TEE_SUCCESS;

	if (!client)
		return TEE_ERROR_BAD_PARAMETERS;
	if (client->session != TEE_HANDLE_NULL)
		return TEE_SUCCESS;
	res = TEE_OpenTASession(&uuid, TEE_TIMEOUT_INFINITE, 0, NULL,
				&client->session, &origin);
	if (res) {
		EMSG("TNB PTA open failed: res=%#" PRIx32 " origin=%#" PRIx32,
		     res, origin);
		client->session = TEE_HANDLE_NULL;
		return res;
	}
	reset_state(client);
	TEE_MemFill(client->cached_weight_cookie, 0,
		    sizeof(client->cached_weight_cookie));
	params[0].memref.buffer = &caps;
	params[0].memref.size = sizeof(caps);
	res = core_invoke(client, PTA_TNB_CMD_GET_CAPS,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), params);
	if (res || !valid_core_caps(&caps)) {
		TEE_CloseTASession(client->session);
		client->session = TEE_HANDLE_NULL;
		reset_state(client);
		return res ? res : TEE_ERROR_SECURITY;
	}
	return TEE_SUCCESS;
}

bool llm_tz_tnb_core_is_open(const struct llm_tz_tnb_core_client *client)
{
	return client && client->session != TEE_HANDLE_NULL;
}

#ifdef LLM_TZ_SECURE_RAM_TEST
TEE_Result llm_tz_tnb_core_secure_ram_test_begin(
	struct llm_tz_tnb_core_client *client,
	struct llm_tz_secure_ram_test_info *info)
{
	TEE_Param params[4] = { 0 };
	TEE_Result res;

	if (!client || !info)
		return TEE_ERROR_BAD_PARAMETERS;
	res = ensure_open(client);
	if (res)
		return res;
	params[0].memref.buffer = info;
	params[0].memref.size = sizeof(*info);
	return core_invoke(client, PTA_TNB_CMD_SECURE_RAM_TEST_BEGIN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), params);
}

TEE_Result llm_tz_tnb_core_secure_ram_test_check(
	struct llm_tz_tnb_core_client *client,
	struct llm_tz_secure_ram_test_check *check)
{
	TEE_Param params[4] = { 0 };
	TEE_Result res;

	if (!client || !check)
		return TEE_ERROR_BAD_PARAMETERS;
	res = ensure_open(client);
	if (res)
		return res;
	params[0].memref.buffer = check;
	params[0].memref.size = sizeof(*check);
	return core_invoke(client, PTA_TNB_CMD_SECURE_RAM_TEST_CHECK,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), params);
}

TEE_Result llm_tz_tnb_core_secure_ram_test_end(
	struct llm_tz_tnb_core_client *client)
{
	TEE_Param params[4] = { 0 };

	if (!client)
		return TEE_ERROR_BAD_PARAMETERS;
	return core_invoke(client, PTA_TNB_CMD_SECURE_RAM_TEST_END,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), params);
}
#endif

TEE_Result llm_tz_tnb_core_abort(struct llm_tz_tnb_core_client *client)
{
	const uint32_t types =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;

	if (!client)
		return TEE_ERROR_BAD_PARAMETERS;
	if (client->session == TEE_HANDLE_NULL ||
	    (!client->chain_active && !client->ffn_slots_active &&
	     !client->ffn_weight_slot_mask))
		return TEE_SUCCESS;
	res = core_invoke(client, PTA_TNB_CMD_CLOSE, types, params);
	reset_state(client);
	return res;
}

void llm_tz_tnb_core_close(struct llm_tz_tnb_core_client *client)
{
	if (!client || client->session == TEE_HANDLE_NULL)
		return;
	(void)llm_tz_tnb_core_abort(client);
	TEE_CloseTASession(client->session);
	client->session = TEE_HANDLE_NULL;
	reset_state(client);
	TEE_MemFill(client->cached_weight_cookie, 0,
		    sizeof(client->cached_weight_cookie));
}

TEE_Result llm_tz_tnb_core_begin_ffn_slot(
	struct llm_tz_tnb_core_client *client, uint32_t weight_slot,
	uint32_t weight_cookie, void *weight, size_t weight_size)
{
	const uint32_t types =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
	struct pta_tnb_ffn_slot request = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
			 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
			 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
			 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
		.weight_size = PTA_TNB_MAX_WEIGHT_SIZE,
	};
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	size_t n = 0;

	res = ensure_open(client);
	if (res)
		return res;
	if (client->chain_active || client->ffn_slots_active ||
	    weight_slot >= TNB_TA_FFN_WEIGHT_SLOT_COUNT || !weight_cookie ||
	    !weight || weight_size != PTA_TNB_MAX_WEIGHT_SIZE ||
	    ((uintptr_t)weight & 4095) || client->ffn_weight_slot_mask !=
		(1u << weight_slot) - 1)
		return TEE_ERROR_BAD_PARAMETERS;
	for (n = 0; n < weight_slot; ++n)
		if (client->ffn_weight_cookie[n] == weight_cookie)
			return TEE_ERROR_BAD_PARAMETERS;
	request.weight_slot = weight_slot;
	request.weight_cookie = weight_cookie;
	params[0].memref.buffer = &request;
	params[0].memref.size = sizeof(request);
	params[1].memref.buffer = weight;
	params[1].memref.size = weight_size;
	res = core_invoke(client, PTA_TNB_CMD_PREPARE_FFN_SLOT, types, params);
	if (res)
		goto fail;
	client->ffn_weight_cookie[weight_slot] = weight_cookie;
	client->ffn_weight_slot_mask |= 1u << weight_slot;
	client->ffn_slots_active = client->ffn_weight_slot_mask ==
		(1u << TNB_TA_FFN_WEIGHT_SLOT_COUNT) - 1;
	client->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	return TEE_SUCCESS;
fail:
	if (client->ffn_weight_slot_mask) {
		TEE_MemFill(params, 0, sizeof(params));
		(void)core_invoke(client, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			params);
	}
	reset_state(client);
	return res;
}

TEE_Result llm_tz_tnb_core_prepare_ffn_slot_set(
	struct llm_tz_tnb_core_client *client,
	const uint32_t weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT],
	void *const weight[TNB_TA_FFN_WEIGHT_SLOT_COUNT],
	const size_t weight_size[TNB_TA_FFN_WEIGHT_SLOT_COUNT])
{
	const uint32_t types =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT);
	struct pta_tnb_ffn_slot_set request = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
			 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
			 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
			 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
		.weight_size = PTA_TNB_MAX_WEIGHT_SIZE,
	};
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	size_t n = 0;
	size_t m = 0;

	res = ensure_open(client);
	if (res)
		return res;
	if (client->chain_active || client->ffn_slots_active ||
	    client->ffn_weight_slot_mask || !weight_cookie || !weight ||
	    !weight_size)
		return TEE_ERROR_BAD_STATE;
	params[0].memref.buffer = &request;
	params[0].memref.size = sizeof(request);
	for (n = 0; n < TNB_TA_FFN_WEIGHT_SLOT_COUNT; ++n) {
		if (!weight_cookie[n] || !weight[n] ||
		    weight_size[n] != PTA_TNB_MAX_WEIGHT_SIZE ||
		    ((uintptr_t)weight[n] & 4095))
			return TEE_ERROR_BAD_PARAMETERS;
		for (m = 0; m < n; ++m)
			if (weight_cookie[m] == weight_cookie[n])
				return TEE_ERROR_BAD_PARAMETERS;
		request.weight_cookie[n] = weight_cookie[n];
		params[n + 1].memref.buffer = weight[n];
		params[n + 1].memref.size = weight_size[n];
	}
	res = core_invoke(client, PTA_TNB_CMD_PREPARE_FFN_SLOT_SET,
			  types, params);
	if (res) {
		reset_state(client);
		return res;
	}
	TEE_MemMove(client->ffn_weight_cookie, weight_cookie,
		    sizeof(client->ffn_weight_cookie));
	client->ffn_weight_slot_mask =
		(1u << TNB_TA_FFN_WEIGHT_SLOT_COUNT) - 1;
	client->ffn_slots_active = true;
	client->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	for (n = 0; n < TNB_TA_FFN_WEIGHT_SLOT_COUNT; ++n)
		remember_cookie(client, weight_cookie[n]);
	return TEE_SUCCESS;
}

TEE_Result llm_tz_tnb_core_select_ffn_slot_set(
	struct llm_tz_tnb_core_client *client,
	const uint32_t weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT])
{
	const uint32_t types =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);
	struct pta_tnb_ffn_slot_set request = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
			 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
			 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
			 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
		.weight_size = PTA_TNB_MAX_WEIGHT_SIZE,
	};
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	size_t n = 0;

	res = ensure_open(client);
	if (res)
		return res;
	if (client->chain_active || client->ffn_slots_active ||
	    client->ffn_weight_slot_mask || !weight_cookie)
		return TEE_ERROR_BAD_STATE;
	for (n = 0; n < TNB_TA_FFN_WEIGHT_SLOT_COUNT; ++n) {
		if (!cached_cookie(client, weight_cookie[n]))
			return TEE_ERROR_BAD_STATE;
		request.weight_cookie[n] = weight_cookie[n];
	}
	params[0].memref.buffer = &request;
	params[0].memref.size = sizeof(request);
	res = core_invoke(client, PTA_TNB_CMD_SELECT_FFN_SLOT_SET, types, params);
	if (res) {
		reset_state(client);
		return res;
	}
	TEE_MemMove(client->ffn_weight_cookie, weight_cookie,
		    sizeof(client->ffn_weight_cookie));
	client->ffn_weight_slot_mask =
		(1u << TNB_TA_FFN_WEIGHT_SLOT_COUNT) - 1;
	client->ffn_slots_active = true;
	client->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	return TEE_SUCCESS;
}

static TEE_Result build_slot_job(
	uint32_t template_id, uint32_t template_rows,
	uint64_t command_blobs[PTA_TNB_MAX_CORES *
		TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT],
	struct pta_tnb_prepare_multi *prepare,
	uint32_t *input_size, uint32_t *output_size)
{
	const uint64_t *wide_command = NULL;
	const uint64_t *narrow_command = NULL;
	uint32_t wide_command_count = 0;
	uint32_t narrow_command_count = 0;
	uint32_t wide_interrupt_mask = 0;
	uint32_t narrow_interrupt_mask = 0;
	uint32_t input_command = 0;
	uint32_t weight_command = 0;
	uint32_t output_command = 0;
	uint32_t selected_input_size = 0;
	uint32_t wide_weight_size = 0;
	uint32_t narrow_weight_size = 0;
	uint32_t wide_output_size = 0;
	uint32_t narrow_output_size = 0;
	size_t n = 0;

	if (template_id == TNB_TA_TEMPLATE_LINEAR_2048X6144) {
		if (template_rows == 1) {
			wide_command = tnb_linear_2048x2048_command;
			wide_command_count = TNB_LINEAR_2048X2048_COMMAND_COUNT;
			wide_interrupt_mask = TNB_LINEAR_2048X2048_INTERRUPT_MASK;
			input_command = TNB_LINEAR_2048X2048_INPUT_COMMAND;
			weight_command = TNB_LINEAR_2048X2048_WEIGHT_COMMAND;
			output_command = TNB_LINEAR_2048X2048_OUTPUT_COMMAND;
			selected_input_size = TNB_LINEAR_2048X2048_INPUT_SIZE;
			wide_weight_size = TNB_LINEAR_2048X2048_WEIGHT_SIZE;
			wide_output_size = TNB_LINEAR_2048X2048_OUTPUT_SIZE;
		} else if (template_rows == 9) {
			wide_command = tnb_linear_m9_2048x2048_command;
			wide_command_count = TNB_LINEAR_M9_2048X2048_COMMAND_COUNT;
			wide_interrupt_mask = TNB_LINEAR_M9_2048X2048_INTERRUPT_MASK;
			input_command = TNB_LINEAR_M9_2048X2048_INPUT_COMMAND;
			weight_command = TNB_LINEAR_M9_2048X2048_WEIGHT_COMMAND;
			output_command = TNB_LINEAR_M9_2048X2048_OUTPUT_COMMAND;
			selected_input_size = TNB_LINEAR_M9_2048X2048_INPUT_SIZE;
			wide_weight_size = TNB_LINEAR_M9_2048X2048_WEIGHT_SIZE;
			wide_output_size = TNB_LINEAR_M9_2048X2048_OUTPUT_SIZE;
		} else {
			return TEE_ERROR_BAD_PARAMETERS;
		}
		*input_size = selected_input_size;
		*output_size = PTA_TNB_MAX_CORES * wide_output_size;
		for (n = 0; n < PTA_TNB_MAX_CORES; n++) {
			TEE_MemMove(command_blobs +
				n * TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT,
				wide_command,
				TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT *
					sizeof(*command_blobs));
			prepare->segment[n] = (struct pta_tnb_segment) {
				.command_count = wide_command_count,
				.interrupt_mask = wide_interrupt_mask,
				.weight_offset = n * wide_weight_size,
				.weight_size = wide_weight_size,
				.output_offset = n * wide_output_size,
				.output_size = wide_output_size,
				.input_patch = input_command,
				.weight_patch = weight_command,
				.output_patch = output_command,
			};
		}
	} else if (template_id == TNB_TA_TEMPLATE_LINEAR_6144X2048) {
		if (template_rows == 1) {
			wide_command = tnb_linear_6144x704_command;
			narrow_command = tnb_linear_6144x672_command;
			wide_command_count = TNB_LINEAR_6144X704_COMMAND_COUNT;
			narrow_command_count = TNB_LINEAR_6144X672_COMMAND_COUNT;
			wide_interrupt_mask = TNB_LINEAR_6144X704_INTERRUPT_MASK;
			narrow_interrupt_mask = TNB_LINEAR_6144X672_INTERRUPT_MASK;
			input_command = TNB_LINEAR_6144X704_INPUT_COMMAND;
			weight_command = TNB_LINEAR_6144X704_WEIGHT_COMMAND;
			output_command = TNB_LINEAR_6144X704_OUTPUT_COMMAND;
			selected_input_size = TNB_LINEAR_6144X704_INPUT_SIZE;
			wide_weight_size = TNB_LINEAR_6144X704_WEIGHT_SIZE;
			narrow_weight_size = TNB_LINEAR_6144X672_WEIGHT_SIZE;
			wide_output_size = TNB_LINEAR_6144X704_OUTPUT_SIZE;
			narrow_output_size = TNB_LINEAR_6144X672_OUTPUT_SIZE;
		} else if (template_rows == 9) {
			wide_command = tnb_linear_m9_6144x704_command;
			narrow_command = tnb_linear_m9_6144x672_command;
			wide_command_count = TNB_LINEAR_M9_6144X704_COMMAND_COUNT;
			narrow_command_count = TNB_LINEAR_M9_6144X672_COMMAND_COUNT;
			wide_interrupt_mask = TNB_LINEAR_M9_6144X704_INTERRUPT_MASK;
			narrow_interrupt_mask = TNB_LINEAR_M9_6144X672_INTERRUPT_MASK;
			input_command = TNB_LINEAR_M9_6144X704_INPUT_COMMAND;
			weight_command = TNB_LINEAR_M9_6144X704_WEIGHT_COMMAND;
			output_command = TNB_LINEAR_M9_6144X704_OUTPUT_COMMAND;
			selected_input_size = TNB_LINEAR_M9_6144X704_INPUT_SIZE;
			wide_weight_size = TNB_LINEAR_M9_6144X704_WEIGHT_SIZE;
			narrow_weight_size = TNB_LINEAR_M9_6144X672_WEIGHT_SIZE;
			wide_output_size = TNB_LINEAR_M9_6144X704_OUTPUT_SIZE;
			narrow_output_size = TNB_LINEAR_M9_6144X672_OUTPUT_SIZE;
		} else {
			return TEE_ERROR_BAD_PARAMETERS;
		}
		*input_size = selected_input_size;
		*output_size = wide_output_size + 2 * narrow_output_size;
		TEE_MemMove(command_blobs, wide_command,
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT *
				    sizeof(*command_blobs));
		TEE_MemMove(command_blobs +
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT,
			    narrow_command,
			    TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT *
				    sizeof(*command_blobs));
		TEE_MemMove(command_blobs +
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT +
			    TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT,
			    narrow_command,
			    TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT *
				    sizeof(*command_blobs));
		prepare->segment[0] = (struct pta_tnb_segment) {
			.command_count = wide_command_count,
			.interrupt_mask = wide_interrupt_mask,
			.weight_size = wide_weight_size,
			.output_size = wide_output_size,
			.input_patch = input_command,
			.weight_patch = weight_command,
			.output_patch = output_command,
		};
		for (n = 1; n < PTA_TNB_MAX_CORES; n++) {
			prepare->segment[n] = (struct pta_tnb_segment) {
				.command_count = narrow_command_count,
				.interrupt_mask = narrow_interrupt_mask,
				.weight_offset = wide_weight_size +
					(n - 1) * narrow_weight_size,
				.weight_size = narrow_weight_size,
				.output_offset = wide_output_size +
					(n - 1) * narrow_output_size,
				.output_size = narrow_output_size,
				.input_patch = input_command,
				.weight_patch = weight_command,
				.output_patch = output_command,
			};
		}
	} else {
		return TEE_ERROR_BAD_PARAMETERS;
	}
	return TEE_SUCCESS;
}

static void unpack_batch_output(uint32_t template_id, uint32_t rows,
				void *output, size_t output_size, void *scratch)
{
	const uint32_t up_width[PTA_TNB_MAX_CORES] = { 2048, 2048, 2048 };
	const uint32_t down_width[PTA_TNB_MAX_CORES] = { 704, 672, 672 };
	const uint32_t *width = template_id ==
		TNB_TA_TEMPLATE_LINEAR_2048X6144 ? up_width : down_width;
	size_t source_offset = 0;
	size_t destination_prefix = 0;
	size_t row_width = 0;
	size_t core = 0;
	size_t row = 0;

	for (core = 0; core < PTA_TNB_MAX_CORES; ++core)
		row_width += width[core];
	for (core = 0; core < PTA_TNB_MAX_CORES; ++core) {
		for (row = 0; row < rows; ++row) {
			TEE_MemMove((uint8_t *)scratch +
				(row * row_width + destination_prefix) * sizeof(int32_t),
				(uint8_t *)output + source_offset +
				row * width[core] * sizeof(int32_t),
				width[core] * sizeof(int32_t));
		}
		source_offset += rows * width[core] * sizeof(int32_t);
		destination_prefix += width[core];
	}
	TEE_MemMove(output, scratch, output_size);
}

static void copy_failure(struct tnb_ta_failure *failure,
			 uint32_t phase, TEE_Result res,
			 const struct pta_tnb_status *status)
{
	size_t n = 0;

	TEE_MemFill(failure, 0, sizeof(*failure));
	failure->version = TNB_TA_FAILURE_VERSION;
	failure->phase = phase;
	failure->result = res;
	if (!status)
		return;
	failure->state = status->state;
	failure->stage = status->stage;
	failure->fault = status->fault;
	failure->npu_status = status->npu_status;
	failure->npu_raw_status = status->npu_raw_status;
	TEE_MemMove(failure->iommu_status, status->iommu_status,
		    sizeof(failure->iommu_status));
	TEE_MemMove(&failure->last_success, &status->last_success,
		    sizeof(failure->last_success));
	TEE_MemMove(&failure->failure, &status->failure,
		    sizeof(failure->failure));
	for (n = 0; n < TNB_TA_FAILURE_CORE_COUNT; n++) {
		failure->core_int_status[n] =
			status->failure.core[n].int_status;
		failure->core_int_raw_status[n] =
			status->failure.core[n].int_raw_status;
		failure->core_task_status[n] =
			status->failure.core[n].task_status;
		failure->core_data_addr[n] =
			status->failure.core[n].data_addr;
	}
}

static TEE_Result get_status(struct llm_tz_tnb_core_client *client,
			     struct pta_tnb_status *status)
{
	TEE_Param params[4] = { 0 };

	params[0].memref.buffer = status;
	params[0].memref.size = sizeof(*status);
	return core_invoke(client, PTA_TNB_CMD_GET_STATUS,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), params);
}

static uint32_t job_command_words(const struct pta_tnb_prepare_multi *prepare)
{
	uint32_t words = 0;
	size_t n = 0;

	for (n = 0; n < PTA_TNB_MAX_CORES; ++n)
		words += prepare->segment[n].command_count +
			 PTA_TNB_COMMAND_TRAILER_COUNT;
	return words;
}

static TEE_Result init_chain_job(struct pta_tnb_chain_job *job,
				 uint32_t template_id, uint32_t template_rows,
				 uint32_t weight_slot, uint32_t weight_cookie)
{
	TEE_Result res = TEE_SUCCESS;
	uint32_t input_size = 0;
	uint32_t output_size = 0;

	if (!job)
		return TEE_ERROR_BAD_PARAMETERS;
	job->request.prepare.abi_version = PTA_TNB_ABI_VERSION;
	job->request.prepare.core_count = PTA_TNB_MAX_CORES;
	job->request.prepare.weight_size = PTA_TNB_MAX_WEIGHT_SIZE;
	job->request.prepare.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
		PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
		PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
		PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT;
	res = build_slot_job(template_id, template_rows, job->commands,
			     &job->request.prepare, &input_size, &output_size);
	if (res)
		return res;
	job->request.prepare.template_id = template_id;
	job->request.prepare.input_size = input_size;
	job->request.prepare.output_size = output_size;
	job->request.prepare.weight_cookie = weight_cookie;
	job->request.weight_slot = weight_slot;
	job->command_words = job_command_words(&job->request.prepare);
	return TEE_SUCCESS;
}

static TEE_Result exec_chain(struct llm_tz_tnb_core_client *client,
			     uint32_t flags, uint32_t rows, uint32_t job_count,
			     const uint32_t *template_id,
			     const uint32_t *weight_slot,
			     const uint32_t *weight_cookie,
			     void *input, size_t input_size,
			     void *const *output, const size_t *output_size,
			     const uint32_t *select_weight_cookie,
			     struct tnb_ta_failure *failure)
{
	struct pta_tnb_multi_slot_chain *chain = NULL;
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	uint32_t types = 0;
	uint32_t template_rows = rows == 9 ? 9 : 1;
	uint32_t execution_rows = template_rows == 1 ? rows : 1;
	void *batch_scratch = NULL;
	size_t batch_scratch_size = 0;
	size_t n = 0;

	if (!client || client->session == TEE_HANDLE_NULL || !template_id ||
	    !weight_slot || !weight_cookie || !input || !output || !output_size ||
	    !failure || !rows || rows > PTA_TNB_CHAIN_MAX_ROWS || !job_count ||
	    job_count > PTA_TNB_CHAIN_MAX_JOBS ||
	    flags & ~(PTA_TNB_CHAIN_FLAG_BEGIN | PTA_TNB_CHAIN_FLAG_END) ||
	    ((flags & PTA_TNB_CHAIN_FLAG_BEGIN) != 0) == client->chain_active)
		return TEE_ERROR_BAD_PARAMETERS;
	if (select_weight_cookie) {
		if (!(flags & PTA_TNB_CHAIN_FLAG_BEGIN) ||
		    client->ffn_slots_active || client->ffn_weight_slot_mask)
			return TEE_ERROR_BAD_STATE;
		for (n = 0; n < TNB_TA_FFN_WEIGHT_SLOT_COUNT; ++n)
			if (!cached_cookie(client, select_weight_cookie[n]))
				return TEE_ERROR_BAD_STATE;
	} else if (!client->ffn_slots_active) {
		return TEE_ERROR_BAD_STATE;
	}
	TEE_MemFill(failure, 0, sizeof(*failure));
	chain = TEE_Malloc(sizeof(*chain), TEE_MALLOC_FILL_ZERO);
	if (!chain)
		return TEE_ERROR_OUT_OF_MEMORY;
	chain->abi_version = PTA_TNB_ABI_VERSION;
	chain->flags = flags | (select_weight_cookie ?
		PTA_TNB_CHAIN_FLAG_SELECT_FFN_SLOT_SET : 0);
	chain->job_count = job_count;
	chain->rows = execution_rows;
	if (select_weight_cookie)
		TEE_MemMove(chain->select_weight_cookie, select_weight_cookie,
			    sizeof(chain->select_weight_cookie));
	for (n = 0; n < job_count; ++n) {
		if (weight_slot[n] >= TNB_TA_FFN_WEIGHT_SLOT_COUNT ||
		    weight_cookie[n] != (select_weight_cookie ?
			select_weight_cookie[weight_slot[n]] :
			client->ffn_weight_cookie[weight_slot[n]]) ||
		    !output[n]) {
			res = TEE_ERROR_BAD_PARAMETERS;
			goto out;
		}
		res = init_chain_job(&chain->job[n], template_id[n], template_rows,
				     weight_slot[n], weight_cookie[n]);
		if (res)
			goto out;
		if (output_size[n] != execution_rows *
		    chain->job[n].request.prepare.output_size) {
			res = TEE_ERROR_BAD_PARAMETERS;
			goto out;
		}
		if (template_rows != 1 && output_size[n] > batch_scratch_size)
			batch_scratch_size = output_size[n];
	}
	if (input_size != execution_rows *
	    chain->job[0].request.prepare.input_size) {
		res = TEE_ERROR_BAD_PARAMETERS;
		goto out;
	}
	if (batch_scratch_size) {
		batch_scratch = TEE_Malloc(batch_scratch_size, 0);
		if (!batch_scratch) {
			res = TEE_ERROR_OUT_OF_MEMORY;
			goto out;
		}
	}
	params[0].memref.buffer = chain;
	params[0].memref.size = sizeof(*chain);
	params[1].memref.buffer = input;
	params[1].memref.size = input_size;
	for (n = 0; n < job_count; ++n) {
		params[n + 2].memref.buffer = output[n];
		params[n + 2].memref.size = output_size[n];
	}
	types = job_count == 2 ?
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT) :
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE);
	res = core_invoke(client, PTA_TNB_CMD_EXEC_MULTI_SLOT_CHAIN,
			  types, params);
	if (res) {
		copy_failure(failure, TNB_TA_FAILURE_PHASE_RUN, res,
			     &chain->status);
		goto out;
	}
	if (template_rows != 1)
		for (n = 0; n < job_count; ++n)
			unpack_batch_output(template_id[n], template_rows,
					    output[n], output_size[n], batch_scratch);
	if (flags & PTA_TNB_CHAIN_FLAG_END)
		reset_state(client);
	else {
		if (select_weight_cookie) {
			TEE_MemMove(client->ffn_weight_cookie,
				    select_weight_cookie,
				    sizeof(client->ffn_weight_cookie));
			client->ffn_weight_slot_mask =
				(1u << TNB_TA_FFN_WEIGHT_SLOT_COUNT) - 1;
			client->ffn_slots_active = true;
		}
		client->chain_active = true;
	}
out:
	if (res)
		reset_state(client);
	if (batch_scratch) {
		TEE_MemFill(batch_scratch, 0, batch_scratch_size);
		TEE_Free(batch_scratch);
	}
	TEE_MemFill(chain, 0, sizeof(*chain));
	TEE_Free(chain);
	return res;
}

TEE_Result llm_tz_tnb_core_exec_gate_up(
	struct llm_tz_tnb_core_client *client, uint32_t rows,
	const uint32_t weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT],
	bool select_cached, void *input, size_t input_size,
	void *gate, size_t gate_size, void *up, size_t up_size,
	struct tnb_ta_failure *failure)
{
	const uint32_t template_id[2] = {
		TNB_TA_TEMPLATE_LINEAR_2048X6144,
		TNB_TA_TEMPLATE_LINEAR_2048X6144,
	};
	const uint32_t weight_slot[2] = {
		TNB_TA_FFN_WEIGHT_SLOT_GATE,
		TNB_TA_FFN_WEIGHT_SLOT_UP,
	};
	void *output[2] = { gate, up };
	size_t output_size[2] = { gate_size, up_size };

	return exec_chain(client, PTA_TNB_CHAIN_FLAG_BEGIN, rows, 2,
			  template_id, weight_slot, weight_cookie, input,
			  input_size, output, output_size,
			  select_cached ? weight_cookie : NULL, failure);
}

TEE_Result llm_tz_tnb_core_exec_down(
	struct llm_tz_tnb_core_client *client, uint32_t rows,
	uint32_t weight_cookie, void *input, size_t input_size,
	void *output_buffer, size_t output_size,
	struct tnb_ta_failure *failure)
{
	const uint32_t template_id = TNB_TA_TEMPLATE_LINEAR_6144X2048;
	const uint32_t weight_slot = TNB_TA_FFN_WEIGHT_SLOT_DOWN;
	void *output = output_buffer;

	return exec_chain(client, PTA_TNB_CHAIN_FLAG_END, rows, 1,
			  &template_id, &weight_slot, &weight_cookie, input,
			  input_size, &output, &output_size, NULL, failure);
}

TEE_Result llm_tz_tnb_core_matmul_slot(
	struct llm_tz_tnb_core_client *client, uint32_t template_id,
	uint32_t flags, uint32_t weight_slot, uint32_t weight_cookie,
	void *input, size_t input_size, void *output, size_t *output_size,
	struct tnb_ta_failure *failure)
{
	uint64_t command_blobs[PTA_TNB_MAX_CORES *
		TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT] = { 0 };
	struct pta_tnb_prepare_multi_slot request = {
		.prepare = {
			.abi_version = PTA_TNB_ABI_VERSION,
			.core_count = PTA_TNB_MAX_CORES,
			.weight_size = PTA_TNB_MAX_WEIGHT_SIZE,
			.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
				 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
				 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
				 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
		},
	};
	struct pta_tnb_status status = { 0 };
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	uint32_t required_input = 0;
	uint32_t required_output = 0;
	uint32_t chain_flags = 0;
	uint32_t failure_phase = TNB_TA_FAILURE_PHASE_VALIDATE;
	bool chain_begin = false;
	bool chain_end = false;

	if (!client || client->session == TEE_HANDLE_NULL || !input || !output ||
	    !output_size || !failure || flags & ~TNB_TA_MATMUL_FLAGS_MASK ||
	    weight_slot >= TNB_TA_FFN_WEIGHT_SLOT_COUNT || !weight_cookie ||
	    !client->ffn_slots_active || weight_cookie !=
		client->ffn_weight_cookie[weight_slot])
		return TEE_ERROR_BAD_PARAMETERS;
	TEE_MemFill(failure, 0, sizeof(*failure));
	chain_flags = flags & TNB_TA_MATMUL_CHAIN_FLAGS;
	if (!chain_flags || (chain_flags & (chain_flags - 1)))
		return TEE_ERROR_BAD_PARAMETERS;
	chain_begin = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_BEGIN;
	chain_end = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_END;
	if ((!client->chain_active && !chain_begin) ||
	    (client->chain_active && chain_begin) ||
	    (!client->chain_active &&
	     weight_slot != TNB_TA_FFN_WEIGHT_SLOT_GATE) ||
	    (client->chain_active &&
	     (weight_slot < client->ffn_weight_slot ||
	      weight_slot > client->ffn_weight_slot + 1)) ||
	    (chain_end && weight_slot != TNB_TA_FFN_WEIGHT_SLOT_DOWN) ||
	    (weight_slot == TNB_TA_FFN_WEIGHT_SLOT_DOWN &&
	     template_id != TNB_TA_TEMPLATE_LINEAR_6144X2048) ||
	    (weight_slot != TNB_TA_FFN_WEIGHT_SLOT_DOWN &&
	     template_id != TNB_TA_TEMPLATE_LINEAR_2048X6144))
		return TEE_ERROR_BAD_STATE;
	res = build_slot_job(template_id, 1, command_blobs, &request.prepare,
			     &required_input, &required_output);
	if (res)
		return res;
	if (input_size != required_input || *output_size < required_output)
		return TEE_ERROR_BAD_PARAMETERS;
	request.prepare.template_id = template_id;
	request.prepare.weight_cookie = weight_cookie;
	request.prepare.input_size = required_input;
	request.prepare.output_size = required_output;
	request.weight_slot = weight_slot;
	params[0].memref.buffer = &request;
	params[0].memref.size = sizeof(request);
	params[1].memref.buffer = command_blobs;
	params[1].memref.size = sizeof(command_blobs);
	params[2].memref.buffer = input;
	params[2].memref.size = input_size;
	failure_phase = chain_begin ? TNB_TA_FAILURE_PHASE_PREPARE :
		TNB_TA_FAILURE_PHASE_REPREPARE;
	res = core_invoke(client, chain_begin ?
		PTA_TNB_CMD_PREPARE_MULTI_SLOT :
		PTA_TNB_CMD_REPREPARE_MULTI_SLOT,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE), params);
	if (res)
		goto fail;
	if (chain_begin) {
		TEE_MemFill(params, 0, sizeof(params));
		failure_phase = TNB_TA_FAILURE_PHASE_ACTIVATE;
		res = core_invoke(client, PTA_TNB_CMD_ACTIVATE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			params);
		if (res)
			goto fail;
	}
	TEE_MemFill(params, 0, sizeof(params));
	params[0].memref.buffer = output;
	params[0].memref.size = required_output;
	params[1].memref.buffer = &status;
	params[1].memref.size = sizeof(status);
	failure_phase = TNB_TA_FAILURE_PHASE_RUN;
	res = core_invoke(client, PTA_TNB_CMD_RUN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), params);
	if (res)
		goto fail;
	*output_size = required_output;
	if (!chain_end) {
		client->chain_active = true;
		client->ffn_weight_slot = weight_slot;
		return TEE_SUCCESS;
	}
	TEE_MemFill(params, 0, sizeof(params));
	failure_phase = TNB_TA_FAILURE_PHASE_CLOSE;
	res = core_invoke(client, PTA_TNB_CMD_CLOSE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), params);
	if (!res) {
		reset_state(client);
		return TEE_SUCCESS;
	}
fail:
	TEE_MemFill(&status, 0, sizeof(status));
	if (get_status(client, &status))
		copy_failure(failure, failure_phase, res, NULL);
	else
		copy_failure(failure, failure_phase, res, &status);
	if (client->ffn_slots_active) {
		TEE_MemFill(params, 0, sizeof(params));
		(void)core_invoke(client, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			params);
	}
	reset_state(client);
	return res;
}

TEE_Result llm_tz_tnb_core_get_profile(
	struct llm_tz_tnb_core_client *client, struct tnb_ta_profile *profile)
{
	struct pta_tnb_status status = { 0 };
	TEE_Result res = TEE_SUCCESS;

	if (!client || !profile || client->session == TEE_HANDLE_NULL)
		return TEE_ERROR_BAD_STATE;
	res = get_status(client, &status);
	if (res)
		return res;
	if (status.profile.version != PTA_TNB_PROFILE_VERSION ||
	    !status.profile.counter_frequency)
		return TEE_ERROR_SECURITY;
	TEE_MemFill(profile, 0, sizeof(*profile));
	profile->version = TNB_TA_PROFILE_VERSION;
	profile->counter_frequency = status.profile.counter_frequency;
	profile->prepare_calls = status.profile.prepare_calls;
	profile->prepare_ticks = status.profile.prepare_ticks;
	profile->reprepare_calls = status.profile.reprepare_calls;
	profile->reprepare_ticks = status.profile.reprepare_ticks;
	profile->activate_calls = status.profile.activate_calls;
	profile->activate_ticks = status.profile.activate_ticks;
	profile->run_calls = status.profile.run_calls;
	profile->run_ticks = status.profile.run_ticks;
	profile->poll_calls = status.profile.poll_calls;
	profile->poll_ticks = status.profile.poll_ticks;
	profile->close_calls = status.profile.close_calls;
	profile->close_ticks = status.profile.close_ticks;
	profile->weight_remap_calls = status.profile.weight_remap_calls;
	profile->weight_remap_ticks = status.profile.weight_remap_ticks;
	profile->slot_prepare_calls = status.profile.slot_prepare_calls;
	profile->slot_prepare_ticks = status.profile.slot_prepare_ticks;
	profile->slot_prepare_cold_calls = status.profile.slot_prepare_cold_calls;
	profile->slot_prepare_cached_calls =
		status.profile.slot_prepare_cached_calls;
	profile->slot_repatch_calls = status.profile.slot_repatch_calls;
	profile->slot_repatch_ticks = status.profile.slot_repatch_ticks;
	profile->slot_set_calls = status.profile.slot_set_calls;
	profile->slot_set_ticks = status.profile.slot_set_ticks;
	profile->slot_select_calls = status.profile.slot_select_calls;
	profile->slot_select_ticks = status.profile.slot_select_ticks;
	profile->fused_slot_select_calls =
		status.profile.fused_slot_select_calls;
	profile->fused_slot_select_ticks =
		status.profile.fused_slot_select_ticks;
	profile->chain_calls = status.profile.chain_calls;
	profile->chain_ticks = status.profile.chain_ticks;
	profile->chain_jobs = status.profile.chain_jobs;
	profile->chain_rows = status.profile.chain_rows;
	return TEE_SUCCESS;
}
