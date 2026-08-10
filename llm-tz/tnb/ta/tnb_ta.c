#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>
#include <pta_tnb.h>

#include "tnb_ta.h"
#include "tnb_linear_2048x2048_template.h"
#include "tnb_linear_6144x672_template.h"
#include "tnb_linear_6144x704_template.h"
#include "tnb_selftest_vector.h"

#define LLM_TZ_TA_UUID \
	{ 0x8aaaf200, 0x2450, 0x4d0e, \
	  { 0x8f, 0x0b, 0x2b, 0x55, 0x56, 0x6d, 0x11, 0x01 } }

#define TNB_VERIFY_DEBUG_MAGIC 0x56455238u
#define TNB_VERIFY_DEBUG_BASE 40

_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT,
	       "multi-core command blobs must have equal sizes");
_Static_assert(TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT ==
	       TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT,
	       "multi-core command blobs must have equal sizes");
_Static_assert(3 * TNB_LINEAR_2048X2048_WEIGHT_SIZE ==
	       PTA_TNB_MAX_WEIGHT_SIZE, "up projection must cover all weights");
_Static_assert(TNB_TA_DIAG_SINGLE_INPUT_SIZE ==
	       TNB_LINEAR_2048X2048_INPUT_SIZE,
	       "single-core diagnostic input size mismatch");
_Static_assert(TNB_TA_DIAG_SINGLE_WEIGHT_SIZE ==
	       TNB_LINEAR_2048X2048_WEIGHT_SIZE,
	       "single-core diagnostic weight size mismatch");
_Static_assert(TNB_TA_DIAG_SINGLE_OUTPUT_SIZE ==
	       TNB_LINEAR_2048X2048_OUTPUT_SIZE,
	       "single-core diagnostic output size mismatch");
_Static_assert(TNB_LINEAR_6144X704_WEIGHT_SIZE +
	       2 * TNB_LINEAR_6144X672_WEIGHT_SIZE ==
	       PTA_TNB_MAX_WEIGHT_SIZE,
	       "down projection must cover all weights");

struct tnb_session {
	TEE_TASessionHandle core;
	bool chain_active;
	bool ffn_slots_active;
	uint32_t weight_cookie;
	uint32_t ffn_weight_slot;
	uint32_t ffn_weight_slot_mask;
	uint32_t ffn_weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT];
};

static TEE_Result get_core_status(struct tnb_session *session,
				  struct pta_tnb_status *status);

static TEE_Result check_client(void)
{
	const TEE_UUID allowed = LLM_TZ_TA_UUID;
	TEE_Identity client = { };
	TEE_Result res = TEE_SUCCESS;

	res = TEE_GetPropertyAsIdentity(TEE_PROPSET_CURRENT_CLIENT,
					"gpd.client.identity", &client);
	if (res)
		return res;
	if (client.login != TEE_LOGIN_TRUSTED_APP ||
	    TEE_MemCompare(&client.uuid, &allowed, sizeof(allowed)))
		return TEE_ERROR_ACCESS_DENIED;

	return TEE_SUCCESS;
}

static TEE_Result core_invoke(struct tnb_session *session, uint32_t command,
			      uint32_t types, TEE_Param params[4])
{
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res = TEE_SUCCESS;

	res = TEE_InvokeTACommand(session->core, TEE_TIMEOUT_INFINITE,
				  command, types, params, &origin);
	if (res)
		EMSG("PTA command=%" PRIu32 " failed: res=%#" PRIx32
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
		PTA_TNB_CAP_FFN_WEIGHT_SLOTS;

	return caps && caps->abi_version == PTA_TNB_ABI_VERSION &&
	       (caps->features & required) == required;
}

static TEE_Result get_caps(struct tnb_session *session, uint32_t types,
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
			    TNB_TA_CAP_SELFTEST | TNB_TA_CAP_FIXED_TRAILER |
			    TNB_TA_CAP_RESULT_DIAGNOSTICS |
			    TNB_TA_CAP_CONSTANT_TIME_VERIFY |
			    TNB_TA_CAP_SINGLE_PASS_VERIFY_DIAG |
				    TNB_TA_CAP_VERIFY_STATUS_DIAG |
				    TNB_TA_CAP_NONSECURE_WEIGHT_DIAG |
				    TNB_TA_CAP_REAL_TEMPLATES |
				    TNB_TA_CAP_CHAINED_MATMUL |
				    TNB_TA_CAP_MULTI_CORE |
				    TNB_TA_CAP_STALLED_WEIGHT_REMAP |
				    TNB_TA_CAP_FIXED_WEIGHT_PTES |
				    TNB_TA_CAP_FAILURE_DIAGNOSTICS |
				    TNB_TA_CAP_WEIGHT_REOPEN |
				    TNB_TA_CAP_DIAG_SINGLE_LINEAR |
				    TNB_TA_CAP_PROFILE |
				    TNB_TA_CAP_FFN_WEIGHT_SLOTS,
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
	caps.max_templates = 2;
	caps.max_tensors = core_caps.max_tensors;
	caps.reserved[0] = core_caps.reserved[0];
	TEE_MemMove(params[0].memref.buffer, &caps, sizeof(caps));
	params[0].memref.size = sizeof(caps);
	return TEE_SUCCESS;
}

static TEE_Result get_profile(struct tnb_session *session, uint32_t types,
			      TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);
	struct pta_tnb_status status = { 0 };
	struct tnb_ta_profile out = { 0 };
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

	out.version = TNB_TA_PROFILE_VERSION;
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

static TEE_Result begin_ffn_slot(struct tnb_session *session, uint32_t types,
				 TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE);
	const struct tnb_ta_ffn_slot_request *request =
		params[0].memref.buffer;
	struct pta_tnb_ffn_slot core_request = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
			 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
			 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
			 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
		.weight_size = PTA_TNB_MAX_WEIGHT_SIZE,
	};
	TEE_Param core_params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	size_t n = 0;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    request->version != 1 || session->chain_active ||
	    session->ffn_slots_active ||
	    request->weight_slot >= TNB_TA_FFN_WEIGHT_SLOT_COUNT ||
	    !request->weight_cookie || !params[1].memref.buffer ||
	    params[1].memref.size != PTA_TNB_MAX_WEIGHT_SIZE ||
	    ((vaddr_t)params[1].memref.buffer & 4095) ||
	    request->reserved[0] || request->reserved[1] ||
	    request->reserved[2] || request->reserved[3] ||
	    request->reserved[4] || session->ffn_weight_slot_mask !=
		(1u << request->weight_slot) - 1) {
		res = TEE_ERROR_BAD_PARAMETERS;
		goto fail;
	}
	for (n = 0; n < request->weight_slot; ++n)
		if (session->ffn_weight_cookie[n] == request->weight_cookie) {
			res = TEE_ERROR_BAD_PARAMETERS;
			goto fail;
		}
	core_request.weight_cookie = request->weight_cookie;
	core_request.weight_slot = request->weight_slot;
	core_params[0].memref.buffer = &core_request;
	core_params[0].memref.size = sizeof(core_request);
	core_params[1] = params[1];
	res = core_invoke(session, PTA_TNB_CMD_PREPARE_FFN_SLOT,
		expected, core_params);
	if (res)
		goto fail;
	session->ffn_weight_cookie[request->weight_slot] =
		request->weight_cookie;
	session->ffn_weight_slot_mask |= 1u << request->weight_slot;
	session->ffn_slots_active = session->ffn_weight_slot_mask ==
		(1u << TNB_TA_FFN_WEIGHT_SLOT_COUNT) - 1;
	session->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	return TEE_SUCCESS;
fail:
	if (session->ffn_weight_slot_mask) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		(void)core_invoke(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			core_params);
	}
	session->ffn_slots_active = false;
	session->ffn_weight_slot_mask = 0;
	session->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	TEE_MemFill(session->ffn_weight_cookie, 0,
		    sizeof(session->ffn_weight_cookie));
	return res;
}

static TEE_Result build_slot_job(
		uint32_t template_id,
		uint64_t command_blobs[PTA_TNB_MAX_CORES *
			TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT],
		struct pta_tnb_prepare_multi *prepare,
		uint32_t *input_size, uint32_t *output_size)
{
	size_t n = 0;

	if (template_id == TNB_TA_TEMPLATE_LINEAR_2048X6144) {
		*input_size = TNB_LINEAR_2048X2048_INPUT_SIZE;
		*output_size = PTA_TNB_MAX_OUTPUT_SIZE;
		for (n = 0; n < PTA_TNB_MAX_CORES; n++) {
			TEE_MemMove(command_blobs +
				n * TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT,
				tnb_linear_2048x2048_command,
				sizeof(tnb_linear_2048x2048_command));
			prepare->segment[n] = (struct pta_tnb_segment) {
				.command_count = TNB_LINEAR_2048X2048_COMMAND_COUNT,
				.interrupt_mask =
					TNB_LINEAR_2048X2048_INTERRUPT_MASK,
				.weight_offset = n *
					TNB_LINEAR_2048X2048_WEIGHT_SIZE,
				.weight_size = TNB_LINEAR_2048X2048_WEIGHT_SIZE,
				.output_offset = n *
					TNB_LINEAR_2048X2048_OUTPUT_SIZE,
				.output_size = TNB_LINEAR_2048X2048_OUTPUT_SIZE,
				.input_patch = TNB_LINEAR_2048X2048_INPUT_COMMAND,
				.weight_patch = TNB_LINEAR_2048X2048_WEIGHT_COMMAND,
				.output_patch = TNB_LINEAR_2048X2048_OUTPUT_COMMAND,
			};
		}
	} else if (template_id == TNB_TA_TEMPLATE_LINEAR_6144X2048) {
		*input_size = TNB_LINEAR_6144X704_INPUT_SIZE;
		*output_size = TNB_LINEAR_6144X704_OUTPUT_SIZE +
			2 * TNB_LINEAR_6144X672_OUTPUT_SIZE;
		TEE_MemMove(command_blobs, tnb_linear_6144x704_command,
			    sizeof(tnb_linear_6144x704_command));
		TEE_MemMove(command_blobs +
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT,
			    tnb_linear_6144x672_command,
			    sizeof(tnb_linear_6144x672_command));
		TEE_MemMove(command_blobs +
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT +
			    TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT,
			    tnb_linear_6144x672_command,
			    sizeof(tnb_linear_6144x672_command));
		prepare->segment[0] = (struct pta_tnb_segment) {
			.command_count = TNB_LINEAR_6144X704_COMMAND_COUNT,
			.interrupt_mask = TNB_LINEAR_6144X704_INTERRUPT_MASK,
			.weight_size = TNB_LINEAR_6144X704_WEIGHT_SIZE,
			.output_size = TNB_LINEAR_6144X704_OUTPUT_SIZE,
			.input_patch = TNB_LINEAR_6144X704_INPUT_COMMAND,
			.weight_patch = TNB_LINEAR_6144X704_WEIGHT_COMMAND,
			.output_patch = TNB_LINEAR_6144X704_OUTPUT_COMMAND,
		};
		for (n = 1; n < PTA_TNB_MAX_CORES; n++) {
			prepare->segment[n] = (struct pta_tnb_segment) {
				.command_count = TNB_LINEAR_6144X672_COMMAND_COUNT,
				.interrupt_mask =
					TNB_LINEAR_6144X672_INTERRUPT_MASK,
				.weight_offset = TNB_LINEAR_6144X704_WEIGHT_SIZE +
					(n - 1) * TNB_LINEAR_6144X672_WEIGHT_SIZE,
				.weight_size = TNB_LINEAR_6144X672_WEIGHT_SIZE,
				.output_offset = TNB_LINEAR_6144X704_OUTPUT_SIZE +
					(n - 1) * TNB_LINEAR_6144X672_OUTPUT_SIZE,
				.output_size = TNB_LINEAR_6144X672_OUTPUT_SIZE,
				.input_patch = TNB_LINEAR_6144X672_INPUT_COMMAND,
				.weight_patch = TNB_LINEAR_6144X672_WEIGHT_COMMAND,
				.output_patch = TNB_LINEAR_6144X672_OUTPUT_COMMAND,
			};
		}
	} else {
		return TEE_ERROR_BAD_PARAMETERS;
	}
	return TEE_SUCCESS;
}

static TEE_Result matmul_slot(struct tnb_session *session, uint32_t types,
			      TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT);
	const struct tnb_ta_matmul_slot_request *request =
		params[0].memref.buffer;
	struct tnb_ta_failure *report = params[3].memref.buffer;
	uint64_t command_blobs[PTA_TNB_MAX_CORES *
		TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT] = { 0 };
	struct pta_tnb_prepare_multi_slot slot_prepare = {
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
	TEE_Param core_params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	uint32_t input_size = 0;
	uint32_t output_size = 0;
	uint32_t chain_flags = 0;
	bool chain_begin = false;
	bool chain_end = false;
	const char *failure_phase = "validate";
	uint32_t failure_phase_id = TNB_TA_FAILURE_PHASE_VALIDATE;
	size_t n = 0;

	if (types != expected || !request ||
	    params[0].memref.size != sizeof(*request) ||
	    request->version != 1 ||
	    request->flags & ~TNB_TA_MATMUL_FLAGS_MASK ||
	    request->weight_slot >= TNB_TA_FFN_WEIGHT_SLOT_COUNT ||
	    !request->weight_cookie || request->reserved[0] ||
	    request->reserved[1] || request->reserved[2] ||
	    !params[1].memref.buffer || !params[2].memref.buffer ||
	    !report || params[3].memref.size < sizeof(*report) ||
	    !session->ffn_slots_active ||
	    request->weight_cookie !=
		session->ffn_weight_cookie[request->weight_slot])
		return TEE_ERROR_BAD_PARAMETERS;
	TEE_MemFill(report, 0, sizeof(*report));
	params[3].memref.size = sizeof(*report);
	chain_flags = request->flags & TNB_TA_MATMUL_CHAIN_FLAGS;
	if (!chain_flags || (chain_flags & (chain_flags - 1)))
		return TEE_ERROR_BAD_PARAMETERS;
	chain_begin = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_BEGIN;
	chain_end = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_END;
	if ((!session->chain_active && !chain_begin) ||
	    (session->chain_active && chain_begin) ||
	    (!session->chain_active &&
	     request->weight_slot != TNB_TA_FFN_WEIGHT_SLOT_GATE) ||
	    (session->chain_active &&
	     (request->weight_slot < session->ffn_weight_slot ||
	      request->weight_slot > session->ffn_weight_slot + 1)) ||
	    (chain_end &&
	     request->weight_slot != TNB_TA_FFN_WEIGHT_SLOT_DOWN) ||
	    (request->weight_slot == TNB_TA_FFN_WEIGHT_SLOT_DOWN &&
	     request->template_id != TNB_TA_TEMPLATE_LINEAR_6144X2048) ||
	    (request->weight_slot != TNB_TA_FFN_WEIGHT_SLOT_DOWN &&
	     request->template_id != TNB_TA_TEMPLATE_LINEAR_2048X6144))
		return TEE_ERROR_BAD_STATE;
	res = build_slot_job(request->template_id, command_blobs,
			     &slot_prepare.prepare, &input_size, &output_size);
	if (res)
		return res;
	if (params[1].memref.size != input_size ||
	    params[2].memref.size < output_size)
		return TEE_ERROR_BAD_PARAMETERS;
	slot_prepare.prepare.template_id = request->template_id;
	slot_prepare.prepare.weight_cookie = request->weight_cookie;
	slot_prepare.prepare.input_size = input_size;
	slot_prepare.prepare.output_size = output_size;
	slot_prepare.weight_slot = request->weight_slot;
	core_params[0].memref.buffer = &slot_prepare;
	core_params[0].memref.size = sizeof(slot_prepare);
	core_params[1].memref.buffer = command_blobs;
	core_params[1].memref.size = sizeof(command_blobs);
	core_params[2].memref.buffer = params[1].memref.buffer;
	core_params[2].memref.size = input_size;
	failure_phase = chain_begin ? "prepare-slot" : "reprepare-slot";
	failure_phase_id = chain_begin ? TNB_TA_FAILURE_PHASE_PREPARE :
		TNB_TA_FAILURE_PHASE_REPREPARE;
	res = core_invoke(session, chain_begin ?
		PTA_TNB_CMD_PREPARE_MULTI_SLOT :
		PTA_TNB_CMD_REPREPARE_MULTI_SLOT,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_NONE), core_params);
	if (res)
		goto out;
	if (chain_begin) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		failure_phase = "activate";
		failure_phase_id = TNB_TA_FAILURE_PHASE_ACTIVATE;
		res = core_invoke(session, PTA_TNB_CMD_ACTIVATE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			core_params);
		if (res)
			goto out;
	}
	TEE_MemFill(core_params, 0, sizeof(core_params));
	core_params[0].memref.buffer = params[2].memref.buffer;
	core_params[0].memref.size = output_size;
	core_params[1].memref.buffer = &status;
	core_params[1].memref.size = sizeof(status);
	failure_phase = "run";
	failure_phase_id = TNB_TA_FAILURE_PHASE_RUN;
	res = core_invoke(session, PTA_TNB_CMD_RUN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (res)
		goto out;
	params[2].memref.size = output_size;
	if (!chain_end) {
		session->chain_active = true;
		session->weight_cookie = request->weight_cookie;
		session->ffn_weight_slot = request->weight_slot;
		return TEE_SUCCESS;
	}
	TEE_MemFill(core_params, 0, sizeof(core_params));
	failure_phase = "close";
	failure_phase_id = TNB_TA_FAILURE_PHASE_CLOSE;
	res = core_invoke(session, PTA_TNB_CMD_CLOSE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (!res) {
		session->chain_active = false;
		session->ffn_slots_active = false;
		session->weight_cookie = 0;
		session->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
		session->ffn_weight_slot_mask = 0;
		TEE_MemFill(session->ffn_weight_cookie, 0,
			    sizeof(session->ffn_weight_cookie));
		return TEE_SUCCESS;
	}
out:
	report->version = TNB_TA_FAILURE_VERSION;
	report->phase = failure_phase_id;
	report->result = res;
	if (!get_core_status(session, &status)) {
		report->state = status.state;
		report->stage = status.stage;
		report->fault = status.fault;
		report->npu_status = status.npu_status;
		report->npu_raw_status = status.npu_raw_status;
		TEE_MemMove(report->iommu_status, status.iommu_status,
			    sizeof(report->iommu_status));
		TEE_MemMove(&report->last_success, &status.last_success,
			    sizeof(report->last_success));
		TEE_MemMove(&report->failure, &status.failure,
			    sizeof(report->failure));
		for (n = 0; n < TNB_TA_FAILURE_CORE_COUNT; ++n) {
			report->core_int_status[n] =
				status.failure.core[n].int_status;
			report->core_int_raw_status[n] =
				status.failure.core[n].int_raw_status;
			report->core_task_status[n] =
				status.failure.core[n].task_status;
			report->core_data_addr[n] =
				status.failure.core[n].data_addr;
		}
	}
	EMSG("matmul-slot slot=%" PRIu32 " phase=%s res=%#" PRIx32,
	     request->weight_slot, failure_phase, res);
	if (session->ffn_slots_active) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		(void)core_invoke(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			core_params);
	}
	session->chain_active = false;
	session->ffn_slots_active = false;
	session->weight_cookie = 0;
	session->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	session->ffn_weight_slot_mask = 0;
	TEE_MemFill(session->ffn_weight_cookie, 0,
		    sizeof(session->ffn_weight_cookie));
	return res;
}

static TEE_Result matmul(struct tnb_session *session, uint32_t types,
			 TEE_Param params[4])
{
	const struct tnb_ta_matmul_request *request = params[0].memref.buffer;
	uint64_t command_blobs[PTA_TNB_MAX_CORES *
		TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT] = { 0 };
	size_t command_blob_size = sizeof(command_blobs);
	uint32_t input_size = 0;
	uint32_t output_size = 0;
	struct pta_tnb_prepare_multi prepare = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.core_count = PTA_TNB_MAX_CORES,
		.weight_size = PTA_TNB_MAX_WEIGHT_SIZE,
		.flags = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
			 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
			 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
			 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
	};
	struct pta_tnb_status status = { 0 };
	TEE_Param core_params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	uint32_t chain_flags = 0;
	bool chain_begin = false;
	bool chain_continue = false;
	bool chain_end = false;
	bool core_owned = session->chain_active;
	const char *failure_phase = "validate";
	uint32_t failure_phase_id = TNB_TA_FAILURE_PHASE_VALIDATE;
	size_t n = 0;

	if (types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				     TEE_PARAM_TYPE_MEMREF_INPUT,
				     TEE_PARAM_TYPE_MEMREF_INPUT,
				     TEE_PARAM_TYPE_MEMREF_OUTPUT) ||
	    !request || params[0].memref.size != sizeof(*request) ||
	    request->version != 1 ||
	    (request->flags & ~TNB_TA_MATMUL_FLAGS_MASK) ||
	    !request->weight_cookie ||
	    request->reserved[0] ||
	    request->reserved[1] || request->reserved[2] ||
	    request->reserved[3] ||
	    !params[1].memref.buffer || !params[2].memref.buffer ||
	    !params[3].memref.buffer)
		return TEE_ERROR_BAD_PARAMETERS;
	chain_flags = request->flags & TNB_TA_MATMUL_CHAIN_FLAGS;
	if (chain_flags && (chain_flags & (chain_flags - 1)))
		return TEE_ERROR_BAD_PARAMETERS;
	chain_begin = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_BEGIN;
	chain_continue = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_CONTINUE;
	chain_end = chain_flags == TNB_TA_MATMUL_FLAG_CHAIN_END;
	if ((session->chain_active && !chain_continue && !chain_end) ||
	    (!session->chain_active && (chain_continue || chain_end)) ||
	    session->ffn_slots_active || session->ffn_weight_slot_mask)
		return TEE_ERROR_BAD_STATE;

	if (request->template_id == TNB_TA_TEMPLATE_LINEAR_2048X6144) {
		input_size = TNB_LINEAR_2048X2048_INPUT_SIZE;
		output_size = PTA_TNB_MAX_OUTPUT_SIZE;
		for (n = 0; n < PTA_TNB_MAX_CORES; n++) {
			TEE_MemMove(command_blobs +
				n * TNB_LINEAR_2048X2048_COMMAND_BLOB_COUNT,
				tnb_linear_2048x2048_command,
				sizeof(tnb_linear_2048x2048_command));
			prepare.segment[n] = (struct pta_tnb_segment) {
				.command_count = TNB_LINEAR_2048X2048_COMMAND_COUNT,
				.interrupt_mask =
					TNB_LINEAR_2048X2048_INTERRUPT_MASK,
				.weight_offset = n *
					TNB_LINEAR_2048X2048_WEIGHT_SIZE,
				.weight_size = TNB_LINEAR_2048X2048_WEIGHT_SIZE,
				.output_offset = n *
					TNB_LINEAR_2048X2048_OUTPUT_SIZE,
				.output_size = TNB_LINEAR_2048X2048_OUTPUT_SIZE,
				.input_patch = TNB_LINEAR_2048X2048_INPUT_COMMAND,
				.weight_patch = TNB_LINEAR_2048X2048_WEIGHT_COMMAND,
				.output_patch = TNB_LINEAR_2048X2048_OUTPUT_COMMAND,
			};
		}
	} else if (request->template_id == TNB_TA_TEMPLATE_LINEAR_6144X2048) {
		input_size = TNB_LINEAR_6144X704_INPUT_SIZE;
		output_size = TNB_LINEAR_6144X704_OUTPUT_SIZE +
			2 * TNB_LINEAR_6144X672_OUTPUT_SIZE;
		TEE_MemMove(command_blobs, tnb_linear_6144x704_command,
			    sizeof(tnb_linear_6144x704_command));
		TEE_MemMove(command_blobs +
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT,
			    tnb_linear_6144x672_command,
			    sizeof(tnb_linear_6144x672_command));
		TEE_MemMove(command_blobs +
			    TNB_LINEAR_6144X704_COMMAND_BLOB_COUNT +
			    TNB_LINEAR_6144X672_COMMAND_BLOB_COUNT,
			    tnb_linear_6144x672_command,
			    sizeof(tnb_linear_6144x672_command));
		prepare.segment[0] = (struct pta_tnb_segment) {
			.command_count = TNB_LINEAR_6144X704_COMMAND_COUNT,
			.interrupt_mask = TNB_LINEAR_6144X704_INTERRUPT_MASK,
			.weight_size = TNB_LINEAR_6144X704_WEIGHT_SIZE,
			.output_size = TNB_LINEAR_6144X704_OUTPUT_SIZE,
			.input_patch = TNB_LINEAR_6144X704_INPUT_COMMAND,
			.weight_patch = TNB_LINEAR_6144X704_WEIGHT_COMMAND,
			.output_patch = TNB_LINEAR_6144X704_OUTPUT_COMMAND,
		};
		for (n = 1; n < PTA_TNB_MAX_CORES; n++) {
			prepare.segment[n] = (struct pta_tnb_segment) {
				.command_count = TNB_LINEAR_6144X672_COMMAND_COUNT,
				.interrupt_mask =
					TNB_LINEAR_6144X672_INTERRUPT_MASK,
				.weight_offset = TNB_LINEAR_6144X704_WEIGHT_SIZE +
					(n - 1) * TNB_LINEAR_6144X672_WEIGHT_SIZE,
				.weight_size = TNB_LINEAR_6144X672_WEIGHT_SIZE,
				.output_offset = TNB_LINEAR_6144X704_OUTPUT_SIZE +
					(n - 1) * TNB_LINEAR_6144X672_OUTPUT_SIZE,
				.output_size = TNB_LINEAR_6144X672_OUTPUT_SIZE,
				.input_patch = TNB_LINEAR_6144X672_INPUT_COMMAND,
				.weight_patch = TNB_LINEAR_6144X672_WEIGHT_COMMAND,
				.output_patch = TNB_LINEAR_6144X672_OUTPUT_COMMAND,
			};
		}
	} else {
		return TEE_ERROR_BAD_PARAMETERS;
	}
	if (params[1].memref.size != input_size ||
	    params[2].memref.size != PTA_TNB_MAX_WEIGHT_SIZE ||
	    params[3].memref.size < output_size)
		return TEE_ERROR_BAD_PARAMETERS;

	prepare.template_id = request->template_id;
	prepare.weight_cookie = request->weight_cookie;
	prepare.input_size = input_size;
	prepare.output_size = output_size;
	core_params[0].memref.buffer = &prepare;
	core_params[0].memref.size = sizeof(prepare);
	core_params[1].memref.buffer = command_blobs;
	core_params[1].memref.size = command_blob_size;
	core_params[2].memref.buffer = params[1].memref.buffer;
	core_params[2].memref.size = input_size;
	core_params[3].memref.buffer = params[2].memref.buffer;
	core_params[3].memref.size = params[2].memref.size;
	failure_phase = chain_continue || chain_end ? "reprepare" : "prepare";
	failure_phase_id = chain_continue || chain_end ?
		TNB_TA_FAILURE_PHASE_REPREPARE : TNB_TA_FAILURE_PHASE_PREPARE;
	/* Keep the secure NPU window open; the PTA stalls IOMMU during remap. */
	res = core_invoke(session,
		(chain_continue || chain_end) ?
			PTA_TNB_CMD_REPREPARE_MULTI :
			PTA_TNB_CMD_PREPARE_MULTI,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT), core_params);
	if (res)
		goto out;
	core_owned = true;
	if (!chain_continue && !chain_end) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		failure_phase = "activate";
		failure_phase_id = TNB_TA_FAILURE_PHASE_ACTIVATE;
		res = core_invoke(session, PTA_TNB_CMD_ACTIVATE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			core_params);
		if (res)
			goto out;
	}
	TEE_MemFill(core_params, 0, sizeof(core_params));
	core_params[0].memref.buffer = params[3].memref.buffer;
	core_params[0].memref.size = output_size;
	core_params[1].memref.buffer = &status;
	core_params[1].memref.size = sizeof(status);
	failure_phase = "run";
	failure_phase_id = TNB_TA_FAILURE_PHASE_RUN;
	res = core_invoke(session, PTA_TNB_CMD_RUN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), core_params);
	if (res)
		goto out;
	params[3].memref.size = output_size;
	if (chain_begin) {
		session->chain_active = true;
		session->weight_cookie = request->weight_cookie;
		TEE_MemFill(&status, 0, sizeof(status));
		return TEE_SUCCESS;
	}
	if (chain_continue) {
		session->chain_active = true;
		session->weight_cookie = request->weight_cookie;
		TEE_MemFill(&status, 0, sizeof(status));
		return TEE_SUCCESS;
	}
	TEE_MemFill(core_params, 0, sizeof(core_params));
	failure_phase = "close";
	failure_phase_id = TNB_TA_FAILURE_PHASE_CLOSE;
	res = core_invoke(session, PTA_TNB_CMD_CLOSE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), core_params);
	if (!res)
		core_owned = false;
	if (chain_end) {
		session->chain_active = false;
		session->weight_cookie = 0;
	}
out:
	if (res) {
		struct pta_tnb_status failure = { 0 };
		struct tnb_ta_failure report = {
			.version = TNB_TA_FAILURE_VERSION,
			.phase = failure_phase_id,
			.result = res,
		};
		TEE_Result status_res = get_core_status(session, &failure);

		if (!status_res) {
			report.state = failure.state;
			report.stage = failure.stage;
			report.fault = failure.fault;
			report.npu_status = failure.npu_status;
			report.npu_raw_status = failure.npu_raw_status;
			TEE_MemMove(report.iommu_status, failure.iommu_status,
				    sizeof(report.iommu_status));
			TEE_MemMove(&report.last_success, &failure.last_success,
				    sizeof(report.last_success));
			TEE_MemMove(&report.failure, &failure.failure,
				    sizeof(report.failure));
			for (n = 0; n < TNB_TA_FAILURE_CORE_COUNT; n++) {
				report.core_int_status[n] =
					failure.failure.core[n].int_status;
				report.core_int_raw_status[n] =
					failure.failure.core[n].int_raw_status;
				report.core_task_status[n] =
					failure.failure.core[n].task_status;
				report.core_data_addr[n] =
					failure.failure.core[n].data_addr;
			}
			EMSG("matmul template=%" PRIu32 " phase=%s res=%#" PRIx32
			     " state=%" PRIu32 " stage=%" PRIu32
			     " fault=%" PRIu32 " npu=%#" PRIx32
			     " raw=%#" PRIx32 " iommu=%#" PRIx32
			     ",%#" PRIx32 ",%#" PRIx32 ",%#" PRIx32,
			     request->template_id, failure_phase, res,
			     failure.state, failure.stage, failure.fault,
			     failure.npu_status, failure.npu_raw_status,
			     failure.iommu_status[0], failure.iommu_status[1],
			     failure.iommu_status[2], failure.iommu_status[3]);
		} else {
			EMSG("matmul template=%" PRIu32 " phase=%s res=%#" PRIx32
			     " status_res=%#" PRIx32,
			     request->template_id, failure_phase, res, status_res);
		}
		if (params[3].memref.size >= sizeof(report)) {
			TEE_MemMove(params[3].memref.buffer, &report, sizeof(report));
			params[3].memref.size = sizeof(report);
		}
	}
	if (res && core_owned) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		(void)core_invoke(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE), core_params);
		session->chain_active = false;
		session->weight_cookie = 0;
	}
	if (res) {
		session->chain_active = false;
		session->weight_cookie = 0;
	}
	TEE_MemFill(&status, 0, sizeof(status));
	return res;
}

static TEE_Result abort_chain(struct tnb_session *session, uint32_t types)
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);
	TEE_Param params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;

	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;
	if (!session->chain_active && !session->ffn_slots_active &&
	    !session->ffn_weight_slot_mask)
		return TEE_SUCCESS;
	res = core_invoke(session, PTA_TNB_CMD_CLOSE, expected, params);
	session->chain_active = false;
	session->ffn_slots_active = false;
	session->weight_cookie = 0;
	session->ffn_weight_slot = TNB_TA_FFN_WEIGHT_SLOT_COUNT;
	session->ffn_weight_slot_mask = 0;
	TEE_MemFill(session->ffn_weight_cookie, 0,
		    sizeof(session->ffn_weight_cookie));
	return res;
}

static TEE_Result diag_single_linear(struct tnb_session *session,
				     uint32_t types, TEE_Param params[4])
{
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT);
	struct pta_tnb_prepare prepare = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.template_id = TNB_TA_TEMPLATE_LINEAR_2048X6144,
		.command_count = TNB_LINEAR_2048X2048_COMMAND_COUNT,
		.interrupt_mask = TNB_LINEAR_2048X2048_INTERRUPT_MASK,
		.input_size = TNB_TA_DIAG_SINGLE_INPUT_SIZE,
		.weight_size = TNB_TA_DIAG_SINGLE_WEIGHT_SIZE,
		.output_size = TNB_TA_DIAG_SINGLE_OUTPUT_SIZE,
		.input_patch = TNB_LINEAR_2048X2048_INPUT_COMMAND,
		.weight_patch = TNB_LINEAR_2048X2048_WEIGHT_COMMAND,
		.output_patch = TNB_LINEAR_2048X2048_OUTPUT_COMMAND,
		.reserved[0] = PTA_TNB_PREPARE_FLAG_SECURE_PTE |
				 PTA_TNB_PREPARE_FLAG_FULL_SECURITY |
				 PTA_TNB_PREPARE_FLAG_UNCACHED_COMMAND |
				 PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT,
	};
	struct pta_tnb_status status = { 0 };
	struct tnb_ta_failure *report = params[3].memref.buffer;
	TEE_Param core_params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	uint32_t failure_phase = TNB_TA_FAILURE_PHASE_VALIDATE;
	bool core_owned = false;
	size_t n = 0;

	if (types != expected || session->chain_active ||
	    !params[0].memref.buffer ||
	    params[0].memref.size != TNB_TA_DIAG_SINGLE_INPUT_SIZE ||
	    !params[1].memref.buffer ||
	    params[1].memref.size != TNB_TA_DIAG_SINGLE_WEIGHT_SIZE ||
	    !params[2].memref.buffer ||
	    params[2].memref.size < TNB_TA_DIAG_SINGLE_OUTPUT_SIZE ||
	    !report || params[3].memref.size < sizeof(*report))
		return TEE_ERROR_BAD_PARAMETERS;
	TEE_MemFill(report, 0, sizeof(*report));
	params[3].memref.size = sizeof(*report);

	core_params[0].memref.buffer = &prepare;
	core_params[0].memref.size = sizeof(prepare);
	core_params[1].memref.buffer =
		(void *)tnb_linear_2048x2048_command;
	core_params[1].memref.size =
		sizeof(tnb_linear_2048x2048_command);
	core_params[2].memref.buffer = params[0].memref.buffer;
	core_params[2].memref.size = params[0].memref.size;
	core_params[3].memref.buffer = params[1].memref.buffer;
	core_params[3].memref.size = params[1].memref.size;
	failure_phase = TNB_TA_FAILURE_PHASE_PREPARE;
	res = core_invoke(session, PTA_TNB_CMD_PREPARE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT), core_params);
	if (res)
		goto out;
	core_owned = true;

	TEE_MemFill(core_params, 0, sizeof(core_params));
	failure_phase = TNB_TA_FAILURE_PHASE_ACTIVATE;
	res = core_invoke(session, PTA_TNB_CMD_ACTIVATE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (res)
		goto out;

	TEE_MemFill(core_params, 0, sizeof(core_params));
	core_params[0].memref.buffer = params[2].memref.buffer;
	core_params[0].memref.size = TNB_TA_DIAG_SINGLE_OUTPUT_SIZE;
	core_params[1].memref.buffer = &status;
	core_params[1].memref.size = sizeof(status);
	failure_phase = TNB_TA_FAILURE_PHASE_RUN;
	res = core_invoke(session, PTA_TNB_CMD_RUN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (res)
		goto out;
	params[2].memref.size = TNB_TA_DIAG_SINGLE_OUTPUT_SIZE;

	TEE_MemFill(core_params, 0, sizeof(core_params));
	failure_phase = TNB_TA_FAILURE_PHASE_CLOSE;
	res = core_invoke(session, PTA_TNB_CMD_CLOSE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (!res)
		core_owned = false;
out:
	if (res) {
		struct pta_tnb_status failure = { 0 };

		report->version = TNB_TA_FAILURE_VERSION;
		report->phase = failure_phase;
		report->result = res;
		if (!get_core_status(session, &failure)) {
			report->state = failure.state;
			report->stage = failure.stage;
			report->fault = failure.fault;
			report->npu_status = failure.npu_status;
			report->npu_raw_status = failure.npu_raw_status;
			TEE_MemMove(report->iommu_status, failure.iommu_status,
				    sizeof(report->iommu_status));
			TEE_MemMove(&report->last_success, &failure.last_success,
				    sizeof(report->last_success));
			TEE_MemMove(&report->failure, &failure.failure,
				    sizeof(report->failure));
			for (n = 0; n < TNB_TA_FAILURE_CORE_COUNT; n++) {
				report->core_int_status[n] =
					failure.failure.core[n].int_status;
				report->core_int_raw_status[n] =
					failure.failure.core[n].int_raw_status;
				report->core_task_status[n] =
					failure.failure.core[n].task_status;
				report->core_data_addr[n] =
					failure.failure.core[n].data_addr;
			}
		}
		EMSG("single-linear phase=%" PRIu32 " res=%#" PRIx32
		     " state=%" PRIu32 " stage=%" PRIu32
		     " fault=%" PRIu32,
		     failure_phase, res, report->state, report->stage,
		     report->fault);
	}
	if (res && core_owned) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		(void)core_invoke(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE),
			core_params);
	}
	TEE_MemFill(&status, 0, sizeof(status));
	return res;
}

static void copy_status(struct tnb_ta_selftest *out,
			const struct pta_tnb_status *status)
{
	out->core_state = status->state;
	out->stage = status->stage;
	out->fault = status->fault;
	out->npu_status = status->npu_status;
	out->npu_raw_status = status->npu_raw_status;
	TEE_MemMove(out->iommu_status, status->iommu_status,
		    sizeof(out->iommu_status));
	TEE_MemMove(out->reserved, status->reserved, sizeof(out->reserved));
	TEE_MemMove(out->debug, status->debug, sizeof(out->debug));
}

static TEE_Result get_core_status(struct tnb_session *session,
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

struct tnb_verify_diag {
	uint32_t difference;
	uint32_t count;
	uint32_t first;
	uint32_t last;
	uint32_t first_actual;
	uint32_t first_expected;
	uint32_t second;
	uint32_t second_actual;
	uint32_t second_expected;
};

static bool compare_buffers(const uint8_t *left, const uint8_t *right,
			    size_t size, struct tnb_verify_diag *diag)
{
	volatile uint32_t difference = 0;
	size_t n = 0;

	diag->first = UINT32_MAX;
	diag->second = UINT32_MAX;
	for (n = 0; n < size; n++) {
		uint32_t actual = left[n];
		uint32_t expected = right[n];
		uint32_t delta = actual ^ expected;

		difference |= delta;
		if (!delta)
			continue;
		if (!diag->count) {
			diag->first = n;
			diag->first_actual = actual;
			diag->first_expected = expected;
		} else if (diag->count == 1) {
			diag->second = n;
			diag->second_actual = actual;
			diag->second_expected = expected;
		}
		diag->last = n;
		diag->count++;
	}
	diag->difference = difference;
	return difference != 0;
}

static void copy_verify_diag(struct tnb_ta_selftest *out,
			     const struct tnb_verify_diag *diag)
{
	uint32_t *debug = out->debug + TNB_VERIFY_DEBUG_BASE;

	debug[0] = TNB_VERIFY_DEBUG_MAGIC;
	debug[1] = diag->difference;
	debug[2] = diag->count;
	debug[3] = diag->first;
	debug[4] = diag->last;
	debug[5] = diag->first_actual;
	debug[6] = diag->first_expected;
	debug[7] = diag->second;
	debug[8] = diag->second_actual;
	debug[9] = diag->second_expected;
	out->mismatch_first = diag->first;
	out->mismatch_last = diag->last;
	out->mismatch_count = diag->count;
	out->mismatch_sample_offset = diag->first;
	out->mismatch_actual[0] = diag->first_actual;
	out->mismatch_expected[0] = diag->first_expected;
	out->mismatch_actual[1] = diag->second_actual;
	out->mismatch_expected[1] = diag->second_expected;
}

static TEE_Result selftest(struct tnb_session *session, uint32_t types,
			   TEE_Param params[4])
{
	const struct tnb_ta_selftest_request *request =
		params[0].memref.buffer;
	uint32_t expected = 0;
	struct tnb_ta_selftest out = { 0 };
	struct pta_tnb_status status = { 0 };
	struct pta_tnb_prepare prepare = {
		.abi_version = PTA_TNB_ABI_VERSION,
		.template_id = 1,
		.command_count = TNB_COMMAND_COUNT,
		.interrupt_mask = TNB_INTERRUPT_MASK,
		.input_size = TNB_A_SIZE,
		.weight_size = TNB_B_SIZE,
		.output_size = TNB_C_SIZE,
		.input_patch = TNB_A_COMMAND,
		.weight_patch = TNB_B_COMMAND,
		.output_patch = TNB_C_COMMAND,
	};
	uint8_t output[TNB_C_SIZE] = { 0 };
	struct tnb_verify_diag verify_diag = { 0 };
	TEE_Param core_params[4] = { 0 };
	TEE_Result res = TEE_SUCCESS;
	bool prepared = false;
	bool nonsecure_weight = false;

	if (!request || params[0].memref.size != sizeof(*request) ||
	    (request->flags & ~TNB_TA_SELFTEST_FLAGS_MASK) ||
	    request->reserved[0] || request->reserved[1] || request->reserved[2])
		return TEE_ERROR_BAD_PARAMETERS;
	nonsecure_weight = request->flags &
			   TNB_TA_SELFTEST_FLAG_NONSECURE_WEIGHT;
	expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				   TEE_PARAM_TYPE_MEMREF_OUTPUT,
				   nonsecure_weight ?
				   TEE_PARAM_TYPE_MEMREF_INPUT :
				   TEE_PARAM_TYPE_NONE,
				   TEE_PARAM_TYPE_NONE);
	if (types != expected ||
	    (nonsecure_weight && (!params[2].memref.buffer ||
				  params[2].memref.size != TNB_B_SIZE)))
		return TEE_ERROR_BAD_PARAMETERS;
	if (params[1].memref.size < sizeof(out)) {
		params[1].memref.size = sizeof(out);
		return TEE_ERROR_SHORT_BUFFER;
	}
	prepare.reserved[0] = request->flags &
		(TNB_TA_SELFTEST_FLAG_SECURE_PTE |
		 TNB_TA_SELFTEST_FLAG_FULL_SECURITY |
		 TNB_TA_SELFTEST_FLAG_DIRECT_PHYS |
		 TNB_TA_SELFTEST_FLAG_TRACE_STEPS |
		 TNB_TA_SELFTEST_FLAG_UNCACHED_COMMAND);
	if (nonsecure_weight)
		prepare.reserved[0] |=
			PTA_TNB_PREPARE_FLAG_NONSECURE_WEIGHT;

	core_params[0].memref.buffer = &prepare;
	core_params[0].memref.size = sizeof(prepare);
	core_params[1].memref.buffer = (void *)tnb_command;
	core_params[1].memref.size = sizeof(tnb_command);
	core_params[2].memref.buffer = (void *)tnb_a;
	core_params[2].memref.size = sizeof(tnb_a);
	core_params[3].memref.buffer = nonsecure_weight ?
		params[2].memref.buffer : (void *)tnb_b;
	core_params[3].memref.size = nonsecure_weight ?
		params[2].memref.size : sizeof(tnb_b);
	res = core_invoke(session, PTA_TNB_CMD_PREPARE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT,
				TEE_PARAM_TYPE_MEMREF_INPUT), core_params);
	if (res)
		goto out;
	prepared = true;
	if (request->flags & TNB_TA_SELFTEST_FLAG_PREPARE_ONLY) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		res = core_invoke(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE),
			core_params);
		if (res) {
			(void)get_core_status(session, &status);
			copy_status(&out, &status);
			goto out;
		}
		prepared = false;
		(void)get_core_status(session, &status);
		copy_status(&out, &status);
		out.passed = 1;
		goto out;
	}

	TEE_MemFill(core_params, 0, sizeof(core_params));
	res = core_invoke(session, PTA_TNB_CMD_ACTIVATE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (res)
		goto out;

	TEE_MemFill(core_params, 0, sizeof(core_params));
	core_params[0].memref.buffer = output;
	core_params[0].memref.size = sizeof(output);
	core_params[1].memref.buffer = &status;
	core_params[1].memref.size = sizeof(status);
	res = core_invoke(session, PTA_TNB_CMD_RUN,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	copy_status(&out, &status);
	if (res)
		goto out;

	if (compare_buffers(output, tnb_c, sizeof(output), &verify_diag)) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		(void)core_invoke(session, PTA_TNB_CMD_LOCK,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			core_params);
		(void)get_core_status(session, &status);
		copy_status(&out, &status);
		copy_verify_diag(&out, &verify_diag);
		out.reserved[0] = TNB_VERIFY_DEBUG_MAGIC;
		out.reserved[1] = verify_diag.difference;
		out.reserved[2] = verify_diag.count;
		out.reserved[3] = verify_diag.first;
		res = TEE_ERROR_SECURITY;
		goto out;
	}

	TEE_MemFill(core_params, 0, sizeof(core_params));
	res = core_invoke(session, PTA_TNB_CMD_CLOSE,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
		core_params);
	if (!res)
		out.passed = 1;
out:
	if (res && prepared && res != TEE_ERROR_SECURITY) {
		TEE_MemFill(core_params, 0, sizeof(core_params));
		(void)core_invoke(session, PTA_TNB_CMD_CLOSE,
			TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
					TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE),
			core_params);
	}
	TEE_MemMove(params[1].memref.buffer, &out, sizeof(out));
	params[1].memref.size = sizeof(out);
	TEE_MemFill(output, 0, sizeof(output));
	return res;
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
	const uint32_t expected =
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE);

	(void)params;
	struct tnb_session *ctx = NULL;
	struct pta_tnb_caps core_caps = { 0 };
	TEE_Param core_params[4] = { 0 };
	uint32_t origin = TEE_ORIGIN_TEE;
	TEE_Result res = TEE_SUCCESS;
	if (types != expected)
		return TEE_ERROR_BAD_PARAMETERS;

	res = check_client();
	if (res)
		return res;
	ctx = TEE_Malloc(sizeof(*ctx), TEE_MALLOC_FILL_ZERO);
	if (!ctx)
		return TEE_ERROR_OUT_OF_MEMORY;
	res = TEE_OpenTASession(&(const TEE_UUID)PTA_TNB_UUID,
				TEE_TIMEOUT_INFINITE, 0, NULL, &ctx->core, &origin);
	if (res) {
		TEE_Free(ctx);
		return res;
	}
	core_params[0].memref.buffer = &core_caps;
	core_params[0].memref.size = sizeof(core_caps);
	res = core_invoke(ctx, PTA_TNB_CMD_GET_CAPS,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), core_params);
	if (res || !valid_core_caps(&core_caps)) {
		TEE_CloseTASession(ctx->core);
		TEE_MemFill(ctx, 0, sizeof(*ctx));
		TEE_Free(ctx);
		return res ? res : TEE_ERROR_SECURITY;
	}
	*session = ctx;
	return TEE_SUCCESS;
}

void TA_CloseSessionEntryPoint(void *session)
{
	struct tnb_session *ctx = session;

	if (!ctx)
		return;
	(void)abort_chain(ctx,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE));
	TEE_CloseTASession(ctx->core);
	TEE_MemFill(ctx, 0, sizeof(*ctx));
	TEE_Free(ctx);
}

TEE_Result TA_InvokeCommandEntryPoint(void *session, uint32_t command,
				      uint32_t types, TEE_Param params[4])
{
	struct tnb_session *ctx = session;

	if (!ctx)
		return TEE_ERROR_BAD_STATE;

	switch (command) {
	case TNB_TA_CMD_GET_CAPS:
		return get_caps(ctx, types, params);
	case TNB_TA_CMD_SELFTEST:
		return selftest(ctx, types, params);
	case TNB_TA_CMD_MATMUL:
		return matmul(ctx, types, params);
	case TNB_TA_CMD_ABORT:
		return abort_chain(ctx, types);
	case TNB_TA_CMD_DIAG_SINGLE_LINEAR:
		return diag_single_linear(ctx, types, params);
	case TNB_TA_CMD_GET_PROFILE:
		return get_profile(ctx, types, params);
	case TNB_TA_CMD_BEGIN_FFN_SLOT:
		return begin_ffn_slot(ctx, types, params);
	case TNB_TA_CMD_MATMUL_SLOT:
		return matmul_slot(ctx, types, params);
	default:
		return TEE_ERROR_NOT_SUPPORTED;
	}
}
