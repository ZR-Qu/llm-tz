#ifndef LLM_TZ_TNB_CORE_CLIENT_H
#define LLM_TZ_TNB_CORE_CLIENT_H

#include <stdbool.h>
#include <tee_internal_api.h>

#include "include/layer_common.h"
#include "tnb_ta.h"

struct llm_tz_tnb_core_client {
	TEE_TASessionHandle session;
	bool chain_active;
	bool ffn_slots_active;
	uint32_t ffn_weight_slot;
	uint32_t ffn_weight_slot_mask;
	uint32_t ffn_weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT];
	uint32_t cached_weight_cookie[3];
};

void llm_tz_tnb_core_close(struct llm_tz_tnb_core_client *client);
TEE_Result llm_tz_tnb_core_abort(struct llm_tz_tnb_core_client *client);
TEE_Result llm_tz_tnb_core_begin_ffn_slot(
	struct llm_tz_tnb_core_client *client, uint32_t weight_slot,
	uint32_t weight_cookie, void *weight, size_t weight_size);
TEE_Result llm_tz_tnb_core_prepare_ffn_slot_set(
	struct llm_tz_tnb_core_client *client,
	const uint32_t weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT],
	void *const weight[TNB_TA_FFN_WEIGHT_SLOT_COUNT],
	const size_t weight_size[TNB_TA_FFN_WEIGHT_SLOT_COUNT]);
TEE_Result llm_tz_tnb_core_select_ffn_slot_set(
	struct llm_tz_tnb_core_client *client,
	const uint32_t weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT]);
TEE_Result llm_tz_tnb_core_exec_gate_up(
	struct llm_tz_tnb_core_client *client, uint32_t rows,
	const uint32_t weight_cookie[TNB_TA_FFN_WEIGHT_SLOT_COUNT],
	bool select_cached, void *input, size_t input_size,
	void *gate, size_t gate_size, void *up, size_t up_size,
	struct tnb_ta_failure *failure);
TEE_Result llm_tz_tnb_core_exec_down(
	struct llm_tz_tnb_core_client *client, uint32_t rows,
	uint32_t weight_cookie, void *input, size_t input_size,
	void *output, size_t output_size, struct tnb_ta_failure *failure);
TEE_Result llm_tz_tnb_core_matmul_slot(
	struct llm_tz_tnb_core_client *client, uint32_t template_id,
	uint32_t flags, uint32_t weight_slot, uint32_t weight_cookie,
	void *input, size_t input_size, void *output, size_t *output_size,
	struct tnb_ta_failure *failure);
TEE_Result llm_tz_tnb_core_get_profile(
	struct llm_tz_tnb_core_client *client, struct tnb_ta_profile *profile);
bool llm_tz_tnb_core_is_open(const struct llm_tz_tnb_core_client *client);

#ifdef LLM_TZ_SECURE_RAM_TEST
TEE_Result llm_tz_tnb_core_secure_ram_test_begin(
	struct llm_tz_tnb_core_client *client,
	struct llm_tz_secure_ram_test_info *info);
TEE_Result llm_tz_tnb_core_secure_ram_test_check(
	struct llm_tz_tnb_core_client *client,
	struct llm_tz_secure_ram_test_check *check);
TEE_Result llm_tz_tnb_core_secure_ram_test_end(
	struct llm_tz_tnb_core_client *client);
#endif

#endif
