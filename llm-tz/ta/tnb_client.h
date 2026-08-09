#ifndef LLM_TZ_TNB_CLIENT_H
#define LLM_TZ_TNB_CLIENT_H

#include <tee_internal_api.h>

struct llm_tz_tnb_client {
	TEE_TASessionHandle session;
};

void llm_tz_tnb_close(struct llm_tz_tnb_client *client);
TEE_Result llm_tz_tnb_abort(struct llm_tz_tnb_client *client);
TEE_Result llm_tz_tnb_get_caps(struct llm_tz_tnb_client *client,
			       uint32_t param_types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_get_profile(struct llm_tz_tnb_client *client,
				  uint32_t param_types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_selftest(struct llm_tz_tnb_client *client,
			       uint32_t param_types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_matmul(struct llm_tz_tnb_client *client,
			     uint32_t param_types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_begin_ffn_slot(struct llm_tz_tnb_client *client,
				     uint32_t param_types,
				     TEE_Param params[4]);
TEE_Result llm_tz_tnb_matmul_slot(struct llm_tz_tnb_client *client,
				  uint32_t param_types,
				  TEE_Param params[4]);
TEE_Result llm_tz_tnb_diag_single_linear(struct llm_tz_tnb_client *client,
					 uint32_t param_types,
					 TEE_Param params[4]);

#endif
