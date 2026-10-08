#ifndef LLM_TZ_TNB_CLIENT_H
#define LLM_TZ_TNB_CLIENT_H

#include <tee_internal_api.h>

struct llm_tz_tnb_client {
	TEE_TASessionHandle session;
};

void llm_tz_tnb_close(struct llm_tz_tnb_client *client);
TEE_Result llm_tz_tnb_get_caps(struct llm_tz_tnb_client *client,
			       uint32_t param_types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_get_profile(struct llm_tz_tnb_client *client,
				  uint32_t param_types, TEE_Param params[4]);

struct pta_tnb_gemm_batch;
TEE_Result llm_tz_tnb_register_weight(struct llm_tz_tnb_client *client,
                                      TEE_Param b, uint32_t *handle);
TEE_Result llm_tz_tnb_begin_registered(struct llm_tz_tnb_client *client,
                                      const struct pta_tnb_gemm_batch *batch,
                                      const uint32_t handles[3]);
struct llm_tz_tnb_failure;
TEE_Result llm_tz_tnb_group(struct llm_tz_tnb_client *client, uint32_t first,
                           uint32_t count, uint32_t m, void *a, size_t a_size,
                           void *c, size_t c_size, struct llm_tz_tnb_failure *failure,
                           uint32_t *failed_job);
TEE_Result llm_tz_tnb_end(struct llm_tz_tnb_client *client);

#endif
