#ifndef LLM_TZ_TNB_CLIENT_H
#define LLM_TZ_TNB_CLIENT_H

#include <tee_internal_api.h>
#include "include/layer_common.h"
#include "tnb_ta.h"

struct llm_tz_tnb_client {
	TEE_TASessionHandle session;
	uint32_t state;
	uint32_t stage;
	uint32_t fault;
	struct llm_tz_tnb_diag diag;
	uint32_t bank1[4]; /* status, raw, irq, fault IOVA */
	struct tnb_ta_batch batch;
};

void llm_tz_tnb_close(struct llm_tz_tnb_client *client);
TEE_Result llm_tz_tnb_get_caps(struct llm_tz_tnb_client *client,
			       uint32_t types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_gemm(struct llm_tz_tnb_client *client,
			   uint32_t types, TEE_Param params[4]);
TEE_Result llm_tz_tnb_begin(struct llm_tz_tnb_client *client,
			    struct tnb_ta_batch *batch, TEE_Param b[3]);
TEE_Result llm_tz_tnb_step(struct llm_tz_tnb_client *client, uint32_t index, uint32_t m,
			   void *a, size_t a_size, void *c, size_t c_size);
TEE_Result llm_tz_tnb_end(struct llm_tz_tnb_client *client);
TEE_Result llm_tz_tnb_repeat(struct llm_tz_tnb_client *client,
			    uint32_t command, uint32_t types,
			    TEE_Param params[4]);

#endif
