#ifndef LLM_TZ_TNB_FFN_H
#define LLM_TZ_TNB_FFN_H

#include <tee_internal_api.h>

#include "secure_tensor.h"
#include "tnb_client.h"

TEE_Result llm_tz_tnb_ffn(struct llm_tz_secure_tensor_pool *pool,
			  struct llm_tz_tnb_client *tnb,
			  uint32_t param_types, TEE_Param params[4]);

#endif
