#ifndef LLM_TZ_POLICY_STORE_H
#define LLM_TZ_POLICY_STORE_H

#include <tee_internal_api.h>

#include "include/layer_common.h"

TEE_Result llm_tz_policy_store_write(const struct llm_tz_policy_binding *binding);
TEE_Result llm_tz_policy_store_verify(const struct llm_tz_policy_binding *binding);

#endif
