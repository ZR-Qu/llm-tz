#ifndef LLM_TZ_POLICY_STORE_H
#define LLM_TZ_POLICY_STORE_H

#include <tee_internal_api.h>

#include "include/layer_common.h"

TEE_Result llm_tz_policy_store_write(const struct llm_tz_policy_binding *binding);
TEE_Result llm_tz_policy_store_verify(const struct llm_tz_policy_binding *binding);
TEE_Result llm_tz_policy_store_read(struct llm_tz_policy_binding *binding);
TEE_Result llm_tz_policy_store_write_runner_auth_key(const struct llm_tz_runner_auth_key *auth_key);
TEE_Result llm_tz_policy_store_read_runner_auth_key(struct llm_tz_runner_auth_key *auth_key);
TEE_Result llm_tz_policy_store_write_rknpu_measurement(
    const struct llm_tz_rknpu_measurement_baseline *baseline);
TEE_Result llm_tz_policy_store_read_rknpu_measurement(
    struct llm_tz_rknpu_measurement_baseline *baseline);
TEE_Result llm_tz_policy_store_is_sealed(void);
TEE_Result llm_tz_policy_store_seal(void);

#endif
