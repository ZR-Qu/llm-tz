#ifndef LLM_TZ_GENERIC_FFN_H
#define LLM_TZ_GENERIC_FFN_H
#include <tee_internal_api.h>
#include "tnb_client.h"
#include "include/layer_common.h"
/* Model-layer registry; TNB handles remain model-independent. */
struct llm_tz_generic_weights {
    uint32_t handles[LLM_TZ_MAX_FFN_BLOCKS][3];
    bool ready[LLM_TZ_MAX_FFN_BLOCKS];
};
TEE_Result llm_tz_generic_register(struct llm_tz_tnb_client *client,
                                 struct llm_tz_generic_weights *weights,
                                 uint32_t types, TEE_Param params[4]);
TEE_Result llm_tz_generic_ffn(struct llm_tz_tnb_client *client,
                            struct llm_tz_generic_weights *weights,
                            uint32_t types, TEE_Param params[4]);
#endif

void llm_tz_generic_profile(struct llm_tz_ffn_profile *out);
