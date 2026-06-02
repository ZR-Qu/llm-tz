#include <string.h>

#include <tee_internal_api.h>

#include "policy_store.h"

#define LLM_TZ_POLICY_OBJECT "llm_tz_policy.binding"

static TEE_Result validate_binding(const struct llm_tz_policy_binding *binding)
{
    if (!binding || binding->version != 1 || binding->policy_id[0] == '\0') {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    if (!memchr(binding->policy_id, '\0', sizeof(binding->policy_id))) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return TEE_SUCCESS;
}

TEE_Result llm_tz_policy_store_write(const struct llm_tz_policy_binding *binding)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res = validate_binding(binding);

    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                     LLM_TZ_POLICY_OBJECT, strlen(LLM_TZ_POLICY_OBJECT),
                                     TEE_DATA_FLAG_ACCESS_WRITE |
                                         TEE_DATA_FLAG_ACCESS_READ |
                                         TEE_DATA_FLAG_ACCESS_WRITE_META |
                                         TEE_DATA_FLAG_OVERWRITE,
                                     TEE_HANDLE_NULL,
                                     binding,
                                     sizeof(*binding),
                                     &obj);
    if (res == TEE_SUCCESS) {
        TEE_CloseObject(obj);
    }
    return res;
}

TEE_Result llm_tz_policy_store_verify(const struct llm_tz_policy_binding *binding)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    struct llm_tz_policy_binding stored;
    size_t read_bytes = 0;
    TEE_Result res = validate_binding(binding);

    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   LLM_TZ_POLICY_OBJECT, strlen(LLM_TZ_POLICY_OBJECT),
                                   TEE_DATA_FLAG_ACCESS_READ,
                                   &obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    TEE_MemFill(&stored, 0, sizeof(stored));
    res = TEE_ReadObjectData(obj, &stored, sizeof(stored), &read_bytes);
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (read_bytes != sizeof(stored) ||
        TEE_MemCompare(&stored, binding, sizeof(stored)) != 0) {
        return LLM_TZ_ERR_BAD_STATE;
    }
    return TEE_SUCCESS;
}
