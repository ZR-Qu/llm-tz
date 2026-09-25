#include <string.h>

#include <tee_internal_api.h>

#include "policy_store.h"

#define LLM_TZ_POLICY_OBJECT "llm_tz_policy.binding"
#define LLM_TZ_RUNNER_AUTH_OBJECT "llm_tz_policy.runner_auth"
#define LLM_TZ_PROVISION_SEAL_OBJECT "llm_tz_policy.provision_sealed"
#define LLM_TZ_PROVISION_SEAL_VALUE 0x315a5453u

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

static TEE_Result validate_runner_auth_key(const struct llm_tz_runner_auth_key *auth_key)
{
    if (!auth_key || auth_key->version != LLM_TZ_RUNNER_AUTH_VERSION ||
        auth_key->key_id != LLM_TZ_RUNNER_AUTH_KEY_ID) {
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

TEE_Result llm_tz_policy_store_write_runner_auth_key(const struct llm_tz_runner_auth_key *auth_key)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    TEE_Result res = validate_runner_auth_key(auth_key);

    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                     LLM_TZ_RUNNER_AUTH_OBJECT, strlen(LLM_TZ_RUNNER_AUTH_OBJECT),
                                     TEE_DATA_FLAG_ACCESS_WRITE |
                                         TEE_DATA_FLAG_ACCESS_READ |
                                         TEE_DATA_FLAG_ACCESS_WRITE_META |
                                         TEE_DATA_FLAG_OVERWRITE,
                                     TEE_HANDLE_NULL,
                                     auth_key,
                                     sizeof(*auth_key),
                                     &obj);
    if (res == TEE_SUCCESS) {
        TEE_CloseObject(obj);
    }
    return res;
}

TEE_Result llm_tz_policy_store_read_runner_auth_key(struct llm_tz_runner_auth_key *auth_key)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read_bytes = 0;
    TEE_Result res;

    if (!auth_key) {
        return TEE_ERROR_BAD_PARAMETERS;
    }
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   LLM_TZ_RUNNER_AUTH_OBJECT, strlen(LLM_TZ_RUNNER_AUTH_OBJECT),
                                   TEE_DATA_FLAG_ACCESS_READ,
                                   &obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    TEE_MemFill(auth_key, 0, sizeof(*auth_key));
    res = TEE_ReadObjectData(obj, auth_key, sizeof(*auth_key), &read_bytes);
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (read_bytes != sizeof(*auth_key)) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return validate_runner_auth_key(auth_key);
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

TEE_Result llm_tz_policy_store_read(struct llm_tz_policy_binding *binding)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    size_t read_bytes = 0;
    TEE_Result res;
    if (!binding) return TEE_ERROR_BAD_PARAMETERS;
    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE, LLM_TZ_POLICY_OBJECT,
                                   strlen(LLM_TZ_POLICY_OBJECT), TEE_DATA_FLAG_ACCESS_READ, &obj);
    if (res != TEE_SUCCESS) return res;
    TEE_MemFill(binding, 0, sizeof(*binding));
    res = TEE_ReadObjectData(obj, binding, sizeof(*binding), &read_bytes);
    TEE_CloseObject(obj);
    return res == TEE_SUCCESS && read_bytes == sizeof(*binding) ? validate_binding(binding) : LLM_TZ_ERR_BAD_FORMAT;
}

TEE_Result llm_tz_policy_store_is_sealed(void)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    uint32_t value = 0;
    size_t read_bytes = 0;
    TEE_Result res;

    res = TEE_OpenPersistentObject(TEE_STORAGE_PRIVATE,
                                   LLM_TZ_PROVISION_SEAL_OBJECT,
                                   strlen(LLM_TZ_PROVISION_SEAL_OBJECT),
                                   TEE_DATA_FLAG_ACCESS_READ,
                                   &obj);
    if (res == TEE_ERROR_ITEM_NOT_FOUND) {
        return TEE_ERROR_ITEM_NOT_FOUND;
    }
    if (res != TEE_SUCCESS) {
        return res;
    }
    res = TEE_ReadObjectData(obj, &value, sizeof(value), &read_bytes);
    TEE_CloseObject(obj);
    if (res != TEE_SUCCESS) {
        return res;
    }
    if (read_bytes != sizeof(value) || value != LLM_TZ_PROVISION_SEAL_VALUE) {
        return LLM_TZ_ERR_BAD_FORMAT;
    }
    return TEE_SUCCESS;
}

TEE_Result llm_tz_policy_store_seal(void)
{
    TEE_ObjectHandle obj = TEE_HANDLE_NULL;
    uint32_t value = LLM_TZ_PROVISION_SEAL_VALUE;
    TEE_Result res = llm_tz_policy_store_is_sealed();

    if (res == TEE_SUCCESS) {
        return TEE_SUCCESS;
    }
    if (res != TEE_ERROR_ITEM_NOT_FOUND) {
        return res;
    }
    res = TEE_CreatePersistentObject(TEE_STORAGE_PRIVATE,
                                     LLM_TZ_PROVISION_SEAL_OBJECT,
                                     strlen(LLM_TZ_PROVISION_SEAL_OBJECT),
                                     TEE_DATA_FLAG_ACCESS_WRITE |
                                         TEE_DATA_FLAG_ACCESS_READ |
                                         TEE_DATA_FLAG_ACCESS_WRITE_META,
                                     TEE_HANDLE_NULL,
                                     &value,
                                     sizeof(value),
                                     &obj);
    if (res == TEE_SUCCESS) {
        TEE_CloseObject(obj);
    }
    return res;
}
