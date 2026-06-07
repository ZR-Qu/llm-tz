#include "hmac_sha256.h"

#include <string.h>

#include "sha256.h"

int llm_tz_hmac_sha256(const uint8_t *key, size_t key_len,
                       const uint8_t *data, size_t data_len,
                       uint8_t out[32])
{
    uint8_t k0[64];
    uint8_t ipad[64];
    uint8_t opad[64];
    uint8_t inner[32];
    sha256_t ctx;

    if (!key || !data || !out) {
        return -1;
    }

    memset(k0, 0, sizeof(k0));
    if (key_len > sizeof(k0)) {
        sha256_hash(k0, key, key_len);
    } else {
        memcpy(k0, key, key_len);
    }

    for (size_t i = 0; i < sizeof(k0); ++i) {
        ipad[i] = (uint8_t)(k0[i] ^ 0x36);
        opad[i] = (uint8_t)(k0[i] ^ 0x5c);
    }

    sha256_init(&ctx);
    sha256_update(&ctx, ipad, sizeof(ipad));
    sha256_update(&ctx, data, data_len);
    sha256_final(&ctx, inner);

    sha256_init(&ctx);
    sha256_update(&ctx, opad, sizeof(opad));
    sha256_update(&ctx, inner, sizeof(inner));
    sha256_final(&ctx, out);

    memset(k0, 0, sizeof(k0));
    memset(ipad, 0, sizeof(ipad));
    memset(opad, 0, sizeof(opad));
    memset(inner, 0, sizeof(inner));
    return 0;
}
