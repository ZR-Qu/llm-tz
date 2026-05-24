#include "matmul.h"

static float fp16_to_fp32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x03ff;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ff;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    union {
        uint32_t u;
        float f;
    } v = { bits };
    return v.f;
}

float llm_tz_dot_q8_0_row(const float *input, const uint8_t *row, uint32_t cols)
{
    float acc = 0.0f;
    uint32_t blocks = cols / 32;

    for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t *block = row + (uint32_t)b * 34;
        uint16_t d16 = (uint16_t)block[0] | ((uint16_t)block[1] << 8);
        float d = fp16_to_fp32(d16);
        const int8_t *qs = (const int8_t *)(block + 2);

        for (uint32_t i = 0; i < 32; ++i) {
            acc += input[(uint32_t)b * 32 + i] * d * (float)qs[i];
        }
    }

    return acc;
}
