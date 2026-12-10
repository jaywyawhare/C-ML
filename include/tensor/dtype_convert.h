#ifndef CML_TENSOR_DTYPE_CONVERT_H
#define CML_TENSOR_DTYPE_CONVERT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/**
 * Narrow a float32 to IEEE fp16 bits with round-to-nearest-even, subnormals, overflow to signed
 * infinity and NaN kept as a signed quiet NaN.
 * @param f (float)
 * @return (uint16_t)
 */
static inline uint16_t float_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    uint32_t ax   = x & 0x7FFFFFFF;
    if (ax > 0x7F800000)
        return (uint16_t)(sign | 0x7E00 | ((ax >> 13) & 0x3FF));
    if (ax >= 0x477FF000)
        return (uint16_t)(sign | 0x7C00);
    if (ax >= 0x38800000) {
        ax = ax - 0x38000000 + 0xFFF + ((ax >> 13) & 1);
        return (uint16_t)(sign | (ax >> 13));
    }
    if (ax <= 0x33000000)
        return (uint16_t)sign;
    uint32_t shift = 126 - (ax >> 23);
    uint32_t m     = (ax & 0x7FFFFF) | 0x800000;
    uint32_t r     = m >> shift;
    uint32_t rem   = m & ((1u << shift) - 1);
    uint32_t half  = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1)))
        r++;
    return (uint16_t)(sign | r);
}

/**
 * Widen IEEE fp16 bits to float32 exactly, including subnormals and NaN payloads.
 * @param h (uint16_t)
 * @return (float)
 */
static inline float fp16_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t result;
    if (exp == 0) {
        if (mant == 0) {
            result = sign;
        } else {
            uint32_t e = 113;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                e--;
            }
            result = sign | (e << 23) | ((mant & 0x3FF) << 13);
        }
    } else if (exp == 31) {
        result = sign | 0x7F800000 | (mant << 13);
    } else {
        result = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

/**
 * Narrow a float32 to bfloat16 bits with round-to-nearest-even; NaN stays a signed quiet NaN.
 * @param f (float)
 * @return (uint16_t)
 */
static inline uint16_t float_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    if ((x & 0x7FFFFFFF) > 0x7F800000)
        return (uint16_t)((x >> 16) | 0x0040);
    return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16);
}

/**
 * Widen bfloat16 bits to float32 by zero-extending the mantissa.
 * @param h (uint16_t)
 * @return (float)
 */
static inline float bf16_to_float(uint16_t h) {
    uint32_t x = (uint32_t)h << 16;
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

/**
 * Narrow a float32 to FP8 E4M3FN bits by truncation; underflow flushes to signed zero,
 * overflow saturates to the max finite value, NaN maps to signed 0x7F.
 * @param f (float)
 * @return (uint8_t)
 */
static inline uint8_t float_to_fp8_e4m3(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint8_t sign = (x >> 24) & 0x80;
    if ((x & 0x7FFFFFFFu) > 0x7F800000u)
        return sign | 0x7F;
    int32_t exp   = ((x >> 23) & 0xFF) - 127 + 7;
    uint32_t mant = (x >> 20) & 0x07;
    if (exp <= 0)
        return sign;
    if (exp > 15 || (exp == 15 && mant == 7))
        return sign | 0x7E;
    return sign | ((uint8_t)exp << 3) | (uint8_t)mant;
}

/**
 * Widen FP8 E4M3FN bits to float32; subnormals flush to signed zero and 0x7F/0xFF decode to NaN.
 * @param h (uint8_t)
 * @return (float)
 */
static inline float fp8_e4m3_to_float(uint8_t h) {
    if ((h & 0x7F) == 0x7F)
        return (h & 0x80) ? -NAN : NAN;
    uint32_t sign = ((uint32_t)(h & 0x80)) << 24;
    uint32_t exp  = (h >> 3) & 0x0F;
    uint32_t mant = h & 0x07;
    if (exp == 0) {
        float f;
        uint32_t r = sign;
        memcpy(&f, &r, sizeof(f));
        return f;
    }
    uint32_t result = sign | ((exp - 7 + 127) << 23) | (mant << 20);
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

/**
 * Narrow a float32 to FP8 E5M2 bits; underflow flushes to signed zero and
 * overflow saturates to signed infinity.
 * @param f (float)
 * @return (uint8_t)
 */
static inline uint8_t float_to_fp8_e5m2(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint8_t sign  = (x >> 24) & 0x80;
    int32_t exp   = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 21) & 0x03;
    if (((x >> 23) & 0xFF) == 0xFF && (x & 0x7FFFFF))
        return sign | 0x7E;
    if (exp <= 0)
        return sign;
    if (exp >= 31)
        return sign | 0x7C;
    return sign | ((uint8_t)exp << 2) | (uint8_t)mant;
}

/**
 * Widen FP8 E5M2 bits to float32, decoding inf/NaN like IEEE fp8.
 * @param h (uint8_t)
 * @return (float)
 */
static inline float fp8_e5m2_to_float(uint8_t h) {
    uint32_t sign = ((uint32_t)(h & 0x80)) << 24;
    uint32_t exp  = (h >> 2) & 0x1F;
    uint32_t mant = h & 0x03;
    if (exp == 0) {
        float f;
        uint32_t r = sign;
        memcpy(&f, &r, sizeof(f));
        return f;
    }
    if (exp == 31) {
        float f;
        uint32_t r = sign | 0x7F800000 | (mant << 21);
        memcpy(&f, &r, sizeof(f));
        return f;
    }
    uint32_t result = sign | ((exp - 15 + 127) << 23) | (mant << 21);
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

/**
 * Narrow a float32 to FP8 E4M3 FNUZ (bias 8, no infinities); non-finite and
 * zero inputs map to 0x00, overflow saturates to the max finite value.
 * @param f (float)
 * @return (uint8_t)
 */
static inline uint8_t float_to_fp8e4m3fnuz(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign_bit  = (x >> 31) & 1;
    int32_t fp32_exp   = ((x >> 23) & 0xFF);
    uint32_t fp32_mant = x & 0x7FFFFF;

    if (fp32_exp == 0xFF || (fp32_exp == 0 && fp32_mant == 0))
        return 0x00;
    if (f == 0.0f || f == -0.0f)
        return 0x00;

    int32_t exp   = fp32_exp - 127 + 8;
    uint32_t mant = (fp32_mant >> 20) & 0x07;

    if (exp <= 0)
        return 0x00;
    if (exp >= 16)
        return (uint8_t)((sign_bit << 7) | 0x7F);

    return (uint8_t)((sign_bit << 7) | ((uint8_t)exp << 3) | (uint8_t)mant);
}

/**
 * Widen FP8 E4M3 FNUZ bits to float32; 0x80 is the sole NaN and 0x00 is zero.
 * @param h (uint8_t)
 * @return (float)
 */
static inline float fp8e4m3fnuz_to_float(uint8_t h) {
    if (h == 0x80)
        return NAN;
    if (h == 0x00)
        return 0.0f;
    uint32_t sign = ((uint32_t)(h >> 7)) << 31;
    uint32_t exp  = (h >> 3) & 0x0F;
    uint32_t mant = h & 0x07;
    if (exp == 0) {
        float f;
        uint32_t r = sign;
        memcpy(&f, &r, sizeof(f));
        return f;
    }
    uint32_t result = sign | ((exp - 8 + 127) << 23) | (mant << 20);
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

/**
 * Narrow a float32 to FP8 E5M2 FNUZ (bias 16, no infinities); non-finite and
 * zero inputs map to 0x00, overflow saturates to the max finite value.
 * @param f (float)
 * @return (uint8_t)
 */
static inline uint8_t float_to_fp8e5m2fnuz(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign_bit  = (x >> 31) & 1;
    int32_t fp32_exp   = ((x >> 23) & 0xFF);
    uint32_t fp32_mant = x & 0x7FFFFF;

    if (fp32_exp == 0xFF || (fp32_exp == 0 && fp32_mant == 0))
        return 0x00;
    if (f == 0.0f || f == -0.0f)
        return 0x00;

    int32_t exp   = fp32_exp - 127 + 16;
    uint32_t mant = (fp32_mant >> 21) & 0x03;

    if (exp <= 0)
        return 0x00;
    if (exp >= 32)
        return (uint8_t)((sign_bit << 7) | 0x7F);

    return (uint8_t)((sign_bit << 7) | ((uint8_t)exp << 2) | (uint8_t)mant);
}

/**
 * Widen FP8 E5M2 FNUZ bits to float32; 0x80 is the sole NaN and 0x00 is zero.
 * @param h (uint8_t)
 * @return (float)
 */
static inline float fp8e5m2fnuz_to_float(uint8_t h) {
    if (h == 0x80)
        return NAN;
    if (h == 0x00)
        return 0.0f;
    uint32_t sign = ((uint32_t)(h >> 7)) << 31;
    uint32_t exp  = (h >> 2) & 0x1F;
    uint32_t mant = h & 0x03;
    if (exp == 0) {
        float f;
        uint32_t r = sign;
        memcpy(&f, &r, sizeof(f));
        return f;
    }
    uint32_t result = sign | ((exp - 16 + 127) << 23) | (mant << 21);
    float f;
    memcpy(&f, &result, sizeof(f));
    return f;
}

#endif
