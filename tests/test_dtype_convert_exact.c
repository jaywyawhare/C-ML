#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "test_require.h"
#include "tensor/dtype_convert.h"

/**
 * Reinterpret float bits as uint32.
 * @param f float
 * @return uint32_t
 */
static uint32_t bits_of(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/**
 * Reinterpret uint32 bits as float.
 * @param u uint32_t
 * @return float
 */
static float float_of(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/**
 * Exact magnitude of a finite non-negative fp16 bit pattern computed from the IEEE definition.
 * @param h uint16_t
 * @return double
 */
static double ref_fp16_magnitude(uint16_t h) {
    int exp  = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    if (h == 0x7C00)
        return 65536.0;
    if (exp == 0)
        return ldexp((double)mant, -24);
    return ldexp((double)(1024 + mant), exp - 25);
}

/**
 * Round a finite float to fp16 bits by searching the fp16 grid and breaking ties to even.
 * @param f float
 * @return uint16_t
 */
static uint16_t ref_float_to_fp16(float f) {
    double a      = fabs((double)f);
    uint16_t sign = signbit(f) ? 0x8000 : 0;
    uint16_t lo   = 0;
    uint16_t hi   = 0x7BFF;
    while (lo < hi) {
        uint16_t mid = (uint16_t)((lo + hi + 1) / 2);
        if (ref_fp16_magnitude(mid) <= a)
            lo = mid;
        else
            hi = (uint16_t)(mid - 1);
    }
    uint16_t next = (uint16_t)(lo + 1);
    double dlo    = a - ref_fp16_magnitude(lo);
    double dhi    = ref_fp16_magnitude(next) - a;
    if (dhi < dlo || (dhi == dlo && (next & 1) == 0))
        return (uint16_t)(sign | next);
    return (uint16_t)(sign | lo);
}

/**
 * Check every fp16 bit pattern decodes to its exact IEEE value.
 * @return void
 */
static void test_fp16_decode_all(void) {
    for (uint32_t h = 0; h < 65536; h++) {
        float got = fp16_to_float((uint16_t)h);
        int exp   = (h >> 10) & 0x1F;
        int mant  = h & 0x3FF;
        int neg   = (h & 0x8000) != 0;
        REQUIRE((signbit(got) != 0) == neg);
        if (exp == 31 && mant != 0) {
            REQUIRE(isnan(got));
            REQUIRE((bits_of(got) & 0x7FFFFFFF) == (0x7F800000u | ((uint32_t)mant << 13)));
        } else if (exp == 31) {
            REQUIRE(isinf(got));
        } else {
            REQUIRE(fabs((double)got) == ref_fp16_magnitude((uint16_t)(h & 0x7FFF)));
        }
    }
}

/**
 * Check fp16 encode against the grid-search reference over strided float inputs.
 * @return void
 */
static void test_fp16_encode_strided(void) {
    for (uint64_t i = 0; i < (1ull << 32); i += 10007) {
        float f    = float_of((uint32_t)i);
        uint16_t g = float_to_fp16(f);
        if (isnan(f)) {
            REQUIRE((g & 0x7C00) == 0x7C00 && (g & 0x3FF) != 0);
            REQUIRE((g >> 15) == (uint32_t)(i >> 31));
        } else {
            REQUIRE(g == ref_float_to_fp16(f));
        }
    }
}

/**
 * Check fp16 and bf16 encode on boundary, tie and special values.
 * @return void
 */
static void test_edge_cases(void) {
    REQUIRE(float_to_fp16(65504.0f) == 0x7BFF);
    REQUIRE(float_to_fp16(65519.996f) == 0x7BFF);
    REQUIRE(float_to_fp16(65520.0f) == 0x7C00);
    REQUIRE(float_to_fp16(-65520.0f) == 0xFC00);
    REQUIRE(float_to_fp16(INFINITY) == 0x7C00);
    REQUIRE(float_to_fp16(-INFINITY) == 0xFC00);
    REQUIRE(float_to_fp16(ldexpf(1.0f, -14)) == 0x0400);
    REQUIRE(float_to_fp16(ldexpf(1.0f, -24)) == 0x0001);
    REQUIRE(float_to_fp16(ldexpf(1.0f, -25)) == 0x0000);
    REQUIRE(float_to_fp16(-ldexpf(1.0f, -25)) == 0x8000);
    REQUIRE(float_to_fp16(nextafterf(ldexpf(1.0f, -25), 1.0f)) == 0x0001);
    REQUIRE(float_to_fp16(ldexpf(3.0f, -25)) == 0x0002);
    REQUIRE(float_to_fp16(ldexpf(5.0f, -25)) == 0x0002);
    REQUIRE(float_to_fp16(1.0f + ldexpf(1.0f, -11)) == 0x3C00);
    REQUIRE(float_to_fp16(1.0f + ldexpf(3.0f, -11)) == 0x3C02);
    REQUIRE(float_to_fp16(0.0f) == 0x0000);
    REQUIRE(float_to_fp16(-0.0f) == 0x8000);
    REQUIRE(fp16_to_float(0x0001) == ldexpf(1.0f, -24));
    REQUIRE(signbit(fp16_to_float(0x8000)) && fp16_to_float(0x8000) == 0.0f);

    uint16_t qnan = float_to_fp16(NAN);
    REQUIRE((qnan & 0x7C00) == 0x7C00 && (qnan & 0x0200) != 0);
    REQUIRE(isnan(fp16_to_float(float_to_fp16(-NAN))));
    REQUIRE((float_to_fp16(-NAN) & 0x8000) != 0);
    REQUIRE(isnan(fp16_to_float(float_to_fp16(float_of(0x7F800001u)))));
    REQUIRE(isnan(fp16_to_float(float_to_fp16(float_of(0xFF800001u)))));

    REQUIRE(float_to_bf16(1.0f) == 0x3F80);
    REQUIRE(float_to_bf16(float_of(0x3F808000u)) == 0x3F80);
    REQUIRE(float_to_bf16(float_of(0x3F818000u)) == 0x3F82);
    REQUIRE(float_to_bf16(float_of(0x3F808001u)) == 0x3F81);
    REQUIRE(float_to_bf16(float_of(0x7F7FFFFFu)) == 0x7F80);
    REQUIRE(float_to_bf16(-0.0f) == 0x8000);
    REQUIRE(isnan(bf16_to_float(float_to_bf16(float_of(0x7F800001u)))));
    REQUIRE(float_to_bf16(float_of(0xFF800001u)) == 0xFFC0);
    for (uint32_t h = 0; h < 65536; h++)
        REQUIRE(bits_of(bf16_to_float((uint16_t)h)) == h << 16);
}

/**
 * Run the exact dtype conversion checks.
 * @return int
 */
int main(void) {
    test_fp16_decode_all();
    test_fp16_encode_strided();
    test_edge_cases();
    printf("test_dtype_convert_exact: all checks passed\n");
    return 0;
}
