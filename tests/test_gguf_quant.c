#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "test_require.h"

#include "core/gguf_quant.h"
#include "core/gguf.h"

/**
 * Helper: convert float to fp16 (IEEE 754 half-precision) stored as uint16_t
 * @param value (float)
 * @return (uint16_t)
 */
static uint16_t float_to_fp16(float value) {
    union {
        float f;
        uint32_t u;
    } bits;
    bits.f            = value;
    uint32_t f32      = bits.u;
    uint32_t sign     = (f32 >> 16) & 0x8000;
    int exponent      = ((f32 >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = (f32 >> 13) & 0x3FF;

    if (exponent <= 0) {
        return (uint16_t)sign;
    } else if (exponent >= 31) {
        return (uint16_t)(sign | 0x7C00);
    }
    return (uint16_t)(sign | (exponent << 10) | mantissa);
}

static void test_type_is_quantized(void) {
    printf("  test_type_is_quantized...");
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_Q4_0) == true);
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_Q4_1) == true);
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_Q8_0) == true);
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_Q4_K) == true);
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_Q5_K) == true);
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_Q6_K) == true);

    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_F32) == false);
    REQUIRE(gguf_type_is_quantized(GGUF_TENSOR_F16) == false);
    printf(" PASS\n");
}

static void test_block_size(void) {
    printf("  test_block_size...");
    REQUIRE(gguf_quant_block_size(GGUF_TENSOR_Q4_0) == 32);
    REQUIRE(gguf_quant_block_size(GGUF_TENSOR_Q4_1) == 32);
    REQUIRE(gguf_quant_block_size(GGUF_TENSOR_Q8_0) == 32);
    REQUIRE(gguf_quant_block_size(GGUF_TENSOR_Q4_K) == 256);
    REQUIRE(gguf_quant_block_size(GGUF_TENSOR_Q5_K) == 256);
    REQUIRE(gguf_quant_block_size(GGUF_TENSOR_Q6_K) == 256);
    printf(" PASS\n");
}

static void test_type_size(void) {
    printf("  test_type_size...");
    REQUIRE(gguf_quant_type_size(GGUF_TENSOR_Q4_0) == sizeof(BlockQ4_0));
    REQUIRE(gguf_quant_type_size(GGUF_TENSOR_Q4_1) == sizeof(BlockQ4_1));
    REQUIRE(gguf_quant_type_size(GGUF_TENSOR_Q8_0) == sizeof(BlockQ8_0));
    REQUIRE(gguf_quant_type_size(GGUF_TENSOR_Q4_K) == sizeof(BlockQ4_K));
    REQUIRE(gguf_quant_type_size(GGUF_TENSOR_Q5_K) == sizeof(BlockQ5_K));
    REQUIRE(gguf_quant_type_size(GGUF_TENSOR_Q6_K) == sizeof(BlockQ6_K));
    printf(" PASS\n");
}

static void test_q8_0_dequantize(void) {
    printf("  test_q8_0_dequantize...");
    BlockQ8_0 block;
    memset(&block, 0, sizeof(block));

    block.d = float_to_fp16(1.0f);

    for (int i = 0; i < QK8_0; i++) {
        block.qs[i] = 1;
    }

    float output[QK8_0];
    memset(output, 0, sizeof(output));

    int ret = gguf_dequantize(GGUF_TENSOR_Q8_0, &block, output, QK8_0);
    REQUIRE(ret == 0);

    for (int i = 0; i < QK8_0; i++) {
        REQUIRE(fabsf(output[i] - 1.0f) < 1e-2f);
    }
    printf(" PASS\n");
}

static void test_q4_0_dequantize(void) {
    printf("  test_q4_0_dequantize...");
    BlockQ4_0 block;
    memset(&block, 0, sizeof(block));

    block.d = float_to_fp16(2.0f);

    for (int i = 0; i < QK4_0 / 2; i++) {
        block.qs[i] = 0x88;
    }

    float output[QK4_0];
    memset(output, 0, sizeof(output));

    int ret = gguf_dequantize(GGUF_TENSOR_Q4_0, &block, output, QK4_0);
    REQUIRE(ret == 0);

    for (int i = 0; i < QK4_0; i++) {
        REQUIRE(fabsf(output[i]) < 1e-1f);
    }

    for (int i = 0; i < QK4_0 / 2; i++) {
        block.qs[i] = 0x99;
    }

    ret = gguf_dequantize(GGUF_TENSOR_Q4_0, &block, output, QK4_0);
    REQUIRE(ret == 0);

    for (int i = 0; i < QK4_0; i++) {
        REQUIRE(fabsf(output[i] - 2.0f) < 1e-1f);
    }
    printf(" PASS\n");
}

/**
 * Threaded dequantization of a large tensor matches per-block dequantization bit for bit.
 * @return void
 */
static void test_threaded_dequantize_matches_blocks(void) {
    printf("  test_threaded_dequantize_matches_blocks...");
    const GGUFTensorType types[] = {GGUF_TENSOR_Q4_K, GGUF_TENSOR_Q8_0, GGUF_TENSOR_Q6_K};
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        const size_t bs = (size_t)gguf_quant_block_size(types[t]);
        const size_t ts = gguf_quant_type_size(types[t]);
        const size_t nb = ((size_t)1 << 21) / bs;
        uint8_t* raw    = malloc(nb * ts);
        float* whole    = malloc(nb * bs * sizeof(float));
        float* one      = malloc(bs * sizeof(float));
        REQUIRE(raw && whole && one);
        uint32_t r = 12345u;
        for (size_t i = 0; i < nb * ts; i++)
            raw[i] = (uint8_t)((r = r * 1103515245u + 12345u) >> 16);
        for (size_t b = 0; b < nb; b++) {
            uint16_t d = float_to_fp16(0.01f);
            memcpy(raw + b * ts + (types[t] == GGUF_TENSOR_Q6_K ? ts - 2 : 0), &d, 2);
        }
        REQUIRE(gguf_dequantize(types[t], raw, whole, nb * bs) == 0);
        for (size_t b = 0; b < nb; b++) {
            REQUIRE(gguf_dequantize(types[t], raw + b * ts, one, bs) == 0);
            REQUIRE(memcmp(one, whole + b * bs, bs * sizeof(float)) == 0);
        }
        free(raw);
        free(whole);
        free(one);
    }
    printf(" PASS\n");
}

int main(void) {
    printf("GGUF Quantization Tests\n");

    test_type_is_quantized();
    test_block_size();
    test_type_size();
    test_q8_0_dequantize();
    test_q4_0_dequantize();
    test_threaded_dequantize_matches_blocks();

    printf("All GGUF quantization tests passed.\n");
    return 0;
}
