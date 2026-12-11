#ifndef CML_CORE_GGUF_QUANT_H
#define CML_CORE_GGUF_QUANT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#include "core/gguf.h"

#define QK4_0 32
typedef struct {
    uint16_t d;
    uint8_t qs[QK4_0 / 2];
} BlockQ4_0;

#define QK4_1 32
typedef struct {
    uint16_t d;
    uint16_t m;
    uint8_t qs[QK4_1 / 2];
} BlockQ4_1;

#define QK8_0 32
typedef struct {
    uint16_t d;
    int8_t qs[QK8_0];
} BlockQ8_0;

#define QK_K 256

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
} BlockQ4_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
} BlockQ5_K;

typedef struct {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    uint16_t d;
} BlockQ6_K;

bool gguf_type_is_quantized(GGUFTensorType type);
int gguf_quant_block_size(GGUFTensorType type);
size_t gguf_quant_type_size(GGUFTensorType type);

/**
 * numel must be multiple of block size
 * @param type (GGUFTensorType)
 * @param src (const void*)
 * @param dst (float*)
 * @param numel (size_t)
 * @return (int)
 */
int gguf_dequantize(GGUFTensorType type, const void* src, float* dst, size_t numel);

/**
 * y[m,n] = x[m,k] @ W_q[k,n] where W_q is stored in GGUF block layout
 * @param x (const float*)
 * @param w_q8 (const void*)
 * @param y (float*)
 * @param m (int)
 * @param k (int)
 * @param n (int)
 * @return (int)
 */
int gguf_q8_0_matmul(const float* x, const void* w_q8, float* y, int m, int k, int n);
int gguf_q4_0_matmul(const float* x, const void* w_q4, float* y, int m, int k, int n);

/**
 * y[m,n] = x[m,k] * W^T with W in Q4_K blocks, threaded over output columns.
 * @param x const float* - activations [m, k]
 * @param w_q4k const void* - weights, n rows of k/256 blocks
 * @param y float* - output [m, n]
 * @param m int - rows of x
 * @param k int - reduction length, a multiple of 256
 * @param n int - output columns
 * @return int - 0 on success, -1 on bad dims or allocation failure
 */
int gguf_q4_k_matmul(const float* x, const void* w_q4k, float* y, int m, int k, int n);

#ifdef __cplusplus
}
#endif

#endif
