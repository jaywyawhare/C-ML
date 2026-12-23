#ifndef CML_NN_QUANTIZATION_H
#define CML_NN_QUANTIZATION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Symmetric per-row int8 quantization: scale[r] = max|row|/127, q = round(x/scale) in [-127,127].
 * @param in (const float*)
 * @param rows (int)
 * @param cols (int)
 * @param q (int8_t*)
 * @param scales (float*)
 * @return (void)
 */
void cml_quantize_int8_row(const float* in, int rows, int cols, int8_t* q, float* scales);

/**
 * Inverse of cml_quantize_int8_row: out[r][c] = q[r][c] * scales[r].
 * @param q (const int8_t*)
 * @param scales (const float*)
 * @param rows (int)
 * @param cols (int)
 * @param out (float*)
 * @return (void)
 */
void cml_dequantize_int8_row(const int8_t* q, const float* scales, int rows, int cols, float* out);

/**
 * Symmetric groupwise int4 quantization with one max|x|/7 scale per group.
 * @param in (const float*)
 * @param n (int)
 * @param group_size (int)
 * @param q (int8_t*)
 * @param scales (float*)
 * @return (void)
 */
void cml_quantize_int4_group(const float* in, int n, int group_size, int8_t* q, float* scales);

/**
 * Inverse of cml_quantize_int4_group: out[i] = q[i] * scales[i / group_size].
 * @param q (const int8_t*)
 * @param scales (const float*)
 * @param n (int)
 * @param group_size (int)
 * @param out (float*)
 * @return (void)
 */
void cml_dequantize_int4_group(const int8_t* q, const float* scales, int n, int group_size,
                               float* out);

/**
 * Multiply int8 matrices, C = A @ Bt^T, with one scale per row and int32 accumulation.
 * @param A (const int8_t*) - [M, K]
 * @param scales_a (const float*)
 * @param M (int)
 * @param K (int)
 * @param Bt (const int8_t*) - [N, K]
 * @param scales_b (const float*)
 * @param N (int)
 * @param C (float*) - [M, N]
 * @return (int) - 0 on success, -1 on bad arguments
 */
int cml_matmul_int8(const int8_t* A, const float* scales_a, int M, int K, const int8_t* Bt,
                    const float* scales_b, int N, float* C);

/**
 * Linear layer y = x @ W^T with an int8 weight and x quantized to int8 per row.
 * @param x (const float*) - [M, K]
 * @param M (int)
 * @param K (int)
 * @param Wq (const int8_t*) - [N, K]
 * @param W_scales (const float*)
 * @param N (int)
 * @param y (float*) - [M, N]
 * @return (int) - 0 on success, -1 on failure
 */
int cml_linear_int8_forward(const float* x, int M, int K, const int8_t* Wq, const float* W_scales,
                            int N, float* y);

#ifdef __cplusplus
}
#endif

#endif
