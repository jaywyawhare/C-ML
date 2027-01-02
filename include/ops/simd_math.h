#ifndef CML_SIMD_MATH_H
#define CML_SIMD_MATH_H

#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool has_sse;
    bool has_sse4;
    bool has_avx;
    bool has_avx2;
    bool has_avx512;
    bool has_neon;
    bool has_sleef;
} CMLSimdCaps;

CMLSimdCaps cml_detect_simd_caps(void);
const CMLSimdCaps* cml_get_simd_caps(void);
void cml_print_simd_caps(void);

/**
 * out[i] = f(in[i])
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_exp_f32(const float* in, float* out, size_t n);
void simd_libm_exp_f32(const float* in, float* out, size_t n);
void simd_log_f32(const float* in, float* out, size_t n);
void simd_sqrt_f32(const float* in, float* out, size_t n);
void simd_rsqrt_f32(const float* in, float* out, size_t n);
void simd_recip_f32(const float* in, float* out, size_t n);
void simd_abs_f32(const float* in, float* out, size_t n);
void simd_sin_f32(const float* in, float* out, size_t n);
void simd_cos_f32(const float* in, float* out, size_t n);
void simd_tan_f32(const float* in, float* out, size_t n);
void simd_tanh_f32(const float* in, float* out, size_t n);
void simd_erf_f32(const float* in, float* out, size_t n);
void simd_atan_f32(const float* in, float* out, size_t n);
void simd_sigmoid_f32(const float* in, float* out, size_t n);
void simd_neg_f32(const float* in, float* out, size_t n);

/**
 * out[i] = f(a[i], b[i])
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_pow_f32(const float* a, const float* b, float* out, size_t n);
void simd_cmplt_f32(const float* a, const float* b, float* out, size_t n);
void simd_cmpgt_f32(const float* a, const float* b, float* out, size_t n);
void simd_min_f32(const float* a, const float* b, float* out, size_t n);
void simd_max_f32(const float* a, const float* b, float* out, size_t n);
void simd_add_f32(const float* a, const float* b, float* out, size_t n);
void simd_sub_f32(const float* a, const float* b, float* out, size_t n);
void simd_mul_f32(const float* a, const float* b, float* out, size_t n);
void simd_div_f32(const float* a, const float* b, float* out, size_t n);

/**
 * out[i] = cond[i] != 0 ? a[i] : b[i]
 * @param cond (const float*)
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_where_f32(const float* cond, const float* a, const float* b, float* out, size_t n);

void simd_transpose_block_f32(const float* in, size_t is, float* out, size_t os, size_t rows,
                              size_t cols);
bool simd_exp_sum_f32(const float* in, size_t rows, size_t stride, size_t w, const double* top,
                      double* sum);
void simd_transpose_f32(const float* in, float* out, int rows, int cols);

#define SIMD_PANEL 16

void simd_panel_gemm_f32(const float* a, size_t rs, size_t cs, const float* b, float* c, size_t ldc,
                         size_t rows, size_t depth, size_t cols);
void simd_panel_gemm_f64(const double* a, size_t rs, const double* b, double* c, size_t ldc,
                         size_t rows, size_t depth, size_t cols);
void simd_fir_f32(const float* in, const float* w, size_t taps, size_t dilation, float* out,
                  size_t n);

/**
 * out[i] = a[i] + scalar
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_add_scalar_f32(const float* a, float scalar, float* out, size_t n);
/**
 * out[i] = a[i] * scalar
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_mul_scalar_f32(const float* a, float scalar, float* out, size_t n);

/**
 * out[i] = a[i % a_n] + b[i % b_n]
 * @param a (const float*)
 * @param a_n (size_t)
 * @param b (const float*)
 * @param b_n (size_t)
 * @param out (float*)
 * @param out_n (size_t)
 * @return (void)
 */
void simd_add_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n, float* out,
                            size_t out_n);
void simd_mul_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n, float* out,
                            size_t out_n);
void simd_max_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n, float* out,
                            size_t out_n);

void simd_set_parallel_threshold(size_t threshold);
void simd_add_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_mul_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_sub_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_div_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_max_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_exp_f32_parallel(const float* in, float* out, size_t n);
void simd_neg_f32_parallel(const float* in, float* out, size_t n);
void simd_log_f32_parallel(const float* in, float* out, size_t n);
void simd_sqrt_f32_parallel(const float* in, float* out, size_t n);
void simd_abs_f32_parallel(const float* in, float* out, size_t n);
void simd_sigmoid_f32_parallel(const float* in, float* out, size_t n);
void simd_tanh_f32_parallel(const float* in, float* out, size_t n);
void simd_sin_f32_parallel(const float* in, float* out, size_t n);
void simd_cos_f32_parallel(const float* in, float* out, size_t n);
void simd_tan_f32_parallel(const float* in, float* out, size_t n);
float simd_sum_f32_parallel(const float* data, size_t n);

#ifdef __cplusplus
}
#endif

#endif
