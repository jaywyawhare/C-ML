#ifndef CML_SIMD_UTILS_H
#define CML_SIMD_UTILS_H

#include <stddef.h>

float simd_sum_float(const float* data, size_t count);
float simd_sum_float_strided(const float* data, size_t count, size_t stride);
double simd_sum_double_strided(const double* data, size_t count, size_t stride);
void simd_sum_float_columns(const float* data, size_t rows, size_t cols, size_t row_stride,
                            float* out);
float simd_max_float(const float* data, size_t count);
float simd_min_float(const float* data, size_t count);

#endif
