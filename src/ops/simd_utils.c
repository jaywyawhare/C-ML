#include "ops/simd_utils.h"
#include <stddef.h>

#define CML_PAIRWISE_BLOCK 128

#define CML_DEFINE_SUM_PAIRWISE(NAME, T)                                                           \
    static T NAME(const T* data, size_t count, size_t stride) {                                    \
        if (count <= CML_PAIRWISE_BLOCK) {                                                         \
            T s0 = 0, s1 = 0, s2 = 0, s3 = 0;                                                      \
            size_t i = 0;                                                                          \
            for (; i + 4 <= count; i += 4) {                                                       \
                s0 += data[(i + 0) * stride];                                                      \
                s1 += data[(i + 1) * stride];                                                      \
                s2 += data[(i + 2) * stride];                                                      \
                s3 += data[(i + 3) * stride];                                                      \
            }                                                                                      \
            for (; i < count; i++)                                                                 \
                s0 += data[i * stride];                                                            \
            return (s0 + s1) + (s2 + s3);                                                          \
        }                                                                                          \
        size_t half = count / 2;                                                                   \
        return NAME(data, half, stride) + NAME(data + half * stride, count - half, stride);        \
    }

CML_DEFINE_SUM_PAIRWISE(sum_pairwise, float)
CML_DEFINE_SUM_PAIRWISE(sum_pairwise_f64, double)

#define CML_COLUMN_BLOCK 64

static void sum_pairwise_columns(const float* data, size_t count, size_t stride, size_t w,
                                 float* out) {
    if (count <= CML_PAIRWISE_BLOCK) {
        float s0[CML_COLUMN_BLOCK] = {0}, s1[CML_COLUMN_BLOCK] = {0};
        float s2[CML_COLUMN_BLOCK] = {0}, s3[CML_COLUMN_BLOCK] = {0};
        size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const float* r0 = data + (i + 0) * stride;
            const float* r1 = data + (i + 1) * stride;
            const float* r2 = data + (i + 2) * stride;
            const float* r3 = data + (i + 3) * stride;
            for (size_t c = 0; c < w; c++) {
                s0[c] += r0[c];
                s1[c] += r1[c];
                s2[c] += r2[c];
                s3[c] += r3[c];
            }
        }
        for (; i < count; i++) {
            const float* r = data + i * stride;
            for (size_t c = 0; c < w; c++)
                s0[c] += r[c];
        }
        for (size_t c = 0; c < w; c++)
            out[c] = (s0[c] + s1[c]) + (s2[c] + s3[c]);
        return;
    }
    size_t half = count / 2;
    float right[CML_COLUMN_BLOCK];
    sum_pairwise_columns(data, half, stride, w, out);
    sum_pairwise_columns(data + half * stride, count - half, stride, w, right);
    for (size_t c = 0; c < w; c++)
        out[c] = out[c] + right[c];
}

/**
 * Pairwise sum of a contiguous float buffer; returns 0 for NULL/empty input.
 * @param data (const float*)
 * @param count (size_t)
 * @return (float)
 */
float simd_sum_float(const float* data, size_t count) {
    if (!data || count == 0)
        return 0.0f;
    return sum_pairwise(data, count, 1);
}

/**
 * Pairwise sum over every `stride`-th element; returns 0 for NULL/empty input.
 * @param data (const float*)
 * @param count (size_t)
 * @param stride (size_t)
 * @return (float)
 */
float simd_sum_float_strided(const float* data, size_t count, size_t stride) {
    if (!data || count == 0)
        return 0.0f;
    return sum_pairwise(data, count, stride);
}

/**
 * Maximum element of a contiguous float buffer; returns 0 for NULL/empty input.
 * @param data (const float*)
 * @param count (size_t)
 * @return (float)
 */
float simd_max_float(const float* data, size_t count) {
    if (!data || count == 0)
        return 0.0f;
    float max_val = data[0];
    for (size_t i = 1; i < count; i++)
        if (data[i] > max_val)
            max_val = data[i];
    return max_val;
}

/**
 * Minimum element of a contiguous float buffer; returns 0 for NULL/empty input.
 * @param data (const float*)
 * @param count (size_t)
 * @return (float)
 */
float simd_min_float(const float* data, size_t count) {
    if (!data || count == 0)
        return 0.0f;
    float min_val = data[0];
    for (size_t i = 1; i < count; i++)
        if (data[i] < min_val)
            min_val = data[i];
    return min_val;
}

/**
 * Pairwise sum down each of `cols` columns of a row-major block; bit-identical to
 * simd_sum_float_strided(data + c, rows, row_stride) per column.
 * @param data (const float*)
 * @param rows (size_t)
 * @param cols (size_t)
 * @param row_stride (size_t)
 * @param out (float*)
 * @return (void)
 */
void simd_sum_float_columns(const float* data, size_t rows, size_t cols, size_t row_stride,
                            float* out) {
    for (size_t c0 = 0; c0 < cols; c0 += CML_COLUMN_BLOCK) {
        size_t w = cols - c0 < CML_COLUMN_BLOCK ? cols - c0 : CML_COLUMN_BLOCK;
        if (rows == 0) {
            for (size_t c = 0; c < w; c++)
                out[c0 + c] = 0.0f;
            continue;
        }
        sum_pairwise_columns(data + c0, rows, row_stride, w, out + c0);
    }
}

/**
 * Pairwise sum over every `stride`-th double, same tree as the float version.
 * @param data (const double*)
 * @param count (size_t)
 * @param stride (size_t)
 * @return (double)
 */
double simd_sum_double_strided(const double* data, size_t count, size_t stride) {
    if (!data || count == 0)
        return 0.0;
    return sum_pairwise_f64(data, count, stride);
}
