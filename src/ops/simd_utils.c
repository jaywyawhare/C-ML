#include "ops/simd_utils.h"
#include "backend/threadpool.h"
#include <stddef.h>

#define CML_PAIRWISE_BLOCK 128

#define CML_DEFINE_SUM_PAIRWISE(NAME, T)                                                           \
    CML_SIMD_CLONES static T NAME(const T* data, size_t count, size_t stride) {                    \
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

#define CML_DEFINE_SUM_COLUMNS(NAME, T)                                                            \
    CML_SIMD_CLONES static void NAME(const T* data, size_t count, size_t stride, size_t w,         \
                                     T* out) {                                                     \
        if (count <= CML_PAIRWISE_BLOCK) {                                                         \
            T s0[CML_COLUMN_BLOCK] = {0}, s1[CML_COLUMN_BLOCK] = {0};                              \
            T s2[CML_COLUMN_BLOCK] = {0}, s3[CML_COLUMN_BLOCK] = {0};                              \
            size_t i = 0;                                                                          \
            for (; i + 4 <= count; i += 4) {                                                       \
                const T* r0 = data + (i + 0) * stride;                                             \
                const T* r1 = data + (i + 1) * stride;                                             \
                const T* r2 = data + (i + 2) * stride;                                             \
                const T* r3 = data + (i + 3) * stride;                                             \
                for (size_t c = 0; c < w; c++) {                                                   \
                    s0[c] += r0[c];                                                                \
                    s1[c] += r1[c];                                                                \
                    s2[c] += r2[c];                                                                \
                    s3[c] += r3[c];                                                                \
                }                                                                                  \
            }                                                                                      \
            for (; i < count; i++) {                                                               \
                const T* r = data + i * stride;                                                    \
                for (size_t c = 0; c < w; c++)                                                     \
                    s0[c] += r[c];                                                                 \
            }                                                                                      \
            for (size_t c = 0; c < w; c++)                                                         \
                out[c] = (s0[c] + s1[c]) + (s2[c] + s3[c]);                                        \
            return;                                                                                \
        }                                                                                          \
        size_t half = count / 2;                                                                   \
        T right[CML_COLUMN_BLOCK];                                                                 \
        NAME(data, half, stride, w, out);                                                          \
        NAME(data + half * stride, count - half, stride, w, right);                                \
        for (size_t c = 0; c < w; c++)                                                             \
            out[c] = out[c] + right[c];                                                            \
    }

CML_DEFINE_SUM_COLUMNS(sum_pairwise_columns, float)
CML_DEFINE_SUM_COLUMNS(sum_pairwise_columns_f64, double)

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
 * Maximum element of a contiguous float buffer; returns 0 for NULL/empty input.
 * @param data (const float*)
 * @param count (size_t)
 * @return (float)
 */
CML_SIMD_CLONES float simd_max_float(const float* data, size_t count) {
    if (!data || count == 0)
        return 0.0f;
    float max_val = data[0];
    for (size_t i = 1; i < count && max_val == max_val; i++)
        if (data[i] != data[i] || data[i] > max_val)
            max_val = data[i];
    return max_val;
}

#define SUM_PARTS 8

typedef struct {
    const double* data;
    size_t count, stride, parts;
    double part[SUM_PARTS];
} SumJob;

/**
 * Sum subtrees [start, end) of the equal-depth subtrees that a pairwise sum is split into.
 * @param data (void*) - SumJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void sum_task(void* data, size_t start, size_t end) {
    SumJob* j = data;
    for (size_t p = start; p < end; p++) {
        size_t at = 0, n = j->count;
        for (size_t bit = j->parts / 2; bit; bit /= 2) {
            size_t half = n / 2;
            at += p & bit ? half : 0;
            n = p & bit ? n - half : half;
        }
        j->part[p] = sum_pairwise_f64(j->data + at * j->stride, n, j->stride);
    }
}

/**
 * Pairwise sum over every `stride`-th double, in parallel when large, with the serial result.
 * @param data (const double*)
 * @param count (size_t)
 * @param stride (size_t)
 * @return (double)
 */
static double sum_strided_f64(const double* data, size_t count, size_t stride) {
    size_t parts = count < CML_CPU_PARALLEL_MIN ? 1 : SUM_PARTS;
    SumJob job   = {.data = data, .count = count, .stride = stride, .parts = parts};
    cpu_parallel(sum_task, &job, parts, count);
    for (size_t n = parts / 2; n; n /= 2)
        for (size_t p = 0; p < n; p++)
            job.part[p] = job.part[2 * p + 1] + job.part[2 * p];
    return job.part[0];
}

#define CML_DEFINE_COLUMNS_API(NAME, T, ONE, MANY)                                                 \
    void NAME(const T* data, size_t rows, size_t cols, size_t row_stride, T* out) {                \
        if (cols == 1) {                                                                           \
            out[0] = ONE(data, rows, row_stride);                                                  \
            return;                                                                                \
        }                                                                                          \
        for (size_t c0 = 0; c0 < cols; c0 += CML_COLUMN_BLOCK) {                                   \
            size_t w = cols - c0 < CML_COLUMN_BLOCK ? cols - c0 : CML_COLUMN_BLOCK;                \
            MANY(data + c0, rows, row_stride, w, out + c0);                                        \
        }                                                                                          \
    }

CML_DEFINE_COLUMNS_API(simd_sum_float_columns, float, sum_pairwise, sum_pairwise_columns)
CML_DEFINE_COLUMNS_API(simd_sum_double_columns, double, sum_strided_f64, sum_pairwise_columns_f64)
