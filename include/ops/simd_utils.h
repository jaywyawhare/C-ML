#ifndef CML_SIMD_UTILS_H
#define CML_SIMD_UTILS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define CML_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) ||                         \
    __has_feature(memory_sanitizer)
#define CML_SANITIZED 1
#endif
#endif

#if defined(__x86_64__) && defined(__GLIBC__) && !defined(__AVX2__) && !defined(CML_SANITIZED) &&  \
    ((defined(__clang__) && __clang_major__ >= 14) || (!defined(__clang__) && __GNUC__ >= 8))
#define CML_SIMD_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define CML_SIMD_CLONES
#endif

#if defined(__clang__)
#define CML_SIMD_LOOP _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define CML_SIMD_LOOP _Pragma("GCC ivdep")
#else
#define CML_SIMD_LOOP
#endif

/**
 * Whether the running CPU can execute functions built for AVX2 and FMA.
 * @return (bool)
 */
static inline bool cpu_has_fma(void) {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(_WIN32)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

float simd_sum_float(const float* data, size_t count);
void simd_sum_float_columns(const float* data, size_t rows, size_t cols, size_t row_stride,
                            float* out);
void simd_sum_double_columns(const double* data, size_t rows, size_t cols, size_t row_stride,
                             double* out);
float simd_max_float(const float* data, size_t count);

#endif
