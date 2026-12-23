#include "ops/simd_math.h"
#include "ops/simd_utils.h"
#include "core/cml_flags.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/**
 * Report available SIMD capabilities; always empty since no hand-rolled SIMD remains.
 * @return (CMLSimdCaps)
 */
CMLSimdCaps cml_detect_simd_caps(void) {
    CMLSimdCaps caps = {0};
    return caps;
}

/**
 * Return the process-wide (empty) capability record.
 * @return (const CMLSimdCaps*)
 */
const CMLSimdCaps* cml_get_simd_caps(void) {
    static CMLSimdCaps caps = {0};
    return &caps;
}

/**
 * Print a one-line note that vectorization is delegated to the compiler/JIT.
 * @return (void)
 */
void cml_print_simd_caps(void) {
    printf("SIMD: portable scalar kernels (vectorized by the compiler / LLVM JIT)\n");
}

#define UNARY(name, expr)                                                                          \
    void name(const float* in, float* out, size_t n) {                                             \
        if (!in || !out || n == 0)                                                                 \
            return;                                                                                \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = in[i];                                                                       \
            out[i]  = (expr);                                                                      \
        }                                                                                          \
    }

/**
 * Schraudolph-style approximate exp (about 1e-3 relative error), used when TRANSCENDENTAL >= 2.
 * @param x (float)
 * @return (float)
 */
static inline float fast_expf(float x) {
    if (x > 88.0f)
        x = 88.0f;
    if (x < -87.0f)
        x = -87.0f;
    union {
        uint32_t i;
        float f;
    } v;
    v.i = (uint32_t)(12102203.0f * x + 1064866805.0f);
    return v.f;
}

/**
 * Element-wise expf; switches to the polynomial fast_expf when CML_FLAG_TRANSCENDENTAL >= 2.
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_exp_f32(const float* in, float* out, size_t n) {
    if (!in || !out || n == 0)
        return;
    int approx = cml_flag(CML_FLAG_TRANSCENDENTAL) >= 2;
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        out[i]  = approx ? fast_expf(x) : expf(x);
    }
}

UNARY(simd_log_f32, logf(x))
UNARY(simd_sqrt_f32, sqrtf(x))
UNARY(simd_rsqrt_f32, 1.0f / sqrtf(x))
UNARY(simd_recip_f32, 1.0f / x)
UNARY(simd_abs_f32, fabsf(x))
UNARY(simd_sin_f32, sinf(x))
UNARY(simd_cos_f32, cosf(x))
UNARY(simd_tan_f32, tanf(x))
UNARY(simd_tanh_f32, tanhf(x))
UNARY(simd_sigmoid_f32, 1.0f / (1.0f + expf(-x)))
UNARY(simd_neg_f32, -x)

#undef UNARY

#define BINARY(name, expr)                                                                         \
    void name(const float* a, const float* b, float* out, size_t n) {                              \
        if (!a || !b || !out || n == 0)                                                            \
            return;                                                                                \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = a[i], y = b[i];                                                              \
            out[i] = (expr);                                                                       \
        }                                                                                          \
    }

BINARY(simd_pow_f32, powf(x, y))
BINARY(simd_cmplt_f32, (x < y) ? 1.0f : 0.0f)
BINARY(simd_cmpgt_f32, (x > y) ? 1.0f : 0.0f)
BINARY(simd_min_f32, ((x != x) || (y != y)) ? (x + y) : ((x < y) ? x : y))
BINARY(simd_max_f32, ((x != x) || (y != y)) ? (x + y) : ((x > y) ? x : y))
BINARY(simd_add_f32, x + y)
BINARY(simd_sub_f32, x - y)
BINARY(simd_mul_f32, x* y)
BINARY(simd_div_f32, x / y)

#undef BINARY

/**
 * out[i] = cond[i] != 0 ? a[i] : b[i]
 * @param cond (const float*)
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_where_f32(const float* cond, const float* a, const float* b, float* out, size_t n) {
    if (!cond || !a || !b || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = (cond[i] != 0.0f) ? a[i] : b[i];
}

void simd_transpose_f32(const float* in, float* out, int rows, int cols) {
    if (!in || !out || rows <= 0 || cols <= 0)
        return;

    const int BLOCK = 8;
    for (int i0 = 0; i0 < rows; i0 += BLOCK) {
        for (int j0 = 0; j0 < cols; j0 += BLOCK) {
            int i_end = (i0 + BLOCK < rows) ? i0 + BLOCK : rows;
            int j_end = (j0 + BLOCK < cols) ? j0 + BLOCK : cols;
            for (int i = i0; i < i_end; i++)
                for (int j = j0; j < j_end; j++)
                    out[(size_t)j * rows + i] = in[(size_t)i * cols + j];
        }
    }
}

/**
 * Add a broadcast scalar to every element: out[i] = a[i] + scalar.
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_add_scalar_f32(const float* a, float scalar, float* out, size_t n) {
    if (!a || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = a[i] + scalar;
}

/**
 * Multiply every element by a broadcast scalar: out[i] = a[i] * scalar.
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_mul_scalar_f32(const float* a, float scalar, float* out, size_t n) {
    if (!a || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = a[i] * scalar;
}

/**
 * NaN-propagating maximum, matching simd_max_f32.
 * @param x (float)
 * @param y (float)
 * @return (float)
 */
static inline float max_nan_f32(float x, float y) {
    return ((x != x) || (y != y)) ? (x + y) : ((x > y) ? x : y);
}

#define DEFINE_BROADCAST_F32(name, op)                                                             \
    void simd_##name##_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n,       \
                                     float* out, size_t out_n) {                                   \
        if (!a || !b || !out || out_n == 0 || a_n == 0 || b_n == 0)                                \
            return;                                                                                \
        if (a_n == 1) {                                                                            \
            simd_##name##_scalar_f32(b, a[0], out, out_n);                                         \
            return;                                                                                \
        }                                                                                          \
        if (b_n == 1) {                                                                            \
            simd_##name##_scalar_f32(a, b[0], out, out_n);                                         \
            return;                                                                                \
        }                                                                                          \
        if (a_n == b_n && a_n == out_n) {                                                          \
            simd_##name##_f32(a, b, out, out_n);                                                   \
            return;                                                                                \
        }                                                                                          \
        if (a_n == out_n && out_n % b_n == 0) {                                                    \
            size_t repeats = out_n / b_n;                                                          \
            for (size_t r = 0; r < repeats; r++)                                                   \
                simd_##name##_f32(&a[r * b_n], b, &out[r * b_n], b_n);                             \
            return;                                                                                \
        }                                                                                          \
        for (size_t i = 0; i < out_n; i++) {                                                       \
            size_t ai = (a_n == 1) ? 0 : i % a_n;                                                  \
            size_t bi = (b_n == 1) ? 0 : i % b_n;                                                  \
            out[i]    = a[ai] op b[bi];                                                            \
        }                                                                                          \
    }

DEFINE_BROADCAST_F32(add, +)
DEFINE_BROADCAST_F32(mul, *)

#undef DEFINE_BROADCAST_F32

/**
 * Broadcasting element-wise maximum with scalar/equal-length/tiled fast paths.
 * @param a (const float*)
 * @param a_n (size_t)
 * @param b (const float*)
 * @param b_n (size_t)
 * @param out (float*)
 * @param out_n (size_t)
 * @return (void)
 */
void simd_max_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n, float* out,
                            size_t out_n) {
    if (!a || !b || !out || out_n == 0 || a_n == 0 || b_n == 0)
        return;
    if (a_n == b_n && a_n == out_n) {
        simd_max_f32(a, b, out, out_n);
        return;
    }
    if (b_n == 1) {
        float scalar = b[0];
        for (size_t i = 0; i < out_n; i++) {
            size_t ai = (a_n == 1) ? 0 : i % a_n;
            out[i]    = max_nan_f32(a[ai], scalar);
        }
        return;
    }
    if (a_n == out_n && out_n % b_n == 0) {
        size_t repeats = out_n / b_n;
        for (size_t r = 0; r < repeats; r++)
            simd_max_f32(&a[r * b_n], b, &out[r * b_n], b_n);
        return;
    }
    for (size_t i = 0; i < out_n; i++) {
        size_t ai = (a_n == 1) ? 0 : i % a_n;
        size_t bi = (b_n == 1) ? 0 : i % b_n;
        out[i]    = max_nan_f32(a[ai], b[bi]);
    }
}

#include "backend/threadpool.h"
#include "alloc/cml_allocator.h"

static size_t g_parallel_threshold = 10000;

/**
 * Set the element count below which parallel kernels run serially.
 * @param threshold (size_t)
 * @return (void)
 */
void simd_set_parallel_threshold(size_t threshold) { g_parallel_threshold = threshold; }

typedef struct {
    const float* a;
    const float* b;
    float* out;
} ParallelBinaryData;
typedef struct {
    const float* in;
    float* out;
} ParallelUnaryData;

#define DEFINE_PARALLEL_BINARY(name)                                                               \
    static void parallel_##name##_task(void* data, size_t start, size_t end) {                     \
        ParallelBinaryData* d = (ParallelBinaryData*)data;                                         \
        simd_##name##_f32(&d->a[start], &d->b[start], &d->out[start], end - start);                \
    }                                                                                              \
    void simd_##name##_f32_parallel(const float* a, const float* b, float* out, size_t n) {        \
        if (!a || !b || !out || n == 0)                                                            \
            return;                                                                                \
        if (n < g_parallel_threshold) {                                                            \
            simd_##name##_f32(a, b, out, n);                                                       \
            return;                                                                                \
        }                                                                                          \
        ThreadPool* pool = threadpool_get_global();                                                \
        if (!pool) {                                                                               \
            simd_##name##_f32(a, b, out, n);                                                       \
            return;                                                                                \
        }                                                                                          \
        ParallelBinaryData data = {a, b, out};                                                     \
        threadpool_parallel_for(pool, parallel_##name##_task, &data, n);                           \
    }

#define DEFINE_PARALLEL_UNARY(name)                                                                \
    static void parallel_##name##_task(void* data, size_t start, size_t end) {                     \
        ParallelUnaryData* d = (ParallelUnaryData*)data;                                           \
        simd_##name##_f32(&d->in[start], &d->out[start], end - start);                             \
    }                                                                                              \
    void simd_##name##_f32_parallel(const float* in, float* out, size_t n) {                       \
        if (!in || !out || n == 0)                                                                 \
            return;                                                                                \
        if (n < g_parallel_threshold) {                                                            \
            simd_##name##_f32(in, out, n);                                                         \
            return;                                                                                \
        }                                                                                          \
        ThreadPool* pool = threadpool_get_global();                                                \
        if (!pool) {                                                                               \
            simd_##name##_f32(in, out, n);                                                         \
            return;                                                                                \
        }                                                                                          \
        ParallelUnaryData data = {in, out};                                                        \
        threadpool_parallel_for(pool, parallel_##name##_task, &data, n);                           \
    }

DEFINE_PARALLEL_BINARY(add)
DEFINE_PARALLEL_BINARY(mul)
DEFINE_PARALLEL_BINARY(sub)
DEFINE_PARALLEL_BINARY(div)
DEFINE_PARALLEL_BINARY(max)
DEFINE_PARALLEL_UNARY(exp)
DEFINE_PARALLEL_UNARY(neg)
DEFINE_PARALLEL_UNARY(log)
DEFINE_PARALLEL_UNARY(sqrt)
DEFINE_PARALLEL_UNARY(abs)
DEFINE_PARALLEL_UNARY(sigmoid)
DEFINE_PARALLEL_UNARY(tanh)
DEFINE_PARALLEL_UNARY(sin)
DEFINE_PARALLEL_UNARY(cos)
DEFINE_PARALLEL_UNARY(tan)

typedef struct {
    const float* data;
    float* partial_sums;
    size_t num_threads;
    size_t chunk;
} ParallelSumData;

/**
 * Threadpool trampoline: sum one chunk and store it in the thread's partial-sum slot.
 * @param data (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void parallel_sum_task(void* data, size_t start, size_t end) {
    ParallelSumData* d = (ParallelSumData*)data;
    float sum          = simd_sum_float(&d->data[start], end - start);
    size_t idx         = d->chunk ? start / d->chunk : 0;
    if (idx < d->num_threads)
        d->partial_sums[idx] = sum;
}

/**
 * Sum a float array on the thread pool, or on this thread when it is small.
 * @param data (const float*)
 * @param n (size_t)
 * @return (float)
 */
float simd_sum_f32_parallel(const float* data, size_t n) {
    if (!data || n == 0)
        return 0.0f;
    if (n < g_parallel_threshold)
        return simd_sum_float(data, n);
    ThreadPool* pool = threadpool_get_global();
    if (!pool)
        return simd_sum_float(data, n);
    size_t num_threads = threadpool_get_num_threads(pool);
    if (num_threads == 0)
        num_threads = 1;
    float* partial_sums = cml_calloc(num_threads, sizeof(float));
    if (!partial_sums)
        return simd_sum_float(data, n);
    size_t chunk          = (n + num_threads - 1) / num_threads;
    ParallelSumData pdata = {data, partial_sums, num_threads, chunk};
    threadpool_parallel_for(pool, parallel_sum_task, &pdata, n);
    float total = 0.0f;
    for (size_t i = 0; i < num_threads; i++)
        total += partial_sums[i];
    cml_free(partial_sums);
    return total;
}
