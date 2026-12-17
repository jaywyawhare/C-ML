#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cml.h"
#include "ops/ir/execution.h"
#include "ops/ir/internal.h"
#include "ops/ir/ir.h"
#include "ops/ir/kernel_cache.h"
#include "core/cml_flags.h"
#include "ops/uops.h"
#include "test_harness.h"
#include "test_require.h"

static TensorConfig cfg = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

#define NELT 8

typedef Tensor* (*BuildFn)(Tensor* x, float k);

/**
 * @brief x + fill(k).
 * @param x (Tensor*)
 * @param k (float)
 * @return (Tensor*)
 */
static Tensor* build_fill(Tensor* x, float k) {
    int sh[1] = {NELT};
    Tensor* f = uop_fill(sh, 1, k);
    return f ? uop_add(x, f) : NULL;
}

/**
 * @brief clamp(x, -k, k) * x.
 * @param x (Tensor*)
 * @param k (float)
 * @return (Tensor*)
 */
static Tensor* build_clamp(Tensor* x, float k) {
    Tensor* c = uop_clamp(x, -k, k);
    return c ? uop_mul(c, x) : NULL;
}

/**
 * @brief sum over a row of x viewed as [2, 4] times fill([4, 2], k), as a matmul.
 * @param x (Tensor*)
 * @param k (float)
 * @return (Tensor*)
 */
static Tensor* build_fill_matmul(Tensor* x, float k) {
    int xs[2] = {2, 4}, fs[2] = {4, 2};
    Tensor* xr = tensor_reshape(x, xs, 2);
    Tensor* f  = uop_fill(fs, 2, k);
    Tensor* m  = xr && f ? uop_matmul(xr, f) : NULL;
    if (xr != x)
        tensor_free(xr);
    int os[1] = {NELT / 2};
    return m ? tensor_reshape(m, os, 1) : NULL;
}

/**
 * @brief Reference value of element @p i of the graph built by @p fn with constant @p k.
 * @param fn (BuildFn)
 * @param i (int)
 * @param k (float)
 * @return (float)
 */
static float reference(BuildFn fn, int i, float k) {
    float xv = (float)i - 3.0f;
    if (fn == build_fill)
        return xv + k;
    if (fn == build_fill_matmul) {
        float s = 0.0f;
        for (int j = 0; j < 4; j++)
            s += (float)((i / 2) * 4 + j) - 3.0f;
        return s * k;
    }
    float c = xv < -k ? -k : (xv > k ? k : xv);
    return c * xv;
}

/**
 * @brief Fresh leaf with values i - 3.
 * @return (Tensor*)
 */
static Tensor* make_x(void) {
    float d[NELT];
    int sh[1] = {NELT};
    for (int i = 0; i < NELT; i++)
        d[i] = (float)i - 3.0f;
    return tensor_from_data(d, sh, 1, &cfg);
}

/**
 * @brief Build @p fn with constant @p k, realize it through the TinyJit executor path, and check
 * every element.
 * @param fn (BuildFn)
 * @param k (float)
 * @return (int)
 */
static int run_and_check(BuildFn fn, float k) {
    cml_reset_ir_context();
    Tensor* x = make_x();
    Tensor* y = x ? fn(x, k) : NULL;
    int prev  = cml_flag_push(CML_FLAG_TINYJIT, 1);
    int ok    = y && tensor_data_ptr(y) != NULL;
    cml_flag_pop(CML_FLAG_TINYJIT, prev);
    for (int i = 0; ok && i < (int)y->numel; i++) {
        float want = reference(fn, i, k);
        float got  = ((const float*)y->data)[i];
        if (fabsf(got - want) > 1e-5f) {
            printf("(k=%g i=%d got=%g want=%g) ", (double)k, i, (double)got, (double)want);
            ok = 0;
        }
    }
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief A verified replay of one graph must not be reused for a graph that differs only in @p fn's
 * constant.
 * @param fn (BuildFn)
 * @return (int)
 */
static int jit_distinguishes(BuildFn fn) {
    return run_and_check(fn, 2.0f) && run_and_check(fn, 2.0f) && run_and_check(fn, 5.0f) &&
           run_and_check(fn, 1.0f);
}

/**
 * @brief TinyJit must recompute FILL constants for graphs differing only in the fill value.
 * @return (int)
 */
static int test_tinyjit_fill_value(void) { return jit_distinguishes(build_fill); }

/**
 * @brief TinyJit must recompute graphs differing only in clamp bounds.
 * @return (int)
 */
static int test_tinyjit_clamp_bounds(void) { return jit_distinguishes(build_clamp); }

/**
 * @brief TinyJit must recompute an unfused FILL feeding a matmul when only the fill value changes.
 * @return (int)
 */
static int test_tinyjit_fill_matmul(void) { return jit_distinguishes(build_fill_matmul); }

/**
 * @brief Kernel-cache key of @p fn built with @p k, optionally after the CPU prepare pipeline.
 * @param fn (BuildFn)
 * @param k (float)
 * @param prepared (bool)
 * @return (uint64_t)
 */
static uint64_t hash_of(BuildFn fn, float k, bool prepared) {
    cml_reset_ir_context();
    Tensor* x  = make_x();
    Tensor* y  = x ? fn(x, k) : NULL;
    uint64_t h = 0;
    if (y) {
        if (prepared)
            cml_ir_prepare_cpu(y->ir_context);
        h = cml_kernel_cache_compute_hash(y->ir_context, NULL, 0, CML_KERNEL_CPU_AOT);
    }
    tensor_free(x);
    cml_reset_ir_context();
    return h;
}

/**
 * @brief The kernel-cache key must separate graphs that differ only in an op's constant, before and
 * after fusion folds it into a fused kernel, and match for identical rebuilds.
 * @return (int)
 */
static int test_hash_covers_params(void) {
    BuildFn fns[3] = {build_fill, build_clamp, build_fill_matmul};
    for (int f = 0; f < 3; f++)
        for (int p = 0; p < 2; p++) {
            uint64_t a = hash_of(fns[f], 2.0f, p);
            uint64_t b = hash_of(fns[f], 2.0f, p);
            uint64_t c = hash_of(fns[f], 5.0f, p);
            if (!a || a != b || a == c) {
                printf("(fn=%d prepared=%d %llx %llx %llx) ", f, p, (unsigned long long)a,
                       (unsigned long long)b, (unsigned long long)c);
                return 0;
            }
        }
    return 1;
}

/**
 * @brief Rebuild and realize the same small fused graph many times; results must stay exact, and
 * the time per iteration is printed so kernel reuse can be measured.
 * @return (int)
 */
static int test_repeated_fused_graph(void) {
    enum { ITERS = 3000 };
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int ok = 1;
    for (int it = 0; it < ITERS && ok; it++) {
        cml_reset_ir_context();
        Tensor* x      = make_x();
        Tensor* y      = x ? build_clamp(x, 2.0f) : NULL;
        Tensor* z      = y ? uop_exp(uop_neg(y)) : NULL;
        const float* d = z ? (const float*)tensor_data_ptr(z) : NULL;
        for (int i = 0; d && i < NELT; i++) {
            float c = reference(build_clamp, i, 2.0f);
            ok      = ok && fabsf(d[i] - expf(-c)) <= 1e-6f * expf(-c);
        }
        ok = ok && d;
        tensor_free(x);
    }
    cml_reset_ir_context();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double us = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / 1e3;
    printf("(%.2f us/iter) ", us / ITERS);
    return ok;
}

int main(void) {
    printf("Graph Hash Param Coverage Tests\n\n");
    TEST(hash_covers_params);
    TEST(tinyjit_fill_value);
    TEST(tinyjit_clamp_bounds);
    TEST(tinyjit_fill_matmul);
    TEST(repeated_fused_graph);
    return TEST_SUMMARY();
}
