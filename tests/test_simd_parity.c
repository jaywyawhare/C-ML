#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "tensor/tensor.h"
#include "test_harness.h"
#include "ops/uops.h"
#include "ops/simd_math.h"
#include "ops/simd_utils.h"

static const int SIZES[] = {1, 2, 3, 7, 8, 15, 16, 17, 31, 63, 64, 127, 256, 1024, 4097};
static const int N_SIZES = (int)(sizeof(SIZES) / sizeof(SIZES[0]));

static uint32_t s_rng = 0x9e3779b9u;
static int close_to(float a, float b, float atol, float rtol) {
    float d = fabsf(a - b);
    if (d <= atol)
        return 1;
    return d <= rtol * (0.5f * (fabsf(a) + fabsf(b)) + 1e-8f);
}

typedef Tensor* (*unary_op_fn)(Tensor*);
typedef float (*unary_ref_fn)(float);
typedef void (*unary_simd_fn)(const float*, float*, size_t);

static void check_unary(const char* name, unary_op_fn op, unary_ref_fn ref, unary_simd_fn simd,
                        float lo, float hi, float atol, float rtol) {
    tests_run++;
    int failures = 0;
    for (int si = 0; si < N_SIZES; si++) {
        int n     = SIZES[si];
        float* in = malloc(sizeof(float) * n);
        for (int i = 0; i < n; i++)
            in[i] = randf(lo, hi);

        Tensor* x = tensor_from_data(in, (int[]){n}, 1, &cpu_f32);
        Tensor* y = op(x);
        tensor_ensure_executed(y);
        float* jit = (float*)y->data;

        float* sim = NULL;
        if (simd) {
            sim = malloc(sizeof(float) * n);
            simd(in, sim, (size_t)n);
        }

        for (int i = 0; i < n; i++) {
            float r = ref(in[i]);
            if (!close_to(jit[i], r, atol, rtol)) {
                if (failures < 3)
                    printf("    [%s n=%d i=%d] jit=%.6g ref=%.6g in=%.6g\n", name, n, i, jit[i], r,
                           in[i]);
                failures++;
            }
            if (sim && !close_to(jit[i], sim[i], 1e-5f, 1e-4f)) {
                if (failures < 3)
                    printf("    [%s n=%d i=%d] PARITY jit=%.6g simd=%.6g\n", name, n, i, jit[i],
                           sim[i]);
                failures++;
            }
        }
        free(in);
        free(sim);
        tensor_free(x);
        tensor_free(y);
    }
    if (failures == 0) {
        tests_passed++;
        printf("  PASS: unary %-10s (%d sizes)\n", name, N_SIZES);
    } else {
        printf("  FAIL: unary %-10s (%d mismatches)\n", name, failures);
    }
}

typedef Tensor* (*binary_op_fn)(Tensor*, Tensor*);
typedef float (*binary_ref_fn)(float, float);
typedef void (*binary_simd_fn)(const float*, const float*, float*, size_t);

/**
 * mode: 0 equal, 1 lhs scalar, 2 rhs scalar
 * @param name (const char*)
 * @param op (binary_op_fn)
 * @param ref (binary_ref_fn)
 * @param simd (binary_simd_fn)
 * @param lo (float)
 * @param hi (float)
 * @param atol (float)
 * @param rtol (float)
 * @return (void)
 */
static void check_binary(const char* name, binary_op_fn op, binary_ref_fn ref, binary_simd_fn simd,
                         float lo, float hi, float atol, float rtol) {
    tests_run++;
    int failures = 0;
    for (int mode = 0; mode < 3; mode++) {
        for (int si = 0; si < N_SIZES; si++) {
            int n    = SIZES[si];
            int an   = (mode == 1) ? 1 : n;
            int bn   = (mode == 2) ? 1 : n;
            float* a = malloc(sizeof(float) * an);
            float* b = malloc(sizeof(float) * bn);
            for (int i = 0; i < an; i++)
                a[i] = randf(lo, hi);
            for (int i = 0; i < bn; i++)
                b[i] = randf(lo, hi);

            Tensor* ta = tensor_from_data(a, (int[]){an}, 1, &cpu_f32);
            Tensor* tb = tensor_from_data(b, (int[]){bn}, 1, &cpu_f32);
            Tensor* tc = op(ta, tb);
            tensor_ensure_executed(tc);
            float* jit = (float*)tc->data;

            float* sim = NULL;
            if (simd && mode == 0) {
                sim = malloc(sizeof(float) * n);
                simd(a, b, sim, (size_t)n);
            }

            for (int i = 0; i < n; i++) {
                float av = a[mode == 1 ? 0 : i];
                float bv = b[mode == 2 ? 0 : i];
                float r  = ref(av, bv);
                if (!close_to(jit[i], r, atol, rtol)) {
                    if (failures < 3)
                        printf("    [%s mode=%d n=%d i=%d] jit=%.6g ref=%.6g\n", name, mode, n, i,
                               jit[i], r);
                    failures++;
                }
                if (sim && !close_to(jit[i], sim[i], 1e-5f, 1e-4f)) {
                    if (failures < 3)
                        printf("    [%s n=%d i=%d] PARITY jit=%.6g simd=%.6g\n", name, n, i, jit[i],
                               sim[i]);
                    failures++;
                }
            }
            free(a);
            free(b);
            free(sim);
            tensor_free(ta);
            tensor_free(tb);
            tensor_free(tc);
        }
    }
    if (failures == 0) {
        tests_passed++;
        printf("  PASS: binary %-10s (3 modes x %d sizes)\n", name, N_SIZES);
    } else {
        printf("  FAIL: binary %-10s (%d mismatches)\n", name, failures);
    }
}

static void check_reduction(const char* name, unary_op_fn op, int is_max, int is_mean) {
    tests_run++;
    int failures = 0;
    for (int si = 0; si < N_SIZES; si++) {
        int n     = SIZES[si];
        float* in = malloc(sizeof(float) * n);
        for (int i = 0; i < n; i++)
            in[i] = randf(-5.0f, 5.0f);

        Tensor* x = tensor_from_data(in, (int[]){n}, 1, &cpu_f32);
        Tensor* y = op(x);
        tensor_ensure_executed(y);
        if (!y || !y->data) {
            printf("    [%s n=%d] NULL output (y=%p data=%p numel=%zu)\n", name, n, (void*)y,
                   (void*)(y ? y->data : NULL), (size_t)(y ? y->numel : 0));
            failures++;
            tensor_free(x);
            tensor_free(y);
            free(in);
            continue;
        }
        float jit = ((float*)y->data)[0];

        double acc = is_max ? -1e30 : 0.0;
        for (int i = 0; i < n; i++) {
            if (is_max) {
                if (in[i] > acc)
                    acc = in[i];
            } else
                acc += in[i];
        }
        if (is_mean)
            acc /= n;
        float ref = (float)acc;
        if (!close_to(jit, ref, 1e-3f, 5e-3f)) {
            printf("    [%s n=%d] jit=%.6g ref=%.6g\n", name, n, jit, ref);
            failures++;
        }
        free(in);
        tensor_free(x);
        tensor_free(y);
    }
    if (failures == 0) {
        tests_passed++;
        printf("  PASS: reduce %-10s (%d sizes)\n", name, N_SIZES);
    } else {
        printf("  FAIL: reduce %-10s (%d mismatches)\n", name, failures);
    }
}

static float r_neg(float x) { return -x; }
static float r_abs(float x) { return fabsf(x); }
static float r_relu(float x) { return x > 0.0f ? x : 0.0f; }
static float r_exp(float x) { return expf(x); }
static float r_log(float x) { return logf(x + 1e-8f); }
static float r_sqrt(float x) { return sqrtf(fabsf(x)); }
static float r_rsqrt(float x) { return 1.0f / (sqrtf(fabsf(x)) + 1e-8f); }
static float r_recip(float x) { return 1.0f / (x + 1e-8f); }
static float r_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
static float r_tanh(float x) { return tanhf(x); }
static float r_sin(float x) { return sinf(x); }
static float r_cos(float x) { return cosf(x); }

static float rb_add(float a, float b) { return a + b; }
static float rb_sub(float a, float b) { return a - b; }
static float rb_mul(float a, float b) { return a * b; }
static float rb_div(float a, float b) { return a / (b + 1e-8f); }
static float rb_max(float a, float b) { return a > b ? a : b; }

/**
 * reduce whole tensor -> scalar (dims=NULL / num_dims=0 means "all axes")
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* red_sum(Tensor* x) {
    ReduceParams rp = {NULL, 0, false};
    return uop_sum(x, &rp);
}
static Tensor* red_mean(Tensor* x) {
    ReduceParams rp = {NULL, 0, false};
    return uop_mean(x, &rp);
}
static Tensor* red_max(Tensor* x) {
    ReduceParams rp = {NULL, 0, false};
    return uop_max_reduce(x, &rp);
}

/**
 * Check a vectorized kernel returns libm's exact bits over a stride of all float patterns.
 * @param name (const char*)
 * @param simd (unary_simd_fn)
 * @param ref (unary_ref_fn)
 * @return (void)
 */
static void check_libm_bits(const char* name, unary_simd_fn simd, unary_ref_fn ref) {
    enum { N = 1024 };
    float in[N], out[N];
    int failures = 0;
    tests_run++;
    for (uint32_t base = 0; base < 0xffff0000u; base += 0xffff1u) {
        for (uint32_t i = 0; i < N; i++) {
            uint32_t bits = base + i * 251u;
            memcpy(&in[i], &bits, sizeof(bits));
        }
        simd(in, out, N);
        for (int i = 0; i < N; i++) {
            float r = ref(in[i]);
            failures += memcmp(&r, &out[i], sizeof(r)) != 0 && !(r != r && out[i] != out[i]);
        }
    }
    printf("  %-10s %s (%d mismatches)\n", name, failures ? "FAIL" : "ok", failures);
    tests_passed += failures == 0;
}

static float pow_exponent;

/**
 * Raise a buffer to the shared exponent pow_exponent.
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
static void pow_simd(const float* in, float* out, size_t n) {
    float e[1024];
    for (size_t i = 0; i < n; i++)
        e[i] = pow_exponent;
    simd_pow_f32(in, e, out, n);
}

static float pow_ref(float x) { return powf(x, pow_exponent); }

/**
 * Check LOGSUMEXP over either axis of a matrix has the bits of its plain double evaluation.
 * @param rows (int)
 * @param cols (int)
 * @param scale (float)
 * @return (void)
 */
static void check_logsumexp_bits(int rows, int cols, float scale) {
    float* in    = malloc(sizeof(float) * (size_t)rows * (size_t)cols);
    int failures = 0;
    tests_run++;
    for (int i = 0; i < rows * cols; i++)
        in[i] = i % 1013 == 7 ? -INFINITY : randf(-scale, scale);
    in[rows * cols / 2] = rows > 40 ? INFINITY : in[0];
    for (int dim = 0; dim < 2; dim++) {
        Tensor* x       = f32_mat(in, rows, cols);
        ReduceParams rp = {&dim, 1, false};
        Tensor* y       = uop_logsumexp(x, &rp);
        tensor_ensure_executed(y);
        int len = dim ? cols : rows, stride = dim ? 1 : cols, step = dim ? cols : 1;
        for (int l = 0; l < (dim ? rows : cols); l++) {
            const float* lane = in + l * step;
            double top = lane[0], sum = 0.0;
            for (int i = 1; i < len; i++)
                top = lane[i * stride] > top ? lane[i * stride] : top;
            for (int i = 0; i < len; i++)
                sum += exp(lane[i * stride] - top);
            float ref = (float)(isinf(top) ? top : top + log(sum));
            failures += memcmp(&ref, (float*)y->data + l, sizeof(ref)) != 0;
        }
        tensor_free(y);
        tensor_free(x);
    }
    printf("  logsumexp  %dx%d %s (%d mismatches)\n", rows, cols, failures ? "FAIL" : "ok",
           failures);
    tests_passed += failures == 0;
    free(in);
}

/**
 * Check that where both operands are NaN the first one's bits win at every position.
 * @param name (const char*)
 * @param op (binary_op_fn)
 * @return (void)
 */
static void check_first_nan(const char* name, binary_op_fn op) {
    const uint32_t first = 0x7fc00001u, second = 0xffc00002u;
    int failures = 0;
    tests_run++;
    for (int si = 0; si < N_SIZES; si++) {
        int n    = SIZES[si];
        float* a = malloc(sizeof(float) * (size_t)n);
        float* b = malloc(sizeof(float) * (size_t)n);
        for (int i = 0; i < n; i++) {
            memcpy(&a[i], &first, sizeof(first));
            memcpy(&b[i], &second, sizeof(second));
        }
        Tensor* x = f32_vec(a, n);
        Tensor* y = f32_vec(b, n);
        Tensor* z = op(x, y);
        tensor_ensure_executed(z);
        for (int i = 0; i < n; i++)
            failures += memcmp((float*)z->data + i, &first, sizeof(first)) != 0;
        tensor_free(z);
        tensor_free(y);
        tensor_free(x);
        free(a);
        free(b);
    }
    printf("  first NaN  %s %s (%d mismatches)\n", name, failures ? "FAIL" : "ok", failures);
    tests_passed += failures == 0;
}

int main(void) {
    printf("=== SIMD / shape-specialized JIT parity ===\n");

    const float A0 = 0.0f, R0 = 1e-4f;
    const float AT = 2e-4f, RT = 2e-3f;

    printf("Unary:\n");
    check_unary("neg", uop_neg, r_neg, simd_neg_f32, -5, 5, A0, R0);
    check_unary("abs", uop_abs, r_abs, simd_abs_f32, -5, 5, A0, R0);
    check_unary("relu", uop_relu, r_relu, NULL, -5, 5, A0, R0);
    check_unary("exp", uop_exp, r_exp, simd_exp_f32, -4, 4, AT, RT);
    check_unary("log", uop_log, r_log, simd_log_f32, 0.05f, 8, 0.1f, 5e-2f);
    check_unary("sqrt", uop_sqrt, r_sqrt, simd_sqrt_f32, 0, 20, AT, RT);
    check_unary("rsqrt", uop_rsqrt, r_rsqrt, simd_rsqrt_f32, 0.05f, 20, AT, 5e-3f);
    check_unary("recip", uop_recip, r_recip, simd_recip_f32, 0.1f, 8, AT, 5e-3f);
    check_unary("sigmoid", uop_sigmoid, r_sig, simd_sigmoid_f32, -6, 6, AT, RT);
    check_unary("tanh", uop_tanh, r_tanh, simd_tanh_f32, -4, 4, AT, RT);
    check_unary("sin", uop_sin, r_sin, simd_sin_f32, -3, 3, AT, RT);
    check_unary("cos", uop_cos, r_cos, simd_cos_f32, -3, 3, AT, RT);

    printf("Bit-exact against libm:\n");
    check_libm_bits("exp", simd_libm_exp_f32, expf);
    check_libm_bits("log", simd_log_f32, logf);
    check_libm_bits("sin", simd_sin_f32, sinf);
    check_libm_bits("cos", simd_cos_f32, cosf);
    check_libm_bits("tanh", simd_tanh_f32, tanhf);
    static const float exponents[] = {2.0f, 3.0f, 4.0f, 0.5f, -0.5f, -1.0f, -2.0f, -3.0f, 2.5f};
    for (size_t i = 0; i < sizeof(exponents) / sizeof(exponents[0]); i++) {
        pow_exponent = exponents[i];
        check_libm_bits("pow", pow_simd, pow_ref);
    }
    check_logsumexp_bits(37, 1031, 3.0f);
    check_logsumexp_bits(301, 67, 40.0f);
    check_logsumexp_bits(3, 5, 1.0f);
    check_first_nan("add", uop_add);
    check_first_nan("mul", uop_mul);
    check_libm_bits("sigmoid", simd_sigmoid_f32, r_sig);

    printf("Binary:\n");
    check_binary("add", uop_add, rb_add, simd_add_f32, -5, 5, A0, R0);
    check_binary("sub", uop_sub, rb_sub, simd_sub_f32, -5, 5, A0, R0);
    check_binary("mul", uop_mul, rb_mul, simd_mul_f32, -5, 5, A0, R0);
    check_binary("max", uop_max, rb_max, simd_max_f32, -5, 5, A0, R0);
    check_binary("div", uop_div, rb_div, simd_div_f32, 0.5f, 5, AT, 5e-3f);

    printf("Reductions:\n");
    check_reduction("sum", red_sum, 0, 0);
    check_reduction("mean", red_mean, 0, 1);
    check_reduction("max", red_max, 1, 0);

    return TEST_SUMMARY();
}
