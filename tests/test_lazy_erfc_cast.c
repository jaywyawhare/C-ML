#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "cml.h"
#include "ops/ir/ir.h"
#include "ops/uops.h"
#include "test_harness.h"
#include "test_require.h"

static TensorConfig cfg = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * @brief Sum every element of t into a scalar.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sum_all(Tensor* t) {
    ReduceParams rp = {NULL, 0, false};
    return uop_sum(t, &rp);
}

/**
 * @brief Lazy erfc keeps relative precision in the far tail instead of computing 1 - erf(x).
 * @return (int)
 */
static int test_erfc_tail_precision(void) {
    cml_reset_ir_context();
    float d[4] = {4.0f, 6.0f, -1.0f, 0.5f};
    Tensor* x  = tensor_from_data(d, (int[]){4}, 1, &cfg);
    REQUIRE(x);
    Tensor* y = uop_erfc(x);
    REQUIRE(y && y->ir_node && !y->is_executed);
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        double want = erfc((double)d[i]);
        double got  = tensor_get_float(y, i);
        if (fabs(got - want) > 1e-5 * fabs(want)) {
            printf("(erfc(%g)=%g want %g) ", d[i], got, want);
            ok = 0;
        }
    }
    tensor_free(y);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief d/dx sum(erfc(x)) = -2/sqrt(pi) * exp(-x^2).
 * @return (int)
 */
static int test_erfc_gradient(void) {
    cml_reset_ir_context();
    float d[3] = {-0.7f, 0.2f, 1.3f};
    Tensor* x  = tensor_from_data(d, (int[]){3}, 1, &cfg);
    REQUIRE(x);
    cml_set_requires_grad(x, true);
    Tensor* loss = sum_all(uop_erfc(x));
    REQUIRE(loss);
    cml_backward(loss, NULL, false, false);
    int ok = x->grad != NULL;
    for (int i = 0; ok && i < 3; i++) {
        double want = -1.1283791670955126 * exp(-(double)d[i] * d[i]);
        double got  = tensor_get_float(x->grad, i);
        if (fabs(got - want) > 1e-5) {
            printf("(grad[%d]=%g want %g) ", i, got, want);
            ok = 0;
        }
    }
    tensor_free(loss);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief tensor_cast builds a graph node and truncates floats toward zero on execution.
 * @return (int)
 */
static int test_cast_is_lazy(void) {
    cml_reset_ir_context();
    float d[4] = {1.5f, -2.7f, 3.1f, 4.9f};
    Tensor* x  = tensor_from_data(d, (int[]){4}, 1, &cfg);
    REQUIRE(x);
    Tensor* c = tensor_cast(x, DTYPE_INT32);
    Tensor* f = tensor_cast(x, DTYPE_FLOAT64);
    REQUIRE(c && f);
    int ok = c->ir_node && !c->is_executed && c->dtype == DTYPE_INT32 && f->ir_node &&
             f->ir_node != c->ir_node && f->dtype == DTYPE_FLOAT64;
    const int32_t* ci = (const int32_t*)tensor_data_ptr(c);
    const double* fd  = (const double*)tensor_data_ptr(f);
    ok                = ok && ci && fd;
    int32_t want[4]   = {1, -2, 3, 4};
    for (int i = 0; ok && i < 4; i++)
        ok = ci[i] == want[i] && fd[i] == (double)d[i];
    tensor_free(c);
    tensor_free(f);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief Integer-to-integer casts stay exact above 2^53.
 * @return (int)
 */
static int test_cast_int_exact(void) {
    cml_reset_ir_context();
    TensorConfig icfg = {
        .dtype = DTYPE_INT64, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int64_t d[2] = {9007199254740993LL, -5};
    Tensor* x    = tensor_from_data(d, (int[]){2}, 1, &icfg);
    REQUIRE(x);
    Tensor* u = tensor_cast(x, DTYPE_UINT64);
    REQUIRE(u && u->ir_node);
    const uint64_t* ud = (const uint64_t*)tensor_data_ptr(u);
    int ok             = ud && ud[0] == 9007199254740993ULL && ud[1] == (uint64_t)(int64_t)-5;
    tensor_free(u);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief Gradient flows back through a float64 round trip in the input's dtype.
 * @return (int)
 */
static int test_cast_gradient(void) {
    cml_reset_ir_context();
    float d[3] = {0.5f, -1.5f, 2.0f};
    Tensor* x  = tensor_from_data(d, (int[]){3}, 1, &cfg);
    REQUIRE(x);
    cml_set_requires_grad(x, true);
    Tensor* h = tensor_cast(x, DTYPE_FLOAT64);
    REQUIRE(h && h->requires_grad);
    Tensor* back = tensor_cast(uop_mul(h, h), DTYPE_FLOAT32);
    Tensor* loss = sum_all(back);
    REQUIRE(loss);
    cml_backward(loss, NULL, false, false);
    int ok = x->grad && x->grad->dtype == DTYPE_FLOAT32;
    for (int i = 0; ok && i < 3; i++) {
        float got = tensor_get_float(x->grad, i);
        if (fabsf(got - 2.0f * d[i]) > 1e-6f) {
            printf("(grad[%d]=%g) ", i, got);
            ok = 0;
        }
    }
    tensor_free(back);
    tensor_free(h);
    tensor_free(loss);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief A lazily cast bf16 operand feeds a fused RNN cell that reads it in its own dtype.
 * @return (int)
 */
static int test_cast_feeds_rnn_cell(void) {
    cml_reset_ir_context();
    float ih[3] = {0.3f, -0.2f, 0.5f}, hh[3] = {0.1f, 0.2f, -0.1f};
    Tensor* a = tensor_from_data(ih, (int[]){1, 3}, 2, &cfg);
    Tensor* b = tensor_from_data(hh, (int[]){1, 3}, 2, &cfg);
    REQUIRE(a && b);
    Tensor* ab = tensor_cast(a, DTYPE_BFLOAT16);
    Tensor* bb = tensor_cast(b, DTYPE_BFLOAT16);
    Tensor* y  = uop_rnn_cell(ab, bb);
    REQUIRE(y);
    int ok = tensor_data_ptr(y) != NULL;
    for (int i = 0; ok && i < 3; i++) {
        float want = tanhf(ih[i] + hh[i]);
        if (fabsf(tensor_get_float(y, i) - want) > 2e-2f) {
            printf("(y[%d]=%g want %g) ", i, tensor_get_float(y, i), want);
            ok = 0;
        }
    }
    tensor_free(y);
    tensor_free(ab);
    tensor_free(bb);
    tensor_free(a);
    tensor_free(b);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    printf("Lazy erfc / cast Tests\n\n");
    TEST(erfc_tail_precision);
    TEST(erfc_gradient);
    TEST(cast_is_lazy);
    TEST(cast_int_exact);
    TEST(cast_gradient);
    TEST(cast_feeds_rnn_cell);
    return TEST_SUMMARY();
}
