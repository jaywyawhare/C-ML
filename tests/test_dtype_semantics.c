#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "cml.h"
#include "ops/uops.h"
#include "tensor/dtype_access.h"
#include "test_harness.h"

/**
 * Dense tensor of any dtype from double values.
 * @param dtype (DType)
 * @param values (const double*)
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
static Tensor* typed(DType dtype, const double* values, int rows, int cols) {
    TensorConfig config = {
        .dtype = dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty((int[]){rows, cols}, 2, &config);
    for (int i = 0; t && i < rows * cols; i++)
        cml_store_f64(t->data, (size_t)i, dtype, values[i]);
    return t;
}

/**
 * Whether a lazy result has the given dtype and values; NaN matches NaN.
 * @param t (Tensor*)
 * @param dtype (DType)
 * @param want (const double*)
 * @param n (int)
 * @return (bool)
 */
static bool holds(Tensor* t, DType dtype, const double* want, int n) {
    Tensor* d = t && tensor_ensure_executed(t) == 0 ? tensor_dense(t) : NULL;
    if (!d || d->dtype != dtype || d->numel != (size_t)n)
        return false;
    for (int i = 0; i < n; i++) {
        double got = cml_load_f64(d->data, (size_t)i, dtype);
        if (isnan(want[i]) ? !isnan(got) : !(fabs(got - want[i]) < 1e-5)) {
            printf("\n  [%d] got %g, expected %g\n", i, got, want[i]);
            return false;
        }
    }
    return true;
}

#define HOLDS(t, dtype, ...)                                                                       \
    holds(t, dtype, (const double[]){__VA_ARGS__},                                                 \
          (int)(sizeof((const double[]){__VA_ARGS__}) / sizeof(double)))

/** @brief Fractional functions of integers come out as float32, not truncated. */
static int test_integers_to_fractional_ops(void) {
    Tensor* x      = typed(DTYPE_INT32, (double[]){1, 2, 4}, 1, 3);
    Tensor* y      = typed(DTYPE_INT32, (double[]){2, 3, 5}, 1, 3);
    ReduceParams r = {0};
    return HOLDS(uop_exp(x), DTYPE_FLOAT32, 2.7182818, 7.3890561, 54.59815) &&
           HOLDS(uop_sigmoid(x), DTYPE_FLOAT32, 0.7310586, 0.8807970, 0.9820138) &&
           HOLDS(uop_div(x, y), DTYPE_FLOAT32, 0.5, 2.0 / 3.0, 0.8) &&
           HOLDS(uop_idiv(y, x), DTYPE_INT32, 2, 1, 1) &&
           HOLDS(uop_mean(x, &r), DTYPE_FLOAT32, 7.0 / 3.0) &&
           HOLDS(uop_square(x), DTYPE_INT32, 1, 4, 16);
}

/** @brief Mixed-dtype operands convert to the common dtype before the op is lowered. */
static int test_mixed_dtype_binary(void) {
    Tensor* flag  = typed(DTYPE_BOOL, (double[]){1, 1, 0}, 1, 3);
    Tensor* bytes = typed(DTYPE_UINT8, (double[]){3, 0, 200}, 1, 3);
    Tensor* x     = typed(DTYPE_FLOAT64, (double[]){0.25, -2.5, 0.5}, 1, 3);
    return HOLDS(uop_minimum(flag, x), DTYPE_FLOAT64, 0.25, -2.5, 0) &&
           HOLDS(uop_minimum(bytes, x), DTYPE_FLOAT64, 0.25, -2.5, 0.5) &&
           HOLDS(uop_sub(x, bytes), DTYPE_FLOAT64, -2.75, -2.5, -199.5);
}

/** @brief Sorting is stable, puts NaN last ascending and first descending, and scales. */
static int test_sort_order(void) {
    Tensor* x    = typed(DTYPE_FLOAT32, (double[]){3, NAN, 1, 3, 1}, 1, 5);
    Tensor* wide = typed(DTYPE_INT64, (double[]){5, 5, 2, 9, 2}, 1, 5);
    const int n  = 200000;
    double* ramp = malloc((size_t)n * sizeof(double));
    int ok       = ramp != NULL;
    for (int i = 0; ok && i < n; i++)
        ramp[i] = n - i;
    Tensor* big = ok ? uop_sort(typed(DTYPE_FLOAT32, ramp, 1, n), 1, false) : NULL;
    ok = ok && big && tensor_ensure_executed(big) == 0 && tensor_get_float(big, 0) == 1.0f &&
         tensor_get_float(big, (size_t)n - 1) == (float)n;
    free(ramp);
    return ok && HOLDS(uop_sort(x, 1, false), DTYPE_FLOAT32, 1, 1, 3, 3, NAN) &&
           HOLDS(uop_argsort(x, 1, false), DTYPE_FLOAT32, 2, 4, 0, 3, 1) &&
           HOLDS(uop_argsort(x, 1, true), DTYPE_FLOAT32, 1, 0, 3, 2, 4) &&
           HOLDS(uop_argsort(wide, 1, true), DTYPE_INT64, 3, 0, 1, 2, 4) &&
           HOLDS(uop_topk(wide, 2, 1, false, NULL), DTYPE_INT64, 2, 2);
}

/** @brief Index results do not wrap in the input's narrow dtype. */
static int test_index_dtype(void) {
    double values[300] = {0};
    values[299]        = 1;
    int dim            = 1;
    ReduceParams r     = {&dim, 1, true};
    return HOLDS(uop_argmax(typed(DTYPE_BOOL, values, 1, 300), &r), DTYPE_INT32, 299) &&
           HOLDS(uop_argmax(typed(DTYPE_UINT8, values, 1, 300), &r), DTYPE_INT32, 299);
}

/** @brief Every dtype reduces, and a computed float64 slice is read with its own layout. */
static int test_typed_kernels(void) {
    Tensor* flag  = typed(DTYPE_BOOL, (double[]){0, 1, 0, 0}, 2, 2);
    Tensor* wide  = typed(DTYPE_UINT32, (double[]){7, 4000000000.0, 1, 2}, 2, 2);
    Tensor* x     = typed(DTYPE_FLOAT64, (double[]){1, 2, 3, 4, 5, 6}, 3, 2);
    SliceParams s = {(int[]){0, 0}, (int[]){3, 2}, (int[]){2, 1}, 2};
    return HOLDS(uop_max_reduce_dim(flag, 1, true), DTYPE_BOOL, 1, 0) &&
           HOLDS(uop_max_reduce_dim(wide, 1, true), DTYPE_UINT32, 4000000000.0, 2) &&
           HOLDS(uop_slice(uop_neg(x), &s), DTYPE_FLOAT64, -1, -2, -5, -6) &&
           HOLDS(uop_cast(uop_neg(typed(DTYPE_FLOAT32, (double[]){1, 2}, 1, 2)), DTYPE_FLOAT32),
                 DTYPE_FLOAT32, -1, -2);
}

/** @brief Empty operands give the identity, NaN or an empty result instead of failing. */
static int test_empty_operands(void) {
    double none[1]  = {0};
    Tensor* e       = typed(DTYPE_FLOAT32, none, 2, 0);
    Tensor* f       = typed(DTYPE_FLOAT32, none, 0, 2);
    SliceParams s   = {(int[]){0, 0}, (int[]){2, 0}, (int[]){2, 1}, 2};
    Tensor* cut     = uop_slice(uop_neg(e), &s);
    Tensor* softmax = uop_softmax(e, 1);
    ReduceParams r  = {0};
    return HOLDS(uop_matmul(e, f), DTYPE_FLOAT32, 0, 0, 0, 0) &&
           HOLDS(uop_pad(e, (int[]){0, 0, 1, 0}, 2, 7.0f), DTYPE_FLOAT32, 7, 7) &&
           HOLDS(uop_var(e, &r), DTYPE_FLOAT32, NAN) && tensor_ensure_executed(cut) == 0 &&
           tensor_dense(cut) != NULL && tensor_ensure_executed(softmax) == 0;
}

int main(void) {
    cml_init();
    printf("=== Dtype semantics ===\n");
    TEST(integers_to_fractional_ops);
    TEST(mixed_dtype_binary);
    TEST(sort_order);
    TEST(index_dtype);
    TEST(typed_kernels);
    TEST(empty_operands);
    cml_cleanup();
    return TEST_SUMMARY();
}
