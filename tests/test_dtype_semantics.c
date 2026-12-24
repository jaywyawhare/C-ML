#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "ops/ir/internal.h"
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

/** Fractional functions of integers come out as float32, not truncated. */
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

/** Mixed-dtype operands convert to the common dtype before the op is lowered. */
static int test_mixed_dtype_binary(void) {
    Tensor* flag  = typed(DTYPE_BOOL, (double[]){1, 1, 0}, 1, 3);
    Tensor* bytes = typed(DTYPE_UINT8, (double[]){3, 0, 200}, 1, 3);
    Tensor* x     = typed(DTYPE_FLOAT64, (double[]){0.25, -2.5, 0.5}, 1, 3);
    return HOLDS(uop_minimum(flag, x), DTYPE_FLOAT64, 0.25, -2.5, 0) &&
           HOLDS(uop_minimum(bytes, x), DTYPE_FLOAT64, 0.25, -2.5, 0.5) &&
           HOLDS(uop_sub(x, bytes), DTYPE_FLOAT64, -2.75, -2.5, -199.5);
}

/** Sorting is stable, puts NaN last ascending and first descending, and scales. */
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

/** Index results do not wrap in the input's narrow dtype. */
static int test_index_dtype(void) {
    double values[300] = {0};
    values[299]        = 1;
    int dim            = 1;
    ReduceParams r     = {&dim, 1, true};
    return HOLDS(uop_argmax(typed(DTYPE_BOOL, values, 1, 300), &r), DTYPE_INT32, 299) &&
           HOLDS(uop_argmax(typed(DTYPE_UINT8, values, 1, 300), &r), DTYPE_INT32, 299);
}

/** Every dtype reduces, and a computed float64 slice is read with its own layout. */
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

/** Empty operands give the identity, NaN or an empty result instead of failing. */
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

/**
 * Loss of one fused neural-network op over a [2, 8] input.
 * @param which (int)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* fused_op_loss(int which, Tensor* x) {
    int dim        = 1;
    ReduceParams r = {&dim, 1, true};
    Tensor* half   = uop_shrink(x, (int[]){0, 0}, (int[]){2, 4}, 2);
    Tensor* pair   = uop_shrink(x, (int[]){0, 4}, (int[]){2, 6}, 2);
    Tensor* six    = uop_shrink(x, (int[]){0, 1}, (int[]){2, 7}, 2);
    Tensor* row    = uop_shrink(x, (int[]){0, 0}, (int[]){1, 8}, 2);
    Tensor* heads  = uop_reshape_to(x, (int[]){1, 2, 2, 4}, 4);
    Tensor* mask   = typed(DTYPE_BOOL, (double[]){0, 1, 0, 0}, 2, 2);
    Tensor* out    = NULL;
    switch (which) {
    case 0:
        out = uop_softmax_lastdim(x);
        break;
    case 1:
        out = uop_log_softmax_lastdim(x);
        break;
    case 2:
        out = uop_layernorm(x, row, uop_neg(row), 1e-3f);
        break;
    case 3:
        out = uop_rmsnorm(x, row, 1e-3f);
        break;
    case 4:
        out = uop_sdpa(heads, uop_neg(heads), heads, mask, NULL, 0.5f);
        break;
    case 5:
        out = uop_gru_cell(six, uop_neg(six), pair);
        break;
    case 6:
        out = uop_lstm_cell(x, pair);
        break;
    case 7:
        out = uop_rnn_cell(half, uop_square(half));
        break;
    case 8:
        out = uop_mean(x, &r);
        break;
    case 9:
        out = uop_var(x, &r);
        break;
    case 10:
        out = uop_std(x, &r);
        break;
    default:
        out = uop_sdpa(heads, heads, heads, NULL, uop_shrink(x, (int[]){0, 0}, (int[]){2, 2}, 2),
                       0.5f);
        break;
    }
    return out ? uop_sum(uop_square(uop_add(out, uop_tanh(out))), &(ReduceParams){0}) : NULL;
}

/**
 * Evaluate fused_op_loss on given values.
 * @param which (int)
 * @param dtype (DType)
 * @param values (const double*) 16 values
 * @param grads (double*) receives the 16 input gradients unless NULL
 * @return (double) the loss, NaN on failure
 */
static double fused_op_value(int which, DType dtype, const double* values, double* grads) {
    Tensor* x        = typed(dtype, values, 2, 8);
    x->requires_grad = grads != NULL;
    Tensor* loss     = fused_op_loss(which, x);
    double value     = NAN;
    if (loss && grads) {
        tensor_pin(loss);
        cml_backward(loss, NULL, false, false);
        for (int i = 0; i < 16; i++)
            grads[i] = x->grad && tensor_ensure_executed(x->grad) == 0
                           ? cml_load_f64(x->grad->data, (size_t)i, x->grad->dtype)
                           : NAN;
    }
    if (loss && tensor_ensure_executed(loss) == 0 && loss->dtype == dtype)
        value = cml_load_f64(loss->data, 0, dtype);
    cml_reset_ir_context();
    tensor_free(x);
    return value;
}

/** Neural-network ops agree across float widths and keep float64 precision throughout. */
static int test_float64_nn_ops(void) {
    double values[16], wide[16], narrow[16];
    int bad = 0;
    for (int i = 0; i < 16; i++)
        values[i] = 0.13 * ((i * 7) % 16) - 0.9;
    for (int which = 0; which < 12; which++) {
        double loss64 = fused_op_value(which, DTYPE_FLOAT64, values, wide);
        double loss32 = fused_op_value(which, DTYPE_FLOAT32, values, narrow);
        bool ok       = fabs(loss64 - loss32) < 1e-4 * (1.0 + fabs(loss64));
        for (int i = 0; i < 16 && ok; i++) {
            double kept = values[i], h = 1e-5;
            values[i]   = kept + h;
            double up   = fused_op_value(which, DTYPE_FLOAT64, values, NULL);
            values[i]   = kept - h;
            double down = fused_op_value(which, DTYPE_FLOAT64, values, NULL);
            values[i]   = kept;
            ok          = fabs((up - down) / (2.0 * h) - wide[i]) < 1e-5 * (1.0 + fabs(wide[i])) &&
                 fabs(wide[i] - narrow[i]) < 1e-3 * (1.0 + fabs(wide[i]));
        }
        if (!ok) {
            printf("\n  op %d: float64 loss %.9g, float32 loss %.9g\n", which, loss64, loss32);
            bad++;
        }
    }
    double flat[16] = {0};
    fused_op_value(10, DTYPE_FLOAT32, flat, narrow);
    for (int i = 0; i < 16; i++)
        bad += narrow[i] != 0.0;
    return bad == 0;
}

/** An integer subtraction reaches the CPU as one node instead of a fill, a multiply and an add. */
static int test_integer_sub_stays_whole(void) {
    static const DType signed_ints[] = {DTYPE_INT8, DTYPE_INT16, DTYPE_INT32, DTYPE_INT64};
    for (int d = 0; d < 4; d++) {
        Tensor* a = typed(signed_ints[d], (double[]){-128, 127, 5}, 1, 3);
        Tensor* b = typed(signed_ints[d], (double[]){-128, 100, 7}, 1, 3);
        Tensor* t = uop_sub(a, b);
        if (!t || !t->ir_node || cml_ir_decompose(t->ir_context) != 0 || !t->ir_node ||
            t->ir_node->type != UOP_SUB || !HOLDS(t, signed_ints[d], 0, 27, -2))
            return 0;
    }
    return 1;
}

#define SWEEP 600

/** Casts, selects and minima match the element accessors, with blocks int32 cannot hold. */
static int test_blocks_match_elements(void) {
    static const DType types[] = {DTYPE_BOOL,   DTYPE_INT8,    DTYPE_UINT8,  DTYPE_INT16,
                                  DTYPE_UINT16, DTYPE_INT32,   DTYPE_UINT32, DTYPE_INT64,
                                  DTYPE_UINT64, DTYPE_FLOAT32, DTYPE_FLOAT64};
    static const double wide[] = {2147483647.0, -2147483648.0, 4294967296.0, 1e30, NAN, -INFINITY};
    double small[SWEEP], mixed[SWEEP];
    for (int i = 0; i < SWEEP; i++) {
        small[i] = (i * 37 % 251 - 125) * 0.5;
        mixed[i] = i > 300 && i % 9 == 0 ? wide[i / 9 % 6] : small[SWEEP - 1 - i];
    }
    for (int f = 0; f < 11; f++) {
        Tensor* x   = typed(types[f], small, 1, SWEEP);
        Tensor* y   = typed(types[f], mixed, 1, SWEEP);
        Tensor* min = uop_minimum(x, y);
        Tensor* mf  = uop_masked_fill(x, y, 3.0f);
        if (!min || !mf || tensor_ensure_executed(min) != 0 || tensor_ensure_executed(mf) != 0)
            return 0;
        for (size_t i = 0; i < SWEEP; i++) {
            double a = cml_load_f64(x->data, i, types[f]), b = cml_load_f64(y->data, i, types[f]);
            double low  = isnan(b) ? b : (a < b ? a : b);
            double got  = cml_load_f64(min->data, i, types[f]);
            double fill = types[f] == DTYPE_BOOL ? 1.0 : 3.0;
            bool same   = isnan(low) ? isnan(got) : got == low;
            if ((!same && types[f] != DTYPE_UINT64) ||
                cml_load_f64(mf->data, i, types[f]) != (b != 0.0 ? fill : a))
                return 0;
        }
        for (int k = 0; k < 11; k++) {
            Tensor* c = uop_cast(y, types[k]);
            char want[16], *got = c && tensor_ensure_executed(c) == 0 ? c->data : NULL;
            size_t esz    = cml_dtype_size(types[k]);
            bool int_pair = cml_dtype_is_int(types[f]) && cml_dtype_is_int(types[k]);
            for (size_t i = 0; got && i < SWEEP; i++) {
                if (int_pair)
                    cml_store_i64(want, 0, types[k], cml_load_i64(y->data, i, types[f]));
                else
                    cml_store_f64(want, 0, types[k], cml_load_f64(y->data, i, types[f]));
                if (memcmp(want, got + i * esz, esz) != 0)
                    got = NULL;
            }
            if (!got)
                return 0;
        }
    }
    return 1;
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
    TEST(float64_nn_ops);
    TEST(integer_sub_stays_whole);
    TEST(blocks_match_elements);
    cml_cleanup();
    return TEST_SUMMARY();
}
