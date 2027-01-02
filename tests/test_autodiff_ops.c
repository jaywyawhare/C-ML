#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cml.h"
#include "ops/ir/autodiff.h"
#include "ops/ir/decompose.h"
#include "ops/ir/internal.h"
#include "test_harness.h"

typedef Tensor* (*OpFn)(Tensor*);
static int g_rows = 1, g_cols = 6;
static float g_lo = 0.35f, g_hi = 0.95f;

/**
 * Build the test input, shaped [g_rows, g_cols] or [g_cols] when g_rows == 1.
 * @param xs (const float*)
 * @param n (int)
 * @return (Tensor*)
 */
static Tensor* make_test_input(const float* xs, int n) {
    int sh2[2] = {g_rows, g_cols};
    int sh1[1] = {g_cols};
    Tensor* x  = (g_rows > 1) ? tensor_zeros(sh2, 2, &cpu_f32) : tensor_zeros(sh1, 1, &cpu_f32);
    if (!x)
        return NULL;
    if ((int)x->numel != n) {
        printf("(input numel %zu != %d) ", x->numel, n);
        return NULL;
    }
    memcpy(tensor_data_ptr(x), xs, sizeof(float) * (size_t)n);
    return x;
}

static float forward_sum(OpFn op, const float* xs, int n) {
    cml_reset_ir_context();
    Tensor* x = make_test_input(xs, n);
    if (!x)
        return NAN;
    Tensor* y = op(x);
    if (!y) {
        cml_reset_ir_context();
        return NAN;
    }
    ReduceParams rp = {0};
    Tensor* s       = uop_sum(y, &rp);
    if (!s) {
        cml_reset_ir_context();
        return NAN;
    }
    tensor_ensure_executed(s);
    float v = ((float*)tensor_data_ptr(s))[0];
    cml_reset_ir_context();
    return v;
}

/**
 * Returns 1 when the analytic gradient matches a central difference.
 * @param op (OpFn)
 * @return (int)
 */
static int grad_matches(OpFn op) {
    const int n = g_rows * g_cols;
    float xs[64];
    for (int i = 0; i < n; i++)
        xs[i] = g_lo + (g_hi - g_lo) * (i + 0.5f) / n;

    cml_reset_ir_context();
    Tensor* x = make_test_input(xs, n);
    if (!x) {
        cml_reset_ir_context();
        return 0;
    }
    x->requires_grad = true;

    Tensor* y = op(x);
    if (!y) {
        cml_reset_ir_context();
        return 0;
    }
    ReduceParams rp = {0};
    Tensor* s       = uop_sum(y, &rp);
    if (!s) {
        cml_reset_ir_context();
        return 0;
    }
    tensor_backward(s, NULL, false, false);
    if (!x->grad) {
        cml_reset_ir_context();
        return 0;
    }

    float ana[64];
    memcpy(ana, (float*)tensor_data_ptr(x->grad), sizeof(float) * (size_t)n);
    cml_reset_ir_context();

    const float eps = 1e-3f;
    for (int i = 0; i < n; i++) {
        float num;
        CENTRAL_DIFF(num, xs[i], eps, forward_sum(op, xs, n));
        if (isnan(num))
            return 0;
        if (!grad_close(i, num, ana[i], 0.02f))
            return 0;
    }
    return 1;
}

/**
 * Ops needing extra arguments get a wrapper with the sizes this test uses.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
static Tensor* w_hard_tanh(Tensor* a) { return uop_hard_tanh(a); }
static Tensor* w_relu6(Tensor* a) { return uop_relu6(a); }
static Tensor* w_qgelu(Tensor* a) { return uop_quick_gelu(a); }
static Tensor* w_gelu(Tensor* a) { return uop_gelu(a); }
static Tensor* w_leaky_relu(Tensor* a) { return uop_leaky_relu(a, 0.01f); }
static Tensor* w_triu(Tensor* a) { return uop_triu(a, 0); }
static Tensor* w_tril(Tensor* a) { return uop_tril(a, 1); }
static Tensor* w_roll(Tensor* a) { return uop_roll(a, 1, 1); }
static Tensor* w_cumsum(Tensor* a) { return uop_cumsum(a, 1); }
static Tensor* w_cumprod(Tensor* a) { return uop_cumprod(a, 1); }
static Tensor* w_lcse(Tensor* a) { return uop_logcumsumexp(a, 1); }
/**
 * Slice every other row and column.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
static Tensor* w_slice_step(Tensor* a) {
    SliceParams p = {
        .start = (int[]){0, 0}, .end = (int[]){3, 3}, .step = (int[]){2, 2}, .num_dims = 2};
    return uop_slice(a, &p);
}
static Tensor* w_slice_offset_step(Tensor* a) {
    SliceParams p = {
        .start = (int[]){1, 1}, .end = (int[]){3, 3}, .step = (int[]){1, 2}, .num_dims = 2};
    return uop_slice(a, &p);
}
static Tensor* w_prod(Tensor* a) {
    ReduceParams p = {0};
    return uop_prod(a, &p);
}
static Tensor* w_lse(Tensor* a) {
    ReduceParams p = {0};
    return uop_logsumexp(a, &p);
}
static Tensor* w_trace(Tensor* a) { return uop_trace(a); }
static Tensor* w_flatten(Tensor* a) { return uop_flatten(a, 0, 1); }
static Tensor* w_tile(Tensor* a) {
    int r[2] = {2, 3};
    return uop_tile(a, r, 2);
}
static Tensor* w_ri1(Tensor* a) { return uop_repeat_interleave(a, 3, 1); }
static Tensor* w_ri0(Tensor* a) { return uop_repeat_interleave(a, 2, 0); }
static Tensor* w_diagonal(Tensor* a) { return uop_diagonal(a, 0, 0, 1); }
static Tensor* w_sort(Tensor* a) { return uop_sort(a, 1, false); }
static Tensor* w_sort_desc(Tensor* a) { return uop_sort(a, 1, true); }
static Tensor* w_topk(Tensor* a) {
    Tensor* i = NULL;
    return uop_topk(a, 2, 1, true, &i);
}

#define ELEMENTWISE(name, fn, lo, hi)                                                              \
    static int test_##name(void) {                                                                 \
        g_rows = 1;                                                                                \
        g_cols = 6;                                                                                \
        g_lo   = (lo);                                                                             \
        g_hi   = (hi);                                                                             \
        return grad_matches(fn);                                                                   \
    }
ELEMENTWISE(asin, uop_asin, -0.8f, 0.8f)
ELEMENTWISE(acos, uop_acos, -0.8f, 0.8f)
ELEMENTWISE(atan, uop_atan, -2.0f, 2.0f)
ELEMENTWISE(asinh, uop_asinh, -2.0f, 2.0f)
ELEMENTWISE(acosh, uop_acosh, 1.5f, 3.0f)
ELEMENTWISE(atanh, uop_atanh, -0.7f, 0.7f)
ELEMENTWISE(erf, uop_erf, -1.5f, 1.5f)
ELEMENTWISE(sinh, uop_sinh, -1.5f, 1.5f)
ELEMENTWISE(cosh, uop_cosh, -1.5f, 1.5f)
ELEMENTWISE(log2, uop_log2, 0.5f, 3.0f)
ELEMENTWISE(log10, uop_log10, 0.5f, 3.0f)
ELEMENTWISE(exp2, uop_exp2, -1.5f, 1.5f)
ELEMENTWISE(hard_sigmoid, uop_hard_sigmoid, -2.0f, 2.0f)
ELEMENTWISE(hard_tanh, w_hard_tanh, -0.8f, 0.8f)
ELEMENTWISE(relu6, w_relu6, 0.5f, 5.0f)
ELEMENTWISE(quick_gelu, w_qgelu, -1.5f, 1.5f)
ELEMENTWISE(gelu, w_gelu, -1.5f, 1.5f)
ELEMENTWISE(leaky_relu, w_leaky_relu, -1.5f, 1.5f)
ELEMENTWISE(softplus, uop_softplus, -1.5f, 1.5f)
ELEMENTWISE(softsign, uop_softsign, -1.5f, 1.5f)
ELEMENTWISE(logsigmoid, uop_logsigmoid, -1.5f, 1.5f)

#define MATRIX(name, fn)                                                                           \
    static int test_##name(void) {                                                                 \
        g_rows = 3;                                                                                \
        g_cols = 3;                                                                                \
        g_lo   = 0.35f;                                                                            \
        g_hi   = 0.95f;                                                                            \
        return grad_matches(fn);                                                                   \
    }
MATRIX(triu, w_triu)
MATRIX(tril, w_tril)
MATRIX(roll, w_roll)
MATRIX(flatten, w_flatten)
MATRIX(cumsum, w_cumsum)
MATRIX(cumprod, w_cumprod)
MATRIX(logcumsumexp, w_lcse)
MATRIX(prod, w_prod)
MATRIX(logsumexp, w_lse)
MATRIX(trace, w_trace)
MATRIX(tile, w_tile)
MATRIX(repeat_interleave_dim1, w_ri1)
MATRIX(repeat_interleave_dim0, w_ri0)
MATRIX(diagonal, w_diagonal)
MATRIX(sort, w_sort)
MATRIX(sort_descending, w_sort_desc)
MATRIX(topk, w_topk)
MATRIX(slice_step, w_slice_step)
MATRIX(slice_offset_step, w_slice_offset_step)

/**
 * Check that an op with zero derivative propagates zero gradients instead of none.
 * @param op (OpFn)
 * @return (int)
 */
static int zero_grad_op(OpFn op) {
    cml_reset_ir_context();
    int sh[1] = {6};
    Tensor* x = tensor_rand(sh, 1, &cpu_f32);
    if (!x)
        return 0;
    x->requires_grad = true;
    Tensor* y        = op(x);
    if (!y) {
        cml_reset_ir_context();
        return 0;
    }
    ReduceParams rp = {0};
    tensor_backward(uop_sum(y, &rp), NULL, false, false);
    int ok = x->grad != NULL;
    if (ok) {
        float* g = (float*)tensor_data_ptr(x->grad);
        for (size_t i = 0; i < x->numel && ok; i++)
            if (g[i] != 0.0f)
                ok = 0;
    }
    cml_reset_ir_context();
    return ok;
}
static int test_floor_zero_grad(void) { return zero_grad_op(uop_floor); }
static int test_ceil_zero_grad(void) { return zero_grad_op(uop_ceil); }
static int test_round_zero_grad(void) { return zero_grad_op(uop_round); }
static int test_sign_zero_grad(void) { return zero_grad_op(uop_sign); }

/**
 * Check that a multi-axis reduce reduces every requested axis, in both shape and values.
 * @return (int)
 */
static int test_reduce_multi_axis(void) {
    cml_reset_ir_context();
    int sh[3] = {2, 2, 2};
    Tensor* a = tensor_zeros(sh, 3, &cpu_f32);
    if (!a)
        return 0;
    float v[8];
    for (int i = 0; i < 8; i++)
        v[i] = (float)(i + 1);
    memcpy(tensor_data_ptr(a), v, sizeof v);
    int dims[2]    = {0, 2};
    ReduceParams p = {dims, 2, false};
    Tensor* r      = uop_sum(a, &p);
    if (!r) {
        cml_reset_ir_context();
        return 0;
    }
    tensor_ensure_executed(r);
    float* o = (float*)tensor_data_ptr(r);
    int ok   = r->numel == 2 && o && o[0] == 14.0f && o[1] == 22.0f;
    cml_reset_ir_context();
    return ok;
}

/**
 * top-k over a chosen axis returns the right values and indices in every lane.
 * @return (int)
 */
static int test_topk_values_and_indices(void) {
    cml_reset_ir_context();
    int sh[2] = {2, 3};
    Tensor* a = tensor_zeros(sh, 2, &cpu_f32);
    if (!a)
        return 0;
    float v[6] = {3, 1, 2, 9, 7, 8};
    memcpy(tensor_data_ptr(a), v, sizeof v);
    Tensor* idx  = NULL;
    Tensor* vals = uop_topk(a, 2, 1, true, &idx);
    if (!vals || !idx) {
        cml_reset_ir_context();
        return 0;
    }
    tensor_ensure_executed(vals);
    tensor_ensure_executed(idx);
    float* vd = (float*)tensor_data_ptr(vals);
    float* id = (float*)tensor_data_ptr(idx);
    int ok    = vd && id && vd[0] == 3 && vd[1] == 2 && vd[2] == 9 && vd[3] == 8 && id[0] == 0 &&
             id[1] == 2 && id[2] == 0 && id[3] == 2;
    cml_reset_ir_context();
    return ok;
}

/**
 * Check backward through a rank-increasing reshape followed by an axis reduce.
 * @param rank (int)
 * @param axis (int)
 * @return (int)
 */
static int reshape_then_reduce_backward(int rank, int axis) {
    cml_reset_ir_context();
    int sh[2] = {3, 9};
    Tensor* a = tensor_rand(sh, 2, &cpu_f32);
    if (!a)
        return 0;
    a->requires_grad = true;

    int v3[3] = {3, 3, 3}, v4[4] = {3, 3, 3, 1};
    Tensor* r = rank == 3 ? uop_reshape_to(a, v3, 3) : uop_reshape_to(a, v4, 4);
    if (!r) {
        cml_reset_ir_context();
        return 0;
    }

    int d[1]       = {axis};
    ReduceParams p = {d, 1, false};
    Tensor* s      = uop_sum(r, &p);
    if (!s) {
        cml_reset_ir_context();
        return 0;
    }

    ReduceParams rp = {0};
    Tensor* tot     = uop_sum(s, &rp);
    if (!tot) {
        cml_reset_ir_context();
        return 0;
    }
    tensor_backward(tot, NULL, false, false);

    int ok = a->grad != NULL;
    if (ok) {
        float* g = (float*)tensor_data_ptr(a->grad);
        for (size_t i = 0; i < a->numel && ok; i++)
            if (fabsf(g[i] - 1.0f) > 1e-4f)
                ok = 0;
    }
    cml_reset_ir_context();
    return ok;
}
static int test_reshape3_reduce_axis0(void) { return reshape_then_reduce_backward(3, 0); }
static int test_reshape3_reduce_axis1(void) { return reshape_then_reduce_backward(3, 1); }
static int test_reshape3_reduce_axis2(void) { return reshape_then_reduce_backward(3, 2); }
static int test_reshape4_reduce_axis0(void) { return reshape_then_reduce_backward(4, 0); }
static int test_reshape4_reduce_axis2(void) { return reshape_then_reduce_backward(4, 2); }

/**
 * Check that GATHER's SCATTER_ADD gradient takes the data operand's dtype and correct values.
 * @return (int)
 */
static int test_gather_grad_dtype_and_value(void) {
    cml_reset_ir_context();
    int wsh[2] = {4, 2};
    Tensor* w  = tensor_zeros(wsh, 2, &cpu_f32);
    if (!w)
        return 0;
    float wv[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    memcpy(tensor_data_ptr(w), wv, sizeof wv);
    w->requires_grad = true;

    TensorConfig icfg = {
        .dtype = DTYPE_INT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int ish[1]  = {3};
    Tensor* idx = tensor_zeros(ish, 1, &icfg);
    if (!idx) {
        cml_reset_ir_context();
        return 0;
    }
    int32_t iv[3] = {0, 2, 2};
    memcpy(tensor_data_ptr(idx), iv, sizeof iv);

    Tensor* g = uop_gather(w, idx, 0);
    if (!g || g->dtype != DTYPE_FLOAT32) {
        cml_reset_ir_context();
        return 0;
    }

    ReduceParams rp = {0};
    Tensor* tot     = uop_sum(g, &rp);
    if (!tot) {
        cml_reset_ir_context();
        return 0;
    }
    tensor_backward(tot, NULL, false, false);

    int ok = w->grad != NULL && w->grad->dtype == DTYPE_FLOAT32;
    if (ok) {
        float expect[8] = {1, 1, 0, 0, 2, 2, 0, 0};
        float* gd       = (float*)tensor_data_ptr(w->grad);
        for (size_t i = 0; i < 8 && ok; i++)
            if (fabsf(gd[i] - expect[i]) > 1e-4f)
                ok = 0;
    }
    cml_reset_ir_context();
    return ok;
}

/**
 * Check that masked_select routes output gradient k to the k-th set position, zero elsewhere.
 * @return (int)
 */
static int test_masked_select_grad(void) {
    cml_reset_ir_context();

    int sh[1]    = {6};
    Tensor* x    = tensor_zeros(sh, 1, &cpu_f32);
    Tensor* mask = tensor_zeros(sh, 1, &cpu_f32);
    if (!x || !mask) {
        cml_reset_ir_context();
        return 0;
    }

    float xv[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float mv[6] = {0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    memcpy(tensor_data_ptr(x), xv, sizeof xv);
    memcpy(tensor_data_ptr(mask), mv, sizeof mv);
    x->requires_grad = true;

    Tensor* sel = uop_masked_select(x, mask);
    if (!sel) {
        cml_reset_ir_context();
        return 0;
    }
    ReduceParams rp = {0};
    Tensor* s       = uop_sum(sel, &rp);
    if (!s) {
        cml_reset_ir_context();
        return 0;
    }
    tensor_backward(s, NULL, false, false);

    int ok = x->grad != NULL;
    if (ok) {
        tensor_ensure_executed(x->grad);
        const float* g = (const float*)tensor_data_ptr(x->grad);
        ok             = g != NULL;
        for (int i = 0; i < 6 && ok; i++) {
            float want = mv[i];
            if (fabsf(g[i] - want) > 1e-5f) {
                printf("(grad[%d]=%g want %g) ", i, (double)g[i], (double)want);
                ok = 0;
            }
        }
    }

    cml_reset_ir_context();
    return ok;
}

/**
 * Count nodes in @p ir that read tensor @p t.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (int)
 */
static int count_readers(CMLGraph_t ir, Tensor* t) {
    int n = 0;
    for (struct IRNode* p = ir->head; p; p = p->next)
        for (int i = 0; p->inputs && i < p->num_inputs; i++)
            n += p->inputs[i] == t;
    return n;
}

/**
 * Differentiate sum(x * exp(sin(d))) with respect to x.
 * @param d_requires_grad (bool)
 * @param new_x_readers (int*) - receives how many backward nodes read x
 * @param gx (float*) - receives the 6 gradient values of x
 * @return (int)
 */
static int mixed_branch_backward(bool d_requires_grad, int* new_x_readers, float* gx) {
    cml_reset_ir_context();
    int sh[1]   = {6};
    float xv[6] = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};
    float dv[6] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    Tensor* x   = tensor_zeros(sh, 1, &cpu_f32);
    Tensor* d   = tensor_zeros(sh, 1, &cpu_f32);
    if (!x || !d) {
        cml_reset_ir_context();
        return 0;
    }
    memcpy(tensor_data_ptr(x), xv, sizeof xv);
    memcpy(tensor_data_ptr(d), dv, sizeof dv);
    x->requires_grad = true;
    d->requires_grad = d_requires_grad;

    ReduceParams rp = {0};
    Tensor* s       = uop_sum(uop_mul(x, uop_exp(uop_sin(d))), &rp);
    CMLGraph_t ir   = cml_ir_get_or_create_context();
    int ok          = s && s->ir_node && ir && cml_ir_decompose(ir) == 0;
    int before      = ok ? count_readers(ir, x) : 0;
    ok              = ok && cml_ir_grad(ir, s->ir_node, NULL, false) == 0 && x->grad;
    *new_x_readers  = ok ? count_readers(ir, x) - before : -1;
    if (ok) {
        tensor_ensure_executed(x->grad);
        const float* g = (const float*)tensor_data_ptr(x->grad);
        ok             = g != NULL;
        for (int i = 0; ok && i < 6; i++)
            gx[i] = g[i];
    }
    cml_reset_ir_context();
    return ok;
}

/**
 * Backward adds no gradient nodes for a branch without requires_grad and keeps x's gradient.
 * @return (int)
 */
static int test_backward_prunes_no_grad_branch(void) {
    int readers_off = -1, readers_on = -1;
    float g_off[6], g_on[6];
    int ok = mixed_branch_backward(false, &readers_off, g_off) &&
             mixed_branch_backward(true, &readers_on, g_on);
    ok &= readers_off == 0 && readers_on > 0;
    float dv[6] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    for (int i = 0; ok && i < 6; i++)
        ok &= fabsf(g_off[i] - expf(sinf(dv[i]))) < 1e-4f && fabsf(g_off[i] - g_on[i]) < 1e-6f;
    return ok;
}

static int test_overlapping_maxpool_grad(void) {
    cml_reset_ir_context();
    int sh[4] = {1, 1, 7, 9};
    Tensor* x = tensor_zeros(sh, 4, &cpu_f32);
    float* xv = (float*)tensor_data_ptr(x);
    for (int i = 0; i < 63; i++)
        xv[i] = (float)((i * 37) % 63);
    x->requires_grad = true;

    Pool2DParams p  = {.kernel_size = {3, 5}, .stride = {1, 2}, .padding = {1, 2}};
    ReduceParams rp = {0};
    tensor_backward(uop_sum(uop_maxpool2d(x, &p), &rp), NULL, false, false);
    tensor_ensure_executed(x->grad);

    float want[63] = {0};
    for (int oh = 0; oh < 7; oh++)
        for (int ow = 0; ow < 5; ow++) {
            int best = -1;
            for (int i = oh - 1; i <= oh + 1; i++)
                for (int j = ow * 2 - 2; j <= ow * 2 + 2; j++)
                    if (i >= 0 && i < 7 && j >= 0 && j < 9 &&
                        (best < 0 || xv[i * 9 + j] > xv[best]))
                        best = i * 9 + j;
            want[best] += 1.0f;
        }
    int ok = tensor_matches(x->grad, want, 63, 1e-6f);
    cml_reset_ir_context();
    return ok;
}

static int test_maxpool_nan_outside_windows(void) {
    cml_reset_ir_context();
    int sh[4] = {1, 1, 3, 6};
    Tensor* x = tensor_zeros(sh, 4, &cpu_f32);
    float* xv = (float*)tensor_data_ptr(x);
    for (int i = 0; i < 18; i++)
        xv[i] = i % 6 == 5 ? NAN : (float)i;
    x->requires_grad = true;

    Pool2DParams p[2] = {{.kernel_size = {3, 3}, .stride = {1, 2}},
                         {.kernel_size = {3, 1}, .stride = {1, 3}}};
    float want[2][18] = {{[14] = 1.0f, [16] = 1.0f}, {[12] = 1.0f, [15] = 1.0f}};
    ReduceParams rp   = {0};
    int ok            = 1;
    for (int k = 0; k < 2 && ok; k++) {
        if (x->grad)
            tensor_zero_grad(x);
        tensor_backward(uop_sum(uop_maxpool2d(x, &p[k]), &rp), NULL, false, false);
        tensor_ensure_executed(x->grad);
        ok = tensor_matches(x->grad, want[k], 18, 1e-6f);
    }
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    cml_init();
    printf("=== per-op autodiff ===\n");

    TEST(asin);
    TEST(acos);
    TEST(atan);
    TEST(asinh);
    TEST(acosh);
    TEST(atanh);
    TEST(erf);
    TEST(sinh);
    TEST(cosh);
    TEST(log2);
    TEST(log10);
    TEST(exp2);
    TEST(hard_sigmoid);
    TEST(hard_tanh);
    TEST(relu6);
    TEST(quick_gelu);
    TEST(gelu);
    TEST(leaky_relu);
    TEST(softplus);
    TEST(softsign);
    TEST(logsigmoid);

    TEST(triu);
    TEST(tril);
    TEST(roll);
    TEST(flatten);
    TEST(cumsum);
    TEST(cumprod);
    TEST(logcumsumexp);
    TEST(prod);
    TEST(logsumexp);
    TEST(trace);
    TEST(tile);
    TEST(repeat_interleave_dim1);
    TEST(repeat_interleave_dim0);
    TEST(diagonal);
    TEST(sort);
    TEST(sort_descending);
    TEST(topk);
    TEST(slice_step);
    TEST(slice_offset_step);

    TEST(floor_zero_grad);
    TEST(ceil_zero_grad);
    TEST(round_zero_grad);
    TEST(sign_zero_grad);

    TEST(reshape3_reduce_axis0);
    TEST(reshape3_reduce_axis1);
    TEST(reshape3_reduce_axis2);
    TEST(reshape4_reduce_axis0);
    TEST(reshape4_reduce_axis2);

    TEST(reduce_multi_axis);
    TEST(topk_values_and_indices);
    TEST(gather_grad_dtype_and_value);
    TEST(masked_select_grad);
    TEST(overlapping_maxpool_grad);
    TEST(maxpool_nan_outside_windows);
    TEST(backward_prunes_no_grad_branch);

    cml_cleanup();
    return TEST_SUMMARY();
}
