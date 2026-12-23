#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "ops/uops.h"
#include "test_harness.h"

#define MAX_N 256

typedef Tensor* (*SweepFn)(Tensor* x);

typedef struct {
    const char* name;
    SweepFn fn;
    int ndim;
    int shape[4];
} SweepCase;

static const TensorConfig cpu = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Loss sum(f(x) * w) with fixed pseudo-random weights; optionally the gradient of x.
 * @param c (const SweepCase*)
 * @param v (const float*)
 * @param grad (float*) NULL to skip the backward pass
 * @param loss (double*)
 * @return (int)
 */
static int sweep_eval(const SweepCase* c, const float* v, float* grad, double* loss) {
    Tensor* x        = tensor_from_data(v, (int*)c->shape, c->ndim, &cpu);
    x->requires_grad = grad != NULL;
    Tensor* y        = c->fn(x);
    int ok           = y && y->numel > 0 && y->numel <= 4 * MAX_N;
    static float wv[4 * MAX_N];
    for (size_t i = 0; ok && i < y->numel; i++)
        wv[i] = 0.25f + (float)((i * 37 + 11) % 29) / 16.0f;
    Tensor* w        = ok ? tensor_from_data(wv, y->shape, y->ndim, &cpu) : NULL;
    ReduceParams all = {0};
    Tensor* l        = w ? uop_sum(uop_mul(y, w), &all) : NULL;
    ok               = l != NULL;
    if (ok && grad)
        cml_backward(l, NULL, false, false);
    if (ok && !grad) {
        ok = tensor_ensure_executed(y) == 0 && y->data;
        for (size_t i = 0; ok && i < y->numel; i++)
            *loss += (double)tensor_get_float(y, i) * wv[i];
    }
    if (ok && grad) {
        ok = x->grad && x->grad->numel == x->numel && tensor_ensure_executed(x->grad) == 0;
        for (int d = 0; ok && d < c->ndim; d++)
            ok = x->grad->ndim == c->ndim && x->grad->shape[d] == c->shape[d];
        for (size_t i = 0; ok && i < x->numel; i++)
            grad[i] = tensor_get_float(x->grad, i);
    }
    tensor_free(w);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * Compare backprop with central differences at well-separated, non-tied inputs.
 * @param c (const SweepCase*)
 * @return (int)
 */
static int sweep_case(const SweepCase* c) {
    float v[MAX_N] = {0}, g[MAX_N] = {0};
    int n = 1;
    for (int d = 0; d < c->ndim; d++)
        n *= c->shape[d];
    int step = 7;
    while (n % step == 0)
        step += 2;
    for (int i = 0; i < n; i++)
        v[i] = 0.3f + 2.0f * (float)((i * step) % n) / (float)n;
    if (!sweep_eval(c, v, g, NULL)) {
        printf("  %-28s no gradient or wrong shape\n", c->name);
        return 0;
    }
    const float h = 1.0f / 512.0f;
    for (int i = 0; i < n; i++) {
        double lp = 0.0, lm = 0.0;
        float keep = v[i];
        v[i]       = keep + h;
        int ok     = sweep_eval(c, v, NULL, &lp);
        v[i]       = keep - h;
        ok         = ok && sweep_eval(c, v, NULL, &lm);
        v[i]       = keep;
        double fd  = (lp - lm) / (2.0 * (double)h);
        if (!ok || fabs(fd - (double)g[i]) > 0.02 * (1.0 + fabs(fd))) {
            printf("  %-28s [%d]: backprop %.4f, finite difference %.4f\n", c->name, i,
                   (double)g[i], fd);
            return 0;
        }
    }
    return 1;
}

/**
 * Index tensor of int32 values.
 * @param v (const int*)
 * @param shape (int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* index_of(const int* v, int* shape, int ndim) {
    size_t n = 1;
    for (int d = 0; d < ndim; d++)
        n *= (size_t)shape[d];
    return uop_const(v, n * sizeof(int), shape, ndim, DTYPE_INT32, DEVICE_CPU);
}

/**
 * Constant shaped like x, valued 0.5 + (i mod 5) / 4.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* other(Tensor* x) {
    float v[MAX_N] = {0};
    for (size_t i = 0; i < x->numel; i++)
        v[i] = 0.5f + (float)(i % 5) / 4.0f;
    return uop_const(v, x->numel * sizeof(float), x->shape, x->ndim, DTYPE_FLOAT32, DEVICE_CPU);
}

/** @brief Constant 0/1 mask shaped like x. */
static Tensor* mask_of(Tensor* x) {
    float v[MAX_N] = {0};
    for (size_t i = 0; i < x->numel; i++)
        v[i] = i % 3 == 1 ? 1.0f : 0.0f;
    return uop_const(v, x->numel * sizeof(float), x->shape, x->ndim, DTYPE_FLOAT32, DEVICE_CPU);
}

#define F(name, expr)                                                                              \
    static Tensor* op_##name(Tensor* x) { return expr; }
#define RP(...) (&(ReduceParams){(int[]){__VA_ARGS__}, sizeof((int[]){__VA_ARGS__}) / 4, false})

F(diagonal, uop_diagonal(x, 0, 0, 1))
F(diagonal_up, uop_diagonal(x, 1, 0, 1))
F(diagonal_down, uop_diagonal(x, -1, 0, 1))
F(diagonal_swap, uop_diagonal(x, 1, 1, 0))
F(diagonal_last, uop_diagonal(x, 0, -2, -1))
F(diagonal_outer, uop_diagonal(x, -1, 0, 2))
F(diag, uop_diag(x, 0))
F(diag_up, uop_diag(x, 1))
F(diag_down, uop_diag(x, -2))
F(pad_const, uop_pad(x, (int[]){1, 2, 0, 1}, 2, 3.0f))
F(pad_crop, uop_pad(x, (int[]){-1, 2, 1, -1}, 2, 3.0f))
F(pad_reflect, uop_pad_reflect(x, (int[]){1, 2, 2, 1}, 2))
F(pad_replicate, uop_pad_replicate(x, (int[]){1, 2, 3, 0}, 2))
F(sort0, uop_sort(x, 0, false))
F(sort1, uop_sort(x, 1, true))
F(sort2, uop_sort(x, -1, false))
F(topk0, uop_topk(x, 2, 0, true, NULL))
F(topk1, uop_topk(x, 2, 1, false, NULL))
F(roll0, uop_roll(x, 1, 0))
F(roll1, uop_roll(x, -2, 1))
F(flip0, uop_flip(x, 0))
F(flip1, uop_flip(x, 1))
F(triu, uop_triu(x, 1))
F(tril, uop_tril(x, -1))
F(cumsum0, uop_cumsum(x, 0))
F(cumsum1, uop_cumsum(x, 1))
F(cumprod0, uop_cumprod(x, 0))
F(cumprod1, uop_cumprod(x, 1))
F(cummax0, uop_cummax(x, 0))
F(cummax1, uop_cummax(x, 1))
F(cummin0, uop_cummin(x, 0))
F(logcumsumexp0, uop_logcumsumexp(x, 0))
F(logcumsumexp1, uop_logcumsumexp(x, 1))
F(tile, uop_tile(x, (int[]){2, 3}, 2))
F(repeat0, uop_repeat_interleave(x, 2, 0))
F(repeat1, uop_repeat_interleave(x, 3, 1))
F(trace, uop_trace(x))
F(prod0, uop_prod(x, RP(0)))
F(prod1, uop_prod(x, RP(1)))
F(prod02, uop_prod(x, RP(0, 2)))
F(max0, uop_max_reduce(x, RP(0)))
F(max1, uop_max_reduce(x, RP(1)))
F(min0, uop_min_reduce(x, RP(0)))
F(min1, uop_min_reduce(x, RP(1)))
F(mean02, uop_mean(x, RP(0, 2)))
F(var0, uop_var(x, RP(0)))
F(var1, uop_var(x, RP(1)))
F(std0, uop_std(x, RP(0)))
F(std1, uop_std(x, RP(1)))
F(lse0, uop_logsumexp(x, RP(0)))
F(lse1, uop_logsumexp(x, RP(1)))
F(softmax0, uop_softmax(x, 0))
F(softmax1, uop_softmax(x, 1))
F(gather0, uop_gather(x, index_of((int[]){2, 0, 2}, (int[]){3}, 1), 0))
F(gather1, uop_gather(x, index_of((int[]){1, 0, 2}, (int[]){3}, 1), -1))
F(gather_mid, uop_gather(x, index_of((int[]){1, 0, 3}, (int[]){3}, 1), 1))
F(trunc, uop_add(x, uop_trunc(x)))
F(slice, uop_slice(x, &(SliceParams){(int[]){1, 0}, (int[]){3, 4}, (int[]){1, 2}, 2}))
F(shrink, uop_shrink(x, (int[]){1, 0}, (int[]){3, 3}, 2))
F(unfold, uop_unfold(x, 3, 1))
F(unfold_stride, uop_unfold(x, 2, 2))
F(cat0, uop_cat((Tensor*[]){x, other(x), x}, 3, 0))
F(cat1, uop_cat((Tensor*[]){other(x), x, x}, 3, 1))
F(stack1, uop_stack((Tensor*[]){x, other(x), x}, 3, 1))
F(permute, uop_permute(x, &(PermuteParams){(int[]){2, 0, 1}, 3}))
F(masked_fill, uop_masked_fill(x, mask_of(x), 2.0f))
F(masked_select, uop_masked_select(x, mask_of(x)))
F(where, uop_where(&(WhereParams){mask_of(x), x, uop_square(x)}))
F(maximum, uop_max(x, other(x)))
F(minimum, uop_minimum(uop_square(x), other(x)))
F(pow, uop_pow(x, other(x)))
F(pow_exp, uop_pow(other(x), x))
F(div, uop_div(other(x), x))
F(lerp, uop_lerp(x, other(x), uop_fill(x->shape, x->ndim, 0.3f)))
F(mod, uop_mod(uop_mul(x, x), other(x)))
F(logaddexp, uop_logaddexp(x, other(x)))
F(copysign, uop_copysign(x, uop_neg(other(x))))
F(clamp, uop_clamp(x, 0.77f, 1.71f))
F(celu, uop_celu(x, 1.3f))
F(elu, uop_elu(uop_sub(x, other(x)), 0.7f))
F(selu, uop_selu(uop_sub(x, other(x))))
F(mish, uop_mish(x))
F(silu, uop_silu(x))
F(hardswish, uop_hardswish(x))
F(erfc, uop_erfc(x))
F(rsqrt, uop_rsqrt(x))
F(flatten, uop_flatten(x, 0, 1))
F(square, uop_square(x))
F(tan, uop_tan(uop_mul(x, uop_fill(x->shape, x->ndim, 0.5f))))
F(matmul_t, uop_matmul(x, uop_permute(x, &(PermuteParams){(int[]){1, 0}, 2})))

/** @brief Scatter x into a constant base with a per-element index. */
static Tensor* op_scatter_src(Tensor* x) {
    int idx[12] = {2, 0, 1, 1, 0, 2, 2, 0, 1, 1, 0, 2};
    return uop_scatter(other(x), 1, index_of(idx, x->shape, 2), x);
}

/** @brief Scatter-add x by a per-element index along axis 0. */
static Tensor* op_scatter_add_elem(Tensor* x) {
    int idx[12] = {2, 0, 1, 1, 4, 2, 2, 0, 1, 1, 0, 3};
    return uop_scatter_add(index_of(idx, x->shape, 2), x, 0, 5);
}

/** @brief Scatter-add rows of x by a 1-D index. */
static Tensor* op_scatter_add_rows(Tensor* x) {
    return uop_scatter_add(index_of((int[]){1, 0, 1, 3}, (int[]){4}, 1), x, 0, 5);
}

/** @brief Scatter a constant over x. */
static Tensor* op_scatter_base(Tensor* x) {
    int idx[12] = {2, 0, 2, 0, 1, 1, 1, 0, 2, 1, 0, 0};
    return uop_scatter(x, 0, index_of(idx, x->shape, 2), other(x));
}

#define C2(name, a, b)                                                                             \
    {                                                                                              \
        #name, op_##name, 2, { a, b }                                                              \
    }
#define C3(name, a, b, c)                                                                          \
    {                                                                                              \
        #name, op_##name, 3, { a, b, c }                                                           \
    }

static const SweepCase k_cases[] = {
    C2(diagonal, 3, 3),
    C2(diagonal, 3, 5),
    C2(diagonal, 5, 3),
    C2(diagonal_up, 3, 5),
    C2(diagonal_up, 5, 3),
    C2(diagonal_down, 5, 3),
    C2(diagonal_down, 3, 5),
    C2(diagonal_swap, 3, 5),
    C3(diagonal, 3, 4, 2),
    C3(diagonal_last, 2, 3, 4),
    C3(diagonal_outer, 3, 2, 4),
    {"diag", op_diag, 1, {4}},
    {"diag_up", op_diag_up, 1, {4}},
    {"diag_down", op_diag_down, 1, {4}},
    C2(diag, 3, 5),
    C2(diag_up, 4, 3),
    C2(diag_down, 5, 2),
    C2(pad_const, 3, 4),
    C2(pad_crop, 3, 4),
    C2(pad_reflect, 3, 4),
    C2(pad_replicate, 3, 4),
    C2(sort0, 4, 3),
    C2(sort1, 3, 4),
    C3(sort0, 3, 2, 4),
    C3(sort1, 2, 4, 3),
    C3(sort2, 2, 3, 4),
    C2(topk0, 4, 3),
    C2(topk1, 3, 4),
    C3(topk0, 4, 2, 3),
    C3(topk1, 2, 4, 3),
    C2(roll0, 3, 4),
    C2(roll1, 3, 4),
    C2(flip0, 3, 4),
    C3(flip1, 2, 3, 2),
    C2(triu, 3, 4),
    C3(tril, 2, 4, 3),
    C2(cumsum0, 3, 4),
    C3(cumsum1, 2, 3, 4),
    C2(cumprod0, 3, 4),
    C3(cumprod1, 2, 3, 4),
    C2(cummax0, 4, 3),
    C3(cummax1, 2, 4, 3),
    C2(cummin0, 4, 3),
    C2(logcumsumexp0, 3, 4),
    C3(logcumsumexp1, 2, 3, 4),
    C2(tile, 2, 3),
    C2(repeat0, 3, 2),
    C3(repeat1, 2, 3, 2),
    C2(trace, 3, 5),
    C2(trace, 4, 4),
    C2(prod0, 3, 4),
    C2(prod1, 3, 4),
    C3(prod02, 2, 3, 2),
    C2(max0, 3, 4),
    C3(max1, 2, 3, 4),
    C2(min0, 3, 4),
    C3(min1, 2, 3, 4),
    C3(mean02, 2, 3, 4),
    C2(var0, 4, 3),
    C3(var1, 2, 4, 3),
    C2(std0, 4, 3),
    C3(std1, 2, 4, 3),
    C2(lse0, 3, 4),
    C3(lse1, 2, 3, 4),
    C2(softmax0, 3, 4),
    C3(softmax1, 2, 3, 4),
    C2(gather0, 3, 4),
    C2(gather1, 3, 4),
    C2(slice, 4, 5),
    C2(shrink, 4, 5),
    {"unfold", op_unfold, 1, {7}},
    C2(unfold, 2, 6),
    C3(unfold_stride, 2, 2, 7),
    C2(cat0, 2, 3),
    C2(cat1, 2, 3),
    C2(stack1, 2, 3),
    C3(permute, 2, 3, 4),
    C2(masked_fill, 3, 4),
    C2(masked_select, 3, 4),
    C2(where, 3, 4),
    C2(maximum, 3, 5),
    C2(minimum, 3, 5),
    C2(pow, 3, 4),
    C2(pow_exp, 3, 4),
    C2(div, 3, 4),
    C2(lerp, 3, 4),
    C2(mod, 3, 4),
    C2(logaddexp, 3, 4),
    C2(copysign, 3, 4),
    C2(clamp, 3, 4),
    C2(celu, 3, 4),
    C2(elu, 3, 4),
    C2(selu, 3, 4),
    C2(mish, 3, 4),
    C2(silu, 3, 4),
    C2(hardswish, 3, 4),
    C2(erfc, 3, 4),
    C2(rsqrt, 3, 4),
    C3(flatten, 2, 3, 2),
    C2(square, 3, 4),
    C2(tan, 3, 4),
    C2(matmul_t, 3, 4),
    C2(scatter_src, 4, 3),
    C2(scatter_base, 4, 3),
    C2(scatter_add_elem, 4, 3),
    C2(scatter_add_rows, 4, 3),
    C3(gather1, 3, 1, 4),
    C3(gather_mid, 3, 4, 2),
    C3(gather0, 3, 2, 2),
    C2(trunc, 3, 4),
};

/**
 * Every differentiable op's gradient equals its finite difference on awkward shapes and options.
 * @return (int)
 */
static int test_grad_sweep(void) {
    int bad = 0, n = (int)(sizeof(k_cases) / sizeof(k_cases[0]));
    printf("\n");
    for (int i = 0; i < n; i++)
        bad += !sweep_case(&k_cases[i]);
    printf("  %d / %d cases match\n", n - bad, n);
    return bad == 0;
}

int main(void) {
    cml_init();
    printf("=== Gradient sweep ===\n");
    TEST(grad_sweep);
    cml_cleanup();
    return TEST_SUMMARY();
}
