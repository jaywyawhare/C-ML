#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "ops/uops.h"
#include "tensor/tensor_manipulation.h"
#include "autograd/functional_transforms.h"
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

/**
 * One int32 class label per row of x (modulo its columns), or the constant @p fixed when nonzero.
 * @param x (Tensor*)
 * @param fixed (int)
 * @return (Tensor*)
 */
static Tensor* labels_of(Tensor* x, int fixed) {
    float v[MAX_N] = {0};
    int n          = x->shape[0];
    for (int i = 0; i < n; i++)
        v[i] = (float)(fixed ? fixed : (i * 2 + 1) % x->shape[1]);
    return uop_const(v, (size_t)n * sizeof(float), &n, 1, DTYPE_FLOAT32, DEVICE_CPU);
}

/** @brief x + 6 I, a well-conditioned matrix. */
static Tensor* dominant(Tensor* x) {
    Tensor* eye = uop_eye_op(x->shape[0], DTYPE_FLOAT32, DEVICE_CPU);
    int one     = 1;
    return uop_add(x, uop_mul(eye, uop_fill(&one, 1, 6.0f)));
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

static Module* g_mods[64];
static int g_num_mods = 0;

/**
 * Forward x through a module built once from a fixed seed.
 * @param slot (Module**)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* run_module(Module** slot, Tensor* x) {
    if (*slot && g_num_mods < 64 && (g_num_mods == 0 || g_mods[g_num_mods - 1] != *slot))
        g_mods[g_num_mods++] = *slot;
    return *slot ? module_forward(*slot, x) : NULL;
}

#define M(name, make)                                                                              \
    static Tensor* op_##name(Tensor* x) {                                                          \
        static Module* m = NULL;                                                                   \
        if (!m) {                                                                                  \
            cml_manual_seed(3);                                                                    \
            m = (Module*)(make);                                                                   \
        }                                                                                          \
        return run_module(&m, x);                                                                  \
    }
#define F32 DTYPE_FLOAT32, DEVICE_CPU

M(conv1d, nn_conv1d(2, 3, 3, 2, 1, 1, true, F32))
M(conv1d_dil, nn_conv1d(2, 3, 2, 1, 1, 2, true, F32))
M(conv2d, nn_conv2d(2, 3, 3, 1, 1, 1, true, F32))
M(conv2d_stride, nn_conv2d(2, 3, 3, 2, 1, 1, true, F32))
M(conv2d_dil, nn_conv2d(2, 2, 2, 1, 1, 2, true, F32))
M(conv2d_group, nn_conv2d_grouped(2, 4, 3, 1, 1, 1, 2, true, F32))
M(convt1d, nn_conv_transpose1d(2, 3, 3, 2, 1, 1, true, F32))
M(convt2d, nn_conv_transpose2d(2, 3, 3, 2, 1, 1, true, F32))
M(maxpool2d, nn_maxpool2d(2, 2, 0, 1, false))
M(maxpool2d_pad, nn_maxpool2d(3, 2, 1, 1, false))
M(maxpool2d_ceil, nn_maxpool2d(2, 2, 0, 1, true))
M(avgpool2d, nn_avgpool2d(2, 2, 0, false, true))
M(avgpool2d_pad, nn_avgpool2d(3, 2, 1, false, true))
M(avgpool2d_nopad, nn_avgpool2d(3, 2, 1, false, false))
M(avgpool2d_ceil, nn_avgpool2d(2, 2, 0, true, true))
M(maxpool1d, nn_maxpool1d(2, 2, 0, 1, false))
M(avgpool1d, nn_avgpool1d(2, 1, 0, false, true))
M(adaptive_avg, nn_adaptive_avgpool2d(2, 1))
M(adaptive_max, nn_adaptive_maxpool2d(2, 1))
M(convt3d, nn_conv_transpose3d(2, 2, 2, 2, 1, 1, true, F32))
M(maxpool2d_dil, nn_maxpool2d(2, 1, 1, 2, false))
M(maxpool2d_dil_ceil, nn_maxpool2d(3, 2, 1, 1, true))
M(avgpool2d_nopad_ceil, nn_avgpool2d(3, 2, 1, true, false))
M(maxpool1d_dil, nn_maxpool1d(2, 1, 0, 3, false))
M(maxpool3d_dil, nn_maxpool3d(2, 1, 0, 2, false))
M(avgpool3d, nn_avgpool3d(2, 1, 1, false, false))
M(adaptive_avg_odd, nn_adaptive_avgpool2d(3, 2))
M(adaptive_max_odd, nn_adaptive_maxpool2d(3, 2))
M(adaptive_avg1d, nn_adaptive_avgpool1d(3))
M(batchnorm1d, nn_batchnorm1d(3, 1e-5f, 0.1f, true, true, F32))
M(batchnorm2d, nn_batchnorm2d(2, 1e-5f, 0.1f, true, true, F32))
M(groupnorm, nn_groupnorm(2, 4, 1e-5f, true, F32))
M(instancenorm, nn_instancenorm2d(2, 1e-5f, true, F32))
M(layernorm, nn_layernorm(4, 1e-5f, true, F32))
M(layernorm2d, nn_layernorm2d(2, 1e-5f, true, F32))
M(rmsnorm, nn_rmsnorm(4, 1e-5f, F32))
M(prelu, nn_prelu(1, 0.25f, F32))
M(gelu_exact, nn_gelu(false))
M(gelu_tanh, nn_gelu(true))
M(log_softmax, nn_log_softmax(-1))
M(linear, nn_linear(4, 3, F32, true))
M(pixel_shuffle, nn_pixel_shuffle(2))
M(pixel_unshuffle, nn_pixel_unshuffle(2))
M(up_nearest, nn_upsample(2.0f, NULL, 0, UPSAMPLE_NEAREST, false))
M(up_bilinear, nn_upsample(1.5f, NULL, 0, UPSAMPLE_BILINEAR, false))
M(up_bilinear_ac, nn_upsample(2.0f, NULL, 0, UPSAMPLE_BILINEAR, true))
M(up_bicubic, nn_upsample(2.0f, NULL, 0, UPSAMPLE_BICUBIC, false))
M(encoder_layer, nn_transformer_encoder_layer(4, 2, 6, 0.0f, F32))

F(mse, cml_nn_mse_loss(x, other(x)))
F(mae, cml_nn_mae_loss(x, uop_neg(other(x))))
F(huber, cml_nn_huber_loss(uop_square(x), other(x), 1.0f))
F(bce, cml_nn_bce_loss(uop_sigmoid(x), mask_of(x)))
F(kl, cml_nn_kl_div_loss(uop_log(x), other(x)))
F(dice, cml_nn_dice_loss(uop_sigmoid(x), mask_of(x), 1e-3f))
F(focal, cml_nn_focal_loss(x, mask_of(x), 0.25f, 2.0f))
F(cosine_embed, cml_nn_cosine_embedding_loss(x, other(x), labels_of(x, -1), -2.0f))
F(triplet, cml_nn_triplet_margin_loss(x, uop_square(x), other(x), 5.0f))
F(ce, cml_nn_cross_entropy_loss(x, labels_of(x, 0)))
F(sparse_ce, cml_nn_sparse_cross_entropy_loss(x, labels_of(x, 0)))
F(nll, cml_nn_nll_loss(uop_neg(uop_square(x)), labels_of(x, 0)))

F(m_cdist, cml_cdist(x, uop_neg(x)))
F(m_outer, cml_outer(x, x))
F(m_dot, cml_dot(x, x))
F(m_kron, cml_kron(x, x))
F(m_cross, cml_cross(x, uop_square(x)))
F(m_diff, cml_diff(x, 1))
F(m_cov, cml_cov(x, true))
F(m_corrcoef, cml_corrcoef(x, true))
F(m_vander, cml_vander(x, 3, true))
F(m_zscore, cml_zscore(x))
F(m_std_scaler, cml_standard_scaler(x))
F(m_minmax, cml_minmax_scaler(x))
F(m_normalize_l2, cml_normalize_l2(x))
F(m_rolling_sum, cml_rolling_sum(x, 2))
F(m_rolling_mean, cml_rolling_mean(x, 2))
F(m_ewma, cml_ewma(x, 0.3f))
F(m_matpow, cml_matrix_power(x, 3))
F(m_expm, cml_expm(x))
F(m_inverse, cml_inverse(dominant(x)))
F(m_solve, cml_solve(dominant(x), x))
F(m_cholesky,
  cml_cholesky(dominant(cml_matmul(x, uop_permute(x, &(PermuteParams){(int[]){1, 0}, 2})))))
F(m_lgamma, cml_lgamma(x))
F(m_digamma, cml_digamma(x))
F(m_logit, cml_logit(uop_sigmoid(x)))
F(m_toeplitz, cml_toeplitz(x, x))
F(m_circulant, cml_circulant(x))
F(m_clip_norm, cml_clip_by_norm(x, 1.0f))
F(m_nan_to_num, cml_nan_to_num(x))
F(m_tile, cml_tile(x, 2))
F(m_polyval, cml_polyval(x, x))
F(m_convolve, cml_convolve1d(x, x, 0))
F(m_cummax, cml_cummax(x))
F(m_interp, cml_interpolate(x, (int[]){5, 6}, 2, INTERP_BILINEAR))
F(m_std, cml_std(x, 1, true, false))
F(m_var_biased, cml_var(x, 0, false, true))
F(m_repeat, cml_repeat(x, (int[]){2, 1}, 2))
F(m_squeeze, cml_squeeze(cml_unsqueeze(x, 1), 1))
F(m_concat, cml_concat((Tensor*[]){x, x}, 2, 1))
F(m_max, cml_max(x, -1, false))
F(m_wins, cml_winsorize(x, 0.1f, 0.1f))

/** @brief First n entries of a vector. */
static Tensor* num_head(Tensor* x, int n) { return uop_shrink(x, (int[]){0}, &n, 1); }

/**
 * Pick one factor of a decomposition, passing NULL through.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param c (Tensor*)
 * @param which (int)
 * @return (Tensor*)
 */
static Tensor* pick(Tensor* a, Tensor* b, Tensor* c, int which) {
    return which == 0 ? a : (which == 1 ? b : c);
}

/**
 * Factor of the QR (0-1), SVD (2-4), symmetric eigen (5-6) or PCA (7-9) decomposition of x.
 * @param x (Tensor*)
 * @param which (int)
 * @return (Tensor*)
 */
static Tensor* factor(Tensor* x, int which) {
    if (which < 2) {
        QRResult r = cml_qr(x);
        return pick(r.Q, r.R, NULL, which);
    }
    if (which < 5) {
        SVDResult r = cml_svd(x);
        return pick(r.U, r.S, r.Vt, which - 2);
    }
    if (which < 7) {
        EigResult r = cml_eigh(uop_add(x, uop_permute(x, &(PermuteParams){(int[]){1, 0}, 2})));
        return pick(r.values, r.vectors, NULL, which - 5);
    }
    PCAResult r = cml_pca(uop_mul(x, other(x)), 2);
    return pick(r.components, r.explained_variance_ratio, r.transformed, which - 7);
}

/**
 * Scatter-reduce with x as the base (into) or as the source.
 * @param x (Tensor*)
 * @param mode (ScatterReduceMode)
 * @param into (bool)
 * @return (Tensor*)
 */
static Tensor* scatter_red(Tensor* x, ScatterReduceMode mode, bool into) {
    int idx[12] = {2, 0, 2, 0, 1, 1, 1, 0, 2, 1, 0, 0};
    Tensor* i   = index_of(idx, x->shape, 2);
    return into ? tensor_scatter_reduce(x, 0, i, other(x), mode)
                : tensor_scatter_reduce(other(x), 0, i, x, mode);
}

/**
 * Symmetric positive-definite matrix built from x.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* spd(Tensor* x) {
    return dominant(cml_matmul(x, uop_permute(x, &(PermuteParams){(int[]){1, 0}, 2})));
}

/** @brief Dilated 3-D convolution of x with a kernel cut from x itself. */
static Tensor* conv3d_dil(Tensor* x) {
    Conv3DParams p = {.stride = {1, 1, 2}, .padding = {1, 0, 1}, .dilation = {2, 1, 2}};
    Tensor* w      = uop_shrink(x, (int[5]){0}, (int[]){1, 1, 2, 2, 2}, 5);
    return uop_conv3d(x, w, NULL, &p);
}

/** @brief Dilated transposed 2-D convolution of x with a kernel cut from x itself. */
static Tensor* convt2d_dil(Tensor* x) {
    ConvTranspose2DParams p = {
        .stride = {2, 3}, .padding = {1, 0}, .output_padding = {1, 2}, .dilation = {2, 3}};
    Tensor* w =
        uop_reshape_to(uop_shrink(x, (int[4]){0}, (int[]){1, 2, 2, 2}, 4), (int[]){2, 1, 2, 2}, 4);
    return uop_conv_transpose2d(x, w, NULL, &p);
}

F(vol_convt3d, op_convt3d(uop_reshape_to(x, (int[]){1, 2, 2, 2, 3}, 5)))
F(vol_maxpool3d, op_maxpool3d_dil(uop_reshape_to(x, (int[]){1, 1, 3, 4, 3}, 5)))
F(vol_avgpool3d, op_avgpool3d(uop_reshape_to(x, (int[]){1, 1, 3, 2, 3}, 5)))
F(vol_conv3d_dil, conv3d_dil(uop_reshape_to(x, (int[]){1, 1, 3, 4, 3}, 5)))
F(vol_convt2d_dil, convt2d_dil(uop_reshape_to(x, (int[]){1, 2, 2, 3}, 4)))
F(qr_q, factor(x, 0))
F(qr_r, factor(x, 1))
F(svd_u, factor(x, 2))
F(svd_s, factor(x, 3))
F(svd_vt, factor(x, 4))
F(eigh_w, factor(x, 5))
F(eigh_v, factor(x, 6))
F(pca_c, factor(x, 7))
F(pca_r, factor(x, 8))
F(pca_t, factor(x, 9))
F(pinv, cml_pinv(x))
F(lstsq_a, cml_lstsq(x, uop_square(x)))
F(lstsq_vec, cml_lstsq(uop_add(x, other(x)), cml_mean(uop_square(x), 1, false)))
F(polyfit, cml_polyfit(x, uop_square(uop_sin(x)), 2))
F(tri_lower, cml_solve_triangular(dominant(x), x, true))
F(tri_upper, cml_solve_triangular(dominant(x), x, false))
F(matpow_neg, cml_matrix_power(dominant(x), -2))
F(matpow_one, cml_matrix_power(x, 1))
F(expm_big, cml_expm(uop_mul(x, uop_fill(x->shape, 2, 1.3f))))
F(hankel, cml_hankel(x, uop_square(x)))
F(cummin, cml_cummin(x))
F(robust, cml_robust_scaler(x))
F(detrend0, cml_detrend(x, 0))
F(detrend1, cml_detrend(x, 1))
F(diff3, cml_diff(x, 3))
F(polyval_x, cml_polyval(uop_square(x), other(x)))
F(vander_dec, cml_vander(x, 5, false))
F(fft, cml_fft(x, 0))
F(ifft, cml_fft(x, 1))
F(fft2, cml_fft2(x, 0))
F(ifft2, cml_fft2(x, 1))
F(rfft, cml_rfft(x))
F(irfft_even, cml_irfft(x, 8))
F(irfft_odd, cml_irfft(x, 7))
F(conv_same, cml_convolve1d(x, uop_sin(x), 1))
F(conv_valid, cml_convolve1d(x, num_head(x, 3), 2))
F(correlate, cml_correlate1d(x, num_head(uop_square(x), 4), 1))
F(hilbert, cml_hilbert(x))
F(periodogram, cml_periodogram(x, 2.0f))
F(resample_up, cml_resample(x, 11))
F(resample_down, cml_resample(x, 6))
F(resample_down_odd, cml_resample(x, 5))
F(lfilter_x, cml_lfilter(num_head(other(x), 2), num_head(other(x), 3), x))
F(lfilter_b, cml_lfilter(x, num_head(other(x), 2), other(x)))
F(lfilter_a, cml_lfilter(num_head(other(x), 2), x, other(x)))
F(medfilt, cml_medfilt(x, 3))
F(savgol, cml_savgol_filter(x, 5, 2))
F(interp_x, cml_interp1d(x, cml_cumsum(uop_fill(x->shape, 1, 0.31f), 0), uop_sin(other(x))))
F(interp_xp, cml_interp1d(other(x), cml_cumsum(x, 0), uop_square(x)))
F(sred_sum_into, scatter_red(x, SCATTER_REDUCE_SUM, true))
F(sred_sum_src, scatter_red(x, SCATTER_REDUCE_SUM, false))
F(sred_prod_into, scatter_red(x, SCATTER_REDUCE_PROD, true))
F(sred_prod_src, scatter_red(x, SCATTER_REDUCE_PROD, false))
F(sred_mean_into, scatter_red(x, SCATTER_REDUCE_MEAN, true))
F(sred_mean_src, scatter_red(x, SCATTER_REDUCE_MEAN, false))
F(sred_amax_into, scatter_red(x, SCATTER_REDUCE_AMAX, true))
F(sred_amax_src, scatter_red(x, SCATTER_REDUCE_AMAX, false))
F(sred_amin_into, scatter_red(x, SCATTER_REDUCE_AMIN, true))
F(sred_amin_src, scatter_red(x, SCATTER_REDUCE_AMIN, false))
F(gamma_lp, cml_gamma_log_prob(x, uop_square(x), other(x)))
F(beta_ent, cml_beta_entropy(x, other(x)))
F(dirichlet_lp, cml_dirichlet_log_prob(x, uop_softmax(other(x), 1)))
F(categorical_ent, cml_categorical_entropy(x))
F(mvn_lp_cov, cml_mvn_log_prob(cml_mean(x, 0, false),
                               spd(uop_permute(x, &(PermuteParams){(int[]){1, 0}, 2})), other(x)))
F(mvn_ent, cml_mvn_entropy(spd(x)))
/**
 * Rotary embedding over x with positions starting at 2.
 * @param x (Tensor*)
 * @param dim (int) rotated width
 * @return (Tensor*)
 */
static Tensor* rope_of(Tensor* x, int dim) {
    CMLRoPEConfig cfg = {.dim = dim, .max_seq_len = 16, .base = 100.0f};
    return cml_rope_forward(x, 2, &cfg);
}

/**
 * Grouped-query attention, 4 heads over 2 key/value heads, differentiated in one operand.
 * @param x (Tensor*) [1, 3, 8] when it is the query, else [1, 3, 4]
 * @param role (int) 0 query, 1 key, 2 value
 * @return (Tensor*)
 */
static Tensor* gqa_of(Tensor* x, int role) {
    CMLGQAConfig cfg = {.num_heads       = 4,
                        .num_kv_heads    = 2,
                        .head_dim        = 2,
                        .causal          = true,
                        .window_size     = 2,
                        .num_sink_tokens = 1,
                        .use_alibi       = true};
    Tensor* q        = role == 0 ? x : other(uop_fill((int[]){1, 3, 8}, 3, 0.0f));
    Tensor* kv       = role == 0 ? other(uop_fill((int[]){1, 3, 4}, 3, 0.0f)) : other(x);
    return cml_gqa_forward(q, role == 1 ? x : kv, role == 2 ? x : kv, &cfg, NULL);
}

/** @brief Grid sample of a fixed 1x1x4x4 image at the points tanh(x) - 0.3. */
static Tensor* grid_at(Tensor* x, CMLGridPadMode pad, bool corners) {
    Tensor* img = other(uop_fill((int[]){1, 1, 4, 4}, 4, 0.0f));
    int one     = 1;
    return cml_grid_sample(img, uop_sub(uop_tanh(x), uop_fill(&one, 1, 0.3f)), CML_GRID_BILINEAR,
                           pad, corners);
}

/** @brief Grid sample of image x at 2x2 fixed points, some outside. */
static Tensor* grid_of(Tensor* x, CMLGridSampleMode mode, CMLGridPadMode pad) {
    static const float at[] = {-0.9f, -0.7f, 0.2f, 0.45f, 1.3f, 0.1f, 0.6f, -1.2f};
    int shape[]             = {1, 2, 2, 2};
    return cml_grid_sample(x, uop_const(at, sizeof(at), shape, 4, DTYPE_FLOAT32, DEVICE_CPU), mode,
                           pad, false);
}

/** @brief Elementwise gather of x along dim with repeated indices. */
static Tensor* gather_at(Tensor* x, int dim) {
    int v[MAX_N] = {0};
    for (size_t i = 0; i < x->numel; i++)
        v[i] = (int)(i * 2 + 1) % x->shape[dim];
    return tensor_gather(x, index_of(v, x->shape, x->ndim), dim);
}

/** @brief Dense 3x4 matrix from the 5 COO values x, two of which share a position. */
static Tensor* coo_dense(Tensor* x) {
    static const int at[] = {0, 1, 2, 3, 0, 1, 1, 0, 2, 2};
    int ishape[] = {5, 2}, dense[] = {3, 4};
    SparseCOOData coo = {index_of(at, ishape, 2), x, dense, 2, 5};
    return sparse_to_dense(&coo, NULL);
}

/** @brief CSR values x as a dense matrix (dim 2) or summed over dim. */
static Tensor* csr_dense(Tensor* x, int dim) {
    static const int row[] = {0, 2, 3, 5}, col[] = {0, 3, 1, 1, 2};
    int nr = 4, nc = 5;
    SparseCSRData csr = {index_of(row, &nr, 1), index_of(col, &nc, 1), x, 3, 4, 5};
    return dim == 2 ? sparse_csr_to_dense(&csr, NULL) : sparse_sum(&csr, dim, NULL);
}

static CMLMoELayer* g_moe = NULL;

/** @brief Top-2 of 3 experts over x [1, n, 3], or the routing probabilities. */
static Tensor* moe_of(Tensor* x, bool routing) {
    CMLMoEConfig cfg = {
        .num_experts = 3, .top_k = 2, .input_dim = 3, .hidden_dim = 4, .normalize_weights = true};
    if (!g_moe && (g_moe = cml_moe_create(&cfg)))
        for (int e = -1; e < 3; e++) {
            Tensor* w[] = {e < 0 ? g_moe->gate_weight : g_moe->expert_w1[e],
                           e < 0 ? NULL : g_moe->expert_w2[e]};
            for (int k = 0; k < 2 && w[k]; k++)
                for (size_t i = 0; i < w[k]->numel; i++)
                    ((float*)tensor_data_ptr(w[k]))[i] =
                        (float)((i * 5 + e + k + 2) % 7) / 4 - 0.6f;
        }
    return g_moe ? (routing ? cml_moe_get_routing : cml_moe_forward)(g_moe, x) : NULL;
}

/** @brief Nine-dimensional permute, slice, pad and tile round trip. */
static Tensor* rank9(Tensor* x) {
    int up[] = {2, 1, 2, 1, 1, 3, 1, 1, 2}, perm[] = {8, 1, 5, 3, 4, 2, 6, 7, 0};
    int pads[18] = {0}, reps[] = {1, 2, 1, 1, 1, 1, 1, 1, 1};
    pads[4] = pads[1] = 1;
    PermuteParams p   = {perm, 9};
    Tensor* t         = uop_pad(uop_permute(uop_reshape_to(x, up, 9), &p), pads, 9, 0.5f);
    return uop_square(uop_repeat_interleave(uop_tile(t, reps, 9), 2, 8));
}

/** @brief exp(row) * column over a mapped pair of slices. */
static Tensor* vmap_body(Tensor** in, int n, void* ud) {
    (void)n;
    (void)ud;
    return uop_mul(uop_exp(in[0]), in[1]);
}

/** @brief vmap over axis 1 of x and axis 0 of a constant, stacking on axis 1. */
static Tensor* vmap_of(Tensor* x) {
    Tensor* t = other(uop_fill((int[]){3, 2}, 2, 0.0f));
    return cml_vmap(vmap_body, NULL, (Tensor*[]){x, t}, 2, (int[]){1, 0}, 1);
}

F(vmap, vmap_of(x))
F(rope2, rope_of(x, 4))
F(rope3_part, rope_of(x, 2))
F(rope4, rope_of(x, 4))
F(gqa_q, gqa_of(x, 0))
F(gqa_k, gqa_of(x, 1))
F(gqa_v, gqa_of(x, 2))
F(grid_zero, grid_at(x, CML_GRID_PAD_ZEROS, false))
F(grid_border, grid_at(x, CML_GRID_PAD_BORDER, true))
F(grid_img, grid_of(x, CML_GRID_BILINEAR, CML_GRID_PAD_ZEROS))
F(grid_img_near, grid_of(x, CML_GRID_NEAREST, CML_GRID_PAD_BORDER))
F(gather_nd0, gather_at(x, 0))
F(gather_nd1, gather_at(x, 1))
F(flip_eager, uop_square(tensor_flip(x, 1)))
F(coo, uop_square(coo_dense(x)))
F(csr, uop_square(csr_dense(x, 2)))
F(csr_sum0, uop_square(csr_dense(x, 0)))
F(csr_sum1, uop_square(csr_dense(x, 1)))
F(csr_sum, uop_square(csr_dense(x, -1)))
F(moe, moe_of(x, false))
F(moe_route, moe_of(x, true))
F(rank9, rank9(x))

#define C2(name, a, b)                                                                             \
    {                                                                                              \
        #name, op_##name, 2, { a, b }                                                              \
    }
#define C3(name, a, b, c)                                                                          \
    {                                                                                              \
        #name, op_##name, 3, { a, b, c }                                                           \
    }

#define C1(name, a)                                                                                \
    {                                                                                              \
        #name, op_##name, 1, { a }                                                                 \
    }
#define C4(name, a, b, c, d)                                                                       \
    {                                                                                              \
        #name, op_##name, 4, { a, b, c, d }                                                        \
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
    C3(conv1d, 2, 2, 7),
    C3(conv1d_dil, 1, 2, 7),
    C4(conv2d, 1, 2, 4, 5),
    C4(conv2d_stride, 2, 2, 5, 4),
    C4(conv2d_dil, 1, 2, 5, 5),
    C4(conv2d_group, 1, 2, 4, 4),
    C3(convt1d, 1, 2, 4),
    C4(convt2d, 1, 2, 3, 3),
    C4(maxpool2d, 1, 2, 4, 5),
    C4(maxpool2d_pad, 1, 2, 5, 5),
    C4(maxpool2d_ceil, 1, 2, 5, 5),
    C4(avgpool2d, 1, 2, 4, 5),
    C4(avgpool2d_pad, 1, 2, 5, 5),
    C4(avgpool2d_nopad, 1, 2, 5, 5),
    C4(avgpool2d_ceil, 1, 2, 5, 5),
    C3(maxpool1d, 2, 2, 6),
    C3(avgpool1d, 2, 2, 5),
    C4(adaptive_avg, 1, 2, 4, 3),
    C4(adaptive_max, 1, 2, 4, 3),
    C2(batchnorm1d, 4, 3),
    C4(batchnorm2d, 2, 2, 3, 2),
    C4(groupnorm, 2, 4, 2, 2),
    C4(instancenorm, 2, 2, 3, 2),
    C2(layernorm, 3, 4),
    C4(layernorm2d, 1, 2, 3, 2),
    C2(rmsnorm, 3, 4),
    C2(prelu, 3, 4),
    C2(gelu_exact, 3, 4),
    C2(gelu_tanh, 3, 4),
    C3(log_softmax, 2, 3, 4),
    C2(linear, 3, 4),
    C4(pixel_shuffle, 1, 4, 2, 3),
    C4(pixel_unshuffle, 1, 1, 4, 6),
    C4(up_nearest, 1, 2, 2, 3),
    C4(up_bilinear, 1, 2, 4, 2),
    C4(up_bilinear_ac, 1, 1, 3, 4),
    C4(up_bicubic, 1, 1, 4, 4),
    C3(encoder_layer, 2, 3, 4),
    C2(mse, 3, 4),
    C2(mae, 3, 4),
    C2(huber, 3, 5),
    C2(bce, 3, 4),
    C2(kl, 3, 4),
    C2(dice, 3, 4),
    C2(focal, 3, 4),
    C2(cosine_embed, 3, 4),
    C2(triplet, 3, 4),
    C2(ce, 3, 4),
    C2(sparse_ce, 3, 4),
    C2(nll, 3, 4),
    C2(m_cdist, 3, 4),
    C1(m_outer, 4),
    C1(m_dot, 5),
    C2(m_kron, 2, 3),
    C1(m_cross, 3),
    C1(m_diff, 5),
    C2(m_cov, 3, 4),
    C2(m_corrcoef, 3, 4),
    C1(m_vander, 4),
    C1(m_zscore, 5),
    C2(m_std_scaler, 4, 3),
    C2(m_minmax, 4, 3),
    C2(m_normalize_l2, 3, 4),
    C1(m_rolling_sum, 5),
    C1(m_rolling_mean, 5),
    C1(m_ewma, 5),
    C2(m_matpow, 3, 3),
    C2(m_expm, 3, 3),
    C2(m_inverse, 3, 3),
    C2(m_solve, 3, 3),
    C2(m_cholesky, 3, 3),
    C1(m_lgamma, 5),
    C1(m_digamma, 5),
    C1(m_logit, 5),
    C1(m_toeplitz, 4),
    C1(m_circulant, 4),
    C2(m_clip_norm, 3, 4),
    C1(m_nan_to_num, 5),
    C1(m_tile, 5),
    C1(m_polyval, 4),
    C1(m_convolve, 4),
    C1(m_cummax, 5),
    C4(m_interp, 1, 2, 3, 4),
    C2(m_std, 3, 4),
    C2(m_var_biased, 3, 4),
    C2(m_repeat, 3, 4),
    C2(m_squeeze, 3, 4),
    C2(m_concat, 3, 4),
    C2(m_max, 3, 4),
    C1(m_wins, 7),
    C2(qr_q, 5, 3),
    C2(qr_q, 3, 3),
    C2(qr_q, 3, 5),
    C2(qr_r, 5, 3),
    C2(qr_r, 3, 3),
    C2(qr_r, 3, 5),
    C2(svd_u, 5, 3),
    C2(svd_u, 3, 3),
    C2(svd_u, 3, 5),
    C2(svd_s, 5, 3),
    C2(svd_s, 3, 3),
    C2(svd_s, 3, 5),
    C2(svd_vt, 5, 3),
    C2(svd_vt, 3, 3),
    C2(svd_vt, 3, 5),
    C2(eigh_w, 4, 4),
    C2(eigh_v, 4, 4),
    C2(pca_c, 7, 3),
    C2(pca_r, 7, 3),
    C2(pca_t, 7, 3),
    C2(pinv, 5, 3),
    C2(pinv, 3, 5),
    C2(lstsq_a, 5, 3),
    C2(lstsq_vec, 5, 3),
    C1(polyfit, 7),
    C2(tri_lower, 4, 4),
    C2(tri_upper, 4, 4),
    C2(matpow_neg, 3, 3),
    C2(matpow_one, 3, 3),
    C2(expm_big, 2, 2),
    C1(hankel, 4),
    C2(cummin, 3, 4),
    C2(robust, 7, 2),
    C1(detrend0, 7),
    C1(detrend1, 7),
    C1(diff3, 7),
    C1(polyval_x, 4),
    C1(vander_dec, 4),
    C2(fft, 8, 2),
    C2(fft, 7, 2),
    C2(fft, 1, 2),
    C2(ifft, 8, 2),
    C2(ifft, 6, 2),
    C3(fft2, 3, 4, 2),
    C3(ifft2, 4, 3, 2),
    C1(rfft, 8),
    C1(rfft, 7),
    C2(irfft_even, 5, 2),
    C2(irfft_odd, 4, 2),
    C1(conv_same, 7),
    C1(conv_valid, 7),
    C1(correlate, 7),
    C1(hilbert, 8),
    C1(hilbert, 7),
    C1(periodogram, 8),
    C1(periodogram, 7),
    C1(resample_up, 8),
    C1(resample_down, 8),
    C1(resample_down_odd, 7),
    C1(lfilter_x, 8),
    C1(lfilter_b, 5),
    C1(lfilter_a, 5),
    C1(medfilt, 8),
    C1(savgol, 9),
    C1(interp_x, 7),
    C1(interp_xp, 7),
    C2(sred_sum_into, 4, 3),
    C2(sred_sum_src, 4, 3),
    C2(sred_prod_into, 4, 3),
    C2(sred_prod_src, 4, 3),
    C2(sred_mean_into, 4, 3),
    C2(sred_mean_src, 4, 3),
    C2(sred_amax_into, 4, 3),
    C2(sred_amax_src, 4, 3),
    C2(sred_amin_into, 4, 3),
    C2(sred_amin_src, 4, 3),
    C1(gamma_lp, 5),
    C1(beta_ent, 5),
    C2(dirichlet_lp, 3, 4),
    C2(categorical_ent, 3, 4),
    C2(mvn_lp_cov, 4, 3),
    C2(mvn_ent, 3, 3),
    C4(maxpool2d_dil, 1, 2, 4, 5),
    C4(maxpool2d_dil_ceil, 1, 1, 6, 5),
    C4(avgpool2d_nopad_ceil, 1, 1, 6, 5),
    C3(maxpool1d_dil, 1, 2, 7),
    C4(adaptive_avg_odd, 1, 2, 5, 3),
    C4(adaptive_max_odd, 1, 2, 5, 3),
    C3(adaptive_avg1d, 1, 2, 7),
    C1(vol_convt3d, 24),
    C1(vol_maxpool3d, 36),
    C1(vol_avgpool3d, 18),
    C1(vol_conv3d_dil, 36),
    C1(vol_convt2d_dil, 12),
    C2(vmap, 2, 3),
    C2(rope2, 3, 4),
    C3(rope3_part, 2, 3, 3),
    C4(rope4, 1, 3, 2, 4),
    C3(gqa_q, 1, 3, 8),
    C3(gqa_k, 1, 3, 4),
    C3(gqa_v, 1, 3, 4),
    C4(grid_zero, 1, 2, 3, 2),
    C4(grid_border, 1, 2, 3, 2),
    C4(grid_img, 1, 2, 3, 4),
    C4(grid_img_near, 1, 2, 3, 4),
    C2(gather_nd0, 3, 4),
    C3(gather_nd1, 2, 3, 2),
    C3(flip_eager, 2, 3, 2),
    C1(coo, 5),
    C1(csr, 5),
    C1(csr_sum0, 5),
    C1(csr_sum1, 5),
    C1(csr_sum, 5),
    C3(moe, 1, 4, 3),
    C3(moe_route, 1, 4, 3),
    C1(rank9, 24),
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
    for (int i = 0; i < g_num_mods; i++)
        module_free(g_mods[i]);
    cml_moe_free(g_moe);
    cml_cleanup();
    return TEST_SUMMARY();
}
