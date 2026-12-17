#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>

#include "cml.h"
#include "nn/layers.h"
#include "autograd/autograd.h"
#include "test_harness.h"

static TensorConfig cpu_f32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Fill a Linear layer's weight with `w` and its bias with `b` in place.
 * @param lin (Linear*)
 * @param w (float)
 * @param b (float)
 * @return (int)
 */
static int fill_linear(Linear* lin, float w, float b) {
    float* wd = (float*)tensor_data_ptr(lin->weight->tensor);
    float* bd = (float*)tensor_data_ptr(lin->bias->tensor);
    if (!wd || !bd)
        return 0;
    for (size_t i = 0; i < lin->weight->tensor->numel; i++)
        wd[i] = w;
    for (size_t i = 0; i < lin->bias->tensor->numel; i++)
        bd[i] = b;
    return 1;
}

/**
 * True when every element of `t` is within 1e-6 of `v`.
 * @param t (Tensor*)
 * @param v (float)
 * @return (int)
 */
static int all_close(Tensor* t, float v) {
    float* d = t ? (float*)tensor_data_ptr(t) : NULL;
    if (!d)
        return 0;
    for (size_t i = 0; i < t->numel; i++)
        if (fabsf(d[i] - v) > 1e-6f)
            return 0;
    return 1;
}

/**
 * Eval-mode no-grad Sequential forwards must see in-place weight edits, also through a nested
 * Sequential, instead of replaying a stale snapshot from an earlier call.
 * @return (int)
 */
static int test_sequential_sees_weight_updates(void) {
    Linear* lin       = nn_linear(4, 3, DTYPE_FLOAT32, DEVICE_CPU, true);
    Sequential* inner = nn_sequentialv(1, (Module*)lin);
    Sequential* outer = nn_sequentialv(2, (Module*)inner, (Module*)nn_relu(false));
    if (!lin || !inner || !outer)
        return 0;
    module_set_training((Module*)outer, false);
    autograd_no_grad_enter();

    int shape[] = {2, 4};
    Tensor* x   = tensor_ones(shape, 2, &cpu_f32);
    int ok      = x && fill_linear(lin, 0.5f, 0.0f);
    for (int pass = 0; ok && pass < 2; pass++)
        ok = all_close(module_forward((Module*)outer, x), 2.0f);
    ok = ok && fill_linear(lin, 0.0f, 1.0f);
    ok = ok && all_close(module_forward((Module*)outer, x), 1.0f);
    ok = ok && fill_linear(lin, 0.25f, 0.5f);
    ok = ok && all_close(module_forward((Module*)inner, x), 1.5f);

    autograd_no_grad_exit();
    module_free((Module*)outer);
    cml_reset_ir_context();
    return ok;
}

/**
 * The causal flag must mask future keys on the non-flash path exactly like an explicit mask.
 * @return (int)
 */
static int test_mha_causal_flag_non_flash(void) {
    MultiHeadAttention* mha = nn_multihead_attention(8, 2, 0.0f, DTYPE_FLOAT32, DEVICE_CPU);
    if (!mha)
        return 0;
    autograd_no_grad_enter();

    int shape[] = {1, 5, 8};
    Tensor* x   = tensor_randn(shape, 3, &cpu_f32);
    int ok      = x && tensor_data_ptr(x);

    multihead_attention_set_flash(mha, false, true);
    Tensor* flagged = ok ? multihead_attention_forward(mha, x, x, x, NULL) : NULL;
    multihead_attention_set_flash(mha, false, false);
    Tensor* causal = ok ? nn_causal_mask(5, 5) : NULL;
    Tensor* masked = ok ? multihead_attention_forward(mha, x, x, x, causal) : NULL;
    tensor_free(causal);
    Tensor* plain = ok ? multihead_attention_forward(mha, x, x, x, NULL) : NULL;

    float* f                = flagged ? (float*)tensor_data_ptr(flagged) : NULL;
    float* m                = masked ? (float*)tensor_data_ptr(masked) : NULL;
    float* p                = plain ? (float*)tensor_data_ptr(plain) : NULL;
    ok                      = ok && f && m && p;
    bool differs_from_plain = false;
    for (size_t i = 0; ok && i < flagged->numel; i++) {
        if (f[i] != m[i])
            ok = 0;
        if (fabsf(f[i] - p[i]) > 1e-6f)
            differs_from_plain = true;
    }

    autograd_no_grad_exit();
    module_free((Module*)mha);
    cml_reset_ir_context();
    return ok && differs_from_plain;
}

/**
 * Bilinear resize of a grad-tracking input stays on the graph: the result is exact and the
 * input gradient of sum(y) totals the output size (each output's weights sum to one).
 * @return (int)
 */
static int test_bilinear_tracks_grad_input(void) {
    int shape[]    = {1, 1, 3, 3};
    int out_size[] = {5, 5};
    Tensor* x      = tensor_ones(shape, 4, &cpu_f32);
    if (!x)
        return 0;
    tensor_set_requires_grad(x, true);

    Tensor* y    = f_interpolate(x, out_size, 2, UPSAMPLE_BILINEAR, false);
    int ok       = y && all_close(y, 1.0f);
    Tensor* loss = ok ? tensor_sum(y, -1, false) : NULL;
    ok           = loss && tensor_ensure_executed(loss) == 0;
    if (ok)
        cml_backward(loss, NULL, false, false);
    ok          = ok && x->grad && tensor_ensure_executed(x->grad) == 0;
    float total = 0.0f;
    for (size_t i = 0; ok && i < x->grad->numel; i++)
        total += ((const float*)tensor_data_ptr(x->grad))[i];
    ok = ok && fabsf(total - 25.0f) < 1e-4f;

    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * One training-mode BatchNorm1d forward must stay lazy, normalize with the batch statistics and,
 * once synced (even after the graph is reset), fold the same statistics into the running mean/var.
 * @return (int)
 */
static int test_batchnorm_stats_once(void) {
    BatchNorm1d* bn = nn_batchnorm1d(2, 1e-5f, 0.1f, false, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!bn)
        return 0;
    module_set_training((Module*)bn, true);

    float data[] = {1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f, 6.0f, 60.0f};
    int shape[]  = {4, 2};
    Tensor* x    = tensor_from_data(data, shape, 2, &cpu_f32);
    Tensor* y    = x ? module_forward((Module*)bn, x) : NULL;
    int lazy     = y && !y->is_executed && bn->pending_mean && !bn->pending_mean->is_executed &&
               tensor_get_float(bn->running_mean, 0) == 0.0f;
    float* yd        = y ? (float*)tensor_data_ptr(y) : NULL;
    float col_sum[2] = {0.0f, 0.0f};
    for (int n = 0; yd && n < 4; n++)
        for (int c = 0; c < 2; c++)
            col_sum[c] += yd[n * 2 + c];
    cml_reset_ir_context();
    module_sync((Module*)bn);
    float* rm = (float*)tensor_data_ptr(bn->running_mean);
    float* rv = (float*)tensor_data_ptr(bn->running_var);
    int ok    = lazy && yd && rm && rv && !bn->pending_mean;

    for (int c = 0; ok && c < 2; c++) {
        float scale = c ? 10.0f : 1.0f;
        float mean = 3.0f * scale, var = 3.5f * scale * scale;
        ok = fabsf(col_sum[c]) < 1e-4f && fabsf(rm[c] - 0.1f * mean) < 1e-4f * scale &&
             fabsf(rv[c] - (0.9f + 0.1f * var * 4.0f / 3.0f)) < 1e-3f * scale * scale;
    }

    module_free((Module*)bn);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * Switching a BatchNorm to eval right after a lazy training forward must fold the deferred batch
 * statistics first, so the eval forward normalizes with the updated running statistics.
 * @return (int)
 */
static int test_batchnorm_eval_after_train(void) {
    BatchNorm1d* bn = nn_batchnorm1d(1, 0.0f, 0.5f, false, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!bn)
        return 0;
    float data[] = {2.0f, 4.0f};
    int shape[]  = {2, 1};
    Tensor* x    = tensor_from_data(data, shape, 2, &cpu_f32);
    Tensor* y    = x ? module_forward((Module*)bn, x) : NULL;
    int ok       = y && tensor_data_ptr(y) != NULL;
    module_set_training((Module*)bn, false);
    float rm  = tensor_get_float(bn->running_mean, 0);
    float rv  = tensor_get_float(bn->running_var, 0);
    ok        = ok && fabsf(rm - 1.5f) < 1e-5f && fabsf(rv - 1.5f) < 1e-5f;
    Tensor* e = ok ? module_forward((Module*)bn, x) : NULL;
    ok        = ok && e && fabsf(tensor_get_float(e, 1) - (4.0f - 1.5f) / sqrtf(1.5f)) < 1e-4f;
    module_free((Module*)bn);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    printf("test_nn_soundness\n\n");

    TEST(sequential_sees_weight_updates);
    TEST(mha_causal_flag_non_flash);
    TEST(bilinear_tracks_grad_input);
    TEST(batchnorm_stats_once);
    TEST(batchnorm_eval_after_train);

    return TEST_SUMMARY();
}
