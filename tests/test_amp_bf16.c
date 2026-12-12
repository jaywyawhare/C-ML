#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/wait.h>

#include "cml.h"
#include "autograd/amp.h"
#include "tensor/realize.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static int test_amp_env_default(void);

/**
 * The dtype CML_AMP_DTYPE asks for; the value is cached on first read inside
 * the library, so every suite in this binary sees the same answer.
 * @return (DType)
 */
static DType amp_env_expected_dtype(void) {
    const char* env = getenv("CML_AMP_DTYPE");
    return (env && (strcmp(env, "bf16") == 0 || strcmp(env, "bfloat16") == 0)) ? DTYPE_BFLOAT16
                                                                               : DTYPE_FLOAT16;
}

/**
 * Train a tiny linear layer under bf16 autocast with a manual fp32 master weight update.
 * @return (int)
 */
static int test_bf16_training(void) {
    if (autocast_is_enabled())
        return 0;
    autocast_set_dtype(DTYPE_BFLOAT16);
    if (autocast_get_dtype() != DTYPE_BFLOAT16)
        return 0;

    TensorConfig bcfg = {
        .dtype = DTYPE_BFLOAT16, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int xs[2] = {8, 1}, ws[2] = {1, 1};

    float xd[8];
    for (int i = 0; i < 8; i++)
        xd[i] = (float)i / 4.0f - 1.0f;

    float master_w   = 0.3f;
    float first_loss = 0.0f, last_loss = INFINITY;
    bool grads_finite = true;

    for (int epoch = 0; epoch < 300 && grads_finite; epoch++) {
        Tensor* Xb = tensor_full(xs, 2, &bcfg, 0.0f);
        Tensor* Wb = tensor_full(ws, 2, &bcfg, 0.0f);
        if (!Xb || !Wb) {
            grads_finite = false;
            cml_reset_ir_context();
            break;
        }
        for (size_t i = 0; i < Xb->numel; i++)
            tensor_set_float(Xb, i, xd[i]);
        tensor_set_float(Wb, 0, master_w);
        cml_set_requires_grad(Wb, true);

        Tensor* Yb = tensor_full_like(Xb, 1.0f);
        for (size_t i = 0; i < Yb->numel; i++)
            tensor_set_float(Yb, i, 4.0f * xd[i]);

        Tensor* out  = cml_matmul(Xb, Wb);
        Tensor* loss = out ? cml_nn_mse_loss(out, Yb) : NULL;
        if (!loss) {
            grads_finite = false;
            cml_reset_ir_context();
            break;
        }
        tensor_ensure_executed(loss);
        float l = tensor_get_float(loss, 0);
        if (epoch == 0)
            first_loss = l;
        last_loss = l;

        tensor_backward(loss, NULL, false, false);

        Tensor* g = tensor_get_grad(Wb);
        if (!g)
            grads_finite = false;
        else {
            tensor_ensure_executed(g);
            float gv = tensor_get_float(g, 0);
            if (!isfinite(gv))
                grads_finite = false;
            master_w -= 0.05f * gv;
        }

        cml_reset_ir_context();
    }

    bool ok = grads_finite && last_loss < first_loss && last_loss < 1e-3f && isfinite(master_w);

    autocast_set_dtype(DTYPE_FLOAT16);
    return ok;
}

static int test_amp_dtype_api(void) {
    if (autocast_is_enabled())
        return 0;

    if (autocast_default_dtype() != amp_env_expected_dtype())
        return 0;
    autocast_enter(DTYPE_FLOAT16);
    if (autocast_get_dtype() != DTYPE_FLOAT16) {
        autocast_exit();
        return 0;
    }
    autocast_exit();

    autocast_set_dtype(DTYPE_BFLOAT16);
    if (autocast_get_dtype() != DTYPE_BFLOAT16)
        return 0;

    AutocastContext* ctx = autocast_get_context();
    if (!ctx || ctx->target_dtype != DTYPE_BFLOAT16)
        return 0;

    autocast_enter(DTYPE_FLOAT32);
    if (autocast_get_dtype() != DTYPE_FLOAT32) {
        autocast_exit();
        return 0;
    }
    autocast_exit();

    autocast_set_dtype(DTYPE_FLOAT16);
    return autocast_get_dtype() == DTYPE_FLOAT16;
}

/**
 * Check the default AMP dtype selected by CML_AMP_DTYPE.
 * @return (int)
 */
static int test_amp_env_default(void) {
    return autocast_default_dtype() == amp_env_expected_dtype();
}

static int test_scaler_noop_under_bf16(void) {
    if (autocast_is_enabled())
        return 0;
    autocast_set_dtype(DTYPE_BFLOAT16);

    GradScaler* scaler = grad_scaler_create(65536.0f, 2.0f, 0.5f, 2000);
    if (!scaler)
        return 0;
    if (scaler->scale_factor != 65536.0f) {
        grad_scaler_free(scaler);
        return 0;
    }

    int shape[1]      = {4};
    TensorConfig fcfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* loss = tensor_full(shape, 1, &fcfg, 2.0f);
    Tensor* grad = tensor_full(shape, 1, &fcfg, 8.0f);
    if (!loss || !grad) {
        if (loss)
            tensor_free(loss);
        if (grad)
            tensor_free(grad);
        grad_scaler_free(scaler);
        return 0;
    }

    Tensor* scaled = grad_scaler_scale(scaler, loss);
    bool noop      = (scaled == loss);

    Parameter param      = {.tensor = loss, .requires_grad = true, .name = NULL};
    Parameter* params[1] = {&param};
    loss->grad           = grad;
    grad_scaler_unscale(scaler, params, 1);
    for (int i = 0; i < 4; i++)
        if (tensor_get_float(grad, i) != 8.0f)
            noop = false;
    loss->grad = NULL;

    tensor_free(grad);
    if (scaled && scaled != loss)
        tensor_free(scaled);
    tensor_free(loss);
    grad_scaler_free(scaler);

    autocast_set_dtype(DTYPE_FLOAT16);
    GradScaler* s16 = grad_scaler_create(65536.0f, 2.0f, 0.5f, 2000);
    if (!s16)
        return 0;
    Tensor* loss16 = tensor_full(shape, 1, &fcfg, 2.0f);
    if (!loss16) {
        grad_scaler_free(s16);
        return 0;
    }
    Tensor* scaled16 = grad_scaler_scale(s16, loss16);
    bool scales_fp16 =
        scaled16 && scaled16 != loss16 && fabsf(tensor_get_float(scaled16, 0) - 131072.0f) < 1.0f;
    if (scaled16)
        tensor_free(scaled16);
    tensor_free(loss16);
    grad_scaler_free(s16);

    return noop && scales_fp16;
}

/**
 * Thread body: report the autocast dtype a fresh thread resolves.
 * @param out (void*) - DType* result
 * @return (void*)
 */
static void* amp_thread_dtype(void* out) {
    *(DType*)out = autocast_get_dtype();
    return NULL;
}

/**
 * A thread that never set a dtype resolves CML_AMP_DTYPE even after another thread pinned one.
 * @return (int)
 */
static int test_amp_dtype_per_thread(void) {
    pid_t pid = fork();
    if (pid < 0)
        return 0;
    if (pid == 0) {
        setenv("CML_AMP_DTYPE", "bf16", 1);
        autocast_set_dtype(DTYPE_FLOAT16);
        DType seen = DTYPE_FLOAT16;
        pthread_t th;
        if (pthread_create(&th, NULL, amp_thread_dtype, &seen) != 0)
            _exit(2);
        pthread_join(th, NULL);
        _exit(seen == DTYPE_BFLOAT16 && autocast_get_dtype() == DTYPE_FLOAT16 ? 0 : 1);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

int main(void) {
    printf("test_amp_bf16\n\n");

    TEST(amp_dtype_per_thread);
    TEST(amp_dtype_api);
    TEST(amp_env_default);
    TEST(bf16_training);
    TEST(scaler_noop_under_bf16);

    cml_reset_ir_context();

    return TEST_SUMMARY();
}
