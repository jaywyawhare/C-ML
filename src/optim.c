#include "optim.h"
#include "optim/kernels.h"
#include "tensor/realize.h"
#include "ops/uops.h"
#include "ops/ir/execution.h"
#include "core/cml_flags.h"
#include "core/logging.h"
#include "core/training_metrics.h"
#include "core/error_stack.h"
#include "tensor/tensor.h"
#include "tensor/dtype_access.h"
#include "autograd/autograd.h"
#include "backend/blas.h"
#include "backend/threadpool.h"
#include "backend/fp_mode.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

typedef void (*ParamUpdateFn)(const Optimizer* optimizer, const ParameterGroup* group,
                              OptimizerParamState* state, float* restrict p,
                              const float* restrict g, size_t start, size_t end, int step);

typedef struct OptimAlgo {
    const char* name;
    int nslots;
    int ninit;
    bool momentum_state;
    bool elementwise;
    ParamUpdateFn update;
} OptimAlgo;

/**
 * Initialize an already-allocated optimizer in place with its name and callbacks.
 * @param optimizer (Optimizer*)
 * @param name (const char*)
 * @param step (StepFn)
 * @param zero_grad (ZeroGradFn)
 * @return (int)
 */
int optimizer_init(Optimizer* optimizer, const char* name, StepFn step, ZeroGradFn zero_grad) {
    if (!optimizer || !name || !step || !zero_grad)
        return -1;

    optimizer->name                   = name;
    optimizer->step                   = step;
    optimizer->zero_grad              = zero_grad;
    optimizer->param_groups           = NULL;
    optimizer->num_param_groups       = 0;
    optimizer->param_groups_capacity  = 0;
    optimizer->grad_clip_norm         = 0.0f;
    optimizer->amsgrad                = false;
    optimizer->nesterov               = false;
    optimizer->lr_scheduler_step_size = 0;
    optimizer->lr_scheduler_gamma     = 1.0f;
    optimizer->training_metrics       = NULL;
    optimizer->version                = "1.0.0";
    optimizer->description            = "Optimizer";

    return 0;
}

/**
 * Allocate and initialize an optimizer.
 * @param name (const char*)
 * @param step (StepFn)
 * @param zero_grad (ZeroGradFn)
 * @return (Optimizer*)
 */
Optimizer* optimizer_create(const char* name, StepFn step, ZeroGradFn zero_grad) {
    Optimizer* optimizer = cml_malloc(sizeof(Optimizer));
    if (!optimizer) {
        error_stack_push(CM_MEMORY_ALLOCATION_ERROR, "Failed to allocate memory for Optimizer",
                         __FILE__, __LINE__, __func__);
        return NULL;
    }

    if (optimizer_init(optimizer, name, step, zero_grad) != 0) {
        error_stack_push(CM_OPERATION_FAILED, "Failed to initialize Optimizer", __FILE__, __LINE__,
                         __func__);
        cml_free(optimizer);
        return NULL;
    }

    return optimizer;
}

/**
 * Realized zero tensor for long-lived optimizer state, detached from the IR graph.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (TensorConfig*)
 * @return (Tensor*)
 */
static Tensor* optim_zeros(int* shape, int ndim, TensorConfig* config) {
    Tensor* t = tensor_zeros(shape, ndim, config);
    tensor_realize(t);
    return t;
}

/**
 * Zero tensor shaped, typed and placed like `like`.
 * @param like (Tensor*)
 * @return (Tensor*)
 */
static Tensor* optim_zeros_like(Tensor* like) {
    TensorConfig cfg = {
        .dtype = like->dtype, .device = like->device, .has_dtype = true, .has_device = true};
    return optim_zeros(like->shape, like->ndim, &cfg);
}

/**
 * Resolve the float32 CPU parameter and gradient buffers of parameter `i`, or NULL to skip it.
 * @param group (ParameterGroup*)
 * @param i (int)
 * @param grad_data (float**)
 * @param numel (size_t*)
 * @return (float*)
 */
static float* optim_param_buffers(ParameterGroup* group, int i, float** grad_data, size_t* numel) {
    Parameter* param = group->parameters[i];
    if (!param || !param->tensor || !param->requires_grad)
        return NULL;

    Tensor* grad = tensor_get_grad(param->tensor);
    if (!grad)
        return NULL;

    if (param->tensor->dtype != DTYPE_FLOAT32 || grad->dtype != DTYPE_FLOAT32 ||
        !device_is_host(param->tensor->device) || !device_is_host(grad->device)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LOG_ERROR("Optimizer step: this optimizer only updates float32 host parameters; "
                      "skipping '%s' (dtype %d, device %d)",
                      param->name ? param->name : "unnamed", (int)param->tensor->dtype,
                      (int)param->tensor->device);
        }
        return NULL;
    }

    float* param_data = (float*)tensor_data_ptr(param->tensor);
    *grad_data        = (float*)tensor_data_ptr(grad);
    if (!param_data || !*grad_data)
        return NULL;

    *numel = param->tensor->numel;
    return param_data;
}

/**
 * True if `param` and `grad` are materialized float32 host buffers indexable as float*.
 * @param param (Tensor*)
 * @param grad (const Tensor*)
 * @return (bool)
 */
static bool optim_host_ready(const Tensor* param, const Tensor* grad) {
    return grad && grad->data && param->data && param->dtype == DTYPE_FLOAT32 &&
           grad->dtype == DTYPE_FLOAT32 && device_is_host(param->device) &&
           device_is_host(grad->device);
}

/**
 * True if every requires_grad parameter already has a materialized host float32 gradient.
 * @param optimizer (Optimizer*)
 * @return (bool)
 */
static bool grads_host_ready(Optimizer* optimizer) {
    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group = &optimizer->param_groups[g];
        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor || !param->requires_grad)
                continue;
            if (!optim_host_ready(param->tensor, tensor_get_grad(param->tensor)))
                return false;
        }
    }
    return true;
}

/**
 * Move `updated`'s buffer into the live parameter tensor and free `updated` with the old one.
 * @param param (Tensor*)
 * @param updated (Tensor*)
 * @return (void)
 */
static void adopt_param_data(Tensor* param, Tensor* updated) {
    tensor_ensure_executed(updated);
    if (tensor_before_write(param) != 0)
        return;

    Tensor old                 = *param;
    param->storage             = updated->storage;
    param->data                = updated->data;
    param->owns_data           = updated->owns_data;
    param->from_buffer_cache   = updated->from_buffer_cache;
    updated->storage           = old.storage;
    updated->data              = old.data;
    updated->owns_data         = old.owns_data;
    updated->from_buffer_cache = old.from_buffer_cache;
    tensor_free(updated);
}

/**
 * Add coupled weight decay wd * p to a gradient or update.
 * @param g (float)
 * @param p (float)
 * @param wd (float) - ignored unless positive
 * @return (float)
 */
static inline float decayed(float g, float p, float wd) { return wd > 0.0f ? g + wd * p : g; }

/**
 * Host AdamW update of one parameter: decoupled weight decay plus bias-corrected Adam.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void adamw_param(const Optimizer* optimizer, const ParameterGroup* group,
                        OptimizerParamState* s, float* restrict p, const float* restrict g,
                        size_t start, size_t end, int step) {
    float* restrict m = (float*)tensor_data_ptr(s->buf[0]);
    float* restrict v = (float*)tensor_data_ptr(s->buf[1]);
    if (!m || !v)
        return;
    float* vmax = (optimizer->amsgrad && s->buf[2]) ? (float*)tensor_data_ptr(s->buf[2]) : NULL;
    float lr = group->lr, wd = group->weight_decay;
    float b1 = group->beta1, b2 = group->beta2, eps = group->epsilon;
    float bc1 = optim_bias_correction(b1, step);
    float bc2 = optim_bias_correction(b2, step);
    for (size_t j = start; vmax && j < end; j++) {
        float d = optim_adamw_delta(g[j], &m[j], &v[j], &vmax[j], b1, b2, eps, lr, bc1, bc2);
        p[j]    = optim_adamw_apply(p[j], d, lr, wd);
    }
    for (size_t j = start; !vmax && j < end; j++) {
        float d = optim_adamw_delta(g[j], &m[j], &v[j], NULL, b1, b2, eps, lr, bc1, bc2);
        p[j]    = optim_adamw_apply(p[j], d, lr, wd);
    }
}

/**
 * Nadam update of one parameter: Adam with a Nesterov-corrected first moment.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void nadam_param(const Optimizer* optimizer, const ParameterGroup* group,
                        OptimizerParamState* s, float* restrict p, const float* restrict g,
                        size_t start, size_t end, int step) {
    (void)optimizer;
    float* restrict m = (float*)tensor_data_ptr(s->buf[0]);
    float* restrict v = (float*)tensor_data_ptr(s->buf[1]);
    if (!m || !v)
        return;
    float lr = group->lr, wd = group->weight_decay;
    float b1 = group->beta1, b2 = group->beta2, eps = group->epsilon;
    float bc1 = optim_bias_correction(b1, step);
    float bc2 = optim_bias_correction(b2, step);
    for (size_t j = start; j < end; j++) {
        float gj = decayed(g[j], p[j], wd);
        optim_adam_moments(&m[j], &v[j], gj, b1, b2);
        float m_hat      = m[j] / bc1;
        float v_hat      = v[j] / bc2;
        float m_nesterov = (b1 * m_hat + (1.0f - b1) * gj / bc1);
        p[j] -= lr * m_nesterov / (sqrtf(v_hat) + eps);
    }
}

/**
 * AdaMax update of one parameter: Adam with an infinity-norm second moment.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void adamax_param(const Optimizer* optimizer, const ParameterGroup* group,
                         OptimizerParamState* s, float* restrict p, const float* restrict g,
                         size_t start, size_t end, int step) {
    (void)optimizer;
    float* restrict m = (float*)tensor_data_ptr(s->buf[0]);
    float* restrict u = (float*)tensor_data_ptr(s->buf[1]);
    if (!m || !u)
        return;
    float lr = group->lr, wd = group->weight_decay;
    float b1 = group->beta1, b2 = group->beta2, eps = group->epsilon;
    float bc1 = optim_bias_correction(b1, step);
    for (size_t j = start; j < end; j++) {
        float gj = decayed(g[j], p[j], wd);
        m[j]     = b1 * m[j] + (1.0f - b1) * gj;
        u[j]     = fmaxf(b2 * u[j], fabsf(gj));
        p[j] -= (lr / bc1) * m[j] / (u[j] + eps);
    }
}

/**
 * RMSprop update of one parameter; the decay rate alpha is stored in beta1.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void rmsprop_param(const Optimizer* optimizer, const ParameterGroup* group,
                          OptimizerParamState* s, float* restrict p, const float* restrict g,
                          size_t start, size_t end, int step) {
    (void)optimizer;
    (void)step;
    float* restrict sq = (float*)tensor_data_ptr(s->buf[0]);
    if (!sq)
        return;
    float lr = group->lr, wd = group->weight_decay, alpha = group->beta1, eps = group->epsilon;
    for (size_t j = start; j < end; j++) {
        float gj = decayed(g[j], p[j], wd);
        sq[j]    = alpha * sq[j] + (1.0f - alpha) * gj * gj;
        p[j] -= lr * gj / (sqrtf(sq[j]) + eps);
    }
}

/**
 * Adagrad update of one parameter: accumulate squared grads and scale the step by their root.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void adagrad_param(const Optimizer* optimizer, const ParameterGroup* group,
                          OptimizerParamState* s, float* restrict p, const float* restrict g,
                          size_t start, size_t end, int step) {
    (void)optimizer;
    (void)step;
    float* restrict sum = (float*)tensor_data_ptr(s->buf[0]);
    if (!sum)
        return;
    float lr = group->lr, wd = group->weight_decay, eps = group->epsilon;
    for (size_t j = start; j < end; j++) {
        float gj = decayed(g[j], p[j], wd);
        sum[j] += gj * gj;
        p[j] -= lr * gj / (sqrtf(sum[j]) + eps);
    }
}

/**
 * AdaDelta update of one parameter; the decay rate rho is stored in beta1.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void adadelta_param(const Optimizer* optimizer, const ParameterGroup* group,
                           OptimizerParamState* s, float* restrict p, const float* restrict g,
                           size_t start, size_t end, int step) {
    (void)optimizer;
    (void)step;
    float* restrict acc_grad   = (float*)tensor_data_ptr(s->buf[0]);
    float* restrict acc_update = (float*)tensor_data_ptr(s->buf[1]);
    if (!acc_grad || !acc_update)
        return;
    float rho = group->beta1, wd = group->weight_decay, eps = group->epsilon;
    for (size_t j = start; j < end; j++) {
        float gj      = decayed(g[j], p[j], wd);
        acc_grad[j]   = rho * acc_grad[j] + (1.0f - rho) * gj * gj;
        float update  = sqrtf(acc_update[j] + eps) / sqrtf(acc_grad[j] + eps) * gj;
        acc_update[j] = rho * acc_update[j] + (1.0f - rho) * update * update;
        p[j] -= update;
    }
}

/**
 * LAMB update of one parameter: Adam direction with decoupled decay scaled by the trust ratio.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t) - unused, always 0
 * @param n (size_t)
 * @param step (int)
 * @return (void)
 */
static void lamb_param(const Optimizer* optimizer, const ParameterGroup* group,
                       OptimizerParamState* s, float* restrict p, const float* restrict g,
                       size_t start, size_t n, int step) {
    (void)start;
    (void)optimizer;
    float* m = (float*)tensor_data_ptr(s->buf[0]);
    float* v = (float*)tensor_data_ptr(s->buf[1]);
    if (!m || !v)
        return;
    float lr = group->lr, wd = group->weight_decay;
    float b1 = group->beta1, b2 = group->beta2, eps = group->epsilon;
    float bc1 = optim_bias_correction(b1, step);
    float bc2 = optim_bias_correction(b2, step);

    float param_norm = 0.0f;
    for (size_t j = 0; j < n; j++) {
        optim_adam_moments(&m[j], &v[j], g[j], b1, b2);
        param_norm += p[j] * p[j];
    }
    param_norm = sqrtf(param_norm);

    float update_norm = 0.0f;
    for (size_t j = 0; j < n; j++) {
        float update = decayed((m[j] / bc1) / (sqrtf(v[j] / bc2) + eps), p[j], wd);
        update_norm += update * update;
    }
    update_norm = sqrtf(update_norm);

    float trust_ratio = 1.0f;
    if (param_norm > 0.0f && update_norm > 0.0f)
        trust_ratio = param_norm / update_norm;

    for (size_t j = 0; j < n; j++) {
        float update = decayed((m[j] / bc1) / (sqrtf(v[j] / bc2) + eps), p[j], wd);
        p[j] -= lr * trust_ratio * update;
    }
}

/**
 * LARS update of one parameter: layer-wise trust-scaled rate through optional momentum.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t) - unused, always 0
 * @param n (size_t)
 * @param step (int)
 * @return (void)
 */
static void lars_param(const Optimizer* optimizer, const ParameterGroup* group,
                       OptimizerParamState* s, float* restrict p, const float* restrict g,
                       size_t start, size_t n, int step) {
    (void)start;
    (void)optimizer;
    (void)step;
    float lr = group->lr, wd = group->weight_decay, momentum = group->momentum;
    float trust_coeff = group->epsilon;

    float param_norm = 0.0f;
    float grad_norm  = 0.0f;
    for (size_t j = 0; j < n; j++) {
        param_norm += p[j] * p[j];
        float gj = decayed(g[j], p[j], wd);
        grad_norm += gj * gj;
    }
    param_norm = sqrtf(param_norm);
    grad_norm  = sqrtf(grad_norm);

    float local_lr = lr;
    if (param_norm > 0.0f && grad_norm > 0.0f)
        local_lr = lr * trust_coeff * param_norm / grad_norm;

    if (momentum > 0.0f && s && s->buf[0]) {
        float* buf = (float*)tensor_data_ptr(s->buf[0]);
        if (!buf)
            return;
        for (size_t j = 0; j < n; j++) {
            float gj = decayed(g[j], p[j], wd);
            buf[j]   = momentum * buf[j] + local_lr * gj;
            p[j] -= buf[j];
        }
        return;
    }
    for (size_t j = 0; j < n; j++) {
        float gj = decayed(g[j], p[j], wd);
        p[j] -= local_lr * gj;
    }
}

/**
 * Row-major C = A @ op(B) through BLAS, or plain loops when no BLAS is loaded.
 * @param A const float* - M x K
 * @param B const float* - K x N, or N x K when tb
 * @param C float* - M x N result
 * @param M int - rows of A
 * @param N int - columns of C
 * @param K int - inner dimension
 * @param tb bool - use B transposed
 * @return void
 */
static void muon_gemm(const float* A, const float* B, float* C, int M, int N, int K, bool tb) {
    if (cml_blas_sgemm_ex(NULL, A, B, C, M, N, K, 1.0f, 0.0f, false, tb) == 0)
        return;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++)
                acc += A[(size_t)i * K + k] * (tb ? B[(size_t)j * K + k] : B[(size_t)k * N + j]);
            C[(size_t)i * N + j] = acc;
        }
}

/**
 * Orthogonalize a rows x cols matrix in place with 5 quintic Newton-Schulz iterations (Muon).
 * @param G float* - matrix, replaced by its approximate orthogonal factor
 * @param rows int - row count
 * @param cols int - column count
 * @return int - 0 on success, -1 if scratch allocation fails
 */
static int muon_orthogonalize(float* G, int rows, int cols) {
    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    bool tr = rows > cols;
    int r = tr ? cols : rows, k = tr ? rows : cols;
    size_t rk = (size_t)r * k, rr = (size_t)r * r;
    float* X = cml_malloc((rk + 2 * rr + rk) * sizeof(float));
    if (!X)
        return -1;
    float *A = X + rk, *B = A + rr, *Y = B + rr;
    float norm = 0.0f;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            float v                                       = G[(size_t)i * cols + j];
            X[tr ? (size_t)j * k + i : (size_t)i * k + j] = v;
            norm += v * v;
        }
    norm = sqrtf(norm) + 1e-7f;
    for (size_t i = 0; i < rk; i++)
        X[i] /= norm;
    for (int step = 0; step < 5; step++) {
        muon_gemm(X, X, A, r, r, k, true);
        muon_gemm(A, A, B, r, r, r, false);
        for (size_t i = 0; i < rr; i++)
            B[i] = b * A[i] + c * B[i];
        muon_gemm(B, X, Y, r, k, r, false);
        for (size_t i = 0; i < rk; i++)
            X[i] = a * X[i] + Y[i];
    }
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            G[(size_t)i * cols + j] = X[tr ? (size_t)j * k + i : (size_t)i * k + j];
    cml_free(X);
    return 0;
}

/**
 * Apply one Muon update to a parameter: decay, momentum, orthogonalized matrix update.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t) - unused, always 0
 * @param n (size_t)
 * @param step (int)
 * @return (void)
 */
static void muon_param(const Optimizer* optimizer, const ParameterGroup* group,
                       OptimizerParamState* s, float* restrict p, const float* restrict g,
                       size_t start, size_t n, int step) {
    (void)start;
    (void)step;
    float* buf = (float*)tensor_data_ptr(s->buf[0]);
    float* upd = buf ? cml_malloc(n * sizeof(float)) : NULL;
    if (!upd)
        return;
    float lr = group->lr, wd = group->weight_decay, momentum = group->momentum;
    bool nesterov = optimizer->nesterov;

    for (size_t j = 0; j < n; j++) {
        buf[j] = momentum * buf[j] + g[j];
        upd[j] = nesterov ? g[j] + momentum * buf[j] : buf[j];
    }
    float scale     = 1.0f;
    const Tensor* t = s->buf[0];
    if (t->ndim >= 2 && t->shape[0] > 0) {
        int rows = t->shape[0];
        int cols = (int)(n / (size_t)rows);
        if (muon_orthogonalize(upd, rows, cols) == 0 && rows > cols)
            scale = sqrtf((float)rows / (float)cols);
    }
    for (size_t j = 0; j < n; j++)
        p[j] = p[j] * (1.0f - lr * wd) - lr * scale * upd[j];
    cml_free(upd);
}

/**
 * Host Adam update of elements [start, end) of one parameter, with coupled weight decay.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void adam_param(const Optimizer* optimizer, const ParameterGroup* group,
                       OptimizerParamState* s, float* restrict p, const float* restrict g,
                       size_t start, size_t end, int step) {
    float* restrict m    = s->buf[0]->data;
    float* restrict v    = s->buf[1]->data;
    float* restrict vmax = optimizer->amsgrad && s->buf[2] ? s->buf[2]->data : NULL;
    float b1 = group->beta1, b2 = group->beta2, eps = group->epsilon, wd = group->weight_decay;
    float lr_t = optim_adam_lr_t(group->lr, optim_bias_correction(b1, step),
                                 optim_bias_correction(b2, step));
    for (size_t j = start; vmax && j < end; j++)
        p[j] = optim_adam_update(p[j], g[j], &m[j], &v[j], &vmax[j], b1, b2, eps, wd, lr_t);
    for (size_t j = start; !vmax && j < end; j++)
        p[j] = optim_adam_update(p[j], g[j], &m[j], &v[j], NULL, b1, b2, eps, wd, lr_t);
}

/**
 * Host SGD update of elements [start, end) of one parameter (dampening 0, no Nesterov).
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param s (OptimizerParamState*) - momentum, NULL without
 * @param p (float*)
 * @param g (const float*)
 * @param start (size_t)
 * @param end (size_t)
 * @param step (int)
 * @return (void)
 */
static void sgd_param(const Optimizer* optimizer, const ParameterGroup* group,
                      OptimizerParamState* s, float* restrict p, const float* restrict g,
                      size_t start, size_t end, int step) {
    (void)optimizer;
    (void)step;
    float* restrict buf = s && s->buf[0] ? s->buf[0]->data : NULL;
    float lr = group->lr, wd = group->weight_decay, mu = group->momentum;
    for (size_t j = start; buf && j < end; j++)
        p[j] = optim_sgd_update(p[j], g[j], &buf[j], lr, wd, mu, 0.0f, false);
    for (size_t j = start; !buf && j < end; j++)
        p[j] = optim_sgd_update(p[j], g[j], NULL, lr, wd, mu, 0.0f, false);
}

static const OptimAlgo OPTIM_ALGOS[] = {
    {"SGD", 1, 1, true, true, sgd_param},          {"Adam", 3, 2, false, true, adam_param},
    {"AdamW", 3, 2, false, true, adamw_param},     {"Nadam", 3, 2, false, true, nadam_param},
    {"AdaMax", 3, 2, false, true, adamax_param},   {"RMSprop", 1, 1, false, true, rmsprop_param},
    {"Adagrad", 1, 1, false, true, adagrad_param}, {"AdaDelta", 2, 2, false, true, adadelta_param},
    {"LAMB", 2, 2, false, false, lamb_param},      {"LARS", 1, 1, true, false, lars_param},
    {"Muon", 1, 1, false, false, muon_param},
};

/**
 * Built-in algorithm descriptor for optimizer `name`, or NULL for a custom optimizer.
 * @param name (const char*)
 * @return (const OptimAlgo*)
 */
static const OptimAlgo* optim_algo(const char* name) {
    if (!name)
        return NULL;
    for (size_t i = 0; i < sizeof(OPTIM_ALGOS) / sizeof(OPTIM_ALGOS[0]); i++)
        if (strcmp(OPTIM_ALGOS[i].name, name) == 0)
            return &OPTIM_ALGOS[i];
    return NULL;
}

typedef struct {
    ParamUpdateFn update;
    const Optimizer* optimizer;
    const ParameterGroup* group;
    OptimizerParamState* state;
    float* p;
    const float* g;
    int step;
} ParamUpdateJob;

/**
 * Update elements [start, end) of one parameter.
 * @param data (void*) - ParamUpdateJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void param_update_task(void* data, size_t start, size_t end) {
    const ParamUpdateJob* j = data;
    j->update(j->optimizer, j->group, j->state, j->p, j->g, start, end, j->step);
}

/**
 * Update one parameter, over the thread pool when its rule is elementwise and it is large.
 * @param optimizer (const Optimizer*)
 * @param group (const ParameterGroup*)
 * @param state (OptimizerParamState*)
 * @param p (float*)
 * @param g (const float*)
 * @param n (size_t)
 * @param step (int)
 * @return (void)
 */
static void param_update(const Optimizer* optimizer, const ParameterGroup* group,
                         OptimizerParamState* state, float* p, const float* g, size_t n, int step) {
    const OptimAlgo* algo = optim_algo(optimizer->name);
    ParamUpdateJob job    = {algo->update, optimizer, group, state, p, g, step};
    if (algo->elementwise)
        cpu_parallel(param_update_task, &job, n, n);
    else
        param_update_task(&job, 0, n);
}

/**
 * Return the group's optimizer state, created on first use; NULL if not needed or on OOM.
 * @param optimizer (Optimizer*)
 * @param group (ParameterGroup*)
 * @return (OptimizerParamState**)
 */
static OptimizerParamState** optim_group_state(Optimizer* optimizer, ParameterGroup* group) {
    const OptimAlgo* algo = optim_algo(optimizer->name);
    if (!algo || (algo->momentum_state && group->momentum <= 0.0f))
        return NULL;

    if (!group->state) {
        OptimizerParamState** states =
            cml_calloc((size_t)group->num_parameters, sizeof(OptimizerParamState*));
        if (!states) {
            LOG_ERROR("Failed to allocate %s state", algo->name);
            return NULL;
        }
        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor)
                continue;
            OptimizerParamState* s = cml_calloc(1, sizeof(OptimizerParamState));
            if (!s)
                continue;
            for (int k = 0; k < algo->ninit; k++)
                s->buf[k] = optim_zeros_like(param->tensor);
            states[i] = s;
        }
        group->state = states;
    }

    if (algo->nslots == OPTIM_STATE_MAX_TENSORS && optimizer->amsgrad) {
        for (int i = 0; i < group->num_parameters; i++) {
            OptimizerParamState* s = group->state[i];
            Parameter* param       = group->parameters[i];
            if (s && !s->buf[OPTIM_STATE_MAX_TENSORS - 1] && param && param->tensor)
                s->buf[OPTIM_STATE_MAX_TENSORS - 1] = optim_zeros_like(param->tensor);
        }
    }
    return group->state;
}

/**
 * Free an optimizer, its groups and every per-parameter state tensor.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
void optimizer_free(Optimizer* optimizer) {
    if (!optimizer)
        return;

    extern void cml_untrack_optimizer(Optimizer*);
    cml_untrack_optimizer(optimizer);

    const OptimAlgo* algo = optim_algo(optimizer->name);
    if (optimizer->param_groups) {
        for (int i = 0; i < optimizer->num_param_groups; i++) {
            ParameterGroup* group = &optimizer->param_groups[i];
            cml_free(group->parameters);
            if (!group->state)
                continue;
            for (int j = 0; algo && j < group->num_parameters; j++) {
                OptimizerParamState* s = group->state[j];
                if (!s)
                    continue;
                for (int k = 0; k < algo->nslots; k++)
                    if (s->buf[k])
                        tensor_free(s->buf[k]);
                cml_free(s);
            }
            cml_free(group->state);
        }
        cml_free(optimizer->param_groups);
    }

    cml_free(optimizer);
}

/**
 * Append a parameter group with its own lr and weight decay; other hyperparameters default.
 * @param optimizer (Optimizer*)
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @return (int)
 */
int optimizer_add_param_group(Optimizer* optimizer, Parameter** parameters, int num_parameters,
                              float lr, float weight_decay) {
    if (!optimizer || !parameters || num_parameters <= 0) {
        LOG_ERROR("Invalid arguments to optimizer_add_param_group");
        return -1;
    }

    if (optimizer->num_param_groups >= optimizer->param_groups_capacity) {
        int new_capacity =
            optimizer->param_groups_capacity == 0 ? 4 : optimizer->param_groups_capacity * 2;
        ParameterGroup* new_groups =
            cml_realloc(optimizer->param_groups, (size_t)new_capacity * sizeof(ParameterGroup));
        if (!new_groups) {
            LOG_ERROR("Failed to allocate memory for parameter groups");
            return -1;
        }
        optimizer->param_groups          = new_groups;
        optimizer->param_groups_capacity = new_capacity;
    }

    ParameterGroup* group = &optimizer->param_groups[optimizer->num_param_groups];

    group->parameters = cml_malloc((size_t)num_parameters * sizeof(Parameter*));
    if (!group->parameters) {
        LOG_ERROR("Failed to allocate memory for parameter group parameters");
        return -1;
    }
    memcpy(group->parameters, parameters, (size_t)num_parameters * sizeof(Parameter*));
    group->num_parameters = num_parameters;

    group->lr           = lr;
    group->weight_decay = weight_decay;
    group->momentum     = 0.0f;
    group->beta1        = 0.9f;
    group->beta2        = 0.999f;
    group->epsilon      = 1e-8f;
    group->state        = NULL;
    group->step_count   = 0;

    optimizer->num_param_groups++;

    LOG_DEBUG("Added parameter group %d with %d parameters (lr=%.6f, wd=%.6f)",
              optimizer->num_param_groups - 1, num_parameters, (double)lr, (double)weight_decay);

    return 0;
}

/**
 * Expose the internal group array and/or its count through the out-params.
 * @param optimizer (Optimizer*)
 * @param groups (ParameterGroup**)
 * @param num_groups (int*)
 * @return (int)
 */
int optimizer_get_param_groups(Optimizer* optimizer, ParameterGroup** groups, int* num_groups) {
    if (!optimizer)
        return -1;

    if (num_groups)
        *num_groups = optimizer->num_param_groups;
    if (groups && optimizer->num_param_groups > 0)
        *groups = optimizer->param_groups;

    return 0;
}

/**
 * Group at `index`, or NULL when out of range.
 * @param optimizer (Optimizer*)
 * @param index (int)
 * @return (ParameterGroup*)
 */
ParameterGroup* optimizer_get_param_group(Optimizer* optimizer, int index) {
    if (!optimizer || index < 0 || index >= optimizer->num_param_groups)
        return NULL;
    return &optimizer->param_groups[index];
}

/**
 * Serialize every group's per-parameter state tensors to a checkpoint stream.
 * @param optimizer (Optimizer*)
 * @param f (FILE*)
 * @return (int)
 */
int optimizer_state_save(Optimizer* optimizer, FILE* f) {
    if (!optimizer || !f)
        return -1;

    const OptimAlgo* algo = optim_algo(optimizer->name);
    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group        = &optimizer->param_groups[g];
        OptimizerParamState** states = group->state;
        int32_t num_params           = group->num_parameters;
        fwrite(&num_params, sizeof(int32_t), 1, f);

        int nslots = 0;
        for (int p = 0; algo && states && p < num_params && nslots == 0; p++)
            if (states[p])
                nslots = algo->nslots;
        int32_t nslots32 = nslots;
        fwrite(&nslots32, sizeof(int32_t), 1, f);
        if (nslots == 0)
            continue;

        for (int p = 0; p < num_params; p++) {
            for (int s = 0; s < nslots; s++) {
                Tensor* t      = states[p] ? states[p]->buf[s] : NULL;
                uint64_t numel = 0;
                if (t) {
                    tensor_ensure_executed(t);
                    if (tensor_data_ptr(t))
                        numel = (uint64_t)t->numel;
                }
                fwrite(&numel, sizeof(uint64_t), 1, f);
                if (numel > 0)
                    fwrite(tensor_data_ptr(t), sizeof(float), (size_t)numel, f);
            }
        }
    }
    return 0;
}

/**
 * Restore per-parameter state tensors written by optimizer_state_save, skipping size mismatches.
 * @param optimizer (Optimizer*)
 * @param f (FILE*)
 * @return (int)
 */
int optimizer_state_load(Optimizer* optimizer, FILE* f) {
    if (!optimizer || !f)
        return -1;

    const OptimAlgo* algo = optim_algo(optimizer->name);
    int nslots_known      = algo ? algo->nslots : 0;

    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group = &optimizer->param_groups[g];
        int32_t num_params, nslots;
        if (fread(&num_params, sizeof(int32_t), 1, f) != 1)
            return 0;
        if (fread(&nslots, sizeof(int32_t), 1, f) != 1)
            return -1;
        if (num_params != group->num_parameters) {
            LOG_WARNING("optimizer_state_load: group %d param count mismatch (%d vs %d)", g,
                        num_params, group->num_parameters);
            return -1;
        }
        if (nslots == 0)
            continue;

        if (!group->state) {
            if (!algo)
                return -1;
            group->state = cml_calloc((size_t)num_params, sizeof(OptimizerParamState*));
            if (!group->state)
                return -1;
        }
        OptimizerParamState** states = group->state;

        for (int p = 0; p < num_params; p++) {
            if (!states[p]) {
                if (!algo)
                    return -1;
                states[p] = cml_calloc(1, sizeof(OptimizerParamState));
                if (!states[p])
                    return -1;
            }
            for (int s = 0; s < nslots; s++) {
                uint64_t numel;
                if (fread(&numel, sizeof(uint64_t), 1, f) != 1)
                    return -1;
                if (numel == 0)
                    continue;
                Tensor* t = s < nslots_known ? states[p]->buf[s] : NULL;
                if (!t && s < nslots_known) {
                    Parameter* param = group->parameters[p];
                    TensorConfig cfg = {.dtype      = DTYPE_FLOAT32,
                                        .device     = DEVICE_CPU,
                                        .has_dtype  = true,
                                        .has_device = true};
                    if (param && param->tensor && param->tensor->numel == (size_t)numel) {
                        t = optim_zeros(param->tensor->shape, param->tensor->ndim, &cfg);
                    } else {
                        int shape1[1] = {(int)numel};
                        t             = optim_zeros(shape1, 1, &cfg);
                    }
                    if (!t)
                        return -1;
                    states[p]->buf[s] = t;
                }
                if (t && t->numel == (size_t)numel && tensor_data_ptr(t)) {
                    if (fread(tensor_data_ptr(t), sizeof(float), (size_t)numel, f) != (size_t)numel)
                        return -1;
                } else if (fseek(f, (long)(numel * sizeof(float)), SEEK_CUR) != 0) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

/**
 * Built-in StepLR decay: scale each group's lr by gamma every step_size steps.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void optimizer_apply_lr_schedule(Optimizer* optimizer) {
    if (optimizer->lr_scheduler_step_size <= 0)
        return;

    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group = &optimizer->param_groups[g];
        if (group->step_count > 0 && group->step_count % optimizer->lr_scheduler_step_size == 0)
            group->lr *= optimizer->lr_scheduler_gamma;
    }
}

/**
 * Under FUSE_OPTIM, realize every gradient in one backward-graph pass before the update.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void optim_fuse_realize_grads(Optimizer* optimizer) {
    if (!cml_flag_enabled(CML_FLAG_FUSE_OPTIM))
        return;
    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group = &optimizer->param_groups[g];
        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor || !param->requires_grad)
                continue;
            Tensor* grad = tensor_get_grad(param->tensor);
            if (grad && grad->ir_context && !grad->is_executed) {
                cml_ir_execute(grad->ir_context);
                return;
            }
        }
    }
}

/**
 * Clip every parameter group's gradients to the optimizer's global norm, if one is set.
 * @param optimizer Optimizer* - optimizer whose grads are clipped
 * @return void
 */
static void optimizer_apply_grad_clip(Optimizer* optimizer) {
    if (optimizer->grad_clip_norm > 0.0f)
        optimizer_clip_grad_norm(optimizer->param_groups, optimizer->num_param_groups,
                                 optimizer->grad_clip_norm);
}

/**
 * Run the optimizer's update, then the StepLR decay and metrics capture.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
void optimizer_step(Optimizer* optimizer) {
    if (!optimizer || !optimizer->step)
        return;

    optim_fuse_realize_grads(optimizer);
    optimizer_apply_grad_clip(optimizer);
    uint64_t fp_mode = cml_fp_flush_subnormals();
    optimizer->step(optimizer);
    cml_fp_mode_set(fp_mode);
    optimizer_apply_lr_schedule(optimizer);
    training_metrics_auto_capture_optimizer(optimizer);
}

/**
 * Attach a TrainingMetrics sink for auto-capture during step.
 * @param optimizer (Optimizer*)
 * @param metrics (void*)
 * @return (void)
 */
void optimizer_set_metrics(Optimizer* optimizer, void* metrics) {
    if (!optimizer) {
        LOG_ERROR("Invalid optimizer");
        return;
    }
    optimizer->training_metrics = metrics;
}

/**
 * Clear all parameter gradients via the optimizer's zero-grad callback.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
void optimizer_zero_grad(Optimizer* optimizer) {
    if (!optimizer || !optimizer->zero_grad)
        return;

    optimizer->zero_grad(optimizer);
    training_metrics_mark_zero_grad();
}

/**
 * Step count of the first parameter group, or 0 when there are none.
 * @param optimizer (Optimizer*)
 * @return (int)
 */
int optimizer_get_step_count(Optimizer* optimizer) {
    if (!optimizer || optimizer->num_param_groups == 0)
        return 0;
    return optimizer->param_groups[0].step_count;
}

/**
 * Set the learning rate on every parameter group.
 * @param optimizer (Optimizer*)
 * @param lr (float)
 * @return (void)
 */
void optimizer_set_lr(Optimizer* optimizer, float lr) {
    if (!optimizer)
        return;

    for (int i = 0; i < optimizer->num_param_groups; i++)
        optimizer->param_groups[i].lr = lr;

    LOG_DEBUG("Set learning rate to %.6f for all %d parameter groups", (double)lr,
              optimizer->num_param_groups);
}

/**
 * Set the learning rate of a single group; no-op on an out-of-range index.
 * @param optimizer (Optimizer*)
 * @param group_index (int)
 * @param lr (float)
 * @return (void)
 */
void optimizer_set_group_lr(Optimizer* optimizer, int group_index, float lr) {
    if (!optimizer || group_index < 0 || group_index >= optimizer->num_param_groups) {
        LOG_WARNING("Invalid group index %d for optimizer with %d groups", group_index,
                    optimizer ? optimizer->num_param_groups : 0);
        return;
    }

    optimizer->param_groups[group_index].lr = lr;
    LOG_DEBUG("Set learning rate to %.6f for parameter group %d", (double)lr, group_index);
}

/**
 * Learning rate of one group, or 0 on an out-of-range index.
 * @param optimizer (Optimizer*)
 * @param group_index (int)
 * @return (float)
 */
float optimizer_get_group_lr(Optimizer* optimizer, int group_index) {
    if (!optimizer || group_index < 0 || group_index >= optimizer->num_param_groups) {
        LOG_WARNING("Invalid group index %d for optimizer with %d groups", group_index,
                    optimizer ? optimizer->num_param_groups : 0);
        return 0.0f;
    }
    return optimizer->param_groups[group_index].lr;
}

/**
 * Configure the built-in StepLR decay (step_size <= 0 disables it).
 * @param optimizer (Optimizer*)
 * @param step_size (int)
 * @param gamma (float)
 * @return (void)
 */
void optimizer_set_lr_scheduler(Optimizer* optimizer, int step_size, float gamma) {
    if (!optimizer)
        return;
    optimizer->lr_scheduler_step_size = step_size;
    optimizer->lr_scheduler_gamma     = gamma;
}

/**
 * Set the global gradient-norm clip threshold (0 disables clipping).
 * @param optimizer (Optimizer*)
 * @param norm (float)
 * @return (void)
 */
void optimizer_set_grad_clip_norm(Optimizer* optimizer, float norm) {
    if (optimizer)
        optimizer->grad_clip_norm = norm;
}

/**
 * Global L2 gradient norm across groups, scaling gradients down to max_norm when exceeded.
 * @param groups (const ParameterGroup*)
 * @param num_groups (int)
 * @param max_norm (float)
 * @return (float)
 */
float optimizer_clip_grad_norm(const ParameterGroup* groups, int num_groups, float max_norm) {
    double sumsq = 0.0;
    for (int g = 0; g < num_groups; g++)
        for (int i = 0; i < groups[g].num_parameters; i++) {
            Parameter* p   = groups[g].parameters[i];
            Tensor* grad   = p && p->tensor ? tensor_get_grad(p->tensor) : NULL;
            const void* gd = grad ? tensor_data_ptr(grad) : NULL;
            for (size_t j = 0; gd && j < grad->numel; j++) {
                double v = cml_load_f64(gd, j, grad->dtype);
                sumsq += v * v;
            }
        }
    double norm = sqrt(sumsq);
    if (max_norm <= 0.0f || norm <= (double)max_norm)
        return (float)norm;

    double scale = (double)max_norm / (norm + 1e-6);
    for (int g = 0; g < num_groups; g++)
        for (int i = 0; i < groups[g].num_parameters; i++) {
            Parameter* p = groups[g].parameters[i];
            Tensor* grad = p && p->tensor ? tensor_get_grad(p->tensor) : NULL;
            void* gd     = grad ? tensor_data_ptr(grad) : NULL;
            for (size_t j = 0; gd && j < grad->numel; j++)
                cml_store_f64(gd, j, grad->dtype, cml_load_f64(gd, j, grad->dtype) * scale);
        }
    return (float)norm;
}

/**
 * Toggle the AMSGrad variant for Adam-family optimizers.
 * @param optimizer (Optimizer*)
 * @param amsgrad (bool)
 * @return (void)
 */
void optimizer_set_amsgrad(Optimizer* optimizer, bool amsgrad) {
    if (optimizer)
        optimizer->amsgrad = amsgrad;
}

/**
 * Optimizer name, or NULL when `optimizer` is NULL.
 * @param optimizer (Optimizer*)
 * @return (const char*)
 */
const char* optimizer_get_name(Optimizer* optimizer) { return optimizer ? optimizer->name : NULL; }

/**
 * Total parameter count summed across all groups.
 * @param optimizer (Optimizer*)
 * @return (int)
 */
int optimizer_get_total_parameters(Optimizer* optimizer) {
    if (!optimizer)
        return 0;

    int total = 0;
    for (int i = 0; i < optimizer->num_param_groups; i++)
        total += optimizer->param_groups[i].num_parameters;
    return total;
}

/**
 * Print the optimizer and its per-group parameter counts and rates.
 * @param optimizer (Optimizer*)
 * @param indent (int)
 * @return (void)
 */
void optimizer_print_summary(Optimizer* optimizer, int indent) {
    if (!optimizer)
        return;

    for (int i = 0; i < indent; i++)
        printf("  ");
    printf("Optimizer: %s (Parameter Groups: %d, Total Parameters: %d)\n", optimizer->name,
           optimizer->num_param_groups, optimizer_get_total_parameters(optimizer));

    for (int i = 0; i < optimizer->num_param_groups; i++) {
        ParameterGroup* group = &optimizer->param_groups[i];
        for (int j = 0; j < indent + 1; j++)
            printf("  ");
        printf("Group %d: %d parameters, lr=%.6f, wd=%.6f\n", i, group->num_parameters,
               (double)group->lr, (double)group->weight_decay);
    }
}

/**
 * True when the built-in StepLR decay is configured.
 * @param optimizer (Optimizer*)
 * @return (bool)
 */
bool optimizer_supports_lr_scheduling(Optimizer* optimizer) {
    return optimizer && optimizer->lr_scheduler_step_size > 0;
}

/**
 * True when a gradient-norm clip threshold is set.
 * @param optimizer (Optimizer*)
 * @return (bool)
 */
bool optimizer_supports_grad_clipping(Optimizer* optimizer) {
    return optimizer && optimizer->grad_clip_norm > 0.0f;
}

/**
 * In-place SGD over every host-ready parameter (dampening 0, no Nesterov), no IR nodes.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void sgd_step_host(Optimizer* optimizer) {
    for (int g_idx = 0; g_idx < optimizer->num_param_groups; g_idx++) {
        ParameterGroup* group        = &optimizer->param_groups[g_idx];
        OptimizerParamState** states = optim_group_state(optimizer, group);
        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor || !param->requires_grad)
                continue;
            Tensor* t    = param->tensor;
            Tensor* grad = tensor_get_grad(t);
            if (!optim_host_ready(t, grad))
                continue;
            param_update(optimizer, group, states ? states[i] : NULL, (float*)tensor_data_ptr(t),
                         grad->data, t->numel, group->step_count + 1);
        }
        group->step_count++;
    }
}

/**
 * SGD update: in place when grads are host-ready, else one uop_sgd_step IR node per parameter.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void sgd_step(Optimizer* optimizer) {
    if (!optimizer)
        return;

    bool fuse = cml_flag_enabled(CML_FLAG_FUSE_OPTIM);
    if (!fuse && grads_host_ready(optimizer)) {
        sgd_step_host(optimizer);
        return;
    }

    int total = optimizer_get_total_parameters(optimizer);

    Tensor** pending_dst = NULL;
    Tensor** pending_upd = NULL;
    int pending_n        = 0;
    if (fuse && total > 0) {
        pending_dst = (Tensor**)cml_malloc(sizeof(Tensor*) * (size_t)total);
        pending_upd = (Tensor**)cml_malloc(sizeof(Tensor*) * (size_t)total);
        if (!pending_dst || !pending_upd) {
            cml_free(pending_dst);
            cml_free(pending_upd);
            pending_dst = pending_upd = NULL;
            fuse                      = false;
        }
    }

    for (int g_idx = 0; g_idx < optimizer->num_param_groups; g_idx++) {
        ParameterGroup* group        = &optimizer->param_groups[g_idx];
        OptimizerParamState** states = optim_group_state(optimizer, group);

        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor || !param->requires_grad)
                continue;

            Tensor* tensor = param->tensor;
            Tensor* grad   = tensor_get_grad(tensor);
            if (!grad)
                continue;

            Tensor* mom_buf =
                (group->momentum > 0.0f && states && states[i]) ? states[i]->buf[0] : NULL;
            SgdStepParams sp = {
                .lr           = group->lr,
                .momentum     = group->momentum,
                .weight_decay = group->weight_decay,
                .dampening    = 0.0f,
                .nesterov     = false,
            };
            Tensor* new_p = uop_sgd_step(tensor, grad, mom_buf, &sp);
            if (!new_p)
                continue;

            if (fuse) {
                pending_dst[pending_n] = tensor;
                pending_upd[pending_n] = new_p;
                pending_n++;
            } else {
                adopt_param_data(tensor, new_p);
            }
        }

        group->step_count++;
    }

    if (fuse) {
        if (pending_n > 0)
            tensor_ensure_executed(pending_upd[pending_n - 1]);
        for (int k = 0; k < pending_n; k++)
            adopt_param_data(pending_dst[k], pending_upd[k]);
        cml_free(pending_dst);
        cml_free(pending_upd);
    }
}

/**
 * SGD step with no IR-node allocation for the static-graph loop; other optimizers fall back.
 * @param optimizer (Optimizer*)
 * @return (int)
 */
int optimizer_step_inplace(Optimizer* optimizer) {
    if (!optimizer)
        return 0;
    if (!optimizer->name || strcmp(optimizer->name, "SGD") != 0) {
        optimizer_step(optimizer);
        return 0;
    }
    optimizer_apply_grad_clip(optimizer);
    sgd_step_host(optimizer);
    return 1;
}

/**
 * True if grads are host-ready and every Adam moment buffer is allocated.
 * @param optimizer (Optimizer*)
 * @return (bool)
 */
static bool adam_can_step_inplace(Optimizer* optimizer) {
    if (!grads_host_ready(optimizer))
        return false;
    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group        = &optimizer->param_groups[g];
        OptimizerParamState** states = optim_group_state(optimizer, group);
        if (!states)
            return false;
        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor || !param->requires_grad)
                continue;
            OptimizerParamState* s = states[i];
            int need               = optimizer->amsgrad ? 3 : 2;
            if (!s)
                return false;
            for (int k = 0; k < need; k++)
                if (!s->buf[k] || !s->buf[k]->data)
                    return false;
        }
    }
    return true;
}

/**
 * Adam update, in place or via uop_adam_step IR nodes.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void adam_step(Optimizer* optimizer) {
    if (!optimizer)
        return;

    bool inplace = !cml_flag_enabled(CML_FLAG_FUSE_OPTIM) && adam_can_step_inplace(optimizer);

    for (int g_idx = 0; g_idx < optimizer->num_param_groups; g_idx++) {
        ParameterGroup* group        = &optimizer->param_groups[g_idx];
        OptimizerParamState** states = optim_group_state(optimizer, group);
        if (!states)
            continue;
        int step = group->step_count + 1;

        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (!param || !param->tensor || !param->requires_grad)
                continue;

            Tensor* tensor = param->tensor;
            Tensor* grad   = tensor_get_grad(tensor);
            if (!grad || !states[i])
                continue;
            Tensor* max_sq = optimizer->amsgrad ? states[i]->buf[2] : NULL;

            if (inplace) {
                param_update(optimizer, group, states[i], (float*)tensor_data_ptr(tensor),
                             grad->data, tensor->numel, step);
                continue;
            }

            AdamStepParams ap = {
                .lr           = group->lr,
                .beta1        = group->beta1,
                .beta2        = group->beta2,
                .eps          = group->epsilon,
                .weight_decay = group->weight_decay,
                .step         = step,
                .amsgrad      = optimizer->amsgrad,
            };
            Tensor* new_p =
                uop_adam_step(tensor, grad, states[i]->buf[0], states[i]->buf[1], max_sq, &ap);
            if (new_p)
                adopt_param_data(tensor, new_p);
        }

        group->step_count++;
    }
}

/**
 * Update every float32 CPU parameter of every group with the optimizer's own rule.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void host_step(Optimizer* optimizer) {
    const OptimAlgo* algo = optimizer ? optim_algo(optimizer->name) : NULL;
    if (!algo)
        return;

    for (int g_idx = 0; g_idx < optimizer->num_param_groups; g_idx++) {
        ParameterGroup* group        = &optimizer->param_groups[g_idx];
        OptimizerParamState** states = optim_group_state(optimizer, group);
        bool stateless               = algo->momentum_state && group->momentum <= 0.0f;
        if (!states && !stateless)
            continue;
        int step = group->step_count + 1;

        for (int i = 0; i < group->num_parameters; i++) {
            float* grad_data;
            size_t numel;
            float* param_data = optim_param_buffers(group, i, &grad_data, &numel);
            if (!param_data || (states && !states[i]))
                continue;
            param_update(optimizer, group, states ? states[i] : NULL, param_data, grad_data, numel,
                         step);
        }

        group->step_count++;
    }
}

/**
 * Default zero-grad: clear the gradient of every parameter in every group.
 * @param optimizer (Optimizer*)
 * @return (void)
 */
static void generic_zero_grad(Optimizer* optimizer) {
    if (!optimizer)
        return;

    for (int g_idx = 0; g_idx < optimizer->num_param_groups; g_idx++) {
        ParameterGroup* group = &optimizer->param_groups[g_idx];
        for (int i = 0; i < group->num_parameters; i++) {
            Parameter* param = group->parameters[i];
            if (param && param->tensor)
                tensor_zero_grad(param->tensor);
        }
    }
}

/**
 * Create optimizer `name` with one parameter group and return that group, or NULL on failure.
 * @param out (Optimizer**)
 * @param name (const char*)
 * @param step (StepFn)
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @return (ParameterGroup*)
 */
static ParameterGroup* optim_new(Optimizer** out, const char* name, StepFn step,
                                 Parameter** parameters, int num_parameters, float lr,
                                 float weight_decay) {
    *out = optimizer_create(name, step, generic_zero_grad);
    if (!*out)
        return NULL;

    if (optimizer_add_param_group(*out, parameters, num_parameters, lr, weight_decay) != 0) {
        error_stack_push(CM_OPERATION_FAILED, "Failed to add parameter group to optimizer",
                         __FILE__, __LINE__, __func__);
        optimizer_free(*out);
        *out = NULL;
        return NULL;
    }

    return &(*out)->param_groups[0];
}

/**
 * Create an Adam-family optimizer; non-positive betas/epsilon take 0.9, 0.999 and `eps_default`.
 * @param name (const char*)
 * @param step (StepFn)
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param epsilon (float)
 * @param eps_default (float)
 * @return (Optimizer*)
 */
static Optimizer* optim_new_adam_family(const char* name, StepFn step, Parameter** parameters,
                                        int num_parameters, float lr, float weight_decay,
                                        float beta1, float beta2, float epsilon,
                                        float eps_default) {
    Optimizer* optimizer;
    ParameterGroup* group =
        optim_new(&optimizer, name, step, parameters, num_parameters, lr, weight_decay);
    if (group) {
        group->beta1   = beta1 > 0.0f ? beta1 : 0.9f;
        group->beta2   = beta2 > 0.0f ? beta2 : 0.999f;
        group->epsilon = epsilon > 0.0f ? epsilon : eps_default;
    }
    return optimizer;
}

/**
 * Create an SGD optimizer with the given lr, momentum and weight decay.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param momentum (float)
 * @param weight_decay (float)
 * @return (Optimizer*)
 */
Optimizer* optim_sgd(Parameter** parameters, int num_parameters, float lr, float momentum,
                     float weight_decay) {
    Optimizer* optimizer;
    ParameterGroup* group =
        optim_new(&optimizer, "SGD", sgd_step, parameters, num_parameters, lr, weight_decay);
    if (group)
        group->momentum = momentum;
    return optimizer;
}

/**
 * Create an Adam optimizer (L2 weight decay folded into the gradient).
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_adam(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                      float beta1, float beta2, float epsilon) {
    return optim_new_adam_family("Adam", adam_step, parameters, num_parameters, lr, weight_decay,
                                 beta1, beta2, epsilon, 1e-8f);
}

/**
 * Create an AdamW optimizer (decoupled weight decay).
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_adamw(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                       float beta1, float beta2, float epsilon) {
    return optim_new_adam_family("AdamW", host_step, parameters, num_parameters, lr, weight_decay,
                                 beta1, beta2, epsilon, 1e-8f);
}

/**
 * Create a Nadam optimizer.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_nadam(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                       float beta1, float beta2, float epsilon) {
    return optim_new_adam_family("Nadam", host_step, parameters, num_parameters, lr, weight_decay,
                                 beta1, beta2, epsilon, 1e-8f);
}

/**
 * Create an AdaMax optimizer.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_adamax(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                        float beta1, float beta2, float epsilon) {
    return optim_new_adam_family("AdaMax", host_step, parameters, num_parameters, lr, weight_decay,
                                 beta1, beta2, epsilon, 1e-8f);
}

/**
 * Create a LAMB optimizer (epsilon defaults to 1e-6).
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_lamb(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                      float beta1, float beta2, float epsilon) {
    return optim_new_adam_family("LAMB", host_step, parameters, num_parameters, lr, weight_decay,
                                 beta1, beta2, epsilon, 1e-6f);
}

/**
 * Create an RMSprop optimizer; `alpha` (default 0.99) is stored in beta1.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param alpha (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_rmsprop(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                         float alpha, float epsilon) {
    Optimizer* optimizer;
    ParameterGroup* group =
        optim_new(&optimizer, "RMSprop", host_step, parameters, num_parameters, lr, weight_decay);
    if (group) {
        group->beta1   = alpha > 0.0f ? alpha : 0.99f;
        group->epsilon = epsilon > 0.0f ? epsilon : 1e-8f;
    }
    return optimizer;
}

/**
 * Create an Adagrad optimizer (epsilon defaults to 1e-8).
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param weight_decay (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_adagrad(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                         float epsilon) {
    Optimizer* optimizer;
    ParameterGroup* group =
        optim_new(&optimizer, "Adagrad", host_step, parameters, num_parameters, lr, weight_decay);
    if (group)
        group->epsilon = epsilon > 0.0f ? epsilon : 1e-8f;
    return optimizer;
}

/**
 * Create an AdaDelta optimizer; `rho` (default 0.9) is stored in beta1 and lr is fixed at 1.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param rho (float)
 * @param weight_decay (float)
 * @param epsilon (float)
 * @return (Optimizer*)
 */
Optimizer* optim_adadelta(Parameter** parameters, int num_parameters, float rho, float weight_decay,
                          float epsilon) {
    Optimizer* optimizer;
    ParameterGroup* group = optim_new(&optimizer, "AdaDelta", host_step, parameters, num_parameters,
                                      1.0f, weight_decay);
    if (group) {
        group->beta1   = rho > 0.0f ? rho : 0.9f;
        group->epsilon = epsilon > 0.0f ? epsilon : 1e-6f;
    }
    return optimizer;
}

/**
 * Create a LARS optimizer; momentum defaults to 0.9 and the trust coefficient (in epsilon) to 0.02.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param momentum (float)
 * @param weight_decay (float)
 * @param trust_coefficient (float)
 * @return (Optimizer*)
 */
Optimizer* optim_lars(Parameter** parameters, int num_parameters, float lr, float momentum,
                      float weight_decay, float trust_coefficient) {
    Optimizer* optimizer;
    ParameterGroup* group =
        optim_new(&optimizer, "LARS", host_step, parameters, num_parameters, lr, weight_decay);
    if (group) {
        group->momentum = momentum > 0.0f ? momentum : 0.9f;
        group->epsilon  = trust_coefficient > 0.0f ? trust_coefficient : 0.02f;
    }
    return optimizer;
}

/**
 * Create a Muon optimizer; momentum defaults to 0.95.
 * @param parameters (Parameter**)
 * @param num_parameters (int)
 * @param lr (float)
 * @param momentum (float)
 * @param weight_decay (float)
 * @param nesterov (bool)
 * @return (Optimizer*)
 */
Optimizer* optim_muon(Parameter** parameters, int num_parameters, float lr, float momentum,
                      float weight_decay, bool nesterov) {
    Optimizer* optimizer;
    ParameterGroup* group =
        optim_new(&optimizer, "Muon", host_step, parameters, num_parameters, lr, weight_decay);
    if (group)
        group->momentum = momentum > 0.0f ? momentum : 0.95f;
    if (optimizer)
        optimizer->nesterov = nesterov;
    return optimizer;
}

/**
 * Collect the trainable parameters of `model` into a newly allocated array.
 * @param model (Module*)
 * @param params (Parameter***)
 * @param num_params (int*)
 * @return (int)
 */
static int optim_model_params(Module* model, Parameter*** params, int* num_params) {
    *params     = NULL;
    *num_params = 0;
    if (!model)
        return -1;
    return module_collect_parameters(model, params, num_params, true);
}

/**
 * Build an Adam optimizer over all trainable parameters of `model` and track it for cleanup.
 * @param model (Module*)
 * @param lr (float)
 * @param weight_decay (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param eps (float)
 * @return (Optimizer*)
 */
Optimizer* optim_adam_for_model(Module* model, float lr, float weight_decay, float beta1,
                                float beta2, float eps) {
    Parameter** params;
    int num_params;
    if (optim_model_params(model, &params, &num_params) != 0)
        return NULL;

    Optimizer* optimizer = optim_adam(params, num_params, lr, weight_decay, beta1, beta2, eps);
    cml_free(params);

    if (optimizer) {
        extern void cml_track_optimizer(Optimizer*);
        cml_track_optimizer(optimizer);
    }
    return optimizer;
}

/**
 * Build an SGD optimizer over all trainable parameters of `model`.
 * @param model (Module*)
 * @param lr (float)
 * @param momentum (float)
 * @param weight_decay (float)
 * @return (Optimizer*)
 */
Optimizer* optim_sgd_for_model(Module* model, float lr, float momentum, float weight_decay) {
    Parameter** params;
    int num_params;
    if (optim_model_params(model, &params, &num_params) != 0)
        return NULL;

    Optimizer* optimizer = optim_sgd(params, num_params, lr, momentum, weight_decay);
    cml_free(params);
    return optimizer;
}
