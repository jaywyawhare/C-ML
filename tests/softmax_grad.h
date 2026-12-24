#ifndef CML_TEST_SOFTMAX_GRAD_H
#define CML_TEST_SOFTMAX_GRAD_H

#include "cml.h"
#include "autograd/autograd.h"
#include "ops/uops.h"
#include "test_harness.h"

#define ROWS 2
#define D 5

static float X0[ROWS * D] = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.6f, -0.1f, 0.0f, 0.4f};

/**
 * MSE(op(X0), target); with grad set, backpropagates and copies the input gradient.
 * @param op (Tensor* (*)(Tensor*))
 * @param target (const float*)
 * @param grad (float*) - may be NULL
 * @return (float) loss, or 0 with grad set
 */
static float loss_value(Tensor* (*op)(Tensor*), const float* target, float* grad) {
    int s[]          = {ROWS, D};
    Tensor* x        = cml_tensor(X0, s, 2, &cpu_f32);
    x->requires_grad = grad != NULL;
    Tensor* y        = cml_tensor((float*)target, s, 2, &cpu_f32);
    Tensor* out      = op(x);
    Tensor* loss     = cml_nn_mse_loss(out, y);
    float v          = 0.0f;
    if (grad) {
        cml_backward(loss, NULL, false, false);
        copy_grad(grad, x, ROWS * D);
    } else {
        v = tensor_get_float(loss, 0);
    }
    tensor_free(loss);
    tensor_free(out);
    tensor_free(y);
    tensor_free(x);
    cml_reset_ir_context();
    return v;
}

/**
 * Largest gap between the analytic and finite-difference input gradients of loss_value.
 * @param op (Tensor* (*)(Tensor*))
 * @param target (const float*)
 * @return (float)
 */
static float max_grad_gap(Tensor* (*op)(Tensor*), const float* target) {
    float analytic[ROWS * D], maxdiff;
    loss_value(op, target, analytic);
    MAX_GRAD_DIFF(maxdiff, X0, analytic, ROWS * D, 1e-3f, loss_value(op, target, NULL));
    return maxdiff;
}

#endif
