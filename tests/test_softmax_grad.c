#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "ops/uops.h"
#include "test_harness.h"

#define ROWS 2
#define D 5

static float X0[ROWS * D]  = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.6f, -0.1f, 0.0f, 0.4f};
static float TGT[ROWS * D] = {0.1f, 0.2f, 0.3f, 0.25f, 0.15f, 0.2f, 0.1f, 0.3f, 0.2f, 0.2f};

/**
 * MSE(op(X0), TGT); with grad set, backpropagates and copies the input gradient.
 * @param grad (float*) - may be NULL
 * @return (float) loss, or 0 with grad set
 */
static float loss_value(float* grad) {
    int s[]          = {ROWS, D};
    Tensor* x        = cml_tensor(X0, s, 2, &cpu_f32);
    x->requires_grad = grad != NULL;
    Tensor* y        = cml_tensor(TGT, s, 2, &cpu_f32);
    Tensor* out      = uop_softmax(x, -1);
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

int main(void) {
    cml_init();
    printf("Fused softmax gradient check\n");

    float analytic[ROWS * D], maxdiff;
    loss_value(analytic);
    MAX_GRAD_DIFF(maxdiff, X0, analytic, ROWS * D, 1e-3f, loss_value(NULL));

    int pass = maxdiff < 1e-2f;
    printf("  input grad maxdiff=%.3e %s\n", (double)maxdiff, pass ? "PASS" : "FAIL");
    printf(pass ? "Fused softmax gradient check passed.\n" : "FAILED.\n");
    return pass ? 0 : 1;
}
