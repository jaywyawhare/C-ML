#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "nn/layers/layernorm.h"
#include "test_harness.h"

#define ROWS 2
#define D 5

static float X0[ROWS * D]  = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.6f, -0.1f, 0.0f, 0.4f};
static float TGT[ROWS * D] = {0.1f, 0.2f, -0.3f, 0.0f, 0.15f, -0.2f, 0.1f, 0.3f, -0.1f, 0.05f};

/**
 * MSE(ln(X0), TGT); with gx set, backpropagates and copies the input and weight gradients.
 * @param ln (LayerNorm*)
 * @param gx (float*) - may be NULL
 * @param gw (float*)
 * @return (float) loss, or 0 with gx set
 */
static float loss_value(LayerNorm* ln, float* gx, float* gw) {
    int s[]          = {ROWS, D};
    Tensor* x        = cml_tensor(X0, s, 2, &cpu_f32);
    x->requires_grad = gx != NULL;
    Tensor* y        = cml_tensor(TGT, s, 2, &cpu_f32);
    Tensor* out      = module_forward((Module*)ln, x);
    Tensor* loss     = cml_nn_mse_loss(out, y);
    float v          = 0.0f;
    if (gx) {
        cml_backward(loss, NULL, false, false);
        copy_grad(gx, x, ROWS * D);
        copy_grad(gw, ln->weight->tensor, D);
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

static int check(void) {
    LayerNorm* ln = cml_nn_layernorm(D, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU);
    float* gw     = (float*)ln->weight->tensor->data;
    float* gb     = (float*)ln->bias->tensor->data;
    for (int j = 0; j < D; j++) {
        gw[j] = 1.0f + 0.1f * (float)(j - 2);
        gb[j] = 0.05f * (float)(j - 2);
    }

    float analytic_x[ROWS * D], analytic_w[D], dx, dw;
    tensor_zero_grad(ln->weight->tensor);
    loss_value(ln, analytic_x, analytic_w);
    MAX_GRAD_DIFF(dx, X0, analytic_x, ROWS * D, 1e-3f, loss_value(ln, NULL, NULL));
    MAX_GRAD_DIFF(dw, gw, analytic_w, D, 1e-3f, loss_value(ln, NULL, NULL));
    module_free((Module*)ln);
    int pass = (dx < 1e-2f) && (dw < 1e-2f);
    printf("  input grad maxdiff=%.3e  weight grad maxdiff=%.3e  %s\n", (double)dx, (double)dw,
           pass ? "PASS" : "FAIL");
    return pass;
}

int main(void) {
    cml_init();
    printf("Fused LayerNorm gradient check\n");
    int ok = check();
    printf(ok ? "Fused LayerNorm gradient check passed.\n" : "FAILED.\n");
    return ok ? 0 : 1;
}
