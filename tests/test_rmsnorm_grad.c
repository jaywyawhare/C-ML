#include <math.h>
#include <stdio.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "ops/uops.h"
#include "test_harness.h"

#define ROWS 2
#define D 5
#define EPS 1e-5f

static float X0[ROWS * D]  = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.6f, -0.1f, 0.0f, 0.4f};
static float W0[D]         = {1.1f, 0.9f, 1.0f, 1.2f, 0.8f};
static float TGT[ROWS * D] = {0.1f, 0.2f, -0.3f, 0.0f, 0.15f, -0.2f, 0.1f, 0.3f, -0.1f, 0.05f};

/**
 * MSE(rmsnorm(X0, W0), TGT); with gx set, backpropagates and copies both gradients.
 * @param gx (float*) - may be NULL
 * @param gw (float*)
 * @return (float) loss, or 0 with gx set
 */
static float loss_value(float* gx, float* gw) {
    int xs[] = {ROWS, D}, ws[] = {D}, ts[] = {ROWS, D};
    Tensor* x        = cml_tensor(X0, xs, 2, &cpu_f32);
    x->requires_grad = gx != NULL;
    Tensor* w        = cml_tensor(W0, ws, 1, &cpu_f32);
    w->requires_grad = gx != NULL;
    Tensor* y        = cml_tensor(TGT, ts, 2, &cpu_f32);
    Tensor* out      = uop_rmsnorm(x, w, EPS);
    Tensor* loss     = cml_nn_mse_loss(out, y);
    float v          = 0.0f;
    if (gx) {
        cml_backward(loss, NULL, false, false);
        copy_grad(gx, x, ROWS * D);
        copy_grad(gw, w, D);
    } else {
        v = tensor_get_float(loss, 0);
    }
    tensor_free(loss);
    tensor_free(out);
    tensor_free(y);
    tensor_free(w);
    tensor_free(x);
    cml_reset_ir_context();
    return v;
}

static int check(void) {
    float analytic_x[ROWS * D], analytic_w[D], dx, dw;
    loss_value(analytic_x, analytic_w);
    MAX_GRAD_DIFF(dx, X0, analytic_x, ROWS * D, 1e-3f, loss_value(NULL, NULL));
    MAX_GRAD_DIFF(dw, W0, analytic_w, D, 1e-3f, loss_value(NULL, NULL));
    int pass = (dx < 1e-2f) && (dw < 1e-2f);
    printf("  input grad maxdiff=%.3e  weight grad maxdiff=%.3e  %s\n", (double)dx, (double)dw,
           pass ? "PASS" : "FAIL");
    return pass;
}

int main(void) {
    cml_init();
    printf("Fused RMSNorm gradient check\n");
    int ok = check();
    printf(ok ? "Fused RMSNorm gradient check passed.\n" : "FAILED.\n");
    return ok ? 0 : 1;
}
