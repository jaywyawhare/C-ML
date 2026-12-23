#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "autograd/autograd.h"
#include "test_harness.h"

#define N 4
static float P0[N]  = {0.8f, 0.2f, 0.9f, 0.1f};
static float TGT[N] = {1.0f, 0.0f, 1.0f, 0.0f};

/**
 * Dice loss of P0; with grad set, backpropagates and copies the input gradient.
 * @param grad (float*) - may be NULL
 * @return (float) loss, or 0 with grad set
 */
static float loss_value(float* grad) {
    int s[]          = {1, N};
    Tensor* p        = cml_tensor(P0, s, 2, &cpu_f32);
    p->requires_grad = grad != NULL;
    Tensor* y        = cml_tensor(TGT, s, 2, &cpu_f32);
    Tensor* loss     = cml_nn_dice_loss(p, y, 1.0f);
    float v          = 0.0f;
    if (grad) {
        cml_backward(loss, NULL, false, false);
        copy_grad(grad, p, N);
    } else {
        v = tensor_get_float(loss, 0);
    }
    tensor_free(loss);
    tensor_free(p);
    tensor_free(y);
    cml_reset_ir_context();
    return v;
}

static int test_forward(void) { return fabsf(loss_value(NULL) - 0.12f) < 1e-5f; }

static int test_gradient(void) {
    float analytic[N];
    loss_value(analytic);
    int ok = 1;
    for (int i = 0; i < N; i++) {
        float num;
        CENTRAL_DIFF(num, P0[i], 1e-3f, loss_value(NULL));
        ok &= fabsf(num - analytic[i]) < 1e-2f;
    }
    return ok;
}

int main(void) {
    cml_init();
    printf("=== soft Dice loss ===\n");
    TEST(forward);
    TEST(gradient);
    cml_cleanup();
    return TEST_SUMMARY();
}
