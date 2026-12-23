#include "cml.h"
#include "test_require.h"
#include <math.h>
#include <stdio.h>

static const TensorConfig F32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Run sigmoid and BCE on logits and backpropagate.
 * @param logits (float*)
 * @param targets (float*)
 * @param n (int)
 * @param loss_out (float*)
 * @return (Tensor*) - logit leaf with its realized gradient
 */
static Tensor* bce_grad(float* logits, float* targets, int n, float* loss_out) {
    int shape[1] = {n};
    Tensor* x    = tensor_from_data(logits, shape, 1, &F32);
    Tensor* y    = tensor_from_data(targets, shape, 1, &F32);
    REQUIRE(x && y);
    x->requires_grad = true;
    Tensor* loss     = cml_nn_bce_loss(uop_sigmoid(x), y);
    REQUIRE(loss != NULL);
    REQUIRE(tensor_ensure_executed(loss) == 0);
    *loss_out = tensor_get_float(loss, 0);
    cml_backward(loss, NULL, false, false);
    REQUIRE(x->grad != NULL);
    REQUIRE(tensor_ensure_executed(x->grad) == 0);
    tensor_free(y);
    return x;
}

/** Saturated sigmoid outputs (exactly 0 or 1) must give finite loss and zero, not NaN, gradients.
 * @return void */
static void test_saturated(void) {
    printf("  test_saturated...");
    float logits[4]  = {-200.0f, 200.0f, -200.0f, 200.0f};
    float targets[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float loss;
    Tensor* x = bce_grad(logits, targets, 4, &loss);
    REQUIRE(isfinite(loss));
    for (int i = 0; i < 4; i++)
        REQUIRE(isfinite(tensor_get_float(x->grad, i)));
    tensor_free(x);
    cml_reset_ir_context();
    printf(" PASS\n");
}

/** Away from saturation the logit gradient equals the analytic (sigmoid(x) - y) / N. @return void
 */
static void test_analytic(void) {
    printf("  test_analytic...");
    float logits[4]  = {0.5f, -1.0f, 2.0f, -0.25f};
    float targets[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    float loss;
    Tensor* x = bce_grad(logits, targets, 4, &loss);
    REQUIRE(isfinite(loss));
    for (int i = 0; i < 4; i++) {
        double p    = 1.0 / (1.0 + exp(-(double)logits[i]));
        double want = (p - targets[i]) / 4.0;
        REQUIRE(fabs(tensor_get_float(x->grad, i) - want) < 1e-5);
    }
    tensor_free(x);
    cml_reset_ir_context();
    printf(" PASS\n");
}

int main(void) {
    printf("BCE saturation tests\n");
    test_saturated();
    test_analytic();
    printf("All BCE saturation tests passed.\n");
    return 0;
}
