#include "softmax_grad.h"

static float TGT[ROWS * D] = {-1.0f, -1.5f, -0.9f, -1.2f, -1.6f, -1.1f, -0.8f, -1.4f, -1.3f, -1.0f};

int main(void) {
    cml_init();
    printf("Fused log-softmax gradient check\n");

    float maxdiff = max_grad_gap(uop_log_softmax_lastdim, TGT);

    float big[D];
    for (int j = 0; j < D; j++)
        big[j] = 1e8f;
    int bs[]         = {1, D};
    Tensor* bx       = cml_tensor(big, bs, 2, &cpu_f32);
    Tensor* by       = uop_log_softmax_lastdim(bx);
    const float* byd = (const float*)tensor_data_ptr(by);
    float want_big   = -logf((float)D);
    int stable       = byd && fabsf(byd[0] - want_big) < 1e-3f;
    printf("  large-logit y[0]=%.4f want %.4f %s\n", byd ? (double)byd[0] : 0.0, (double)want_big,
           stable ? "PASS" : "FAIL");
    tensor_free(by);
    tensor_free(bx);
    cml_reset_ir_context();

    int pass = (maxdiff < 1e-2f) && stable;
    printf("  input grad maxdiff=%.3e %s\n", (double)maxdiff, (maxdiff < 1e-2f) ? "PASS" : "FAIL");
    printf(pass ? "Fused log-softmax gradient check passed.\n" : "FAILED.\n");
    return pass ? 0 : 1;
}
