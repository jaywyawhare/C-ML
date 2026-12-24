#include "softmax_grad.h"

static float TGT[ROWS * D] = {0.1f, 0.2f, 0.3f, 0.25f, 0.15f, 0.2f, 0.1f, 0.3f, 0.2f, 0.2f};

static Tensor* op(Tensor* x) { return uop_softmax(x, -1); }

int main(void) {
    cml_init();
    printf("Fused softmax gradient check\n");

    float maxdiff = max_grad_gap(op, TGT);

    int pass = maxdiff < 1e-2f;
    printf("  input grad maxdiff=%.3e %s\n", (double)maxdiff, pass ? "PASS" : "FAIL");
    printf(pass ? "Fused softmax gradient check passed.\n" : "FAILED.\n");
    return pass ? 0 : 1;
}
