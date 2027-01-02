#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "test_harness.h"

static int test_rolling(void) {
    float a[]    = {1, 2, 3, 4, 5};
    float rsum[] = {6, 9, 12};
    float rmen[] = {2, 3, 4};
    Tensor* A    = cml_tensor_1d(a, 5);
    Tensor* S    = cml_rolling_sum(A, 3);
    Tensor* M    = cml_rolling_mean(A, 3);
    int ok       = tensor_matches(S, rsum, 3, 1e-5f) && tensor_matches(M, rmen, 3, 1e-5f);
    tensor_free(A);
    tensor_free(S);
    tensor_free(M);
    return ok;
}

static int test_ewma(void) {
    float a[] = {1, 2, 3, 4, 5};
    float e[] = {1.0f, 1.5f, 2.25f, 3.125f, 4.0625f};
    Tensor* A = cml_tensor_1d(a, 5);
    Tensor* E = cml_ewma(A, 0.5f);
    int ok    = tensor_matches(E, e, 5, 1e-5f);
    tensor_free(A);
    tensor_free(E);
    return ok;
}

static int test_cum(void) {
    float a[]  = {3, 1, 4, 1, 5};
    float mx[] = {3, 3, 4, 4, 5};
    float mn[] = {3, 1, 1, 1, 1};
    Tensor* A  = cml_tensor_1d(a, 5);
    Tensor* MX = cml_cummax(A);
    Tensor* MN = cml_cummin(A);
    int ok     = tensor_matches(MX, mx, 5, 1e-5f) && tensor_matches(MN, mn, 5, 1e-5f);
    tensor_free(A);
    tensor_free(MX);
    tensor_free(MN);
    return ok;
}

static int test_cum_backward_long(void) {
    int n     = 1 << 16;
    int sh[1] = {n};
    int ok    = 1;
    for (int is_min = 0; is_min < 2 && ok; is_min++) {
        cml_reset_ir_context();
        Tensor* x                       = tensor_zeros(sh, 1, &cpu_f32);
        ((float*)tensor_data_ptr(x))[0] = 1.0f;
        x->requires_grad                = true;
        ReduceParams rp                 = {0};
        tensor_backward(uop_sum(is_min ? uop_cummin(x, 0) : uop_cummax(x, 0), &rp), NULL, false,
                        false);
        tensor_ensure_executed(x->grad);
        const float* g = (const float*)tensor_data_ptr(x->grad);
        for (int i = 0; i < n && ok; i++)
            ok = g[i] == (is_min ? 1.0f : (i == 0 ? (float)n : 0.0f));
    }
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    cml_init();
    printf("=== rolling & cumulative ops ===\n");
    TEST(rolling);
    TEST(ewma);
    TEST(cum);
    TEST(cum_backward_long);
    cml_cleanup();
    return TEST_SUMMARY();
}
