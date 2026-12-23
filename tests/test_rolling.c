#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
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

int main(void) {
    cml_init();
    printf("=== rolling & cumulative ops ===\n");
    TEST(rolling);
    TEST(ewma);
    TEST(cum);
    cml_cleanup();
    return TEST_SUMMARY();
}
