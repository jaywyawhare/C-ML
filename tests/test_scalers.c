#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"

static int test_standard(void) {
    float x[] = {1, 10, 2, 20, 3, 30, 4, 40};
    float e[] = {-1.341641f, -1.341641f, -0.447214f, -0.447214f,
                 0.447214f,  0.447214f,  1.341641f,  1.341641f};
    Tensor* X = cml_tensor_2d(x, 4, 2);
    Tensor* S = cml_standard_scaler(X);
    int ok    = tensor_matches(S, e, 8, 1e-5f);
    tensor_free(X);
    tensor_free(S);
    return ok;
}

static int test_minmax(void) {
    float x[] = {1, 10, 2, 20, 3, 30, 4, 40};
    float e[] = {0, 0, 1.0f / 3, 1.0f / 3, 2.0f / 3, 2.0f / 3, 1, 1};
    Tensor* X = cml_tensor_2d(x, 4, 2);
    Tensor* M = cml_minmax_scaler(X);
    int ok    = tensor_matches(M, e, 8, 1e-5f);
    tensor_free(X);
    tensor_free(M);
    return ok;
}

static int test_robust(void) {
    float x[] = {1, 2, 3, 4, 5};
    float e[] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    Tensor* X = cml_tensor_2d(x, 5, 1);
    Tensor* R = cml_robust_scaler(X);
    int ok    = tensor_matches(R, e, 5, 1e-5f);
    tensor_free(X);
    tensor_free(R);
    return ok;
}

static int test_l2(void) {
    float x[] = {3, 4, 1, 0};
    float e[] = {0.6f, 0.8f, 1.0f, 0.0f};
    Tensor* X = cml_tensor_2d(x, 2, 2);
    Tensor* L = cml_normalize_l2(X);
    int ok    = tensor_matches(L, e, 4, 1e-5f);
    tensor_free(X);
    tensor_free(L);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== preprocessing scalers ===\n");
    TEST(standard);
    TEST(minmax);
    TEST(robust);
    TEST(l2);
    cml_cleanup();
    return TEST_SUMMARY();
}
