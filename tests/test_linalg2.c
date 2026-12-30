#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"

static int test_norm(void) {
    float a[] = {1, 2, 3, 4};
    Tensor* A = cml_tensor_2d(a, 2, 2);
    int ok    = fabsf(cml_matrix_norm(A) - sqrtf(30.0f)) < 1e-4f;
    tensor_free(A);
    return ok;
}

static int test_rank(void) {
    float sing[] = {1, 2, 2, 4};
    float full[] = {1, 0, 0, 1};
    Tensor* S    = cml_tensor_2d(sing, 2, 2);
    Tensor* F    = cml_tensor_2d(full, 2, 2);
    int ok       = cml_matrix_rank(S, -1.0f) == 1 && cml_matrix_rank(F, -1.0f) == 2;
    tensor_free(S);
    tensor_free(F);
    return ok;
}

static int test_pinv_square(void) {
    float a[]  = {4, 7, 2, 6};
    Tensor* A  = cml_tensor_2d(a, 2, 2);
    Tensor* pi = cml_pinv(A);
    int ok     = pi && fabsf(tensor_at(pi, 0) - 0.6f) < 1e-3f &&
             fabsf(tensor_at(pi, 1) + 0.7f) < 1e-3f && fabsf(tensor_at(pi, 2) + 0.2f) < 1e-3f &&
             fabsf(tensor_at(pi, 3) - 0.4f) < 1e-3f;
    tensor_free(A);
    tensor_free(pi);
    return ok;
}

static int test_pinv_tall(void) {
    float a[]  = {1, 0, 1, 1, 1, 2};
    Tensor* A  = cml_tensor_2d(a, 3, 2);
    Tensor* pi = cml_pinv(A);
    Tensor* I  = (pi) ? cml_matmul(pi, A) : NULL;
    int ok     = I && fabsf(tensor_at(I, 0) - 1.0f) < 1e-3f && fabsf(tensor_at(I, 1)) < 1e-3f &&
             fabsf(tensor_at(I, 2)) < 1e-3f && fabsf(tensor_at(I, 3) - 1.0f) < 1e-3f;
    tensor_free(A);
    tensor_free(pi);
    tensor_free(I);
    return ok;
}

static int test_eigh(void) {
    float a[]   = {2, 1, 1, 2};
    Tensor* A   = cml_tensor_2d(a, 2, 2);
    EigResult e = cml_eigh(A);
    int ok      = e.values && e.vectors && fabsf(tensor_at(e.values, 0) - 1.0f) < 1e-4f &&
             fabsf(tensor_at(e.values, 1) - 3.0f) < 1e-4f;
    for (int c = 0; ok && c < 2; c++) {
        float v0 = tensor_at(e.vectors, 0 * 2 + c), v1 = tensor_at(e.vectors, 1 * 2 + c);
        float lam = tensor_at(e.values, c);
        ok &= fabsf((2 * v0 + 1 * v1) - lam * v0) < 1e-4f;
        ok &= fabsf((1 * v0 + 2 * v1) - lam * v1) < 1e-4f;
    }
    tensor_free(A);
    tensor_free(e.values);
    tensor_free(e.vectors);
    return ok;
}

static int test_svd_wide(void) {
    float a[]   = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    Tensor* A   = cml_tensor_2d(a, 2, 5);
    SVDResult r = cml_svd(A);
    int ok      = r.U && r.S && r.Vt;
    if (ok) {
        tensor_ensure_executed(r.U);
        tensor_ensure_executed(r.S);
        tensor_ensure_executed(r.Vt);
        ok = r.U->shape[0] == 2 && r.U->shape[1] == 2 && r.S->numel == 2 && r.Vt->shape[0] == 2 &&
             r.Vt->shape[1] == 5;
    }
    for (int i = 0; ok && i < 2; i++)
        for (int j = 0; j < 5 && ok; j++) {
            float val = 0.0f;
            for (int k = 0; k < 2; k++)
                val += tensor_get_float(r.U, i * 2 + k) * tensor_get_float(r.S, k) *
                       tensor_get_float(r.Vt, k * 5 + j);
            ok = fabsf(val - a[i * 5 + j]) < 1e-4f;
        }
    tensor_free(A);
    tensor_free(r.U);
    tensor_free(r.S);
    tensor_free(r.Vt);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== linalg: norm, rank, pinv, eigh ===\n");
    TEST(norm);
    TEST(rank);
    TEST(pinv_square);
    TEST(pinv_tall);
    TEST(eigh);
    TEST(svd_wide);
    cml_cleanup();
    return TEST_SUMMARY();
}
