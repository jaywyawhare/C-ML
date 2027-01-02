#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"

static int test_matrix_power(void) {
    float a[]   = {1, 2, 3, 4};
    float p3[]  = {37, 54, 81, 118};
    float p0[]  = {1, 0, 0, 1};
    float pm1[] = {-2, 1, 1.5f, -0.5f};
    Tensor* A   = cml_tensor_2d(a, 2, 2);
    Tensor* P3  = cml_matrix_power(A, 3);
    Tensor* P0  = cml_matrix_power(A, 0);
    Tensor* PM1 = cml_matrix_power(A, -1);
    int ok      = P3 && P0 && PM1;
    for (int i = 0; ok && i < 4; i++)
        ok &= fabsf(tensor_at(P3, i) - p3[i]) < 1e-3f && fabsf(tensor_at(P0, i) - p0[i]) < 1e-5f &&
              fabsf(tensor_at(PM1, i) - pm1[i]) < 1e-4f;
    tensor_free(A);
    tensor_free(P3);
    tensor_free(P0);
    tensor_free(PM1);
    return ok;
}

static int test_cond(void) {
    float a[] = {1, 2, 3, 4};
    Tensor* A = cml_tensor_2d(a, 2, 2);
    int ok    = fabsf(cml_cond(A) - 14.933034f) < 1e-2f;
    tensor_free(A);
    return ok;
}

static int test_solve_triangular(void) {
    float a[] = {2, 0, 1, 3};
    float b[] = {4, 5};
    Tensor* A = cml_tensor_2d(a, 2, 2);
    Tensor* B = cml_tensor_1d(b, 2);
    Tensor* X = cml_solve_triangular(A, B, true);
    int ok    = X && fabsf(tensor_at(X, 0) - 2.0f) < 1e-5f && fabsf(tensor_at(X, 1) - 1.0f) < 1e-5f;
    tensor_free(A);
    tensor_free(B);
    tensor_free(X);
    return ok;
}

static int test_expm(void) {
    float nil[] = {0, 1, 0, 0};
    float dia[] = {1, 0, 0, 2};
    Tensor* N   = cml_tensor_2d(nil, 2, 2);
    Tensor* D   = cml_tensor_2d(dia, 2, 2);
    Tensor* EN  = cml_expm(N);
    Tensor* ED  = cml_expm(D);
    int ok      = EN && ED && fabsf(tensor_at(EN, 0) - 1.0f) < 1e-4f &&
             fabsf(tensor_at(EN, 1) - 1.0f) < 1e-4f && fabsf(tensor_at(EN, 2)) < 1e-4f &&
             fabsf(tensor_at(EN, 3) - 1.0f) < 1e-4f &&
             fabsf(tensor_at(ED, 0) - 2.718282f) < 1e-3f && fabsf(tensor_at(ED, 1)) < 1e-4f &&
             fabsf(tensor_at(ED, 2)) < 1e-4f && fabsf(tensor_at(ED, 3) - 7.389056f) < 1e-3f;
    tensor_free(N);
    tensor_free(D);
    tensor_free(EN);
    tensor_free(ED);
    return ok;
}

/** Deterministic well-conditioned m-by-n matrix. */
static Tensor* filled(int m, int n) {
    static float buf[2000 * 8];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            buf[i * n + j] = (i == j ? 3.0f : 0.0f) + 0.1f * sinf((float)(i * i + 7 * j + i * j));
    return cml_tensor_2d(buf, m, n);
}

/** True when L diag(s) R reproduces A; s may be NULL. */
static int rebuilds(Tensor* A, Tensor* L, Tensor* s, Tensor* R) {
    int m = A->shape[0], n = A->shape[1], k = L->shape[1], ok = 1;
    tensor_ensure_executed(L);
    tensor_ensure_executed(R);
    if (s)
        tensor_ensure_executed(s);
    for (int i = 0; ok && i < m; i++)
        for (int j = 0; ok && j < n; j++) {
            float v = 0.0f;
            for (int c = 0; c < k; c++)
                v += tensor_at(L, i * k + c) * (s ? tensor_at(s, c) : 1.0f) *
                     tensor_at(R, c * n + j);
            ok = fabsf(v - tensor_at(A, i * n + j)) < 1e-3f;
        }
    return ok;
}

static int test_large_factorizations(void) {
    Tensor* T    = filled(2000, 8);
    QRResult qr  = cml_qr(T);
    int ok       = qr.Q && qr.R && qr.Q->shape[1] == 8 && rebuilds(T, qr.Q, NULL, qr.R);
    Tensor* tall = filled(100, 40);
    Tensor* wide = filled(40, 100);
    SVDResult a = cml_svd(tall), b = cml_svd(wide);
    ok          = ok && a.U && rebuilds(tall, a.U, a.S, a.Vt);
    ok          = ok && b.U && rebuilds(wide, b.U, b.S, b.Vt);
    Tensor* sq  = filled(80, 80);
    Tensor* inv = cml_inverse(sq);
    Tensor* eye = inv ? cml_matmul(sq, inv) : NULL;
    Tensor* sym = inv ? cml_add(sq, cml_transpose(sq, 0, 1)) : NULL;
    EigResult e = cml_eigh(sym);
    ok          = ok && eye && e.values && e.vectors;
    if (ok) {
        tensor_ensure_executed(eye);
        tensor_ensure_executed(sym);
        for (int i = 0; ok && i < 80 * 80; i++)
            ok = fabsf(tensor_at(eye, i) - (i % 81 ? 0.0f : 1.0f)) < 1e-4f;
        Tensor* vt = cml_transpose(e.vectors, 0, 1);
        tensor_ensure_executed(vt);
        ok = ok && rebuilds(sym, e.vectors, e.values, vt);
    }
    SlogdetResult d = cml_slogdet(sq);
    ok              = ok && d.sign == 1.0f && fabsf(d.logabsdet - logf(cml_det(sq))) < 1e-3f;
    return ok;
}

static int test_large_singular(void) {
    float v[80 * 80];
    for (int i = 0; i < 80 * 80; i++)
        v[i] = sinf((float)(i * i % 997));
    for (int j = 0; j < 80; j++)
        v[79 * 80 + j] = v[3 * 80 + j];
    Tensor* A = cml_tensor_2d(v, 80, 80);
    int ok    = cml_det(A) == 0.0f && cml_inverse(A) == NULL;
    tensor_free(A);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== linalg extras: matrix power, cond, triangular solve, expm ===\n");
    TEST(matrix_power);
    TEST(cond);
    TEST(solve_triangular);
    TEST(expm);
    TEST(large_factorizations);
    TEST(large_singular);
    cml_cleanup();
    return TEST_SUMMARY();
}
