#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "ops/ir/ir.h"
#include "ops/ir/llvm/llvm_backend.h"
#include "test_harness.h"

#ifdef CML_HAS_LLVM_BACKEND
static CMLLLVMBackend* g_be;

/**
 * JIT an MxK by KxN matmul and require every output to be bit-identical to the in-order sum
 * acc = 0; acc += a[m][k] * b[k][n] for k = 0..K-1.
 * @param m (int)
 * @param k (int)
 * @param n (int)
 * @param specials (bool)
 * @return (int)
 */
static int check_matmul(int m, int k, int n, bool specials) {
    float* a    = malloc(sizeof(float) * (size_t)(m * k));
    float* b    = malloc(sizeof(float) * (size_t)(k * n));
    float* want = malloc(sizeof(float) * (size_t)(m * n));
    int ok      = a && b && want;
    for (int i = 0; ok && i < m * k; i++)
        a[i] = (float)((i * 37 % 101) - 50) / 7.0f;
    for (int i = 0; ok && i < k * n; i++)
        b[i] = (float)((i * 53 % 97) - 48) / 11.0f;
    if (ok && specials) {
        a[0]         = NAN;
        a[m * k - 1] = INFINITY;
        b[k * n / 2] = -0.0f;
    }
    for (int i = 0; ok && i < m; i++)
        for (int j = 0; j < n; j++) {
            volatile float acc = 0.0f;
            for (int t = 0; t < k; t++) {
                volatile float p = a[i * k + t] * b[t * n + j];
                acc              = acc + p;
            }
            want[i * n + j] = acc;
        }

    int sa[2] = {m, k}, sb[2] = {k, n};
    Tensor* ta = ok ? tensor_from_data(a, sa, 2, NULL) : NULL;
    Tensor* tb = ok ? tensor_from_data(b, sb, 2, NULL) : NULL;
    Tensor* c  = ta && tb ? uop_matmul(ta, tb) : NULL;
    ok = c && c->ir_node && cml_llvm_execute_node(g_be, (struct IRNode*)c->ir_node) == 0 && c->data;
    for (int i = 0; ok && i < m * n; i++) {
        float got = ((float*)c->data)[i];
        if (memcmp(&got, &want[i], sizeof(float)) != 0 && !(isnan(got) && isnan(want[i]))) {
            printf("(%dx%dx%d i=%d got=%g want=%g) ", m, k, n, i, (double)got, (double)want[i]);
            ok = 0;
        }
    }
    tensor_free(ta);
    tensor_free(tb);
    cml_reset_ir_context();
    free(a);
    free(b);
    free(want);
    return ok;
}

static int test_square(void) { return check_matmul(16, 16, 16, false); }
static int test_odd_shapes(void) { return check_matmul(37, 19, 23, false); }
static int test_row_vector(void) { return check_matmul(1, 65, 33, false); }
static int test_specials(void) { return check_matmul(9, 13, 11, true); }
#endif

int main(void) {
#ifndef CML_HAS_LLVM_BACKEND
    printf("LLVM backend not built; skipped\n");
    return 0;
#else
    setenv("CML_NO_BLAS", "1", 1);
    cml_init();
    g_be = cml_llvm_backend_init();
    if (!g_be) {
        printf("LLVM JIT unavailable; skipped\n");
        cml_cleanup();
        return 0;
    }
    printf("LLVM JIT matmul vs in-order CPU sum:\n");
    TEST(square);
    TEST(odd_shapes);
    TEST(row_vector);
    TEST(specials);
    cml_llvm_backend_destroy(g_be);
    cml_cleanup();
    return TEST_SUMMARY();
#endif
}
