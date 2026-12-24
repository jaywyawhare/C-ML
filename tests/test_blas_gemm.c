#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include "cml.h"
#include "backend/blas.h"
#include "test_harness.h"

/**
 * Whether cml_blas_sgemm_ex matches a double-precision reference for one shape.
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param transB (bool)
 * @param beta (float)
 * @return (bool)
 */
static bool gemm_matches(int M, int N, int K, bool transB, float beta) {
    float* A = malloc((size_t)M * K * sizeof(float));
    float* B = malloc((size_t)K * N * sizeof(float));
    float* C = malloc((size_t)M * N * sizeof(float));
    bool ok  = A && B && C;
    for (int i = 0; ok && i < M * K; i++)
        A[i] = (float)(i * 7 % 17 - 8) * 0.125f;
    for (int i = 0; ok && i < K * N; i++)
        B[i] = (float)(i * 11 % 23 - 11) * 0.0625f;
    for (int i = 0; ok && i < M * N; i++)
        C[i] = beta == 0.0f ? NAN : (float)(i % 5);
    ok = ok && cml_blas_sgemm_ex(NULL, A, B, C, M, N, K, 0.5f, beta, false, transB) == 0;
    for (int i = 0; ok && i < M * N; i += 1 + M * N / 4096) {
        int m = i / N, n = i % N;
        double want = beta == 0.0f ? 0.0 : beta * (double)(i % 5);
        for (int k = 0; k < K; k++)
            want += 0.5 * (double)A[m * K + k] * (double)(transB ? B[n * K + k] : B[k * N + n]);
        ok = fabs(C[i] - want) < 1e-3;
    }
    free(A);
    free(B);
    free(C);
    return ok;
}

/**
 * Alternate products above and below the threading cutoff.
 * @param failures (void*) - int, incremented for each wrong product
 * @return (void*)
 */
static void* mixed_products(void* failures) {
    for (int i = 0; i < 12; i++)
        *(int*)failures += i % 3 == 0 ? !gemm_matches(256, 256, 256, false, 0.0f)
                                      : !gemm_matches(80, 96, 64, i & 1, 1.0f);
    return NULL;
}

/**
 * Products of mixed sizes on several threads at once stay correct.
 * @return (int)
 */
static int test_concurrent_products(void) {
    pthread_t threads[4];
    int failures[4] = {0};
    for (int i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, mixed_products, &failures[i]) != 0)
            return 0;
    int bad = 0;
    for (int i = 0; i < 4; i++) {
        pthread_join(threads[i], NULL);
        bad += failures[i];
    }
    return bad == 0;
}

int main(void) {
    cml_init();
    printf("test_blas_gemm\n\n");
    if (!cml_blas_available()) {
        printf("no BLAS library, skipping\n");
        return 0;
    }
    CHECK("one row, B as stored", gemm_matches(1, 700, 600, false, 0.0f));
    CHECK("one row, B transposed", gemm_matches(1, 700, 600, true, 0.0f));
    CHECK("one row added to C", gemm_matches(1, 700, 600, false, 1.0f));
    CHECK("one row added to C, B transposed", gemm_matches(1, 700, 600, true, 1.0f));
    CHECK("below the threading cutoff", gemm_matches(96, 128, 64, true, 1.0f));
    CHECK("above the threading cutoff", gemm_matches(256, 192, 256, true, 0.0f));
    CHECK("mixed sizes on several threads", test_concurrent_products());
    cml_blas_set_num_threads(2);
    gemm_matches(80, 96, 64, false, 0.0f);
    CHECK("a small product keeps the requested thread count", cml_blas_get_num_threads() == 2);
    return TEST_SUMMARY();
}
