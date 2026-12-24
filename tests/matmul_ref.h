#ifndef CML_TEST_MATMUL_REF_H
#define CML_TEST_MATMUL_REF_H

#include <stdlib.h>

typedef int (*MatmulFn)(const float* A, const float* B, float* C, int M, int N, int K);

/**
 * Set v[i] to scale * (i * step % mod - mod / 2).
 * @param v (float*)
 * @param n (int)
 * @param step (int)
 * @param mod (int)
 * @param scale (float)
 * @return (void)
 */
static inline void fill_steps(float* v, int n, int step, int mod, float scale) {
    for (int i = 0; i < n; i++)
        v[i] = (float)((i * step) % mod - mod / 2) * scale;
}

/**
 * Whether mm multiplies an M x K by a K x N matrix like a naive triple loop.
 * @param mm (MatmulFn) - returns 0 on success
 * @param shape (const int[3]) - M, N, K
 * @param a_pat (const int[2]) - fill_steps step and mod of A
 * @param b_pat (const int[2]) - fill_steps step and mod of B
 * @param rel (float) - tolerance is 1e-3 * (1 + rel * |want|)
 * @return (int)
 */
static inline int matmul_matches(MatmulFn mm, const int shape[3], const int a_pat[2],
                                 const int b_pat[2], float rel) {
    int M = shape[0], N = shape[1], K = shape[2];
    float* A   = malloc((size_t)M * K * sizeof(float));
    float* B   = malloc((size_t)K * N * sizeof(float));
    float* got = malloc((size_t)M * N * sizeof(float));
    fill_steps(A, M * K, a_pat[0], a_pat[1], 0.1f);
    fill_steps(B, K * N, b_pat[0], b_pat[1], 0.2f);
    int ok = mm(A, B, got, M, N, K) == 0;
    for (int r = 0; ok && r < M; r++)
        for (int c = 0; c < N; c++) {
            float s = 0.0f;
            for (int i = 0; i < K; i++)
                s += A[r * K + i] * B[i * N + c];
            float d    = s - got[r * N + c];
            float size = s < 0 ? -s : s;
            if ((d < 0 ? -d : d) > 1e-3f * (1.0f + rel * size))
                ok = 0;
        }
    free(A);
    free(B);
    free(got);
    return ok;
}

#endif
