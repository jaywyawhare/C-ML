/* LDS (shared-memory) tiled matmul: the tiled schedule the GPU kernel uses must
 * compute a true matmul for any dimensions, including sizes that are not
 * multiples of the tile (ragged edges, zero-filled), and the emitted kernel must
 * actually stage operands into local memory with barriers rather than reading
 * global memory in the inner loop. The CPU mirror runs the identical blocking so
 * correctness is checked without a GPU. */
#include "ops/ir/gpu/lds_tiling.h"
#include "test_require.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void naive_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            float s = 0.0f;
            for (int i = 0; i < K; i++)
                s += A[r * K + i] * B[i * N + c];
            C[r * N + c] = s;
        }
}

static int close_enough(const float* a, const float* b, int n) {
    for (int i = 0; i < n; i++) {
        float d = a[i] - b[i];
        if (d < 0)
            d = -d;
        float scale = a[i] < 0 ? -a[i] : a[i];
        if (d > 1e-3f * (1.0f + scale))
            return 0;
    }
    return 1;
}

static int one_shape(int M, int N, int K) {
    float* A  = malloc((size_t)M * K * sizeof(float));
    float* B  = malloc((size_t)K * N * sizeof(float));
    float* C0 = malloc((size_t)M * N * sizeof(float));
    float* C1 = malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M * K; i++)
        A[i] = (float)((i * 7) % 13 - 6) * 0.1f;
    for (int i = 0; i < K * N; i++)
        B[i] = (float)((i * 5) % 11 - 5) * 0.2f;
    naive_matmul(A, B, C0, M, N, K);
    cml_lds_tiled_matmul_ref(A, B, C1, M, N, K, CML_LDS_TILE);
    int ok = close_enough(C0, C1, M * N);
    free(A);
    free(B);
    free(C0);
    free(C1);
    return ok;
}

static void test_tiled_matches_naive(void) {
    printf("  test_tiled_matches_naive...");
    REQUIRE(one_shape(16, 16, 16)); /* exact tile multiple */
    REQUIRE(one_shape(32, 48, 64)); /* multiple tiles */
    REQUIRE(one_shape(17, 13, 20)); /* ragged: not tile multiples */
    REQUIRE(one_shape(1, 1, 33));   /* thin, K past one tile */
    REQUIRE(one_shape(40, 7, 5));   /* K smaller than a tile */
    printf(" PASS\n");
}

static void test_kernel_uses_local_memory(void) {
    printf("  test_kernel_uses_local_memory...");
    const char* src = cml_lds_tiled_matmul_source();
    REQUIRE(src != NULL);
    REQUIRE(strstr(src, "__local") != NULL);                      /* stages into LDS */
    REQUIRE(strstr(src, "barrier(CLK_LOCAL_MEM_FENCE)") != NULL); /* synchronizes tiles */
    REQUIRE(strstr(src, "As[lr][i] * Bs[i][lc]") != NULL); /* inner loop reads local, not global */
    printf(" PASS\n");
}

int main(void) {
    printf("LDS-tiled matmul tests\n");
    test_tiled_matches_naive();
    test_kernel_uses_local_memory();
    printf("All LDS tiling tests passed.\n");
    return 0;
}
