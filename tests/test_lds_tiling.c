#include "ops/ir/gpu/lds_tiling.h"
#include "matmul_ref.h"
#include "test_require.h"
#include <stdio.h>
#include <string.h>

static int tiled_mm(const float* A, const float* B, float* C, int M, int N, int K) {
    cml_lds_tiled_matmul_ref(A, B, C, M, N, K, CML_LDS_TILE);
    return 0;
}

static int one_shape(int M, int N, int K) {
    return matmul_matches(tiled_mm, (int[]){M, N, K}, (int[]){7, 13}, (int[]){5, 11}, 1.0f);
}

static void test_tiled_matches_naive(void) {
    printf("  test_tiled_matches_naive...");
    REQUIRE(one_shape(16, 16, 16));
    REQUIRE(one_shape(32, 48, 64));
    REQUIRE(one_shape(17, 13, 20));
    REQUIRE(one_shape(1, 1, 33));
    REQUIRE(one_shape(40, 7, 5));
    printf(" PASS\n");
}

static void test_kernel_uses_local_memory(void) {
    printf("  test_kernel_uses_local_memory...");
    const char* src = cml_lds_tiled_matmul_source();
    REQUIRE(src != NULL);
    REQUIRE(strstr(src, "__local") != NULL);
    REQUIRE(strstr(src, "barrier(CLK_LOCAL_MEM_FENCE)") != NULL);
    REQUIRE(strstr(src, "As[lr][i] * Bs[i][lc]") != NULL);
    printf(" PASS\n");
}

int main(void) {
    printf("LDS-tiled matmul tests\n");
    test_tiled_matches_naive();
    test_kernel_uses_local_memory();
    printf("All LDS tiling tests passed.\n");
    return 0;
}
