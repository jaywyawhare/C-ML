#include "ops/ir/gpu/amx.h"
#include "matmul_ref.h"
#include "test_require.h"
#include <stdio.h>

static void test_naive_spills_every_step(void) {
    printf("  test_naive_spills_every_step...");
    CMLAmxInsn seq[64];
    int n = cml_amx_emit_matmul_naive(seq, 64, 4, 0);
    REQUIRE(n == 20);
    REQUIRE(cml_amx_count_op(seq, n, AMX_LDZ) == 4);
    REQUIRE(cml_amx_count_op(seq, n, AMX_STZ) == 4);
    REQUIRE(cml_amx_count_op(seq, n, AMX_FMA) == 4);
    printf(" PASS\n");
}

static void test_elision_keeps_accumulator_resident(void) {
    printf("  test_elision_keeps_accumulator_resident...");
    CMLAmxInsn seq[64];
    int n   = cml_amx_emit_matmul_naive(seq, 64, 4, 0);
    int fma = cml_amx_count_op(seq, n, AMX_FMA);
    int m   = cml_amx_elide_z_spills(seq, n);
    REQUIRE(cml_amx_count_op(seq, m, AMX_LDZ) == 1);
    REQUIRE(cml_amx_count_op(seq, m, AMX_STZ) == 1);
    REQUIRE(cml_amx_count_op(seq, m, AMX_FMA) == fma);
    int ldz = -1, stz = -1;
    for (int i = 0; i < m; i++) {
        if (seq[i].op == AMX_LDZ && ldz < 0)
            ldz = i;
        if (seq[i].op == AMX_STZ)
            stz = i;
    }
    REQUIRE(ldz >= 0 && stz > ldz);
    printf(" PASS\n");
}

static void test_scales_with_k(void) {
    printf("  test_scales_with_k...");
    for (int k = 1; k <= 12; k++) {
        CMLAmxInsn seq[256];
        int n = cml_amx_emit_matmul_naive(seq, 256, k, 0);
        int m = cml_amx_elide_z_spills(seq, n);
        REQUIRE(cml_amx_count_op(seq, m, AMX_LDZ) == 1);
        REQUIRE(cml_amx_count_op(seq, m, AMX_STZ) == 1);
        REQUIRE(cml_amx_count_op(seq, m, AMX_FMA) == k);
    }
    printf(" PASS\n");
}

static void test_distinct_tiles_not_cancelled(void) {
    printf("  test_distinct_tiles_not_cancelled...");
    CMLAmxInsn seq[4] = {{AMX_STZ, 0}, {AMX_LDZ, 1}};
    int m             = cml_amx_elide_z_spills(seq, 2);
    REQUIRE(m == 2);
    printf(" PASS\n");
}

static int amx_mm(const float* A, const float* B, float* C, int M, int N, int K) {
    return cml_amx_matmul_f32(A, B, C, M, N, K, K, N, N);
}

static int mm_shape(int M, int N, int K) {
    return matmul_matches(amx_mm, (int[]){M, N, K}, (int[]){3, 17}, (int[]){5, 13}, 0.0f);
}

static void test_matmul_matches_naive(void) {
    printf("  test_matmul_matches_naive...");
    REQUIRE(mm_shape(16, 16, 16));
    REQUIRE(mm_shape(32, 48, 64));
    REQUIRE(mm_shape(17, 13, 20));
    REQUIRE(mm_shape(1, 1, 40));
    REQUIRE(mm_shape(40, 7, 5));
    printf(" PASS\n");
}

int main(void) {
    printf("AMX schedule / Z-spill elision tests\n");
    test_naive_spills_every_step();
    test_elision_keeps_accumulator_resident();
    test_scales_with_k();
    test_distinct_tiles_not_cancelled();
    test_matmul_matches_naive();
    printf("All AMX schedule tests passed.\n");
    return 0;
}
