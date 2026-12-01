/* AMX Z-spill elision: the naive tiled-matmul stream spills the Z accumulator to
 * memory and reloads it every K step; the elision pass must cancel every
 * store-then-reload pair, leaving exactly one initial load and one final store
 * with every FMA preserved in order. This is Hotz's "keep the accumulator
 * resident" fix, verified at the instruction-schedule level (AMX execution still
 * awaits hardware; cml_amx_available() == false here). */
#include "ops/ir/gpu/amx.h"
#include "test_require.h"
#include <stdio.h>
#include <stdlib.h>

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
    /* one load to prime, one store to write back, nothing in between */
    REQUIRE(cml_amx_count_op(seq, m, AMX_LDZ) == 1);
    REQUIRE(cml_amx_count_op(seq, m, AMX_STZ) == 1);
    /* every multiply preserved */
    REQUIRE(cml_amx_count_op(seq, m, AMX_FMA) == fma);
    /* the surviving load precedes the surviving store */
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
        /* regardless of K, exactly one load and one store survive */
        REQUIRE(cml_amx_count_op(seq, m, AMX_LDZ) == 1);
        REQUIRE(cml_amx_count_op(seq, m, AMX_STZ) == 1);
        REQUIRE(cml_amx_count_op(seq, m, AMX_FMA) == k);
    }
    printf(" PASS\n");
}

static void test_distinct_tiles_not_cancelled(void) {
    printf("  test_distinct_tiles_not_cancelled...");
    /* STZ(0) then LDZ(1): different accumulators, not a redundant round trip */
    CMLAmxInsn seq[4] = {{AMX_STZ, 0}, {AMX_LDZ, 1}};
    int m             = cml_amx_elide_z_spills(seq, 2);
    REQUIRE(m == 2);
    printf(" PASS\n");
}

/* The real matmul entry point now computes (not returns -1), in the Z-resident
 * form the elision produces, and must equal a naive matmul for any shape. */
static void naive_mm(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            float s = 0.0f;
            for (int i = 0; i < K; i++)
                s += A[r * K + i] * B[i * N + c];
            C[r * N + c] = s;
        }
}

static int mm_shape(int M, int N, int K) {
    float* A  = malloc((size_t)M * K * sizeof(float));
    float* B  = malloc((size_t)K * N * sizeof(float));
    float* C0 = malloc((size_t)M * N * sizeof(float));
    float* C1 = malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M * K; i++)
        A[i] = (float)((i * 3) % 17 - 8) * 0.1f;
    for (int i = 0; i < K * N; i++)
        B[i] = (float)((i * 5) % 13 - 6) * 0.2f;
    naive_mm(A, B, C0, M, N, K);
    int rc = cml_amx_matmul_f32(A, B, C1, M, N, K, K, N, N);
    int ok = (rc == 0);
    for (int i = 0; ok && i < M * N; i++) {
        float d = C0[i] - C1[i];
        if (d < 0)
            d = -d;
        if (d > 1e-3f)
            ok = 0;
    }
    free(A);
    free(B);
    free(C0);
    free(C1);
    return ok;
}

static void test_matmul_matches_naive(void) {
    printf("  test_matmul_matches_naive...");
    REQUIRE(mm_shape(16, 16, 16));
    REQUIRE(mm_shape(32, 48, 64));
    REQUIRE(mm_shape(17, 13, 20)); /* ragged, not tile multiples */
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
