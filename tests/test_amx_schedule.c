/* AMX Z-spill elision: the naive tiled-matmul stream spills the Z accumulator to
 * memory and reloads it every K step; the elision pass must cancel every
 * store-then-reload pair, leaving exactly one initial load and one final store
 * with every FMA preserved in order. This is Hotz's "keep the accumulator
 * resident" fix, verified at the instruction-schedule level (AMX execution still
 * awaits hardware; cml_amx_available() == false here). */
#include "ops/ir/gpu/amx.h"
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

int main(void) {
    printf("AMX schedule / Z-spill elision tests\n");
    test_naive_spills_every_step();
    test_elision_keeps_accumulator_resident();
    test_scales_with_k();
    test_distinct_tiles_not_cancelled();
    printf("All AMX schedule tests passed.\n");
    return 0;
}
