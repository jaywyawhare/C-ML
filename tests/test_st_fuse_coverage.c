/* Coverage + differential correctness for movement fusion into fused elementwise
 * kernels (default-on; CML_ST_FUSE=0 opts out). For each movement op and several
 * shapes, a fused pipeline relu(mv)+relu(mv) is compared against the SAME chain
 * computed from the movement materialized by the ordinary (non-fused) kernel - an
 * independent code path. Each case also asserts the fusion hit counter advanced,
 * proving fusion actually fires on these real graphs, not just one toy case.
 * The IR context is reset between cases so each is a fresh graph. */
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdlib.h>

extern long cml_st_fuse_hits;

/* relu(mv_fuse)+relu(mv_fuse) through the fuser vs 2*relu(mv_ref values), where
 * mv_ref is materialized by the ordinary kernel. Both movement tensors are built
 * from identical data/op. Returns 1 iff results match AND fusion engaged. */
static int check(Tensor* mv_ref, Tensor* mv_fuse) {
    if (!mv_ref || !mv_fuse || mv_ref->numel != mv_fuse->numel)
        return 0;
    size_t n = mv_fuse->numel;

    long hits0 = cml_st_fuse_hits;
    Tensor* a  = cml_relu(mv_fuse);
    Tensor* y  = cml_add(a, a);
    float* got = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        got[i] = tensor_get_float(y, i);
    int fired = cml_st_fuse_hits > hits0;

    int ok = 1;
    for (size_t i = 0; ok && i < n; i++) {
        float v = tensor_get_float(mv_ref, i);
        float r = 2.0f * (v > 0.0f ? v : 0.0f);
        if (got[i] != r)
            ok = 0;
    }

    free(got);
    tensor_free(a);
    tensor_free(y);
    return ok && fired;
}

static Tensor* mk(const float* d, int* shp, int nd) { return cml_tensor(d, shp, nd, NULL); }

#define RESET() cml_reset_ir_context()

static int test_permute_fusion(void) {
    float d[24];
    for (int i = 0; i < 24; i++)
        d[i] = (float)(i - 12);
    int ok = 1;
    RESET();
    {
        int s[2] = {4, 6};
        ok &= check(cml_transpose(mk(d, s, 2), 0, 1), cml_transpose(mk(d, s, 2), 0, 1));
    }
    RESET();
    {
        int s[3] = {2, 3, 4};
        ok &= check(cml_transpose(mk(d, s, 3), 0, 2), cml_transpose(mk(d, s, 3), 0, 2));
    }
    RESET();
    {
        int s[3] = {2, 3, 4};
        ok &= check(cml_transpose(mk(d, s, 3), 1, 2), cml_transpose(mk(d, s, 3), 1, 2));
    }
    RESET();
    return ok;
}

static int test_reshape_fusion(void) {
    float d[24];
    for (int i = 0; i < 24; i++)
        d[i] = (float)(i - 10);
    int ok = 1;
    RESET();
    {
        int s[2] = {4, 6};
        int r[2] = {6, 4};
        ok &= check(cml_reshape(mk(d, s, 2), r, 2), cml_reshape(mk(d, s, 2), r, 2));
    }
    RESET();
    {
        int s[2] = {4, 6};
        int r[1] = {24};
        ok &= check(cml_reshape(mk(d, s, 2), r, 1), cml_reshape(mk(d, s, 2), r, 1));
    }
    RESET();
    {
        int s[3] = {2, 3, 4};
        int r[2] = {6, 4};
        ok &= check(cml_reshape(mk(d, s, 3), r, 2), cml_reshape(mk(d, s, 3), r, 2));
    }
    RESET();
    return ok;
}

static int test_flip_fusion(void) {
    float d[24];
    for (int i = 0; i < 24; i++)
        d[i] = (float)(i - 8);
    int ok = 1;
    RESET();
    {
        int s[2] = {4, 6};
        ok &= check(cml_flip(mk(d, s, 2), 0), cml_flip(mk(d, s, 2), 0));
    }
    RESET();
    {
        int s[2] = {4, 6};
        ok &= check(cml_flip(mk(d, s, 2), 1), cml_flip(mk(d, s, 2), 1));
    }
    RESET();
    {
        int s[3] = {2, 3, 4};
        ok &= check(cml_flip(mk(d, s, 3), 2), cml_flip(mk(d, s, 3), 2));
    }
    RESET();
    return ok;
}

static int test_shrink_fusion(void) {
    float d[24];
    for (int i = 0; i < 24; i++)
        d[i] = (float)(i - 11);
    int ok = 1;
    RESET();
    {
        int s[2] = {4, 6};
        ok &= check(tensor_narrow(mk(d, s, 2), 0, 1, 3), tensor_narrow(mk(d, s, 2), 0, 1, 3));
    }
    RESET();
    {
        int s[2] = {4, 6};
        ok &= check(tensor_narrow(mk(d, s, 2), 1, 2, 3), tensor_narrow(mk(d, s, 2), 1, 2, 3));
    }
    RESET();
    {
        int s[3] = {2, 3, 4};
        ok &= check(tensor_narrow(mk(d, s, 3), 2, 1, 2), tensor_narrow(mk(d, s, 3), 2, 1, 2));
    }
    RESET();
    return ok;
}

static int test_expand_fusion(void) {
    float d[6] = {-2, 1, -3, 4, -5, 6};
    int ok     = 1;
    RESET();
    {
        int s[2] = {1, 6};
        int e[2] = {5, 6};
        ok &= check(tensor_expand(mk(d, s, 2), e, 2), tensor_expand(mk(d, s, 2), e, 2));
    }
    RESET();
    {
        int s[2] = {1, 6};
        int e[2] = {3, 6};
        ok &= check(tensor_expand(mk(d, s, 2), e, 2), tensor_expand(mk(d, s, 2), e, 2));
    }
    RESET();
    return ok;
}

int main(void) {
    setenv("CML_ST_FUSE", "1",
           1); /* this test exercises fusion regardless of the ambient setting */
    cml_init();
    printf("=== movement fusion coverage (default-on) ===\n");
    TEST(permute_fusion);
    TEST(reshape_fusion);
    TEST(flip_fusion);
    TEST(shrink_fusion);
    TEST(expand_fusion);
    printf("  total movement-fusion hits across cases: %ld\n", cml_st_fuse_hits);
    if (cml_st_fuse_hits < 14) {
        printf("  ERROR: expected fusion to fire on every case (>=14)\n");
        cml_cleanup();
        return 1;
    }
    cml_cleanup();
    return TEST_SUMMARY();
}
