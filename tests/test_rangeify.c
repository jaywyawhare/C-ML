/* Stage 1 of the rangeify migration: movement ops (permute/flip/shrink/reshape/
 * expand) executed via the RANGE-indexed executor (CML_RANGEIFY) must match a
 * hand-computed reference, confirming the RANGE + signed-stride/offset index
 * arithmetic reproduces each movement without a ShapeTracker. */
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdlib.h>

static int feq(float a, float b) {
    float d = a - b;
    if (d < 0)
        d = -d;
    return d <= 1e-5f;
}

static int test_permute_flip(void) {
    /* non-contiguous input forces a movement node (not an eager view) */
    float d[12];
    for (int i = 0; i < 12; i++)
        d[i] = (float)i;
    int sh[2] = {3, 4};
    Tensor* a = cml_tensor(d, sh, 2, NULL);
    Tensor* t = cml_transpose(a, 0, 1); /* [4,3], non-contiguous */
    Tensor* f = cml_flip(t, 0);         /* reverse rows */
    Tensor* c = cml_contiguous(f);
    int ok    = 1;
    for (int i = 0; i < 4 && ok; i++)
        for (int j = 0; j < 3; j++) {
            /* f[i,j] = t[3-i,j] = a[j, 3-i] = d[j*4 + (3-i)] */
            float want = d[j * 4 + (3 - i)];
            if (!feq(tensor_get_float(c, (size_t)(i * 3 + j)), want))
                ok = 0;
        }
    tensor_free(a);
    tensor_free(t);
    tensor_free(f);
    tensor_free(c);
    return ok;
}

static int test_shrink_reshape(void) {
    float d[20];
    for (int i = 0; i < 20; i++)
        d[i] = (float)(i * 2);
    int sh[2] = {4, 5};
    Tensor* a = cml_tensor(d, sh, 2, NULL);
    Tensor* t = cml_transpose(a, 0, 1);    /* [5,4] non-contiguous */
    Tensor* s = tensor_narrow(t, 0, 1, 3); /* rows 1..3 -> [3,4] */
    Tensor* c = cml_contiguous(s);
    int ok    = 1;
    for (int i = 0; i < 3 && ok; i++)
        for (int j = 0; j < 4; j++) {
            /* s[i,j] = t[i+1,j] = a[j,i+1] = d[j*5 + (i+1)] */
            float want = d[j * 5 + (i + 1)];
            if (!feq(tensor_get_float(c, (size_t)(i * 4 + j)), want))
                ok = 0;
        }
    tensor_free(a);
    tensor_free(t);
    tensor_free(s);
    tensor_free(c);
    return ok;
}

static int test_pad_constant(void) {
    /* pad a [2,3] by 1 on each side of each dim -> [4,5], fill -9; coords in the
     * padding take the fill, inner coords gather the input (Invalid-poison). */
    float d[6] = {1, 2, 3, 4, 5, 6};
    int sh[2]  = {2, 3};
    Tensor* a  = cml_tensor(d, sh, 2, NULL);
    int pw[4]  = {1, 1, 1, 1}; /* [before0,after0,before1,after1] */
    Tensor* p  = cml_pad(a, pw, 2, -9.0f);
    Tensor* c  = cml_contiguous(p);
    int ok     = (p->shape[0] == 4 && p->shape[1] == 5);
    for (int i = 0; i < 4 && ok; i++)
        for (int j = 0; j < 5; j++) {
            float got  = tensor_get_float(c, (size_t)(i * 5 + j));
            int inside = (i >= 1 && i < 3 && j >= 1 && j < 4);
            float want = inside ? d[(i - 1) * 3 + (j - 1)] : -9.0f;
            if (!feq(got, want))
                ok = 0;
        }
    tensor_free(a);
    tensor_free(p);
    tensor_free(c);
    return ok;
}

int main(void) {
    setenv("CML_RANGEIFY", "1", 1);
    cml_init();
    printf("=== rangeify movement executor ===\n");
    TEST(permute_flip);
    TEST(shrink_reshape);
    TEST(pad_constant);
    cml_cleanup();
    return TEST_SUMMARY();
}
