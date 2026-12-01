/* Regression tests for movement-op correctness found while building the
 * ShapeTracker: an identity 2D permute must not transpose, a real transpose
 * must, and flip after narrow (a lazy shrink that materializes contiguous) must
 * reverse the narrowed region. Values are checked against hand references. */
#include "cml.h"
#include "test_harness.h"

static int eqN(Tensor* t, const float* e, int n) {
    for (int i = 0; i < n; i++)
        if (tensor_get_float(t, (size_t)i) != e[i])
            return 0;
    return 1;
}

/* Identity permute [0,1] on a [3,2] must be a no-op, not a transpose. */
static int test_permute_identity(void) {
    float d[6] = {0, 1, 2, 3, 4, 5};
    Tensor* a  = cml_tensor_2d(d, 3, 2);
    int id[2]  = {0, 1};
    Tensor* r  = tensor_permute(a, id, 2);
    float e[6] = {0, 1, 2, 3, 4, 5};
    int ok     = r && r->ndim == 2 && r->shape[0] == 3 && r->shape[1] == 2 && eqN(r, e, 6);
    tensor_free(a);
    tensor_free(r);
    return ok;
}

/* Transpose [1,0] on a [2,3] still works. */
static int test_permute_transpose(void) {
    float d[6] = {0, 1, 2, 3, 4, 5};
    Tensor* a  = cml_tensor_2d(d, 2, 3);
    int tr[2]  = {1, 0};
    Tensor* r  = tensor_permute(a, tr, 2);
    float e[6] = {0, 3, 1, 4, 2, 5};
    int ok     = r && r->shape[0] == 3 && r->shape[1] == 2 && eqN(r, e, 6);
    tensor_free(a);
    tensor_free(r);
    return ok;
}

/* Narrow then flip: [4,3] -> narrow dim0 [1,3) -> [2,3] rows {3,4,5},{6,7,8};
 * flip dim0 -> {6,7,8},{3,4,5}. */
static int test_narrow_then_flip(void) {
    float d[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    Tensor* a   = cml_tensor_2d(d, 4, 3);
    Tensor* nr  = tensor_narrow(a, 0, 1, 2);
    Tensor* fl  = tensor_flip(nr, 0);
    float e[6]  = {6, 7, 8, 3, 4, 5};
    int ok      = fl && fl->ndim == 2 && fl->shape[0] == 2 && fl->shape[1] == 3 && eqN(fl, e, 6);
    tensor_free(a);
    tensor_free(nr);
    tensor_free(fl);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== movement op regressions ===\n");
    TEST(permute_identity);
    TEST(permute_transpose);
    TEST(narrow_then_flip);
    cml_cleanup();
    return TEST_SUMMARY();
}
