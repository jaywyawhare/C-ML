/* Codegen (interpreter) fusion of a movement op into a fused elementwise kernel
 * (CML_ST_FUSE). A transpose feeding relu+add is read straight from the base
 * through the ShapeTracker offset map, never materializing the transpose. The
 * result is checked against a hand reference and the hit counter confirms the
 * fused movement path ran. */
#include "cml.h"
#include "test_harness.h"
#include <stdlib.h>

extern long cml_st_fuse_hits;

/* y = relu(transpose(x)) + relu(transpose(x)); x is [2,3]. */
static int test_transpose_into_fused_elementwise(void) {
    float d[6] = {-1, 2, -3, 4, -5, 6};
    Tensor* x  = cml_tensor_2d(d, 2, 3);
    Tensor* xt = cml_transpose(x, 0, 1); /* [3,2] */
    Tensor* a  = cml_relu(xt);
    Tensor* y  = cml_add(a, a);
    /* transpose of [[-1,2,-3],[4,-5,6]] -> [[-1,4],[2,-5],[-3,6]] row-major
     * = -1,4,2,-5,-3,6 ; relu = 0,4,2,0,0,6 ; +self = 0,8,4,0,0,12 */
    float e[6] = {0, 8, 4, 0, 0, 12};
    int ok     = y && y->ndim == 2 && y->shape[0] == 3 && y->shape[1] == 2;
    for (int i = 0; ok && i < 6; i++)
        if (tensor_get_float(y, (size_t)i) != e[i])
            ok = 0;
    tensor_free(x);
    tensor_free(xt);
    tensor_free(a);
    tensor_free(y);
    return ok;
}

int main(void) {
    setenv("CML_ST_FUSE", "1", 1);
    cml_init();
    printf("=== ShapeTracker movement fusion (CML_ST_FUSE) ===\n");
    TEST(transpose_into_fused_elementwise);
    if (cml_st_fuse_hits <= 0) {
        printf("  ERROR: movement fusion never engaged (hits=%ld)\n", cml_st_fuse_hits);
        cml_cleanup();
        return 1;
    }
    printf("  movement-fusion hits: %ld\n", cml_st_fuse_hits);
    cml_cleanup();
    return TEST_SUMMARY();
}
