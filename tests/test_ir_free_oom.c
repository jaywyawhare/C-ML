#include <stdio.h>

#include "alloc/cml_allocator.h"
#include "cml.h"
#include "ops/ir/context.h"
#include "ops/ir/ir.h"
#include "ops/uops.h"
#include "test_harness.h"
#include "test_require.h"

static TensorConfig cfg = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * @brief Graph teardown must drop its reference on a leaf input even when its first allocation
 * fails.
 * @return (int)
 */
static int test_free_releases_refs_under_oom(void) {
    cml_reset_ir_context();
    float d[4] = {1, 2, 3, 4};
    int sh[1]  = {4};
    Tensor* x  = tensor_from_data(d, sh, 1, &cfg);
    REQUIRE(x);
    Tensor* y = uop_exp(uop_neg(x));
    REQUIRE(y && y->ir_context);
    int held = x->ref_count;
    cml_malloc_fault_after(0);
    cml_ir_free(y->ir_context);
    cml_malloc_fault_reset();
    int ok = held == 2 && x->ref_count == 1;
    if (!ok)
        printf("(held=%d after=%d) ", held, x->ref_count);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief The same teardown with memory available releases the same reference.
 * @return (int)
 */
static int test_free_releases_refs(void) {
    cml_reset_ir_context();
    float d[4] = {1, 2, 3, 4};
    int sh[1]  = {4};
    Tensor* x  = tensor_from_data(d, sh, 1, &cfg);
    REQUIRE(x);
    Tensor* y = uop_exp(uop_neg(x));
    REQUIRE(y && y->ir_context);
    cml_ir_free(y->ir_context);
    int ok = x->ref_count == 1;
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    printf("IR Teardown Under OOM Tests\n\n");
    TEST(free_releases_refs);
    TEST(free_releases_refs_under_oom);
    return TEST_SUMMARY();
}
