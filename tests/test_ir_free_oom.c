#include <stdio.h>

#include "alloc/cml_allocator.h"
#include "cml.h"
#include "ops/ir/context.h"
#include "ops/ir/ir.h"
#include "ops/uops.h"
#include "test_harness.h"
#include "test_require.h"

/**
 * Free the graph of exp(-x) and report the references x held before and after.
 * @param fail_alloc (int) - make the first allocation of the teardown fail
 * @param held (int*)
 * @param after (int*)
 * @return (void)
 */
static void teardown_refs(int fail_alloc, int* held, int* after) {
    cml_reset_ir_context();
    float d[4] = {1, 2, 3, 4};
    Tensor* x  = f32_vec(d, 4);
    REQUIRE(x);
    Tensor* y = uop_exp(uop_neg(x));
    REQUIRE(y && y->ir_context);
    *held = x->ref_count;
    if (fail_alloc)
        cml_malloc_fault_after(0);
    cml_ir_free(y->ir_context);
    cml_malloc_fault_reset();
    *after = x->ref_count;
    tensor_free(x);
    cml_reset_ir_context();
}

/**
 * Graph teardown releases its reference on a leaf input even when its first allocation fails.
 * @return (int)
 */
static int test_free_releases_refs_under_oom(void) {
    int held, after;
    teardown_refs(1, &held, &after);
    int ok = held == 2 && after == 1;
    if (!ok)
        printf("(held=%d after=%d) ", held, after);
    return ok;
}

/**
 * The same teardown with memory available releases the same reference.
 * @return (int)
 */
static int test_free_releases_refs(void) {
    int held, after;
    teardown_refs(0, &held, &after);
    return after == 1;
}

int main(void) {
    printf("IR Teardown Under OOM Tests\n\n");
    TEST(free_releases_refs);
    TEST(free_releases_refs_under_oom);
    return TEST_SUMMARY();
}
