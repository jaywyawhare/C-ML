#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include "cml.h"
#include "core/cleanup.h"
#include "test_harness.h"

static int test_cleanup_context_create(void) {
    CleanupContext* ctx = cleanup_context_create();
    if (!ctx)
        return 0;
    return 1;
}

static int test_cleanup_register_tensor(void) {
    CleanupContext* ctx = cleanup_context_create();
    if (!ctx)
        return 0;

    Tensor* t = cml_ones_1d(5);
    if (!t)
        return 0;

    int ret = cleanup_register_tensor(ctx, t);
    if (ret != 0) {
        tensor_free(t);
        return 0;
    }

    return 1;
}

static int test_cleanup_clear_all(void) {
    CleanupContext* ctx = cleanup_context_create();
    if (!ctx)
        return 0;

    Tensor* t1 = cml_ones_1d(3);
    Tensor* t2 = cml_zeros_1d(3);
    if (t1)
        cleanup_register_tensor(ctx, t1);
    if (t2)
        cleanup_register_tensor(ctx, t2);

    cleanup_clear_all(ctx);
    return 1;
}

static int test_cleanup_null_safety(void) {
    cleanup_context_free(NULL);
    return 1;
}

int main(void) {
    cml_init();

    printf("\nMemory Management Unit Tests\n\n");

    printf("Cleanup Context:\n");
    TEST(cleanup_context_create);
    TEST(cleanup_register_tensor);
    TEST(cleanup_clear_all);
    TEST(cleanup_null_safety);

    printf("\n");
    printf("Results: %d/%d tests passed\n", tests_passed, tests_run);
    printf("\n");

    return (tests_passed == tests_run) ? 0 : 1;
}
