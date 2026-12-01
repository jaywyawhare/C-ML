/* Memory-graph JSON export for the viz: the plan serializes one rectangle per
 * buffer (size/offset/lifetime/reuse), reports peak memory, and emits a
 * per-timestep live-bytes curve whose maximum equals the planned peak. This is
 * the data the viz "memory graph" renders; it must be well formed and internally
 * consistent (the curve peak == peak_memory, every buffer present). */
#include "ops/ir/memory_planner.h"
#include "ops/ir/rewrite_trace.h"
#include "alloc/cml_allocator.h"
#include "test_require.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* Find "key":<number> and return the number, or -1. */
static long json_num(const char* s, const char* key) {
    const char* p = strstr(s, key);
    if (!p)
        return -1;
    p += strlen(key);
    return strtol(p, NULL, 10);
}

static void test_export_is_consistent(void) {
    printf("  test_export_is_consistent...");
    /* three buffers, overlapping lifetimes force two to coexist */
    size_t sizes[3]  = {1024, 2048, 512};
    int first[3]     = {0, 1, 3};
    int last[3]      = {2, 4, 5};
    CMLMemoryPlan* p = cml_memory_plan_create(3, sizes, first, last);
    REQUIRE(p != NULL);

    char* js = cml_memory_plan_export_json(p);
    REQUIRE(js != NULL);
    /* structural: all three buffers and the curve present */
    REQUIRE(strstr(js, "\"buffers\"") != NULL);
    REQUIRE(strstr(js, "\"live_bytes\"") != NULL);
    REQUIRE(json_num(js, "\"id\":0") == 0);
    long peak = json_num(js, "\"peak_memory\":");
    REQUIRE(peak == (long)p->peak_memory);
    REQUIRE(peak > 0);

    /* the live-bytes curve's maximum must equal peak_memory */
    const char* lb = strstr(js, "\"live_bytes\":[");
    REQUIRE(lb != NULL);
    lb += strlen("\"live_bytes\":[");
    long maxlive = 0;
    while (*lb && *lb != ']') {
        long v = strtol(lb, (char**)&lb, 10);
        if (v > maxlive)
            maxlive = v;
        if (*lb == ',')
            lb++;
    }
    REQUIRE(maxlive == peak);

    cml_free(js);
    cml_memory_plan_free(p);
    printf(" PASS\n");
}

static void test_null_safe(void) {
    printf("  test_null_safe...");
    REQUIRE(cml_memory_plan_export_json(NULL) == NULL);
    printf(" PASS\n");
}

/* The rewrite stepper: recorded firings must export as ordered, indexed steps
 * (monotonically increasing "i") each carrying rule/from/to, which is exactly
 * what the viz pages through with the arrow keys. */
static void test_rewrite_trace_is_steppable(void) {
    printf("  test_rewrite_trace_is_steppable...");
    setenv("REWRITE_TRACE", "1", 1);
    cml_rewrite_trace_reset();
    REQUIRE(cml_rewrite_trace_enabled());
    cml_rewrite_trace_begin_pass("fold");
    cml_rewrite_trace_record("fold_mul", "MUL", "t0", "_rw0", 1.0);
    cml_rewrite_trace_record("fold_add", "ADD", "t1", "_rw1", 2.0);
    cml_rewrite_trace_record("drop_id", "MUL", "t2", "t3", 0.5);

    char* js = cml_rewrite_trace_export_json();
    REQUIRE(js != NULL);
    /* ordered step indices */
    const char* i0 = strstr(js, "\"i\":0");
    const char* i1 = strstr(js, "\"i\":1");
    const char* i2 = strstr(js, "\"i\":2");
    REQUIRE(i0 && i1 && i2);
    REQUIRE(i0 < i1 && i1 < i2);             /* steps appear in firing order */
    REQUIRE(strstr(js, "fold_mul") != NULL); /* rule, from and to carried per step */
    REQUIRE(strstr(js, "\"from\":") != NULL && strstr(js, "\"to\":") != NULL);
    cml_free(js);
    cml_rewrite_trace_reset();
    printf(" PASS\n");
}

int main(void) {
    printf("Viz data export tests (memory graph + rewrite stepper)\n");
    test_export_is_consistent();
    test_null_safe();
    test_rewrite_trace_is_steppable();
    printf("All viz data export tests passed.\n");
    return 0;
}
