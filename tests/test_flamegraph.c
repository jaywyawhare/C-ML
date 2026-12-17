#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cml.h"
#include "ops/ir/internal.h"
#include "ops/ir/flamegraph.h"
#include "test_harness.h"

static struct IRNode* make_node(UOpType type, int numel) {
    struct IRNode* n = (struct IRNode*)calloc(1, sizeof(struct IRNode));
    if (!n)
        return NULL;
    n->type         = type;
    n->output_ndim  = 1;
    n->output_shape = (int*)malloc(sizeof(int));
    if (n->output_shape)
        n->output_shape[0] = numel;
    return n;
}

static void free_node(struct IRNode* n) {
    if (!n)
        return;
    free(n->output_shape);
    free(n);
}

int main(void) {
    setenv("FLAMEGRAPH", "1", 1);
    cml_init();
    printf("=== flamegraph aggregation ===\n");

    CHECK("capture enabled by FLAMEGRAPH=1", cml_flame_enabled() != 0);
    cml_flame_reset();
    CHECK("reset clears the buffer", cml_flame_num_spans() == 0);

    struct IRNode* mm  = make_node(UOP_MATMUL, 4096);
    struct IRNode* add = make_node(UOP_ADD, 4096);
    struct IRNode* mm2 = make_node(UOP_MATMUL, 64);
    CHECK("nodes built", mm && add && mm2);
    if (!mm || !add || !mm2)
        return 1;

    for (int i = 0; i < 100; i++)
        cml_flame_record(mm, 1.0);
    for (int i = 0; i < 50; i++)
        cml_flame_record(add, 0.5);
    cml_flame_record(mm2, 7.0);
    cml_flame_record(mm, 9.0);

    CHECK("every execution counted", cml_flame_num_spans() == 152);

    char quoted_scope[] = "Seq/\"q\"\\x";
    add->scope          = quoted_scope;
    cml_flame_record(add, 1.0);
    add->scope = NULL;

    const char* path = test_tmp_path("cml_flamegraph_test.json");
    remove(path);
    CHECK("export succeeds", cml_flame_export(path) == 0);

    FILE* f = fopen(path, "r");
    CHECK("export produced a file", f != NULL);
    if (f) {
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char* buf  = (char*)malloc((size_t)sz + 1);
        size_t got = fread(buf, 1, (size_t)sz, f);
        buf[got]   = '\0';
        fclose(f);

        CHECK("marked as aggregated", strstr(buf, "\"aggregated\":true") != NULL);
        CHECK("num_spans is total executions", strstr(buf, "\"num_spans\":153") != NULL);
        CHECK("scope strings are JSON-escaped",
              strstr(buf, "\"scope\":\"Seq/\\\"q\\\"\\\\x\"") != NULL);

        int entries = 0;
        for (const char* p = buf; (p = strstr(p, "\"op\":")); p++)
            entries++;
        CHECK("one entry per signature, not per execution", entries == 4);

        CHECK("summed time per signature", strstr(buf, "\"ms\":109.0000") != NULL);
        CHECK("occurrence count per signature", strstr(buf, "\"count\":101") != NULL);
        CHECK("slowest execution retained", strstr(buf, "\"max_ms\":9.0000") != NULL);

        CHECK("work size separates signatures", strstr(buf, "\"count\":1") != NULL);

        const char* tl = strstr(buf, "\"timeline\"");
        CHECK("timeline section present", tl != NULL);
        CHECK("aggregate stays bounded by signatures", tl != NULL && (size_t)(tl - buf) < 2048);
        CHECK("timeline reports its drop count", strstr(buf, "\"dropped\":0") != NULL);

        int triples = 0;
        for (const char* p2 = tl ? tl : buf; (p2 = strchr(p2, '[')); p2++)
            triples++;
        CHECK("timeline holds every execution", triples >= 152);

        free(buf);
        remove(path);
    }

    cml_flame_reset();
    CHECK("reset after export", cml_flame_num_spans() == 0);

    free_node(mm);
    free_node(add);
    free_node(mm2);
    return TEST_SUMMARY();
}
