#include "ops/ir/scope.h"
#include "ops/ir/internal.h"
#include "ops/ir/ir.h"
#include "ops/ir/schedule.h"
#include "tensor/tensor.h"
#include "test_require.h"
#include <stdio.h>
#include "test_harness.h"

static int tok[8];
#define T(i) ((struct Tensor*)&tok[i])

/**
 * Fill nodes with the chain T3 = f(T0, T1), T4 = f(T3, T2), T5 = f(T4).
 * @param nodes (struct IRNode*)
 * @return (void)
 */
static void chain_nodes(struct IRNode* nodes) {
    static struct Tensor* in[3][2] = {{T(0), T(1)}, {T(3), T(2)}, {T(4)}};
    for (int i = 0; i < 3; i++)
        nodes[i] =
            (struct IRNode){.output = T(3 + i), .inputs = in[i], .num_inputs = i < 2 ? 2 : 1};
}

/**
 * Mark every placeholder's global index in seen; 0 when one was already there.
 * @param s (CMLScope*)
 * @param seen (int*) - 64 flags
 * @return (int)
 */
static int mark_new(CMLScope* s, int* seen) {
    int fresh = 1;
    for (int i = 0; i < cml_scope_num_placeholders(s); i++) {
        int g = cml_scope_placeholder(s, i)->global_index;
        if (g >= 0 && g < 64) {
            if (seen[g])
                fresh = 0;
            seen[g] = 1;
        }
    }
    return fresh;
}

static void test_boundary_vs_internal(void) {
    printf("  test_boundary_vs_internal...");
    struct IRNode n[3];
    chain_nodes(n);
    struct IRNode* nodes[3] = {&n[0], &n[1], &n[2]};

    CMLScope* s = cml_scope_create(nodes, 3);
    REQUIRE(cml_scope_placeholderize(s) == 0);
    REQUIRE(cml_scope_num_placeholders(s) == 4);
    REQUIRE(cml_scope_num_inputs(s) == 3);
    for (int i = 0; i < cml_scope_num_placeholders(s); i++) {
        const CMLPlaceholder* p = cml_scope_placeholder(s, i);
        REQUIRE(p->buffer != T(3) && p->buffer != T(4));
    }
    cml_scope_free(s);
    printf(" PASS\n");
}

static void test_same_op_every_level_and_recursion(void) {
    printf("  test_same_op_every_level_and_recursion...");
    struct IRNode n[3];
    chain_nodes(n);
    struct IRNode* all[3]   = {&n[0], &n[1], &n[2]};
    struct IRNode* just0[1] = {&n[0]};

    CMLScope* whole = cml_scope_create(all, 3);
    CMLScope* child = cml_scope_create(just0, 1);
    REQUIRE(cml_scope_add_child(whole, child) == 0);

    REQUIRE(cml_scope_placeholderize(whole) == 0);

    REQUIRE(cml_scope_num_placeholders(child) == 3);
    REQUIRE(cml_scope_num_inputs(child) == 2);
    REQUIRE(cml_scope_num_placeholders(whole) == 4);
    REQUIRE(cml_scope_num_inputs(whole) == 3);

    int seen[64] = {0};
    REQUIRE(mark_new(child, seen));
    REQUIRE(mark_new(whole, seen));

    cml_scope_free(whole);
    printf(" PASS\n");
}

static void test_scope_from_real_schedule(void) {
    printf("  test_scope_from_real_schedule...");
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_MUL, UOP_NEG);

    CMLSchedule* s = cml_schedule_create(g, NULL);
    REQUIRE(s != NULL);

    CMLScope* prog = cml_scope_from_schedule(s);
    REQUIRE(prog != NULL);
    REQUIRE(cml_scope_num_placeholders(prog) >= 1);

    for (int i = 0; i < cml_scope_num_placeholders(prog); i++)
        REQUIRE(cml_scope_placeholder(prog, i)->buffer != NULL);

    cml_scope_free(prog);
    cml_schedule_free(s);
    ab_graph_free(g, ab);
    printf(" PASS\n");
}

static void test_schedule_owns_scope_tree(void) {
    printf("  test_schedule_owns_scope_tree...");
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM);

    CMLSchedule* s = cml_schedule_create(g, NULL);
    REQUIRE(s != NULL);
    REQUIRE(s->scope_tree != NULL);
    REQUIRE(cml_scope_num_placeholders(s->scope_tree) >= 1);

    for (int i = 0; i < s->num_items; i++) {
        const CMLScheduleItem* it = cml_schedule_get_item(s, i);
        REQUIRE(it != NULL);
        for (int k = 0; k < it->num_inputs; k++)
            REQUIRE(it->inputs[k] != NULL);
    }
    cml_schedule_free(s);
    ab_graph_free(g, ab);
    printf(" PASS\n");
}

int main(void) {
    printf("Scope / placeholder (no-kernel-boundary) tests\n");
    test_boundary_vs_internal();
    test_same_op_every_level_and_recursion();
    test_scope_from_real_schedule();
    test_schedule_owns_scope_tree();
    printf("All scope tests passed.\n");
    return 0;
}
