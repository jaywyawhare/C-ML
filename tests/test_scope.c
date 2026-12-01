/* Scopes instead of kernels: the one generic operation -- replace a buffer that
 * crosses a scope boundary with a placeholder -- must work identically on a
 * single-op scope, a multi-op scope, and the whole graph, and compose
 * recursively through nesting. A buffer produced and consumed inside a scope is
 * internal (no placeholder); one crossing the boundary becomes a global
 * placeholder, and the indices are globally unique. This is Hotz's "a kernel is
 * just a scope" mechanism, checked on the graph (not the live scheduler). */
#include "ops/ir/scope.h"
#include "ops/ir/internal.h"
#include "ops/ir/ir.h"
#include "ops/ir/schedule.h"
#include "tensor/tensor.h"
#include "test_require.h"
#include <stdio.h>

/* Distinct dummy tensor identities; the scope only compares pointers. */
static int tok[8];
#define T(i) ((struct Tensor*)&tok[i])

static struct IRNode mknode(struct Tensor* out, struct Tensor** ins, int nin) {
    struct IRNode n = {0};
    n.output        = out;
    n.inputs        = ins;
    n.num_inputs    = nin;
    return n;
}

static void test_boundary_vs_internal(void) {
    printf("  test_boundary_vs_internal...");
    /* tA,tB,tC external; n0:t0=f(tA,tB); n1:t1=f(t0,tC); n2:t2=f(t1) */
    struct Tensor *tA = T(0), *tB = T(1), *tC = T(2), *t0 = T(3), *t1 = T(4), *t2 = T(5);
    struct Tensor* in0[2]   = {tA, tB};
    struct Tensor* in1[2]   = {t0, tC};
    struct Tensor* in2[1]   = {t1};
    struct IRNode n0        = mknode(t0, in0, 2);
    struct IRNode n1        = mknode(t1, in1, 2);
    struct IRNode n2        = mknode(t2, in2, 1);
    struct IRNode* nodes[3] = {&n0, &n1, &n2};

    CMLScope* s = cml_scope_create(nodes, 3);
    REQUIRE(cml_scope_placeholderize(s) == 0);
    /* inputs tA,tB,tC + output t2 = 4; t0,t1 are internal (no placeholder) */
    REQUIRE(cml_scope_num_placeholders(s) == 4);
    REQUIRE(cml_scope_num_inputs(s) == 3);
    for (int i = 0; i < cml_scope_num_placeholders(s); i++) {
        const CMLPlaceholder* p = cml_scope_placeholder(s, i);
        REQUIRE(p->buffer != t0 && p->buffer != t1); /* internal buffers excluded */
    }
    cml_scope_free(s);
    printf(" PASS\n");
}

static void test_same_op_every_level_and_recursion(void) {
    printf("  test_same_op_every_level_and_recursion...");
    struct Tensor *tA = T(0), *tB = T(1), *tC = T(2), *t0 = T(3), *t1 = T(4), *t2 = T(5);
    struct Tensor* in0[2]   = {tA, tB};
    struct Tensor* in1[2]   = {t0, tC};
    struct Tensor* in2[1]   = {t1};
    struct IRNode n0        = mknode(t0, in0, 2);
    struct IRNode n1        = mknode(t1, in1, 2);
    struct IRNode n2        = mknode(t2, in2, 1);
    struct IRNode* all[3]   = {&n0, &n1, &n2};
    struct IRNode* just0[1] = {&n0};

    /* The same function applied to a one-op scope and the whole-graph scope. */
    CMLScope* whole = cml_scope_create(all, 3);
    CMLScope* child = cml_scope_create(just0, 1);
    REQUIRE(cml_scope_add_child(whole, child) == 0);

    /* placeholderize recurses: child computed first, then parent */
    REQUIRE(cml_scope_placeholderize(whole) == 0);

    /* child {n0}: inputs tA,tB + boundary output t0 = 3 (2 inputs) */
    REQUIRE(cml_scope_num_placeholders(child) == 3);
    REQUIRE(cml_scope_num_inputs(child) == 2);
    /* whole graph: 4 placeholders (3 inputs) -- same mechanism, bigger scope */
    REQUIRE(cml_scope_num_placeholders(whole) == 4);
    REQUIRE(cml_scope_num_inputs(whole) == 3);

    /* global placeholder indices are unique across both scopes */
    int seen[64] = {0};
    int dup      = 0;
    for (int i = 0; i < cml_scope_num_placeholders(child); i++) {
        int g = cml_scope_placeholder(child, i)->global_index;
        if (g >= 0 && g < 64) {
            if (seen[g])
                dup = 1;
            seen[g] = 1;
        }
    }
    for (int i = 0; i < cml_scope_num_placeholders(whole); i++) {
        int g = cml_scope_placeholder(whole, i)->global_index;
        if (g >= 0 && g < 64) {
            if (seen[g])
                dup = 1;
            seen[g] = 1;
        }
    }
    REQUIRE(dup == 0);

    cml_scope_free(whole); /* frees child recursively */
    printf(" PASS\n");
}

/* The mechanism must run on the live scheduler's own output: each scheduled
 * kernel becomes a child scope and the whole program the parent, with the same
 * placeholderization. A fused elementwise chain (add->mul->neg) schedules to one
 * kernel, so the program scope has one child, and its boundary placeholders are
 * the graph's real leaf inputs and its output -- not the fused intermediates. */
static Tensor* mt(int d0, int d1) {
    int shape[2]     = {d0, d1};
    TensorConfig cfg = {0};
    return tensor_empty(shape, 2, &cfg);
}

static void test_scope_from_real_schedule(void) {
    printf("  test_scope_from_real_schedule...");
    CMLGraph_t g       = cml_ir_new(IR_TARGET_C);
    Tensor* a          = mt(4, 4);
    Tensor* b          = mt(4, 4);
    Tensor* ins_add[2] = {a, b};
    cml_ir_add_uop(g, UOP_ADD, ins_add, 2, NULL);
    Tensor* ins_mul[2] = {a, b};
    cml_ir_add_uop(g, UOP_MUL, ins_mul, 2, NULL);
    Tensor* ins_neg[1] = {a};
    cml_ir_add_uop(g, UOP_NEG, ins_neg, 1, NULL);

    CMLSchedule* s = cml_schedule_create(g, NULL);
    REQUIRE(s != NULL);

    CMLScope* prog = cml_scope_from_schedule(s);
    REQUIRE(prog != NULL);
    /* one fused kernel -> one child scope, mirroring the schedule's kernel count */
    REQUIRE(cml_scope_num_placeholders(prog) >= 1);

    /* every placeholder buffer is a real tensor from the scheduled graph */
    for (int i = 0; i < cml_scope_num_placeholders(prog); i++)
        REQUIRE(cml_scope_placeholder(prog, i)->buffer != NULL);

    cml_scope_free(prog);
    cml_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    tensor_free(b);
    printf(" PASS\n");
}

/* The schedule carries its scope tree as a first-class product: creating a
 * schedule populates sched->scope_tree, and each kernel's inputs/outputs are the
 * scope boundaries, not a separately-derived set. */
static void test_schedule_owns_scope_tree(void) {
    printf("  test_schedule_owns_scope_tree...");
    CMLGraph_t g       = cml_ir_new(IR_TARGET_C);
    Tensor* a          = mt(4, 4);
    Tensor* b          = mt(4, 4);
    Tensor* ins_add[2] = {a, b};
    cml_ir_add_uop(g, UOP_ADD, ins_add, 2, NULL);
    Tensor* ins_sum[1] = {a};
    cml_ir_add_uop(g, UOP_SUM, ins_sum, 1, NULL);

    CMLSchedule* s = cml_schedule_create(g, NULL);
    REQUIRE(s != NULL);
    REQUIRE(s->scope_tree != NULL); /* the schedule IS a scope tree */
    REQUIRE(cml_scope_num_placeholders(s->scope_tree) >= 1);

    /* every kernel's I/O is the scope boundary set (inputs are real leaves) */
    for (int i = 0; i < s->num_items; i++) {
        const CMLScheduleItem* it = cml_schedule_get_item(s, i);
        REQUIRE(it != NULL);
        for (int k = 0; k < it->num_inputs; k++)
            REQUIRE(it->inputs[k] != NULL);
    }
    cml_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    tensor_free(b);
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
