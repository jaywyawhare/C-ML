#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "test_require.h"
#include <time.h>

#include "ops/ir/tree_automaton.h"
#include "ops/ir/pattern_matcher.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "alloc/cml_allocator.h"

static struct IRNode* make_node(UOpType type, struct IRNode** srcs, int num_inputs) {
    struct IRNode* node = cml_calloc(1, sizeof(struct IRNode));
    node->type          = type;
    node->num_inputs    = num_inputs;
    if (num_inputs > 0) {
        node->input_nodes = cml_malloc((size_t)num_inputs * sizeof(struct IRNode*));
        for (int i = 0; i < num_inputs; i++)
            node->input_nodes[i] = srcs[i];
    }
    return node;
}

static struct IRNode* make_fill_node(float value) {
    struct IRNode* node   = cml_calloc(1, sizeof(struct IRNode));
    node->type            = UOP_FILL;
    node->num_inputs      = 0;
    node->output_ndim     = 1;
    node->output_shape    = cml_malloc(sizeof(int));
    node->output_shape[0] = 1;

    FillParams* fp = cml_malloc(sizeof(FillParams));
    fp->value      = value;
    fp->ndim       = 1;
    fp->shape      = cml_malloc(sizeof(int));
    fp->shape[0]   = 1;
    node->params   = fp;
    return node;
}

static void graph_append(struct CMLGraph* g, struct IRNode* node) {
    node->next = NULL;
    if (!g->head) {
        g->head = node;
        g->tail = node;
    } else {
        g->tail->next = node;
        g->tail       = node;
    }
    g->node_count++;
}

static void free_graph_nodes(struct CMLGraph* g) {
    struct IRNode* n = g->head;
    while (n) {
        struct IRNode* next = n->next;
        cml_free(n->input_nodes);
        cml_free(n->output_shape);
        if (n->params) {
            if (n->type == UOP_FILL) {
                FillParams* fp = (FillParams*)n->params;
                cml_free(fp->shape);
            }
            cml_free(n->params);
        }
        cml_free(n->users);
        cml_free(n);
        n = next;
    }
    g->head = g->tail = NULL;
    g->node_count     = 0;
}

static void test_compile_empty(void) {
    printf("  test_compile_empty...");

    CMLRewriteRegistry* reg = cml_rewrite_registry_create();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut == NULL);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_compile_builtin(void) {
    printf("  test_compile_builtin...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    REQUIRE(reg != NULL);
    REQUIRE(reg->num_rules > 0);

    CMLAutomaton* aut = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);
    REQUIRE(cml_automaton_num_states(aut) > 2);
    REQUIRE(cml_automaton_num_transitions(aut) > 0);

    printf(" states=%d transitions=%d", cml_automaton_num_states(aut),
           cml_automaton_num_transitions(aut));

    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_mul_by_one(void) {
    printf("  test_mul_by_one...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);

    struct CMLGraph graph;
    memset(&graph, 0, sizeof(graph));

    struct IRNode* x            = make_fill_node(42.0f);
    struct IRNode* one          = make_fill_node(1.0f);
    struct IRNode* mul_inputs[] = {x, one};
    struct IRNode* mul          = make_node(UOP_MUL, mul_inputs, 2);

    graph_append(&graph, x);
    graph_append(&graph, one);
    graph_append(&graph, mul);

    int rewrites = cml_automaton_rewrite(aut, &graph);
    REQUIRE(rewrites > 0);

    free_graph_nodes(&graph);
    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_add_zero(void) {
    printf("  test_add_zero...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);

    struct CMLGraph graph;
    memset(&graph, 0, sizeof(graph));

    struct IRNode* x            = make_fill_node(7.0f);
    struct IRNode* zero         = make_fill_node(0.0f);
    struct IRNode* add_inputs[] = {x, zero};
    struct IRNode* add          = make_node(UOP_ADD, add_inputs, 2);

    graph_append(&graph, x);
    graph_append(&graph, zero);
    graph_append(&graph, add);

    int rewrites = cml_automaton_rewrite(aut, &graph);
    REQUIRE(rewrites > 0);

    free_graph_nodes(&graph);
    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_constant_fold(void) {
    printf("  test_constant_fold...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);

    struct CMLGraph graph;
    memset(&graph, 0, sizeof(graph));

    struct IRNode* a            = make_fill_node(3.0f);
    struct IRNode* b            = make_fill_node(4.0f);
    struct IRNode* add_inputs[] = {a, b};
    struct IRNode* add          = make_node(UOP_ADD, add_inputs, 2);

    graph_append(&graph, a);
    graph_append(&graph, b);
    graph_append(&graph, add);

    int rewrites = cml_automaton_rewrite(aut, &graph);
    REQUIRE(rewrites > 0);

    struct IRNode* n  = graph.head;
    bool found_folded = false;
    while (n) {
        if (n->type == UOP_FILL && n->params) {
            FillParams* fp = (FillParams*)n->params;
            float diff     = fp->value - 7.0f;
            if (diff < 0)
                diff = -diff;
            if (diff < 1e-5f)
                found_folded = true;
        }
        n = n->next;
    }
    REQUIRE(found_folded);

    free_graph_nodes(&graph);
    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_neg_neg(void) {
    printf("  test_neg_neg...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);

    struct CMLGraph graph;
    memset(&graph, 0, sizeof(graph));

    struct IRNode* x             = make_fill_node(5.0f);
    struct IRNode* neg1_inputs[] = {x};
    struct IRNode* neg1          = make_node(UOP_NEG, neg1_inputs, 1);
    struct IRNode* neg2_inputs[] = {neg1};
    struct IRNode* neg2          = make_node(UOP_NEG, neg2_inputs, 1);

    graph_append(&graph, x);
    graph_append(&graph, neg1);
    graph_append(&graph, neg2);

    int rewrites = cml_automaton_rewrite(aut, &graph);
    REQUIRE(rewrites > 0);

    free_graph_nodes(&graph);
    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_fixpoint_convergence(void) {
    printf("  test_fixpoint_convergence...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);

    struct CMLGraph graph;
    memset(&graph, 0, sizeof(graph));

    struct IRNode* x             = make_fill_node(9.0f);
    struct IRNode* neg1_inputs[] = {x};
    struct IRNode* neg1          = make_node(UOP_NEG, neg1_inputs, 1);
    struct IRNode* neg2_inputs[] = {neg1};
    struct IRNode* neg2          = make_node(UOP_NEG, neg2_inputs, 1);
    struct IRNode* zero          = make_fill_node(0.0f);
    struct IRNode* add_inputs[]  = {neg2, zero};
    struct IRNode* add           = make_node(UOP_ADD, add_inputs, 2);

    graph_append(&graph, x);
    graph_append(&graph, neg1);
    graph_append(&graph, neg2);
    graph_append(&graph, zero);
    graph_append(&graph, add);

    int rewrites = cml_automaton_rewrite(aut, &graph);
    REQUIRE(rewrites >= 2);

    free_graph_nodes(&graph);
    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void test_stats(void) {
    printf("  test_stats...");

    REQUIRE(cml_automaton_num_states(NULL) == 0);
    REQUIRE(cml_automaton_num_transitions(NULL) == 0);

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(cml_automaton_num_states(aut) >= 2);
    REQUIRE(cml_automaton_num_transitions(aut) >= 1);

    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

static void bench_automaton_vs_linear(void) {
    printf("  bench_automaton_vs_linear...");

    CMLRewriteRegistry* reg = cml_rewrite_builtin_rules();
    CMLAutomaton* aut       = cml_automaton_compile(reg);
    REQUIRE(aut != NULL);

    int graph_size = 500;

    {
        struct CMLGraph graph;
        memset(&graph, 0, sizeof(graph));

        for (int i = 0; i < graph_size; i++)
            graph_append(&graph, make_fill_node((float)i));

        struct IRNode* one = make_fill_node(1.0f);
        graph_append(&graph, one);
        struct IRNode* mul_inputs[] = {graph.head, one};
        struct IRNode* mul          = make_node(UOP_MUL, mul_inputs, 2);
        graph_append(&graph, mul);

        clock_t start       = clock();
        int rewrites        = cml_automaton_rewrite(aut, &graph);
        clock_t end         = clock();
        double automaton_ms = (double)(end - start) * 1000.0 / CLOCKS_PER_SEC;
        printf(" automaton=%d rewrites %.2fms", rewrites, automaton_ms);

        free_graph_nodes(&graph);
    }

    {
        struct CMLGraph graph;
        memset(&graph, 0, sizeof(graph));

        for (int i = 0; i < graph_size; i++)
            graph_append(&graph, make_fill_node((float)i));

        struct IRNode* one = make_fill_node(1.0f);
        graph_append(&graph, one);
        struct IRNode* mul_inputs[] = {graph.head, one};
        struct IRNode* mul          = make_node(UOP_MUL, mul_inputs, 2);
        graph_append(&graph, mul);

        clock_t start    = clock();
        int rewrites     = cml_rewrite_apply(reg, &graph, 0);
        clock_t end      = clock();
        double linear_ms = (double)(end - start) * 1000.0 / CLOCKS_PER_SEC;
        printf(" linear=%d rewrites %.2fms", rewrites, linear_ms);

        free_graph_nodes(&graph);
    }

    cml_automaton_free(aut);
    cml_rewrite_registry_free(reg);

    printf(" PASS\n");
}

int main(void) {
    printf("test_tree_automaton:\n");

    test_compile_empty();
    test_compile_builtin();
    test_mul_by_one();
    test_add_zero();
    test_constant_fold();
    test_neg_neg();
    test_fixpoint_convergence();
    test_stats();
    bench_automaton_vs_linear();

    printf("All tree automaton tests passed.\n");
    return 0;
}
