#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cml.h"
#include "ops/ir/schedule.h"
#include "ops/ir/multi_output.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static int test_multi_output_analyze_no_merge(void) {
    CMLGraph_t g      = cml_ir_new(IR_TARGET_C);
    Tensor* a         = empty_mat(4, 4);
    Tensor* b         = empty_mat(4, 4);
    Tensor* c         = empty_mat(4, 4);
    Tensor* ins_ab[2] = {a, b};
    Tensor* ins_ac[2] = {a, c};

    cml_ir_add_uop(g, UOP_ADD, ins_ab, 2, NULL);
    cml_ir_add_uop(g, UOP_SUM, (Tensor*[]){a}, 1, NULL);
    cml_ir_add_uop(g, UOP_MUL, ins_ac, 2, NULL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int* merge_groups    = NULL;
    int num_merges       = 0;
    cml_multi_output_analyze(s, &merge_groups, &num_merges);

    int ok = (num_merges == 0);

    cml_free(merge_groups);
    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    tensor_free(b);
    tensor_free(c);
    return ok;
}

static int test_multi_output_analyze_null(void) {
    int* mg = NULL;
    int nm  = 0;
    int rc  = cml_multi_output_analyze(NULL, &mg, &nm);
    return (rc == -1 && nm == 0);
}

static int test_multi_output_fuse_null(void) {
    int rc = cml_multi_output_fuse(NULL, NULL, 0);
    return (rc == -1);
}

static int test_multi_output_same_inputs(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM, UOP_MUL);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.allow_reduce_elem_fusion = false;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);

    int groups_before = s->num_groups;

    int* merge_groups = NULL;
    int num_merges    = 0;
    int found         = cml_multi_output_analyze(s, &merge_groups, &num_merges);

    int ok = 1;
    if (found > 0) {
        cml_multi_output_fuse(s, merge_groups, num_merges);
        ok = (s->num_groups < groups_before);
    }

    cml_free(merge_groups);
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

/**
 * Schedule a / sum(a) with reduce->elementwise fusion on or off.
 * @param fuse (bool)
 * @param nodes (int*) - receives the node count of the first group
 * @return (int) group count, or -1 without a schedule
 */
static int sum_div_groups(bool fuse, int* nodes) {
    CMLGraph_t g    = cml_ir_new(IR_TARGET_C);
    Tensor* a       = empty_mat(4, 4);
    Tensor* ins1[1] = {a};

    cml_ir_add_uop(g, UOP_SUM, ins1, 1, NULL);
    Tensor* sum_out    = tensor_from_ir_node(cml_ir_get_tail(g), g);
    Tensor* ins_div[2] = {a, sum_out};
    cml_ir_add_uop(g, UOP_DIV, ins_div, 2, NULL);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.allow_reduce_elem_fusion = fuse;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);
    int groups                    = s ? s->num_groups : -1;
    *nodes                        = groups > 0 ? s->groups[0]->num_nodes : 0;

    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    return groups;
}

static int test_reduce_elem_fusion_enabled(void) {
    int nodes;
    return sum_div_groups(true, &nodes) == 1 && nodes == 2;
}

static int test_reduce_elem_fusion_disabled(void) {
    int nodes;
    return sum_div_groups(false, &nodes) == 2;
}

static int test_reduce_elem_multi_consumer_blocked(void) {
    CMLGraph_t g    = cml_ir_new(IR_TARGET_C);
    Tensor* a       = empty_mat(4, 4);
    Tensor* ins1[1] = {a};

    cml_ir_add_uop(g, UOP_SUM, ins1, 1, NULL);
    Tensor* sum_out = tensor_from_ir_node(cml_ir_get_tail(g), g);
    Tensor* ins2[2] = {a, sum_out};
    cml_ir_add_uop(g, UOP_DIV, ins2, 2, NULL);
    Tensor* ins3[1] = {sum_out};
    cml_ir_add_uop(g, UOP_NEG, ins3, 1, NULL);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.allow_reduce_elem_fusion = true;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_groups == 2);

    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    return ok;
}

static int test_reduce_elem_softmax_pattern(void) {
    CMLGraph_t g    = cml_ir_new(IR_TARGET_C);
    Tensor* x       = empty_mat(4, 8);
    Tensor* ins1[1] = {x};

    cml_ir_add_uop(g, UOP_EXP, ins1, 1, NULL);
    Tensor* exp_out    = tensor_from_ir_node(cml_ir_get_tail(g), g);
    Tensor* ins_sum[1] = {exp_out};
    cml_ir_add_uop(g, UOP_SUM, ins_sum, 1, NULL);
    Tensor* sum_out    = tensor_from_ir_node(cml_ir_get_tail(g), g);
    Tensor* ins_div[2] = {exp_out, sum_out};
    cml_ir_add_uop(g, UOP_DIV, ins_div, 2, NULL);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.allow_reduce_elem_fusion = true;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_groups == 1 && s->groups[0]->num_nodes == 3);

    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(x);
    return ok;
}

static int test_bfs_single_group(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD);

    CMLScheduleOptions opts = cml_schedule_default_options();
    opts.schedule_order     = CML_SCHEDULE_ORDER_BFS;
    CMLFusionSchedule* s    = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_groups == 1 && s->num_ordered == 1 && s->execution_order[0] == 0);

    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_bfs_linear_chain(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM, UOP_MUL);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.schedule_order           = CML_SCHEDULE_ORDER_BFS;
    opts.allow_reduce_elem_fusion = false;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_ordered == s->num_groups);
    if (ok) {
        for (int i = 0; i < s->num_ordered; i++) {
            if (s->execution_order[i] < 0 || s->execution_order[i] >= s->num_groups) {
                ok = 0;
                break;
            }
        }
    }

    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_bfs_all_groups_visited(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM, UOP_MUL, UOP_SUM, UOP_NEG);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.schedule_order           = CML_SCHEDULE_ORDER_BFS;
    opts.allow_reduce_elem_fusion = false;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_ordered == s->num_groups);

    int* visited = cml_calloc((size_t)s->num_groups, sizeof(int));
    if (ok && visited) {
        for (int i = 0; i < s->num_ordered; i++) {
            visited[s->execution_order[i]] = 1;
        }
        for (int i = 0; i < s->num_groups; i++) {
            if (!visited[i]) {
                ok = 0;
                break;
            }
        }
    }
    cml_free(visited);

    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_bfs_topo_default(void) {
    CMLGraph_t g   = cml_ir_new(IR_TARGET_C);
    Tensor* a      = empty_mat(4, 4);
    Tensor* ins[1] = {a};

    cml_ir_add_uop(g, UOP_NEG, ins, 1, NULL);
    cml_ir_add_uop(g, UOP_SUM, ins, 1, NULL);
    cml_ir_add_uop(g, UOP_EXP, ins, 1, NULL);

    CMLScheduleOptions opts       = cml_schedule_default_options();
    opts.allow_reduce_elem_fusion = false;
    CMLFusionSchedule* s          = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_ordered == s->num_groups);
    if (ok) {
        for (int i = 0; i < s->num_ordered; i++) {
            if (s->execution_order[i] != i) {
                ok = 0;
                break;
            }
        }
    }

    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    return ok;
}

static int test_bfs_empty_graph(void) {
    CMLGraph_t g = cml_ir_new(IR_TARGET_C);

    CMLScheduleOptions opts = cml_schedule_default_options();
    opts.schedule_order     = CML_SCHEDULE_ORDER_BFS;
    CMLFusionSchedule* s    = cml_fusion_schedule_create(g, &opts);

    int ok = (s != NULL && s->num_groups == 0 && s->num_ordered == 0);

    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    return ok;
}

static int test_schedule_options_defaults(void) {
    CMLScheduleOptions opts = cml_schedule_default_options();
    int ok =
        (opts.allow_reduce_elem_fusion == true && opts.schedule_order == CML_SCHEDULE_ORDER_TOPO);
    return ok;
}

int main(void) {
    printf("\ntest_compiler_features\n\n");

    printf("  -- Multi-output kernel codegen --\n");
    TEST(multi_output_analyze_null);
    TEST(multi_output_fuse_null);
    TEST(multi_output_analyze_no_merge);
    TEST(multi_output_same_inputs);

    printf("  -- Reduce->elem fusion --\n");
    TEST(reduce_elem_fusion_enabled);
    TEST(reduce_elem_fusion_disabled);
    TEST(reduce_elem_multi_consumer_blocked);
    TEST(reduce_elem_softmax_pattern);

    printf("  -- BFS kernel scheduling --\n");
    TEST(bfs_single_group);
    TEST(bfs_linear_chain);
    TEST(bfs_all_groups_visited);
    TEST(bfs_topo_default);
    TEST(bfs_empty_graph);
    TEST(schedule_options_defaults);

    return TEST_SUMMARY();
}
