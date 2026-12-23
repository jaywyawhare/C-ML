#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cml.h"
#include "ops/ir/schedule.h"
#include "ops/ir/ir.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "test_harness.h"

static int test_fusion_create_empty(void) {
    CMLGraph_t g         = cml_ir_new(IR_TARGET_C);
    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok =
        (s != NULL && s->num_groups == 0 && s->total_ops_before == 0 && s->total_groups_after == 0);
    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    return ok;
}

static int test_fusion_create_null(void) {
    CMLFusionSchedule* s = cml_fusion_schedule_create(NULL, NULL);
    int ok               = (s != NULL && s->num_groups == 0);
    cml_fusion_schedule_free(s);
    return ok;
}

static int test_fusion_free_null(void) {
    cml_fusion_schedule_free(NULL);
    return 1;
}

static int test_fusion_single_op(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->num_groups == 1 && s->total_ops_before == 1);
    if (ok) {
        ok = (s->groups[0] != NULL && s->groups[0]->num_nodes == 1 &&
              s->groups[0]->type == SCHED_ELEMENTWISE);
    }
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_analyze_fusion_elem_elem(void) {
    CMLGraph_t g   = cml_ir_new(IR_TARGET_C);
    Tensor* a      = empty_mat(4, 4);
    Tensor* b      = empty_mat(4, 4);
    Tensor* ins[2] = {a, b};

    cml_ir_add_uop(g, UOP_ADD, ins, 2, NULL);
    struct IRNode* node_add = cml_ir_get_tail(g);

    cml_ir_add_uop(g, UOP_MUL, ins, 2, NULL);
    struct IRNode* node_mul = cml_ir_get_tail(g);

    CMLFusionAnalysis analysis = cml_schedule_analyze_fusion(node_add, node_mul);
    int ok                     = (analysis.can_fuse == true);

    cml_ir_free(g);
    tensor_free(a);
    tensor_free(b);
    return ok;
}

static int test_analyze_fusion_reduce_elem_no(void) {
    CMLGraph_t g = cml_ir_new(IR_TARGET_C);
    Tensor* a    = empty_mat(4, 4);
    Tensor* b    = empty_mat(4, 4);

    Tensor* ins_sum[1] = {a};
    cml_ir_add_uop(g, UOP_SUM, ins_sum, 1, NULL);
    struct IRNode* node_sum = cml_ir_get_tail(g);

    Tensor* ins_add[2] = {a, b};
    cml_ir_add_uop(g, UOP_ADD, ins_add, 2, NULL);
    struct IRNode* node_add = cml_ir_get_tail(g);

    CMLFusionAnalysis analysis = cml_schedule_analyze_fusion(node_sum, node_add);
    int ok                     = (analysis.can_fuse == false);

    cml_ir_free(g);
    tensor_free(a);
    tensor_free(b);
    return ok;
}

static int test_analyze_fusion_null(void) {
    CMLFusionAnalysis analysis = cml_schedule_analyze_fusion(NULL, NULL);
    return (analysis.can_fuse == false && analysis.benefit == 0.0f);
}

static int test_fusion_elementwise_chain_fused(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_MUL, UOP_NEG);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->num_groups == 1 && s->total_ops_before == 3);
    if (ok) {
        ok = (s->groups[0]->num_nodes == 3 && s->groups[0]->type == SCHED_ELEMENTWISE);
    }
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_fusion_movement_no_kernel(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_RESHAPE, UOP_MUL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->num_groups == 1 && s->total_ops_before == 3);
    if (ok) {
        ok = (s->groups[0]->num_nodes == 3);
    }
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_fusion_movement_only(void) {
    CMLGraph_t g   = cml_ir_new(IR_TARGET_C);
    Tensor* a      = empty_mat(4, 4);
    Tensor* ins[1] = {a};

    cml_ir_add_uop(g, UOP_RESHAPE, ins, 1, NULL);
    cml_ir_add_uop(g, UOP_PERMUTE, ins, 1, NULL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->total_ops_before == 2);
    ok                   = ok && (s->num_groups == 1);
    if (ok) {
        ok = (s->groups[0]->type == SCHED_MOVEMENT);
    }
    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    return ok;
}

static int test_fusion_reduce_breaks_fusion(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM, UOP_MUL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->total_ops_before == 3 && s->num_groups == 2);
    if (ok) {
        ok = (s->groups[0]->type == SCHED_REDUCE && s->groups[0]->num_nodes == 2);
        ok = ok && (s->groups[1]->type == SCHED_ELEMENTWISE && s->groups[1]->num_nodes == 1);
    }
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_fusion_matmul_bias_fused(void) {
    CMLGraph_t g = cml_ir_new(IR_TARGET_C);
    Tensor* a    = empty_mat(4, 8);
    Tensor* b    = empty_mat(8, 4);
    Tensor* bias = empty_mat(1, 4);

    Tensor* ins_mm[2] = {a, b};
    cml_ir_add_uop(g, UOP_MATMUL, ins_mm, 2, NULL);

    Tensor* ins_add[2] = {a, bias};
    cml_ir_add_uop(g, UOP_ADD, ins_add, 2, NULL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->num_groups == 1);
    if (ok) {
        ok = (s->groups[0]->type == SCHED_MATMUL && s->groups[0]->num_nodes == 2);
    }
    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    tensor_free(b);
    tensor_free(bias);
    return ok;
}

static int test_fusion_ratio_gt_1(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_MUL, UOP_SUB, UOP_NEG, UOP_EXP, UOP_SIGMOID);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->total_ops_before == 6 && s->total_groups_after == 1 &&
              s->fusion_ratio > 1.0f);
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_fusion_ratio_value(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_MUL, UOP_SUB, UOP_NEG, UOP_EXP, UOP_SIGMOID);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    float ratio          = s ? s->fusion_ratio : 0.0f;
    int ok               = (ratio > 5.5f && ratio < 6.5f);
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_fusion_execution_order(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM, UOP_MUL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok = (s != NULL && s->execution_order != NULL && s->num_ordered == s->num_groups);
    if (ok) {
        for (int i = 0; i < s->num_ordered; i++) {
            if (s->execution_order[i] != i) {
                ok = 0;
                break;
            }
        }
    }
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

static int test_fusion_print(void) {
    CMLGraph_t g   = cml_ir_new(IR_TARGET_C);
    Tensor* a      = empty_mat(2, 2);
    Tensor* ins[1] = {a};
    cml_ir_add_uop(g, UOP_NEG, ins, 1, NULL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    cml_fusion_schedule_print(s);
    cml_fusion_schedule_print(NULL);
    cml_fusion_schedule_free(s);
    cml_ir_free(g);
    tensor_free(a);
    return 1;
}

static int test_fusion_group_colors(void) {
    Tensor* ab[2];
    CMLGraph_t g = AB_GRAPH(ab, UOP_ADD, UOP_SUM, UOP_MUL);

    CMLFusionSchedule* s = cml_fusion_schedule_create(g, NULL);
    int ok               = (s != NULL && s->num_groups == 2);
    if (ok) {
        ok = (s->groups[0]->color != s->groups[1]->color);
    }
    cml_fusion_schedule_free(s);
    ab_graph_free(g, ab);
    return ok;
}

int main(void) {
    printf("\ntest_fusion_scheduler\n\n");

    TEST(fusion_create_empty);
    TEST(fusion_create_null);
    TEST(fusion_free_null);
    TEST(fusion_single_op);
    TEST(analyze_fusion_elem_elem);
    TEST(analyze_fusion_reduce_elem_no);
    TEST(analyze_fusion_null);
    TEST(fusion_elementwise_chain_fused);
    TEST(fusion_movement_no_kernel);
    TEST(fusion_movement_only);
    TEST(fusion_reduce_breaks_fusion);
    TEST(fusion_matmul_bias_fused);
    TEST(fusion_ratio_gt_1);
    TEST(fusion_ratio_value);
    TEST(fusion_execution_order);
    TEST(fusion_print);
    TEST(fusion_group_colors);

    return TEST_SUMMARY();
}
