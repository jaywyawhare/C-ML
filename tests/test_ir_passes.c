#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cml.h"
#include "ops/uops.h"
#include "ops/ir/ir.h"
#include "ops/ir/optimization.h"
#include "ops/ir/decompose.h"
#include "ops/ir/pattern_matcher.h"
#include "ops/ir/execution.h"
#include "ops/ir/export.h"
#include "ops/ir/internal.h"
#include "alloc/cml_allocator.h"
#include "tensor/realize.h"
#include "core/cml_flags.h"
#include "test_harness.h"

static TensorConfig cfg = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

static Tensor* mk23(const float* v) { return tensor_from_data((float*)v, (int[]){2, 3}, 2, &cfg); }

static void exec_and_check(const char* name, Tensor* y, const float* want, size_t n, float tol,
                           int* ok) {
    if (!y) {
        printf("  %-34s build failed\n", name);
        *ok = 0;
        cml_reset_ir_context();
        return;
    }
    tensor_ensure_executed(y);
    const float* got = (const float*)tensor_data_ptr(y);
    if (!got) {
        printf("  %-34s no data\n", name);
        *ok = 0;
        cml_reset_ir_context();
        return;
    }
    for (size_t i = 0; i < n; i++) {
        if (fabsf(got[i] - want[i]) > tol) {
            printf("  %-34s [%zu] got %g want %g\n", name, i, got[i], want[i]);
            *ok = 0;
            break;
        }
    }
    cml_reset_ir_context();
}

/**
 * Each composite op must survive cml_ir_decompose and produce the same value
 * as its primitive expansion.
 * @return (int)
 */
static int test_decompose_composites(void) {
    float a[6] = {1, 2, 3, 4, 5, 6};
    int ok     = 1;

    {
        Tensor* x                  = mk23(a);
        Tensor* y                  = uop_softmax(x, 1);
        static const float want[6] = {0.09003057f, 0.24472847f, 0.66524096f,
                                      0.09003057f, 0.24472847f, 0.66524096f};
        exec_and_check("decompose_softmax", y, want, 6, 1e-5f, &ok);
        tensor_free(x);
    }

    {
        Tensor* p = mk23(a);
        Tensor* t = mk23(a);
        for (int i = 0; i < 6; i++)
            ((float*)tensor_data_ptr(t))[i] *= 0.5f;
        Tensor* l = tensor_mse_loss(p, t);
        float acc = 0.0f;
        for (int i = 0; i < 6; i++)
            acc += ((float)(i + 1)) * ((float)(i + 1));
        float want = acc / 6.0f / 4.0f;
        exec_and_check("decompose_mse", l, &want, 1, 1e-5f, &ok);
        tensor_free(p);
        tensor_free(t);
    }

    return ok;
}
/**
 * DCE must keep nodes feeding the tail AND nodes whose outputs escaped the
 * graph (external refs), and drop truly dead ones.
 * @return (int)
 */
static int test_dce_roots(void) {
    cml_reset_ir_context();
    float a[6] = {1, 2, 3, 4, 5, 6};
    Tensor* x  = mk23(a);

    Tensor* dead = uop_sin(uop_exp(x));
    (void)dead;

    Tensor* live = uop_square(x);
    Tensor* y    = uop_neg(live);
    tensor_ensure_executed(y);
    int ok = 1;
    for (int i = 0; i < 6; i++) {
        if (fabsf(((const float*)tensor_data_ptr(y))[i] - (-((float)(i + 1)) * (float)(i + 1))) >
            1e-4f)
            ok = 0;
    }

    Tensor* kept = uop_add(x, x);
    tensor_realize(kept);
    kept->external_refs++;

    cml_ir_optimize(cml_ir_get_or_create_context());

    for (int i = 0; i < 6; i++) {
        if (fabsf(((const float*)tensor_data_ptr(kept))[i] - 2.0f * (float)(i + 1)) > 1e-4f)
            ok = 0;
    }

    kept->external_refs--;
    tensor_free(kept);
    tensor_free(y);
    if (dead)
        tensor_free(dead);
    if (live)
        tensor_free(live);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/**
 * DCE removes a whole dead chain, not only its last node, while the live cone survives and still
 * computes its value.
 * @return (int)
 */
static int test_dce_removes_dead_chain(void) {
    cml_reset_ir_context();
    float a[6]    = {1, 2, 3, 4, 5, 6};
    Tensor* x     = mk23(a);
    Tensor* dead  = uop_sin(uop_exp(x));
    Tensor* y     = uop_neg(uop_square(x));
    CMLGraph_t ir = cml_ir_get_or_create_context();

    int ok = dead && y && cml_ir_optimize(ir) == 0 && ir->tail != NULL;
    for (struct IRNode* n = ir->head; n; n = n->next)
        ok &= n->type != UOP_EXP && n->type != UOP_SIN;
    const float* got = ok ? (const float*)tensor_data_ptr(y) : NULL;
    for (int i = 0; i < 6; i++)
        ok &= got && fabsf(got[i] + a[i] * a[i]) < 1e-5f;

    tensor_free(x);
    if (dead)
        tensor_free(dead);
    if (y)
        tensor_free(y);
    cml_reset_ir_context();
    return ok;
}

/**
 * CSE via intern: identical subgraphs built twice should reuse one node and
 * both consumers read the same values.
 * @return (int)
 */
static int test_cse_interning(void) {
    cml_reset_ir_context();
    float a[6] = {1, 2, 3, 4, 5, 6};
    Tensor* x  = mk23(a);

    Tensor* s1 = uop_exp(uop_sqrt(x));
    Tensor* s2 = uop_exp(uop_sqrt(x));

    int ok = 1;
    if (s1 && s2 && s1->ir_node && s2->ir_node) {
        ok &= (s1->ir_node == s2->ir_node);
    }
    tensor_ensure_executed(s1 ? s1 : s2);
    if (s1) {
        const float* g = (const float*)tensor_data_ptr(s1);
        ok &= fabsf(g[3] - expf(sqrtf(4.0f))) < 1e-5f;
    }
    tensor_free(x);
    if (s1)
        tensor_free(s1);
    if (s2)
        tensor_free(s2);
    cml_reset_ir_context();
    return ok;
}

/**
 * Pattern matcher API: builders accept valid trees and free cleanly; matching
 * machinery survives malformed input.
 * @return (int)
 */
static int test_pattern_matcher_contract(void) {
    int ok = 1;

    CMLPatternNode* any = cml_pattern_any();
    CMLPatternNode* cap = cml_pattern_capture("x");
    CMLPatternNode* add = NULL;
    {
        CMLPatternNode* ins[2] = {any, cap};
        add                    = cml_pattern_op(UOP_ADD, ins, 2);
    }
    CMLPatternNode* mul = NULL;
    if (add) {
        CMLPatternNode* ins2[2] = {add, cml_pattern_any()};
        mul                     = cml_pattern_op(UOP_MUL, ins2, 2);
    }
    ok &= mul != NULL;
    cml_pattern_free(mul);

    cml_pattern_free(cml_pattern_op(UOP_ADD, NULL, 2));
    cml_pattern_free(cml_pattern_op(UOP_ADD, NULL, 0));
    cml_pattern_capture(NULL);
    cml_pattern_free(NULL);

    return ok;
}

/**
 * Optimize pipeline on an already-primitive graph is idempotent and keeps
 * values intact.
 * @return (int)
 */
static int test_optimize_idempotent(void) {
    cml_reset_ir_context();
    float a[6] = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f};
    Tensor* x  = mk23(a);

    Tensor* y     = uop_add(uop_mul(x, x), x);
    CMLGraph_t ir = cml_ir_get_or_create_context();

    tensor_ensure_executed(y);
    float before[6];
    memcpy(before, tensor_data_ptr(y), sizeof(before));

    cml_ir_optimize(ir);
    cml_ir_execute(ir);

    int ok           = 1;
    const float* got = (const float*)tensor_data_ptr(y);
    for (int i = 0; i < 6; i++) {
        if (fabsf(got[i] - before[i]) > 1e-5f)
            ok = 0;
    }

    tensor_free(x);
    if (y)
        tensor_free(y);
    cml_reset_ir_context();
    return ok;
}

/**
 * cml_ir_optimize applies the executor's own preparation: the elementwise chain becomes one fused
 * node, the graph export shows it, and executing the optimized graph gives the same values.
 * @return (int)
 */
static int test_optimize_is_execution_pipeline(void) {
    cml_reset_ir_context();
    float a[6]    = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};
    Tensor* x     = mk23(a);
    Tensor* y     = uop_neg(uop_exp(uop_add(x, x)));
    CMLGraph_t ir = cml_ir_get_or_create_context();

    int ok    = y && cml_ir_optimize(ir) == 0;
    int fused = 0;
    for (struct IRNode* n = ir->head; ok && n; n = n->next)
        fused += n->type == UOP_FUSED_ELEMENTWISE;
    char* json = ok ? cml_ir_export_graph_json(ir) : NULL;
    ok &= fused == 1 && json && strstr(json, "\"label\":\"FUSED_ELEMENTWISE\"") &&
          strstr(json, "\"is_fused\":true");
    cml_free(json);

    const float* got = ok ? (const float*)tensor_data_ptr(y) : NULL;
    for (int i = 0; i < 6; i++)
        ok &= got && fabsf(got[i] + expf(a[i] + a[i])) <= 1e-5f * expf(a[i] + a[i]);

    tensor_free(x);
    tensor_free(y);
    cml_reset_ir_context();
    return ok;
}

/**
 * The viz kernel report is captured from the real execution: before preparation it lists the
 * separate ops, after it the fused kernel that actually ran.
 * @return (int)
 */
static int test_viz_kernels_show_execution(void) {
    cml_reset_ir_context();
    int prev   = cml_flag_push(CML_FLAG_VIZ, 1);
    float a[6] = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};
    Tensor* x  = mk23(a);
    Tensor* y  = uop_neg(uop_exp(uop_add(x, x)));
    int ok     = y && tensor_data_ptr(y) != NULL;
    char* json = ok ? cml_ir_viz_kernels_json() : NULL;
    cml_flag_pop(CML_FLAG_VIZ, prev);
    const char* opt = json ? strstr(json, "\"optimized\":") : NULL;
    ok &= opt && strstr(json, "kernel_EXP") && strstr(json, "kernel_EXP") < opt &&
          strstr(opt, "\"isFused\":true") && !strstr(opt, "kernel_EXP");
    cml_free(json);
    tensor_free(x);
    tensor_free(y);
    cml_reset_ir_context();
    return ok;
}

/**
 * Fusion and lowering destroy nodes, so every producer edge left in the graph after a fused
 * execution, and on nodes built afterwards, must point at a node still in the graph.
 * @return (int)
 */
static int test_edges_stay_in_graph_after_fusion(void) {
    cml_reset_ir_context();
    float a[6] = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};
    Tensor* x  = mk23(a);
    Tensor* y  = uop_exp(uop_neg(uop_add(x, x)));
    Tensor* w  = uop_sqrt(x);
    tensor_ensure_executed(w);
    Tensor* z = uop_add(uop_mul(y, y), w);

    int ok        = 1;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    for (struct IRNode* p = ir->head; p; p = p->next) {
        for (int i = 0; i < p->num_inputs; i++) {
            struct IRNode* producer = cml_ir_producer(p, i);
            bool member             = producer == NULL;
            for (struct IRNode* q = ir->head; q && !member; q = q->next)
                member = q == producer;
            ok &= member;
        }
    }

    tensor_free(x);
    tensor_free(y);
    tensor_free(w);
    tensor_free(z);
    cml_reset_ir_context();
    return ok;
}

/**
 * The graph JSON export visits each node once; it used to walk every root-to-leaf path, which
 * doubles with each residual block.
 * @return (int)
 */
static int test_export_json_residual_chain(void) {
    cml_reset_ir_context();
    float a[6] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    Tensor* x  = mk23(a);
    Tensor* y  = x;
    for (int i = 0; i < 40; i++)
        y = uop_add(y, uop_mul(y, y));

    const char* path = test_tmp_path("cml_export_residual.json");
    int ok           = autograd_export_json(y, path) == 0;
    remove(path);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    cml_init();

    printf("=== IR pass coverage (decompose / DCE / CSE / patterns) ===\n");
    TEST(decompose_composites);
    TEST(dce_roots);
    TEST(dce_removes_dead_chain);
    TEST(cse_interning);
    TEST(pattern_matcher_contract);
    TEST(optimize_idempotent);
    TEST(optimize_is_execution_pipeline);
    TEST(viz_kernels_show_execution);
    TEST(edges_stay_in_graph_after_fusion);
    TEST(export_json_residual_chain);

    cml_cleanup();
    return TEST_SUMMARY();
}
