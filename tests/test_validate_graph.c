#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/validate.h"
#include "test_harness.h"

/**
 * Build where(x<y, x, y) + x and its sum on a fresh graph; returns the graph.
 * @return (CMLGraph_t)
 */
static CMLGraph_t build_graph(void) {
    cml_ir_reset_global_context();
    float a[4] = {1, 5, 3, 0}, b[4] = {2, 4, 3, 1};
    int shape[1]    = {4};
    Tensor* x       = tensor_from_data(a, shape, 1, NULL);
    Tensor* y       = tensor_from_data(b, shape, 1, NULL);
    Tensor* m       = uop_cmplt(x, y);
    WhereParams wp  = {.cond = m, .a = x, .b = y};
    Tensor* w       = uop_add(uop_where(&wp), x);
    ReduceParams rp = {NULL, 0, false};
    Tensor* r       = uop_sum(w, &rp);
    (void)r;
    tensor_free(x);
    tensor_free(y);
    return cml_ir_get_or_create_context();
}

/**
 * Validate with default options and return the first code.
 * @param ir (CMLGraph_t)
 * @return (CMLValidateCode)
 */
static CMLValidateCode validate(CMLGraph_t ir) {
    CMLValidateOpts opts = cml_validate_default_opts();
    opts.check_cycles    = true;
    opts.check_dtypes    = true;
    CMLValidateDiag diags[16];
    int nd = 0;
    return cml_validate_graph(ir, &opts, diags, 16, &nd);
}

/**
 * A well-formed graph (including a ternary WHERE) validates cleanly.
 * @return (int)
 */
static int test_valid_graph_ok(void) { return validate(build_graph()) == CML_VALID_OK; }

/**
 * Pointing the first node's input at the final sum (its own consumer) is reported as a cycle.
 * @return (int)
 */
static int test_cycle_detected(void) {
    CMLGraph_t ir        = build_graph();
    struct IRNode* first = ir->head;
    struct IRNode* last  = ir->tail;
    if (!first || !last || first == last || first->num_inputs < 1 || !first->input_nodes)
        return 0;
    struct IRNode* saved  = first->input_nodes[0];
    first->input_nodes[0] = last;
    CMLValidateCode code  = validate(ir);
    first->input_nodes[0] = saved;
    return code == CML_VALID_CYCLE && validate(ir) == CML_VALID_OK;
}

/**
 * A binary node whose output dtype contradicts promotion is reported as a dtype mismatch.
 * @return (int)
 */
static int test_dtype_mismatch_detected(void) {
    CMLGraph_t ir      = build_graph();
    struct IRNode* bad = NULL;
    for (struct IRNode* p = ir->head; p && !bad; p = p->next)
        if (uop_kind(p->type) == CML_UOP_KIND_BINARY && p->output && p->output->dtype != DTYPE_BOOL)
            bad = p;
    if (!bad)
        return 0;
    DType saved          = bad->output->dtype;
    bad->output->dtype   = DTYPE_INT8;
    CMLValidateCode code = validate(ir);
    bad->output->dtype   = saved;
    return code == CML_VALID_DTYPE_MISMATCH;
}

/**
 * A NULL input slot is reported as a missing input.
 * @return (int)
 */
static int test_missing_input_detected(void) {
    CMLGraph_t ir        = build_graph();
    struct IRNode* first = ir->head;
    if (!first || first->num_inputs < 1 || !first->inputs)
        return 0;
    Tensor* saved        = first->inputs[0];
    first->inputs[0]     = NULL;
    CMLValidateCode code = validate(ir);
    first->inputs[0]     = saved;
    return code == CML_VALID_MISSING_INPUT;
}

int main(void) {
    cml_init();
    printf("=== IR graph validator ===\n");
    TEST(valid_graph_ok);
    TEST(cycle_detected);
    TEST(missing_input_detected);
    TEST(dtype_mismatch_detected);
    cml_ir_reset_global_context();
    return TEST_SUMMARY();
}
