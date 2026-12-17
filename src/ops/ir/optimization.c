#include "ops/ir/ir.h"
#include "ops/ir/optimization.h"
#include "ops/ir/execution.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include "ops/ir/z3_verify.h"
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Push @p node onto the DCE worklist and mark it used; false when the worklist cannot grow.
 * @param stack (struct IRNode***)
 * @param top (int*)
 * @param cap (int*)
 * @param node (struct IRNode*)
 * @return (bool)
 */
static bool dce_push(struct IRNode*** stack, int* top, int* cap, struct IRNode* node) {
    if (*top == *cap) {
        int ncap              = *cap ? *cap * 2 : 256;
        struct IRNode** grown = cml_realloc(*stack, (size_t)ncap * sizeof(struct IRNode*));
        if (!grown)
            return false;
        *stack = grown;
        *cap   = ncap;
    }
    node->is_used      = true;
    (*stack)[(*top)++] = node;
    return true;
}

/**
 * Mark nodes reachable from the tail and any externally-referenced outputs (DCE roots)
 * via a worklist walk; conservatively marks everything live on allocation failure.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void mark_reachable_nodes(CMLGraph_t ir) {
    if (!ir)
        return;

    for (struct IRNode* node = ir->head; node; node = node->next)
        node->is_used = false;

    struct IRNode** stack = NULL;
    int top = 0, cap = 0;
    bool ok = true;
    for (struct IRNode* node = ir->head; ok && node; node = node->next)
        if (node == ir->tail || (node->output && node->output->external_refs > 0))
            ok = dce_push(&stack, &top, &cap, node);

    while (ok && top > 0) {
        struct IRNode* current = stack[--top];
        for (int i = 0; ok && i < current->num_inputs; i++) {
            struct IRNode* producer = cml_ir_producer(current, i);
            if (producer && !producer->is_used)
                ok = dce_push(&stack, &top, &cap, producer);
        }
    }
    cml_free(stack);

    if (!ok) {
        LOG_ERROR("Failed to grow DCE stack; marking all nodes as used");
        for (struct IRNode* node = ir->head; node; node = node->next)
            node->is_used = true;
    }
}

/**
 * Unlink and free every node mark_reachable_nodes left unmarked, keeping the CSE table and node
 * count in sync.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int remove_dead_nodes(CMLGraph_t ir) {
    if (!ir)
        return -1;

    struct IRNode* prev = NULL;
    struct IRNode* node = ir->head;

    while (node) {
        struct IRNode* next = node->next;

        if (!node->is_used) {
            if (prev) {
                prev->next = next;
            } else {
                ir->head = next;
            }

            if (node == ir->tail) {
                ir->tail = prev;
            }

            Tensor* out = node->output;
            if (out && out->ir_node == node) {
                out->ir_node    = NULL;
                out->ir_context = ir;
                cml_ir_adopt_detached(ir, out);
                node->output = NULL;
            }
            cml_ir_destroy_node(ir, node);

            ir->node_count--;
        } else {
            prev = node;
        }

        node = next;
    }

    return 0;
}

/**
 * Optimize @p ir ahead of execution: remove nodes nothing reads, then apply the executor's own
 * preparation (decomposition and fusion), so the graph becomes exactly what execution runs.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_optimize(CMLGraph_t ir) {
    if (!ir)
        return -1;
    mark_reachable_nodes(ir);
    if (remove_dead_nodes(ir) != 0) {
        LOG_ERROR("Failed to remove dead nodes");
        return -1;
    }
    cml_ir_prepare_cpu(ir);

    const char* z3_env = getenv("CML_Z3_VERIFY");
    if (z3_env && z3_env[0] == '1') {
        CMLZ3Verifier* v = cml_z3_verifier_create(2000);
        if (v) {
            CMLVerifyResult r = cml_z3_verify_bounds(v, ir);
            if (r == CML_VERIFY_FAIL)
                LOG_ERROR("Z3 bounds verification FAILED on optimized graph");
            else if (r == CML_VERIFY_PASS)
                LOG_INFO("Z3 bounds verification passed");
            else
                LOG_DEBUG("Z3 verification unavailable (libz3 not loaded)");
            cml_z3_verifier_free(v);
        }
    }
    return 0;
}
