#include "ops/ir/ir.h"
#include "ops/ir/optimization.h"
#include "ops/ir/pattern_matcher.h"
#include "ops/ir/internal.h"
#include "ops/ir/rewrite_trace.h"
#include "core/logging.h"
#include "core/cml_flags.h"
#include "ops/ir/z3_verify.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include "alloc/cml_allocator.h"

/**
 * Recompute each node's consumer (users) list from the graph's input references.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int build_dependency_graph(CMLGraph_t ir) {
    if (!ir)
        return -1;

    struct IRNode* node = ir->head;
    while (node) {
        node->use_count = 0;
        if (node->users) {
            cml_free(node->users);
            node->users          = NULL;
            node->users_capacity = 0;
        }
        node = node->next;
    }

    node = ir->head;
    while (node) {
        for (int i = 0; i < node->num_inputs; i++) {
            struct IRNode* producer = cml_ir_producer(node, i);
            if (producer) {
                if (producer->use_count >= producer->users_capacity) {
                    int new_capacity =
                        producer->users_capacity == 0 ? 4 : producer->users_capacity * 2;
                    struct IRNode** new_users =
                        cml_realloc(producer->users, (size_t)new_capacity * sizeof(struct IRNode*));
                    if (!new_users)
                        return -1;
                    producer->users          = new_users;
                    producer->users_capacity = new_capacity;
                }
                producer->users[producer->use_count++] = node;
            }
        }
        node = node->next;
    }

    return 0;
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

    struct IRNode* node = ir->head;
    while (node) {
        node->is_used = false;
        node          = node->next;
    }

    int stack_capacity    = 256;
    int stack_top         = 0;
    struct IRNode** stack = cml_malloc((size_t)stack_capacity * sizeof(struct IRNode*));
    if (!stack) {
        LOG_ERROR("Failed to allocate DCE stack; marking all nodes as used");
        node = ir->head;
        while (node) {
            node->is_used = true;
            node          = node->next;
        }
        return;
    }

    if (ir->tail) {
        stack[stack_top++] = ir->tail;
        ir->tail->is_used  = true;
    }

    node = ir->head;
    while (node) {
        if (!node->is_used && node->output && node->output->external_refs > 0) {
            if (stack_top >= stack_capacity) {
                int new_capacity = stack_capacity * 2;
                struct IRNode** new_stack =
                    cml_realloc(stack, (size_t)new_capacity * sizeof(struct IRNode*));
                if (!new_stack) {
                    LOG_ERROR("Failed to grow DCE stack; marking all nodes as used");
                    cml_free(stack);
                    node = ir->head;
                    while (node) {
                        node->is_used = true;
                        node          = node->next;
                    }
                    return;
                }
                stack          = new_stack;
                stack_capacity = new_capacity;
            }
            stack[stack_top++] = node;
            node->is_used      = true;
        }
        node = node->next;
    }

    while (stack_top > 0) {
        struct IRNode* current = stack[--stack_top];

        for (int i = 0; i < current->num_inputs; i++) {
            struct IRNode* producer = cml_ir_producer(current, i);
            if (producer && !producer->is_used) {
                producer->is_used = true;
                if (stack_top >= stack_capacity) {
                    int new_capacity = stack_capacity * 2;
                    struct IRNode** new_stack =
                        cml_realloc(stack, (size_t)new_capacity * sizeof(struct IRNode*));
                    if (!new_stack) {
                        LOG_ERROR("Failed to grow DCE stack; marking all nodes as used");
                        cml_free(stack);
                        for (node = ir->head; node; node = node->next)
                            node->is_used = true;
                        return;
                    }
                    stack          = new_stack;
                    stack_capacity = new_capacity;
                }
                stack[stack_top++] = producer;
            }
        }
    }

    cml_free(stack);
}

/**
 * Unlink and free unmarked, unused nodes, keeping the CSE table and node count in sync.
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

        if (!node->is_used && node->use_count == 0) {
            if (prev) {
                prev->next = next;
            } else {
                ir->head = next;
            }

            if (node == ir->tail) {
                ir->tail = prev;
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
 * True if node2 consumes node1's output tensor.
 * @param node1 (struct IRNode*)
 * @param node2 (struct IRNode*)
 * @return (bool)
 */
static bool node_uses_output(struct IRNode* node1, struct IRNode* node2) {
    if (!node1 || !node2)
        return false;

    for (int i = 0; i < node2->num_inputs; i++)
        if (cml_ir_producer(node2, i) == node1)
            return true;
    return false;
}

/**
 * Decide whether a producer/consumer pair matches a known fusion pattern (FMA, NEG+ADD,
 * identity collapses, elementwise/reduction chains); returns the chosen type via out-param.
 * @param node1 (struct IRNode*)
 * @param node2 (struct IRNode*)
 * @param fusion_type (FusionType*)
 * @return (bool)
 */
static bool can_fuse_operations(struct IRNode* node1, struct IRNode* node2,
                                FusionType* fusion_type) {
    if (!node1 || !node2 || !fusion_type)
        return false;

    if (!node_uses_output(node1, node2))
        return false;

    if (node1->type == UOP_MUL && node2->type == UOP_ADD) {
        *fusion_type = FUSION_FMA;
        return true;
    }

    if (node1->type == UOP_NEG && node2->type == UOP_ADD) {
        *fusion_type = FUSION_NEG_ADD;
        return true;
    }

    if (node1->type == UOP_EXP && node2->type == UOP_LOG) {
        *fusion_type = FUSION_EXP_LOG;
        return true;
    }

    if (node1->type == UOP_MUL && node2->type == UOP_DIV) {
        if (node1->num_inputs >= 1 && node2->num_inputs >= 2) {
            if (cml_ir_same_input(node2, 1, node1, 0) || cml_ir_same_input(node2, 1, node1, 1)) {
                *fusion_type = FUSION_MUL_DIV;
                return true;
            }
        }
    }

    if (node1->type == UOP_SQRT && node2->type == UOP_MUL) {
        *fusion_type = FUSION_SQRT_MUL;
        return true;
    }

    if (node1->type == UOP_EXP && node2->type == UOP_RECIP) {
        *fusion_type = FUSION_EXP_RECIP;
        return true;
    }

    bool node1_is_elementwise =
        (node1->type == UOP_ADD || node1->type == UOP_SUB || node1->type == UOP_MUL ||
         node1->type == UOP_DIV || node1->type == UOP_EXP || node1->type == UOP_LOG ||
         node1->type == UOP_SQRT || node1->type == UOP_NEG || node1->type == UOP_RECIP ||
         node1->type == UOP_ABS);
    bool node2_is_elementwise =
        (node2->type == UOP_ADD || node2->type == UOP_SUB || node2->type == UOP_MUL ||
         node2->type == UOP_DIV || node2->type == UOP_EXP || node2->type == UOP_LOG ||
         node2->type == UOP_SQRT || node2->type == UOP_NEG || node2->type == UOP_RECIP ||
         node2->type == UOP_ABS);

    if (node1_is_elementwise && node2_is_elementwise) {
        if (node1->use_count == 1) {
            *fusion_type = FUSION_CHAIN_ELEMENTWISE;
            return true;
        }
    }

    if (node1->type == UOP_ADD && node2->type == UOP_MUL) {
        if (node1->use_count == 1) {
            *fusion_type = FUSION_CHAIN_ELEMENTWISE;
            return true;
        }
    }

    if (node1->type == UOP_NEG && node2->type == UOP_EXP) {
        *fusion_type = FUSION_CHAIN_ELEMENTWISE;
        return true;
    }

    if (node1->type == UOP_LOG && node2->type == UOP_MUL) {
        if (node1->use_count == 1) {
            *fusion_type = FUSION_CHAIN_ELEMENTWISE;
            return true;
        }
    }

    bool node1_is_reduction =
        (node1->type == UOP_SUM || node1->type == UOP_MEAN || node1->type == UOP_MAX_REDUCE);
    if (node1_is_reduction && node2_is_elementwise) {
        if (node1->use_count == 1) {
            *fusion_type = FUSION_REDUCE_ELEMENTWISE;
            return true;
        }
    }

    return false;
}

/**
 * Allocate a FusedKernel owning a copy of the `ops` list for the given fusion type.
 * @param ops (struct IRNode**)
 * @param num_ops (int)
 * @param fusion_type (FusionType)
 * @return (FusedKernel*)
 */
static FusedKernel* create_fused_kernel(struct IRNode** ops, int num_ops, FusionType fusion_type) {
    if (!ops || num_ops < 2)
        return NULL;

    FusedKernel* kernel = cml_malloc(sizeof(FusedKernel));
    if (!kernel)
        return NULL;

    kernel->ops = cml_malloc((size_t)num_ops * sizeof(struct IRNode*));
    if (!kernel->ops) {
        cml_free(kernel);
        return NULL;
    }

    memcpy(kernel->ops, ops, (size_t)num_ops * sizeof(struct IRNode*));
    kernel->num_ops     = num_ops;
    kernel->capacity    = num_ops;
    kernel->fusion_type = fusion_type;
    kernel->is_chained  = (fusion_type == FUSION_CHAIN_ELEMENTWISE);

    return kernel;
}

/**
 * Free a fused kernel, clearing the back-pointer on each member node first.
 * @param kernel (FusedKernel*)
 * @return (void)
 */
void free_fused_kernel(FusedKernel* kernel) {
    if (!kernel)
        return;

    if (kernel->ops) {
        for (int i = 0; i < kernel->num_ops; i++) {
            if (kernel->ops[i]) {
                kernel->ops[i]->fused_kernel = NULL;
            }
        }
        cml_free(kernel->ops);
    }
    cml_free(kernel);
}

/**
 * True when @p consumer has an input not produced by @p producer (the other operand).
 * @param producer (struct IRNode*)
 * @param consumer (struct IRNode*)
 * @return (bool)
 */
static bool has_other_input(struct IRNode* producer, struct IRNode* consumer) {
    if (!producer || !consumer || !consumer->input_nodes)
        return false;

    for (int i = 0; i < consumer->num_inputs; i++)
        if (cml_ir_producer(consumer, i) != producer)
            return true;
    return false;
}

/**
 * Bind a fused kernel onto both nodes of a fused pair.
 * @param n1 (struct IRNode*)
 * @param n2 (struct IRNode*)
 * @param kernel (FusedKernel*)
 * @param fusion_type (FusionType)
 * @return (void)
 */
static void mark_fused_pair(struct IRNode* n1, struct IRNode* n2, FusedKernel* kernel,
                            FusionType fusion_type) {
    n1->fused_kernel = n2->fused_kernel = kernel;
    n1->is_fused = n2->is_fused = true;
    n1->fusion_type = n2->fusion_type = fusion_type;
}

/**
 * Realize a fusion for the pair: build the fused kernel and tag both nodes, rewriting
 * operands for NEG+ADD -> SUB where applicable.
 * @param node1 (struct IRNode*)
 * @param node2 (struct IRNode*)
 * @param fusion_type (FusionType)
 * @return (int)
 */
static int apply_fusion(struct IRNode* node1, struct IRNode* node2, FusionType fusion_type) {
    if (!node1 || !node2)
        return -1;

    switch (fusion_type) {
    case FUSION_NONE:
        break;
    case FUSION_FMA: {
        if (has_other_input(node1, node2) && node1->num_inputs >= 2) {
            struct IRNode* ops[] = {node1, node2};
            FusedKernel* kernel  = create_fused_kernel(ops, 2, FUSION_FMA);
            if (kernel) {
                mark_fused_pair(node1, node2, kernel, fusion_type);
            }
        }
        break;
    }

    case FUSION_NEG_ADD: {
        if (has_other_input(node1, node2) && node1->num_inputs >= 1 && node2->num_inputs == 2 &&
            node1->input_nodes) {
            int pos   = cml_ir_producer(node2, 0) == node1 ? 0 : 1;
            int other = 1 - pos;
            if (node2->inputs && !(node1->inputs && node1->inputs[0]))
                break;
            struct IRNode* new_lhs = cml_ir_producer(node2, other);
            node2->input_nodes[1]  = cml_ir_producer(node1, 0);
            node2->input_nodes[0]  = new_lhs;
            node2->edge_refs       = 0;
            if (node2->inputs) {
                Tensor* lhs      = node2->inputs[other];
                node2->inputs[0] = lhs;
                node2->inputs[1] = node1->inputs[0];
            }
            if (pos == 0 && node2->input_shapes && node2->input_ndims) {
                int* sh                = node2->input_shapes[0];
                node2->input_shapes[0] = node2->input_shapes[1];
                node2->input_shapes[1] = sh;
                int nd                 = node2->input_ndims[0];
                node2->input_ndims[0]  = node2->input_ndims[1];
                node2->input_ndims[1]  = nd;
            }
            node2->type          = UOP_SUB;
            struct IRNode* ops[] = {node1, node2};
            FusedKernel* kernel  = create_fused_kernel(ops, 2, FUSION_NEG_ADD);
            if (kernel) {
                mark_fused_pair(node1, node2, kernel, fusion_type);
            }
        }
        break;
    }

    case FUSION_EXP_LOG: {
        struct IRNode* ops[] = {node1, node2};
        FusedKernel* kernel  = create_fused_kernel(ops, 2, FUSION_EXP_LOG);
        if (kernel) {
            mark_fused_pair(node1, node2, kernel, fusion_type);
        }
        break;
    }

    case FUSION_MUL_DIV: {
        struct IRNode* ops[] = {node1, node2};
        FusedKernel* kernel  = create_fused_kernel(ops, 2, FUSION_MUL_DIV);
        if (kernel) {
            mark_fused_pair(node1, node2, kernel, fusion_type);
        }
        break;
    }

    case FUSION_SQRT_MUL: {
        struct IRNode* ops[] = {node1, node2};
        FusedKernel* kernel  = create_fused_kernel(ops, 2, FUSION_SQRT_MUL);
        if (kernel) {
            mark_fused_pair(node1, node2, kernel, fusion_type);
        }
        break;
    }

    case FUSION_EXP_RECIP: {
        struct IRNode* ops[] = {node1, node2};
        FusedKernel* kernel  = create_fused_kernel(ops, 2, FUSION_EXP_RECIP);
        if (kernel) {
            mark_fused_pair(node1, node2, kernel, fusion_type);
        }
        break;
    }

    case FUSION_CHAIN_ELEMENTWISE:
    case FUSION_REDUCE_ELEMENTWISE: {
        struct IRNode* ops[] = {node1, node2};
        FusedKernel* kernel  = create_fused_kernel(ops, 2, fusion_type);
        if (kernel) {
            mark_fused_pair(node1, node2, kernel, fusion_type);
        }
        break;
    }

    default:
        break;
    }

    return 0;
}

/**
 * Follow single-use elementwise edges from `start` to collect the longest fusable chain.
 * @param start (struct IRNode*)
 * @param chain (struct IRNode**)
 * @param max_chain (int)
 * @return (int)
 */
static int find_fusable_chain(struct IRNode* start, struct IRNode** chain, int max_chain) {
    if (!start || !chain || max_chain < 1)
        return 0;

    chain[0]               = start;
    int chain_len          = 1;
    struct IRNode* current = start;

    while (chain_len < max_chain && current->use_count == 1) {
        struct IRNode* next = current->users[0];
        if (!next || next->is_fused)
            break;

        if (!node_uses_output(current, next)) {
            break;
        }

        FusionType fusion_type;
        if (can_fuse_operations(current, next, &fusion_type)) {
            if (fusion_type == FUSION_CHAIN_ELEMENTWISE || chain_len == 1) {
                if (current->type == next->type && fusion_type == FUSION_CHAIN_ELEMENTWISE) {
                    break;
                }
                chain[chain_len++] = next;
                current            = next;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    return chain_len;
}

/**
 * Scan the graph fusing elementwise chains into shared kernels and, failing that, pairwise
 * producer/consumer fusions.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int fuse_operations(CMLGraph_t ir) {
    if (!ir)
        return -1;

    int fused           = 0;
    struct IRNode* node = ir->head;

    while (node) {
        if (node->is_fused) {
            node = node->next;
            continue;
        }

#define MAX_FUSION_CHAIN 1024
        struct IRNode* chain[MAX_FUSION_CHAIN];
        int chain_len = find_fusable_chain(node, chain, MAX_FUSION_CHAIN);

        bool all_same = true;
        if (chain_len >= 2) {
            for (int i = 1; i < chain_len; i++) {
                if (chain[i]->type != chain[0]->type) {
                    all_same = false;
                    break;
                }
            }
        }

        if (chain_len >= 2 && !all_same) {
            FusedKernel* kernel = create_fused_kernel(chain, chain_len, FUSION_CHAIN_ELEMENTWISE);
            if (kernel) {
                for (int i = 0; i < chain_len; i++) {
                    chain[i]->is_fused     = true;
                    chain[i]->fusion_type  = FUSION_CHAIN_ELEMENTWISE;
                    chain[i]->fused_kernel = kernel;
                    chain[i]->chain_id     = fused;
                }
                fused++;
            }
            node = chain[chain_len - 1]->next;
            continue;
        }

        for (int i = 0; i < node->use_count; i++) {
            struct IRNode* user = node->users[i];
            if (!user || user->is_fused)
                continue;

            if (node->type == user->type) {
                continue;
            }

            FusionType fusion_type;
            if (can_fuse_operations(node, user, &fusion_type)) {
                if (apply_fusion(node, user, fusion_type) == 0) {
                    fused++;
                }
                break;
            }
        }

        node = node->next;
    }

    return 0;
}

/**
 * Topologically re-sort the node list (Kahn's algorithm) so producers sit near consumers;
 * leaves the order unchanged if a cycle prevents a complete sort.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int reorder_for_cache_locality(CMLGraph_t ir) {
    if (!ir || ir->node_count <= 0)
        return -1;

    int actual_count = 0;
    for (struct IRNode* n = ir->head; n; n = n->next)
        actual_count++;

    if (actual_count <= 0)
        return -1;

    ir->node_count = actual_count;

    int* in_degree = cml_calloc((size_t)actual_count, sizeof(int));
    if (!in_degree)
        return -1;

    struct IRNode** all_nodes = cml_malloc((size_t)actual_count * sizeof(struct IRNode*));
    if (!all_nodes) {
        cml_free(in_degree);
        return -1;
    }

    struct IRNode* node = ir->head;
    int idx             = 0;
    while (node) {
        all_nodes[idx++] = node;
        node             = node->next;
    }

    for (int i = 0; i < ir->node_count; i++) {
        in_degree[i] = 0;
        for (int j = 0; j < all_nodes[i]->num_inputs; j++) {
            if (cml_ir_producer(all_nodes[i], j)) {
                in_degree[i]++;
            }
        }
    }

    struct IRNode** queue = cml_malloc((size_t)ir->node_count * sizeof(struct IRNode*));
    if (!queue) {
        cml_free(in_degree);
        cml_free(all_nodes);
        return -1;
    }

    int queue_front = 0;
    int queue_back  = 0;

    for (int i = 0; i < ir->node_count; i++) {
        if (in_degree[i] == 0) {
            queue[queue_back++] = all_nodes[i];
        }
    }

    struct IRNode** sorted = cml_malloc((size_t)ir->node_count * sizeof(struct IRNode*));
    if (!sorted) {
        cml_free(in_degree);
        cml_free(all_nodes);
        cml_free(queue);
        return -1;
    }

    int sorted_count = 0;

    while (queue_front < queue_back) {
        struct IRNode* current = queue[queue_front++];
        sorted[sorted_count++] = current;

        for (int i = 0; i < ir->node_count; i++) {
            if (in_degree[i] > 0) {
                for (int j = 0; j < all_nodes[i]->num_inputs; j++) {
                    if (cml_ir_producer(all_nodes[i], j) == current) {
                        in_degree[i]--;
                        if (in_degree[i] == 0) {
                            queue[queue_back++] = all_nodes[i];
                        }
                    }
                }
            }
        }
    }

    if (sorted_count == ir->node_count) {
        ir->head = sorted[0];
        ir->tail = sorted[sorted_count - 1];

        for (int i = 0; i < sorted_count - 1; i++) {
            sorted[i]->next = sorted[i + 1];
        }
        sorted[sorted_count - 1]->next = NULL;
    } else {
        LOG_WARNING("Topological sort incomplete: %d/%d nodes sorted (possible cycle?)",
                    sorted_count, ir->node_count);
        cml_free(in_degree);
        cml_free(all_nodes);
        cml_free(queue);
        cml_free(sorted);
        return -1;
    }

    cml_free(in_degree);
    cml_free(all_nodes);
    cml_free(queue);
    cml_free(sorted);

    return 0;
}

/**
 * Full IR optimization pipeline: dependency build, DCE, then (unless NOOPT) rewrite rules,
 * optional Z3 bounds verification, operation fusion, and cache-locality reordering.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_optimize(CMLGraph_t ir) {
    if (!ir)
        return -1;
    if (build_dependency_graph(ir) != 0) {
        LOG_ERROR("Failed to build dependency graph");
        return -1;
    }

    mark_reachable_nodes(ir);

    if (remove_dead_nodes(ir) != 0) {
        LOG_ERROR("Failed to remove dead nodes");
        return -1;
    }

    if (build_dependency_graph(ir) != 0) {
        LOG_ERROR("Failed to rebuild dependency graph");
        return -1;
    }

    if (cml_flag_enabled(CML_FLAG_NOOPT)) {
        LOG_INFO("NOOPT set: skipping IR rewrite/fusion/reorder passes");
        return 0;
    }

    {
        CMLRewriteRegistry* builtin = cml_rewrite_builtin_rules();
        if (builtin) {
            cml_rewrite_trace_reset();
            cml_rewrite_trace_begin_pass("builtin rewrite rules");
            int rewrites = cml_rewrite_apply(builtin, ir, 0);
            if (rewrites > 0) {
                build_dependency_graph(ir);
                mark_reachable_nodes(ir);
                remove_dead_nodes(ir);
                build_dependency_graph(ir);
            }
            cml_rewrite_registry_free(builtin);
        }
    }

    {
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
    }

    if (!cml_flag_enabled(CML_FLAG_DISABLE_FUSION) && fuse_operations(ir) != 0) {
        LOG_WARNING("Operation fusion encountered issues, continuing...");
    }

    if (reorder_for_cache_locality(ir) != 0) {
        LOG_WARNING("Cache locality optimization encountered issues, continuing...");
    }
    return 0;
}
