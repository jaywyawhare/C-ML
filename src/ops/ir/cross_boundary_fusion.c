#include "ops/ir/cross_boundary_fusion.h"
#include "ops/ir/internal.h"
#include "ops/ir/fusion_patterns.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Match QUICK_GELU or a MUL fed through SIGMOID for GELU fusion.
 * @param node (struct IRNode*)
 * @return (bool)
 */
static bool match_gelu_sequence(struct IRNode* node) {
    if (!node)
        return false;

    if (node->type == UOP_QUICK_GELU || node->type == UOP_SILU)
        return true;

    if (node->type != UOP_MUL)
        return false;

    if (node->num_inputs < 2 || !node->inputs)
        return false;

    for (int i = 0; i < node->num_inputs; i++) {
        struct IRNode* cur = NULL;

        if (node->inputs[i]) {
            cur = node->forward_node;
            if (cur && cur->type == UOP_SIGMOID)
                return true;
        }
    }

    return false;
}

/**
 * Whether a forward node's output is consumed only by backward nodes.
 * @param fwd_node (struct IRNode*)
 * @return (bool)
 */
static bool output_only_consumed_by_backward(struct IRNode* fwd_node) {
    if (!fwd_node || !fwd_node->output)
        return false;

    for (int i = 0; i < fwd_node->use_count; i++) {
        struct IRNode* user = fwd_node->users[i];
        if (!user)
            continue;
        if (!user->backward_node && !user->forward_node) {
            return false;
        }
    }

    return fwd_node->use_count > 0;
}

/**
 * Locate a node in the schedule, encoding its position as group*1000 + node index.
 * @param sched (CMLFusionSchedule*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int find_node_index_in_schedule(CMLFusionSchedule* sched, struct IRNode* node) {
    for (int g = 0; g < sched->num_groups; g++) {
        CMLFusionGroup* group = sched->groups[g];
        if (!group)
            continue;
        for (int n = 0; n < group->num_nodes && n < 1000; n++) {
            if (group->nodes[n] == node)
                return g * 1000 + n;
        }
    }
    return -1;
}

/**
 * Find softmax, layernorm and GELU nodes whose output is used only by their backward node.
 * @param sched (CMLFusionSchedule*)
 * @param out (CMLCrossBoundaryFusion**)
 * @param count (int*)
 * @return (int)
 */
int cml_cross_boundary_analyze(CMLFusionSchedule* sched, CMLCrossBoundaryFusion** out, int* count) {
    if (!sched || !out || !count)
        return -1;

    *out   = NULL;
    *count = 0;

    int capacity                    = 16;
    CMLCrossBoundaryFusion* fusions = cml_calloc((size_t)capacity, sizeof(CMLCrossBoundaryFusion));
    if (!fusions)
        return -1;

    int found = 0;

    for (int g = 0; g < sched->num_groups; g++) {
        CMLFusionGroup* group = sched->groups[g];
        if (!group)
            continue;

        for (int n = 0; n < group->num_nodes && n < 1000; n++) {
            struct IRNode* node = group->nodes[n];
            if (!node || node->is_fused)
                continue;

            struct IRNode* chain[4];
            int pattern = -1;

            if (node->use_count == 1 && cml_fusion_match_softmax(node, chain)) {
                pattern = CBF_SOFTMAX_CE;
            } else if (cml_fusion_match_variance(node, chain)) {
                pattern = CBF_LAYERNORM_BWD;
            } else if (match_gelu_sequence(node)) {
                pattern = CBF_GELU_BWD;
            }

            if (pattern < 0)
                continue;

            if (!output_only_consumed_by_backward(node))
                continue;

            int bwd_idx = -1;
            if (node->backward_node) {
                bwd_idx = find_node_index_in_schedule(sched, node->backward_node);
            } else if (node->use_count > 0 && node->users && node->users[0]) {
                bwd_idx = find_node_index_in_schedule(sched, node->users[0]);
            }

            if (bwd_idx < 0)
                continue;

            if (found >= capacity) {
                capacity *= 2;
                CMLCrossBoundaryFusion* tmp =
                    cml_realloc(fusions, (size_t)capacity * sizeof(CMLCrossBoundaryFusion));
                if (!tmp) {
                    cml_free(fusions);
                    return -1;
                }
                fusions = tmp;
            }

            fusions[found].forward_node_idx  = g * 1000 + n;
            fusions[found].backward_node_idx = bwd_idx;
            fusions[found].pattern_type      = pattern;
            found++;
        }
    }

    if (found == 0) {
        cml_free(fusions);
        *out   = NULL;
        *count = 0;
        return 0;
    }

    *out   = fusions;
    *count = found;

    LOG_INFO("Cross-boundary analysis: %d fusible patterns found", found);
    return 0;
}

/**
 * Apply cross-boundary fusions by marking forward nodes fused with their backward counterparts.
 * @param sched (CMLFusionSchedule*)
 * @param fusions (CMLCrossBoundaryFusion*)
 * @param count (int)
 * @return (int)
 */
int cml_cross_boundary_fuse(CMLFusionSchedule* sched, CMLCrossBoundaryFusion* fusions, int count) {
    if (!sched || !fusions || count <= 0)
        return -1;

    int applied = 0;

    for (int i = 0; i < count; i++) {
        CMLCrossBoundaryFusion* f = &fusions[i];

        int fwd_group = f->forward_node_idx / 1000;
        int fwd_node  = f->forward_node_idx % 1000;
        int bwd_group = f->backward_node_idx / 1000;
        int bwd_node  = f->backward_node_idx % 1000;

        if (f->forward_node_idx < 0 || f->backward_node_idx < 0 || fwd_group >= sched->num_groups ||
            bwd_group >= sched->num_groups)
            continue;

        CMLFusionGroup* fg = sched->groups[fwd_group];
        CMLFusionGroup* bg = sched->groups[bwd_group];
        if (!fg || !bg)
            continue;
        if (fwd_node >= fg->num_nodes || bwd_node >= bg->num_nodes)
            continue;

        struct IRNode* fwd = fg->nodes[fwd_node];
        struct IRNode* bwd = bg->nodes[bwd_node];
        if (!fwd || !bwd)
            continue;

        FusionType ftype;
        switch (f->pattern_type) {
        case CBF_SOFTMAX_CE:
            ftype = FUSION_REDUCE_ELEMENTWISE;
            break;
        case CBF_LAYERNORM_BWD:
            ftype = FUSION_CHAIN_ELEMENTWISE;
            break;
        case CBF_GELU_BWD:
            ftype = FUSION_CHAIN_ELEMENTWISE;
            break;
        default:
            continue;
        }

        fwd->is_fused    = true;
        fwd->fusion_type = ftype;
        bwd->is_fused    = true;
        bwd->fusion_type = ftype;

        fwd->backward_node = bwd;
        bwd->forward_node  = fwd;

        if (fwd->output) {
            size_t elems = fwd->output->numel;
            size_t saved = elems * sizeof(float);
            sched->memory_saved += saved;
        }

        applied++;
    }

    LOG_INFO("Cross-boundary fusion: applied %d of %d patterns", applied, count);
    return applied;
}

/**
 * Free the cross-boundary fusion array.
 * @param fusions (CMLCrossBoundaryFusion*)
 * @return (void)
 */
void cml_cross_boundary_fusions_free(CMLCrossBoundaryFusion* fusions) { cml_free(fusions); }

/**
 * Estimate memory and FLOP savings across the fusions, by pattern type.
 * @param fusions (const CMLCrossBoundaryFusion*)
 * @param count (int)
 * @return (CMLCrossBoundaryStats)
 */
CMLCrossBoundaryStats cml_cross_boundary_stats(const CMLCrossBoundaryFusion* fusions, int count) {
    CMLCrossBoundaryStats stats = {0};
    if (!fusions || count <= 0)
        return stats;

    stats.patterns_found = count;

    for (int i = 0; i < count; i++) {
        switch (fusions[i].pattern_type) {
        case CBF_SOFTMAX_CE:
            stats.memory_saved += 4096 * sizeof(float);
            stats.flops_saved += 4096 * 3;
            break;
        case CBF_LAYERNORM_BWD:
            stats.memory_saved += 2 * 256 * sizeof(float);
            stats.flops_saved += 256 * 4;
            break;
        case CBF_GELU_BWD:
            stats.memory_saved += 4096 * sizeof(float);
            stats.flops_saved += 4096;
            break;
        default:
            break;
        }
    }

    return stats;
}
