#include "ops/ir/fusion_patterns.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * First recorded user of a node, or NULL.
 * @param n (const struct IRNode*)
 * @return (struct IRNode*)
 */
static struct IRNode* first_user(const struct IRNode* n) {
    return n->use_count > 0 && n->users ? n->users[0] : NULL;
}

/**
 * Allocate a match over a copy of the given nodes.
 * @param nodes (struct IRNode* const*)
 * @param n (int)
 * @return (FusionMatch*)
 */
static FusionMatch* match_create(struct IRNode* const* nodes, int n) {
    FusionMatch* match = cml_calloc(1, sizeof(FusionMatch));
    if (!match)
        return NULL;
    match->num_matched   = n;
    match->matched_nodes = cml_malloc((size_t)n * sizeof(struct IRNode*));
    if (!match->matched_nodes) {
        cml_free(match);
        return NULL;
    }
    memcpy(match->matched_nodes, nodes, (size_t)n * sizeof(struct IRNode*));
    return match;
}

/**
 * Mark every matched node as fused with the given fusion type.
 * @param match (FusionMatch*)
 * @param type (FusionType)
 * @return (void)
 */
static void tag_fused(FusionMatch* match, FusionType type) {
    for (int i = 0; i < match->num_matched; i++) {
        match->matched_nodes[i]->is_fused    = true;
        match->matched_nodes[i]->fusion_type = type;
    }
}

/**
 * Whether an op can be part of a fused elementwise chain.
 * @param type (UOpType)
 * @return (bool)
 */
static bool is_chain_op(UOpType type) {
    switch (type) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_SIGMOID:
    case UOP_TANH:
    case UOP_ABS:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
        return true;
    default:
        return false;
    }
}

/**
 * Match a MatMul -> bias Add -> activation (MAX/SIGMOID) chain starting at `start`.
 * @param start (struct IRNode*)
 * @param ir (struct CMLGraph*)
 * @return (FusionMatch*)
 */
static FusionMatch* match_matmul_bias_relu(struct IRNode* start, struct CMLGraph* ir) {
    (void)ir;
    if (!start || start->type != UOP_MATMUL)
        return NULL;

    struct IRNode* add_node = first_user(start);
    if (!add_node || add_node->type != UOP_ADD)
        return NULL;

    struct IRNode* relu_node = first_user(add_node);
    if (!relu_node || (relu_node->type != UOP_MAX && relu_node->type != UOP_SIGMOID))
        return NULL;

    FusionMatch* match = match_create((struct IRNode*[]){start, add_node, relu_node}, 3);
    if (match)
        LOG_DEBUG("Fusion pattern matched: MatMul + Bias + Activation");
    return match;
}

/**
 * Tag the matched MatMul+bias+activation nodes as a single FMA-fused kernel.
 * @param match (FusionMatch*)
 * @param ir (struct CMLGraph*)
 * @return (int)
 */
static int emit_matmul_bias_relu(FusionMatch* match, struct CMLGraph* ir) {
    if (!match || !ir || match->num_matched < 3)
        return -1;

    tag_fused(match, FUSION_FMA);

    LOG_DEBUG("Emitted fused MatMul+Bias+Activation kernel");
    return 0;
}

/**
 * Walk a maximal single-use chain of elementwise ops (>=2) from `start`.
 * @param start (struct IRNode*)
 * @param ir (struct CMLGraph*)
 * @return (FusionMatch*)
 */
static FusionMatch* match_elementwise_chain(struct IRNode* start, struct CMLGraph* ir) {
    (void)ir;
    struct IRNode* chain[32];
    int chain_len          = 0;
    struct IRNode* current = start;

    while (current && chain_len < 32 && is_chain_op(current->type)) {
        chain[chain_len++] = current;
        current            = current->use_count == 1 ? first_user(current) : NULL;
    }

    if (chain_len < 2)
        return NULL;

    FusionMatch* match = match_create(chain, chain_len);
    if (match)
        LOG_DEBUG("Fusion pattern matched: Elementwise chain (%d ops)", chain_len);
    return match;
}

/**
 * Tag the matched chain as one FUSION_CHAIN_ELEMENTWISE kernel sharing a chain id.
 * @param match (FusionMatch*)
 * @param ir (struct CMLGraph*)
 * @return (int)
 */
static int emit_elementwise_chain(FusionMatch* match, struct CMLGraph* ir) {
    if (!match || !ir)
        return -1;

    tag_fused(match, FUSION_CHAIN_ELEMENTWISE);
    for (int i = 0; i < match->num_matched; i++)
        match->matched_nodes[i]->chain_id = match->matched_nodes[0]->chain_id;

    LOG_DEBUG("Emitted fused elementwise chain (%d ops)", match->num_matched);
    return 0;
}

/**
 * Match an EXP, SUM, RECIP, MUL softmax chain along first users.
 * @param exp (struct IRNode*)
 * @param chain (struct IRNode**) - receives the four matched nodes
 * @return (bool)
 */
bool cml_fusion_match_softmax(struct IRNode* exp, struct IRNode* chain[4]) {
    static const UOpType ops[4] = {UOP_EXP, UOP_SUM, UOP_RECIP, UOP_MUL};
    struct IRNode* cur          = exp;
    for (int i = 0; i < 4; i++) {
        if (!cur || cur->type != ops[i])
            return false;
        chain[i] = cur;
        cur      = first_user(cur);
    }
    return true;
}

/**
 * Match a MEAN, SUB, SQUARE, MEAN layernorm variance chain.
 * @param mean (struct IRNode*)
 * @param chain (struct IRNode**) - receives the four matched nodes
 * @return (bool)
 */
bool cml_fusion_match_variance(struct IRNode* mean, struct IRNode* chain[4]) {
    if (!mean || mean->type != UOP_MEAN)
        return false;

    struct IRNode* sub = first_user(mean);
    if (!sub || sub->type != UOP_SUB)
        return false;

    struct IRNode* sq = NULL;
    for (int i = 0; i < sub->use_count && sub->users && !sq; i++)
        if (sub->users[i] && sub->users[i]->type == UOP_SQUARE)
            sq = sub->users[i];
    if (!sq)
        return false;

    struct IRNode* var_mean = first_user(sq);
    if (!var_mean || var_mean->type != UOP_MEAN)
        return false;

    chain[0] = mean;
    chain[1] = sub;
    chain[2] = sq;
    chain[3] = var_mean;
    return true;
}

/**
 * Match the EXP->SUM->RECIP->MUL->SUB softmax + cross-entropy backward pattern.
 * @param start (struct IRNode*)
 * @param ir (struct CMLGraph*)
 * @return (FusionMatch*)
 */
static FusionMatch* match_softmax_ce_bwd(struct IRNode* start, struct CMLGraph* ir) {
    (void)ir;
    struct IRNode* nodes[5];
    if (!cml_fusion_match_softmax(start, nodes))
        return NULL;

    nodes[4] = first_user(nodes[3]);
    if (!nodes[4] || nodes[4]->type != UOP_SUB)
        return NULL;

    FusionMatch* match = match_create(nodes, 5);
    if (match)
        LOG_DEBUG("Fusion pattern matched: Softmax + CrossEntropy backward");
    return match;
}

/**
 * Fuse the softmax+CE nodes and cross-link the forward/backward endpoints.
 * @param match (FusionMatch*)
 * @param ir (struct CMLGraph*)
 * @return (int)
 */
static int emit_softmax_ce_bwd(FusionMatch* match, struct CMLGraph* ir) {
    if (!match || !ir || match->num_matched < 5)
        return -1;

    tag_fused(match, FUSION_REDUCE_ELEMENTWISE);

    struct IRNode* fwd = match->matched_nodes[0];
    struct IRNode* bwd = match->matched_nodes[4];
    fwd->backward_node = bwd;
    bwd->forward_node  = fwd;

    LOG_DEBUG("Emitted fused Softmax+CE backward kernel");
    return 0;
}

/**
 * Match the MEAN->SUB->SQUARE->MEAN->RSQRT layernorm forward/backward pattern.
 * @param start (struct IRNode*)
 * @param ir (struct CMLGraph*)
 * @return (FusionMatch*)
 */
static FusionMatch* match_layernorm_bwd(struct IRNode* start, struct CMLGraph* ir) {
    (void)ir;
    struct IRNode* nodes[5];
    if (!cml_fusion_match_variance(start, nodes))
        return NULL;

    struct IRNode* var_mean = nodes[3];
    nodes[4]                = NULL;
    for (int i = 0; i < var_mean->use_count && var_mean->users && !nodes[4]; i++) {
        struct IRNode* u = var_mean->users[i];
        if (u && (u->type == UOP_RSQRT || u->type == UOP_SQRT))
            nodes[4] = u;
    }
    if (!nodes[4])
        return NULL;

    FusionMatch* match = match_create(nodes, 5);
    if (match)
        LOG_DEBUG("Fusion pattern matched: LayerNorm + backward");
    return match;
}

/**
 * Fuse the layernorm nodes so mean/variance stay in registers across the chain.
 * @param match (FusionMatch*)
 * @param ir (struct CMLGraph*)
 * @return (int)
 */
static int emit_layernorm_bwd(FusionMatch* match, struct CMLGraph* ir) {
    if (!match || !ir || match->num_matched < 5)
        return -1;

    tag_fused(match, FUSION_CHAIN_ELEMENTWISE);

    LOG_DEBUG("Emitted fused LayerNorm+backward kernel (mean/var in registers)");
    return 0;
}

/**
 * Match a GELU/SiLU node that has a backward or consumer, enabling sigmoid reuse.
 * @param start (struct IRNode*)
 * @param ir (struct CMLGraph*)
 * @return (FusionMatch*)
 */
static FusionMatch* match_gelu_bwd(struct IRNode* start, struct CMLGraph* ir) {
    (void)ir;
    if (!start || (start->type != UOP_QUICK_GELU && start->type != UOP_SILU))
        return NULL;
    if (!start->backward_node && !(start->use_count > 0 && start->users))
        return NULL;

    FusionMatch* match = match_create(&start, 1);
    if (match)
        LOG_DEBUG("Fusion pattern matched: GELU/SiLU + backward");
    return match;
}

/**
 * Tag the GELU/SiLU node as fused so the backward reuses the forward sigmoid.
 * @param match (FusionMatch*)
 * @param ir (struct CMLGraph*)
 * @return (int)
 */
static int emit_gelu_bwd(FusionMatch* match, struct CMLGraph* ir) {
    if (!match || !ir || match->num_matched < 1)
        return -1;

    match->matched_nodes[0]->is_fused    = true;
    match->matched_nodes[0]->fusion_type = FUSION_CHAIN_ELEMENTWISE;

    LOG_DEBUG("Emitted fused GELU+backward kernel (sigmoid reuse)");
    return 0;
}

/**
 * Create a registry pre-populated with all built-in fusion patterns for every target.
 * @return (FusionPatternRegistry*)
 */
FusionPatternRegistry* cml_fusion_registry_create(void) {
    FusionPatternRegistry* reg = cml_calloc(1, sizeof(FusionPatternRegistry));
    if (!reg)
        return NULL;

    for (int t = 0; t < FUSION_TARGET_COUNT; t++) {
        cml_fusion_register_pattern(reg, "matmul_bias_relu", FUSION_PATTERN_MATMUL_BIAS_RELU,
                                    (FusionTarget)t, 100, match_matmul_bias_relu,
                                    emit_matmul_bias_relu);

        cml_fusion_register_pattern(reg, "elementwise_chain", FUSION_PATTERN_ELEMENTWISE_CHAIN,
                                    (FusionTarget)t, 50, match_elementwise_chain,
                                    emit_elementwise_chain);

        cml_fusion_register_pattern(reg, "softmax_ce_bwd", FUSION_PATTERN_SOFTMAX_CE_BWD,
                                    (FusionTarget)t, 90, match_softmax_ce_bwd, emit_softmax_ce_bwd);

        cml_fusion_register_pattern(reg, "layernorm_bwd", FUSION_PATTERN_LAYERNORM_BWD,
                                    (FusionTarget)t, 85, match_layernorm_bwd, emit_layernorm_bwd);

        cml_fusion_register_pattern(reg, "gelu_bwd", FUSION_PATTERN_GELU_BWD, (FusionTarget)t, 80,
                                    match_gelu_bwd, emit_gelu_bwd);
    }

    return reg;
}

/**
 * Free a fusion registry and all pattern entries across every target list.
 * @param registry (FusionPatternRegistry*)
 * @return (void)
 */
void cml_fusion_registry_free(FusionPatternRegistry* registry) {
    if (!registry)
        return;

    for (int t = 0; t < FUSION_TARGET_COUNT; t++) {
        FusionPattern* p = registry->patterns[t];
        while (p) {
            FusionPattern* next = p->next;
            cml_free(p);
            p = next;
        }
    }
    cml_free(registry);
}

/**
 * Register a match/emit pattern for a target, kept ordered by descending priority.
 * @param registry (FusionPatternRegistry*)
 * @param name (const char*)
 * @param kind (FusionPatternKind)
 * @param target (FusionTarget)
 * @param priority (int)
 * @param match (FusionMatchFn)
 * @param emit (FusionEmitFn)
 * @return (int)
 */
int cml_fusion_register_pattern(FusionPatternRegistry* registry, const char* name,
                                FusionPatternKind kind, FusionTarget target, int priority,
                                FusionMatchFn match, FusionEmitFn emit) {
    if (!registry || !match || !emit || target >= FUSION_TARGET_COUNT)
        return -1;

    FusionPattern* pattern = cml_calloc(1, sizeof(FusionPattern));
    if (!pattern)
        return -1;

    pattern->name     = name;
    pattern->kind     = kind;
    pattern->target   = target;
    pattern->priority = priority;
    pattern->match    = match;
    pattern->emit     = emit;

    FusionPattern** pp = &registry->patterns[target];
    while (*pp && (*pp)->priority >= priority)
        pp = &(*pp)->next;
    pattern->next = *pp;
    *pp           = pattern;

    registry->total_patterns++;
    return 0;
}
