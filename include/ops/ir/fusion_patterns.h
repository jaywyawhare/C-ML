#ifndef CML_FUSION_PATTERNS_H
#define CML_FUSION_PATTERNS_H

#include "ops/ir/ir.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;
struct CMLGraph;

typedef enum {
    FUSION_PATTERN_MATMUL_BIAS_RELU = 0,
    FUSION_PATTERN_CONV_BN_RELU,
    FUSION_PATTERN_SOFTMAX_MASK,
    FUSION_PATTERN_LAYERNORM_RESIDUAL,
    FUSION_PATTERN_ELEMENTWISE_CHAIN,
    FUSION_PATTERN_REDUCE_ELEMENTWISE,
    FUSION_PATTERN_SOFTMAX_CE_BWD,
    FUSION_PATTERN_LAYERNORM_BWD,
    FUSION_PATTERN_GELU_BWD,
    FUSION_PATTERN_USER_DEFINED,
    FUSION_PATTERN_COUNT
} FusionPatternKind;

typedef enum {
    FUSION_TARGET_CPU = 0,
    FUSION_TARGET_CUDA,
    FUSION_TARGET_ROCM,
    FUSION_TARGET_COUNT
} FusionTarget;

typedef struct {
    struct IRNode** matched_nodes;
    int num_matched;
    void* match_data;
} FusionMatch;

typedef FusionMatch* (*FusionMatchFn)(struct IRNode* start, struct CMLGraph* ir);
typedef int (*FusionEmitFn)(FusionMatch* match, struct CMLGraph* ir);

typedef struct FusionPattern {
    const char* name;
    FusionPatternKind kind;
    FusionTarget target;
    int priority;
    FusionMatchFn match;
    FusionEmitFn emit;
    struct FusionPattern* next;
} FusionPattern;

typedef struct FusionPatternRegistry {
    FusionPattern* patterns[FUSION_TARGET_COUNT];
    int total_patterns;
} FusionPatternRegistry;

FusionPatternRegistry* cml_fusion_registry_create(void);
void cml_fusion_registry_free(FusionPatternRegistry* registry);

int cml_fusion_register_pattern(FusionPatternRegistry* registry, const char* name,
                                FusionPatternKind kind, FusionTarget target, int priority,
                                FusionMatchFn match, FusionEmitFn emit);

/**
 * Match an EXP, SUM, RECIP, MUL softmax chain along first users.
 * @param exp (struct IRNode*)
 * @param chain (struct IRNode**) - receives the four matched nodes
 * @return (bool)
 */
bool cml_fusion_match_softmax(struct IRNode* exp, struct IRNode* chain[4]);

/**
 * Match a MEAN, SUB, SQUARE, MEAN layernorm variance chain.
 * @param mean (struct IRNode*)
 * @param chain (struct IRNode**) - receives the four matched nodes
 * @return (bool)
 */
bool cml_fusion_match_variance(struct IRNode* mean, struct IRNode* chain[4]);

#ifdef __cplusplus
}
#endif

#endif
