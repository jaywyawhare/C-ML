#ifndef CML_CROSS_BOUNDARY_FUSION_H
#define CML_CROSS_BOUNDARY_FUSION_H

#include "ops/ir/schedule.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CBF_SOFTMAX_CE = 0,
    CBF_LAYERNORM_BWD,
    CBF_GELU_BWD,
    CBF_PATTERN_COUNT
} CMLCrossBoundaryPatternType;

typedef struct CMLCrossBoundaryFusion {
    int forward_node_idx;
    int backward_node_idx;
    int pattern_type;
} CMLCrossBoundaryFusion;

typedef struct CMLCrossBoundaryStats {
    int patterns_found;
    int patterns_applied;
    size_t memory_saved;
    size_t flops_saved;
} CMLCrossBoundaryStats;

int cml_cross_boundary_analyze(CMLFusionSchedule* sched, CMLCrossBoundaryFusion** out, int* count);

int cml_cross_boundary_fuse(CMLFusionSchedule* sched, CMLCrossBoundaryFusion* fusions, int count);

void cml_cross_boundary_fusions_free(CMLCrossBoundaryFusion* fusions);

CMLCrossBoundaryStats cml_cross_boundary_stats(const CMLCrossBoundaryFusion* fusions, int count);

#ifdef __cplusplus
}
#endif

#endif
