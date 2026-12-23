#ifndef CML_SCHEDULE_H
#define CML_SCHEDULE_H

#include "ops/ir/ir.h"
#include "ops/ir/memory_planner.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_SCHEDULE_MAX_FUSED_OPS 64

typedef enum {
    SCHED_ELEMENTWISE = 0,
    SCHED_REDUCE,
    SCHED_MATMUL,
    SCHED_CONV,
    SCHED_MOVEMENT,
    SCHED_COPY,
    SCHED_CUSTOM,
} CMLScheduleItemType;

typedef struct CMLScheduleItem {
    CMLScheduleItemType type;
    struct IRNode** ops;
    int num_ops;
    int op_capacity;

    Tensor** inputs;
    int num_inputs;
    Tensor** outputs;
    int num_outputs;

    size_t flops;
    size_t memory_bytes;
    float arithmetic_intensity;

    bool is_fuseable;
    int device_id;
} CMLScheduleItem;

typedef struct CMLSchedule {
    CMLScheduleItem** items;
    int num_items;
    int item_capacity;

    int total_ops;
    int total_kernels;
    float fusion_ratio;
    size_t total_flops;
    size_t peak_memory;

    int** dependencies;
    int* dep_counts;

    struct CMLScope* scope_tree;
} CMLSchedule;

typedef enum {
    CML_SCHEDULE_ORDER_TOPO = 0,
    CML_SCHEDULE_ORDER_BFS,
} CMLScheduleOrder;

typedef struct {
    bool enable_fusion;
    bool enable_movement_fold;
    int max_fused_ops;
    bool estimate_costs;
    bool allow_reduce_elem_fusion;
    CMLScheduleOrder schedule_order;
} CMLScheduleOptions;

CMLScheduleOptions cml_schedule_default_options(void);
CMLSchedule* cml_schedule_create(CMLGraph_t graph, const CMLScheduleOptions* opts);
void cml_schedule_free(CMLSchedule* sched);
int cml_schedule_num_kernels(const CMLSchedule* sched);
const CMLScheduleItem* cml_schedule_get_item(const CMLSchedule* sched, int index);
bool cml_schedule_can_fuse(UOpType a, UOpType b);
bool cml_schedule_is_elementwise(UOpType type);
bool cml_schedule_is_reduction(UOpType type);
bool cml_schedule_is_movement(UOpType type);
CMLScheduleItemType cml_schedule_classify(UOpType type);
const char* cml_schedule_type_name(CMLScheduleItemType type);
void cml_schedule_print(const CMLSchedule* sched);
char* cml_schedule_to_string(const CMLSchedule* sched);

typedef struct CMLFusionAnalysis {
    bool can_fuse;
    float benefit;
    size_t memory_saved;
    bool eliminates_buffer;
} CMLFusionAnalysis;

typedef struct CMLFusionGroup {
    struct IRNode** nodes;
    int num_nodes;
    int node_capacity;

    int* eliminated_buffers;
    int num_eliminated;
    int elim_capacity;

    CMLScheduleItemType type;
    size_t total_flops;
    size_t total_memory;
    int color;
} CMLFusionGroup;

typedef struct CMLFusionSchedule {
    CMLFusionGroup** groups;
    int num_groups;
    int group_capacity;

    int* execution_order;
    int num_ordered;

    int total_ops_before;
    int total_groups_after;
    float fusion_ratio;
    size_t memory_saved;

    CMLMemoryPlan* memory_plan;
} CMLFusionSchedule;

CMLFusionSchedule* cml_fusion_schedule_create(CMLGraph_t graph, const CMLScheduleOptions* opts);
void cml_fusion_schedule_free(CMLFusionSchedule* sched);
CMLFusionAnalysis cml_schedule_analyze_fusion(struct IRNode* a, struct IRNode* b);
void cml_fusion_schedule_print(const CMLFusionSchedule* sched);

#ifdef __cplusplus
}
#endif

#endif
