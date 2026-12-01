#pragma once
#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    UOP_RANGE,
    UOP_INDEX,
} RangeUOpType;

typedef struct {
    int start;
    int end;
    int step;
    int dim;
} RangeInfo;

typedef struct {
    int num_ranges;
    int range_ids[8];
    size_t strides[8];
    int64_t sstrides[8]; /* signed strides for movement (flip/shrink) */
    int64_t offset;      /* base offset into the indexed buffer */
} IndexInfo;

typedef struct RangeNode {
    RangeUOpType type;
    union {
        RangeInfo range;
        IndexInfo index;
    };
    int id;
    struct RangeNode* next;
} RangeNode;

typedef struct RangeProgram {
    RangeNode* head;
    RangeNode* tail;
    int num_nodes;
    int next_id;
} RangeProgram;

RangeProgram* range_program_create(void);
void range_program_free(RangeProgram* prog);
int range_program_add_range(RangeProgram* prog, int start, int end, int step, int dim);
int range_program_add_index(RangeProgram* prog, int* range_ids, size_t* strides, int num_ranges);
void range_program_print(const RangeProgram* prog);

int cml_rangeify(CMLGraph_t graph);

/**
 * Execute a movement node via a RANGE-indexed loop over the output, gathering
 * from a contiguous float32 input. Returns 1 if it handled the node (result
 * written to node->output->data), 0 otherwise.
 * @param node struct IRNode*
 * @return int
 */
int cml_rangeify_exec_movement(struct IRNode* node);

#ifdef __cplusplus
}
#endif
