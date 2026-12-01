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

typedef enum {
    RG_SUMMAND_CONST,  /* summand is the constant arg          */
    RG_SUMMAND_LINEAR, /* summand is the loop index i          */
    RG_SUMMAND_GATE,   /* summand is 1 when lo_g <= i < hi_g    */
} RangeSummandKind;

/**
 * Closed-form sum of a simple summand over the range [start, end) -- the
 * reduce-collapse ("arange elimination") that replaces an explicit reduction
 * loop with its symbolic result. Returns 1 and writes *out when collapsible.
 * @param start int64_t
 * @param end int64_t
 * @param kind RangeSummandKind
 * @param arg int64_t - constant value (CONST), or gate lo (GATE)
 * @param arg2 int64_t - gate hi (GATE), ignored otherwise
 * @param out int64_t*
 * @return int
 */
int cml_range_sum_collapse(int64_t start, int64_t end, RangeSummandKind kind, int64_t arg,
                           int64_t arg2, int64_t* out);

struct Tensor;
/**
 * Per-element base offsets for a movement chain, ShapeTracker-free (replaces
 * shape_tracker_offsets). Returns 1 on success; offsets holds prod(out_shape).
 * @param chain struct IRNode**
 * @param nc int
 * @param base struct Tensor*
 * @param out_shape const int*
 * @param out_ndim int
 * @param offsets int64_t*
 * @return int
 */
int cml_rangeify_chain_offsets(struct IRNode** chain, int nc, struct Tensor* base,
                               const int* out_shape, int out_ndim, int64_t* offsets);

#ifdef __cplusplus
}
#endif
