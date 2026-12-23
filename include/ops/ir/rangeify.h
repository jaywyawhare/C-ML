#pragma once
#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Execute a movement node via a RANGE loop over a contiguous float32 input; returns 1 if handled.
 * @param node struct IRNode*
 * @return int
 */
int cml_rangeify_exec_movement(struct IRNode* node);

typedef enum {
    RG_SUMMAND_CONST,
    RG_SUMMAND_LINEAR,
    RG_SUMMAND_GATE,
} RangeSummandKind;

/**
 * Closed-form sum of a simple summand over [start, end); returns 1 and writes *out when
 * collapsible.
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
 * Compact index map (ops/ir/index_map.h) of the base offsets a movement chain reads for each flat
 * index of out_shape; O(ndim) words, caller frees with cml_free, NULL when not expressible.
 * @param chain struct IRNode**
 * @param nc int
 * @param base struct Tensor*
 * @param out_shape const int*
 * @param out_ndim int
 * @return int64_t*
 */
int64_t* cml_rangeify_chain_map(struct IRNode** chain, int nc, struct Tensor* base,
                                const int* out_shape, int out_ndim);

#ifdef __cplusplus
}
#endif
