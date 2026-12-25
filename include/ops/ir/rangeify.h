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

/**
 * First input element of a movement op whose output is one contiguous run of its input, else -1.
 * @param node struct IRNode*
 * @return int64_t
 */
int64_t cml_rangeify_run_start(struct IRNode* node);

typedef enum {
    RG_SUMMAND_CONST,
    RG_SUMMAND_LINEAR,
    RG_SUMMAND_GATE,
} RangeSummandKind;

/**
 * Sum of a simple summand over [start, end) in closed form.
 * @param start int64_t
 * @param end int64_t
 * @param kind RangeSummandKind
 * @param arg int64_t - constant value (CONST) or gate low bound (GATE)
 * @param arg2 int64_t - gate high bound (GATE), else ignored
 * @param out int64_t*
 * @return int - 1 when a closed form exists and out is written
 */
int cml_range_sum_collapse(int64_t start, int64_t end, RangeSummandKind kind, int64_t arg,
                           int64_t arg2, int64_t* out);

struct Tensor;
/**
 * Index map of the base offsets a chain of movement ops reads for each element of out_shape.
 * @param chain struct IRNode**
 * @param nc int - number of nodes in chain
 * @param base struct Tensor*
 * @param out_shape const int*
 * @param out_ndim int
 * @return int64_t* - free with cml_free, NULL when not expressible
 */
int64_t* cml_rangeify_chain_map(struct IRNode** chain, int nc, struct Tensor* base,
                                const int* out_shape, int out_ndim);

#ifdef __cplusplus
}
#endif
