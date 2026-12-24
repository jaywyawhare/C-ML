#ifndef CML_OPS_IR_GPU_GPU_MATCH_H
#define CML_OPS_IR_GPU_GPU_MATCH_H

#include "ops/uops.h"
#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;

/**
 * True when reading @p in at flat index `i % in->numel` equals broadcasting it to @p out.
 * @param in const Tensor*
 * @param out const Tensor*
 * @return bool
 */
bool cml_gpu_modulo_bcast_ok(const Tensor* in, const Tensor* out);

/**
 * Match a float32 matmul, bias add and relu that can run as one kernel.
 * @param mm struct IRNode* matmul node
 * @param add struct IRNode** receives the add node
 * @param relu struct IRNode** receives the relu node
 * @return Tensor* - length-N bias, NULL when there is no match
 */
Tensor* cml_gpu_match_matmul_bias_relu(struct IRNode* mm, struct IRNode** add,
                                       struct IRNode** relu);

/**
 * True for whole-tensor reductions (sum, mean, max, min, prod).
 * @param type (UOpType)
 * @return (bool)
 */
bool cml_gpu_is_full_reduce(UOpType type);

/**
 * True for ops that only change tensor metadata.
 * @param type (UOpType)
 * @return (bool)
 */
bool cml_gpu_is_view_op(UOpType type);

/**
 * True when out is the 2-D matrix product shape of a and b.
 * @param a (const Tensor*)
 * @param b (const Tensor*)
 * @param out (const Tensor*)
 * @return (bool)
 */
bool cml_gpu_matmul_2d_ok(const Tensor* a, const Tensor* b, const Tensor* out);

/**
 * True for an ungrouped, undilated NCHW conv2d whose input, weight and output shapes agree.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
bool cml_gpu_conv2d_ok(const struct IRNode* node);

/**
 * True for a gather along the last axis of a 2-D input with every used index in range.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
bool cml_gpu_gather_ok(const struct IRNode* node);

#ifdef __cplusplus
}
#endif

#endif
