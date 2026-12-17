#ifndef CML_OPS_IR_GPU_GPU_MATCH_H
#define CML_OPS_IR_GPU_GPU_MATCH_H

#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;

/**
 * @brief True when reading @p in at flat index `i % in->numel` equals broadcasting it to @p out.
 * @param in const Tensor*
 * @param out const Tensor*
 * @return bool
 */
bool cml_gpu_modulo_bcast_ok(const Tensor* in, const Tensor* out);

/**
 * @brief Match a 2-D f32 matmul followed by an add of a length-N bias and a relu whose
 * intermediates are unpinned and read by no other node; returns the bias or NULL.
 * @param mm struct IRNode* matmul node
 * @param add struct IRNode** receives the add node
 * @param relu struct IRNode** receives the relu node
 * @return Tensor*
 */
Tensor* cml_gpu_match_matmul_bias_relu(struct IRNode* mm, struct IRNode** add,
                                       struct IRNode** relu);

#ifdef __cplusplus
}
#endif

#endif
