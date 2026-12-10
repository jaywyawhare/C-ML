#ifndef CML_OPS_IR_AUTODIFF_H
#define CML_OPS_IR_AUTODIFF_H

#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Reverse-mode autodiff from loss_node, setting a lazy grad on every requires_grad value.
 * @param ir (CMLGraph_t)
 * @param loss_node (struct IRNode*)
 * @param seed (Tensor*)
 * @param differentiable_grads (bool)
 * @return (int)
 */
int cml_ir_grad(CMLGraph_t ir, struct IRNode* loss_node, Tensor* seed, bool differentiable_grads);

#ifdef __cplusplus
}
#endif

#endif
