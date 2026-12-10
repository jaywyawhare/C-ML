#ifndef CML_OPS_IR_EXECUTION_TYPED_H
#define CML_OPS_IR_EXECUTION_TYPED_H

#include "tensor/tensor.h"

struct IRNode;

/**
 * Execute a node whose buffers are not float32; 0 if executed, -1 if no typed kernel applies (never
 * fall back to f32).
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
int cml_exec_typed(struct IRNode* node, Tensor* out);

/**
 * Return true when node must run through cml_exec_typed because a participating buffer is not
 * float32.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
bool cml_exec_needs_typed(struct IRNode* node, Tensor* out);

#endif
