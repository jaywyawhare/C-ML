#ifndef CML_OPS_IR_EXECUTION_TYPED_H
#define CML_OPS_IR_EXECUTION_TYPED_H

#include "tensor/tensor.h"

struct IRNode;

/**
 * Execute a node whose buffers are not float32.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int) - 0 if executed, -1 if no typed kernel applies
 */
int cml_exec_typed(struct IRNode* node, Tensor* out);

/**
 * Whether a node uses a buffer that is not float32 and so must run through cml_exec_typed.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
bool cml_exec_needs_typed(struct IRNode* node, Tensor* out);

#endif
