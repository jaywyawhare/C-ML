#ifndef CML_OPS_IR_CONTEXT_H
#define CML_OPS_IR_CONTEXT_H

#include "ops/ir/ir.h"
#include "autograd/autograd.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * When enabled, all tensor_* operations will automatically be added
 * to the specified IR context. Pass NULL to disable.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_enable_auto_capture(CMLGraph_t ir);
void cml_ir_disable_auto_capture(void);
CMLGraph_t cml_ir_get_auto_capture_context(void);

UOpType cml_ir_optype_to_uoptype(OpType op_type, int num_inputs);

/**
 * Called internally from tensor_* functions when auto-capture is enabled.
 * @param op_type (OpType)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param params (void*)
 * @return (int)
 */
int cml_ir_auto_capture_tensor_op(OpType op_type, Tensor** inputs, int num_inputs, void* params);

/**
 * Returns the thread-local IR context used for lazy evaluation.
 * Creates a new one per thread if it doesn't exist.
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_get_or_create_context(void);
void cml_ir_set_global_context(CMLGraph_t ir);

/**
 * @brief If @a ir is the current global IR pointer, clear that pointer (and auto-capture).
 * Called from cml_ir_free so freeing a graph cannot leave a dangling global reference.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_clear_global_if_current(CMLGraph_t ir);

/**
 * @brief Drop @a t from every per-context registry that borrows it (grad-publish logs,
 * detached fused outputs) so a tensor freed between graph passes is never revisited.
 * Called from tensor_free.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_forget_tensor(Tensor* t);

/**
 * @brief Take @a t off the adopted-output list of the graph that owns it, so that graph's
 * teardown no longer frees it. Used when a tensor is detached to outlive its graph.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_disown_detached(Tensor* t);

/**
 * Frees the current global IR context and sets it to NULL.
 * Useful for clearing the graph after a training step.
 * @return (void)
 */
void cml_ir_reset_global_context(void);

/**
 * Soft reset: frees only the IR graph, leaving execution plan cache and
 * buffer cache intact so the next forward pass hits the plan cache.
 * @return (void)
 */
void cml_ir_reset_graph_only(void);

/**
 * Ensure lazy gradient tensors have their data computed before
 * resetting the IR context.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_ensure_gradients_executed(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif // CML_OPS_IR_CONTEXT_H
