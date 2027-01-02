#ifndef CML_OPS_IR_CONTEXT_H
#define CML_OPS_IR_CONTEXT_H

#include "ops/ir/ir.h"
#include "autograd/autograd.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Record all later tensor operations into the given IR context.
 * @param ir (CMLGraph_t) - NULL is an error; use cml_ir_disable_auto_capture to stop
 * @return (int) - 0 on success, -1 on NULL
 */
int cml_ir_enable_auto_capture(CMLGraph_t ir);
void cml_ir_disable_auto_capture(void);
CMLGraph_t cml_ir_get_auto_capture_context(void);

/**
 * IR context for lazy evaluation: the auto-capture one if set, else this thread's, made on demand.
 * @return (CMLGraph_t) - NULL on allocation failure
 */
CMLGraph_t cml_ir_get_or_create_context(void);
/**
 * Active auto-capture graph, else this thread's IR context, or NULL if none exists yet.
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_peek_context(void);
void cml_ir_set_global_context(CMLGraph_t ir);

/**
 * Clear the current context and auto-capture pointers if they refer to ir; cml_ir_free calls it.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_clear_global_if_current(CMLGraph_t ir);

/**
 * Remove a tensor from every per-context list that borrows it; tensor_free calls it.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_forget_tensor(Tensor* t);

/**
 * Stop a tensor's graph from freeing it on teardown, so a detached tensor can outlive the graph.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_disown_detached(Tensor* t);

/**
 * Choose whether a graph keeps its executed nodes; needed for graphs that will be re-executed.
 * @param ir (CMLGraph_t)
 * @param retain (bool) - false lets executed nodes be retired
 * @return (void)
 */
void cml_ir_set_retain_executed(CMLGraph_t ir, bool retain);

/**
 * Free this thread's IR context together with the execution, graph and buffer caches.
 * @return (void)
 */
void cml_ir_reset_global_context(void);

/**
 * Free this thread's IR graph but keep the execution plan and buffer caches.
 * @return (void)
 */
void cml_ir_reset_graph_only(void);

/**
 * Compute any lazy gradients before the IR context is reset.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_ensure_gradients_executed(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif
