#ifndef CML_AUTOGRAD_CUSTOM_FUNCTION_H
#define CML_AUTOGRAD_CUSTOM_FUNCTION_H

#include "tensor/tensor.h"
#include <stdbool.h>

typedef struct CMLAutogradContext CMLAutogradContext;

/**
 * User forward: compute an output tensor from the inputs.
 * @param ctx (CMLAutogradContext*)
 * @param inputs (Tensor**)
 * @param n_inputs (int)
 * @param user_data (void*)
 * @return (Tensor*)
 */
typedef Tensor* (*CMLCustomForward)(CMLAutogradContext* ctx, Tensor** inputs, int n_inputs,
                                    void* user_data);

/**
 * User backward: write each input's gradient into grad_inputs, whose new tensors the library frees.
 * @param ctx (CMLAutogradContext*)
 * @param grad_output (Tensor*) - gradient of the op's output
 * @param grad_inputs (Tensor**) - each a new tensor, grad_output, or NULL for zero
 * @param n_inputs (int)
 * @param user_data (void*)
 * @return (void)
 */
typedef void (*CMLCustomBackward)(CMLAutogradContext* ctx, Tensor* grad_output,
                                  Tensor** grad_inputs, int n_inputs, void* user_data);

/**
 * Run fwd on the inputs, record a backward node tied to the output, return it.
 * @param fwd (CMLCustomForward)
 * @param bwd (CMLCustomBackward)
 * @param inputs (Tensor**)
 * @param n_inputs (int)
 * @param user_data (void*)
 * @return (Tensor*)
 */
Tensor* cml_autograd_function_apply(CMLCustomForward fwd, CMLCustomBackward bwd, Tensor** inputs,
                                    int n_inputs, void* user_data);

/**
 * Stash tensors on the context for the backward to read; the context holds a reference on each.
 * @param ctx (CMLAutogradContext*)
 * @param tensors (Tensor**)
 * @param n (int)
 * @return (void)
 */
void cml_autograd_ctx_save(CMLAutogradContext* ctx, Tensor** tensors, int n);

/**
 * Return the saved tensors and their count (via out_n).
 * @param ctx (CMLAutogradContext*)
 * @param out_n (int*)
 * @return (Tensor**)
 */
Tensor** cml_autograd_ctx_saved(CMLAutogradContext* ctx, int* out_n);

/**
 * Attach an opaque scratch pointer to the context.
 * @param ctx (CMLAutogradContext*)
 * @param p (void*)
 * @return (void)
 */
void cml_autograd_ctx_set_data(CMLAutogradContext* ctx, void* p);

/**
 * Retrieve the scratch pointer attached to the context.
 * @param ctx (CMLAutogradContext*)
 * @return (void*)
 */
void* cml_autograd_ctx_get_data(CMLAutogradContext* ctx);

/**
 * Run the pending custom backward functions of graph; tensor_backward calls it after its own pass.
 * @param graph (CMLGraph_t) - no-op when it has no custom nodes
 * @param retain_graph (bool) - keep the custom nodes for another backward
 * @param create_graph (bool) - unsupported across custom ops: warns and runs first-order
 * @return (void)
 */
void cml_autograd_custom_backward_sweep(CMLGraph_t graph, bool retain_graph, bool create_graph);

/**
 * Free every custom node owned by graph, releasing the references it holds; cml_ir_free calls it.
 * @param graph (CMLGraph_t)
 * @return (void)
 */
void cml_autograd_custom_graph_free(CMLGraph_t graph);

/**
 * Drop the custom nodes owned by the calling thread's current IR graph.
 * @return (void)
 */
void cml_autograd_custom_reset(void);

#endif
