#ifndef CML_TORCH_EAGER_H
#define CML_TORCH_EAGER_H

#include "core/export.h"
#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Enable/disable zero-IR eager execution of hot ops (process-global).
 * @param enabled (bool)
 * @return (void)
 */
CML_API void torch_set_eager_mode(bool enabled);
CML_API bool torch_is_eager_mode(void);

/**
 * Turn eager, no-grad mode on or off; calls nest, and the outermost exit restores the grad state.
 * @param enabled (bool)
 * @return (void)
 */
CML_API void torch_inference_mode(bool enabled);

/**
 * Set the BLAS thread count for the whole process; not safe to call concurrently.
 * @param n (int)
 * @return (void)
 */
CML_API void torch_set_num_threads(int n);
CML_API int torch_get_num_threads(void);

/**
 * Compute a lazy tensor and detach it from the graph so it survives torch_reset_ir.
 * @param t (Tensor*)
 * @return (int) - 0 on success, -1 on error
 */
CML_API int torch_realize(Tensor* t);

/**
 * Fused linear: input @ weight^T + bias, computed eagerly when possible, else lazily.
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @return (Tensor*)
 */
CML_API Tensor* torch_linear(Tensor* input, Tensor* weight, Tensor* bias);
CML_API Tensor* torch_linear_relu(Tensor* input, Tensor* weight, Tensor* bias);

/**
 * Try to compute a binary op eagerly.
 * @param uop (int) - UOpType value, e.g. UOP_ADD or UOP_MATMUL
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*) - NULL when the lazy path must be used
 */
Tensor* torch_eager_binary(int uop, Tensor* a, Tensor* b);
Tensor* torch_eager_unary(int uop, Tensor* a);

#ifdef __cplusplus
}
#endif

#endif
