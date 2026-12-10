#ifndef CML_DISTRIBUTED_RING_ATTENTION_H
#define CML_DISTRIBUTED_RING_ATTENTION_H

#include "tensor/tensor.h"
#include "nn/llm_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Ring FlashAttention over a sequence sharded across the default process group; NULL on error.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
Tensor* cml_ring_attention_forward(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* config);

/**
 * Ring attention decode step over a KV cache sharded across ranks, without causal masking; NULL on
 * error.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
Tensor* cml_ring_attention_decode(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* config);

#ifdef __cplusplus
}
#endif

#endif
