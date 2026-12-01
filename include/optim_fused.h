#ifndef CML_OPTIM_FUSED_H
#define CML_OPTIM_FUSED_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Fused Adam: one update over every parameter concatenated into flat state.
 *
 * Hotz's fused optimizer: instead of looping the optimizer per parameter,
 * concatenate all parameters' moments into one contiguous (first, second) moment
 * block and run the update as a single pass over the whole flat vector. That
 * pass is trivially vectorizable and shardable -- a range [a,b) of the flat index
 * space is an independent slice of the optimizer -- which per-parameter loops
 * over scattered tensors are not. Weight decay is decoupled (AdamW) so the fused
 * loop touches only the flat arrays, never the scattered parameter buffers.
 */
typedef struct CMLFusedAdam CMLFusedAdam;

/**
 * @brief Build a fused Adam over the given parameters with contiguous moments.
 * @param params Parameter**
 * @param n int
 * @param lr float
 * @param beta1 float
 * @param beta2 float
 * @param eps float
 * @param weight_decay float
 * @return CMLFusedAdam*
 */
CMLFusedAdam* cml_fused_adam_create(Parameter** params, int n, float lr, float beta1, float beta2,
                                    float eps, float weight_decay);

/**
 * @brief Run one fused Adam step: gather grads, one flat update pass, scatter.
 * @param opt CMLFusedAdam*
 * @return int
 */
int cml_fused_adam_step(CMLFusedAdam* opt);

/**
 * @brief Total number of scalar parameters under the optimizer (flat length).
 * @param opt const CMLFusedAdam*
 * @return size_t
 */
size_t cml_fused_adam_numel(const CMLFusedAdam* opt);

/**
 * @brief Free a fused Adam and its moment/scratch arenas.
 * @param opt CMLFusedAdam*
 * @return void
 */
void cml_fused_adam_free(CMLFusedAdam* opt);

#ifdef __cplusplus
}
#endif

#endif
