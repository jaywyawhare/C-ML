#ifndef CML_NN_PARAMETRIZE_H
#define CML_NN_PARAMETRIZE_H

#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Weight normalization w = g * v / ||v||, norm taken over all dims except dim.
 * @param v (Tensor*) direction parameter, any shape
 * @param g (Tensor*) magnitude parameter, numel == v->shape[dim]
 * @param dim (int) dimension kept un-reduced (the per-slice norm axis)
 * @return (Tensor*) normalized weight with the same shape as v, or NULL on error
 */
Tensor* cml_nn_weight_norm(Tensor* v, Tensor* g, int dim);

/**
 * Spectral normalization w = W / sigma, sigma estimated by power iteration (u updated in place).
 * @param W (Tensor*) weight matrix [M, N]
 * @param u (Tensor*) persistent left singular vector estimate [M], updated in place
 * @param n_power_iterations (int) power-iteration steps per call
 * @return (Tensor*) spectrally normalized weight [M, N], or NULL on error
 */
Tensor* cml_nn_spectral_norm(Tensor* W, Tensor* u, int n_power_iterations);

#ifdef __cplusplus
}
#endif

#endif
