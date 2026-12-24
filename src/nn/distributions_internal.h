#ifndef CML_NN_DISTRIBUTIONS_INTERNAL_H
#define CML_NN_DISTRIBUTIONS_INTERNAL_H

#include "cml.h"
#include "tensor/tensor.h"

#define LOG_2PI 1.8378770664093453f

/**
 * Sum over the last axis.
 * @param t (Tensor*)
 * @param keepdim (bool)
 * @return (Tensor*)
 */
static inline Tensor* sum_last(Tensor* t, bool keepdim) {
    return t ? cml_sum(t, t->ndim - 1, keepdim) : NULL;
}

/**
 * Differentiable t + c.
 * @param t (Tensor*)
 * @param c (float)
 * @return (Tensor*)
 */
static inline Tensor* add_c(Tensor* t, float c) { return cml_add(t, cml_full_like(t, c)); }

/**
 * Differentiable t * c.
 * @param t (Tensor*)
 * @param c (float)
 * @return (Tensor*)
 */
static inline Tensor* mul_c(Tensor* t, float c) { return cml_mul(t, cml_full_like(t, c)); }

/**
 * Differentiable 1 - t.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
static inline Tensor* one_minus(Tensor* t) { return add_c(mul_c(t, -1.0f), 1.0f); }

#endif
