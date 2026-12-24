#ifndef CML_TENSOR_NUMERIC_INTERNAL_H
#define CML_TENSOR_NUMERIC_INTERNAL_H

#include "autograd/custom_function.h"
#include "tensor/tensor.h"

typedef struct {
    float score;
    int index;
} CMLScoredIndex;

/**
 * qsort order over CMLScoredIndex: decreasing score, then increasing index.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
int cml_scored_index_desc(const void* a, const void* b);

/**
 * Element i of an executed tensor as a double.
 * @param t (Tensor*)
 * @param i (size_t)
 * @return (double)
 */
double num_at(Tensor* t, size_t i);

/**
 * Gradient-free float32 config on t's device.
 * @param t (const Tensor*)
 * @return (TensorConfig)
 */
TensorConfig cml_f32_config_like(const Tensor* t);

/**
 * Realize t; false when it has no host data.
 * @param t (Tensor*)
 * @return (bool)
 */
bool num_ready(Tensor* t);

/**
 * Realize t and copy its elements into a fresh double buffer (cml_free); NULL on failure.
 * @param t (Tensor*)
 * @return (double*)
 */
double* num_load(Tensor* t);

/**
 * Executed, caller-owned tensor with ref's dtype and device holding data.
 * @param data (const double*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param ref (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_store(const double* data, const int* shape, int ndim, Tensor* ref);

/**
 * Graph-owned constant with ref's dtype and device holding data.
 * @param data (const double*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param ref (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_const(const double* data, const int* shape, int ndim, Tensor* ref);

/**
 * t itself when floating point, otherwise t cast to float32.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_float(Tensor* t);

/**
 * True when a backward pass through t has to be recorded.
 * @param t (Tensor*)
 * @return (bool)
 */
bool num_wants_grad(Tensor* t);

/**
 * t times a scalar constant of t's dtype.
 * @param t (Tensor*)
 * @param c (double)
 * @return (Tensor*)
 */
Tensor* num_scale(Tensor* t, double c);

/**
 * Transpose of a matrix.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_t(Tensor* t);

/**
 * A term with value zero and the gradient of t, to make a host-computed result differentiable.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_tangent(Tensor* t);

/**
 * Elementwise square root of a non-negative tensor whose gradient is zero, not infinite, at zero.
 * @param sq (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_safe_sqrt(Tensor* sq);

/**
 * Sum over every element, shape [1].
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_sum_all(Tensor* t);

/**
 * Slice [lo, hi) of one axis.
 * @param t (Tensor*)
 * @param dim (int)
 * @param lo (int)
 * @param hi (int)
 * @return (Tensor*)
 */
Tensor* num_range(Tensor* t, int dim, int lo, int hi);

/**
 * Differentiable scatter of 1-D values into a zero tensor, summing entries that share a position.
 * @param values (Tensor*) [n]
 * @param at (const int*) n flat positions; an entry outside the output is dropped
 * @param shape (const int*)
 * @param ndim (int)
 * @param cfg (const TensorConfig*) output dtype, or NULL for that of values
 * @return (Tensor*)
 */
Tensor* num_scatter_sum(Tensor* values, const int* at, const int* shape, int ndim,
                        const TensorConfig* cfg);

/**
 * Run a host forward/backward pair as an autograd function over realized inputs.
 * @param fwd (CMLCustomForward)
 * @param bwd (CMLCustomBackward)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param user_data (void*)
 * @return (Tensor*)
 */
Tensor* num_host_op(CMLCustomForward fwd, CMLCustomBackward bwd, Tensor** inputs, int n,
                    void* user_data);

/**
 * Euclidean distances [m, n] between the rows of a [m, d] and b [n, d] in a fresh buffer.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (double*)
 */
double* num_pairwise(Tensor* a, Tensor* b);

/**
 * Differentiable difference-equation filter: numerator b, denominator a, signal x, all 1-D.
 * @param b (Tensor*)
 * @param a (Tensor*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* num_filter(Tensor* b, Tensor* a, Tensor* x);

#endif
