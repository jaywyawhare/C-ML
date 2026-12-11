#ifndef CML_CPU_LAZY_MATERIALIZE_H
#define CML_CPU_LAZY_MATERIALIZE_H

#include "tensor/tensor.h"
#include "core/threefry.h"
#include <stddef.h>

/**
 * @brief Fill `out` with scalar `value` using `out->dtype` element layout (CPU).
 * @param out (Tensor*)
 * @param value (float)
 * @return (int)
 */
int cml_cpu_lazy_fill(Tensor* out, float value);

/**
 * @brief Copy up to `min(data_size, numel*elem)` bytes from `data` into `out`.
 * @param out (Tensor*)
 * @param data (const void*)
 * @param data_size (size_t)
 * @return (int)
 */
int cml_cpu_lazy_const(Tensor* out, const void* data, size_t data_size);

/**
 * Fill out with U(0,1) samples drawn from the RNG state captured at op creation.
 * @param out (Tensor*)
 * @param rng (CMLRNGState)
 * @return (int)
 */
int cml_cpu_lazy_rand_uniform(Tensor* out, CMLRNGState rng);

/**
 * Fill out with N(0,1) samples drawn from the RNG state captured at op creation.
 * @param out (Tensor*)
 * @param rng (CMLRNGState)
 * @return (int)
 */
int cml_cpu_lazy_rand_normal(Tensor* out, CMLRNGState rng);

/**
 * @brief Arange: out[i] = start + i*step in `out->dtype`.
 * @param out (Tensor*)
 * @param start (float)
 * @param step (float)
 * @return (int)
 */
int cml_cpu_lazy_arange(Tensor* out, float start, float step);

/**
 * @brief Identity matrix n×n into `out` (must be n*n elements).
 * @param out (Tensor*)
 * @param n (int)
 * @return (int)
 */
int cml_cpu_lazy_eye(Tensor* out, int n);

/**
 * Fill out with integers in [low, high) drawn from the RNG state captured at op creation.
 * @param out (Tensor*)
 * @param low (int)
 * @param high (int)
 * @param rng (CMLRNGState)
 * @return (int)
 */
int cml_cpu_lazy_rand_int(Tensor* out, int low, int high, CMLRNGState rng);

/**
 * @brief Store float `v` as dtype `dt` at logical index `i` in a dense row-major buffer.
 * @param base (void*)
 * @param i (size_t)
 * @param dt (DType)
 * @param v (float)
 * @return (void)
 */
void cml_cpu_lazy_store_float_elem(void* base, size_t i, DType dt, float v);

#endif
