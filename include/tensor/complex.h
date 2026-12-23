#ifndef CML_TENSOR_COMPLEX_H
#define CML_TENSOR_COMPLEX_H

#include "tensor/tensor.h"
#include "tensor/dtype_access.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Real dtype of a complex dtype's components.
 * @param d (DType)
 * @return (DType) - DTYPE_FLOAT32 for input that is not complex
 */
DType cml_complex_component_dtype(DType d);

/**
 * Complex dtype whose components have the given float dtype.
 * @param d (DType) - float32 or float64
 * @return (DType) - DTYPE_COMPLEX64 for other input
 */
DType cml_real_to_complex_dtype(DType d);

/**
 * Build a complex tensor from same-shape real and imag tensors; NULL on mismatch.
 * @param real (Tensor*)
 * @param imag (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_complex(Tensor* real, Tensor* imag);

/**
 * Real part of a complex tensor as a new real tensor (float32/float64).
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_real(Tensor* t);

/**
 * Imaginary part of a complex tensor as a new real tensor (float32/float64).
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_imag(Tensor* t);

/**
 * Complex conjugate (negated imaginary part) as a new complex tensor.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_conj(Tensor* t);

/**
 * Element-wise phase angle atan2(im, re) as a new real tensor.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_angle(Tensor* t);

/**
 * Element-wise magnitude hypot(re, im) of a complex tensor as a new real tensor.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_abs(Tensor* t);

/**
 * Copy a real [..., 2] tensor into a complex tensor of shape [...].
 * @param t (Tensor*) - last axis holds {re, im}
 * @return (Tensor*)
 */
Tensor* view_as_complex(Tensor* t);

/**
 * View a complex tensor as a real [..., 2] tensor (copy).
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* view_as_real(Tensor* t);

Tensor* cml_complex_add(Tensor* a, Tensor* b);
Tensor* cml_complex_sub(Tensor* a, Tensor* b);
Tensor* cml_complex_mul(Tensor* a, Tensor* b);
Tensor* cml_complex_div(Tensor* a, Tensor* b);

/**
 * Element-wise complex exp: exp(re)*(cos(im) + i*sin(im)).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_complex_exp(Tensor* a);

/**
 * Complex matrix multiply of 2-D complex tensors [M,K] x [K,N] -> [M,N].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_complex_matmul(Tensor* a, Tensor* b);

/**
 * Sum of all elements of a complex tensor as a scalar complex tensor.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_complex_sum(Tensor* a);

/**
 * Mean of all elements of a complex tensor as a scalar complex tensor.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_complex_mean(Tensor* a);

/**
 * 1-D FFT of a complex tensor over its last axis.
 * @param x (Tensor*)
 * @param inverse (int) - nonzero for the inverse transform
 * @return (Tensor*) - new complex tensor of the same shape
 */
Tensor* cml_fft_complex(Tensor* x, int inverse);

/**
 * Inverse of cml_fft_complex (shorthand for cml_fft_complex(x, 1)).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_ifft_complex(Tensor* x);

#ifdef __cplusplus
}
#endif

#endif
