#ifndef CML_OPS_UOPS_INTERNAL_H
#define CML_OPS_UOPS_INTERNAL_H

#include "ops/ir/ir.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Finalize the graph's tail node as a fresh source tensor of the given shape.
 * @param ir (CMLGraph_t)
 * @param shape (const int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* cml_uop_finish_source_node(CMLGraph_t ir, const int* shape, int ndim, DType dtype,
                                   DeviceType device);

/**
 * Insert dilation-1 zeros between neighbouring elements of axis dim; x itself when dilation is 1.
 * @param x (Tensor*)
 * @param dim (int)
 * @param dilation (int)
 * @return (Tensor*)
 */
Tensor* uop_dilate_axis(Tensor* x, int dim, int dilation);

/**
 * Differentiable max or average pooling over the trailing nspatial axes of a float tensor, with
 * padding, dilation and ceil mode; averages count only the samples torch counts.
 * @param x (Tensor*)
 * @param nspatial (int)
 * @param kernel (const int*)
 * @param stride (const int*) entries <= 0 mean the kernel size
 * @param padding (const int*)
 * @param dilation (const int*) NULL for no dilation
 * @param ceil_mode (bool)
 * @param include_pad (bool)
 * @param is_max (bool)
 * @return (Tensor*)
 */
Tensor* uop_pool_nd(Tensor* x, int nspatial, const int* kernel, const int* stride,
                    const int* padding, const int* dilation, bool ceil_mode, bool include_pad,
                    bool is_max);

/**
 * Differentiable adaptive max or average pooling over the trailing nspatial axes: output cell o
 * covers input samples [floor(o*L/out), ceil((o+1)*L/out)).
 * @param x (Tensor*)
 * @param nspatial (int)
 * @param out_size (const int*)
 * @param is_max (bool)
 * @return (Tensor*)
 */
Tensor* uop_adaptive_pool_nd(Tensor* x, int nspatial, const int* out_size, bool is_max);

/**
 * Pick entries of axis dim by constant index, repeats allowed; that axis becomes length n.
 * @param x (Tensor*)
 * @param dim (int)
 * @param index (const int*)
 * @param n (int)
 * @return (Tensor*)
 */
Tensor* uop_index_select(Tensor* x, int dim, const int* index, int n);

#ifdef __cplusplus
}
#endif

#endif
