#include <limits.h>
#include "ops/uops_internal.h"
#include "tensor/numeric_internal.h"
#include "tensor/tensor.h"
#include "tensor/tensor_views.h"
#include "tensor/tensor_manipulation.h"
#include "autograd/forward_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"

/**
 * Concatenate tensors along existing dimension `dim` (lazy, via uop_cat).
 * @param tensors (Tensor**)
 * @param num_tensors (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* tensor_concat(Tensor** tensors, int num_tensors, int dim) {
    return uop_cat(tensors, num_tensors, dim);
}

/**
 * Stack tensors along a new dimension `dim` (lazy, via uop_stack).
 * @param tensors (Tensor**)
 * @param num_tensors (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* tensor_stack(Tensor** tensors, int num_tensors, int dim) {
    return uop_stack(tensors, num_tensors, dim);
}

/**
 * Split `tensor` along `dim` into `num_splits` slice views (explicit `split_sizes`
 * or near-equal chunks). Returns a newly allocated array of tensors, or NULL.
 * @param tensor (Tensor*)
 * @param num_splits (int)
 * @param dim (int)
 * @param split_sizes (int*)
 * @return (Tensor**)
 */
Tensor** tensor_split(Tensor* tensor, int num_splits, int dim, int* split_sizes) {
    if (!tensor || num_splits <= 0) {
        LOG_ERROR("tensor_split: invalid input");
        return NULL;
    }

    int normalized_dim = dim;
    if (normalized_dim < 0)
        normalized_dim = tensor->ndim + normalized_dim;
    if (normalized_dim < 0 || normalized_dim >= tensor->ndim) {
        LOG_ERROR("tensor_split: dimension %d out of range", dim);
        return NULL;
    }

    int dim_size = tensor->shape[normalized_dim];

    int* sizes    = NULL;
    int need_free = 0;
    if (split_sizes) {
        long total = 0;
        for (int i = 0; i < num_splits; i++) {
            if (split_sizes[i] < 0) {
                LOG_ERROR("tensor_split: negative split size %d", split_sizes[i]);
                return NULL;
            }
            total += split_sizes[i];
        }
        if (total != dim_size) {
            LOG_ERROR("tensor_split: split sizes sum to %ld, expected %d", total, dim_size);
            return NULL;
        }
        sizes = split_sizes;
    } else {
        int base_size = dim_size / num_splits;
        int remainder = dim_size % num_splits;
        sizes         = cml_malloc((size_t)num_splits * sizeof(int));
        if (!sizes)
            return NULL;
        need_free = 1;
        for (int i = 0; i < num_splits; i++)
            sizes[i] = base_size + (i < remainder ? 1 : 0);
    }

    Tensor** results = cml_malloc((size_t)num_splits * sizeof(Tensor*));
    if (!results) {
        if (need_free)
            cml_free(sizes);
        return NULL;
    }

    int offset = 0;
    for (int i = 0; i < num_splits; i++) {
        int* starts = cml_calloc((size_t)tensor->ndim, sizeof(int));
        int* ends   = cml_malloc((size_t)tensor->ndim * sizeof(int));
        int* steps  = cml_malloc((size_t)tensor->ndim * sizeof(int));
        if (!starts || !ends || !steps) {
            cml_free(starts);
            cml_free(ends);
            cml_free(steps);
            for (int j = 0; j < i; j++)
                tensor_free(results[j]);
            cml_free(results);
            if (need_free)
                cml_free(sizes);
            return NULL;
        }
        for (int d = 0; d < tensor->ndim; d++) {
            starts[d] = (d == normalized_dim) ? offset : 0;
            ends[d]   = (d == normalized_dim) ? offset + sizes[i] : tensor->shape[d];
            steps[d]  = 1;
        }

        SliceParams* sp = cml_malloc(sizeof(SliceParams));
        if (!sp) {
            cml_free(starts);
            cml_free(ends);
            cml_free(steps);
            for (int j = 0; j < i; j++)
                tensor_free(results[j]);
            cml_free(results);
            if (need_free)
                cml_free(sizes);
            return NULL;
        }
        sp->start    = starts;
        sp->end      = ends;
        sp->step     = steps;
        sp->num_dims = tensor->ndim;

        results[i] = uop_slice(tensor, sp);
        cml_free(starts);
        cml_free(ends);
        cml_free(steps);
        cml_free(sp);
        if (!results[i]) {
            for (int j = 0; j < i; j++)
                tensor_free(results[j]);
            cml_free(results);
            if (need_free)
                cml_free(sizes);
            return NULL;
        }
        offset += sizes[i];
    }

    if (need_free)
        cml_free(sizes);
    return results;
}

/**
 * Storage element offset of multi-index `idx` in `t`, honoring strides when present.
 * @param t (const Tensor*)
 * @param idx (const int*)
 * @return (size_t)
 */
static size_t gather_storage_offset(const Tensor* t, const int* idx) {
    size_t off = t->storage_offset, run = 1;
    for (int d = t->ndim - 1; d >= 0; d--) {
        off += (size_t)idx[d] * (t->strides ? t->strides[d] : run);
        run *= (size_t)t->shape[d];
    }
    return off;
}

/**
 * Differentiable elementwise gather: select flat positions of `input`; NULL on a bad index.
 * @param input (Tensor*)
 * @param indices (Tensor*) shaped like input except along dim
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* gather_lazy(Tensor* input, Tensor* indices, int dim) {
    int total = (int)input->numel, n = input->shape[dim], picked = indices->shape[dim];
    size_t inner = 1;
    for (int d = dim + 1; d < input->ndim; d++)
        inner *= (size_t)input->shape[d];
    int* flat = num_ready(indices) && input->numel <= INT_MAX && indices->numel <= INT_MAX
                    ? cml_malloc((indices->numel + 1) * sizeof(int))
                    : NULL;
    if (!flat)
        return NULL;
    for (size_t i = 0; i < indices->numel; i++) {
        double at = num_at(indices, i);
        if (!(at >= 0.0 && at < (double)n)) {
            LOG_ERROR("tensor_gather: index %g out of range [0, %d)", at, n);
            cml_free(flat);
            return NULL;
        }
        size_t outer = i / (inner * (size_t)picked);
        flat[i]      = (int)((outer * (size_t)n + (size_t)at) * inner + i % inner);
    }
    Tensor* out = uop_index_select(uop_reshape_to(input, &total, 1), 0, flat, (int)indices->numel);
    cml_free(flat);
    return out ? uop_reshape_to(out, indices->shape, indices->ndim) : NULL;
}

/**
 * Gather along `dim` by `indices`. 1-D indices use the lazy uop_gather; multi-dim
 * indices must match `input`'s rank and run eagerly, or lazily when `input` is being
 * differentiated. NULL on error.
 * @param input (Tensor*)
 * @param indices (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* tensor_gather(Tensor* input, Tensor* indices, int dim) {
    if (!input || !indices) {
        LOG_ERROR("tensor_gather: invalid input");
        return NULL;
    }

    int normalized_dim = dim;
    if (normalized_dim < 0)
        normalized_dim = input->ndim + normalized_dim;
    if (normalized_dim < 0 || normalized_dim >= input->ndim) {
        LOG_ERROR("tensor_gather: dimension %d out of range", dim);
        return NULL;
    }

    if (indices->ndim == 1) {
        return uop_gather(input, indices, normalized_dim);
    }

    if (indices->ndim != input->ndim) {
        LOG_ERROR("tensor_gather: indices must have same number of dimensions as input");
        return NULL;
    }
    for (int d = 0; d < input->ndim; d++) {
        if (d != normalized_dim && indices->shape[d] != input->shape[d]) {
            LOG_ERROR(
                "tensor_gather: indices shape must match input shape except in gather dimension");
            return NULL;
        }
    }
    if (num_wants_grad(input))
        return gather_lazy(input, indices, normalized_dim);

    TensorConfig config = (TensorConfig){
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(indices->shape, indices->ndim, &config);
    if (!output)
        return NULL;

    char* in_data  = (char*)tensor_data_ptr(input);
    char* out_data = (char*)tensor_data_ptr(output);
    void* idx_data = tensor_data_ptr(indices);
    int* out_idx   = cml_malloc((size_t)input->ndim * sizeof(int));
    if (!in_data || !out_data || !idx_data || !out_idx) {
        cml_free(out_idx);
        tensor_free(output);
        return NULL;
    }
    size_t esize = cml_dtype_size(input->dtype);

    for (size_t i = 0; i < output->numel; i++) {
        size_t idx = i;
        for (int d = output->ndim - 1; d >= 0; d--) {
            out_idx[d] = (int)(idx % (size_t)output->shape[d]);
            idx /= (size_t)output->shape[d];
        }

        size_t ioff = gather_storage_offset(indices, out_idx);
        double fidx = cml_dtype_is_int(indices->dtype)
                          ? (double)cml_load_i64(idx_data, ioff, indices->dtype)
                          : cml_load_f64(idx_data, ioff, indices->dtype);
        if (!(fidx >= 0.0 && fidx < (double)input->shape[normalized_dim])) {
            cml_free(out_idx);
            tensor_free(output);
            LOG_ERROR("tensor_gather: index %g out of range [0, %d)", fidx,
                      input->shape[normalized_dim]);
            return NULL;
        }
        int gather_idx = (int)fidx;

        int saved               = out_idx[normalized_dim];
        out_idx[normalized_dim] = gather_idx;
        size_t in_offset        = gather_storage_offset(input, out_idx);
        out_idx[normalized_dim] = saved;
        memcpy(out_data + i * esize, in_data + in_offset * esize, esize);
    }

    cml_free(out_idx);
    return output;
}

/**
 * Scatter `src` into a copy of `input` at `index` positions along `dim` (lazy).
 * @param input (Tensor*)
 * @param dim (int)
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_scatter(Tensor* input, int dim, Tensor* index, Tensor* src) {
    return uop_scatter(input, dim, index, src);
}
