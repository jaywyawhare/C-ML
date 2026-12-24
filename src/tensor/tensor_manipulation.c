#include <limits.h>
#include "ops/ir/internal.h"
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
 * Split a tensor along dim into views; the caller frees the returned array.
 * @param tensor (Tensor*)
 * @param num_splits (int)
 * @param dim (int)
 * @param split_sizes (int*) - NULL for near-equal pieces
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
 * Write the flat input position of each indexed cell.
 * @param user (void*) - int per cell
 * @param at (const int*) - index of each cell
 * @param into (size_t) - offset of the run in the target
 * @param from (size_t) - offset of the run in the source
 * @param along (size_t) - target stride of the indexed dim
 * @param step (size_t) - target stride of the run
 * @param n (size_t)
 * @return (void)
 */
static void flat_visit(void* user, const int* at, size_t into, size_t from, size_t along,
                       size_t step, size_t n) {
    int* flat = (int*)user + from;
    for (size_t i = 0; i < n; i++)
        flat[i] = (int)(into + i * step + (size_t)at[i] * along);
}

/**
 * Differentiable elementwise gather: select flat positions of `input`; NULL on a bad index.
 * @param input (Tensor*)
 * @param indices (Tensor*) shaped like input except along dim
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* gather_lazy(Tensor* input, Tensor* indices, int dim) {
    int total = (int)input->numel;
    int* flat = input->numel <= INT_MAX && indices->numel <= INT_MAX
                    ? cml_malloc((indices->numel + 1) * sizeof(int))
                    : NULL;
    if (!flat)
        return NULL;
    bool ok = cml_index_walk(indices, dim, input->shape, indices->shape, CML_INDEX_CHECK, false,
                             flat_visit, flat);
    Tensor* out =
        ok ? uop_index_select(uop_reshape_to(input, &total, 1), 0, flat, (int)indices->numel)
           : NULL;
    cml_free(flat);
    if (!ok)
        LOG_ERROR("tensor_gather: index out of range [0, %d)", input->shape[dim]);
    return out ? uop_reshape_to(out, indices->shape, indices->ndim) : NULL;
}

/**
 * Gather elements along dim by index; NULL on a shape mismatch.
 * @param input (Tensor*)
 * @param indices (Tensor*) - 1-D, or the same rank as input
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

    if (indices->ndim != input->ndim || input->ndim > CML_MAX_NDIM) {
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
    if (!num_ready(indices))
        return NULL;
    if (num_wants_grad(input))
        return gather_lazy(input, indices, normalized_dim);

    TensorConfig config = (TensorConfig){
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    bool packed    = input->is_contiguous && !input->storage_offset;
    Tensor* dense  = packed ? input : tensor_contiguous(input);
    Tensor* output = dense ? tensor_empty(indices->shape, indices->ndim, &config) : NULL;
    void* from     = output ? tensor_data_ptr(dense) : NULL;
    void* into     = output ? tensor_data_ptr(output) : NULL;
    bool ok        = from && into &&
              cml_take_along(from, input->shape, indices, normalized_dim,
                             cml_dtype_size(input->dtype), into);
    if (from && into && !ok)
        LOG_ERROR("tensor_gather: index out of range [0, %d)", input->shape[normalized_dim]);
    if (!packed)
        tensor_free(dense);
    if (!ok) {
        tensor_free(output);
        return NULL;
    }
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
