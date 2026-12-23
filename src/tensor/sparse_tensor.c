#include "tensor/numeric_internal.h"
#include <limits.h>
#include "tensor/sparse_tensor.h"
#include "tensor/tensor.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "ops/ir/context.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "tensor/dtype_access.h"

/**
 * Dense INT32 copy of a coordinate tensor of any dtype/layout (readers index it as int32).
 * @param indices (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sparse_indices_to_i32(Tensor* indices) {
    Tensor* dense = tensor_clone(indices);
    if (!dense || dense->dtype == DTYPE_INT32)
        return dense;
    TensorConfig cfg = (TensorConfig){
        .dtype = DTYPE_INT32, .device = dense->device, .has_dtype = true, .has_device = true};
    Tensor* out = tensor_empty(dense->shape, dense->ndim, &cfg);
    if (out && out->numel > 0 && tensor_ensure_executed(out) != 0) {
        tensor_free(out);
        out = NULL;
    }
    if (out) {
        int32_t* o = (int32_t*)out->data;
        for (size_t i = 0; i < dense->numel; i++)
            o[i] = cml_dtype_is_int(dense->dtype)
                       ? (int32_t)cml_load_i64(dense->data, i, dense->dtype)
                       : (int32_t)lrint(cml_load_f64(dense->data, i, dense->dtype));
    }
    tensor_free(dense);
    return out;
}

/**
 * Build a COO sparse tensor from cloned [nnz, ndim] indices and [nnz] values; NULL on mismatch or
 * OOM.
 * @param indices (Tensor*)
 * @param values (Tensor*)
 * @param dense_shape (const int*)
 * @param dense_ndim (int)
 * @return (SparseCOOData*)
 */
SparseCOOData* sparse_coo_tensor(Tensor* indices, Tensor* values, const int* dense_shape,
                                 int dense_ndim) {
    if (!indices || !values || !dense_shape || dense_ndim <= 0) {
        LOG_ERROR("sparse_coo_tensor: invalid arguments");
        return NULL;
    }

    tensor_ensure_executed(indices);
    tensor_ensure_executed(values);

    if (indices->ndim != 2) {
        LOG_ERROR("sparse_coo_tensor: indices must be 2D [nnz, ndim], got %dD", indices->ndim);
        return NULL;
    }

    if (values->ndim != 1) {
        LOG_ERROR("sparse_coo_tensor: values must be 1D [nnz], got %dD", values->ndim);
        return NULL;
    }

    int nnz  = indices->shape[0];
    int ndim = indices->shape[1];

    if (nnz != values->shape[0]) {
        LOG_ERROR("sparse_coo_tensor: indices nnz (%d) != values nnz (%d)", nnz, values->shape[0]);
        return NULL;
    }

    if (ndim != dense_ndim) {
        LOG_ERROR("sparse_coo_tensor: indices ndim (%d) != dense_ndim (%d)", ndim, dense_ndim);
        return NULL;
    }

    SparseCOOData* sparse = cml_calloc(1, sizeof(SparseCOOData));
    if (!sparse) {
        LOG_ERROR("sparse_coo_tensor: failed to allocate SparseCOOData");
        return NULL;
    }

    sparse->indices = sparse_indices_to_i32(indices);
    sparse->values  = tensor_clone(values);

    if (!sparse->indices || !sparse->values) {
        LOG_ERROR("sparse_coo_tensor: failed to clone indices or values");
        if (sparse->indices)
            tensor_free(sparse->indices);
        if (sparse->values)
            tensor_free(sparse->values);
        cml_free(sparse);
        return NULL;
    }

    sparse->nnz        = nnz;
    sparse->dense_ndim = dense_ndim;

    sparse->dense_shape = cml_calloc(dense_ndim, sizeof(int));
    if (!sparse->dense_shape) {
        LOG_ERROR("sparse_coo_tensor: failed to allocate dense_shape");
        tensor_free(sparse->indices);
        tensor_free(sparse->values);
        cml_free(sparse);
        return NULL;
    }
    memcpy(sparse->dense_shape, dense_shape, dense_ndim * sizeof(int));

    LOG_DEBUG("Created sparse COO tensor: nnz=%d, dense_ndim=%d", nnz, dense_ndim);
    return sparse;
}

/**
 * Convert a dense tensor to COO by collecting its non-zero elements (INT32
 * coordinates, values in the source dtype). Returns NULL on OOM.
 * @param dense (Tensor*)
 * @return (SparseCOOData*)
 */
SparseCOOData* sparse_from_dense(Tensor* dense) {
    if (!dense) {
        LOG_ERROR("sparse_from_dense: NULL input");
        return NULL;
    }

    Tensor* src = tensor_clone(dense);
    if (!src) {
        LOG_ERROR("sparse_from_dense: failed to materialize input");
        return NULL;
    }
    const char* data = (const char*)src->data;
    size_t esz       = cml_dtype_size(src->dtype);

    int nnz = 0;
    for (size_t i = 0; i < src->numel; i++) {
        if (cml_load_f64(data, i, src->dtype) != 0.0) {
            nnz++;
        }
    }

    if (nnz == 0) {
        LOG_DEBUG("sparse_from_dense: input is all zeros, creating empty sparse tensor");
    }

    int ndim = dense->ndim;

    int idx_shape[]         = {nnz, ndim};
    TensorConfig idx_config = (TensorConfig){
        .dtype = DTYPE_INT32, .device = dense->device, .has_dtype = true, .has_device = true};

    Tensor* indices = NULL;
    if (nnz > 0) {
        indices = tensor_empty(idx_shape, 2, &idx_config);
    } else {
        int zero_shape[] = {0, ndim};
        indices          = tensor_empty(zero_shape, 2, &idx_config);
    }

    int val_shape[]         = {nnz};
    TensorConfig val_config = (TensorConfig){
        .dtype = dense->dtype, .device = dense->device, .has_dtype = true, .has_device = true};
    Tensor* values = NULL;
    if (nnz > 0) {
        values = tensor_empty(val_shape, 1, &val_config);
    } else {
        int zero_shape[] = {0};
        values           = tensor_empty(zero_shape, 1, &val_config);
    }

    if (!indices || !values) {
        if (indices)
            tensor_free(indices);
        if (values)
            tensor_free(values);
        tensor_free(src);
        LOG_ERROR("sparse_from_dense: failed to allocate index/value tensors");
        return NULL;
    }

    if (nnz > 0) {
        int32_t* idx_data = (int32_t*)indices->data;
        char* val_data    = (char*)values->data;

        if (!idx_data || !val_data) {
            tensor_free(indices);
            tensor_free(values);
            tensor_free(src);
            LOG_ERROR("sparse_from_dense: NULL data after allocation");
            return NULL;
        }

        int count = 0;
        for (size_t flat = 0; flat < dense->numel; flat++) {
            if (cml_load_f64(data, flat, src->dtype) != 0.0) {
                size_t remainder = flat;
                for (int d = ndim - 1; d >= 0; d--) {
                    idx_data[count * ndim + d] = (int32_t)(remainder % dense->shape[d]);
                    remainder /= dense->shape[d];
                }
                memcpy(val_data + (size_t)count * esz, data + flat * esz, esz);
                count++;
            }
        }
    }

    tensor_free(src);

    SparseCOOData* sparse = cml_calloc(1, sizeof(SparseCOOData));
    if (!sparse) {
        tensor_free(indices);
        tensor_free(values);
        LOG_ERROR("sparse_from_dense: failed to allocate SparseCOOData");
        return NULL;
    }

    sparse->indices    = indices;
    sparse->values     = values;
    sparse->nnz        = nnz;
    sparse->dense_ndim = ndim;

    sparse->dense_shape = cml_calloc(ndim, sizeof(int));
    if (!sparse->dense_shape) {
        tensor_free(indices);
        tensor_free(values);
        cml_free(sparse);
        LOG_ERROR("sparse_from_dense: failed to allocate dense_shape");
        return NULL;
    }
    memcpy(sparse->dense_shape, dense->shape, ndim * sizeof(int));

    LOG_DEBUG("sparse_from_dense: converted to sparse with nnz=%d out of %zu elements", nnz,
              dense->numel);
    return sparse;
}

/**
 * Differentiable COO to dense through the entries' flat positions.
 * @param sparse (SparseCOOData*)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
static Tensor* coo_to_dense_lazy(SparseCOOData* sparse, const TensorConfig* config) {
    int nd = sparse->dense_ndim, nnz = sparse->nnz;
    int* at = num_ready(sparse->indices) ? cml_malloc((size_t)nnz * sizeof(int)) : NULL;
    if (!at || tensor_numel(sparse->dense_shape, nd) >= INT_MAX) {
        cml_free(at);
        return NULL;
    }
    for (int i = 0; i < nnz; i++) {
        at[i] = 0;
        for (int d = 0; d < nd && at[i] >= 0; d++) {
            int c = (int)num_at(sparse->indices, (size_t)i * nd + d), n = sparse->dense_shape[d];
            at[i] = c < 0 || c >= n ? -1 : at[i] * n + c;
        }
    }
    Tensor* out = num_scatter_sum(sparse->values, at, sparse->dense_shape, nd, config);
    cml_free(at);
    return out;
}

/**
 * Scatter the COO entries into a freshly-zeroed dense tensor, summing duplicate
 * coordinates. Out-of-range flat indices are skipped. Returns NULL on error.
 * @param sparse (SparseCOOData*)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* sparse_to_dense(SparseCOOData* sparse, const TensorConfig* config) {
    if (!sparse) {
        LOG_ERROR("sparse_to_dense: NULL input");
        return NULL;
    }
    if (sparse->nnz > 0 && num_wants_grad(sparse->values))
        return coo_to_dense_lazy(sparse, config);

    Tensor* output = tensor_zeros(sparse->dense_shape, sparse->dense_ndim, config);
    if (!output) {
        LOG_ERROR("sparse_to_dense: failed to create output tensor");
        return NULL;
    }

    if (sparse->nnz == 0) {
        return output;
    }

    tensor_ensure_executed(sparse->indices);
    tensor_ensure_executed(sparse->values);
    tensor_ensure_executed(output);

    int32_t* idx_data = (int32_t*)sparse->indices->data;
    void* val_data    = sparse->values->data;
    void* out_data    = output->data;

    if (!idx_data || !val_data || !out_data) {
        LOG_ERROR("sparse_to_dense: NULL data pointers");
        tensor_free(output);
        return NULL;
    }

    int ndim = sparse->dense_ndim;

    for (int i = 0; i < sparse->nnz; i++) {
        size_t flat   = 0;
        size_t stride = 1;
        bool in_range = true;
        for (int d = ndim - 1; d >= 0; d--) {
            int32_t c = idx_data[(size_t)i * ndim + d];
            if (c < 0 || c >= sparse->dense_shape[d]) {
                in_range = false;
                break;
            }
            flat += (size_t)c * stride;
            stride *= (size_t)sparse->dense_shape[d];
        }

        if (in_range) {
            double v = cml_load_f64(out_data, flat, output->dtype) +
                       cml_load_f64(val_data, (size_t)i, sparse->values->dtype);
            cml_store_f64(out_data, flat, output->dtype, v);
        }
    }

    return output;
}

/**
 * Extract one column of the [nnz, 2] coordinates as an eager 1-D INT32 tensor.
 * @param sparse (SparseCOOData*)
 * @param column (int)
 * @return (Tensor*)
 */
static Tensor* spmm_split_coords(SparseCOOData* sparse, int column) {
    int shape[]      = {sparse->nnz};
    TensorConfig cfg = (TensorConfig){.dtype      = DTYPE_INT32,
                                      .device     = sparse->indices->device,
                                      .has_dtype  = true,
                                      .has_device = true};
    Tensor* out      = tensor_empty(shape, 1, &cfg);
    if (!out)
        return NULL;
    if (sparse->nnz > 0) {
        tensor_ensure_executed(sparse->indices);
        const int32_t* idx_data = (const int32_t*)sparse->indices->data;
        int32_t* out_data       = (int32_t*)out->data;
        for (int i = 0; i < sparse->nnz; i++)
            out_data[i] = idx_data[i * 2 + column];
    }
    return out;
}

/**
 * Sparse-dense matmul [M,K] COO x [K,N] dense, recording an SPMM node when grad is required.
 * @param sparse (SparseCOOData*)
 * @param dense (Tensor*)
 * @return (Tensor*)
 */
Tensor* sparse_matmul(SparseCOOData* sparse, Tensor* dense) {
    if (!sparse || !dense) {
        LOG_ERROR("sparse_matmul: NULL argument");
        return NULL;
    }

    if (sparse->dense_ndim != 2) {
        LOG_ERROR("sparse_matmul: sparse tensor must be 2D, got %dD", sparse->dense_ndim);
        return NULL;
    }

    tensor_ensure_executed(dense);

    if (dense->ndim != 2) {
        LOG_ERROR("sparse_matmul: dense tensor must be 2D, got %dD", dense->ndim);
        return NULL;
    }

    if (dense->dtype != DTYPE_FLOAT32 || !sparse->values ||
        sparse->values->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("sparse_matmul: only float32 values and dense operands are supported");
        return NULL;
    }

    int M = sparse->dense_shape[0];
    int K = sparse->dense_shape[1];
    int N = dense->shape[1];

    if (K != dense->shape[0]) {
        LOG_ERROR("sparse_matmul: dimension mismatch - sparse cols (%d) != dense rows (%d)", K,
                  dense->shape[0]);
        return NULL;
    }

    int out_shape[]     = {M, N};
    TensorConfig config = (TensorConfig){
        .dtype = dense->dtype, .device = dense->device, .has_dtype = true, .has_device = true};

    bool any_grad  = dense->requires_grad || (sparse->values && sparse->values->requires_grad);
    Tensor* output = NULL;
    if (any_grad) {
        output = tensor_empty(out_shape, 2, &config);
        if (output) {
            if (tensor_ensure_executed(output) != 0) {
                tensor_free(output);
                output = NULL;
            } else {
                memset(output->data, 0, output->numel * sizeof(float));
                output->requires_grad = true;
            }
        }
    } else {
        output = tensor_zeros(out_shape, 2, &config);
    }
    if (!output) {
        LOG_ERROR("sparse_matmul: failed to create output tensor");
        return NULL;
    }

    tensor_ensure_executed(sparse->indices);
    tensor_ensure_executed(sparse->values);
    tensor_ensure_executed(dense);
    if (!output->data) {
        tensor_ensure_executed(output);
    }

    if (any_grad) {
        bool coords_valid = true;
        if (sparse->nnz > 0) {
            const int32_t* idx_data = (const int32_t*)sparse->indices->data;
            for (int i = 0; i < sparse->nnz && coords_valid; i++) {
                int row      = idx_data[i * 2 + 0];
                int col      = idx_data[i * 2 + 1];
                coords_valid = row >= 0 && row < M && col >= 0 && col < K;
            }
        }
        Tensor* rows  = NULL;
        Tensor* cols  = NULL;
        CMLGraph_t ir = NULL;
        bool attached = false;
        if (coords_valid)
            rows = spmm_split_coords(sparse, 0);
        if (rows)
            cols = spmm_split_coords(sparse, 1);
        if (cols)
            ir = cml_ir_get_or_create_context();
        if (ir) {
            SpMMParams* params = cml_malloc(sizeof(SpMMParams));
            if (params) {
                params->M        = M;
                params->K        = K;
                Tensor* inputs[] = {sparse->indices, sparse->values, dense, rows, cols};
                if (cml_ir_add_uop(ir, UOP_SPMM, inputs, 5, params) == 0) {
                    struct IRNode* node = cml_ir_get_tail(ir);
                    if (node) {
                        cml_ir_set_output_shape(node, tensor_shape_copy(out_shape, 2), 2);
                        node->output_dtype        = dense->dtype;
                        node->output_device       = dense->device;
                        node->requires_grad       = true;
                        node->needs_input_grad[1] = sparse->values->requires_grad;
                        node->needs_input_grad[2] = dense->requires_grad;
                        output->ir_node           = node;
                        output->ir_context        = ir;
                        node->output              = output;
                        node->is_executed         = true;
                        output->is_executed       = true;
                        attached                  = true;
                    }
                }
            }
        }
        if (!attached) {
            LOG_WARNING("sparse_matmul: could not record SPMM node - "
                        "output will not be differentiable");
            output->requires_grad = false;
        }
        tensor_free(rows);
        tensor_free(cols);
    }

    if (sparse->nnz == 0) {
        return output;
    }

    int32_t* idx_data = (int32_t*)sparse->indices->data;
    float* val_data   = (float*)sparse->values->data;
    float* dense_data = (float*)dense->data;
    float* out_data   = (float*)output->data;

    if (!idx_data || !val_data || !dense_data || !out_data) {
        LOG_ERROR("sparse_matmul: NULL data pointers");
        tensor_free(output);
        return NULL;
    }

    size_t ds0 = dense->strides ? dense->strides[0] : (size_t)N;
    size_t ds1 = dense->strides ? dense->strides[1] : 1;
    dense_data += dense->storage_offset;

    for (int i = 0; i < sparse->nnz; i++) {
        int row = idx_data[i * 2 + 0];
        int col = idx_data[i * 2 + 1];
        float v = val_data[i];

        if (row < 0 || row >= M || col < 0 || col >= K)
            continue;

        for (int n = 0; n < N; n++) {
            out_data[(size_t)row * N + n] += v * dense_data[(size_t)col * ds0 + (size_t)n * ds1];
        }
    }

    LOG_DEBUG("sparse_matmul: [%d,%d] sparse x [%d,%d] dense -> [%d,%d]", M, K, K, N, M, N);
    return output;
}

/**
 * Merge duplicate coordinates and sort entries via a dense round-trip, returning
 * a new coalesced sparse tensor. Returns NULL on error.
 * @param sparse (SparseCOOData*)
 * @return (SparseCOOData*)
 */
SparseCOOData* sparse_coalesce(SparseCOOData* sparse) {
    if (!sparse) {
        LOG_ERROR("sparse_coalesce: NULL input");
        return NULL;
    }

    LOG_DEBUG("sparse_coalesce: coalescing %d entries", sparse->nnz);

    TensorConfig config = (TensorConfig){
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    Tensor* dense_tmp = sparse_to_dense(sparse, &config);
    if (!dense_tmp) {
        LOG_ERROR("sparse_coalesce: failed to convert to dense");
        return NULL;
    }

    SparseCOOData* coalesced = sparse_from_dense(dense_tmp);
    tensor_free(dense_tmp);

    if (!coalesced) {
        LOG_ERROR("sparse_coalesce: failed to convert back to sparse");
        return NULL;
    }

    LOG_DEBUG("sparse_coalesce: %d entries -> %d unique entries", sparse->nnz, coalesced->nnz);
    return coalesced;
}

/**
 * Free a sparse tensor: its owned indices/values tensors and the dense_shape array.
 * @param sparse (SparseCOOData*)
 * @return (void)
 */
void sparse_free(SparseCOOData* sparse) {
    if (!sparse)
        return;

    if (sparse->indices) {
        tensor_free(sparse->indices);
        sparse->indices = NULL;
    }

    if (sparse->values) {
        tensor_free(sparse->values);
        sparse->values = NULL;
    }

    if (sparse->dense_shape) {
        cml_free(sparse->dense_shape);
        sparse->dense_shape = NULL;
    }

    cml_free(sparse);
}
