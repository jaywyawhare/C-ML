#define _POSIX_C_SOURCE 200809L
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <unistd.h>
#include "tensor/tensor.h"
#include "tensor/numeric_internal.h"
#include "ops/simd_utils.h"
#include "tensor/dtype_access.h"
#include "tensor/realize.h"
#include "core/serialization.h"
#include "ops/ir/ir.h"
#include "ops/ir/execution.h"
#include "ops/ir/internal.h"
#include "ops/ir/cpu_lazy_materialize.h"
#include "ops/ir/graph_cache.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "core/training_metrics.h"
#include "core/cml_flags.h"
#include "backend/device.h"
#include "backend/threadpool.h"
#include "core/error_stack.h"
#include "core/config.h"
#include "core/threefry.h"
#include "autograd/autograd.h"

static _Atomic uint64_t g_tensor_uid_next = 1;

/**
 * Stable first-use sequence id of a tensor, assigned on first call.
 * @param t (Tensor*)
 * @return (uint64_t)
 */
uint64_t cml_tensor_uid(Tensor* t) {
    if (!t->uid)
        t->uid = g_tensor_uid_next++;
    return t->uid;
}

static _Thread_local int g_result_loans = 0;

/**
 * Set whether the references this thread gets on op results are lent to the graph.
 * @param count (int) - 0 or 1
 * @return (int) - the previous count
 */
int tensor_lend_results(int count) {
    int prev       = g_result_loans;
    g_result_loans = count;
    return prev;
}

/**
 * Allocate a zeroed Tensor struct stamped with its creation-order uid.
 * @return (Tensor*)
 */
Tensor* tensor_struct_new(void) {
    Tensor* t = cml_calloc(1, sizeof(Tensor));
    if (t) {
        t->uid       = g_tensor_uid_next++;
        t->lent_refs = g_result_loans;
    }
    return t;
}

/**
 * Resolve a config to a dtype and device, using defaults when it is NULL.
 * @param config (const TensorConfig*)
 * @param dtype (DType*)
 * @param device (DeviceType*)
 * @return (void)
 */
static void resolve_config(const TensorConfig* config, DType* dtype, DeviceType* device) {
    if (!config) {
        *dtype  = DTYPE_FLOAT32;
        *device = device_get_default();
        return;
    }

    *dtype = config->dtype;
    if (config->device == DEVICE_AUTO) {
        *device = device_get_best_available();
    } else {
        *device = config->device;
    }
}

/**
 * Create a contiguous tensor with its own uninitialized buffer; NULL on failure.
 * @param dtype (DType)
 * @param device (DeviceType)
 * @param ndim (int)
 * @param shape (const int*)
 * @param requires_grad (bool)
 * @return (Tensor*)
 */
Tensor* tensor_create(DType dtype, DeviceType device, int ndim, const int* shape,
                      bool requires_grad) {
    if (!shape || ndim < 0)
        return NULL;

    size_t numel      = 0;
    size_t total_size = 0;
    if (!tensor_numel_checked(shape, ndim, &numel) ||
        !tensor_nbytes_checked(numel, dtype, &total_size))
        return NULL;

    Tensor* t = tensor_struct_new();
    if (!t)
        return NULL;

    t->dtype  = dtype;
    t->device = device;
    t->ndim   = ndim;
    t->shape  = (int*)cml_malloc(ndim * sizeof(int));
    if (!t->shape) {
        cml_free(t);
        return NULL;
    }
    memcpy(t->shape, shape, ndim * sizeof(int));

    t->data = cml_malloc(total_size);
    if (!t->data) {
        cml_free(t->shape);
        cml_free(t);
        return NULL;
    }

    t->requires_grad = requires_grad;
    t->is_executed   = true;
    t->ref_count     = 1;
    t->strides       = compute_contiguous_strides(t->shape, ndim);
    if (!t->strides && ndim > 0) {
        cml_free(t->data);
        cml_free(t->shape);
        cml_free(t);
        return NULL;
    }
    t->is_contiguous = true;
    t->owns_data     = true;

    t->numel = numel;

    return t;
}

/**
 * Lazy zero-filled tensor of `shape` (via a fill uop). NULL on bad args.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_zeros(int* shape, int ndim, const TensorConfig* config) {
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    if (!shape || ndim <= 0)
        return NULL;
    return uop_fill_ex(shape, ndim, 0.0f, dtype, device);
}

/**
 * Lazy one-filled tensor of `shape` (via a fill uop). NULL on bad args.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_ones(int* shape, int ndim, const TensorConfig* config) {
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    if (!shape || ndim <= 0)
        return NULL;
    return uop_fill_ex(shape, ndim, 1.0f, dtype, device);
}

/**
 * Lazy tensor of `shape` filled with `value` (via a fill uop). NULL on bad args.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @param value (float)
 * @return (Tensor*)
 */
Tensor* tensor_full(int* shape, int ndim, const TensorConfig* config, float value) {
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    if (!shape || ndim <= 0)
        return NULL;
    return uop_fill_ex(shape, ndim, value, dtype, device);
}

static int tensor_refresh_shape_from_node(Tensor* t, struct IRNode* node);

/**
 * Realize `t` and return its data, storing the executor's result in *rc.
 * @param t Tensor* tensor to realize
 * @param rc int* receives 0 or the first execution error
 * @return void* data pointer, or NULL when execution fails or produced no data
 */
static void* tensor_data_ptr_rc(Tensor* t, int* rc) {
    *rc = 0;
    if (!t)
        return NULL;

    if (!t->data && t->quant_data && t->numel > 0) {
        *rc = -1;
        CML_ERR_NULL("tensor is stored quantized; only matmul reads it");
    }
    if (!t->ir_node && t->ir_context && !t->data && t->numel > 0) {
        *rc = -1;
        CML_ERR_NULL(
            "tensor was fused into its consumer; tensor_pin it before execution to read it");
    }
    if (!t->ir_node || !t->ir_context) {
        return t->data;
    }

    if (!t->is_executed) {
        int ret          = cml_ir_execute_up_to(t->ir_context, t->ir_node);
        struct IRNode* m = t->ir_node;
        if (m && m->exec_failed)
            ret = -1;
        else if (ret != 0 && m && m->is_executed && (t->data || t->numel == 0))
            ret = 0;
        *rc = ret;
        if (ret == 0) {
            t->is_executed = true;

            struct IRNode* n = t->ir_node;
            if (n && n->output_shape && n->output_ndim > 0 &&
                (n->output_ndim != t->ndim || !t->shape ||
                 memcmp(t->shape, n->output_shape, (size_t)n->output_ndim * sizeof(int)) != 0)) {
                if (tensor_refresh_shape_from_node(t, n) != 0) {
                    t->is_executed = false;
                    cml_ir_unsettle(t->ir_context);
                    *rc = -1;
                    return NULL;
                }
                t->is_contiguous  = true;
                t->storage_offset = 0;
            }

            if (!t->data && t->numel > 0) {
                t->is_executed = false;
                cml_ir_unsettle(t->ir_context);
                *rc = -1;
                CML_ERR_NULL("execution completed without producing the tensor's data");
            }
        } else {
            return NULL;
        }
    }

    return t->data;
}

/**
 * Return a tensor's data pointer, executing it first if lazy; NULL if execution fails.
 * @param t (Tensor*)
 * @return (void*)
 */
void* tensor_data_ptr(Tensor* t) {
    int rc;
    void* data = tensor_data_ptr_rc(t, &rc);
    if (!data || (!t->write_tracked && !t->storage))
        return data;
    if (tensor_before_write(t) != 0)
        return NULL;
    if (t->storage)
        t->storage->escaped = true;
    t->write_tracked = false;
    return t->data;
}

/**
 * Size in bytes of one element of `dtype` (defaults to float size if unknown).
 * @param dtype (DType)
 * @return (size_t)
 */
size_t cml_dtype_size(DType dtype) {
    switch (dtype) {
    case DTYPE_FLOAT32:
        return sizeof(float);
    case DTYPE_FLOAT64:
        return sizeof(double);
    case DTYPE_INT32:
        return sizeof(int32_t);
    case DTYPE_INT64:
        return sizeof(int64_t);
    case DTYPE_BOOL:
        return sizeof(uint8_t);
    case DTYPE_FLOAT16:
    case DTYPE_BFLOAT16:
        return 2;
    case DTYPE_INT8:
    case DTYPE_UINT8:
        return 1;
    case DTYPE_INT16:
    case DTYPE_UINT16:
        return sizeof(int16_t);
    case DTYPE_UINT32:
        return sizeof(uint32_t);
    case DTYPE_UINT64:
        return sizeof(uint64_t);
    case DTYPE_FLOAT8_E4M3:
    case DTYPE_FLOAT8_E5M2:
    case DTYPE_FLOAT8_E4M3_FNUZ:
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return 1;
    case DTYPE_COMPLEX64:
        return 2 * sizeof(float);
    case DTYPE_COMPLEX128:
        return 2 * sizeof(double);
    default:
        return sizeof(float);
    }
}

/**
 * Return a dtype's name, such as "float32", or "unknown".
 * @param dtype (DType)
 * @return (const char*)
 */
const char* cml_dtype_to_string(DType dtype) {
    switch (dtype) {
    case DTYPE_FLOAT32:
        return "float32";
    case DTYPE_FLOAT64:
        return "float64";
    case DTYPE_FLOAT16:
        return "float16";
    case DTYPE_BFLOAT16:
        return "bfloat16";
    case DTYPE_INT8:
        return "int8";
    case DTYPE_INT16:
        return "int16";
    case DTYPE_INT32:
        return "int32";
    case DTYPE_INT64:
        return "int64";
    case DTYPE_UINT8:
        return "uint8";
    case DTYPE_UINT16:
        return "uint16";
    case DTYPE_UINT32:
        return "uint32";
    case DTYPE_UINT64:
        return "uint64";
    case DTYPE_BOOL:
        return "bool";
    case DTYPE_FLOAT8_E4M3:
        return "float8_e4m3";
    case DTYPE_FLOAT8_E5M2:
        return "float8_e5m2";
    case DTYPE_FLOAT8_E4M3_FNUZ:
        return "float8_e4m3fnuz";
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return "float8_e5m2fnuz";
    case DTYPE_COMPLEX64:
        return "complex64";
    case DTYPE_COMPLEX128:
        return "complex128";
    default:
        return "unknown";
    }
}

/**
 * True for the unsigned integer dtypes.
 * @param d (DType)
 * @return (bool)
 */
static bool dtype_is_unsigned(DType d) {
    return d == DTYPE_UINT8 || d == DTYPE_UINT16 || d == DTYPE_UINT32 || d == DTYPE_UINT64;
}

/**
 * Signed integer dtype of the given byte width.
 * @param bytes (size_t)
 * @return (DType)
 */
static DType dtype_signed_of_size(size_t bytes) {
    return bytes <= 1   ? DTYPE_INT8
           : bytes == 2 ? DTYPE_INT16
           : bytes == 4 ? DTYPE_INT32
                        : DTYPE_INT64;
}

/**
 * Return the smallest dtype that can hold values of both dtypes.
 * @param dtype1 (DType)
 * @param dtype2 (DType)
 * @return (DType)
 */
DType cml_promote_dtype(DType dtype1, DType dtype2) {
    if (dtype1 == dtype2 || dtype2 == DTYPE_BOOL)
        return dtype1;
    if (dtype1 == DTYPE_BOOL)
        return dtype2;

    bool c1 = cml_dtype_is_complex(dtype1), c2 = cml_dtype_is_complex(dtype2);
    if (c1 || c2) {
        bool wide = dtype1 == DTYPE_COMPLEX128 || dtype2 == DTYPE_COMPLEX128 ||
                    dtype1 == DTYPE_FLOAT64 || dtype2 == DTYPE_FLOAT64;
        return wide ? DTYPE_COMPLEX128 : DTYPE_COMPLEX64;
    }

    bool f1 = cml_dtype_is_float(dtype1), f2 = cml_dtype_is_float(dtype2);
    if (f1 != f2)
        return f1 ? dtype1 : dtype2;
    size_t s1 = cml_dtype_size(dtype1), s2 = cml_dtype_size(dtype2);
    if (f1) {
        if (s1 != s2)
            return s1 > s2 ? dtype1 : dtype2;
        return s1 == 1 ? DTYPE_FLOAT16 : DTYPE_FLOAT32;
    }

    bool u1 = dtype_is_unsigned(dtype1), u2 = dtype_is_unsigned(dtype2);
    if (u1 == u2)
        return s1 >= s2 ? dtype1 : dtype2;
    size_t su = u1 ? s1 : s2, ss = u1 ? s2 : s1;
    if (ss > su)
        return u1 ? dtype2 : dtype1;
    return su >= 8 ? DTYPE_FLOAT64 : dtype_signed_of_size(su * 2);
}

/**
 * Compute the element count of a shape; returns false on a bad shape or overflow.
 * @param shape (const int*)
 * @param ndim (int)
 * @param out (size_t*) - receives the count
 * @return (bool)
 */
bool tensor_numel_checked(const int* shape, int ndim, size_t* out) {
    if (!out || ndim < 0 || (!shape && ndim > 0))
        return false;
    if (ndim > CML_MAX_NDIM) {
        LOG_ERROR("Rank %d exceeds the supported maximum of %d", ndim, CML_MAX_NDIM);
        return false;
    }
    size_t numel = 1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0)
            return false;
        if (shape[i] == 0) {
            *out = 0;
            return true;
        }
        if ((size_t)shape[i] > SIZE_MAX / numel)
            return false;
        numel *= (size_t)shape[i];
    }
    *out = numel;
    return true;
}

/**
 * Element count of `shape`; 0 when the shape is invalid or its product overflows.
 * @param shape (int*)
 * @param ndim (int)
 * @return (size_t)
 */
size_t tensor_numel(int* shape, int ndim) {
    size_t numel = 0;
    return tensor_numel_checked(shape, ndim, &numel) ? numel : 0;
}

/**
 * Return n such that out[i] = in[i % n] broadcasts the input shape, or 0 if none does.
 * @param in_shape (const int*)
 * @param in_ndim (int)
 * @param out_shape (const int*)
 * @param out_ndim (int)
 * @return (size_t)
 */
size_t tensor_trailing_bcast_numel(const int* in_shape, int in_ndim, const int* out_shape,
                                   int out_ndim) {
    if (!in_shape || !out_shape || in_ndim <= 0 || in_ndim > out_ndim)
        return 0;
    size_t n = 1;
    int d    = 1;
    for (; d <= in_ndim && in_shape[in_ndim - d] == out_shape[out_ndim - d]; d++)
        n *= (size_t)out_shape[out_ndim - d];
    for (; d <= in_ndim; d++)
        if (in_shape[in_ndim - d] != 1)
            return 0;
    return n;
}

/**
 * Compute the byte size of numel elements; returns false on an unknown dtype or overflow.
 * @param numel (size_t)
 * @param dtype (DType)
 * @param out (size_t*) - receives the size
 * @return (bool)
 */
bool tensor_nbytes_checked(size_t numel, DType dtype, size_t* out) {
    size_t elem_size = cml_dtype_size(dtype);
    if (elem_size == 0 || numel > SIZE_MAX / elem_size)
        return false;
    *out = numel * elem_size;
    return true;
}

/**
 * Return a new array of row-major strides for a shape; the caller frees it.
 * @param shape (int*)
 * @param ndim (int)
 * @return (size_t*)
 */
size_t* compute_contiguous_strides(int* shape, int ndim) {
    if (!shape || ndim < 0)
        return NULL;

    if (ndim == 0) {
        return (size_t*)cml_malloc(sizeof(size_t));
    }

    size_t* strides = (size_t*)cml_malloc((size_t)ndim * sizeof(size_t));
    if (!strides) {
        CML_ERR_NULL("Failed to allocate memory for strides");
    }

    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * (size_t)shape[i + 1];
    }

    return strides;
}

/**
 * True if `strides` describe a dense row-major layout for `shape`.
 * @param shape (int*)
 * @param strides (size_t*)
 * @param ndim (int)
 * @return (bool)
 */
bool tensor_check_is_contiguous(int* shape, size_t* strides, int ndim) {
    if (!shape || !strides || ndim <= 0)
        return false;

    size_t expected_stride = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        if (strides[i] != expected_stride)
            return false;
        expected_stride *= (size_t)shape[i];
    }

    return true;
}

/**
 * Return the number of elements the storage needs for a shape and strides; 0 on bad args.
 * @param shape (int*)
 * @param strides (size_t*)
 * @param ndim (int)
 * @return (size_t)
 */
size_t tensor_compute_storage_size(int* shape, size_t* strides, int ndim) {
    if (!shape || !strides || ndim <= 0)
        return 0;

    size_t max_offset = 0;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] > 1) {
            max_offset += (size_t)(shape[i] - 1) * strides[i];
        }
    }

    return max_offset + 1;
}

/**
 * Allocate a copy of a shape array (handles the 0-dim case). Caller frees it.
 * @param shape (int*)
 * @param ndim (int)
 * @return (int*)
 */
int* tensor_shape_copy(int* shape, int ndim) {
    int* new_shape = (int*)cml_malloc((size_t)ndim * sizeof(int));
    if (!new_shape) {
        CML_ERR_NULL("Failed to allocate memory for tensor shape copy");
    }
    if (shape && ndim > 0)
        memcpy(new_shape, shape, (size_t)ndim * sizeof(int));
    return new_shape;
}

size_t tensor_flat_offset(const Tensor* t, size_t idx) {
    size_t offset = t->storage_offset;
    if (t->is_contiguous)
        return offset + idx;

    size_t temp = idx;
    for (int d = t->ndim - 1; d >= 0; d--) {
        size_t coord = temp % (size_t)t->shape[d];
        temp /= (size_t)t->shape[d];
        offset += coord * t->strides[d];
    }
    return offset;
}

/**
 * Print one nested level of a tensor numpy-style, eliding long dimensions.
 * @param t Tensor* tensor being printed
 * @param dim int current dimension
 * @param flat size_t flat logical index of this slice
 * @param stride const size_t* row-major logical strides
 * @return void
 */
static void tensor_print_level(Tensor* t, int dim, size_t flat, const size_t* stride) {
    int n = t->shape[dim];
    printf("[");
    for (int i = 0; i < n; i++) {
        if (n > 6 && i == 3) {
            printf(dim == t->ndim - 1 ? "..., " : "...,\n%*s", dim == t->ndim - 1 ? 0 : dim + 1,
                   "");
            i = n - 3;
        }
        size_t at = flat + (size_t)i * stride[dim];
        if (dim == t->ndim - 1) {
            double v = cml_load_f64(t->data, tensor_flat_offset(t, at), t->dtype);
            if (cml_dtype_is_int(t->dtype))
                printf("%lld", (long long)v);
            else
                printf("%.6g", v);
        } else {
            tensor_print_level(t, dim + 1, at, stride);
        }
        if (i < n - 1)
            printf(dim == t->ndim - 1 ? ", " : ",\n%*s", dim == t->ndim - 1 ? 0 : dim + 1, "");
    }
    printf("]");
}

/**
 * Print a tensor's metadata, values and summary statistics to stdout.
 * @param t Tensor* tensor to print (realized first)
 * @return void
 */
void tensor_print(Tensor* t) {
    if (!t) {
        printf("tensor(NULL)\n");
        return;
    }
    if (tensor_ensure_executed(t) != 0 || !t->data) {
        printf("tensor(<unrealized>)\n");
        return;
    }
    printf("tensor(shape=[");
    for (int d = 0; d < t->ndim; d++)
        printf(d ? ", %d" : "%d", t->shape[d]);
    printf("], dtype=%s, device=%s%s)\n", cml_dtype_to_string(t->dtype), device_get_name(t->device),
           t->requires_grad ? ", requires_grad" : "");
    if (cml_dtype_is_complex(t->dtype)) {
        printf("<complex values not printed>\n");
        return;
    }
    if (t->ndim == 0) {
        printf("%.6g\n", cml_load_f64(t->data, tensor_flat_offset(t, 0), t->dtype));
        return;
    }
    size_t stride[CML_MAX_NDIM];
    stride[t->ndim - 1] = 1;
    for (int d = t->ndim - 2; d >= 0; d--)
        stride[d] = stride[d + 1] * (size_t)t->shape[d + 1];
    if (t->numel > 0)
        tensor_print_level(t, 0, 0, stride);
    else
        printf("[]");
    printf("\n");
    if (!cml_dtype_is_float(t->dtype) || t->numel == 0)
        return;
    double lo = INFINITY, hi = -INFINITY, sum = 0.0;
    size_t nans = 0, finite = 0;
    for (size_t i = 0; i < t->numel; i++) {
        double v = cml_load_f64(t->data, tensor_flat_offset(t, i), t->dtype);
        if (isnan(v)) {
            nans++;
            continue;
        }
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
        if (isfinite(v)) {
            sum += v;
            finite++;
        }
    }
    printf("min=%.6g max=%.6g mean=%.6g nan=%zu\n", lo, hi, finite ? sum / (double)finite : NAN,
           nans);
}

/**
 * Read element idx in logical order as a float; 0 if it is out of range or has no data.
 * @param t (Tensor*)
 * @param idx (size_t)
 * @return (float)
 */
float tensor_get_float(Tensor* t, size_t idx) {
    if (t && !t->is_executed && tensor_ensure_executed(t) != 0)
        return 0.0f;
    if (t && cml_flag_enabled(CML_FLAG_CHECK_OOB) && idx >= t->numel)
        LOG_ERROR("CHECK_OOB: tensor_get_float index %zu out of bounds (numel=%zu)", idx, t->numel);
    if (!t || !t->data || idx >= t->numel)
        return 0.0f;

    size_t offset = tensor_flat_offset(t, idx);

    switch (t->dtype) {
    case DTYPE_FLOAT32:
        return ((float*)t->data)[offset];
    case DTYPE_FLOAT64:
        return (float)((double*)t->data)[offset];
    case DTYPE_INT32:
        return (float)((int32_t*)t->data)[offset];
    case DTYPE_INT64:
        return (float)((int64_t*)t->data)[offset];
    case DTYPE_BOOL:
        return (float)((uint8_t*)t->data)[offset];
    case DTYPE_FLOAT16:
        return fp16_to_float(((uint16_t*)t->data)[offset]);
    case DTYPE_BFLOAT16:
        return bf16_to_float(((uint16_t*)t->data)[offset]);
    case DTYPE_INT8:
        return (float)((int8_t*)t->data)[offset];
    case DTYPE_UINT8:
        return (float)((uint8_t*)t->data)[offset];
    case DTYPE_INT16:
        return (float)((int16_t*)t->data)[offset];
    case DTYPE_UINT16:
        return (float)((uint16_t*)t->data)[offset];
    case DTYPE_UINT32:
        return (float)((uint32_t*)t->data)[offset];
    case DTYPE_UINT64:
        return (float)((uint64_t*)t->data)[offset];
    case DTYPE_FLOAT8_E4M3:
        return fp8_e4m3_to_float(((uint8_t*)t->data)[offset]);
    case DTYPE_FLOAT8_E5M2:
        return fp8_e5m2_to_float(((uint8_t*)t->data)[offset]);
    case DTYPE_FLOAT8_E4M3_FNUZ:
        return fp8e4m3fnuz_to_float(((uint8_t*)t->data)[offset]);
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return fp8e5m2fnuz_to_float(((uint8_t*)t->data)[offset]);
    case DTYPE_COMPLEX64:
        return ((float*)t->data)[2 * offset];
    case DTYPE_COMPLEX128:
        return (float)((double*)t->data)[2 * offset];
    default:
        return 0.0f;
    }
}

/**
 * Write value to element idx in logical order; does nothing if it is out of range.
 * @param t (Tensor*)
 * @param idx (size_t)
 * @param value (float)
 * @return (void)
 */
void tensor_set_float(Tensor* t, size_t idx, float value) {
    if (t && cml_flag_enabled(CML_FLAG_CHECK_OOB) && idx >= t->numel)
        LOG_ERROR("CHECK_OOB: tensor_set_float index %zu out of bounds (numel=%zu)", idx, t->numel);
    if (!t || idx >= t->numel)
        return;
    if (!t->is_executed && tensor_ensure_executed(t) != 0)
        return;
    if (!t->data || tensor_before_write(t) != 0)
        return;

    size_t offset = tensor_flat_offset(t, idx);

    switch (t->dtype) {
    case DTYPE_FLOAT32:
        ((float*)t->data)[offset] = value;
        break;
    case DTYPE_FLOAT64:
        ((double*)t->data)[offset] = (double)value;
        break;
    case DTYPE_INT32:
        ((int32_t*)t->data)[offset] = (int32_t)value;
        break;
    case DTYPE_INT64:
        ((int64_t*)t->data)[offset] = (int64_t)value;
        break;
    case DTYPE_BOOL:
        ((uint8_t*)t->data)[offset] = (uint8_t)(fabsf(value) > 1e-9f);
        break;
    case DTYPE_FLOAT16:
        ((uint16_t*)t->data)[offset] = float_to_fp16(value);
        break;
    case DTYPE_BFLOAT16:
        ((uint16_t*)t->data)[offset] = float_to_bf16(value);
        break;
    case DTYPE_INT8:
        ((int8_t*)t->data)[offset] = (int8_t)value;
        break;
    case DTYPE_UINT8:
        ((uint8_t*)t->data)[offset] = (uint8_t)value;
        break;
    case DTYPE_INT16:
        ((int16_t*)t->data)[offset] = (int16_t)value;
        break;
    case DTYPE_UINT16:
        ((uint16_t*)t->data)[offset] = (uint16_t)value;
        break;
    case DTYPE_UINT32:
        ((uint32_t*)t->data)[offset] = (uint32_t)value;
        break;
    case DTYPE_UINT64:
        ((uint64_t*)t->data)[offset] = (uint64_t)value;
        break;
    case DTYPE_FLOAT8_E4M3:
        ((uint8_t*)t->data)[offset] = float_to_fp8_e4m3(value);
        break;
    case DTYPE_FLOAT8_E5M2:
        ((uint8_t*)t->data)[offset] = float_to_fp8_e5m2(value);
        break;
    case DTYPE_FLOAT8_E4M3_FNUZ:
        ((uint8_t*)t->data)[offset] = float_to_fp8e4m3fnuz(value);
        break;
    case DTYPE_FLOAT8_E5M2_FNUZ:
        ((uint8_t*)t->data)[offset] = float_to_fp8e5m2fnuz(value);
        break;
    case DTYPE_COMPLEX64:
        ((float*)t->data)[2 * offset] = value;
        break;
    case DTYPE_COMPLEX128:
        ((double*)t->data)[2 * offset] = (double)value;
        break;
    }
}

/** @brief Ready t for a write to [first, first + count); -1 on failure. */
static int tensor_prepare_range(Tensor* t, size_t first, size_t count) {
    if (!t || first > t->numel || count > t->numel - first)
        return -1;
    if (!t->is_executed && tensor_ensure_executed(t) != 0)
        return -1;
    return !count || (t->data && tensor_before_write(t) == 0) ? 0 : -1;
}

/** @brief Fill [first, first + count) with value as tensor_set_float would; -1 on failure. */
int tensor_fill_range(Tensor* t, size_t first, size_t count, float value) {
    if (tensor_prepare_range(t, first, count) != 0)
        return -1;
    if (count == 0)
        return 0;

    if (t->dtype == DTYPE_COMPLEX64 || t->dtype == DTYPE_COMPLEX128) {
        for (size_t k = 0; k < count; k++)
            tensor_set_float(t, first + k, value);
        return 0;
    }

    tensor_set_float(t, first, value);
    size_t esz = cml_dtype_size(t->dtype);
    char* head = (char*)t->data + tensor_flat_offset(t, first) * esz;
    if (t->is_contiguous) {
        for (size_t done = 1; done < count; done *= 2)
            memcpy(head + done * esz, head, (done < count - done ? done : count - done) * esz);
    } else {
        for (size_t k = 1; k < count; k++)
            memcpy((char*)t->data + tensor_flat_offset(t, first + k) * esz, head, esz);
    }
    return 0;
}

/** @brief Copy src, cast to t's dtype, to t's logical elements from first on; -1 on failure. */
int tensor_copy_range(Tensor* t, size_t first, Tensor* src) {
    if (!src || (!src->is_executed && tensor_ensure_executed(src) != 0))
        return -1;
    size_t count = src->numel;
    if (tensor_prepare_range(t, first, count) != 0)
        return -1;
    if (count == 0)
        return 0;
    if (!src->data)
        return -1;

    if (t->dtype != src->dtype && !(cml_dtype_direct(t->dtype) && cml_dtype_direct(src->dtype))) {
        for (size_t k = 0; k < count; k++)
            tensor_set_float(t, first + k, tensor_get_float(src, k));
        return 0;
    }

    Tensor* dense = src->is_contiguous ? src : tensor_clone(src);
    if (!dense)
        return -1;
    size_t esz = cml_dtype_size(t->dtype);
    const char* from =
        (const char*)dense->data + dense->storage_offset * cml_dtype_size(src->dtype);
    char* converted = NULL;
    int rc          = 0;
    if (t->dtype != src->dtype) {
        converted = cml_malloc(count * esz);
        rc        = converted ? cml_cast_buffer(from, src->dtype, converted, t->dtype, count) : -1;
        from      = converted;
    }
    if (rc == 0 && t->is_contiguous) {
        memmove((char*)t->data + (t->storage_offset + first) * esz, from, count * esz);
    } else if (rc == 0) {
        for (size_t k = 0; k < count; k++)
            memcpy((char*)t->data + tensor_flat_offset(t, first + k) * esz, from + k * esz, esz);
    }
    cml_free(converted);
    if (dense != src)
        tensor_free(dense);
    return rc;
}

/**
 * Set a tensor's shape and strides from its IR node's output shape; returns -1 on failure.
 * @param t (Tensor*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int tensor_refresh_shape_from_node(Tensor* t, struct IRNode* node) {
    if (!t || !node || !node->output_shape || node->output_ndim <= 0)
        return -1;

    size_t* strides = compute_contiguous_strides(node->output_shape, node->output_ndim);
    if (!strides)
        return -1;
    bool same_shape = t->shape && t->ndim == node->output_ndim &&
                      memcmp(t->shape, node->output_shape, (size_t)t->ndim * sizeof(int)) == 0;
    if (!same_shape) {
        int* shape = tensor_shape_copy(node->output_shape, node->output_ndim);
        if (!shape) {
            cml_free(strides);
            return -1;
        }
        cml_free(t->shape);
        t->shape = shape;
    }
    cml_free(t->strides);
    t->strides = strides;

    t->ndim  = node->output_ndim;
    t->numel = tensor_numel(t->shape, t->ndim);
    return 0;
}

/**
 * Create or reuse the lazy output tensor for an IR node; NULL on bad args or OOM.
 * @param node (struct IRNode*)
 * @param ir_context (CMLGraph_t)
 * @return (Tensor*)
 */
Tensor* tensor_from_ir_node(struct IRNode* node, CMLGraph_t ir_context) {
    if (!node || !ir_context)
        return NULL;

    if (node->requires_grad && !autograd_is_grad_enabled()) {
        node->requires_grad = false;
        memset(node->needs_input_grad, 0, sizeof(node->needs_input_grad));
    }

    if (node->output) {
        if (!ir_context->graph_owns_results) {
            node->output->ref_count++;
            node->output->lent_refs += g_result_loans;
        }
        if (node->output_shape)
            tensor_refresh_shape_from_node(node->output, node);
        node->output->ir_node    = node;
        node->output->ir_context = ir_context;
        return node->output;
    }

    Tensor* t = tensor_struct_new();
    if (!t)
        return NULL;

    t->ir_node    = node;
    t->ir_context = ir_context;

    if (node->output_shape) {
        t->shape = tensor_shape_copy(node->output_shape, node->output_ndim);
        if (!t->shape) {
            cml_free(t);
            return NULL;
        }
        t->ndim = node->output_ndim;
        if (!tensor_numel_checked(t->shape, t->ndim, &t->numel)) {
            cml_free(t->shape);
            cml_free(t);
            return NULL;
        }
    } else {
        if (node->inputs && node->inputs[0]) {
            const int* src = node->inputs[0]->shape;
            int ndim       = node->inputs[0]->ndim;
            if ((!src || ndim <= 0) && node->inputs[0]->ir_node &&
                node->inputs[0]->ir_node->output_shape &&
                node->inputs[0]->ir_node->output_ndim > 0) {
                src  = node->inputs[0]->ir_node->output_shape;
                ndim = node->inputs[0]->ir_node->output_ndim;
            }
            t->shape = (src && ndim > 0) ? tensor_shape_copy((int*)src, ndim) : NULL;
            if (!t->shape) {
                cml_free(t);
                return NULL;
            }
            t->ndim  = ndim;
            t->numel = tensor_numel(t->shape, t->ndim);
        } else {
            cml_free(t);
            return NULL;
        }
    }

    if (node->num_inputs > 0 && node->inputs && node->inputs[0]) {
        int di = 0;
        if (node->type == UOP_SCATTER_ADD && node->num_inputs > 1 && node->inputs[1])
            di = 1;
        t->dtype  = node->inputs[di]->dtype;
        t->device = node->inputs[di]->device;
    } else {
        t->dtype  = node->output_dtype;
        t->device = node->output_device;
    }

    t->owns_data = true;

    t->requires_grad = node->requires_grad;

    t->ref_count = 1;

    t->strides = compute_contiguous_strides(t->shape, t->ndim);
    if (!t->strides && t->ndim > 0) {
        cml_free(t->shape);
        cml_free(t);
        return NULL;
    }
    t->is_contiguous = true;

    node->output = t;

    return t;
}

/**
 * Force `t` to be materialized if lazy. Returns 0 when execution succeeded and data is available.
 * @param t (Tensor*)
 * @return (int)
 */
int tensor_ensure_executed(Tensor* t) {
    if (!t)
        return -1;
    if (t->is_executed)
        return 0;

    int rc;
    void* data = tensor_data_ptr_rc(t, &rc);
    if (rc != 0)
        return rc;
    return data || t->numel == 0 ? 0 : -1;
}

/**
 * The IR graph this tensor belongs to, or NULL if it is detached/eager.
 * @param t (Tensor*)
 * @return (CMLGraph_t)
 */
CMLGraph_t tensor_get_ir_context(Tensor* t) { return t ? t->ir_context : NULL; }

/**
 * True for a rank-0 (scalar) tensor.
 * @param t (Tensor*)
 * @return (bool)
 */
bool tensor_is_scalar(Tensor* t) { return t && t->ndim == 0; }

/**
 * True when two tensors have the same rank and extents.
 * @param a (const Tensor*)
 * @param b (const Tensor*)
 * @return (bool)
 */
bool tensor_same_shape(const Tensor* a, const Tensor* b) {
    if (!a || !b || a->ndim != b->ndim)
        return false;
    for (int i = 0; i < a->ndim; i++)
        if (a->shape[i] != b->shape[i])
            return false;
    return true;
}

/**
 * True if `t` is dense row-major starting at its data pointer (no storage offset).
 * @param t (Tensor*)
 * @return (bool)
 */
bool tensor_is_contiguous(Tensor* t) {
    if (!t)
        return false;
    return t->is_contiguous && t->storage_offset == 0;
}

/**
 * Create an uninitialized tensor whose data can be written directly; NULL on failure.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_empty(int* shape, int ndim, const TensorConfig* config) {
    if (!shape || ndim < 0) {
        error_stack_push(CM_INVALID_ARGUMENT,
                         "Invalid arguments to tensor_empty: shape is NULL or ndim < 0", __FILE__,
                         __LINE__, __func__);
        return NULL;
    }

    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    return tensor_create(dtype, device, ndim, shape, false);
}

/**
 * Create a tensor holding a copy of data; NULL on failure.
 * @param data (const void*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_from_data(const void* data, const int* shape, int ndim, const TensorConfig* config) {
    if (!data) {
        error_stack_push(CM_INVALID_ARGUMENT, "Invalid argument to tensor_from_data: data is NULL",
                         __FILE__, __LINE__, __func__);
        return NULL;
    }
    if (!shape || ndim < 0) {
        error_stack_push(CM_INVALID_ARGUMENT,
                         "Invalid argument to tensor_from_data: bad shape/ndim", __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    Tensor* t = tensor_create(dtype, device, ndim, shape, false);
    if (!t)
        return NULL;
    size_t nbytes = t->numel * cml_dtype_size(dtype);
    memcpy(t->data, data, nbytes);
    return t;
}

/**
 * Mark t as a dense row-major layout starting at data[0], rewriting its strides in place.
 * @param t (Tensor*)
 * @return (void)
 */
static void tensor_set_contiguous_layout(Tensor* t) {
    t->storage_offset = 0;
    t->is_contiguous  = true;
    size_t st         = 1;
    for (int d = t->ndim - 1; t->strides && d >= 0; d--) {
        t->strides[d] = st;
        st *= (size_t)t->shape[d];
    }
}

/**
 * Move a tensor's borrowed or strided data into its own contiguous buffer; -1 on failure.
 * @param t (Tensor*)
 * @return (int)
 */
int tensor_make_owned_contiguous(Tensor* t) {
    if (!t || !t->data || t->owns_data)
        return 0;
    size_t esz  = cml_dtype_size(t->dtype);
    void* owned = cml_malloc(t->numel ? t->numel * esz : 1);
    if (!owned)
        return -1;
    if (t->is_contiguous || !t->strides)
        memcpy(owned, (const char*)t->data + t->storage_offset * esz, t->numel * esz);
    else
        for (size_t i = 0; i < t->numel; i++)
            memcpy((char*)owned + i * esz, (const char*)t->data + tensor_flat_offset(t, i) * esz,
                   esz);
    t->data      = owned;
    t->owns_data = true;
    tensor_set_contiguous_layout(t);
    tensor_storage_release(t);
    return 0;
}

/**
 * Detach a tensor from the IR graph without freeing it, copying data it does not own.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_detach_keep(Tensor* t) {
    if (!t)
        return;
    if (!t->snapshot_link && tensor_make_owned_contiguous(t) != 0) {
        t->data = NULL;
        tensor_storage_release(t);
    }
    if (t->ir_node) {
        struct IRNode* node = (struct IRNode*)t->ir_node;
        if (node->output == t)
            node->output = NULL;
        t->ir_node = NULL;
    } else {
        cml_ir_disown_detached(t);
    }
    t->ir_context = NULL;
}

/**
 * Keep a tensor alive across graph teardown until tensor_release is called.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_pin(Tensor* t) {
    if (t)
        t->external_refs++;
}

/**
 * Drop one external reference and free `t` if nothing else holds it.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_release(Tensor* t) {
    if (!t)
        return;
    if (t->external_refs > 0)
        t->external_refs--;
    tensor_free(t);
}

/**
 * Current graph's shared one-element tensor holding `value`, replacing its cache slot on a miss.
 * @param value (const void*) - one element of `dtype`
 * @param dtype (DType)
 * @return (Tensor*)
 */
static Tensor* scalar_intern(const void* value, DType dtype) {
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    size_t esz    = cml_dtype_size(dtype);
    uint64_t h    = cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS ^ (uint64_t)dtype, value, esz);
    Tensor** slot = &ir->scalars[(h ^ (h >> 32)) % CML_IR_SCALAR_SLOTS];
    Tensor* t     = *slot;
    if (!t || t->dtype != dtype || memcmp(t->data, value, esz) != 0) {
        t = tensor_create(dtype, DEVICE_CPU, 1, (int[]){1}, false);
        if (!t)
            return NULL;
        memcpy(t->data, value, esz);
        t->shared_scalar = true;
        t->external_refs = 1;
        t->lent_refs     = 0;
        tensor_release(*slot);
        *slot = t;
    }
    t->uid = g_tensor_uid_next++;
    return t;
}

Tensor* tensor_scalar(double value, DType dtype) {
    if (dtype == DTYPE_FLOAT64)
        return scalar_intern(&value, dtype);
    float f = (float)value;
    if (dtype != DTYPE_FLOAT32 || (isinf(f) && !isinf(value)))
        return NULL;
    return scalar_intern(&f, dtype);
}

Tensor* tensor_scalar_int(int64_t value, DType dtype) {
    if (!cml_dtype_is_int(dtype))
        return NULL;
    if (dtype == DTYPE_BOOL)
        value = value != 0;
    int64_t stored = 0;
    cml_store_i64(&stored, 0, dtype, value);
    if (cml_load_i64(&stored, 0, dtype) != value || (value < 0 && dtype == DTYPE_UINT64))
        return NULL;
    return scalar_intern(&stored, dtype);
}

/**
 * Give owner a refcounted block for its buffer; returns NULL if its buffer cannot be shared.
 * @param owner (Tensor*)
 * @return (CMLTensorStorage*)
 */
static CMLTensorStorage* tensor_storage_attach(Tensor* owner) {
    if (!owner || owner->storage || !owner->owns_data || !owner->data || owner->buffer_handle)
        return owner ? owner->storage : NULL;

    CMLTensorStorage* s = cml_calloc(1, sizeof(CMLTensorStorage));
    if (!s)
        return NULL;
    s->data              = owner->data;
    s->nbytes            = owner->numel * cml_dtype_size(owner->dtype);
    s->refs              = 1;
    s->from_buffer_cache = owner->from_buffer_cache;
    s->device_data       = owner->device_data;
    s->device            = owner->device;
    owner->storage       = s;
    return s;
}

/**
 * Make view co-own src's storage so the data outlives src; no-op if src cannot share it.
 * @param view (Tensor*)
 * @param src (Tensor*)
 * @return (void)
 */
void tensor_storage_share(Tensor* view, Tensor* src) {
    if (!view || !src)
        return;
    CMLTensorStorage* s = src->storage ? src->storage : tensor_storage_attach(src);
    if (!s)
        return;
    s->refs++;
    view->storage = s;
}

#define SNAPSHOT_MIN_BYTES 4096

/**
 * Move every snapshot of a storage block into a buffer of its own; -1 when out of memory.
 * @param s (CMLTensorStorage*)
 * @return (int)
 */
static int storage_copy_out(CMLTensorStorage* s) {
    int rc = 0;
    s->refs++;
    while (rc == 0 && s->snapshots)
        rc = tensor_make_owned_contiguous(s->snapshots);
    s->refs--;
    return rc;
}

void tensor_track_writes(Tensor* t) {
    if (t && t->data && t->owns_data && !t->buffer_handle && !t->device_data)
        t->write_tracked = true;
}

/**
 * True when a and b are the same tensor or share a buffer through a view or storage alias.
 * @param a (const Tensor*)
 * @param b (const Tensor*)
 * @return (int)
 */
static int tensor_alias(const Tensor* a, const Tensor* b) {
    const Tensor* ar;
    const Tensor* br;
    if (!a || !b)
        return 0;
    if (a == b)
        return 1;
    ar = a->base ? a->base : a;
    br = b->base ? b->base : b;
    if (ar == br)
        return 1;
    if (a->storage && a->storage == b->storage)
        return 1;
    if (ar->storage && ar->storage == br->storage)
        return 1;
    return a->data && a->data == b->data;
}

/**
 * Execute ir when a pending node still reads t or an alias of t; 0 on success.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (int)
 */
static int flush_graph_readers(CMLGraph_t ir, Tensor* t) {
    struct IRNode* n;
    int i;
    if (!ir || !t)
        return 0;
    for (n = cml_ir_first_pending(ir, NULL); n; n = n->next) {
        if (n->is_executed || !n->inputs)
            continue;
        for (i = 0; i < n->num_inputs; i++)
            if (tensor_alias(n->inputs[i], t))
                return cml_ir_execute(ir);
    }
    return 0;
}

/**
 * Run pending graph ops that still read t or an alias of t, so a write cannot change their inputs.
 * @param t (Tensor*)
 * @return (int) - 0, or -1 when execution fails
 */
int tensor_flush_pending_readers(Tensor* t) {
    static __thread int busy;
    CMLGraph_t current;
    int rc = 0;
    if (!t || busy)
        return 0;
    current = cml_ir_peek_context();
    if (!t->ir_context && !current)
        return 0;
    busy = 1;
    if (t->ir_context)
        rc = flush_graph_readers(t->ir_context, t);
    if (rc == 0 && current && current != t->ir_context)
        rc = flush_graph_readers(current, t);
    busy = 0;
    if (rc != 0)
        LOG_ERROR("failed to run pending ops that read a tensor ahead of a write");
    return rc;
}

int tensor_before_write(Tensor* t) {
    int rc;
    if (!t)
        return 0;
    if (tensor_flush_pending_readers(t) != 0)
        return -1;
    if (!t->storage || !t->storage->snapshots)
        return 0;
    rc = t->snapshot_link ? tensor_make_owned_contiguous(t) : storage_copy_out(t->storage);
    if (rc != 0)
        LOG_ERROR("out of memory copying a slice ahead of a write to its source");
    return rc;
}

bool tensor_snapshot(Tensor* out, Tensor* src, size_t first) {
    size_t esz = cml_dtype_size(src->dtype);
    if (!src->write_tracked || (src->storage && src->storage->escaped) || src->device_data ||
        !src->data || !tensor_is_contiguous(src) || src->requires_grad || out->requires_grad ||
        first + out->numel > src->numel || out->dtype != src->dtype || out->device != src->device ||
        out->numel * esz < SNAPSHOT_MIN_BYTES)
        return false;
    tensor_release_data(out);
    tensor_storage_share(out, src);
    CMLTensorStorage* s = out->storage;
    if (!s)
        return false;
    out->data          = (char*)src->data + first * esz;
    out->owns_data     = false;
    out->write_tracked = true;
    tensor_set_contiguous_layout(out);
    out->snapshot_next = s->snapshots;
    out->snapshot_link = &s->snapshots;
    if (s->snapshots)
        s->snapshots->snapshot_link = &out->snapshot_next;
    s->snapshots = out;
    s->num_snapshots++;
    return true;
}

/**
 * Drop a tensor's hold on its shared storage, freeing the buffer when no holder is left.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_storage_release(Tensor* t) {
    if (!t || !t->storage)
        return;
    CMLTensorStorage* s = t->storage;
    t->storage          = NULL;
    if (t->snapshot_link) {
        *t->snapshot_link = t->snapshot_next;
        if (t->snapshot_next)
            t->snapshot_next->snapshot_link = t->snapshot_link;
        t->snapshot_next = NULL;
        t->snapshot_link = NULL;
        s->num_snapshots--;
    }
    if (s->refs - 1 == s->num_snapshots && s->num_snapshots > 0)
        storage_copy_out(s);
    if (--s->refs > 0)
        return;

    if (s->from_buffer_cache)
        cml_buffer_cache_free(s->data, s->nbytes);
    else if (s->device_data)
        device_free(s->data, s->device);
    else
        cml_free(s->data);
    cml_free(s);
}

/**
 * Release the private buffer of a detached view once the kernel stops reading it.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_storage_drop_if_detached(Tensor* t) {
    if (!t || !t->storage || !t->storage->data || !t->data)
        return;
    uintptr_t block = (uintptr_t)t->storage->data;
    uintptr_t p     = (uintptr_t)t->data;
    if (p >= block && p < block + t->storage->nbytes)
        return;
    tensor_storage_release(t);
}

/**
 * Release t's buffer through the allocator that produced it and null the pointer.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_release_data(Tensor* t) {
    if (!t)
        return;
    if (t->buffer_handle) {
        device_free(t->buffer_handle, t->device);
        t->buffer_handle = NULL;
    }
    if (t->storage) {
        tensor_storage_release(t);
    } else if (t->owns_data && t->data) {
        if (t->from_buffer_cache)
            cml_buffer_cache_free(t->data, t->numel * cml_dtype_size(t->dtype));
        else if (t->device_data)
            device_free(t->data, t->device);
        else
            cml_free(t->data);
    }
    t->data              = NULL;
    t->from_buffer_cache = false;
    t->device_data       = false;
}

/**
 * Drop one reference and free the tensor at zero, or detach it if it is still pinned.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_free(Tensor* t) {
    if (!t)
        return;

    t->ref_count--;
    if (t->ref_count > 0)
        return;

    if (t->external_refs > 0) {
        tensor_detach_keep(t);
        return;
    }

    cml_graph_cache_forget_tensor(t);
    cml_ir_forget_tensor(t);
    training_metrics_forget(t);

    if (t->ir_node) {
        struct IRNode* node = (struct IRNode*)t->ir_node;
        if (node->output == t) {
            node->output = NULL;
        }
        t->ir_node    = NULL;
        t->ir_context = NULL;
    }

    tensor_release_data(t);

    if (t->shape)
        cml_free(t->shape);
    if (t->strides)
        cml_free(t->strides);

    if (t->grad) {
        Tensor* g = t->grad;
        t->grad   = NULL;
        tensor_release(g);
    }

    if (t->user_data) {
        cml_free(t->user_data);
        t->user_data = NULL;
    }

    if (t->quant_data) {
        cml_free(t->quant_data);
        t->quant_data       = NULL;
        t->quant_data_bytes = 0;
        t->quant_type       = CML_QUANT_NONE;
    }

    cml_free(t);
}

/**
 * Materialize t and return it when its elements start at data[0] in order, else a dense copy.
 * @param t Tensor* - tensor to read
 * @return Tensor* - t itself or a copy the caller frees; NULL if t has no data
 */
Tensor* tensor_dense(Tensor* t) {
    if (!t)
        return NULL;
    tensor_ensure_executed(t);
    if (!t->data && t->numel > 0)
        return NULL;
    if (t->is_contiguous && t->storage_offset == 0)
        return t;
    return tensor_clone(t);
}

/**
 * Copy a tensor into a new contiguous one, keeping requires_grad; NULL on failure.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_clone(Tensor* t) {
    if (!t)
        return NULL;

    tensor_ensure_executed(t);
    if (!t->data && t->numel > 0)
        return NULL;

    Tensor* clone = tensor_create(t->dtype, t->device, t->ndim, t->shape, false);
    if (!clone)
        return NULL;

    size_t esz = cml_dtype_size(t->dtype);
    if (t->is_contiguous && t->numel > 0) {
        memcpy(clone->data, (char*)t->data + t->storage_offset * esz, t->numel * esz);
    } else {
        for (size_t i = 0; i < t->numel; i++)
            memcpy((char*)clone->data + i * esz,
                   (const char*)t->data + tensor_flat_offset(t, i) * esz, esz);
    }

    clone->requires_grad = t->requires_grad;
    return clone;
}

/**
 * Create a [rows, cols] tensor from a copy of row-major data; NULL on bad args.
 * @param data (const float*)
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_from_flat(const float* data, int rows, int cols) {
    if (!data || rows <= 0 || cols <= 0)
        return NULL;

    int shape[2]      = {rows, cols};
    DType dtype       = cml_get_default_dtype();
    DeviceType device = cml_get_default_device();
    size_t n          = (size_t)rows * (size_t)cols;
    if (dtype == DTYPE_FLOAT32)
        return uop_const(data, n * sizeof(float), shape, 2, dtype, device);
    size_t esz = cml_dtype_size(dtype);
    void* buf  = cml_calloc(n, esz);
    if (!buf)
        return NULL;
    for (size_t i = 0; i < n; i++)
        cml_store_f64(buf, i, dtype, data[i]);
    Tensor* out = uop_const(buf, n * esz, shape, 2, dtype, device);
    cml_free(buf);
    return out;
}

/**
 * Alias for tensor_from_flat: a [rows, cols] tensor from a flat float array.
 * @param data (const float*)
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_from_array_2d(const float* data, int rows, int cols) {
    return tensor_from_flat(data, rows, cols);
}

/**
 * Config holding the global default dtype and device.
 * @return (TensorConfig)
 */
static TensorConfig default_config(void) {
    return (TensorConfig){cml_get_default_dtype(), cml_get_default_device(), true, true};
}

/**
 * Convenience [rows, cols] zero tensor with default dtype/device.
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_zeros_2d(int rows, int cols) {
    TensorConfig config = default_config();
    return tensor_zeros((int[]){rows, cols}, 2, &config);
}

/**
 * Convenience [rows, cols] one tensor with default dtype/device.
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_ones_2d(int rows, int cols) {
    TensorConfig config = default_config();
    return tensor_ones((int[]){rows, cols}, 2, &config);
}

/**
 * Convenience uninitialized [rows, cols] tensor with default dtype/device.
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_empty_2d(int rows, int cols) {
    TensorConfig config = default_config();
    return tensor_empty((int[]){rows, cols}, 2, &config);
}

/**
 * Return a new shape array from ndim int arguments; the caller frees it.
 * @param ndim (int)
 * @param ... variadic arguments
 * @return (int*)
 */
int* tensor_shape(int ndim, ...) {
    if (ndim <= 0) {
        return NULL;
    }

    int* shape = (int*)cml_malloc((size_t)ndim * sizeof(int));
    if (!shape) {
        return NULL;
    }

    va_list args;
    va_start(args, ndim);

    for (int i = 0; i < ndim; i++) {
        shape[i] = va_arg(args, int);
    }

    va_end(args);
    return shape;
}

/**
 * Move `tensor` to `device` in place. Returns 0 on success, -1 on NULL input.
 * @param tensor (Tensor*)
 * @param device (DeviceType)
 * @return (int)
 */
int tensor_to_device(Tensor* tensor, DeviceType device) {
    if (!tensor) {
        return -1;
    }
    return device_move_tensor(tensor, device);
}

/**
 * 1-D tensor of values from `start` to `end` (exclusive) by `step`. NULL if step is 0.
 * @param start (float)
 * @param end (float)
 * @param step (float)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_arange(float start, float end, float step, const TensorConfig* config) {
    if (step == 0.0f)
        return NULL;
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);
    return uop_arange_op(start, end, step, dtype, device);
}

/**
 * Create a 1-D tensor of evenly spaced values from start to end inclusive; NULL on failure.
 * @param start (float)
 * @param end (float)
 * @param steps (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_linspace(float start, float end, int steps, const TensorConfig* config) {
    if (steps <= 0)
        return NULL;
    int shape[] = {steps};
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    size_t esz = cml_dtype_size(dtype);
    void* buf  = cml_malloc((size_t)steps * esz);
    if (!buf)
        return NULL;
    if (steps == 1) {
        cml_store_f64(buf, 0, dtype, start);
    } else {
        float step = (end - start) / (float)(steps - 1);
        for (int i = 0; i < steps; i++)
            cml_store_f64(buf, (size_t)i, dtype, start + (float)i * step);
    }
    Tensor* out = uop_const(buf, (size_t)steps * esz, shape, 1, dtype, device);
    cml_free(buf);
    return out;
}

/**
 * `n` x `n` identity matrix. NULL on n <= 0.
 * @param n (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_eye(int n, const TensorConfig* config) {
    if (n <= 0)
        return NULL;
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);
    return uop_eye_op(n, dtype, device);
}

/**
 * Seed the global RNG used by the random tensor constructors.
 * @param seed (uint64_t)
 * @return (void)
 */
void tensor_manual_seed(uint64_t seed) { cml_rng_set_global_seed(seed); }

/**
 * Tensor of `shape` with uniform [0, 1) random values.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_rand(int* shape, int ndim, const TensorConfig* config) {
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);
    return uop_rand_uniform(shape, ndim, dtype, device);
}

/**
 * Tensor of `shape` with standard-normal random values.
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_randn(int* shape, int ndim, const TensorConfig* config) {
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);
    return uop_rand_normal(shape, ndim, dtype, device);
}

/**
 * Tensor of `shape` with random integers in [low, high).
 * @param low (int)
 * @param high (int)
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_randint(int low, int high, int* shape, int ndim, const TensorConfig* config) {
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);
    return uop_rand_int(low, high, shape, ndim, dtype, device);
}

/**
 * Config that gives a new tensor the dtype and device of a.
 * @param a (const Tensor*)
 * @return (TensorConfig)
 */
static TensorConfig config_like(const Tensor* a) {
    return (TensorConfig){
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
}

/**
 * Zero tensor matching `a`'s shape, dtype, and device. NULL if `a` is NULL.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_zeros_like(Tensor* a) {
    if (!a)
        return NULL;
    TensorConfig config = config_like(a);
    return tensor_zeros(a->shape, a->ndim, &config);
}

/**
 * One tensor matching `a`'s shape, dtype, and device. NULL if `a` is NULL.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_ones_like(Tensor* a) {
    if (!a)
        return NULL;
    TensorConfig config = config_like(a);
    return tensor_ones(a->shape, a->ndim, &config);
}

/**
 * Uniform-random tensor matching `a`'s shape, dtype, and device. NULL if `a` is NULL.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_rand_like(Tensor* a) {
    if (!a)
        return NULL;
    TensorConfig config = config_like(a);
    return tensor_rand(a->shape, a->ndim, &config);
}

/**
 * Normal-random tensor matching `a`'s shape, dtype, and device. NULL if `a` is NULL.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_randn_like(Tensor* a) {
    if (!a)
        return NULL;
    TensorConfig config = config_like(a);
    return tensor_randn(a->shape, a->ndim, &config);
}

/**
 * Tensor filled with `value` matching `a`'s shape, dtype, and device. NULL if `a` is NULL.
 * @param a (Tensor*)
 * @param value (float)
 * @return (Tensor*)
 */
Tensor* tensor_full_like(Tensor* a, float value) {
    if (!a)
        return NULL;
    TensorConfig config = config_like(a);
    return tensor_full(a->shape, a->ndim, &config, value);
}

/**
 * Remove size-1 dims, keeping at least one dim; NULL on failure.
 * @param a (Tensor*)
 * @param dim (int) - axis to remove, negative for all
 * @return (Tensor*)
 */
Tensor* tensor_squeeze(Tensor* a, int dim) {
    if (!a)
        return NULL;

    int* new_shape = cml_malloc((size_t)(a->ndim + 1) * sizeof(int));
    if (!new_shape)
        return NULL;

    int new_ndim = 0;
    for (int i = 0; i < a->ndim; i++)
        if (a->shape[i] != 1 || (dim >= 0 && i != dim))
            new_shape[new_ndim++] = a->shape[i];
    if (new_ndim == 0)
        new_shape[new_ndim++] = 1;

    Tensor* result = tensor_reshape(a, new_shape, new_ndim);
    cml_free(new_shape);
    return result;
}

/**
 * Insert a size-1 dim at dim; NULL if dim is out of range.
 * @param a (Tensor*)
 * @param dim (int) - negative counts from the end
 * @return (Tensor*)
 */
Tensor* tensor_unsqueeze(Tensor* a, int dim) {
    if (!a)
        return NULL;
    if (dim < 0)
        dim = a->ndim + 1 + dim;
    if (dim < 0 || dim > a->ndim)
        return NULL;

    int new_ndim   = a->ndim + 1;
    int* new_shape = cml_malloc((size_t)new_ndim * sizeof(int));
    if (!new_shape)
        return NULL;

    int j = 0;
    for (int i = 0; i < new_ndim; i++) {
        if (i == dim) {
            new_shape[i] = 1;
        } else {
            new_shape[i] = a->shape[j++];
        }
    }

    Tensor* result = tensor_reshape(a, new_shape, new_ndim);
    cml_free(new_shape);
    return result;
}

/**
 * Reverse a tensor along dim into a new tensor; NULL on failure.
 * @param a (Tensor*)
 * @param dim (int) - negative counts from the end
 * @return (Tensor*)
 */
Tensor* tensor_flip(Tensor* a, int dim) {
    if (!a)
        return NULL;
    if (dim < 0)
        dim = a->ndim + dim;
    if (dim < 0 || dim >= a->ndim)
        return NULL;
    if (num_wants_grad(a))
        return uop_flip(a, dim);
    if (tensor_ensure_executed(a) != 0 || !a->data)
        return NULL;

    TensorConfig config = {
        .dtype = a->dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_empty(a->shape, a->ndim, &config);
    if (!result)
        return NULL;

    size_t inner = 1;
    for (int d = a->ndim - 1; d > dim; d--)
        inner *= (size_t)a->shape[d];
    size_t n   = (size_t)a->shape[dim];
    size_t esz = cml_dtype_size(a->dtype);
    for (size_t i = 0; i < a->numel; i++) {
        size_t c   = (i / inner) % n;
        size_t src = i - c * inner + (n - 1 - c) * inner;
        memcpy((char*)result->data + i * esz,
               (const char*)a->data + tensor_flat_offset(a, src) * esz, esz);
    }
    return result;
}

/**
 * Repeat a tensor along each axis lazily; NULL on bad args.
 * @param a (Tensor*)
 * @param repeats (int*) - one count per dim
 * @param num_repeats (int)
 * @return (Tensor*)
 */
Tensor* tensor_repeat(Tensor* a, int* repeats, int num_repeats) {
    if (!a || !repeats || num_repeats != a->ndim)
        return NULL;
    return uop_tile(a, repeats, num_repeats);
}

/**
 * Split a tensor into chunks along dim; the caller frees the returned array.
 * @param a (Tensor*)
 * @param chunks (int)
 * @param dim (int)
 * @param out_count (int*) - optional, receives the chunk count
 * @return (Tensor**)
 */
Tensor** tensor_chunk(Tensor* a, int chunks, int dim, int* out_count) {
    Tensor** result = tensor_split(a, chunks, dim, NULL);
    if (result && out_count)
        *out_count = chunks;
    return result;
}

/**
 * Eager tensor drawn uniformly from [-bound, bound).
 * @param shape (int*)
 * @param ndim (int)
 * @param bound (float)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
static Tensor* init_uniform(int* shape, int ndim, float bound, const TensorConfig* config) {
    Tensor* t = tensor_rand(shape, ndim, config);
    if (!t)
        return NULL;
    if (tensor_ensure_executed(t) != 0) {
        tensor_free(t);
        return NULL;
    }
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, tensor_get_float(t, i) * 2.0f * bound - bound);
    return t;
}

/**
 * Eager tensor drawn from a zero-mean normal distribution with the given standard deviation.
 * @param shape (int*)
 * @param ndim (int)
 * @param std_val (float)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
static Tensor* init_normal(int* shape, int ndim, float std_val, const TensorConfig* config) {
    Tensor* t = tensor_randn(shape, ndim, config);
    if (!t)
        return NULL;
    if (tensor_ensure_executed(t) != 0) {
        tensor_free(t);
        return NULL;
    }
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, tensor_get_float(t, i) * std_val);
    return t;
}

/**
 * Kaiming/He uniform init: uniform over [-bound, bound) with bound = sqrt(6/fan_in).
 * @param shape (int*)
 * @param ndim (int)
 * @param fan_in (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_kaiming_uniform(int* shape, int ndim, int fan_in, const TensorConfig* config) {
    return init_uniform(shape, ndim, sqrtf(6.0f / (float)fan_in), config);
}

/**
 * Kaiming/He normal init: normal scaled by std = sqrt(2/fan_in).
 * @param shape (int*)
 * @param ndim (int)
 * @param fan_in (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_kaiming_normal(int* shape, int ndim, int fan_in, const TensorConfig* config) {
    return init_normal(shape, ndim, sqrtf(2.0f / (float)fan_in), config);
}

/**
 * Create a tensor drawn from U(-b, b), with b = sqrt(6 / (fan_in + fan_out)).
 * @param shape (int*)
 * @param ndim (int)
 * @param fan_in (int)
 * @param fan_out (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_glorot_uniform(int* shape, int ndim, int fan_in, int fan_out,
                              const TensorConfig* config) {
    return init_uniform(shape, ndim, sqrtf(6.0f / (float)(fan_in + fan_out)), config);
}

/**
 * Xavier/Glorot normal init: normal scaled by std = sqrt(2/(fan_in + fan_out)).
 * @param shape (int*)
 * @param ndim (int)
 * @param fan_in (int)
 * @param fan_out (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_xavier_normal(int* shape, int ndim, int fan_in, int fan_out,
                             const TensorConfig* config) {
    return init_normal(shape, ndim, sqrtf(2.0f / (float)(fan_in + fan_out)), config);
}

#define EACH_I32_DTYPE(X)                                                                          \
    X(DTYPE_BOOL)                                                                                  \
    X(DTYPE_INT8)                                                                                  \
    X(DTYPE_INT16)                                                                                 \
    X(DTYPE_INT32)                                                                                 \
    X(DTYPE_UINT8)                                                                                 \
    X(DTYPE_UINT16)
#define EACH_INT_DTYPE(X)                                                                          \
    EACH_I32_DTYPE(X)                                                                              \
    X(DTYPE_INT64)                                                                                 \
    X(DTYPE_UINT32)                                                                                \
    X(DTYPE_UINT64)
#define EACH_DIRECT_DTYPE(X)                                                                       \
    X(DTYPE_FLOAT16)                                                                               \
    X(DTYPE_BFLOAT16)                                                                              \
    X(DTYPE_FLOAT32)                                                                               \
    X(DTYPE_FLOAT64)                                                                               \
    EACH_INT_DTYPE(X)

#define CAST_BLOCK 256

typedef struct {
    const void* src;
    void* dst;
    DType from, to;
} CastJob;

/**
 * Store an int32 as element i of a buffer of any directly convertible dtype.
 * @param p (void*)
 * @param i (size_t)
 * @param d (DType)
 * @param v (int32_t)
 * @return (void)
 */
static inline void store_i32(void* p, size_t i, DType d, int32_t v) {
    if (d == DTYPE_FLOAT32)
        ((float*)p)[i] = (float)v;
    else if (d == DTYPE_BOOL)
        ((uint8_t*)p)[i] = v != 0;
    else if (cml_dtype_is_int(d))
        cml_store_i64(p, i, d, v);
    else
        cml_store_f64(p, i, d, (double)v);
}

/**
 * Whether every value truncates to an int32; a NaN does not.
 * @param v (const double*)
 * @param n (size_t)
 * @return (bool)
 */
CML_SIMD_CLONES static bool block_fits_i32(const double* v, size_t n) {
    int wide = 0;
    for (size_t k = 0; k < n; k++)
        wide |= !(v[k] > -2147483649.0) | !(v[k] < 2147483648.0);
    return !wide;
}

/**
 * Convert elements [start, end), a block at a time through int32, int64 or double.
 * @param data (void*) - CastJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void cast_task(void* data, size_t start, size_t end) {
#define CAST_LOOP(DT, STMT)                                                                        \
    case DT:                                                                                       \
        for (size_t k = 0; k < n; k++)                                                             \
            STMT;                                                                                  \
        break;
#define LOAD_I32(DT) CAST_LOOP(DT, narrow[k] = (int32_t)cml_load_i64(j->src, i + k, DT))
#define STORE_I32(DT) CAST_LOOP(DT, store_i32(j->dst, i + k, DT, narrow[k]))
#define LOAD_I64(DT) CAST_LOOP(DT, ints[k] = cml_load_i64(j->src, i + k, DT))
#define LOAD_F64(DT) CAST_LOOP(DT, reals[k] = cml_load_f64(j->src, i + k, DT))
#define STORE_I64(DT) CAST_LOOP(DT, cml_store_i64(j->dst, i + k, DT, ints[k]))
#define STORE_F64(DT) CAST_LOOP(DT, cml_store_f64(j->dst, i + k, DT, reals[k]))
#define CAST_SWITCH(DT, EACH, OP)                                                                  \
    switch (DT) {                                                                                  \
        EACH(OP)                                                                                   \
    default:                                                                                       \
        break;                                                                                     \
    }
    const CastJob* j = data;
    bool from_i32    = cml_dtype_is_int(j->from) && j->from != DTYPE_UINT32 &&
                    cml_dtype_size(j->from) <= sizeof(int32_t) && j->to != DTYPE_INT64 &&
                    j->to != DTYPE_UINT64;
    bool int_to_int  = cml_dtype_is_int(j->from) && cml_dtype_is_int(j->to);
    bool real_to_int = cml_dtype_is_int(j->to) && j->to != DTYPE_BOOL;
    int32_t narrow[CAST_BLOCK];
    int64_t ints[CAST_BLOCK];
    double reals[CAST_BLOCK];
    for (size_t i = start, n; i < end; i += n) {
        n = end - i < CAST_BLOCK ? end - i : CAST_BLOCK;
        if (from_i32) {
            CAST_SWITCH(j->from, EACH_I32_DTYPE, LOAD_I32)
            CAST_SWITCH(j->to, EACH_DIRECT_DTYPE, STORE_I32)
        } else if (int_to_int) {
            CAST_SWITCH(j->from, EACH_INT_DTYPE, LOAD_I64)
            CAST_SWITCH(j->to, EACH_INT_DTYPE, STORE_I64)
        } else {
            CAST_SWITCH(j->from, EACH_DIRECT_DTYPE, LOAD_F64)
            if (real_to_int && block_fits_i32(reals, n)) {
                for (size_t k = 0; k < n; k++)
                    narrow[k] = (int32_t)reals[k];
                CAST_SWITCH(j->to, EACH_INT_DTYPE, STORE_I32)
                continue;
            }
            CAST_SWITCH(j->to, EACH_DIRECT_DTYPE, STORE_F64)
        }
    }
#undef CAST_SWITCH
#undef STORE_I32
#undef LOAD_I32
#undef STORE_F64
#undef STORE_I64
#undef LOAD_F64
#undef LOAD_I64
#undef CAST_LOOP
}

/**
 * Convert n elements between dtypes; returns -1 for float8 and complex types.
 * @param src (const void*)
 * @param from (DType)
 * @param dst (void*)
 * @param to (DType)
 * @param n (size_t)
 * @return (int)
 */
int cml_cast_buffer(const void* src, DType from, void* dst, DType to, size_t n) {
    if (!src || !dst)
        return -1;
    if (!cml_dtype_direct(from) || !cml_dtype_direct(to))
        return -1;
    CastJob job = {src, dst, from, to};
    cpu_parallel(cast_task, &job, n, n);
    return 0;
}

/**
 * Convert `a` to `dtype` as a lazy UOP_CAST (clone if already that dtype). NULL on error.
 * @param a (Tensor*)
 * @param dtype (DType)
 * @return (Tensor*)
 */
Tensor* tensor_cast(Tensor* a, DType dtype) {
    if (!a)
        return NULL;
    if (a->dtype == dtype)
        return tensor_clone(a);
    return uop_cast(a, dtype);
}

/**
 * Wrap a buffer as a tensor without copying; the caller must keep the buffer alive.
 * @param data (void*)
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_from_blob(void* data, int* shape, int ndim, const TensorConfig* config) {
    if (!data || !shape || ndim <= 0)
        return NULL;

    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    Tensor* t = tensor_struct_new();
    if (!t)
        return NULL;

    t->ndim  = ndim;
    t->shape = (int*)cml_malloc((size_t)ndim * sizeof(int));
    if (!t->shape) {
        cml_free(t);
        return NULL;
    }
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int));

    t->numel          = tensor_numel(shape, ndim);
    t->dtype          = dtype;
    t->device         = device;
    t->data           = data;
    t->owns_data      = false;
    t->is_executed    = true;
    t->is_contiguous  = true;
    t->strides        = compute_contiguous_strides(shape, ndim);
    t->storage_offset = 0;
    t->ref_count      = 1;
    if (!t->strides) {
        cml_free(t->shape);
        cml_free(t);
        return NULL;
    }

    return t;
}

/**
 * Create a 1-D tensor holding a random permutation of 0..n-1; NULL on failure.
 * @param n (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_randperm(int n, const TensorConfig* config) {
    if (n <= 0)
        return NULL;

    int shape[] = {n};
    DType dtype;
    DeviceType device;
    resolve_config(config, &dtype, &device);

    size_t esz = cml_dtype_size(dtype);
    void* buf  = cml_malloc((size_t)n * esz);
    int* order = cml_malloc((size_t)n * sizeof(int));
    if (!buf || !order) {
        cml_free(order);
        cml_free(buf);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        order[i] = i;
    CMLRNGState rng = cml_rng_reserve((size_t)n, 1);
    uint32_t w[256][4];
    for (int i = n - 1, k = 256; i > 0; i--, k++) {
        if (k == 256) {
            cml_rng_uint32(&rng, w[0], 4 * (size_t)(i < 256 ? i : 256));
            k = 0;
        }
        int j    = (int)((((uint64_t)w[k][0] << 32) | w[k][1]) % (uint64_t)(i + 1));
        int tmp  = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    for (int i = 0; i < n; i++)
        cml_store_f64(buf, (size_t)i, dtype, (float)order[i]);
    cml_free(order);
    Tensor* out = uop_const(buf, (size_t)n * esz, shape, 1, dtype, device);
    cml_free(buf);
    return out;
}

/**
 * Cast `a` to float16.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_half(Tensor* a) { return tensor_cast(a, DTYPE_FLOAT16); }
/**
 * Cast `a` to float32.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_float(Tensor* a) { return tensor_cast(a, DTYPE_FLOAT32); }
/**
 * Cast `a` to float64.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_double(Tensor* a) { return tensor_cast(a, DTYPE_FLOAT64); }
/**
 * Cast `a` to int32.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_int(Tensor* a) { return tensor_cast(a, DTYPE_INT32); }
/**
 * Cast `a` to int64.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_long(Tensor* a) { return tensor_cast(a, DTYPE_INT64); }
/**
 * Cast `a` to int16.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_short(Tensor* a) { return tensor_cast(a, DTYPE_INT16); }
/**
 * Cast `a` to bool.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_bool(Tensor* a) { return tensor_cast(a, DTYPE_BOOL); }
/**
 * Cast `a` to bfloat16.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_bfloat16(Tensor* a) { return tensor_cast(a, DTYPE_BFLOAT16); }
/**
 * Cast `a` to fp8 E4M3 (FNUZ).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_fp8e4m3fnuz(Tensor* a) { return tensor_cast(a, DTYPE_FLOAT8_E4M3_FNUZ); }
/**
 * Cast `a` to fp8 E5M2 (FNUZ).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_fp8e5m2fnuz(Tensor* a) { return tensor_cast(a, DTYPE_FLOAT8_E5M2_FNUZ); }

/**
 * Compute the dot product of two 1-D tensors lazily; NULL on a shape mismatch.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_dot(Tensor* a, Tensor* b) {
    if (!a || !b)
        return NULL;
    if (a->ndim != 1 || b->ndim != 1 || a->numel != b->numel) {
        CML_ERR_NULL("tensor_dot: both tensors must be 1D with same size");
    }
    Tensor* prod = uop_mul(a, b);
    if (!prod)
        return NULL;
    ReduceParams params = {.dims = NULL, .num_dims = 0, .keepdim = true};
    return uop_sum(prod, &params);
}

/**
 * Reinterpret a tensor's bytes as another dtype, resizing the last dim; NULL if it does not fit.
 * @param a (Tensor*)
 * @param target_dtype (DType)
 * @return (Tensor*)
 */
Tensor* tensor_bitcast(Tensor* a, DType target_dtype) {
    if (!a)
        return NULL;
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;

    size_t src_size = cml_dtype_size(a->dtype);
    size_t dst_size = cml_dtype_size(target_dtype);

    if (src_size == 0 || dst_size == 0) {
        CML_ERR_NULL("tensor_bitcast: unsupported dtype size");
    }

    size_t total_bytes = a->numel * src_size;
    if (total_bytes % dst_size != 0) {
        LOG_ERROR("tensor_bitcast: total byte size %zu not divisible by target element size %zu",
                  total_bytes, dst_size);
        return NULL;
    }

    int new_ndim      = a->ndim;
    size_t last_bytes = new_ndim > 0 ? (size_t)a->shape[new_ndim - 1] * src_size : src_size;
    if (last_bytes % dst_size != 0 || (new_ndim == 0 && last_bytes != dst_size)) {
        LOG_ERROR("tensor_bitcast: last dim of %zu bytes not divisible by target element size %zu",
                  last_bytes, dst_size);
        return NULL;
    }

    int* new_shape = cml_malloc((size_t)new_ndim * sizeof(int));
    if (!new_shape)
        return NULL;
    for (int i = 0; i < new_ndim - 1; i++)
        new_shape[i] = a->shape[i];
    if (new_ndim > 0)
        new_shape[new_ndim - 1] = (int)(last_bytes / dst_size);

    TensorConfig config = {
        .dtype = target_dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* out = tensor_empty(new_shape, new_ndim, &config);
    cml_free(new_shape);
    if (!out)
        return NULL;
    tensor_ensure_executed(out);

    Tensor* src = a->is_contiguous ? a : tensor_clone(a);
    if (!src) {
        tensor_free(out);
        return NULL;
    }
    memcpy(out->data, (const char*)src->data + src->storage_offset * src_size, total_bytes);
    if (src != a)
        tensor_free(src);
    return out;
}

/**
 * Download a tensor file with curl or wget and load it; NULL on failure.
 * @param url (const char*)
 * @return (Tensor*)
 */
Tensor* tensor_from_url(const char* url) {
    if (!url)
        return NULL;

    for (const char* c = url; *c; c++) {
        if (*c == '\'' || (unsigned char)*c < 0x20 || *c == 0x7f) {
            LOG_ERROR("tensor_from_url: refusing URL with quote or control characters");
            return NULL;
        }
    }

    char tmppath[512];
    snprintf(tmppath, sizeof(tmppath), "%s/cml_tensor_XXXXXX", cml_temp_dir());
    int fd = strchr(tmppath, '\'') ? -1 : mkstemp(tmppath);
    if (fd < 0) {
        CML_ERR_NULL("tensor_from_url: failed to create temp file");
    }
    close(fd);

    char cmd[2048];
    int len = snprintf(cmd, sizeof(cmd),
                       "curl -fsSL -o '%s' '%s' 2>/dev/null || wget -q -O '%s' '%s' 2>/dev/null",
                       tmppath, url, tmppath, url);
    if (len < 0 || (size_t)len >= sizeof(cmd)) {
        LOG_ERROR("tensor_from_url: URL too long");
        remove(tmppath);
        return NULL;
    }

    int ret = system(cmd);
    if (ret != 0) {
        LOG_ERROR("tensor_from_url: download failed for %s", url);
        remove(tmppath);
        return NULL;
    }

    Tensor* t = tensor_read_file(tmppath);
    remove(tmppath);
    return t;
}

/**
 * Replace a tensor's data with src's, sharing storage when possible; returns -1 on failure.
 * @param t (Tensor*)
 * @param src (Tensor*) - must have the same shape and dtype
 * @return (int)
 */
int tensor_assign(Tensor* t, Tensor* src) {
    if (!t || !src || t == src)
        return -1;
    if (t->ndim != src->ndim || t->dtype != src->dtype)
        return -1;
    for (int i = 0; i < t->ndim; i++) {
        if (t->shape[i] != src->shape[i])
            return -1;
    }

    if (!tensor_data_ptr(src))
        return -1;
    if (tensor_before_write(t) != 0)
        return -1;

    size_t nbytes = t->numel * cml_dtype_size(t->dtype);

    if (t->ir_node) {
        struct IRNode* old_node = (struct IRNode*)t->ir_node;
        if (old_node->output == t)
            old_node->output = NULL;
        t->ir_node    = NULL;
        t->ir_context = NULL;
    } else if (t->ir_context) {
        cml_ir_disown_detached(t);
        t->ir_context = NULL;
    }

    tensor_release_data(t);
    t->write_tracked = false;

    if (t->device == src->device) {
        t->data           = src->data;
        t->owns_data      = false;
        t->storage_offset = src->storage_offset;
        t->is_contiguous  = src->is_contiguous;
        if (t->strides && src->strides && t->ndim > 0)
            memcpy(t->strides, src->strides, (size_t)t->ndim * sizeof(size_t));
        tensor_storage_share(t, src);
        if (t->storage)
            goto done;
        t->data = NULL;
    }

    Tensor* dense = src->device_data ? src : tensor_dense(src);
    if (!dense || (src->device_data && (!src->is_contiguous || src->storage_offset != 0))) {
        if (dense && dense != src)
            tensor_free(dense);
        return -1;
    }
    t->data = cml_malloc(nbytes ? nbytes : 1);
    int rc  = t->data ? device_copy(t->data, dense->data, nbytes, DEVICE_CPU,
                                   src->device_data ? src->device : DEVICE_CPU)
                      : -1;
    if (dense != src)
        tensor_free(dense);
    if (rc != 0) {
        cml_free(t->data);
        t->data = NULL;
        return -1;
    }
    t->owns_data = true;
    tensor_set_contiguous_layout(t);

done:
    t->is_executed = true;
    return 0;
}

/**
 * Copy nbytes of raw data into a tensor's buffer; returns -1 if they do not fit.
 * @param t (Tensor*)
 * @param data (const void*)
 * @param nbytes (size_t)
 * @return (int)
 */
int tensor_assign_data(Tensor* t, const void* data, size_t nbytes) {
    if (!t || !data || nbytes == 0)
        return -1;

    size_t expected = t->numel * cml_dtype_size(t->dtype);
    if (nbytes > expected)
        return -1;

    if (!t->data) {
        t->data = cml_malloc(expected);
        if (!t->data)
            return -1;
        t->owns_data = true;
    }

    if (tensor_before_write(t) != 0)
        return -1;
    if (tensor_is_contiguous(t)) {
        memcpy(t->data, data, nbytes);
    } else {
        size_t esz = cml_dtype_size(t->dtype);
        for (size_t i = 0; i < nbytes / esz; i++)
            memcpy((char*)t->data + tensor_flat_offset(t, i) * esz, (const char*)data + i * esz,
                   esz);
    }
    t->is_executed = true;
    return 0;
}
