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

/**
 * Allocate a zeroed Tensor struct stamped with its creation-order uid.
 * @return (Tensor*)
 */
Tensor* tensor_struct_new(void) {
    Tensor* t = cml_calloc(1, sizeof(Tensor));
    if (t)
        t->uid = g_tensor_uid_next++;
    return t;
}

/**
 * Resolve a (possibly NULL) config into a concrete dtype/device, applying the
 * defaults for a NULL config and expanding DEVICE_AUTO to the best device.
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
 * Allocate an eager, contiguous tensor that owns a fresh (uninitialized) data
 * buffer. Returns NULL on bad args or overflow/OOM.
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
    t->ir_context    = NULL;
    t->ir_node       = NULL;
    t->grad          = NULL;
    t->ref_count     = 1;
    t->external_refs = 0;
    t->base          = NULL;
    t->strides       = compute_contiguous_strides(t->shape, ndim);
    if (!t->strides && ndim > 0) {
        cml_free(t->data);
        cml_free(t->shape);
        cml_free(t);
        return NULL;
    }
    t->storage_offset    = 0;
    t->is_contiguous     = true;
    t->buffer_handle     = NULL;
    t->user_data         = NULL;
    t->retains_grad      = false;
    t->quant_type        = CML_QUANT_NONE;
    t->quant_data        = NULL;
    t->quant_data_bytes  = 0;
    t->quant_block_size  = 0;
    t->owns_data         = true;
    t->from_buffer_cache = false;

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
        else if (ret != 0 && m && m->is_executed && t->data)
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
                    *rc            = -1;
                    return NULL;
                }
                t->is_contiguous  = true;
                t->storage_offset = 0;
            }

            if (!t->data && t->numel > 0) {
                t->is_executed = false;
                *rc            = -1;
                CML_ERR_NULL("execution completed without producing the tensor's data");
            }
        } else {
            return NULL;
        }
    }

    return t->data;
}

/**
 * Return `t`'s data pointer, forcing lazy execution (and refreshing shape from
 * the IR node) if needed; NULL if execution fails.
 * @param t (Tensor*)
 * @return (void*)
 */
void* tensor_data_ptr(Tensor* t) {
    int rc;
    return tensor_data_ptr_rc(t, &rc);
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
 * Human-readable name for a dtype (e.g. "float32", "bfloat16"), for diagnostics
 * and graph/kernel export. Returns "unknown" for an unrecognized value.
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
 * Symmetric binary-op type promotion: the smallest dtype that holds both operands' values,
 * following PyTorch (fp16 with bf16 gives fp32, uint8 with int8 gives int16).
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
 * Compute the element count of `shape` with overflow and negative-dim checks;
 * writes it to `*out`. Returns false on bad args or overflow.
 * @param shape (const int*)
 * @param ndim (int)
 * @param out (size_t*)
 * @return (bool)
 */
bool tensor_numel_checked(const int* shape, int ndim, size_t* out) {
    if (!out || ndim < 0 || (!shape && ndim > 0))
        return false;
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
 * Elements per repeat when a shape tiles an output by trailing-dim broadcast (out[i] = in[i % n]),
 * allowing leading 1s; 0 when it does not.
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
 * Byte size of `numel` elements of `dtype` into `*out`, guarding overflow.
 * Returns false on an unknown dtype or overflow.
 * @param numel (size_t)
 * @param dtype (DType)
 * @param out (size_t*)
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
 * Allocate row-major (contiguous) strides for `shape`; a scalar gets a 1-slot
 * array. Returns a newly allocated array the caller frees, or NULL on bad args.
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
 * Minimum element count the backing storage must hold for the given shape/strides
 * (largest reachable offset plus one). 0 on bad args.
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

/**
 * Storage offset of flat element `idx`, walking the strides when the tensor is
 * a non-contiguous view.
 * @param t (const Tensor*)
 * @param idx (size_t)
 * @return (size_t)
 */
static size_t tensor_flat_offset(const Tensor* t, size_t idx) {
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
    size_t stride[16];
    if (t->ndim > 16) {
        printf("<rank %d too large to print>\n", t->ndim);
        return;
    }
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
 * Read flat element `idx` as float, honoring strides/offset for views and
 * converting from any dtype. 0.0f on NULL/out-of-range or an unset buffer.
 * @param t (Tensor*)
 * @param idx (size_t)
 * @return (float)
 */
float tensor_get_float(Tensor* t, size_t idx) {
    if (t && !t->is_executed) {
        void* data = tensor_data_ptr(t);
        if (!data)
            return 0.0f;
    }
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
 * Write `value` to flat element `idx`, honoring strides/offset and converting to
 * the tensor's dtype. No-op on NULL/out-of-range or an unset buffer.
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
    if (!t->is_executed) {
        void* data = tensor_data_ptr(t);
        if (!data)
            return;
    }
    if (!t->data)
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

/**
 * Reset `t`'s shape/ndim/numel/strides from `node`'s output shape (e.g. after a
 * reshape op). Returns 0 on success, -1 on bad node or OOM.
 * @param t (Tensor*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int tensor_refresh_shape_from_node(Tensor* t, struct IRNode* node) {
    if (!t || !node || !node->output_shape || node->output_ndim <= 0)
        return -1;

    int* shape = tensor_shape_copy(node->output_shape, node->output_ndim);
    if (!shape)
        return -1;
    size_t* strides = compute_contiguous_strides(shape, node->output_ndim);
    if (!strides) {
        cml_free(shape);
        return -1;
    }
    if (t->shape)
        cml_free(t->shape);
    if (t->strides)
        cml_free(t->strides);
    t->shape   = shape;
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
        if (!ir_context->graph_owns_results)
            node->output->ref_count++;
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
        t->ndim  = node->output_ndim;
        t->numel = tensor_numel(node->output_shape, node->output_ndim);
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

    t->is_executed = false;
    t->data        = NULL;
    t->owns_data   = true;

    t->requires_grad = node->requires_grad;
    t->grad          = NULL;

    t->ref_count     = 1;
    t->external_refs = 0;
    t->base          = NULL;

    t->strides = compute_contiguous_strides(t->shape, t->ndim);
    if (!t->strides && t->ndim > 0) {
        cml_free(t->shape);
        cml_free(t);
        return NULL;
    }
    t->storage_offset    = 0;
    t->is_contiguous     = true;
    t->buffer_handle     = NULL;
    t->user_data         = NULL;
    t->retains_grad      = false;
    t->quant_type        = CML_QUANT_NONE;
    t->quant_data        = NULL;
    t->quant_data_bytes  = 0;
    t->quant_block_size  = 0;
    t->from_buffer_cache = false;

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
    return data ? 0 : -1;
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
 * Eagerly allocate an uninitialized tensor so callers can write ->data directly
 * without triggering lazy execution. Returns NULL on bad args.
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
 * Eager tensor holding a private copy of `data`; survives IR graph resets without
 * tensor_realize. Returns NULL on bad args or OOM.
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
 * Copy t's borrowed or strided data into a private contiguous buffer it owns, dropping any
 * shared-storage hold; 0 on success (or when t already owns its data), -1 on OOM.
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
 * Detach a tensor from the IR graph without freeing it, copying borrowed plan data into owned
 * storage.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_detach_keep(Tensor* t) {
    if (!t)
        return;
    if (tensor_make_owned_contiguous(t) != 0) {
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
 * Add an external reference so a graph teardown keeps `t` alive (detach instead
 * of free). Balance with tensor_release.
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
 * Attach a refcounted shared-storage block to `owner` (first view), capturing its
 * owned CPU/device buffer. Returns the block, or NULL if none can be attached.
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
 * Make `view` co-own `src`'s storage block (attaching one to `src` if needed), so
 * the data outlives the base. No-op when `src` has no shareable owned block.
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

/**
 * Drop `t`'s reference to its shared-storage block, freeing the underlying buffer
 * once the last referent releases it.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_storage_release(Tensor* t) {
    if (!t || !t->storage)
        return;
    CMLTensorStorage* s = t->storage;
    t->storage          = NULL;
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
 * Drop a reference to t and free its data, grad, and metadata at zero; externally held
 * tensors are detached instead.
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
 * Deep-copy `t` into a fresh contiguous, owned tensor (materializing it first),
 * carrying over requires_grad. NULL on error.
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_clone(Tensor* t) {
    if (!t)
        return NULL;

    tensor_ensure_executed(t);
    if (!t->data)
        return NULL;

    Tensor* clone = tensor_create(t->dtype, t->device, t->ndim, t->shape, false);
    if (!clone)
        return NULL;

    size_t esz = cml_dtype_size(t->dtype);
    if (t->is_contiguous) {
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
 * Build a [rows, cols] tensor from a flat row-major float array (via a const uop,
 * copying the data) using the default dtype/device. NULL on bad args.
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
 * Convenience [rows, cols] zero tensor with default dtype/device.
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_zeros_2d(int rows, int cols) {
    int shape[2] = {rows, cols};

    DType dtype         = cml_get_default_dtype();
    DeviceType device   = cml_get_default_device();
    TensorConfig config = (TensorConfig){dtype, device, true, true};
    return tensor_zeros(shape, 2, &config);
}

/**
 * Convenience [rows, cols] one tensor with default dtype/device.
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_ones_2d(int rows, int cols) {
    int shape[2] = {rows, cols};

    DType dtype         = cml_get_default_dtype();
    DeviceType device   = cml_get_default_device();
    TensorConfig config = (TensorConfig){dtype, device, true, true};
    return tensor_ones(shape, 2, &config);
}

/**
 * Convenience uninitialized [rows, cols] tensor with default dtype/device.
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
Tensor* tensor_empty_2d(int rows, int cols) {
    int shape[2] = {rows, cols};

    DType dtype         = cml_get_default_dtype();
    DeviceType device   = cml_get_default_device();
    TensorConfig config = (TensorConfig){dtype, device, true, true};
    return tensor_empty(shape, 2, &config);
}

/**
 * Allocate a shape array from `ndim` variadic int dimensions. Caller frees it;
 * NULL on ndim <= 0 or OOM.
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
 * 1-D tensor of `steps` evenly spaced values from `start` to `end` (inclusive),
 * built eagerly then wrapped in a const uop. NULL on steps <= 0 or OOM.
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
 * Zero tensor matching `a`'s shape, dtype, and device. NULL if `a` is NULL.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_zeros_like(Tensor* a) {
    if (!a)
        return NULL;
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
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
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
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
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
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
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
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
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    return tensor_full(a->shape, a->ndim, &config, value);
}

/**
 * Remove size-1 dimensions (only `dim` if >= 0, else all), returning a reshape
 * view. Never drops below rank 1. NULL if `a` is NULL or on OOM.
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* tensor_squeeze(Tensor* a, int dim) {
    if (!a)
        return NULL;

    int new_ndim = 0;
    for (int i = 0; i < a->ndim; i++) {
        if (dim >= 0) {
            if (i == dim && a->shape[i] == 1)
                continue;
        } else {
            if (a->shape[i] == 1)
                continue;
        }
        new_ndim++;
    }
    if (new_ndim == 0)
        new_ndim = 1;

    int* new_shape = cml_malloc((size_t)new_ndim * sizeof(int));
    if (!new_shape)
        return NULL;

    int j = 0;
    for (int i = 0; i < a->ndim; i++) {
        if (dim >= 0) {
            if (i == dim && a->shape[i] == 1)
                continue;
        } else {
            if (a->shape[i] == 1)
                continue;
        }
        if (j < new_ndim)
            new_shape[j++] = a->shape[i];
    }
    if (j == 0)
        new_shape[0] = 1;

    Tensor* result = tensor_reshape(a, new_shape, new_ndim);
    cml_free(new_shape);
    return result;
}

/**
 * Insert a size-1 dimension at `dim` (negative indexes from the end), returning a
 * reshape view. NULL if `a` is NULL or `dim` is out of range.
 * @param a (Tensor*)
 * @param dim (int)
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
 * Reverse `a` along `dim` (negative indexes from the end) into a new contiguous CPU
 * tensor of the same dtype (eager, any rank, honors view strides). NULL on error.
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* tensor_flip(Tensor* a, int dim) {
    if (!a)
        return NULL;
    if (tensor_ensure_executed(a) != 0 || !a->data)
        return NULL;

    if (dim < 0)
        dim = a->ndim + dim;
    if (dim < 0 || dim >= a->ndim)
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
 * Tile `a`, repeating each axis by the matching `repeats` entry (requires one per
 * dim; lazy, via uop_tile). NULL on bad args.
 * @param a (Tensor*)
 * @param repeats (int*)
 * @param num_repeats (int)
 * @return (Tensor*)
 */
Tensor* tensor_repeat(Tensor* a, int* repeats, int num_repeats) {
    if (!a || !repeats || num_repeats != a->ndim)
        return NULL;
    return uop_tile(a, repeats, num_repeats);
}

/**
 * Split `a` into `chunks` pieces along `dim`; writes the count to `out_count` if
 * given. Returns the array from tensor_split (caller frees).
 * @param a (Tensor*)
 * @param chunks (int)
 * @param dim (int)
 * @param out_count (int*)
 * @return (Tensor**)
 */
Tensor** tensor_chunk(Tensor* a, int chunks, int dim, int* out_count) {
    Tensor** result = tensor_split(a, chunks, dim, NULL);
    if (result && out_count)
        *out_count = chunks;
    return result;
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
    Tensor* t = tensor_rand(shape, ndim, config);
    if (!t)
        return NULL;
    if (tensor_ensure_executed(t) != 0) {
        tensor_free(t);
        return NULL;
    }
    float bound = sqrtf(6.0f / (float)fan_in);
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, tensor_get_float(t, i) * 2.0f * bound - bound);
    return t;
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
    Tensor* t = tensor_randn(shape, ndim, config);
    if (!t)
        return NULL;
    if (tensor_ensure_executed(t) != 0) {
        tensor_free(t);
        return NULL;
    }
    float std_val = sqrtf(2.0f / (float)fan_in);
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, tensor_get_float(t, i) * std_val);
    return t;
}

/**
 * Glorot/Xavier uniform init: uniform over [-bound, bound) with
 * bound = sqrt(6/(fan_in + fan_out)).
 * @param shape (int*)
 * @param ndim (int)
 * @param fan_in (int)
 * @param fan_out (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_glorot_uniform(int* shape, int ndim, int fan_in, int fan_out,
                              const TensorConfig* config) {
    Tensor* t = tensor_rand(shape, ndim, config);
    if (!t)
        return NULL;
    if (tensor_ensure_executed(t) != 0) {
        tensor_free(t);
        return NULL;
    }
    float bound = sqrtf(6.0f / (float)(fan_in + fan_out));
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, tensor_get_float(t, i) * 2.0f * bound - bound);
    return t;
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
    Tensor* t = tensor_randn(shape, ndim, config);
    if (!t)
        return NULL;
    if (tensor_ensure_executed(t) != 0) {
        tensor_free(t);
        return NULL;
    }
    float std_val = sqrtf(2.0f / (float)(fan_in + fan_out));
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, tensor_get_float(t, i) * std_val);
    return t;
}

/**
 * Convert a raw buffer between dtypes; 0 on success, -1 for dtypes not handled directly
 * (f16/bf16/fp8).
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
    bool int_to_int = cml_dtype_is_int(from) && cml_dtype_is_int(to);
    for (size_t i = 0; i < n; i++) {
        if (int_to_int)
            cml_store_i64(dst, i, to, cml_load_i64(src, i, from));
        else
            cml_store_f64(dst, i, to, cml_load_f64(src, i, from));
    }
    return 0;
}

/**
 * Convert `a` to `dtype` into a new tensor (clone if already that dtype), using
 * the precision-preserving path with a float fallback for f16/bf16/fp8. NULL on error.
 * @param a (Tensor*)
 * @param dtype (DType)
 * @return (Tensor*)
 */
Tensor* tensor_cast(Tensor* a, DType dtype) {
    if (!a)
        return NULL;
    if (a->dtype == dtype)
        return tensor_clone(a);
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;

    Tensor* out = tensor_create(dtype, a->device, a->ndim, a->shape, false);
    if (!out)
        return NULL;

    Tensor* src = a->is_contiguous ? a : tensor_clone(a);
    if (!src) {
        tensor_free(out);
        return NULL;
    }
    const char* base = (const char*)src->data + src->storage_offset * cml_dtype_size(src->dtype);
    if (cml_cast_buffer(base, src->dtype, out->data, dtype, src->numel) != 0) {
        for (size_t i = 0; i < src->numel; i++)
            tensor_set_float(out, i, tensor_get_float(src, i));
    }
    if (src != a)
        tensor_free(src);
    return out;
}

/**
 * Wrap caller-owned `data` as a tensor without copying (owns_data=false); the
 * caller must keep the buffer alive. NULL on bad args or OOM.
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
 * 1-D tensor holding a random permutation of 0..n-1 (Fisher-Yates on the global threefry stream).
 * NULL on n <= 0 or OOM.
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
    if (!buf)
        return NULL;
    for (int i = 0; i < n; i++)
        cml_store_f64(buf, (size_t)i, dtype, (float)i);
    CMLRNGState rng = cml_rng_reserve((size_t)n, 1);
    for (int i = n - 1; i > 0; i--) {
        uint32_t w[2];
        cml_rng_uint32(&rng, w, 2);
        int j = (int)((((uint64_t)w[0] << 32) | w[1]) % (uint64_t)(i + 1));
        uint8_t tmp[16];
        memcpy(tmp, (uint8_t*)buf + (size_t)i * esz, esz);
        memcpy((uint8_t*)buf + (size_t)i * esz, (uint8_t*)buf + (size_t)j * esz, esz);
        memcpy((uint8_t*)buf + (size_t)j * esz, tmp, esz);
    }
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
 * Resize a 4-D [N,C,H,W] tensor to `output_size` [out_h, out_w] using nearest or
 * bilinear sampling (eager). Only 4-D input with 2-D output is supported. NULL on error.
 * @param a (Tensor*)
 * @param output_size (int*)
 * @param num_dims (int)
 * @param mode (InterpMode)
 * @return (Tensor*)
 */
Tensor* tensor_interpolate(Tensor* a, int* output_size, int num_dims, InterpMode mode) {
    if (!a || !output_size || num_dims < 1)
        return NULL;
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;

    if (a->ndim != 4 || num_dims != 2) {
        CML_ERR_NULL("tensor_interpolate: only 4D [N,C,H,W] with 2D output_size supported");
    }

    int N = a->shape[0], C = a->shape[1];
    int in_h = a->shape[2], in_w = a->shape[3];
    int out_h = output_size[0], out_w = output_size[1];
    if (out_h <= 0 || out_w <= 0 || in_h <= 0 || in_w <= 0) {
        CML_ERR_NULL("tensor_interpolate: spatial sizes must be positive");
    }

    int out_shape[]     = {N, C, out_h, out_w};
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* out = tensor_empty(out_shape, 4, &config);
    if (!out)
        return NULL;
    tensor_ensure_executed(out);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    size_t out_idx = (size_t)n * C * out_h * out_w + (size_t)c * out_h * out_w +
                                     (size_t)oh * out_w + ow;

                    if (mode == INTERP_NEAREST) {
                        int ih = (int)((float)oh * in_h / out_h);
                        int iw = (int)((float)ow * in_w / out_w);
                        if (ih >= in_h)
                            ih = in_h - 1;
                        if (iw >= in_w)
                            iw = in_w - 1;
                        size_t in_idx = (size_t)n * C * in_h * in_w + (size_t)c * in_h * in_w +
                                        (size_t)ih * in_w + iw;
                        tensor_set_float(out, out_idx, tensor_get_float(a, in_idx));
                    } else {
                        float fy =
                            (float)oh * (float)(in_h - 1) / (float)(out_h - 1 > 0 ? out_h - 1 : 1);
                        float fx =
                            (float)ow * (float)(in_w - 1) / (float)(out_w - 1 > 0 ? out_w - 1 : 1);
                        int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
                        int y1 = y0 + 1, x1 = x0 + 1;
                        if (y0 < 0)
                            y0 = 0;
                        if (y1 >= in_h)
                            y1 = in_h - 1;
                        if (x0 < 0)
                            x0 = 0;
                        if (x1 >= in_w)
                            x1 = in_w - 1;
                        float wy = fy - (float)y0, wx = fx - (float)x0;
                        size_t base = (size_t)n * C * in_h * in_w + (size_t)c * in_h * in_w;
                        float v00   = tensor_get_float(a, base + (size_t)y0 * in_w + x0);
                        float v01   = tensor_get_float(a, base + (size_t)y0 * in_w + x1);
                        float v10   = tensor_get_float(a, base + (size_t)y1 * in_w + x0);
                        float v11   = tensor_get_float(a, base + (size_t)y1 * in_w + x1);
                        tensor_set_float(out, out_idx,
                                         (1 - wy) * (1 - wx) * v00 + (1 - wy) * wx * v01 +
                                             wy * (1 - wx) * v10 + wy * wx * v11);
                    }
                }
            }
        }
    }
    return out;
}

/**
 * Dot product of two equal-length 1-D tensors as sum(a*b); lazy and differentiable.
 * Returns a keepdim scalar tensor, or NULL on shape mismatch.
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
 * Scatter-reduce src into a clone of self along dim with mode, matching torch
 * scatter_reduce(include_self=True).
 * @param self (Tensor*)
 * @param dim (int)
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @param mode (ScatterReduceMode)
 * @return (Tensor*)
 */
Tensor* tensor_scatter_reduce(Tensor* self, int dim, Tensor* index, Tensor* src,
                              ScatterReduceMode mode) {
    if (!self || !index || !src)
        return NULL;
    if (dim < 0)
        dim += self->ndim;
    if (dim < 0 || dim >= self->ndim) {
        LOG_ERROR("tensor_scatter_reduce: invalid dim %d for %dD tensor", dim, self->ndim);
        return NULL;
    }

    tensor_ensure_executed(self);
    tensor_ensure_executed(index);
    tensor_ensure_executed(src);
    if (!self->data || !index->data || !src->data)
        return NULL;

    Tensor* output = tensor_clone(self);
    if (!output)
        return NULL;
    tensor_ensure_executed(output);

    int nd = self->ndim;
    if (index->ndim != nd || src->ndim != nd || nd > 16) {
        LOG_ERROR("tensor_scatter_reduce: index/src must have the same rank as self");
        tensor_free(output);
        return NULL;
    }
    size_t ostr[16], sstr[16], o = 1, so = 1;
    for (int d = nd - 1; d >= 0; d--) {
        ostr[d] = o;
        sstr[d] = so;
        o *= (size_t)self->shape[d];
        so *= (size_t)src->shape[d];
    }
    int* counts = mode == SCATTER_REDUCE_MEAN ? cml_calloc(output->numel, sizeof(int)) : NULL;
    if (mode == SCATTER_REDUCE_MEAN && !counts) {
        tensor_free(output);
        return NULL;
    }
    for (size_t i = 0; i < index->numel; i++) {
        size_t rem = i, out_off = 0, src_off = 0;
        bool in_range = true;
        for (int d = nd - 1; d >= 0 && in_range; d--) {
            int c = (int)(rem % (size_t)index->shape[d]);
            rem /= (size_t)index->shape[d];
            int oc   = d == dim ? (int)tensor_get_float(index, i) : c;
            in_range = oc >= 0 && oc < self->shape[d] && c < src->shape[d];
            out_off += (size_t)oc * ostr[d];
            src_off += (size_t)c * sstr[d];
        }
        if (!in_range)
            continue;
        float cur = tensor_get_float(output, out_off);
        float val = tensor_get_float(src, src_off);
        float res;
        switch (mode) {
        case SCATTER_REDUCE_PROD:
            res = cur * val;
            break;
        case SCATTER_REDUCE_AMAX:
            res = val > cur ? val : cur;
            break;
        case SCATTER_REDUCE_AMIN:
            res = val < cur ? val : cur;
            break;
        case SCATTER_REDUCE_SUM:
        case SCATTER_REDUCE_MEAN:
        default:
            res = cur + val;
            break;
        }
        tensor_set_float(output, out_off, res);
        if (counts)
            counts[out_off]++;
    }
    if (counts) {
        for (size_t j = 0; j < output->numel; j++)
            if (counts[j])
                tensor_set_float(output, j, tensor_get_float(output, j) / (float)(counts[j] + 1));
        cml_free(counts);
    }
    return output;
}

/**
 * Reinterpret `a`'s raw bytes as `target_dtype` (no value conversion), reshaping
 * the last dim to match. Requires the total byte size to divide evenly. NULL on error.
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
 * Eager tensor of config's dtype/device holding `data` (float values) converted per element.
 * @param data (const float*)
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
static Tensor* tensor_from_floats(const float* data, int* shape, int ndim,
                                  const TensorConfig* config) {
    if (config->dtype == DTYPE_FLOAT32)
        return tensor_from_data(data, shape, ndim, config);
    Tensor* t = tensor_create(config->dtype, config->device, ndim, shape, false);
    if (!t)
        return NULL;
    memset(t->data, 0, t->numel * cml_dtype_size(t->dtype));
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, data[i]);
    return t;
}

/**
 * Reduced QR decomposition of a 2-D matrix via Householder reflections, returning
 * Q [m,k] and R [k,n]. Both results are NULL on error.
 * @param a (Tensor*)
 * @return (QRResult)
 */
QRResult tensor_qr(Tensor* a) {
    QRResult result = {NULL, NULL};
    if (!a || a->ndim != 2) {
        LOG_ERROR("tensor_qr: input must be a 2D matrix");
        return result;
    }

    tensor_ensure_executed(a);
    if (!a->data)
        return result;

    int m = a->shape[0], n = a->shape[1];
    int k = m < n ? m : n;

    float* R = cml_malloc((size_t)m * n * sizeof(float));
    if (!R)
        return result;
    for (int i = 0; i < m * n; i++)
        R[i] = tensor_get_float(a, i);

    float* Q = cml_calloc((size_t)m * m, sizeof(float));
    if (!Q) {
        cml_free(R);
        return result;
    }
    for (int i = 0; i < m; i++)
        Q[i * m + i] = 1.0f;

    float* v = cml_malloc((size_t)m * sizeof(float));
    if (!v) {
        cml_free(R);
        cml_free(Q);
        return result;
    }

    for (int j = 0; j < k; j++) {
        float norm = 0.0f;
        for (int i = j; i < m; i++) {
            v[i] = R[i * n + j];
            norm += v[i] * v[i];
        }
        norm = sqrtf(norm);
        if (norm < 1e-12f)
            continue;

        float sign = (R[j * n + j] >= 0.0f) ? 1.0f : -1.0f;
        v[j] += sign * norm;

        float vnorm = 0.0f;
        for (int i = j; i < m; i++)
            vnorm += v[i] * v[i];
        if (vnorm < 1e-24f)
            continue;
        float inv_vnorm = 1.0f / vnorm;

        for (int c = j; c < n; c++) {
            float dot = 0.0f;
            for (int i = j; i < m; i++)
                dot += v[i] * R[i * n + c];
            dot *= 2.0f * inv_vnorm;
            for (int i = j; i < m; i++)
                R[i * n + c] -= dot * v[i];
        }

        for (int r = 0; r < m; r++) {
            float dot = 0.0f;
            for (int i = j; i < m; i++)
                dot += Q[r * m + i] * v[i];
            dot *= 2.0f * inv_vnorm;
            for (int i = j; i < m; i++)
                Q[r * m + i] -= dot * v[i];
        }
    }
    cml_free(v);

    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};

    for (int i = 0; i < m; i++)
        for (int j = 0; j < k; j++)
            Q[i * k + j] = Q[i * m + j];

    int q_shape[] = {m, k};
    result.Q      = tensor_from_floats(Q, q_shape, 2, &config);
    int r_shape[] = {k, n};
    result.R      = result.Q ? tensor_from_floats(R, r_shape, 2, &config) : NULL;
    if (!result.R) {
        tensor_free(result.Q);
        result.Q = NULL;
    }

    cml_free(R);
    cml_free(Q);
    return result;
}

/**
 * Singular value decomposition of a 2-D matrix via one-sided Jacobi rotations,
 * returning U [m,k], S [k] (descending), and Vt [k,n]. Fields are NULL on error.
 * @param a (Tensor*)
 * @return (SVDResult)
 */
SVDResult tensor_svd(Tensor* a) {
    SVDResult result = {NULL, NULL, NULL};
    if (!a || a->ndim != 2) {
        LOG_ERROR("tensor_svd: input must be a 2D matrix");
        return result;
    }

    tensor_ensure_executed(a);
    if (!a->data)
        return result;

    int m = a->shape[0], n = a->shape[1];
    int k = m < n ? m : n;

    float* W = cml_malloc((size_t)m * n * sizeof(float));
    if (!W)
        return result;
    for (int i = 0; i < m * n; i++)
        W[i] = tensor_get_float(a, i);

    float* V = cml_calloc((size_t)n * n, sizeof(float));
    if (!V) {
        cml_free(W);
        return result;
    }
    for (int i = 0; i < n; i++)
        V[i * n + i] = 1.0f;

    int max_iter = 100;
    for (int iter = 0; iter < max_iter; iter++) {
        float off = 0.0f;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
                for (int i = 0; i < m; i++) {
                    alpha += W[i * n + p] * W[i * n + p];
                    beta += W[i * n + q] * W[i * n + q];
                    gamma += W[i * n + p] * W[i * n + q];
                }
                off += gamma * gamma;
                if (fabsf(gamma) < 1e-12f)
                    continue;

                float tau = (beta - alpha) / (2.0f * gamma);
                float t;
                if (tau >= 0.0f)
                    t = 1.0f / (tau + sqrtf(1.0f + tau * tau));
                else
                    t = -1.0f / (-tau + sqrtf(1.0f + tau * tau));
                float c = 1.0f / sqrtf(1.0f + t * t);
                float s = t * c;

                for (int i = 0; i < m; i++) {
                    float wp = W[i * n + p], wq = W[i * n + q];
                    W[i * n + p] = c * wp - s * wq;
                    W[i * n + q] = s * wp + c * wq;
                }
                for (int i = 0; i < n; i++) {
                    float vp = V[i * n + p], vq = V[i * n + q];
                    V[i * n + p] = c * vp - s * vq;
                    V[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if (off < 1e-20f)
            break;
    }

    float* sigma = cml_malloc((size_t)k * sizeof(float));
    float* U     = cml_malloc((size_t)m * k * sizeof(float));
    if (!sigma || !U) {
        cml_free(W);
        cml_free(V);
        cml_free(sigma);
        cml_free(U);
        return result;
    }

    int* order = cml_malloc((size_t)n * sizeof(int));
    if (!order) {
        cml_free(W);
        cml_free(V);
        cml_free(sigma);
        cml_free(U);
        return result;
    }
    for (int i = 0; i < n; i++)
        order[i] = i;

    float* col_norms = cml_malloc((size_t)n * sizeof(float));
    if (!col_norms) {
        cml_free(W);
        cml_free(V);
        cml_free(sigma);
        cml_free(U);
        cml_free(order);
        return result;
    }
    for (int j = 0; j < n; j++) {
        float norm = 0.0f;
        for (int i = 0; i < m; i++)
            norm += W[i * n + j] * W[i * n + j];
        col_norms[j] = sqrtf(norm);
    }

    for (int i = 0; i < k; i++) {
        int max_idx = i;
        for (int j = i + 1; j < n; j++) {
            if (col_norms[order[j]] > col_norms[order[max_idx]])
                max_idx = j;
        }
        if (max_idx != i) {
            int tmp        = order[i];
            order[i]       = order[max_idx];
            order[max_idx] = tmp;
        }
    }

    for (int j = 0; j < k; j++) {
        int oj   = order[j];
        sigma[j] = col_norms[oj];
        if (sigma[j] > 1e-12f) {
            for (int i = 0; i < m; i++)
                U[i * k + j] = W[i * n + oj] / sigma[j];
        } else {
            for (int i = 0; i < m; i++)
                U[i * k + j] = 0.0f;
        }
    }

    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};

    int u_shape[] = {m, k};
    result.U      = tensor_from_floats(U, u_shape, 2, &config);

    int s_shape[] = {k};
    result.S      = tensor_from_floats(sigma, s_shape, 1, &config);

    float* vt = cml_malloc((size_t)k * n * sizeof(float));
    if (vt) {
        for (int j = 0; j < k; j++) {
            int oj = order[j];
            for (int i = 0; i < n; i++)
                vt[j * n + i] = V[i * n + oj];
        }
        int vt_shape[] = {k, n};
        result.Vt      = tensor_from_floats(vt, vt_shape, 2, &config);
        cml_free(vt);
    }

    cml_free(W);
    cml_free(V);
    cml_free(sigma);
    cml_free(U);
    cml_free(order);
    cml_free(col_norms);
    return result;
}

/** In-place LU factorization with partial pivoting of an n-by-n row-major matrix; `a` holds
 * L (unit diagonal) and U, piv the row permutation, *sign its parity. -1 if singular.
 * @param a (float*)
 * @param n (int)
 * @param piv (int*)
 * @param sign (float*)
 * @return (int)
 */
static int lu_decompose(float* a, int n, int* piv, float* sign) {
    *sign = 1.0f;
    for (int i = 0; i < n; i++)
        piv[i] = i;
    for (int col = 0; col < n; col++) {
        int p      = col;
        float best = fabsf(a[col * n + col]);
        for (int r = col + 1; r < n; r++) {
            float v = fabsf(a[r * n + col]);
            if (v > best) {
                best = v;
                p    = r;
            }
        }
        if (best < 1e-20f)
            return -1;
        if (p != col) {
            for (int c = 0; c < n; c++) {
                float t        = a[col * n + c];
                a[col * n + c] = a[p * n + c];
                a[p * n + c]   = t;
            }
            int ti   = piv[col];
            piv[col] = piv[p];
            piv[p]   = ti;
            *sign    = -*sign;
        }
        float d = a[col * n + col];
        for (int r = col + 1; r < n; r++) {
            float f        = a[r * n + col] / d;
            a[r * n + col] = f;
            for (int c = col + 1; c < n; c++)
                a[r * n + c] -= f * a[col * n + c];
        }
    }
    return 0;
}

/** Solve A x = b for one column given the LU factors and pivots from lu_decompose.
 * @param lu (const float*)
 * @param n (int)
 * @param piv (const int*)
 * @param b (const float*)
 * @param x (float*)
 * @return (void)
 */
static void lu_solve_vec(const float* lu, int n, const int* piv, const float* b, float* x) {
    for (int i = 0; i < n; i++)
        x[i] = b[piv[i]];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            x[i] -= lu[i * n + j] * x[j];
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            x[i] -= lu[i * n + j] * x[j];
        x[i] /= lu[i * n + i];
    }
}

/**
 * Cholesky factor L (lower triangular, L L^T = A) of a symmetric positive-definite matrix.
 * NULL if A is not square or not positive-definite.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cholesky(Tensor* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_cholesky: input must be a square matrix");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int n    = a->shape[0];
    float* L = cml_calloc((size_t)n * n, sizeof(float));
    if (!L)
        return NULL;
    for (int j = 0; j < n; j++) {
        float diag = tensor_get_float(a, j * n + j);
        for (int c = 0; c < j; c++)
            diag -= L[j * n + c] * L[j * n + c];
        if (diag <= 0.0f) {
            LOG_ERROR("tensor_cholesky: matrix is not positive-definite");
            cml_free(L);
            return NULL;
        }
        L[j * n + j] = sqrtf(diag);
        for (int i = j + 1; i < n; i++) {
            float s = tensor_get_float(a, i * n + j);
            for (int c = 0; c < j; c++)
                s -= L[i * n + c] * L[j * n + c];
            L[i * n + j] = s / L[j * n + j];
        }
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[] = {n, n};
    Tensor* out = tensor_from_floats(L, shape, 2, &config);
    cml_free(L);
    return out;
}

/**
 * Solve A x = b (A square, b a vector [n] or matrix [n,k]) via LU with partial pivoting.
 * Returns x shaped like b, or NULL if A is singular or shapes mismatch.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_solve(Tensor* a, Tensor* b) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1] || !b) {
        LOG_ERROR("tensor_solve: A must be a square matrix");
        return NULL;
    }
    int n = a->shape[0];
    if (b->ndim < 1 || b->ndim > 2 || b->shape[0] != n) {
        LOG_ERROR("tensor_solve: b must be [n] or [n,k] matching A");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    int rhs    = (b->ndim == 2) ? b->shape[1] : 1;
    float* lu  = cml_malloc((size_t)n * n * sizeof(float));
    int* piv   = cml_malloc((size_t)n * sizeof(int));
    float* col = cml_malloc((size_t)n * sizeof(float));
    float* x   = cml_malloc((size_t)n * sizeof(float));
    float* out = cml_malloc((size_t)n * rhs * sizeof(float));
    if (!lu || !piv || !col || !x || !out) {
        cml_free(lu);
        cml_free(piv);
        cml_free(col);
        cml_free(x);
        cml_free(out);
        return NULL;
    }
    for (int i = 0; i < n * n; i++)
        lu[i] = tensor_get_float(a, i);
    float sign;
    if (lu_decompose(lu, n, piv, &sign) != 0) {
        LOG_ERROR("tensor_solve: matrix is singular");
        cml_free(lu);
        cml_free(piv);
        cml_free(col);
        cml_free(x);
        cml_free(out);
        return NULL;
    }
    for (int c = 0; c < rhs; c++) {
        for (int i = 0; i < n; i++)
            col[i] = tensor_get_float(b, i * rhs + c);
        lu_solve_vec(lu, n, piv, col, x);
        for (int i = 0; i < n; i++)
            out[i * rhs + c] = x[i];
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, b->shape, b->ndim, &config);
    cml_free(lu);
    cml_free(piv);
    cml_free(col);
    cml_free(x);
    cml_free(out);
    return result;
}

/**
 * Inverse of a square matrix, computed by solving A X = I. NULL if A is singular.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_inverse(Tensor* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_inverse: input must be a square matrix");
        return NULL;
    }
    int n               = a->shape[0];
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[] = {n, n};
    Tensor* eye = tensor_zeros(shape, 2, &config);
    if (!eye)
        return NULL;
    tensor_ensure_executed(eye);
    if (!eye->data) {
        tensor_free(eye);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        tensor_set_float(eye, (size_t)i * n + i, 1.0f);
    Tensor* inv = tensor_solve(a, eye);
    tensor_free(eye);
    return inv;
}

/**
 * Determinant of a square matrix via LU with partial pivoting. 0 if singular or non-square.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_det(Tensor* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_det: input must be a square matrix");
        return 0.0f;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return 0.0f;
    int n     = a->shape[0];
    float* lu = cml_malloc((size_t)n * n * sizeof(float));
    int* piv  = cml_malloc((size_t)n * sizeof(int));
    if (!lu || !piv) {
        cml_free(lu);
        cml_free(piv);
        return 0.0f;
    }
    for (int i = 0; i < n * n; i++)
        lu[i] = tensor_get_float(a, i);
    float sign, det = 0.0f;
    if (lu_decompose(lu, n, piv, &sign) == 0) {
        det = sign;
        for (int i = 0; i < n; i++)
            det *= lu[i * n + i];
    }
    cml_free(lu);
    cml_free(piv);
    return det;
}

/**
 * Least-squares solution of an overdetermined system A x = b (A is [m,n], m>=n) via the
 * normal equations A^T A x = A^T b. Returns x shaped like b ([n] or [n,k]), or NULL.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_lstsq(Tensor* a, Tensor* b) {
    if (!a || a->ndim != 2 || !b) {
        LOG_ERROR("tensor_lstsq: A must be a 2D matrix");
        return NULL;
    }
    int m = a->shape[0], n = a->shape[1];
    if (m < n || b->ndim < 1 || b->ndim > 2 || b->shape[0] != m) {
        LOG_ERROR("tensor_lstsq: need m>=n and b with leading dim m");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    int rhs    = (b->ndim == 2) ? b->shape[1] : 1;
    float* ata = cml_malloc((size_t)n * n * sizeof(float));
    float* atb = cml_malloc((size_t)n * rhs * sizeof(float));
    if (!ata || !atb) {
        cml_free(ata);
        cml_free(atb);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float s = 0.0f;
            for (int r = 0; r < m; r++)
                s += tensor_get_float(a, r * n + i) * tensor_get_float(a, r * n + j);
            ata[i * n + j] = s;
        }
    for (int i = 0; i < n; i++)
        for (int c = 0; c < rhs; c++) {
            float s = 0.0f;
            for (int r = 0; r < m; r++)
                s += tensor_get_float(a, r * n + i) * tensor_get_float(b, r * rhs + c);
            atb[i * rhs + c] = s;
        }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int ata_shape[] = {n, n};
    Tensor* ata_t   = tensor_from_floats(ata, ata_shape, 2, &config);
    int atb_ndim    = b->ndim;
    int atb_shape[] = {n, rhs};
    Tensor* atb_t   = tensor_from_floats(atb, atb_shape, atb_ndim, &config);
    Tensor* x       = (ata_t && atb_t) ? tensor_solve(ata_t, atb_t) : NULL;
    tensor_free(ata_t);
    tensor_free(atb_t);
    cml_free(ata);
    cml_free(atb);
    return x;
}

/**
 * Frobenius norm (square root of the sum of squared entries) of a tensor.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_matrix_norm(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data)
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        s += (double)v * (double)v;
    }
    return (float)sqrt(s);
}

static float sv_default_tol(int m, int n, const float* s, int k) {
    int big = m > n ? m : n;
    return (k > 0 ? s[0] : 0.0f) * (float)big * 1.1920929e-7f;
}

/**
 * Numerical rank: count of singular values above @p tol (tol<0 uses the default tolerance).
 * @param a (Tensor*)
 * @param tol (float)
 * @return (int)
 */
int tensor_matrix_rank(Tensor* a, float tol) {
    if (!a || a->ndim != 2)
        return 0;
    SVDResult svd = tensor_svd(a);
    if (!svd.S)
        return 0;
    int k         = svd.S->shape[0];
    float s0      = k > 0 ? tensor_get_float(svd.S, 0) : 0.0f;
    float use_tol = tol >= 0.0f ? tol : sv_default_tol(a->shape[0], a->shape[1], &s0, k);
    int rank      = 0;
    for (int i = 0; i < k; i++)
        if (tensor_get_float(svd.S, i) > use_tol)
            rank++;
    tensor_free(svd.U);
    tensor_free(svd.S);
    tensor_free(svd.Vt);
    return rank;
}

/**
 * Moore-Penrose pseudo-inverse [n,m] of an [m,n] matrix via its SVD.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_pinv(Tensor* a) {
    if (!a || a->ndim != 2) {
        LOG_ERROR("tensor_pinv: input must be a 2D matrix");
        return NULL;
    }
    int m = a->shape[0], n = a->shape[1];
    SVDResult svd = tensor_svd(a);
    if (!svd.U || !svd.S || !svd.Vt)
        return NULL;
    int k      = svd.S->shape[0];
    float s0   = k > 0 ? tensor_get_float(svd.S, 0) : 0.0f;
    float tol  = sv_default_tol(m, n, &s0, k);
    float* out = cml_calloc((size_t)n * m, sizeof(float));
    if (out) {
        for (int r = 0; r < k; r++) {
            float sr = tensor_get_float(svd.S, r);
            if (sr <= tol)
                continue;
            float inv = 1.0f / sr;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    out[i * m + j] += inv * tensor_get_float(svd.Vt, (size_t)r * n + i) *
                                      tensor_get_float(svd.U, (size_t)j * k + r);
        }
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]    = {n, m};
    Tensor* result = out ? tensor_from_floats(out, shape, 2, &config) : NULL;
    cml_free(out);
    tensor_free(svd.U);
    tensor_free(svd.S);
    tensor_free(svd.Vt);
    return result;
}

/**
 * Symmetric eigendecomposition via cyclic Jacobi rotations; eigenvalues ascending, with the
 * matching eigenvectors as columns. Fields are NULL on error.
 * @param a (Tensor*)
 * @return (EigResult)
 */
EigResult tensor_eigh(Tensor* a) {
    EigResult result = {NULL, NULL};
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_eigh: input must be a square matrix");
        return result;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return result;
    int n    = a->shape[0];
    float* A = cml_malloc((size_t)n * n * sizeof(float));
    float* V = cml_calloc((size_t)n * n, sizeof(float));
    if (!A || !V) {
        cml_free(A);
        cml_free(V);
        return result;
    }
    for (int i = 0; i < n * n; i++)
        A[i] = tensor_get_float(a, i);
    for (int i = 0; i < n; i++)
        V[i * n + i] = 1.0f;

    for (int sweep = 0; sweep < 100; sweep++) {
        float off = 0.0f;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++)
                off += A[p * n + q] * A[p * n + q];
        if (off < 1e-20f)
            break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                float apq = A[p * n + q];
                if (fabsf(apq) < 1e-20f)
                    continue;
                float app = A[p * n + p], aqq = A[q * n + q];
                float phi = 0.5f * atan2f(2.0f * apq, aqq - app);
                float c = cosf(phi), s = sinf(phi);
                for (int i = 0; i < n; i++) {
                    float aip = A[i * n + p], aiq = A[i * n + q];
                    A[i * n + p] = c * aip - s * aiq;
                    A[i * n + q] = s * aip + c * aiq;
                }
                for (int i = 0; i < n; i++) {
                    float api = A[p * n + i], aqi = A[q * n + i];
                    A[p * n + i] = c * api - s * aqi;
                    A[q * n + i] = s * api + c * aqi;
                }
                for (int i = 0; i < n; i++) {
                    float vip = V[i * n + p], viq = V[i * n + q];
                    V[i * n + p] = c * vip - s * viq;
                    V[i * n + q] = s * vip + c * viq;
                }
            }
        }
    }

    int* order = cml_malloc((size_t)n * sizeof(int));
    if (!order) {
        cml_free(A);
        cml_free(V);
        return result;
    }
    for (int i = 0; i < n; i++)
        order[i] = i;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (A[order[j] * n + order[j]] < A[order[i] * n + order[i]]) {
                int t    = order[i];
                order[i] = order[j];
                order[j] = t;
            }

    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    float* ev   = cml_malloc((size_t)n * sizeof(float));
    float* evec = cml_malloc((size_t)n * n * sizeof(float));
    if (ev && evec) {
        for (int i = 0; i < n; i++) {
            ev[i] = A[order[i] * n + order[i]];
            for (int r = 0; r < n; r++)
                evec[r * n + i] = V[r * n + order[i]];
        }
        int vshape[]   = {n};
        result.values  = tensor_from_floats(ev, vshape, 1, &config);
        int mshape[]   = {n, n};
        result.vectors = tensor_from_floats(evec, mshape, 2, &config);
        if (!result.values || !result.vectors) {
            tensor_free(result.values);
            tensor_free(result.vectors);
            result.values  = NULL;
            result.vectors = NULL;
        }
    }
    cml_free(ev);
    cml_free(evec);
    cml_free(order);
    cml_free(A);
    cml_free(V);
    return result;
}

/**
 * Sum of the main-diagonal entries of a 2D matrix (0 if not 2D).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_trace(Tensor* a) {
    if (!a || a->ndim != 2)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data)
        return 0.0f;
    int m = a->shape[0], n = a->shape[1];
    int diag = m < n ? m : n;
    double s = 0.0;
    for (int i = 0; i < diag; i++)
        s += (double)tensor_get_float(a, (size_t)i * n + i);
    return (float)s;
}

/**
 * Kronecker product of two 2D matrices: [ma,na] x [mb,nb] -> [ma*mb, na*nb].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_kron(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 2 || b->ndim != 2) {
        LOG_ERROR("tensor_kron: both inputs must be 2D matrices");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    int ma = a->shape[0], na = a->shape[1], mb = b->shape[0], nb = b->shape[1];
    int rows = ma * mb, cols = na * nb;
    float* out = cml_malloc((size_t)rows * cols * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < ma; i++)
        for (int j = 0; j < na; j++) {
            float av = tensor_get_float(a, (size_t)i * na + j);
            for (int k = 0; k < mb; k++)
                for (int l = 0; l < nb; l++)
                    out[(size_t)(i * mb + k) * cols + (j * nb + l)] =
                        av * tensor_get_float(b, (size_t)k * nb + l);
        }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]    = {rows, cols};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Cross product of two length-3 vectors, returned as a length-3 vector.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cross(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 1 || b->ndim != 1 || a->shape[0] != 3 || b->shape[0] != 3) {
        LOG_ERROR("tensor_cross: both inputs must be length-3 vectors");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    float ax = tensor_get_float(a, 0), ay = tensor_get_float(a, 1), az = tensor_get_float(a, 2);
    float bx = tensor_get_float(b, 0), by = tensor_get_float(b, 1), bz = tensor_get_float(b, 2);
    float out[3]        = {ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx};
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[] = {3};
    return tensor_from_floats(out, shape, 1, &config);
}

/**
 * Sign and log-absolute determinant of a square matrix via LU (stable where det overflows).
 * @param a (Tensor*)
 * @return (SlogdetResult)
 */
SlogdetResult tensor_slogdet(Tensor* a) {
    SlogdetResult r = {0.0f, -INFINITY};
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_slogdet: input must be a square matrix");
        return r;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return r;
    int n     = a->shape[0];
    float* lu = cml_malloc((size_t)n * n * sizeof(float));
    int* piv  = cml_malloc((size_t)n * sizeof(int));
    if (!lu || !piv) {
        cml_free(lu);
        cml_free(piv);
        return r;
    }
    for (int i = 0; i < n * n; i++)
        lu[i] = tensor_get_float(a, i);
    float sign;
    if (lu_decompose(lu, n, piv, &sign) == 0) {
        double logabs = 0.0;
        for (int i = 0; i < n; i++) {
            float d = lu[i * n + i];
            if (d < 0.0f)
                sign = -sign;
            logabs += log(fabs((double)d));
        }
        r.sign      = sign;
        r.logabsdet = (float)logabs;
    }
    cml_free(lu);
    cml_free(piv);
    return r;
}

/** Ascending comparator over floats for qsort (NaN sorts last). */
static int float_asc_cmp(const void* x, const void* y) {
    float a = *(const float*)x, b = *(const float*)y;
    if (a < b)
        return -1;
    if (a > b)
        return 1;
    return (a != a) - (b != b);
}

/** Linear-interpolated q-quantile of an ascending-sorted buffer (q in [0,1]). */
static float sorted_quantile(const float* sorted, int n, float q) {
    if (n == 1)
        return sorted[0];
    if (q <= 0.0f)
        return sorted[0];
    if (q >= 1.0f)
        return sorted[n - 1];
    float pos  = q * (n - 1);
    int lo     = (int)pos;
    float frac = pos - lo;
    return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

/** Sort all elements of @p a ascending into a fresh buffer; returns NULL if empty. */
static float* tensor_sorted_values(Tensor* a, int* count) {
    *count = 0;
    if (!a)
        return NULL;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return NULL;
    float* buf = cml_malloc(a->numel * sizeof(float));
    if (!buf)
        return NULL;
    for (size_t i = 0; i < a->numel; i++)
        buf[i] = tensor_get_float(a, i);
    qsort(buf, a->numel, sizeof(float), float_asc_cmp);
    *count = (int)a->numel;
    return buf;
}

/** Sorted unique values of @p a in a fresh buffer; returns NULL if empty. */
static float* sorted_unique_values(Tensor* a, int* count) {
    int n      = 0;
    float* buf = tensor_sorted_values(a, &n);
    if (!buf) {
        *count = 0;
        return NULL;
    }
    int u = 0;
    for (int i = 0; i < n; i++)
        if (i == 0 || buf[i] != buf[u - 1])
            buf[u++] = buf[i];
    *count = u;
    return buf;
}

/**
 * q-quantile (q in [0,1], linear interpolation, NumPy convention) over all elements.
 * @param a (Tensor*)
 * @param q (float)
 * @return (float)
 */
float tensor_quantile(Tensor* a, float q) {
    int n      = 0;
    float* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    float v = sorted_quantile(buf, n, q);
    cml_free(buf);
    return v;
}

/**
 * Median of all elements (linear interpolation for an even count); 0 if empty.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_median(Tensor* a) { return tensor_quantile(a, 0.5f); }

/**
 * p-th percentile (p in [0,100]) over all elements.
 * @param a (Tensor*)
 * @param p (float)
 * @return (float)
 */
float tensor_percentile(Tensor* a, float p) { return tensor_quantile(a, p / 100.0f); }

/**
 * Covariance matrix [v,v] of a 2D [v,obs] (rowvar true) or [obs,v] input; normalized by obs-1.
 * @param a (Tensor*)
 * @param rowvar (bool)
 * @return (Tensor*)
 */
Tensor* tensor_cov(Tensor* a, bool rowvar) {
    if (!a || a->ndim != 2) {
        LOG_ERROR("tensor_cov: input must be a 2D matrix");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int v    = rowvar ? a->shape[0] : a->shape[1];
    int obs  = rowvar ? a->shape[1] : a->shape[0];
    int cols = a->shape[1];
    if (obs < 2) {
        LOG_ERROR("tensor_cov: need at least 2 observations");
        return NULL;
    }
    float* mean = cml_calloc((size_t)v, sizeof(float));
    float* out  = cml_malloc((size_t)v * v * sizeof(float));
    if (!mean || !out) {
        cml_free(mean);
        cml_free(out);
        return NULL;
    }
#define AT(var, ob)                                                                                \
    tensor_get_float(a, rowvar ? (size_t)(var) * cols + (ob) : (size_t)(ob) * cols + (var))
    for (int i = 0; i < v; i++) {
        double s = 0.0;
        for (int o = 0; o < obs; o++)
            s += AT(i, o);
        mean[i] = (float)(s / obs);
    }
    for (int i = 0; i < v; i++)
        for (int j = i; j < v; j++) {
            double s = 0.0;
            for (int o = 0; o < obs; o++)
                s += ((double)AT(i, o) - mean[i]) * ((double)AT(j, o) - mean[j]);
            float c        = (float)(s / (obs - 1));
            out[i * v + j] = c;
            out[j * v + i] = c;
        }
#undef AT
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]    = {v, v};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(mean);
    cml_free(out);
    return result;
}

/**
 * Pearson correlation matrix [v,v], the covariance normalized to unit diagonal.
 * @param a (Tensor*)
 * @param rowvar (bool)
 * @return (Tensor*)
 */
Tensor* tensor_corrcoef(Tensor* a, bool rowvar) {
    Tensor* cov = tensor_cov(a, rowvar);
    if (!cov)
        return NULL;
    tensor_ensure_executed(cov);
    int v     = cov->shape[0];
    float* sd = cml_malloc((size_t)v * sizeof(float));
    if (!sd) {
        tensor_free(cov);
        return NULL;
    }
    for (int i = 0; i < v; i++)
        sd[i] = sqrtf(tensor_get_float(cov, (size_t)i * v + i));
    for (int i = 0; i < v; i++)
        for (int j = 0; j < v; j++) {
            float den = sd[i] * sd[j];
            float r   = den > 0.0f ? tensor_get_float(cov, (size_t)i * v + j) / den : 0.0f;
            tensor_set_float(cov, (size_t)i * v + j, r < -1.0f ? -1.0f : (r > 1.0f ? 1.0f : r));
        }
    cml_free(sd);
    return cov;
}

/** Make a 1-D float tensor from a buffer, matching @p ref's dtype/device. */
static Tensor* tensor_vec_like(const float* data, int n, Tensor* ref) {
    TensorConfig config = {
        .dtype = ref->dtype, .device = ref->device, .has_dtype = true, .has_device = true};
    int shape[] = {n};
    return tensor_from_floats(data, shape, 1, &config);
}

/**
 * n-th discrete difference of a 1-D tensor (out[i]=a[i+1]-a[i], applied n times).
 * @param a (Tensor*)
 * @param n (int)
 * @return (Tensor*)
 */
Tensor* tensor_diff(Tensor* a, int n) {
    if (!a || a->ndim != 1 || n < 0) {
        LOG_ERROR("tensor_diff: input must be a 1-D tensor and n>=0");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int len    = a->shape[0];
    float* cur = cml_malloc((size_t)len * sizeof(float));
    if (!cur)
        return NULL;
    for (int i = 0; i < len; i++)
        cur[i] = tensor_get_float(a, i);
    for (int k = 0; k < n && len > 0; k++) {
        for (int i = 0; i < len - 1; i++)
            cur[i] = cur[i + 1] - cur[i];
        len--;
    }
    Tensor* out = tensor_vec_like(cur, len < 0 ? 0 : len, a);
    cml_free(cur);
    return out;
}

/**
 * Outer product of two 1-D vectors: [len(a), len(b)] with out[i,j]=a[i]*b[j].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_outer(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 1 || b->ndim != 1) {
        LOG_ERROR("tensor_outer: both inputs must be 1-D vectors");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    int m = a->shape[0], n = b->shape[0];
    float* out = cml_malloc((size_t)m * n * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < m; i++) {
        float ai = tensor_get_float(a, i);
        for (int j = 0; j < n; j++)
            out[(size_t)i * n + j] = ai * tensor_get_float(b, j);
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]    = {m, n};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Tile a 1-D tensor `reps` times end to end, returning [len(a)*reps].
 * @param a (Tensor*)
 * @param reps (int)
 * @return (Tensor*)
 */
Tensor* tensor_tile(Tensor* a, int reps) {
    if (!a || a->ndim != 1 || reps < 0) {
        LOG_ERROR("tensor_tile: input must be a 1-D tensor and reps>=0");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int len    = a->shape[0];
    float* out = cml_malloc((size_t)len * reps * sizeof(float) + 1);
    if (!out)
        return NULL;
    for (int r = 0; r < reps; r++)
        for (int i = 0; i < len; i++)
            out[(size_t)r * len + i] = tensor_get_float(a, i);
    Tensor* result = tensor_vec_like(out, len * reps, a);
    cml_free(out);
    return result;
}

/**
 * Sorted unique values of all elements, returned as a 1-D tensor.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_unique(Tensor* a) {
    int u      = 0;
    float* buf = sorted_unique_values(a, &u);
    if (!buf)
        return NULL;
    Tensor* out = tensor_vec_like(buf, u, a);
    cml_free(buf);
    return out;
}

/**
 * Trapezoidal integral of a 1-D tensor with uniform spacing `dx`.
 * @param y (Tensor*)
 * @param dx (float)
 * @return (float)
 */
float tensor_trapz(Tensor* y, float dx) {
    if (!y || y->ndim != 1)
        return 0.0f;
    tensor_ensure_executed(y);
    if (!y->data || y->shape[0] < 2)
        return 0.0f;
    int n    = y->shape[0];
    double s = 0.0;
    for (int i = 0; i < n - 1; i++)
        s += (double)tensor_get_float(y, i) + tensor_get_float(y, i + 1);
    return (float)(s * 0.5 * dx);
}

/**
 * Vandermonde matrix [len(x), N] of a 1-D x; column j is x^(N-1-j), or x^j when increasing.
 * @param x (Tensor*)
 * @param N (int)
 * @param increasing (bool)
 * @return (Tensor*)
 */
Tensor* tensor_vander(Tensor* x, int N, bool increasing) {
    if (!x || x->ndim != 1 || N < 1) {
        LOG_ERROR("tensor_vander: x must be 1-D and N>=1");
        return NULL;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return NULL;
    int m      = x->shape[0];
    float* out = cml_malloc((size_t)m * N * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < m; i++) {
        float xi = tensor_get_float(x, i);
        for (int j = 0; j < N; j++) {
            int power              = increasing ? j : (N - 1 - j);
            out[(size_t)i * N + j] = powf(xi, (float)power);
        }
    }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    int shape[]    = {m, N};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Least-squares polynomial fit of degree `deg`; coefficients [deg+1], highest power first.
 * @param x (Tensor*)
 * @param y (Tensor*)
 * @param deg (int)
 * @return (Tensor*)
 */
Tensor* tensor_polyfit(Tensor* x, Tensor* y, int deg) {
    if (!x || !y || x->ndim != 1 || y->ndim != 1 || x->shape[0] != y->shape[0] || deg < 0) {
        LOG_ERROR("tensor_polyfit: x,y must be 1-D of equal length and deg>=0");
        return NULL;
    }
    Tensor* vander = tensor_vander(x, deg + 1, false);
    if (!vander)
        return NULL;
    Tensor* coeffs = tensor_lstsq(vander, y);
    tensor_free(vander);
    return coeffs;
}

/**
 * Evaluate a polynomial (coefficients highest power first) at each element of x (Horner).
 * @param coeffs (Tensor*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_polyval(Tensor* coeffs, Tensor* x) {
    if (!coeffs || !x || coeffs->ndim != 1) {
        LOG_ERROR("tensor_polyval: coeffs must be 1-D");
        return NULL;
    }
    tensor_ensure_executed(coeffs);
    tensor_ensure_executed(x);
    if (!coeffs->data || !x->data)
        return NULL;
    int nc     = coeffs->shape[0];
    float* out = cml_malloc(x->numel * sizeof(float));
    if (!out)
        return NULL;
    for (size_t i = 0; i < x->numel; i++) {
        float xi  = tensor_get_float(x, i);
        float acc = 0.0f;
        for (int c = 0; c < nc; c++)
            acc = acc * xi + tensor_get_float(coeffs, c);
        out[i] = acc;
    }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, x->shape, x->ndim, &config);
    cml_free(out);
    return result;
}

/** Central moments m2, m3, m4 and the mean of all elements, accumulated in double. */
static void central_moments(Tensor* a, double* mean, double* m2, double* m3, double* m4) {
    size_t n  = a->numel;
    double mu = 0.0;
    for (size_t i = 0; i < n; i++)
        mu += tensor_get_float(a, i);
    mu /= (double)n;
    double s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d  = (double)tensor_get_float(a, i) - mu;
        double d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    *mean = mu;
    *m2   = s2 / n;
    *m3   = s3 / n;
    *m4   = s4 / n;
}

/**
 * Fisher-Pearson sample skewness m3 / m2^1.5 over all elements (biased, SciPy default).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_skewness(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return 0.0f;
    double mean, m2, m3, m4;
    central_moments(a, &mean, &m2, &m3, &m4);
    return m2 > 0.0 ? (float)(m3 / pow(m2, 1.5)) : 0.0f;
}

/**
 * Excess kurtosis m4 / m2^2 - 3 over all elements (biased, SciPy default).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_kurtosis(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return 0.0f;
    double mean, m2, m3, m4;
    central_moments(a, &mean, &m2, &m3, &m4);
    return m2 > 0.0 ? (float)(m4 / (m2 * m2) - 3.0) : 0.0f;
}

/**
 * Element-wise z-score (x-mean)/std over all elements (population std, ddof=0).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_zscore(Tensor* a) {
    if (!a)
        return NULL;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return NULL;
    double mean, m2, m3, m4;
    central_moments(a, &mean, &m2, &m3, &m4);
    float sd   = (float)sqrt(m2);
    float* out = cml_malloc(a->numel * sizeof(float));
    if (!out)
        return NULL;
    for (size_t i = 0; i < a->numel; i++)
        out[i] = sd > 0.0f ? (float)((tensor_get_float(a, i) - mean) / sd) : 0.0f;
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, a->shape, a->ndim, &config);
    cml_free(out);
    return result;
}

/**
 * Mean of all elements ignoring NaN (0 if all NaN).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_nanmean(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data)
        return 0.0f;
    double s   = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v == v) {
            s += v;
            cnt++;
        }
    }
    return cnt ? (float)(s / cnt) : 0.0f;
}

/**
 * Sum of all elements ignoring NaN.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_nansum(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data)
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v == v)
            s += v;
    }
    return (float)s;
}

/**
 * Per-column standardization (x-mean)/std of a 2D [samples,features] matrix (population std).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_standard_scale(Tensor* x) {
    if (!x || x->ndim != 2) {
        LOG_ERROR("tensor_standard_scale: input must be a 2D matrix");
        return NULL;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return NULL;
    int n = x->shape[0], f = x->shape[1];
    float* out = cml_malloc((size_t)n * f * sizeof(float));
    if (!out)
        return NULL;
    for (int c = 0; c < f; c++) {
        double mu = 0.0;
        for (int r = 0; r < n; r++)
            mu += tensor_get_float(x, (size_t)r * f + c);
        mu /= n;
        double var = 0.0;
        for (int r = 0; r < n; r++) {
            double d = tensor_get_float(x, (size_t)r * f + c) - mu;
            var += d * d;
        }
        float sd = (float)sqrt(var / n);
        for (int r = 0; r < n; r++) {
            float v                = tensor_get_float(x, (size_t)r * f + c);
            out[(size_t)r * f + c] = sd > 0.0f ? (float)((v - mu) / sd) : 0.0f;
        }
    }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, x->shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Per-column min-max scaling to [0,1] of a 2D [samples,features] matrix.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_minmax_scale(Tensor* x) {
    if (!x || x->ndim != 2) {
        LOG_ERROR("tensor_minmax_scale: input must be a 2D matrix");
        return NULL;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return NULL;
    int n = x->shape[0], f = x->shape[1];
    float* out = cml_malloc((size_t)n * f * sizeof(float));
    if (!out)
        return NULL;
    for (int c = 0; c < f; c++) {
        float lo = tensor_get_float(x, c), hi = lo;
        for (int r = 1; r < n; r++) {
            float v = tensor_get_float(x, (size_t)r * f + c);
            if (v < lo)
                lo = v;
            if (v > hi)
                hi = v;
        }
        float range = hi - lo;
        for (int r = 0; r < n; r++) {
            float v                = tensor_get_float(x, (size_t)r * f + c);
            out[(size_t)r * f + c] = range > 0.0f ? (v - lo) / range : 0.0f;
        }
    }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, x->shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Per-column robust scaling (x-median)/IQR of a 2D [samples,features] matrix.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_robust_scale(Tensor* x) {
    if (!x || x->ndim != 2) {
        LOG_ERROR("tensor_robust_scale: input must be a 2D matrix");
        return NULL;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return NULL;
    int n = x->shape[0], f = x->shape[1];
    float* out = cml_malloc((size_t)n * f * sizeof(float));
    float* col = cml_malloc((size_t)n * sizeof(float));
    if (!out || !col) {
        cml_free(out);
        cml_free(col);
        return NULL;
    }
    for (int c = 0; c < f; c++) {
        for (int r = 0; r < n; r++)
            col[r] = tensor_get_float(x, (size_t)r * f + c);
        qsort(col, n, sizeof(float), float_asc_cmp);
        float med = sorted_quantile(col, n, 0.5f);
        float iqr = sorted_quantile(col, n, 0.75f) - sorted_quantile(col, n, 0.25f);
        for (int r = 0; r < n; r++) {
            float v                = tensor_get_float(x, (size_t)r * f + c);
            out[(size_t)r * f + c] = iqr > 0.0f ? (v - med) / iqr : 0.0f;
        }
    }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, x->shape, 2, &config);
    cml_free(out);
    cml_free(col);
    return result;
}

/**
 * Per-row L2 normalization of a 2D [samples,features] matrix (zero rows stay zero).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_normalize_l2(Tensor* x) {
    if (!x || x->ndim != 2) {
        LOG_ERROR("tensor_normalize_l2: input must be a 2D matrix");
        return NULL;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return NULL;
    int n = x->shape[0], f = x->shape[1];
    float* out = cml_malloc((size_t)n * f * sizeof(float));
    if (!out)
        return NULL;
    for (int r = 0; r < n; r++) {
        double sq = 0.0;
        for (int c = 0; c < f; c++) {
            float v = tensor_get_float(x, (size_t)r * f + c);
            sq += (double)v * v;
        }
        float norm = (float)sqrt(sq);
        for (int c = 0; c < f; c++) {
            float v                = tensor_get_float(x, (size_t)r * f + c);
            out[(size_t)r * f + c] = norm > 0.0f ? v / norm : 0.0f;
        }
    }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, x->shape, 2, &config);
    cml_free(out);
    return result;
}

/** Validate two equal-length 1-D vectors and expose their length, else return 0. */
static int vec_pair(Tensor* a, Tensor* b, int* n) {
    if (!a || !b || a->ndim != 1 || b->ndim != 1 || a->shape[0] != b->shape[0])
        return 0;
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return 0;
    *n = a->shape[0];
    return 1;
}

/**
 * Cosine similarity a.b / (|a||b|) of two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_cosine_similarity(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        double x = tensor_get_float(a, i), y = tensor_get_float(b, i);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    double den = sqrt(na) * sqrt(nb);
    return den > 0.0 ? (float)(dot / den) : 0.0f;
}

/**
 * Euclidean (L2) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_euclidean_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)tensor_get_float(a, i) - tensor_get_float(b, i);
        s += d * d;
    }
    return (float)sqrt(s);
}

/**
 * Manhattan (L1) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_manhattan_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += fabs((double)tensor_get_float(a, i) - tensor_get_float(b, i));
    return (float)s;
}

/**
 * Pairwise Euclidean distances [m,n] between rows of [m,d] a and [n,d] b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cdist(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[1]) {
        LOG_ERROR("tensor_cdist: inputs must be [m,d] and [n,d] with matching d");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    int m = a->shape[0], n = b->shape[0], d = a->shape[1];
    float* out = cml_malloc((size_t)m * n * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < d; k++) {
                double diff = (double)tensor_get_float(a, (size_t)i * d + k) -
                              tensor_get_float(b, (size_t)j * d + k);
                s += diff * diff;
            }
            out[(size_t)i * n + j] = (float)sqrt(s);
        }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]    = {m, n};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Principal component analysis of a 2D [samples,features] matrix via covariance eigendecomposition.
 * @param x (Tensor*)
 * @param n_components (int)
 * @return (PCAResult)
 */
PCAResult tensor_pca(Tensor* x, int n_components) {
    PCAResult result = {NULL, NULL, NULL};
    if (!x || x->ndim != 2 || n_components < 1 || n_components > x->shape[1]) {
        LOG_ERROR("tensor_pca: need a 2D matrix and 1 <= n_components <= features");
        return result;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return result;
    int ns = x->shape[0], d = x->shape[1];
    Tensor* cov = tensor_cov(x, false);
    if (!cov)
        return result;
    EigResult eig = tensor_eigh(cov);
    tensor_free(cov);
    if (!eig.values || !eig.vectors) {
        tensor_free(eig.values);
        tensor_free(eig.vectors);
        return result;
    }
    double total = 0.0;
    for (int i = 0; i < d; i++) {
        float ev = tensor_get_float(eig.values, i);
        total += ev > 0.0f ? ev : 0.0f;
    }

    float* mean  = cml_calloc((size_t)d, sizeof(float));
    float* comp  = cml_malloc((size_t)n_components * d * sizeof(float));
    float* ratio = cml_malloc((size_t)n_components * sizeof(float));
    float* trans = cml_malloc((size_t)ns * n_components * sizeof(float));
    if (!mean || !comp || !ratio || !trans) {
        cml_free(mean);
        cml_free(comp);
        cml_free(ratio);
        cml_free(trans);
        tensor_free(eig.values);
        tensor_free(eig.vectors);
        return result;
    }
    for (int c = 0; c < d; c++) {
        double mu = 0.0;
        for (int r = 0; r < ns; r++)
            mu += tensor_get_float(x, (size_t)r * d + c);
        mean[c] = (float)(mu / ns);
    }
    for (int p = 0; p < n_components; p++) {
        int col  = d - 1 - p;
        ratio[p] = total > 0.0 ? (float)(tensor_get_float(eig.values, col) / total) : 0.0f;
        for (int c = 0; c < d; c++)
            comp[(size_t)p * d + c] = tensor_get_float(eig.vectors, (size_t)c * d + col);
    }
    for (int r = 0; r < ns; r++)
        for (int p = 0; p < n_components; p++) {
            double s = 0.0;
            for (int c = 0; c < d; c++)
                s += ((double)tensor_get_float(x, (size_t)r * d + c) - mean[c]) *
                     comp[(size_t)p * d + c];
            trans[(size_t)r * n_components + p] = (float)s;
        }
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    int cshape[]                    = {n_components, d};
    int rshape[]                    = {n_components};
    int tshape[]                    = {ns, n_components};
    result.components               = tensor_from_floats(comp, cshape, 2, &config);
    result.explained_variance_ratio = tensor_from_floats(ratio, rshape, 1, &config);
    result.transformed              = tensor_from_floats(trans, tshape, 2, &config);
    cml_free(mean);
    cml_free(comp);
    cml_free(ratio);
    cml_free(trans);
    tensor_free(eig.values);
    tensor_free(eig.vectors);
    return result;
}

/** Whether a value exists in an ascending-sorted buffer (binary search). */
static int sorted_contains(const float* s, int n, float v) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (s[mid] == v)
            return 1;
        if (s[mid] < v)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return 0;
}

/**
 * Sorted values common to both 1-D tensors (unique).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_intersect1d(Tensor* a, Tensor* b) {
    int na = 0, nb = 0;
    float* ua = sorted_unique_values(a, &na);
    float* ub = sorted_unique_values(b, &nb);
    if (!ua || !ub) {
        cml_free(ua);
        cml_free(ub);
        return NULL;
    }
    float* out = cml_malloc((size_t)(na < nb ? na : nb) * sizeof(float) + 1);
    if (!out) {
        cml_free(ua);
        cml_free(ub);
        return NULL;
    }
    int k = 0;
    for (int i = 0, j = 0; i < na && j < nb;) {
        if (ua[i] < ub[j])
            i++;
        else if (ua[i] > ub[j])
            j++;
        else
            out[k++] = ua[i++], j++;
    }
    Tensor* result = tensor_vec_like(out, k, a);
    cml_free(ua);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Sorted union of the unique values of two 1-D tensors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_union1d(Tensor* a, Tensor* b) {
    int na = 0, nb = 0;
    float* ua = sorted_unique_values(a, &na);
    float* ub = sorted_unique_values(b, &nb);
    if (!ua || !ub) {
        cml_free(ua);
        cml_free(ub);
        return NULL;
    }
    float* out = cml_malloc((size_t)(na + nb) * sizeof(float) + 1);
    if (!out) {
        cml_free(ua);
        cml_free(ub);
        return NULL;
    }
    int k = 0, i = 0, j = 0;
    while (i < na || j < nb) {
        float v;
        if (j >= nb || (i < na && ua[i] < ub[j]))
            v = ua[i++];
        else if (i >= na || ub[j] < ua[i])
            v = ub[j++];
        else {
            v = ua[i++];
            j++;
        }
        if (k == 0 || out[k - 1] != v)
            out[k++] = v;
    }
    Tensor* result = tensor_vec_like(out, k, a);
    cml_free(ua);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Sorted unique values present in a but not in b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_setdiff1d(Tensor* a, Tensor* b) {
    int na = 0, nb = 0;
    float* ua = sorted_unique_values(a, &na);
    float* ub = sorted_unique_values(b, &nb);
    if (!ua) {
        cml_free(ub);
        return NULL;
    }
    float* out = cml_malloc((size_t)na * sizeof(float) + 1);
    if (!out) {
        cml_free(ua);
        cml_free(ub);
        return NULL;
    }
    int k = 0;
    for (int i = 0; i < na; i++)
        if (!ub || !sorted_contains(ub, nb, ua[i]))
            out[k++] = ua[i];
    Tensor* result = tensor_vec_like(out, k, a);
    cml_free(ua);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Membership mask (1.0/0.0) the shape of a, marking elements that appear in b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_isin(Tensor* a, Tensor* b) {
    if (!a)
        return NULL;
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int nb     = 0;
    float* ub  = sorted_unique_values(b, &nb);
    float* out = cml_malloc(a->numel * sizeof(float));
    if (!out) {
        cml_free(ub);
        return NULL;
    }
    for (size_t i = 0; i < a->numel; i++)
        out[i] = (ub && sorted_contains(ub, nb, tensor_get_float(a, i))) ? 1.0f : 0.0f;
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, a->shape, a->ndim, &config);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Peak-to-peak range (max - min) over all elements.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_ptp(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return 0.0f;
    float lo = tensor_get_float(a, 0), hi = lo;
    for (size_t i = 1; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v < lo)
            lo = v;
        if (v > hi)
            hi = v;
    }
    return hi - lo;
}

/**
 * Interquartile range Q3 - Q1 over all elements (linear interpolation).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_iqr(Tensor* a) { return tensor_quantile(a, 0.75f) - tensor_quantile(a, 0.25f); }

/**
 * Most frequent value over all elements (smallest value on ties).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_mode(Tensor* a) {
    int n      = 0;
    float* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    float best     = buf[0];
    int best_count = 1, run = 1;
    for (int i = 1; i < n; i++) {
        run = (buf[i] == buf[i - 1]) ? run + 1 : 1;
        if (run > best_count) {
            best_count = run;
            best       = buf[i];
        }
    }
    cml_free(buf);
    return best;
}

/**
 * Shannon entropy of elements treated as a distribution (normalized to sum 1); base<=0 uses e.
 * @param a (Tensor*)
 * @param base (float)
 * @return (float)
 */
float tensor_entropy(Tensor* a, float base) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v > 0.0f)
            sum += v;
    }
    if (sum <= 0.0)
        return 0.0f;
    double h = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v > 0.0f) {
            double p = v / sum;
            h -= p * log(p);
        }
    }
    if (base > 0.0f)
        h /= log((double)base);
    return (float)h;
}

/**
 * Geometric mean exp(mean(log x)) over all elements (requires positive values).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_gmean(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v <= 0.0f) {
            LOG_ERROR("tensor_gmean: all values must be positive");
            return 0.0f;
        }
        s += log((double)v);
    }
    return (float)exp(s / a->numel);
}

/**
 * Harmonic mean n / sum(1/x) over all elements (requires positive values).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_hmean(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (v <= 0.0f) {
            LOG_ERROR("tensor_hmean: all values must be positive");
            return 0.0f;
        }
        s += 1.0 / v;
    }
    return (float)(a->numel / s);
}

/**
 * Rolling window sum of a 1-D tensor, returning [n-window+1].
 * @param a (Tensor*)
 * @param window (int)
 * @return (Tensor*)
 */
Tensor* tensor_rolling_sum(Tensor* a, int window) {
    if (!a || a->ndim != 1 || window < 1 || window > a->shape[0]) {
        LOG_ERROR("tensor_rolling_sum: need a 1-D tensor and 1 <= window <= length");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int n      = a->shape[0];
    int out_n  = n - window + 1;
    float* out = cml_malloc((size_t)out_n * sizeof(float));
    if (!out)
        return NULL;
    double acc = 0.0;
    for (int i = 0; i < window; i++)
        acc += tensor_get_float(a, i);
    out[0] = (float)acc;
    for (int i = 1; i < out_n; i++) {
        acc += (double)tensor_get_float(a, i + window - 1) - tensor_get_float(a, i - 1);
        out[i] = (float)acc;
    }
    Tensor* result = tensor_vec_like(out, out_n, a);
    cml_free(out);
    return result;
}

/**
 * Rolling window mean of a 1-D tensor, returning [n-window+1].
 * @param a (Tensor*)
 * @param window (int)
 * @return (Tensor*)
 */
Tensor* tensor_rolling_mean(Tensor* a, int window) {
    Tensor* s = tensor_rolling_sum(a, window);
    if (!s)
        return NULL;
    tensor_ensure_executed(s);
    for (size_t i = 0; i < s->numel; i++)
        tensor_set_float(s, i, tensor_get_float(s, i) / (float)window);
    return s;
}

/**
 * Exponentially weighted moving average of a 1-D tensor (y[i]=alpha*x[i]+(1-alpha)*y[i-1]).
 * @param a (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* tensor_ewma(Tensor* a, float alpha) {
    if (!a || a->ndim != 1 || alpha <= 0.0f || alpha > 1.0f) {
        LOG_ERROR("tensor_ewma: need a 1-D tensor and alpha in (0,1]");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int n = a->shape[0];
    if (n < 1) {
        LOG_ERROR("tensor_ewma: input must be non-empty");
        return NULL;
    }
    float* out = cml_malloc((size_t)n * sizeof(float));
    if (!out)
        return NULL;
    double y = tensor_get_float(a, 0);
    out[0]   = (float)y;
    for (int i = 1; i < n; i++) {
        y      = alpha * (double)tensor_get_float(a, i) + (1.0 - alpha) * y;
        out[i] = (float)y;
    }
    Tensor* result = tensor_vec_like(out, n, a);
    cml_free(out);
    return result;
}

/** Cumulative max (keep_max true) or min over all elements, same shape as input. */
static Tensor* tensor_cumextremum(Tensor* a, int keep_max) {
    if (!a)
        return NULL;
    tensor_ensure_executed(a);
    if (!a->data || a->numel == 0)
        return NULL;
    float* out = cml_malloc(a->numel * sizeof(float));
    if (!out)
        return NULL;
    float run = tensor_get_float(a, 0);
    out[0]    = run;
    for (size_t i = 1; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        run     = keep_max ? (v > run ? v : run) : (v < run ? v : run);
        out[i]  = run;
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, a->shape, a->ndim, &config);
    cml_free(out);
    return result;
}

/**
 * Cumulative maximum over all elements (flattened), same shape as input.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cummax(Tensor* a) { return tensor_cumextremum(a, 1); }

/**
 * Cumulative minimum over all elements (flattened), same shape as input.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cummin(Tensor* a) { return tensor_cumextremum(a, 0); }

/** Multiply two row-major square n x n float matrices into C (C must not alias A or B). */
static void square_matmul(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++)
                s += (double)A[i * n + k] * B[k * n + j];
            C[i * n + j] = (float)s;
        }
}

/**
 * Integer matrix power a^p of a square matrix (p<0 uses the inverse; p=0 is the identity).
 * @param a (Tensor*)
 * @param p (int)
 * @return (Tensor*)
 */
Tensor* tensor_matrix_power(Tensor* a, int p) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_matrix_power: input must be a square matrix");
        return NULL;
    }
    int n          = a->shape[0];
    Tensor* base_t = NULL;
    if (p == INT_MIN) {
        LOG_ERROR("tensor_matrix_power: exponent out of range");
        return NULL;
    }
    if (p < 0) {
        base_t = tensor_inverse(a);
        if (!base_t)
            return NULL;
        tensor_ensure_executed(base_t);
        p = -p;
    } else {
        tensor_ensure_executed(a);
        if (!a->data)
            return NULL;
    }
    Tensor* src = base_t ? base_t : a;
    float* base = cml_malloc((size_t)n * n * sizeof(float));
    float* acc  = cml_malloc((size_t)n * n * sizeof(float));
    float* tmp  = cml_malloc((size_t)n * n * sizeof(float));
    if (!base || !acc || !tmp) {
        cml_free(base);
        cml_free(acc);
        cml_free(tmp);
        tensor_free(base_t);
        return NULL;
    }
    for (int i = 0; i < n * n; i++)
        base[i] = tensor_get_float(src, i);
    for (int i = 0; i < n * n; i++)
        acc[i] = 0.0f;
    for (int i = 0; i < n; i++)
        acc[i * n + i] = 1.0f;
    while (p > 0) {
        if (p & 1) {
            square_matmul(acc, base, tmp, n);
            float* t = acc;
            acc      = tmp;
            tmp      = t;
        }
        p >>= 1;
        if (p > 0) {
            square_matmul(base, base, tmp, n);
            float* t = base;
            base     = tmp;
            tmp      = t;
        }
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]    = {n, n};
    Tensor* result = tensor_from_floats(acc, shape, 2, &config);
    cml_free(base);
    cml_free(acc);
    cml_free(tmp);
    tensor_free(base_t);
    return result;
}

/**
 * 2-norm condition number (ratio of largest to smallest singular value) of a matrix.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_cond(Tensor* a) {
    if (!a || a->ndim != 2)
        return 0.0f;
    SVDResult svd = tensor_svd(a);
    if (!svd.S)
        return 0.0f;
    int k        = svd.S->shape[0];
    float s_max  = k > 0 ? tensor_get_float(svd.S, 0) : 0.0f;
    float s_min  = k > 0 ? tensor_get_float(svd.S, (size_t)k - 1) : 0.0f;
    float result = (k > 0 && s_min > 0.0f) ? s_max / s_min : INFINITY;
    tensor_free(svd.U);
    tensor_free(svd.S);
    tensor_free(svd.Vt);
    return result;
}

/**
 * Solve a triangular system A x = b by substitution (lower true = forward, else back).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param lower (bool)
 * @return (Tensor*)
 */
Tensor* tensor_solve_triangular(Tensor* a, Tensor* b, bool lower) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1] || !b) {
        LOG_ERROR("tensor_solve_triangular: A must be a square matrix");
        return NULL;
    }
    int n = a->shape[0];
    if (b->ndim < 1 || b->ndim > 2 || b->shape[0] != n) {
        LOG_ERROR("tensor_solve_triangular: b must be [n] or [n,k] matching A");
        return NULL;
    }
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return NULL;
    int rhs    = (b->ndim == 2) ? b->shape[1] : 1;
    float* out = cml_malloc((size_t)n * rhs * sizeof(float));
    if (!out)
        return NULL;
    for (int c = 0; c < rhs; c++) {
        if (lower) {
            for (int i = 0; i < n; i++) {
                double s = tensor_get_float(b, (size_t)i * rhs + c);
                for (int j = 0; j < i; j++)
                    s -= (double)tensor_get_float(a, (size_t)i * n + j) * out[(size_t)j * rhs + c];
                out[(size_t)i * rhs + c] = (float)(s / tensor_get_float(a, (size_t)i * n + i));
            }
        } else {
            for (int i = n - 1; i >= 0; i--) {
                double s = tensor_get_float(b, (size_t)i * rhs + c);
                for (int j = i + 1; j < n; j++)
                    s -= (double)tensor_get_float(a, (size_t)i * n + j) * out[(size_t)j * rhs + c];
                out[(size_t)i * rhs + c] = (float)(s / tensor_get_float(a, (size_t)i * n + i));
            }
        }
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, b->shape, b->ndim, &config);
    cml_free(out);
    return result;
}

/**
 * Matrix exponential of a square matrix via scaling-and-squaring with a Taylor series.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_expm(Tensor* a) {
    if (!a || a->ndim != 2 || a->shape[0] != a->shape[1]) {
        LOG_ERROR("tensor_expm: input must be a square matrix");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    int n       = a->shape[0];
    size_t nn   = (size_t)n * n;
    double norm = 0.0;
    for (int i = 0; i < n; i++) {
        double row = 0.0;
        for (int j = 0; j < n; j++)
            row += fabs((double)tensor_get_float(a, (size_t)i * n + j));
        if (row > norm)
            norm = row;
    }
    if (!isfinite(norm)) {
        LOG_ERROR("tensor_expm: input has non-finite entries");
        return NULL;
    }
    int s = 0;
    while (norm > 0.5) {
        norm *= 0.5;
        s++;
    }
    float scale = ldexpf(1.0f, -s);

    float* scaled = cml_malloc(nn * sizeof(float));
    float* term   = cml_malloc(nn * sizeof(float));
    float* result = cml_malloc(nn * sizeof(float));
    float* tmp    = cml_malloc(nn * sizeof(float));
    if (!scaled || !term || !result || !tmp) {
        cml_free(scaled);
        cml_free(term);
        cml_free(result);
        cml_free(tmp);
        return NULL;
    }
    for (int i = 0; i < n * n; i++) {
        scaled[i] = tensor_get_float(a, i) * scale;
        result[i] = 0.0f;
        term[i]   = 0.0f;
    }
    for (int i = 0; i < n; i++) {
        result[i * n + i] = 1.0f;
        term[i * n + i]   = 1.0f;
    }
    for (int k = 1; k <= 18; k++) {
        square_matmul(term, scaled, tmp, n);
        float inv_k = 1.0f / (float)k;
        for (int i = 0; i < n * n; i++) {
            term[i] = tmp[i] * inv_k;
            result[i] += term[i];
        }
    }
    for (int step = 0; step < s; step++) {
        square_matmul(result, result, tmp, n);
        float* t = result;
        result   = tmp;
        tmp      = t;
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[]  = {n, n};
    Tensor* outt = tensor_from_floats(result, shape, 2, &config);
    cml_free(scaled);
    cml_free(term);
    cml_free(result);
    cml_free(tmp);
    return outt;
}

/** Digamma (psi) via recurrence up to 6 then the standard asymptotic expansion. */
static float digamma_scalar(float x) {
    double r = 0.0, v = x;
    while (v < 6.0) {
        r -= 1.0 / v;
        v += 1.0;
    }
    double f = 1.0 / (v * v);
    r += log(v) - 0.5 / v - f * (1.0 / 12.0 - f * (1.0 / 120.0 - f * (1.0 / 252.0)));
    return (float)r;
}

static float logit_scalar(float p) { return logf(p / (1.0f - p)); }

/** Apply a scalar function to every element, returning a new tensor shaped like @p a. */
static Tensor* elementwise_map(Tensor* a, float (*fn)(float)) {
    if (!a)
        return NULL;
    cml_begin_eager_realize();
    tensor_ensure_executed(a);
    cml_end_eager_realize();
    if (!a->data)
        return NULL;
    float* out = cml_malloc(a->numel * sizeof(float));
    if (!out)
        return NULL;
    for (size_t i = 0; i < a->numel; i++)
        out[i] = fn(tensor_get_float(a, i));
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, a->shape, a->ndim, &config);
    cml_free(out);
    return result;
}

/**
 * Complementary error function erfc applied element-wise (lazy, via uop_erfc).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_erfc(Tensor* a) { return uop_erfc(a); }

/**
 * Natural log of the absolute gamma function applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_lgamma(Tensor* a) { return elementwise_map(a, lgammaf); }

/**
 * Digamma (psi) function applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_digamma(Tensor* a) { return elementwise_map(a, digamma_scalar); }

/**
 * Logit log(p/(1-p)) applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_logit(Tensor* a) { return elementwise_map(a, logit_scalar); }

/**
 * Toeplitz matrix [len(c), len(r)] with first column c and first row r.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_toeplitz(Tensor* c, Tensor* r) {
    if (!c || !r || c->ndim != 1 || r->ndim != 1) {
        LOG_ERROR("tensor_toeplitz: c and r must be 1-D");
        return NULL;
    }
    tensor_ensure_executed(c);
    tensor_ensure_executed(r);
    if (!c->data || !r->data)
        return NULL;
    int m = c->shape[0], n = r->shape[0];
    float* out = cml_malloc((size_t)m * n * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            out[(size_t)i * n + j] =
                i >= j ? tensor_get_float(c, i - j) : tensor_get_float(r, j - i);
    TensorConfig config = {
        .dtype = c->dtype, .device = c->device, .has_dtype = true, .has_device = true};
    int shape[]    = {m, n};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Circulant matrix [n,n] whose first column is c (column j is c rotated down by j).
 * @param c (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_circulant(Tensor* c) {
    if (!c || c->ndim != 1) {
        LOG_ERROR("tensor_circulant: c must be 1-D");
        return NULL;
    }
    tensor_ensure_executed(c);
    if (!c->data)
        return NULL;
    int n      = c->shape[0];
    float* out = cml_malloc((size_t)n * n * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            out[(size_t)i * n + j] = tensor_get_float(c, ((i - j) % n + n) % n);
    TensorConfig config = {
        .dtype = c->dtype, .device = c->device, .has_dtype = true, .has_device = true};
    int shape[]    = {n, n};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Hankel matrix [len(c), len(r)] with first column c and last row r.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_hankel(Tensor* c, Tensor* r) {
    if (!c || !r || c->ndim != 1 || r->ndim != 1) {
        LOG_ERROR("tensor_hankel: c and r must be 1-D");
        return NULL;
    }
    tensor_ensure_executed(c);
    tensor_ensure_executed(r);
    if (!c->data || !r->data)
        return NULL;
    int m = c->shape[0], n = r->shape[0];
    float* out = cml_malloc((size_t)m * n * sizeof(float));
    if (!out)
        return NULL;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            int d = i + j;
            out[(size_t)i * n + j] =
                d < m ? tensor_get_float(c, d) : tensor_get_float(r, d - m + 1);
        }
    TensorConfig config = {
        .dtype = c->dtype, .device = c->device, .has_dtype = true, .has_device = true};
    int shape[]    = {m, n};
    Tensor* result = tensor_from_floats(out, shape, 2, &config);
    cml_free(out);
    return result;
}

/**
 * Remove a trend from a 1-D tensor: type 0 subtracts the mean, type 1 subtracts a fitted line.
 * @param y (Tensor*)
 * @param type (int)
 * @return (Tensor*)
 */
Tensor* tensor_detrend(Tensor* y, int type) {
    if (!y || y->ndim != 1) {
        LOG_ERROR("tensor_detrend: input must be a 1-D tensor");
        return NULL;
    }
    tensor_ensure_executed(y);
    if (!y->data)
        return NULL;
    int n      = y->shape[0];
    float* out = cml_malloc((size_t)n * sizeof(float));
    if (!out)
        return NULL;
    if (type == 0) {
        double mu = 0.0;
        for (int i = 0; i < n; i++)
            mu += tensor_get_float(y, i);
        mu /= n;
        for (int i = 0; i < n; i++)
            out[i] = (float)(tensor_get_float(y, i) - mu);
    } else {
        float* xs = cml_malloc((size_t)n * sizeof(float));
        if (!xs) {
            cml_free(out);
            return NULL;
        }
        for (int i = 0; i < n; i++)
            xs[i] = (float)i;
        Tensor* xt     = tensor_vec_like(xs, n, y);
        Tensor* coeffs = xt ? tensor_polyfit(xt, y, 1) : NULL;
        Tensor* fit    = coeffs ? tensor_polyval(coeffs, xt) : NULL;
        if (fit) {
            tensor_ensure_executed(fit);
            for (int i = 0; i < n; i++)
                out[i] = tensor_get_float(y, i) - tensor_get_float(fit, i);
        }
        cml_free(xs);
        tensor_free(xt);
        tensor_free(coeffs);
        tensor_free(fit);
        if (!fit) {
            cml_free(out);
            return NULL;
        }
    }
    Tensor* result = tensor_vec_like(out, n, y);
    cml_free(out);
    return result;
}

/**
 * Median absolute deviation median(|x - median(x)|) over all elements.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_mad(Tensor* a) {
    int n      = 0;
    float* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    float med = sorted_quantile(buf, n, 0.5f);
    for (int i = 0; i < n; i++)
        buf[i] = fabsf(buf[i] - med);
    qsort(buf, n, sizeof(float), float_asc_cmp);
    float mad = sorted_quantile(buf, n, 0.5f);
    cml_free(buf);
    return mad;
}

/**
 * Trimmed mean after discarding a `proportion` fraction of elements from each sorted end.
 * @param a (Tensor*)
 * @param proportion (float)
 * @return (float)
 */
float tensor_trim_mean(Tensor* a, float proportion) {
    if (proportion < 0.0f || proportion >= 0.5f) {
        LOG_ERROR("tensor_trim_mean: proportion must be in [0, 0.5)");
        return 0.0f;
    }
    int n      = 0;
    float* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    int cut   = (int)(n * proportion);
    double s  = 0.0;
    int count = 0;
    for (int i = cut; i < n - cut; i++) {
        s += buf[i];
        count++;
    }
    cml_free(buf);
    return count ? (float)(s / count) : 0.0f;
}

/**
 * Standard error of the mean (sample std with ddof=1 divided by sqrt(n)).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_sem(Tensor* a) {
    if (!a)
        return 0.0f;
    tensor_ensure_executed(a);
    if (!a->data || a->numel < 2)
        return 0.0f;
    size_t n  = a->numel;
    double mu = 0.0;
    for (size_t i = 0; i < n; i++)
        mu += tensor_get_float(a, i);
    mu /= n;
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = tensor_get_float(a, i) - mu;
        var += d * d;
    }
    var /= (n - 1);
    return (float)(sqrt(var) / sqrt((double)n));
}

/**
 * Winsorize all elements, clamping the lowest/highest fractions to the kept boundary values.
 * @param a (Tensor*)
 * @param lower (float)
 * @param upper (float)
 * @return (Tensor*)
 */
Tensor* tensor_winsorize(Tensor* a, float lower, float upper) {
    if (!(lower >= 0.0f && upper >= 0.0f && lower + upper < 1.0f)) {
        LOG_ERROR("tensor_winsorize: need lower, upper >= 0 and lower + upper < 1");
        return NULL;
    }
    int n      = 0;
    float* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return NULL;
    int glo = (int)(n * lower);
    int ghi = (int)(n * upper);
    if (glo > n - 1 - ghi)
        glo = ghi = 0;
    float lo_val = buf[glo];
    float hi_val = buf[n - 1 - ghi];
    cml_free(buf);
    tensor_ensure_executed(a);
    float* out = cml_malloc(a->numel * sizeof(float));
    if (!out)
        return NULL;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        out[i]  = v < lo_val ? lo_val : (v > hi_val ? hi_val : v);
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, a->shape, a->ndim, &config);
    cml_free(out);
    return result;
}

/**
 * Minkowski distance (sum|a-b|^p)^(1/p) between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param p (float)
 * @return (float)
 */
float tensor_minkowski_distance(Tensor* a, Tensor* b, float p) {
    int n;
    if (!vec_pair(a, b, &n) || p <= 0.0f)
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += pow(fabs((double)tensor_get_float(a, i) - tensor_get_float(b, i)), p);
    return (float)pow(s, 1.0 / p);
}

/**
 * Chebyshev (L-infinity) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_chebyshev_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    float best = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(tensor_get_float(a, i) - tensor_get_float(b, i));
        if (d > best)
            best = d;
    }
    return best;
}

/**
 * Hamming distance (fraction of differing positions) between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_hamming_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    int diff = 0;
    for (int i = 0; i < n; i++)
        diff += tensor_get_float(a, i) != tensor_get_float(b, i);
    return (float)diff / n;
}

/**
 * Mahalanobis distance sqrt((a-b)^T VI (a-b)) with inverse covariance VI [d,d].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param vi (Tensor*)
 * @return (float)
 */
float tensor_mahalanobis_distance(Tensor* a, Tensor* b, Tensor* vi) {
    int n;
    if (!vec_pair(a, b, &n) || !vi || vi->ndim != 2 || vi->shape[0] != n || vi->shape[1] != n) {
        LOG_ERROR("tensor_mahalanobis_distance: need vectors and a matching [d,d] VI");
        return 0.0f;
    }
    tensor_ensure_executed(vi);
    if (!vi->data)
        return 0.0f;
    float* d = cml_malloc((size_t)n * sizeof(float));
    if (!d)
        return 0.0f;
    for (int i = 0; i < n; i++)
        d[i] = tensor_get_float(a, i) - tensor_get_float(b, i);
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double row = 0.0;
        for (int j = 0; j < n; j++)
            row += (double)d[j] * tensor_get_float(vi, (size_t)i * n + j);
        s += row * d[i];
    }
    cml_free(d);
    return (float)sqrt(s > 0.0 ? s : 0.0);
}

/**
 * Lloyd's k-means on a 2D [samples,features] matrix with deterministic first-k initialization.
 * @param x (Tensor*)
 * @param k (int)
 * @param max_iter (int)
 * @return (KMeansResult)
 */
KMeansResult tensor_kmeans(Tensor* x, int k, int max_iter) {
    KMeansResult result = {NULL, NULL, 0.0f};
    if (!x || x->ndim != 2 || k < 1 || k > x->shape[0]) {
        LOG_ERROR("tensor_kmeans: need a 2D matrix and 1 <= k <= samples");
        return result;
    }
    tensor_ensure_executed(x);
    if (!x->data)
        return result;
    int ns = x->shape[0], d = x->shape[1];
    if (max_iter < 1)
        max_iter = 100;
    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    int cshape[] = {k, d};
    float* cent  = cml_malloc((size_t)k * d * sizeof(float));
    int* labels  = cml_malloc((size_t)ns * sizeof(int));
    float* sum   = cml_malloc((size_t)k * d * sizeof(float));
    int* counts  = cml_malloc((size_t)k * sizeof(int));
    if (!cent || !labels || !sum || !counts) {
        cml_free(cent);
        cml_free(labels);
        cml_free(sum);
        cml_free(counts);
        return result;
    }
    for (int c = 0; c < k; c++)
        for (int j = 0; j < d; j++)
            cent[(size_t)c * d + j] = tensor_get_float(x, (size_t)c * d + j);

    Tensor* centroids = NULL;
    for (int iter = 0; iter < max_iter; iter++) {
        centroids    = tensor_from_floats(cent, cshape, 2, &config);
        Tensor* dist = centroids ? tensor_cdist(x, centroids) : NULL;
        tensor_free(centroids);
        centroids = NULL;
        if (!dist) {
            cml_free(cent);
            cml_free(labels);
            cml_free(sum);
            cml_free(counts);
            return result;
        }
        int changed = 0;
        for (int i = 0; i < ns; i++) {
            int best    = 0;
            float bestd = tensor_get_float(dist, (size_t)i * k);
            for (int c = 1; c < k; c++) {
                float dc = tensor_get_float(dist, (size_t)i * k + c);
                if (dc < bestd) {
                    bestd = dc;
                    best  = c;
                }
            }
            if (iter == 0 || labels[i] != best)
                changed = 1;
            labels[i] = best;
        }
        tensor_free(dist);
        for (int c = 0; c < k * d; c++)
            sum[c] = 0.0f;
        for (int c = 0; c < k; c++)
            counts[c] = 0;
        for (int i = 0; i < ns; i++) {
            counts[labels[i]]++;
            for (int j = 0; j < d; j++)
                sum[(size_t)labels[i] * d + j] += tensor_get_float(x, (size_t)i * d + j);
        }
        for (int c = 0; c < k; c++)
            if (counts[c] > 0)
                for (int j = 0; j < d; j++)
                    cent[(size_t)c * d + j] = sum[(size_t)c * d + j] / counts[c];
        if (!changed)
            break;
    }

    double inertia = 0.0;
    for (int i = 0; i < ns; i++) {
        int c = labels[i];
        for (int j = 0; j < d; j++) {
            double diff = (double)tensor_get_float(x, (size_t)i * d + j) - cent[(size_t)c * d + j];
            inertia += diff * diff;
        }
    }
    float* lab_f = cml_malloc((size_t)ns * sizeof(float));
    if (lab_f) {
        for (int i = 0; i < ns; i++)
            lab_f[i] = (float)labels[i];
        int lshape[]     = {ns};
        result.centroids = tensor_from_floats(cent, cshape, 2, &config);
        result.labels    = tensor_from_floats(lab_f, lshape, 1, &config);
        result.inertia   = (float)inertia;
        cml_free(lab_f);
    }
    cml_free(cent);
    cml_free(labels);
    cml_free(sum);
    cml_free(counts);
    return result;
}

/**
 * Mean silhouette score of a clustering: x is [samples,features], labels is [samples].
 * @param x (Tensor*)
 * @param labels (Tensor*)
 * @return (float)
 */
float tensor_silhouette_score(Tensor* x, Tensor* labels) {
    if (!x || !labels || x->ndim != 2 || labels->ndim != 1 || labels->shape[0] != x->shape[0]) {
        LOG_ERROR("tensor_silhouette_score: need x [n,d] and labels [n]");
        return 0.0f;
    }
    tensor_ensure_executed(labels);
    int n        = x->shape[0];
    Tensor* dist = tensor_cdist(x, x);
    if (!dist)
        return 0.0f;
    int* lab = cml_malloc((size_t)n * sizeof(int));
    if (!lab) {
        tensor_free(dist);
        return 0.0f;
    }
    for (int i = 0; i < n; i++)
        lab[i] = (int)(tensor_get_float(labels, i) + 0.5f);
    double total = 0.0;
    int counted  = 0;
    for (int i = 0; i < n; i++) {
        int own = 0;
        for (int j = 0; j < n; j++)
            if (j != i && lab[j] == lab[i])
                own++;
        if (own == 0)
            continue;
        double a = 0.0, b = INFINITY;
        for (int j = 0; j < n; j++)
            if (j != i && lab[j] == lab[i])
                a += tensor_get_float(dist, (size_t)i * n + j);
        a /= own;
        for (int c = 0; c < n; c++) {
            int cl = lab[c];
            if (cl == lab[i])
                continue;
            int seen = 0;
            for (int t = 0; t < c; t++)
                if (lab[t] == cl) {
                    seen = 1;
                    break;
                }
            if (seen)
                continue;
            double sum = 0.0;
            int cnt    = 0;
            for (int j = 0; j < n; j++)
                if (lab[j] == cl) {
                    sum += tensor_get_float(dist, (size_t)i * n + j);
                    cnt++;
                }
            if (cnt > 0) {
                double mean = sum / cnt;
                if (mean < b)
                    b = mean;
            }
        }
        double denom = a > b ? a : b;
        if (denom > 0.0) {
            total += (b - a) / denom;
            counted++;
        }
    }
    cml_free(lab);
    tensor_free(dist);
    return counted ? (float)(total / counted) : 0.0f;
}

/**
 * k-nearest-neighbor majority-vote prediction of query rows against labeled training rows.
 * @param x_train (Tensor*)
 * @param y_train (Tensor*)
 * @param x_query (Tensor*)
 * @param k (int)
 * @return (Tensor*)
 */
Tensor* tensor_knn_predict(Tensor* x_train, Tensor* y_train, Tensor* x_query, int k) {
    if (!x_train || !y_train || !x_query || x_train->ndim != 2 || x_query->ndim != 2 ||
        y_train->ndim != 1 || x_train->shape[1] != x_query->shape[1] ||
        y_train->shape[0] != x_train->shape[0] || k < 1 || k > x_train->shape[0]) {
        LOG_ERROR("tensor_knn_predict: shape mismatch or invalid k");
        return NULL;
    }
    tensor_ensure_executed(y_train);
    int ntr = x_train->shape[0], nq = x_query->shape[0];
    Tensor* dist = tensor_cdist(x_query, x_train);
    if (!dist)
        return NULL;
    int* idx   = cml_malloc((size_t)ntr * sizeof(int));
    float* out = cml_malloc((size_t)nq * sizeof(float));
    if (!idx || !out) {
        cml_free(idx);
        cml_free(out);
        tensor_free(dist);
        return NULL;
    }
    for (int q = 0; q < nq; q++) {
        for (int i = 0; i < ntr; i++)
            idx[i] = i;
        for (int a = 0; a < k; a++) {
            int best = a;
            for (int b = a + 1; b < ntr; b++)
                if (tensor_get_float(dist, (size_t)q * ntr + idx[b]) <
                    tensor_get_float(dist, (size_t)q * ntr + idx[best]))
                    best = b;
            int t     = idx[a];
            idx[a]    = idx[best];
            idx[best] = t;
        }
        float best_lab = 0.0f;
        int best_count = -1;
        for (int a = 0; a < k; a++) {
            float cand = tensor_get_float(y_train, idx[a]);
            int cnt    = 0;
            for (int b = 0; b < k; b++)
                if (tensor_get_float(y_train, idx[b]) == cand)
                    cnt++;
            if (cnt > best_count || (cnt == best_count && cand < best_lab)) {
                best_count = cnt;
                best_lab   = cand;
            }
        }
        out[q] = best_lab;
    }
    cml_free(idx);
    tensor_free(dist);
    Tensor* result = tensor_vec_like(out, nq, y_train);
    cml_free(out);
    return result;
}

/** Replace NaN with 0 and +/-inf with +/- the largest finite float. */
static float nan_to_num_scalar(float v) {
    if (v != v)
        return 0.0f;
    if (v == INFINITY)
        return FLT_MAX;
    if (v == -INFINITY)
        return -FLT_MAX;
    return v;
}

/**
 * Replace NaN with 0 and +/-infinity with +/- the largest finite float, element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_nan_to_num(Tensor* a) { return elementwise_map(a, nan_to_num_scalar); }

/**
 * Scale a tensor so its global L2 norm does not exceed max_norm (unchanged if already within).
 * @param a (Tensor*)
 * @param max_norm (float)
 * @return (Tensor*)
 */
Tensor* tensor_clip_by_norm(Tensor* a, float max_norm) {
    if (!a || max_norm <= 0.0f) {
        LOG_ERROR("tensor_clip_by_norm: need a tensor and max_norm>0");
        return NULL;
    }
    tensor_ensure_executed(a);
    if (!a->data)
        return NULL;
    double sq = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        sq += (double)v * v;
    }
    float norm  = (float)sqrt(sq);
    float scale = (norm > max_norm) ? max_norm / norm : 1.0f;
    float* out  = cml_malloc(a->numel * sizeof(float));
    if (!out)
        return NULL;
    for (size_t i = 0; i < a->numel; i++)
        out[i] = tensor_get_float(a, i) * scale;
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_floats(out, a->shape, a->ndim, &config);
    cml_free(out);
    return result;
}

/**
 * Download `url` (via curl/wget) to a temp file and load it with tensor_read_file.
 * NULL on download or parse failure.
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

    char tmppath[] = "/tmp/cml_tensor_XXXXXX";
    int fd         = mkstemp(tmppath);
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
 * Overwrite t's data with src's (same shape), sharing storage when src owns it and copying
 * otherwise; detaches t from its IR node. 0 on success, -1 on error.
 * @param t (Tensor*)
 * @param src (Tensor*)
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

    tensor_ensure_executed(src);
    if (!src->data)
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
 * Copy up to `nbytes` of raw `data` into `t`'s buffer (allocating it if needed),
 * marking `t` executed. Returns 0 on success, -1 if `nbytes` exceeds capacity.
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
