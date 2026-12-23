#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "ops/winograd.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/ir/autodiff.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include "core/error_codes.h"
#include "tensor/tensor.h"
#include "tensor/dtype_access.h"
#include "autograd/autograd.h"
#include "tensor/tensor_views.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

typedef enum {
    BINARY_DTYPE_INFERRED,
    BINARY_DTYPE_PROMOTE,
    BINARY_DTYPE_BOOL,
} BinaryResultDType;

/**
 * Build a lazy binary UOP node: broadcasts `a`/`b`, sets grad flags when `has_grad`,
 * and applies the chosen result-dtype policy (inferred, numpy promotion, or bool).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param type (UOpType)
 * @param has_grad (bool)
 * @param result_dtype (BinaryResultDType)
 * @return (Tensor*)
 */
static Tensor* uop_binary_ex(Tensor* a, Tensor* b, UOpType type, bool has_grad,
                             BinaryResultDType result_dtype) {
    if (!a || !b)
        CML_ERR_NULL("NULL tensor input to uop_binary");
    if (result_dtype == BINARY_DTYPE_PROMOTE && a->dtype != b->dtype) {
        DType common = cml_promote_dtype(a->dtype, b->dtype);
        a            = a->dtype == common ? a : uop_cast(a, common);
        b            = b->dtype == common ? b : uop_cast(b, common);
        if (!a || !b)
            return NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        CML_ERR_NULL("Failed to get or create IR context");
    Tensor* inputs[] = {a, b};
    if (cml_ir_add_uop(ir, type, inputs, 2, NULL) != 0)
        CML_ERR_NULL("Failed to add IR uop");
    struct IRNode* node = cml_ir_get_tail(ir);
    if (cml_ir_compute_broadcast_shape(node) != 0)
        return NULL;
    if (has_grad && (a->requires_grad || b->requires_grad)) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = node->inputs[0]->requires_grad;
        node->needs_input_grad[1] = node->inputs[1]->requires_grad;
    } else {
        node->requires_grad = false;
    }
    Tensor* t = tensor_from_ir_node(node, ir);
    if (t && result_dtype != BINARY_DTYPE_INFERRED) {
        DType dt =
            result_dtype == BINARY_DTYPE_BOOL ? DTYPE_BOOL : cml_promote_dtype(a->dtype, b->dtype);
        t->dtype           = dt;
        node->output_dtype = dt;
    }
    return t;
}

/**
 * Default binary op: differentiable, with both operands cast to their numpy-style common dtype.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param type (UOpType)
 * @return (Tensor*)
 */
static Tensor* uop_binary(Tensor* a, Tensor* b, UOpType type) {
    return uop_binary_ex(a, b, type, true, BINARY_DTYPE_PROMOTE);
}

/**
 * Wrap a possibly-negative axis into [0, ndim); returns -1 when it is out of range.
 * @param dim (int)
 * @param ndim (int)
 * @return (int)
 */
static int resolve_axis(int dim, int ndim) {
    if (dim < 0)
        dim += ndim;
    if (dim < 0 || dim >= ndim) {
        LOG_ERROR("axis %d out of range for a %d-D tensor", dim, ndim);
        return -1;
    }
    return dim;
}

/**
 * Set node's output shape for a single-axis reduction of a; 0 on success, -1 on allocation failure.
 * @param node (struct IRNode*)
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (int)
 */
static int set_reduce_output_shape(struct IRNode* node, Tensor* a, ReduceParams* params) {
    int dim      = params && params->dims && params->num_dims > 0 ? params->dims[0] : -1;
    bool keepdim = params ? params->keepdim : false;
    if (params && params->dims && params->num_dims > 0 && dim < 0)
        dim += a->ndim;
    int* out_shape = NULL;
    int out_ndim   = 0;

    if (dim < 0 || dim >= a->ndim) {
        out_ndim  = 1;
        out_shape = cml_malloc(sizeof(int));
        if (!out_shape)
            return -1;
        out_shape[0] = 1;
    } else {
        out_ndim = keepdim ? a->ndim : (a->ndim - 1);
        if (out_ndim == 0)
            out_ndim = 1;
        out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
        if (!out_shape)
            return -1;
        int out_idx = 0;
        if (keepdim) {
            for (int i = 0; i < a->ndim; i++)
                out_shape[i] = (i == dim) ? 1 : a->shape[i];
        } else {
            for (int i = 0; i < a->ndim; i++)
                if (i != dim)
                    out_shape[out_idx++] = a->shape[i];
            if (out_idx == 0)
                out_shape[0] = 1;
        }
    }

    cml_ir_set_output_shape(node, out_shape, out_ndim);
    return 0;
}

/**
 * Finalize a single-input op: hand `out_shape` (ownership passes to the node)
 * to the tail node and propagate the input's grad flag.
 * @param ir (CMLGraph_t)
 * @param input (Tensor*)
 * @param out_shape (int*)
 * @param out_ndim (int)
 * @return (Tensor*)
 */
static Tensor* finish_reshaped_unary(CMLGraph_t ir, Tensor* input, int* out_shape, int out_ndim) {
    if (!out_shape)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, out_shape, out_ndim);
    if (input->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Finalize a unary op whose output shape equals its input's.
 * @param ir (CMLGraph_t)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* finish_samesize_unary(CMLGraph_t ir, Tensor* input) {
    return finish_reshaped_unary(ir, input, tensor_shape_copy(input->shape, input->ndim),
                                 input->ndim);
}

/**
 * Bind the tail node as a non-differentiable source producing a tensor of the given shape.
 * @param ir (CMLGraph_t)
 * @param shape (const int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* cml_uop_finish_source_node(CMLGraph_t ir, const int* shape, int ndim, DType dtype,
                                   DeviceType device) {
    struct IRNode* node = cml_ir_get_tail(ir);
    if (!node)
        return NULL;
    cml_ir_set_output_shape(node, tensor_shape_copy((int*)shape, ndim), ndim);
    node->output_dtype  = dtype;
    node->output_device = device;
    node->requires_grad = false;
    return tensor_from_ir_node(node, ir);
}

/**
 * Whether a unary op's result is generally fractional, so integers must be converted to float
 * before it instead of truncating the answer.
 * @param type (UOpType)
 * @return (bool)
 */
static bool is_float_valued(UOpType type) {
    switch (type) {
    case UOP_EXP:
    case UOP_EXP2:
    case UOP_LOG:
    case UOP_LOG2:
    case UOP_LOG10:
    case UOP_SQRT:
    case UOP_RSQRT:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_ASIN:
    case UOP_ACOS:
    case UOP_ATAN:
    case UOP_SINH:
    case UOP_COSH:
    case UOP_TANH:
    case UOP_ASINH:
    case UOP_ACOSH:
    case UOP_ATANH:
    case UOP_ERF:
    case UOP_ERFC:
    case UOP_SIGMOID:
    case UOP_LOGSIGMOID:
    case UOP_SOFTPLUS:
    case UOP_SOFTSIGN:
    case UOP_ELU:
    case UOP_SELU:
    case UOP_MISH:
    case UOP_SILU:
    case UOP_HARDSWISH:
        return true;
    default:
        return false;
    }
}

/**
 * Convert an integer or bool tensor to float32; any other tensor is returned as is.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
static Tensor* as_float(Tensor* a) {
    bool whole = a && (a->dtype == DTYPE_BOOL || cml_dtype_is_int(a->dtype));
    return whole ? uop_cast(a, DTYPE_FLOAT32) : a;
}

/**
 * Build a param-less unary op whose output shape matches its input.
 * @param x (Tensor*)
 * @param type (UOpType)
 * @param differentiable (bool)
 * @return (Tensor*)
 */
static Tensor* uop_unary_noparam(Tensor* x, UOpType type, bool differentiable) {
    if (is_float_valued(type))
        x = as_float(x);
    if (!x)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[] = {x};
    if (cml_ir_add_uop(ir, type, inputs, 1, NULL) != 0)
        return NULL;
    if (!differentiable) {
        struct IRNode* node = cml_ir_get_tail(ir);
        cml_ir_set_output_shape(node, tensor_shape_copy(x->shape, x->ndim), x->ndim);
        node->requires_grad = false;
        return tensor_from_ir_node(node, ir);
    }
    return finish_samesize_unary(ir, x);
}

/**
 * Bind a caller-built view to the node just added for it, or return the interned twin's output.
 * @param ir (CMLGraph_t)
 * @param a (Tensor*)
 * @param result (Tensor*)
 * @return (Tensor*)
 */
static Tensor* bind_view_to_tail(CMLGraph_t ir, Tensor* a, Tensor* result) {
    struct IRNode* node = cml_ir_get_tail(ir);
    if (node->output && node->output != result) {
        tensor_free(result);
        return tensor_from_ir_node(node, ir);
    }
    cml_ir_set_output_shape(node, tensor_shape_copy(result->shape, result->ndim), result->ndim);
    if (a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    result->ir_node    = node;
    result->ir_context = ir;
    node->output       = result;
    return result;
}

/**
 * Record a reshape/expand that produced result from a; returns the tensor bound to the node.
 * @param a (Tensor*)
 * @param result (Tensor*)
 * @param type (UOpType)
 * @param params (ShapeParams*)
 * @return (Tensor*)
 */
static Tensor* attach_movement_op(Tensor* a, Tensor* result, UOpType type, ShapeParams* params) {
    if (!result)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return result;

    ShapeParams* copy = cml_malloc(sizeof(ShapeParams));
    if (!copy)
        return result;
    copy->new_ndim  = params->new_ndim;
    copy->new_shape = cml_malloc((size_t)params->new_ndim * sizeof(int));
    if (!copy->new_shape) {
        cml_free(copy);
        return result;
    }
    memcpy(copy->new_shape, params->new_shape, (size_t)params->new_ndim * sizeof(int));

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, type, inputs, 1, copy) != 0) {
        cml_free(copy->new_shape);
        cml_free(copy);
        return result;
    }
    return bind_view_to_tail(ir, a, result);
}

/**
 * Lazy element-wise add (broadcasting).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_add(Tensor* a, Tensor* b) { return uop_binary(a, b, UOP_ADD); }
/**
 * Lazy element-wise subtract (broadcasting).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_sub(Tensor* a, Tensor* b) { return uop_binary(a, b, UOP_SUB); }
/**
 * Lazy element-wise multiply (broadcasting).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_mul(Tensor* a, Tensor* b) { return uop_binary(a, b, UOP_MUL); }
/**
 * Lazy element-wise true division (broadcasting); two integer operands divide as float32.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_div(Tensor* a, Tensor* b) {
    if (a && b && !cml_dtype_is_float(cml_promote_dtype(a->dtype, b->dtype))) {
        a = as_float(a);
        b = as_float(b);
    }
    return uop_binary(a, b, UOP_DIV);
}

/**
 * Lazy element-wise maximum (broadcasting).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_max(Tensor* a, Tensor* b) { return uop_binary(a, b, UOP_MAX); }

/**
 * Comparisons return DTYPE_BOOL (numpy-style) and carry no gradient.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_cmplt(Tensor* a, Tensor* b) {
    return uop_binary_ex(a, b, UOP_CMPLT, false, BINARY_DTYPE_BOOL);
}

/**
 * Lazy element-wise negation.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_neg(Tensor* a) { return uop_unary_noparam(a, UOP_NEG, true); }
/**
 * Lazy element-wise exp.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_exp(Tensor* a) { return uop_unary_noparam(a, UOP_EXP, true); }
/**
 * Lazy element-wise natural log.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_log(Tensor* a) { return uop_unary_noparam(a, UOP_LOG, true); }
/**
 * Lazy element-wise square root.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_sqrt(Tensor* a) { return uop_unary_noparam(a, UOP_SQRT, true); }

/**
 * Lazy reciprocal, built as 1 / a via a filled-ones constant.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_recip(Tensor* a) {
    if (!a) {
        CML_ERR_NULL("NULL tensor input to uop_recip");
    }

    Tensor* ones = uop_fill(a->shape, a->ndim, 1.0f);
    if (!ones)
        return NULL;
    return uop_div(ones, a);
}

/**
 * Lazy element-wise absolute value.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_abs(Tensor* a) { return uop_unary_noparam(a, UOP_ABS, true); }
/**
 * Lazy element-wise sine.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_sin(Tensor* a) { return uop_unary_noparam(a, UOP_SIN, true); }
/**
 * Lazy element-wise cosine.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_cos(Tensor* a) { return uop_unary_noparam(a, UOP_COS, true); }
/**
 * Lazy element-wise tangent.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_tan(Tensor* a) { return uop_unary_noparam(a, UOP_TAN, true); }

/**
 * Lazy element-wise power a**b (broadcasting).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_pow(Tensor* a, Tensor* b) { return uop_binary(a, b, UOP_POW); }

/**
 * Deep-copy `params` for the IR node, which takes ownership of the clone.
 * Returns NULL on allocation failure.
 * @param params (ReduceParams*)
 * @return (ReduceParams*)
 */
static ReduceParams* clone_reduce_params(ReduceParams* params) {
    ReduceParams* copy = cml_malloc(sizeof(ReduceParams));
    if (!copy)
        return NULL;
    copy->keepdim  = params ? params->keepdim : false;
    copy->num_dims = params ? params->num_dims : 0;
    copy->dims     = NULL;
    if (params && params->dims && params->num_dims > 0) {
        copy->dims = cml_malloc((size_t)params->num_dims * sizeof(int));
        if (!copy->dims) {
            cml_free(copy);
            return NULL;
        }
        memcpy(copy->dims, params->dims, (size_t)params->num_dims * sizeof(int));
    } else {
        copy->num_dims = 0;
    }
    return copy;
}

/**
 * Index-producing ops return indices in their input's dtype; cast a dtype too narrow to count
 * past a few hundred or thousand elements (bool, 8/16-bit integers, half and 8-bit floats) up to
 * a 32-bit one.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
static Tensor* widen_for_index(Tensor* a) {
    if (!a || cml_dtype_size(a->dtype) >= 4)
        return a;
    return uop_cast(a, cml_dtype_is_float(a->dtype) ? DTYPE_FLOAT32 : DTYPE_INT32);
}

/**
 * `differentiable` is false for the index/predicate reductions (argmax, any,
 * ...) whose output carries no gradient.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @param type (UOpType)
 * @param differentiable (bool)
 * @return (Tensor*)
 */
static Tensor* uop_reduce_ex(Tensor* a, ReduceParams* params, UOpType type, bool differentiable) {
    if (!a)
        return NULL;
    if (a->dtype == DTYPE_BOOL && (type == UOP_SUM || type == UOP_PROD))
        a = uop_cast(a, DTYPE_INT64);
    else if (type == UOP_MEAN || type == UOP_VAR || type == UOP_STD || type == UOP_LOGSUMEXP)
        a = as_float(a);
    if (!a)
        return NULL;

    if (params && params->dims && params->num_dims > 1) {
        int ax[32];
        if (params->num_dims > a->ndim || params->num_dims > 32) {
            LOG_ERROR("reduce: %d axes requested for a %d-D tensor", params->num_dims, a->ndim);
            return NULL;
        }
        int n = params->num_dims;
        for (int i = 0; i < n; i++) {
            ax[i] = resolve_axis(params->dims[i], a->ndim);
            if (ax[i] < 0)
                return NULL;
            for (int j = 0; j < i; j++)
                if (ax[j] == ax[i]) {
                    LOG_ERROR("reduce: duplicate axis %d", ax[i]);
                    return NULL;
                }
        }
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                if (ax[j] > ax[i]) {
                    int t = ax[i];
                    ax[i] = ax[j];
                    ax[j] = t;
                }

        Tensor* cur = a;
        for (int i = 0; i < n && cur; i++) {
            ReduceParams one = {&ax[i], 1, params->keepdim};
            cur              = uop_reduce_ex(cur, &one, type, differentiable);
        }
        return cur;
    }

    if (params && params->dims && params->num_dims == 1 && a->ndim > 0 &&
        resolve_axis(params->dims[0], a->ndim) < 0)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ReduceParams* new_params = clone_reduce_params(params);
    if (!new_params)
        return NULL;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, type, inputs, 1, new_params) != 0) {
        cml_free(new_params->dims);
        cml_free(new_params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (set_reduce_output_shape(node, a, params) != 0)
        return NULL;

    if (differentiable && a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    } else if (!differentiable) {
        node->requires_grad = false;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Default (differentiable) reduction over the axes in `params`.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @param type (UOpType)
 * @return (Tensor*)
 */
static Tensor* uop_reduce(Tensor* a, ReduceParams* params, UOpType type) {
    return uop_reduce_ex(a, params, type, true);
}

/**
 * Lazy sum reduction over `params` axes (or the whole tensor).
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_sum(Tensor* a, ReduceParams* params) { return uop_reduce(a, params, UOP_SUM); }
/**
 * Lazy max-value reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_max_reduce(Tensor* a, ReduceParams* params) {
    return uop_reduce(a, params, UOP_MAX_REDUCE);
}
/**
 * Lazy mean reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_mean(Tensor* a, ReduceParams* params) { return uop_reduce(a, params, UOP_MEAN); }

/**
 * Reshape a to new_shape.
 * @param a (Tensor*)
 * @param new_shape (const int*)
 * @param new_ndim (int)
 * @return (Tensor*)
 */
Tensor* uop_reshape_to(Tensor* a, const int* new_shape, int new_ndim) {
    ReshapeParams params = {.new_shape = (int*)new_shape, .new_ndim = new_ndim};
    return uop_reshape(a, &params);
}

/**
 * Convenience wrapper: broadcast `a` to `new_shape` (lazy, via uop_expand).
 * @param a (Tensor*)
 * @param new_shape (const int*)
 * @param new_ndim (int)
 * @return (Tensor*)
 */
Tensor* uop_expand_to(Tensor* a, const int* new_shape, int new_ndim) {
    ExpandParams params = {.new_shape = (int*)new_shape, .new_ndim = new_ndim};
    return uop_expand(a, &params);
}

/**
 * A negative `dim` means "reduce everything": leave dims empty so consumers
 * that branch on num_dims see a full reduction rather than axis 0.
 * @param a (Tensor*)
 * @param dim (int)
 * @param keepdim (bool)
 * @param type (UOpType)
 * @return (Tensor*)
 */
static Tensor* uop_reduce_dim(Tensor* a, int dim, bool keepdim, UOpType type) {
    ReduceParams params = {
        .dims = dim >= 0 ? &dim : NULL, .num_dims = dim >= 0 ? 1 : 0, .keepdim = keepdim};
    return uop_reduce(a, &params, type);
}

/**
 * Lazy mean over a single `dim` (dim < 0 reduces all axes).
 * @param a (Tensor*)
 * @param dim (int)
 * @param keepdim (bool)
 * @return (Tensor*)
 */
Tensor* uop_mean_dim(Tensor* a, int dim, bool keepdim) {
    return uop_reduce_dim(a, dim, keepdim, UOP_MEAN);
}

/**
 * Lazy sum over a single `dim` (dim < 0 reduces all axes).
 * @param a (Tensor*)
 * @param dim (int)
 * @param keepdim (bool)
 * @return (Tensor*)
 */
Tensor* uop_sum_dim(Tensor* a, int dim, bool keepdim) {
    return uop_reduce_dim(a, dim, keepdim, UOP_SUM);
}

/**
 * Lazy max-value reduction over a single `dim` (dim < 0 reduces all axes).
 * @param a (Tensor*)
 * @param dim (int)
 * @param keepdim (bool)
 * @return (Tensor*)
 */
Tensor* uop_max_reduce_dim(Tensor* a, int dim, bool keepdim) {
    return uop_reduce_dim(a, dim, keepdim, UOP_MAX_REDUCE);
}

/**
 * Reshape a: a realized contiguous input returns a view, otherwise a lazy UOP_RESHAPE node is
 * emitted.
 * @param a (Tensor*)
 * @param params (ReshapeParams*)
 * @return (Tensor*)
 */
Tensor* uop_reshape(Tensor* a, ReshapeParams* params) {
    if (!a || !params || !params->new_shape || params->new_ndim <= 0) {
        CML_ERR_NULL("NULL input to uop_reshape");
    }
    if (tensor_numel(params->new_shape, params->new_ndim) != a->numel) {
        LOG_ERROR("uop_reshape: numel mismatch (%zu vs %zu)",
                  tensor_numel(params->new_shape, params->new_ndim), a->numel);
        return NULL;
    }

    if (!a->is_contiguous || (a->ir_node && (!a->is_executed || !a->data))) {
        CMLGraph_t ir = cml_ir_get_or_create_context();
        if (!ir)
            CML_ERR_NULL("no IR context for uop_reshape");

        ShapeParams* copy = cml_malloc(sizeof(ShapeParams));
        if (!copy)
            CML_ERR_NULL("alloc failed in uop_reshape");
        copy->new_ndim  = params->new_ndim;
        copy->new_shape = cml_malloc((size_t)params->new_ndim * sizeof(int));
        if (!copy->new_shape) {
            cml_free(copy);
            CML_ERR_NULL("alloc failed in uop_reshape");
        }
        memcpy(copy->new_shape, params->new_shape, (size_t)params->new_ndim * sizeof(int));

        Tensor* inputs[] = {a};
        if (cml_ir_add_uop(ir, UOP_RESHAPE, inputs, 1, copy) != 0) {
            cml_free(copy->new_shape);
            cml_free(copy);
            CML_ERR_NULL("failed to add reshape uop");
        }
        struct IRNode* node = cml_ir_get_tail(ir);
        cml_ir_set_output_shape(node, tensor_shape_copy(params->new_shape, params->new_ndim),
                                params->new_ndim);
        if (a->requires_grad) {
            node->requires_grad       = true;
            node->needs_input_grad[0] = true;
        }
        return tensor_from_ir_node(node, ir);
    }

    Tensor* result = tensor_reshape_view(a, params->new_shape, params->new_ndim);

    return attach_movement_op(a, result, UOP_RESHAPE, params);
}

/**
 * Reorder axes by `params->perm` (lazy); validates the permutation is a complete,
 * duplicate-free bijection over the tensor's dimensions.
 * @param a (Tensor*)
 * @param params (PermuteParams*)
 * @return (Tensor*)
 */
Tensor* uop_permute(Tensor* a, PermuteParams* params) {
    if (!a || !params || !params->perm) {
        CML_ERR_NULL("NULL input to uop_permute");
    }

    int actual_ndim = a->ndim;
    if (a->ir_node && a->ir_node->output_shape && a->ir_node->output_ndim > 0) {
        actual_ndim = a->ir_node->output_ndim;
    }

    if (params->num_dims != actual_ndim) {
        LOG_ERROR("Permute: num_dims (%d) must match tensor ndim (%d)", params->num_dims,
                  actual_ndim);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    bool* used = cml_calloc((size_t)actual_ndim, sizeof(bool));
    if (!used)
        return NULL;

    for (int i = 0; i < params->num_dims; i++) {
        if (params->perm[i] < 0 || params->perm[i] >= actual_ndim) {
            cml_free(used);
            LOG_ERROR("Permute: invalid dimension %d in permutation", params->perm[i]);
            error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__,
                             __LINE__, __func__);
            return NULL;
        }
        if (used[params->perm[i]]) {
            cml_free(used);
            LOG_ERROR("Permute: duplicate dimension %d in permutation", params->perm[i]);
            error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__,
                             __LINE__, __func__);
            return NULL;
        }
        used[params->perm[i]] = true;
    }
    cml_free(used);

    int* a_shape = a->shape;
    if (a->ir_node && a->ir_node->output_shape && a->ir_node->output_ndim > 0) {
        a_shape = a->ir_node->output_shape;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    PermuteParams* new_params = cml_malloc(sizeof(PermuteParams));
    if (!new_params)
        return NULL;

    new_params->num_dims = params->num_dims;
    new_params->perm     = cml_malloc((size_t)params->num_dims * sizeof(int));
    if (!new_params->perm) {
        cml_free(new_params);
        return NULL;
    }
    memcpy(new_params->perm, params->perm, (size_t)params->num_dims * sizeof(int));

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_PERMUTE, inputs, 1, new_params) != 0) {
        cml_free(new_params->perm);
        cml_free(new_params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);

    int* out_shape = cml_malloc((size_t)actual_ndim * sizeof(int));
    if (!out_shape)
        return NULL;

    for (int i = 0; i < actual_ndim; i++) {
        out_shape[i] = a_shape[params->perm[i]];
    }

    cml_ir_set_output_shape(node, out_shape, actual_ndim);

    if (a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Broadcast `a` to `new_shape` as a zero-stride strided view: size-1 (and prepended)
 * dims get stride 0 so their indices alias one source element; no data is copied.
 * @param a (Tensor*)
 * @param params (ExpandParams*)
 * @return (Tensor*)
 */
Tensor* uop_expand(Tensor* a, ExpandParams* params) {
    if (!a || !params || !params->new_shape) {
        CML_ERR_NULL("NULL input to uop_expand");
    }

    if (params->new_ndim < a->ndim) {
        LOG_ERROR("Expand: new_ndim (%d) must be >= tensor ndim (%d)", params->new_ndim, a->ndim);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    int* broadcast_shape = cml_malloc((size_t)params->new_ndim * sizeof(int));
    if (!broadcast_shape)
        return NULL;

    int prepend = params->new_ndim - a->ndim;
    for (int i = 0; i < prepend; i++) {
        broadcast_shape[i] = 1;
    }

    for (int i = 0; i < a->ndim; i++) {
        broadcast_shape[prepend + i] = a->shape[i];
    }

    for (int i = 0; i < params->new_ndim; i++) {
        int orig_dim = i >= prepend ? a->shape[i - prepend] : 1;
        if (orig_dim != params->new_shape[i] && orig_dim != 1) {
            cml_free(broadcast_shape);
            LOG_ERROR("Expand: cannot broadcast dimension %d: %d -> %d", i, orig_dim,
                      params->new_shape[i]);
            error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__,
                             __LINE__, __func__);
            return NULL;
        }
    }

    size_t* new_strides = cml_malloc((size_t)params->new_ndim * sizeof(size_t));
    if (!new_strides) {
        cml_free(broadcast_shape);
        return NULL;
    }

    size_t* orig_strides = a->strides ? a->strides : compute_contiguous_strides(a->shape, a->ndim);
    if (!orig_strides) {
        cml_free(broadcast_shape);
        cml_free(new_strides);
        return NULL;
    }

    for (int i = params->new_ndim - 1; i >= 0; i--) {
        if (i < prepend) {
            new_strides[i] = 0;
        } else {
            int orig_idx = i - prepend;
            if (broadcast_shape[i] == 1 && params->new_shape[i] != 1) {
                new_strides[i] = 0;
            } else {
                new_strides[i] = orig_strides[orig_idx];
            }
        }
    }

    if (!a->strides) {
        cml_free(orig_strides);
    }

    Tensor* result =
        tensor_strided_view(a, params->new_shape, params->new_ndim, new_strides, a->storage_offset);

    cml_free(broadcast_shape);
    cml_free(new_strides);

    return attach_movement_op(a, result, UOP_EXPAND, params);
}

/**
 * Slice each axis by [start,end) with positive `step` as a strided view (no copy);
 * negative indices wrap, bounds are clamped, and step < 1 is rejected.
 * @param a (Tensor*)
 * @param params (SliceParams*)
 * @return (Tensor*)
 */
Tensor* uop_slice(Tensor* a, SliceParams* params) {
    if (!a || !params || !params->start || !params->end) {
        CML_ERR_NULL("NULL input to uop_slice");
    }

    if (params->num_dims != a->ndim) {
        LOG_ERROR("Slice: num_dims (%d) must match tensor ndim (%d)", params->num_dims, a->ndim);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    int* new_shape = cml_malloc((size_t)a->ndim * sizeof(int));
    if (!new_shape)
        return NULL;

    size_t storage_offset = a->storage_offset;

    size_t* strides   = a->strides ? a->strides : compute_contiguous_strides(a->shape, a->ndim);
    bool free_strides = !a->strides;

    if (!strides) {
        cml_free(new_shape);
        return NULL;
    }

    for (int i = 0; i < a->ndim; i++) {
        int start = params->start[i];
        int end   = params->end[i];
        int step  = params->step ? params->step[i] : 1;

        if (step < 1) {
            LOG_ERROR("Slice: step must be >= 1, got %d (dim %d)", step, i);
            cml_free(new_shape);
            if (free_strides)
                cml_free(strides);
            error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__,
                             __LINE__, __func__);
            return NULL;
        }

        if (start < 0)
            start += a->shape[i];
        if (end < 0)
            end += a->shape[i];

        if (start < 0)
            start = 0;
        if (start > a->shape[i])
            start = a->shape[i];
        if (end < 0)
            end = 0;
        if (end > a->shape[i])
            end = a->shape[i];

        int len = (end - start + step - 1) / step;
        if (len < 0)
            len = 0;
        new_shape[i] = len;

        storage_offset += (size_t)start * strides[i];
    }

    size_t* new_strides = cml_malloc((size_t)a->ndim * sizeof(size_t));
    if (!new_strides) {
        cml_free(new_shape);
        if (free_strides)
            cml_free(strides);
        return NULL;
    }

    for (int i = 0; i < a->ndim; i++) {
        int step       = params->step ? params->step[i] : 1;
        new_strides[i] = strides[i] * (size_t)step;
    }

    Tensor* result = tensor_strided_view(a, new_shape, a->ndim, new_strides, storage_offset);

    cml_free(new_shape);
    cml_free(new_strides);
    if (free_strides)
        cml_free(strides);

    if (result) {
        CMLGraph_t ir = cml_ir_get_or_create_context();
        if (ir) {
            SliceParams* new_params = cml_malloc(sizeof(SliceParams));
            if (new_params) {
                new_params->num_dims = params->num_dims;
                new_params->start    = cml_malloc((size_t)params->num_dims * sizeof(int));
                new_params->end      = cml_malloc((size_t)params->num_dims * sizeof(int));
                new_params->step     = cml_malloc((size_t)params->num_dims * sizeof(int));

                if (new_params->start && new_params->end && new_params->step) {
                    memcpy(new_params->start, params->start,
                           (size_t)params->num_dims * sizeof(int));
                    memcpy(new_params->end, params->end, (size_t)params->num_dims * sizeof(int));
                    if (params->step) {
                        memcpy(new_params->step, params->step,
                               (size_t)params->num_dims * sizeof(int));
                    } else {
                        for (int i = 0; i < params->num_dims; i++)
                            new_params->step[i] = 1;
                    }

                    Tensor* inputs[] = {a};
                    if (cml_ir_add_uop(ir, UOP_SLICE, inputs, 1, new_params) == 0) {
                        result = bind_view_to_tail(ir, a, result);
                    } else {
                        cml_free(new_params->start);
                        cml_free(new_params->end);
                        cml_free(new_params->step);
                        cml_free(new_params);
                    }
                } else {
                    if (new_params->start)
                        cml_free(new_params->start);
                    if (new_params->end)
                        cml_free(new_params->end);
                    if (new_params->step)
                        cml_free(new_params->step);
                    cml_free(new_params);
                }
            }
        }
    }

    return result;
}

/**
 * Lazy affine layer input @ weight^T (+ bias): [...,K] -> [...,N]; bias optional.
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_linear(Tensor* input, Tensor* weight, Tensor* bias) {
    if (!input || !weight) {
        CML_ERR_NULL("NULL tensor input to uop_linear");
    }
    if (input->ndim < 2 || weight->ndim != 2) {
        CML_ERR_NULL("uop_linear: input must be >=2D, weight must be 2D");
    }

    int K = input->shape[input->ndim - 1];
    int N = weight->shape[0];

    if (weight->shape[1] != K) {
        LOG_ERROR("uop_linear: weight in_features (%d) != input features (%d)", weight->shape[1],
                  K);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    if (bias && bias->numel != (size_t)N) {
        LOG_ERROR("uop_linear: bias numel (%zu) != out_features (%d)", bias->numel, N);
        return NULL;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[3] = {input, weight, bias};
    int num_inputs    = bias ? 3 : 2;

    if (cml_ir_add_uop(ir, UOP_LINEAR, inputs, num_inputs, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(input->shape, input->ndim), input->ndim);
    if (!node->output_shape)
        return NULL;
    node->output_shape[input->ndim - 1] = N;

    if (input->requires_grad || weight->requires_grad || (bias && bias->requires_grad)) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = input->requires_grad;
        node->needs_input_grad[1] = weight->requires_grad;
        if (bias && num_inputs >= 3)
            node->needs_input_grad[2] = bias->requires_grad;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Columns [part * width, (part + 1) * width) of a 2-D tensor.
 * @param x (Tensor*)
 * @param part (int)
 * @param width (int)
 * @return (Tensor*)
 */
static Tensor* gate_columns(Tensor* x, int part, int width) {
    return uop_shrink(x, (int[]){0, part * width}, (int[]){x->shape[0], (part + 1) * width}, 2);
}

/**
 * Fused GRU cell gate math: inputs ih/hh [B,3H], hidden [B,H] -> h_new [B,H].
 * @param ih (Tensor*)
 * @param hh (Tensor*)
 * @param hidden (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_gru_cell(Tensor* ih, Tensor* hh, Tensor* hidden) {
    if (!ih || !hh || !hidden) {
        CML_ERR_NULL("NULL tensor input to uop_gru_cell");
    }
    if (ih->ndim != 2 || hh->ndim != 2 || hidden->ndim != 2) {
        CML_ERR_NULL("uop_gru_cell: inputs must be 2D");
    }
    int B = ih->shape[0];
    int H = hidden->shape[1];
    if (ih->shape[1] != 3 * H || hh->shape[1] != 3 * H || hh->shape[0] != B ||
        hidden->shape[0] != B) {
        LOG_ERROR("uop_gru_cell: shape mismatch (ih[%d,%d] hh[%d,%d] hidden[%d,%d])", ih->shape[0],
                  ih->shape[1], hh->shape[0], hh->shape[1], hidden->shape[0], hidden->shape[1]);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    if (hidden->dtype == DTYPE_FLOAT64 || ih->dtype == DTYPE_FLOAT64) {
        Tensor* reset  = uop_sigmoid(uop_add(gate_columns(ih, 0, H), gate_columns(hh, 0, H)));
        Tensor* update = uop_sigmoid(uop_add(gate_columns(ih, 1, H), gate_columns(hh, 1, H)));
        Tensor* fresh =
            uop_tanh(uop_add(gate_columns(ih, 2, H), uop_mul(reset, gate_columns(hh, 2, H))));
        return uop_add(fresh, uop_mul(update, uop_sub(hidden, fresh)));
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[3] = {ih, hh, hidden};
    if (cml_ir_add_uop(ir, UOP_GRU_CELL, inputs, 3, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = B;
    node->output_shape[1] = H;

    if (ih->requires_grad || hh->requires_grad || hidden->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = ih->requires_grad;
        node->needs_input_grad[1] = hh->requires_grad;
        node->needs_input_grad[2] = hidden->requires_grad;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_gru_cell: packs [dih(3H) | dhh(3H) | dhidden(H)] into [B,7H].
 * @param grad_h (Tensor*)
 * @param ih (Tensor*)
 * @param hh (Tensor*)
 * @param hidden (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_gru_cell_bwd(Tensor* grad_h, Tensor* ih, Tensor* hh, Tensor* hidden) {
    if (!grad_h || !ih || !hh || !hidden) {
        CML_ERR_NULL("NULL tensor input to uop_gru_cell_bwd");
    }
    if (grad_h->ndim != 2)
        CML_ERR_NULL("uop_gru_cell_bwd: grad_h must be 2D");
    int B = grad_h->shape[0];
    int H = grad_h->shape[1];

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[4] = {grad_h, ih, hh, hidden};
    if (cml_ir_add_uop(ir, UOP_GRU_CELL_BWD, inputs, 4, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = B;
    node->output_shape[1] = 7 * H;

    return tensor_from_ir_node(node, ir);
}

/**
 * Fused LSTM cell gate math: gates [B,4H], c_prev [B,H] -> packed [B,2H].
 * @param gates (Tensor*)
 * @param c_prev (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_lstm_cell(Tensor* gates, Tensor* c_prev) {
    if (!gates || !c_prev) {
        CML_ERR_NULL("NULL tensor input to uop_lstm_cell");
    }
    if (gates->ndim != 2 || c_prev->ndim != 2) {
        CML_ERR_NULL("uop_lstm_cell: inputs must be 2D");
    }
    int B = c_prev->shape[0];
    int H = c_prev->shape[1];
    if (gates->shape[0] != B || gates->shape[1] != 4 * H) {
        LOG_ERROR("uop_lstm_cell: shape mismatch (gates[%d,%d] c_prev[%d,%d])", gates->shape[0],
                  gates->shape[1], c_prev->shape[0], c_prev->shape[1]);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    if (gates->dtype == DTYPE_FLOAT64 || c_prev->dtype == DTYPE_FLOAT64) {
        Tensor* input =
            uop_mul(uop_sigmoid(gate_columns(gates, 0, H)), uop_tanh(gate_columns(gates, 2, H)));
        Tensor* keep   = uop_mul(uop_sigmoid(gate_columns(gates, 1, H)), c_prev);
        Tensor* cell   = uop_add(keep, input);
        Tensor* hidden = uop_mul(uop_sigmoid(gate_columns(gates, 3, H)), uop_tanh(cell));
        return hidden && cell ? uop_cat((Tensor*[]){hidden, cell}, 2, 1) : NULL;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[2] = {gates, c_prev};
    if (cml_ir_add_uop(ir, UOP_LSTM_CELL, inputs, 2, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = B;
    node->output_shape[1] = 2 * H;

    if (gates->requires_grad || c_prev->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = gates->requires_grad;
        node->needs_input_grad[1] = c_prev->requires_grad;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_lstm_cell: packs [dgates(4H) | dc_prev(H)] into [B,5H].
 * @param grad_packed (Tensor*)
 * @param gates (Tensor*)
 * @param c_prev (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_lstm_cell_bwd(Tensor* grad_packed, Tensor* gates, Tensor* c_prev) {
    if (!grad_packed || !gates || !c_prev) {
        CML_ERR_NULL("NULL tensor input to uop_lstm_cell_bwd");
    }
    if (c_prev->ndim != 2)
        CML_ERR_NULL("uop_lstm_cell_bwd: c_prev must be 2D");
    int B = c_prev->shape[0];
    int H = c_prev->shape[1];

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[3] = {grad_packed, gates, c_prev};
    if (cml_ir_add_uop(ir, UOP_LSTM_CELL_BWD, inputs, 3, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = B;
    node->output_shape[1] = 5 * H;

    return tensor_from_ir_node(node, ir);
}

/**
 * Fused RNN (tanh) cell: ih, hh [B,H] -> h_new = tanh(ih+hh) [B,H].
 * @param ih (Tensor*)
 * @param hh (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_rnn_cell(Tensor* ih, Tensor* hh) {
    if (!ih || !hh) {
        CML_ERR_NULL("NULL tensor input to uop_rnn_cell");
    }
    if (ih->ndim != 2 || hh->ndim != 2) {
        CML_ERR_NULL("uop_rnn_cell: inputs must be 2D");
    }
    int B = ih->shape[0];
    int H = ih->shape[1];
    if (hh->shape[0] != B || hh->shape[1] != H) {
        LOG_ERROR("uop_rnn_cell: shape mismatch");
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }
    if (ih->dtype == DTYPE_FLOAT64 || hh->dtype == DTYPE_FLOAT64)
        return uop_tanh(uop_add(ih, hh));
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[2] = {ih, hh};
    if (cml_ir_add_uop(ir, UOP_RNN_CELL, inputs, 2, NULL) != 0)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = B;
    node->output_shape[1] = H;
    if (ih->requires_grad || hh->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = ih->requires_grad;
        node->needs_input_grad[1] = hh->requires_grad;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_rnn_cell: da = grad_h * (1 - h_new^2) [B,H].
 * @param grad_h (Tensor*)
 * @param h_new (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_rnn_cell_bwd(Tensor* grad_h, Tensor* h_new) {
    if (!grad_h || !h_new) {
        CML_ERR_NULL("NULL tensor input to uop_rnn_cell_bwd");
    }
    if (grad_h->ndim != 2)
        CML_ERR_NULL("uop_rnn_cell_bwd: grad_h must be 2D");
    int B         = grad_h->shape[0];
    int H         = grad_h->shape[1];
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[2] = {grad_h, h_new};
    if (cml_ir_add_uop(ir, UOP_RNN_CELL_BWD, inputs, 2, NULL) != 0)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = B;
    node->output_shape[1] = H;
    return tensor_from_ir_node(node, ir);
}

/**
 * x / sqrt(mean(x^2) + eps) over the last dim, from primitive uops.
 * @param x (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
static Tensor* over_root_mean_square(Tensor* x, float eps) {
    Tensor* mean = uop_mean_dim(uop_square(x), x->ndim - 1, true);
    return mean ? uop_div(x, uop_sqrt(uop_add(mean, uop_fill(mean->shape, mean->ndim, eps))))
                : NULL;
}

/**
 * View a normalization weight as the [D] vector the fused kernels read.
 * @param weight (Tensor*)
 * @param x (const Tensor*) tensor normalized over its last dim D
 * @return (Tensor*) NULL unless weight holds D elements
 */
static Tensor* norm_weight(Tensor* weight, const Tensor* x) {
    int width = x->ndim > 0 ? x->shape[x->ndim - 1] : 0;
    if (width <= 0 || weight->numel != (size_t)width)
        CML_ERR_NULL("normalization weight must hold one value per element of the last dim");
    return weight->ndim == 1 ? weight : uop_reshape_to(weight, &width, 1);
}

/**
 * Fused LayerNorm over the last dim; gamma and beta may each be NULL.
 * @param x (Tensor*)
 * @param gamma (Tensor*)
 * @param beta (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_layernorm(Tensor* x, Tensor* gamma, Tensor* beta, float eps) {
    if (!x) {
        CML_ERR_NULL("NULL tensor input to uop_layernorm");
    }
    if ((gamma && !(gamma = norm_weight(gamma, x))) || (beta && !(beta = norm_weight(beta, x))))
        return NULL;
    if (!gamma != !beta) {
        Tensor* y = uop_layernorm(x, NULL, NULL, eps);
        return gamma ? uop_mul(y, gamma) : uop_add(y, beta);
    }
    if (x->dtype == DTYPE_FLOAT64 && x->ndim > 0) {
        Tensor* d = uop_sub(x, uop_mean_dim(x, x->ndim - 1, true));
        Tensor* y = d ? over_root_mean_square(d, eps) : NULL;
        return gamma && beta ? uop_add(uop_mul(y, gamma), beta) : y;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    LayerNormUOpParams* p = cml_malloc(sizeof(LayerNormUOpParams));
    if (!p)
        return NULL;
    p->eps = eps;

    int affine        = (gamma && beta) ? 1 : 0;
    Tensor* inputs[3] = {x, gamma, beta};
    int ni            = affine ? 3 : 1;
    if (cml_ir_add_uop(ir, UOP_LAYERNORM, inputs, ni, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc((size_t)x->ndim * sizeof(int)), x->ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < x->ndim; i++)
        node->output_shape[i] = x->shape[i];
    if (x->requires_grad || (gamma && gamma->requires_grad) || (beta && beta->requires_grad)) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = x->requires_grad;
        if (affine) {
            node->needs_input_grad[1] = gamma->requires_grad;
            node->needs_input_grad[2] = beta->requires_grad;
        }
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_layernorm: flat [dx (rows*D) | dgamma (D) | dbeta (D)].
 * @param grad_y (Tensor*)
 * @param x (Tensor*)
 * @param gamma (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_layernorm_bwd(Tensor* grad_y, Tensor* x, Tensor* gamma, float eps) {
    if (!grad_y || !x) {
        CML_ERR_NULL("NULL tensor input to uop_layernorm_bwd");
    }
    if (x->ndim < 1 || x->shape[x->ndim - 1] <= 0)
        CML_ERR_NULL("uop_layernorm_bwd: x needs a non-empty last dim");
    int D         = x->shape[x->ndim - 1];
    size_t rows   = x->numel / (size_t)D;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    LayerNormUOpParams* p = cml_malloc(sizeof(LayerNormUOpParams));
    if (!p)
        return NULL;
    p->eps = eps;

    Tensor* inputs[3] = {grad_y, x, gamma};
    int ni            = gamma ? 3 : 2;
    if (cml_ir_add_uop(ir, UOP_LAYERNORM_BWD, inputs, ni, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(sizeof(int)), 1);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = (int)(rows * (size_t)D) + 2 * D;
    return tensor_from_ir_node(node, ir);
}

/**
 * Fused RMSNorm over the last dim: y = x * rsqrt(mean(x^2) + eps) * weight.
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_rmsnorm(Tensor* x, Tensor* weight, float eps) {
    if (!x || !weight) {
        CML_ERR_NULL("NULL tensor input to uop_rmsnorm");
    }
    if (!(weight = norm_weight(weight, x)))
        return NULL;
    if (x->dtype == DTYPE_FLOAT64 && x->ndim > 0)
        return uop_mul(over_root_mean_square(x, eps), weight);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    LayerNormUOpParams* p = cml_malloc(sizeof(LayerNormUOpParams));
    if (!p)
        return NULL;
    p->eps = eps;

    Tensor* inputs[2] = {x, weight};
    if (cml_ir_add_uop(ir, UOP_RMSNORM, inputs, 2, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc((size_t)x->ndim * sizeof(int)), x->ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < x->ndim; i++)
        node->output_shape[i] = x->shape[i];
    if (x->requires_grad || weight->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = x->requires_grad;
        node->needs_input_grad[1] = weight->requires_grad;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_rmsnorm: flat [dx (rows*D) | dweight (D)].
 * @param grad_y (Tensor*)
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_rmsnorm_bwd(Tensor* grad_y, Tensor* x, Tensor* weight, float eps) {
    if (!grad_y || !x || !weight) {
        CML_ERR_NULL("NULL tensor input to uop_rmsnorm_bwd");
    }
    if (x->ndim < 1 || x->shape[x->ndim - 1] <= 0)
        CML_ERR_NULL("uop_rmsnorm_bwd: x needs a non-empty last dim");
    int D         = x->shape[x->ndim - 1];
    size_t rows   = x->numel / (size_t)D;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    LayerNormUOpParams* p = cml_malloc(sizeof(LayerNormUOpParams));
    if (!p)
        return NULL;
    p->eps = eps;

    Tensor* inputs[3] = {grad_y, x, weight};
    if (cml_ir_add_uop(ir, UOP_RMSNORM_BWD, inputs, 3, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(sizeof(int)), 1);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = (int)(rows * (size_t)D) + D;
    return tensor_from_ir_node(node, ir);
}

/**
 * Matrix multiply a @ b (delegates to tensor_matmul, which handles batching/broadcast).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_matmul(Tensor* a, Tensor* b) {
    if (!a || !b) {
        CML_ERR_NULL("NULL tensor input to uop_matmul");
    }

    extern Tensor* tensor_matmul(Tensor*, Tensor*);
    return tensor_matmul(a, b);
}

/**
 * Constant-filled float32 CPU tensor of the given shape (lazy source node).
 * @param shape (int*)
 * @param ndim (int)
 * @param value (float)
 * @return (Tensor*)
 */
Tensor* uop_fill(int* shape, int ndim, float value) {
    return uop_fill_ex(shape, ndim, value, DTYPE_FLOAT32, DEVICE_CPU);
}

/**
 * Constant-filled tensor with explicit dtype/device (lazy UOP_FILL source node).
 * @param shape (int*)
 * @param ndim (int)
 * @param value (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_fill_ex(int* shape, int ndim, float value, DType dtype, DeviceType device) {
    if (!shape || ndim <= 0) {
        CML_ERR_NULL("Invalid shape for uop_fill_ex");
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    FillParams* params = cml_malloc(sizeof(FillParams));
    if (!params)
        return NULL;

    params->value  = value;
    params->ndim   = ndim;
    params->dtype  = dtype;
    params->device = device;
    params->shape  = cml_malloc((size_t)ndim * sizeof(int));
    if (!params->shape) {
        cml_free(params);
        return NULL;
    }
    memcpy(params->shape, shape, (size_t)ndim * sizeof(int));

    if (cml_ir_add_uop(ir, UOP_FILL, NULL, 0, params) != 0) {
        cml_free(params->shape);
        cml_free(params);
        return NULL;
    }

    return cml_uop_finish_source_node(ir, shape, ndim, dtype, device);
}

/**
 * Materialize a constant tensor by copying `data` into a lazy UOP_CONST source node.
 * @param data (const void*)
 * @param data_size (size_t)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_const(const void* data, size_t data_size, int* shape, int ndim, DType dtype,
                  DeviceType device) {
    if (!data || data_size == 0 || !shape || ndim <= 0) {
        CML_ERR_NULL("Invalid arguments for uop_const");
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ConstParams* params = cml_malloc(sizeof(ConstParams));
    if (!params)
        return NULL;

    params->data = cml_malloc(data_size);
    if (!params->data) {
        cml_free(params);
        return NULL;
    }
    memcpy(params->data, data, data_size);
    params->data_size = data_size;
    params->dtype     = dtype;
    params->device    = device;
    params->ndim      = ndim;
    params->shape     = cml_malloc((size_t)ndim * sizeof(int));
    if (!params->shape) {
        cml_free(params->data);
        cml_free(params);
        return NULL;
    }
    memcpy(params->shape, shape, (size_t)ndim * sizeof(int));

    if (cml_ir_add_uop(ir, UOP_CONST, NULL, 0, params) != 0) {
        cml_free(params->shape);
        cml_free(params->data);
        cml_free(params);
        return NULL;
    }

    return cml_uop_finish_source_node(ir, shape, ndim, dtype, device);
}

/**
 * Lazy U(0,1) random source tensor of the given shape/dtype/device.
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_rand_uniform(int* shape, int ndim, DType dtype, DeviceType device) {
    if (!shape || ndim <= 0) {
        CML_ERR_NULL("Invalid shape for uop_rand_uniform");
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    RandParams* params = cml_malloc(sizeof(RandParams));
    if (!params)
        return NULL;
    params->dtype  = dtype;
    params->device = device;
    params->rng    = cml_rng_reserve(tensor_numel(shape, ndim), 2);

    if (cml_ir_add_uop(ir, UOP_RAND_UNIFORM, NULL, 0, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return cml_uop_finish_source_node(ir, shape, ndim, dtype, device);
}

/**
 * Lazy standard-normal N(0,1) random source tensor of the given shape/dtype/device.
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_rand_normal(int* shape, int ndim, DType dtype, DeviceType device) {
    if (!shape || ndim <= 0) {
        CML_ERR_NULL("Invalid shape for uop_rand_normal");
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    RandParams* params = cml_malloc(sizeof(RandParams));
    if (!params)
        return NULL;
    params->dtype  = dtype;
    params->device = device;
    params->rng    = cml_rng_reserve(tensor_numel(shape, ndim), 2);

    if (cml_ir_add_uop(ir, UOP_RAND_NORMAL, NULL, 0, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return cml_uop_finish_source_node(ir, shape, ndim, dtype, device);
}

/**
 * Lazy 1-D range [start, end) stepped by `step`; length is ceil((end-start)/step).
 * @param start (float)
 * @param end (float)
 * @param step (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_arange_op(float start, float end, float step, DType dtype, DeviceType device) {
    if (step == 0.0f) {
        CML_ERR_NULL("uop_arange_op: step cannot be zero");
    }

    int n = (int)ceilf((end - start) / step);
    if (n <= 0) {
        LOG_ERROR("uop_arange_op: empty range (start=%g end=%g step=%g)", start, end, step);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ArangeParams* params = cml_malloc(sizeof(ArangeParams));
    if (!params)
        return NULL;
    params->start  = start;
    params->end    = end;
    params->step   = step;
    params->dtype  = dtype;
    params->device = device;

    if (cml_ir_add_uop(ir, UOP_ARANGE_OP, NULL, 0, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (!node)
        return NULL;

    int* out_shape = cml_malloc(sizeof(int));
    if (!out_shape)
        return NULL;
    out_shape[0] = n;
    cml_ir_set_output_shape(node, out_shape, 1);
    node->output_dtype  = dtype;
    node->output_device = device;
    node->requires_grad = false;

    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy n x n identity matrix source node.
 * @param n (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_eye_op(int n, DType dtype, DeviceType device) {
    if (n <= 0) {
        LOG_ERROR("uop_eye_op: n must be positive, got %d", n);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    EyeParams* params = cml_malloc(sizeof(EyeParams));
    if (!params)
        return NULL;
    params->n      = n;
    params->dtype  = dtype;
    params->device = device;

    if (cml_ir_add_uop(ir, UOP_EYE_OP, NULL, 0, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (!node)
        return NULL;

    int* out_shape = cml_malloc(2 * sizeof(int));
    if (!out_shape)
        return NULL;
    out_shape[0] = n;
    out_shape[1] = n;
    cml_ir_set_output_shape(node, out_shape, 2);
    node->output_dtype  = dtype;
    node->output_device = device;
    node->requires_grad = false;

    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy random-integer source tensor with values drawn from [low, high).
 * @param low (int)
 * @param high (int)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_rand_int(int low, int high, int* shape, int ndim, DType dtype, DeviceType device) {
    if (!shape || ndim <= 0) {
        CML_ERR_NULL("Invalid shape for uop_rand_int");
    }
    if (low >= high) {
        LOG_ERROR("uop_rand_int: low (%d) must be less than high (%d)", low, high);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    RandIntParams* params = cml_malloc(sizeof(RandIntParams));
    if (!params)
        return NULL;
    params->low    = low;
    params->high   = high;
    params->dtype  = dtype;
    params->device = device;
    params->rng    = cml_rng_reserve(tensor_numel(shape, ndim), 4);

    if (cml_ir_add_uop(ir, UOP_RAND_INT, NULL, 0, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return cml_uop_finish_source_node(ir, shape, ndim, dtype, device);
}

/**
 * NumPy-style gather along `dim` with 1-D `indices`; output shape is
 * indices.shape + input.shape[dim+1:]. Gradient flows only to `input`.
 * @param input (Tensor*)
 * @param indices (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_gather(Tensor* input, Tensor* indices, int dim) {
    if (!input || !indices) {
        CML_ERR_NULL("NULL tensor input to uop_gather");
    }

    if (input->ndim < 1 || indices->ndim != 1) {
        CML_ERR_NULL("uop_gather: input must have at least 1 dim, indices must be 1D");
    }

    int gather_dim = dim;
    if (gather_dim < 0) {
        gather_dim = input->ndim + gather_dim;
    }
    if (gather_dim < 0 || gather_dim >= input->ndim) {
        LOG_ERROR("uop_gather: invalid dimension %d for input with %d dims", dim, input->ndim);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    size_t outer = 1;
    for (int d = 0; d < gather_dim; d++)
        outer *= (size_t)input->shape[d];
    if (outer != 1 && (size_t)indices->numel != outer) {
        CML_ERR_NULL("uop_gather: indices must hold one index per row before dim");
    }

    int tail     = input->ndim - 1 - gather_dim;
    int out_ndim = indices->ndim + tail;
    if (out_ndim <= 0) {
        CML_ERR_NULL("uop_gather: invalid output rank");
    }
    int* out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    memcpy(out_shape, indices->shape, (size_t)indices->ndim * sizeof(int));
    if (tail > 0) {
        memcpy(out_shape + indices->ndim, input->shape + gather_dim + 1,
               (size_t)tail * sizeof(int));
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        cml_free(out_shape);
        return NULL;
    }

    GatherParams* params = cml_malloc(sizeof(GatherParams));
    if (!params) {
        cml_free(out_shape);
        return NULL;
    }
    params->dim = gather_dim;

    Tensor* inputs[] = {input, indices};
    if (cml_ir_add_uop(ir, UOP_GATHER, inputs, 2, params) != 0) {
        cml_free(params);
        cml_free(out_shape);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (!node) {
        cml_free(out_shape);
        return NULL;
    }

    cml_ir_set_output_shape(node, out_shape, out_ndim);

    if (input->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
        node->needs_input_grad[1] = false;
    }

    return tensor_from_ir_node(node, ir);
}

Tensor* uop_index_select(Tensor* x, int dim, const int* index, int n) {
    if (!x || !index || n < 1 || x->ndim > 16 || (dim = resolve_axis(dim, x->ndim)) < 0)
        return NULL;
    for (int i = 0; i < n; i++)
        if (index[i] < 0 || index[i] >= x->shape[dim])
            CML_ERR_NULL("uop_index_select: index out of range");
    int front[16], back[16];
    for (int i = 0; i < x->ndim; i++) {
        front[i] = i == 0 ? dim : (i <= dim ? i - 1 : i);
        back[i]  = i < dim ? i + 1 : (i == dim ? 0 : i);
    }
    PermuteParams to_front = {front, x->ndim}, restore = {back, x->ndim};
    Tensor* idx = uop_const(index, (size_t)n * sizeof(int), &n, 1, DTYPE_INT32, x->device);
    Tensor* t   = dim > 0 ? uop_permute(x, &to_front) : x;
    t           = t && idx ? uop_gather(t, idx, 0) : NULL;
    return t && dim > 0 ? uop_permute(t, &restore) : t;
}

/**
 * Lazy element-wise select: a where cond is non-zero (NaN included), b elsewhere.
 * @param params (WhereParams*)
 * @return (Tensor*)
 */
Tensor* uop_where(WhereParams* params) {
    if (!params || !params->cond || !params->a || !params->b) {
        CML_ERR_NULL("NULL input to uop_where");
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        CML_ERR_NULL("Failed to get or create IR context");
    Tensor* inputs[] = {params->cond, params->a, params->b};
    if (cml_ir_add_uop(ir, UOP_WHERE, inputs, 3, NULL) != 0)
        CML_ERR_NULL("Failed to add IR uop");
    struct IRNode* node = cml_ir_get_tail(ir);
    if (cml_ir_compute_broadcast_shape(node) != 0)
        return NULL;
    node->requires_grad       = params->a->requires_grad || params->b->requires_grad;
    node->needs_input_grad[0] = false;
    node->needs_input_grad[1] = params->a->requires_grad;
    node->needs_input_grad[2] = params->b->requires_grad;
    Tensor* t                 = tensor_from_ir_node(node, ir);
    if (t) {
        t->dtype           = cml_promote_dtype(params->a->dtype, params->b->dtype);
        node->output_dtype = t->dtype;
    }
    return t;
}

/**
 * Lazy ReLU activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_relu(Tensor* x) { return uop_unary_noparam(x, UOP_RELU, true); }
/**
 * Lazy logistic sigmoid activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_sigmoid(Tensor* x) { return uop_unary_noparam(x, UOP_SIGMOID, true); }
/**
 * Lazy tanh activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_tanh(Tensor* x) { return uop_unary_noparam(x, UOP_TANH, true); }

/**
 * Tanh-approximation GELU, composed from primitive uops so it is differentiable.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_gelu(Tensor* x) {
    if (!x) {
        CML_ERR_NULL("NULL tensor input to uop_gelu");
    }

    const float sqrt_2_pi = 0.7978845608f;
    const float coeff     = 0.044715f;

    Tensor* x2 = uop_mul(x, x);
    if (!x2)
        return NULL;
    Tensor* x3 = uop_mul(x2, x);
    if (!x3)
        return NULL;

    Tensor* coeff_tensor = uop_fill(x->shape, x->ndim, coeff);
    if (!coeff_tensor)
        return NULL;
    Tensor* scaled_x3 = uop_mul(coeff_tensor, x3);
    if (!scaled_x3)
        return NULL;

    Tensor* arg = uop_add(x, scaled_x3);
    if (!arg)
        return NULL;

    Tensor* sqrt_tensor = uop_fill(x->shape, x->ndim, sqrt_2_pi);
    if (!sqrt_tensor)
        return NULL;
    Tensor* scaled_arg = uop_mul(sqrt_tensor, arg);
    if (!scaled_arg)
        return NULL;

    Tensor* tanh_result = uop_tanh(scaled_arg);
    if (!tanh_result)
        return NULL;

    Tensor* ones = uop_fill(x->shape, x->ndim, 1.0f);
    if (!ones)
        return NULL;
    Tensor* one_plus_tanh = uop_add(ones, tanh_result);
    if (!one_plus_tanh)
        return NULL;

    Tensor* half_tensor = uop_fill(x->shape, x->ndim, 0.5f);
    if (!half_tensor)
        return NULL;
    Tensor* scaled = uop_mul(half_tensor, one_plus_tanh);
    if (!scaled)
        return NULL;

    return uop_mul(x, scaled);
}

/**
 * Fused softmax over the last dim: y = exp(x-max)/sum(exp(x-max)) per row.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softmax_lastdim(Tensor* x) {
    if (!x) {
        CML_ERR_NULL("NULL tensor input to uop_softmax_lastdim");
    }
    if (x->dtype == DTYPE_FLOAT64 && x->ndim > 0) {
        Tensor* top = uop_max_reduce_dim(x, x->ndim - 1, true);
        Tensor* e   = top ? uop_exp(uop_sub(x, top)) : NULL;
        return e ? uop_div(e, uop_sum_dim(e, x->ndim - 1, true)) : NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[1] = {x};
    if (cml_ir_add_uop(ir, UOP_SOFTMAX, inputs, 1, NULL) != 0)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc((size_t)x->ndim * sizeof(int)), x->ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < x->ndim; i++)
        node->output_shape[i] = x->shape[i];
    if (x->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_softmax_lastdim: dx = y*(grad_y - rowsum(grad_y*y)).
 * @param grad_y (Tensor*)
 * @param y (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softmax_bwd(Tensor* grad_y, Tensor* y) {
    if (!grad_y || !y) {
        CML_ERR_NULL("NULL tensor input to uop_softmax_bwd");
    }
    if (grad_y->numel != y->numel) {
        LOG_ERROR("uop_softmax_bwd: grad_y/y numel mismatch (%zu vs %zu)", grad_y->numel, y->numel);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[2] = {grad_y, y};
    if (cml_ir_add_uop(ir, UOP_SOFTMAX_BWD, inputs, 2, NULL) != 0)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc((size_t)y->ndim * sizeof(int)), y->ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < y->ndim; i++)
        node->output_shape[i] = y->shape[i];
    return tensor_from_ir_node(node, ir);
}

/**
 * Fused log-softmax over the last dim: y = x - max - log(sum exp(x-max)).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_log_softmax_lastdim(Tensor* x) {
    if (!x) {
        CML_ERR_NULL("NULL tensor input to uop_log_softmax_lastdim");
    }
    if (x->dtype == DTYPE_FLOAT64 && x->ndim > 0) {
        int last = x->ndim - 1;
        return uop_sub(x, uop_logsumexp(x, &(ReduceParams){&last, 1, true}));
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[1] = {x};
    if (cml_ir_add_uop(ir, UOP_LOG_SOFTMAX, inputs, 1, NULL) != 0)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc((size_t)x->ndim * sizeof(int)), x->ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < x->ndim; i++)
        node->output_shape[i] = x->shape[i];
    if (x->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of uop_log_softmax_lastdim: dx = grad_y - exp(y)*rowsum(grad_y).
 * @param grad_y (Tensor*)
 * @param y (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_log_softmax_bwd(Tensor* grad_y, Tensor* y) {
    if (!grad_y || !y) {
        CML_ERR_NULL("NULL tensor input to uop_log_softmax_bwd");
    }
    if (grad_y->numel != y->numel) {
        LOG_ERROR("uop_log_softmax_bwd: grad_y/y numel mismatch (%zu vs %zu)", grad_y->numel,
                  y->numel);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    Tensor* inputs[2] = {grad_y, y};
    if (cml_ir_add_uop(ir, UOP_LOG_SOFTMAX_BWD, inputs, 2, NULL) != 0)
        return NULL;
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc((size_t)y->ndim * sizeof(int)), y->ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < y->ndim; i++)
        node->output_shape[i] = y->shape[i];
    return tensor_from_ir_node(node, ir);
}

/**
 * Numerically stable softmax along dim, composed from max/exp/sum uops.
 * @param x (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_softmax(Tensor* x, int dim) {
    if (!x) {
        CML_ERR_NULL("NULL tensor input to uop_softmax");
    }

    int ndim = x->ndim;
    int d    = resolve_axis(dim, ndim);
    if (d < 0)
        return NULL;
    if (x->numel == 0)
        return uop_exp(x);
    if (d == ndim - 1)
        return uop_softmax_lastdim(x);

    ReduceParams max_params = {0};
    max_params.dims         = &dim;
    max_params.num_dims     = 1;
    max_params.keepdim      = true;

    Tensor* max_x = uop_max_reduce(x, &max_params);
    if (!max_x)
        return NULL;

    ExpandParams ep = {x->shape, x->ndim};

    Tensor* max_e = uop_expand(max_x, &ep);
    if (!max_e)
        return NULL;

    Tensor* x_sub_max = uop_sub(x, max_e);
    if (!x_sub_max)
        return NULL;

    Tensor* exp_x = uop_exp(x_sub_max);
    if (!exp_x)
        return NULL;

    ReduceParams sum_params = {0};
    sum_params.dims         = &dim;
    sum_params.num_dims     = 1;
    sum_params.keepdim      = true;

    Tensor* sum_exp = uop_sum(exp_x, &sum_params);
    if (!sum_exp)
        return NULL;

    Tensor* sum_e = uop_expand(sum_exp, &ep);
    if (!sum_e)
        return NULL;

    return uop_div(exp_x, sum_e);
}

/**
 * Leaky ReLU as max(x, negative_slope * x) built from primitive uops.
 * @param x (Tensor*)
 * @param negative_slope (float)
 * @return (Tensor*)
 */
Tensor* uop_leaky_relu(Tensor* x, float negative_slope) {
    if (!x) {
        CML_ERR_NULL("NULL tensor input to uop_leaky_relu");
    }

    Tensor* alpha_tensor = uop_fill(x->shape, x->ndim, negative_slope);
    if (!alpha_tensor)
        return NULL;

    Tensor* alpha_x = uop_mul(alpha_tensor, x);
    if (!alpha_x)
        return NULL;

    return uop_max(x, alpha_x);
}

#define DEFINE_SIMPLE_UNARY_UOP(name, uop_type)                                                    \
    Tensor* name(Tensor* a) { return uop_unary_noparam(a, uop_type, true); }

#define DEFINE_NOGRAD_UNARY_UOP(name, uop_type)                                                    \
    Tensor* name(Tensor* a) { return uop_unary_noparam(a, uop_type, false); }

DEFINE_SIMPLE_UNARY_UOP(uop_sign, UOP_SIGN)
DEFINE_SIMPLE_UNARY_UOP(uop_floor, UOP_FLOOR)
DEFINE_SIMPLE_UNARY_UOP(uop_ceil, UOP_CEIL)
DEFINE_SIMPLE_UNARY_UOP(uop_round, UOP_ROUND)
DEFINE_SIMPLE_UNARY_UOP(uop_log2, UOP_LOG2)
DEFINE_SIMPLE_UNARY_UOP(uop_exp2, UOP_EXP2)
DEFINE_SIMPLE_UNARY_UOP(uop_asin, UOP_ASIN)
DEFINE_SIMPLE_UNARY_UOP(uop_acos, UOP_ACOS)
DEFINE_SIMPLE_UNARY_UOP(uop_atan, UOP_ATAN)
DEFINE_SIMPLE_UNARY_UOP(uop_square, UOP_SQUARE)
DEFINE_SIMPLE_UNARY_UOP(uop_rsqrt, UOP_RSQRT)
DEFINE_SIMPLE_UNARY_UOP(uop_erf, UOP_ERF)

/**
 * Lazy element-wise clamp to [min_val, max_val] (UOP_CLAMP).
 * @param a (Tensor*)
 * @param min_val (float)
 * @param max_val (float)
 * @return (Tensor*)
 */
Tensor* uop_clamp(Tensor* a, float min_val, float max_val) {
    if (!a)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ClampParams* params = cml_malloc(sizeof(ClampParams));
    if (!params)
        return NULL;
    params->min_val = min_val;
    params->max_val = max_val;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_CLAMP, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }
    return finish_samesize_unary(ir, a);
}

/**
 * Lazy product reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_prod(Tensor* a, ReduceParams* params) { return uop_reduce(a, params, UOP_PROD); }

/**
 * Lazy argmax reduction (returns indices; non-differentiable).
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_argmax(Tensor* a, ReduceParams* params) {
    return uop_reduce_ex(widen_for_index(a), params, UOP_ARGMAX, false);
}

/**
 * Lazy argmin reduction (returns indices; non-differentiable).
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_argmin(Tensor* a, ReduceParams* params) {
    return uop_reduce_ex(widen_for_index(a), params, UOP_ARGMIN, false);
}

/**
 * Lazy cumulative sum along `dim` (negative dim wraps); output keeps input shape.
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_cumsum(Tensor* a, int dim) {
    if (a && a->dtype == DTYPE_BOOL)
        a = uop_cast(a, DTYPE_INT64);
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    CumsumParams* params = cml_malloc(sizeof(CumsumParams));
    if (!params)
        return NULL;
    params->dim = dim < 0 ? a->ndim + dim : dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_CUMSUM, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, a);
}

/**
 * Lazy upper-triangular mask, keeping entries on/above the given `diagonal`.
 * @param a (Tensor*)
 * @param diagonal (int)
 * @return (Tensor*)
 */
Tensor* uop_triu(Tensor* a, int diagonal) {
    if (!a || a->ndim < 2)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    TriParams* params = cml_malloc(sizeof(TriParams));
    if (!params)
        return NULL;
    params->diagonal = diagonal;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_TRIU, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, a);
}

/**
 * Lazy lower-triangular mask, keeping entries on/below the given `diagonal`.
 * @param a (Tensor*)
 * @param diagonal (int)
 * @return (Tensor*)
 */
Tensor* uop_tril(Tensor* a, int diagonal) {
    if (!a || a->ndim < 2)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    TriParams* params = cml_malloc(sizeof(TriParams));
    if (!params)
        return NULL;
    params->diagonal = diagonal;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_TRIL, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, a);
}

/**
 * Record a UOP_PAD node with a private copy of `pad_widths`; the IR takes
 * ownership of the params on success. Returns 0, or -1 on allocation failure.
 * @param ir (CMLGraph_t)
 * @param a (Tensor*)
 * @param pad_widths (int*)
 * @param num_dims (int)
 * @param value (float)
 * @param mode (PadMode)
 * @return (int)
 */
static int add_pad_node(CMLGraph_t ir, Tensor* a, int* pad_widths, int num_dims, float value,
                        PadMode mode) {
    PadParams* params = cml_malloc(sizeof(PadParams));
    if (!params)
        return -1;
    params->num_dims   = num_dims;
    params->value      = value;
    params->mode       = mode;
    params->pad_widths = cml_malloc((size_t)(num_dims * 2) * sizeof(int));
    if (!params->pad_widths) {
        cml_free(params);
        return -1;
    }
    memcpy(params->pad_widths, pad_widths, (size_t)(num_dims * 2) * sizeof(int));

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_PAD, inputs, 1, params) != 0) {
        cml_free(params->pad_widths);
        cml_free(params);
        return -1;
    }
    return 0;
}

/**
 * Shared pad builder: emits a UOP_PAD node with the given mode/value and grows each
 * axis by its (before, after) pair from `pad_widths`.
 * @param a (Tensor*)
 * @param pad_widths (int*)
 * @param num_dims (int)
 * @param mode (int)
 * @param value (float)
 * @return (Tensor*)
 */
static Tensor* uop_pad_impl(Tensor* a, int* pad_widths, int num_dims, int mode, float value) {
    if (!a || !pad_widths || num_dims != a->ndim)
        return NULL;
    for (int i = 0; i < a->ndim; i++)
        if (a->shape[i] + pad_widths[i * 2] + pad_widths[i * 2 + 1] < 0)
            return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    if (add_pad_node(ir, a, pad_widths, num_dims, value, mode) != 0)
        return NULL;

    int* out_shape = cml_malloc((size_t)a->ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    for (int i = 0; i < a->ndim; i++)
        out_shape[i] = a->shape[i] + pad_widths[i * 2] + pad_widths[i * 2 + 1];
    return finish_reshaped_unary(ir, a, out_shape, a->ndim);
}

/**
 * Lazy constant padding with `value` (per-axis before/after widths).
 * @param a (Tensor*)
 * @param pad_widths (int*)
 * @param num_dims (int)
 * @param value (float)
 * @return (Tensor*)
 */
Tensor* uop_pad(Tensor* a, int* pad_widths, int num_dims, float value) {
    return uop_pad_impl(a, pad_widths, num_dims, PAD_CONSTANT, value);
}

/**
 * Lazy sort of values along `dim` (negative dim wraps); shape is preserved.
 * @param a (Tensor*)
 * @param dim (int)
 * @param descending (bool)
 * @return (Tensor*)
 */
Tensor* uop_sort(Tensor* a, int dim, bool descending) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    SortParams* params = cml_malloc(sizeof(SortParams));
    if (!params)
        return NULL;
    params->dim        = dim < 0 ? a->ndim + dim : dim;
    params->descending = descending;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_SORT, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy argsort: indices that sort `a` along `dim` (shape preserved).
 * @param a (Tensor*)
 * @param dim (int)
 * @param descending (bool)
 * @return (Tensor*)
 */
Tensor* uop_argsort(Tensor* a, int dim, bool descending) {
    a = widen_for_index(a);
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    SortParams* params = cml_malloc(sizeof(SortParams));
    if (!params)
        return NULL;
    params->dim        = dim < 0 ? a->ndim + dim : dim;
    params->descending = descending;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_ARGSORT, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy top-k along `dim`: returns the k values and, if `indices_out` is set, their
 * indices (derived by shrinking an argsort to the first k of the ordering).
 * @param a (Tensor*)
 * @param k (int)
 * @param dim (int)
 * @param largest (bool)
 * @param indices_out (Tensor**)
 * @return (Tensor*)
 */
Tensor* uop_topk(Tensor* a, int k, int dim, bool largest, Tensor** indices_out) {
    if (!a || k <= 0)
        return NULL;
    int resolved_dim = resolve_axis(dim, a->ndim);
    if (resolved_dim < 0 || k > a->shape[resolved_dim] || a->ndim > 16) {
        LOG_ERROR("uop_topk: invalid k=%d / dim=%d for a %d-D tensor", k, dim, a->ndim);
        return NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    TopkParams* params = cml_malloc(sizeof(TopkParams));
    if (!params)
        return NULL;
    params->k       = k;
    params->dim     = resolved_dim;
    params->largest = largest;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_TOPK, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int* out_shape;
    int out_ndim;
    if (a->ndim == 1) {
        int shape[] = {k};
        out_shape   = tensor_shape_copy(shape, 1);
        out_ndim    = 1;
    } else {
        out_shape = tensor_shape_copy(a->shape, a->ndim);
        if (!out_shape)
            return NULL;
        out_shape[resolved_dim] = k;
        out_ndim                = a->ndim;
    }
    cml_ir_set_output_shape(node, out_shape, out_ndim);

    Tensor* values = tensor_from_ir_node(node, ir);

    if (indices_out) {
        Tensor* order = uop_argsort(a, resolved_dim, largest);
        if (order) {
            int st[16], en[16];
            int nd = a->ndim;
            for (int d = 0; d < nd; d++) {
                st[d] = 0;
                en[d] = a->shape[d];
            }
            en[resolved_dim] = k;
            *indices_out     = uop_shrink(order, st, en, nd);
        } else {
            *indices_out = NULL;
        }
    }

    return values;
}

/**
 * Lazy cumulative product along `dim` (negative dim wraps); shape is preserved.
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_cumprod(Tensor* a, int dim) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    CumsumParams* params = cml_malloc(sizeof(CumsumParams));
    if (!params)
        return NULL;
    params->dim = dim < 0 ? a->ndim + dim : dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_CUMPROD, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy element-wise bitwise AND (broadcasting, no gradient).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_bitwise_and(Tensor* a, Tensor* b) {
    if (!a || !b)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a, b};
    if (cml_ir_add_uop(ir, UOP_BITWISE_AND, inputs, 2, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    if (cml_ir_compute_broadcast_shape(node) != 0)
        return NULL;
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy element-wise bitwise OR (broadcasting, no gradient).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_bitwise_or(Tensor* a, Tensor* b) {
    if (!a || !b)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a, b};
    if (cml_ir_add_uop(ir, UOP_BITWISE_OR, inputs, 2, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    if (cml_ir_compute_broadcast_shape(node) != 0)
        return NULL;
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy element-wise bitwise XOR (broadcasting, no gradient).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_bitwise_xor(Tensor* a, Tensor* b) {
    if (!a || !b)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a, b};
    if (cml_ir_add_uop(ir, UOP_BITWISE_XOR, inputs, 2, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    if (cml_ir_compute_broadcast_shape(node) != 0)
        return NULL;
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy element-wise bitwise NOT (shape preserved, no gradient).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_bitwise_not(Tensor* a) {
    if (!a)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_BITWISE_NOT, inputs, 1, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Coordinates of non-zero elements; eagerly executes `a` to count hits, then emits a
 * UOP_NONZERO node shaped [count] (1-D input) or [count, ndim].
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_nonzero(Tensor* a) {
    if (!a)
        return NULL;
    tensor_ensure_executed(a);
    if (!tensor_data_ptr(a))
        return NULL;

    int count = 0;
    for (size_t i = 0; i < a->numel; i++) {
        if (tensor_get_float(a, i) != 0.0f)
            count++;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_NONZERO, inputs, 1, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    if (a->ndim == 1) {
        int out_shape[] = {count};
        cml_ir_set_output_shape(node, tensor_shape_copy(out_shape, 1), 1);
    } else {
        int out_shape[] = {count, a->ndim};
        cml_ir_set_output_shape(node, tensor_shape_copy(out_shape, 2), 2);
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy masked fill: replace elements of `a` where `mask` is true with `value`.
 * @param a (Tensor*)
 * @param mask (Tensor*)
 * @param value (float)
 * @return (Tensor*)
 */
Tensor* uop_masked_fill(Tensor* a, Tensor* mask, float value) {
    if (!a || !mask)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    MaskedFillParams* params = cml_malloc(sizeof(MaskedFillParams));
    if (!params)
        return NULL;
    params->value = value;

    Tensor* inputs[] = {a, mask};
    if (cml_ir_add_uop(ir, UOP_MASKED_FILL, inputs, 2, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

DEFINE_SIMPLE_UNARY_UOP(uop_log10, UOP_LOG10)
DEFINE_SIMPLE_UNARY_UOP(uop_sinh, UOP_SINH)
DEFINE_SIMPLE_UNARY_UOP(uop_cosh, UOP_COSH)
DEFINE_SIMPLE_UNARY_UOP(uop_asinh, UOP_ASINH)
DEFINE_SIMPLE_UNARY_UOP(uop_acosh, UOP_ACOSH)
DEFINE_SIMPLE_UNARY_UOP(uop_atanh, UOP_ATANH)
DEFINE_SIMPLE_UNARY_UOP(uop_trunc, UOP_TRUNC)
DEFINE_NOGRAD_UNARY_UOP(uop_isinf, UOP_ISINF)
DEFINE_NOGRAD_UNARY_UOP(uop_isnan, UOP_ISNAN)
DEFINE_NOGRAD_UNARY_UOP(uop_isfinite, UOP_ISFINITE)
DEFINE_NOGRAD_UNARY_UOP(uop_logical_not, UOP_LOGICAL_NOT)

#undef DEFINE_SIMPLE_UNARY_UOP
#undef DEFINE_NOGRAD_UNARY_UOP

#define DEFINE_BINARY_UOP(name, uop_type, has_grad)                                                \
    Tensor* name(Tensor* a, Tensor* b) {                                                           \
        return uop_binary_ex(a, b, uop_type, has_grad, BINARY_DTYPE_INFERRED);                     \
    }

#define DEFINE_PROMOTED_BINARY_UOP(name, uop_type, has_grad)                                       \
    Tensor* name(Tensor* a, Tensor* b) {                                                           \
        return uop_binary_ex(a, b, uop_type, has_grad, BINARY_DTYPE_PROMOTE);                      \
    }

#define DEFINE_BOOL_CMP_UOP(name, uop_type)                                                        \
    Tensor* name(Tensor* a, Tensor* b) {                                                           \
        return uop_binary_ex(a, b, uop_type, false, BINARY_DTYPE_BOOL);                            \
    }

DEFINE_PROMOTED_BINARY_UOP(uop_idiv, UOP_IDIV, false)
DEFINE_PROMOTED_BINARY_UOP(uop_mod, UOP_MOD, true)
DEFINE_PROMOTED_BINARY_UOP(uop_minimum, UOP_MINIMUM, true)
DEFINE_PROMOTED_BINARY_UOP(uop_copysign, UOP_COPYSIGN, true)
DEFINE_BINARY_UOP(uop_lshift, UOP_LSHIFT, false)
DEFINE_BINARY_UOP(uop_rshift, UOP_RSHIFT, false)
DEFINE_BINARY_UOP(uop_logical_and, UOP_LOGICAL_AND, false)
DEFINE_BINARY_UOP(uop_logical_or, UOP_LOGICAL_OR, false)

DEFINE_BOOL_CMP_UOP(uop_cmpeq, UOP_CMPEQ)
DEFINE_BOOL_CMP_UOP(uop_cmpne, UOP_CMPNE)
DEFINE_BOOL_CMP_UOP(uop_cmple, UOP_CMPLE)
DEFINE_BOOL_CMP_UOP(uop_cmpgt, UOP_CMPGT)
DEFINE_BOOL_CMP_UOP(uop_cmpge, UOP_CMPGE)

#undef DEFINE_BINARY_UOP
#undef DEFINE_PROMOTED_BINARY_UOP

/**
 * Lazy element-wise log(exp(a) + exp(b)) (broadcasting); integers convert to float32.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_logaddexp(Tensor* a, Tensor* b) {
    return uop_binary(as_float(a), as_float(b), UOP_LOGADDEXP);
}

#undef DEFINE_BOOL_CMP_UOP

/**
 * Lazy min-value reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_min_reduce(Tensor* a, ReduceParams* params) {
    return uop_reduce(a, params, UOP_MIN_REDUCE);
}

/**
 * Lazy variance reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_var(Tensor* a, ReduceParams* params) { return uop_reduce(a, params, UOP_VAR); }

/**
 * Lazy standard-deviation reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_std(Tensor* a, ReduceParams* params) { return uop_reduce(a, params, UOP_STD); }

/**
 * Lazy "any non-zero" reduction over `params` axes (non-differentiable).
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_any(Tensor* a, ReduceParams* params) {
    return uop_reduce_ex(a, params, UOP_ANY, false);
}

/**
 * Lazy "all non-zero" reduction over `params` axes (non-differentiable).
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_all(Tensor* a, ReduceParams* params) {
    return uop_reduce_ex(a, params, UOP_ALL, false);
}

/**
 * Lazy numerically-stable log-sum-exp reduction over `params` axes.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_logsumexp(Tensor* a, ReduceParams* params) {
    return uop_reduce(a, params, UOP_LOGSUMEXP);
}

/**
 * Lazy cumulative maximum along `dim` (negative dim wraps); shape is preserved.
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_cummax(Tensor* a, int dim) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    CumsumParams* params = cml_malloc(sizeof(CumsumParams));
    if (!params)
        return NULL;
    params->dim = dim < 0 ? a->ndim + dim : dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_CUMMAX, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy cumulative minimum along `dim` (negative dim wraps); shape is preserved.
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_cummin(Tensor* a, int dim) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    CumsumParams* params = cml_malloc(sizeof(CumsumParams));
    if (!params)
        return NULL;
    params->dim = dim < 0 ? a->ndim + dim : dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_CUMMIN, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Concatenate tensors along existing axis `dim`; all other dimensions must match.
 * Output extent along `dim` is the sum of the inputs' extents.
 * @param tensors (Tensor**)
 * @param num_tensors (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_cat(Tensor** tensors, int num_tensors, int dim) {
    if (!tensors || num_tensors <= 0 || !tensors[0])
        return NULL;
    if (dim < 0)
        dim = tensors[0]->ndim + dim;
    if (dim < 0 || dim >= tensors[0]->ndim)
        return NULL;

    int ndim = tensors[0]->ndim;
    for (int t = 1; t < num_tensors; t++) {
        if (!tensors[t] || tensors[t]->ndim != ndim)
            return NULL;
        for (int d = 0; d < ndim; d++) {
            if (d != dim && tensors[t]->shape[d] != tensors[0]->shape[d])
                return NULL;
        }
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    CatParams* params = cml_malloc(sizeof(CatParams));
    if (!params)
        return NULL;
    params->dim         = dim;
    params->num_tensors = num_tensors;

    if (cml_ir_add_uop(ir, UOP_CAT, tensors, num_tensors, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int* out_shape      = tensor_shape_copy(tensors[0]->shape, ndim);
    if (!out_shape)
        return NULL;
    out_shape[dim] = 0;
    for (int t = 0; t < num_tensors; t++)
        out_shape[dim] += tensors[t]->shape[dim];
    cml_ir_set_output_shape(node, out_shape, ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Stack equally-shaped tensors along a new axis `dim`, adding one dimension of size
 * num_tensors.
 * @param tensors (Tensor**)
 * @param num_tensors (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_stack(Tensor** tensors, int num_tensors, int dim) {
    if (!tensors || num_tensors <= 0 || !tensors[0])
        return NULL;
    int ndim = tensors[0]->ndim;
    if (dim < 0)
        dim = ndim + 1 + dim;
    if (dim < 0 || dim > ndim)
        return NULL;

    for (int t = 1; t < num_tensors; t++) {
        if (!tensors[t] || tensors[t]->ndim != ndim)
            return NULL;
        for (int d = 0; d < ndim; d++) {
            if (tensors[t]->shape[d] != tensors[0]->shape[d])
                return NULL;
        }
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    StackParams* params = cml_malloc(sizeof(StackParams));
    if (!params)
        return NULL;
    params->dim         = dim;
    params->num_tensors = num_tensors;

    if (cml_ir_add_uop(ir, UOP_STACK, tensors, num_tensors, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int out_ndim        = ndim + 1;
    int* out_shape      = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    int si = 0;
    for (int d = 0; d < out_ndim; d++) {
        if (d == dim)
            out_shape[d] = num_tensors;
        else
            out_shape[d] = tensors[0]->shape[si++];
    }
    cml_ir_set_output_shape(node, out_shape, out_ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy scatter: write `src` into a copy of `a` at positions given by `index` along `dim`.
 * @param a (Tensor*)
 * @param dim (int)
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_scatter(Tensor* a, int dim, Tensor* index, Tensor* src) {
    if (!a || !index || !src || (dim = resolve_axis(dim, a->ndim)) < 0 || index->ndim != a->ndim ||
        src->ndim != a->ndim)
        return NULL;
    for (int d = 0; d < a->ndim; d++)
        if (index->shape[d] > src->shape[d] || (d != dim && index->shape[d] > a->shape[d]))
            return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ScatterParams* params = cml_malloc(sizeof(ScatterParams));
    if (!params)
        return NULL;
    params->dim = dim;

    Tensor* inputs[] = {a, index, src};
    if (cml_ir_add_uop(ir, UOP_SCATTER, inputs, 3, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, tensor_shape_copy(a->shape, a->ndim), a->ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy circular shift of elements by `shift` along `dim` (negative dim wraps).
 * @param a (Tensor*)
 * @param shift (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_roll(Tensor* a, int shift, int dim) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    RollParams* params = cml_malloc(sizeof(RollParams));
    if (!params)
        return NULL;
    params->shift = shift;
    params->dim   = dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_ROLL, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, a);
}

/**
 * Lazy reverse of elements along `dim` (negative dim wraps).
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_flip(Tensor* a, int dim) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    FlipParams* params = cml_malloc(sizeof(FlipParams));
    if (!params)
        return NULL;
    params->dim = dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_FLIP, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, a);
}

/**
 * Lazy flatten of dims [start_dim, end_dim] into one (negative indices wrap).
 * @param a (Tensor*)
 * @param start_dim (int)
 * @param end_dim (int)
 * @return (Tensor*)
 */
Tensor* uop_flatten(Tensor* a, int start_dim, int end_dim) {
    if (!a)
        return NULL;
    if (start_dim < 0)
        start_dim = a->ndim + start_dim;
    if (end_dim < 0)
        end_dim = a->ndim + end_dim;
    if (start_dim < 0 || end_dim >= a->ndim || start_dim > end_dim)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    FlattenParams* params = cml_malloc(sizeof(FlattenParams));
    if (!params)
        return NULL;
    params->start_dim = start_dim;
    params->end_dim   = end_dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_FLATTEN, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    int out_ndim   = a->ndim - (end_dim - start_dim);
    int* out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    int oi = 0;
    for (int i = 0; i < a->ndim; i++) {
        if (i == start_dim) {
            int flat_size = 1;
            for (int j = start_dim; j <= end_dim; j++)
                flat_size *= a->shape[j];
            out_shape[oi++] = flat_size;
            i               = end_dim;
        } else {
            out_shape[oi++] = a->shape[i];
        }
    }
    return finish_reshaped_unary(ir, a, out_shape, out_ndim);
}

/**
 * Lazy unflatten: split `dim` into `sizes` (whose product must equal the current extent).
 * @param a (Tensor*)
 * @param dim (int)
 * @param sizes (int*)
 * @param num_sizes (int)
 * @return (Tensor*)
 */
Tensor* uop_unflatten(Tensor* a, int dim, int* sizes, int num_sizes) {
    if (!a || !sizes || num_sizes <= 0)
        return NULL;
    if (dim < 0)
        dim = a->ndim + dim;
    if (dim < 0 || dim >= a->ndim)
        return NULL;

    long long product = 1;
    for (int i = 0; i < num_sizes; i++) {
        if (sizes[i] < 0)
            return NULL;
        product *= sizes[i];
        if (product > a->shape[dim])
            return NULL;
    }
    if (product != a->shape[dim])
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    UnflattenParams* params = cml_malloc(sizeof(UnflattenParams));
    if (!params)
        return NULL;
    params->dim       = dim;
    params->num_sizes = num_sizes;
    params->sizes     = cml_malloc((size_t)num_sizes * sizeof(int));
    if (!params->sizes) {
        cml_free(params);
        return NULL;
    }
    memcpy(params->sizes, sizes, (size_t)num_sizes * sizeof(int));

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_UNFLATTEN, inputs, 1, params) != 0) {
        cml_free(params->sizes);
        cml_free(params);
        return NULL;
    }

    int out_ndim   = a->ndim - 1 + num_sizes;
    int* out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    int oi = 0;
    for (int i = 0; i < a->ndim; i++) {
        if (i == dim) {
            for (int j = 0; j < num_sizes; j++)
                out_shape[oi++] = sizes[j];
        } else {
            out_shape[oi++] = a->shape[i];
        }
    }
    return finish_reshaped_unary(ir, a, out_shape, out_ndim);
}

/**
 * Lazy diagonal op: a 1-D input becomes a diagonal matrix, a 2-D input yields its
 * `offset` diagonal.
 * @param a (Tensor*)
 * @param offset (int)
 * @return (Tensor*)
 */
Tensor* uop_diag(Tensor* a, int offset) {
    if (!a || (a->ndim != 1 && a->ndim != 2))
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    DiagParams* params = cml_malloc(sizeof(DiagParams));
    if (!params)
        return NULL;
    params->offset = offset;
    params->dim1   = 0;
    params->dim2   = 1;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_DIAG, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (a->ndim == 1) {
        int n           = a->shape[0] + abs(offset);
        int out_shape[] = {n, n};
        cml_ir_set_output_shape(node, tensor_shape_copy(out_shape, 2), 2);
    } else if (a->ndim == 2) {
        int rows = a->shape[0], cols = a->shape[1];
        int diag_len = 0;
        if (offset >= 0)
            diag_len = (rows < cols - offset) ? rows : cols - offset;
        else
            diag_len = (rows + offset < cols) ? rows + offset : cols;
        if (diag_len < 0)
            diag_len = 0;
        int out_shape[] = {diag_len};
        cml_ir_set_output_shape(node, tensor_shape_copy(out_shape, 1), 1);
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy one-hot encode: append a trailing `num_classes` dimension (non-differentiable).
 * @param a (Tensor*)
 * @param num_classes (int)
 * @return (Tensor*)
 */
Tensor* uop_one_hot(Tensor* a, int num_classes) {
    if (!a || num_classes <= 0)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    OneHotParams* params = cml_malloc(sizeof(OneHotParams));
    if (!params)
        return NULL;
    params->num_classes = num_classes;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_ONE_HOT, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int out_ndim        = a->ndim + 1;
    int* out_shape      = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    for (int i = 0; i < a->ndim; i++)
        out_shape[i] = a->shape[i];
    out_shape[a->ndim] = num_classes;
    cml_ir_set_output_shape(node, out_shape, out_ndim);
    node->requires_grad = false;
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy complementary error function erfc(a).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_erfc(Tensor* a) { return uop_unary_noparam(a, UOP_ERFC, true); }

/**
 * Lazy elementwise conversion of a to dtype; differentiable only between float dtypes.
 * @param a (Tensor*)
 * @param dtype (DType)
 * @return (Tensor*)
 */
Tensor* uop_cast(Tensor* a, DType dtype) {
    if (!a)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    CastParams* params = cml_malloc(sizeof(CastParams));
    if (!params)
        return NULL;
    params->dtype    = dtype;
    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_CAST, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    node->output_dtype  = dtype;
    Tensor* t           = finish_samesize_unary(ir, a);
    if (!t)
        return NULL;
    t->dtype = dtype;
    if (!cml_dtype_is_float(dtype) || !cml_dtype_is_float(a->dtype)) {
        node->requires_grad       = false;
        node->needs_input_grad[0] = false;
        t->requires_grad          = false;
    }
    return t;
}

/**
 * Lazy linear interpolation a + t*(b - a), composed from primitive uops.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_lerp(Tensor* a, Tensor* b, Tensor* t) {
    if (!a || !b || !t)
        return NULL;

    Tensor* diff = uop_sub(b, a);
    if (!diff)
        return NULL;
    Tensor* scaled = uop_mul(t, diff);
    if (!scaled)
        return NULL;
    return uop_add(a, scaled);
}

/**
 * Lazy tile: repeat the tensor `repeats[i]` times along each axis i.
 * @param a (Tensor*)
 * @param repeats (int*)
 * @param num_dims (int)
 * @return (Tensor*)
 */
Tensor* uop_tile(Tensor* a, int* repeats, int num_dims) {
    if (!a || !repeats || num_dims != a->ndim)
        return NULL;
    for (int i = 0; i < num_dims; i++)
        if (repeats[i] < 0)
            return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    TileParams* params = cml_malloc(sizeof(TileParams));
    if (!params)
        return NULL;
    params->num_dims = num_dims;
    params->repeats  = cml_malloc((size_t)num_dims * sizeof(int));
    if (!params->repeats) {
        cml_free(params);
        return NULL;
    }
    memcpy(params->repeats, repeats, (size_t)num_dims * sizeof(int));

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_TILE, inputs, 1, params) != 0) {
        cml_free(params->repeats);
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int* out_shape      = cml_malloc((size_t)num_dims * sizeof(int));
    if (!out_shape)
        return NULL;
    for (int i = 0; i < num_dims; i++)
        out_shape[i] = a->shape[i] * repeats[i];
    cml_ir_set_output_shape(node, out_shape, num_dims);
    if (a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy repeat-interleave: duplicate each element `repeats` times along `dim`.
 * @param a (Tensor*)
 * @param repeats (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_repeat_interleave(Tensor* a, int repeats, int dim) {
    if (!a || repeats <= 0)
        return NULL;
    if (dim < 0)
        dim = a->ndim + dim;
    if (dim < 0 || dim >= a->ndim)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    RepeatInterleaveParams* params = cml_malloc(sizeof(RepeatInterleaveParams));
    if (!params)
        return NULL;
    params->repeats = repeats;
    params->dim     = dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_REPEAT_INTERLEAVE, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    int* out_shape = tensor_shape_copy(a->shape, a->ndim);
    if (!out_shape)
        return NULL;
    out_shape[dim] *= repeats;
    return finish_reshaped_unary(ir, a, out_shape, a->ndim);
}

/**
 * Lazy matrix trace (sum of the main diagonal) of a 2-D tensor; result shape [1].
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_trace(Tensor* a) {
    if (!a || a->ndim != 2)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_TRACE, inputs, 1, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);
    int out_shape[]     = {1};
    cml_ir_set_output_shape(node, tensor_shape_copy(out_shape, 1), 1);
    if (a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy contiguous crop to the box [starts[i], ends[i]) on every axis (differentiable).
 * @param a (Tensor*)
 * @param starts (int*)
 * @param ends (int*)
 * @param num_dims (int)
 * @return (Tensor*)
 */
Tensor* uop_shrink(Tensor* a, int* starts, int* ends, int num_dims) {
    if (!a || !starts || !ends || num_dims != a->ndim)
        return NULL;
    for (int i = 0; i < num_dims; i++) {
        if (starts[i] < 0 || starts[i] > ends[i] || ends[i] > a->shape[i]) {
            LOG_ERROR("uop_shrink: bad range [%d, %d) on dim %d of extent %d", starts[i], ends[i],
                      i, a->shape[i]);
            return NULL;
        }
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ShrinkParams* params = cml_malloc(sizeof(ShrinkParams));
    if (!params)
        return NULL;
    params->num_dims = num_dims;
    params->starts   = cml_malloc((size_t)num_dims * sizeof(int));
    params->ends     = cml_malloc((size_t)num_dims * sizeof(int));
    if (!params->starts || !params->ends) {
        if (params->starts)
            cml_free(params->starts);
        if (params->ends)
            cml_free(params->ends);
        cml_free(params);
        return NULL;
    }
    memcpy(params->starts, starts, (size_t)num_dims * sizeof(int));
    memcpy(params->ends, ends, (size_t)num_dims * sizeof(int));

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_SHRINK, inputs, 1, params) != 0) {
        cml_free(params->starts);
        cml_free(params->ends);
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int* out_shape      = cml_malloc((size_t)num_dims * sizeof(int));
    if (!out_shape)
        return NULL;
    for (int i = 0; i < num_dims; i++)
        out_shape[i] = ends[i] - starts[i];
    cml_ir_set_output_shape(node, out_shape, num_dims);
    if (a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy numerically-stable cumulative log-sum-exp along `dim` (negative dim wraps).
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_logcumsumexp(Tensor* a, int dim) {
    if (!a || (dim = resolve_axis(dim, a->ndim)) < 0)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    CumsumParams* params = cml_malloc(sizeof(CumsumParams));
    if (!params)
        return NULL;
    params->dim = dim < 0 ? a->ndim + dim : dim;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_LOGCUMSUMEXP, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, a);
}

/**
 * ReLU6 activation, i.e. clamp(x, 0, 6).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_relu6(Tensor* x) {
    if (!x)
        return NULL;

    return uop_clamp(x, 0.0f, 6.0f);
}

/**
 * Hard sigmoid clamp((x + 3) / 6, 0, 1), composed from primitive uops.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_hard_sigmoid(Tensor* x) {
    if (!x)
        return NULL;

    Tensor* three = uop_fill(x->shape, x->ndim, 3.0f);
    if (!three)
        return NULL;
    Tensor* shifted = uop_add(x, three);
    if (!shifted)
        return NULL;
    Tensor* six = uop_fill(x->shape, x->ndim, 6.0f);
    if (!six)
        return NULL;
    Tensor* scaled = uop_div(shifted, six);
    if (!scaled)
        return NULL;
    return uop_clamp(scaled, 0.0f, 1.0f);
}

/**
 * Hard tanh activation, i.e. clamp(x, -1, 1).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_hard_tanh(Tensor* x) {
    if (!x)
        return NULL;
    return uop_clamp(x, -1.0f, 1.0f);
}

/**
 * Lazy CELU activation; `alpha` is passed through ClampParams to the UOP_CELU kernel.
 * @param x (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* uop_celu(Tensor* x, float alpha) {
    if (!x)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ClampParams* params = cml_malloc(sizeof(ClampParams));
    if (!params)
        return NULL;
    params->min_val = alpha;
    params->max_val = 0.0f;

    Tensor* inputs[] = {x};
    if (cml_ir_add_uop(ir, UOP_CELU, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, x);
}

/**
 * Quick GELU x * sigmoid(1.702 * x), composed from primitive uops.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_quick_gelu(Tensor* x) {
    if (!x)
        return NULL;

    Tensor* coeff = uop_fill(x->shape, x->ndim, 1.702f);
    if (!coeff)
        return NULL;
    Tensor* scaled = uop_mul(coeff, x);
    if (!scaled)
        return NULL;
    Tensor* sig = uop_sigmoid(scaled);
    if (!sig)
        return NULL;
    return uop_mul(x, sig);
}

/**
 * Lazy softplus activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softplus(Tensor* x) { return uop_unary_noparam(x, UOP_SOFTPLUS, true); }
/**
 * Lazy softsign activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softsign(Tensor* x) { return uop_unary_noparam(x, UOP_SOFTSIGN, true); }

/**
 * Lazy log-sigmoid activation (stable UOP_LOGSIGMOID kernel).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_logsigmoid(Tensor* x) { return uop_unary_noparam(x, UOP_LOGSIGMOID, true); }

/**
 * Lazy im2col over the last axis: slide a `kernel_size` window by `stride`, adding a
 * trailing window dimension ([..., num_windows, kernel_size]).
 * @param a (Tensor*)
 * @param kernel_size (int)
 * @param stride (int)
 * @return (Tensor*)
 */
Tensor* uop_unfold(Tensor* a, int kernel_size, int stride) {
    if (!a || a->ndim < 1)
        return NULL;
    int last_dim = a->shape[a->ndim - 1];
    int num_windows =
        kernel_size > 0 ? (last_dim - kernel_size) / (stride > 0 ? stride : 1) + 1 : 0;
    if (kernel_size <= 0 || kernel_size > last_dim || num_windows <= 0) {
        LOG_ERROR("uop_unfold: invalid params (kernel_size=%d, stride=%d for dim=%d)", kernel_size,
                  stride, last_dim);
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    UnfoldParams* params = cml_malloc(sizeof(UnfoldParams));
    if (!params)
        return NULL;
    params->kernel_size = kernel_size;
    params->stride      = stride > 0 ? stride : 1;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_UNFOLD, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);

    int out_ndim = a->ndim + 1;
    cml_ir_set_output_shape(node, cml_malloc((size_t)out_ndim * sizeof(int)), out_ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < a->ndim - 1; i++) {
        node->output_shape[i] = a->shape[i];
    }
    node->output_shape[out_ndim - 2] = num_windows;
    node->output_shape[out_ndim - 1] = kernel_size;

    return tensor_from_ir_node(node, ir);
}

/**
 * col2im: [..., num_windows, kernel_size] -> [..., output_len] (scatter-add,
 * the adjoint of uop_unfold).
 * @param a (Tensor*)
 * @param kernel_size (int)
 * @param stride (int)
 * @param output_len (int)
 * @return (Tensor*)
 */
Tensor* uop_fold(Tensor* a, int kernel_size, int stride, int output_len) {
    if (!a || a->ndim < 2)
        return NULL;
    {
        int s  = stride > 0 ? stride : 1;
        int nw = a->shape[a->ndim - 2];
        if (kernel_size <= 0 || a->shape[a->ndim - 1] != kernel_size || output_len < 0 ||
            (nw > 0 && (long long)(nw - 1) * s + kernel_size > output_len)) {
            LOG_ERROR("uop_fold: [..., %d, %d] windows (stride %d) do not fit output_len %d", nw,
                      a->shape[a->ndim - 1], s, output_len);
            return NULL;
        }
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    FoldParams* params = cml_malloc(sizeof(FoldParams));
    if (!params)
        return NULL;
    params->kernel_size = kernel_size;
    params->stride      = stride > 0 ? stride : 1;
    params->output_len  = output_len;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_FOLD, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);

    int out_ndim = a->ndim - 1;
    cml_ir_set_output_shape(node, cml_malloc((size_t)out_ndim * sizeof(int)), out_ndim);
    if (!node->output_shape)
        return NULL;
    for (int i = 0; i < a->ndim - 2; i++)
        node->output_shape[i] = a->shape[i];
    node->output_shape[out_ndim - 1] = output_len;
    if (a->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * index_add (adjoint of gather): out = src with axis `dim` resized to dim_size,
 * out[index[i], ..] += src[i, ..].  inputs = [index, src].
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @param dim (int)
 * @param dim_size (int)
 * @return (Tensor*)
 */
Tensor* uop_scatter_add(Tensor* index, Tensor* src, int dim, int dim_size) {
    if (!index || !src)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    int d = dim < 0 ? src->ndim + dim : dim;
    if (d < 0 || d >= src->ndim)
        return NULL;

    ScatterAddParams* params = cml_malloc(sizeof(ScatterAddParams));
    if (!params)
        return NULL;
    params->dim      = d;
    params->dim_size = dim_size;

    Tensor* inputs[] = {index, src};
    if (cml_ir_add_uop(ir, UOP_SCATTER_ADD, inputs, 2, params) != 0) {
        cml_free(params);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);

    cml_ir_set_output_shape(node, tensor_shape_copy(src->shape, src->ndim), src->ndim);
    if (!node->output_shape)
        return NULL;
    node->output_shape[d] = dim_size;
    if (src->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[1] = true;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * out spatial extent for one axis of a conv/im2col window
 * @param in (int)
 * @param k (int)
 * @param s (int)
 * @param p (int)
 * @param d (int)
 * @return (int)
 */
static inline int im2col_out_dim(int in, int k, int s, int p, int d) {
    return (in + 2 * p - d * (k - 1) - 1) / (s > 0 ? s : 1) + 1;
}

/**
 * Fused 2D im2col: x [N,C,H,W] -> [N*OH*OW, C*kh*kw].
 * @param x (Tensor*)
 * @param params (Im2colParams*)
 * @return (Tensor*)
 */
Tensor* uop_im2col(Tensor* x, Im2colParams* params) {
    if (!x || x->ndim != 4 || !params)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Im2colParams* p = cml_malloc(sizeof(Im2colParams));
    if (!p)
        return NULL;
    *p = *params;

    int N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    int OH = im2col_out_dim(H, p->kh, p->sh, p->ph, p->dh);
    int OW = im2col_out_dim(W, p->kw, p->sw, p->pw, p->dw);
    if (OH <= 0 || OW <= 0) {
        LOG_ERROR("uop_im2col: invalid output extent OH=%d OW=%d", OH, OW);
        cml_free(p);
        return NULL;
    }

    Tensor* inputs[] = {x};
    if (cml_ir_add_uop(ir, UOP_IM2COL, inputs, 1, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(2 * sizeof(int)), 2);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = N * OH * OW;
    node->output_shape[1] = C * p->kh * p->kw;
    if (x->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Adjoint of im2col (col2im): g [N*OH*OW, C*kh*kw] -> [N,C,H,W] by scatter-add.
 * @param g (Tensor*)
 * @param params (Col2imParams*)
 * @return (Tensor*)
 */
Tensor* uop_col2im(Tensor* g, Col2imParams* params) {
    if (!g || g->ndim != 2 || !params)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Col2imParams* p = cml_malloc(sizeof(Col2imParams));
    if (!p)
        return NULL;
    *p = *params;

    int OH = im2col_out_dim(p->H, p->kh, p->sh, p->ph, p->dh);
    int OW = im2col_out_dim(p->W, p->kw, p->sw, p->pw, p->dw);
    if (OH <= 0 || OW <= 0 || (g->shape[0] % (OH * OW)) != 0) {
        LOG_ERROR("uop_col2im: rows %d not divisible by OH*OW=%d", g->shape[0], OH * OW);
        cml_free(p);
        return NULL;
    }
    int N = g->shape[0] / (OH * OW);

    Tensor* inputs[] = {g};
    if (cml_ir_add_uop(ir, UOP_COL2IM, inputs, 1, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(4 * sizeof(int)), 4);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = N;
    node->output_shape[1] = p->C;
    node->output_shape[2] = p->H;
    node->output_shape[3] = p->W;
    if (g->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Compute variance and mean over `params` axes together into the two out-params.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @param out_var (Tensor**)
 * @param out_mean (Tensor**)
 * @return (void)
 */
void uop_var_mean(Tensor* a, ReduceParams* params, Tensor** out_var, Tensor** out_mean) {
    if (!a || !out_var || !out_mean)
        return;
    *out_mean = uop_mean(a, params);
    *out_var  = uop_var(a, params);
}

/**
 * Compute standard deviation and mean over `params` axes together into the out-params.
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @param out_std (Tensor**)
 * @param out_mean (Tensor**)
 * @return (void)
 */
void uop_std_mean(Tensor* a, ReduceParams* params, Tensor** out_std, Tensor** out_mean) {
    if (!a || !out_std || !out_mean)
        return;
    *out_mean = uop_mean(a, params);
    *out_std  = uop_std(a, params);
}

/**
 * Lazy ELU activation; `alpha` is passed through ClampParams to the UOP_ELU kernel.
 * @param x (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* uop_elu(Tensor* x, float alpha) {
    x = as_float(x);
    if (!x)
        return NULL;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    ClampParams* params = cml_malloc(sizeof(ClampParams));
    if (!params)
        return NULL;
    params->min_val = alpha;
    params->max_val = 0.0f;

    Tensor* inputs[] = {x};
    if (cml_ir_add_uop(ir, UOP_ELU, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    return finish_samesize_unary(ir, x);
}

/**
 * Lazy SELU activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_selu(Tensor* x) { return uop_unary_noparam(x, UOP_SELU, true); }
/**
 * Lazy Mish activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_mish(Tensor* x) { return uop_unary_noparam(x, UOP_MISH, true); }
/**
 * Lazy SiLU/swish activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_silu(Tensor* x) { return uop_unary_noparam(x, UOP_SILU, true); }
/**
 * Lazy hard-swish activation.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_hardswish(Tensor* x) { return uop_unary_noparam(x, UOP_HARDSWISH, true); }

/**
 * Lazy masked select into a 1-D result; node is shaped to the full numel, trimmed to the
 * number of true mask entries at execution.
 * @param a (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_masked_select(Tensor* a, Tensor* mask) {
    if (!a || !mask)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    Tensor* inputs[] = {a, mask};
    if (cml_ir_add_uop(ir, UOP_MASKED_SELECT, inputs, 2, NULL) != 0)
        return NULL;

    struct IRNode* node = cml_ir_get_tail(ir);

    cml_ir_set_output_shape(node, cml_malloc(sizeof(int)), 1);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = (int)a->numel;
    return tensor_from_ir_node(node, ir);
}

/**
 * Split `a` along `dim` into fixed-size `split_size` chunks (last may be smaller), each a
 * lazy slice; returns the array and writes the count to `num_splits`.
 * @param a (Tensor*)
 * @param split_size (int)
 * @param dim (int)
 * @param num_splits (int*)
 * @return (Tensor**)
 */
Tensor** uop_split(Tensor* a, int split_size, int dim, int* num_splits) {
    if (!a || split_size <= 0 || !num_splits)
        return NULL;
    if (dim < 0)
        dim += a->ndim;
    if (dim < 0 || dim >= a->ndim)
        return NULL;

    int dim_size = a->shape[dim];
    int n_splits = (dim_size + split_size - 1) / split_size;
    *num_splits  = n_splits;

    Tensor** results = cml_malloc((size_t)n_splits * sizeof(Tensor*));
    if (!results)
        return NULL;

    for (int i = 0; i < n_splits; i++) {
        int start = i * split_size;
        int end   = start + split_size;
        if (end > dim_size)
            end = dim_size;

        int* starts = cml_calloc((size_t)a->ndim, sizeof(int));
        int* ends   = cml_malloc((size_t)a->ndim * sizeof(int));
        int* steps  = cml_malloc((size_t)a->ndim * sizeof(int));
        if (!starts || !ends || !steps) {
            cml_free(starts);
            cml_free(ends);
            cml_free(steps);
            cml_free(results);
            return NULL;
        }
        for (int d = 0; d < a->ndim; d++) {
            starts[d] = (d == dim) ? start : 0;
            ends[d]   = (d == dim) ? end : a->shape[d];
            steps[d]  = 1;
        }

        SliceParams sp = {.start = starts, .end = ends, .step = steps, .num_dims = a->ndim};
        results[i]     = uop_slice(a, &sp);
        cml_free(starts);
        cml_free(ends);
        cml_free(steps);
        if (!results[i]) {
            cml_free(results);
            return NULL;
        }
    }

    return results;
}

/**
 * Split `a` into (up to) `chunks` roughly-equal parts along `dim` (wraps uop_split).
 * @param a (Tensor*)
 * @param chunks (int)
 * @param dim (int)
 * @param num_chunks (int*)
 * @return (Tensor**)
 */
Tensor** uop_chunk(Tensor* a, int chunks, int dim, int* num_chunks) {
    if (!a || chunks <= 0 || !num_chunks)
        return NULL;
    if (dim < 0)
        dim += a->ndim;
    if (dim < 0 || dim >= a->ndim)
        return NULL;

    int dim_size   = a->shape[dim];
    int chunk_size = (dim_size + chunks - 1) / chunks;
    return uop_split(a, chunk_size, dim, num_chunks);
}

/**
 * Build N coordinate grids from N 1-D tensors by reshaping each to a distinct axis and
 * broadcasting via EXPAND; returns the array and writes the count to `num_outputs`.
 * @param tensors (Tensor**)
 * @param num_tensors (int)
 * @param num_outputs (int*)
 * @return (Tensor**)
 */
Tensor** uop_meshgrid(Tensor** tensors, int num_tensors, int* num_outputs) {
    if (!tensors || num_tensors <= 0 || !num_outputs)
        return NULL;
    *num_outputs = num_tensors;

    int* out_shape = cml_malloc((size_t)num_tensors * sizeof(int));
    if (!out_shape)
        return NULL;
    for (int i = 0; i < num_tensors; i++) {
        if (!tensors[i]) {
            cml_free(out_shape);
            return NULL;
        }
        out_shape[i] = (int)tensors[i]->numel;
    }

    Tensor** results = cml_malloc((size_t)num_tensors * sizeof(Tensor*));
    if (!results) {
        cml_free(out_shape);
        return NULL;
    }

    for (int i = 0; i < num_tensors; i++) {
        int* reshape = cml_malloc((size_t)num_tensors * sizeof(int));
        if (!reshape) {
            cml_free(out_shape);
            cml_free(results);
            return NULL;
        }
        for (int j = 0; j < num_tensors; j++) {
            reshape[j] = (i == j) ? out_shape[j] : 1;
        }
        Tensor* reshaped = uop_reshape(
            tensors[i], &(ReshapeParams){.new_shape = reshape, .new_ndim = num_tensors});
        cml_free(reshape);
        if (!reshaped) {
            cml_free(out_shape);
            cml_free(results);
            return NULL;
        }

        ExpandParams ep = {.new_shape = out_shape, .new_ndim = num_tensors};
        results[i]      = uop_expand(reshaped, &ep);
    }

    cml_free(out_shape);
    return results;
}

/**
 * Lazy diagonal taken from the (`dim1`, `dim2`) plane at `offset`; those two axes are
 * replaced by a single trailing diagonal-length dimension.
 * @param a (Tensor*)
 * @param offset (int)
 * @param dim1 (int)
 * @param dim2 (int)
 * @return (Tensor*)
 */
Tensor* uop_diagonal(Tensor* a, int offset, int dim1, int dim2) {
    if (!a || a->ndim < 2)
        return NULL;
    if (dim1 < 0)
        dim1 += a->ndim;
    if (dim2 < 0)
        dim2 += a->ndim;
    if (dim1 < 0 || dim1 >= a->ndim || dim2 < 0 || dim2 >= a->ndim || dim1 == dim2)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    DiagParams* params = cml_malloc(sizeof(DiagParams));
    if (!params)
        return NULL;
    params->offset = offset;
    params->dim1   = dim1;
    params->dim2   = dim2;

    Tensor* inputs[] = {a};
    if (cml_ir_add_uop(ir, UOP_DIAGONAL, inputs, 1, params) != 0) {
        cml_free(params);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);

    int rows = a->shape[dim1];
    int cols = a->shape[dim2];
    int diag_size;
    if (offset >= 0) {
        diag_size = rows < (cols - offset) ? rows : (cols - offset);
    } else {
        diag_size = (rows + offset) < cols ? (rows + offset) : cols;
    }
    if (diag_size < 0)
        diag_size = 0;

    int out_ndim   = a->ndim - 1;
    int* out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return NULL;
    int oi = 0;
    for (int d = 0; d < a->ndim; d++) {
        if (d != dim1 && d != dim2)
            out_shape[oi++] = a->shape[d];
    }
    out_shape[oi] = diag_size;
    cml_ir_set_output_shape(node, out_shape, out_ndim);
    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy reflection padding (mirror without repeating the edge), per-axis before/after widths.
 * @param a (Tensor*)
 * @param pad_widths (int*)
 * @param num_dims (int)
 * @return (Tensor*)
 */
Tensor* uop_pad_reflect(Tensor* a, int* pad_widths, int num_dims) {
    return uop_pad_impl(a, pad_widths, num_dims, PAD_REFLECT, 0.0f);
}

/**
 * Lazy replication (edge) padding, per-axis before/after widths.
 * @param a (Tensor*)
 * @param pad_widths (int*)
 * @param num_dims (int)
 * @return (Tensor*)
 */
Tensor* uop_pad_replicate(Tensor* a, int* pad_widths, int num_dims) {
    return uop_pad_impl(a, pad_widths, num_dims, PAD_REPLICATE, 0.0f);
}

/**
 * Fused scaled-dot-product attention (UOP_SDPA). q,k,v are [B,H,S,D].
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param bias (Tensor*)
 * @param scale (float)
 * @return (Tensor*)
 */
Tensor* uop_sdpa(Tensor* q, Tensor* k, Tensor* v, Tensor* mask, Tensor* bias, float scale) {
    if (!q || !k || !v) {
        CML_ERR_NULL("NULL tensor input to uop_sdpa");
    }
    if (q->ndim != 4 || k->ndim != 4 || v->ndim != 4) {
        LOG_ERROR("uop_sdpa: q/k/v must be 4D [B,H,S,D]");
        error_stack_push(CM_INVALID_ARGUMENT, error_stack_get_last_message(), __FILE__, __LINE__,
                         __func__);
        return NULL;
    }
    if (q->dtype == DTYPE_FLOAT64 || (bias && bias->requires_grad)) {
        PermuteParams swap = {(int[]){0, 1, 3, 2}, 4};
        Tensor* score      = uop_matmul(q, uop_permute(k, &swap));
        score = score ? uop_mul(score, uop_fill(score->shape, score->ndim, scale)) : NULL;
        if (score && bias)
            score = uop_add(score, bias);
        if (score && mask)
            score =
                uop_where(&(WhereParams){mask, uop_fill(score->shape, score->ndim, -1e9f), score});
        return score ? uop_matmul(uop_softmax_lastdim(score), v) : NULL;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;
    SDPAUOpParams* p = cml_malloc(sizeof(SDPAUOpParams));
    if (!p)
        return NULL;
    p->scale    = scale;
    p->has_mask = mask != NULL;
    p->has_bias = bias != NULL;

    Tensor* inputs[5] = {q, k, v, NULL, NULL};
    int ni            = 3;
    if (mask)
        inputs[ni++] = mask;
    if (bias)
        inputs[ni++] = bias;
    if (cml_ir_add_uop(ir, UOP_SDPA, inputs, ni, p) != 0) {
        cml_free(p);
        return NULL;
    }
    struct IRNode* node = cml_ir_get_tail(ir);
    cml_ir_set_output_shape(node, cml_malloc(4 * sizeof(int)), 4);
    if (!node->output_shape)
        return NULL;
    node->output_shape[0] = q->shape[0];
    node->output_shape[1] = q->shape[1];
    node->output_shape[2] = q->shape[2];
    node->output_shape[3] = v->shape[3];
    if (q->requires_grad || k->requires_grad || v->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = q->requires_grad;
        node->needs_input_grad[1] = k->requires_grad;
        node->needs_input_grad[2] = v->requires_grad;
    }
    return tensor_from_ir_node(node, ir);
}

/**
 * Scaled dot-product attention composed from primitive uops with optional additive mask and bias.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_scaled_dot_product_attention_bias(Tensor* q, Tensor* k, Tensor* v, Tensor* mask,
                                              Tensor* attn_bias) {
    if (!q || !k || !v)
        return NULL;

    int d_k     = q->shape[q->ndim - 1];
    float scale = 1.0f / sqrtf((float)d_k);

    if (q->ndim == 4 && k->ndim == 4 && v->ndim == 4) {
        Tensor* o = uop_sdpa(q, k, v, mask, attn_bias, scale);
        if (o)
            return o;
    }

    PermuteParams perm_params = {0};
    int* perm                 = cml_malloc((size_t)k->ndim * sizeof(int));
    if (!perm)
        return NULL;
    for (int i = 0; i < k->ndim - 2; i++)
        perm[i] = i;
    perm[k->ndim - 2]    = k->ndim - 1;
    perm[k->ndim - 1]    = k->ndim - 2;
    perm_params.perm     = perm;
    perm_params.num_dims = k->ndim;

    Tensor* kt = uop_permute(k, &perm_params);
    cml_free(perm);
    if (!kt)
        return NULL;

    Tensor* scores = uop_matmul(q, kt);
    if (!scores)
        return NULL;

    int one_shape[8];
    const int use_scalar = scores->ndim <= 8;
    if (use_scalar)
        for (int i = 0; i < scores->ndim; i++)
            one_shape[i] = 1;
    Tensor* scale_t = use_scalar ? uop_fill(one_shape, scores->ndim, scale)
                                 : uop_fill(scores->shape, scores->ndim, scale);
    if (!scale_t)
        return NULL;
    Tensor* scaled = uop_mul(scores, scale_t);
    if (!scaled)
        return NULL;

    if (attn_bias) {
        scaled = uop_add(scaled, attn_bias);
        if (!scaled)
            return NULL;
    }

    if (mask) {
        scaled = uop_masked_fill(scaled, mask, -1e9f);
        if (!scaled)
            return NULL;
    }

    Tensor* attn = uop_softmax(scaled, scaled->ndim - 1);
    if (!attn)
        return NULL;

    return uop_matmul(attn, v);
}

/**
 * Scaled dot-product attention without an additive bias (wraps the _bias variant).
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_scaled_dot_product_attention(Tensor* q, Tensor* k, Tensor* v, Tensor* mask) {
    return uop_scaled_dot_product_attention_bias(q, k, v, mask, NULL);
}

/**
 * Execute a standalone UOp by dispatching through uop_create_and_execute and storing the
 * result on `uop->output`. Returns 0 on success, -1 on failure.
 * @param uop (UOp*)
 * @return (int)
 */
int uop_execute(UOp* uop) {
    if (!uop || !uop->inputs) {
        LOG_ERROR("Invalid uop");
        return -1;
    }

    Tensor* result = uop_create_and_execute(uop->type, uop->inputs, uop->num_inputs, uop->params);
    if (!result) {
        return -1;
    }

    uop->output = result;
    return 0;
}

/**
 * Dispatch a UOpType plus its inputs to the matching uop_* builder; the single entry point
 * the interpreter/executor uses to re-materialize an op from its type tag.
 * @param type (UOpType)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param params (void*)
 * @return (Tensor*)
 */
Tensor* uop_create_and_execute(UOpType type, Tensor** inputs, int num_inputs, void* params) {
    (void)params;

    if (!inputs || num_inputs <= 0) {
        CML_ERR_NULL("Invalid inputs for uop");
    }

    switch (type) {
    case UOP_ADD:
        if (num_inputs >= 2)
            return uop_add(inputs[0], inputs[1]);
        break;
    case UOP_SUB:
        if (num_inputs >= 2)
            return uop_sub(inputs[0], inputs[1]);
        break;
    case UOP_MUL:
        if (num_inputs >= 2)
            return uop_mul(inputs[0], inputs[1]);
        break;
    case UOP_DIV:
        if (num_inputs >= 2)
            return uop_div(inputs[0], inputs[1]);
        break;
    case UOP_MAX:
        if (num_inputs >= 2)
            return uop_max(inputs[0], inputs[1]);
        break;
    case UOP_NEG:
        if (num_inputs >= 1)
            return uop_neg(inputs[0]);
        break;
    case UOP_EXP:
        if (num_inputs >= 1)
            return uop_exp(inputs[0]);
        break;
    case UOP_LOG:
        if (num_inputs >= 1)
            return uop_log(inputs[0]);
        break;
    case UOP_SQRT:
        if (num_inputs >= 1)
            return uop_sqrt(inputs[0]);
        break;
    case UOP_RECIP:
        if (num_inputs >= 1)
            return uop_recip(inputs[0]);
        break;
    case UOP_ABS:
        if (num_inputs >= 1)
            return uop_abs(inputs[0]);
        break;
    case UOP_SIN:
        if (num_inputs >= 1)
            return uop_sin(inputs[0]);
        break;
    case UOP_COS:
        if (num_inputs >= 1)
            return uop_cos(inputs[0]);
        break;
    case UOP_TAN:
        if (num_inputs >= 1)
            return uop_tan(inputs[0]);
        break;
    case UOP_POW:
        if (num_inputs >= 2)
            return uop_pow(inputs[0], inputs[1]);
        break;
    case UOP_CMPLT:
        if (num_inputs >= 2)
            return uop_cmplt(inputs[0], inputs[1]);
        break;
    case UOP_MATMUL:
        if (num_inputs >= 2)
            return uop_matmul(inputs[0], inputs[1]);
        break;
    case UOP_WHERE:
        if (num_inputs >= 3 && params) {
            WhereParams* where_params = (WhereParams*)params;
            where_params->cond        = inputs[0];
            where_params->a           = inputs[1];
            where_params->b           = inputs[2];
            return uop_where(where_params);
        }
        break;
    case UOP_SUM:
    case UOP_MEAN:
    case UOP_MAX_REDUCE:
        if (num_inputs >= 1) {
            ReduceParams* reduce_params = (ReduceParams*)params;
            if (type == UOP_SUM)
                return uop_sum(inputs[0], reduce_params);
            if (type == UOP_MEAN)
                return uop_mean(inputs[0], reduce_params);
            if (type == UOP_MAX_REDUCE)
                return uop_max_reduce(inputs[0], reduce_params);
        }
        break;
    case UOP_RESHAPE:
    case UOP_PERMUTE:
    case UOP_EXPAND:
    case UOP_STRIDE:
    case UOP_SLICE:

        LOG_ERROR("Movement ops (RESHAPE, PERMUTE, EXPAND, STRIDE, SLICE) must be called directly, "
                  "not via uop_create_and_execute");
        break;
    case UOP_CONV2D:
        if (num_inputs >= 2) {
            Tensor* bias              = num_inputs >= 3 ? inputs[2] : NULL;
            Conv2DParams* conv_params = (Conv2DParams*)params;
            return uop_conv2d(inputs[0], inputs[1], bias, conv_params);
        }
        break;
    case UOP_CONV3D:
        if (num_inputs >= 2)
            return uop_conv3d(inputs[0], inputs[1], num_inputs >= 3 ? inputs[2] : NULL,
                              (Conv3DParams*)params);
        break;
    case UOP_CONV_TRANSPOSE2D:
        if (num_inputs >= 2)
            return uop_conv_transpose2d(inputs[0], inputs[1], num_inputs >= 3 ? inputs[2] : NULL,
                                        (ConvTranspose2DParams*)params);
        break;
    case UOP_CONV_TRANSPOSE3D:
        if (num_inputs >= 2)
            return uop_conv_transpose3d(inputs[0], inputs[1], num_inputs >= 3 ? inputs[2] : NULL,
                                        (ConvTranspose3DParams*)params);
        break;
    case UOP_MAXPOOL2D:
        if (num_inputs >= 1 && params)
            return uop_maxpool2d(inputs[0], (Pool2DParams*)params);
        break;
    case UOP_AVGPOOL2D:
        if (num_inputs >= 1 && params)
            return uop_avgpool2d(inputs[0], (Pool2DParams*)params);
        break;
    case UOP_SIGN:
        if (num_inputs >= 1)
            return uop_sign(inputs[0]);
        break;
    case UOP_FLOOR:
        if (num_inputs >= 1)
            return uop_floor(inputs[0]);
        break;
    case UOP_CEIL:
        if (num_inputs >= 1)
            return uop_ceil(inputs[0]);
        break;
    case UOP_ROUND:
        if (num_inputs >= 1)
            return uop_round(inputs[0]);
        break;
    case UOP_LOG2:
        if (num_inputs >= 1)
            return uop_log2(inputs[0]);
        break;
    case UOP_EXP2:
        if (num_inputs >= 1)
            return uop_exp2(inputs[0]);
        break;
    case UOP_ASIN:
        if (num_inputs >= 1)
            return uop_asin(inputs[0]);
        break;
    case UOP_ACOS:
        if (num_inputs >= 1)
            return uop_acos(inputs[0]);
        break;
    case UOP_ATAN:
        if (num_inputs >= 1)
            return uop_atan(inputs[0]);
        break;
    case UOP_SQUARE:
        if (num_inputs >= 1)
            return uop_square(inputs[0]);
        break;
    case UOP_RSQRT:
        if (num_inputs >= 1)
            return uop_rsqrt(inputs[0]);
        break;
    case UOP_ERF:
        if (num_inputs >= 1)
            return uop_erf(inputs[0]);
        break;
    case UOP_CLAMP:
        if (num_inputs >= 1 && params) {
            ClampParams* cp = (ClampParams*)params;
            return uop_clamp(inputs[0], cp->min_val, cp->max_val);
        }
        break;
    case UOP_PROD:
        if (num_inputs >= 1)
            return uop_prod(inputs[0], (ReduceParams*)params);
        break;
    case UOP_ARGMAX:
        if (num_inputs >= 1)
            return uop_argmax(inputs[0], (ReduceParams*)params);
        break;
    case UOP_ARGMIN:
        if (num_inputs >= 1)
            return uop_argmin(inputs[0], (ReduceParams*)params);
        break;
    case UOP_CUMSUM:
        if (num_inputs >= 1 && params) {
            CumsumParams* cp = (CumsumParams*)params;
            return uop_cumsum(inputs[0], cp->dim);
        }
        break;
    case UOP_TRIU:
        if (num_inputs >= 1 && params) {
            TriParams* tp = (TriParams*)params;
            return uop_triu(inputs[0], tp->diagonal);
        }
        break;
    case UOP_TRIL:
        if (num_inputs >= 1 && params) {
            TriParams* tp = (TriParams*)params;
            return uop_tril(inputs[0], tp->diagonal);
        }
        break;
    case UOP_PAD:
        if (num_inputs >= 1 && params) {
            PadParams* pp = (PadParams*)params;
            return uop_pad(inputs[0], pp->pad_widths, pp->num_dims, pp->value);
        }
        break;
    case UOP_FILL:

        break;
    case UOP_GATHER:
        if (num_inputs >= 2 && params) {
            GatherParams* gp = (GatherParams*)params;
            return uop_gather(inputs[0], inputs[1], gp->dim);
        }
        break;
    case UOP_SORT:
        if (num_inputs >= 1 && params) {
            SortParams* sp = (SortParams*)params;
            return uop_sort(inputs[0], sp->dim, sp->descending);
        }
        break;
    case UOP_ARGSORT:
        if (num_inputs >= 1 && params) {
            SortParams* sp = (SortParams*)params;
            return uop_argsort(inputs[0], sp->dim, sp->descending);
        }
        break;
    case UOP_TOPK:
        if (num_inputs >= 1 && params) {
            TopkParams* tp = (TopkParams*)params;
            return uop_topk(inputs[0], tp->k, tp->dim, tp->largest, NULL);
        }
        break;
    case UOP_CUMPROD:
        if (num_inputs >= 1 && params) {
            CumsumParams* cp = (CumsumParams*)params;
            return uop_cumprod(inputs[0], cp->dim);
        }
        break;
    case UOP_BITWISE_AND:
        if (num_inputs >= 2)
            return uop_bitwise_and(inputs[0], inputs[1]);
        break;
    case UOP_BITWISE_OR:
        if (num_inputs >= 2)
            return uop_bitwise_or(inputs[0], inputs[1]);
        break;
    case UOP_BITWISE_XOR:
        if (num_inputs >= 2)
            return uop_bitwise_xor(inputs[0], inputs[1]);
        break;
    case UOP_BITWISE_NOT:
        if (num_inputs >= 1)
            return uop_bitwise_not(inputs[0]);
        break;
    case UOP_NONZERO:
        if (num_inputs >= 1)
            return uop_nonzero(inputs[0]);
        break;
    case UOP_MASKED_FILL:
        if (num_inputs >= 2 && params) {
            MaskedFillParams* mfp = (MaskedFillParams*)params;
            return uop_masked_fill(inputs[0], inputs[1], mfp->value);
        }
        break;
    case UOP_UNFOLD:
        if (num_inputs >= 1 && params) {
            UnfoldParams* up = (UnfoldParams*)params;
            return uop_unfold(inputs[0], up->kernel_size, up->stride);
        }
        break;
    case UOP_ALLOC:
        if (params) {
            AllocParams* ap = (AllocParams*)params;
            return uop_alloc(ap->shape, ap->ndim, ap->dtype, ap->device);
        }
        break;
    case UOP_SGD_STEP:
        if (num_inputs >= 2 && params) {
            SgdStepParams* sp = (SgdStepParams*)params;
            Tensor* mb        = (num_inputs >= 3) ? inputs[2] : NULL;
            return uop_sgd_step(inputs[0], inputs[1], mb, sp);
        }
        break;
    case UOP_ADAM_STEP:
        if (num_inputs >= 4 && params) {
            AdamStepParams* ap = (AdamStepParams*)params;
            Tensor* max_sq     = (num_inputs >= 5) ? inputs[4] : NULL;
            return uop_adam_step(inputs[0], inputs[1], inputs[2], inputs[3], max_sq, ap);
        }
        break;
    case UOP_COUNT:
        break;
    default:
        LOG_ERROR("UOp type %d not implemented", type);
        break;
    }

    return NULL;
}

/**
 * Lazy UOP_ALLOC source node: an uninitialized tensor of the given shape/dtype/device.
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_alloc(int* shape, int ndim, DType dtype, DeviceType device) {
    if (!shape || ndim <= 0)
        return NULL;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir)
        return NULL;

    AllocParams* params = cml_malloc(sizeof(AllocParams));
    if (!params)
        return NULL;

    params->ndim   = ndim;
    params->dtype  = dtype;
    params->device = device;
    params->shape  = cml_malloc((size_t)ndim * sizeof(int));
    if (!params->shape) {
        cml_free(params);
        return NULL;
    }
    memcpy(params->shape, shape, (size_t)ndim * sizeof(int));

    if (cml_ir_add_uop(ir, UOP_ALLOC, NULL, 0, params) != 0) {
        cml_free(params->shape);
        cml_free(params);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    return cml_uop_finish_source_node(ir, shape, ndim, dtype, device);
}
