#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "ops/winograd.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include "core/error_codes.h"
#include "tensor/tensor.h"
#include "tensor/dtype_access.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Free a Conv2DParams and its owned kernel_size/stride/padding/dilation arrays.
 * @param p (Conv2DParams*)
 * @return (void)
 */
static void conv2d_params_free_local(Conv2DParams* p) {
    if (!p)
        return;
    if (p->kernel_size)
        cml_free(p->kernel_size);
    if (p->stride)
        cml_free(p->stride);
    if (p->padding)
        cml_free(p->padding);
    if (p->dilation)
        cml_free(p->dilation);
    cml_free(p);
}

/**
 * Pad one axis of x with `lo` and `hi` copies of value; x itself when both are zero.
 * @param x (Tensor*)
 * @param dim (int)
 * @param lo (int)
 * @param hi (int)
 * @param value (float)
 * @return (Tensor*)
 */
static Tensor* pad_axis(Tensor* x, int dim, int lo, int hi, float value) {
    int widths[32] = {0};
    if (!x || (lo == 0 && hi == 0))
        return x;
    widths[2 * dim]     = lo;
    widths[2 * dim + 1] = hi;
    return uop_pad(x, widths, x->ndim, value);
}

Tensor* uop_dilate_axis(Tensor* x, int dim, int dilation) {
    if (!x || dilation <= 1 || x->shape[dim] == 0)
        return x;
    int out[CML_MAX_NDIM], outer = 1, inner = 1, n = x->shape[dim];
    for (int i = 0; i < x->ndim; i++) {
        out[i] = i == dim ? (n - 1) * dilation + 1 : x->shape[i];
        outer *= i < dim ? x->shape[i] : 1;
        inner *= i > dim ? x->shape[i] : 1;
    }
    Tensor* t =
        pad_axis(uop_reshape_to(x, (int[]){outer, n, 1, inner}, 4), 2, 0, dilation - 1, 0.0f);
    t = t ? uop_reshape_to(t, (int[]){outer, n * dilation, inner}, 3) : NULL;
    t = t ? uop_shrink(t, (int[]){0, 0, 0}, (int[]){outer, out[dim], inner}, 3) : NULL;
    return t ? uop_reshape_to(t, out, x->ndim) : NULL;
}

/**
 * Sliding windows over one axis: `dim` becomes the window index and a trailing axis of length k
 * holds each window's samples, every d-th element of the padded input.
 * @param x (Tensor*)
 * @param dim (int)
 * @param k (int) window length
 * @param s (int) stride
 * @param d (int) dilation
 * @return (Tensor*)
 */
static Tensor* window_axis(Tensor* x, int dim, int k, int s, int d) {
    int nd = x ? x->ndim : 0, last[16], back[17], start[17] = {0}, end[17], step[17];
    if (!x || nd > 15)
        return NULL;
    for (int i = 0; i < nd; i++)
        last[i] = i < dim ? i : (i < nd - 1 ? i + 1 : dim);
    PermuteParams to_last = {last, nd};
    Tensor* t             = dim == nd - 1 ? x : uop_permute(x, &to_last);
    t                     = t ? uop_unfold(t, (k - 1) * d + 1, s) : NULL;
    if (t && d > 1) {
        for (int i = 0; i <= nd; i++) {
            end[i]  = t->shape[i];
            step[i] = i == nd ? d : 1;
        }
        SliceParams sp = {start, end, step, nd + 1};
        t              = uop_slice(t, &sp);
    }
    for (int i = 0; i <= nd; i++)
        back[i] = i < dim || i == nd ? i : (i == dim ? nd - 1 : i - 1);
    PermuteParams restore = {back, nd + 1};
    return !t || dim == nd - 1 ? t : uop_permute(t, &restore);
}

Tensor* uop_pool_nd(Tensor* x, int nspatial, const int* kernel, const int* stride,
                    const int* padding, const int* dilation, bool ceil_mode, bool include_pad,
                    bool is_max) {
    if (!x || nspatial < 1 || x->ndim < nspatial || x->ndim > 15)
        CML_ERR_NULL("uop_pool_nd: bad input rank");
    for (int i = 0; i < nspatial && x; i++) {
        int dim = x->ndim - nspatial + i, len = x->shape[dim];
        int k = kernel[i], s = stride[i] > 0 ? stride[i] : k, p = padding[i];
        int d = dilation && dilation[i] > 0 ? dilation[i] : 1;
        if (k <= 0 || p < 0)
            CML_ERR_NULL("uop_pool_nd: invalid kernel/padding");
        int out = cml_pool_out_dim(len, k, s, p, d, ceil_mode);
        if (out <= 0)
            CML_ERR_NULL("uop_pool_nd: window does not fit the input");
        int extra = (out - 1) * s + d * (k - 1) + 1 - (len + 2 * p);
        extra     = extra > 0 ? extra : 0;
        Tensor* w =
            window_axis(pad_axis(x, dim, p, p + extra, is_max ? -INFINITY : 0.0f), dim, k, s, d);
        if (!w)
            return NULL;
        x = is_max ? uop_max_reduce_dim(w, w->ndim - 1, false) : uop_sum_dim(w, w->ndim - 1, false);
        if (is_max || !x)
            continue;
        float* scale = cml_malloc((size_t)out * sizeof(float));
        if (!scale)
            return NULL;
        for (int o = 0; o < out; o++) {
            int lo = o * s - p, hi = lo + k, count = 0;
            for (int j = lo; j < hi; j++)
                count += include_pad ? j < len + p : j >= 0 && j < len;
            scale[o] = count > 0 ? 1.0f / (float)count : 0.0f;
        }
        int shape[16];
        for (int j = 0; j < x->ndim; j++)
            shape[j] = j == dim ? out : 1;
        Tensor* c =
            uop_const(scale, (size_t)out * sizeof(float), shape, x->ndim, DTYPE_FLOAT32, x->device);
        cml_free(scale);
        if (c && x->dtype != DTYPE_FLOAT32)
            c = uop_cast(c, x->dtype);
        x = c ? uop_mul(x, c) : NULL;
    }
    return x;
}

Tensor* uop_adaptive_pool_nd(Tensor* x, int nspatial, const int* out_size, bool is_max) {
    if (!x || nspatial < 1 || x->ndim < nspatial || x->ndim > 15)
        CML_ERR_NULL("uop_adaptive_pool_nd: bad input rank");
    for (int i = 0; i < nspatial && x; i++) {
        int dim = x->ndim - nspatial + i, len = x->shape[dim], out = out_size[i], width = 0;
        if (out <= 0 || len <= 0)
            CML_ERR_NULL("uop_adaptive_pool_nd: empty input or output axis");
        for (int o = 0; o < out; o++) {
            int n = (int)((((long)o + 1) * len + out - 1) / out - (long)o * len / out);
            width = n > width ? n : width;
        }
        int split[17];
        for (int j = 0, k = 0; j < x->ndim; j++) {
            split[k++] = j == dim ? out : x->shape[j];
            if (j == dim)
                split[k++] = width;
        }
        size_t cells   = (size_t)out * width;
        int* index     = cml_malloc(cells * sizeof(int));
        float* weights = cml_malloc(cells * sizeof(float));
        for (int o = 0; index && weights && o < out; o++) {
            int lo = (int)((long)o * len / out);
            int n  = (int)((((long)o + 1) * len + out - 1) / out) - lo;
            for (int j = 0; j < width; j++) {
                index[o * width + j]   = lo + (j < n ? j : 0);
                weights[o * width + j] = j < n ? 1.0f / (float)n : 0.0f;
            }
        }
        int nd = x->ndim, ws[17];
        for (int j = 0; j <= nd; j++)
            ws[j] = j == dim ? out : (j == dim + 1 ? width : 1);
        Tensor* t = index && weights ? uop_index_select(x, dim, index, (int)cells) : NULL;
        t         = t ? uop_reshape_to(t, split, nd + 1) : NULL;
        if (t && !is_max) {
            Tensor* w =
                uop_const(weights, cells * sizeof(float), ws, nd + 1, DTYPE_FLOAT32, x->device);
            w = w && x->dtype != DTYPE_FLOAT32 ? uop_cast(w, x->dtype) : w;
            t = w ? uop_mul(t, w) : NULL;
        }
        cml_free(index);
        cml_free(weights);
        x = !t ? NULL
               : (is_max ? uop_max_reduce_dim(t, dim + 1, false) : uop_sum_dim(t, dim + 1, false));
    }
    return x;
}

/**
 * Shared builder for max/avg pool2d UOPs: validates the 4D input, computes the output
 * spatial size (honoring ceil_mode), copies params, and emits a lazy node of `type`.
 * @param input (Tensor*)
 * @param params (Pool2DParams*)
 * @param type (UOpType)
 * @return (Tensor*)
 */
static Tensor* uop_pool2d(Tensor* input, Pool2DParams* params, UOpType type) {
    if (!input || !params) {
        CML_ERR_NULL("NULL input to uop_pool2d");
    }
    if (input->ndim != 4) {
        LOG_ERROR("Pool2D expects 4D input [batch, channels, height, width], got %dD", input->ndim);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    int kernel_h   = params->kernel_size[0];
    int kernel_w   = params->kernel_size[1];
    int stride_h   = params->stride[0] > 0 ? params->stride[0] : kernel_h;
    int stride_w   = params->stride[1] > 0 ? params->stride[1] : kernel_w;
    int padding_h  = params->padding[0];
    int padding_w  = params->padding[1];
    int dilation_h = params->dilation[0] > 0 ? params->dilation[0] : 1;
    int dilation_w = params->dilation[1] > 0 ? params->dilation[1] : 1;
    int in_height  = input->shape[2];
    int in_width   = input->shape[3];

    if (kernel_h <= 0 || kernel_w <= 0 || stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 ||
        dilation_w <= 0 || padding_h < 0 || padding_w < 0) {
        CML_ERR_NULL("uop_pool2d: invalid kernel/stride/padding/dilation");
    }

    int out_height =
        cml_pool_out_dim(in_height, kernel_h, stride_h, padding_h, dilation_h, params->ceil_mode);
    int out_width =
        cml_pool_out_dim(in_width, kernel_w, stride_w, padding_w, dilation_w, params->ceil_mode);
    if (out_height <= 0 || out_width <= 0) {
        LOG_ERROR("uop_pool2d: invalid output dimensions (%d x %d)", out_height, out_width);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    bool max = type == UOP_MAXPOOL2D;
    bool partial =
        (out_height - 1) * stride_h + dilation_h * (kernel_h - 1) + 1 > in_height + 2 * padding_h ||
        (out_width - 1) * stride_w + dilation_w * (kernel_w - 1) + 1 > in_width + 2 * padding_w;
    bool uneven = !max && !params->count_include_pad && (padding_h > 0 || padding_w > 0);
    if (cml_dtype_is_float(input->dtype) && (partial || uneven || dilation_h > 1 || dilation_w > 1))
        return uop_pool_nd(input, 2, params->kernel_size, params->stride, params->padding,
                           params->dilation, params->ceil_mode, params->count_include_pad, max);

    Pool2DParams* params_copy = cml_malloc(sizeof(Pool2DParams));
    if (!params_copy)
        return NULL;
    memcpy(params_copy, params, sizeof(Pool2DParams));
    params_copy->stride[0]   = stride_h;
    params_copy->stride[1]   = stride_w;
    params_copy->dilation[0] = dilation_h;
    params_copy->dilation[1] = dilation_w;
    params_copy->ceil_mode   = params->ceil_mode && partial;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        cml_free(params_copy);
        return NULL;
    }

    Tensor* inputs[] = {input};
    if (cml_ir_add_uop(ir, type, inputs, 1, params_copy) != 0) {
        cml_free(params_copy);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (!node)
        return NULL;

    int output_shape[4] = {input->shape[0], input->shape[1], out_height, out_width};
    cml_ir_set_output_shape(node, tensor_shape_copy(output_shape, 4), 4);
    if (input->requires_grad) {
        node->requires_grad       = true;
        node->needs_input_grad[0] = true;
    }

    return tensor_from_ir_node(node, ir);
}

/**
 * Dilated 3D convolution as sliding windows times the flattened kernels; differentiable.
 * @param x (Tensor*)
 * @param w (Tensor*)
 * @param bias (Tensor*)
 * @param p (const Conv3DParams*)
 * @return (Tensor*)
 */
static Tensor* conv3d_dilated(Tensor* x, Tensor* w, Tensor* bias, const Conv3DParams* p) {
    int N = x->shape[0], cout = w->shape[0];
    for (int i = 0; i < 3 && x; i++) {
        x = pad_axis(x, 2 + i, p->padding[i], p->padding[i], 0.0f);
        x = window_axis(x, 2 + i, w->shape[2 + i], p->stride[i], p->dilation[i]);
    }
    if (!x)
        return NULL;
    int OD = x->shape[2], OH = x->shape[3], OW = x->shape[4];
    int taps   = w->shape[1] * w->shape[2] * w->shape[3] * w->shape[4];
    int cols[] = {0, 2, 3, 4, 1, 5, 6, 7}, tr[] = {1, 0}, chan[] = {0, 4, 1, 2, 3};
    int xs[] = {N * OD * OH * OW, taps}, ws[] = {cout, taps}, os[] = {N, OD, OH, OW, cout};
    int bs[]         = {1, cout, 1, 1, 1};
    PermuteParams pc = {cols, 8}, pt = {tr, 2}, po = {chan, 5};
    Tensor* im = uop_permute(x, &pc);
    Tensor* wf = uop_reshape_to(w, ws, 2);
    im         = im ? uop_reshape_to(im, xs, 2) : NULL;
    wf         = wf ? uop_permute(wf, &pt) : NULL;
    Tensor* y  = im && wf ? uop_matmul(im, wf) : NULL;
    y          = y ? uop_reshape_to(y, os, 5) : NULL;
    y          = y ? uop_permute(y, &po) : NULL;
    return y && bias ? uop_add(y, uop_reshape_to(bias, bs, 5)) : y;
}

/**
 * Transposed convolution with dilation or output padding, built from a plain one: the kernel is
 * dilated explicitly and the full output is cropped or zero-extended to size.
 * @param x (Tensor*)
 * @param w (Tensor*)
 * @param bias (Tensor*)
 * @param nsp (int) spatial rank, 2 or 3
 * @param stride (const int*)
 * @param padding (const int*)
 * @param output_padding (const int*)
 * @param dilation (const int*)
 * @return (Tensor*)
 */
static Tensor* conv_transpose_general(Tensor* x, Tensor* w, Tensor* bias, int nsp,
                                      const int* stride, const int* padding,
                                      const int* output_padding, const int* dilation) {
    ConvTranspose2DParams p2 = {.dilation = {1, 1}};
    ConvTranspose3DParams p3 = {.dilation = {1, 1, 1}};
    int start[5] = {0}, end[5], bs[5] = {1, 1, 1, 1, 1};
    for (int i = 0; i < nsp; i++) {
        w = uop_dilate_axis(w, 2 + i, dilation[i]);
        if (!w)
            return NULL;
        p3.stride[i] = stride[i];
        if (i < 2)
            p2.stride[i] = stride[i];
    }
    Tensor* y =
        nsp == 2 ? uop_conv_transpose2d(x, w, NULL, &p2) : uop_conv_transpose3d(x, w, NULL, &p3);
    if (!y)
        return NULL;
    end[0] = y->shape[0];
    end[1] = bs[1] = y->shape[1];
    for (int i = 0; i < nsp && y; i++) {
        int full     = y->shape[2 + i];
        start[2 + i] = padding[i];
        end[2 + i]   = full - padding[i] + output_padding[i];
        int extra    = end[2 + i] - full;
        y            = pad_axis(y, 2 + i, 0, extra > 0 ? extra : 0, 0.0f);
    }
    y = y ? uop_shrink(y, start, end, nsp + 2) : NULL;
    return y && bias ? uop_add(y, uop_reshape_to(bias, bs, nsp + 2)) : y;
}

/**
 * Build a lazy UOP_CONV3D node from [N,C,D,H,W] input and [O,C,Kd,Kh,Kw] weight,
 * defaulting stride/dilation to 1 when params is NULL; bias input is optional.
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (const Conv3DParams*)
 * @return (Tensor*)
 */
static Tensor* uop_conv3d_like(Tensor* input, Tensor* weight, Tensor* bias,
                               const Conv3DParams* params) {
    if (!input || !weight) {
        CML_ERR_NULL("NULL tensor input to uop_conv3d");
    }
    if (input->ndim != 5 || weight->ndim != 5) {
        CML_ERR_NULL("Conv3D expects input [N,C,D,H,W] and weight [O,C,Kd,Kh,Kw]");
    }

    int batch              = input->shape[0];
    int in_channels        = input->shape[1];
    int in_depth           = input->shape[2];
    int in_height          = input->shape[3];
    int in_width           = input->shape[4];
    int out_channels       = weight->shape[0];
    int weight_in_channels = weight->shape[1];
    int kernel_d           = weight->shape[2];
    int kernel_h           = weight->shape[3];
    int kernel_w           = weight->shape[4];

    if (in_channels != weight_in_channels) {
        LOG_ERROR("Conv3D: input channels (%d) don't match weight channels (%d)", in_channels,
                  weight_in_channels);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    int stride_d   = params ? params->stride[0] : 1;
    int stride_h   = params ? params->stride[1] : 1;
    int stride_w   = params ? params->stride[2] : 1;
    int pad_d      = params ? params->padding[0] : 0;
    int pad_h      = params ? params->padding[1] : 0;
    int pad_w      = params ? params->padding[2] : 0;
    int dilation_d = params ? params->dilation[0] : 1;
    int dilation_h = params ? params->dilation[1] : 1;
    int dilation_w = params ? params->dilation[2] : 1;

    if (stride_d <= 0 || stride_h <= 0 || stride_w <= 0 || dilation_d <= 0 || dilation_h <= 0 ||
        dilation_w <= 0 || pad_d < 0 || pad_h < 0 || pad_w < 0 || kernel_d <= 0 || kernel_h <= 0 ||
        kernel_w <= 0) {
        CML_ERR_NULL("Conv3D: invalid kernel/stride/padding/dilation");
    }
    if (bias && (bias->ndim != 1 || bias->shape[0] != out_channels)) {
        CML_ERR_NULL("Conv3D bias must be 1D with shape [out_channels]");
    }

    int out_depth  = (in_depth + 2 * pad_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int out_height = (in_height + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int out_width  = (in_width + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    if (out_depth <= 0 || out_height <= 0 || out_width <= 0)
        return NULL;
    if (cml_dtype_is_float(input->dtype) && (dilation_d > 1 || dilation_h > 1 || dilation_w > 1))
        return conv3d_dilated(input, weight, bias, params);

    Conv3DParams* params_copy = cml_calloc(1, sizeof(Conv3DParams));
    if (!params_copy)
        return NULL;
    if (params)
        memcpy(params_copy, params, sizeof(Conv3DParams));
    params_copy->kernel_size[0] = kernel_d;
    params_copy->kernel_size[1] = kernel_h;
    params_copy->kernel_size[2] = kernel_w;
    if (!params) {
        params_copy->stride[0] = params_copy->stride[1] = params_copy->stride[2] = 1;
        params_copy->dilation[0] = params_copy->dilation[1] = params_copy->dilation[2] = 1;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        cml_free(params_copy);
        return NULL;
    }

    Tensor* inputs[3] = {input, weight, bias};
    int num_inputs    = bias ? 3 : 2;
    if (cml_ir_add_uop(ir, UOP_CONV3D, inputs, num_inputs, params_copy) != 0) {
        cml_free(params_copy);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int output_shape[5] = {batch, out_channels, out_depth, out_height, out_width};
    cml_ir_set_output_shape(node, tensor_shape_copy(output_shape, 5), 5);
    return tensor_from_ir_node(node, ir);
}

/**
 * Build a lazy UOP_CONV_TRANSPOSE2D node; output size uses the transposed-conv formula
 * with stride, padding, dilation, and output_padding. Weight is [Cin,Cout,Kh,Kw].
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (const ConvTranspose2DParams*)
 * @return (Tensor*)
 */
static Tensor* uop_conv_transpose2d_like(Tensor* input, Tensor* weight, Tensor* bias,
                                         const ConvTranspose2DParams* params) {
    if (!input || !weight || !params) {
        CML_ERR_NULL("NULL input to uop_conv_transpose2d");
    }
    if (input->ndim != 4 || weight->ndim != 4) {
        CML_ERR_NULL("ConvTranspose2D expects input [N,C,H,W] and weight [Cin,Cout,Kh,Kw]");
    }

    int batch              = input->shape[0];
    int in_channels        = input->shape[1];
    int in_height          = input->shape[2];
    int in_width           = input->shape[3];
    int weight_in_channels = weight->shape[0];
    int out_channels       = weight->shape[1];
    int kernel_h           = weight->shape[2];
    int kernel_w           = weight->shape[3];
    if (in_channels != weight_in_channels)
        return NULL;
    for (int i = 0; i < 2; i++) {
        if (params->stride[i] <= 0 || params->dilation[i] <= 0 || params->padding[i] < 0 ||
            params->output_padding[i] < 0) {
            CML_ERR_NULL("ConvTranspose2D: invalid stride/padding/output_padding/dilation");
        }
    }
    if (kernel_h <= 0 || kernel_w <= 0 ||
        (bias && (bias->ndim != 1 || bias->shape[0] != out_channels))) {
        CML_ERR_NULL("ConvTranspose2D: invalid kernel or bias shape");
    }

    int out_height = (in_height - 1) * params->stride[0] - 2 * params->padding[0] +
                     params->dilation[0] * (kernel_h - 1) + params->output_padding[0] + 1;
    int out_width = (in_width - 1) * params->stride[1] - 2 * params->padding[1] +
                    params->dilation[1] * (kernel_w - 1) + params->output_padding[1] + 1;
    if (out_height <= 0 || out_width <= 0)
        return NULL;
    bool general = false;
    for (int i = 0; i < 2; i++)
        general |= params->output_padding[i] > 0 || params->dilation[i] > 1;
    if (general && cml_dtype_is_float(input->dtype))
        return conv_transpose_general(input, weight, bias, 2, params->stride, params->padding,
                                      params->output_padding, params->dilation);

    ConvTranspose2DParams* params_copy = cml_malloc(sizeof(ConvTranspose2DParams));
    if (!params_copy)
        return NULL;
    memcpy(params_copy, params, sizeof(ConvTranspose2DParams));
    params_copy->kernel_size[0] = kernel_h;
    params_copy->kernel_size[1] = kernel_w;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        cml_free(params_copy);
        return NULL;
    }
    Tensor* inputs[3] = {input, weight, bias};
    int num_inputs    = bias ? 3 : 2;
    if (cml_ir_add_uop(ir, UOP_CONV_TRANSPOSE2D, inputs, num_inputs, params_copy) != 0) {
        cml_free(params_copy);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int output_shape[4] = {batch, out_channels, out_height, out_width};
    cml_ir_set_output_shape(node, tensor_shape_copy(output_shape, 4), 4);
    return tensor_from_ir_node(node, ir);
}

/**
 * Build a lazy UOP_CONV_TRANSPOSE3D node; 3D analogue of uop_conv_transpose2d_like.
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (const ConvTranspose3DParams*)
 * @return (Tensor*)
 */
static Tensor* uop_conv_transpose3d_like(Tensor* input, Tensor* weight, Tensor* bias,
                                         const ConvTranspose3DParams* params) {
    if (!input || !weight || !params) {
        CML_ERR_NULL("NULL input to uop_conv_transpose3d");
    }
    if (input->ndim != 5 || weight->ndim != 5) {
        CML_ERR_NULL("ConvTranspose3D expects input [N,C,D,H,W] and weight [Cin,Cout,Kd,Kh,Kw]");
    }

    int batch              = input->shape[0];
    int in_channels        = input->shape[1];
    int in_depth           = input->shape[2];
    int in_height          = input->shape[3];
    int in_width           = input->shape[4];
    int weight_in_channels = weight->shape[0];
    int out_channels       = weight->shape[1];
    int kernel_d           = weight->shape[2];
    int kernel_h           = weight->shape[3];
    int kernel_w           = weight->shape[4];
    if (in_channels != weight_in_channels)
        return NULL;
    for (int i = 0; i < 3; i++) {
        if (params->stride[i] <= 0 || params->dilation[i] <= 0 || params->padding[i] < 0 ||
            params->output_padding[i] < 0) {
            CML_ERR_NULL("ConvTranspose3D: invalid stride/padding/output_padding/dilation");
        }
    }
    if (kernel_d <= 0 || kernel_h <= 0 || kernel_w <= 0 ||
        (bias && (bias->ndim != 1 || bias->shape[0] != out_channels))) {
        CML_ERR_NULL("ConvTranspose3D: invalid kernel or bias shape");
    }

    int out_depth = (in_depth - 1) * params->stride[0] - 2 * params->padding[0] +
                    params->dilation[0] * (kernel_d - 1) + params->output_padding[0] + 1;
    int out_height = (in_height - 1) * params->stride[1] - 2 * params->padding[1] +
                     params->dilation[1] * (kernel_h - 1) + params->output_padding[1] + 1;
    int out_width = (in_width - 1) * params->stride[2] - 2 * params->padding[2] +
                    params->dilation[2] * (kernel_w - 1) + params->output_padding[2] + 1;
    if (out_depth <= 0 || out_height <= 0 || out_width <= 0)
        return NULL;
    bool general = false;
    for (int i = 0; i < 3; i++)
        general |= params->output_padding[i] > 0 || params->dilation[i] > 1;
    if (general && cml_dtype_is_float(input->dtype))
        return conv_transpose_general(input, weight, bias, 3, params->stride, params->padding,
                                      params->output_padding, params->dilation);

    ConvTranspose3DParams* params_copy = cml_malloc(sizeof(ConvTranspose3DParams));
    if (!params_copy)
        return NULL;
    memcpy(params_copy, params, sizeof(ConvTranspose3DParams));
    params_copy->kernel_size[0] = kernel_d;
    params_copy->kernel_size[1] = kernel_h;
    params_copy->kernel_size[2] = kernel_w;

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        cml_free(params_copy);
        return NULL;
    }
    Tensor* inputs[3] = {input, weight, bias};
    int num_inputs    = bias ? 3 : 2;
    if (cml_ir_add_uop(ir, UOP_CONV_TRANSPOSE3D, inputs, num_inputs, params_copy) != 0) {
        cml_free(params_copy);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    int output_shape[5] = {batch, out_channels, out_depth, out_height, out_width};
    cml_ir_set_output_shape(node, tensor_shape_copy(output_shape, 5), 5);
    return tensor_from_ir_node(node, ir);
}

/**
 * Build a lazy UOP_CONV2D node: validates shapes/channels/bias, deep-copies params with
 * defaults, flags Winograd eligibility, and records the computed output shape.
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (Conv2DParams*)
 * @return (Tensor*)
 */
Tensor* uop_conv2d(Tensor* input, Tensor* weight, Tensor* bias, Conv2DParams* params) {
    if (!input || !weight) {
        LOG_ERROR("NULL tensor input to uop_conv2d");
        error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: NULL tensor input", __FILE__, __LINE__,
                         __func__);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    if (input->ndim != 4) {
        LOG_ERROR("Conv2D expects 4D input [batch, in_channels, height, width], got %dD",
                  input->ndim);
        error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: invalid input rank", __FILE__, __LINE__,
                         __func__);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    if (weight->ndim != 4) {
        LOG_ERROR("Conv2D weight must be 4D [out_channels, in_channels, kernel_h, kernel_w], got "
                  "%dD",
                  weight->ndim);
        error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: invalid weight rank", __FILE__, __LINE__,
                         __func__);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    int batch       = input->shape[0];
    int in_channels = input->shape[1];
    int in_height   = input->shape[2];
    int in_width    = input->shape[3];

    int out_channels       = weight->shape[0];
    int weight_in_channels = weight->shape[1];
    int kernel_h           = weight->shape[2];
    int kernel_w           = weight->shape[3];

    int groups = params && params->groups > 1 ? params->groups : 1;
    if (in_channels % groups != 0 || out_channels % groups != 0 ||
        in_channels != weight_in_channels * groups) {
        LOG_ERROR("Conv2D: input channels (%d) don't match weight in_channels (%d) x groups (%d)",
                  in_channels, weight_in_channels, groups);
        error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: channel mismatch", __FILE__, __LINE__,
                         __func__);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    int stride_h   = params && params->stride ? params->stride[0] : 1;
    int stride_w   = params && params->stride ? params->stride[1] : 1;
    int padding_h  = params && params->padding ? params->padding[0] : 0;
    int padding_w  = params && params->padding ? params->padding[1] : 0;
    int dilation_h = params && params->dilation ? params->dilation[0] : 1;
    int dilation_w = params && params->dilation ? params->dilation[1] : 1;

    if (stride_h <= 0 || stride_w <= 0 || dilation_h <= 0 || dilation_w <= 0 || padding_h < 0 ||
        padding_w < 0 || kernel_h <= 0 || kernel_w <= 0) {
        LOG_ERROR("Conv2D: invalid kernel/stride/padding/dilation");
        error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: invalid conv parameters", __FILE__,
                         __LINE__, __func__);
        return NULL;
    }

    int out_height = (in_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int out_width  = (in_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    if (out_height <= 0 || out_width <= 0) {
        LOG_ERROR("Conv2D: invalid output dimensions (%d x %d)", out_height, out_width);
        error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: invalid output dimensions", __FILE__,
                         __LINE__, __func__);
        error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
        return NULL;
    }

    if (bias) {
        if (bias->ndim != 1 || bias->shape[0] != out_channels) {
            LOG_ERROR("Conv2D bias must be 1D with shape [out_channels]");
            error_stack_push(CM_INVALID_ARGUMENT, "uop_conv2d: invalid bias shape", __FILE__,
                             __LINE__, __func__);
            error_stack_push(CM_INVALID_ARGUMENT, "Operation failed", __FILE__, __LINE__, __func__);
            return NULL;
        }
    }

    Conv2DParams* params_copy = cml_calloc(1, sizeof(Conv2DParams));
    if (!params_copy) {
        error_stack_push(CM_OPERATION_FAILED, "uop_conv2d: params alloc failed", __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    params_copy->kernel_size = cml_malloc(2 * sizeof(int));
    params_copy->stride      = cml_malloc(2 * sizeof(int));
    params_copy->padding     = cml_malloc(2 * sizeof(int));
    params_copy->dilation    = cml_malloc(2 * sizeof(int));
    if (!params_copy->kernel_size || !params_copy->stride || !params_copy->padding ||
        !params_copy->dilation) {
        conv2d_params_free_local(params_copy);
        error_stack_push(CM_OPERATION_FAILED, "uop_conv2d: params alloc failed", __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    params_copy->kernel_size[0] = kernel_h;
    params_copy->kernel_size[1] = kernel_w;
    params_copy->stride[0]      = stride_h;
    params_copy->stride[1]      = stride_w;
    params_copy->padding[0]     = padding_h;
    params_copy->padding[1]     = padding_w;
    params_copy->dilation[0]    = dilation_h;
    params_copy->dilation[1]    = dilation_w;
    params_copy->groups         = params ? params->groups : 1;

    params_copy->use_winograd =
        winograd_applicable(kernel_h, kernel_w, stride_h, stride_w, dilation_h, dilation_w) &&
        winograd_beneficial(in_channels, out_channels, in_height, in_width);

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        conv2d_params_free_local(params_copy);
        return NULL;
    }

    Tensor* inputs[3] = {input, weight, bias};
    int num_inputs    = bias ? 3 : 2;

    if (cml_ir_add_uop(ir, UOP_CONV2D, inputs, num_inputs, params_copy) != 0) {
        conv2d_params_free_local(params_copy);
        return NULL;
    }

    struct IRNode* node = cml_ir_get_tail(ir);
    if (!node) {
        return NULL;
    }

    int output_shape[4] = {batch, out_channels, out_height, out_width};
    cml_ir_set_output_shape(node, tensor_shape_copy(output_shape, 4), 4);

    return tensor_from_ir_node(node, ir);
}

/**
 * Lazy 2D max pooling (public wrapper over uop_pool2d).
 * @param input (Tensor*)
 * @param params (Pool2DParams*)
 * @return (Tensor*)
 */
Tensor* uop_maxpool2d(Tensor* input, Pool2DParams* params) {
    return uop_pool2d(input, params, UOP_MAXPOOL2D);
}

/**
 * Lazy 2D average pooling (public wrapper over uop_pool2d).
 * @param input (Tensor*)
 * @param params (Pool2DParams*)
 * @return (Tensor*)
 */
Tensor* uop_avgpool2d(Tensor* input, Pool2DParams* params) {
    return uop_pool2d(input, params, UOP_AVGPOOL2D);
}

/**
 * Lazy 3D convolution (public wrapper over uop_conv3d_like).
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (Conv3DParams*)
 * @return (Tensor*)
 */
Tensor* uop_conv3d(Tensor* input, Tensor* weight, Tensor* bias, Conv3DParams* params) {
    return uop_conv3d_like(input, weight, bias, params);
}

/**
 * Lazy 2D transposed convolution (public wrapper over uop_conv_transpose2d_like).
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (ConvTranspose2DParams*)
 * @return (Tensor*)
 */
Tensor* uop_conv_transpose2d(Tensor* input, Tensor* weight, Tensor* bias,
                             ConvTranspose2DParams* params) {
    return uop_conv_transpose2d_like(input, weight, bias, params);
}

/**
 * Lazy 3D transposed convolution (public wrapper over uop_conv_transpose3d_like).
 * @param input (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param params (ConvTranspose3DParams*)
 * @return (Tensor*)
 */
Tensor* uop_conv_transpose3d(Tensor* input, Tensor* weight, Tensor* bias,
                             ConvTranspose3DParams* params) {
    return uop_conv_transpose3d_like(input, weight, bias, params);
}
