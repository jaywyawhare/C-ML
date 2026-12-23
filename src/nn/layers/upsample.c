#include "nn/layers/upsample.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "tensor/tensor_views.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * PyTorch cubic_convolution1 (|x| <= 1 branch of the a = -0.75 cubic kernel).
 * @param x (float)
 * @return (float)
 */
static float cubic_conv1(float x) {
    const float a = -0.75f;
    return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
}

/**
 * PyTorch cubic_convolution2 (1 < |x| < 2 branch of the a = -0.75 cubic kernel).
 * @param x (float)
 * @return (float)
 */
static float cubic_conv2(float x) {
    const float a = -0.75f;
    return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
}

/**
 * Return the source step per destination pixel along one axis when resizing.
 * @param in (int)
 * @param out (int)
 * @param align_corners (bool)
 * @param sf (float) - used as 1/sf when positive and corners are not aligned
 * @return (float)
 */
static float interp_scale(int in, int out, bool align_corners, float sf) {
    if (align_corners)
        return out > 1 ? (float)(in - 1) / (float)(out - 1) : 0.0f;
    return sf > 0.0f ? 1.0f / sf : (float)in / (float)out;
}

/**
 * PyTorch area_pixel_compute_source_index: source coordinate of output index @p o.
 * @param scale (float)
 * @param o (int)
 * @param align_corners (bool)
 * @param cubic (bool)
 * @return (float)
 */
static float interp_src_coord(float scale, int o, bool align_corners, bool cubic) {
    if (align_corners)
        return scale * (float)o;
    float src = scale * ((float)o + 0.5f) - 0.5f;
    return (!cubic && src < 0.0f) ? 0.0f : src;
}

/**
 * Compute sampling indices and weights for one resized axis; returns the taps per output pixel.
 * @param mode (UpsampleMode)
 * @param in (int)
 * @param out (int)
 * @param align_corners (bool)
 * @param sf (float)
 * @param idx (int*) - [taps, out]
 * @param w (float*) - [taps, out], not written in nearest mode
 * @return (int)
 */
static int axis_taps(UpsampleMode mode, int in, int out, bool align_corners, float sf, int* idx,
                     float* w) {
    if (mode == UPSAMPLE_NEAREST) {
        float scale = sf > 0.0f ? 1.0f / sf : (float)in / (float)out;
        for (int o = 0; o < out; o++) {
            int i  = out == 2 * in ? o >> 1 : (int)floorf((float)o * scale);
            idx[o] = i < in - 1 ? i : in - 1;
        }
        return 1;
    }
    float scale = interp_scale(in, out, align_corners, sf);
    bool cubic  = mode == UPSAMPLE_BICUBIC;
    for (int o = 0; o < out; o++) {
        float src = interp_src_coord(scale, o, align_corners, cubic);
        int i0    = (int)floorf(src);
        i0        = i0 < in - 1 ? i0 : in - 1;
        float t   = fminf(fmaxf(src - (float)i0, 0.0f), 1.0f);
        if (!cubic) {
            idx[o]       = i0;
            idx[out + o] = i0 + (i0 < in - 1 ? 1 : 0);
            w[o]         = 1.0f - t;
            w[out + o]   = t;
            continue;
        }
        float t2   = 1.0f - t;
        float c[4] = {cubic_conv2(t + 1.0f), cubic_conv1(t), cubic_conv1(t2),
                      cubic_conv2(t2 + 1.0f)};
        for (int k = 0; k < 4; k++) {
            int i                    = i0 - 1 + k;
            idx[(size_t)k * out + o] = i < 0 ? 0 : (i > in - 1 ? in - 1 : i);
            w[(size_t)k * out + o]   = c[k];
        }
    }
    return cubic ? 4 : 2;
}

/**
 * Create a CPU float32 tensor of n values shaped [n, 1, ..., 1] with ndim axes.
 * @param v (const float*)
 * @param n (int)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* axis_vector(const float* v, int n, int ndim) {
    int shape[8]    = {n, 1, 1, 1, 1, 1, 1, 1};
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    return tensor_from_data(v, shape, ndim, &tc);
}

/**
 * Resample x along dim to out samples as a lazy weighted sum of taps; NULL on failure.
 * @param x (Tensor*)
 * @param dim (int)
 * @param out (int)
 * @param taps (int)
 * @param idx (const int*)
 * @param w (const float*) - NULL for a plain gather
 * @return (Tensor*)
 */
static Tensor* resample_axis(Tensor* x, int dim, int out, int taps, const int* idx,
                             const float* w) {
    float* fidx = cml_malloc((size_t)out * sizeof(float));
    if (!fidx)
        return NULL;
    Tensor* acc = NULL;
    for (int k = 0; k < taps; k++) {
        for (int o = 0; o < out; o++)
            fidx[o] = (float)idx[(size_t)k * out + o];
        Tensor* it = axis_vector(fidx, out, 1);
        Tensor* g  = it ? tensor_index_select(x, dim, it) : NULL;
        tensor_free(it);
        if (g && w) {
            Tensor* wt = axis_vector(w + (size_t)k * out, out, x->ndim - dim);
            g          = wt ? uop_mul(wt, g) : NULL;
            tensor_free(wt);
        }
        acc = acc && g ? uop_add(acc, g) : g;
        if (!acc)
            break;
    }
    cml_free(fidx);
    return acc;
}

/**
 * Upscale the trailing ns axes by integer factors; NULL if an axis is not an exact multiple.
 * @param x (Tensor*)
 * @param ns (int)
 * @param out (const int*)
 * @param sf (float)
 * @return (Tensor*)
 */
static Tensor* nearest_expand(Tensor* x, int ns, const int* out, float sf) {
    int lead = x->ndim - ns, rs[16], es[16], os[8];
    for (int d = 0; d < lead; d++)
        rs[d] = es[d] = os[d] = x->shape[d];
    for (int i = 0; i < ns; i++) {
        int in = x->shape[lead + i];
        if (out[i] % in != 0 || (sf > 0.0f && sf * (float)in != (float)out[i]))
            return NULL;
        rs[lead + 2 * i] = es[lead + 2 * i] = in;
        rs[lead + 2 * i + 1]                = 1;
        es[lead + 2 * i + 1]                = out[i] / in;
        os[lead + i]                        = out[i];
    }
    ReshapeParams r1 = {rs, lead + 2 * ns};
    ExpandParams ep  = {es, lead + 2 * ns};
    ReshapeParams r2 = {os, x->ndim};
    Tensor* t        = uop_reshape(x, &r1);
    t                = t ? uop_expand(t, &ep) : NULL;
    return t ? uop_reshape(t, &r2) : NULL;
}

/**
 * Resize the trailing ns spatial axes of x lazily; NULL on a bad size or mode.
 * @param x (Tensor*)
 * @param ns (int)
 * @param out (const int*)
 * @param mode (UpsampleMode)
 * @param align_corners (bool)
 * @param sf (float) - user scale factor when positive
 * @return (Tensor*)
 */
static Tensor* interpolate_nd(Tensor* x, int ns, const int* out, UpsampleMode mode,
                              bool align_corners, float sf) {
    int lead = x->ndim - ns;
    for (int i = 0; i < ns; i++) {
        if (out[i] <= 0 || x->shape[lead + i] <= 0) {
            LOG_ERROR("interpolate: invalid output size %d for axis %d", out[i], lead + i);
            return NULL;
        }
    }
    if (mode != UPSAMPLE_NEAREST && mode != UPSAMPLE_BILINEAR && mode != UPSAMPLE_BICUBIC) {
        LOG_ERROR("interpolate: unsupported mode %d", (int)mode);
        return NULL;
    }
    if (mode == UPSAMPLE_NEAREST) {
        Tensor* fast = nearest_expand(x, ns, out, sf);
        if (fast)
            return fast;
    }
    Tensor* y = x;
    for (int i = ns - 1; i >= 0 && y; i--) {
        int dim = lead + i, in = x->shape[dim];
        if (in == out[i])
            continue;
        int* idx = cml_malloc((size_t)4 * out[i] * sizeof(int));
        float* w = cml_malloc((size_t)4 * out[i] * sizeof(float));
        int taps = idx && w ? axis_taps(mode, in, out[i], align_corners, sf, idx, w) : 0;
        y        = taps ? resample_axis(y, dim, out[i], taps, idx, taps > 1 ? w : NULL) : NULL;
        cml_free(idx);
        cml_free(w);
    }
    return y;
}

/**
 * Resize a [N, C, H, W] or [N, C, D, H, W] input lazily; NULL on bad args or mode.
 * @param input (Tensor*)
 * @param output_size (const int*) - spatial sizes only
 * @param num_dims (int)
 * @param mode (UpsampleMode) - 5D input supports nearest only
 * @param align_corners (bool)
 * @return (Tensor*)
 */
Tensor* f_interpolate(Tensor* input, const int* output_size, int num_dims, UpsampleMode mode,
                      bool align_corners) {
    if (!input || (input->ndim != 4 && input->ndim != 5)) {
        LOG_ERROR("f_interpolate: expected 4D [N,C,H,W] or 5D [N,C,D,H,W] input");
        return NULL;
    }
    int ns = input->ndim - 2;
    if (!output_size || num_dims < ns) {
        LOG_ERROR("f_interpolate: output_size must have %d elements", ns);
        return NULL;
    }
    if (ns == 3 && mode != UPSAMPLE_NEAREST) {
        LOG_ERROR("f_interpolate: 5D input supports nearest mode only");
        return NULL;
    }
    return interpolate_nd(input, ns, output_size, mode, align_corners, 0.0f);
}

/**
 * Output extent floor(in * scale), computed in double like PyTorch.
 * @param in (int)
 * @param scale (float)
 * @return (int)
 */
static int scaled_extent(int in, float scale) { return (int)floor((double)in * (double)scale); }

/**
 * Resize a 4D or 5D input by the layer's scale factor or output size; NULL on a bad size or mode.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* upsample_forward(Module* module, Tensor* input) {
    Upsample* layer = (Upsample*)module;
    if (!layer || !input)
        return NULL;
    if (input->ndim != 4 && input->ndim != 5) {
        LOG_ERROR("Upsample forward: expected 4D or 5D input, got %dD", input->ndim);
        return NULL;
    }
    int ns = input->ndim - 2, out[3];
    if (ns == 3 && layer->mode != UPSAMPLE_NEAREST) {
        LOG_ERROR("Upsample 5D: only nearest mode is supported");
        return NULL;
    }
    if (layer->scale_factor > 0.0f) {
        for (int i = 0; i < ns; i++)
            out[i] = scaled_extent(input->shape[2 + i], layer->scale_factor);
    } else if (layer->num_output_dims >= ns) {
        for (int i = 0; i < ns; i++)
            out[i] = layer->output_size[i];
    } else {
        LOG_ERROR("Upsample: neither scale_factor nor a %dD output_size is set", ns);
        return NULL;
    }
    return interpolate_nd(input, ns, out, layer->mode, layer->align_corners,
                          layer->scale_factor > 0.0f ? layer->scale_factor : 0.0f);
}

/**
 * Free the Upsample module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void upsample_free(Module* module) {
    Upsample* layer = (Upsample*)module;
    if (!layer)
        return;
    cml_free(layer);
}

/**
 * Create an Upsample layer; NULL on failure.
 * @param scale_factor (float)
 * @param output_size (const int*) - used only when scale_factor <= 0
 * @param num_output_dims (int)
 * @param mode (UpsampleMode)
 * @param align_corners (bool)
 * @return (Upsample*)
 */
Upsample* nn_upsample(float scale_factor, const int* output_size, int num_output_dims,
                      UpsampleMode mode, bool align_corners) {
    Upsample* layer = cml_calloc(1, sizeof(Upsample));
    if (!layer) {
        LOG_ERROR("Upsample: failed to allocate memory");
        return NULL;
    }

    if (module_init((Module*)layer, "Upsample", upsample_forward, upsample_free) != 0) {
        cml_free(layer);
        return NULL;
    }

    layer->scale_factor    = scale_factor;
    layer->num_output_dims = 0;
    layer->mode            = mode;
    layer->align_corners   = align_corners;

    if (scale_factor <= 0.0f && output_size && num_output_dims > 0) {
        int n = num_output_dims;
        if (n > UPSAMPLE_MAX_DIMS)
            n = UPSAMPLE_MAX_DIMS;
        for (int i = 0; i < n; i++) {
            layer->output_size[i] = output_size[i];
        }
        layer->num_output_dims = n;
    }

    return layer;
}
