#include "nn/layers/upsample.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Cubic convolution kernel weight (a = -0.75, PyTorch's bicubic) for bicubic interpolation; zero
 * for |x| >= 2.
 * @param x (float)
 * @return (float)
 */
static float bicubic_kernel(float x) {
    float ax = fabsf(x);
    float a  = -0.75f;

    if (ax <= 1.0f) {
        return (a + 2.0f) * ax * ax * ax - (a + 3.0f) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return a * ax * ax * ax - 5.0f * a * ax * ax + 8.0f * a * ax - 4.0f * a;
    }
    return 0.0f;
}

/**
 * Per-axis source/destination scale: align_corners maps corner pixels exactly; otherwise a given
 * scale_factor sf > 0 is used as 1/sf (PyTorch's convention), else in/out.
 * @param in (int)
 * @param out (int)
 * @param align_corners (bool)
 * @param sf (float)
 * @return (float)
 */
static inline float interp_scale(int in, int out, bool align_corners, float sf) {
    if (align_corners)
        return out > 1 ? (float)(in - 1) / (float)(out - 1) : 0.0f;
    return sf > 0.0f ? 1.0f / sf : (float)in / (float)out;
}

/**
 * Nearest-neighbor resize of a 4D [N,C,H,W] tensor to (out_h, out_w). Integer upscales lower to
 * a lazy reshape/expand/reshape; other ratios use an eager reference loop. NULL on failure.
 * @param input (Tensor*)
 * @param out_h (int)
 * @param out_w (int)
 * @param sf (float)
 * @return (Tensor*)
 */
static Tensor* interpolate_nearest_4d(Tensor* input, int out_h, int out_w, float sf) {
    int batch    = input->shape[0];
    int channels = input->shape[1];
    int in_h     = input->shape[2];
    int in_w     = input->shape[3];

    if (in_h > 0 && in_w > 0 && out_h % in_h == 0 && out_w % in_w == 0) {
        int kh = out_h / in_h, kw = out_w / in_w;
        int s6[6]        = {batch, channels, in_h, 1, in_w, 1};
        ReshapeParams r1 = {s6, 6};
        Tensor* t1       = uop_reshape(input, &r1);
        if (!t1)
            return NULL;
        int e6[6]       = {batch, channels, in_h, kh, in_w, kw};
        ExpandParams ep = {e6, 6};
        Tensor* t2      = uop_expand(t1, &ep);
        if (!t2)
            return NULL;
        int s4[4]        = {batch, channels, out_h, out_w};
        ReshapeParams r2 = {s4, 4};
        return uop_reshape(t2, &r2);
    }

    if (nn_eager_grad_unsupported(input, "interpolate non-integer nearest") ||
        input->dtype != DTYPE_FLOAT32 || tensor_ensure_executed(input) != 0)
        return NULL;
    int out_shape[]     = {batch, channels, out_h, out_w};
    TensorConfig config = (TensorConfig){
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(out_shape, 4, &config);
    if (!output)
        return NULL;

    float* in_data  = (float*)tensor_data_ptr(input);
    float* out_data = (float*)tensor_data_ptr(output);
    if (!in_data || !out_data) {
        tensor_free(output);
        return NULL;
    }

    float scale_h = interp_scale(in_h, out_h, false, sf);
    float scale_w = interp_scale(in_w, out_w, false, sf);

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            for (int oh = 0; oh < out_h; oh++) {
                int src_h = (int)floorf(oh * scale_h);
                if (src_h >= in_h)
                    src_h = in_h - 1;

                for (int ow = 0; ow < out_w; ow++) {
                    int src_w = (int)floorf(ow * scale_w);
                    if (src_w >= in_w)
                        src_w = in_w - 1;

                    out_data[((b * channels + c) * out_h + oh) * out_w + ow] =
                        in_data[((b * channels + c) * in_h + src_h) * in_w + src_w];
                }
            }
        }
    }

    return output;
}

/**
 * Source coordinate for output index `o`: align_corners maps corner pixels
 * exactly, otherwise pixel centres are aligned.
 * @param o (int)
 * @param scale (float)
 * @param out (int)
 * @param align_corners (bool)
 * @return (float)
 */
static inline float interp_src_coord(int o, float scale, int out, bool align_corners) {
    (void)out;
    return align_corners ? (float)o * scale : ((float)o + 0.5f) * scale - 0.5f;
}

/**
 * Allocate the [N, C, out_h, out_w] destination an interpolation writes into,
 * handing back both data pointers. Returns NULL on allocation failure.
 * @param input (Tensor*)
 * @param out_h (int)
 * @param out_w (int)
 * @param in_data (float**)
 * @param out_data (float**)
 * @return (Tensor*)
 */
static Tensor* interp_alloc_output(Tensor* input, int out_h, int out_w, float** in_data,
                                   float** out_data) {
    if (input->dtype != DTYPE_FLOAT32 || tensor_ensure_executed(input) != 0)
        return NULL;
    int out_shape[]     = {input->shape[0], input->shape[1], out_h, out_w};
    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_zeros(out_shape, 4, &config);
    if (!output)
        return NULL;
    *in_data  = (float*)tensor_data_ptr(input);
    *out_data = (float*)tensor_data_ptr(output);
    if (!*in_data || !*out_data) {
        tensor_free(output);
        return NULL;
    }
    return output;
}

/**
 * Bilinear resize of a 4D [N,C,H,W] tensor to (out_h, out_w) via an eager reference loop.
 * NULL on allocation failure.
 * @param input (Tensor*)
 * @param out_h (int)
 * @param out_w (int)
 * @param align_corners (bool)
 * @param sf (float)
 * @return (Tensor*)
 */
static Tensor* interpolate_bilinear_4d(Tensor* input, int out_h, int out_w, bool align_corners,
                                       float sf) {
    if (nn_eager_grad_unsupported(input, "interpolate bilinear"))
        return NULL;
    int batch    = input->shape[0];
    int channels = input->shape[1];
    int in_h     = input->shape[2];
    int in_w     = input->shape[3];

    float *in_data, *out_data;
    Tensor* output = interp_alloc_output(input, out_h, out_w, &in_data, &out_data);
    if (!output)
        return NULL;

    float scale_h = interp_scale(in_h, out_h, align_corners, sf);
    float scale_w = interp_scale(in_w, out_w, align_corners, sf);

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            for (int oh = 0; oh < out_h; oh++) {
                float src_h = interp_src_coord(oh, scale_h, out_h, align_corners);

                int h0   = (int)floorf(src_h);
                int h1   = h0 + 1;
                float wh = src_h - h0;

                if (h0 < 0)
                    h0 = 0;
                if (h1 >= in_h)
                    h1 = in_h - 1;

                for (int ow = 0; ow < out_w; ow++) {
                    float src_w = interp_src_coord(ow, scale_w, out_w, align_corners);

                    int w0   = (int)floorf(src_w);
                    int w1   = w0 + 1;
                    float ww = src_w - w0;

                    if (w0 < 0)
                        w0 = 0;
                    if (w1 >= in_w)
                        w1 = in_w - 1;

                    int base  = (b * channels + c) * in_h;
                    float v00 = in_data[(base + h0) * in_w + w0];
                    float v01 = in_data[(base + h0) * in_w + w1];
                    float v10 = in_data[(base + h1) * in_w + w0];
                    float v11 = in_data[(base + h1) * in_w + w1];

                    float val = v00 * (1 - wh) * (1 - ww) + v01 * (1 - wh) * ww +
                                v10 * wh * (1 - ww) + v11 * wh * ww;

                    out_data[((b * channels + c) * out_h + oh) * out_w + ow] = val;
                }
            }
        }
    }

    return output;
}

/**
 * Clamp an integer into the inclusive range [lo, hi].
 * @param v (int)
 * @param lo (int)
 * @param hi (int)
 * @return (int)
 */
static inline int clamp_int(int v, int lo, int hi) {
    if (v < lo)
        return lo;
    if (v > hi)
        return hi;
    return v;
}

/**
 * Bicubic resize of a 4D [N,C,H,W] tensor to (out_h, out_w) using a 4x4 cubic neighbourhood
 * (edges clamped). NULL on allocation failure.
 * @param input (Tensor*)
 * @param out_h (int)
 * @param out_w (int)
 * @param align_corners (bool)
 * @param sf (float)
 * @return (Tensor*)
 */
static Tensor* interpolate_bicubic_4d(Tensor* input, int out_h, int out_w, bool align_corners,
                                      float sf) {
    if (nn_eager_grad_unsupported(input, "interpolate bicubic"))
        return NULL;
    int batch    = input->shape[0];
    int channels = input->shape[1];
    int in_h     = input->shape[2];
    int in_w     = input->shape[3];

    float *in_data, *out_data;
    Tensor* output = interp_alloc_output(input, out_h, out_w, &in_data, &out_data);
    if (!output)
        return NULL;

    float scale_h = interp_scale(in_h, out_h, align_corners, sf);
    float scale_w = interp_scale(in_w, out_w, align_corners, sf);

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            int base = (b * channels + c) * in_h;

            for (int oh = 0; oh < out_h; oh++) {
                float src_h = interp_src_coord(oh, scale_h, out_h, align_corners);

                int h_floor = (int)floorf(src_h);
                float fh    = src_h - h_floor;

                for (int ow = 0; ow < out_w; ow++) {
                    float src_w = interp_src_coord(ow, scale_w, out_w, align_corners);

                    int w_floor = (int)floorf(src_w);
                    float fw    = src_w - w_floor;

                    float val = 0.0f;

                    for (int j = -1; j <= 2; j++) {
                        float ky = bicubic_kernel(fh - j);
                        int sy   = clamp_int(h_floor + j, 0, in_h - 1);

                        for (int i = -1; i <= 2; i++) {
                            float kx = bicubic_kernel(fw - i);
                            int sx   = clamp_int(w_floor + i, 0, in_w - 1);

                            val += ky * kx * in_data[(base + sy) * in_w + sx];
                        }
                    }

                    out_data[((b * channels + c) * out_h + oh) * out_w + ow] = val;
                }
            }
        }
    }

    return output;
}

/**
 * Resize a 4D [N,C,H,W] tensor to (out_h, out_w) in the given mode; sf > 0 is the user scale
 * factor used for coordinate mapping (0 derives it from the sizes). NULL on bad args.
 * @param input (Tensor*)
 * @param out_h (int)
 * @param out_w (int)
 * @param mode (UpsampleMode)
 * @param align_corners (bool)
 * @param sf (float)
 * @return (Tensor*)
 */
static Tensor* interpolate_4d(Tensor* input, int out_h, int out_w, UpsampleMode mode,
                              bool align_corners, float sf) {
    if (out_h <= 0 || out_w <= 0) {
        LOG_ERROR("f_interpolate: invalid output size (%d, %d)", out_h, out_w);
        return NULL;
    }
    switch (mode) {
    case UPSAMPLE_NEAREST:
        return interpolate_nearest_4d(input, out_h, out_w, sf);
    case UPSAMPLE_BILINEAR:
        return interpolate_bilinear_4d(input, out_h, out_w, align_corners, sf);
    case UPSAMPLE_BICUBIC:
        return interpolate_bicubic_4d(input, out_h, out_w, align_corners, sf);
    default:
        LOG_ERROR("f_interpolate: unsupported mode %d", (int)mode);
        return NULL;
    }
}

/**
 * torch.nn.functional.interpolate for 4D [N,C,H,W] input: resize to output_size[0:2] using the
 * nearest/bilinear/bicubic mode. NULL on NULL/invalid args or unsupported mode.
 * @param input (Tensor*)
 * @param output_size (const int*)
 * @param num_dims (int)
 * @param mode (UpsampleMode)
 * @param align_corners (bool)
 * @return (Tensor*)
 */
Tensor* f_interpolate(Tensor* input, const int* output_size, int num_dims, UpsampleMode mode,
                      bool align_corners) {
    if (!input || input->ndim != 4) {
        LOG_ERROR("f_interpolate: expected 4D input [N,C,H,W]");
        return NULL;
    }
    if (!output_size || num_dims < 2) {
        LOG_ERROR("f_interpolate: output_size must have at least 2 elements");
        return NULL;
    }
    return interpolate_4d(input, output_size[0], output_size[1], mode, align_corners, 0.0f);
}

/**
 * Output extent floor(in * scale), computed in double like PyTorch.
 * @param in (int)
 * @param scale (float)
 * @return (int)
 */
static int scaled_extent(int in, float scale) { return (int)floor((double)in * (double)scale); }

/**
 * Nearest-neighbor upsample for 5D tensors [N, C, D, H, W]. NULL on allocation failure.
 * @param input (Tensor*)
 * @param out_d (int)
 * @param out_h (int)
 * @param out_w (int)
 * @return (Tensor*)
 */
static Tensor* upsample_nearest_5d(Tensor* input, int out_d, int out_h, int out_w) {
    if (nn_eager_grad_unsupported(input, "interpolate 5D nearest") ||
        tensor_ensure_executed(input) != 0)
        return NULL;
    int N = input->shape[0], C = input->shape[1];
    int in_d = input->shape[2], in_h = input->shape[3], in_w = input->shape[4];

    int out_shape[]  = {N, C, out_d, out_h, out_w};
    TensorConfig cfg = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(out_shape, 5, &cfg);
    if (!output)
        return NULL;
    tensor_ensure_executed(output);

    float* in_data  = input->dtype == DTYPE_FLOAT32 ? (float*)tensor_data_ptr(input) : NULL;
    float* out_data = (float*)tensor_data_ptr(output);
    if (!in_data || !out_data) {
        tensor_free(output);
        return NULL;
    }

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int od = 0; od < out_d; od++) {
                int id = od * in_d / out_d;
                for (int oh = 0; oh < out_h; oh++) {
                    int ih = oh * in_h / out_h;
                    for (int ow = 0; ow < out_w; ow++) {
                        int iw     = ow * in_w / out_w;
                        size_t src = ((size_t)n * C + c) * in_d * in_h * in_w +
                                     (size_t)id * in_h * in_w + ih * in_w + iw;
                        size_t dst = ((size_t)n * C + c) * out_d * out_h * out_w +
                                     (size_t)od * out_h * out_w + oh * out_w + ow;
                        out_data[dst] = in_data[src];
                    }
                }
            }
        }
    }
    return output;
}

/**
 * torch.nn.Upsample forward: resize 4D or 5D input by scale_factor or to a fixed output_size.
 * 4D supports nearest/bilinear/bicubic; 5D supports nearest only. NULL on bad rank/size/mode.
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

    if (input->ndim == 5) {
        int in_d = input->shape[2], in_h = input->shape[3], in_w = input->shape[4];
        int out_d, out_h, out_w;

        if (layer->scale_factor > 0.0f) {
            out_d = scaled_extent(in_d, layer->scale_factor);
            out_h = scaled_extent(in_h, layer->scale_factor);
            out_w = scaled_extent(in_w, layer->scale_factor);
        } else if (layer->num_output_dims >= 3) {
            out_d = layer->output_size[0];
            out_h = layer->output_size[1];
            out_w = layer->output_size[2];
        } else {
            LOG_ERROR("Upsample 5D: neither scale_factor nor 3D output_size is set");
            return NULL;
        }

        if (out_d <= 0 || out_h <= 0 || out_w <= 0) {
            LOG_ERROR("Upsample 5D: invalid output size (%d, %d, %d)", out_d, out_h, out_w);
            return NULL;
        }

        if (layer->mode == UPSAMPLE_NEAREST) {
            return upsample_nearest_5d(input, out_d, out_h, out_w);
        }

        LOG_ERROR("Upsample 5D: only nearest mode is supported");
        return NULL;
    }

    int in_h = input->shape[2];
    int in_w = input->shape[3];

    int out_h, out_w;

    if (layer->scale_factor > 0.0f) {
        out_h = scaled_extent(in_h, layer->scale_factor);
        out_w = scaled_extent(in_w, layer->scale_factor);
    } else if (layer->num_output_dims >= 2) {
        out_h = layer->output_size[0];
        out_w = layer->output_size[1];
    } else {
        LOG_ERROR("Upsample: neither scale_factor nor output_size is set");
        return NULL;
    }

    return interpolate_4d(input, out_h, out_w, layer->mode, layer->align_corners,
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
 * Construct an Upsample layer driven by scale_factor, or by output_size when scale_factor <= 0.
 * output_size is capped at UPSAMPLE_MAX_DIMS. Returns NULL on failure.
 * @param scale_factor (float)
 * @param output_size (const int*)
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
