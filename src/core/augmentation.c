#include "core/augmentation.h"
#include "core/logging.h"
#include "tensor/tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "core/threefry.h"
#include "alloc/cml_allocator.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/**
 * Allocate an augmentation config with all transforms disabled and default probs.
 * @return (AugmentationConfig*)
 */
AugmentationConfig* augmentation_config_create(void) {
    AugmentationConfig* config = cml_malloc(sizeof(AugmentationConfig));
    if (!config)
        return NULL;

    config->random_crop  = false;
    config->crop_size[0] = 0;
    config->crop_size[1] = 0;

    config->random_horizontal_flip = false;
    config->horizontal_flip_prob   = 0.5f;
    config->random_vertical_flip   = false;
    config->vertical_flip_prob     = 0.5f;

    config->random_rotation    = false;
    config->rotation_angle_min = 0.0f;
    config->rotation_angle_max = 0.0f;

    config->color_jitter = false;
    config->brightness   = 0.0f;
    config->contrast     = 0.0f;
    config->saturation   = 0.0f;
    config->hue          = 0.0f;

    config->normalize    = false;
    config->mean         = NULL;
    config->std          = NULL;
    config->num_channels = 0;

    return config;
}

/**
 * Free the config and its owned mean/std arrays.
 * @param config (AugmentationConfig*)
 * @return (void)
 */
void augmentation_config_free(AugmentationConfig* config) {
    if (!config)
        return;

    if (config->mean)
        cml_free(config->mean);
    if (config->std)
        cml_free(config->std);
    cml_free(config);
}

/**
 * Draws from the process-wide threefry RNG so cml_rng_set_global_seed()
 * controls augmentation reproducibility like every other consumer.
 * @return (float)
 */
static float rand_float(void) {
    float v = 0.0f;
    cml_rng_uniform(cml_rng_get_global(), &v, 1);
    return v;
}

/**
 * Crop a random crop_height x crop_width window from each image of a 4D NCHW batch.
 * @param input (Tensor*)
 * @param crop_height (int)
 * @param crop_width (int)
 * @return (Tensor*)
 */
Tensor* augment_random_crop(Tensor* input, int crop_height, int crop_width) {
    if (!input || input->ndim != 4) {
        LOG_ERROR("Random crop requires 4D tensor [batch, channels, height, width]");
        return NULL;
    }

    int batch    = input->shape[0];
    int channels = input->shape[1];
    int height   = input->shape[2];
    int width    = input->shape[3];

    if (crop_height <= 0 || crop_width <= 0 || crop_height > height || crop_width > width ||
        input->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("Crop size exceeds input size");
        return NULL;
    }

    int h_offset = (int)(rand_float() * (float)(height - crop_height));
    int w_offset = (int)(rand_float() * (float)(width - crop_width));

    int output_shape[]  = {batch, channels, crop_height, crop_width};
    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(output_shape, 4, &config);
    if (!output)
        return NULL;

    float* in_data  = (float*)tensor_data_ptr(input);
    float* out_data = (float*)tensor_data_ptr(output);
    if (!in_data || !out_data) {
        tensor_free(output);
        return NULL;
    }

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            for (int h = 0; h < crop_height; h++) {
                for (int w = 0; w < crop_width; w++) {
                    int in_idx = b * channels * height * width + c * height * width +
                                 (h_offset + h) * width + (w_offset + w);
                    int out_idx = b * channels * crop_height * crop_width +
                                  c * crop_height * crop_width + h * crop_width + w;
                    out_data[out_idx] = in_data[in_idx];
                }
            }
        }
    }

    return output;
}

/**
 * Allocate an output matching `input`'s shape/dtype and hand back both data
 * pointers -- the opening move of every augmentation.
 * @param input (Tensor*)
 * @param in_data (float**)
 * @param out_data (float**)
 * @return (Tensor*)
 */
static Tensor* aug_alloc_like(Tensor* input, float** in_data, float** out_data) {
    if (input->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("augmentation requires a float32 tensor");
        return NULL;
    }
    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(input->shape, input->ndim, &config);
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
 * Random 4D [N,C,H,W] flip with probability `prob`; `horizontal` mirrors width,
 * else height. Returns a clone when the flip doesn't fire.
 * @param input (Tensor*)
 * @param prob (float)
 * @param horizontal (bool)
 * @param what (const char*)
 * @return (Tensor*)
 */
static Tensor* augment_flip(Tensor* input, float prob, bool horizontal, const char* what) {
    if (!input || input->ndim != 4) {
        LOG_ERROR("%s requires 4D tensor [batch, channels, height, width]", what);
        return NULL;
    }

    if (rand_float() >= prob)
        return tensor_clone(input);

    int batch    = input->shape[0];
    int channels = input->shape[1];
    int height   = input->shape[2];
    int width    = input->shape[3];

    float *in_data, *out_data;
    Tensor* output = aug_alloc_like(input, &in_data, &out_data);
    if (!output)
        return NULL;

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    int in_idx        = ((b * channels + c) * height + h) * width + w;
                    int oh            = horizontal ? h : (height - 1 - h);
                    int ow            = horizontal ? (width - 1 - w) : w;
                    int out_idx       = ((b * channels + c) * height + oh) * width + ow;
                    out_data[out_idx] = in_data[in_idx];
                }
            }
        }
    }

    return output;
}

/**
 * Mirror each image horizontally with probability `prob`.
 * @param input (Tensor*)
 * @param prob (float)
 * @return (Tensor*)
 */
Tensor* augment_random_horizontal_flip(Tensor* input, float prob) {
    return augment_flip(input, prob, true, "Horizontal flip");
}

/**
 * Mirror each image vertically with probability `prob`.
 * @param input (Tensor*)
 * @param prob (float)
 * @return (Tensor*)
 */
Tensor* augment_random_vertical_flip(Tensor* input, float prob) {
    return augment_flip(input, prob, false, "Vertical flip");
}

/**
 * Rotate each image by a random angle in [angle_min, angle_max] degrees. Exact
 * 90-degree multiples are handled by index remapping; others use bilinear sampling.
 * @param input (Tensor*)
 * @param angle_min (float)
 * @param angle_max (float)
 * @return (Tensor*)
 */
Tensor* augment_random_rotation(Tensor* input, float angle_min, float angle_max) {
    if (!input || input->ndim != 4) {
        LOG_ERROR("Rotation requires 4D tensor [batch, channels, height, width]");
        return NULL;
    }

    float angle_deg = angle_min + rand_float() * (angle_max - angle_min);
    float angle_rad = angle_deg * (float)M_PI / 180.0f;

    float cos_a = cosf(angle_rad);
    float sin_a = sinf(angle_rad);

    int rotation_90     = (int)(angle_deg / 90.0f + 0.5f) % 4;
    bool is_90_multiple = fabsf(angle_deg - (float)rotation_90 * 90.0f) < 0.1f;

    int batch    = input->shape[0];
    int channels = input->shape[1];
    int height   = input->shape[2];
    int width    = input->shape[3];
    if ((rotation_90 & 1) && height != width)
        is_90_multiple = false;

    float *in_data, *out_data;
    Tensor* output = aug_alloc_like(input, &in_data, &out_data);
    if (!output)
        return NULL;

    float center_x = (float)(width - 1) / 2.0f;
    float center_y = (float)(height - 1) / 2.0f;

    if (is_90_multiple) {
        int rotation = rotation_90;
        if (rotation == 0) {
            memcpy(out_data, in_data, input->numel * sizeof(float));
        } else {
            for (int b = 0; b < batch; b++) {
                for (int c = 0; c < channels; c++) {
                    for (int h = 0; h < height; h++) {
                        for (int w = 0; w < width; w++) {
                            int in_idx =
                                b * channels * height * width + c * height * width + h * width + w;
                            int out_idx;

                            if (rotation == 1) {
                                out_idx = b * channels * height * width + c * height * width +
                                          w * height + (height - 1 - h);
                            } else if (rotation == 2) {
                                out_idx = b * channels * height * width + c * height * width +
                                          (height - 1 - h) * width + (width - 1 - w);
                            } else {
                                out_idx = b * channels * height * width + c * height * width +
                                          (width - 1 - w) * height + h;
                            }

                            out_data[out_idx] = in_data[in_idx];
                        }
                    }
                }
            }
        }
    } else {
        for (int b = 0; b < batch; b++) {
            for (int c = 0; c < channels; c++) {
                for (int out_h = 0; out_h < height; out_h++) {
                    for (int out_w = 0; out_w < width; out_w++) {
                        float x = (float)out_w - center_x;
                        float y = (float)out_h - center_y;

                        float in_x = x * cos_a + y * sin_a + center_x;
                        float in_y = -x * sin_a + y * cos_a + center_y;

                        int x0 = (int)floorf(in_x);
                        int y0 = (int)floorf(in_y);
                        int x1 = x0 + 1;
                        int y1 = y0 + 1;

                        float dx = in_x - (float)x0;
                        float dy = in_y - (float)y0;

                        x0 = (x0 < 0) ? 0 : (x0 >= width ? width - 1 : x0);
                        y0 = (y0 < 0) ? 0 : (y0 >= height ? height - 1 : y0);
                        x1 = (x1 < 0) ? 0 : (x1 >= width ? width - 1 : x1);
                        y1 = (y1 < 0) ? 0 : (y1 >= height ? height - 1 : y1);

                        int idx00 =
                            b * channels * height * width + c * height * width + y0 * width + x0;
                        int idx01 =
                            b * channels * height * width + c * height * width + y0 * width + x1;
                        int idx10 =
                            b * channels * height * width + c * height * width + y1 * width + x0;
                        int idx11 =
                            b * channels * height * width + c * height * width + y1 * width + x1;

                        float val = in_data[idx00] * (1.0f - dx) * (1.0f - dy) +
                                    in_data[idx01] * dx * (1.0f - dy) +
                                    in_data[idx10] * (1.0f - dx) * dy + in_data[idx11] * dx * dy;

                        int out_idx = b * channels * height * width + c * height * width +
                                      out_h * width + out_w;
                        out_data[out_idx] = val;
                    }
                }
            }
        }
    }

    return output;
}

/**
 * Apply random brightness/contrast scaling, plus saturation and hue shifts via an
 * RGB<->HSV round trip, to a 4D NCHW batch; output is clamped to [0,1].
 * @param input (Tensor*)
 * @param brightness (float)
 * @param contrast (float)
 * @param saturation (float)
 * @param hue (float)
 * @return (Tensor*)
 */
Tensor* augment_color_jitter(Tensor* input, float brightness, float contrast, float saturation,
                             float hue) {
    if (!input || input->ndim != 4) {
        LOG_ERROR("Color jitter requires 4D tensor [batch, channels, height, width]");
        return NULL;
    }

    if (input->shape[1] < 1) {
        LOG_ERROR("Color jitter requires at least one channel");
        return NULL;
    }
    float bright_factor   = 1.0f + (rand_float() * 2.0f - 1.0f) * brightness;
    float contrast_factor = 1.0f + (rand_float() * 2.0f - 1.0f) * contrast;
    float sat_factor      = 1.0f + (rand_float() * 2.0f - 1.0f) * saturation;
    float hue_factor      = (rand_float() * 2.0f - 1.0f) * hue;

    float *in_data, *out_data;
    Tensor* output = aug_alloc_like(input, &in_data, &out_data);
    if (!output)
        return NULL;

    int batch    = input->shape[0];
    int channels = input->shape[1];
    int height   = input->shape[2];
    int width    = input->shape[3];
    memcpy(out_data, in_data, input->numel * sizeof(float));

    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                float r =
                    in_data[b * channels * height * width + 0 * height * width + h * width + w];
                float g     = channels > 1 ? in_data[b * channels * height * width +
                                                 1 * height * width + h * width + w]
                                           : r;
                float b_val = channels > 2 ? in_data[b * channels * height * width +
                                                     2 * height * width + h * width + w]
                                           : r;

                r *= bright_factor;
                g *= bright_factor;
                b_val *= bright_factor;

                r     = (r - 0.5f) * contrast_factor + 0.5f;
                g     = (g - 0.5f) * contrast_factor + 0.5f;
                b_val = (b_val - 0.5f) * contrast_factor + 0.5f;

                if (channels >= 3 &&
                    (fabsf(sat_factor - 1.0f) > 1e-6f || fabsf(hue_factor) > 1e-6f)) {
                    float max_val = r > g ? (r > b_val ? r : b_val) : (g > b_val ? g : b_val);
                    float min_val = r < g ? (r < b_val ? r : b_val) : (g < b_val ? g : b_val);
                    float delta   = max_val - min_val;

                    float v     = max_val;
                    float s_val = (max_val > 0.0f) ? delta / max_val : 0.0f;
                    float h_val = 0.0f;

                    if (delta > 0.0f) {
                        if (fabsf(max_val - r) < 1e-6f) {
                            h_val = 60.0f * (((g - b_val) / delta));
                        } else if (fabsf(max_val - g) < 1e-6f) {
                            h_val = 60.0f * (((b_val - r) / delta) + 2.0f);
                        } else {
                            h_val = 60.0f * (((r - g) / delta) + 4.0f);
                        }
                        if (h_val < 0.0f)
                            h_val += 360.0f;
                    }

                    s_val *= sat_factor;
                    if (s_val > 1.0f)
                        s_val = 1.0f;
                    if (s_val < 0.0f)
                        s_val = 0.0f;

                    h_val += hue_factor * 360.0f;
                    while (h_val < 0.0f)
                        h_val += 360.0f;
                    while (h_val >= 360.0f)
                        h_val -= 360.0f;

                    float c = v * s_val;
                    float x = c * (1.0f - fabsf(fmodf(h_val / 60.0f, 2.0f) - 1.0f));
                    float m = v - c;

                    if (h_val < 60.0f) {
                        r     = c + m;
                        g     = x + m;
                        b_val = m;
                    } else if (h_val < 120.0f) {
                        r     = x + m;
                        g     = c + m;
                        b_val = m;
                    } else if (h_val < 180.0f) {
                        r     = m;
                        g     = c + m;
                        b_val = x + m;
                    } else if (h_val < 240.0f) {
                        r     = m;
                        g     = x + m;
                        b_val = c + m;
                    } else if (h_val < 300.0f) {
                        r     = x + m;
                        g     = m;
                        b_val = c + m;
                    } else {
                        r     = c + m;
                        g     = m;
                        b_val = x + m;
                    }
                }

                r     = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
                g     = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
                b_val = b_val < 0.0f ? 0.0f : (b_val > 1.0f ? 1.0f : b_val);

                out_data[b * channels * height * width + 0 * height * width + h * width + w] = r;
                if (channels > 1) {
                    out_data[b * channels * height * width + 1 * height * width + h * width + w] =
                        g;
                }
                if (channels > 2) {
                    out_data[b * channels * height * width + 2 * height * width + h * width + w] =
                        b_val;
                }
            }
        }
    }

    return output;
}

/**
 * Per-channel normalize (x - mean) / std; zero std is treated as 1 to avoid div-by-zero.
 * @param input (Tensor*)
 * @param mean (float*)
 * @param std (float*)
 * @param num_channels (int)
 * @return (Tensor*)
 */
Tensor* augment_normalize(Tensor* input, float* mean, float* std, int num_channels) {
    if (!input || !mean || !std || input->ndim != 4) {
        LOG_ERROR("Normalize requires 4D tensor and valid mean/std arrays");
        return NULL;
    }

    int batch    = input->shape[0];
    int channels = input->shape[1];
    int height   = input->shape[2];
    int width    = input->shape[3];

    if (channels != num_channels) {
        LOG_ERROR("Number of channels doesn't match mean/std arrays");
        return NULL;
    }

    float *in_data, *out_data;
    Tensor* output = aug_alloc_like(input, &in_data, &out_data);
    if (!output)
        return NULL;

    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            float m = mean[c];
            float s = std[c];
            if (fabsf(s) < 1e-6f)
                s = 1.0f;

            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    int idx = b * channels * height * width + c * height * width + h * width + w;
                    out_data[idx] = (in_data[idx] - m) / s;
                }
            }
        }
    }

    return output;
}

/**
 * Run every enabled transform in the config in sequence, freeing intermediates but
 * never the caller's `input`. Returns the final tensor (may be `input` if none ran).
 * @param input (Tensor*)
 * @param config (AugmentationConfig*)
 * @return (Tensor*)
 */
Tensor* augment_apply(Tensor* input, AugmentationConfig* config) {
    if (!input || !config)
        return NULL;

    Tensor* output = input;

    if (config->random_crop) {
        Tensor* cropped = augment_random_crop(output, config->crop_size[0], config->crop_size[1]);
        if (cropped && cropped != output) {
            if (output != input)
                tensor_free(output);
            output = cropped;
        }
    }

    if (config->random_horizontal_flip) {
        Tensor* flipped = augment_random_horizontal_flip(output, config->horizontal_flip_prob);
        if (flipped && flipped != output) {
            if (output != input)
                tensor_free(output);
            output = flipped;
        }
    }

    if (config->random_vertical_flip) {
        Tensor* flipped = augment_random_vertical_flip(output, config->vertical_flip_prob);
        if (flipped && flipped != output) {
            if (output != input)
                tensor_free(output);
            output = flipped;
        }
    }

    if (config->random_rotation) {
        Tensor* rotated =
            augment_random_rotation(output, config->rotation_angle_min, config->rotation_angle_max);
        if (rotated && rotated != output) {
            if (output != input)
                tensor_free(output);
            output = rotated;
        }
    }

    if (config->color_jitter) {
        Tensor* jittered = augment_color_jitter(output, config->brightness, config->contrast,
                                                config->saturation, config->hue);
        if (jittered && jittered != output) {
            if (output != input)
                tensor_free(output);
            output = jittered;
        }
    }

    if (config->normalize && config->mean && config->std) {
        Tensor* normalized =
            augment_normalize(output, config->mean, config->std, config->num_channels);
        if (normalized && normalized != output) {
            if (output != input)
                tensor_free(output);
            output = normalized;
        }
    }

    return output;
}

/** Shapes-match check for two tensors.
 * @param a (const Tensor*)
 * @param b (const Tensor*)
 * @return (bool) */
static bool same_shape(const Tensor* a, const Tensor* b) {
    if (a->ndim != b->ndim)
        return false;
    for (int i = 0; i < a->ndim; i++)
        if (a->shape[i] != b->shape[i])
            return false;
    return true;
}

/**
 * Zero a random size x size square in each image of an NCHW batch; returns a new tensor.
 * @param input (Tensor*)
 * @param size (int)
 * @return (Tensor*)
 */
Tensor* augment_cutout(Tensor* input, int size) {
    if (!input || input->ndim != 4 || size <= 0) {
        LOG_ERROR("Cutout requires a 4D tensor [batch, channels, height, width] and size > 0");
        return NULL;
    }
    int batch = input->shape[0], channels = input->shape[1];
    int height = input->shape[2], width = input->shape[3];

    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(input->shape, 4, &config);
    if (!output)
        return NULL;
    float* in_data  = (float*)tensor_data_ptr(input);
    float* out_data = (float*)tensor_data_ptr(output);
    if (!in_data || !out_data) {
        tensor_free(output);
        return NULL;
    }
    memcpy(out_data, in_data, input->numel * sizeof(float));

    for (int b = 0; b < batch; b++) {
        int cy = (int)(rand_float() * (float)height);
        int cx = (int)(rand_float() * (float)width);
        int y0 = cy - size / 2, x0 = cx - size / 2;
        int y1 = y0 + size, x1 = x0 + size;
        if (y0 < 0)
            y0 = 0;
        if (x0 < 0)
            x0 = 0;
        if (y1 > height)
            y1 = height;
        if (x1 > width)
            x1 = width;
        for (int c = 0; c < channels; c++)
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++)
                    out_data[((b * channels + c) * height + y) * width + x] = 0.0f;
    }
    return output;
}

/**
 * Mixup: element-wise convex blend out = lambda*a + (1-lambda)*b of two equally-shaped
 * batches. The caller mixes the labels with the same lambda. Returns a new tensor.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param lambda (float)
 * @return (Tensor*)
 */
Tensor* augment_mixup(Tensor* a, Tensor* b, float lambda) {
    if (!a || !b || !same_shape(a, b)) {
        LOG_ERROR("Mixup requires two tensors of identical shape");
        return NULL;
    }
    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(a->shape, a->ndim, &config);
    if (!output)
        return NULL;
    float* ad = (float*)tensor_data_ptr(a);
    float* bd = (float*)tensor_data_ptr(b);
    float* od = (float*)tensor_data_ptr(output);
    if (!ad || !bd || !od) {
        tensor_free(output);
        return NULL;
    }
    for (size_t i = 0; i < a->numel; i++)
        od[i] = lambda * ad[i] + (1.0f - lambda) * bd[i];
    return output;
}

/**
 * CutMix: paste a box from `b` over a copy of `a` (both NCHW, same shape); returns a new tensor.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param top (int)
 * @param left (int)
 * @param box_h (int)
 * @param box_w (int)
 * @return (Tensor*)
 */
Tensor* augment_cutmix(Tensor* a, Tensor* b, int top, int left, int box_h, int box_w) {
    if (!a || !b || a->ndim != 4 || !same_shape(a, b)) {
        LOG_ERROR("CutMix requires two identically-shaped 4D tensors");
        return NULL;
    }
    int batch = a->shape[0], channels = a->shape[1];
    int height = a->shape[2], width = a->shape[3];

    TensorConfig config = {
        .dtype = a->dtype, .device = a->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(a->shape, 4, &config);
    if (!output)
        return NULL;
    float* ad = (float*)tensor_data_ptr(a);
    float* bd = (float*)tensor_data_ptr(b);
    float* od = (float*)tensor_data_ptr(output);
    if (!ad || !bd || !od) {
        tensor_free(output);
        return NULL;
    }
    memcpy(od, ad, a->numel * sizeof(float));

    int y0 = top < 0 ? 0 : top, x0 = left < 0 ? 0 : left;
    int y1 = top + box_h, x1 = left + box_w;
    if (y1 > height)
        y1 = height;
    if (x1 > width)
        x1 = width;
    for (int bi = 0; bi < batch; bi++)
        for (int c = 0; c < channels; c++)
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    size_t idx = ((size_t)(bi * channels + c) * height + y) * width + x;
                    od[idx]    = bd[idx];
                }
    return output;
}
