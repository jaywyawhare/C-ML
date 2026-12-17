#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "tensor/tensor_manipulation.h"
#include "ops/ir/internal.h"
#include "nn/layers.h"
#include "optim.h"
#include "nn.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "core/serialization.h"
#include "core/npy_io.h"
#include "cml.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"
#include "datasets/datasets.h"
#include "core/dataset.h"
#include "datasets/loaders.h"
#include "backend/device.h"
#include <sys/stat.h>
#include <unistd.h>

static const TensorConfig cpu_f32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

#define APPROX(a, b) (fabsf((a) - (b)) < 1e-4f)

static int test_unfold_1d(void) {
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    int shape[]  = {5};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_unfold(t, 3, 1);
    tensor_ensure_executed(out);
    if (out->ndim != 2)
        return 0;
    if (out->shape[0] != 3 || out->shape[1] != 3)
        return 0;
    float* d = out->data;
    if (!APPROX(d[0], 1.0f))
        return 0;
    if (!APPROX(d[1], 2.0f))
        return 0;
    if (!APPROX(d[2], 3.0f))
        return 0;
    if (!APPROX(d[3], 2.0f))
        return 0;
    if (!APPROX(d[4], 3.0f))
        return 0;
    if (!APPROX(d[5], 4.0f))
        return 0;
    if (!APPROX(d[6], 3.0f))
        return 0;
    if (!APPROX(d[7], 4.0f))
        return 0;
    if (!APPROX(d[8], 5.0f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_unfold_stride(void) {
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    int shape[]  = {6};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_unfold(t, 2, 2);
    tensor_ensure_executed(out);
    if (out->ndim != 2)
        return 0;
    if (out->shape[0] != 3 || out->shape[1] != 2)
        return 0;
    float* d = out->data;
    if (!APPROX(d[0], 1.0f))
        return 0;
    if (!APPROX(d[1], 2.0f))
        return 0;
    if (!APPROX(d[2], 3.0f))
        return 0;
    if (!APPROX(d[3], 4.0f))
        return 0;
    if (!APPROX(d[4], 5.0f))
        return 0;
    if (!APPROX(d[5], 6.0f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_var_mean(void) {
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    int shape[]  = {2, 3};
    Tensor* t    = tensor_from_data(data, shape, 2, &cpu_f32);
    Tensor *out_var, *out_mean;
    int dims[]          = {1};
    ReduceParams params = {.dims = dims, .num_dims = 1, .keepdim = false};
    uop_var_mean(t, &params, &out_var, &out_mean);
    tensor_ensure_executed(out_var);
    tensor_ensure_executed(out_mean);
    float* mv = out_mean->data;
    float* vv = out_var->data;
    if (!APPROX(mv[0], 2.0f))
        return 0;
    if (!APPROX(mv[1], 5.0f))
        return 0;
    if (!APPROX(vv[0], 2.0f / 3.0f))
        return 0;
    if (!APPROX(vv[1], 2.0f / 3.0f))
        return 0;
    tensor_free(t);
    tensor_free(out_var);
    tensor_free(out_mean);
    return 1;
}

static int test_std_mean(void) {
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    int shape[]  = {2, 3};
    Tensor* t    = tensor_from_data(data, shape, 2, &cpu_f32);
    Tensor *out_std, *out_mean;
    int dims[]          = {1};
    ReduceParams params = {.dims = dims, .num_dims = 1, .keepdim = false};
    uop_std_mean(t, &params, &out_std, &out_mean);
    tensor_ensure_executed(out_std);
    tensor_ensure_executed(out_mean);
    float* ms = out_mean->data;
    float* ss = out_std->data;
    if (!APPROX(ms[0], 2.0f))
        return 0;
    if (!APPROX(ms[1], 5.0f))
        return 0;
    if (!APPROX(ss[0], sqrtf(2.0f / 3.0f)))
        return 0;
    if (!APPROX(ss[1], sqrtf(2.0f / 3.0f)))
        return 0;
    tensor_free(t);
    tensor_free(out_std);
    tensor_free(out_mean);
    return 1;
}

static int test_conv_transpose1d(void) {
    ConvTranspose1d* layer =
        nn_conv_transpose1d(1, 1, 3, 1, 0, 0, false, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Tensor* w = layer->weight->tensor;
    tensor_ensure_executed(w);
    for (size_t i = 0; i < w->numel; i++)
        tensor_set_float(w, i, 1.0f);
    float input_data[] = {1.0f, 2.0f, 3.0f};
    int input_shape[]  = {1, 1, 3};
    Tensor* input      = tensor_from_data(input_data, input_shape, 3, &cpu_f32);
    Tensor* output     = module_forward((Module*)layer, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)layer);
        return 0;
    }
    tensor_ensure_executed(output);
    if (output->shape[2] != 5) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)layer);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)layer);
    return 1;
}

static int test_batchnorm3d(void) {
    BatchNorm3d* layer = nn_batchnorm3d(2, 1e-5f, 0.1f, true, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    module_set_training((Module*)layer, true);
    int input_shape[] = {1, 2, 2, 2, 2};
    Tensor* input     = tensor_ones(input_shape, 5, &cpu_f32);
    for (size_t i = 8; i < 16; i++)
        tensor_set_float(input, i, 2.0f);
    Tensor* output = module_forward((Module*)layer, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)layer);
        return 0;
    }
    tensor_ensure_executed(output);
    float v = tensor_get_float(output, 0);
    if (fabsf(v) > 0.1f) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)layer);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)layer);
    return 1;
}

static int test_layernorm2d(void) {
    LayerNorm2d* layer = nn_layernorm2d(3, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    int input_shape[] = {1, 3, 2, 2};
    Tensor* input     = tensor_ones(input_shape, 4, &cpu_f32);
    Tensor* output    = module_forward((Module*)layer, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)layer);
        return 0;
    }
    tensor_ensure_executed(output);
    float v = tensor_get_float(output, 0);
    if (fabsf(v) > 0.1f) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)layer);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)layer);
    return 1;
}

/** LayerNorm2d normalizes over channels per pixel, not over the whole C*H*W volume. @return int */
static int test_layernorm2d_channelwise(void) {
    LayerNorm2d* layer = nn_layernorm2d(2, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU);
    float data[]       = {0.0f, 10.0f, 2.0f, 30.0f};
    int shape[]        = {1, 2, 1, 2};
    Tensor* input      = layer ? tensor_from_data(data, shape, 4, &cpu_f32) : NULL;
    Tensor* output     = input ? module_forward((Module*)layer, input) : NULL;
    int ok             = output && tensor_ensure_executed(output) == 0;
    float want[]       = {-1.0f, -1.0f, 1.0f, 1.0f};
    for (int i = 0; ok && i < 4; i++)
        ok = fabsf(tensor_get_float(output, i) - want[i]) < 1e-3f;
    tensor_free(output);
    tensor_free(input);
    module_free((Module*)layer);
    return ok;
}

static int test_dtype_int16(void) {
    TensorConfig cfg = {
        .dtype = DTYPE_INT16, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[] = {4};
    Tensor* t   = tensor_ones(shape, 1, &cfg);
    if (!t)
        return 0;
    if (cml_dtype_size(DTYPE_INT16) != 2)
        return 0;
    tensor_set_float(t, 0, 42.0f);
    float v = tensor_get_float(t, 0);
    if (!APPROX(v, 42.0f))
        return 0;
    float v1 = tensor_get_float(t, 1);
    if (!APPROX(v1, 1.0f))
        return 0;
    tensor_free(t);
    return 1;
}

static int test_dtype_uint16(void) {
    TensorConfig cfg = {
        .dtype = DTYPE_UINT16, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[] = {4};
    Tensor* t   = tensor_full(shape, 1, &cfg, 100.0f);
    if (!t)
        return 0;
    float v = tensor_get_float(t, 0);
    if (!APPROX(v, 100.0f))
        return 0;
    tensor_free(t);
    return 1;
}

static int test_dtype_uint32(void) {
    TensorConfig cfg = {
        .dtype = DTYPE_UINT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[] = {3};
    Tensor* t   = tensor_ones(shape, 1, &cfg);
    if (!t)
        return 0;
    if (cml_dtype_size(DTYPE_UINT32) != 4)
        return 0;
    tensor_set_float(t, 0, 999.0f);
    float v = tensor_get_float(t, 0);
    if (!APPROX(v, 999.0f))
        return 0;
    tensor_free(t);
    return 1;
}

static int test_dtype_uint64(void) {
    TensorConfig cfg = {
        .dtype = DTYPE_UINT64, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[] = {2};
    Tensor* t   = tensor_full(shape, 1, &cfg, 12345.0f);
    if (!t)
        return 0;
    if (cml_dtype_size(DTYPE_UINT64) != 8)
        return 0;
    float v = tensor_get_float(t, 0);
    if (!APPROX(v, 12345.0f))
        return 0;
    tensor_free(t);
    return 1;
}

static int test_muon_optimizer(void) {
    int shape[]           = {2, 3};
    Tensor* weight        = tensor_ones(shape, 2, &cpu_f32);
    weight->requires_grad = true;
    weight->grad          = tensor_ones(shape, 2, &cpu_f32);

    Parameter* param = (Parameter*)cml_malloc(sizeof(Parameter));
    if (!param) {
        tensor_free(weight);
        return 0;
    }
    param->tensor        = weight;
    param->name          = cml_strdup("test_weight");
    param->requires_grad = true;

    Parameter* params[] = {param};
    Optimizer* opt      = optim_muon(params, 1, 0.02f, 0.95f, 0.0f, true);
    if (!opt) {
        cml_free(param->name);
        cml_free(param);
        tensor_free(weight);
        return 0;
    }

    optimizer_step(opt);

    tensor_ensure_executed(weight);
    float v     = tensor_get_float(weight, 0);
    int changed = !APPROX(v, 1.0f);

    optimizer_free(opt);
    if (weight->grad) {
        Tensor* g    = weight->grad;
        weight->grad = NULL;
        tensor_free(g);
    }
    tensor_free(weight);
    cml_free(param->name);
    cml_free(param);
    return changed;
}

/**
 * Muon equalizes a gradient's singular values and leaves the gradient itself untouched.
 * @return int - 1 on pass
 */
static int test_muon_orthogonalizes(void) {
    int shape[]           = {2, 2};
    float gd[4]           = {3.0f, 0.0f, 0.0f, 0.5f};
    Tensor* weight        = tensor_zeros(shape, 2, &cpu_f32);
    weight->requires_grad = true;
    weight->grad          = tensor_from_data(gd, shape, 2, &cpu_f32);
    Parameter param       = {.tensor = weight, .name = "w", .requires_grad = true};
    Parameter* params[]   = {&param};
    Optimizer* opt        = optim_muon(params, 1, 1.0f, 0.0f, 0.0f, false);
    int ok                = opt != NULL;
    if (ok)
        optimizer_step(opt);
    float d0 = -tensor_get_float(weight, 0), d1 = -tensor_get_float(weight, 3);
    ok = ok && d0 > 0.5f && d0 < 1.5f && d1 > 0.5f && d1 < 1.5f &&
         fabsf(tensor_get_float(weight, 1)) < 1e-4f &&
         APPROX(tensor_get_float(weight->grad, 0), 3.0f) &&
         APPROX(tensor_get_float(weight->grad, 3), 0.5f);
    optimizer_free(opt);
    Tensor* g    = weight->grad;
    weight->grad = NULL;
    tensor_free(g);
    tensor_free(weight);
    return ok;
}

/**
 * Global grad-norm clipping applies to every optimizer, not only Adam.
 * @return int - 1 on pass
 */
static int test_grad_clip_all_optimizers(void) {
    int shape[]           = {2};
    float gd[2]           = {6.0f, 8.0f};
    Tensor* weight        = tensor_zeros(shape, 1, &cpu_f32);
    weight->requires_grad = true;
    weight->grad          = tensor_from_data(gd, shape, 1, &cpu_f32);
    Parameter param       = {.tensor = weight, .name = "w", .requires_grad = true};
    Parameter* params[]   = {&param};
    Optimizer* opt        = optim_sgd(params, 1, 1.0f, 0.0f, 0.0f);
    int ok                = opt != NULL;
    if (ok) {
        optimizer_set_grad_clip_norm(opt, 1.0f);
        optimizer_step(opt);
    }
    ok = ok && APPROX(tensor_get_float(weight, 0), -0.6f) &&
         APPROX(tensor_get_float(weight, 1), -0.8f);
    optimizer_free(opt);
    Tensor* g    = weight->grad;
    weight->grad = NULL;
    tensor_free(g);
    tensor_free(weight);
    return ok;
}

static int test_tensor_cast(void) {
    float data[]  = {1.5f, 2.7f, 3.1f, 4.9f};
    int shape[]   = {4};
    Tensor* t     = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* t_int = tensor_cast(t, DTYPE_INT32);
    if (!t_int) {
        tensor_free(t);
        return 0;
    }
    if (t_int->dtype != DTYPE_INT32) {
        tensor_free(t);
        tensor_free(t_int);
        return 0;
    }
    float v = tensor_get_float(t_int, 0);
    if (!APPROX(v, 1.0f)) {
        tensor_free(t);
        tensor_free(t_int);
        return 0;
    }
    v = tensor_get_float(t_int, 3);
    if (!APPROX(v, 4.0f)) {
        tensor_free(t);
        tensor_free(t_int);
        return 0;
    }
    tensor_free(t);
    tensor_free(t_int);
    return 1;
}

static int test_tensor_contiguous(void) {
    int shape[] = {2, 3};
    Tensor* t   = tensor_ones(shape, 2, &cpu_f32);
    if (!t)
        return 0;
    Tensor* c = tensor_contiguous(t);
    if (!c) {
        tensor_free(t);
        return 0;
    }
    if (!c->is_contiguous) {
        tensor_free(t);
        tensor_free(c);
        return 0;
    }
    float v = tensor_get_float(c, 0);
    if (!APPROX(v, 1.0f)) {
        tensor_free(t);
        tensor_free(c);
        return 0;
    }
    tensor_free(t);
    tensor_free(c);
    return 1;
}

static int test_tensor_from_blob(void) {
    float data[] = {10.0f, 20.0f, 30.0f};
    int shape[]  = {3};
    Tensor* t    = tensor_from_blob(data, shape, 1, &cpu_f32);
    if (!t)
        return 0;
    if (t->owns_data) {
        tensor_free(t);
        return 0;
    }
    float v = tensor_get_float(t, 1);
    if (!APPROX(v, 20.0f)) {
        tensor_free(t);
        return 0;
    }
    tensor_free(t);
    if (!APPROX(data[2], 30.0f))
        return 0;
    return 1;
}

static int test_randperm(void) {
    Tensor* t = tensor_randperm(5, &cpu_f32);
    if (!t)
        return 0;
    if (t->numel != 5) {
        tensor_free(t);
        return 0;
    }
    int found[5] = {0};
    for (int i = 0; i < 5; i++) {
        int v = (int)tensor_get_float(t, i);
        if (v < 0 || v >= 5) {
            tensor_free(t);
            return 0;
        }
        found[v] = 1;
    }
    for (int i = 0; i < 5; i++) {
        if (!found[i]) {
            tensor_free(t);
            return 0;
        }
    }
    tensor_free(t);
    return 1;
}

static int test_tensor_dot(void) {
    float a_data[] = {1.0f, 2.0f, 3.0f};
    float b_data[] = {4.0f, 5.0f, 6.0f};
    int shape[]    = {3};
    Tensor* a      = tensor_from_data(a_data, shape, 1, &cpu_f32);
    Tensor* b      = tensor_from_data(b_data, shape, 1, &cpu_f32);
    Tensor* result = tensor_dot(a, b);
    if (!result) {
        tensor_free(a);
        tensor_free(b);
        return 0;
    }
    tensor_ensure_executed(result);
    float v = tensor_get_float(result, 0);
    if (!APPROX(v, 32.0f)) {
        tensor_free(a);
        tensor_free(b);
        tensor_free(result);
        return 0;
    }
    tensor_free(a);
    tensor_free(b);
    tensor_free(result);
    return 1;
}

static int test_interpolate_nearest(void) {
    float data[]   = {1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]    = {1, 1, 2, 2};
    Tensor* t      = tensor_from_data(data, shape, 4, &cpu_f32);
    int out_size[] = {4, 4};
    Tensor* out    = cml_interpolate(t, out_size, 2, INTERP_NEAREST);
    if (!out) {
        tensor_free(t);
        return 0;
    }
    if (out->shape[2] != 4 || out->shape[3] != 4) {
        tensor_free(t);
        tensor_free(out);
        return 0;
    }
    int ok = APPROX(tensor_get_float(out, 0), 1.0f) && APPROX(tensor_get_float(out, 6), 2.0f) &&
             APPROX(tensor_get_float(out, 9), 3.0f) && APPROX(tensor_get_float(out, 15), 4.0f);
    tensor_free(t);
    tensor_free(out);
    return ok;
}

/** @brief cml_interpolate bilinear aligns corners: 2x2 -> 3x3 puts the means between corners. */
static int test_interpolate_bilinear_corners(void) {
    float data[]   = {1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]    = {1, 1, 2, 2};
    Tensor* t      = tensor_from_data(data, shape, 4, &cpu_f32);
    int out_size[] = {3, 3};
    Tensor* out    = cml_interpolate(t, out_size, 2, INTERP_BILINEAR);
    float want[9]  = {1.0f, 1.5f, 2.0f, 2.0f, 2.5f, 3.0f, 3.0f, 3.5f, 4.0f};
    int ok         = out && out->shape[2] == 3 && out->shape[3] == 3;
    for (int i = 0; ok && i < 9; i++)
        ok = APPROX(tensor_get_float(out, i), want[i]);
    tensor_free(out);
    tensor_free(t);
    return ok;
}

static int test_maxpool1d(void) {
    MaxPool1d* pool = nn_maxpool1d(3, 1, 0, 1, false);
    if (!pool)
        return 0;
    float data[]   = {1.0f, 3.0f, 2.0f, 5.0f, 4.0f};
    int shape[]    = {1, 1, 5};
    Tensor* input  = tensor_from_data(data, shape, 3, &cpu_f32);
    Tensor* output = module_forward((Module*)pool, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)pool);
        return 0;
    }
    tensor_ensure_executed(output);
    if (output->shape[2] != 3) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    float* o = output->data;
    if (!APPROX(o[0], 3.0f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    if (!APPROX(o[1], 5.0f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    if (!APPROX(o[2], 5.0f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)pool);
    return 1;
}

static int test_avgpool1d(void) {
    AvgPool1d* pool = nn_avgpool1d(2, 2, 0, false, false);
    if (!pool)
        return 0;
    float data[]   = {1.0f, 3.0f, 5.0f, 7.0f};
    int shape[]    = {1, 1, 4};
    Tensor* input  = tensor_from_data(data, shape, 3, &cpu_f32);
    Tensor* output = module_forward((Module*)pool, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)pool);
        return 0;
    }
    tensor_ensure_executed(output);
    if (output->shape[2] != 2) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    float* o = output->data;
    if (!APPROX(o[0], 2.0f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    if (!APPROX(o[1], 6.0f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)pool);
    return 1;
}

static int test_adaptive_avgpool2d(void) {
    AdaptiveAvgPool2d* pool = nn_adaptive_avgpool2d(1, 1);
    if (!pool)
        return 0;
    float data[]   = {1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]    = {1, 1, 2, 2};
    Tensor* input  = tensor_from_data(data, shape, 4, &cpu_f32);
    Tensor* output = module_forward((Module*)pool, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)pool);
        return 0;
    }
    tensor_ensure_executed(output);
    if (output->shape[2] != 1 || output->shape[3] != 1) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    float v = tensor_get_float(output, 0);
    if (!APPROX(v, 2.5f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)pool);
    return 1;
}

static int test_adaptive_avgpool1d(void) {
    AdaptiveAvgPool1d* pool = nn_adaptive_avgpool1d(2);
    if (!pool)
        return 0;
    float data[]   = {1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]    = {1, 1, 4};
    Tensor* input  = tensor_from_data(data, shape, 3, &cpu_f32);
    Tensor* output = module_forward((Module*)pool, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)pool);
        return 0;
    }
    tensor_ensure_executed(output);
    if (output->shape[2] != 2) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    float* o = output->data;
    if (!APPROX(o[0], 1.5f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    if (!APPROX(o[1], 3.5f)) {
        tensor_free(input);
        tensor_free(output);
        module_free((Module*)pool);
        return 0;
    }
    tensor_free(input);
    tensor_free(output);
    module_free((Module*)pool);
    return 1;
}

static int test_nadam_optimizer(void) {
    int shape[]           = {2, 3};
    Tensor* weight        = tensor_ones(shape, 2, &cpu_f32);
    weight->requires_grad = true;
    weight->grad          = tensor_ones(shape, 2, &cpu_f32);

    Parameter* param = (Parameter*)cml_malloc(sizeof(Parameter));
    if (!param) {
        tensor_free(weight);
        return 0;
    }
    param->tensor        = weight;
    param->name          = cml_strdup("w");
    param->requires_grad = true;

    Parameter* params[] = {param};
    Optimizer* opt      = optim_nadam(params, 1, 0.01f, 0.0f, 0.9f, 0.999f, 1e-8f);
    if (!opt) {
        cml_free(param->name);
        cml_free(param);
        tensor_free(weight);
        return 0;
    }

    optimizer_step(opt);
    tensor_ensure_executed(weight);
    float v     = tensor_get_float(weight, 0);
    int changed = !APPROX(v, 1.0f);

    optimizer_free(opt);
    if (weight->grad) {
        Tensor* g    = weight->grad;
        weight->grad = NULL;
        tensor_free(g);
    }
    tensor_free(weight);
    cml_free(param->name);
    cml_free(param);
    return changed;
}

static int test_adamax_optimizer(void) {
    int shape[]           = {2, 3};
    Tensor* weight        = tensor_ones(shape, 2, &cpu_f32);
    weight->requires_grad = true;
    weight->grad          = tensor_ones(shape, 2, &cpu_f32);

    Parameter* param = (Parameter*)cml_malloc(sizeof(Parameter));
    if (!param) {
        tensor_free(weight);
        return 0;
    }
    param->tensor        = weight;
    param->name          = cml_strdup("w");
    param->requires_grad = true;

    Parameter* params[] = {param};
    Optimizer* opt      = optim_adamax(params, 1, 0.002f, 0.0f, 0.9f, 0.999f, 1e-8f);
    if (!opt) {
        cml_free(param->name);
        cml_free(param);
        tensor_free(weight);
        return 0;
    }

    optimizer_step(opt);
    tensor_ensure_executed(weight);
    float v     = tensor_get_float(weight, 0);
    int changed = !APPROX(v, 1.0f);

    optimizer_free(opt);
    if (weight->grad) {
        Tensor* g    = weight->grad;
        weight->grad = NULL;
        tensor_free(g);
    }
    tensor_free(weight);
    cml_free(param->name);
    cml_free(param);
    return changed;
}

static int test_maxpool3d(void) {
    int shape[]   = {1, 1, 4, 4, 4};
    Tensor* input = tensor_empty(shape, 5, &cpu_f32);
    tensor_ensure_executed(input);
    for (int i = 0; i < 64; i++)
        tensor_set_float(input, i, (float)i);

    MaxPool3d* pool = nn_maxpool3d(2, 2, 0, 1, false);
    Tensor* out     = module_forward((Module*)pool, input);
    if (!out) {
        module_free((Module*)pool);
        tensor_free(input);
        return 0;
    }
    tensor_ensure_executed(out);

    int ok = (out->ndim == 5 && out->shape[2] == 2 && out->shape[3] == 2 && out->shape[4] == 2);
    if (ok) {
        float v = tensor_get_float(out, 0);
        ok      = (v == 21.0f);
    }

    tensor_free(out);
    module_free((Module*)pool);
    tensor_free(input);
    return ok;
}

static int test_avgpool3d(void) {
    int shape[]   = {1, 1, 2, 2, 2};
    float data[]  = {1, 2, 3, 4, 5, 6, 7, 8};
    Tensor* input = tensor_from_data(data, shape, 5, &cpu_f32);
    tensor_ensure_executed(input);

    AvgPool3d* pool = nn_avgpool3d(2, 2, 0, false, true);
    Tensor* out     = module_forward((Module*)pool, input);
    if (!out) {
        module_free((Module*)pool);
        tensor_free(input);
        return 0;
    }
    tensor_ensure_executed(out);

    int ok = (out->shape[2] == 1 && out->shape[3] == 1 && out->shape[4] == 1);
    if (ok)
        ok = fabsf(tensor_get_float(out, 0) - 4.5f) < 0.01f;

    tensor_free(out);
    module_free((Module*)pool);
    tensor_free(input);
    return ok;
}

static int test_adaptive_maxpool2d(void) {
    int shape[]   = {1, 1, 4, 4};
    float data[]  = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    Tensor* input = tensor_from_data(data, shape, 4, &cpu_f32);
    tensor_ensure_executed(input);

    AdaptiveMaxPool2d* pool = nn_adaptive_maxpool2d(2, 2);
    Tensor* out             = module_forward((Module*)pool, input);
    if (!out) {
        module_free((Module*)pool);
        tensor_free(input);
        return 0;
    }
    tensor_ensure_executed(out);

    int ok = (out->shape[2] == 2 && out->shape[3] == 2);
    if (ok)
        ok = (tensor_get_float(out, 0) == 6.0f && tensor_get_float(out, 1) == 8.0f &&
              tensor_get_float(out, 2) == 14.0f && tensor_get_float(out, 3) == 16.0f);

    tensor_free(out);
    module_free((Module*)pool);
    tensor_free(input);
    return ok;
}

static int test_adaptive_maxpool1d(void) {
    int shape[]   = {1, 1, 4};
    float data[]  = {3, 1, 4, 2};
    Tensor* input = tensor_from_data(data, shape, 3, &cpu_f32);
    tensor_ensure_executed(input);

    AdaptiveMaxPool1d* pool = nn_adaptive_maxpool1d(2);
    Tensor* out             = module_forward((Module*)pool, input);
    if (!out) {
        module_free((Module*)pool);
        tensor_free(input);
        return 0;
    }
    tensor_ensure_executed(out);

    int ok = (out->shape[2] == 2);
    if (ok)
        ok = (tensor_get_float(out, 0) == 3.0f && tensor_get_float(out, 1) == 4.0f);

    tensor_free(out);
    module_free((Module*)pool);
    tensor_free(input);
    return ok;
}

static int test_scatter_reduce(void) {
    int shape[]       = {5};
    float self_data[] = {0, 0, 0, 0, 0};
    Tensor* self      = tensor_from_data(self_data, shape, 1, &cpu_f32);

    int idx_shape[]  = {4};
    float idx_data[] = {0, 1, 0, 2};
    Tensor* index    = tensor_from_data(idx_data, idx_shape, 1, &cpu_f32);

    float src_data[] = {1, 2, 3, 4};
    Tensor* src      = tensor_from_data(src_data, idx_shape, 1, &cpu_f32);

    tensor_ensure_executed(self);
    tensor_ensure_executed(index);
    tensor_ensure_executed(src);

    Tensor* out = tensor_scatter_reduce(self, 0, index, src, SCATTER_REDUCE_SUM);
    if (!out) {
        tensor_free(self);
        tensor_free(index);
        tensor_free(src);
        return 0;
    }
    tensor_ensure_executed(out);

    int ok = (fabsf(tensor_get_float(out, 0) - 4.0f) < 0.01f &&
              fabsf(tensor_get_float(out, 1) - 2.0f) < 0.01f &&
              fabsf(tensor_get_float(out, 2) - 4.0f) < 0.01f);

    tensor_free(out);
    tensor_free(self);
    tensor_free(index);
    tensor_free(src);
    return ok;
}

static int test_bitcast(void) {
    int shape[]  = {2};
    float data[] = {1.0f, 2.0f};
    Tensor* a    = tensor_from_data(data, shape, 1, &cpu_f32);
    tensor_ensure_executed(a);

    Tensor* out = tensor_bitcast(a, DTYPE_INT32);
    if (!out) {
        tensor_free(a);
        return 0;
    }
    tensor_ensure_executed(out);

    Tensor* back = tensor_bitcast(out, DTYPE_FLOAT32);
    if (!back) {
        tensor_free(out);
        tensor_free(a);
        return 0;
    }
    tensor_ensure_executed(back);

    int ok = (fabsf(tensor_get_float(back, 0) - 1.0f) < 0.001f &&
              fabsf(tensor_get_float(back, 1) - 2.0f) < 0.001f);

    tensor_free(back);
    tensor_free(out);
    tensor_free(a);
    return ok;
}

static int test_qr(void) {
    int shape[]  = {3, 2};
    float data[] = {1, 2, 3, 4, 5, 6};
    Tensor* a    = tensor_from_data(data, shape, 2, &cpu_f32);
    tensor_ensure_executed(a);

    QRResult qr = tensor_qr(a);
    if (!qr.Q || !qr.R) {
        tensor_free(a);
        return 0;
    }
    tensor_ensure_executed(qr.Q);
    tensor_ensure_executed(qr.R);

    int ok =
        (qr.Q->shape[0] == 3 && qr.Q->shape[1] == 2 && qr.R->shape[0] == 2 && qr.R->shape[1] == 2);

    if (ok) {
        float qtq00 = 0, qtq01 = 0, qtq11 = 0;
        for (int i = 0; i < 3; i++) {
            float q0 = tensor_get_float(qr.Q, i * 2 + 0);
            float q1 = tensor_get_float(qr.Q, i * 2 + 1);
            qtq00 += q0 * q0;
            qtq01 += q0 * q1;
            qtq11 += q1 * q1;
        }
        ok = (fabsf(qtq00 - 1.0f) < 0.01f && fabsf(qtq11 - 1.0f) < 0.01f && fabsf(qtq01) < 0.01f);
    }

    if (ok) {
        float r10 = tensor_get_float(qr.R, 1 * 2 + 0);
        ok        = (fabsf(r10) < 0.01f);
    }

    tensor_free(qr.Q);
    tensor_free(qr.R);
    tensor_free(a);
    return ok;
}

static int test_svd(void) {
    int shape[]  = {2, 3};
    float data[] = {1, 2, 3, 4, 5, 6};
    Tensor* a    = tensor_from_data(data, shape, 2, &cpu_f32);
    tensor_ensure_executed(a);

    SVDResult svd = tensor_svd(a);
    if (!svd.U || !svd.S || !svd.Vt) {
        tensor_free(a);
        return 0;
    }
    tensor_ensure_executed(svd.U);
    tensor_ensure_executed(svd.S);
    tensor_ensure_executed(svd.Vt);

    int ok = (svd.U->shape[0] == 2 && svd.U->shape[1] == 2 && svd.S->shape[0] == 2 &&
              svd.Vt->shape[0] == 2 && svd.Vt->shape[1] == 3);

    if (ok) {
        float s0 = tensor_get_float(svd.S, 0);
        float s1 = tensor_get_float(svd.S, 1);
        ok       = (s0 > s1 && s1 > 0.0f);
    }

    if (ok) {
        for (int i = 0; i < 2 && ok; i++) {
            for (int j = 0; j < 3 && ok; j++) {
                float val = 0;
                for (int k = 0; k < 2; k++) {
                    val += tensor_get_float(svd.U, i * 2 + k) * tensor_get_float(svd.S, k) *
                           tensor_get_float(svd.Vt, k * 3 + j);
                }
                float expected = data[i * 3 + j];
                if (fabsf(val - expected) > 0.1f)
                    ok = 0;
            }
        }
    }

    tensor_free(svd.U);
    tensor_free(svd.S);
    tensor_free(svd.Vt);
    tensor_free(a);
    return ok;
}

static int test_fp8_e4m3(void) {
    int shape[]      = {3};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT8_E4M3, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(shape, 1, &cfg);
    tensor_ensure_executed(t);

    tensor_set_float(t, 0, 1.0f);
    tensor_set_float(t, 1, 2.0f);
    tensor_set_float(t, 2, -1.0f);

    float v0 = tensor_get_float(t, 0);
    float v1 = tensor_get_float(t, 1);
    float v2 = tensor_get_float(t, 2);

    int ok = (fabsf(v0 - 1.0f) < 0.2f && fabsf(v1 - 2.0f) < 0.5f && v2 < 0.0f);
    ok     = ok && (cml_dtype_size(DTYPE_FLOAT8_E4M3) == 1);

    tensor_free(t);
    return ok;
}

static int test_fp8_e5m2(void) {
    int shape[]      = {3};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT8_E5M2, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(shape, 1, &cfg);
    tensor_ensure_executed(t);

    tensor_set_float(t, 0, 1.0f);
    tensor_set_float(t, 1, 4.0f);
    tensor_set_float(t, 2, -0.5f);

    float v0 = tensor_get_float(t, 0);
    float v1 = tensor_get_float(t, 1);
    float v2 = tensor_get_float(t, 2);

    int ok = (fabsf(v0 - 1.0f) < 0.3f && fabsf(v1 - 4.0f) < 1.0f && v2 < 0.0f);
    ok     = ok && (cml_dtype_size(DTYPE_FLOAT8_E5M2) == 1);

    tensor_free(t);
    return ok;
}

static int test_transformer_encoder(void) {
    TransformerEncoder* enc = nn_transformer_encoder(8, 2, 16, 0.0f, 2, DTYPE_FLOAT32, DEVICE_CPU);
    if (!enc)
        return 0;

    int shape[]   = {1, 4, 8};
    Tensor* input = tensor_ones(shape, 3, &cpu_f32);
    tensor_ensure_executed(input);

    Tensor* out = module_forward((Module*)enc, input);
    int ok      = (out != NULL);
    if (ok) {
        tensor_ensure_executed(out);
        ok = (out->ndim == 3 && out->shape[0] == 1 && out->shape[1] == 4 && out->shape[2] == 8);
        tensor_free(out);
    }

    module_free((Module*)enc);
    tensor_free(input);
    return ok;
}

static int test_transformer_decoder_layer(void) {
    TransformerDecoderLayer* layer =
        nn_transformer_decoder_layer(8, 2, 16, 0.0f, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;

    int tgt_shape[] = {1, 3, 8};
    int mem_shape[] = {1, 5, 8};
    Tensor* tgt     = tensor_ones(tgt_shape, 3, &cpu_f32);
    Tensor* memory  = tensor_ones(mem_shape, 3, &cpu_f32);
    tensor_ensure_executed(tgt);
    tensor_ensure_executed(memory);

    Tensor* out = transformer_decoder_layer_forward(layer, tgt, memory, NULL, NULL);
    int ok      = (out != NULL);
    if (ok) {
        tensor_ensure_executed(out);
        ok = (out->ndim == 3 && out->shape[0] == 1 && out->shape[1] == 3 && out->shape[2] == 8);
        tensor_free(out);
    }

    module_free((Module*)layer);
    tensor_free(tgt);
    tensor_free(memory);
    return ok;
}

static int test_transformer_decoder(void) {
    TransformerDecoder* dec = nn_transformer_decoder(8, 2, 16, 0.0f, 2, DTYPE_FLOAT32, DEVICE_CPU);
    if (!dec)
        return 0;

    int shape[]   = {1, 3, 8};
    Tensor* input = tensor_ones(shape, 3, &cpu_f32);
    tensor_ensure_executed(input);

    Tensor* out = module_forward((Module*)dec, input);
    int ok      = (out != NULL);
    if (ok) {
        tensor_ensure_executed(out);
        ok = (out->ndim == 3 && out->shape[0] == 1 && out->shape[1] == 3 && out->shape[2] == 8);
        tensor_free(out);
    }

    module_free((Module*)dec);
    tensor_free(input);
    return ok;
}

static int test_gguf_serialization(void) {
    const char* path = test_tmp_path("test_cml.gguf");

    {
        GGUFContext* ctx = gguf_open_write(path);
        if (!ctx)
            return 0;

        int shape[]  = {2, 3};
        float data[] = {1, 2, 3, 4, 5, 6};
        Tensor* t    = tensor_from_data(data, shape, 2, &cpu_f32);
        tensor_ensure_executed(t);

        gguf_write_tensor(ctx, "test_weight", t);
        gguf_close(ctx);
        tensor_free(t);
    }

    {
        GGUFContext* ctx = gguf_open_read(path);
        if (!ctx)
            return 0;

        int ok = (gguf_get_num_tensors(ctx) == 1);
        if (ok) {
            const char* name = gguf_get_tensor_name(ctx, 0);
            ok               = (name && strcmp(name, "test_weight") == 0);
        }

        Tensor* t = gguf_read_tensor(ctx, "test_weight");
        if (!t) {
            gguf_close(ctx);
            return 0;
        }
        tensor_ensure_executed(t);

        int ok2 = (t->shape[0] == 2 && t->shape[1] == 3);
        ok2     = ok2 && APPROX(tensor_get_float(t, 0), 1.0f);
        ok2     = ok2 && APPROX(tensor_get_float(t, 5), 6.0f);

        tensor_free(t);
        gguf_close(ctx);
        remove(path);
        return ok && ok2;
    }
}

/**
 * A tensor on a device whose memory is host memory (Metal) serializes like a CPU one.
 * @return int - 1 on pass
 */
static int test_gguf_host_device_tensor(void) {
    const char* path         = test_tmp_path("test_cml_metal.gguf");
    const TensorConfig metal = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_METAL, .has_dtype = true, .has_device = true};
    int shape[]    = {2, 2};
    float data[]   = {1, 2, 3, 4};
    Tensor* t      = tensor_from_data(data, shape, 2, &metal);
    GGUFContext* w = gguf_open_write(path);
    int ok         = t && t->device == DEVICE_METAL && w && gguf_write_tensor(w, "m", t) == 0;
    gguf_close(w);
    tensor_free(t);
    GGUFContext* r = ok ? gguf_open_read(path) : NULL;
    Tensor* back   = r ? gguf_read_tensor(r, "m") : NULL;
    ok             = ok && back && APPROX(tensor_get_float(back, 3), 4.0f);
    tensor_free(back);
    gguf_close(r);
    remove(path);
    return ok && device_is_host(DEVICE_METAL) && !device_is_host(DEVICE_OPENCL);
}

/**
 * Writers save a sliced view's own rows, not the start of its base buffer.
 * @return int - 1 on pass
 */
static int test_writers_respect_view_offset(void) {
    int shape[]       = {4, 3};
    float data[12]    = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    Tensor* x         = tensor_from_data(data, shape, 2, &cpu_f32);
    int tshape[]      = {2, 3};
    size_t tstrides[] = {3, 1};
    Tensor* tail      = tensor_as_strided(x, tshape, 2, tstrides, 6);
    int ok            = tail != NULL && tail->storage_offset == 6;

    GGUFContext* w = ok ? gguf_open_write(test_tmp_path("test_cml_view.gguf")) : NULL;
    ok             = ok && w && gguf_write_tensor(w, "t", tail) == 0;
    gguf_close(w);
    GGUFContext* r = ok ? gguf_open_read(test_tmp_path("test_cml_view.gguf")) : NULL;
    Tensor* g      = r ? gguf_read_tensor(r, "t") : NULL;
    ok = ok && g && APPROX(tensor_get_float(g, 0), 6.0f) && APPROX(tensor_get_float(g, 5), 11.0f);
    tensor_free(g);
    gguf_close(r);

    ok        = ok && cml_tensor_save_npy(tail, test_tmp_path("test_cml_view.npy")) == 0;
    Tensor* v = ok ? cml_tensor_load_npy(test_tmp_path("test_cml_view.npy")) : NULL;
    ok = ok && v && APPROX(tensor_get_float(v, 0), 6.0f) && APPROX(tensor_get_float(v, 5), 11.0f);
    tensor_free(v);

    ok = ok && device_move_tensor(tail, DEVICE_METAL) == 0 && tail->storage_offset == 0 &&
         APPROX(((float*)tail->data)[0], 6.0f) && APPROX(((float*)tail->data)[5], 11.0f);

    remove(test_tmp_path("test_cml_view.gguf"));
    remove(test_tmp_path("test_cml_view.npy"));
    tensor_free(tail);
    tensor_free(x);
    return ok;
}

/**
 * GATHER along an inner dim picks one element per row, as cross-entropy needs for [B,T,C].
 * @return int - 1 on pass
 */
static int test_gather_row_pick_3d(void) {
    int shape[]       = {2, 2, 3};
    float data[12]    = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    int ishape[]      = {4};
    float idx[4]      = {0, 1, 2, 0};
    int32_t idata[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    TensorConfig i32  = {
         .dtype = DTYPE_INT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* x           = tensor_from_data(data, shape, 3, &cpu_f32);
    Tensor* xi          = tensor_from_data(idata, shape, 3, &i32);
    Tensor* ix          = tensor_from_data(idx, ishape, 1, &cpu_f32);
    Tensor* g           = uop_gather(x, ix, 2);
    Tensor* gi          = uop_gather(xi, ix, 2);
    const float want[4] = {0, 4, 8, 9};
    int ok              = g && gi && g->numel == 4 && gi->numel == 4;
    for (int i = 0; ok && i < 4; i++)
        ok = APPROX(tensor_get_float(g, i), want[i]) && APPROX(tensor_get_float(gi, i), want[i]);
    tensor_free(g);
    tensor_free(gi);
    tensor_free(ix);
    tensor_free(xi);
    tensor_free(x);
    return ok;
}

/**
 * Grouped 3x3 conv through the Winograd path matches a direct reference.
 * @return int - 1 on pass
 */
static int test_grouped_winograd_conv(void) {
    enum { G = 2, C = 32, H = 6, W = 6, CPG = C / G };
    static float in[C * H * W], wt[C * CPG * 9], ref[C * H * W];
    for (int i = 0; i < C * H * W; i++)
        in[i] = (float)((i * 7) % 11) * 0.1f - 0.5f;
    for (int i = 0; i < C * CPG * 9; i++)
        wt[i] = (float)((i * 5) % 13) * 0.05f - 0.3f;
    for (int oc = 0; oc < C; oc++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = 0;
                int g     = oc / CPG;
                for (int ic = 0; ic < CPG; ic++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                                continue;
                            acc += in[((g * CPG + ic) * H + iy) * W + ix] *
                                   wt[((oc * CPG + ic) * 3 + ky) * 3 + kx];
                        }
                ref[(oc * H + y) * W + x] = acc;
            }
    int ishape[] = {1, C, H, W}, wshape[] = {C, CPG, 3, 3};
    Tensor* xi = tensor_from_data(in, ishape, 4, &cpu_f32);
    Tensor* wi = tensor_from_data(wt, wshape, 4, &cpu_f32);
    int ks[2] = {3, 3}, st[2] = {1, 1}, pd[2] = {1, 1}, dl[2] = {1, 1};
    Conv2DParams p = {.kernel_size  = ks,
                      .stride       = st,
                      .padding      = pd,
                      .dilation     = dl,
                      .groups       = G,
                      .bias         = false,
                      .use_winograd = true};
    Tensor* y      = uop_conv2d(xi, wi, NULL, &p);
    int ok         = y && tensor_ensure_executed(y) == 0 && y->numel == (size_t)C * H * W;
    for (int i = 0; ok && i < C * H * W; i++)
        ok = fabsf(((float*)y->data)[i] - ref[i]) < 1e-3f;
    tensor_free(y);
    tensor_free(wi);
    tensor_free(xi);
    return ok;
}

/**
 * Depthwise Conv2d layer holds a [C,1,k,k] weight and convolves each channel alone.
 * @return int - 1 on pass
 */
static int test_depthwise_conv_layer(void) {
    enum { C = 4, H = 5, W = 5 };
    float in[C * H * W];
    for (int i = 0; i < C * H * W; i++)
        in[i] = (float)((i * 7) % 11) * 0.1f - 0.5f;
    Conv2d* conv = nn_conv2d_grouped(C, C, 3, 1, 1, 1, C, false, DTYPE_FLOAT32, DEVICE_CPU);
    int ok = conv && conv->weight->tensor->shape[0] == C && conv->weight->tensor->shape[1] == 1;
    int ishape[]    = {1, C, H, W};
    Tensor* x       = tensor_from_data(in, ishape, 4, &cpu_f32);
    Tensor* y       = ok ? module_forward((Module*)conv, x) : NULL;
    ok              = ok && y && tensor_ensure_executed(y) == 0 && y->numel == (size_t)C * H * W;
    const float* wt = ok ? (const float*)tensor_data_ptr(conv->weight->tensor) : NULL;
    for (int c = 0; ok && c < C; c++)
        for (int yy = 0; ok && yy < H; yy++)
            for (int xx = 0; ok && xx < W; xx++) {
                float acc = 0;
                for (int ky = 0; ky < 3; ky++)
                    for (int kx = 0; kx < 3; kx++) {
                        int iy = yy + ky - 1, ix = xx + kx - 1;
                        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                            acc += in[(c * H + iy) * W + ix] * wt[(c * 3 + ky) * 3 + kx];
                    }
                ok = fabsf(((float*)y->data)[(c * H + yy) * W + xx] - acc) < 1e-4f;
            }
    tensor_free(y);
    tensor_free(x);
    if (conv)
        module_free((Module*)conv);
    return ok;
}

/**
 * Wine labels load 0-based with three classes.
 * @return int - 1 on pass
 */
static int test_wine_labels_zero_based(void) {
    char dir[640];
    snprintf(dir, sizeof(dir), "%s", test_tmp_path("cml_wine_XXXXXX"));
    if (!mkdtemp(dir))
        return 0;
    char path[704];
    snprintf(path, sizeof(path), "%s/wine.data", dir);
    FILE* f = fopen(path, "w");
    if (!f)
        return 0;
    fputs("1,0.5,1.5\n2,0.25,2.5\n3,0.75,3.5\n2,0.1,0.2\n", f);
    fclose(f);
    cml_dataset_set_cache_dir(dir);
    Dataset* ds    = cml_dataset_load("wine");
    int ok         = ds && ds->num_classes == 3 && ds->num_samples == 4;
    const float* y = ok ? (const float*)tensor_data_ptr(ds->y) : NULL;
    ok             = ok && y && y[0] == 0.0f && y[1] == 1.0f && y[2] == 2.0f && y[3] == 1.0f;
    if (ds)
        dataset_free(ds);
    remove(path);
    rmdir(dir);
    return ok;
}

/**
 * Write a 348-byte NIfTI-1 float32 volume with the given dims, offset and scaling.
 * @param path const char* - output file
 * @param dims const short* - nx, ny, nz
 * @param vox float - vox_offset
 * @param slope float - scl_slope
 * @param inter float - scl_inter
 * @param data const float* - voxels, x fastest
 * @return int - 0 on success
 */
static int write_nifti(const char* path, const short* dims, float vox, float slope, float inter,
                       const float* data) {
    unsigned char hdr[352] = {0};
    int sz                 = 348;
    short dim[8]           = {3, dims[0], dims[1], dims[2], 1, 1, 1, 1};
    short dtype = 16, bitpix = 32;
    memcpy(hdr, &sz, 4);
    memcpy(hdr + 40, dim, sizeof(dim));
    memcpy(hdr + 70, &dtype, 2);
    memcpy(hdr + 72, &bitpix, 2);
    memcpy(hdr + 108, &vox, 4);
    memcpy(hdr + 112, &slope, 4);
    memcpy(hdr + 116, &inter, 4);
    memcpy(hdr + 344, "n+1", 4);
    FILE* f = fopen(path, "wb");
    if (!f)
        return -1;
    size_t n = (size_t)dims[0] * dims[1] * dims[2];
    int ok   = fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr) && fwrite(data, 4, n, f) == n;
    return (fclose(f) == 0 && ok) ? 0 : -1;
}

/**
 * KiTS19 NIfTI volumes honor vox_offset and scaling and load as [z, y, x].
 * @return int - 1 on pass
 */
static int test_nifti_header_layout(void) {
    char root[640];
    snprintf(root, sizeof(root), "%s", test_tmp_path("cml_kits_XXXXXX"));
    if (!mkdtemp(root))
        return 0;
    char dir[704], img[768], seg[768];
    snprintf(dir, sizeof(dir), "%s/case_00000", root);
    snprintf(img, sizeof(img), "%s/imaging.nii", dir);
    snprintf(seg, sizeof(seg), "%s/segmentation.nii", dir);
    float vox[24];
    for (int i = 0; i < 24; i++)
        vox[i] = (float)i;
    short dims[3] = {4, 3, 2};
    int ok        = mkdir(dir, 0700) == 0 && write_nifti(img, dims, 352.0f, 2.0f, 1.0f, vox) == 0 &&
             write_nifti(seg, dims, 352.0f, 0.0f, 0.0f, vox) == 0;
    CMLKiTS19Loader* ld = ok ? cml_kits19_open(root) : NULL;
    Tensor *v = NULL, *g = NULL;
    ok = ld && cml_kits19_load_case(ld, 0, &v, &g) == 0 && v->ndim == 3 && v->shape[0] == 2 &&
         v->shape[1] == 3 && v->shape[2] == 4;
    const float* vd = ok ? (const float*)tensor_data_ptr(v) : NULL;
    const float* gd = ok ? (const float*)tensor_data_ptr(g) : NULL;
    for (int i = 0; ok && i < 24; i++)
        ok = vd[i] == 2.0f * (float)i + 1.0f && gd[i] == (float)i;
    tensor_free(v);
    tensor_free(g);
    if (ld)
        cml_kits19_free(ld);
    remove(img);
    remove(seg);
    rmdir(dir);
    rmdir(root);
    return ok;
}

/**
 * Multi-worker dataloader yields batches in index order every epoch.
 * @return int - 1 on pass
 */
static int test_dataloader_worker_order(void) {
    enum { N = 256, B = 4 };
    float X[N], y[N];
    for (int i = 0; i < N; i++) {
        X[i] = (float)i;
        y[i] = (float)i;
    }
    Dataset* ds    = dataset_from_arrays(X, y, N, 1, 1);
    DataLoader* dl = ds ? dataloader_create_with_workers(ds, B, false, 4) : NULL;
    int ok         = dl != NULL;
    for (int epoch = 0; ok && epoch < 2; epoch++) {
        if (epoch)
            ok = dataloader_reset(dl) == 0;
        for (int b = 0; ok && b < N / B; b++) {
            Batch* batch = dataloader_next_batch(dl);
            ok           = batch && batch->batch_index == b &&
                 ((float*)tensor_data_ptr(batch->X))[0] == (float)(b * B);
            if (batch)
                batch_free(batch);
        }
    }
    if (dl)
        dataloader_free(dl);
    if (ds)
        dataset_free(ds);
    return ok;
}

/**
 * In-place ops broadcast a column operand per row and reject non-broadcastable shapes.
 * @return int - 1 on pass
 */
static int test_inplace_broadcast(void) {
    float av[12] = {0}, bv[3] = {1, 2, 3}, cv[6] = {0};
    int as[] = {3, 4}, bs[] = {3, 1}, cs[] = {3, 2}, ds[] = {2, 3};
    Tensor* a       = tensor_from_data(av, as, 2, &cpu_f32);
    Tensor* b       = tensor_from_data(bv, bs, 2, &cpu_f32);
    Tensor* c       = tensor_from_data(cv, cs, 2, &cpu_f32);
    Tensor* d       = tensor_from_data(cv, ds, 2, &cpu_f32);
    int ok          = tensor_add_(a, b) == a;
    const float* ad = ok ? (const float*)tensor_data_ptr(a) : NULL;
    for (int i = 0; ok && i < 12; i++)
        ok = ad[i] == bv[i / 4];
    ok = ok && tensor_add_(d, c) == NULL;
    tensor_free(a);
    tensor_free(b);
    tensor_free(c);
    tensor_free(d);
    return ok;
}

/**
 * Gradients flow through tensor_reshape and tensor_squeeze.
 * @return int - 1 on pass
 */
static int test_reshape_keeps_grad(void) {
    float xv[6] = {1, 2, 3, 4, 5, 6};
    int xs[] = {2, 3, 1}, ys[] = {3, 2};
    Tensor* x        = tensor_from_data(xv, xs, 3, &cpu_f32);
    x->requires_grad = true;
    Tensor* sq       = tensor_squeeze(x, 2);
    Tensor* y        = sq ? tensor_reshape(sq, ys, 2) : NULL;
    Tensor* yy       = y ? tensor_mul(y, y) : NULL;
    Tensor* loss     = yy ? tensor_sum(yy, -1, false) : NULL;
    int ok           = loss && tensor_backward_ex(loss, NULL, false, false) == 0;
    Tensor* g        = ok ? tensor_get_grad(x) : NULL;
    const float* gd = g && tensor_ensure_executed(g) == 0 ? (const float*)tensor_data_ptr(g) : NULL;
    ok              = gd != NULL;
    for (int i = 0; ok && i < 6; i++)
        ok = APPROX(gd[i], 2.0f * xv[i]);
    tensor_free(loss);
    tensor_free(yy);
    tensor_free(y);
    tensor_free(sq);
    tensor_free(x);
    return ok;
}

/**
 * Host buffers of tensors tagged with an accelerator device are freed by the host allocator.
 * @return int - 1 on pass
 */
static int test_device_tagged_host_buffer_freed(void) {
    size_t before = 0, after = 0, peak = 0, count = 0;
    int shape[] = {1 << 20};
    cml_allocator_get_stats(&before, &peak, &count);
    Tensor* t = tensor_create(DTYPE_FLOAT32, DEVICE_OPENCL, 1, shape, false);
    int ok    = t && t->data;
    tensor_free(t);
    cml_allocator_get_stats(&after, &peak, &count);
    return ok && after < before + ((size_t)1 << 20);
}

/**
 * Dtype promotion is symmetric over every pair and matches PyTorch on mixed cases.
 * @return int - 1 on pass
 */
static int test_promote_dtype_symmetric(void) {
    for (int a = 0; a <= DTYPE_COMPLEX128; a++)
        for (int b = 0; b <= DTYPE_COMPLEX128; b++)
            if (cml_promote_dtype((DType)a, (DType)b) != cml_promote_dtype((DType)b, (DType)a))
                return 0;
    return cml_promote_dtype(DTYPE_FLOAT16, DTYPE_BFLOAT16) == DTYPE_FLOAT32 &&
           cml_promote_dtype(DTYPE_UINT8, DTYPE_INT8) == DTYPE_INT16 &&
           cml_promote_dtype(DTYPE_UINT16, DTYPE_INT16) == DTYPE_INT32 &&
           cml_promote_dtype(DTYPE_INT32, DTYPE_FLOAT16) == DTYPE_FLOAT16 &&
           cml_promote_dtype(DTYPE_COMPLEX64, DTYPE_FLOAT64) == DTYPE_COMPLEX128 &&
           cml_promote_dtype(DTYPE_BOOL, DTYPE_UINT8) == DTYPE_UINT8 &&
           cml_promote_dtype(DTYPE_INT64, DTYPE_INT8) == DTYPE_INT64;
}

/**
 * tensor_assign copies from a borrowed buffer instead of aliasing memory it does not own.
 * @return int - 1 on pass
 */
static int test_assign_copies_borrowed(void) {
    float blob[3] = {1, 2, 3}, init[3] = {0};
    int shape[]    = {3};
    Tensor* src    = tensor_from_blob(blob, shape, 1, &cpu_f32);
    Tensor* dst    = tensor_from_data(init, shape, 1, &cpu_f32);
    int ok         = src && dst && tensor_assign(dst, src) == 0;
    blob[0]        = 99.0f;
    const float* d = ok ? (const float*)tensor_data_ptr(dst) : NULL;
    ok             = d && d != blob && d[0] == 1.0f && d[2] == 3.0f;
    tensor_free(dst);
    tensor_free(src);
    return ok;
}

/**
 * Offset views read and write their own window, and broadcast grads reduce to 0-d too.
 * @return int - 1 on pass
 */
static int test_offset_view_fast_paths(void) {
    float base[6] = {0, 1, 2, 3, 4, 5};
    int bs[] = {6}, vs[] = {3}, one[] = {1};
    size_t st[]     = {1};
    Tensor* b       = tensor_from_data(base, bs, 1, &cpu_f32);
    Tensor* v       = b ? tensor_as_strided(b, vs, 1, st, 2) : NULL;
    float w[3]      = {7, 8, 9};
    int ok          = v && tensor_assign_data(v, w, sizeof(w)) == 0;
    const float* bd = ok ? (const float*)tensor_data_ptr(b) : NULL;
    ok = bd && bd[0] == 0 && bd[1] == 1 && bd[2] == 7 && bd[3] == 8 && bd[4] == 9 && bd[5] == 5;
    Tensor* g = NULL;
    if (ok)
        tensor_compute_grad_for_broadcast(v, one, 1, &g);
    ok = ok && g && ((const float*)tensor_data_ptr(g))[0] == 24.0f;
    tensor_free(g);
    g = NULL;
    if (ok)
        tensor_compute_grad_for_broadcast(v, NULL, 0, &g);
    ok        = ok && g && g->ndim == 0 && ((const float*)tensor_data_ptr(g))[0] == 24.0f;
    int bad[] = {2}, out_nd = -1;
    ok = ok && broadcast_shapes(vs, 1, bad, 1, &out_nd) == NULL;
    tensor_free(g);
    tensor_free(v);
    tensor_free(b);
    return ok;
}

/**
 * cml_resample matches scipy.signal.resample's Nyquist handling for same, down and up sizes.
 * @return int - 1 on pass
 */
static int test_resample_nyquist(void) {
    float x[8] = {1, 2, 3, 4, 5, 6, 7, 8}, alt[8] = {1, -1, 1, -1, 1, -1, 1, -1};
    float down[] = {2.5f, 3.085786f, 4.5f, 7.914214f};
    float up[]   = {1.0f, 0.896629f, 2.793204f, 3.0f, 3.525255f, 4.36073f,
                    5.0f, 5.87132f,  5.974745f, 7.0f, 8.706796f, 5.87132f};
    int shape[]  = {8};
    Tensor* tx   = tensor_from_data(x, shape, 1, &cpu_f32);
    Tensor* ta   = tensor_from_data(alt, shape, 1, &cpu_f32);
    Tensor* same = cml_resample(ta, 8);
    Tensor* d    = cml_resample(tx, 4);
    Tensor* u    = cml_resample(tx, 12);
    int ok       = same && d && u;
    for (int i = 0; ok && i < 8; i++)
        ok = fabsf(((float*)tensor_data_ptr(same))[i] - alt[i]) < 1e-4f;
    for (int i = 0; ok && i < 4; i++)
        ok = fabsf(((float*)tensor_data_ptr(d))[i] - down[i]) < 1e-4f;
    for (int i = 0; ok && i < 12; i++)
        ok = fabsf(((float*)tensor_data_ptr(u))[i] - up[i]) < 1e-4f;
    tensor_free(same);
    tensor_free(d);
    tensor_free(u);
    tensor_free(tx);
    tensor_free(ta);
    return ok;
}

/**
 * Freed SimGPU allocations return their bytes to the simulated device budget.
 * @return int - 1 on pass
 */
static int test_sim_gpu_budget_released(void) {
    if (device_sim_gpu_enable(1, (size_t)1 << 20) != 0)
        return 0;
    int ok = 1;
    for (int i = 0; ok && i < 8; i++) {
        void* p = device_alloc((size_t)600 << 10, DEVICE_SIM_GPU);
        ok      = p != NULL;
        device_free(p, DEVICE_SIM_GPU);
    }
    device_sim_gpu_disable();
    return ok;
}

/**
 * Unflatten rejects sizes whose product overflows int and a failed execution yields no data.
 * @return int - 1 on pass
 */
static int test_unflatten_overflow_and_failed_exec(void) {
    int s[]    = {4};
    float a[4] = {1, 2, 3, 4}, b[4] = {2, 2, 2, 2};
    Tensor* A    = tensor_from_data(a, s, 1, &cpu_f32);
    int sizes[2] = {4, 1073741825};
    int ok       = uop_unflatten(A, 0, sizes, 2) == NULL;
    Tensor* B    = tensor_from_data(b, s, 1, &cpu_f32);
    Tensor* c    = tensor_mul(A, B);
    Tensor* o1   = tensor_full(s, 1, &cpu_f32, 1.0f);
    Tensor* d    = tensor_add(c, o1);
    ok           = ok && APPROX(tensor_get_float(d, 0), 3.0f);
    Tensor* o2   = tensor_full(s, 1, &cpu_f32, 2.0f);
    Tensor* e    = tensor_mul(c, o2);
    ok           = ok && (c->data || tensor_data_ptr(e) == NULL);
    tensor_free(e);
    tensor_free(o2);
    tensor_free(d);
    tensor_free(o1);
    tensor_free(c);
    tensor_free(B);
    tensor_free(A);
    return ok;
}

/**
 * A cached large block keeps its full capacity after serving a smaller request.
 * @return int - 1 on pass
 */
static int test_large_cache_keeps_capacity(void) {
    size_t big = (size_t)1 << 20, small = big * 6 / 10;
    void* a = cml_malloc(big);
    if (!a)
        return 0;
    cml_free(a);
    void* b = cml_malloc(small);
    if (b != a) {
        cml_free(b);
        return 1;
    }
    cml_free(b);
    void* c = cml_malloc(big);
    int ok  = c == a;
    cml_free(c);
    return ok;
}

/**
 * Mixed-dtype cat and stack convert values, and scatter reads src at the index coordinates.
 * @return int - 1 on pass
 */
static int test_cat_stack_scatter_typed(void) {
    TensorConfig ci = {
        .dtype = DTYPE_INT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int s2[] = {2}, s33[] = {3, 3}, s23[] = {2, 3}, s21[] = {2, 1};
    float fa[2]   = {0.5f, 1.5f};
    int32_t ia[2] = {7, -3}, ib[2] = {4, 5};
    Tensor* f         = tensor_from_data(fa, s2, 1, &cpu_f32);
    Tensor* i         = tensor_from_data(ia, s2, 1, &ci);
    Tensor* j         = tensor_from_data(ib, s2, 1, &ci);
    Tensor *cat_in[2] = {f, i}, *stk_in[2] = {i, j};
    Tensor* c  = tensor_concat(cat_in, 2, 0);
    Tensor* st = tensor_stack(stk_in, 2, 1);
    int ok     = c && st && tensor_get_float(c, 2) == 7.0f && tensor_get_float(c, 3) == -3.0f &&
             tensor_get_float(c, 1) == 1.5f && st->shape[0] == 2 && st->shape[1] == 2 &&
             tensor_get_float(st, 0) == 7.0f && tensor_get_float(st, 1) == 4.0f &&
             tensor_get_float(st, 3) == 5.0f;
    float zeros[9] = {0}, src[6] = {1, 2, 3, 4, 5, 6}, idx[2] = {1, 2};
    Tensor* base = tensor_from_data(zeros, s33, 2, &cpu_f32);
    Tensor* sv   = tensor_from_data(src, s23, 2, &cpu_f32);
    Tensor* iv   = tensor_from_data(idx, s21, 2, &cpu_f32);
    Tensor* sc   = uop_scatter(base, 0, iv, sv);
    ok           = ok && sc && tensor_get_float(sc, 3) == 1.0f && tensor_get_float(sc, 6) == 4.0f &&
         tensor_get_float(sc, 7) == 0.0f;
    tensor_free(sc);
    tensor_free(iv);
    tensor_free(sv);
    tensor_free(base);
    tensor_free(st);
    tensor_free(c);
    tensor_free(j);
    tensor_free(i);
    tensor_free(f);
    return ok;
}

/**
 * Integer min-reduce works on unsigned values and IDIV/MOD by -1 do not trap on INT64_MIN.
 * @return int - 1 on pass
 */
static int test_integer_min_and_idiv_edges(void) {
    TensorConfig cu = {
        .dtype = DTYPE_UINT8, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    TensorConfig cl = {
        .dtype = DTYPE_INT64, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int s3[] = {3}, s1[] = {1};
    uint8_t u[3] = {5, 0, 9};
    int64_t a[1] = {INT64_MIN}, m1[1] = {-1};
    ReduceParams all  = {0};
    Tensor* ut        = tensor_from_data(u, s3, 1, &cu);
    Tensor* mn        = ut ? uop_min_reduce(ut, &all) : NULL;
    int ok            = mn && tensor_get_float(mn, 0) == 0.0f;
    Tensor* at        = tensor_from_data(a, s1, 1, &cl);
    Tensor* bt        = tensor_from_data(m1, s1, 1, &cl);
    Tensor* q         = (at && bt) ? uop_idiv(at, bt) : NULL;
    Tensor* r         = (at && bt) ? uop_mod(at, bt) : NULL;
    const int64_t* qd = q ? (const int64_t*)tensor_data_ptr(q) : NULL;
    const int64_t* rd = r ? (const int64_t*)tensor_data_ptr(r) : NULL;
    ok                = ok && qd && rd && qd[0] == INT64_MIN && rd[0] == 0;
    tensor_free(r);
    tensor_free(q);
    tensor_free(bt);
    tensor_free(at);
    tensor_free(mn);
    tensor_free(ut);
    return ok;
}

/**
 * Filling a complex tensor writes the value as the real part with a zero imaginary part.
 * @return int - 1 on pass
 */
static int test_complex_fill(void) {
    TensorConfig cc = {
        .dtype = DTYPE_COMPLEX64, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int s2[]       = {2};
    Tensor* t      = tensor_full(s2, 1, &cc, 3.0f);
    const float* d = t ? (const float*)tensor_data_ptr(t) : NULL;
    int ok         = d && d[0] == 3.0f && d[1] == 0.0f && d[2] == 3.0f && d[3] == 0.0f;
    tensor_free(t);
    return ok;
}

/**
 * Reusing an intermediate that was fused away fails loudly instead of reading zeros.
 * @return int - 1 on pass
 */
static int test_fused_away_input_errors(void) {
    int s[]    = {4};
    float a[4] = {1, 2, 3, 4}, b[4] = {2, 2, 2, 2};
    Tensor* A  = tensor_from_data(a, s, 1, &cpu_f32);
    Tensor* B  = tensor_from_data(b, s, 1, &cpu_f32);
    Tensor* c  = tensor_mul(A, B);
    Tensor* o1 = tensor_full(s, 1, &cpu_f32, 1.0f);
    Tensor* d  = tensor_add(c, o1);
    int ok     = APPROX(tensor_get_float(d, 0), 3.0f);
    Tensor* o2 = tensor_full(s, 1, &cpu_f32, 2.0f);
    Tensor* e  = tensor_mul(c, o2);
    ok         = ok && (c->data || tensor_ensure_executed(e) != 0);
    tensor_free(e);
    tensor_free(o2);
    tensor_free(d);
    tensor_free(o1);
    tensor_free(c);
    tensor_free(B);
    tensor_free(A);
    return ok;
}

/**
 * Two identical lazy views of one tensor both read the computed values.
 * @return int - 1 on pass
 */
static int test_duplicate_views_share_values(void) {
    int s1[] = {1}, s3[] = {3};
    float v    = 2.0f;
    Tensor* A  = tensor_from_data(&v, s1, 1, &cpu_f32);
    Tensor* c  = tensor_add(A, A);
    Tensor* e1 = uop_expand_to(c, s3, 1);
    Tensor* e2 = uop_expand_to(c, s3, 1);
    Tensor* r1 = uop_reshape_to(c, s1, 1);
    Tensor* r2 = uop_reshape_to(c, s1, 1);
    int ok     = e1 && e2 && r1 && r2;
    for (int i = 0; ok && i < 3; i++)
        ok = APPROX(tensor_get_float(e1, i), 4.0f) && APPROX(tensor_get_float(e2, i), 4.0f);
    ok = ok && APPROX(tensor_get_float(r1, 0), 4.0f) && APPROX(tensor_get_float(r2, 0), 4.0f);
    tensor_free(r2);
    tensor_free(r1);
    tensor_free(e2);
    tensor_free(e1);
    tensor_free(c);
    tensor_free(A);
    return ok;
}

/**
 * Max reduce, argmax and argmin propagate a NaN wherever it sits.
 * @return int - 1 on pass
 */
static int test_reductions_propagate_nan(void) {
    int s[]    = {5};
    float d[5] = {1, 7, NAN, 3, -2};
    Tensor* t  = tensor_from_data(d, s, 1, &cpu_f32);
    Tensor* mx = uop_max_reduce(t, NULL);
    Tensor* am = uop_argmax(t, NULL);
    Tensor* an = uop_argmin(t, NULL);
    int ok = mx && am && an && isnan(tensor_get_float(mx, 0)) && tensor_get_float(am, 0) == 2.0f &&
             tensor_get_float(an, 0) == 2.0f;
    tensor_free(an);
    tensor_free(am);
    tensor_free(mx);
    tensor_free(t);
    return ok;
}

static int test_safetensors_serialization(void) {
    const char* path = test_tmp_path("test_cml.safetensors");

    {
        SafeTensorsContext* ctx = safetensors_open_write(path);
        if (!ctx)
            return 0;

        int shape[]  = {3};
        float data[] = {10, 20, 30};
        Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
        tensor_ensure_executed(t);

        safetensors_write_tensor(ctx, "bias", t);
        safetensors_close(ctx);
        tensor_free(t);
    }

    {
        SafeTensorsContext* ctx = safetensors_open_read(path);
        if (!ctx)
            return 0;

        int ok = (safetensors_get_num_tensors(ctx) == 1);

        Tensor* t = safetensors_read_tensor(ctx, "bias");
        if (!t) {
            safetensors_close(ctx);
            return 0;
        }
        tensor_ensure_executed(t);

        ok = ok && (t->shape[0] == 3);
        ok = ok && APPROX(tensor_get_float(t, 0), 10.0f);
        ok = ok && APPROX(tensor_get_float(t, 2), 30.0f);

        tensor_free(t);
        safetensors_close(ctx);
        remove(path);
        return ok;
    }
}

/**
 * Little-endian writers for crafting model files byte by byte.
 * @param p (unsigned char*)
 * @param v (uint32_t)
 * @return (size_t)
 */
static size_t put_u32(unsigned char* p, uint32_t v) {
    memcpy(p, &v, 4);
    return 4;
}
static size_t put_u64(unsigned char* p, uint64_t v) {
    memcpy(p, &v, 8);
    return 8;
}
static size_t put_gguf_str(unsigned char* p, const char* s) {
    size_t n = put_u64(p, strlen(s));
    memcpy(p + n, s, strlen(s));
    return n + strlen(s);
}
static void write_file(const char* path, const void* buf, size_t len) {
    FILE* f = fopen(path, "wb");
    if (f) {
        fwrite(buf, 1, len, f);
        fclose(f);
    }
}

/**
 * Files must match the GGUF spec llama.cpp reads: "GGUF" magic, dims stored
 * innermost-first, spec type ids, and 32-byte-aligned tensor offsets.
 * @return (int)
 */
static int test_gguf_spec_layout(void) {
    const char* path = test_tmp_path("test_cml_spec.gguf");
    float a[] = {1, 2, 3}, f[] = {0, 1, 2, 3, 4, 5};
    int sa[] = {3}, sf[] = {2, 3};
    Tensor* ta     = tensor_from_data(a, sa, 1, &cpu_f32);
    Tensor* tf     = tensor_from_data(f, sf, 2, &cpu_f32);
    GGUFContext* w = gguf_open_write(path);
    int ok         = w && gguf_write_tensor(w, "a", ta) == 0 && gguf_write_tensor(w, "f", tf) == 0;
    gguf_close(w);
    tensor_free(ta);
    tensor_free(tf);

    unsigned char buf[512] = {0};
    FILE* fp               = fopen(path, "rb");
    size_t len             = fp ? fread(buf, 1, sizeof(buf), fp) : 0;
    if (fp)
        fclose(fp);
    ok = ok && len > 24 && memcmp(buf, "GGUF", 4) == 0;

    size_t off = 24 + 8 + 1 + 4 + 8;
    uint32_t type;
    uint64_t data_off, d0, d1;
    memcpy(&type, buf + off, 4);
    memcpy(&data_off, buf + off + 4, 8);
    ok = ok && type == GGUF_TENSOR_F32 && data_off % 32 == 0;
    off += 12 + 8 + 1 + 4;
    memcpy(&d0, buf + off, 8);
    memcpy(&d1, buf + off + 8, 8);
    memcpy(&data_off, buf + off + 16 + 4, 8);
    ok = ok && d0 == 3 && d1 == 2 && data_off % 32 == 0 && data_off > 0;

    GGUFContext* r = gguf_open_read(path);
    Tensor* back   = r ? gguf_read_tensor(r, "f") : NULL;
    ok             = ok && back && back->shape[0] == 2 && back->shape[1] == 3 &&
         APPROX(tensor_get_float(back, 5), 5.0f);
    tensor_free(back);
    gguf_close(r);
    remove(path);
    return ok;
}

/**
 * Hostile safetensors headers must be rejected, not overflow, hang or crash.
 * @return (int)
 */
static int test_safetensors_rejects_malformed(void) {
    const char* path          = test_tmp_path("test_cml_bad.safetensors");
    const char* bad_headers[] = {
        "{\"w\":{\"dtype\":5,\"shape\":[1],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":\"abc\",\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}",
        "{\"w\\",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4,8]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
        "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        "{\"w\\u0000x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}} x",
        "[{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}]",
    };
    unsigned char buf[4200] = {0};
    int ok                  = 1;
    for (size_t i = 0; i < sizeof(bad_headers) / sizeof(bad_headers[0]); i++) {
        size_t hl = strlen(bad_headers[i]);
        put_u64(buf, hl);
        memcpy(buf + 8, bad_headers[i], hl);
        write_file(path, buf, 8 + hl + 8);
        SafeTensorsContext* c = safetensors_open_read(path);
        Tensor* t             = c ? safetensors_read_tensor(c, "w") : NULL;
        ok                    = ok && t == NULL;
        safetensors_close(c);
    }

    const char* big = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4096]}}";
    put_u64(buf, strlen(big));
    memcpy(buf + 8, big, strlen(big));
    write_file(path, buf, 8 + strlen(big) + 4096);
    SafeTensorsContext* c = safetensors_open_read(path);
    ok                    = ok && c && safetensors_read_tensor(c, "w") == NULL;
    safetensors_close(c);

    const char* meta = "{\"__metadata__\": {\"k\": \"}{\"}, \"\\u0077\": {\"dtype\": \"F32\", "
                       "\"shape\": [2], \"data_offsets\": [0, 8]}}";
    float vals[2]    = {3.0f, 4.0f};
    put_u64(buf, strlen(meta));
    memcpy(buf + 8, meta, strlen(meta));
    memcpy(buf + 8 + strlen(meta), vals, sizeof(vals));
    write_file(path, buf, 8 + strlen(meta) + sizeof(vals));
    c         = safetensors_open_read(path);
    Tensor* t = c ? safetensors_read_tensor(c, "w") : NULL;
    ok        = ok && t && APPROX(tensor_get_float(t, 1), 4.0f);
    tensor_free(t);
    safetensors_close(c);
    remove(path);
    return ok;
}

/**
 * Hostile GGUF tensor infos and metadata must be rejected, not overflow, hang or
 * exhaust the stack.
 * @return (int)
 */
static int test_gguf_rejects_malformed(void) {
    const char* path = test_tmp_path("test_cml_bad.gguf");
    static unsigned char buf[2500000];
    int ok = 1;

    size_t n =
        put_u32(buf, GGUF_MAGIC) + put_u32(buf + 4, 3) + put_u64(buf + 8, 1) + put_u64(buf + 16, 0);
    n += put_gguf_str(buf + n, "t");
    n += put_u32(buf + n, 40);
    for (int d = 0; d < 40; d++)
        n += put_u64(buf + n, 1);
    write_file(path, buf, n + 64);
    GGUFContext* c = gguf_open_read(path);
    ok             = ok && c == NULL;
    gguf_close(c);

    n = put_u32(buf, GGUF_MAGIC) + put_u32(buf + 4, 3) + put_u64(buf + 8, 0) + put_u64(buf + 16, 1);
    n += put_gguf_str(buf + n, "k");
    n += put_u32(buf + n, GGUF_TYPE_ARRAY);
    for (int d = 0; d < 200000; d++)
        n += put_u32(buf + n, GGUF_TYPE_ARRAY) + put_u64(buf + n + 4, 1);
    write_file(path, buf, n);
    c = gguf_open_read(path);
    gguf_close(c);

    n = put_u32(buf, GGUF_MAGIC) + put_u32(buf + 4, 3) + put_u64(buf + 8, 0) + put_u64(buf + 16, 1);
    n += put_gguf_str(buf + n, "k");
    n += put_u32(buf + n, GGUF_TYPE_ARRAY);
    n += put_u32(buf + n, GGUF_TYPE_UINT8) + put_u64(buf + n + 4, (uint64_t)1 << 62);
    write_file(path, buf, n);
    c = gguf_open_read(path);
    gguf_close(c);

    remove(path);
    return ok;
}

static int test_tensor_from_url_api(void) {
    Tensor* t = tensor_from_url(NULL);
    int ok    = (t == NULL);

    t  = tensor_from_url("http://localhost:99999/nonexistent.tensor");
    ok = ok && (t == NULL);

    return ok;
}

int main(void) {
    printf("New Features Tests\n");

    TEST(unfold_1d);
    TEST(unfold_stride);
    TEST(var_mean);
    TEST(std_mean);
    TEST(conv_transpose1d);
    TEST(batchnorm3d);
    TEST(layernorm2d);
    TEST(layernorm2d_channelwise);
    TEST(dtype_int16);
    TEST(dtype_uint16);
    TEST(dtype_uint32);
    TEST(dtype_uint64);
    TEST(muon_optimizer);
    TEST(muon_orthogonalizes);
    TEST(grad_clip_all_optimizers);
    TEST(tensor_cast);
    TEST(tensor_contiguous);
    TEST(tensor_from_blob);
    TEST(randperm);
    TEST(tensor_dot);
    TEST(interpolate_nearest);
    TEST(interpolate_bilinear_corners);
    TEST(maxpool1d);
    TEST(avgpool1d);
    TEST(adaptive_avgpool2d);
    TEST(adaptive_avgpool1d);
    TEST(nadam_optimizer);
    TEST(adamax_optimizer);
    TEST(maxpool3d);
    TEST(avgpool3d);
    TEST(adaptive_maxpool2d);
    TEST(adaptive_maxpool1d);
    TEST(scatter_reduce);
    TEST(bitcast);
    TEST(qr);
    TEST(svd);
    TEST(fp8_e4m3);
    TEST(fp8_e5m2);
    TEST(transformer_encoder);
    TEST(transformer_decoder_layer);
    TEST(transformer_decoder);
    TEST(gguf_serialization);
    TEST(gguf_host_device_tensor);
    TEST(writers_respect_view_offset);
    TEST(gather_row_pick_3d);
    TEST(grouped_winograd_conv);
    TEST(depthwise_conv_layer);
    TEST(wine_labels_zero_based);
    TEST(nifti_header_layout);
    TEST(dataloader_worker_order);
    TEST(inplace_broadcast);
    TEST(reshape_keeps_grad);
    TEST(device_tagged_host_buffer_freed);
    TEST(promote_dtype_symmetric);
    TEST(assign_copies_borrowed);
    TEST(offset_view_fast_paths);
    TEST(resample_nyquist);
    TEST(sim_gpu_budget_released);
    TEST(unflatten_overflow_and_failed_exec);
    TEST(large_cache_keeps_capacity);
    TEST(cat_stack_scatter_typed);
    TEST(integer_min_and_idiv_edges);
    TEST(complex_fill);
    TEST(fused_away_input_errors);
    TEST(duplicate_views_share_values);
    TEST(reductions_propagate_nan);
    TEST(safetensors_serialization);
    TEST(gguf_spec_layout);
    TEST(safetensors_rejects_malformed);
    TEST(gguf_rejects_malformed);
    TEST(tensor_from_url_api);

    printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    cml_ir_reset_global_context();
    return (tests_passed == tests_run) ? 0 : 1;
}
