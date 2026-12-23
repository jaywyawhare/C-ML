#include "nn/layers/pooling.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "tensor/dtype_access.h"
#include "autograd/forward_ops.h"
#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "core/logging.h"
#include "autograd/autograd.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * torch.nn.MaxPool2d forward over 4D [N,C,H,W] via uop_maxpool2d; NULL on bad rank
 * or non-positive output size.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* maxpool2d_forward(Module* module, Tensor* input) {
    MaxPool2d* pool = (MaxPool2d*)module;

    if (!pool || !input)
        return NULL;
    if (input->ndim != 4) {
        LOG_ERROR("MaxPool2d expects 4D input [batch, channels, height, width], got %dD",
                  input->ndim);
        return NULL;
    }

    int in_height = input->shape[2];
    int in_width  = input->shape[3];

    int kernel_h   = pool->kernel_size[0];
    int kernel_w   = pool->kernel_size[1];
    int stride_h   = pool->stride[0];
    int stride_w   = pool->stride[1];
    int padding_h  = pool->padding[0];
    int padding_w  = pool->padding[1];
    int dilation_h = pool->dilation[0];
    int dilation_w = pool->dilation[1];

    int out_height =
        cml_pool_out_dim(in_height, kernel_h, stride_h, padding_h, dilation_h, pool->ceil_mode);
    int out_width =
        cml_pool_out_dim(in_width, kernel_w, stride_w, padding_w, dilation_w, pool->ceil_mode);
    if (out_height <= 0 || out_width <= 0)
        return NULL;

    Pool2DParams params = {
        .kernel_size       = {kernel_h, kernel_w},
        .stride            = {stride_h, stride_w},
        .padding           = {padding_h, padding_w},
        .dilation          = {dilation_h, dilation_w},
        .ceil_mode         = pool->ceil_mode,
        .count_include_pad = false,
    };
    return uop_maxpool2d(input, &params);
}

/**
 * Free the MaxPool2d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void maxpool2d_free(Module* module) { cml_free(module); }

/**
 * Construct a square-window MaxPool2d; stride/dilation <= 0 default to kernel_size/1. NULL on
 * failure.
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param ceil_mode (bool)
 * @return (MaxPool2d*)
 */
MaxPool2d* nn_maxpool2d(int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    MaxPool2d* pool = cml_malloc(sizeof(MaxPool2d));
    if (!pool)
        return NULL;

    if (module_init((Module*)pool, "MaxPool2d", maxpool2d_forward, maxpool2d_free) != 0) {
        cml_free(pool);
        return NULL;
    }

    pool->kernel_size[0] = kernel_size;
    pool->kernel_size[1] = kernel_size;
    pool->stride[0]      = stride > 0 ? stride : kernel_size;
    pool->stride[1]      = stride > 0 ? stride : kernel_size;
    pool->padding[0]     = padding;
    pool->padding[1]     = padding;
    pool->dilation[0]    = dilation > 0 ? dilation : 1;
    pool->dilation[1]    = dilation > 0 ? dilation : 1;
    pool->ceil_mode      = ceil_mode;

    return pool;
}

/**
 * torch.nn.AvgPool2d forward over 4D [N,C,H,W] via uop_avgpool2d, honoring count_include_pad.
 * NULL on bad rank or non-positive output size.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* avgpool2d_forward(Module* module, Tensor* input) {
    AvgPool2d* pool = (AvgPool2d*)module;

    if (!pool || !input)
        return NULL;
    if (input->ndim != 4) {
        LOG_ERROR("AvgPool2d expects 4D input [batch, channels, height, width], got %dD",
                  input->ndim);
        return NULL;
    }

    int in_height = input->shape[2];
    int in_width  = input->shape[3];

    int kernel_h   = pool->kernel_size[0];
    int kernel_w   = pool->kernel_size[1];
    int stride_h   = pool->stride[0];
    int stride_w   = pool->stride[1];
    int padding_h  = pool->padding[0];
    int padding_w  = pool->padding[1];
    int out_height = cml_pool_out_dim(in_height, kernel_h, stride_h, padding_h, 1, pool->ceil_mode);
    int out_width  = cml_pool_out_dim(in_width, kernel_w, stride_w, padding_w, 1, pool->ceil_mode);
    if (out_height <= 0 || out_width <= 0)
        return NULL;

    Pool2DParams params = {
        .kernel_size       = {kernel_h, kernel_w},
        .stride            = {stride_h, stride_w},
        .padding           = {padding_h, padding_w},
        .dilation          = {1, 1},
        .ceil_mode         = pool->ceil_mode,
        .count_include_pad = pool->count_include_pad,
    };
    return uop_avgpool2d(input, &params);
}

/**
 * Free the AvgPool2d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void avgpool2d_free(Module* module) { cml_free(module); }

/**
 * Construct a square-window AvgPool2d; stride <= 0 defaults to kernel_size. NULL on failure.
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param ceil_mode (bool)
 * @param count_include_pad (bool)
 * @return (AvgPool2d*)
 */
AvgPool2d* nn_avgpool2d(int kernel_size, int stride, int padding, bool ceil_mode,
                        bool count_include_pad) {
    AvgPool2d* pool = cml_malloc(sizeof(AvgPool2d));
    if (!pool)
        return NULL;

    if (module_init((Module*)pool, "AvgPool2d", avgpool2d_forward, avgpool2d_free) != 0) {
        cml_free(pool);
        return NULL;
    }

    pool->kernel_size[0]    = kernel_size;
    pool->kernel_size[1]    = kernel_size;
    pool->stride[0]         = stride > 0 ? stride : kernel_size;
    pool->stride[1]         = stride > 0 ? stride : kernel_size;
    pool->padding[0]        = padding;
    pool->padding[1]        = padding;
    pool->ceil_mode         = ceil_mode;
    pool->count_include_pad = count_include_pad;

    return pool;
}

/**
 * torch.nn.MaxPool3d forward over a float [N,C,D,H,W] tensor; NULL on any other rank or dtype.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* maxpool3d_forward(Module* module, Tensor* input) {
    MaxPool3d* pool = (MaxPool3d*)module;
    if (!input || input->ndim != 5 || !cml_dtype_is_float(input->dtype))
        return NULL;
    return uop_pool_nd(input, 3, pool->kernel_size, pool->stride, pool->padding, pool->dilation,
                       pool->ceil_mode, false, true);
}

/**
 * Free the MaxPool3d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void maxpool3d_free(Module* module) { cml_free(module); }

/**
 * Construct a cubic-window MaxPool3d; stride/dilation <= 0 default to kernel_size/1. NULL on
 * failure.
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param ceil_mode (bool)
 * @return (MaxPool3d*)
 */
MaxPool3d* nn_maxpool3d(int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    MaxPool3d* pool = cml_malloc(sizeof(MaxPool3d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "MaxPool3d", maxpool3d_forward, maxpool3d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    for (int i = 0; i < 3; i++) {
        pool->kernel_size[i] = kernel_size;
        pool->stride[i]      = stride > 0 ? stride : kernel_size;
        pool->padding[i]     = padding;
        pool->dilation[i]    = dilation > 0 ? dilation : 1;
    }
    pool->ceil_mode = ceil_mode;
    return pool;
}

/**
 * torch.nn.AvgPool3d forward over a float [N,C,D,H,W] tensor; NULL on any other rank or dtype.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* avgpool3d_forward(Module* module, Tensor* input) {
    AvgPool3d* pool = (AvgPool3d*)module;
    if (!input || input->ndim != 5 || !cml_dtype_is_float(input->dtype))
        return NULL;
    return uop_pool_nd(input, 3, pool->kernel_size, pool->stride, pool->padding, NULL,
                       pool->ceil_mode, pool->count_include_pad, false);
}

/**
 * Free the AvgPool3d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void avgpool3d_free(Module* module) { cml_free(module); }

/**
 * Construct a cubic-window AvgPool3d; stride <= 0 defaults to kernel_size. NULL on failure.
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param ceil_mode (bool)
 * @param count_include_pad (bool)
 * @return (AvgPool3d*)
 */
AvgPool3d* nn_avgpool3d(int kernel_size, int stride, int padding, bool ceil_mode,
                        bool count_include_pad) {
    AvgPool3d* pool = cml_malloc(sizeof(AvgPool3d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "AvgPool3d", avgpool3d_forward, avgpool3d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    for (int i = 0; i < 3; i++) {
        pool->kernel_size[i] = kernel_size;
        pool->stride[i]      = stride > 0 ? stride : kernel_size;
        pool->padding[i]     = padding;
    }
    pool->ceil_mode         = ceil_mode;
    pool->count_include_pad = count_include_pad;
    return pool;
}

/**
 * torch.nn.MaxPool1d forward over a float [N,C,L] tensor; NULL on any other rank or dtype.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* maxpool1d_forward(Module* module, Tensor* input) {
    MaxPool1d* pool = (MaxPool1d*)module;
    if (!input || input->ndim != 3 || !cml_dtype_is_float(input->dtype))
        return NULL;
    return uop_pool_nd(input, 1, &pool->kernel_size, &pool->stride, &pool->padding, &pool->dilation,
                       pool->ceil_mode, false, true);
}

/**
 * Free the MaxPool1d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void maxpool1d_free(Module* module) { cml_free(module); }

/**
 * Construct a MaxPool1d; stride/dilation <= 0 default to kernel_size/1. NULL on failure.
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param ceil_mode (bool)
 * @return (MaxPool1d*)
 */
MaxPool1d* nn_maxpool1d(int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    MaxPool1d* pool = cml_malloc(sizeof(MaxPool1d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "MaxPool1d", maxpool1d_forward, maxpool1d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    pool->kernel_size = kernel_size;
    pool->stride      = stride > 0 ? stride : kernel_size;
    pool->padding     = padding;
    pool->dilation    = dilation > 0 ? dilation : 1;
    pool->ceil_mode   = ceil_mode;
    return pool;
}

/**
 * torch.nn.AvgPool1d forward over a float [N,C,L] tensor; NULL on any other rank or dtype.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* avgpool1d_forward(Module* module, Tensor* input) {
    AvgPool1d* pool = (AvgPool1d*)module;
    if (!input || input->ndim != 3 || !cml_dtype_is_float(input->dtype))
        return NULL;
    return uop_pool_nd(input, 1, &pool->kernel_size, &pool->stride, &pool->padding, NULL,
                       pool->ceil_mode, pool->count_include_pad, false);
}

/**
 * Free the AvgPool1d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void avgpool1d_free(Module* module) { cml_free(module); }

/**
 * Construct an AvgPool1d; stride <= 0 defaults to kernel_size. NULL on failure.
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param ceil_mode (bool)
 * @param count_include_pad (bool)
 * @return (AvgPool1d*)
 */
AvgPool1d* nn_avgpool1d(int kernel_size, int stride, int padding, bool ceil_mode,
                        bool count_include_pad) {
    AvgPool1d* pool = cml_malloc(sizeof(AvgPool1d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "AvgPool1d", avgpool1d_forward, avgpool1d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    pool->kernel_size       = kernel_size;
    pool->stride            = stride > 0 ? stride : kernel_size;
    pool->padding           = padding;
    pool->ceil_mode         = ceil_mode;
    pool->count_include_pad = count_include_pad;
    return pool;
}

/**
 * Adaptive pooling of a float [N, C, spatial...] tensor; NULL on any other rank or dtype.
 * @param input (Tensor*)
 * @param nspatial (int)
 * @param output_size (const int*)
 * @param take_max (bool)
 * @return (Tensor*)
 */
static Tensor* adaptive_pool(Tensor* input, int nspatial, const int* output_size, bool take_max) {
    if (!input || input->ndim != nspatial + 2 || !cml_dtype_is_float(input->dtype))
        return NULL;
    return uop_adaptive_pool_nd(input, nspatial, output_size, take_max);
}

/**
 * torch.nn.AdaptiveAvgPool2d forward: average-pool to the layer's fixed output_size.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* adaptive_avgpool2d_forward(Module* module, Tensor* input) {
    return adaptive_pool(input, 2, ((AdaptiveAvgPool2d*)module)->output_size, false);
}

/**
 * Free the AdaptiveAvgPool2d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void adaptive_avgpool2d_free(Module* module) { cml_free(module); }

/**
 * Construct an AdaptiveAvgPool2d producing a fixed (output_h, output_w). NULL on failure.
 * @param output_h (int)
 * @param output_w (int)
 * @return (AdaptiveAvgPool2d*)
 */
AdaptiveAvgPool2d* nn_adaptive_avgpool2d(int output_h, int output_w) {
    AdaptiveAvgPool2d* pool = cml_malloc(sizeof(AdaptiveAvgPool2d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "AdaptiveAvgPool2d", adaptive_avgpool2d_forward,
                    adaptive_avgpool2d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    pool->output_size[0] = output_h;
    pool->output_size[1] = output_w;
    return pool;
}

/**
 * torch.nn.AdaptiveAvgPool1d forward: average-pool to the layer's fixed output_size.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* adaptive_avgpool1d_forward(Module* module, Tensor* input) {
    return adaptive_pool(input, 1, &((AdaptiveAvgPool1d*)module)->output_size, false);
}

/**
 * Free the AdaptiveAvgPool1d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void adaptive_avgpool1d_free(Module* module) { cml_free(module); }

/**
 * Construct an AdaptiveAvgPool1d producing a fixed output_size. NULL on failure.
 * @param output_size (int)
 * @return (AdaptiveAvgPool1d*)
 */
AdaptiveAvgPool1d* nn_adaptive_avgpool1d(int output_size) {
    AdaptiveAvgPool1d* pool = cml_malloc(sizeof(AdaptiveAvgPool1d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "AdaptiveAvgPool1d", adaptive_avgpool1d_forward,
                    adaptive_avgpool1d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    pool->output_size = output_size;
    return pool;
}

/**
 * torch.nn.AdaptiveMaxPool2d forward: max-pool to the layer's fixed output_size.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* adaptive_maxpool2d_forward(Module* module, Tensor* input) {
    return adaptive_pool(input, 2, ((AdaptiveMaxPool2d*)module)->output_size, true);
}

/**
 * Free the AdaptiveMaxPool2d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void adaptive_maxpool2d_free(Module* module) { cml_free(module); }

/**
 * Construct an AdaptiveMaxPool2d producing a fixed (output_h, output_w). NULL on failure.
 * @param output_h (int)
 * @param output_w (int)
 * @return (AdaptiveMaxPool2d*)
 */
AdaptiveMaxPool2d* nn_adaptive_maxpool2d(int output_h, int output_w) {
    AdaptiveMaxPool2d* pool = cml_malloc(sizeof(AdaptiveMaxPool2d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "AdaptiveMaxPool2d", adaptive_maxpool2d_forward,
                    adaptive_maxpool2d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    pool->output_size[0] = output_h;
    pool->output_size[1] = output_w;
    return pool;
}

/**
 * torch.nn.AdaptiveMaxPool1d forward: max-pool to the layer's fixed output_size.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* adaptive_maxpool1d_forward(Module* module, Tensor* input) {
    return adaptive_pool(input, 1, &((AdaptiveMaxPool1d*)module)->output_size, true);
}

/**
 * Free the AdaptiveMaxPool1d module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void adaptive_maxpool1d_free(Module* module) { cml_free(module); }

/**
 * Construct an AdaptiveMaxPool1d producing a fixed output_size. NULL on failure.
 * @param output_size (int)
 * @return (AdaptiveMaxPool1d*)
 */
AdaptiveMaxPool1d* nn_adaptive_maxpool1d(int output_size) {
    AdaptiveMaxPool1d* pool = cml_malloc(sizeof(AdaptiveMaxPool1d));
    if (!pool)
        return NULL;
    if (module_init((Module*)pool, "AdaptiveMaxPool1d", adaptive_maxpool1d_forward,
                    adaptive_maxpool1d_free) != 0) {
        cml_free(pool);
        return NULL;
    }
    pool->output_size = output_size;
    return pool;
}
