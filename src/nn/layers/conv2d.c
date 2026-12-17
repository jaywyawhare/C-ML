#include "nn/layers/conv2d.h"
#include "nn/init.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "autograd/forward_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * torch.nn.Conv2d forward: grouped cross-correlation of a 4D input [N, C_in, H, W] with the
 * weight via uop_conv2d. Validates rank/channels; returns NULL on mismatch or op failure.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* conv2d_forward(Module* module, Tensor* input) {
    Conv2d* conv2d = (Conv2d*)module;

    if (!conv2d || !input)
        return NULL;
    if (input->ndim != 4) {
        LOG_ERROR("Conv2d expects 4D input [batch, in_channels, height, width], got %dD",
                  input->ndim);
        return NULL;
    }

    Parameter* weight_param = conv2d->weight;
    Parameter* bias_param   = conv2d->bias;

    if (!weight_param || !weight_param->tensor) {
        LOG_ERROR("Conv2d missing weight parameter");
        return NULL;
    }

    Tensor* weight = weight_param->tensor;

    int in_channels  = input->shape[1];
    int out_channels = weight->shape[0];
    if (in_channels != conv2d->in_channels || out_channels != conv2d->out_channels) {
        LOG_ERROR("Conv2d: weight dimensions don't match layer configuration");
        return NULL;
    }
    int stride_h   = conv2d->stride[0];
    int stride_w   = conv2d->stride[1];
    int padding_h  = conv2d->padding[0];
    int padding_w  = conv2d->padding[1];
    int dilation_h = conv2d->dilation[0];
    int dilation_w = conv2d->dilation[1];
    Conv2DParams conv_params;
    int stride_arr[]   = {stride_h, stride_w};
    int padding_arr[]  = {padding_h, padding_w};
    int dilation_arr[] = {dilation_h, dilation_w};

    conv_params.stride   = stride_arr;
    conv_params.padding  = padding_arr;
    conv_params.dilation = dilation_arr;
    conv_params.groups   = conv2d->groups;

    Tensor* bias = NULL;
    if (conv2d->use_bias && bias_param && bias_param->tensor) {
        bias = bias_param->tensor;
    }
    Tensor* output = uop_conv2d(input, weight, bias, &conv_params);

    if (!output) {
        LOG_ERROR("Failed 2D convolution using uop_conv2d");
        return NULL;
    }

    return output;
}

/**
 * Free the Conv2d module; owned parameters are released by module_free.
 * @param module (Module*)
 * @return (void)
 */
static void conv2d_free(Module* module) {
    Conv2d* conv2d = (Conv2d*)module;
    if (!conv2d)
        return;

    cml_free(conv2d);
}

/**
 * Construct a square-kernel grouped Conv2d with weight [out, in/groups, k, k], Kaiming-init.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param groups (int)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Conv2d*)
 */
Conv2d* nn_conv2d_grouped(int in_channels, int out_channels, int kernel_size, int stride,
                          int padding, int dilation, int groups, bool use_bias, DType dtype,
                          DeviceType device) {
    if (groups < 1 || in_channels % groups != 0 || out_channels % groups != 0) {
        LOG_ERROR("Conv2d: channels (%d -> %d) not divisible by groups (%d)", in_channels,
                  out_channels, groups);
        return NULL;
    }
    Conv2d* conv2d = cml_malloc(sizeof(Conv2d));
    if (!conv2d)
        return NULL;

    if (module_init((Module*)conv2d, "Conv2d", conv2d_forward, conv2d_free) != 0) {
        cml_free(conv2d);
        return NULL;
    }

    conv2d->in_channels    = in_channels;
    conv2d->out_channels   = out_channels;
    conv2d->kernel_size[0] = kernel_size;
    conv2d->kernel_size[1] = kernel_size;
    conv2d->stride[0]      = stride;
    conv2d->stride[1]      = stride;
    conv2d->padding[0]     = padding;
    conv2d->padding[1]     = padding;
    conv2d->dilation[0]    = dilation;
    conv2d->dilation[1]    = dilation;
    conv2d->use_bias       = use_bias;
    conv2d->groups         = groups;
    int weight_shape[]     = {out_channels, in_channels / groups, kernel_size, kernel_size};
    TensorConfig config =
        (TensorConfig){.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* weight = tensor_empty(weight_shape, 4, &config);
    if (!weight) {
        module_free((Module*)conv2d);
        return NULL;
    }
    nn_init_kaiming(weight, in_channels / groups, kernel_size * kernel_size);

    if (module_add_parameter((Module*)conv2d, weight, "weight", true) != 0) {
        tensor_free(weight);
        module_free((Module*)conv2d);
        return NULL;
    }

    conv2d->weight = module_get_parameter((Module*)conv2d, "weight");
    if (use_bias) {
        conv2d->bias = nn_add_bias_param((Module*)conv2d, out_channels, dtype, device, NULL);
        if (!conv2d->bias)
            return NULL;
        nn_init_bias(conv2d->bias->tensor, in_channels / groups * kernel_size * kernel_size);
    } else {
        conv2d->bias = NULL;
    }

    return conv2d;
}

/**
 * Construct a square-kernel Conv2d with groups=1.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Conv2d*)
 */
Conv2d* nn_conv2d(int in_channels, int out_channels, int kernel_size, int stride, int padding,
                  int dilation, bool use_bias, DType dtype, DeviceType device) {
    return nn_conv2d_grouped(in_channels, out_channels, kernel_size, stride, padding, dilation, 1,
                             use_bias, dtype, device);
}
