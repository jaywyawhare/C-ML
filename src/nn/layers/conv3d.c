#include "nn/layers/conv3d.h"
#include "nn/init.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * torch.nn.Conv3d forward: cross-correlate a 5D input [N, C_in, D, H, W] with the weight via
 * uop_conv3d. Returns NULL on non-5D input.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* conv3d_forward(Module* module, Tensor* input) {
    Conv3d* conv = (Conv3d*)module;
    if (!conv || !input)
        return NULL;
    if (input->ndim != 5) {
        LOG_ERROR("Conv3d expects 5D input [batch, channels, depth, height, width], got %dD",
                  input->ndim);
        return NULL;
    }
    if (!conv->weight || !conv->weight->tensor) {
        LOG_ERROR("Conv3d missing weight parameter");
        return NULL;
    }
    if (input->shape[1] != conv->in_channels) {
        LOG_ERROR("Conv3d: input channels (%d) doesn't match expected (%d)", input->shape[1],
                  conv->in_channels);
        return NULL;
    }

    Conv3DParams params = {
        .kernel_size = {conv->kernel_size[0], conv->kernel_size[1], conv->kernel_size[2]},
        .stride      = {conv->stride[0], conv->stride[1], conv->stride[2]},
        .padding     = {conv->padding[0], conv->padding[1], conv->padding[2]},
        .dilation    = {conv->dilation[0], conv->dilation[1], conv->dilation[2]},
        .use_bias    = conv->use_bias,
    };
    Tensor* bias = (conv->use_bias && conv->bias) ? conv->bias->tensor : NULL;
    return uop_conv3d(input, conv->weight->tensor, bias, &params);
}

/**
 * Free the Conv3d module; owned parameters are released by module_free.
 * @param module (Module*)
 * @return (void)
 */
static void conv3d_free(Module* module) {
    Conv3d* conv3d = (Conv3d*)module;
    if (!conv3d)
        return;

    cml_free(conv3d);
}

/**
 * Default weight initializer: Kaiming/He with fan-in over in_channels * kernel volume.
 * @param tensor (Tensor*)
 * @param in_channels (int)
 * @param kernel_size (int)
 * @return (void)
 */
static void kaiming_init_3d(Tensor* tensor, int in_channels, int kernel_size) {
    nn_init_kaiming(tensor, in_channels, kernel_size * kernel_size * kernel_size);
}

/**
 * Construct a cubic-kernel Conv3d (groups=1); weight is Kaiming-init, bias (zeros) added when
 * use_bias. Returns NULL on failure.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param kernel_size (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Conv3d*)
 */
Conv3d* nn_conv3d(int in_channels, int out_channels, int kernel_size, int stride, int padding,
                  int dilation, bool use_bias, DType dtype, DeviceType device) {
    Conv3d* conv3d = cml_malloc(sizeof(Conv3d));
    if (!conv3d)
        return NULL;

    if (module_init((Module*)conv3d, "Conv3d", conv3d_forward, conv3d_free) != 0) {
        cml_free(conv3d);
        return NULL;
    }

    conv3d->in_channels    = in_channels;
    conv3d->out_channels   = out_channels;
    conv3d->kernel_size[0] = kernel_size;
    conv3d->kernel_size[1] = kernel_size;
    conv3d->kernel_size[2] = kernel_size;
    conv3d->stride[0]      = stride;
    conv3d->stride[1]      = stride;
    conv3d->stride[2]      = stride;
    conv3d->padding[0]     = padding;
    conv3d->padding[1]     = padding;
    conv3d->padding[2]     = padding;
    conv3d->dilation[0]    = dilation;
    conv3d->dilation[1]    = dilation;
    conv3d->dilation[2]    = dilation;
    conv3d->use_bias       = use_bias;
    conv3d->groups         = 1;
    int weight_shape[]     = {out_channels, in_channels, kernel_size, kernel_size, kernel_size};
    TensorConfig config =
        (TensorConfig){.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* weight = tensor_empty(weight_shape, 5, &config);
    if (!weight) {
        module_free((Module*)conv3d);
        return NULL;
    }
    kaiming_init_3d(weight, in_channels, kernel_size);

    if (module_add_parameter((Module*)conv3d, weight, "weight", true) != 0) {
        tensor_free(weight);
        module_free((Module*)conv3d);
        return NULL;
    }

    conv3d->weight = module_get_parameter((Module*)conv3d, "weight");
    if (use_bias) {
        conv3d->bias = nn_add_bias_param((Module*)conv3d, out_channels, dtype, device, NULL);
        if (!conv3d->bias)
            return NULL;
    } else {
        conv3d->bias = NULL;
    }

    return conv3d;
}
