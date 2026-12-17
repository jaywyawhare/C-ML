#include "nn/layers/layernorm2d.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"

/**
 * Channels-first LayerNorm (ConvNeXt/Detectron2 LayerNorm2d): normalize each [N, :, H, W] channel
 * vector over C, then the optional per-channel affine. Expects 4D [N,C,H,W]; NULL on mismatch.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* layernorm2d_forward(Module* module, Tensor* input) {
    LayerNorm2d* ln = (LayerNorm2d*)module;

    if (!ln || !input)
        return NULL;
    if (input->ndim != 4) {
        LOG_ERROR("LayerNorm2d expects 4D input [N, C, H, W], got %dD", input->ndim);
        return NULL;
    }
    if (input->shape[1] != ln->num_channels) {
        LOG_ERROR("LayerNorm2d: input channels (%d) doesn't match num_channels (%d)",
                  input->shape[1], ln->num_channels);
        return NULL;
    }

    int stat[]          = {input->shape[0], 1, input->shape[2], input->shape[3]};
    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* eps_tensor = tensor_full(stat, 4, &config, ln->eps);
    if (!eps_tensor)
        return NULL;

    Tensor* mean = uop_reshape_to(uop_mean_dim(input, 1, false), stat, 4);
    Tensor* diff = uop_sub(input, uop_expand_to(mean, input->shape, 4));
    Tensor* var  = uop_reshape_to(uop_mean_dim(uop_mul(diff, diff), 1, false), stat, 4);
    Tensor* std  = uop_sqrt(uop_add(var, eps_tensor));
    tensor_free(eps_tensor);
    Tensor* normalized = uop_div(diff, uop_expand_to(std, input->shape, 4));
    if (!normalized)
        return NULL;

    return nn_norm_affine(normalized, ln->weight, ln->bias, input->shape, 4, 1);
}

/**
 * Free the LayerNorm2d module; affine parameters are released by module_free.
 * @param module (Module*)
 * @return (void)
 */
static void layernorm2d_free(Module* module) {
    if (module)
        cml_free(module);
}

/**
 * Construct a LayerNorm2d layer over num_channels; allocates weight/bias when affine.
 * eps falls back to 1e-5 if non-positive. Returns NULL on failure.
 * @param num_channels (int)
 * @param eps (float)
 * @param affine (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (LayerNorm2d*)
 */
LayerNorm2d* nn_layernorm2d(int num_channels, float eps, bool affine, DType dtype,
                            DeviceType device) {
    LayerNorm2d* ln = cml_malloc(sizeof(LayerNorm2d));
    if (!ln)
        return NULL;

    if (module_init((Module*)ln, "LayerNorm2d", layernorm2d_forward, layernorm2d_free) != 0) {
        cml_free(ln);
        return NULL;
    }

    ln->num_channels = num_channels;
    ln->eps          = eps > 0.0f ? eps : 1e-5f;
    ln->affine       = affine;

    if (affine) {
        if (nn_add_affine_params((Module*)ln, num_channels, dtype, device, &ln->weight,
                                 &ln->bias) != 0)
            return NULL;
    } else {
        ln->weight = NULL;
        ln->bias   = NULL;
    }

    return ln;
}
