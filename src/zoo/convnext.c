#include "zoo/convnext.h"
#include "zoo/zoo.h"
#include "tensor/tensor_views.h"
#include "nn/layers.h"
#include "nn/init.h"
#include "autograd/forward_ops.h"
#include "core/logging.h"
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Config for ConvNeXt-Tiny (dims 96-192-384-768, depths 3-3-9-3).
 * @return (ConvNeXtConfig)
 */
ConvNeXtConfig cml_zoo_convnext_config_tiny(void) {
    ConvNeXtConfig cfg = {.dims = {96, 192, 384, 768}, .depths = {3, 3, 9, 3}};
    return cfg;
}

/**
 * Config for ConvNeXt-Small (dims 96-192-384-768, depths 3-3-27-3).
 * @return (ConvNeXtConfig)
 */
ConvNeXtConfig cml_zoo_convnext_config_small(void) {
    ConvNeXtConfig cfg = {.dims = {96, 192, 384, 768}, .depths = {3, 3, 27, 3}};
    return cfg;
}

/**
 * Config for ConvNeXt-Base (dims 128-256-512-1024, depths 3-3-27-3).
 * @return (ConvNeXtConfig)
 */
ConvNeXtConfig cml_zoo_convnext_config_base(void) {
    ConvNeXtConfig cfg = {.dims = {128, 256, 512, 1024}, .depths = {3, 3, 27, 3}};
    return cfg;
}

/**
 * Config for ConvNeXt-Large (dims 192-384-768-1536, depths 3-3-27-3).
 * @return (ConvNeXtConfig)
 */
ConvNeXtConfig cml_zoo_convnext_config_large(void) {
    ConvNeXtConfig cfg = {.dims = {192, 384, 768, 1536}, .depths = {3, 3, 27, 3}};
    return cfg;
}

/**
 * Build a 7x7 depthwise conv (groups == channels) with same-size padding.
 * @param channels (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Conv2d*)
 */
static Conv2d* depthwise_conv7x7(int channels, DType dtype, DeviceType device) {
    Conv2d* conv = nn_conv2d(channels, channels, 7, 1, 3, 1, true, dtype, device);
    if (conv) {
        conv->groups = channels;
        nn_init_kaiming(conv->weight->tensor, 1, 7 * 7);
    }
    return conv;
}

typedef struct {
    Module base;
    Conv2d* dwconv;
    Sequential* path;
    Parameter* layer_scale;
} ConvNeXtBlock;

/**
 * Forward for a ConvNeXt block: dwconv, channels-last LN/MLP, layer scale, then residual add.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* convnext_block_forward(Module* module, Tensor* input) {
    ConvNeXtBlock* block = (ConvNeXtBlock*)module;
    if (!block || !input)
        return NULL;

    Tensor* x = module_forward((Module*)block->dwconv, input);
    if (!x)
        return NULL;

    int to_nhwc[] = {0, 2, 3, 1};
    x             = tensor_permute(x, to_nhwc, 4);
    if (!x)
        return NULL;

    x = module_forward((Module*)block->path, x);
    if (!x)
        return NULL;

    int to_nchw[] = {0, 3, 1, 2};
    x             = tensor_permute(x, to_nchw, 4);
    if (!x)
        return NULL;

    x = tensor_mul(x, block->layer_scale->tensor);
    if (!x)
        return NULL;

    return tensor_add(x, input);
}

/**
 * Free a ConvNeXt block's depthwise conv and channels-last path.
 * @param module (Module*)
 * @return (void)
 */
static void convnext_block_free(Module* module) {
    ConvNeXtBlock* block = (ConvNeXtBlock*)module;
    if (!block)
        return;
    if (block->dwconv)
        module_free((Module*)block->dwconv);
    if (block->path)
        module_free((Module*)block->path);
    cml_free(block);
}

/**
 * Build one ConvNeXt block: depthwise 7x7 -> LN -> Linear 4x -> GELU -> Linear -> layer scale.
 * @param dim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_convnext_block(int dim, DType dtype, DeviceType device) {
    ConvNeXtBlock* block = cml_malloc(sizeof(ConvNeXtBlock));
    if (!block)
        return NULL;

    if (module_init((Module*)block, "ConvNeXtBlock", convnext_block_forward, convnext_block_free) !=
        0) {
        cml_free(block);
        return NULL;
    }

    int hidden = dim * 4;

    block->dwconv      = depthwise_conv7x7(dim, dtype, device);
    block->path        = nn_sequential();
    block->layer_scale = NULL;
    if (!block->dwconv || !block->path) {
        module_free((Module*)block);
        return NULL;
    }

    sequential_add(block->path, (Module*)nn_layernorm(dim, 1e-6f, true, dtype, device));
    sequential_add(block->path, (Module*)nn_linear(dim, hidden, dtype, device, true));
    sequential_add(block->path, (Module*)nn_gelu(false));
    sequential_add(block->path, (Module*)nn_linear(hidden, dim, dtype, device, true));

    TensorConfig tcfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    int scale_shape[] = {dim, 1, 1};
    Tensor* scale     = tensor_full(scale_shape, 3, &tcfg, 1e-6f);
    if (!scale || module_add_parameter((Module*)block, scale, "layer_scale", true) != 0) {
        if (scale)
            tensor_free(scale);
        module_free((Module*)block);
        return NULL;
    }
    block->layer_scale = module_get_parameter((Module*)block, "layer_scale");

    zoo_adopt_params((Module*)block, (Module*)block->dwconv, "dwconv");
    zoo_adopt_params((Module*)block, (Module*)block->path, "block");

    return (Module*)block;
}

/**
 * Build a stage-transition downsampler: LN2d then a stride-2 2x2 conv (in_dim -> out_dim).
 * @param in_dim (int)
 * @param out_dim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_downsample(int in_dim, int out_dim, DType dtype, DeviceType device) {
    Sequential* ds = nn_sequential();
    if (!ds)
        return NULL;

    sequential_add(ds, (Module*)nn_layernorm2d(in_dim, 1e-6f, true, dtype, device));
    sequential_add(ds, (Module*)nn_conv2d(in_dim, out_dim, 2, 2, 0, 1, true, dtype, device));

    return (Module*)ds;
}

/**
 * Assemble a full ConvNeXt classifier from @p cfg: patchify stem, four stages of blocks
 * with downsampling, then global pool and a linear head over @p num_classes (default 1000).
 * @param cfg (const ConvNeXtConfig*)
 * @param num_classes (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_convnext_create(const ConvNeXtConfig* cfg, int num_classes, DType dtype,
                                DeviceType device) {
    if (!cfg)
        return NULL;
    if (num_classes <= 0)
        num_classes = 1000;

    Sequential* model = nn_sequential();
    if (!model)
        return NULL;

    sequential_add(model, (Module*)nn_conv2d(3, cfg->dims[0], 4, 4, 0, 1, true, dtype, device));
    sequential_add(model, (Module*)nn_layernorm2d(cfg->dims[0], 1e-6f, true, dtype, device));

    for (int stage = 0; stage < 4; stage++) {
        if (stage > 0)
            sequential_add(
                model, create_downsample(cfg->dims[stage - 1], cfg->dims[stage], dtype, device));

        for (int b = 0; b < cfg->depths[stage]; b++)
            sequential_add(model, create_convnext_block(cfg->dims[stage], dtype, device));
    }

    sequential_add(model, (Module*)nn_adaptive_avgpool2d(1, 1));
    sequential_add(model, (Module*)nn_flatten(1, -1));
    sequential_add(model, (Module*)nn_layernorm(cfg->dims[3], 1e-6f, true, dtype, device));
    sequential_add(model, (Module*)nn_linear(cfg->dims[3], num_classes, dtype, device, true));

    LOG_INFO("Created ConvNeXt (%d-%d-%d-%d, %d classes)", cfg->dims[0], cfg->dims[1], cfg->dims[2],
             cfg->dims[3], num_classes);
    return (Module*)model;
}
