#include "zoo/efficientnet.h"
#include "zoo/zoo.h"
#include "nn.h"
#include "nn/layers.h"
#include "nn/model_io.h"
#include "nn/init.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "autograd/forward_ops.h"
#include "alloc/cml_allocator.h"

static const EfficientNetBlockConfig b0_blocks[] = {
    {1, 32, 16, 3, 1, 1, 4},   {6, 16, 24, 3, 2, 2, 4},  {6, 24, 40, 5, 2, 2, 4},
    {6, 40, 80, 3, 2, 3, 4},   {6, 80, 112, 5, 1, 3, 4}, {6, 112, 192, 5, 2, 4, 4},
    {6, 192, 320, 3, 1, 1, 4},
};

typedef struct {
    Module base;
    Sequential* features;
    Sequential* se;
    Sequential* project;
    bool use_residual;
} MBConvBlock;

/**
 * MBConv forward: expand+depthwise, SE gate, project, identity residual when shape-preserving.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mbconv_forward(Module* module, Tensor* input) {
    MBConvBlock* block = (MBConvBlock*)module;
    if (!block || !input)
        return NULL;

    Tensor* x = module_forward((Module*)block->features, input);
    if (!x)
        return NULL;

    Tensor* gate = module_forward((Module*)block->se, x);
    if (!gate)
        return NULL;

    x = tensor_mul(x, gate);
    if (!x)
        return NULL;

    x = module_forward((Module*)block->project, x);
    if (!x)
        return NULL;

    return block->use_residual ? tensor_add(x, input) : x;
}

/**
 * Free an MBConv block's feature, SE and projection stacks.
 * @param module (Module*)
 * @return (void)
 */
static void mbconv_free(Module* module) {
    MBConvBlock* block = (MBConvBlock*)module;
    if (!block)
        return;
    if (block->features)
        module_free((Module*)block->features);
    if (block->se)
        module_free((Module*)block->se);
    if (block->project)
        module_free((Module*)block->project);
    cml_free(block);
}

/**
 * Append an MBConv block: optional 1x1 expand, depthwise conv, SE gate, 1x1 project, residual.
 * @param model (Sequential*)
 * @param in_ch (int)
 * @param out_ch (int)
 * @param expand_ratio (int)
 * @param kernel_size (int)
 * @param stride (int)
 * @param se_ratio (int)
 * @param bn_eps (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (void)
 */
static void add_mbconv(Sequential* model, int in_ch, int out_ch, int expand_ratio, int kernel_size,
                       int stride, int se_ratio, float bn_eps, DType dtype, DeviceType device) {
    int expanded = in_ch * expand_ratio;
    int padding  = kernel_size / 2;

    MBConvBlock* block = cml_malloc(sizeof(MBConvBlock));
    if (!block)
        return;
    if (module_init((Module*)block, "MBConv", mbconv_forward, mbconv_free) != 0) {
        cml_free(block);
        return;
    }
    block->use_residual = stride == 1 && in_ch == out_ch;
    block->features     = nn_sequential();
    block->se           = nn_sequential();
    block->project      = nn_sequential();
    if (!block->features || !block->se || !block->project) {
        module_free((Module*)block);
        return;
    }

    if (expand_ratio != 1) {
        sequential_add(block->features,
                       (Module*)nn_conv2d(in_ch, expanded, 1, 1, 0, 1, false, dtype, device));
        sequential_add(block->features,
                       (Module*)nn_batchnorm2d(expanded, bn_eps, 0.1f, true, true, dtype, device));
        sequential_add(block->features, (Module*)nn_silu());
    }

    sequential_add(block->features,
                   (Module*)nn_conv2d_grouped(expanded, expanded, kernel_size, stride, padding, 1,
                                              expanded, false, dtype, device));
    sequential_add(block->features,
                   (Module*)nn_batchnorm2d(expanded, bn_eps, 0.1f, true, true, dtype, device));
    sequential_add(block->features, (Module*)nn_silu());

    int se_channels = in_ch / se_ratio;
    if (se_channels < 1)
        se_channels = 1;
    sequential_add(block->se, (Module*)nn_adaptive_avgpool2d(1, 1));
    sequential_add(block->se,
                   (Module*)nn_conv2d(expanded, se_channels, 1, 1, 0, 1, true, dtype, device));
    sequential_add(block->se, (Module*)nn_silu());
    sequential_add(block->se,
                   (Module*)nn_conv2d(se_channels, expanded, 1, 1, 0, 1, true, dtype, device));
    sequential_add(block->se, (Module*)nn_sigmoid());

    sequential_add(block->project,
                   (Module*)nn_conv2d(expanded, out_ch, 1, 1, 0, 1, false, dtype, device));
    sequential_add(block->project,
                   (Module*)nn_batchnorm2d(out_ch, bn_eps, 0.1f, true, true, dtype, device));

    module_adopt((Module*)block, (Module*)block->features, "block");
    module_adopt((Module*)block, (Module*)block->se, "se");
    module_adopt((Module*)block, (Module*)block->project, "project");

    if (sequential_add(model, (Module*)block) != 0)
        module_free((Module*)block);
}

/**
 * Scale channel count by @p width_mult and round to the nearest multiple of 8 (min 8).
 * @param c (int)
 * @param width_mult (float)
 * @return (int)
 */
static int round_channels(int c, float width_mult) {
    float v     = (float)c * width_mult;
    int divisor = 8;
    int rounded = ((int)(v + (float)divisor / 2.0f) / divisor) * divisor;
    if (rounded < divisor)
        rounded = divisor;
    if ((float)rounded < 0.9f * v)
        rounded += divisor;
    return rounded;
}

/**
 * Scale a stage's block repeat count by @p depth_mult (ceil, min 1).
 * @param n (int)
 * @param depth_mult (float)
 * @return (int)
 */
static int scale_depth(int n, float depth_mult) {
    int scaled = (int)ceilf((float)n * depth_mult);
    return scaled < 1 ? 1 : scaled;
}

/**
 * Build an EfficientNet (torchvision layout) by compound-scaling the B0 block template.
 * @param cfg (const EfficientNetConfig*)
 * @return (Module*)
 */
static Module* build_efficientnet(const EfficientNetConfig* cfg) {
    float eps         = cfg->bn_eps > 0.0f ? cfg->bn_eps : 1e-5f;
    DType dtype       = cfg->dtype;
    DeviceType device = cfg->device;
    Sequential* model = nn_sequential();
    if (!model)
        return NULL;

    int stem_out = round_channels(32, cfg->width_mult);
    sequential_add(model, (Module*)nn_conv2d(3, stem_out, 3, 2, 1, 1, false, dtype, device));
    sequential_add(model, (Module*)nn_batchnorm2d(stem_out, eps, 0.1f, true, true, dtype, device));
    sequential_add(model, (Module*)nn_silu());

    int num_stages = (int)(sizeof(b0_blocks) / sizeof(b0_blocks[0]));
    int prev_out   = stem_out;
    for (int s = 0; s < num_stages; s++) {
        const EfficientNetBlockConfig* blk = &b0_blocks[s];
        int stage_out                      = round_channels(blk->out_channels, cfg->width_mult);
        int num_reps                       = scale_depth(blk->num_blocks, cfg->depth_mult);
        for (int b = 0; b < num_reps; b++)
            add_mbconv(model, b == 0 ? prev_out : stage_out, stage_out, blk->expand_ratio,
                       blk->kernel_size, b == 0 ? blk->stride : 1, blk->se_ratio, eps, dtype,
                       device);
        prev_out = stage_out;
    }

    int head_out = 4 * prev_out;
    sequential_add(model, (Module*)nn_conv2d(prev_out, head_out, 1, 1, 0, 1, false, dtype, device));
    sequential_add(model, (Module*)nn_batchnorm2d(head_out, eps, 0.1f, true, true, dtype, device));
    sequential_add(model, (Module*)nn_silu());
    sequential_add(model, (Module*)nn_adaptive_avgpool2d(1, 1));
    sequential_add(model, (Module*)nn_flatten(1, -1));
    sequential_add(model, (Module*)nn_dropout(cfg->dropout_rate, false));
    sequential_add(model,
                   (Module*)nn_linear(head_out, cfg->num_classes > 0 ? cfg->num_classes : 1000,
                                      dtype, device, true));
    LOG_INFO("Created EfficientNet (width %.2f, depth %.2f): %d classes", cfg->width_mult,
             cfg->depth_mult, cfg->num_classes);
    return (Module*)model;
}

/**
 * torchvision efficientnet_b<i> config: width/depth multipliers, dropout and BatchNorm eps
 * (1e-3 for B5-B7, default 1e-5 otherwise).
 * @param variant (int)
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
static EfficientNetConfig variant_config(int variant, int num_classes) {
    static const float spec[8][3] = {{1.0f, 1.0f, 0.2f}, {1.0f, 1.1f, 0.2f}, {1.1f, 1.2f, 0.3f},
                                     {1.2f, 1.4f, 0.3f}, {1.4f, 1.8f, 0.4f}, {1.6f, 2.2f, 0.4f},
                                     {1.8f, 2.6f, 0.5f}, {2.0f, 3.1f, 0.5f}};
    EfficientNetConfig cfg        = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                                     .dropout_rate = spec[variant][2],
                                     .width_mult   = spec[variant][0],
                                     .depth_mult   = spec[variant][1],
                                     .bn_eps       = variant >= 5 ? 1e-3f : 1e-5f,
                                     .dtype        = DTYPE_FLOAT32,
                                     .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build from @p config, or from the default config of @p variant when it is NULL.
 * @param config (const EfficientNetConfig*)
 * @param variant (int)
 * @return (Module*)
 */
static Module* build_variant(const EfficientNetConfig* config, int variant) {
    EfficientNetConfig cfg = config ? *config : variant_config(variant, 1000);
    return build_efficientnet(&cfg);
}

/**
 * EfficientNet-B0 config (width 1.0, depth 1.0, dropout 0.2).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b0_config(int num_classes) {
    return variant_config(0, num_classes);
}

/**
 * Build EfficientNet-B0; @p config (width/depth/eps/classes) defaults to efficientnet_b0_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b0(const EfficientNetConfig* config) {
    return build_variant(config, 0);
}

/**
 * EfficientNet-B1 config (width 1.0, depth 1.1, dropout 0.2).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b1_config(int num_classes) {
    return variant_config(1, num_classes);
}

/**
 * Build EfficientNet-B1; @p config (width/depth/eps/classes) defaults to efficientnet_b1_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b1(const EfficientNetConfig* config) {
    return build_variant(config, 1);
}

/**
 * EfficientNet-B2 config (width 1.1, depth 1.2, dropout 0.3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b2_config(int num_classes) {
    return variant_config(2, num_classes);
}

/**
 * Build EfficientNet-B2; @p config (width/depth/eps/classes) defaults to efficientnet_b2_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b2(const EfficientNetConfig* config) {
    return build_variant(config, 2);
}

/**
 * EfficientNet-B3 config (width 1.2, depth 1.4, dropout 0.3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b3_config(int num_classes) {
    return variant_config(3, num_classes);
}

/**
 * Build EfficientNet-B3; @p config (width/depth/eps/classes) defaults to efficientnet_b3_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b3(const EfficientNetConfig* config) {
    return build_variant(config, 3);
}

/**
 * EfficientNet-B4 config (width 1.4, depth 1.8, dropout 0.4).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b4_config(int num_classes) {
    return variant_config(4, num_classes);
}

/**
 * Build EfficientNet-B4; @p config (width/depth/eps/classes) defaults to efficientnet_b4_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b4(const EfficientNetConfig* config) {
    return build_variant(config, 4);
}

/**
 * EfficientNet-B5 config (width 1.6, depth 2.2, dropout 0.4, BN eps 1e-3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b5_config(int num_classes) {
    return variant_config(5, num_classes);
}

/**
 * Build EfficientNet-B5; @p config (width/depth/eps/classes) defaults to efficientnet_b5_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b5(const EfficientNetConfig* config) {
    return build_variant(config, 5);
}

/**
 * EfficientNet-B6 config (width 1.8, depth 2.6, dropout 0.5, BN eps 1e-3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b6_config(int num_classes) {
    return variant_config(6, num_classes);
}

/**
 * Build EfficientNet-B6; @p config (width/depth/eps/classes) defaults to efficientnet_b6_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b6(const EfficientNetConfig* config) {
    return build_variant(config, 6);
}

/**
 * EfficientNet-B7 config (width 2.0, depth 3.1, dropout 0.5, BN eps 1e-3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b7_config(int num_classes) {
    return variant_config(7, num_classes);
}

/**
 * Build EfficientNet-B7; @p config (width/depth/eps/classes) defaults to efficientnet_b7_config.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b7(const EfficientNetConfig* config) {
    return build_variant(config, 7);
}
