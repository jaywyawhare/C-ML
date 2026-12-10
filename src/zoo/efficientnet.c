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

/**
 * Baseline EfficientNet-B0 config (width 1.0, depth 1.0, dropout 0.2).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b0_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.2f,
                              .width_mult   = 1.0f,
                              .depth_mult   = 1.0f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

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
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (void)
 */
static void add_mbconv(Sequential* model, int in_ch, int out_ch, int expand_ratio, int kernel_size,
                       int stride, int se_ratio, DType dtype, DeviceType device) {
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
                       (Module*)nn_batchnorm2d(expanded, 1e-5f, 0.1f, true, true, dtype, device));
        sequential_add(block->features, (Module*)nn_silu());
    }

    Conv2d* dw =
        nn_conv2d(expanded, expanded, kernel_size, stride, padding, 1, false, dtype, device);
    if (dw) {
        dw->groups = expanded;
        nn_init_kaiming(dw->weight->tensor, 1, kernel_size * kernel_size);
    }
    sequential_add(block->features, (Module*)dw);
    sequential_add(block->features,
                   (Module*)nn_batchnorm2d(expanded, 1e-5f, 0.1f, true, true, dtype, device));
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
                   (Module*)nn_batchnorm2d(out_ch, 1e-5f, 0.1f, true, true, dtype, device));

    zoo_adopt_params((Module*)block, (Module*)block->features, "block");
    zoo_adopt_params((Module*)block, (Module*)block->se, "se");
    zoo_adopt_params((Module*)block, (Module*)block->project, "project");

    if (sequential_add(model, (Module*)block) != 0)
        module_free((Module*)block);
}

/**
 * Build the baseline EfficientNet-B0: conv stem, 7 MBConv stages, conv head and classifier.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b0(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b0_config(1000);

    Sequential* model = nn_sequential();

    sequential_add(model, (Module*)nn_conv2d(3, 32, 3, 2, 1, 1, false, cfg.dtype, cfg.device));
    sequential_add(model,
                   (Module*)nn_batchnorm2d(32, 1e-5f, 0.1f, true, true, cfg.dtype, cfg.device));
    sequential_add(model, (Module*)nn_silu());

    int num_stages = sizeof(b0_blocks) / sizeof(b0_blocks[0]);
    for (int s = 0; s < num_stages; s++) {
        const EfficientNetBlockConfig* blk = &b0_blocks[s];
        for (int b = 0; b < blk->num_blocks; b++) {
            int in_ch  = (b == 0) ? blk->in_channels : blk->out_channels;
            int stride = (b == 0) ? blk->stride : 1;
            add_mbconv(model, in_ch, blk->out_channels, blk->expand_ratio, blk->kernel_size, stride,
                       blk->se_ratio, cfg.dtype, cfg.device);
        }
    }

    sequential_add(model, (Module*)nn_conv2d(320, 1280, 1, 1, 0, 1, false, cfg.dtype, cfg.device));
    sequential_add(model,
                   (Module*)nn_batchnorm2d(1280, 1e-5f, 0.1f, true, true, cfg.dtype, cfg.device));
    sequential_add(model, (Module*)nn_silu());
    sequential_add(model, (Module*)nn_adaptive_avgpool2d(1, 1));
    sequential_add(model, (Module*)nn_flatten(1, -1));
    sequential_add(model, (Module*)nn_dropout(cfg.dropout_rate, false));
    sequential_add(model, (Module*)nn_linear(1280, cfg.num_classes, cfg.dtype, cfg.device, true));

    LOG_INFO("Created EfficientNet-B0: %d classes", cfg.num_classes);
    return (Module*)model;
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
 * Build an EfficientNet by compound-scaling the B0 block template by width and depth.
 * @param width_mult (float)
 * @param depth_mult (float)
 * @param num_classes (int)
 * @param dropout_rate (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* build_efficientnet(float width_mult, float depth_mult, int num_classes,
                                  float dropout_rate, DType dtype, DeviceType device) {
    Sequential* model = nn_sequential();

    int stem_out = round_channels(32, width_mult);
    sequential_add(model, (Module*)nn_conv2d(3, stem_out, 3, 2, 1, 1, false, dtype, device));
    sequential_add(model,
                   (Module*)nn_batchnorm2d(stem_out, 1e-5f, 0.1f, true, true, dtype, device));
    sequential_add(model, (Module*)nn_silu());

    int num_stages = (int)(sizeof(b0_blocks) / sizeof(b0_blocks[0]));
    int prev_out   = stem_out;
    for (int s = 0; s < num_stages; s++) {
        const EfficientNetBlockConfig* blk = &b0_blocks[s];
        int stage_out                      = round_channels(blk->out_channels, width_mult);
        int num_reps                       = scale_depth(blk->num_blocks, depth_mult);

        for (int b = 0; b < num_reps; b++) {
            int in_ch  = (b == 0) ? prev_out : stage_out;
            int stride = (b == 0) ? blk->stride : 1;
            add_mbconv(model, in_ch, stage_out, blk->expand_ratio, blk->kernel_size, stride,
                       blk->se_ratio, dtype, device);
        }
        prev_out = stage_out;
    }

    int head_out = round_channels(1280, width_mult);
    sequential_add(model, (Module*)nn_conv2d(prev_out, head_out, 1, 1, 0, 1, false, dtype, device));
    sequential_add(model,
                   (Module*)nn_batchnorm2d(head_out, 1e-5f, 0.1f, true, true, dtype, device));
    sequential_add(model, (Module*)nn_silu());
    sequential_add(model, (Module*)nn_adaptive_avgpool2d(1, 1));
    sequential_add(model, (Module*)nn_flatten(1, -1));
    sequential_add(model, (Module*)nn_dropout(dropout_rate, false));
    sequential_add(model, (Module*)nn_linear(head_out, num_classes, dtype, device, true));

    return (Module*)model;
}

/**
 * EfficientNet-B1 config (width 1.0, depth 1.1, dropout 0.2).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b1_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.2f,
                              .width_mult   = 1.0f,
                              .depth_mult   = 1.1f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B1 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b1(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b1_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B1: %d classes", cfg.num_classes);
    return m;
}

/**
 * EfficientNet-B2 config (width 1.1, depth 1.2, dropout 0.3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b2_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.3f,
                              .width_mult   = 1.1f,
                              .depth_mult   = 1.2f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B2 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b2(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b2_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B2: %d classes", cfg.num_classes);
    return m;
}

/**
 * EfficientNet-B3 config (width 1.2, depth 1.4, dropout 0.3).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b3_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.3f,
                              .width_mult   = 1.2f,
                              .depth_mult   = 1.4f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B3 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b3(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b3_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B3: %d classes", cfg.num_classes);
    return m;
}

/**
 * EfficientNet-B4 config (width 1.4, depth 1.8, dropout 0.4).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b4_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.4f,
                              .width_mult   = 1.4f,
                              .depth_mult   = 1.8f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B4 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b4(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b4_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B4: %d classes", cfg.num_classes);
    return m;
}

/**
 * EfficientNet-B5 config (width 1.6, depth 2.2, dropout 0.4).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b5_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.4f,
                              .width_mult   = 1.6f,
                              .depth_mult   = 2.2f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B5 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b5(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b5_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B5: %d classes", cfg.num_classes);
    return m;
}

/**
 * EfficientNet-B6 config (width 1.8, depth 2.6, dropout 0.5).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b6_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.5f,
                              .width_mult   = 1.8f,
                              .depth_mult   = 2.6f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B6 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b6(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b6_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B6: %d classes", cfg.num_classes);
    return m;
}

/**
 * EfficientNet-B7 config (width 2.0, depth 3.1, dropout 0.5).
 * @param num_classes (int)
 * @return (EfficientNetConfig)
 */
EfficientNetConfig efficientnet_b7_config(int num_classes) {
    EfficientNetConfig cfg = {.num_classes  = num_classes > 0 ? num_classes : 1000,
                              .dropout_rate = 0.5f,
                              .width_mult   = 2.0f,
                              .depth_mult   = 3.1f,
                              .dtype        = DTYPE_FLOAT32,
                              .device       = DEVICE_CPU};
    return cfg;
}

/**
 * Build EfficientNet-B7 by compound-scaling the B0 template.
 * @param config (const EfficientNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_efficientnet_b7(const EfficientNetConfig* config) {
    EfficientNetConfig cfg = config ? *config : efficientnet_b7_config(1000);
    Module* m              = build_efficientnet(cfg.width_mult, cfg.depth_mult, cfg.num_classes,
                                                cfg.dropout_rate, cfg.dtype, cfg.device);
    LOG_INFO("Created EfficientNet-B7: %d classes", cfg.num_classes);
    return m;
}
