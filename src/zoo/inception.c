#include "zoo/inception.h"
#include "zoo/zoo.h"
#include "nn/init.h"
#include <stdio.h>
#include "nn/layers.h"
#include "autograd/forward_ops.h"
#include "tensor/tensor_manipulation.h"
#include "core/logging.h"
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Basic Inception unit: Conv2d -> BatchNorm2d -> ReLU with the given kernel/stride/padding.
 * @param in_ch (int)
 * @param out_ch (int)
 * @param kernel (int)
 * @param stride (int)
 * @param padding (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* conv_bn_relu(int in_ch, int out_ch, int kernel, int stride, int padding, DType dtype,
                            DeviceType device) {
    Sequential* block = nn_sequential();
    if (!block)
        return NULL;

    sequential_add(
        block, (Module*)nn_conv2d(in_ch, out_ch, kernel, stride, padding, 1, false, dtype, device));
    sequential_add(block, (Module*)nn_batchnorm2d(out_ch, 1e-3f, 0.1f, true, true, dtype, device));
    sequential_add(block, (Module*)nn_relu(false));

    return (Module*)block;
}

/**
 * Conv(kh x kw, stride 1) -> BatchNorm2d -> ReLU for torchvision's factorized 1xN / Nx1 convs.
 * @param in_ch (int)
 * @param out_ch (int)
 * @param kh (int)
 * @param kw (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* conv_bn_relu_rect(int in_ch, int out_ch, int kh, int kw, DType dtype,
                                 DeviceType device) {
    Conv2d* conv = nn_conv2d(in_ch, out_ch, 1, 1, 0, 1, false, dtype, device);
    if (!conv)
        return NULL;
    int shape[]       = {out_ch, in_ch, kh, kw};
    TensorConfig tcfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* weight    = tensor_empty(shape, 4, &tcfg);
    if (!weight) {
        module_free((Module*)conv);
        return NULL;
    }
    nn_init_kaiming(weight, in_ch, kh * kw);
    weight->requires_grad = conv->weight->tensor->requires_grad;
    tensor_free(conv->weight->tensor);
    conv->weight->tensor = weight;
    conv->kernel_size[0] = kh;
    conv->kernel_size[1] = kw;
    conv->padding[0]     = kh / 2;
    conv->padding[1]     = kw / 2;

    Sequential* block = nn_sequential();
    if (!block) {
        module_free((Module*)conv);
        return NULL;
    }
    sequential_add(block, (Module*)conv);
    sequential_add(block, (Module*)nn_batchnorm2d(out_ch, 1e-3f, 0.1f, true, true, dtype, device));
    sequential_add(block, (Module*)nn_relu(false));
    return (Module*)block;
}

typedef struct {
    Module base;
    Module** branches;
    int num_branches;
} ConcatBlock;

/**
 * Run every branch on the same input and concatenate their outputs along the channel axis.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* concat_forward(Module* module, Tensor* input) {
    ConcatBlock* blk = (ConcatBlock*)module;
    if (!blk || !input)
        return NULL;

    Tensor** outputs = cml_malloc(sizeof(Tensor*) * blk->num_branches);
    if (!outputs)
        return NULL;

    for (int i = 0; i < blk->num_branches; i++) {
        outputs[i] = module_forward(blk->branches[i], input);
        if (!outputs[i]) {
            cml_free(outputs);
            return NULL;
        }
    }

    Tensor* result = tensor_concat(outputs, blk->num_branches, 1);
    cml_free(outputs);
    return result;
}

/**
 * Free all branch modules and the concat block itself.
 * @param module (Module*)
 * @return (void)
 */
static void concat_free(Module* module) {
    ConcatBlock* blk = (ConcatBlock*)module;
    if (!blk)
        return;
    for (int i = 0; i < blk->num_branches; i++)
        module_free(blk->branches[i]);
    cml_free(blk->branches);
    cml_free(blk);
}

/**
 * Allocate a parallel-branch concat block named @p name with @p num_branches empty slots.
 * @param name (const char*)
 * @param num_branches (int)
 * @return (ConcatBlock*)
 */
static ConcatBlock* create_concat_block(const char* name, int num_branches) {
    ConcatBlock* blk = cml_malloc(sizeof(ConcatBlock));
    if (!blk)
        return NULL;

    if (module_init((Module*)blk, name, concat_forward, concat_free) != 0) {
        cml_free(blk);
        return NULL;
    }

    blk->branches = cml_calloc(num_branches, sizeof(Module*));
    if (!blk->branches) {
        cml_free(blk);
        return NULL;
    }
    blk->num_branches = num_branches;

    return blk;
}

/**
 * Expose every branch's parameters on the block; NULL (block freed) if a branch is missing.
 * @param blk (ConcatBlock*)
 * @return (Module*)
 */
static Module* concat_block_finish(ConcatBlock* blk) {
    for (int i = 0; i < blk->num_branches; i++) {
        if (!blk->branches[i]) {
            module_free((Module*)blk);
            return NULL;
        }
    }
    for (int i = 0; i < blk->num_branches; i++) {
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "branch%d", i);
        zoo_adopt_params((Module*)blk, blk->branches[i], prefix);
    }
    return (Module*)blk;
}

/**
 * Two parallel 1x3 and 3x1 conv branches over @p in_ch, concatenated (InceptionE split).
 * @param in_ch (int)
 * @param out_ch (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_split_3x3(int in_ch, int out_ch, DType dtype, DeviceType device) {
    ConcatBlock* blk = create_concat_block("InceptionSplit", 2);
    if (!blk)
        return NULL;
    blk->branches[0] = conv_bn_relu_rect(in_ch, out_ch, 1, 3, dtype, device);
    blk->branches[1] = conv_bn_relu_rect(in_ch, out_ch, 3, 1, dtype, device);
    return concat_block_finish(blk);
}

/**
 * Build an Inception-A module (4 branches: 1x1, 1x1->5x5, 1x1->3x3->3x3, pool->1x1).
 * @param in_ch (int)
 * @param pool_proj (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_inception_a(int in_ch, int pool_proj, DType dtype, DeviceType device) {
    ConcatBlock* blk = create_concat_block("InceptionA", 4);
    if (!blk)
        return NULL;

    Sequential* b0 = nn_sequential();
    sequential_add(b0, conv_bn_relu(in_ch, 64, 1, 1, 0, dtype, device));
    blk->branches[0] = (Module*)b0;

    Sequential* b1 = nn_sequential();
    sequential_add(b1, conv_bn_relu(in_ch, 48, 1, 1, 0, dtype, device));
    sequential_add(b1, conv_bn_relu(48, 64, 5, 1, 2, dtype, device));
    blk->branches[1] = (Module*)b1;

    Sequential* b2 = nn_sequential();
    sequential_add(b2, conv_bn_relu(in_ch, 64, 1, 1, 0, dtype, device));
    sequential_add(b2, conv_bn_relu(64, 96, 3, 1, 1, dtype, device));
    sequential_add(b2, conv_bn_relu(96, 96, 3, 1, 1, dtype, device));
    blk->branches[2] = (Module*)b2;

    Sequential* b3 = nn_sequential();
    sequential_add(b3, (Module*)nn_avgpool2d(3, 1, 1, false, true));
    sequential_add(b3, conv_bn_relu(in_ch, pool_proj, 1, 1, 0, dtype, device));
    blk->branches[3] = (Module*)b3;

    return concat_block_finish(blk);
}

/**
 * Build an Inception-B grid-reduction module (3 branches with stride-2 convs and maxpool).
 * @param in_ch (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_inception_b(int in_ch, DType dtype, DeviceType device) {
    ConcatBlock* blk = create_concat_block("InceptionB", 3);
    if (!blk)
        return NULL;

    Sequential* b0 = nn_sequential();
    sequential_add(b0, conv_bn_relu(in_ch, 384, 3, 2, 0, dtype, device));
    blk->branches[0] = (Module*)b0;

    Sequential* b1 = nn_sequential();
    sequential_add(b1, conv_bn_relu(in_ch, 64, 1, 1, 0, dtype, device));
    sequential_add(b1, conv_bn_relu(64, 96, 3, 1, 1, dtype, device));
    sequential_add(b1, conv_bn_relu(96, 96, 3, 2, 0, dtype, device));
    blk->branches[1] = (Module*)b1;

    Sequential* b2 = nn_sequential();
    sequential_add(b2, (Module*)nn_maxpool2d(3, 2, 0, 1, false));
    blk->branches[2] = (Module*)b2;

    return concat_block_finish(blk);
}

/**
 * Build an Inception-C module with factorized 7x7 (as two 1x7/7x1) convolution branches.
 * @param in_ch (int)
 * @param c7 (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_inception_c(int in_ch, int c7, DType dtype, DeviceType device) {
    ConcatBlock* blk = create_concat_block("InceptionC", 4);
    if (!blk)
        return NULL;

    Sequential* b0 = nn_sequential();
    sequential_add(b0, conv_bn_relu(in_ch, 192, 1, 1, 0, dtype, device));
    blk->branches[0] = (Module*)b0;

    Sequential* b1 = nn_sequential();
    sequential_add(b1, conv_bn_relu(in_ch, c7, 1, 1, 0, dtype, device));
    sequential_add(b1, conv_bn_relu_rect(c7, c7, 1, 7, dtype, device));
    sequential_add(b1, conv_bn_relu_rect(c7, 192, 7, 1, dtype, device));
    blk->branches[1] = (Module*)b1;

    Sequential* b2 = nn_sequential();
    sequential_add(b2, conv_bn_relu(in_ch, c7, 1, 1, 0, dtype, device));
    sequential_add(b2, conv_bn_relu_rect(c7, c7, 7, 1, dtype, device));
    sequential_add(b2, conv_bn_relu_rect(c7, c7, 1, 7, dtype, device));
    sequential_add(b2, conv_bn_relu_rect(c7, c7, 7, 1, dtype, device));
    sequential_add(b2, conv_bn_relu_rect(c7, 192, 1, 7, dtype, device));
    blk->branches[2] = (Module*)b2;

    Sequential* b3 = nn_sequential();
    sequential_add(b3, (Module*)nn_avgpool2d(3, 1, 1, false, true));
    sequential_add(b3, conv_bn_relu(in_ch, 192, 1, 1, 0, dtype, device));
    blk->branches[3] = (Module*)b3;

    return concat_block_finish(blk);
}

/**
 * Build an Inception-D grid-reduction module (3 branches with stride-2 convs and maxpool).
 * @param in_ch (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_inception_d(int in_ch, DType dtype, DeviceType device) {
    ConcatBlock* blk = create_concat_block("InceptionD", 3);
    if (!blk)
        return NULL;

    Sequential* b0 = nn_sequential();
    sequential_add(b0, conv_bn_relu(in_ch, 192, 1, 1, 0, dtype, device));
    sequential_add(b0, conv_bn_relu(192, 320, 3, 2, 0, dtype, device));
    blk->branches[0] = (Module*)b0;

    Sequential* b1 = nn_sequential();
    sequential_add(b1, conv_bn_relu(in_ch, 192, 1, 1, 0, dtype, device));
    sequential_add(b1, conv_bn_relu_rect(192, 192, 1, 7, dtype, device));
    sequential_add(b1, conv_bn_relu_rect(192, 192, 7, 1, dtype, device));
    sequential_add(b1, conv_bn_relu(192, 192, 3, 2, 0, dtype, device));
    blk->branches[1] = (Module*)b1;

    Sequential* b2 = nn_sequential();
    sequential_add(b2, (Module*)nn_maxpool2d(3, 2, 0, 1, false));
    blk->branches[2] = (Module*)b2;

    return concat_block_finish(blk);
}

/**
 * Build an Inception-E module (4 branches with wide 3x3-expanded convolution paths).
 * @param in_ch (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_inception_e(int in_ch, DType dtype, DeviceType device) {
    ConcatBlock* blk = create_concat_block("InceptionE", 4);
    if (!blk)
        return NULL;

    Sequential* b0 = nn_sequential();
    sequential_add(b0, conv_bn_relu(in_ch, 320, 1, 1, 0, dtype, device));
    blk->branches[0] = (Module*)b0;

    Sequential* b1 = nn_sequential();
    sequential_add(b1, conv_bn_relu(in_ch, 384, 1, 1, 0, dtype, device));
    sequential_add(b1, create_split_3x3(384, 384, dtype, device));
    blk->branches[1] = (Module*)b1;

    Sequential* b2 = nn_sequential();
    sequential_add(b2, conv_bn_relu(in_ch, 448, 1, 1, 0, dtype, device));
    sequential_add(b2, conv_bn_relu(448, 384, 3, 1, 1, dtype, device));
    sequential_add(b2, create_split_3x3(384, 384, dtype, device));
    blk->branches[2] = (Module*)b2;

    Sequential* b3 = nn_sequential();
    sequential_add(b3, (Module*)nn_avgpool2d(3, 1, 1, false, true));
    sequential_add(b3, conv_bn_relu(in_ch, 192, 1, 1, 0, dtype, device));
    blk->branches[3] = (Module*)b3;

    return concat_block_finish(blk);
}

/**
 * Assemble Inception-v3: conv stem, Inception A/B/C/D/E stages, pool, dropout and linear head.
 * @param num_classes (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_inception_v3_create(int num_classes, DType dtype, DeviceType device) {
    if (num_classes <= 0)
        num_classes = 1000;

    Sequential* model = nn_sequential();
    if (!model)
        return NULL;

    sequential_add(model, conv_bn_relu(3, 32, 3, 2, 0, dtype, device));
    sequential_add(model, conv_bn_relu(32, 32, 3, 1, 0, dtype, device));
    sequential_add(model, conv_bn_relu(32, 64, 3, 1, 1, dtype, device));
    sequential_add(model, (Module*)nn_maxpool2d(3, 2, 0, 1, false));
    sequential_add(model, conv_bn_relu(64, 80, 1, 1, 0, dtype, device));
    sequential_add(model, conv_bn_relu(80, 192, 3, 1, 0, dtype, device));
    sequential_add(model, (Module*)nn_maxpool2d(3, 2, 0, 1, false));

    sequential_add(model, create_inception_a(192, 32, dtype, device));
    sequential_add(model, create_inception_a(256, 64, dtype, device));
    sequential_add(model, create_inception_a(288, 64, dtype, device));

    sequential_add(model, create_inception_b(288, dtype, device));

    sequential_add(model, create_inception_c(768, 128, dtype, device));
    sequential_add(model, create_inception_c(768, 160, dtype, device));
    sequential_add(model, create_inception_c(768, 160, dtype, device));
    sequential_add(model, create_inception_c(768, 192, dtype, device));

    sequential_add(model, create_inception_d(768, dtype, device));

    sequential_add(model, create_inception_e(1280, dtype, device));
    sequential_add(model, create_inception_e(2048, dtype, device));

    sequential_add(model, (Module*)nn_adaptive_avgpool2d(1, 1));
    sequential_add(model, (Module*)nn_flatten(1, -1));
    sequential_add(model, (Module*)nn_dropout(0.5f, false));
    sequential_add(model, (Module*)nn_linear(2048, num_classes, dtype, device, true));

    LOG_INFO("Created Inception V3 (%d classes)", num_classes);
    return (Module*)model;
}
