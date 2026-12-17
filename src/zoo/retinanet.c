#include "zoo/retinanet.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "nn/init.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"
#include <math.h>

#define RETINANET_LEVELS 5

/**
 * Default RetinaNet config: 80 classes, 9 anchors per location, 256 FPN channels.
 * @return (RetinaNetConfig)
 */
RetinaNetConfig cml_zoo_retinanet_default_config(void) {
    RetinaNetConfig cfg = {.num_classes = 80, .num_anchors = 9, .fpn_channels = 256};
    return cfg;
}

typedef struct {
    Module base;
    Module* backbone;
    Module* fpn;
    Module* p6;
    Module* p7;
    Module* cls_subnet;
    Module* box_subnet;
    int num_classes;
    int num_anchors;
} RetinaNet;

/**
 * Build a head subnet: four 3x3 conv+ReLU layers then a 3x3 conv to @p out_ch, N(0, 0.01)
 * weights and @p final_bias on the last conv (torchvision RetinaNet head init).
 * @param fpn_ch (int)
 * @param out_ch (int)
 * @param final_bias (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_subnet(int fpn_ch, int out_ch, float final_bias, DType dtype,
                             DeviceType device) {
    Sequential* net = nn_sequential();
    if (!net)
        return NULL;
    for (int i = 0; i <= 4; i++) {
        Conv2d* conv = nn_conv2d(fpn_ch, i < 4 ? fpn_ch : out_ch, 3, 1, 1, 1, true, dtype, device);
        if (!conv || sequential_add(net, (Module*)conv) != 0) {
            module_free((Module*)conv);
            module_free((Module*)net);
            return NULL;
        }
        nn_init_normal(conv->weight->tensor, 0.0f, 0.01f);
        float* b = (float*)tensor_data_ptr(conv->bias->tensor);
        for (int j = 0; b && j < conv->out_channels; j++)
            b[j] = i < 4 ? 0.0f : final_bias;
        if (i < 4)
            sequential_add(net, (Module*)nn_relu(false));
    }
    return (Module*)net;
}

/**
 * Apply a subnet to one level and flatten [B, A*D, H, W] to [B, H*W*A, D].
 * @param subnet (Module*)
 * @param feature (Tensor*)
 * @param per_anchor (int)
 * @return (Tensor*)
 */
static Tensor* head_level(Module* subnet, Tensor* feature, int per_anchor) {
    Tensor* y = module_forward(subnet, feature);
    if (!y || y->ndim != 4)
        return NULL;
    int perm[4]      = {0, 2, 3, 1};
    PermuteParams pp = {perm, 4};
    Tensor* t        = uop_permute(y, &pp);
    int shape[3]     = {y->shape[0], y->shape[2] * y->shape[3] * (y->shape[1] / per_anchor),
                        per_anchor};
    return t ? uop_reshape_to(t, shape, 3) : NULL;
}

/**
 * Forward: ResNet-50 C3-C5, FPN P3-P5, P6 = conv(C5), P7 = conv(relu(P6)), then the shared class
 * and box subnets on all five levels -> [B, sum_l H_l*W_l*A, K + 4] (see retinanet.h).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* retinanet_forward(Module* module, Tensor* input) {
    RetinaNet* net = (RetinaNet*)module;
    Tensor* c[4];
    Tensor* p[RETINANET_LEVELS];
    if (zoo_resnet50_body_features(net->backbone, input, c) != 0 ||
        zoo_fpn_features(net->fpn, c + 1, p) != 0)
        return NULL;
    p[3] = module_forward(net->p6, c[3]);
    p[4] = p[3] ? module_forward(net->p7, uop_relu(p[3])) : NULL;
    if (!p[4])
        return NULL;

    Tensor* rows[RETINANET_LEVELS];
    for (int l = 0; l < RETINANET_LEVELS; l++) {
        Tensor* pair[2] = {head_level(net->cls_subnet, p[l], net->num_classes),
                           head_level(net->box_subnet, p[l], 4)};
        rows[l]         = pair[0] && pair[1] ? uop_cat(pair, 2, 2) : NULL;
        if (!rows[l])
            return NULL;
    }
    return uop_cat(rows, RETINANET_LEVELS, 1);
}

/**
 * Free the RetinaNet backbone, FPN, P6/P7 convs and class/box subnets.
 * @param module (Module*)
 * @return (void)
 */
static void retinanet_free(Module* module) {
    RetinaNet* net = (RetinaNet*)module;
    module_free(net->backbone);
    module_free(net->fpn);
    module_free(net->p6);
    module_free(net->p7);
    module_free(net->cls_subnet);
    module_free(net->box_subnet);
    cml_free(net);
}

/**
 * Build RetinaNet from @p cfg: ResNet-50 body, FPN P3-P7 and shared class/box subnets.
 * @param cfg (const RetinaNetConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_retinanet_create(const RetinaNetConfig* cfg, DType dtype, DeviceType device) {
    RetinaNetConfig c = cfg ? *cfg : cml_zoo_retinanet_default_config();
    if (c.num_classes <= 0)
        c.num_classes = 80;
    if (c.num_anchors <= 0)
        c.num_anchors = 9;
    if (c.fpn_channels <= 0)
        c.fpn_channels = 256;

    RetinaNet* net = cml_calloc(1, sizeof(RetinaNet));
    if (!net)
        return NULL;
    if (module_init((Module*)net, "RetinaNet", retinanet_forward, retinanet_free) != 0) {
        cml_free(net);
        return NULL;
    }
    net->num_classes = c.num_classes;
    net->num_anchors = c.num_anchors;

    int fpn_in[3]   = {512, 1024, 2048};
    int ch          = c.fpn_channels;
    float cls_prior = -logf((1.0f - 0.01f) / 0.01f);
    net->backbone   = zoo_resnet50_body(dtype, device);
    net->fpn        = zoo_fpn_create(fpn_in, 3, 3, ch, dtype, device);
    net->p6         = (Module*)nn_conv2d(2048, ch, 3, 2, 1, 1, true, dtype, device);
    net->p7         = (Module*)nn_conv2d(ch, ch, 3, 2, 1, 1, true, dtype, device);
    net->cls_subnet = create_subnet(ch, c.num_classes * c.num_anchors, cls_prior, dtype, device);
    net->box_subnet = create_subnet(ch, 4 * c.num_anchors, 0.0f, dtype, device);

    Module* parts[] = {net->backbone, net->fpn, net->p6, net->p7, net->cls_subnet, net->box_subnet};
    const char* names[] = {"backbone",       "fpn", "fpn.p6", "fpn.p7", "classification_head",
                           "regression_head"};
    for (int i = 0; i < 6; i++) {
        if (!parts[i] || module_adopt((Module*)net, parts[i], names[i]) != 0) {
            module_free((Module*)net);
            return NULL;
        }
    }

    LOG_INFO("Created RetinaNet (%d classes, %d anchors, FPN %d)", c.num_classes, c.num_anchors,
             c.fpn_channels);
    return (Module*)net;
}
