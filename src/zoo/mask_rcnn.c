#include "zoo/mask_rcnn.h"
#include "zoo/zoo.h"
#include "zoo/resnet.h"
#include "nn/layers.h"
#include "autograd/forward_ops.h"
#include "tensor/tensor_manipulation.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Default Mask R-CNN config: 81 classes, 9 anchors, 256 FPN ch, 7x7 ROI, 14x14 mask.
 * @return (MaskRCNNConfig)
 */
MaskRCNNConfig cml_zoo_mask_rcnn_default_config(void) {
    MaskRCNNConfig cfg = {.num_classes      = 81,
                          .num_anchors      = 9,
                          .fpn_channels     = 256,
                          .roi_output_size  = 7,
                          .mask_output_size = 14};
    return cfg;
}

typedef struct {
    Module base;
    Sequential* stem;
    Sequential* layer1;
    Sequential* layer2;
    Sequential* layer3;
    Sequential* layer4;
} Backbone;

/**
 * Run the ResNet-50 backbone stem then layers 1-4, returning the C5 feature map.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* backbone_forward(Module* module, Tensor* input) {
    Backbone* bb = (Backbone*)module;
    if (!bb || !input)
        return NULL;

    Tensor* x = module_forward((Module*)bb->stem, input);
    if (!x)
        return NULL;
    x = module_forward((Module*)bb->layer1, x);
    if (!x)
        return NULL;
    x = module_forward((Module*)bb->layer2, x);
    if (!x)
        return NULL;
    x = module_forward((Module*)bb->layer3, x);
    if (!x)
        return NULL;
    return module_forward((Module*)bb->layer4, x);
}

/**
 * Free the ResNet-50 backbone stem and residual stage sequentials.
 * @param module (Module*)
 * @return (void)
 */
static void backbone_free(Module* module) {
    Backbone* bb = (Backbone*)module;
    if (!bb)
        return;
    if (bb->stem)
        module_free((Module*)bb->stem);
    if (bb->layer1)
        module_free((Module*)bb->layer1);
    if (bb->layer2)
        module_free((Module*)bb->layer2);
    if (bb->layer3)
        module_free((Module*)bb->layer3);
    if (bb->layer4)
        module_free((Module*)bb->layer4);
    cml_free(bb);
}

/**
 * Build the ResNet-50 backbone: 7x7 stem and four bottleneck stages (3,4,6,3 blocks).
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_backbone(DType dtype, DeviceType device) {
    Backbone* bb = cml_malloc(sizeof(Backbone));
    if (!bb)
        return NULL;

    if (module_init((Module*)bb, "ResNet50+FPN_Backbone", backbone_forward, backbone_free) != 0) {
        cml_free(bb);
        return NULL;
    }

    bb->stem = nn_sequential();
    sequential_add(bb->stem, (Module*)nn_conv2d(3, 64, 7, 2, 3, 1, false, dtype, device));
    sequential_add(bb->stem, (Module*)nn_batchnorm2d(64, 1e-5f, 0.1f, true, true, dtype, device));
    sequential_add(bb->stem, (Module*)nn_relu(false));
    sequential_add(bb->stem, (Module*)nn_maxpool2d(3, 2, 1, 1, false));

    bb->layer1 = (Sequential*)zoo_bottleneck_stage(3, 64, 64, 256, 1, dtype, device);
    bb->layer2 = (Sequential*)zoo_bottleneck_stage(4, 256, 128, 512, 2, dtype, device);
    bb->layer3 = (Sequential*)zoo_bottleneck_stage(6, 512, 256, 1024, 2, dtype, device);
    bb->layer4 = (Sequential*)zoo_bottleneck_stage(3, 1024, 512, 2048, 2, dtype, device);
    if (!bb->stem || !bb->layer1 || !bb->layer2 || !bb->layer3 || !bb->layer4) {
        module_free((Module*)bb);
        return NULL;
    }
    zoo_adopt_params((Module*)bb, (Module*)bb->stem, "stem");
    zoo_adopt_params((Module*)bb, (Module*)bb->layer1, "layer1");
    zoo_adopt_params((Module*)bb, (Module*)bb->layer2, "layer2");
    zoo_adopt_params((Module*)bb, (Module*)bb->layer3, "layer3");
    zoo_adopt_params((Module*)bb, (Module*)bb->layer4, "layer4");

    return (Module*)bb;
}

typedef struct {
    Module base;
    Module* lateral2;
    Module* lateral3;
    Module* lateral4;
    Module* lateral5;
    Module* smooth2;
    Module* smooth3;
    Module* smooth4;
    Module* smooth5;
} FPN;

/**
 * Single-tensor FPN forward mapping C5 to P5; the full pyramid runs in mask_rcnn_forward.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* fpn_forward(Module* module, Tensor* input) {
    FPN* fpn = (FPN*)module;
    if (!fpn || !input)
        return NULL;
    Tensor* p5 = module_forward(fpn->lateral5, input);
    if (!p5)
        return NULL;
    return module_forward(fpn->smooth5, p5);
}

/**
 * Free all FPN lateral (P2-P5) and smoothing convolutions.
 * @param module (Module*)
 * @return (void)
 */
static void fpn_free(Module* module) {
    FPN* fpn = (FPN*)module;
    if (!fpn)
        return;
    if (fpn->lateral2)
        module_free(fpn->lateral2);
    if (fpn->lateral3)
        module_free(fpn->lateral3);
    if (fpn->lateral4)
        module_free(fpn->lateral4);
    if (fpn->lateral5)
        module_free(fpn->lateral5);
    if (fpn->smooth2)
        module_free(fpn->smooth2);
    if (fpn->smooth3)
        module_free(fpn->smooth3);
    if (fpn->smooth4)
        module_free(fpn->smooth4);
    if (fpn->smooth5)
        module_free(fpn->smooth5);
    cml_free(fpn);
}

/**
 * Build a feature pyramid network: 1x1 laterals and 3x3 smoothers for backbone levels C2-C5.
 * @param fpn_ch (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_fpn(int fpn_ch, DType dtype, DeviceType device) {
    FPN* fpn = cml_malloc(sizeof(FPN));
    if (!fpn)
        return NULL;

    if (module_init((Module*)fpn, "FPN", fpn_forward, fpn_free) != 0) {
        cml_free(fpn);
        return NULL;
    }

    fpn->lateral2 = (Module*)nn_conv2d(256, fpn_ch, 1, 1, 0, 1, true, dtype, device);
    fpn->lateral3 = (Module*)nn_conv2d(512, fpn_ch, 1, 1, 0, 1, true, dtype, device);
    fpn->lateral4 = (Module*)nn_conv2d(1024, fpn_ch, 1, 1, 0, 1, true, dtype, device);
    fpn->lateral5 = (Module*)nn_conv2d(2048, fpn_ch, 1, 1, 0, 1, true, dtype, device);

    fpn->smooth2 = (Module*)nn_conv2d(fpn_ch, fpn_ch, 3, 1, 1, 1, true, dtype, device);
    fpn->smooth3 = (Module*)nn_conv2d(fpn_ch, fpn_ch, 3, 1, 1, 1, true, dtype, device);
    fpn->smooth4 = (Module*)nn_conv2d(fpn_ch, fpn_ch, 3, 1, 1, 1, true, dtype, device);
    fpn->smooth5 = (Module*)nn_conv2d(fpn_ch, fpn_ch, 3, 1, 1, 1, true, dtype, device);

    Module* parts[]          = {fpn->lateral2, fpn->lateral3, fpn->lateral4, fpn->lateral5,
                                fpn->smooth2,  fpn->smooth3,  fpn->smooth4,  fpn->smooth5};
    const char* part_names[] = {"inner2", "inner3", "inner4", "inner5",
                                "layer2", "layer3", "layer4", "layer5"};
    for (int i = 0; i < 8; i++) {
        if (!parts[i]) {
            module_free((Module*)fpn);
            return NULL;
        }
    }
    for (int i = 0; i < 8; i++)
        zoo_adopt_params((Module*)fpn, parts[i], part_names[i]);

    return (Module*)fpn;
}

typedef struct {
    Module base;
    Module* rpn_conv;
    Module* rpn_cls;
    Module* rpn_bbox;
} RPN;

/**
 * Region proposal network forward: shared 3x3 conv followed by ReLU over the pyramid feature.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* rpn_forward(Module* module, Tensor* input) {
    RPN* rpn = (RPN*)module;
    if (!rpn || !input)
        return NULL;

    Tensor* x = module_forward(rpn->rpn_conv, input);
    if (!x)
        return NULL;
    return f_relu(x);
}

/**
 * Free the RPN shared conv and its objectness/bbox prediction heads.
 * @param module (Module*)
 * @return (void)
 */
static void rpn_free(Module* module) {
    RPN* rpn = (RPN*)module;
    if (!rpn)
        return;
    if (rpn->rpn_conv)
        module_free(rpn->rpn_conv);
    if (rpn->rpn_cls)
        module_free(rpn->rpn_cls);
    if (rpn->rpn_bbox)
        module_free(rpn->rpn_bbox);
    cml_free(rpn);
}

/**
 * Build the RPN: shared 3x3 conv with 1x1 objectness (2*anchors) and bbox (4*anchors) heads.
 * @param fpn_ch (int)
 * @param num_anchors (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_rpn(int fpn_ch, int num_anchors, DType dtype, DeviceType device) {
    RPN* rpn = cml_malloc(sizeof(RPN));
    if (!rpn)
        return NULL;

    if (module_init((Module*)rpn, "RPN", rpn_forward, rpn_free) != 0) {
        cml_free(rpn);
        return NULL;
    }

    rpn->rpn_conv = (Module*)nn_conv2d(fpn_ch, fpn_ch, 3, 1, 1, 1, true, dtype, device);
    rpn->rpn_cls  = (Module*)nn_conv2d(fpn_ch, 2 * num_anchors, 1, 1, 0, 1, true, dtype, device);
    rpn->rpn_bbox = (Module*)nn_conv2d(fpn_ch, 4 * num_anchors, 1, 1, 0, 1, true, dtype, device);

    if (!rpn->rpn_conv || !rpn->rpn_cls || !rpn->rpn_bbox) {
        module_free((Module*)rpn);
        return NULL;
    }
    zoo_adopt_params((Module*)rpn, rpn->rpn_conv, "conv");
    zoo_adopt_params((Module*)rpn, rpn->rpn_cls, "cls_logits");
    zoo_adopt_params((Module*)rpn, rpn->rpn_bbox, "bbox_pred");

    return (Module*)rpn;
}

typedef struct {
    Module base;
    Module* fc1;
    Module* fc2;
    Module* cls_score;
    Module* bbox_pred;
    int roi_output_size;
} ROIHead;

/**
 * ROI box head forward: two FC+ReLU layers then the class-score head over pooled features.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* roi_head_forward(Module* module, Tensor* input) {
    ROIHead* head = (ROIHead*)module;
    if (!head || !input)
        return NULL;

    Tensor* x = module_forward(head->fc1, input);
    if (!x)
        return NULL;
    x = f_relu(x);

    x = module_forward(head->fc2, x);
    if (!x)
        return NULL;
    x = f_relu(x);

    return module_forward(head->cls_score, x);
}

/**
 * Free the ROI box head's FC layers and classification/bbox regressors.
 * @param module (Module*)
 * @return (void)
 */
static void roi_head_free(Module* module) {
    ROIHead* head = (ROIHead*)module;
    if (!head)
        return;
    if (head->fc1)
        module_free(head->fc1);
    if (head->fc2)
        module_free(head->fc2);
    if (head->cls_score)
        module_free(head->cls_score);
    if (head->bbox_pred)
        module_free(head->bbox_pred);
    cml_free(head);
}

/**
 * Build the ROI box head: two 1024-wide FC layers with class-score and bbox-regression outputs.
 * @param fpn_ch (int)
 * @param roi_size (int)
 * @param num_classes (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_roi_head(int fpn_ch, int roi_size, int num_classes, DType dtype,
                               DeviceType device) {
    ROIHead* head = cml_malloc(sizeof(ROIHead));
    if (!head)
        return NULL;

    if (module_init((Module*)head, "ROIHead", roi_head_forward, roi_head_free) != 0) {
        cml_free(head);
        return NULL;
    }

    int fc_in             = fpn_ch * roi_size * roi_size;
    head->roi_output_size = roi_size;
    head->fc1             = (Module*)nn_linear(fc_in, 1024, dtype, device, true);
    head->fc2             = (Module*)nn_linear(1024, 1024, dtype, device, true);
    head->cls_score       = (Module*)nn_linear(1024, num_classes, dtype, device, true);
    head->bbox_pred       = (Module*)nn_linear(1024, num_classes * 4, dtype, device, true);

    if (!head->fc1 || !head->fc2 || !head->cls_score || !head->bbox_pred) {
        module_free((Module*)head);
        return NULL;
    }
    zoo_adopt_params((Module*)head, head->fc1, "fc6");
    zoo_adopt_params((Module*)head, head->fc2, "fc7");
    zoo_adopt_params((Module*)head, head->cls_score, "cls_score");
    zoo_adopt_params((Module*)head, head->bbox_pred, "bbox_pred");

    return (Module*)head;
}

typedef struct {
    Module base;
    Sequential* conv_layers;
    Module* deconv;
    Module* mask_pred;
} MaskHead;

/**
 * Mask head forward: conv stack, transposed-conv upsample + ReLU, then per-class mask conv.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mask_head_forward(Module* module, Tensor* input) {
    MaskHead* head = (MaskHead*)module;
    if (!head || !input)
        return NULL;

    Tensor* x = module_forward((Module*)head->conv_layers, input);
    if (!x)
        return NULL;

    x = module_forward(head->deconv, x);
    if (!x)
        return NULL;
    x = f_relu(x);

    return module_forward(head->mask_pred, x);
}

/**
 * Free the mask head's conv stack, deconv upsampler and mask predictor.
 * @param module (Module*)
 * @return (void)
 */
static void mask_head_free(Module* module) {
    MaskHead* head = (MaskHead*)module;
    if (!head)
        return;
    if (head->conv_layers)
        module_free((Module*)head->conv_layers);
    if (head->deconv)
        module_free(head->deconv);
    if (head->mask_pred)
        module_free(head->mask_pred);
    cml_free(head);
}

/**
 * Build the mask head: four 3x3 convs, a 2x transposed conv, and a 1x1 per-class mask conv.
 * @param fpn_ch (int)
 * @param num_classes (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_mask_head(int fpn_ch, int num_classes, DType dtype, DeviceType device) {
    MaskHead* head = cml_malloc(sizeof(MaskHead));
    if (!head)
        return NULL;

    if (module_init((Module*)head, "MaskHead", mask_head_forward, mask_head_free) != 0) {
        cml_free(head);
        return NULL;
    }

    head->conv_layers = nn_sequential();
    for (int i = 0; i < 4; i++) {
        sequential_add(head->conv_layers,
                       (Module*)nn_conv2d(fpn_ch, fpn_ch, 3, 1, 1, 1, true, dtype, device));
        sequential_add(head->conv_layers, (Module*)nn_relu(false));
    }

    head->deconv    = (Module*)nn_conv_transpose2d(fpn_ch, fpn_ch, 2, 2, 0, 0, true, dtype, device);
    head->mask_pred = (Module*)nn_conv2d(fpn_ch, num_classes, 1, 1, 0, 1, true, dtype, device);

    if (!head->conv_layers || !head->deconv || !head->mask_pred) {
        module_free((Module*)head);
        return NULL;
    }
    zoo_adopt_params((Module*)head, (Module*)head->conv_layers, "mask_fcn");
    zoo_adopt_params((Module*)head, head->deconv, "conv5_mask");
    zoo_adopt_params((Module*)head, head->mask_pred, "mask_fcn_logits");

    return (Module*)head;
}

typedef struct {
    Module base;
    Module* backbone;
    Module* fpn;
    Module* rpn;
    Module* roi_head;
    Module* mask_head;
    int num_classes;
} MaskRCNN;

/**
 * Forward: backbone C2-C5, top-down FPN to P2, then RPN and ROI box head on the P2 level.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mask_rcnn_forward(Module* module, Tensor* input) {
    MaskRCNN* net = (MaskRCNN*)module;
    if (!net || !input)
        return NULL;

    Backbone* bb = (Backbone*)net->backbone;
    FPN* fpn     = (FPN*)net->fpn;
    if (!bb || !fpn)
        return NULL;

    Tensor* c1 = module_forward((Module*)bb->stem, input);
    if (!c1)
        return NULL;
    Tensor* c2 = module_forward((Module*)bb->layer1, c1);
    if (!c2)
        return NULL;
    Tensor* c3 = module_forward((Module*)bb->layer2, c2);
    if (!c3)
        return NULL;
    Tensor* c4 = module_forward((Module*)bb->layer3, c3);
    if (!c4)
        return NULL;
    Tensor* c5 = module_forward((Module*)bb->layer4, c4);
    if (!c5)
        return NULL;

    Tensor* p5 = module_forward(fpn->lateral5, c5);
    if (!p5)
        return NULL;
    Tensor* p4 = zoo_fpn_topdown_add(fpn->lateral4, c4, p5);
    if (!p4)
        return NULL;
    Tensor* p3 = zoo_fpn_topdown_add(fpn->lateral3, c3, p4);
    if (!p3)
        return NULL;
    Tensor* p2 = zoo_fpn_topdown_add(fpn->lateral2, c2, p3);
    if (!p2)
        return NULL;
    p2 = module_forward(fpn->smooth2, p2);
    if (!p2)
        return NULL;

    Tensor* rpn_out = module_forward(net->rpn, p2);
    if (!rpn_out)
        return NULL;

    return module_forward(net->roi_head, rpn_out);
}

/**
 * Free the Mask R-CNN backbone, FPN, RPN, ROI box head and mask head.
 * @param module (Module*)
 * @return (void)
 */
static void mask_rcnn_free(Module* module) {
    MaskRCNN* net = (MaskRCNN*)module;
    if (!net)
        return;
    if (net->backbone)
        module_free(net->backbone);
    if (net->fpn)
        module_free(net->fpn);
    if (net->rpn)
        module_free(net->rpn);
    if (net->roi_head)
        module_free(net->roi_head);
    if (net->mask_head)
        module_free(net->mask_head);
    cml_free(net);
}

/**
 * Build Mask R-CNN from @p cfg: ResNet-50+FPN backbone, RPN, and ROI box and mask heads.
 * @param cfg (const MaskRCNNConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_mask_rcnn_create(const MaskRCNNConfig* cfg, DType dtype, DeviceType device) {
    MaskRCNNConfig c = cfg ? *cfg : cml_zoo_mask_rcnn_default_config();
    if (c.num_classes <= 0)
        c.num_classes = 81;
    if (c.num_anchors <= 0)
        c.num_anchors = 9;
    if (c.fpn_channels <= 0)
        c.fpn_channels = 256;
    if (c.roi_output_size <= 0)
        c.roi_output_size = 7;
    if (c.mask_output_size <= 0)
        c.mask_output_size = 14;

    MaskRCNN* net = cml_malloc(sizeof(MaskRCNN));
    if (!net)
        return NULL;

    if (module_init((Module*)net, "MaskRCNN", mask_rcnn_forward, mask_rcnn_free) != 0) {
        cml_free(net);
        return NULL;
    }

    net->num_classes = c.num_classes;
    net->backbone    = create_backbone(dtype, device);
    net->fpn         = create_fpn(c.fpn_channels, dtype, device);
    net->rpn         = create_rpn(c.fpn_channels, c.num_anchors, dtype, device);
    net->roi_head =
        create_roi_head(c.fpn_channels, c.roi_output_size, c.num_classes, dtype, device);
    net->mask_head = create_mask_head(c.fpn_channels, c.num_classes, dtype, device);

    if (!net->backbone || !net->fpn || !net->rpn || !net->roi_head || !net->mask_head) {
        module_free((Module*)net);
        return NULL;
    }
    zoo_adopt_params((Module*)net, net->backbone, "backbone");
    zoo_adopt_params((Module*)net, net->fpn, "fpn");
    zoo_adopt_params((Module*)net, net->rpn, "rpn");
    zoo_adopt_params((Module*)net, net->roi_head, "roi_heads");
    zoo_adopt_params((Module*)net, net->mask_head, "mask_head");

    LOG_INFO("Created Mask R-CNN (%d classes, %d anchors, FPN %d, ROI %dx%d, mask %dx%d)",
             c.num_classes, c.num_anchors, c.fpn_channels, c.roi_output_size, c.roi_output_size,
             c.mask_output_size, c.mask_output_size);
    return (Module*)net;
}
