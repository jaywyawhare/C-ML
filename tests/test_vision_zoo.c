#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "nn/roi_ops.h"
#include "zoo/zoo.h"
#include "zoo/efficientnet.h"
#include "zoo/yolov8.h"
#include "test_harness.h"

static const TensorConfig cpu = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Deterministic tensor of the given shape with values in [-1, 1).
 * @param shape (const int*)
 * @param ndim (int)
 * @param seed (unsigned)
 * @return (Tensor*)
 */
static Tensor* seeded(const int* shape, int ndim, unsigned seed) {
    size_t n = 1;
    for (int i = 0; i < ndim; i++)
        n *= (size_t)shape[i];
    float* v = malloc(n * sizeof(float));
    if (!v)
        return NULL;
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        v[i] = (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
    Tensor* t = tensor_from_data(v, shape, ndim, &cpu);
    free(v);
    return t;
}

/**
 * Training-mode U-Net forward on a grad-tracking input succeeds (the decoder upsamples used to
 * refuse grad-tracking inputs) and backward of sum(y) reaches the input and the first conv
 * weight with finite, non-zero gradients. Values are checked against PyTorch by
 * tools/parity/vision (unet, unet3d).
 * @param model (Module*)
 * @param x (Tensor*)
 * @return (int)
 */
static int unet_grad_flows(Module* model, Tensor* x) {
    module_set_training(model, true);
    tensor_set_requires_grad(x, true);
    Tensor* w    = model->parameters[0]->tensor;
    Tensor* y    = module_forward(model, x);
    Tensor* loss = y ? tensor_sum(y, -1, false) : NULL;
    int ok       = loss && tensor_ensure_executed(loss) == 0;
    if (ok)
        cml_backward(loss, NULL, false, false);
    Tensor* grads[2] = {x->grad, w->grad};
    for (int k = 0; ok && k < 2; k++) {
        ok             = grads[k] && tensor_ensure_executed(grads[k]) == 0;
        const float* d = ok ? tensor_data_ptr(grads[k]) : NULL;
        double mag     = 0.0;
        for (size_t i = 0; ok && i < grads[k]->numel; i++) {
            ok = isfinite(d[i]);
            mag += fabs((double)d[i]);
        }
        ok = ok && mag > 0.0;
    }
    cml_reset_ir_context();
    return ok;
}

/** @brief 2D U-Net trains end to end: gradients cross the bilinear upsamples. */
static int test_unet2d_backward(void) {
    CMLUNetConfig cfg = {.in_channels = 1, .num_classes = 2, .depth = 2, .base_filters = 4};
    Module* m         = cml_zoo_unet_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    int shape[4]      = {1, 1, 8, 8};
    Tensor* x         = seeded(shape, 4, 3u);
    int ok            = m && x && unet_grad_flows(m, x);
    tensor_free(x);
    module_free(m);
    return ok;
}

/** @brief 3D U-Net trains end to end: gradients cross the 5D nearest upsamples. */
static int test_unet3d_backward(void) {
    CMLUNet3DConfig cfg = {.in_channels = 1, .num_classes = 2, .depth = 1, .base_filters = 2};
    Module* m           = cml_zoo_unet3d_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    int shape[5]        = {1, 1, 4, 4, 4};
    Tensor* x           = seeded(shape, 5, 5u);
    int ok              = m && x && unet_grad_flows(m, x);
    tensor_free(x);
    module_free(m);
    return ok;
}

/**
 * Raw YOLOv8 head maps for a 32x32 input (nc = 1): DFL logits 0 (expected distance 7.5 per
 * side), class logits -10 except anchor 0 (2.0) and anchor 1 (1.5) of P3 and the P5 anchor (1.0).
 * @param lv (Tensor**)
 * @return (int)
 */
static int yolo_levels(Tensor** lv) {
    int sizes[3] = {4, 2, 1};
    for (int l = 0; l < 3; l++) {
        int hw = sizes[l] * sizes[l], shape[4] = {1, 65, sizes[l], sizes[l]};
        float* v = calloc((size_t)65 * hw, sizeof(float));
        if (!v)
            return -1;
        for (int p = 0; p < hw; p++)
            v[64 * hw + p] = -10.0f;
        if (l == 0) {
            v[64 * hw]     = 2.0f;
            v[64 * hw + 1] = 1.5f;
        }
        if (l == 2)
            v[64 * hw] = 1.0f;
        lv[l] = tensor_from_data(v, shape, 4, &cpu);
        free(v);
        if (!lv[l])
            return -1;
    }
    return 0;
}

/** @brief DFL expectation, dist2bbox * stride, sigmoid, conf filter, class-aware NMS, max_det. */
static int test_yolov8_decode(void) {
    Tensor* lv[3] = {NULL, NULL, NULL};
    YOLOv8Detections d, one;
    int ok = yolo_levels(lv) == 0 && cml_zoo_yolov8_decode(lv, 0.25f, 0.45f, 300, &d) == 0;
    ok     = ok && d.batch == 1 && d.num_detections == 2 && d.counts[0] == 2 && d.decoded &&
         d.decoded->shape[1] == 5 && d.decoded->shape[2] == 21;
    if (ok) {
        const float* y  = tensor_data_ptr(d.decoded);
        const float* b  = tensor_data_ptr(d.boxes);
        const float* s  = tensor_data_ptr(d.scores);
        const float* lb = tensor_data_ptr(d.labels);
        float want[8]   = {-56.0f, -56.0f, 64.0f, 64.0f, -224.0f, -224.0f, 256.0f, 256.0f};
        ok              = fabsf(y[0] - 4.0f) < 1e-4f && fabsf(y[21] - 4.0f) < 1e-4f &&
             fabsf(y[2 * 21] - 120.0f) < 1e-3f && fabsf(y[20] - 16.0f) < 1e-4f &&
             fabsf(y[2 * 21 + 20] - 480.0f) < 1e-3f;
        for (int i = 0; ok && i < 8; i++)
            ok = fabsf(b[i] - want[i]) < 1e-3f;
        ok = ok && fabsf(s[0] - 1.0f / (1.0f + expf(-2.0f))) < 1e-6f &&
             fabsf(s[1] - 1.0f / (1.0f + expf(-1.0f))) < 1e-6f && lb[0] == 0.0f && lb[1] == 0.0f;
    }
    ok = ok && cml_zoo_yolov8_decode(lv, 0.25f, 0.45f, 1, &one) == 0 && one.num_detections == 1;
    cml_zoo_yolov8_detections_free(&d);
    cml_zoo_yolov8_detections_free(&one);
    for (int l = 0; l < 3; l++)
        tensor_free(lv[l]);
    return ok;
}

/** @brief cml_zoo_yolov8_detect runs the model and keeps max_det per image. */
static int test_yolov8_detect(void) {
    YOLOv8Config cfg = yolov8n_config(2);
    Module* m        = cml_zoo_yolov8n(&cfg);
    int shape[4]     = {2, 3, 64, 64};
    Tensor* x        = seeded(shape, 4, 9u);
    YOLOv8Detections d;
    int ok = m && x;
    if (ok)
        module_set_training(m, false);
    ok = ok && cml_zoo_yolov8_detect(m, x, 0.0f, 0.7f, 5, &d) == 0 && d.batch == 2 &&
         d.counts[0] <= 5 && d.counts[1] <= 5 && d.num_detections == d.counts[0] + d.counts[1] &&
         d.decoded->shape[2] == 64 + 16 + 4;
    if (ok)
        cml_zoo_yolov8_detections_free(&d);
    tensor_free(x);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/** @brief EfficientNet honours width_mult / depth_mult and the B5-B7 BatchNorm eps. */
static int test_efficientnet_scaling_and_eps(void) {
    EfficientNetConfig half = efficientnet_b0_config(10);
    half.width_mult         = 0.5f;
    half.depth_mult         = 2.0f;
    EfficientNetConfig b0   = efficientnet_b0_config(10);
    EfficientNetConfig b5   = efficientnet_b5_config(10);
    Module* m_half          = cml_zoo_efficientnet_b0(&half);
    Module* m_b0            = cml_zoo_efficientnet_b0(&b0);
    int ok                  = m_half && m_b0 && b5.bn_eps == 1e-3f && b0.bn_eps == 1e-5f;
    if (ok) {
        Conv2d* stem_half   = (Conv2d*)sequential_get((Sequential*)m_half, 0);
        Conv2d* stem_b0     = (Conv2d*)sequential_get((Sequential*)m_b0, 0);
        BatchNormState* bn0 = (BatchNormState*)sequential_get((Sequential*)m_b0, 1);
        int blocks_half     = sequential_get_length((Sequential*)m_half);
        int blocks_b0       = sequential_get_length((Sequential*)m_b0);
        ok = stem_half->out_channels == 16 && stem_b0->out_channels == 32 && bn0->eps == 1e-5f &&
             blocks_b0 == 3 + 16 + 7 && blocks_half == 3 + 32 + 7;
    }
    module_free(m_half);
    module_free(m_b0);
    if (ok) {
        b5.width_mult      = 0.25f;
        b5.depth_mult      = 0.25f;
        Module* m          = cml_zoo_efficientnet_b5(&b5);
        BatchNormState* bn = m ? (BatchNormState*)sequential_get((Sequential*)m, 1) : NULL;
        ok                 = bn && bn->eps == 1e-3f;
        module_free(m);
    }
    return ok;
}

/** @brief RetinaNet P6 is conv3x3/s2 over P5 (fpn_channels inputs), as in torchvision v1. */
static int test_retinanet_p6_from_p5(void) {
    RetinaNetConfig cfg = cml_zoo_retinanet_default_config();
    cfg.fpn_channels    = 8;
    Module* m           = cml_zoo_retinanet_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    Parameter* p6       = m ? module_get_parameter(m, "fpn.p6.weight") : NULL;
    int ok = p6 && p6->tensor->ndim == 4 && p6->tensor->shape[0] == 8 && p6->tensor->shape[1] == 8;
    module_free(m);
    return ok;
}

/** @brief Mask R-CNN defaults to torchvision's aligned = false; features expose P2-P6 + RPN. */
static int test_mask_rcnn_features(void) {
    MaskRCNNConfig cfg = cml_zoo_mask_rcnn_default_config();
    cfg.num_classes    = 3;
    Module* m          = cml_zoo_mask_rcnn_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    int shape[4]       = {1, 3, 64, 64};
    Tensor* x          = seeded(shape, 4, 13u);
    Tensor *f[5], *o[5], *d[5];
    int ok = !cfg.aligned && m && x;
    if (ok)
        module_set_training(m, false);
    ok = ok && cml_zoo_mask_rcnn_features(m, x, f, o, d) == 0;
    for (int l = 0; ok && l < 5; l++)
        ok = f[l]->shape[1] == 256 && f[l]->shape[2] == 16 >> l && o[l]->shape[1] == 3 &&
             d[l]->shape[1] == 12 && o[l]->shape[2] == 16 >> l;
    tensor_free(x);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/** @brief Runs the vision zoo behaviour tests. */
int main(void) {
    cml_init();
    printf("Vision zoo tests\n");
    TEST(unet2d_backward);
    TEST(unet3d_backward);
    TEST(yolov8_decode);
    TEST(yolov8_detect);
    TEST(efficientnet_scaling_and_eps);
    TEST(retinanet_p6_from_p5);
    TEST(mask_rcnn_features);
    cml_cleanup();
    return TEST_SUMMARY();
}
