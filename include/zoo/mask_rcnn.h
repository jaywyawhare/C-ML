#ifndef CML_ZOO_MASK_RCNN_H
#define CML_ZOO_MASK_RCNN_H

#include "nn.h"
#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int num_classes;
    int num_anchors;
    int fpn_channels;
    int roi_output_size;
    int mask_output_size;
    int representation_size;
    int rpn_pre_nms_top_n;
    int rpn_post_nms_top_n;
    float rpn_nms_thresh;
    float box_score_thresh;
    float box_nms_thresh;
    int detections_per_img;
    bool aligned;
} MaskRCNNConfig;

typedef struct {
    int num_detections;
    Tensor* boxes;
    Tensor* scores;
    Tensor* labels;
    Tensor* image_ids;
    Tensor* masks;
} MaskRCNNDetections;

/**
 * Default Mask R-CNN configuration: 81 classes with background, 3 anchors, 100 detections an image.
 * @return (MaskRCNNConfig)
 */
MaskRCNNConfig cml_zoo_mask_rcnn_default_config(void);

/**
 * Build Mask R-CNN on ResNet-50 with an FPN; run it with cml_zoo_mask_rcnn_detect.
 * @param cfg (const MaskRCNNConfig*) - num_anchors must be a multiple of 3
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*) - its module_forward returns packed detection rows, NULL when there are none
 */
Module* cml_zoo_mask_rcnn_create(const MaskRCNNConfig* cfg, DType dtype, DeviceType device);

/**
 * Detect boxes [N, 4] (x1, y1, x2, y2) in input pixels and per-box masks, with an eval-mode model.
 * @param model (Module*)
 * @param images (Tensor*) - [B, 3, H, W], neither resized nor normalized here
 * @param out (MaskRCNNDetections*) - free with cml_zoo_mask_rcnn_detections_free; NULLs if N is 0
 * @return (int) 0 on success
 */
int cml_zoo_mask_rcnn_detect(Module* model, Tensor* images, MaskRCNNDetections* out);

/**
 * Run the backbone, FPN and RPN head of an eval-mode Mask R-CNN; results live until the IR reset.
 * @param model (Module*)
 * @param images (Tensor*) - [B, 3, H, W]
 * @param feats (Tensor**) - [5] receives P2-P6 [B, C, H/4..H/64, ...]
 * @param objectness (Tensor**) - [5] receives RPN logits [B, A, H_l, W_l]
 * @param deltas (Tensor**) - [5] receives RPN box deltas [B, 4A, H_l, W_l]
 * @return (int) 0 on success
 */
int cml_zoo_mask_rcnn_features(Module* model, Tensor* images, Tensor** feats, Tensor** objectness,
                               Tensor** deltas);

/**
 * Free the tensors of a MaskRCNNDetections and zero it.
 * @param dets (MaskRCNNDetections*)
 * @return (void)
 */
void cml_zoo_mask_rcnn_detections_free(MaskRCNNDetections* dets);

#ifdef __cplusplus
}
#endif

#endif
