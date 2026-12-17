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
 * Default Mask R-CNN config (torchvision eval settings): 81 classes incl. background, 3 anchors
 * (ratios 0.5/1/2, sizes 32..512 on P2..P6), 256 FPN channels, 7x7 box RoIs, 14x14 mask RoIs,
 * 1024-wide box head, RPN top-1000 per level / 1000 after NMS 0.7, score > 0.05, NMS 0.5, 100 dets,
 * RoIAlign aligned = false (torchvision's MultiScaleRoIAlign; set true for half-pixel alignment).
 * @return (MaskRCNNConfig)
 */
MaskRCNNConfig cml_zoo_mask_rcnn_default_config(void);

/**
 * Build Mask R-CNN: ResNet-50 body, FPN P2-P5 (+ P6 = maxpool k1 s2 of P5 for the RPN), RPN
 * head (shared 3x3 conv, A objectness and 4A deltas per level), box head (2 FC + class/box
 * predictors) and mask head (4 conv + 2x deconv + 1x1). num_anchors must be a multiple of 3
 * (num_anchors / 3 sizes per octave). module_forward runs cml_zoo_mask_rcnn_detect and returns
 * the packed caller-owned [N, 7 + (2*mask_output_size)^2] rows (image_id, x1, y1, x2, y2, score,
 * label, mask...), or NULL on error or when nothing is detected.
 * @param cfg (const MaskRCNNConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_mask_rcnn_create(const MaskRCNNConfig* cfg, DType dtype, DeviceType device);

/**
 * Eval-mode inference on preprocessed images [B, 3, H, W] (no resize/normalize; boxes are in
 * input pixels). Fills @p out with caller-owned eager CPU tensors (free with
 * cml_zoo_mask_rcnn_detections_free): boxes [N, 4] (x1, y1, x2, y2), scores [N], labels [N]
 * (class ids >= 1, as floats), image_ids [N], masks [N, 1, 2*mask_output_size, 2*mask_output_size]
 * (per-box sigmoid probabilities of the predicted class, not pasted into the image). Detections
 * are grouped by image and sorted by decreasing score; when N == 0 every tensor is NULL. RoIAlign
 * uses sampling_ratio 2 and cfg.aligned. Training-mode losses are not implemented: the model
 * must be in eval mode. Lazy intermediates stay graph-owned until cml_reset_ir_context.
 * @param model (Module*)
 * @param images (Tensor*)
 * @param out (MaskRCNNDetections*)
 * @return (int) 0 on success
 */
int cml_zoo_mask_rcnn_detect(Module* model, Tensor* images, MaskRCNNDetections* out);

/**
 * Backbone + FPN and RPN head of an eval-mode Mask R-CNN on images [B, 3, H, W]: feats[0..4] are
 * P2-P6 [B, C, H/4..H/64, ...] (P6 = maxpool k1 s2 of P5), objectness[l] [B, A, H_l, W_l] and
 * deltas[l] [B, 4A, H_l, W_l] the RPN logits / box deltas (torchvision RPNHead layout). Lazy
 * results, graph-owned until cml_reset_ir_context.
 * @param model (Module*)
 * @param images (Tensor*)
 * @param feats (Tensor**) [5]
 * @param objectness (Tensor**) [5]
 * @param deltas (Tensor**) [5]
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
