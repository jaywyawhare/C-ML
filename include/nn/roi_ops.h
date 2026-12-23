#ifndef CML_NN_ROI_OPS_H
#define CML_NN_ROI_OPS_H

#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * RoIAlign: pool a fixed-size bilinear crop of the features per box, differentiable in input.
 * @param input (Tensor*) features [N, C, H, W]
 * @param rois (Tensor*) [K, 5] rows (batch_index, x1, y1, x2, y2) in input-image coordinates
 * @param out_h (int)
 * @param out_w (int)
 * @param spatial_scale (float) feature size / image size (e.g. 0.25 for stride 4)
 * @param sampling_ratio (int) - samples per bin side; <= 0 means ceil(roi_size / out_size)
 * @param aligned (bool) - shift box corners by -0.5 pixel
 * @return (Tensor*) caller-owned realized [K, C, out_h, out_w] (tensor_free), NULL on error
 */
Tensor* cml_roi_align(Tensor* input, Tensor* rois, int out_h, int out_w, float spatial_scale,
                      int sampling_ratio, bool aligned);

/**
 * RoIAlign over a feature pyramid, picking each box's level by its area; differentiable in feats.
 * @param feats (Tensor**) [num_levels] feature maps [N, C, H_l, W_l], finest first
 * @param num_levels (int)
 * @param img_h (int) height of the image the boxes refer to
 * @param boxes (const float*) [n, 4] (x1, y1, x2, y2) in image coordinates
 * @param batch_index (const int*) - [n] image index of each box, NULL when all are image 0
 * @param n (int)
 * @param out_size (int)
 * @param sampling_ratio (int) - samples per bin side; <= 0 is adaptive
 * @param aligned (bool) - shift box corners by -0.5 pixel
 * @return (Tensor*) caller-owned realized [n, C, out_size, out_size], NULL on error
 */
Tensor* cml_multiscale_roi_align(Tensor** feats, int num_levels, int img_h, const float* boxes,
                                 const int* batch_index, int n, int out_size, int sampling_ratio,
                                 bool aligned);

/**
 * Intersection over union of two boxes.
 * @param a (const float*) - [4] (x1, y1, x2, y2)
 * @param b (const float*) - [4] (x1, y1, x2, y2)
 * @return (float)
 */
float cml_box_iou(const float* a, const float* b);

/**
 * Greedy non-maximum suppression within each category; equal scores keep the lower index first.
 * @param boxes (const float*) - [n, 4] (x1, y1, x2, y2)
 * @param scores (const float*) [n]
 * @param categories (const int*) - [n] category per box, NULL for a single category
 * @param n (int)
 * @param iou_threshold (float) - drop a box overlapping a kept one by more than this
 * @param keep (int*) [n] receives kept indices, by decreasing score
 * @return (int) number of kept boxes, -1 on bad arguments
 */
int cml_nms(const float* boxes, const float* scores, const int* categories, int n,
            float iou_threshold, int* keep);

/**
 * Apply box regression deltas to reference boxes.
 * @param ref (const float*) - [n, 4] (x1, y1, x2, y2)
 * @param deltas (const float*) - [n, 4] (dx, dy, dw, dh), divided by weights
 * @param n (int)
 * @param weights (const float*) [4] (wx, wy, ww, wh)
 * @param max_log_scale (float) - upper clamp on dw and dh, e.g. logf(1000.f / 16)
 * @param out (float*) - [n, 4] decoded boxes; must not alias an input
 * @return (void)
 */
void cml_box_decode(const float* ref, const float* deltas, int n, const float* weights,
                    float max_log_scale, float* out);

/**
 * Encode target boxes as regression deltas (dx, dy, dw, dh) from their reference boxes.
 * @param ref (const float*) - [n, 4] reference boxes (x1, y1, x2, y2)
 * @param target (const float*) - [n, 4] matched ground-truth boxes
 * @param n (int)
 * @param weights (const float*) - [4] (wx, wy, ww, wh) multiplied into the deltas
 * @param out (float*) [n, 4]
 * @return (void)
 */
void cml_box_encode(const float* ref, const float* target, int n, const float* weights, float* out);

/**
 * Anchor boxes for every cell of a feature map, ordered by row, column, ratio, then size.
 * @param sizes (const float*)
 * @param num_sizes (int)
 * @param ratios (const float*) - height / width
 * @param num_ratios (int)
 * @param grid_h (int)
 * @param grid_w (int)
 * @param stride_h (int)
 * @param stride_w (int)
 * @param out (float*) - [grid_h * grid_w * num_ratios * num_sizes, 4]
 * @return (int) number of anchors written, -1 on bad arguments
 */
int cml_anchor_grid(const float* sizes, int num_sizes, const float* ratios, int num_ratios,
                    int grid_h, int grid_w, int stride_h, int stride_w, float* out);

#ifdef __cplusplus
}
#endif

#endif
