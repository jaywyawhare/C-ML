#ifndef CML_NN_ROI_OPS_H
#define CML_NN_ROI_OPS_H

#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * RoIAlign (torchvision.ops.roi_align semantics) on f32 features; differentiable w.r.t. @p input
 * (a custom autograd op whose backward scatters bilinearly like torchvision's). Each bin averages
 * bilinear samples on a sampling_ratio x sampling_ratio grid (adaptive ceil(roi_size / out_size)
 * when sampling_ratio <= 0); aligned shifts box corners by -0.5 pixel. Samples outside [-1, H] x
 * [-1, W] contribute 0.
 * @param input (Tensor*) features [N, C, H, W]
 * @param rois (Tensor*) [K, 5] rows (batch_index, x1, y1, x2, y2) in input-image coordinates
 * @param out_h (int)
 * @param out_w (int)
 * @param spatial_scale (float) feature size / image size (e.g. 0.25 for stride 4)
 * @param sampling_ratio (int)
 * @param aligned (bool)
 * @return (Tensor*) caller-owned realized [K, C, out_h, out_w] (tensor_free), NULL on error
 */
Tensor* cml_roi_align(Tensor* input, Tensor* rois, int out_h, int out_w, float spatial_scale,
                      int sampling_ratio, bool aligned);

/**
 * torchvision MultiScaleRoIAlign: level scales are 2^round(log2(feature_h / img_h)), and each box
 * is pooled from level floor(4 + log2(sqrt(area) / 224) + 1e-6) clamped to the available levels
 * (LevelMapper). Differentiable w.r.t. every feature map: the levels are flattened and
 * concatenated lazily (graph-owned) so the gradient reaches all of them through one custom op.
 * @param feats (Tensor**) [num_levels] feature maps [N, C, H_l, W_l], finest first
 * @param num_levels (int)
 * @param img_h (int) height of the image the boxes refer to
 * @param boxes (const float*) [n, 4] (x1, y1, x2, y2) in image coordinates
 * @param batch_index (const int*) [n] image index of each box inside the feature maps, or NULL
 *        when every box belongs to image 0
 * @param n (int)
 * @param out_size (int)
 * @param sampling_ratio (int)
 * @param aligned (bool) torchvision's MultiScaleRoIAlign uses false
 * @return (Tensor*) caller-owned realized [n, C, out_size, out_size], NULL on error
 */
Tensor* cml_multiscale_roi_align(Tensor** feats, int num_levels, int img_h, const float* boxes,
                                 const int* batch_index, int n, int out_size, int sampling_ratio,
                                 bool aligned);

/**
 * Intersection over union of two (x1, y1, x2, y2) boxes, inter / (area_a + area_b - inter)
 * (torchvision box_iou).
 * @param a (const float*) [4]
 * @param b (const float*) [4]
 * @return (float)
 */
float cml_box_iou(const float* a, const float* b);

/**
 * Greedy (batched) non-maximum suppression with torchvision semantics: boxes (x1, y1, x2, y2),
 * IoU = inter / (area_a + area_b - inter), a box is dropped when its IoU with a kept box of the
 * same category exceeds iou_threshold. Equal scores keep the lower index first.
 * @param boxes (const float*) [n, 4]
 * @param scores (const float*) [n]
 * @param categories (const int*) [n] category per box, or NULL to treat all boxes as one category
 * @param n (int)
 * @param iou_threshold (float)
 * @param keep (int*) [n] receives kept indices, by decreasing score
 * @return (int) number of kept boxes, -1 on bad arguments
 */
int cml_nms(const float* boxes, const float* scores, const int* categories, int n,
            float iou_threshold, int* keep);

/**
 * torchvision BoxCoder.decode_single: apply (dx, dy, dw, dh) / weights to reference boxes
 * (x1, y1, x2, y2), widths x2 - x1; dw and dh are clamped to @p max_log_scale before exp.
 * @param ref (const float*) [n, 4]
 * @param deltas (const float*) [n, 4]
 * @param n (int)
 * @param weights (const float*) [4] (wx, wy, ww, wh)
 * @param max_log_scale (float) e.g. logf(1000.f / 16)
 * @param out (float*) [n, 4] decoded boxes (may alias neither input)
 * @return (void)
 */
void cml_box_decode(const float* ref, const float* deltas, int n, const float* weights,
                    float max_log_scale, float* out);

/**
 * torchvision BoxCoder.encode_single: (dx, dy, dw, dh) = weights * (dcx / w, dcy / h,
 * log(tw / w), log(th / h)) of each target box relative to its reference box.
 * @param ref (const float*) [n, 4] reference boxes (anchors / proposals)
 * @param target (const float*) [n, 4] matched ground-truth boxes
 * @param n (int)
 * @param weights (const float*) [4] (wx, wy, ww, wh)
 * @param out (float*) [n, 4]
 * @return (void)
 */
void cml_box_encode(const float* ref, const float* target, int n, const float* weights, float* out);

/**
 * torchvision AnchorGenerator anchors for one feature map: cell anchors
 * round([-w, -h, w, h] / 2) with h = size * sqrt(ratio), w = size / sqrt(ratio) (ratio-major,
 * size-minor), shifted by (x * stride_w, y * stride_h); output rows are ordered
 * ((y * grid_w + x) * num_cell + cell).
 * @param sizes (const float*)
 * @param num_sizes (int)
 * @param ratios (const float*)
 * @param num_ratios (int)
 * @param grid_h (int)
 * @param grid_w (int)
 * @param stride_h (int)
 * @param stride_w (int)
 * @param out (float*) [grid_h * grid_w * num_sizes * num_ratios, 4]
 * @return (int) number of anchors written, -1 on bad arguments
 */
int cml_anchor_grid(const float* sizes, int num_sizes, const float* ratios, int num_ratios,
                    int grid_h, int grid_w, int stride_h, int stride_w, float* out);

#ifdef __cplusplus
}
#endif

#endif
