#ifndef CML_ZOO_YOLOV8_H
#define CML_ZOO_YOLOV8_H

#include "nn.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define YOLOV8_REG_MAX 16

typedef struct {
    int num_classes;
    int input_size;
    float conf_threshold;
    float nms_threshold;
    DType dtype;
    DeviceType device;
} YOLOv8Config;

YOLOv8Config yolov8n_config(int num_classes);
YOLOv8Config yolov8s_config(int num_classes);
YOLOv8Config yolov8m_config(int num_classes);
YOLOv8Config yolov8l_config(int num_classes);
YOLOv8Config yolov8x_config(int num_classes);

Module* cml_zoo_yolov8n(const YOLOv8Config* config);
Module* cml_zoo_yolov8s(const YOLOv8Config* config);
Module* cml_zoo_yolov8m(const YOLOv8Config* config);
Module* cml_zoo_yolov8l(const YOLOv8Config* config);
Module* cml_zoo_yolov8x(const YOLOv8Config* config);

/**
 * Raw per-scale Detect outputs of a cml_zoo_yolov8* model for images [B, 3, H, W] (H, W multiples
 * of 32): out[i] = [B, 4*YOLOV8_REG_MAX + num_classes, H/s_i, W/s_i] for strides s = 8, 16, 32;
 * channels 0..63 are DFL box-distance logits (l, t, r, b x 16 bins), the rest class logits.
 * module_forward returns the same three maps flattened and concatenated:
 * [B, 4*YOLOV8_REG_MAX + num_classes, sum_i (H/s_i)*(W/s_i)], P3 first, row-major per scale.
 * @param model (Module*)
 * @param input (Tensor*)
 * @param out (Tensor**)
 * @return (int) 0 on success
 */
int cml_zoo_yolov8_forward_levels(Module* model, Tensor* input, Tensor** out);

typedef struct {
    int batch;
    int num_detections;
    int* counts;
    Tensor* boxes;
    Tensor* scores;
    Tensor* labels;
    Tensor* image_ids;
    Tensor* decoded;
} YOLOv8Detections;

/**
 * Ultralytics YOLOv8 inference post-processing of the three raw Detect maps (strides 8, 16, 32;
 * see cml_zoo_yolov8_forward_levels). decoded [B, 4 + nc, A] is the Detect head's inference
 * output: per anchor (A = sum H_i*W_i, P3 first, row-major) the DFL box (softmax over the
 * YOLOV8_REG_MAX bins -> expected distances l, t, r, b), dist2bbox around the make_anchors centre
 * (x + 0.5, y + 0.5) as (cx, cy, w, h) times the stride, then sigmoid class scores. Detections
 * follow non_max_suppression: best class per anchor, kept when its score > @p conf, at most 30000
 * candidates by score, class-aware NMS (cml_nms) at @p iou on (x1, y1, x2, y2) boxes, the first
 * @p max_det per image. boxes [N, 4] (input pixels), scores [N], labels [N] (class ids as
 * floats), image_ids [N] are grouped by image by decreasing score (NULL when N == 0); counts[b] is
 * the number for image b. Everything is caller-owned: free with cml_zoo_yolov8_detections_free.
 * @param levels (Tensor**) [3] [B, 4*YOLOV8_REG_MAX + nc, H/8, W/8], ..., [.., H/32, W/32]
 * @param conf (float)
 * @param iou (float)
 * @param max_det (int)
 * @param out (YOLOv8Detections*)
 * @return (int) 0 on success
 */
int cml_zoo_yolov8_decode(Tensor** levels, float conf, float iou, int max_det,
                          YOLOv8Detections* out);

/**
 * cml_zoo_yolov8_forward_levels followed by cml_zoo_yolov8_decode (inference only).
 * @param model (Module*)
 * @param images (Tensor*) [B, 3, H, W], H and W multiples of 32
 * @param conf (float) e.g. 0.25
 * @param iou (float) e.g. 0.45
 * @param max_det (int) e.g. 300
 * @param out (YOLOv8Detections*)
 * @return (int) 0 on success
 */
int cml_zoo_yolov8_detect(Module* model, Tensor* images, float conf, float iou, int max_det,
                          YOLOv8Detections* out);

/**
 * Free the tensors and counts of a YOLOv8Detections and zero it.
 * @param d (YOLOv8Detections*)
 * @return (void)
 */
void cml_zoo_yolov8_detections_free(YOLOv8Detections* d);

#ifdef __cplusplus
}
#endif

#endif
