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
 * Raw detection maps of a YOLOv8 model at strides s = 8, 16 and 32: box bins, then class logits.
 * @param model (Module*)
 * @param input (Tensor*) - [B, 3, H, W], H and W multiples of 32
 * @param out (Tensor**) - [3] receives [B, 4*YOLOV8_REG_MAX + nc, H/s, W/s]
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
 * Decode raw YOLOv8 maps to (x1, y1, x2, y2) boxes in input pixels, with NMS within each class.
 * @param levels (Tensor**) - [3] outputs of cml_zoo_yolov8_forward_levels
 * @param conf (float) - minimum class score
 * @param iou (float) - overlap threshold for suppression
 * @param max_det (int) - most detections kept per image
 * @param out (YOLOv8Detections*) - free with cml_zoo_yolov8_detections_free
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
