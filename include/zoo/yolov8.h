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

#ifdef __cplusplus
}
#endif

#endif
