#ifndef CML_ZOO_RETINANET_H
#define CML_ZOO_RETINANET_H

#include "nn.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int num_classes;
    int num_anchors;
    int fpn_channels;
} RetinaNetConfig;

RetinaNetConfig cml_zoo_retinanet_default_config(void);

/**
 * RetinaNet: ResNet-50 body, FPN P3-P5 (strides 8/16/32), P6 = conv3x3/s2(C5),
 * P7 = conv3x3/s2(relu(P6)), and shared class (A*K) and box (A*4) subnets on all five levels.
 * module_forward(images [B, 3, H, W]) returns [B, sum_l H_l*W_l*A, K + 4]: levels P3..P7 in order,
 * rows (y, x, anchor) within a level, columns 0..K-1 class logits and K..K+3 box deltas.
 * @param cfg (const RetinaNetConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_retinanet_create(const RetinaNetConfig* cfg, DType dtype, DeviceType device);

#ifdef __cplusplus
}
#endif

#endif
