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
 * Build RetinaNet on ResNet-50 with an FPN over levels P3-P7.
 * @param cfg (const RetinaNetConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*) - maps [B, 3, H, W] to [B, anchors, K + 4]: K class logits, then 4 box deltas
 */
Module* cml_zoo_retinanet_create(const RetinaNetConfig* cfg, DType dtype, DeviceType device);

#ifdef __cplusplus
}
#endif

#endif
