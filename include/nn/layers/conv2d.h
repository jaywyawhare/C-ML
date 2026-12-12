#ifndef CML_NN_LAYERS_CONV2D_H
#define CML_NN_LAYERS_CONV2D_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Conv2d {
    Module base;

    int in_channels;
    int out_channels;
    int kernel_size[2];
    int stride[2];
    int padding[2];
    int dilation[2];
    int groups;
    bool use_bias;

    Parameter* weight;
    Parameter* bias;
} Conv2d;

Conv2d* nn_conv2d(int in_channels, int out_channels, int kernel_size, int stride, int padding,
                  int dilation, bool use_bias, DType dtype, DeviceType device);
Conv2d* nn_conv2d_grouped(int in_channels, int out_channels, int kernel_size, int stride,
                          int padding, int dilation, int groups, bool use_bias, DType dtype,
                          DeviceType device);

#ifdef __cplusplus
}
#endif

#endif
