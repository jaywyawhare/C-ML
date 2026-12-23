#ifndef CML_NN_LAYERS_UPSAMPLE_H
#define CML_NN_LAYERS_UPSAMPLE_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { UPSAMPLE_NEAREST, UPSAMPLE_BILINEAR, UPSAMPLE_BICUBIC } UpsampleMode;

#define UPSAMPLE_MAX_DIMS 3

typedef struct Upsample {
    Module base;

    float scale_factor;
    int output_size[UPSAMPLE_MAX_DIMS];
    int num_output_dims;
    UpsampleMode mode;
    bool align_corners;
} Upsample;

/**
 * Create an upsampling layer from either a scale factor or an output size.
 * @param scale_factor (float) - when > 0, output_size is ignored
 * @param output_size (const int*) - spatial sizes, used when scale_factor <= 0
 * @param num_output_dims (int)
 * @param mode (UpsampleMode)
 * @param align_corners (bool)
 * @return (Upsample*)
 */
Upsample* nn_upsample(float scale_factor, const int* output_size, int num_output_dims,
                      UpsampleMode mode, bool align_corners);

Tensor* upsample_forward(Module* module, Tensor* input);

/**
 * Functional interpolation (stateless, no module required)
 * @param input (Tensor*)
 * @param output_size (const int*)
 * @param num_dims (int)
 * @param mode (UpsampleMode)
 * @param align_corners (bool)
 * @return (Tensor*)
 */
Tensor* f_interpolate(Tensor* input, const int* output_size, int num_dims, UpsampleMode mode,
                      bool align_corners);

#ifdef __cplusplus
}
#endif

#endif
