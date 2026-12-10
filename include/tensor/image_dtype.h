#ifndef CML_IMAGE_DTYPE_H
#define CML_IMAGE_DTYPE_H

#include "tensor/tensor.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CML_IMAGE_NONE = 0,
    CML_IMAGE_RGBA8,
    CML_IMAGE_RGBA16F,
    CML_IMAGE_RGBA32F,
    CML_IMAGE_R32F,
    CML_IMAGE_RG32F,
    CML_IMAGE_R16F,
    CML_IMAGE_RG16F,
} CMLImageFormat;

typedef struct CMLImageTensor {
    Tensor* tensor;
    CMLImageFormat format;
    int width;
    int height;
    int channels;
    int base_shape[4];
    int base_ndim;
    void* texture_handle;
    bool is_bound;
} CMLImageTensor;

bool cml_image_dtype_compatible(const int* shape, int ndim, CMLImageFormat format);
CMLImageFormat cml_image_dtype_select(const int* shape, int ndim);
CMLImageTensor* cml_image_tensor_create(Tensor* tensor, CMLImageFormat format);
Tensor* cml_image_tensor_to_regular(CMLImageTensor* img);

/**
 * Does NOT free underlying tensor
 * @param img (CMLImageTensor*)
 * @return (void)
 */
void cml_image_tensor_free(CMLImageTensor* img);

void cml_image_dtype_dims(const int* shape, int ndim, CMLImageFormat format, int* out_width,
                          int* out_height);
int cml_image_dtype_bpp(CMLImageFormat format);
int cml_image_dtype_channels(CMLImageFormat format);
const char* cml_image_dtype_name(CMLImageFormat format);
size_t cml_image_tensor_memory(const CMLImageTensor* img);
void cml_image_tensor_print(const CMLImageTensor* img);

#ifdef __cplusplus
}
#endif

#endif
