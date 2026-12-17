#ifndef CML_NN_LAYERS_DROPOUT_H
#define CML_NN_LAYERS_DROPOUT_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Dropout {
    Module base;
    float p;
    bool inplace;
} Dropout;

Dropout* nn_dropout(float p, bool inplace);

Tensor* nn_dropout_apply(Tensor* x, float p, bool training);

#ifdef __cplusplus
}
#endif

#endif
