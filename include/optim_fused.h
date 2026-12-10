#ifndef CML_OPTIM_FUSED_H
#define CML_OPTIM_FUSED_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLFusedAdam CMLFusedAdam;

CMLFusedAdam* cml_fused_adam_create(Parameter** params, int n, float lr, float beta1, float beta2,
                                    float eps, float weight_decay);

int cml_fused_adam_step(CMLFusedAdam* opt);

size_t cml_fused_adam_numel(const CMLFusedAdam* opt);

void cml_fused_adam_free(CMLFusedAdam* opt);

#ifdef __cplusplus
}
#endif

#endif
