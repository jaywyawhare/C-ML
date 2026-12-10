#ifndef CML_CORE_INTERPRET_H
#define CML_CORE_INTERPRET_H

#include "nn.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Saliency map: |d output[target_class] / d input| for each input element.
 * @param model (Module*)
 * @param input (Tensor*)
 * @param target_class (int)
 * @return (Tensor*)
 */
Tensor* cml_saliency(Module* model, Tensor* input, int target_class);

/**
 * Integrated gradients of output[target_class] with respect to input along the baseline path.
 * @param model (Module*)
 * @param input (Tensor*)
 * @param baseline (Tensor*)
 * @param target_class (int)
 * @param steps (int)
 * @return (Tensor*)
 */
Tensor* cml_integrated_gradients(Module* model, Tensor* input, Tensor* baseline, int target_class,
                                 int steps);

#ifdef __cplusplus
}
#endif

#endif
