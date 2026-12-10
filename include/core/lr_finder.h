#ifndef CML_CORE_LR_FINDER_H
#define CML_CORE_LR_FINDER_H

#include "nn.h"
#include "optim.h"
#include "core/dataset.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLLRFindResult {
    float* lrs;
    float* losses;
    int count;
    float suggested_lr;
} CMLLRFindResult;

/**
 * Run an LR range test sweeping @p lr_min to @p lr_max, restoring model and optimizer state
 * afterwards.
 * @param model (Module*)
 * @param loader (DataLoader*)
 * @param opt (Optimizer*)
 * @param loss_fn (Tensor* (*)(Tensor*, Tensor*))
 * @param lr_min (float)
 * @param lr_max (float)
 * @param num_steps (int)
 * @return (CMLLRFindResult*)
 */
CMLLRFindResult* cml_lr_range_find(Module* model, DataLoader* loader, Optimizer* opt,
                                   Tensor* (*loss_fn)(Tensor*, Tensor*), float lr_min, float lr_max,
                                   int num_steps);

/**
 * Free a learning-rate range-test result.
 * @param r (CMLLRFindResult*)
 * @return (void)
 */
void cml_lr_find_result_free(CMLLRFindResult* r);

#ifdef __cplusplus
}
#endif

#endif
