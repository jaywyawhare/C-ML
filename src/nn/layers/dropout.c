#include "nn/layers/dropout.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Zero elements with probability p and scale the rest by 1/(1-p); returns x itself when inactive.
 * @param x (Tensor*)
 * @param p (float)
 * @param training (bool)
 * @return (Tensor*)
 */
Tensor* nn_dropout_apply(Tensor* x, float p, bool training) {
    if (!x || !training || !(p > 0.0f))
        return x;
    TensorConfig cfg = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    if (p >= 1.0f)
        return tensor_zeros(x->shape, x->ndim, &cfg);
    Tensor* rand      = tensor_rand(x->shape, x->ndim, &cfg);
    Tensor* threshold = tensor_full(x->shape, x->ndim, &cfg, p);
    Tensor* scale     = tensor_full(x->shape, x->ndim, &cfg, 1.0f / (1.0f - p));
    Tensor* keep      = rand && threshold && scale ? uop_cmpgt(rand, threshold) : NULL;
    Tensor* mask      = keep ? uop_mul(keep, scale) : NULL;
    tensor_free(rand);
    tensor_free(threshold);
    tensor_free(scale);
    tensor_free(keep);
    if (!mask)
        return NULL;
    Tensor* out = uop_mul(x, mask);
    tensor_free(mask);
    return out;
}

/**
 * Apply dropout in training mode; return the input itself in eval mode.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* dropout_forward(Module* module, Tensor* input) {
    Dropout* dropout = (Dropout*)module;
    if (!dropout || !input)
        return NULL;
    return nn_dropout_apply(input, dropout->p, module_is_training(module));
}

/**
 * Free the Dropout module (no owned parameters).
 * @param module (Module*)
 * @return (void)
 */
static void dropout_free(Module* module) { cml_free(module); }

/**
 * Construct a Dropout layer with drop probability p. Returns NULL on failure.
 * @param p (float)
 * @param inplace (bool)
 * @return (Dropout*)
 */
Dropout* nn_dropout(float p, bool inplace) {
    Dropout* dropout = cml_malloc(sizeof(Dropout));
    if (!dropout)
        return NULL;

    if (module_init((Module*)dropout, "Dropout", dropout_forward, dropout_free) != 0) {
        cml_free(dropout);
        return NULL;
    }

    dropout->p       = p;
    dropout->inplace = inplace;

    return dropout;
}
