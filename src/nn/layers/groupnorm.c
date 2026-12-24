#include "nn/layers/groupnorm.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * GroupNorm forward over [N,C,...] with optional per-channel affine; NULL on shape mismatch.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* groupnorm_forward(Module* module, Tensor* input) {
    GroupNorm* gn = (GroupNorm*)module;

    if (!gn || !input)
        return NULL;

    if (input->ndim < 2) {
        LOG_ERROR("GroupNorm expects at least 2D input, got %dD", input->ndim);
        return NULL;
    }

    int C = input->shape[1];
    if (C != gn->num_channels) {
        LOG_ERROR("GroupNorm: input channels (%d) doesn't match num_channels (%d)", C,
                  gn->num_channels);
        return NULL;
    }

    return nn_norm_groups(input, gn->weight, gn->bias, C / gn->num_groups, gn->eps);
}

/**
 * Create a GroupNorm layer; NULL if num_channels is not divisible by num_groups or on failure.
 * @param num_groups (int)
 * @param num_channels (int)
 * @param eps (float) - 1e-5 if not positive
 * @param affine (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (GroupNorm*)
 */
GroupNorm* nn_groupnorm(int num_groups, int num_channels, float eps, bool affine, DType dtype,
                        DeviceType device) {
    if (num_groups <= 0 || num_channels <= 0) {
        LOG_ERROR("GroupNorm: num_groups (%d) and num_channels (%d) must be positive", num_groups,
                  num_channels);
        return NULL;
    }
    if (num_channels % num_groups != 0) {
        LOG_ERROR("num_channels (%d) must be divisible by num_groups (%d)", num_channels,
                  num_groups);
        return NULL;
    }

    GroupNorm* gn = cml_malloc(sizeof(GroupNorm));
    if (!gn)
        return NULL;

    if (module_init((Module*)gn, "GroupNorm", groupnorm_forward, NULL) != 0) {
        cml_free(gn);
        return NULL;
    }

    gn->num_groups   = num_groups;
    gn->num_channels = num_channels;
    gn->eps          = eps > 0 ? eps : 1e-5f;
    gn->affine       = affine;

    if (affine) {
        if (nn_add_affine_params((Module*)gn, num_channels, dtype, device, &gn->weight,
                                 &gn->bias) != 0)
            return NULL;
    } else {
        gn->weight = NULL;
        gn->bias   = NULL;
    }

    return gn;
}
