#include "nn/layers/batchnorm1d.h"
#include "nn/layers/batchnorm2d.h"
#include "nn/layers/batchnorm3d.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "ops/ir/execution.h"
#include "autograd/autograd.h"
#include "core/logging.h"
#include <string.h>
#include "alloc/cml_allocator.h"

#define NORM_MAX_NDIM CML_MAX_NDIM

/**
 * Write shape to out with every dim set to 1 except channel_dim.
 * @param out (int*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param channel_dim (int)
 * @return (void)
 */
static void channel_broadcast_shape(int* out, const int* shape, int ndim, int channel_dim) {
    for (int i = 0; i < ndim; i++)
        out[i] = (i == channel_dim) ? shape[channel_dim] : 1;
}

/**
 * Compute weight * x + bias along channel_dim; returns x unchanged if weight or bias is NULL.
 * @param x (Tensor*)
 * @param weight (const Parameter*)
 * @param bias (const Parameter*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param channel_dim (int)
 * @return (Tensor*)
 */
Tensor* nn_norm_affine(Tensor* x, const Parameter* weight, const Parameter* bias, const int* shape,
                       int ndim, int channel_dim) {
    if (!x || !weight || !bias || ndim > NORM_MAX_NDIM)
        return x;

    int stat_shape[NORM_MAX_NDIM];
    channel_broadcast_shape(stat_shape, shape, ndim, channel_dim);

    Tensor* gamma = uop_reshape_to(weight->tensor, stat_shape, ndim);
    Tensor* beta  = uop_reshape_to(bias->tensor, stat_shape, ndim);
    return uop_add(uop_mul(gamma, x), beta);
}

/**
 * Normalize the channels of [N, C, ...] x with the single-pass op built for training on the CPU.
 * @param x (Tensor*)
 * @param weight (const Parameter*)
 * @param bias (const Parameter*)
 * @param groups (int) - channel groups per sample, or 0 for channels pooled over the batch
 * @param eps (float)
 * @param stats (Tensor**) - receives the mean and variance per statistic group; may be NULL
 * @return (Tensor*) - NULL when the op does not apply and the primitive ops must be used
 */
static Tensor* norm_channels(Tensor* x, const Parameter* weight, const Parameter* bias, int groups,
                             float eps, Tensor** stats) {
    if (!autograd_is_grad_enabled() || x->dtype != DTYPE_FLOAT32 || x->numel == 0 ||
        !weight != !bias || !cml_ir_targets_cpu())
        return NULL;
    Tensor* in[5] = {x, NULL, NULL, weight ? weight->tensor : NULL, bias ? bias->tensor : NULL};
    if (!x->requires_grad && !(weight && (in[3]->requires_grad || in[4]->requires_grad)))
        return NULL;
    if (weight && (in[3]->dtype != DTYPE_FLOAT32 || in[4]->dtype != DTYPE_FLOAT32))
        return NULL;
    autograd_set_grad_mode(false);
    in[1] = uop_channel_norm(CHANNEL_NORM_MEAN, in, 1, groups, eps);
    in[2] = in[1] ? uop_channel_norm(CHANNEL_NORM_VAR, in, 2, groups, eps) : NULL;
    autograd_set_grad_mode(true);
    if (stats)
        memcpy(stats, in + 1, 2 * sizeof(Tensor*));
    return in[2] ? uop_channel_norm(CHANNEL_NORM_APPLY, in, weight ? 5 : 3, groups, eps) : NULL;
}

/**
 * Normalize x, viewed as [rows, cols], to zero mean and unit variance per row; NULL on failure.
 * @param x (Tensor*)
 * @param rows (int)
 * @param cols (int)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* nn_norm_rowwise(Tensor* x, int rows, int cols, float eps) {
    if (!x)
        return NULL;

    int runs[]    = {rows, 1, cols};
    int flat[]    = {rows, cols};
    int stat[]    = {rows, 1};
    Tensor* x3    = uop_reshape_to(x, runs, 3);
    Tensor* fused = x3 ? norm_channels(x3, NULL, NULL, 1, eps, NULL) : NULL;
    if (fused)
        return fused;

    Tensor* x2   = uop_reshape_to(x, flat, 2);
    Tensor* mean = uop_reshape_to(uop_mean_dim(x2, 1, false), stat, 2);
    Tensor* diff = uop_sub(x2, mean);
    Tensor* var  = uop_reshape_to(uop_mean_dim(uop_mul(diff, diff), 1, false), stat, 2);

    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* eps_tensor = tensor_full(stat, 2, &config, eps);
    if (!eps_tensor)
        return NULL;

    Tensor* std = uop_sqrt(uop_add(var, eps_tensor));
    tensor_free(eps_tensor);

    return uop_div(diff, std);
}

/**
 * Normalize [N, C, ...] x over runs of per_group channels, then apply weight and bias if given.
 * @param x (Tensor*)
 * @param weight (const Parameter*)
 * @param bias (const Parameter*)
 * @param per_group (int) - divides C
 * @param eps (float)
 * @return (Tensor*) - NULL on failure
 */
Tensor* nn_norm_groups(Tensor* x, const Parameter* weight, const Parameter* bias, int per_group,
                       float eps) {
    int groups    = x->shape[1] / per_group;
    Tensor* fused = norm_channels(x, weight, bias, groups, eps, NULL);
    if (fused)
        return fused;

    int cols = per_group;
    for (int i = 2; i < x->ndim; i++)
        cols *= x->shape[i];
    Tensor* y = nn_norm_rowwise(x, x->shape[0] * groups, cols, eps);
    return nn_norm_affine(uop_reshape_to(y, x->shape, x->ndim), weight, bias, x->shape, x->ndim, 1);
}

/**
 * Fold the deferred batch statistics of the last training forward into the running statistics.
 * @param module (Module*)
 * @return (void)
 */
static void batchnorm_sync(Module* module) {
    BatchNormState* bn = (BatchNormState*)module;
    Tensor* mean       = bn->pending_mean;
    Tensor* var        = bn->pending_var;
    if (!mean || !var)
        return;
    bn->pending_mean = NULL;
    bn->pending_var  = NULL;

    const float* mean_data = (const float*)tensor_data_ptr(mean);
    const float* var_data  = (const float*)tensor_data_ptr(var);
    float* running_mean    = (float*)tensor_data_ptr(bn->running_mean);
    float* running_var     = (float*)tensor_data_ptr(bn->running_var);
    if (mean_data && var_data && running_mean && running_var) {
        size_t n         = bn->pending_count;
        float var_unbias = n > 1 ? (float)n / (float)(n - 1) : 1.0f;
        for (int c = 0; c < bn->num_features; c++) {
            running_mean[c] = (1.0f - bn->momentum) * running_mean[c] + bn->momentum * mean_data[c];
            running_var[c] =
                (1.0f - bn->momentum) * running_var[c] + bn->momentum * var_data[c] * var_unbias;
        }
    } else {
        LOG_ERROR("%s: batch statistics were never computed; running statistics not updated",
                  module->name);
    }
    tensor_release(mean);
    tensor_release(var);
}

/**
 * Keep a batch's lazy mean and variance, with references held, for batchnorm_sync to apply.
 * @param bn (BatchNormState*)
 * @param mean (Tensor*)
 * @param var (Tensor*)
 * @param count (size_t)
 * @return (void)
 */
static void batchnorm_defer_stats(BatchNormState* bn, Tensor* mean, Tensor* var, size_t count) {
    mean->ref_count++;
    tensor_pin(mean);
    var->ref_count++;
    tensor_pin(var);
    bn->pending_mean  = mean;
    bn->pending_var   = var;
    bn->pending_count = count;
}

/**
 * BatchNorm by the running statistics in one pass when no gradient is recorded.
 * @param bn (const BatchNormState*)
 * @param x (Tensor*)
 * @return (Tensor*) - NULL when the primitive ops must be used
 */
static Tensor* batchnorm_running(const BatchNormState* bn, Tensor* x) {
    const Parameter *weight = bn->weight, *bias = bn->bias;
    Tensor* in[5] = {x, bn->running_mean, bn->running_var, weight ? weight->tensor : NULL,
                     bias ? bias->tensor : NULL};
    int n         = weight ? 5 : 3;
    if (x->numel == 0 || !weight != !bias || !cml_ir_targets_cpu())
        return NULL;
    for (int i = 0; i < n; i++)
        if (in[i]->dtype != DTYPE_FLOAT32 || (autograd_is_grad_enabled() && in[i]->requires_grad))
            return NULL;
    return uop_channel_norm(CHANNEL_NORM_APPLY, in, n, 0, bn->eps);
}

/**
 * Shared BatchNorm forward: batch stats in training, running stats in eval, then the affine.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* batchnorm_forward(Module* module, Tensor* input) {
    BatchNormState* bn = (BatchNormState*)module;
    if (!bn || !input)
        return NULL;

    if (input->ndim != bn->input_ndim) {
        LOG_ERROR("%s expects %dD input [N, C, ...], got %dD", module->name, bn->input_ndim,
                  input->ndim);
        return NULL;
    }

    int batch    = input->shape[0];
    int channels = input->shape[1];
    if (channels != bn->num_features) {
        LOG_ERROR("%s: input channels (%d) doesn't match num_features (%d)", module->name, channels,
                  bn->num_features);
        return NULL;
    }

    int spatial = 1;
    for (int i = 2; i < input->ndim; i++)
        spatial *= input->shape[i];

    batchnorm_sync(module);

    bool training        = module_is_training(module);
    bool use_batch_stats = training || !bn->running_mean || !bn->running_var;

    int stat_shape[NORM_MAX_NDIM];
    channel_broadcast_shape(stat_shape, input->shape, input->ndim, 1);
    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};

    Tensor* centered      = NULL;
    Tensor* std_broadcast = NULL;

    if (use_batch_stats) {
        bool track = training && bn->track_running_stats && bn->running_mean && bn->running_var;
        Tensor* stats[2];
        Tensor* output = norm_channels(input, bn->weight, bn->bias, 0, bn->eps, stats);
        if (output) {
            if (track)
                batchnorm_defer_stats(bn, stats[0], stats[1], (size_t)batch * (size_t)spatial);
            return output;
        }

        int grouped[]     = {batch, channels, spatial};
        Tensor* x3        = uop_reshape_to(input, grouped, 3);
        Tensor* mean      = uop_mean_dim(uop_mean_dim(x3, 2, true), 0, true);
        Tensor* centered3 = uop_sub(x3, mean);
        Tensor* var = uop_mean_dim(uop_mean_dim(uop_mul(centered3, centered3), 2, true), 0, true);
        if (!mean || !var)
            return NULL;
        if (track)
            batchnorm_defer_stats(bn, mean, var, (size_t)batch * (size_t)spatial);

        int one_shape[]    = {1};
        Tensor* eps_tensor = tensor_full(one_shape, 1, &config, bn->eps);
        if (!eps_tensor)
            return NULL;
        Tensor* std3 = uop_sqrt(uop_add(var, eps_tensor));
        tensor_free(eps_tensor);

        Tensor* normalized3 = uop_div(centered3, std3);
        Tensor* normalized  = uop_reshape_to(normalized3, input->shape, input->ndim);
        if (!normalized)
            return NULL;
        return nn_norm_affine(normalized, bn->weight, bn->bias, input->shape, input->ndim, 1);
    } else {
        Tensor* mean_tensor = bn->running_mean;
        Tensor* var_tensor  = bn->running_var;
        if (!mean_tensor || !var_tensor) {
            LOG_ERROR("%s: missing mean or variance tensor", module->name);
            return NULL;
        }
        Tensor* fused = batchnorm_running(bn, input);
        if (fused)
            return fused;
        centered = uop_sub(input, uop_reshape_to(mean_tensor, stat_shape, input->ndim));

        int channel_shape[] = {channels};
        Tensor* eps_tensor  = tensor_full(channel_shape, 1, &config, bn->eps);
        if (!eps_tensor)
            return NULL;
        Tensor* std = uop_sqrt(uop_add(var_tensor, eps_tensor));
        tensor_free(eps_tensor);
        std_broadcast = uop_reshape_to(std, stat_shape, input->ndim);
    }

    Tensor* normalized = uop_div(centered, std_broadcast);
    if (!normalized)
        return NULL;

    return nn_norm_affine(normalized, bn->weight, bn->bias, input->shape, input->ndim, 1);
}

/**
 * Free a BatchNorm module, its running statistics and any deferred batch statistics.
 * @param module (Module*)
 * @return (void)
 */
static void batchnorm_free(Module* module) {
    BatchNormState* bn = (BatchNormState*)module;
    if (!bn)
        return;
    if (bn->running_mean)
        tensor_free(bn->running_mean);
    if (bn->running_var)
        tensor_free(bn->running_var);
    tensor_release(bn->pending_mean);
    tensor_release(bn->pending_var);
    cml_free(bn);
}

/**
 * Create a BatchNorm layer of the given name and input rank; NULL on failure.
 * @param name (const char*)
 * @param input_ndim (int)
 * @param num_features (int)
 * @param eps (float)
 * @param momentum (float)
 * @param affine (bool)
 * @param track_running_stats (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (BatchNormState*)
 */
BatchNormState* nn_batchnorm_new(const char* name, int input_ndim, int num_features, float eps,
                                 float momentum, bool affine, bool track_running_stats, DType dtype,
                                 DeviceType device) {
    BatchNormState* bn = cml_malloc(sizeof(BatchNormState));
    if (!bn)
        return NULL;

    if (module_init((Module*)bn, name, batchnorm_forward, batchnorm_free) != 0) {
        cml_free(bn);
        return NULL;
    }

    bn->num_features        = num_features;
    bn->input_ndim          = input_ndim;
    bn->eps                 = eps;
    bn->momentum            = momentum;
    bn->affine              = affine;
    bn->track_running_stats = track_running_stats;
    bn->pending_mean        = NULL;
    bn->pending_var         = NULL;
    bn->pending_count       = 0;
    bn->base.sync           = batchnorm_sync;

    if (affine) {
        if (nn_add_affine_params((Module*)bn, num_features, dtype, device, &bn->weight,
                                 &bn->bias) != 0)
            return NULL;
    } else {
        bn->weight = NULL;
        bn->bias   = NULL;
    }

    if (track_running_stats) {
        if (nn_add_running_stats((Module*)bn, num_features, dtype, device, &bn->running_mean,
                                 &bn->running_var) != 0)
            return NULL;
        module_add_buffer((Module*)bn, bn->running_mean, "running_mean");
        module_add_buffer((Module*)bn, bn->running_var, "running_var");
    } else {
        bn->running_mean = NULL;
        bn->running_var  = NULL;
    }

    return bn;
}

/**
 * Construct a torch.nn.BatchNorm1d (2D input [N, C]). Returns NULL on failure.
 * @param num_features (int)
 * @param eps (float)
 * @param momentum (float)
 * @param affine (bool)
 * @param track_running_stats (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (BatchNorm1d*)
 */
BatchNorm1d* nn_batchnorm1d(int num_features, float eps, float momentum, bool affine,
                            bool track_running_stats, DType dtype, DeviceType device) {
    return nn_batchnorm_new("BatchNorm1d", 2, num_features, eps, momentum, affine,
                            track_running_stats, dtype, device);
}

/**
 * Construct a torch.nn.BatchNorm2d (4D input [N, C, H, W]). Returns NULL on failure.
 * @param num_features (int)
 * @param eps (float)
 * @param momentum (float)
 * @param affine (bool)
 * @param track_running_stats (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (BatchNorm2d*)
 */
BatchNorm2d* nn_batchnorm2d(int num_features, float eps, float momentum, bool affine,
                            bool track_running_stats, DType dtype, DeviceType device) {
    return nn_batchnorm_new("BatchNorm2d", 4, num_features, eps, momentum, affine,
                            track_running_stats, dtype, device);
}

/**
 * Construct a torch.nn.BatchNorm3d (5D input [N, C, D, H, W]). Returns NULL on failure.
 * @param num_features (int)
 * @param eps (float)
 * @param momentum (float)
 * @param affine (bool)
 * @param track_running_stats (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (BatchNorm3d*)
 */
BatchNorm3d* nn_batchnorm3d(int num_features, float eps, float momentum, bool affine,
                            bool track_running_stats, DType dtype, DeviceType device) {
    return nn_batchnorm_new("BatchNorm3d", 5, num_features, eps, momentum, affine,
                            track_running_stats, dtype, device);
}
