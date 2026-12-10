#include "nn/layers/batchnorm1d.h"
#include "nn/layers/batchnorm2d.h"
#include "nn/layers/batchnorm3d.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <string.h>
#include "alloc/cml_allocator.h"

#define NORM_MAX_NDIM 5

/**
 * Fill `out` with `shape` collapsed to 1 everywhere but `channel_dim`, the view
 * a 1-D per-channel statistic must take before it can broadcast over `shape`.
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
 * Apply the per-channel affine gamma * x + beta, broadcasting weight/bias along channel_dim.
 * Returns x unchanged if any arg is NULL or ndim exceeds the supported maximum.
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

    Tensor* gamma = uop_expand_to(uop_reshape_to(weight->tensor, stat_shape, ndim), shape, ndim);
    Tensor* beta  = uop_expand_to(uop_reshape_to(bias->tensor, stat_shape, ndim), shape, ndim);
    return uop_add(uop_mul(gamma, x), beta);
}

/**
 * Normalize x viewed as [rows, cols] to zero mean / unit variance along each row (with eps).
 * Shared helper for the per-sample/per-group norms. Returns NULL on NULL input or op failure.
 * @param x (Tensor*)
 * @param rows (int)
 * @param cols (int)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* nn_norm_rowwise(Tensor* x, int rows, int cols, float eps) {
    if (!x)
        return NULL;

    int flat[] = {rows, cols};
    int stat[] = {rows, 1};

    Tensor* x2   = uop_reshape_to(x, flat, 2);
    Tensor* mean = uop_reshape_to(uop_mean_dim(x2, 1, false), stat, 2);
    Tensor* diff = uop_sub(x2, uop_expand_to(mean, flat, 2));
    Tensor* var  = uop_reshape_to(uop_mean_dim(uop_mul(diff, diff), 1, false), stat, 2);

    TensorConfig config = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* eps_tensor = tensor_full(stat, 2, &config, eps);
    if (!eps_tensor)
        return NULL;

    Tensor* std = uop_sqrt(uop_add(var, eps_tensor));
    tensor_free(eps_tensor);

    return uop_div(diff, uop_expand_to(std, flat, 2));
}

/**
 * Copy this batch's per-channel mean/var (graph tensors of C elements, realized here) into
 * current_mean/current_var and fold them into the running statistics. Returns -1 on failure.
 * @param bn (BatchNormState*)
 * @param mean (Tensor*)
 * @param var (Tensor*)
 * @param batch (int)
 * @param channels (int)
 * @param spatial (int)
 * @return (int)
 */
static int batchnorm_update_stats(BatchNormState* bn, Tensor* mean, Tensor* var, int batch,
                                  int channels, int spatial) {
    TensorConfig config = {
        .dtype = mean->dtype, .device = mean->device, .has_dtype = true, .has_device = true};

    if (!bn->current_mean) {
        int stat_shape[] = {channels};
        bn->current_mean = tensor_empty(stat_shape, 1, &config);
        bn->current_var  = tensor_empty(stat_shape, 1, &config);
        if (!bn->current_mean || !bn->current_var)
            return -1;
    }

    float* var_data          = (float*)tensor_data_ptr(var);
    float* mean_data         = (float*)tensor_data_ptr(mean);
    float* current_mean_data = (float*)tensor_data_ptr(bn->current_mean);
    float* current_var_data  = (float*)tensor_data_ptr(bn->current_var);
    if (!mean_data || !var_data || !current_mean_data || !current_var_data)
        return -1;
    memcpy(current_mean_data, mean_data, (size_t)channels * sizeof(float));
    memcpy(current_var_data, var_data, (size_t)channels * sizeof(float));

    if (bn->track_running_stats && bn->running_mean && bn->running_var) {
        float* running_mean = (float*)tensor_data_ptr(bn->running_mean);
        float* running_var  = (float*)tensor_data_ptr(bn->running_var);
        if (running_mean && running_var) {
            size_t n         = (size_t)batch * (size_t)spatial;
            float var_unbias = n > 1 ? (float)n / (float)(n - 1) : 1.0f;
            for (int c = 0; c < channels; c++) {
                running_mean[c] =
                    (1.0f - bn->momentum) * running_mean[c] + bn->momentum * current_mean_data[c];
                running_var[c] = (1.0f - bn->momentum) * running_var[c] +
                                 bn->momentum * current_var_data[c] * var_unbias;
            }
        }
    }

    return 0;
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

    bool training        = module_is_training(module);
    bool use_batch_stats = training || !bn->running_mean || !bn->running_var;

    int stat_shape[NORM_MAX_NDIM];
    channel_broadcast_shape(stat_shape, input->shape, input->ndim, 1);
    TensorConfig config = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};

    Tensor* centered      = NULL;
    Tensor* std_broadcast = NULL;

    if (use_batch_stats) {
        int grouped[]     = {batch, channels, spatial};
        Tensor* x3        = uop_reshape_to(input, grouped, 3);
        Tensor* mean      = uop_mean_dim(uop_mean_dim(x3, 2, true), 0, true);
        Tensor* centered3 = uop_sub(x3, mean);
        Tensor* var = uop_mean_dim(uop_mean_dim(uop_mul(centered3, centered3), 2, true), 0, true);
        if (!mean || !var)
            return NULL;
        if (training && batchnorm_update_stats(bn, mean, var, batch, channels, spatial) != 0)
            return NULL;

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
        Tensor* mean_broadcast = uop_expand_to(uop_reshape_to(mean_tensor, stat_shape, input->ndim),
                                               input->shape, input->ndim);
        centered               = uop_sub(input, mean_broadcast);

        int channel_shape[] = {channels};
        Tensor* eps_tensor  = tensor_full(channel_shape, 1, &config, bn->eps);
        if (!eps_tensor)
            return NULL;
        Tensor* std = uop_sqrt(uop_add(var_tensor, eps_tensor));
        tensor_free(eps_tensor);
        std_broadcast =
            uop_expand_to(uop_reshape_to(std, stat_shape, input->ndim), input->shape, input->ndim);
    }

    Tensor* normalized = uop_div(centered, std_broadcast);
    if (!normalized)
        return NULL;

    return nn_norm_affine(normalized, bn->weight, bn->bias, input->shape, input->ndim, 1);
}

/**
 * Free a BatchNorm module and its running/current statistic tensors.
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
    if (bn->current_mean)
        tensor_free(bn->current_mean);
    if (bn->current_var)
        tensor_free(bn->current_var);
    cml_free(bn);
}

/**
 * Shared constructor for the BatchNorm variants: allocates affine params when affine and running
 * mean/var buffers when track_running_stats (registered for DDP broadcast). NULL on failure.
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
    bn->current_mean        = NULL;
    bn->current_var         = NULL;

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
