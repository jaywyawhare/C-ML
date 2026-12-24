#ifndef CML_NN_MODULE_H
#define CML_NN_MODULE_H

#include "tensor/tensor.h"
#include "core/logging.h"
#include "core/name_index.h"

#ifdef __cplusplus
extern "C" {
#endif

struct Module;
struct Parameter;

typedef Tensor* (*ForwardFn)(struct Module* module, Tensor* input);
typedef void (*FreeFn)(struct Module* module);
typedef void (*SyncFn)(struct Module* module);

typedef struct Parameter {
    Tensor* tensor;
    bool requires_grad;
    char* name;
} Parameter;

typedef struct Module {
    char* name;
    ForwardFn forward;
    FreeFn free;
    SyncFn sync;

    Parameter** parameters;
    int num_parameters;
    int parameters_capacity;

    Tensor** buffers;
    char** buffer_names;
    int num_buffers;
    int buffers_capacity;

    struct Module* next;

    bool training;
    void* user_data;

    const char* version;
    const char* description;

    struct Module** children;
    int num_children;
    int children_capacity;

    CMLNameIndex parameter_index;
    CMLNameIndex buffer_index;
    size_t track_slot;
} Module;

int module_add_buffer(Module* module, Tensor* tensor, const char* name);
Tensor* module_get_buffer(Module* module, const char* name);

int module_init(Module* module, const char* name, ForwardFn forward, FreeFn free);

Module* module_create(const char* name, ForwardFn forward, FreeFn free);

void module_free(Module* module);

int module_add_parameter(Module* module, Tensor* tensor, const char* name, bool requires_grad);

Parameter* nn_add_bias_param(Module* module, int size, DType dtype, DeviceType device,
                             void (*init)(Tensor*, int));

Parameter* nn_add_weight_param(Module* module, Tensor* weight);

int nn_add_conv_params(Module* module, const int* shape, int ndim, int fan_in, int bias_size,
                       DType dtype, DeviceType device, Parameter** weight_out,
                       Parameter** bias_out);

int nn_add_affine_params(Module* module, int size, DType dtype, DeviceType device,
                         Parameter** weight_out, Parameter** bias_out);

int nn_add_running_stats(Module* module, int size, DType dtype, DeviceType device,
                         Tensor** mean_out, Tensor** var_out);

typedef struct BatchNormState {
    Module base;

    int num_features;
    int input_ndim;
    float eps;
    float momentum;
    bool affine;
    bool track_running_stats;

    Parameter* weight;
    Parameter* bias;

    Tensor* running_mean;
    Tensor* running_var;

    Tensor* pending_mean;
    Tensor* pending_var;
    size_t pending_count;
} BatchNormState;

BatchNormState* nn_batchnorm_new(const char* name, int input_ndim, int num_features, float eps,
                                 float momentum, bool affine, bool track_running_stats, DType dtype,
                                 DeviceType device);

Tensor* nn_norm_affine(Tensor* x, const Parameter* weight, const Parameter* bias, const int* shape,
                       int ndim, int channel_dim);

Tensor* nn_norm_groups(Tensor* x, const Parameter* weight, const Parameter* bias, int per_group,
                       float eps);
Tensor* nn_norm_rowwise(Tensor* x, int rows, int cols, float eps);

void nn_tensor_param_alias(Tensor* t);

int module_get_parameters(Module* module, Parameter** params, int* num_parameters);

Parameter* module_get_parameter(Module* module, const char* name);

int module_set_parameter(Module* module, const char* name, Tensor* tensor);

Tensor* module_forward(Module* module, Tensor* input);
Tensor* module_forward_result(Module* module, Tensor* input);

int module_add_child(Module* parent, Module* child);

int module_adopt(Module* parent, Module* child, const char* prefix);

void module_set_training(Module* module, bool training);

/**
 * Fold deferred state such as BatchNorm statistics into the buffers; call before reading them.
 * @param module (Module*) - its children are synced too
 * @return (void)
 */
void module_sync(Module* module);

bool module_is_training(Module* module);

void module_zero_grad(Module* module);

const char* module_get_name(Module* module);

int module_get_parameter_count(Module* module);

void module_print_summary(Module* module, int indent);

int module_get_total_parameters(Module* module);

int module_collect_parameters(Module* module, Parameter*** params_out, int* num_params_out,
                              bool recursive);

int module_chain(Module* first, Module* second);

Module* module_get_next(Module* module);

void module_set_next(Module* module, Module* next);

int module_to_device(Module* module, DeviceType device);

#ifdef __cplusplus
}
#endif

#endif
