#define _POSIX_C_SOURCE 200809L
#include "nn.h"
#include "cml.h"
#include "core/logging.h"
#include "core/training_metrics.h"
#include "core/error_stack.h"
#include "backend/device.h"
#include "tensor/tensor.h"
#include "tensor/realize.h"
#include "autograd/autograd.h"
#include "ops/ir/internal.h"
#include "nn/init.h"
#include "nn/layers/sequential.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Bump a tensor's refcount to mark it aliased as a module parameter.
 * @param t (Tensor*)
 * @return (void)
 */
void nn_tensor_param_alias(Tensor* t) {
    if (t)
        t->ref_count++;
}

/**
 * Realize a lazy tensor so it survives IR graph resets; returns 0 on success, -1 on failure.
 * @param tensor (Tensor*)
 * @param caller (const char*)
 * @param name (const char*)
 * @return (int)
 */
static int realize_module_tensor(Tensor* tensor, const char* caller, const char* name) {
    if (tensor->ir_node && tensor_realize(tensor) != 0) {
        LOG_ERROR("%s: failed to realize lazy tensor '%s'", caller, name);
        return -1;
    }
    return 0;
}

/**
 * Name of a module's i-th parameter, or NULL if the slot or name is empty.
 * @param module (const void*)
 * @param i (int)
 * @return (const char*)
 */
static const char* parameter_name_at(const void* module, int i) {
    const Parameter* p = ((const Module*)module)->parameters[i];
    return p ? p->name : NULL;
}

/**
 * Name of a module's i-th buffer, or NULL.
 * @param module (const void*)
 * @param i (int)
 * @return (const char*)
 */
static const char* buffer_name_at(const void* module, int i) {
    return ((const Module*)module)->buffer_names[i];
}

/**
 * Register a borrowed non-trainable buffer by name; returns -1 on a duplicate name or error.
 * @param module (Module*)
 * @param tensor (Tensor*)
 * @param name (const char*)
 * @return (int)
 */
int module_add_buffer(Module* module, Tensor* tensor, const char* name) {
    if (!module || !tensor || !name)
        return -1;
    if (realize_module_tensor(tensor, __func__, name) != 0)
        return -1;

    if (cml_name_index_find(&module->buffer_index, buffer_name_at, module, module->num_buffers,
                            name) >= 0) {
        LOG_WARNING("Buffer '%s' already exists in module '%s'", name, module->name);
        return -1;
    }

    if (module->num_buffers >= module->buffers_capacity) {
        int new_capacity     = module->buffers_capacity == 0 ? 4 : module->buffers_capacity * 2;
        Tensor** new_buffers = cml_realloc(module->buffers, (size_t)new_capacity * sizeof(Tensor*));
        if (new_buffers)
            module->buffers = new_buffers;
        char** new_names =
            new_buffers ? cml_realloc(module->buffer_names, (size_t)new_capacity * sizeof(char*))
                        : NULL;
        if (!new_names) {
            LOG_ERROR("Failed to grow buffer registry for module '%s'", module->name);
            return -1;
        }
        module->buffer_names     = new_names;
        module->buffers_capacity = new_capacity;
    }

    char* copy = cml_strdup(name);
    if (!copy)
        return -1;

    module->buffers[module->num_buffers]      = tensor;
    module->buffer_names[module->num_buffers] = copy;
    module->num_buffers++;
    cml_name_index_sync(&module->buffer_index, buffer_name_at, module, module->num_buffers);
    return 0;
}

/**
 * Look up a registered buffer by name; NULL if absent.
 * @param module (Module*)
 * @param name (const char*)
 * @return (Tensor*)
 */
Tensor* module_get_buffer(Module* module, const char* name) {
    if (!module || !name)
        return NULL;
    module_sync(module);
    int i = cml_name_index_find(&module->buffer_index, buffer_name_at, module, module->num_buffers,
                                name);
    return i < 0 ? NULL : module->buffers[i];
}

/**
 * Initialize an allocated module's name, hooks and empty registries; returns -1 on failure.
 * @param module (Module*)
 * @param name (const char*)
 * @param forward (ForwardFn)
 * @param free (FreeFn)
 * @return (int)
 */
int module_init(Module* module, const char* name, ForwardFn forward, FreeFn free) {
    if (!module || !name)
        return -1;

    module->name                = cml_strdup(name);
    module->forward             = forward;
    module->free                = free;
    module->sync                = NULL;
    module->parameters          = NULL;
    module->num_parameters      = 0;
    module->parameters_capacity = 0;
    module->buffers             = NULL;
    module->buffer_names        = NULL;
    module->num_buffers         = 0;
    module->buffers_capacity    = 0;
    module->next                = NULL;
    module->children            = NULL;
    module->num_children        = 0;
    module->children_capacity   = 0;
    module->parameter_index     = (CMLNameIndex){0};
    module->buffer_index        = (CMLNameIndex){0};
    module->track_slot          = 0;
    module->training            = true;
    module->user_data           = NULL;
    module->version             = "1.0.0";
    module->description         = "Module";

    return 0;
}

/**
 * Allocate and initialize a new module with the given name and forward/free hooks.
 * @param name (const char*)
 * @param forward (ForwardFn)
 * @param free (FreeFn)
 * @return (Module*)
 */
Module* module_create(const char* name, ForwardFn forward, FreeFn free) {
    Module* module = cml_calloc(1, sizeof(Module));
    if (!module)
        return NULL;

    if (module_init(module, name, forward, free) != 0) {
        cml_free(module);
        return NULL;
    }

    return module;
}

/**
 * Free a module with its parameters and buffer names, then run its layer-specific free hook.
 * @param module (Module*)
 * @return (void)
 */
void module_free(Module* module) {
    if (!module)
        return;

    cml_untrack_module(module);
    training_metrics_forget(module);

    cml_name_index_reset(&module->parameter_index);
    cml_name_index_reset(&module->buffer_index);

    void (*specialized_free)(Module*) = module->free;

    module->free = NULL;

    if (module->name) {
        cml_free(module->name);
        module->name = NULL;
    }

    if (module->parameters) {
        for (int i = 0; i < module->num_parameters; i++) {
            if (module->parameters[i]) {
                Parameter* p = module->parameters[i];
                if (p->name) {
                    cml_free(p->name);
                    p->name = NULL;
                }
                if (p->tensor) {
                    tensor_free(p->tensor);
                    p->tensor = NULL;
                }
                cml_free(p);
                module->parameters[i] = NULL;
            }
        }
        cml_free(module->parameters);
        module->parameters = NULL;
    }

    if (module->buffer_names) {
        for (int i = 0; i < module->num_buffers; i++)
            if (module->buffer_names[i])
                cml_free(module->buffer_names[i]);
        cml_free(module->buffer_names);
        module->buffer_names = NULL;
    }
    if (module->buffers) {
        cml_free(module->buffers);
        module->buffers = NULL;
    }
    module->num_buffers = 0;

    cml_free(module->children);
    module->children     = NULL;
    module->num_children = 0;

    if (specialized_free) {
        specialized_free(module);
    } else {
        cml_free(module);
    }
}

/**
 * Register a parameter by name, realizing it if lazy; returns -1 on a duplicate name or error.
 * @param module (Module*)
 * @param tensor (Tensor*)
 * @param name (const char*)
 * @param requires_grad (bool)
 * @return (int)
 */
int module_add_parameter(Module* module, Tensor* tensor, const char* name, bool requires_grad) {
    if (!module || !tensor || !name) {
        LOG_ERROR("Invalid arguments to module_add_parameter");
        return -1;
    }

    if (realize_module_tensor(tensor, __func__, name) != 0)
        return -1;

    if (module_get_parameter(module, name) != NULL) {
        LOG_WARNING("Parameter '%s' already exists in module '%s'", name, module->name);
        return -1;
    }

    if (module->num_parameters >= module->parameters_capacity) {
        int new_capacity = module->parameters_capacity == 0 ? 8 : module->parameters_capacity * 2;
        Parameter** new_params =
            cml_realloc(module->parameters, (size_t)new_capacity * sizeof(Parameter*));
        if (!new_params) {
            LOG_ERROR("Failed to allocate memory for parameters");
            return -1;
        }
        module->parameters          = new_params;
        module->parameters_capacity = new_capacity;
    }

    Parameter* param = cml_malloc(sizeof(Parameter));
    if (!param) {
        LOG_ERROR("Failed to allocate memory for parameter");
        return -1;
    }

    param->tensor        = tensor;
    param->requires_grad = requires_grad;
    param->name          = cml_strdup(name);

    if (!param->name) {
        LOG_ERROR("Failed to duplicate parameter name");
        cml_free(param);
        return -1;
    }

    tensor->requires_grad = requires_grad;

    module->parameters[module->num_parameters] = param;
    module->num_parameters++;
    cml_name_index_sync(&module->parameter_index, parameter_name_at, module,
                        module->num_parameters);

    LOG_DEBUG("Added parameter '%s' to module '%s' (total: %d)", name, module->name,
              module->num_parameters);

    return 0;
}

/**
 * Copy the module's parameter pointers into `params` and/or report the count.
 * @param module (Module*)
 * @param params (Parameter**)
 * @param num_parameters (int*)
 * @return (int)
 */
int module_get_parameters(Module* module, Parameter** params, int* num_parameters) {
    if (!module)
        return -1;

    if (num_parameters) {
        *num_parameters = module->num_parameters;
    }

    if (params && module->num_parameters > 0) {
        for (int i = 0; i < module->num_parameters; i++) {
            params[i] = module->parameters[i];
        }
    }

    return 0;
}

/**
 * Look up a parameter by name; NULL if absent.
 * @param module (Module*)
 * @param name (const char*)
 * @return (Parameter*)
 */
Parameter* module_get_parameter(Module* module, const char* name) {
    if (!module || !name)
        return NULL;

    int i = cml_name_index_find(&module->parameter_index, parameter_name_at, module,
                                module->num_parameters, name);
    return i < 0 ? NULL : module->parameters[i];
}

/**
 * Add a zero-filled "bias" parameter of length size; on failure frees module and returns NULL.
 * @param module (Module*)
 * @param size (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @param init (void (*)(Tensor*, int)) - optional initializer called with the tensor and size
 * @return (Parameter*)
 */
Parameter* nn_add_bias_param(Module* module, int size, DType dtype, DeviceType device,
                             void (*init)(Tensor*, int)) {
    int shape[]      = {size};
    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* bias     = tensor_zeros(shape, 1, &cfg);
    if (!bias) {
        module_free(module);
        return NULL;
    }
    if (init)
        init(bias, size);
    if (module_add_parameter(module, bias, "bias", true) != 0) {
        tensor_free(bias);
        module_free(module);
        return NULL;
    }
    return module_get_parameter(module, "bias");
}

/**
 * Add an existing tensor as the "weight" parameter; frees the module on failure.
 * @param module (Module*)
 * @param weight (Tensor*)
 * @return (Parameter*)
 */
Parameter* nn_add_weight_param(Module* module, Tensor* weight) {
    if (!weight) {
        module_free(module);
        return NULL;
    }
    if (module_add_parameter(module, weight, "weight", true) != 0) {
        tensor_free(weight);
        module_free(module);
        return NULL;
    }
    return module_get_parameter(module, "weight");
}

/**
 * Add a Kaiming "weight" and an optional "bias" to a conv layer; frees the module on failure.
 * @param module (Module*)
 * @param shape (const int*) - weight shape, two channel dims then the kernel dims
 * @param ndim (int)
 * @param fan_in (int) - input channels per output
 * @param bias_size (int) - negative for no bias
 * @param dtype (DType)
 * @param device (DeviceType)
 * @param weight_out (Parameter**)
 * @param bias_out (Parameter**)
 * @return (int)
 */
int nn_add_conv_params(Module* module, const int* shape, int ndim, int fan_in, int bias_size,
                       DType dtype, DeviceType device, Parameter** weight_out,
                       Parameter** bias_out) {
    int kernel_volume = 1;
    for (int i = 2; i < ndim; i++)
        kernel_volume *= shape[i];
    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* weight   = tensor_empty((int*)shape, ndim, &cfg);
    if (weight)
        nn_init_kaiming(weight, fan_in, kernel_volume);
    Parameter* weight_param = nn_add_weight_param(module, weight);
    if (!weight_param)
        return -1;
    *weight_out = weight_param;
    *bias_out   = NULL;
    if (bias_size < 0)
        return 0;
    Parameter* bias_param = nn_add_bias_param(module, bias_size, dtype, device, NULL);
    if (!bias_param)
        return -1;
    *bias_out = bias_param;
    nn_init_bias(bias_param->tensor, fan_in * kernel_volume);
    return 0;
}

/**
 * Add the affine pair for norm layers: ones "weight" and zeros "bias"; -1 on failure.
 * @param module (Module*)
 * @param size (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @param weight_out (Parameter**)
 * @param bias_out (Parameter**)
 * @return (int)
 */
int nn_add_affine_params(Module* module, int size, DType dtype, DeviceType device,
                         Parameter** weight_out, Parameter** bias_out) {
    int shape[]      = {size};
    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* weight   = tensor_ones(shape, 1, &cfg);
    if (!weight) {
        module_free(module);
        return -1;
    }
    if (module_add_parameter(module, weight, "weight", true) != 0) {
        tensor_free(weight);
        module_free(module);
        return -1;
    }
    *weight_out = module_get_parameter(module, "weight");
    *bias_out   = nn_add_bias_param(module, size, dtype, device, NULL);
    return *bias_out ? 0 : -1;
}

/**
 * Create running mean (zeros) and variance (ones) tensors; on failure frees module, returns -1.
 * @param module (Module*)
 * @param size (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @param mean_out (Tensor**)
 * @param var_out (Tensor**)
 * @return (int)
 */
int nn_add_running_stats(Module* module, int size, DType dtype, DeviceType device,
                         Tensor** mean_out, Tensor** var_out) {
    int shape[]      = {size};
    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    *mean_out        = tensor_zeros(shape, 1, &cfg);
    *var_out         = tensor_ones(shape, 1, &cfg);
    if (!*mean_out || !*var_out) {
        if (*mean_out)
            tensor_free(*mean_out);
        if (*var_out)
            tensor_free(*var_out);
        module_free(module);
        return -1;
    }
    return 0;
}

/**
 * Replace a named parameter's tensor, freeing the previous one and syncing requires_grad.
 * @param module (Module*)
 * @param name (const char*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int module_set_parameter(Module* module, const char* name, Tensor* tensor) {
    if (!module || !name || !tensor)
        return -1;

    Parameter* param = module_get_parameter(module, name);
    if (!param) {
        LOG_WARNING("Parameter '%s' not found in module '%s'", name, module->name);
        return -1;
    }

    if (param->tensor && param->tensor != tensor)
        tensor_free(param->tensor);

    param->tensor         = tensor;
    tensor->requires_grad = param->requires_grad;

    LOG_DEBUG("Updated parameter '%s' in module '%s'", name, module->name);

    return 0;
}

/**
 * Run a module's forward hook inside an IR scope named after the module; NULL on failure.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* module_forward(Module* module, Tensor* input) {
    if (!module) {
        return NULL;
    }
    if (!module->forward) {
        return NULL;
    }
    cml_ir_scope_push(module->name);
    Tensor* out = module->forward(module, input);
    cml_ir_scope_pop();
    return out;
}

/**
 * Run module_forward and leave every result but the returned one to the graph to free.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* module_forward_result(Module* module, Tensor* input) {
    int prev    = tensor_lend_results(1);
    Tensor* out = module_forward(module, input);
    tensor_lend_results(prev);
    if (out && out->lent_refs > 0)
        out->lent_refs--;
    return out;
}

/**
 * Register a child module that parent does not own; repeated adds are no-ops, -1 on error.
 * @param parent (Module*)
 * @param child (Module*)
 * @return (int)
 */
int module_add_child(Module* parent, Module* child) {
    if (!parent || !child || parent == child)
        return -1;
    for (int i = 0; i < parent->num_children; i++)
        if (parent->children[i] == child)
            return 0;
    if (parent->num_children >= parent->children_capacity) {
        int cap        = parent->children_capacity ? parent->children_capacity * 2 : 4;
        Module** grown = (Module**)cml_realloc(parent->children, (size_t)cap * sizeof(Module*));
        if (!grown)
            return -1;
        parent->children          = grown;
        parent->children_capacity = cap;
    }
    parent->children[parent->num_children++] = child;
    return 0;
}

/**
 * Add child to parent and alias its parameters there as "<prefix>.<param>"; -1 if a step fails.
 * @param parent (Module*)
 * @param child (Module*)
 * @param prefix (const char*)
 * @return (int)
 */
int module_adopt(Module* parent, Module* child, const char* prefix) {
    if (!parent || !child || !prefix)
        return -1;
    int rc = module_add_child(parent, child);

    Parameter** params = NULL;
    int num_params     = 0;
    if (module_collect_parameters(child, &params, &num_params, true) != 0)
        return -1;
    for (int i = 0; i < num_params; i++) {
        if (!params[i] || !params[i]->tensor)
            continue;
        char name[512];
        int len = snprintf(name, sizeof(name), "%s.%s", prefix,
                           params[i]->name ? params[i]->name : "unnamed");
        if (len < 0 || (size_t)len >= sizeof(name)) {
            LOG_ERROR("module_adopt: parameter name too long under '%s'", prefix);
            rc = -1;
            continue;
        }
        Tensor* pt = params[i]->tensor;
        nn_tensor_param_alias(pt);
        if (module_add_parameter(parent, pt, name, params[i]->requires_grad) != 0) {
            pt->ref_count--;
            rc = -1;
        }
    }
    cml_free(params);
    return rc;
}

/**
 * Set the train/eval flag on the module and, recursively, on every registered submodule.
 * @param module (Module*)
 * @param training (bool)
 * @return (void)
 */
void module_set_training(Module* module, bool training) {
    if (!module)
        return;
    if (module->sync)
        module->sync(module);
    module->training = training;
    for (int i = 0; i < module->num_children; i++)
        module_set_training(module->children[i], training);
}

/**
 * Fold deferred state of the module and, recursively, its submodules into their buffers.
 * @param module (Module*)
 * @return (void)
 */
void module_sync(Module* module) {
    if (!module)
        return;
    if (module->sync)
        module->sync(module);
    for (int i = 0; i < module->num_children; i++)
        module_sync(module->children[i]);
}

/**
 * True if the module is in training mode.
 * @param module (Module*)
 * @return (bool)
 */
bool module_is_training(Module* module) { return module && module->training; }

/**
 * Set every parameter's gradient to none.
 * @param module (Module*)
 * @return (void)
 */
void module_zero_grad(Module* module) {
    if (!module)
        return;

    for (int i = 0; i < module->num_parameters; i++)
        if (module->parameters[i])
            tensor_zero_grad(module->parameters[i]->tensor);

    LOG_DEBUG("Zeroed gradients for module '%s'", module->name);
}

/**
 * Return the module's name, or NULL.
 * @param module (Module*)
 * @return (const char*)
 */
const char* module_get_name(Module* module) { return module ? module->name : NULL; }

/**
 * Number of directly-owned parameters.
 * @param module (Module*)
 * @return (int)
 */
int module_get_parameter_count(Module* module) { return module ? module->num_parameters : 0; }

/**
 * Print a one-line indented summary of the module and its parameter count.
 * @param module (Module*)
 * @param indent (int)
 * @return (void)
 */
void module_print_summary(Module* module, int indent) {
    if (!module)
        return;

    for (int i = 0; i < indent; i++)
        printf("  ");
    printf("Module: %s (Parameters: %d)\n", module->name, module->num_parameters);
}

/**
 * Total parameter count for the module.
 * @param module (Module*)
 * @return (int)
 */
int module_get_total_parameters(Module* module) { return module ? module->num_parameters : 0; }

/**
 * Link `second` after `first` in the module chain.
 * @param first (Module*)
 * @param second (Module*)
 * @return (int)
 */
int module_chain(Module* first, Module* second) {
    if (!first || !second)
        return -1;

    first->next = second;
    return 0;
}

/**
 * Return the next module in the chain, or NULL.
 * @param module (Module*)
 * @return (Module*)
 */
Module* module_get_next(Module* module) { return module ? module->next : NULL; }

/**
 * Set the next module in the chain.
 * @param module (Module*)
 * @param next (Module*)
 * @return (void)
 */
void module_set_next(Module* module, Module* next) {
    if (module) {
        module->next = next;
    }
}

/**
 * Collect the module's parameters (optionally through chained modules) into a caller-freed array.
 * @param module (Module*)
 * @param params_out (Parameter***)
 * @param num_params_out (int*)
 * @param recursive (bool)
 * @return (int)
 */
int module_collect_parameters(Module* module, Parameter*** params_out, int* num_params_out,
                              bool recursive) {
    if (!module || !params_out || !num_params_out)
        return -1;

    int total_params = module->num_parameters;
    if (recursive) {
        Module* current = module->next;
        while (current) {
            total_params += current->num_parameters;
            current = current->next;
        }
    }

    if (total_params == 0) {
        *params_out     = NULL;
        *num_params_out = 0;
        return 0;
    }

    Parameter** params = cml_malloc((size_t)total_params * sizeof(Parameter*));
    if (!params) {
        LOG_ERROR("Failed to allocate memory for parameter collection");
        return -1;
    }

    int idx = 0;

    for (int i = 0; i < module->num_parameters; i++)
        if (module->parameters[i])
            params[idx++] = module->parameters[i];

    Module* current = recursive ? module->next : NULL;
    while (current) {
        for (int i = 0; i < current->num_parameters; i++)
            if (current->parameters[i])
                params[idx++] = current->parameters[i];
        current = current->next;
    }

    *params_out     = params;
    *num_params_out = idx;

    LOG_DEBUG("Collected %d parameters from module '%s' (recursive=%d)", idx, module->name,
              recursive);
    return 0;
}

/**
 * Move all of a module's parameter tensors to the given device; -1 on failure.
 * @param module (Module*)
 * @param device (DeviceType)
 * @return (int)
 */
int module_to_device(Module* module, DeviceType device) {
    if (!module) {
        return -1;
    }

    Parameter** params = NULL;
    int num_params     = 0;
    if (module_collect_parameters(module, &params, &num_params, true) != 0) {
        return -1;
    }

    for (int i = 0; i < num_params; i++) {
        if (params[i] && params[i]->tensor) {
            if (device_move_tensor(params[i]->tensor, device) != 0) {
                cml_free(params);
                return -1;
            }
        }
    }

    cml_free(params);
    return 0;
}
