#include "nn/layers/sequential.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stdbool.h>

/**
 * torch.nn.Sequential forward: chain the child modules through the IR. NULL on any child failure.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sequential_forward(Module* module, Tensor* input) {
    Sequential* seq = (Sequential*)module;

    if (!seq || !input)
        return NULL;

    Tensor* output = input;
    for (int i = 0; i < seq->num_modules; i++) {
        if (!seq->modules[i])
            continue;

        Tensor* next_output = module_forward(seq->modules[i], output);

        if (!next_output) {
            LOG_ERROR("Forward pass failed at module %d in Sequential", i);
            if (output != input) {
                tensor_free(output);
            }
            return NULL;
        }

        output = next_output;
    }

    if (output && output != input) {
        tensor_ensure_executed(output);
    }

    return output;
}

/**
 * Free the Sequential module and every child module it owns.
 * @param module (Module*)
 * @return (void)
 */
static void sequential_free(Module* module) {
    Sequential* seq = (Sequential*)module;
    if (!seq)
        return;
    if (seq->modules) {
        for (int i = 0; i < seq->num_modules; i++) {
            if (seq->modules[i]) {
                module_free(seq->modules[i]);
            }
        }
        cml_free(seq->modules);
    }

    cml_free(seq);
}

/**
 * Construct an empty Sequential (tracked for global cleanup and metrics). NULL on failure.
 * @return (Sequential*)
 */
Sequential* nn_sequential(void) {
    Sequential* seq = cml_malloc(sizeof(Sequential));
    if (!seq) {
        error_stack_push(CM_MEMORY_ALLOCATION_ERROR,
                         "Failed to allocate memory for Sequential module", __FILE__, __LINE__,
                         __func__);
        return NULL;
    }

    if (module_init((Module*)seq, "Sequential", sequential_forward, sequential_free) != 0) {
        error_stack_push(CM_OPERATION_FAILED, "Failed to initialize Sequential module", __FILE__,
                         __LINE__, __func__);
        cml_free(seq);
        return NULL;
    }

    seq->modules     = NULL;
    seq->num_modules = 0;
    seq->capacity    = 0;
    extern void cml_track_module(Module*);
    cml_track_module((Module*)seq);
    extern void training_metrics_register_model(Module*);
    training_metrics_register_model((Module*)seq);

    return seq;
}

/**
 * Append a module, taking ownership and re-exporting its parameters under
 * "<index>.<name>.<param>" names. Returns -1 on NULL args or allocation failure.
 * @param seq (Sequential*)
 * @param module (Module*)
 * @return (int)
 */
int sequential_add(Sequential* seq, Module* module) {
    if (!seq || !module)
        return -1;
    if (seq->num_modules >= seq->capacity) {
        int new_capacity     = seq->capacity == 0 ? 8 : seq->capacity * 2;
        Module** new_modules = cml_realloc(seq->modules, (size_t)new_capacity * sizeof(Module*));
        if (!new_modules) {
            LOG_ERROR("Failed to allocate memory for Sequential modules");
            return -1;
        }
        seq->modules  = new_modules;
        seq->capacity = new_capacity;
    }

    seq->modules[seq->num_modules] = module;
    int module_index               = seq->num_modules;
    seq->num_modules++;

    Parameter** params = NULL;
    int num_params     = 0;
    if (module_collect_parameters(module, &params, &num_params, true) == 0) {
        for (int i = 0; i < num_params; i++) {
            if (params[i]) {
                char param_name[256];
                snprintf(param_name, sizeof(param_name), "%d.%s.%s", module_index, module->name,
                         params[i]->name ? params[i]->name : "unnamed");
                Tensor* pt = params[i]->tensor;
                nn_tensor_param_alias(pt);
                int result =
                    module_add_parameter((Module*)seq, pt, param_name, params[i]->requires_grad);
                if (result != 0) {
                    pt->ref_count--;
                    LOG_WARNING(
                        "Failed to add parameter '%s' from module '%s' (index %d) to Sequential",
                        param_name, module->name, module_index);
                }
            }
        }
        if (params)
            cml_free(params);
    }

    for (int i = 0; i < module->num_buffers; i++) {
        if (!module->buffers[i])
            continue;
        char buf_name[256];
        snprintf(buf_name, sizeof(buf_name), "%d.%s.%s", module_index, module->name,
                 (module->buffer_names && module->buffer_names[i]) ? module->buffer_names[i]
                                                                   : "buf");
        if (module_add_buffer((Module*)seq, module->buffers[i], buf_name) != 0)
            LOG_WARNING("Failed to add buffer '%s' to Sequential", buf_name);
    }

    LOG_DEBUG(
        "Added module '%s' (index %d) to Sequential (total modules: %d, total parameters: %d)",
        module->name, module_index, seq->num_modules, ((Module*)seq)->num_parameters);

    return 0;
}

/**
 * Child module at index, or NULL if seq is NULL or the index is out of range.
 * @param seq (Sequential*)
 * @param index (int)
 * @return (Module*)
 */
Module* sequential_get(Sequential* seq, int index) {
    if (!seq || index < 0 || index >= seq->num_modules) {
        return NULL;
    }

    return seq->modules[index];
}

/**
 * Number of child modules, or 0 if seq is NULL.
 * @param seq (Sequential*)
 * @return (int)
 */
int sequential_get_length(Sequential* seq) { return seq ? seq->num_modules : 0; }

/**
 * Append a module and return seq, for fluent chaining; a NULL arg is a no-op.
 * @param seq (Sequential*)
 * @param module (Module*)
 * @return (Sequential*)
 */
Sequential* sequential_add_chain(Sequential* seq, Module* module) {
    if (!seq || !module) {
        return seq;
    }
    sequential_add(seq, module);
    return seq;
}

/**
 * Construct a Sequential from num_layers Module* variadic arguments (NULL entries skipped).
 * Returns NULL on failure.
 * @param num_layers (int)
 * @param ... variadic arguments
 * @return (Sequential*)
 */
Sequential* nn_sequentialv(int num_layers, ...) {
    Sequential* seq = nn_sequential();
    if (!seq) {
        return NULL;
    }

    va_list args;
    va_start(args, num_layers);

    for (int i = 0; i < num_layers; i++) {
        Module* module = va_arg(args, Module*);
        if (module) {
            sequential_add(seq, module);
        }
    }

    va_end(args);
    return seq;
}
