#include "nn/layers/activations.h"
#include "nn.h"
#include "autograd/autograd.h"
#include "tensor/tensor.h"
#include "autograd/forward_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

/**
 * Allocate and initialize an activation module, reporting failures against func; NULL on failure.
 * @param size (size_t)
 * @param name (const char*)
 * @param forward (ForwardFn)
 * @param func (const char*)
 * @return (void*)
 */
static void* activation_new(size_t size, const char* name, ForwardFn forward, const char* func) {
    char message[96];
    Module* module = cml_malloc(size);
    if (!module) {
        snprintf(message, sizeof(message), "Failed to allocate memory for %s layer", name);
        error_stack_push(CM_MEMORY_ALLOCATION_ERROR, message, __FILE__, __LINE__, func);
        return NULL;
    }

    if (module_init(module, name, forward, NULL) != 0) {
        snprintf(message, sizeof(message), "Failed to initialize %s module", name);
        error_stack_push(CM_OPERATION_FAILED, message, __FILE__, __LINE__, func);
        cml_free(module);
        return NULL;
    }
    return module;
}

/**
 * Run a transient module on input and free the module; NULL if module is NULL or it fails.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* apply_once(Module* module, Tensor* input) {
    if (!module)
        return NULL;
    Tensor* output = module_forward(module, input);
    module_free(module);
    return output;
}

/**
 * torch.nn.ReLU forward: elementwise max(0, x).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* relu_forward(Module* module, Tensor* input) {
    (void)module;
    if (!input)
        return NULL;
    return uop_relu(input);
}

/**
 * Construct a ReLU layer. Returns NULL on allocation/init failure.
 * @param inplace (bool)
 * @return (ReLU*)
 */
ReLU* nn_relu(bool inplace) {
    ReLU* relu = activation_new(sizeof(ReLU), "ReLU", relu_forward, __func__);
    if (!relu)
        return NULL;

    relu->inplace = inplace;
    return relu;
}

/**
 * torch.nn.LeakyReLU forward: x for x >= 0, negative_slope * x below.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* leaky_relu_forward(Module* module, Tensor* input) {
    LeakyReLU* leaky_relu = (LeakyReLU*)module;
    if (!leaky_relu || !input)
        return NULL;

    return uop_leaky_relu(input, leaky_relu->negative_slope);
}

/**
 * Construct a LeakyReLU layer with the given negative_slope. NULL on failure.
 * @param negative_slope (float)
 * @param inplace (bool)
 * @return (LeakyReLU*)
 */
LeakyReLU* nn_leaky_relu(float negative_slope, bool inplace) {
    LeakyReLU* leaky_relu =
        activation_new(sizeof(LeakyReLU), "LeakyReLU", leaky_relu_forward, __func__);
    if (!leaky_relu)
        return NULL;

    leaky_relu->negative_slope = negative_slope;
    leaky_relu->inplace        = inplace;
    return leaky_relu;
}

/**
 * torch.nn.Sigmoid forward: elementwise 1/(1+exp(-x)).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sigmoid_forward(Module* module, Tensor* input) {
    (void)module;
    if (!input)
        return NULL;
    return uop_sigmoid(input);
}

/**
 * Construct a Sigmoid layer. Returns NULL on failure.
 * @return (Sigmoid*)
 */
Sigmoid* nn_sigmoid(void) {
    return activation_new(sizeof(Sigmoid), "Sigmoid", sigmoid_forward, __func__);
}

/**
 * torch.nn.Tanh forward: elementwise hyperbolic tangent.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* tanh_forward(Module* module, Tensor* input) {
    (void)module;
    if (!input)
        return NULL;
    return uop_tanh(input);
}

/**
 * Construct a Tanh layer. Returns NULL on failure.
 * @return (Tanh*)
 */
Tanh* nn_tanh(void) { return activation_new(sizeof(Tanh), "Tanh", tanh_forward, __func__); }

/**
 * Apply GELU elementwise, using erf or, when the layer's approximate flag is set, tanh.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* gelu_forward(Module* module, Tensor* input) {
    GELU* gelu = (GELU*)module;

    if (!gelu || !input)
        return NULL;

    int* shape     = input->shape;
    int ndim       = input->ndim;
    DType dt       = input->dtype;
    DeviceType dev = input->device;

    Tensor* inner = NULL;
    if (gelu->approximate) {
        Tensor* cubic = uop_mul(uop_mul(input, input), input);
        Tensor* arg = uop_add(input, uop_mul(uop_fill_ex(shape, ndim, 0.044715f, dt, dev), cubic));
        inner       = uop_tanh(uop_mul(uop_fill_ex(shape, ndim, 0.7978845608f, dt, dev), arg));
    } else {
        inner = uop_erf(uop_mul(uop_fill_ex(shape, ndim, 0.70710678118f, dt, dev), input));
    }
    if (!inner)
        return NULL;

    Tensor* one_plus = uop_add(uop_fill_ex(shape, ndim, 1.0f, dt, dev), inner);
    Tensor* half     = uop_mul(uop_fill_ex(shape, ndim, 0.5f, dt, dev), one_plus);
    if (!half)
        return NULL;
    return uop_mul(input, half);
}

/**
 * Construct a GELU layer. Returns NULL on failure.
 * @param approximate (bool)
 * @return (GELU*)
 */
GELU* nn_gelu(bool approximate) {
    GELU* gelu = activation_new(sizeof(GELU), "GELU", gelu_forward, __func__);
    if (!gelu)
        return NULL;

    gelu->approximate = approximate;
    return gelu;
}

/**
 * torch.nn.Softmax forward: normalize to a probability distribution along dim.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* softmax_forward(Module* module, Tensor* input) {
    Softmax* softmax = (Softmax*)module;

    if (!softmax || !input)
        return NULL;

    return tensor_softmax(input, softmax->dim);
}

/**
 * Construct a Softmax layer over the given dim. Returns NULL on failure.
 * @param dim (int)
 * @return (Softmax*)
 */
Softmax* nn_softmax(int dim) {
    Softmax* softmax = activation_new(sizeof(Softmax), "Softmax", softmax_forward, __func__);
    if (!softmax)
        return NULL;

    softmax->dim = dim;
    return softmax;
}

/**
 * Apply log-softmax along the layer's dim; NULL if dim is out of range or an op fails.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* log_softmax_forward(Module* module, Tensor* input) {
    LogSoftmax* log_softmax = (LogSoftmax*)module;

    if (!log_softmax || !input)
        return NULL;

    int dim = log_softmax->dim < 0 ? log_softmax->dim + input->ndim : log_softmax->dim;
    if (dim < 0 || dim >= input->ndim) {
        LOG_ERROR("LogSoftmax: dim %d out of range for %dD input", log_softmax->dim, input->ndim);
        return NULL;
    }
    if (dim == input->ndim - 1)
        return uop_log_softmax_lastdim(input);

    int perm[16];
    if (input->ndim > 16)
        return NULL;
    for (int i = 0; i < input->ndim; i++)
        perm[i] = i;
    perm[dim]             = input->ndim - 1;
    perm[input->ndim - 1] = dim;
    PermuteParams pp      = {.perm = perm, .num_dims = input->ndim};
    Tensor* moved         = uop_permute(input, &pp);
    Tensor* lsm           = moved ? uop_log_softmax_lastdim(moved) : NULL;
    return lsm ? uop_permute(lsm, &pp) : NULL;
}

/**
 * Construct a LogSoftmax layer over the given dim. Returns NULL on failure.
 * @param dim (int)
 * @return (LogSoftmax*)
 */
LogSoftmax* nn_log_softmax(int dim) {
    LogSoftmax* log_softmax =
        activation_new(sizeof(LogSoftmax), "LogSoftmax", log_softmax_forward, __func__);
    if (!log_softmax)
        return NULL;

    log_softmax->dim = dim;
    return log_softmax;
}

/**
 * Functional ReLU: build a transient ReLU module, run it, and free it. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_relu(Tensor* input) { return input ? apply_once((Module*)nn_relu(false), input) : NULL; }

/**
 * Functional Sigmoid: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_sigmoid(Tensor* input) { return input ? apply_once((Module*)nn_sigmoid(), input) : NULL; }

/**
 * Functional Tanh: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_tanh(Tensor* input) { return input ? apply_once((Module*)nn_tanh(), input) : NULL; }

/**
 * Functional GELU: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_gelu(Tensor* input) { return input ? apply_once((Module*)nn_gelu(false), input) : NULL; }

/**
 * Apply ELU elementwise: x for x > 0, alpha * (exp(x) - 1) otherwise.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* elu_forward(Module* module, Tensor* input) {
    ELU* elu = (ELU*)module;

    if (!elu || !input)
        return NULL;

    return uop_elu(input, elu->alpha);
}

/**
 * Construct an ELU layer with the given alpha. Returns NULL on failure.
 * @param alpha (float)
 * @param inplace (bool)
 * @return (ELU*)
 */
ELU* nn_elu(float alpha, bool inplace) {
    ELU* elu = activation_new(sizeof(ELU), "ELU", elu_forward, __func__);
    if (!elu)
        return NULL;

    elu->alpha   = alpha;
    elu->inplace = inplace;
    return elu;
}

/**
 * torch.nn.SELU forward: lambda * elu(x, alpha) with the SELU constants, lowered like ELU.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* selu_forward(Module* module, Tensor* input) {
    (void)module;

    if (!input)
        return NULL;

    return uop_selu(input);
}

/**
 * Construct a SELU layer. Returns NULL on failure.
 * @return (SELU*)
 */
SELU* nn_selu(void) { return activation_new(sizeof(SELU), "SELU", selu_forward, __func__); }

/**
 * torch.nn.SiLU/Swish forward: x * sigmoid(x).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* silu_forward(Module* module, Tensor* input) {
    (void)module;
    if (!input)
        return NULL;
    return uop_mul(input, uop_sigmoid(input));
}

/**
 * Construct a SiLU layer. Returns NULL on failure.
 * @return (SiLU*)
 */
SiLU* nn_silu(void) { return activation_new(sizeof(SiLU), "SiLU", silu_forward, __func__); }

/**
 * Apply Mish elementwise: x * tanh(softplus(x)).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mish_forward(Module* module, Tensor* input) {
    (void)module;
    if (!input)
        return NULL;

    return uop_mul(input, uop_tanh(uop_softplus(input)));
}

/**
 * Construct a Mish layer. Returns NULL on failure.
 * @return (Mish*)
 */
Mish* nn_mish(void) { return activation_new(sizeof(Mish), "Mish", mish_forward, __func__); }

/**
 * torch.nn.Hardswish forward: x * clamp(x + 3, 0, 6) / 6.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* hardswish_forward(Module* module, Tensor* input) {
    (void)module;
    if (!input)
        return NULL;

    TensorConfig config = (TensorConfig){
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};

    Tensor* three = tensor_full(input->shape, input->ndim, &config, 3.0f);
    Tensor* six   = tensor_full(input->shape, input->ndim, &config, 6.0f);
    Tensor* zeros = tensor_zeros(input->shape, input->ndim, &config);

    Tensor* x_plus_3 = uop_add(input, three);

    Tensor* clamped_low = uop_max(x_plus_3, zeros);
    Tensor* cmp_six     = uop_cmplt(clamped_low, six);
    WhereParams wp      = {.cond = cmp_six, .a = clamped_low, .b = six};
    Tensor* clamped     = uop_where(&wp);

    Tensor* scaled = uop_div(clamped, six);
    return uop_mul(input, scaled);
}

/**
 * Construct a HardSwish layer. Returns NULL on failure.
 * @return (HardSwish*)
 */
HardSwish* nn_hardswish(void) {
    return activation_new(sizeof(HardSwish), "HardSwish", hardswish_forward, __func__);
}

/**
 * Functional ELU: transient module applied to input with the given alpha. NULL on failure.
 * @param input (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* f_elu(Tensor* input, float alpha) {
    return input ? apply_once((Module*)nn_elu(alpha, false), input) : NULL;
}

/**
 * Functional SELU: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_selu(Tensor* input) { return input ? apply_once((Module*)nn_selu(), input) : NULL; }

/**
 * Functional SiLU: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_silu(Tensor* input) { return input ? apply_once((Module*)nn_silu(), input) : NULL; }

/**
 * Functional Mish: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_mish(Tensor* input) { return input ? apply_once((Module*)nn_mish(), input) : NULL; }

/**
 * Functional HardSwish: transient module applied to input. NULL on failure.
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* f_hardswish(Tensor* input) {
    return input ? apply_once((Module*)nn_hardswish(), input) : NULL;
}
