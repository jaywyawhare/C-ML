#ifndef CML_OPTIM_OPTIMIZER_H
#define CML_OPTIM_OPTIMIZER_H

#include "nn.h"
#include "core/logging.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

struct Optimizer;
struct ParameterGroup;

typedef void (*StepFn)(struct Optimizer* optimizer);
typedef void (*ZeroGradFn)(struct Optimizer* optimizer);

#define OPTIM_STATE_MAX_TENSORS 3

typedef struct OptimizerParamState {
    Tensor* buf[OPTIM_STATE_MAX_TENSORS];
} OptimizerParamState;

typedef struct ParameterGroup {
    Parameter** parameters;
    int num_parameters;

    float lr;
    float weight_decay;
    float momentum;

    float beta1;
    float beta2;
    float epsilon;

    OptimizerParamState** state;
    int step_count;
} ParameterGroup;

typedef struct Optimizer {
    const char* name;
    StepFn step;
    ZeroGradFn zero_grad;

    ParameterGroup* param_groups;
    int num_param_groups;
    int param_groups_capacity;

    float grad_clip_norm;
    bool amsgrad;
    bool nesterov;

    int lr_scheduler_step_size;
    float lr_scheduler_gamma;

    const char* version;
    const char* description;

    void* training_metrics;
} Optimizer;

int optimizer_init(Optimizer* optimizer, const char* name, StepFn step, ZeroGradFn zero_grad);

Optimizer* optimizer_create(const char* name, StepFn step, ZeroGradFn zero_grad);

void optimizer_free(Optimizer* optimizer);

int optimizer_add_param_group(Optimizer* optimizer, Parameter** parameters, int num_parameters,
                              float lr, float weight_decay);

int optimizer_get_param_groups(Optimizer* optimizer, ParameterGroup** groups, int* num_groups);

ParameterGroup* optimizer_get_param_group(Optimizer* optimizer, int index);

int optimizer_state_save(Optimizer* optimizer, FILE* f);
int optimizer_state_load(Optimizer* optimizer, FILE* f);

void optimizer_step(Optimizer* optimizer);

int optimizer_step_inplace(Optimizer* optimizer);

void optimizer_set_metrics(Optimizer* optimizer, void* metrics);

void optimizer_zero_grad(Optimizer* optimizer);

int optimizer_get_step_count(Optimizer* optimizer);

void optimizer_set_lr(Optimizer* optimizer, float lr);

void optimizer_set_group_lr(Optimizer* optimizer, int group_index, float lr);

float optimizer_get_group_lr(Optimizer* optimizer, int group_index);

void optimizer_set_lr_scheduler(Optimizer* optimizer, int step_size, float gamma);

void optimizer_set_grad_clip_norm(Optimizer* optimizer, float norm);
float optimizer_clip_grad_norm(const ParameterGroup* groups, int num_groups, float max_norm);

void optimizer_set_amsgrad(Optimizer* optimizer, bool amsgrad);

const char* optimizer_get_name(Optimizer* optimizer);

int optimizer_get_total_parameters(Optimizer* optimizer);

void optimizer_print_summary(Optimizer* optimizer, int indent);

bool optimizer_supports_lr_scheduling(Optimizer* optimizer);

bool optimizer_supports_grad_clipping(Optimizer* optimizer);

Optimizer* optim_sgd(Parameter** parameters, int num_parameters, float lr, float momentum,
                     float weight_decay);

Optimizer* optim_adam(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                      float beta1, float beta2, float epsilon);

Optimizer* optim_rmsprop(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                         float alpha, float epsilon);

Optimizer* optim_adagrad(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                         float epsilon);

Optimizer* optim_adamw(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                       float beta1, float beta2, float epsilon);

Optimizer* optim_adadelta(Parameter** parameters, int num_parameters, float rho, float weight_decay,
                          float epsilon);

Optimizer* optim_adam_for_model(Module* model, float lr, float weight_decay, float beta1,
                                float beta2, float eps);

Optimizer* optim_sgd_for_model(Module* model, float lr, float momentum, float weight_decay);

Optimizer* optim_lamb(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                      float beta1, float beta2, float epsilon);

Optimizer* optim_lars(Parameter** parameters, int num_parameters, float lr, float momentum,
                      float weight_decay, float trust_coefficient);

Optimizer* optim_muon(Parameter** parameters, int num_parameters, float lr, float momentum,
                      float weight_decay, bool nesterov);

Optimizer* optim_nadam(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                       float beta1, float beta2, float epsilon);

Optimizer* optim_adamax(Parameter** parameters, int num_parameters, float lr, float weight_decay,
                        float beta1, float beta2, float epsilon);

#ifdef __cplusplus
}
#endif

#endif
