#ifndef CML_AUTOGRAD_AMP_H
#define CML_AUTOGRAD_AMP_H

#include "tensor/tensor.h"
#include "autograd/autograd.h"
#include <stdbool.h>

struct Parameter;
typedef struct Parameter Parameter;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AutocastContext {
    bool enabled;
    DType target_dtype;
} AutocastContext;

typedef struct GradScaler {
    float scale_factor;
    float growth_factor;
    float backoff_factor;
    int growth_interval;
    int growth_step;
    bool found_inf;
} GradScaler;

void autocast_enter(DType target_dtype);
void autocast_exit(void);
bool autocast_is_enabled(void);
AutocastContext* autocast_get_context(void);

/**
 * Target-dtype selection: defaults to DTYPE_FLOAT16; CML_AMP_DTYPE=bf16
 * (or autocast_set_dtype) opts into bfloat16.
 * @return (DType)
 */
DType autocast_default_dtype(void);
void autocast_set_dtype(DType dtype);
DType autocast_get_dtype(void);

GradScaler* grad_scaler_create(float init_scale, float growth_factor, float backoff_factor,
                               int growth_interval);
void grad_scaler_free(GradScaler* scaler);
Tensor* grad_scaler_scale(GradScaler* scaler, Tensor* loss);
void grad_scaler_unscale(GradScaler* scaler, Parameter** params, int num_params);

/**
 * Calls step_fn only if no inf/nan gradients were found
 * @param scaler (GradScaler*)
 * @param step_fn (void (*)(void*))
 * @param optimizer (void*)
 * @return (void)
 */
void grad_scaler_step(GradScaler* scaler, void (*step_fn)(void*), void* optimizer);

void grad_scaler_update(GradScaler* scaler);

#ifdef __cplusplus
}
#endif

#endif
