#ifndef CML_OPTIM_KERNELS_H
#define CML_OPTIM_KERNELS_H

#include <math.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    OPTIM_DECAY_SUBTRACT,
    OPTIM_DECAY_SCALE,
} OptimDecayForm;

/**
 * @brief Adam bias correction 1 - beta^step.
 * @param beta (float)
 * @param step (long)
 * @return (float)
 */
static inline float optim_bias_correction(float beta, long step) {
    return 1.0f - powf(beta, (float)step);
}

/**
 * @brief Update one element's Adam first and second moments from gradient g.
 * @param m (float*)
 * @param v (float*)
 * @param g (float)
 * @param b1 (float)
 * @param b2 (float)
 * @return (void)
 */
static inline void optim_adam_moments(float* m, float* v, float g, float b1, float b2) {
    *m = b1 * *m + (1.0f - b1) * g;
    *v = b2 * *v + (1.0f - b2) * g * g;
}

/**
 * @brief One element of SGD with L2 weight decay and optional (Nesterov) momentum.
 * @param p (float)
 * @param g (float)
 * @param buf (float*)
 * @param lr (float)
 * @param wd (float)
 * @param mu (float)
 * @param damp (float)
 * @param nesterov (bool)
 * @return (float)
 */
static inline float optim_sgd_update(float p, float g, float* buf, float lr, float wd, float mu,
                                     float damp, bool nesterov) {
    float d = g + wd * p;
    if (!buf)
        return p - lr * d;
    *buf = mu * *buf + (1.0f - damp) * d;
    return p - lr * (nesterov ? d + mu * *buf : *buf);
}

/**
 * @brief Adam step size lr * sqrt(bc2) / bc1 folded out of the per-element loop.
 * @param lr (float)
 * @param bc1 (float)
 * @param bc2 (float)
 * @return (float)
 */
static inline float optim_adam_lr_t(float lr, float bc1, float bc2) {
    return lr * sqrtf(bc2) / bc1;
}

/**
 * @brief One element of Adam with L2 (coupled) weight decay and optional AMSGrad max.
 * @param p (float)
 * @param g (float)
 * @param m (float*)
 * @param v (float*)
 * @param vmax (float*)
 * @param b1 (float)
 * @param b2 (float)
 * @param eps (float)
 * @param wd (float)
 * @param lr_t (float)
 * @return (float)
 */
static inline float optim_adam_update(float p, float g, float* m, float* v, float* vmax, float b1,
                                      float b2, float eps, float wd, float lr_t) {
    optim_adam_moments(m, v, g + wd * p, b1, b2);
    float denom;
    if (vmax) {
        *vmax = isnan(*v) ? *v : fmaxf(*vmax, *v);
        denom = sqrtf(*vmax) + eps;
    } else {
        denom = sqrtf(*v) + eps;
    }
    return p - lr_t * *m / denom;
}

/**
 * @brief AdamW direction lr * mhat / (sqrt(vhat) + eps) for one element, updating its moments.
 * @param g (float)
 * @param m (float*)
 * @param v (float*)
 * @param vmax (float*)
 * @param b1 (float)
 * @param b2 (float)
 * @param eps (float)
 * @param lr (float)
 * @param bc1 (float)
 * @param bc2 (float)
 * @return (float)
 */
static inline float optim_adamw_delta(float g, float* m, float* v, float* vmax, float b1, float b2,
                                      float eps, float lr, float bc1, float bc2) {
    optim_adam_moments(m, v, g, b1, b2);
    float mhat = *m / bc1;
    float vhat = *v / bc2;
    if (vmax) {
        *vmax = fmaxf(*vmax, vhat);
        vhat  = *vmax;
    }
    return lr * mhat / (sqrtf(vhat) + eps);
}

/**
 * @brief Apply decoupled weight decay and an AdamW direction to one parameter element.
 * @param p (float)
 * @param delta (float)
 * @param lr (float)
 * @param wd (float)
 * @param form (OptimDecayForm)
 * @return (float)
 */
static inline float optim_adamw_apply(float p, float delta, float lr, float wd,
                                      OptimDecayForm form) {
    if (form == OPTIM_DECAY_SCALE)
        return wd != 0.0f ? p * (1.0f - lr * wd) - delta : p - delta;
    if (wd > 0.0f)
        p -= lr * wd * p;
    return p - delta;
}

#ifdef __cplusplus
}
#endif

#endif
