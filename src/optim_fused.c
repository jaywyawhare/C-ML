#include "optim_fused.h"
#include "optim.h"
#include "optim/kernels.h"
#include "cml.h"
#include "alloc/cml_allocator.h"

typedef struct {
    Tensor* param;
    const float* grad;
    size_t off;
    size_t n;
} FusedSlot;

struct CMLFusedAdam {
    ParameterGroup group;
    FusedSlot* slots;
    int nslots;
    size_t total;
    float* m;
    float* v;
};

/**
 * @brief Build a fused AdamW (decoupled weight decay) over the given parameters with contiguous
 * moments.
 * @param params (Parameter**)
 * @param n (int)
 * @param lr (float)
 * @param beta1 (float)
 * @param beta2 (float)
 * @param eps (float)
 * @param weight_decay (float)
 * @return (CMLFusedAdam*)
 */
CMLFusedAdam* cml_fused_adam_create(Parameter** params, int n, float lr, float beta1, float beta2,
                                    float eps, float weight_decay) {
    if (!params || n <= 0)
        return NULL;
    CMLFusedAdam* opt = (CMLFusedAdam*)cml_calloc(1, sizeof(CMLFusedAdam));
    if (!opt)
        return NULL;
    opt->slots = (FusedSlot*)cml_calloc((size_t)n, sizeof(FusedSlot));
    if (!opt->slots) {
        cml_free(opt);
        return NULL;
    }
    size_t total = 0;
    for (int i = 0; i < n; i++) {
        Parameter* p = params[i];
        if (!p || !p->tensor || p->tensor->dtype != DTYPE_FLOAT32 ||
            !device_is_host(p->tensor->device))
            continue;
        opt->slots[opt->nslots].param = p->tensor;
        opt->slots[opt->nslots].off   = total;
        opt->slots[opt->nslots].n     = p->tensor->numel;
        total += p->tensor->numel;
        opt->nslots++;
    }
    opt->total              = total;
    opt->m                  = (float*)cml_calloc(total ? total : 1, sizeof(float));
    opt->v                  = (float*)cml_calloc(total ? total : 1, sizeof(float));
    opt->group.lr           = lr;
    opt->group.weight_decay = weight_decay;
    opt->group.beta1        = beta1 > 0.0f ? beta1 : 0.9f;
    opt->group.beta2        = beta2 > 0.0f ? beta2 : 0.999f;
    opt->group.epsilon      = eps > 0.0f ? eps : 1e-8f;
    if (!opt->m || !opt->v) {
        cml_fused_adam_free(opt);
        return NULL;
    }
    return opt;
}

/**
 * @brief Run one fused AdamW step: realize every gradient, then one pass over the flat moments.
 * @param opt (CMLFusedAdam*)
 * @return (int)
 */
int cml_fused_adam_step(CMLFusedAdam* opt) {
    if (!opt)
        return -1;

    for (int s = 0; s < opt->nslots; s++) {
        FusedSlot* slot = &opt->slots[s];
        Tensor* grad    = tensor_get_grad(slot->param);
        bool usable     = grad && grad->dtype == DTYPE_FLOAT32 && grad->numel == slot->n &&
                      device_is_host(grad->device);
        slot->grad = usable ? (const float*)tensor_data_ptr(grad) : NULL;
    }

    const ParameterGroup* hp = &opt->group;
    long step                = ++opt->group.step_count;
    const float bc1          = optim_bias_correction(hp->beta1, step);
    const float bc2          = optim_bias_correction(hp->beta2, step);

    for (int s = 0; s < opt->nslots; s++) {
        FusedSlot* slot = &opt->slots[s];
        float* p        = (float*)tensor_data_ptr(slot->param);
        if (!p || !slot->grad)
            continue;
        float* m = opt->m + slot->off;
        float* v = opt->v + slot->off;
        for (size_t j = 0; j < slot->n; j++) {
            float d = optim_adamw_delta(slot->grad[j], &m[j], &v[j], NULL, hp->beta1, hp->beta2,
                                        hp->epsilon, hp->lr, bc1, bc2);
            p[j]    = optim_adamw_apply(p[j], d, hp->lr, hp->weight_decay);
        }
        slot->param->is_executed = true;
    }
    return 0;
}

/**
 * @brief Total number of scalar parameters under the optimizer (flat length).
 * @param opt (const CMLFusedAdam*)
 * @return (size_t)
 */
size_t cml_fused_adam_numel(const CMLFusedAdam* opt) { return opt ? opt->total : 0; }

/**
 * @brief Free a fused Adam and its flat moment arenas.
 * @param opt (CMLFusedAdam*)
 * @return (void)
 */
void cml_fused_adam_free(CMLFusedAdam* opt) {
    if (!opt)
        return;
    cml_free(opt->slots);
    cml_free(opt->m);
    cml_free(opt->v);
    cml_free(opt);
}
