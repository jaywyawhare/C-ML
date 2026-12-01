#include "optim_fused.h"
#include "cml.h"
#include "alloc/cml_allocator.h"
#include <math.h>
#include <string.h>

typedef struct {
    Tensor* param;
    size_t off;
    size_t n;
} FusedSlot;

struct CMLFusedAdam {
    FusedSlot* slots;
    int nslots;
    size_t total;
    float* m;
    float* v;
    float* gbuf;
    float lr, beta1, beta2, eps, weight_decay;
    long step;
};

/**
 * @brief Build a fused Adam over the given parameters with contiguous moments.
 * @param params Parameter**
 * @param n int
 * @param lr float
 * @param beta1 float
 * @param beta2 float
 * @param eps float
 * @param weight_decay float
 * @return CMLFusedAdam*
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
        if (!p || !p->tensor || p->tensor->dtype != DTYPE_FLOAT32)
            continue;
        opt->slots[opt->nslots].param = p->tensor;
        opt->slots[opt->nslots].off   = total;
        opt->slots[opt->nslots].n     = p->tensor->numel;
        total += p->tensor->numel;
        opt->nslots++;
    }
    opt->total        = total;
    opt->m            = (float*)cml_calloc(total ? total : 1, sizeof(float));
    opt->v            = (float*)cml_calloc(total ? total : 1, sizeof(float));
    opt->gbuf         = (float*)cml_calloc(total ? total : 1, sizeof(float));
    opt->lr           = lr;
    opt->beta1        = beta1 > 0.0f ? beta1 : 0.9f;
    opt->beta2        = beta2 > 0.0f ? beta2 : 0.999f;
    opt->eps          = eps > 0.0f ? eps : 1e-8f;
    opt->weight_decay = weight_decay;
    opt->step         = 0;
    if (!opt->m || !opt->v || !opt->gbuf) {
        cml_fused_adam_free(opt);
        return NULL;
    }
    return opt;
}

/**
 * @brief Run one fused Adam step: gather grads, one flat update pass, scatter.
 * @param opt CMLFusedAdam*
 * @return int
 */
int cml_fused_adam_step(CMLFusedAdam* opt) {
    if (!opt)
        return -1;

    /* Gather: copy each parameter's grad into the contiguous flat grad buffer. */
    for (int s = 0; s < opt->nslots; s++) {
        Tensor* t    = opt->slots[s].param;
        Tensor* grad = tensor_get_grad(t);
        float* dst   = opt->gbuf + opt->slots[s].off;
        if (grad && grad->data && grad->dtype == DTYPE_FLOAT32 && grad->numel == opt->slots[s].n)
            memcpy(dst, grad->data, opt->slots[s].n * sizeof(float));
        else
            memset(dst, 0, opt->slots[s].n * sizeof(float));
    }

    opt->step++;
    const float b1 = opt->beta1, b2 = opt->beta2, eps = opt->eps;
    const float bc1 = 1.0f - powf(b1, (float)opt->step);
    const float bc2 = 1.0f - powf(b2, (float)opt->step);

    /* The single fused update pass over the whole concatenated moment state.
     * This loop is the fused optimizer: one vectorizable sweep, and any flat
     * range [a,b) is an independent shard. */
    for (size_t k = 0; k < opt->total; k++) {
        float g      = opt->gbuf[k];
        float m      = b1 * opt->m[k] + (1.0f - b1) * g;
        float v      = b2 * opt->v[k] + (1.0f - b2) * g * g;
        opt->m[k]    = m;
        opt->v[k]    = v;
        float mhat   = m / bc1;
        float vhat   = v / bc2;
        opt->gbuf[k] = opt->lr * mhat / (sqrtf(vhat) + eps);
    }

    /* Scatter: apply decoupled weight decay (AdamW) then the update in place. */
    const float wd = opt->weight_decay;
    for (int s = 0; s < opt->nslots; s++) {
        Tensor* t   = opt->slots[s].param;
        float* pdat = (float*)t->data;
        if (!pdat)
            continue;
        const float* delta = opt->gbuf + opt->slots[s].off;
        size_t n           = opt->slots[s].n;
        if (wd != 0.0f) {
            for (size_t j = 0; j < n; j++)
                pdat[j] = pdat[j] * (1.0f - opt->lr * wd) - delta[j];
        } else {
            for (size_t j = 0; j < n; j++)
                pdat[j] -= delta[j];
        }
        t->is_executed = true;
    }
    return 0;
}

/**
 * @brief Total number of scalar parameters under the optimizer (flat length).
 * @param opt const CMLFusedAdam*
 * @return size_t
 */
size_t cml_fused_adam_numel(const CMLFusedAdam* opt) { return opt ? opt->total : 0; }

/**
 * @brief Free a fused Adam and its moment/scratch arenas.
 * @param opt CMLFusedAdam*
 * @return void
 */
void cml_fused_adam_free(CMLFusedAdam* opt) {
    if (!opt)
        return;
    cml_free(opt->slots);
    cml_free(opt->m);
    cml_free(opt->v);
    cml_free(opt->gbuf);
    cml_free(opt);
}
