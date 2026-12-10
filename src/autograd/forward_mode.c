#include "autograd/forward_mode.h"

#include <string.h>

#include "autograd/autograd.h"
#include "cml.h"
#include "ops/ir/autodiff.h"
#include "ops/uops.h"

static TensorConfig cfg_of(Tensor* t) {
    TensorConfig c = {
        .dtype = DTYPE_FLOAT32, .device = t->device, .has_dtype = true, .has_device = true};
    return c;
}

/**
 * Copy a (possibly lazy) tensor's realized data into a fresh grad-free tensor.
 * @param src (Tensor*)
 * @return (Tensor*)
 */
static Tensor* detach_copy(Tensor* src) {
    if (!src || tensor_ensure_executed(src) != 0)
        return NULL;
    TensorConfig cfg = cfg_of(src);
    Tensor* out      = cml_zeros(src->shape, src->ndim, &cfg);
    if (!out)
        return NULL;
    float* od = (float*)tensor_data_ptr(out);
    void* sd  = tensor_data_ptr(src);
    if (!od || !sd) {
        tensor_free(out);
        return NULL;
    }
    size_t numel = tensor_numel(src->shape, src->ndim);
    if (src->dtype == DTYPE_FLOAT32 && tensor_is_contiguous(src)) {
        memcpy(od, sd, numel * sizeof(float));
    } else {
        for (size_t i = 0; i < numel; i++)
            od[i] = tensor_get_float(src, i);
    }
    return out;
}

Tensor* cml_jvp(CMLForwardFn f, void* ctx, Tensor* x, Tensor* v) {
    if (!f || !x || !v)
        return NULL;

    tensor_zero_grad(x);
    x->requires_grad = true;
    Tensor* y        = f(x, ctx);
    if (!y)
        return NULL;

    TensorConfig cfg = cfg_of(y);
    Tensor* u        = tensor_ones(y->shape, y->ndim, &cfg);
    if (!u)
        return NULL;
    u->requires_grad = true;

    ReduceParams rp = {0};
    Tensor* s1      = uop_sum(uop_mul(y, u), &rp);
    tensor_backward(s1, NULL, true, true);
    if (!x->grad || !x->grad->requires_grad)
        return NULL;

    Tensor* s2 = uop_sum(uop_mul(x->grad, v), &rp);
    tensor_zero_grad(u);
    tensor_backward(s2, NULL, false, false);
    if (!u->grad)
        return NULL;
    return detach_copy(u->grad);
}

Tensor* cml_jacfwd(CMLForwardFn f, void* ctx, Tensor* x) {
    if (!f || !x)
        return NULL;

    size_t nx        = tensor_numel(x->shape, x->ndim);
    TensorConfig cfg = cfg_of(x);
    Tensor* e        = cml_zeros(x->shape, x->ndim, &cfg);
    if (!e)
        return NULL;
    float* ed = (float*)tensor_data_ptr(e);
    if (!ed) {
        tensor_free(e);
        return NULL;
    }

    Tensor* jac = NULL;
    size_t ny   = 0;
    for (size_t j = 0; j < nx; j++) {
        memset(ed, 0, nx * sizeof(float));
        ed[j]       = 1.0f;
        Tensor* col = cml_jvp(f, ctx, x, e);
        if (!col)
            goto fail;
        if (!jac) {
            ny         = tensor_numel(col->shape, col->ndim);
            int jsh[2] = {(int)ny, (int)nx};
            jac        = cml_zeros(jsh, 2, &cfg);
            if (!jac) {
                tensor_free(col);
                goto fail;
            }
        }
        if (tensor_numel(col->shape, col->ndim) != ny) {
            tensor_free(col);
            goto fail;
        }
        const float* cd = (const float*)tensor_data_ptr(col);
        float* jd       = (float*)tensor_data_ptr(jac);
        for (size_t i = 0; i < ny; i++)
            jd[i * nx + j] = cd[i];
        tensor_free(col);
    }
    tensor_free(e);
    return jac;

fail:
    tensor_free(jac);
    tensor_free(e);
    return NULL;
}
