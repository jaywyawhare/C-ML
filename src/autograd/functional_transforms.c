#include "tensor/numeric_internal.h"
#include "autograd/functional_transforms.h"

#include <stdlib.h>
#include <string.h>

#include "autograd/autograd.h"
#include "autograd/forward_mode.h"
#include "cml.h"
#include "ops/ir/autodiff.h"
#include "ops/uops.h"

/**
 * Grad-free float32 config matching a tensor's device.
 * @param t (Tensor*)
 * @return (TensorConfig)
 */
static TensorConfig cfg_of(Tensor* t) {
    TensorConfig c = {
        .dtype = DTYPE_FLOAT32, .device = t->device, .has_dtype = true, .has_device = true};
    return c;
}

/**
 * Realize a (possibly lazy) tensor into a fresh grad-free float32 copy.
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

/**
 * Clear any stale gradient and mark a tensor to accumulate on the next backward.
 * @param x (Tensor*)
 */
static void prep_input(Tensor* x) {
    tensor_zero_grad(x);
    x->requires_grad = true;
}

typedef struct {
    bool requires_grad;
    Tensor* grad;
} SavedGradState;

/**
 * Set a caller's tensor aside for a transform: stash its gradient and requires_grad, then track it.
 * @param x (Tensor*)
 * @return (SavedGradState)
 */
static SavedGradState grad_state_stash(Tensor* x) {
    SavedGradState s = {.requires_grad = x->requires_grad, .grad = x->grad};
    x->grad          = NULL;
    x->requires_grad = true;
    return s;
}

/**
 * Drop the gradient a transform left on x and put back the caller's stashed state.
 * @param x (Tensor*)
 * @param s (SavedGradState)
 * @return (void)
 */
static void grad_state_restore(Tensor* x, SavedGradState s) {
    tensor_zero_grad(x);
    x->grad          = s.grad;
    x->requires_grad = s.requires_grad;
}

/**
 * Detached float32 copy of x's gradient, or NULL when it has none.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* grad_copy(Tensor* x) { return x->grad ? detach_copy(x->grad) : NULL; }

/**
 * Gradient of a scalar-output f w.r.t. inputs[argnum] (reverse mode).
 * @param f (CMLTransformFn)
 * @param ud (void*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param argnum (int)
 * @return (Tensor*)
 */
Tensor* cml_grad(CMLTransformFn f, void* ud, Tensor** inputs, int n, int argnum) {
    if (!f || !inputs || argnum < 0 || argnum >= n)
        return NULL;
    Tensor* x         = inputs[argnum];
    SavedGradState st = grad_state_stash(x);
    Tensor* y         = f(inputs, n, ud);
    Tensor* g         = NULL;
    if (y && tensor_backward_ex(y, NULL, false, false) == 0)
        g = grad_copy(x);
    grad_state_restore(x, st);
    return g;
}

/**
 * Gradient of a scalar-output f w.r.t. several inputs at once.
 * @param f (CMLTransformFn)
 * @param ud (void*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param argnums (const int*)
 * @param num_argnums (int)
 * @param grads_out (Tensor**)
 * @return (int)
 */
int cml_grad_multi(CMLTransformFn f, void* ud, Tensor** inputs, int n, const int* argnums,
                   int num_argnums, Tensor** grads_out) {
    if (!f || !inputs || !argnums || !grads_out || num_argnums <= 0)
        return -1;
    for (int k = 0; k < num_argnums; k++)
        if (argnums[k] < 0 || argnums[k] >= n)
            return -1;
    SavedGradState* st = malloc((size_t)num_argnums * sizeof(SavedGradState));
    if (!st)
        return -1;
    for (int k = 0; k < num_argnums; k++)
        st[k] = grad_state_stash(inputs[argnums[k]]);
    Tensor* y = f(inputs, n, ud);
    int rc    = y && tensor_backward_ex(y, NULL, false, false) == 0 ? 0 : -1;
    for (int k = 0; k < num_argnums; k++)
        grads_out[k] = rc == 0 ? grad_copy(inputs[argnums[k]]) : NULL;
    for (int k = num_argnums - 1; k >= 0; k--)
        grad_state_restore(inputs[argnums[k]], st[k]);
    free(st);
    return rc;
}

struct CMLVjp {
    CMLTransformFn f;
    void* ud;
    Tensor** inputs;
    int n;
};

/**
 * Evaluate y = f(inputs) and build a VJP closure over borrowed inputs.
 * @param f (CMLTransformFn)
 * @param ud (void*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param output (Tensor**)
 * @return (CMLVjp*)
 */
CMLVjp* cml_vjp(CMLTransformFn f, void* ud, Tensor** inputs, int n, Tensor** output) {
    if (!f || !inputs || n <= 0)
        return NULL;
    bool* req = malloc((size_t)n * sizeof(bool));
    if (!req)
        return NULL;
    for (int i = 0; i < n; i++) {
        req[i]                   = inputs[i]->requires_grad;
        inputs[i]->requires_grad = true;
    }
    Tensor* y = f(inputs, n, ud);
    for (int i = 0; i < n; i++)
        inputs[i]->requires_grad = req[i];
    free(req);
    if (!y)
        return NULL;
    if (output) {
        *output = detach_copy(y);
        if (!*output)
            return NULL;
    }
    CMLVjp* v = (CMLVjp*)malloc(sizeof(CMLVjp));
    if (!v) {
        if (output) {
            tensor_free(*output);
            *output = NULL;
        }
        return NULL;
    }
    v->f      = f;
    v->ud     = ud;
    v->inputs = inputs;
    v->n      = n;
    return v;
}

/**
 * Apply a VJP: propagate cotangent back to the n input gradients (v^T J).
 * @param vjp (CMLVjp*)
 * @param cotangent (Tensor*)
 * @param grads_out (Tensor**)
 * @return (int)
 */
int cml_vjp_fn(CMLVjp* vjp, Tensor* cotangent, Tensor** grads_out) {
    if (!vjp || !cotangent || !grads_out)
        return -1;
    SavedGradState* st = malloc((size_t)vjp->n * sizeof(SavedGradState));
    if (!st)
        return -1;
    for (int i = 0; i < vjp->n; i++)
        st[i] = grad_state_stash(vjp->inputs[i]);
    Tensor* y = vjp->f(vjp->inputs, vjp->n, vjp->ud);
    int rc    = y && tensor_backward_ex(y, cotangent, false, false) == 0 ? 0 : -1;
    for (int i = 0; i < vjp->n; i++)
        grads_out[i] = rc == 0 ? grad_copy(vjp->inputs[i]) : NULL;
    for (int i = vjp->n - 1; i >= 0; i--)
        grad_state_restore(vjp->inputs[i], st[i]);
    free(st);
    return rc;
}

/**
 * Free a VJP closure (leaves the borrowed inputs alone).
 * @param vjp (CMLVjp*)
 */
void cml_vjp_free(CMLVjp* vjp) { free(vjp); }

/**
 * Reverse-mode Jacobian of f w.r.t. inputs[argnum]: one VJP per output basis
 * cotangent, stacked as rows. Shape [numel(output), numel(inputs[argnum])].
 * @param f (CMLTransformFn)
 * @param ud (void*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param argnum (int)
 * @return (Tensor*)
 */
Tensor* cml_jacrev(CMLTransformFn f, void* ud, Tensor** inputs, int n, int argnum) {
    if (!f || !inputs || argnum < 0 || argnum >= n)
        return NULL;
    Tensor* x         = inputs[argnum];
    size_t nx         = tensor_numel(x->shape, x->ndim);
    SavedGradState st = grad_state_stash(x);
    Tensor* jac       = NULL;

    Tensor* y0 = f(inputs, n, ud);
    if (!y0)
        goto fail;
    size_t ny = tensor_numel(y0->shape, y0->ndim);

    TensorConfig cfg = cfg_of(x);
    int jsh[2]       = {(int)ny, (int)nx};
    jac              = cml_zeros(jsh, 2, &cfg);
    float* jd        = jac ? (float*)tensor_data_ptr(jac) : NULL;
    if (!jd)
        goto fail;

    for (size_t i = 0; i < ny; i++) {
        prep_input(x);
        Tensor* yi = f(inputs, n, ud);
        if (!yi || tensor_numel(yi->shape, yi->ndim) != ny)
            goto fail;
        TensorConfig ycfg = cfg_of(yi);
        Tensor* basis     = cml_zeros(yi->shape, yi->ndim, &ycfg);
        if (!basis || !tensor_data_ptr(basis))
            goto fail;
        ((float*)tensor_data_ptr(basis))[i] = 1.0f;

        tensor_backward(yi, basis, false, false);
        if (!x->grad)
            goto fail;
        Tensor* g = detach_copy(x->grad);
        if (!g)
            goto fail;
        if (tensor_numel(g->shape, g->ndim) != nx) {
            tensor_free(g);
            goto fail;
        }
        const float* gd = (const float*)tensor_data_ptr(g);
        for (size_t j = 0; j < nx; j++)
            jd[i * nx + j] = gd[j];
        tensor_free(g);
    }
    grad_state_restore(x, st);
    return jac;

fail:
    tensor_free(jac);
    grad_state_restore(x, st);
    return NULL;
}

typedef struct {
    CMLTransformFn f;
    void* ud;
    int argnum;
} HessCtx;

/**
 * Differentiable gradient of the scalar f w.r.t. inputs[argnum].
 * @param inputs (Tensor**)
 * @param n (int)
 * @param ud (void*)
 * @return (Tensor*)
 */
static Tensor* hess_grad_transform(Tensor** inputs, int n, void* ud) {
    HessCtx* h = (HessCtx*)ud;
    Tensor* x  = inputs[h->argnum];
    prep_input(x);
    Tensor* y = h->f(inputs, n, h->ud);
    if (!y)
        return NULL;
    tensor_backward(y, NULL, true, true);
    if (!x->grad || !x->grad->requires_grad)
        return NULL;
    return x->grad;
}

/**
 * Hessian of a scalar-output f w.r.t. inputs[argnum] as jacrev-of-grad.
 * @param f (CMLTransformFn)
 * @param ud (void*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param argnum (int)
 * @return (Tensor*)
 */
Tensor* cml_hessian(CMLTransformFn f, void* ud, Tensor** inputs, int n, int argnum) {
    if (!f || !inputs || argnum < 0 || argnum >= n)
        return NULL;
    HessCtx h = {.f = f, .ud = ud, .argnum = argnum};
    return cml_jacrev(hess_grad_transform, &h, inputs, n, argnum);
}

/**
 * Product of shape[lo..hi).
 * @param shape (const int*)
 * @param lo (int)
 * @param hi (int)
 * @return (size_t)
 */
static size_t prod_range(const int* shape, int lo, int hi) {
    size_t p = 1;
    for (int d = lo; d < hi; d++)
        p *= (size_t)shape[d];
    return p;
}

/**
 * Select index idx along axis of a contiguous float32 tensor, dropping that
 * axis (a 1-D input collapses to a length-1 tensor).
 * @param src (Tensor*)
 * @param axis (int)
 * @param idx (int)
 * @return (Tensor*)
 */
static Tensor* select_along_axis(Tensor* src, int axis, int idx) {
    if (!src || tensor_ensure_executed(src) != 0)
        return NULL;
    int d         = src->ndim;
    const int* sh = src->shape;
    size_t outer  = prod_range(sh, 0, axis);
    size_t axdim  = (size_t)sh[axis];
    size_t inner  = prod_range(sh, axis + 1, d);
    if ((size_t)idx >= axdim)
        return NULL;
    Tensor* dense = NULL;
    if (src->dtype != DTYPE_FLOAT32 || !tensor_is_contiguous(src)) {
        dense = detach_copy(src);
        if (!dense)
            return NULL;
        src = dense;
    }

    int one  = 1;
    int* nsh = NULL;
    int nd   = d - 1;
    if (nd <= 0) {
        nsh = &one;
        nd  = 1;
    } else {
        nsh = (int*)malloc(sizeof(int) * (size_t)nd);
        if (!nsh)
            return NULL;
        int w = 0;
        for (int k = 0; k < d; k++)
            if (k != axis)
                nsh[w++] = sh[k];
    }
    TensorConfig cfg = cfg_of(src);
    Tensor* out      = cml_zeros(nsh, nd, &cfg);
    if (nsh != &one)
        free(nsh);
    if (!out) {
        tensor_free(dense);
        return NULL;
    }

    const float* s = (const float*)tensor_data_ptr(src);
    float* o       = (float*)tensor_data_ptr(out);
    for (size_t ov = 0; ov < outer; ov++)
        memcpy(o + ov * inner, s + (ov * axdim + (size_t)idx) * inner, inner * sizeof(float));
    tensor_free(dense);
    return out;
}

/**
 * Differentiable form of select_along_axis: a graph-owned view of index idx along axis.
 * @param src (Tensor*)
 * @param axis (int)
 * @param idx (int)
 * @return (Tensor*)
 */
static Tensor* select_lazy(Tensor* src, int axis, int idx) {
    int shape[CML_MAX_NDIM] = {1}, nd = 0;
    for (int k = 0; k < src->ndim; k++)
        if (k != axis)
            shape[nd++] = src->shape[k];
    Tensor* s = num_range(src, axis, idx, idx + 1);
    return s ? uop_reshape_to(s, shape, nd > 0 ? nd : 1) : NULL;
}

/**
 * Reference (non-fused) vmap: slice each mapped input, apply f, stack results. The result is
 * eager, or lazy and graph-owned when a mapped input or f's output needs a gradient.
 * @param f (CMLTransformFn)
 * @param ud (void*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @param in_axes (const int*)
 * @param out_axis (int)
 * @return (Tensor*)
 */
Tensor* cml_vmap(CMLTransformFn f, void* ud, Tensor** inputs, int n, const int* in_axes,
                 int out_axis) {
    if (!f || !inputs || !in_axes || n <= 0)
        return NULL;

    int batch = -1;
    for (int k = 0; k < n; k++) {
        if (in_axes[k] >= 0) {
            if (in_axes[k] >= inputs[k]->ndim)
                return NULL;
            int b = inputs[k]->shape[in_axes[k]];
            if (batch < 0)
                batch = b;
            else if (batch != b)
                return NULL;
        }
    }
    if (batch <= 0)
        return NULL;

    Tensor** outs = (Tensor**)calloc((size_t)batch, sizeof(Tensor*));
    Tensor** slic = (Tensor**)malloc(sizeof(Tensor*) * (size_t)n);
    if (!outs || !slic) {
        free(outs);
        free(slic);
        return NULL;
    }

    Tensor* result      = NULL;
    size_t sample_numel = 0;
    int sndim           = 0;
    bool lazy           = false;
    for (int b = 0; b < batch; b++) {
        for (int k = 0; k < n; k++)
            slic[k] = in_axes[k] < 0              ? inputs[k]
                      : num_wants_grad(inputs[k]) ? select_lazy(inputs[k], in_axes[k], b)
                                                  : select_along_axis(inputs[k], in_axes[k], b);
        Tensor* yb = f(slic, n, ud);
        lazy       = b == 0 ? num_wants_grad(yb) : lazy;
        outs[b]    = lazy ? yb : detach_copy(yb);
        for (int k = 0; k < n; k++)
            if (in_axes[k] >= 0 && slic[k] && !num_wants_grad(inputs[k]))
                tensor_free(slic[k]);
        if (!outs[b])
            goto done;
        if (b == 0) {
            sndim        = outs[0]->ndim;
            sample_numel = tensor_numel(outs[0]->shape, outs[0]->ndim);
        } else if (outs[b]->ndim != sndim ||
                   memcmp(outs[b]->shape, outs[0]->shape, (size_t)sndim * sizeof(int)) != 0) {
            goto done;
        }
    }

    if (out_axis < 0 || out_axis > sndim)
        goto done;
    if (lazy) {
        result = uop_stack(outs, batch, out_axis);
        goto done;
    }
    int rndim = sndim + 1;
    int* rsh  = (int*)malloc(sizeof(int) * (size_t)rndim);
    if (!rsh)
        goto done;
    for (int k = 0, w = 0; w < rndim; w++)
        rsh[w] = (w == out_axis) ? batch : outs[0]->shape[k++];

    TensorConfig cfg = cfg_of(outs[0]);
    result           = cml_zeros(rsh, rndim, &cfg);
    free(rsh);
    if (!result)
        goto done;

    {
        size_t outer = prod_range(outs[0]->shape, 0, out_axis);
        size_t inner = (outer == 0) ? 0 : sample_numel / outer;
        float* rd    = (float*)tensor_data_ptr(result);
        for (int b = 0; b < batch; b++) {
            const float* od = (const float*)tensor_data_ptr(outs[b]);
            for (size_t ov = 0; ov < outer; ov++)
                memcpy(rd + (ov * (size_t)batch + (size_t)b) * inner, od + ov * inner,
                       inner * sizeof(float));
        }
    }

done:
    for (int b = 0; b < batch && !lazy; b++)
        if (outs[b])
            tensor_free(outs[b]);
    free(outs);
    free(slic);
    return result;
}

/**
 * Run module->forward(input) with params temporarily swapped in, then restore.
 * @param module (Module*)
 * @param params (const StateDict*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_functional_call(Module* module, const StateDict* params, Tensor* input) {
    if (!module || !params || !input)
        return NULL;

    Parameter** swapped = (Parameter**)malloc(sizeof(Parameter*) * (size_t)params->count);
    Tensor** saved      = (Tensor**)malloc(sizeof(Tensor*) * (size_t)params->count);
    if (!swapped || !saved) {
        free(swapped);
        free(saved);
        return NULL;
    }

    int ns = 0;
    for (int i = 0; i < params->count; i++) {
        Parameter* p = module_get_parameter(module, params->entries[i].key);
        if (!p || !params->entries[i].value)
            continue;
        swapped[ns] = p;
        saved[ns]   = p->tensor;
        p->tensor   = params->entries[i].value;
        ns++;
    }

    Tensor* out  = module_forward(module, input);
    Tensor* copy = detach_copy(out);

    for (int i = 0; i < ns; i++)
        swapped[i]->tensor = saved[i];
    free(swapped);
    free(saved);
    return copy;
}

/**
 * Forward-mode JVP J*v via double VJP; x's gradient and requires_grad are left as the caller had
 * them.
 * @param f (CMLForwardFn)
 * @param ctx (void*)
 * @param x (Tensor*)
 * @param v (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_jvp(CMLForwardFn f, void* ctx, Tensor* x, Tensor* v) {
    if (!f || !x || !v)
        return NULL;

    SavedGradState st = grad_state_stash(x);
    Tensor* out       = NULL;
    Tensor* y         = f(x, ctx);
    TensorConfig cfg  = y ? cfg_of(y) : cfg_of(x);
    Tensor* u         = y ? tensor_ones(y->shape, y->ndim, &cfg) : NULL;
    if (u) {
        u->requires_grad = true;
        ReduceParams rp  = {0};
        Tensor* s1       = uop_sum(uop_mul(y, u), &rp);
        if (s1 && tensor_backward_ex(s1, NULL, true, true) == 0 && x->grad &&
            x->grad->requires_grad) {
            Tensor* s2 = uop_sum(uop_mul(x->grad, v), &rp);
            tensor_zero_grad(u);
            if (s2 && tensor_backward_ex(s2, NULL, false, false) == 0)
                out = grad_copy(u);
        }
    }
    grad_state_restore(x, st);
    return out;
}

/**
 * Full Jacobian via forward mode, column j being J*e_j.
 * @param f (CMLForwardFn)
 * @param ctx (void*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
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
