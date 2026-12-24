#include "tensor/numeric_internal.h"
#include "alloc/cml_allocator.h"
#include "autograd/autograd.h"
#include "ops/ir/execution.h"
#include "ops/uops.h"
#include "tensor/dtype_access.h"
#include <limits.h>
#include <math.h>

int cml_scored_index_desc(const void* a, const void* b) {
    const CMLScoredIndex* x = a;
    const CMLScoredIndex* y = b;
    if (x->score != y->score)
        return x->score > y->score ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

double num_at(Tensor* t, size_t i) {
    return cml_load_f64(t->data, tensor_flat_offset(t, i), t->dtype);
}

bool num_ready(Tensor* t) {
    if (!t)
        return false;
    cml_begin_eager_realize();
    int rc = tensor_ensure_executed(t);
    cml_end_eager_realize();
    return rc == 0 && tensor_data_ptr(t);
}

double* num_load(Tensor* t) {
    double* out = num_ready(t) ? cml_malloc((t->numel + 1) * sizeof(double)) : NULL;
    for (size_t i = 0; out && i < t->numel; i++)
        out[i] = num_at(t, i);
    return out;
}

Tensor* num_store(const double* data, const int* shape, int ndim, Tensor* ref) {
    Tensor* t = data ? tensor_create(ref->dtype, ref->device, ndim, (int*)shape, false) : NULL;
    if (!t)
        return NULL;
    bool isint = cml_dtype_is_int(t->dtype);
    for (size_t i = 0; i < t->numel; i++) {
        if (isint)
            cml_store_i64(t->data, i, t->dtype, (int64_t)data[i]);
        else
            cml_store_f64(t->data, i, t->dtype, data[i]);
    }
    t->is_executed = true;
    return t;
}

Tensor* num_const(const double* data, const int* shape, int ndim, Tensor* ref) {
    size_t n = tensor_numel((int*)shape, ndim), size = n * cml_dtype_size(ref->dtype);
    void* host = data && n > 0 ? cml_malloc(size) : NULL;
    if (!host)
        return NULL;
    bool isint = cml_dtype_is_int(ref->dtype);
    for (size_t i = 0; i < n; i++) {
        if (isint)
            cml_store_i64(host, i, ref->dtype, (int64_t)data[i]);
        else
            cml_store_f64(host, i, ref->dtype, data[i]);
    }
    Tensor* t = uop_const(host, size, (int*)shape, ndim, ref->dtype, ref->device);
    cml_free(host);
    return t;
}

Tensor* num_float(Tensor* t) {
    return !t || cml_dtype_is_float(t->dtype) ? t : uop_cast(t, DTYPE_FLOAT32);
}

bool num_wants_grad(Tensor* t) { return t && autograd_is_grad_enabled() && t->requires_grad; }

Tensor* num_scale(Tensor* t, double c) {
    int one = 1;
    return t ? uop_mul(t, num_const(&c, &one, 1, t)) : NULL;
}

Tensor* num_t(Tensor* t) {
    int perm[]       = {1, 0};
    PermuteParams pp = {perm, 2};
    return t ? uop_permute(t, &pp) : NULL;
}

Tensor* num_tangent(Tensor* t) {
    double* data = num_load(t);
    Tensor* c    = data ? num_const(data, t->shape, t->ndim, t) : NULL;
    cml_free(data);
    return c ? uop_sub(t, c) : NULL;
}

Tensor* num_safe_sqrt(Tensor* sq) {
    if (!sq)
        return NULL;
    Tensor* zero = uop_fill_ex(sq->shape, sq->ndim, 0.0f, sq->dtype, sq->device);
    Tensor* one  = uop_fill_ex(sq->shape, sq->ndim, 1.0f, sq->dtype, sq->device);
    Tensor* some = uop_cmpgt(sq, zero);
    Tensor* root = uop_sqrt(uop_where(&(WhereParams){some, sq, one}));
    return root ? uop_where(&(WhereParams){some, root, zero}) : NULL;
}

Tensor* num_sum_all(Tensor* t) {
    ReduceParams all = {0};
    return t ? uop_sum(t, &all) : NULL;
}

Tensor* num_range(Tensor* t, int dim, int lo, int hi) {
    int start[CML_MAX_NDIM] = {0}, end[CML_MAX_NDIM];
    if (!t || t->ndim > CML_MAX_NDIM)
        return NULL;
    for (int i = 0; i < t->ndim; i++)
        end[i] = t->shape[i];
    start[dim] = lo;
    end[dim]   = hi;
    return uop_shrink(t, start, end, t->ndim);
}

Tensor* num_scatter_sum(Tensor* values, const int* at, const int* shape, int ndim,
                        const TensorConfig* cfg) {
    size_t total = 0;
    if (!values || !tensor_numel_checked(shape, ndim, &total) || total >= INT_MAX)
        return NULL;
    int n = (int)values->numel, bins = (int)total;
    int* slot = cml_malloc(((size_t)n + 1) * sizeof(int));
    if (!slot)
        return NULL;
    for (int i = 0; i < n; i++)
        slot[i] = at[i] < 0 || at[i] >= bins ? bins : at[i];
    Tensor* index = uop_const(slot, (size_t)n * sizeof(int), &n, 1, DTYPE_INT32, values->device);
    Tensor* out   = uop_scatter_add(index, uop_reshape_to(values, &n, 1), 0, bins + 1);
    cml_free(slot);
    out = num_range(out, 0, 0, bins);
    out = out ? uop_reshape_to(out, shape, ndim) : NULL;
    return out && cfg && cfg->has_dtype && cfg->dtype != out->dtype ? uop_cast(out, cfg->dtype)
                                                                    : out;
}

Tensor* num_host_op(CMLCustomForward fwd, CMLCustomBackward bwd, Tensor** inputs, int n,
                    void* user_data) {
    for (int i = 0; i < n; i++)
        if (!num_ready(inputs[i]))
            return NULL;
    return cml_autograd_function_apply(fwd, bwd, inputs, n, user_data);
}

double* num_pairwise(Tensor* a, Tensor* b) {
    int m = a->shape[0], n = b->shape[0], d = a->shape[1];
    double *x = num_load(a), *y = num_load(b);
    double* out = x && y ? cml_malloc(((size_t)m * n + 1) * sizeof(double)) : NULL;
    for (int i = 0; out && i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < d; k++) {
                double diff = x[(size_t)i * d + k] - y[(size_t)j * d + k];
                s += diff * diff;
            }
            out[(size_t)i * n + j] = sqrt(s);
        }
    cml_free(x);
    cml_free(y);
    return out;
}

/**
 * Gradient-free float32 config on t's device.
 * @param t (const Tensor*)
 * @return (TensorConfig)
 */
TensorConfig cml_f32_config_like(const Tensor* t) {
    return (TensorConfig){
        .dtype = DTYPE_FLOAT32, .device = t->device, .has_dtype = true, .has_device = true};
}
