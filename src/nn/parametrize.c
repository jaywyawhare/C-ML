#include "nn/parametrize.h"

#include <math.h>
#include <string.h>

#include "alloc/cml_allocator.h"
#include "cml.h"

/**
 * Build a plain (grad-free) f32 tensor matching another tensor's device.
 * @param shape (int*)
 * @param ndim (int)
 * @param ref (Tensor*)
 * @return (Tensor*)
 */
static Tensor* const_like(int* shape, int ndim, Tensor* ref) {
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = ref->device, .has_dtype = true, .has_device = true};
    return cml_zeros(shape, ndim, &cfg);
}

Tensor* cml_nn_weight_norm(Tensor* v, Tensor* g, int dim) {
    if (!v || !g || dim < 0 || dim >= v->ndim)
        return NULL;

    Tensor* vt = (dim == 0) ? v : cml_transpose(v, 0, dim);
    if (!vt)
        return NULL;
    Tensor* vc = tensor_contiguous(vt);
    if (!vc)
        return NULL;

    int d          = vc->shape[0];
    size_t total   = tensor_numel(vc->shape, vc->ndim);
    int r          = (int)(total / (size_t)d);
    int flat_sh[2] = {d, r};
    Tensor* v2     = cml_reshape(vc, flat_sh, 2);
    if (!v2) {
        tensor_free(vc);
        return NULL;
    }

    Tensor* norm = cml_sqrt(cml_sum(cml_mul(v2, v2), 1, true));
    int g_sh[2]  = {d, 1};
    Tensor* g2   = cml_reshape(g, g_sh, 2);
    Tensor* w2   = cml_mul(v2, cml_div(g2, norm));
    Tensor* wt   = w2 ? cml_reshape(w2, vc->shape, vc->ndim) : NULL;
    tensor_free(vc);
    if (!wt)
        return NULL;
    return (dim == 0) ? wt : cml_transpose(wt, 0, dim);
}

/**
 * Power-iteration half step v = normalize(W^T u).
 * @param wd (const float*) row-major W [m, n]
 * @param ud (const float*) u [m]
 * @param vbuf (float*) output v [n]
 * @param m (int)
 * @param n (int)
 */
static void spectral_v_step(const float* wd, const float* ud, float* vbuf, int m, int n) {
    float vn = 0.0f;
    for (int j = 0; j < n; j++) {
        float s = 0.0f;
        for (int i = 0; i < m; i++)
            s += wd[(size_t)i * n + j] * ud[i];
        vbuf[j] = s;
        vn += s * s;
    }
    vn = sqrtf(vn) + 1e-12f;
    for (int j = 0; j < n; j++)
        vbuf[j] /= vn;
}

Tensor* cml_nn_spectral_norm(Tensor* W, Tensor* u, int n_power_iterations) {
    if (!W || !u || W->ndim != 2)
        return NULL;
    int m = W->shape[0];
    int n = W->shape[1];
    if (u->ndim != 1 || u->shape[0] != m || W->dtype != DTYPE_FLOAT32 || u->dtype != DTYPE_FLOAT32)
        return NULL;

    if (!tensor_is_contiguous(u))
        return NULL;
    Tensor* Wc = tensor_is_contiguous(W) ? W : tensor_contiguous(W);
    if (!Wc || tensor_ensure_executed(Wc) != 0) {
        if (Wc && Wc != W)
            tensor_free(Wc);
        return NULL;
    }
    const float* wd = (const float*)tensor_data_ptr(Wc);
    float* ud       = (float*)tensor_data_ptr(u);
    float* vbuf     = (wd && ud) ? (float*)cml_malloc((size_t)n * sizeof(float)) : NULL;
    if (!vbuf) {
        if (Wc != W)
            tensor_free(Wc);
        return NULL;
    }

    int iters = n_power_iterations > 0 ? n_power_iterations : 0;
    if (iters == 0)
        spectral_v_step(wd, ud, vbuf, m, n);
    for (int it = 0; it < iters; it++) {
        spectral_v_step(wd, ud, vbuf, m, n);
        float un = 0.0f;
        for (int i = 0; i < m; i++) {
            float s = 0.0f;
            for (int j = 0; j < n; j++)
                s += wd[(size_t)i * n + j] * vbuf[j];
            ud[i] = s;
            un += s * s;
        }
        un = sqrtf(un) + 1e-12f;
        for (int i = 0; i < m; i++)
            ud[i] /= un;
    }
    if (Wc != W)
        tensor_free(Wc);

    int v_sh[2]   = {n, 1};
    Tensor* v_col = const_like(v_sh, 2, W);
    int u_sh[2]   = {1, m};
    Tensor* u_row = const_like(u_sh, 2, W);
    if (!v_col || !u_row) {
        cml_free(vbuf);
        return NULL;
    }
    memcpy(tensor_data_ptr(v_col), vbuf, (size_t)n * sizeof(float));
    memcpy(tensor_data_ptr(u_row), ud, (size_t)m * sizeof(float));
    cml_free(vbuf);

    Tensor* wv    = cml_matmul(W, v_col);
    Tensor* sigma = cml_matmul(u_row, wv);
    return cml_div(W, sigma);
}
