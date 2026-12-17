#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "nn/layers/upsample.h"
#include "test_harness.h"

static const TensorConfig cpu = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Fill @p v with deterministic values in [-1, 1).
 * @param v (float*)
 * @param n (size_t)
 * @param seed (unsigned)
 * @return (void)
 */
static void fill(float* v, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        v[i] = (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
}

/**
 * sum(interpolate(x) * g) for the given input values (no grad), or NAN on failure.
 * @param xd (const float*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param out (const int*)
 * @param mode (UpsampleMode)
 * @param ac (bool)
 * @param g (const float*)
 * @return (float)
 */
static float loss_at(const float* xd, const int* shape, int ndim, const int* out, UpsampleMode mode,
                     bool ac, const float* g) {
    Tensor* x = tensor_from_data(xd, shape, ndim, &cpu);
    Tensor* y = x ? f_interpolate(x, out, ndim - 2, mode, ac) : NULL;
    float s   = NAN;
    if (y && tensor_ensure_executed(y) == 0) {
        const float* yd = tensor_data_ptr(y);
        s               = 0.0f;
        for (size_t i = 0; i < y->numel; i++)
            s += yd[i] * g[i];
    }
    tensor_free(x);
    return s;
}

/**
 * Backward of sum(interpolate(x) * g) on a grad-tracking input matches central differences
 * (the resize is linear in x, so the difference quotient is exact up to rounding).
 * @param shape (const int*)
 * @param ndim (int)
 * @param out (const int*)
 * @param mode (UpsampleMode)
 * @param ac (bool)
 * @return (int)
 */
static int grad_case(const int* shape, int ndim, const int* out, UpsampleMode mode, bool ac) {
    size_t n = 1, m = 1;
    for (int i = 0; i < ndim; i++)
        n *= (size_t)shape[i];
    for (int i = 0; i < 2; i++)
        m *= (size_t)shape[i];
    for (int i = 0; i < ndim - 2; i++)
        m *= (size_t)out[i];
    float* xd = malloc(n * sizeof(float));
    float* gd = malloc(m * sizeof(float));
    float* an = malloc(n * sizeof(float));
    if (!xd || !gd || !an) {
        free(xd);
        free(gd);
        free(an);
        return 0;
    }
    fill(xd, n, 7u);
    fill(gd, m, 11u);

    int gshape[5] = {shape[0], shape[1], out[0], out[1], ndim == 5 ? out[2] : 0};
    Tensor* x     = tensor_from_data(xd, shape, ndim, &cpu);
    Tensor* g     = tensor_from_data(gd, gshape, ndim, &cpu);
    tensor_set_requires_grad(x, true);
    Tensor* y    = f_interpolate(x, out, ndim - 2, mode, ac);
    Tensor* loss = y && y->numel == m ? tensor_sum(tensor_mul(y, g), -1, false) : NULL;
    int ok       = loss && tensor_ensure_executed(loss) == 0;
    if (ok) {
        cml_backward(loss, NULL, false, false);
        ok = x->grad && tensor_ensure_executed(x->grad) == 0 && x->grad->numel == n;
    }
    if (ok)
        memcpy(an, tensor_data_ptr(x->grad), n * sizeof(float));
    tensor_free(x);
    tensor_free(g);
    cml_reset_ir_context();

    for (size_t i = 0; ok && i < n; i++) {
        float keep = xd[i];
        xd[i]      = keep + 0.5f;
        float lp   = loss_at(xd, shape, ndim, out, mode, ac, gd);
        xd[i]      = keep - 0.5f;
        float lm   = loss_at(xd, shape, ndim, out, mode, ac, gd);
        xd[i]      = keep;
        float num  = lp - lm;
        ok         = fabsf(num - an[i]) <= 1e-4f * (1.0f + fabsf(num));
        cml_reset_ir_context();
    }
    free(xd);
    free(gd);
    free(an);
    return ok;
}

/** @brief Bilinear 4D (half-pixel and align_corners) gradients reach the input. */
static int test_bilinear_grad(void) {
    int shape[4] = {1, 2, 3, 4}, a[2] = {5, 7}, b[2] = {2, 9};
    return grad_case(shape, 4, a, UPSAMPLE_BILINEAR, false) &&
           grad_case(shape, 4, a, UPSAMPLE_BILINEAR, true) &&
           grad_case(shape, 4, b, UPSAMPLE_BILINEAR, false);
}

/** @brief Bicubic 4D gradients (clamped border taps accumulate). */
static int test_bicubic_grad(void) {
    int shape[4] = {1, 1, 3, 4}, out[2] = {5, 6};
    return grad_case(shape, 4, out, UPSAMPLE_BICUBIC, false) &&
           grad_case(shape, 4, out, UPSAMPLE_BICUBIC, true);
}

/** @brief Nearest 4D at integer (expand) and non-integer (gather) factors. */
static int test_nearest_grad(void) {
    int shape[4] = {2, 1, 3, 4}, up[2] = {6, 8}, odd[2] = {5, 6};
    return grad_case(shape, 4, up, UPSAMPLE_NEAREST, false) &&
           grad_case(shape, 4, odd, UPSAMPLE_NEAREST, false);
}

/** @brief Nearest 5D (U-Net 3D decoder) at integer and non-integer factors. */
static int test_nearest_5d_grad(void) {
    int shape[5] = {1, 2, 2, 2, 3}, up[3] = {4, 4, 6}, odd[3] = {3, 5, 4};
    return grad_case(shape, 5, up, UPSAMPLE_NEAREST, false) &&
           grad_case(shape, 5, odd, UPSAMPLE_NEAREST, false);
}

/** @brief Hand values: [0, 1] -> 4 bilinear half-pixel samples and 2x nearest via nn_upsample. */
static int test_upsample_values(void) {
    float v[2]        = {0.0f, 1.0f};
    int shape[4]      = {1, 1, 1, 2};
    int out[2]        = {1, 4};
    Tensor* x         = tensor_from_data(v, shape, 4, &cpu);
    Tensor* y         = x ? f_interpolate(x, out, 2, UPSAMPLE_BILINEAR, false) : NULL;
    Upsample* up      = nn_upsample(2.0f, NULL, 0, UPSAMPLE_NEAREST, false);
    Tensor* z         = up && x ? module_forward((Module*)up, x) : NULL;
    const float* w    = y && tensor_ensure_executed(y) == 0 ? tensor_data_ptr(y) : NULL;
    const float* u    = z && tensor_ensure_executed(z) == 0 ? tensor_data_ptr(z) : NULL;
    int ok            = w && u && z->shape[2] == 2 && z->shape[3] == 4;
    const float bl[4] = {0.0f, 0.25f, 0.75f, 1.0f}, nn[8] = {0, 0, 1, 1, 0, 0, 1, 1};
    for (int i = 0; ok && i < 4; i++)
        ok = fabsf(w[i] - bl[i]) < 1e-6f;
    for (int i = 0; ok && i < 8; i++)
        ok = u[i] == nn[i];
    module_free((Module*)up);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

/** @brief Runs the upsample gradient tests. */
int main(void) {
    cml_init();
    printf("Upsample gradient tests\n");
    TEST(bilinear_grad);
    TEST(bicubic_grad);
    TEST(nearest_grad);
    TEST(nearest_5d_grad);
    TEST(upsample_values);
    cml_cleanup();
    return TEST_SUMMARY();
}
