#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "cml.h"
#include "optim/kernels.h"
#include "ops/uops.h"
#include "ops/simd_math.h"
#include "test_harness.h"

static uint32_t s_rng = 0x2545f491u;

/**
 * n uniform values in [lo, hi].
 * @param n (size_t)
 * @param lo (float)
 * @param hi (float)
 * @return (float*) malloc'd
 */
static float* random_data(size_t n, float lo, float hi) {
    float* d = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        d[i] = randf(lo, hi);
    return d;
}

/**
 * Relative error of a grouped 3x3 convolution's weight gradient against a float64 loop.
 * @param n (int)
 * @param groups (int)
 * @param ci (int) - input channels per group
 * @param co (int) - output channels per group
 * @param h (int)
 * @param w (int)
 * @param pad (int)
 * @return (double)
 */
static double weight_grad_error(int n, int groups, int ci, int co, int h, int w, int pad) {
    int oh = h + 2 * pad - 2, ow = w + 2 * pad - 2;
    int xs[4] = {n, groups * ci, h, w}, ws[4] = {groups * co, ci, 3, 3};
    int ys[4] = {n, groups * co, oh, ow};
    size_t nx = (size_t)n * groups * ci * h * w, nw = (size_t)groups * co * ci * 9;
    size_t ny = (size_t)n * groups * co * oh * ow;
    float *xd = random_data(nx, -1, 2), *wd = random_data(nw, -1, 1), *cd = random_data(ny, -1, 1);
    Tensor* x  = tensor_from_data(xd, xs, 4, &cpu_f32);
    Tensor* wt = tensor_from_data(wd, ws, 4, &cpu_f32);
    Tensor* c  = tensor_from_data(cd, ys, 4, &cpu_f32);
    cml_set_requires_grad(wt, true);
    int stride[2] = {1, 1}, padding[2] = {pad, pad}, dilation[2] = {1, 1};
    Conv2DParams p = {.stride = stride, .padding = padding, .dilation = dilation, .groups = groups};
    Tensor* y      = uop_conv2d(x, wt, NULL, &p);
    ReduceParams all = {0};
    tensor_backward(uop_sum(uop_mul(y, c), &all), NULL, false, false);
    Tensor* g  = tensor_get_grad(wt);
    double err = g && tensor_ensure_executed(g) == 0 ? 0.0 : INFINITY, scale = 0.0;
    for (int o = 0; g && o < groups * co; o++)
        for (int i = 0; i < ci; i++)
            for (int k = 0; k < 9; k++) {
                double sum = 0.0;
                for (int b = 0; b < n; b++)
                    for (int r = 0; r < oh; r++)
                        for (int q = 0; q < ow; q++) {
                            int yy = r + k / 3 - pad, xx = q + k % 3 - pad;
                            if (yy < 0 || yy >= h || xx < 0 || xx >= w)
                                continue;
                            sum += (double)cd[((b * groups * co + o) * oh + r) * ow + q] *
                                   xd[((b * groups * ci + o / co * ci + i) * h + yy) * w + xx];
                        }
                double d = fabs(sum - tensor_get_float(g, (size_t)((o * ci + i) * 9 + k)));
                err      = d > err ? d : err;
                scale    = fabs(sum) > scale ? fabs(sum) : scale;
            }
    tensor_free(x);
    tensor_free(wt);
    tensor_free(c);
    cml_reset_ir_context();
    free(xd);
    free(wd);
    free(cd);
    return err / scale;
}

static int test_conv_weight_grad(void) {
    static const int shapes[][7] = {{2, 1, 16, 16, 16, 16, 1}, {3, 1, 9, 19, 17, 23, 1},
                                    {2, 2, 8, 12, 14, 35, 0},  {1, 1, 24, 8, 30, 11, 2},
                                    {2, 1, 3, 16, 12, 12, 1},  {5, 1, 8, 33, 13, 40, 0}};
    int ok                       = 1;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        const int* s = shapes[i];
        double err   = weight_grad_error(s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
        if (!(err < 2e-5)) {
            printf("    shape %zu: relative error %g\n", i, err);
            ok = 0;
        }
    }
    return ok;
}

/**
 * simd_pow_f32 has the bits of powf for squares and cubes, special values included.
 * @return (int)
 */
static int test_small_powers_match_powf(void) {
    static const float special[] = {0.0f,     -0.0f,    INFINITY,  -INFINITY, NAN,
                                    FLT_MAX,  -FLT_MAX, FLT_MIN,   0x1p-63f,  0x1.003p-63f,
                                    0x1p-42f, 1e-30f,   0x1p-149f, -1.0f,     0x1.001p+0f};
    enum { N = 1 << 16, SPECIAL = sizeof(special) / sizeof(special[0]) };
    float *a = malloc(N * sizeof(float)), *b = malloc(N * sizeof(float)),
          *y = malloc(N * sizeof(float));
    int ok   = 1;
    for (int e = 2; e <= 3; e++) {
        for (int i = 0; i < N; i++) {
            a[i] = i % 97 ? ldexpf(randf(-2, 2), i % 60 - 30) : special[i / 97 % SPECIAL];
            b[i] = (float)e;
        }
        simd_pow_f32(a, b, y, N);
        for (int i = 0; ok && i < N; i++) {
            float want = powf(a[i], b[i]);
            ok         = memcmp(&want, &y[i], sizeof(want)) == 0;
        }
    }
    free(a);
    free(b);
    free(y);
    return ok;
}

/**
 * Adam and AdamW on a parameter large enough for the thread pool match the scalar rule exactly.
 * @return (int)
 */
static int test_large_parameter_step(void) {
    enum { N = 200003 };
    int shape[1] = {N}, ok = 1;
    for (int decoupled = 0; decoupled < 2; decoupled++) {
        Tensor* t = tensor_empty(shape, 1, &cpu_f32);
        Tensor* g = tensor_empty(shape, 1, &cpu_f32);
        float *p = tensor_data_ptr(t), *gd = tensor_data_ptr(g);
        float *want = malloc(N * sizeof(float)), *m = calloc(N, sizeof(float)),
              *v = calloc(N, sizeof(float));
        for (int i = 0; i < N; i++) {
            want[i] = p[i] = randf(-1, 1);
            gd[i]          = randf(-1, 1);
        }
        t->requires_grad = true;
        t->grad          = g;
        Parameter param  = {.tensor = t, .requires_grad = true};
        Parameter* list  = &param;
        Optimizer* opt   = decoupled ? cml_optim_adamw(&list, 1, 0.01f, 0.1f, 0.9f, 0.999f, 1e-8f)
                                     : cml_optim_adam(&list, 1, 0.01f, 0.1f, 0.9f, 0.999f, 1e-8f);
        for (int s = 1; s <= 2; s++) {
            float bc1 = optim_bias_correction(0.9f, s), bc2 = optim_bias_correction(0.999f, s);
            for (int i = 0; i < N; i++)
                want[i] = decoupled
                              ? optim_adamw_apply(want[i],
                                                  optim_adamw_delta(gd[i], &m[i], &v[i], NULL, 0.9f,
                                                                    0.999f, 1e-8f, 0.01f, bc1, bc2),
                                                  0.01f, 0.1f)
                              : optim_adam_update(want[i], gd[i], &m[i], &v[i], NULL, 0.9f, 0.999f,
                                                  1e-8f, 0.1f, optim_adam_lr_t(0.01f, bc1, bc2));
            optimizer_step(opt);
        }
        ok &= memcmp(want, t->data, N * sizeof(float)) == 0;
        optimizer_free(opt);
        t->grad = NULL;
        tensor_free(g);
        tensor_free(t);
        free(want);
        free(m);
        free(v);
    }
    return ok;
}

/**
 * A one-deep 3-D convolution padded in depth keeps its padded slices at zero.
 * @return (int)
 */
static int test_conv3d_depth_padding(void) {
    int xs[] = {1, 16, 1, 16, 16}, ws[] = {16, 16, 1, 3, 3};
    Conv3DParams p = {.stride = {1, 1, 1}, .padding = {1, 1, 1}, .dilation = {1, 1, 1}};
    Tensor *x = tensor_ones(xs, 5, NULL), *w = tensor_ones(ws, 5, NULL);
    Tensor* y = uop_conv3d(x, w, NULL, &p);
    int ok    = y && tensor_ensure_executed(y) == 0 && tensor_get_float(y, 0) == 0.0f &&
             tensor_get_float(y, 16 * 16 + 17) == 144.0f;
    tensor_free(y);
    tensor_free(x);
    tensor_free(w);
    return ok;
}

int main(void) {
    setenv("WINO", "1", 1);
    cml_init();
    printf("=== training kernels ===\n");
    TEST(conv_weight_grad);
    TEST(conv3d_depth_padding);
    TEST(small_powers_match_powf);
    TEST(large_parameter_step);
    cml_cleanup();
    return TEST_SUMMARY();
}
