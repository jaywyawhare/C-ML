#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "ops/ir/autodiff.h"
#include "ops/uops.h"
#include "test_harness.h"

/**
 * dpenalty/dx where penalty(x) = sum((df/dx)^2) = 4*sum(x^2) → exactly 8x.
 * @return (int)
 */
static int test_quad_double_grad_exact(void) {
    const int n = 8;
    float xs[8];
    for (int i = 0; i < n; i++)
        xs[i] = 0.3f + 0.11f * i;

    cml_reset_ir_context();
    int sh[1] = {n};
    Tensor* x = f32_leaf(xs, sh, 1, true);

    Tensor* y       = uop_mul(x, x);
    ReduceParams rp = {0};
    Tensor* loss    = uop_sum(y, &rp);
    tensor_backward(loss, NULL, false, true);

    if (!x->grad) {
        cml_reset_ir_context();
        return 0;
    }
    if (!x->grad->requires_grad) {
        printf("\n    grad not differentiable after create_graph");
        cml_reset_ir_context();
        return 0;
    }

    Tensor* g   = x->grad;
    Tensor* gg  = uop_mul(g, g);
    Tensor* pen = uop_sum(gg, &rp);
    if (!pen->requires_grad) {
        printf("\n    requires_grad did not propagate into penalty");
        cml_reset_ir_context();
        return 0;
    }
    tensor_backward(pen, NULL, false, false);

    if (!x->grad || x->grad == g) {
        printf("\n    second backward published no new grad");
        cml_reset_ir_context();
        return 0;
    }
    tensor_ensure_executed(x->grad);
    float* got = (float*)tensor_data_ptr(x->grad);
    int ok     = 1;
    for (int i = 0; i < n; i++) {
        float want = 8.0f * xs[i];
        if (fabsf(got[i] - want) > 1e-4f * fmaxf(1.0f, fabsf(want))) {
            printf("\n    i=%d got %.5f want %.5f", i, got[i], want);
            ok = 0;
            break;
        }
    }
    cml_reset_ir_context();
    return ok;
}

/**
 * Penalty sum((d sum(y)/dx)^2); with ana set, differentiates it again and copies its x gradient.
 * @param x (Tensor*)
 * @param y (Tensor*) - built from x
 * @param ana (float*) - 6 elements, or NULL
 * @return (float) penalty (0 with ana set), or NAN on failure
 */
static float grad_penalty(Tensor* x, Tensor* y, float* ana) {
    ReduceParams rp = {0};
    Tensor* loss    = uop_sum(y, &rp);
    tensor_backward(loss, NULL, false, true);

    float v = NAN;
    if (x->grad && x->grad->requires_grad) {
        Tensor* gg  = uop_mul(x->grad, x->grad);
        Tensor* pen = uop_sum(gg, &rp);
        if (pen && ana) {
            tensor_backward(pen, NULL, false, false);
            if (x->grad) {
                tensor_ensure_executed(x->grad);
                memcpy(ana, tensor_data_ptr(x->grad), sizeof(float) * 6);
                v = 0.0f;
            }
        } else if (pen) {
            tensor_ensure_executed(pen);
            v = ((float*)tensor_data_ptr(pen))[0];
        }
    }
    cml_reset_ir_context();
    return v;
}

#define CHECK_PENALTY(xs, tol, penalty)                                                            \
    do {                                                                                           \
        float ana[6], *out = ana;                                                                  \
        if (isnan(penalty))                                                                        \
            return 0;                                                                              \
        out = NULL;                                                                                \
        for (int i = 0; i < 6; i++) {                                                              \
            float num;                                                                             \
            CENTRAL_DIFF(num, xs[i], 1e-3f, penalty);                                              \
            if (isnan(num) || !grad_close(i, num, ana[i], tol))                                    \
                return 0;                                                                          \
        }                                                                                          \
        return 1;                                                                                  \
    } while (0)

static float quad_penalty(const float* xs, float* ana) {
    cml_reset_ir_context();
    Tensor* x = f32_leaf(xs, (int[]){6}, 1, true);
    return grad_penalty(x, uop_mul(x, x), ana);
}

static int test_quad_double_grad_finite_diff(void) {
    float xs[6];
    for (int i = 0; i < 6; i++)
        xs[i] = 0.45f + 0.09f * i;
    CHECK_PENALTY(xs, 0.02f, quad_penalty(xs, out));
}

/**
 * Exercises double differentiation through the MATMUL/TRANSPOSE/ADD VJPs.
 * @param xs (const float*) - [2, 3]
 * @param ws (const float*) - [3, 2]
 * @param ana (float*) - gradient output, or NULL
 * @return (float)
 */
static float matmul_penalty(const float* xs, const float* ws, float* ana) {
    cml_reset_ir_context();
    Tensor* x = f32_leaf(xs, (int[]){2, 3}, 2, true);
    Tensor* w = f32_leaf(ws, (int[]){3, 2}, 2, true);
    Tensor* h = uop_matmul(x, w);
    return grad_penalty(x, uop_mul(h, h), ana);
}

static int test_matmul_double_grad_finite_diff(void) {
    float xs[6], ws[6];
    for (int i = 0; i < 6; i++) {
        xs[i] = 0.2f + 0.13f * i;
        ws[i] = 0.35f + 0.07f * i;
    }
    CHECK_PENALTY(xs, 0.03f, matmul_penalty(xs, ws, out));
}

/**
 * Double-differentiate a quick-gelu penalty through its composite VJP chain.
 * @param xs (const float*)
 * @param ana (float*) - gradient output, or NULL
 * @return (float)
 */
static float qgelu_penalty(const float* xs, float* ana) {
    cml_reset_ir_context();
    Tensor* x = f32_leaf(xs, (int[]){6}, 1, true);
    return grad_penalty(x, uop_quick_gelu(x), ana);
}

static int test_composite_vjp_double_grad(void) {
    float xs[6];
    for (int i = 0; i < 6; i++)
        xs[i] = -0.8f + 0.3f * i;
    CHECK_PENALTY(xs, 0.03f, qgelu_penalty(xs, out));
}

/**
 * Without create_graph the published grad must not be marked differentiable.
 * @return (int)
 */
static int test_no_create_graph_grad_inert(void) {
    const int n = 4;
    float xs[4] = {0.5f, 0.7f, 0.9f, 1.1f};

    cml_reset_ir_context();
    int sh[1] = {n};
    Tensor* x = f32_leaf(xs, sh, 1, true);

    Tensor* y       = uop_mul(x, x);
    ReduceParams rp = {0};
    Tensor* loss    = uop_sum(y, &rp);
    tensor_backward(loss, NULL, false, false);

    int ok = x->grad != NULL && !x->grad->requires_grad;
    if (!ok)
        printf("    grad missing or unexpectedly differentiable");
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    printf("double-backward (create_graph):\n");

    TEST(quad_double_grad_exact);
    TEST(quad_double_grad_finite_diff);
    TEST(matmul_double_grad_finite_diff);
    TEST(composite_vjp_double_grad);

    TEST(no_create_graph_grad_inert);
    return TEST_SUMMARY();
}
