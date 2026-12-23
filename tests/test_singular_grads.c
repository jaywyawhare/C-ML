#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "ops/uops.h"
#include "test_harness.h"

/**
 * Build a 1-D float tensor of n values that requires gradients.
 * @param v (const float*)
 * @param n (int)
 * @return (Tensor*)
 */
static Tensor* leaf(const float* v, int n) {
    TensorConfig c = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_from_data(v, &n, 1, &c);
    if (t)
        t->requires_grad = true;
    return t;
}

/**
 * Exact element-wise comparison (NaN matches NaN), printing the first mismatch.
 * @param what (const char*)
 * @param t (Tensor*)
 * @param want (const float*)
 * @param n (int)
 * @return (int)
 */
static int same(const char* what, Tensor* t, const float* want, int n) {
    if (!t)
        return 0;
    tensor_ensure_executed(t);
    for (int i = 0; i < n; i++) {
        float got = tensor_get_float(t, i);
        if (!(fabsf(got - want[i]) <= 1e-5f || got == want[i] || (isnan(got) && isnan(want[i])))) {
            printf("(%s[%d] = %g, want %g) ", what, i, got, want[i]);
            return 0;
        }
    }
    return 1;
}

/**
 * Backpropagate the sum of y, or of y times w when w is given.
 * @param y (Tensor*)
 * @param w (Tensor*)
 * @return (void)
 */
static void backward_sum(Tensor* y, Tensor* w) {
    ReduceParams rp = {0};
    Tensor* s       = uop_sum(w ? uop_mul(y, w) : y, &rp);
    tensor_ensure_executed(s);
    cml_backward(s, NULL, false, false);
}

static int test_where_selects(void) {
    float cv[6] = {1, 0, NAN, -0.0f, -2, 0.5f};
    float av[6] = {1, INFINITY, 3, NAN, 5, 6}, bv[6] = {-INFINITY, -2, NAN, -4, -5, -6};
    float want[6] = {1, -2, 3, -4, 5, 6}, da[6] = {1, 0, 1, 0, 1, 1}, db[6] = {0, 1, 0, 1, 0, 0};
    Tensor *c = leaf(cv, 6), *a = leaf(av, 6), *b = leaf(bv, 6);
    c->requires_grad = false;
    WhereParams wp   = {.cond = c, .a = a, .b = b};
    Tensor* w        = uop_where(&wp);
    int ok           = same("where", w, want, 6);
    backward_sum(w, NULL);
    ok = ok && same("da", a->grad, da, 6) && same("db", b->grad, db, 6);
    tensor_free(c);
    tensor_free(a);
    tensor_free(b);
    cml_reset_ir_context();
    return ok;
}

static int test_masked_fill_nonunit_mask(void) {
    float av[4] = {1, 2, 3, 4}, mv[4] = {0, 2, -1, 0}, want[4] = {1, 9, 9, 4};
    float da[4] = {1, 0, 0, 1};
    Tensor *a = leaf(av, 4), *m = leaf(mv, 4);
    m->requires_grad = false;
    Tensor* y        = uop_masked_fill(a, m, 9.0f);
    int ok           = same("fill", y, want, 4);
    backward_sum(y, NULL);
    ok = ok && same("da", a->grad, da, 4);
    tensor_free(a);
    tensor_free(m);
    cml_reset_ir_context();
    return ok;
}

static int test_pow_at_zero(void) {
    float av[4] = {0, 0, 2, 0}, bv[4] = {2, 0, 3, 1};
    float da[4] = {0, 0, 12, 1}, db[4] = {0, 0, 8 * 0.69314718f, 0};
    Tensor *a = leaf(av, 4), *b = leaf(bv, 4);
    backward_sum(uop_pow(a, b), NULL);
    int ok = same("da", a->grad, da, 4) && same("db", b->grad, db, 4);
    tensor_free(a);
    tensor_free(b);
    cml_reset_ir_context();
    return ok;
}

/**
 * Gradient of prod over all of v against the expected values.
 * @param v (const float*)
 * @param want (const float*)
 * @return (int)
 */
static int prod_case(const float* v, const float* want) {
    Tensor* a       = leaf(v, 4);
    ReduceParams rp = {0};
    backward_sum(uop_prod(a, &rp), NULL);
    int ok = same("da", a->grad, want, 4);
    tensor_free(a);
    cml_reset_ir_context();
    return ok;
}

static int test_prod_with_zeros(void) {
    return prod_case((float[]){2, 3, 4, 5}, (float[]){60, 40, 30, 24}) &&
           prod_case((float[]){2, 0, 4, 5}, (float[]){0, 40, 0, 0}) &&
           prod_case((float[]){2, 0, 4, 0}, (float[]){0, 0, 0, 0});
}

/**
 * Gradient of a weighted cumprod against the direct O(n^3) definition.
 * @param v (const float*)
 * @return (int)
 */
static int cumprod_case(const float* v) {
    const float wv[5] = {1, 2, 3, 4, 5};
    float want[5]     = {0};
    for (int i = 0; i < 5; i++)
        for (int j = i; j < 5; j++) {
            float p = wv[j];
            for (int k = 0; k <= j; k++)
                if (k != i)
                    p *= v[k];
            want[i] += p;
        }
    Tensor *a = leaf(v, 5), *w = leaf(wv, 5);
    w->requires_grad = false;
    backward_sum(uop_cumprod(a, 0), w);
    int ok = same("da", a->grad, want, 5);
    tensor_free(a);
    tensor_free(w);
    cml_reset_ir_context();
    return ok;
}

static int test_cumprod_with_zeros(void) {
    return cumprod_case((float[]){2, 3, -1, 2, 1}) && cumprod_case((float[]){2, 0, 3, 2, 1}) &&
           cumprod_case((float[]){0, 3, 2, 0, 1}) && cumprod_case((float[]){1, 2, 3, 2, 0});
}

static int test_reduce_ties_split(void) {
    float v[4] = {3, 1, 3, 3}, hi[4] = {1 / 3.0f, 0, 1 / 3.0f, 1 / 3.0f}, lo[4] = {0, 1, 0, 0};
    ReduceParams rp = {0};
    Tensor* a       = leaf(v, 4);
    backward_sum(uop_max_reduce(a, &rp), NULL);
    int ok = same("max", a->grad, hi, 4);
    tensor_free(a);
    cml_reset_ir_context();
    a = leaf(v, 4);
    backward_sum(uop_min_reduce(a, &rp), NULL);
    ok = ok && same("min", a->grad, lo, 4);
    tensor_free(a);
    cml_reset_ir_context();
    return ok;
}

static int test_relu_at_zero(void) {
    float v[3] = {-1, 0, 2}, want[3] = {0, 0, 1};
    Tensor* a = leaf(v, 3);
    backward_sum(uop_relu(a), NULL);
    int ok = same("da", a->grad, want, 3);
    tensor_free(a);
    cml_reset_ir_context();
    return ok;
}

enum { POOL_N = 6, POOL_NUMEL = POOL_N * POOL_N };

/**
 * Weighted sum of three chained 5x5 stride-1 max-pools of x (the YOLO SPPF chain).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* pool_chain(Tensor* x) {
    Pool2DParams pp = {
        .kernel_size = {5, 5}, .stride = {1, 1}, .padding = {2, 2}, .dilation = {1, 1}};
    Tensor* w = uop_reshape_to(
        uop_arange_op(1.0f, POOL_NUMEL + 1.0f, 1.0f, DTYPE_FLOAT32, DEVICE_CPU), x->shape, 4);
    Tensor* s = x;
    Tensor* y = x;
    for (int i = 0; i < 3; i++) {
        y = uop_maxpool2d(y, &pp);
        s = uop_add(s, y);
    }
    ReduceParams rp = {0};
    return uop_sum(uop_mul(s, w), &rp);
}

/**
 * Evaluate the pool chain on v; when grad is given, also copy out d/dv.
 * @param v (const float*)
 * @param grad (float*)
 * @return (float)
 */
static float pool_chain_eval(const float* v, float* grad) {
    int sh[4]      = {1, 1, POOL_N, POOL_N};
    TensorConfig c = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* x        = tensor_from_data(v, sh, 4, &c);
    x->requires_grad = grad != NULL;
    Tensor* s        = pool_chain(x);
    tensor_ensure_executed(s);
    float out = tensor_get_float(s, 0);
    if (grad) {
        cml_backward(s, NULL, false, false);
        tensor_ensure_executed(x->grad);
        for (int i = 0; i < POOL_NUMEL; i++)
            grad[i] = tensor_get_float(x->grad, i);
    }
    tensor_free(x);
    cml_reset_ir_context();
    return out;
}

static int test_chained_maxpool_plateaus(void) {
    float v[POOL_NUMEL], g[POOL_NUMEL];
    for (int i = 0; i < POOL_NUMEL; i++)
        v[i] = (float)((i * 17) % 37);
    pool_chain_eval(v, g);
    for (int i = 0; i < POOL_NUMEL; i++) {
        float keep = v[i];
        v[i]       = keep + 0.25f;
        float up   = pool_chain_eval(v, NULL);
        v[i]       = keep - 0.25f;
        float down = pool_chain_eval(v, NULL);
        v[i]       = keep;
        float fd   = (up - down) / 0.5f;
        if (fabsf(fd - g[i]) > 1e-3f * (1.0f + fabsf(fd))) {
            printf("([%d] backprop %g, finite diff %g) ", i, g[i], fd);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    cml_init();
    printf("=== gradients at singular points ===\n");
    TEST(where_selects);
    TEST(masked_fill_nonunit_mask);
    TEST(pow_at_zero);
    TEST(prod_with_zeros);
    TEST(cumprod_with_zeros);
    TEST(reduce_ties_split);
    TEST(relu_at_zero);
    TEST(chained_maxpool_plateaus);
    printf("%d/%d passed\n", tests_passed, tests_run);
    cml_cleanup();
    return tests_passed == tests_run ? 0 : 1;
}
