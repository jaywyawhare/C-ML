#include <stdio.h>
#include <math.h>

#include "cml.h"
#include "autograd/custom_function.h"
#include "test_harness.h"
#include "test_require.h"

#define APPROX_EQ(a, b) (fabsf((a) - (b)) < 1e-3f)

static int g_square_saw_saved = 0;

static Tensor* square_forward(CMLAutogradContext* ctx, Tensor** inputs, int n_inputs,
                              void* user_data) {
    (void)user_data;
    REQUIRE(n_inputs == 1);
    Tensor* x   = inputs[0];
    Tensor* out = tensor_clone(x);
    REQUIRE(out != NULL);
    for (size_t i = 0; i < out->numel; i++) {
        float v = tensor_get_float(x, i);
        tensor_set_float(out, i, v * v);
    }
    cml_autograd_ctx_save(ctx, &x, 1);
    return out;
}

static void square_backward(CMLAutogradContext* ctx, Tensor* grad_output, Tensor** grad_inputs,
                            int n_inputs, void* user_data) {
    (void)user_data;
    REQUIRE(n_inputs == 1);
    int n_saved        = 0;
    Tensor** saved     = cml_autograd_ctx_saved(ctx, &n_saved);
    g_square_saw_saved = (saved && n_saved == 1);
    REQUIRE(g_square_saw_saved);
    Tensor* x  = saved[0];
    Tensor* gi = tensor_clone(grad_output);
    for (size_t i = 0; i < gi->numel; i++) {
        float g = tensor_get_float(grad_output, i);
        float v = tensor_get_float(x, i);
        tensor_set_float(gi, i, g * 2.0f * v);
    }
    grad_inputs[0] = gi;
}

static Tensor* muladd_forward(CMLAutogradContext* ctx, Tensor** inputs, int n_inputs,
                              void* user_data) {
    (void)user_data;
    REQUIRE(n_inputs == 2);
    Tensor* a   = inputs[0];
    Tensor* b   = inputs[1];
    Tensor* out = tensor_clone(a);
    REQUIRE(out != NULL);
    for (size_t i = 0; i < out->numel; i++) {
        float av = tensor_get_float(a, i);
        float bv = tensor_get_float(b, i);
        tensor_set_float(out, i, av * bv + av);
    }
    Tensor* saved[2] = {a, b};
    cml_autograd_ctx_save(ctx, saved, 2);
    return out;
}

static void muladd_backward(CMLAutogradContext* ctx, Tensor* grad_output, Tensor** grad_inputs,
                            int n_inputs, void* user_data) {
    (void)user_data;
    REQUIRE(n_inputs == 2);
    int n_saved    = 0;
    Tensor** saved = cml_autograd_ctx_saved(ctx, &n_saved);
    REQUIRE(saved && n_saved == 2);
    Tensor* a  = saved[0];
    Tensor* b  = saved[1];
    Tensor* da = tensor_clone(grad_output);
    Tensor* db = tensor_clone(grad_output);
    for (size_t i = 0; i < da->numel; i++) {
        float g  = tensor_get_float(grad_output, i);
        float av = tensor_get_float(a, i);
        float bv = tensor_get_float(b, i);
        tensor_set_float(da, i, g * (bv + 1.0f));
        tensor_set_float(db, i, g * av);
    }
    grad_inputs[0] = da;
    grad_inputs[1] = db;
}

static int test_custom_square_mixed(void) {
    float x_data[] = {1.0f, 2.0f, 3.0f};
    float w_data[] = {0.5f, 1.5f, 2.0f};
    Tensor* x      = cml_tensor_1d(x_data, 3);
    Tensor* w      = cml_tensor_1d(w_data, 3);
    REQUIRE(x && w);
    cml_set_requires_grad(x, true);
    cml_set_requires_grad(w, true);

    Tensor* inputs[] = {x};
    Tensor* y = cml_autograd_function_apply(square_forward, square_backward, inputs, 1, NULL);
    REQUIRE(y != NULL);

    Tensor* z    = cml_mul(y, w);
    Tensor* loss = cml_sum(z, 0, false);
    REQUIRE(loss != NULL);

    cml_backward(loss, NULL, false, false);

    REQUIRE(x->grad && w->grad);
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        ok &= APPROX_EQ(tensor_get_float(x->grad, i), w_data[i] * 2.0f * x_data[i]);
        ok &= APPROX_EQ(tensor_get_float(w->grad, i), x_data[i] * x_data[i]);
    }
    ok &= g_square_saw_saved;

    tensor_free(x);
    tensor_free(w);
    tensor_free(y);
    tensor_free(z);
    tensor_free(loss);
    return ok;
}

static int test_custom_square_finite_diff(void) {
    float x_data[] = {0.7f, -1.3f, 2.1f, 0.4f};
    const int n    = 4;
    Tensor* x      = cml_tensor_1d(x_data, n);
    REQUIRE(x);
    cml_set_requires_grad(x, true);

    Tensor* inputs[] = {x};
    Tensor* y    = cml_autograd_function_apply(square_forward, square_backward, inputs, 1, NULL);
    Tensor* loss = cml_sum(y, 0, false);
    cml_backward(loss, NULL, false, false);
    REQUIRE(x->grad);

    int ok        = 1;
    const float h = 1e-3f;
    for (int i = 0; i < n; i++) {
        float fp = 0.0f, fm = 0.0f;
        for (int k = 0; k < n; k++) {
            float xp = x_data[k] + (k == i ? h : 0.0f);
            float xm = x_data[k] - (k == i ? h : 0.0f);
            fp += xp * xp;
            fm += xm * xm;
        }
        float fd = (fp - fm) / (2.0f * h);
        ok &= APPROX_EQ(tensor_get_float(x->grad, i), fd);
    }

    tensor_free(x);
    tensor_free(y);
    tensor_free(loss);
    return ok;
}

static int test_custom_muladd(void) {
    float a_data[] = {2.0f, 3.0f};
    float b_data[] = {4.0f, 5.0f};
    Tensor* a      = cml_tensor_1d(a_data, 2);
    Tensor* b      = cml_tensor_1d(b_data, 2);
    REQUIRE(a && b);
    cml_set_requires_grad(a, true);
    cml_set_requires_grad(b, true);

    Tensor* inputs[] = {a, b};
    Tensor* out  = cml_autograd_function_apply(muladd_forward, muladd_backward, inputs, 2, NULL);
    Tensor* loss = cml_sum(out, 0, false);
    cml_backward(loss, NULL, false, false);

    REQUIRE(a->grad && b->grad);
    int ok = 1;
    for (int i = 0; i < 2; i++) {
        ok &= APPROX_EQ(tensor_get_float(a->grad, i), b_data[i] + 1.0f);
        ok &= APPROX_EQ(tensor_get_float(b->grad, i), a_data[i]);
    }

    tensor_free(a);
    tensor_free(b);
    tensor_free(out);
    tensor_free(loss);
    return ok;
}

/**
 * A custom op on a lazy intermediate passes its gradient through to the upstream parameter,
 * also when the intermediate feeds another path, and freeing an unused output is safe.
 * @return int - 1 on pass
 */
static int test_custom_upstream_grad(void) {
    float w_data[] = {0.5f, -1.0f, 2.0f};
    float a_data[] = {2.0f, 3.0f, -1.0f};
    Tensor* w      = cml_tensor_1d(w_data, 3);
    Tensor* a      = cml_tensor_1d(a_data, 3);
    REQUIRE(w && a);
    cml_set_requires_grad(w, true);
    Tensor* x        = cml_mul(w, a);
    Tensor* inputs[] = {x};
    Tensor* y    = cml_autograd_function_apply(square_forward, square_backward, inputs, 1, NULL);
    Tensor* dead = cml_autograd_function_apply(square_forward, square_backward, inputs, 1, NULL);
    tensor_free(dead);
    Tensor* sy   = cml_sum(y, 0, false);
    Tensor* sx   = cml_sum(x, 0, false);
    Tensor* loss = cml_add(sy, sx);
    cml_backward(loss, NULL, false, false);
    int ok = w->grad != NULL;
    for (int i = 0; ok && i < 3; i++) {
        float xv = w_data[i] * a_data[i];
        ok &= APPROX_EQ(tensor_get_float(w->grad, i), (2.0f * xv + 1.0f) * a_data[i]);
    }
    tensor_free(loss);
    tensor_free(sx);
    tensor_free(sy);
    tensor_free(y);
    tensor_free(x);
    tensor_free(a);
    tensor_free(w);
    return ok;
}

/**
 * A custom node recorded without a backward belongs to its graph: resetting the graph releases
 * the references it held, so nothing outlives the graph.
 * @return int - 1 on pass
 */
static int test_custom_node_owned_by_graph(void) {
    float x_data[] = {1.0f, -2.0f};
    Tensor* x      = cml_tensor_1d(x_data, 2);
    REQUIRE(x);
    cml_set_requires_grad(x, true);
    int base_refs    = x->ref_count;
    int base_pins    = x->external_refs;
    Tensor* inputs[] = {x};
    Tensor* y = cml_autograd_function_apply(square_forward, square_backward, inputs, 1, NULL);
    REQUIRE(y);
    int ok = x->ref_count > base_refs && x->external_refs > base_pins;
    tensor_free(y);
    cml_reset_ir_context();
    ok &= x->ref_count == base_refs && x->external_refs == base_pins;
    tensor_free(x);
    return ok;
}

int main(void) {
    printf("Custom Autograd Function Tests\n");
    cml_init();

    TEST(custom_square_mixed);
    TEST(custom_square_finite_diff);
    TEST(custom_muladd);
    TEST(custom_upstream_grad);
    TEST(custom_node_owned_by_graph);

    cml_autograd_custom_reset();
    return TEST_SUMMARY();
}
