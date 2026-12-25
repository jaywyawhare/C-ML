#include <stdio.h>
#include <string.h>
#include <math.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "tensor/realize.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/execution.h"
#include "autograd/autograd.h"
#include "optim.h"
#include "nn.h"
#include "test_harness.h"

#define RETIRE_BOUND 256

/**
 * Number of nodes linked into @p ir.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int node_count(CMLGraph_t ir) {
    int n = 0;
    for (struct IRNode* p = ir->head; p; p = p->next)
        n++;
    return n;
}

/**
 * Whether the first four floats of @p t match @p ref.
 * @param t (Tensor*)
 * @param ref (const float*)
 * @return (bool)
 */
static bool matches(Tensor* t, const float* ref) {
    const float* d = t ? (const float*)tensor_data_ptr(t) : NULL;
    if (!d)
        return false;
    for (int i = 0; i < 4; i++)
        if (fabsf(d[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i])))
            return false;
    return true;
}

/**
 * Run @p iters steps of s = s * 0.5 + x without resetting the graph, realizing every step.
 * @param s (Tensor**)
 * @param x (Tensor*)
 * @param half (Tensor*)
 * @param ref (float*)
 * @param xs (const float*)
 * @param iters (int)
 * @param max_nodes (int*)
 * @return (bool)
 */
static bool run_steps(Tensor** s, Tensor* x, Tensor* half, float* ref, const float* xs, int iters,
                      int* max_nodes) {
    CMLGraph_t ir = cml_ir_get_or_create_context();
    bool ok       = true;
    for (int it = 0; it < iters; it++) {
        *s = cml_add(cml_mul(*s, half), x);
        for (int i = 0; i < 4; i++)
            ref[i] = ref[i] * 0.5f + xs[i];
        ok &= matches(*s, ref);
        int n = node_count(ir);
        if (n > *max_nodes)
            *max_nodes = n;
    }
    return ok;
}

/**
 * A stateful no-grad loop stays bounded and exact, and a later gradient through it is correct.
 * @return (void)
 */
static void test_retire_loop_and_grad(void) {
    printf("Test: no-reset loop retires executed nodes\n");
    cml_reset_ir_context();
    CMLGraph_t ir   = cml_ir_get_or_create_context();
    float xs[4]     = {1.0f, -2.0f, 3.0f, 0.5f};
    float halves[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    float ref[4];
    memcpy(ref, xs, sizeof ref);
    Tensor* x    = cml_tensor_1d(xs, 4);
    Tensor* half = cml_tensor_1d(halves, 4);

    Tensor* s = cml_add(cml_mul(x, half), x);
    for (int i = 0; i < 4; i++)
        ref[i] = ref[i] * 0.5f + xs[i];
    bool ok_first = matches(s, ref);
    Tensor* first = s;
    float first_ref[4];
    memcpy(first_ref, ref, sizeof first_ref);

    int max_nodes = 0;
    bool ok_loop  = run_steps(&s, x, half, ref, xs, 400, &max_nodes);
    printf("    peak nodes over 400 steps: %d\n", max_nodes);
    CHECK("loop values exact", ok_first && ok_loop);
    CHECK("graph stays bounded without a reset", max_nodes <= RETIRE_BOUND);
    CHECK("same graph context throughout", ir == cml_ir_get_or_create_context());
    CHECK("first step was retired", first->ir_node == NULL);
    CHECK("retired output keeps its data", matches(first, first_ref));

    float w[4] = {0.5f, -1.0f, 2.0f, 0.25f};
    Tensor* W  = cml_tensor_1d(w, 4);
    cml_set_requires_grad(W, true);
    Tensor* loss     = cml_sum(cml_mul(cml_mul(W, s), W), -1, false);
    float want_loss  = 0.0f;
    float want_g[4]  = {0};
    const float* got = (const float*)tensor_data_ptr(loss);
    for (int i = 0; i < 4; i++) {
        want_loss += w[i] * w[i] * ref[i];
        want_g[i] = 2.0f * w[i] * ref[i];
    }
    CHECK("loss through retired state", got && fabsf(got[0] - want_loss) < 1e-3f);
    tensor_backward(loss, NULL, false, false);
    CHECK("gradient through retired state", W->grad && matches(W->grad, want_g));

    max_nodes     = 0;
    bool ok_after = run_steps(&s, x, half, ref, xs, 200, &max_nodes);
    printf("    peak nodes over 200 steps after backward: %d\n", max_nodes);
    CHECK("loop values exact after backward", ok_after);
    CHECK("graph stays bounded after backward", max_nodes <= RETIRE_BOUND);

    float kept_ref[4];
    memcpy(kept_ref, ref, sizeof kept_ref);
    Tensor* kept = s;
    CHECK("realize detaches a graph-owned value", tensor_realize(kept) == 0 && !kept->ir_context);
    cml_reset_ir_context();
    CHECK("realized value survives the reset", matches(kept, kept_ref));
    tensor_free(kept);
    tensor_free(x);
    tensor_free(half);
    tensor_free(W);
}

/**
 * A pinned graph keeps its nodes through later sweeps and re-executes on new input data.
 * @return (void)
 */
static void test_pinned_graph_reexecutes(void) {
    printf("Test: pinned graph keeps its nodes and re-executes\n");
    cml_reset_ir_context();
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_set_retain_executed(ir, true);
    float xa[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float xb[4] = {-1.0f, 0.5f, 10.0f, -7.0f};
    float on[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    Tensor* X   = cml_tensor_1d(xa, 4);
    Tensor* one = cml_tensor_1d(on, 4);
    Tensor* y   = X;
    for (int i = 0; i < 80; i++)
        y = cml_add(y, one);
    float ya[4], yb[4];
    for (int i = 0; i < 4; i++) {
        ya[i] = xa[i] + 80.0f;
        yb[i] = xb[i] + 80.0f;
    }
    CHECK("pinned graph value", matches(y, ya));
    int n1 = node_count(ir);

    for (int i = 0; i < 100; i++)
        tensor_data_ptr(cml_mul(X, one));
    int n2 = node_count(ir);
    printf("    nodes %d -> %d\n", n1, n2);
    CHECK("pinned graph keeps every node", n2 >= n1 && y->ir_node != NULL);

    memcpy(X->data, xb, sizeof xb);
    cml_ir_reexecute(ir);
    CHECK("pinned graph re-executes on new input", matches(y, yb));
    cml_reset_ir_context();
    tensor_free(X);
    tensor_free(one);

    ir         = cml_ir_get_or_create_context();
    Tensor* fa = cml_tensor_1d(xa, 4);
    Tensor* fb = cml_tensor_1d(on, 4);
    tensor_data_ptr(cml_add(fa, fb));
    CHECK("fresh graph is not pinned", !ir->retain_executed);
    cml_ir_clear_executed(ir);
    CHECK("cml_ir_clear_executed pins the graph", ir->retain_executed);
    cml_reset_ir_context();
    tensor_free(fa);
    tensor_free(fb);
}

/**
 * Check that backward without retain_graph consumes the graph and retain_graph allows accumulation.
 * @return (void)
 */
static void test_backward_consumes_graph(void) {
    printf("Test: non-retaining backward consumes its graph\n");
    cml_reset_ir_context();
    float w[4]  = {0.5f, -1.0f, 2.0f, 0.25f};
    float xv[4] = {1.0f, 3.0f, -2.0f, 4.0f};
    float g1[4], g2[4];
    for (int i = 0; i < 4; i++) {
        g1[i] = 2.0f * w[i] * xv[i];
        g2[i] = 2.0f * g1[i];
    }
    Tensor* W = cml_tensor_1d(w, 4);
    Tensor* X = cml_tensor_1d(xv, 4);
    cml_set_requires_grad(W, true);

    Tensor* loss = cml_sum(cml_mul(cml_mul(W, W), X), -1, false);
    CHECK("first retained backward", tensor_backward_ex(loss, NULL, true, false) == 0);
    CHECK("second retained backward", tensor_backward_ex(loss, NULL, false, false) == 0);
    CHECK("retained passes accumulate", W->grad && matches(W->grad, g2));
    CHECK("third pass through a consumed graph fails",
          tensor_backward_ex(loss, NULL, false, false) != 0);
    CHECK("failed pass leaves the gradient alone", W->grad && matches(W->grad, g2));
    cml_reset_ir_context();
    tensor_free(W);
    tensor_free(X);

    W = cml_tensor_1d(w, 4);
    X = cml_tensor_1d(xv, 4);
    cml_set_requires_grad(W, true);
    Tensor* sq   = cml_mul(W, W);
    Tensor* kept = cml_mul(sq, X);
    tensor_retain_grad(kept);
    loss = cml_sum(kept, -1, false);
    CHECK("backward", tensor_backward_ex(loss, NULL, false, false) == 0);
    CHECK("leaf gradient", W->grad && matches(W->grad, g1));
    CHECK("non-leaf gradient dropped", sq->grad == NULL);
    CHECK("retain_grad keeps a non-leaf gradient", kept->grad != NULL);
    cml_reset_ir_context();
    tensor_free(W);
    tensor_free(X);
}

/**
 * A training loop that never resets the graph keeps its node lists bounded and still learns.
 * @return (void)
 */
static void test_training_loop_bounded(void) {
    printf("Test: no-reset training loop stays bounded\n");
    cml_reset_ir_context();
    CMLGraph_t ir  = cml_ir_get_or_create_context();
    Module* model  = (Module*)cml_nn_linear(8, 8, DTYPE_FLOAT32, DEVICE_CPU, true);
    Optimizer* opt = optim_sgd_for_model(model, 0.05f, 0.0f, 0.0f);
    float xd[4 * 8];
    for (int i = 0; i < 4 * 8; i++)
        xd[i] = (float)(i % 7) * 0.1f - 0.3f;
    int shape[2]   = {4, 8};
    int max_nodes  = 0;
    int max_detach = 0;
    float first = 0.0f, last = 0.0f;
    for (int it = 0; it < 600; it++) {
        optimizer_zero_grad(opt);
        Tensor* x  = cml_tensor(xd, shape, 2, NULL);
        Tensor* y  = module_forward(model, x);
        Tensor* sq = cml_mul(y, y);
        Tensor* l  = cml_mean(sq, -1, false);
        tensor_backward(l, NULL, false, false);
        optimizer_step(opt);
        last = tensor_get_float(l, 0);
        if (it == 0)
            first = last;
        tensor_free(l);
        tensor_free(sq);
        tensor_free(y);
        tensor_free(x);
        if (node_count(ir) > max_nodes)
            max_nodes = node_count(ir);
        if (ir->detached_count > max_detach)
            max_detach = ir->detached_count;
    }
    printf("    peak nodes %d, peak adopted outputs %d, loss %.5f -> %.5f\n", max_nodes, max_detach,
           first, last);
    CHECK("nodes stay bounded", max_nodes <= RETIRE_BOUND);
    CHECK("adopted outputs stay bounded", max_detach <= 64);
    CHECK("loss decreases", last < first);
    optimizer_free(opt);
    module_free(model);
    cml_reset_ir_context();
}

/**
 * Forward passes under a tape that never runs backward leave no intermediates behind.
 * @return (void)
 */
static void test_grad_forward_bounded(void) {
    printf("Test: forward passes without a backward stay bounded\n");
    cml_reset_ir_context();
    CMLGraph_t ir = cml_ir_get_or_create_context();
    Module* model = (Module*)cml_nn_avgpool2d(2, 2, 0, false, true);
    int shape[]   = {2, 3, 8, 8};
    int max_nodes = 0;
    for (int it = 0; it < 100; it++) {
        Tensor* x        = tensor_ones(shape, 4, NULL);
        x->requires_grad = true;
        Tensor* y        = module_forward_result(model, x);
        tensor_ensure_executed(y);
        tensor_free(y);
        tensor_free(x);
        if (node_count(ir) > max_nodes)
            max_nodes = node_count(ir);
    }
    printf("    peak nodes %d\n", max_nodes);
    CHECK("untrained forwards stay bounded", max_nodes <= RETIRE_BOUND);
    module_free(model);
    cml_reset_ir_context();
}

/**
 * A short graph over large tensors gives up the previous pass before the next one runs.
 * @return (void)
 */
static void test_large_results_retire(void) {
    cml_reset_ir_context();
    CMLGraph_t ir = cml_ir_get_or_create_context();
    int shape[]   = {5 << 20};
    Tensor* x     = tensor_ones(shape, 1, NULL);
    tensor_ensure_executed(x);
    size_t worst = 0;
    for (int it = 0; it < 6; it++) {
        Tensor* s = uop_cumsum(x, 0);
        Tensor* y = uop_cumsum(s, 0);
        tensor_ensure_executed(y);
        size_t held = 0;
        for (struct IRNode* p = ir->head; p; p = p->next)
            if (p->output && p->output != x && p->output->data)
                held += p->output->numel * sizeof(float);
        worst = held > worst ? held : worst;
        tensor_free(s);
        tensor_free(y);
    }
    printf("    peak bytes held %zu\n", worst);
    CHECK("at most two passes of results are held", worst <= 4 * (size_t)shape[0] * sizeof(float));
    tensor_free(x);
    cml_reset_ir_context();
}

/**
 * A loop that never frees its results trips the one-time growth warning.
 * @return (void)
 */
static void test_unfreed_results_warn(void) {
    cml_reset_ir_context();
    float d[2]  = {1.0f, 2.0f};
    int shape[] = {2};
    Tensor* x   = cml_tensor(d, shape, 1, NULL);
    tensor_ensure_executed(x);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    bool before   = ir->growth_warned;
    Tensor* y     = x;
    for (int i = 0; i < (1 << 16) + 512; i++) {
        y = cml_add(y, x);
        tensor_ensure_executed(y);
    }
    CHECK("no warning before growth", !before);
    CHECK("unfreed results trigger the growth warning", ir->growth_warned);
    cml_reset_ir_context();
    tensor_free(x);
}

int main(void) {
    cml_init();
    printf("=== IR executed-node retirement ===\n");
    test_retire_loop_and_grad();
    test_pinned_graph_reexecutes();
    test_backward_consumes_graph();
    test_training_loop_bounded();
    test_grad_forward_bounded();
    test_large_results_retire();
    test_unfreed_results_warn();
    return TEST_SUMMARY();
}
