#include <math.h>
#include <stdio.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "nn/layers/rnn.h"
#include "ops/uops.h"
#include "test_harness.h"

#define D 5

typedef struct {
    float* data;
    int len;
    int ndim;
} Leaf;

typedef Tensor* (*Builder)(Tensor** in);

static Tensor* b_softmax(Tensor** in) { return uop_softmax(in[0], -1); }
static Tensor* b_logsm(Tensor** in) { return uop_log_softmax_lastdim(in[0]); }
static Tensor* b_rnn(Tensor** in) { return uop_rnn_cell(in[0], in[1]); }
static Tensor* b_layernorm(Tensor** in) { return uop_layernorm(in[0], in[1], in[2], 1e-5f); }
static Tensor* b_rmsnorm(Tensor** in) { return uop_rmsnorm(in[0], in[1], 1e-5f); }
static Tensor* b_gru(Tensor** in) { return uop_gru_cell(in[0], in[1], in[2]); }
static Tensor* b_lstm(Tensor** in) { return uop_lstm_cell(in[0], in[1]); }

/**
 * CPU float32 tensor over a leaf: [len] when ndim is 1, else [1, len].
 * @param l (Leaf)
 * @return (Tensor*)
 */
static Tensor* leaf_tensor(Leaf l) {
    int s[] = {1, l.len};
    return cml_tensor(l.data, l.ndim == 1 ? s + 1 : s, l.ndim, &cpu_f32);
}

/**
 * Compare the in[0] gradient of sum(w .* op(in)), fused vs create_graph.
 * @param name (const char*)
 * @param op (Builder)
 * @param in (const Leaf*) - up to three leaves, unused ones zeroed
 * @param w (Leaf) - fixed readout
 * @param tol (float)
 * @return (int)
 */
static int check(const char* name, Builder op, const Leaf in[3], Leaf w, float tol) {
    float grads[2][12];
    int n = in[0].len;
    for (int pass = 0; pass < 2; pass++) {
        Tensor* t[3] = {NULL};
        for (int k = 0; k < 3 && in[k].data; k++)
            t[k] = leaf_tensor(in[k]);
        t[0]->requires_grad = true;
        Tensor* y           = op(t);
        Tensor* wt          = leaf_tensor(w);
        Tensor* loss        = uop_sum(uop_mul(y, wt), &(ReduceParams){0});
        tensor_backward(loss, NULL, false, pass == 1);
        const float* g = t[0]->grad ? (const float*)tensor_data_ptr(t[0]->grad) : NULL;
        for (int i = 0; i < n; i++)
            grads[pass][i] = g ? g[i] : 0.0f;
        cml_reset_ir_context();
        for (int k = 0; k < 3; k++)
            tensor_free(t[k]);
        tensor_free(wt);
    }
    float md = 0.0f;
    for (int i = 0; i < n; i++)
        md = fmaxf(md, fabsf(grads[0][i] - grads[1][i]));
    int ok = md < tol;
    printf("  %-12s fused-vs-creategraph grad maxdiff=%.3e %s\n", name, (double)md,
           ok ? "PASS" : "FAIL");
    return ok;
}

int main(void) {
    cml_init();
    printf("Fused vs create_graph first-order grad equivalence\n");
    float xd[D]     = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f};
    float hhd[D]    = {0.1f, 0.2f, -0.1f, 0.0f, 0.3f};
    float gamma[D]  = {1.1f, 0.9f, 1.0f, 1.2f, 0.8f};
    float beta[D]   = {0.0f, 0.1f, -0.1f, 0.0f, 0.05f};
    float w[D]      = {1.0f, -0.5f, 0.25f, 0.75f, -1.0f};
    float gru_ih[9] = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.0f, 0.3f, -0.1f};
    float gru_hh[9] = {0.1f, 0.2f, -0.1f, 0.0f, 0.3f, -0.2f, 0.4f, -0.3f, 0.2f};
    float hidden[3] = {0.2f, -0.1f, 0.3f};
    float gru_w[3]  = {1.0f, -0.5f, 0.75f};
    float gates[]   = {0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.2f, 0.0f, 0.3f, -0.1f, 0.2f, 0.4f, -0.3f};
    float lstm_w[6] = {1.0f, -0.5f, 0.75f, 0.25f, -1.0f, 0.5f};

    Leaf x = {xd, D, 2}, h = {hidden, 3, 2}, readout = {w, D, 2};
    int ok = 1;
    ok &= check("softmax", b_softmax, (Leaf[3]){x}, readout, 1e-5f);
    ok &= check("log_softmax", b_logsm, (Leaf[3]){x}, readout, 1e-5f);
    ok &= check("rnn_cell", b_rnn, (Leaf[3]){x, {hhd, D, 2}}, readout, 1e-5f);
    ok &=
        check("layernorm", b_layernorm, (Leaf[3]){x, {gamma, D, 1}, {beta, D, 1}}, readout, 1e-4f);
    ok &= check("rmsnorm", b_rmsnorm, (Leaf[3]){x, {gamma, D, 1}}, readout, 1e-4f);
    ok &= check("gru_cell", b_gru, (Leaf[3]){{gru_ih, 9, 2}, {gru_hh, 9, 2}, h},
                (Leaf){gru_w, 3, 2}, 1e-5f);
    ok &= check("lstm_cell", b_lstm, (Leaf[3]){{gates, 12, 2}, h}, (Leaf){lstm_w, 6, 2}, 1e-5f);
    printf(ok ? "Equivalence holds.\n" : "MISMATCH.\n");
    return ok ? 0 : 1;
}
