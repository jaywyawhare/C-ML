#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "nn/layers/rnn.h"
#include "test_harness.h"

#define IN 3
#define HID 4

static const float X0[IN]   = {0.3f, -0.2f, 0.5f};
static const float H0[HID]  = {0.1f, -0.4f, 0.2f, 0.05f};
static const float C0[HID]  = {-0.1f, 0.3f, 0.0f, 0.2f};
static const float TGT[HID] = {0.2f, 0.1f, -0.3f, 0.15f};

static void set_weights(LSTMCell* c) {
    fill_cycle(c->weight_ih->tensor, 7, 3, 0.05f);
    fill_cycle(c->weight_hh->tensor, 5, 2, 0.04f);
    if (c->bias_ih)
        fill_cycle(c->bias_ih->tensor, 3, 0, 0.01f);
    if (c->bias_hh)
        fill_cycle(c->bias_hh->tensor, 3, 0, -0.02f);
}

/**
 * MSE(h_out, target) for one fused step; with grad set, backpropagates and copies the weight_ih
 * gradient.
 * @param c (LSTMCell*)
 * @param grad (float*) - may be NULL
 * @return (float) loss, or 0 with grad set
 */
static float loss_value(LSTMCell* c, float* grad) {
    int xs[] = {1, IN}, hs[] = {1, HID}, ts[] = {1, HID};
    Tensor* x  = cml_tensor((float*)X0, xs, 2, &cpu_f32);
    Tensor* h  = cml_tensor((float*)H0, hs, 2, &cpu_f32);
    Tensor* cc = cml_tensor((float*)C0, hs, 2, &cpu_f32);
    Tensor* y  = cml_tensor((float*)TGT, ts, 2, &cpu_f32);
    Tensor *ho = NULL, *co = NULL;
    lstm_cell_forward(c, x, h, cc, &ho, &co);
    Tensor* loss = cml_nn_mse_loss(ho, y);
    float v      = 0.0f;
    if (grad)
        cml_backward(loss, NULL, false, false);
    else
        v = tensor_get_float(loss, 0);
    tensor_free(loss);
    tensor_free(ho);
    tensor_free(co);
    tensor_free(y);
    tensor_free(cc);
    tensor_free(h);
    tensor_free(x);
    if (grad)
        memcpy(grad, tensor_data_ptr(c->weight_ih->tensor->grad),
               c->weight_ih->tensor->numel * sizeof(float));
    cml_reset_ir_context();
    return v;
}

int main(void) {
    cml_init();
    printf("Fused LSTM cell gradient check\n");

    LSTMCell* c = cml_nn_lstm_cell(IN, HID, true, DTYPE_FLOAT32, DEVICE_CPU);
    set_weights(c);

    Tensor* wih = c->weight_ih->tensor;
    tensor_zero_grad(wih);
    float analytic[4 * HID * IN], maxdiff;
    loss_value(c, analytic);
    MAX_GRAD_DIFF(maxdiff, (float*)wih->data, analytic, (int)wih->numel, 1e-3f,
                  loss_value(c, NULL));

    module_free((Module*)c);
    int pass = maxdiff < 1e-2f;
    printf("  weight_ih grad maxdiff=%.3e %s\n", (double)maxdiff, pass ? "PASS" : "FAIL");
    printf(pass ? "Fused LSTM cell gradient check passed.\n" : "FAILED.\n");
    return pass ? 0 : 1;
}
