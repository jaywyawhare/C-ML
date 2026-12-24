#include "rnn_cell_grad.h"

static const float C0[HID] = {-0.1f, 0.3f, 0.0f, 0.2f};

static Tensor* step(void* cell, Tensor* x, Tensor* h, Tensor* extra[2]) {
    int cs[]   = {1, HID};
    Tensor* ho = NULL;
    extra[1]   = cml_tensor((float*)C0, cs, 2, &cpu_f32);
    lstm_cell_forward(cell, x, h, extra[1], &ho, &extra[0]);
    return ho;
}

int main(void) {
    cml_init();
    printf("Fused LSTM cell gradient check\n");
    LSTMCell* c = cml_nn_lstm_cell(IN, HID, true, DTYPE_FLOAT32, DEVICE_CPU);
    return cell_grad_check("LSTM", step, (Module*)c,
                           (Parameter*[]){c->weight_ih, c->weight_hh, c->bias_ih, c->bias_hh});
}
