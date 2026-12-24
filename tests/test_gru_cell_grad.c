#include "rnn_cell_grad.h"

static Tensor* step(void* cell, Tensor* x, Tensor* h, Tensor* extra[2]) {
    (void)extra;
    return gru_cell_forward(cell, x, h);
}

int main(void) {
    cml_init();
    printf("Fused GRU cell gradient check\n");
    GRUCell* c = cml_nn_gru_cell(IN, HID, true, DTYPE_FLOAT32, DEVICE_CPU);
    return cell_grad_check("GRU", step, (Module*)c,
                           (Parameter*[]){c->weight_ih, c->weight_hh, c->bias_ih, c->bias_hh});
}
