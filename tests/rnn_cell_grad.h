#ifndef CML_TEST_RNN_CELL_GRAD_H
#define CML_TEST_RNN_CELL_GRAD_H

#include "cml.h"
#include "autograd/autograd.h"
#include "nn/layers/rnn.h"
#include "test_harness.h"

#define IN 3
#define HID 4

static const float X0[IN]   = {0.3f, -0.2f, 0.5f};
static const float H0[HID]  = {0.1f, -0.4f, 0.2f, 0.05f};
static const float TGT[HID] = {0.2f, 0.1f, -0.3f, 0.15f};

typedef Tensor* (*CellStep)(void* cell, Tensor* x, Tensor* h, Tensor* extra[2]);

/**
 * MSE(h_out, TGT) for one fused step; with grad set, backpropagates and copies the wih gradient.
 * @param step (CellStep) - may leave tensors in extra to be freed with the graph
 * @param cell (void*)
 * @param wih (Tensor*) - input-to-hidden weight
 * @param grad (float*) - may be NULL
 * @return (float) loss, or 0 with grad set
 */
static float cell_loss(CellStep step, void* cell, Tensor* wih, float* grad) {
    int xs[] = {1, IN}, hs[] = {1, HID};
    Tensor* extra[2] = {NULL, NULL};
    Tensor* x        = cml_tensor((float*)X0, xs, 2, &cpu_f32);
    Tensor* h        = cml_tensor((float*)H0, hs, 2, &cpu_f32);
    Tensor* y        = cml_tensor((float*)TGT, hs, 2, &cpu_f32);
    Tensor* out      = step(cell, x, h, extra);
    Tensor* loss     = cml_nn_mse_loss(out, y);
    float v          = 0.0f;
    if (grad)
        cml_backward(loss, NULL, false, false);
    else
        v = tensor_get_float(loss, 0);
    tensor_free(loss);
    tensor_free(out);
    tensor_free(extra[0]);
    tensor_free(extra[1]);
    tensor_free(y);
    tensor_free(h);
    tensor_free(x);
    if (grad)
        memcpy(grad, tensor_data_ptr(wih->grad), wih->numel * sizeof(float));
    cml_reset_ir_context();
    return v;
}

/**
 * Fill the cell's parameters, compare its weight_ih gradient with finite differences and free it.
 * @param name (const char*)
 * @param step (CellStep)
 * @param cell (Module*)
 * @param params (Parameter* [4]) - weight_ih, weight_hh, bias_ih, bias_hh; biases may be NULL
 * @return (int) process exit code
 */
static int cell_grad_check(const char* name, CellStep step, Module* cell, Parameter* params[4]) {
    Tensor* wih = params[0]->tensor;
    fill_cycle(wih, 7, 3, 0.05f);
    fill_cycle(params[1]->tensor, 5, 2, 0.04f);
    if (params[2])
        fill_cycle(params[2]->tensor, 3, 0, 0.01f);
    if (params[3])
        fill_cycle(params[3]->tensor, 3, 0, -0.02f);

    tensor_zero_grad(wih);
    float analytic[4 * HID * IN], maxdiff;
    cell_loss(step, cell, wih, analytic);
    MAX_GRAD_DIFF(maxdiff, (float*)wih->data, analytic, (int)wih->numel, 1e-3f,
                  cell_loss(step, cell, wih, NULL));

    module_free(cell);
    int pass = maxdiff < 1e-2f;
    printf("  weight_ih grad maxdiff=%.3e %s\n", (double)maxdiff, pass ? "PASS" : "FAIL");
    if (pass)
        printf("Fused %s cell gradient check passed.\n", name);
    else
        printf("FAILED.\n");
    return pass ? 0 : 1;
}

#endif
