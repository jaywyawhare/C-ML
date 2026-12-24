#ifndef CML_PROFILE_COMMON_H
#define CML_PROFILE_COMMON_H

#include "bench_timing.h"

#include "cml.h"
#include "backend/blas.h"
#include "alloc/cml_allocator.h"

#include <stdio.h>

static inline void raw_blas_mlp_forward(CMLBlasContext* blas, const float* X, const float* W1,
                                        const float* B1, float* H, const float* W2, const float* B2,
                                        float* OUT, int batch, int in_f, int hid, int out_f) {
    cml_blas_sgemm_ex(blas, X, W1, H, batch, hid, in_f, 1.0f, 0.0f, false, true);
    for (int r = 0; r < batch; r++)
        for (int c = 0; c < hid; c++) {
            H[r * hid + c] += B1[c];
            if (H[r * hid + c] < 0)
                H[r * hid + c] = 0;
        }
    cml_blas_sgemm_ex(blas, H, W2, OUT, batch, out_f, hid, 1.0f, 0.0f, false, true);
    for (int r = 0; r < batch; r++)
        for (int c = 0; c < out_f; c++)
            OUT[r * out_f + c] += B2[c];
}

static inline void raw_im2col(const float* input, float* col, int b, int ic, int ih, int iw, int oh,
                              int ow, int kh, int kw) {
    const int col_w = oh * ow;
    for (int c = 0; c < ic; c++)
        for (int kr = 0; kr < kh; kr++)
            for (int kc = 0; kc < kw; kc++) {
                int row          = (c * kh + kr) * kw + kc;
                const float* src = input + ((b * ic + c) * ih + kr) * iw + kc;
                float* dst       = col + row * col_w;
                for (int r = 0; r < oh; r++)
                    memcpy(dst + r * ow, src + r * iw, ow * sizeof(float));
            }
}

static inline void raw_blas_conv2d_forward(CMLBlasContext* blas, const float* input,
                                           const float* weight, const float* bias, float* col,
                                           float* output, int cb, int ic, int ih, int iw, int oc,
                                           int oh, int ow, int kh, int kw) {
    const int col_h = ic * kh * kw;
    const int col_w = oh * ow;
    for (int b = 0; b < cb; b++) {
        raw_im2col(input, col, b, ic, ih, iw, oh, ow, kh, kw);
        cml_blas_sgemm(blas, weight, col, output + (size_t)b * oc * oh * ow, oc, col_w, col_h, 1.0f,
                       0.0f);
        if (!bias)
            continue;
        for (int o = 0; o < oc; o++) {
            float bv   = bias[o];
            float* row = output + ((size_t)b * oc + o) * col_w;
            for (int j = 0; j < col_w; j++)
                row[j] += bv;
        }
    }
}

static const TensorConfig cpu_f32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Allocate a buffer of random floats; the caller frees it with cml_free.
 * @param n int - number of floats
 * @return float* - the filled buffer
 */
static inline float* random_buf(int n) {
    float* buf = cml_malloc(sizeof(float) * n);
    fill_random(buf, n);
    return buf;
}

/**
 * Build a Linear -> ReLU -> Linear model.
 * @param in_f int - input features
 * @param hid int - hidden features
 * @param out_f int - output features
 * @param device DeviceType - device holding the weights
 * @return Sequential* - the new model
 */
static inline Sequential* mlp_model(int in_f, int hid, int out_f, DeviceType device) {
    Sequential* model = cml_nn_sequential();
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(in_f, hid, DTYPE_FLOAT32, device, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(hid, out_f, DTYPE_FLOAT32, device, true));
    return model;
}

/**
 * Time a module's forward pass, resetting the IR context after each one.
 * @param module Module* - module to run
 * @param x Tensor* - input
 * @param iters int - number of passes
 * @return double - mean milliseconds per pass
 */
static inline double forward_ms(Module* module, Tensor* x, int iters) {
    double t0 = now();
    for (int i = 0; i < iters; i++) {
        Tensor* out = module_forward(module, x);
        (void)tensor_data_ptr(out);
        cml_reset_ir_context();
    }
    return (now() - t0) / iters * 1e3;
}

/**
 * Run one MSE training step, leaving the IR reset to the caller.
 * @param model Sequential* - model to train
 * @param opt Optimizer* - optimizer over the model's parameters
 * @param X Tensor* - input batch
 * @param Y Tensor* - target batch
 */
static inline void train_step(Sequential* model, Optimizer* opt, Tensor* X, Tensor* Y) {
    Tensor* out  = cml_nn_sequential_forward(model, X);
    Tensor* loss = cml_nn_mse_loss(out, Y);
    cml_optim_zero_grad(opt);
    cml_backward(loss, NULL, false, false);
    cml_optim_step(opt);
}

#endif
