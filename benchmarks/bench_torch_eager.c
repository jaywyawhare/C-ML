#include "torch/torch_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static Tensor* randn_f32(int* shape, int ndim) {
    TorchTensorOptions o = torch_options();
    o                    = torch_options_dtype(o, DTYPE_FLOAT32);
    o                    = torch_options_device(o, DEVICE_CPU);
    Tensor* t            = torch_randn(shape, ndim, &o);
    if (!t || torch_realize(t) != 0) {
        fprintf(stderr, "bench_torch_eager: tensor setup failed\n");
        exit(1);
    }
    return t;
}

/**
 * Time lazy two-layer MLP inference, resetting the IR after every pass.
 * @param x Tensor* - input batch
 * @param w1 Tensor* - first layer weight
 * @param b1 Tensor* - first layer bias
 * @param w2 Tensor* - second layer weight
 * @param b2 Tensor* - second layer bias
 * @param iters int - number of passes
 * @param reset void (*)(void) - IR reset to run after each pass
 * @return double - total milliseconds
 */
static double lazy_ms(Tensor* x, Tensor* w1, Tensor* b1, Tensor* w2, Tensor* b2, int iters,
                      void (*reset)(void)) {
    double t0 = now_ms();
    for (int i = 0; i < iters; i++) {
        Tensor* w1t = torch_transpose(w1, 0, 1);
        Tensor* h   = torch_matmul(x, w1t);
        Tensor* hb  = torch_add(h, b1);
        Tensor* a   = torch_relu(hb);
        Tensor* w2t = torch_transpose(w2, 0, 1);
        Tensor* h2  = torch_matmul(a, w2t);
        Tensor* y   = torch_add(h2, b2);
        torch_tensor_data_ptr(y);
        reset();
    }
    return now_ms() - t0;
}

int main(void) {
    torch_init();
    torch_manual_seed(0);

    const int B = 64, D1 = 256, D2 = 256, D3 = 64;
    const int ITERS = 1000;

    int xs[]  = {B, D1};
    int w1s[] = {D2, D1};
    int b1s[] = {D2};
    int w2s[] = {D3, D2};
    int b2s[] = {D3};

    Tensor* x  = randn_f32(xs, 2);
    Tensor* w1 = randn_f32(w1s, 2);
    Tensor* b1 = randn_f32(b1s, 1);
    Tensor* w2 = randn_f32(w2s, 2);
    Tensor* b2 = randn_f32(b2s, 1);

    printf("MLP inference: [%d,%d] -> %d -> %d, %d iters\n\n", B, D1, D2, D3, ITERS);

    torch_set_eager_mode(false);
    torch_no_grad();

    double t_hard = lazy_ms(x, w1, b1, w2, b2, ITERS, torch_reset_ir);
    double t_soft = lazy_ms(x, w1, b1, w2, b2, ITERS, torch_reset_ir_soft);

    torch_inference_mode(true);
    double t0 = now_ms();
    for (int i = 0; i < ITERS; i++) {
        Tensor* h = torch_linear_relu(x, w1, b1);
        Tensor* y = torch_linear(h, w2, b2);
        torch_tensor_data_ptr(y);
        torch_tensor_free(h);
        torch_tensor_free(y);
    }
    double t_eager = now_ms() - t0;
    torch_inference_mode(false);

    printf("1. lazy + hard reset : %8.2f ms  (%6.2f us/iter)\n", t_hard, t_hard * 1e3 / ITERS);
    printf("2. lazy + soft reset : %8.2f ms  (%6.2f us/iter)\n", t_soft, t_soft * 1e3 / ITERS);
    printf("3. eager (zero-IR)   : %8.2f ms  (%6.2f us/iter)\n", t_eager, t_eager * 1e3 / ITERS);
    printf("\nspeedup eager vs hard reset: %.2fx\n", t_hard / t_eager);
    printf("speedup eager vs soft reset: %.2fx\n", t_soft / t_eager);

    torch_tensor_free(x);
    torch_tensor_free(w1);
    torch_tensor_free(b1);
    torch_tensor_free(w2);
    torch_tensor_free(b2);
    torch_cleanup();
    return 0;
}
