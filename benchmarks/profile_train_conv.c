#include "profile_common.h"

int main(void) {
    cml_init();
    srand(42);
    int iters = 200;

    printf("=== MLP Training Step Breakdown (%d iters) ===\n\n", iters);
    {
        int batch = 64, in_f = 784, hid = 128, out_f = 10;
        int x_shape[] = {batch, in_f};
        int y_shape[] = {batch, out_f};

        float* x_data = random_buf(batch * in_f);
        float* y_data = random_buf(batch * out_f);

        Tensor* X = cml_tensor(x_data, x_shape, 2, &cpu_f32);
        Tensor* Y = cml_tensor(y_data, y_shape, 2, &cpu_f32);

        Sequential* model = mlp_model(in_f, hid, out_f, DEVICE_CPU);
        module_set_training((Module*)model, true);

        Optimizer* opt = cml_optim_sgd_for_model((Module*)model, 0.01f, 0.0f, 0.0f);

        for (int i = 0; i < 10; i++) {
            train_step(model, opt, X, Y);
            cml_reset_ir_context();
        }

        double t_forward = 0, t_loss = 0, t_zero = 0, t_backward = 0, t_step = 0, t_reset = 0;
        double t_total = 0;

        double t_total_start = now();
        for (int i = 0; i < iters; i++) {
            double t;

            t           = now();
            Tensor* out = cml_nn_sequential_forward(model, X);
            (void)tensor_data_ptr(out);
            t_forward += now() - t;

            t            = now();
            Tensor* loss = cml_nn_mse_loss(out, Y);
            (void)tensor_data_ptr(loss);
            t_loss += now() - t;

            t = now();
            cml_optim_zero_grad(opt);
            t_zero += now() - t;

            t = now();
            cml_backward(loss, NULL, false, false);
            t_backward += now() - t;

            t = now();
            cml_optim_step(opt);
            t_step += now() - t;

            t = now();
            cml_reset_ir_context();
            t_reset += now() - t;
        }
        t_total = now() - t_total_start;

        printf("  Forward:         %8.3f ms  (%.0f%%)\n", t_forward / iters * 1e3,
               t_forward / t_total * 100);
        printf("  Loss:            %8.3f ms  (%.0f%%)\n", t_loss / iters * 1e3,
               t_loss / t_total * 100);
        printf("  Zero grad:       %8.3f ms  (%.0f%%)\n", t_zero / iters * 1e3,
               t_zero / t_total * 100);
        printf("  Backward:        %8.3f ms  (%.0f%%)\n", t_backward / iters * 1e3,
               t_backward / t_total * 100);
        printf("  Optimizer step:  %8.3f ms  (%.0f%%)\n", t_step / iters * 1e3,
               t_step / t_total * 100);
        printf("  IR reset:        %8.3f ms  (%.0f%%)\n", t_reset / iters * 1e3,
               t_reset / t_total * 100);
        printf("  ─────────────────────────────\n");
        printf("  Total:           %8.3f ms\n\n", t_total / iters * 1e3);

        cml_free(x_data);
        cml_free(y_data);
        optimizer_free(opt);
        module_free((Module*)model);
    }

    printf("=== Conv2d Forward Detailed (%d iters) ===\n\n", iters);
    {
        int cb = 8, ic = 3, ih = 32, iw = 32, oc = 16, kh = 3, kw = 3;
        int oh = ih - kh + 1, ow = iw - kw + 1;

        CMLBlasContext* blas = cml_blas_get_context();
        int col_h            = ic * kh * kw;
        int col_w            = oh * ow;
        float* input         = random_buf(cb * ic * ih * iw);
        float* weight        = random_buf(oc * col_h);
        float* col           = cml_malloc(sizeof(float) * col_h * col_w);
        float* output        = cml_malloc(sizeof(float) * cb * oc * oh * ow);
        float* bias          = random_buf(oc);

        for (int i = 0; i < 10; i++)
            raw_blas_conv2d_forward(blas, input, weight, bias, col, output, cb, ic, ih, iw, oc, oh,
                                    ow, kh, kw);

        double t0 = now();
        for (int i = 0; i < iters; i++)
            raw_blas_conv2d_forward(blas, input, weight, bias, col, output, cb, ic, ih, iw, oc, oh,
                                    ow, kh, kw);
        double raw_full = (now() - t0) / iters * 1e3;

        int x_shape[] = {cb, ic, ih, iw};
        float* x_data = cml_malloc(sizeof(float) * cb * ic * ih * iw);
        memcpy(x_data, input, sizeof(float) * cb * ic * ih * iw);
        Tensor* X    = cml_tensor(x_data, x_shape, 4, &cpu_f32);
        Conv2d* conv = cml_nn_conv2d(ic, oc, kh, 1, 0, 1, true, DTYPE_FLOAT32, DEVICE_CPU);
        forward_ms((Module*)conv, X, 10);
        double cml_total = forward_ms((Module*)conv, X, iters);

        t0 = now();
        for (int i = 0; i < iters; i++) {
            Tensor* out = module_forward((Module*)conv, X);
            (void)out;
            cml_reset_ir_context();
        }
        double ir_create = (now() - t0) / iters * 1e3;

        printf("  Raw im2col+sgemm+bias:  %8.3f ms\n", raw_full);
        printf("  CML Conv2d total:       %8.3f ms  (%.1fx raw)\n", cml_total,
               cml_total / raw_full);
        printf("  IR creation only:       %8.3f ms\n", ir_create);
        printf("  Execution only:         %8.3f ms\n", cml_total - ir_create);
        printf("  Overhead:               %8.3f ms\n\n", cml_total - raw_full);

        cml_free(input);
        cml_free(weight);
        cml_free(col);
        cml_free(output);
        cml_free(bias);
        cml_free(x_data);
        module_free((Module*)conv);
    }

    cml_cleanup();
    return 0;
}
