#include "profile_common.h"

int main(void) {
    cml_init();
    srand(42);

    printf("=== MLP Forward Breakdown ===\n");
    printf("Model: Linear(784,128) -> ReLU -> Linear(128,10)\n");
    printf("Input: [64, 784]\n\n");

    int batch = 64, in_f = 784, hid = 128, out_f = 10;
    int iters = 500;

    {
        CMLBlasContext* blas = cml_blas_get_context();
        if (blas && blas->initialized) {
            float* X   = random_buf(batch * in_f);
            float* W1  = random_buf(hid * in_f);
            float* B1  = random_buf(hid);
            float* H   = cml_malloc(sizeof(float) * batch * hid);
            float* W2  = random_buf(out_f * hid);
            float* B2  = random_buf(out_f);
            float* OUT = cml_malloc(sizeof(float) * batch * out_f);

            enum { TRIALS = 30, REPS = 20 };
            double samples[TRIALS];
            BENCH_COLLECT(samples, TRIALS, REPS, {
                raw_blas_mlp_forward(blas, X, W1, B1, H, W2, B2, OUT, batch, in_f, hid, out_f);
            });
            bench_stats_print("Raw BLAS MLP forward", bench_stats(samples, TRIALS));

            cml_free(X);
            cml_free(W1);
            cml_free(B1);
            cml_free(H);
            cml_free(W2);
            cml_free(B2);
            cml_free(OUT);
        }
    }

    {
        int x_shape[] = {batch, in_f};
        float* x_data = random_buf(batch * in_f);
        Tensor* X     = cml_tensor(x_data, x_shape, 2, &cpu_f32);

        Sequential* model = mlp_model(in_f, hid, out_f, DEVICE_CPU);

        {
            enum { TRIALS = 30, REPS = 20 };
            double samples[TRIALS];
            BENCH_COLLECT(samples, TRIALS, REPS, {
                Tensor* out = cml_nn_sequential_forward(model, X);
                (void)tensor_data_ptr(out);
                cml_reset_ir_context();
            });
            bench_stats_print("CML Sequential forward", bench_stats(samples, TRIALS));
        }

        double t_matmul1 = 0, t_ir_reset = 0;

        for (int i = 0; i < iters; i++) {
            double t;

            t           = now();
            Tensor* out = cml_nn_sequential_forward(model, X);
            (void)tensor_data_ptr(out);
            t_matmul1 += now() - t;

            t = now();
            cml_reset_ir_context();
            t_ir_reset += now() - t;
        }
        printf("CML forward+execute+reset: fwd=%.3f reset=%.3f total=%.3f ms\n",
               t_matmul1 / iters * 1e3, t_ir_reset / iters * 1e3,
               (t_matmul1 + t_ir_reset) / iters * 1e3);

        cml_free(x_data);
        module_free((Module*)model);
    }

    printf("\n=== Conv2d Breakdown ===\n");
    printf("Conv2d(3, 16, 3) input [8, 3, 32, 32]\n\n");

    {
        CMLBlasContext* blas = cml_blas_get_context();
        if (blas && blas->initialized) {
            int cb = 8, ic = 3, ih = 32, iw = 32, oc = 16, kh = 3, kw = 3;
            int oh = ih - kh + 1, ow = iw - kw + 1;
            int col_h = ic * kh * kw;
            int col_w = oh * ow;

            float* input  = random_buf(cb * ic * ih * iw);
            float* weight = random_buf(oc * col_h);
            float* col    = cml_malloc(sizeof(float) * col_h * col_w);
            float* output = cml_malloc(sizeof(float) * cb * oc * oh * ow);

            enum { TRIALS = 30, REPS = 20 };
            double samples[TRIALS];
            BENCH_COLLECT(samples, TRIALS, REPS, {
                raw_blas_conv2d_forward(blas, input, weight, NULL, col, output, cb, ic, ih, iw, oc,
                                        oh, ow, kh, kw);
            });
            bench_stats_print("Raw BLAS im2col+mm conv", bench_stats(samples, TRIALS));

            cml_free(input);
            cml_free(weight);
            cml_free(col);
            cml_free(output);
        }
    }

    {
        int cb = 8, ic = 3, h = 32, w = 32, oc = 16, ksize = 3;
        int x_shape[] = {cb, ic, h, w};
        float* x_data = random_buf(cb * ic * h * w);
        Tensor* X     = cml_tensor(x_data, x_shape, 4, &cpu_f32);

        Conv2d* conv = cml_nn_conv2d(ic, oc, ksize, 1, 0, 1, true, DTYPE_FLOAT32, DEVICE_CPU);

        enum { TRIALS = 30, REPS = 20 };
        double samples[TRIALS];
        BENCH_COLLECT(samples, TRIALS, REPS, {
            Tensor* out = module_forward((Module*)conv, X);
            (void)tensor_data_ptr(out);
            cml_reset_ir_context();
        });
        bench_stats_print("CML Conv2d forward", bench_stats(samples, TRIALS));

        cml_free(x_data);
        module_free((Module*)conv);
    }

    cml_cleanup();
    return 0;
}
