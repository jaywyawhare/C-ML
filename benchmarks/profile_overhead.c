#include "profile_common.h"

int main(void) {
    cml_init();
    srand(42);

    int N     = 1024;
    int iters = 20;

    printf("=== Profiling CML Overhead (N=%d, %d iters) ===\n\n", N, iters);

    {
        CMLBlasContext* blas = cml_blas_get_context();
        float* A             = random_buf(N * N);
        float* B             = random_buf(N * N);
        float* C             = cml_malloc(sizeof(float) * N * N);

        if (blas && blas->initialized) {
            cml_blas_sgemm(blas, A, B, C, N, N, N, 1.0f, 0.0f);
            double t0 = now();
            for (int i = 0; i < iters; i++)
                cml_blas_sgemm(blas, A, B, C, N, N, N, 1.0f, 0.0f);
            double ms = (now() - t0) / iters * 1e3;
            printf("1. Raw BLAS sgemm:              %8.3f ms\n", ms);
        } else {
            printf("1. Raw BLAS: NOT AVAILABLE\n");
        }
        cml_free(A);
        cml_free(B);
        cml_free(C);
    }

    {
        int shape[]   = {N, N};
        float* a_data = random_buf(N * N);
        float* b_data = random_buf(N * N);
        Tensor* A     = cml_tensor(a_data, shape, 2, &cpu_f32);
        Tensor* B     = cml_tensor(b_data, shape, 2, &cpu_f32);

        Tensor* w = cml_matmul(A, B);
        (void)tensor_data_ptr(w);
        tensor_free(w);

        double t0 = now();
        for (int i = 0; i < iters; i++) {
            Tensor* C = cml_matmul(A, B);
            (void)tensor_data_ptr(C);
            tensor_free(C);
        }
        double ms = (now() - t0) / iters * 1e3;
        printf("2. cml_matmul (IR path):        %8.3f ms\n", ms);

        tensor_free(A);
        tensor_free(B);
        cml_free(a_data);
        cml_free(b_data);
    }

    {
        int mat_shape[]  = {N, N};
        int bias_shape[] = {1, N};
        float* a_data    = random_buf(N * N);
        float* b_data    = random_buf(N * N);
        float* bias_data = random_buf(N);
        Tensor* A        = cml_tensor(a_data, mat_shape, 2, &cpu_f32);
        Tensor* B        = cml_tensor(b_data, mat_shape, 2, &cpu_f32);
        Tensor* bias     = cml_tensor(bias_data, bias_shape, 2, &cpu_f32);

        Tensor* w = cml_relu(cml_add(cml_matmul(A, B), bias));
        (void)tensor_data_ptr(w);

        double t0 = now();
        for (int i = 0; i < iters; i++) {
            Tensor* C = cml_relu(cml_add(cml_matmul(A, B), bias));
            (void)tensor_data_ptr(C);
        }
        double ms = (now() - t0) / iters * 1e3;
        printf("3. cml fused (mm+add+relu):     %8.3f ms\n", ms);

        tensor_free(A);
        tensor_free(B);
        tensor_free(bias);
        cml_free(a_data);
        cml_free(b_data);
        cml_free(bias_data);
    }

    {
        int shape[]   = {N, N};
        float* a_data = random_buf(N * N);
        float* b_data = random_buf(N * N);
        Tensor* A     = cml_tensor(a_data, shape, 2, &cpu_f32);
        Tensor* B     = cml_tensor(b_data, shape, 2, &cpu_f32);

        double t0 = now();
        for (int i = 0; i < iters * 100; i++) {
            Tensor* C = cml_matmul(A, B);
            (void)C;
        }
        double ms = (now() - t0) / (iters * 100) * 1e3;
        printf("4. IR graph creation only (mm): %8.3f ms  (x%d iters)\n", ms, iters * 100);

        tensor_free(A);
        tensor_free(B);
        cml_free(a_data);
        cml_free(b_data);
    }

    {
        int shape[]   = {64, 784};
        int shape2[]  = {784, 128};
        float* a_data = random_buf(64 * 784);
        float* b_data = random_buf(784 * 128);

        double total_reset = 0;
        for (int i = 0; i < iters * 10; i++) {
            Tensor* A = cml_tensor(a_data, shape, 2, &cpu_f32);
            Tensor* B = cml_tensor(b_data, shape2, 2, &cpu_f32);
            Tensor* C = cml_relu(cml_add(cml_matmul(A, B), cml_matmul(A, B)));
            (void)tensor_data_ptr(C);

            double t0 = now();
            cml_reset_ir_context();
            total_reset += now() - t0;
        }
        double ms = total_reset / (iters * 10) * 1e3;
        printf("5. cml_reset_ir_context cost:   %8.3f ms  (per reset, %d resets)\n", ms,
               iters * 10);
        cml_free(a_data);
        cml_free(b_data);
    }

    {
        int batch = 64, in_f = 784, hid = 128, out_f = 10;
        int x_shape[] = {batch, in_f};
        float* x_data = random_buf(batch * in_f);
        Tensor* X     = cml_tensor(x_data, x_shape, 2, &cpu_f32);

        Sequential* model = mlp_model(in_f, hid, out_f, DEVICE_CPU);

        forward_ms((Module*)model, X, 3);
        double fwd_ms = forward_ms((Module*)model, X, iters * 10);

        int y_shape[]  = {batch, out_f};
        float* y_data  = random_buf(batch * out_f);
        Tensor* Y      = cml_tensor(y_data, y_shape, 2, &cpu_f32);
        Optimizer* opt = cml_optim_sgd_for_model((Module*)model, 0.01f, 0.0f, 0.0f);

        for (int i = 0; i < 3; i++) {
            train_step(model, opt, X, Y);
            cml_reset_ir_context();
        }

        double t1 = now();
        for (int i = 0; i < iters * 5; i++) {
            train_step(model, opt, X, Y);
            cml_reset_ir_context();
        }
        double train_ms = (now() - t1) / (iters * 5) * 1e3;

        printf("\n6. MLP breakdown:\n");
        printf("   Forward only:                %8.3f ms\n", fwd_ms);
        printf("   Full train step:             %8.3f ms\n", train_ms);
        printf("   Backward+optim overhead:     %8.3f ms\n", train_ms - fwd_ms);

        cml_free(x_data);
        cml_free(y_data);
        optimizer_free(opt);
        module_free((Module*)model);
    }

    {
        int batch = 8, ic = 3, h = 32, w = 32, oc = 16, ksize = 3;
        int x_shape[] = {batch, ic, h, w};
        float* x_data = random_buf(batch * ic * h * w);
        Tensor* X     = cml_tensor(x_data, x_shape, 4, &cpu_f32);

        Conv2d* conv = cml_nn_conv2d(ic, oc, ksize, 1, 0, 1, true, DTYPE_FLOAT32, DEVICE_CPU);

        forward_ms((Module*)conv, X, 3);
        double ms = forward_ms((Module*)conv, X, iters * 5);
        printf("\n7. Conv2d forward (8x3x32x32): %8.3f ms\n", ms);

        cml_free(x_data);
        module_free((Module*)conv);
    }

    printf("\n=== Summary ===\n");
    printf("Overhead = (CML IR path) - (Raw BLAS) for matmul\n");
    printf("If fused > unfused: IR overhead dominates fusion savings\n");

    cml_cleanup();
    return 0;
}
