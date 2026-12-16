#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "test_require.h"

#include "ops/ir/gpu/metal_backend.h"
#include "cml.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "alloc/cml_allocator.h"

#ifdef CML_HAS_METAL
/** max on the GPU returns NaN when either input is NaN, as on the CPU. */
static void check_max_keeps_nan(void) {
    float a[4] = {NAN, 1.0f, -3.0f, 2.0f}, b[4] = {1.0f, NAN, -5.0f, 7.0f};
    int shape[]      = {4};
    TensorConfig cfg = {0};

    setenv("BACKEND", "metal", 1);
    Tensor* ta = tensor_from_data(a, shape, 1, &cfg);
    Tensor* tb = tensor_from_data(b, shape, 1, &cfg);
    Tensor* tm = uop_max(ta, tb);
    float* out = (float*)tensor_data_ptr(tm);
    REQUIRE(out != NULL);
    REQUIRE(isnan(out[0]));
    REQUIRE(isnan(out[1]));
    REQUIRE(out[2] == -3.0f);
    REQUIRE(out[3] == 7.0f);

    tensor_free(ta);
    tensor_free(tb);
    tensor_free(tm);
    cml_reset_ir_context();
    unsetenv("BACKEND");
}

/** Whole-tensor reductions run through BACKEND=metal match a plain loop at pass-boundary sizes. */
static void check_reductions(void) {
    static const int sizes[] = {1, 2, 15, 16, 17, 255, 256, 257, 4096, 4097, 100003};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        int n            = sizes[s];
        int shape[]      = {n};
        TensorConfig cfg = {0};
        float* data      = (float*)cml_malloc((size_t)n * sizeof(float));
        REQUIRE(data != NULL);
        double sum = 0.0, prod = 1.0;
        float lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < n; i++) {
            data[i] = 1.0f + (float)((i * 7) % 13 - 6) * 1e-4f;
            sum += data[i];
            prod *= data[i];
            lo = fminf(lo, data[i]);
            hi = fmaxf(hi, data[i]);
        }
        setenv("BACKEND", "metal", 1);
        Tensor* t           = tensor_from_data(data, shape, 1, &cfg);
        Tensor* r[]         = {uop_sum(t, NULL), uop_mean(t, NULL), uop_prod(t, NULL),
                               uop_max_reduce(t, NULL), uop_min_reduce(t, NULL)};
        const double want[] = {sum, sum / n, prod, hi, lo};
        /* A hundred thousand float products drift by up to 5e-4 in any order. */
        const double tol[] = {1e-5, 1e-5, 1e-3, 0.0, 0.0};
        for (int i = 0; i < 5; i++) {
            float* got = (float*)tensor_data_ptr(r[i]);
            REQUIRE(got != NULL);
            if (fabs(got[0] - want[i]) > tol[i] * fabs(want[i]))
                printf(" n=%d op=%d got=%g want=%g", n, i, (double)got[0], want[i]);
            REQUIRE(fabs(got[0] - want[i]) <= tol[i] * fabs(want[i]));
            tensor_free(r[i]);
        }
        tensor_free(t);
        cml_reset_ir_context();
        unsetenv("BACKEND");
        cml_free(data);
    }
}

/** 2D matmul through BACKEND=metal matches a plain loop for sizes that are not whole tiles. */
static void check_matmul(void) {
    static const int dims[][3] = {{1, 1, 1}, {3, 17, 5}, {16, 16, 16}, {33, 47, 65}, {64, 64, 64}};
    for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); d++) {
        int m = dims[d][0], n = dims[d][1], k = dims[d][2];
        int sa[] = {m, k}, sb[] = {k, n};
        TensorConfig cfg = {0};
        float* a         = (float*)cml_malloc((size_t)(m * k) * sizeof(float));
        float* b         = (float*)cml_malloc((size_t)(k * n) * sizeof(float));
        REQUIRE(a != NULL && b != NULL);
        for (int i = 0; i < m * k; i++)
            a[i] = (float)(i * 7 % 23) * 0.1f - 1.0f;
        for (int i = 0; i < k * n; i++)
            b[i] = (float)(i * 5 % 19) * 0.1f - 0.9f;
        setenv("BACKEND", "metal", 1);
        Tensor* ta = tensor_from_data(a, sa, 2, &cfg);
        Tensor* tb = tensor_from_data(b, sb, 2, &cfg);
        Tensor* tc = uop_matmul(ta, tb);
        float* got = (float*)tensor_data_ptr(tc);
        REQUIRE(got != NULL);
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++) {
                float want = 0.0f;
                for (int i = 0; i < k; i++)
                    want += a[r * k + i] * b[i * n + c];
                REQUIRE(fabsf(got[r * n + c] - want) <= 1e-4f);
            }
        tensor_free(ta);
        tensor_free(tb);
        tensor_free(tc);
        cml_reset_ir_context();
        unsetenv("BACKEND");
        cml_free(a);
        cml_free(b);
    }
}
#endif

int main(void) {
    printf("Metal Backend Tests\n");

#ifdef CML_HAS_METAL

    printf("  test_metal_available...");
    bool available = cml_metal_available();
    printf(" available=%s", available ? "true" : "false");
    printf(" PASS\n");

    if (available) {
        printf("  test_metal_backend_create...");
        CMLMetalBackend* backend = cml_metal_backend_create();
        REQUIRE(backend != NULL);
        REQUIRE(backend->initialized == false);
        printf(" PASS\n");

        printf("  test_metal_backend_init...");
        int ret = cml_metal_backend_init(backend);
        REQUIRE(ret == 0);
        REQUIRE(backend->initialized == true);
        REQUIRE(backend->device != NULL);
        REQUIRE(backend->command_queue != NULL);
        REQUIRE(strlen(backend->device_name) > 0);
        printf(" (device: %s) PASS\n", backend->device_name);

        printf("  test_metal_buffer_alloc_free...");
        size_t buf_size = 1024 * sizeof(float);
        void* buffer    = cml_metal_alloc(backend, buf_size);
        REQUIRE(buffer != NULL);

        float* host_data = (float*)cml_calloc(1024, sizeof(float));
        REQUIRE(host_data != NULL);
        for (int i = 0; i < 1024; i++) {
            host_data[i] = (float)i;
        }
        ret = cml_metal_upload(backend, buffer, host_data, buf_size);
        REQUIRE(ret == 0);

        float* host_out = (float*)cml_calloc(1024, sizeof(float));
        REQUIRE(host_out != NULL);
        ret = cml_metal_download(backend, host_out, buffer, buf_size);
        REQUIRE(ret == 0);
        for (int i = 0; i < 1024; i++) {
            REQUIRE(host_out[i] == (float)i);
        }

        cml_free(host_data);
        cml_free(host_out);
        cml_metal_free(backend, buffer);
        printf(" PASS\n");

        printf("  test_metal_max_keeps_nan...");
        check_max_keeps_nan();
        printf(" PASS\n");

        printf("  test_metal_reductions...");
        check_reductions();
        printf(" PASS\n");

        printf("  test_metal_matmul...");
        check_matmul();
        printf(" PASS\n");

        printf("  test_metal_backend_free...");
        cml_metal_backend_free(backend);
        printf(" PASS\n");
    } else {
        printf("  Metal device not found, skipping device-dependent tests.\n");
    }

    printf("All Metal backend tests passed.\n");

#else
    printf("Metal not available, skipping tests\n");
#endif

    return 0;
}
