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
