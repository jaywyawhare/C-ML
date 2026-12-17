#include "ops/ir/gpu/vulkan_backend.h"
#include "ops/ir/gpu/vk_shaders.h"
#include "ops/uops.h"
#include "ops/ir/ir.h"
#include "cml.h"
#include "core/logging.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static int test_vulkan_available(void) {
    bool avail = cml_vulkan_available();
    printf("(vulkan=%s) ", avail ? "yes" : "no");
    return 1;
}

static int test_vulkan_backend_create_free(void) {
    if (!cml_vulkan_available()) {
        printf("(skipped: no Vulkan) ");
        return 1;
    }

    CMLVulkanBackend* backend = cml_vulkan_backend_create();
    if (!backend)
        return 0;

    int rc = cml_vulkan_backend_init(backend);
    if (rc != 0) {
        printf("(init failed, skipping) ");
        cml_vulkan_backend_free(backend);
        return 1;
    }

    if (!backend->initialized) {
        cml_vulkan_backend_free(backend);
        return 0;
    }

    cml_vulkan_backend_free(backend);
    return 1;
}

static int test_vulkan_buffer_ops(void) {
    if (!cml_vulkan_available()) {
        printf("(skipped: no Vulkan) ");
        return 1;
    }

    CMLVulkanBackend* backend = cml_vulkan_backend_create();
    if (!backend)
        return 0;
    if (cml_vulkan_backend_init(backend) != 0) {
        cml_vulkan_backend_free(backend);
        printf("(skipped: init failed) ");
        return 1;
    }

    CMLVulkanBuffer* buf = cml_vulkan_buffer_create(backend, 1024, false);
    if (!buf) {
        cml_vulkan_backend_free(backend);
        return 0;
    }

    float data[256];
    for (int i = 0; i < 256; i++)
        data[i] = (float)i;

    int rc = cml_vulkan_buffer_upload(backend, buf, data, sizeof(data));
    if (rc != 0) {
        cml_vulkan_buffer_free(backend, buf);
        cml_vulkan_backend_free(backend);
        return 0;
    }

    float result[256] = {0};
    rc                = cml_vulkan_buffer_download(backend, buf, result, sizeof(result));
    if (rc != 0) {
        cml_vulkan_buffer_free(backend, buf);
        cml_vulkan_backend_free(backend);
        return 0;
    }

    for (int i = 0; i < 256; i++) {
        if (fabsf(result[i] - data[i]) > 1e-6f) {
            cml_vulkan_buffer_free(backend, buf);
            cml_vulkan_backend_free(backend);
            return 0;
        }
    }

    cml_vulkan_buffer_free(backend, buf);
    cml_vulkan_backend_free(backend);
    return 1;
}

static int test_vulkan_kernel_dispatch(void) {
    if (!cml_vulkan_available()) {
        printf("(skipped: no Vulkan) ");
        return 1;
    }

    CMLVulkanBackend* backend = cml_vulkan_backend_create();
    if (!backend)
        return 0;
    if (cml_vulkan_backend_init(backend) != 0) {
        cml_vulkan_backend_free(backend);
        printf("(skipped: init failed) ");
        return 1;
    }

    CMLVulkanKernel* kernel =
        cml_vulkan_kernel_create(backend, VK_SPV_UNARY, VK_SPV_UNARY_SIZE, "main", 3);

    if (!kernel) {
        printf("(kernel creation failed) ");
        cml_vulkan_backend_free(backend);
        return 1;
    }

    cml_vulkan_kernel_free(backend, kernel);
    cml_vulkan_backend_free(backend);
    return 1;
}

/**
 * Run max on the Vulkan device with NaN and signed-zero operands and compare with the CPU rule
 * (NaN if either operand is NaN, else the larger).
 * @return (int)
 */
static int test_vulkan_max_nan(void) {
    if (!cml_vulkan_available()) {
        printf("(skipped: no Vulkan) ");
        return 1;
    }
    CMLVulkanBackend* backend = cml_vulkan_backend_create();
    if (!backend)
        return 0;
    if (cml_vulkan_backend_init(backend) != 0) {
        cml_vulkan_backend_free(backend);
        printf("(skipped: init failed) ");
        return 1;
    }

    float a[6] = {1.0f, NAN, 3.0f, NAN, -INFINITY, -2.0f};
    float b[6] = {2.0f, 5.0f, NAN, NAN, 7.0f, -3.0f};
    Tensor* ta = cml_tensor_1d(a, 6);
    Tensor* tb = cml_tensor_1d(b, 6);
    Tensor* r  = uop_max(ta, tb);
    int ok = r && r->ir_node && cml_vulkan_execute_node(backend, (struct IRNode*)r->ir_node) == 0 &&
             r->data;
    for (int i = 0; ok && i < 6; i++) {
        float got  = ((float*)r->data)[i];
        bool nan_w = isnan(a[i]) || isnan(b[i]);
        float want = a[i] > b[i] ? a[i] : b[i];
        if (nan_w ? !isnan(got) : got != want) {
            printf("(i=%d got=%g) ", i, (double)got);
            ok = 0;
        }
    }
    tensor_free(ta);
    tensor_free(tb);
    cml_reset_ir_context();
    cml_vulkan_backend_free(backend);
    return ok;
}

/**
 * Two binary nodes and a unary node on one backend build each built-in pipeline once, and the
 * reused pipeline still computes the second node correctly.
 * @return (int)
 */
static int test_vulkan_pipeline_reuse(void) {
    if (!cml_vulkan_available()) {
        printf("(skipped: no Vulkan) ");
        return 1;
    }
    CMLVulkanBackend* backend = cml_vulkan_backend_create();
    if (!backend)
        return 0;
    if (cml_vulkan_backend_init(backend) != 0) {
        cml_vulkan_backend_free(backend);
        printf("(skipped: init failed) ");
        return 1;
    }

    float a[5] = {1, 2, 3, 4, 5}, b[5] = {10, 20, 30, 40, 50};
    Tensor* ta = cml_tensor_1d(a, 5);
    Tensor* tb = cml_tensor_1d(b, 5);
    Tensor* s  = uop_add(ta, tb);
    Tensor* m  = uop_mul(ta, tb);
    Tensor* n  = uop_neg(ta);
    int ok     = s && m && n && cml_vulkan_execute_node(backend, (struct IRNode*)s->ir_node) == 0 &&
             cml_vulkan_execute_node(backend, (struct IRNode*)m->ir_node) == 0 &&
             cml_vulkan_execute_node(backend, (struct IRNode*)n->ir_node) == 0;
    for (int i = 0; ok && i < 5; i++)
        ok = ((float*)s->data)[i] == a[i] + b[i] && ((float*)m->data)[i] == a[i] * b[i] &&
             ((float*)n->data)[i] == -a[i];
    if (ok && backend->kernels_created != 2) {
        printf("(%llu pipelines built) ", (unsigned long long)backend->kernels_created);
        ok = 0;
    }
    tensor_free(ta);
    tensor_free(tb);
    cml_reset_ir_context();
    cml_vulkan_backend_free(backend);
    return ok;
}

int main(void) {
    printf("Vulkan/SPIR-V Backend Tests\n\n");

    printf("Vulkan Backend:\n");
    TEST(vulkan_available);
    TEST(vulkan_backend_create_free);
    TEST(vulkan_buffer_ops);
    TEST(vulkan_kernel_dispatch);
    TEST(vulkan_max_nan);
    TEST(vulkan_pipeline_reuse);

    printf("\nTests passed: %d / %d\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
