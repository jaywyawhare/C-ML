#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "test_require.h"

#include "ops/ir/gpu/webgpu_backend.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "alloc/cml_allocator.h"

static void test_wgsl_generate_add(void) {
    printf("  test_wgsl_generate_add...");

    /* Create a mock IRNode for UOP_ADD */
    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type = UOP_ADD;

    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);

    /* Verify the generated WGSL contains expected tokens */
    REQUIRE(strstr(wgsl, "@compute") != NULL);
    REQUIRE(strstr(wgsl, "@workgroup_size") != NULL);
    REQUIRE(strstr(wgsl, "var<storage") != NULL);
    REQUIRE(strstr(wgsl, "@binding(0)") != NULL);
    REQUIRE(strstr(wgsl, "@binding(1)") != NULL);
    REQUIRE(strstr(wgsl, "result") != NULL);

    printf(" (generated %zu bytes) ", strlen(wgsl));
    cml_free(wgsl);
    printf("PASS\n");
}

/* WGSL is a non-C renderer: its op expressions use WGSL-only syntax that is
 * INVALID C, so it cannot share the cstyle (C-expression) op table. This
 * validates each such op renders its WGSL form, which doubles as the concrete
 * demonstration that a cstyle migration would emit broken shaders. */
static void test_wgsl_is_not_c(void) {
    printf("  test_wgsl_is_not_c...");
    struct IRNode node;

    /* CMPLT: WGSL has no C cast -- uses select(), not (float)(...). */
    memset(&node, 0, sizeof(node));
    node.type  = UOP_CMPLT;
    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "select(") != NULL);
    REQUIRE(strstr(wgsl, "(float)") == NULL); /* the cstyle form is invalid WGSL */
    cml_free(wgsl);

    /* ABS: WGSL uses abs(), not C's fabs(). */
    memset(&node, 0, sizeof(node));
    node.type = UOP_ABS;
    wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "abs(a[idx])") != NULL);
    REQUIRE(strstr(wgsl, "fabs(") == NULL);
    cml_free(wgsl);

    /* f32 storage type and no C `1.0f` literal suffix. */
    memset(&node, 0, sizeof(node));
    node.type = UOP_RECIP;
    wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "array<f32>") != NULL);
    REQUIRE(strstr(wgsl, "1.0f") == NULL); /* WGSL f32 literal is 1.0, not 1.0f */
    cml_free(wgsl);

    printf("PASS\n");
}

static void test_wgsl_generate_mul(void) {
    printf("  test_wgsl_generate_mul...");

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type = UOP_MUL;

    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);

    /* Should still produce valid WGSL with compute shader structure */
    REQUIRE(strstr(wgsl, "@compute") != NULL);
    REQUIRE(strstr(wgsl, "@workgroup_size") != NULL);

    cml_free(wgsl);
    printf(" PASS\n");
}

static void test_wgsl_generate_exp(void) {
    printf("  test_wgsl_generate_exp...");

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type = UOP_EXP;

    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);

    /* Unary op should still produce valid WGSL */
    REQUIRE(strstr(wgsl, "@compute") != NULL);
    REQUIRE(strstr(wgsl, "@workgroup_size") != NULL);

    cml_free(wgsl);
    printf(" PASS\n");
}

static void test_webgpu_availability(void) {
    printf("  test_webgpu_availability...");
    /* Just call, verify it returns without crashing */
    bool available = cml_webgpu_available();
    printf(" available=%s", available ? "true" : "false");
    printf(" PASS\n");
}

#ifdef CML_HAS_WEBGPU
static void test_webgpu_backend_lifecycle(void) {
    printf("  test_webgpu_backend_lifecycle...");

    CMLWebGPUBackend* backend = cml_webgpu_backend_create();
    REQUIRE(backend != NULL);
    REQUIRE(backend->initialized == false);

    int ret = cml_webgpu_backend_init(backend);
    if (ret == 0) {
        REQUIRE(backend->initialized == true);
        REQUIRE(backend->device != NULL);
        REQUIRE(backend->queue != NULL);

        /* Test buffer alloc/free */
        void* buf = cml_webgpu_alloc(backend, 256 * sizeof(float));
        REQUIRE(buf != NULL);
        cml_webgpu_free(backend, buf);
    } else {
        printf(" (init failed, no WebGPU device) ");
    }

    cml_webgpu_backend_free(backend);
    printf(" PASS\n");
}
#endif

int main(void) {
    printf("WebGPU Backend Tests\n");

    /* WGSL codegen tests do not require a WebGPU device */
    test_wgsl_generate_add();
    test_wgsl_is_not_c();
    test_wgsl_generate_mul();
    test_wgsl_generate_exp();
    test_webgpu_availability();

#ifdef CML_HAS_WEBGPU
    test_webgpu_backend_lifecycle();
#else
    printf("  WebGPU device tests skipped (CML_HAS_WEBGPU not defined)\n");
#endif

    printf("All WebGPU backend tests passed.\n");
    return 0;
}
