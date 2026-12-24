#include <math.h>
#include <stdio.h>
#include "nn/state.h"
#include "module_params.h"
#include "test_harness.h"

static int test_ema(void) {
    Module* m = (Module*)cml_nn_linear(3, 2, DTYPE_FLOAT32, DEVICE_CPU, true);
    set_all(m, 1.0f);
    CMLWeightAvg* wa = cml_weight_avg_create(m, 0.9f);
    set_all(m, 2.0f);
    cml_weight_avg_update_ema(wa, m);
    int ok = fabsf(first_param(m) - 2.0f) < 1e-6f;
    cml_weight_avg_copy_to(wa, m);
    ok &= fabsf(first_param(m) - 1.1f) < 1e-5f;
    cml_weight_avg_free(wa);
    module_free(m);
    return ok;
}

static int test_swa(void) {
    Module* m = (Module*)cml_nn_linear(3, 2, DTYPE_FLOAT32, DEVICE_CPU, true);
    set_all(m, 2.0f);
    CMLWeightAvg* wa = cml_weight_avg_create(m, 0.0f);
    set_all(m, 4.0f);
    cml_weight_avg_update_swa(wa, m);
    set_all(m, 6.0f);
    cml_weight_avg_update_swa(wa, m);
    set_all(m, 8.0f);
    cml_weight_avg_update_swa(wa, m);
    cml_weight_avg_copy_to(wa, m);
    int ok = fabsf(first_param(m) - 6.0f) < 1e-5f;
    cml_weight_avg_free(wa);
    module_free(m);
    return ok;
}

static int test_rejects_null(void) {
    return cml_weight_avg_create(NULL, 0.9f) == NULL && cml_weight_avg_copy_to(NULL, NULL) == -1;
}

int main(void) {
    cml_init();
    printf("=== EMA / SWA weight averaging ===\n");
    TEST(ema);
    TEST(swa);
    TEST(rejects_null);
    cml_cleanup();
    return TEST_SUMMARY();
}
