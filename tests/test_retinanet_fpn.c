#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cml.h"
#include "zoo/retinanet.h"
#include "test_harness.h"

static int test_retinanet_multilevel_output(void) {
    RetinaNetConfig cfg = cml_zoo_retinanet_default_config();
    cfg.num_classes     = 4;
    cfg.num_anchors     = 3;
    Module* net         = cml_zoo_retinanet_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!net)
        return 0;

    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[4]  = {1, 3, 64, 64};
    Tensor* input = tensor_randn(shape, 4, &tc);
    int ok        = input != NULL;

    if (ok) {
        Tensor* out = module_forward(net, input);
        ok          = out != NULL;
        if (ok) {
            tensor_ensure_executed(out);
            ok = out->ndim == 3 && out->shape[0] == 1 &&
                 out->shape[1] == (8 * 8 + 4 * 4 + 2 * 2 + 1 + 1) * cfg.num_anchors &&
                 out->shape[2] == cfg.num_classes + 4;
        }
        tensor_free(input);
    }
    module_free(net);
    return ok;
}

static int test_retinanet_all_levels_deterministic(void) {
    RetinaNetConfig cfg = cml_zoo_retinanet_default_config();
    cfg.num_classes     = 2;
    cfg.num_anchors     = 1;
    cfg.fpn_channels    = 8;
    Module* net         = cml_zoo_retinanet_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!net)
        return 0;
    module_set_training(net, false);

    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[4]  = {2, 3, 128, 96};
    Tensor* input = tensor_randn(shape, 4, &tc);
    Tensor* a     = input ? module_forward(net, input) : NULL;
    Tensor* b     = input ? module_forward(net, input) : NULL;
    int rows      = 16 * 12 + 8 * 6 + 4 * 3 + 2 * 2 + 1 * 1;
    int ok        = a && b && tensor_ensure_executed(a) == 0 && tensor_ensure_executed(b) == 0 &&
             a->ndim == 3 && a->shape[0] == 2 && a->shape[1] == rows && a->shape[2] == 6 &&
             memcmp(tensor_data_ptr(a), tensor_data_ptr(b), a->numel * sizeof(float)) == 0;
    const float* d = ok ? (const float*)tensor_data_ptr(a) : NULL;
    float prior    = -logf(99.0f);
    for (int r = 0; ok && r < 2 * rows; r++)
        ok = isfinite(d[r * 6 + 4]) && fabsf(d[r * 6] - prior) < 0.5f;
    tensor_free(input);
    module_free(net);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    cml_init();
    printf("=== RetinaNet multi-level FPN head ===\n");
    TEST(retinanet_multilevel_output);
    TEST(retinanet_all_levels_deterministic);
    cml_cleanup();
    return TEST_SUMMARY();
}
