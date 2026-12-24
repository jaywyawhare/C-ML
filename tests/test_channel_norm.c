#include <math.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "core/onnx.h"
#include "ops/ir/aot.h"
#include "test_harness.h"

#define NUMEL (3 * 4 * 6 * 6)
#define CHANNELS 4

static float X0[NUMEL], W0[NUMEL];

/**
 * Backpropagate a weighted sum of y and copy the input, weight and bias gradients out.
 * @param y (Tensor*)
 * @param x (Tensor*)
 * @param p (Parameter* const*) - weight and bias, or NULL
 * @param grads (float*)
 * @param create_graph (bool)
 * @return (void)
 */
static void weighted_backward(Tensor* y, Tensor* x, Parameter* const* p, float* grads,
                              bool create_graph) {
    Tensor* w    = cml_tensor(W0, y->shape, y->ndim, &cpu_f32);
    Tensor* loss = cml_sum(cml_mul(y, w), -1, false);
    for (int i = 0; p && i < 2; i++)
        tensor_zero_grad(p[i]->tensor);
    cml_backward(loss, NULL, false, create_graph);
    copy_grad(grads, x, NUMEL);
    for (int i = 0; p && i < 2; i++)
        copy_grad(grads + NUMEL + i * CHANNELS, p[i]->tensor, CHANNELS);
}

/**
 * Forward x through a module and, with grads set, backpropagate a weighted sum of the output.
 * @param m (Module*)
 * @param p (Parameter* const*) - weight and bias, or NULL
 * @param out (float*)
 * @param grads (float*) - input, weight and bias gradients; NULL runs without a tape
 * @param create_graph (bool) - differentiate with primitive ops instead of the packed kernels
 * @return (int) - output elements
 */
static int run(Module* m, Parameter* const* p, float* out, float* grads, bool create_graph) {
    int shape[]      = {3, CHANNELS, 6, 6};
    Tensor* x        = cml_tensor(X0, shape, 4, &cpu_f32);
    x->requires_grad = grads != NULL;
    autograd_set_grad_mode(grads != NULL);
    Tensor* y = module_forward(m, x);
    autograd_set_grad_mode(true);
    int n             = (int)y->numel;
    const float* data = tensor_data_ptr(y);
    memcpy(out, data, (size_t)n * sizeof(float));
    if (grads)
        weighted_backward(y, x, p, grads, create_graph);
    cml_reset_ir_context();
    return n;
}

/**
 * The training kernels match the primitive ops forward and backward.
 * @param name (const char*)
 * @param m (Module*)
 * @param weight (Parameter*) - NULL for a module without parameters
 * @param bias (Parameter*)
 * @return (void)
 */
static void check_module(const char* name, Module* m, Parameter* weight, Parameter* bias) {
    enum { GRADS = NUMEL + 2 * CHANNELS };
    static float ref[NUMEL], got[NUMEL], packed[GRADS], primitive[GRADS];
    Parameter* p[2] = {weight, bias};
    memset(packed, 0, sizeof(packed));
    memset(primitive, 0, sizeof(primitive));
    for (int c = 0; weight && c < CHANNELS; c++) {
        ((float*)weight->tensor->data)[c] = 0.7f - 0.4f * (float)c;
        ((float*)bias->tensor->data)[c]   = 0.3f * (float)c - 0.5f;
    }
    int n = run(m, NULL, ref, NULL, false);
    run(m, weight ? p : NULL, got, packed, false);
    int same = arrays_close(got, ref, n, 5e-7f);
    run(m, weight ? p : NULL, got, primitive, true);
    printf("%s\n", name);
    CHECK("forward matches the primitive ops", same);
    CHECK("gradients match the primitive rules", arrays_close(packed, primitive, GRADS, 2e-5f));
    module_free(m);
}

/**
 * A taped forward still exports to ONNX and C, and can be differentiated after the export.
 * @param name (const char*)
 * @param m (Module*)
 * @param weight (Parameter*)
 * @param bias (Parameter*)
 * @return (void)
 */
static void check_exports(const char* name, Module* m, Parameter* weight, Parameter* bias) {
    enum { GRADS = NUMEL + 2 * CHANNELS };
    static float want[NUMEL], packed[GRADS], after[GRADS];
    Parameter* p[2] = {weight, bias};
    int shape[]     = {3, CHANNELS, 6, 6};
    run(m, p, want, packed, false);
    printf("%s\n", name);

    const char* path = test_tmp_path("cml_channel_norm.onnx");
    Tensor* x        = cml_tensor(X0, shape, 4, &cpu_f32);
    x->requires_grad = true;
    Tensor* y        = module_forward(m, x);
    int rc = cml_onnx_export_graph(y->ir_context, (Tensor*[]){x}, 1, (Tensor*[]){y}, 1, path);
    CHECK("exports to ONNX", rc == 0);
    weighted_backward(y, x, p, after, false);
    CHECK("exported graph differentiates", arrays_close(after, packed, GRADS, 2e-5f));
    CMLONNXModel* model = rc == 0 ? cml_onnx_load(path) : NULL;
    Tensor* out         = NULL;
    CHECK("ONNX model runs", model && cml_onnx_run(model, (Tensor*[]){x}, 1, &out, 1) == 0);
    CHECK("ONNX values match", out && arrays_close(tensor_data_ptr(out), want, NUMEL, 1e-5f));
    tensor_free(out);
    cml_onnx_free(model);
    remove(path);
    cml_reset_ir_context();

#ifdef CML_HAS_LLVM_BACKEND
    static float got[NUMEL];
    AOTCompileOptions opts = cml_aot_default_options();
    opts.include_weights   = true;
    const char* so         = test_tmp_path("cml_channel_norm.so");
    x                      = cml_tensor(X0, shape, 4, &cpu_f32);
    x->requires_grad       = true;
    CMLAOTModel* aot       = cml_aot_compile_module(m, x, so, &opts) == 0 ? cml_aot_load(so) : NULL;
    Tensor* t              = tensor_from_data(got, shape, 4, NULL);
    CHECK("AOT model runs", aot && cml_aot_execute(aot, (Tensor*[]){x}, 1, (Tensor*[]){t}, 1) == 0);
    CHECK("AOT values match", arrays_close(tensor_data_ptr(t), want, NUMEL, 1e-5f));
    cml_aot_free(aot);
    tensor_free(t);
    remove(so);
    cml_reset_ir_context();
#endif
    module_free(m);
}

int main(void) {
    cml_init();
    for (int i = 0; i < NUMEL; i++) {
        X0[i] = 0.25f * (float)((i * 37) % 23 - 11);
        W0[i] = 0.1f * (float)((i * 29) % 17 - 8);
    }
    const DType f32      = DTYPE_FLOAT32;
    const DeviceType cpu = DEVICE_CPU;
    BatchNorm2d* bn      = cml_nn_batchnorm2d(CHANNELS, 1e-5f, 0.1f, true, true, f32, cpu);
    check_module("batch norm", (Module*)bn, bn->weight, bn->bias);
    InstanceNorm2d* in = cml_nn_instancenorm2d(CHANNELS, 1e-5f, true, f32, cpu);
    check_module("instance norm", (Module*)in, in->weight, in->bias);
    for (int groups = 1; groups <= CHANNELS; groups *= 2) {
        GroupNorm* gn = cml_nn_groupnorm(groups, CHANNELS, 1e-5f, true, f32, cpu);
        check_module("group norm", (Module*)gn, gn->weight, gn->bias);
    }
    bn = cml_nn_batchnorm2d(CHANNELS, 1e-5f, 0.1f, true, true, f32, cpu);
    check_exports("batch norm export", (Module*)bn, bn->weight, bn->bias);
    GroupNorm* gn = cml_nn_groupnorm(2, CHANNELS, 1e-5f, true, f32, cpu);
    check_exports("group norm export", (Module*)gn, gn->weight, gn->bias);
    check_module("tiled max pool", (Module*)cml_nn_maxpool2d(2, 2, 0, 1, false), NULL, NULL);
    check_module("overlapping max pool", (Module*)cml_nn_maxpool2d(3, 2, 1, 1, false), NULL, NULL);
    return TEST_SUMMARY();
}
