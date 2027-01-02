#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "ops/ir/ir.h"
#include "core/onnx.h"
#include "test_harness.h"

#define APPROX(a, b) (fabsf((float)(a) - (float)(b)) < 2e-4f)

/**
 * Read an exported model back and delete its file.
 * @param path (const char*)
 * @return (CMLONNXModel*)
 */
static CMLONNXModel* reimport(const char* path) {
    size_t len         = 0;
    unsigned char* buf = NULL;
    FILE* f            = fopen(path, "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        len = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        buf = malloc(len);
        if (buf && fread(buf, 1, len, f) != len) {
            free(buf);
            buf = NULL;
        }
        fclose(f);
    }
    remove(path);
    CHECK("model file readable", buf != NULL);
    CMLONNXModel* m = buf ? cml_onnx_load_buffer(buf, len) : NULL;
    CHECK("reimport succeeded", m != NULL);
    free(buf);
    return m;
}

static bool last_op_is(const CMLONNXModel* m, const char* op_type) {
    int last = m->graph.num_nodes - 1;
    return last >= 0 && strcmp(m->graph.nodes[last].op_type, op_type) == 0;
}

/**
 * matmul -> add bias -> relu : the canonical small graph
 * @return (void)
 */
static void test_roundtrip_matmul_add_relu(void) {
    printf("Test: export/import/run round-trip (MatMul+Add+Relu)\n");

    const char* path = test_tmp_path("cml_onnx_rt.onnx");

    float xd[6]  = {1, -2, 3, -4, 5, -6};
    float wd[12] = {
        0.1f, 0.2f, 0.3f, 0.4f, -0.5f, 0.6f, -0.7f, 0.8f, 0.9f, -1.0f, 1.1f, -1.2f,
    };
    float bd[4]  = {0.5f, -0.5f, 0.25f, -0.25f};
    int xshape[] = {2, 3}, wshape[] = {3, 4}, bshape[] = {4};
    TensorConfig cfg = {0};

    Tensor* X = tensor_from_data(xd, xshape, 2, &cfg);
    Tensor* W = tensor_from_data(wd, wshape, 2, &cfg);
    Tensor* B = tensor_from_data(bd, bshape, 1, &cfg);
    CHECK("leaves created", X && W && B);

    Tensor* Y = uop_matmul(X, W);
    Tensor* Z = uop_add(Y, B);
    Tensor* R = uop_relu(Z);

    int rc = cml_onnx_export_graph(R->ir_context, (Tensor*[]){X}, 1, (Tensor*[]){R}, 1, path);
    CHECK("export succeeded", rc == 0);

    float x2d[6] = {-1.5f, 2.5f, -0.5f, 0.25f, -0.75f, 1.25f};
    float ref[8];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++) {
            float acc = bd[j];
            for (int k = 0; k < 3; k++)
                acc += x2d[i * 3 + k] * wd[k * 4 + j];
            ref[i * 4 + j] = acc > 0 ? acc : 0;
        }

    CMLONNXModel* m = reimport(path);

    if (m) {
        CHECK("node count preserved", m->graph.num_nodes == 3);
        CHECK("initializer count", m->graph.num_initializers == 2);
        CHECK("input count", m->graph.num_inputs == 1);
        CHECK("output count", m->graph.num_outputs == 1);

        Tensor* in_t = tensor_empty(xshape, 2, &cfg);
        memcpy(in_t->data, x2d, sizeof(x2d));
        Tensor* out_t = NULL;
        int rrc       = cml_onnx_run(m, (Tensor*[]){in_t}, 1, &out_t, 1);
        CHECK("onnx run succeeded", rrc == 0);
        if (rrc == 0 && out_t) {
            tensor_ensure_executed(out_t);
            float* od = (float*)out_t->data;
            int ok    = od != NULL;
            if (ok)
                for (int i = 0; i < 8 && ok; i++)
                    ok = APPROX(od[i], ref[i]);
            CHECK("round-trip values match eager result", ok);
        }
        tensor_free(out_t);
        tensor_free(in_t);
        cml_onnx_free(m);
    }

    tensor_free(X);
    tensor_free(W);
    tensor_free(B);
    cml_reset_ir_context();
}

/**
 * Gemm export: UOP_LINEAR must become transB=1 Gemm with fused bias
 * @return (void)
 */
static void test_roundtrip_linear(void) {
    printf("Test: export/import/run round-trip (Linear as Gemm)\n");

    const char* path = test_tmp_path("cml_onnx_lin.onnx");
    const int K = 4, N = 3;

    static float wd[12], bd[3];
    for (int i = 0; i < 12; i++)
        wd[i] = (float)((i % 7) - 3) / 7.0f;
    for (int i = 0; i < 3; i++)
        bd[i] = (float)(i - 1) / 3.0f;
    int wshape[] = {N, K}, bshape[] = {N};
    TensorConfig cfg = {0};
    Tensor* W        = tensor_from_data(wd, wshape, 2, &cfg);
    Tensor* Bt       = tensor_from_data(bd, bshape, 1, &cfg);
    CHECK("linear weights created", W && Bt);

    int xshape[] = {2, 4};
    Tensor* X    = uop_fill(xshape, 2, 0.5f);
    Tensor* Y    = uop_linear(X, W, Bt);
    CHECK("linear built", Y != NULL);

    int rc = cml_onnx_export_graph(X->ir_context, NULL, 0, (Tensor*[]){Y}, 1, path);
    CHECK("linear export succeeded", rc == 0);

    CMLONNXModel* m = reimport(path);
    if (m) {
        int last = m->graph.num_nodes - 1;
        CHECK("final op is Gemm", last_op_is(m, "Gemm"));
        int transb = -1;
        if (last >= 0)
            for (int i = 0; i < m->graph.nodes[last].num_attrs; i++) {
                if (strcmp(m->graph.nodes[last].attrs[i].name, "transB") == 0)
                    transb = (int)m->graph.nodes[last].attrs[i].value.i;
            }
        CHECK("Gemm carries transB=1", transb == 1);
        cml_onnx_free(m);
    }

    tensor_free(W);
    tensor_free(Bt);
    cml_reset_ir_context();
}

/**
 * Check that a partial-range Flatten exports as a Reshape.
 * @return (void)
 */
static void test_partial_flatten_lowers_to_reshape(void) {
    printf("Test: partial-range Flatten exports as Reshape\n");

    const char* path = test_tmp_path("cml_onnx_flat.onnx");

    int xshape[]     = {2, 3, 4, 5};
    TensorConfig cfg = {0};
    static float xd[120];
    for (int i = 0; i < 120; i++)
        xd[i] = (float)i * 0.5f;
    Tensor* X = tensor_from_data(xd, xshape, 4, &cfg);
    Tensor* F = uop_flatten(X, 1, 2);
    CHECK("partial flatten built", F != NULL);
    CHECK("flatten output rank is 3", F && F->ndim == 3);
    if (F)
        CHECK("flatten output shape is [2,12,5]",
              F->shape[0] == 2 && F->shape[1] == 12 && F->shape[2] == 5);

    int rc = cml_onnx_export_graph(F->ir_context, (Tensor*[]){X}, 1, (Tensor*[]){F}, 1, path);
    CHECK("partial flatten export succeeded", rc == 0);

    CMLONNXModel* m = reimport(path);

    if (m) {
        int last = m->graph.num_nodes - 1;
        CHECK("final op is Reshape", last_op_is(m, "Reshape"));
        CHECK("shape initializer emitted", m->graph.num_initializers >= 1);
        CHECK("Reshape has two inputs", last >= 0 && m->graph.nodes[last].num_inputs == 2);

        Tensor* in_t  = tensor_from_data(xd, xshape, 4, &cfg);
        Tensor* out_t = NULL;
        int rrc       = cml_onnx_run(m, (Tensor*[]){in_t}, 1, &out_t, 1);
        CHECK("onnx run succeeded", rrc == 0);
        if (rrc == 0 && out_t) {
            CHECK("reshaped shape is [2,12,5]", out_t->ndim == 3 && out_t->shape[0] == 2 &&
                                                    out_t->shape[1] == 12 && out_t->shape[2] == 5);
            tensor_ensure_executed(out_t);
            float* od = (float*)out_t->data;
            int ok    = od != NULL && out_t->numel == 120;
            for (size_t i = 0; ok && i < out_t->numel; i++)
                ok = APPROX(od[i], xd[i]);
            CHECK("values preserved through the reshape", ok);
        }
        tensor_free(out_t);
        tensor_free(in_t);
        cml_onnx_free(m);
    }

    tensor_free(X);
    cml_reset_ir_context();
}

/**
 * A flatten that does run to the last dim keeps the cheaper plain Flatten.
 * @return (void)
 */
static void test_full_flatten_stays_flatten(void) {
    printf("Test: flatten-to-end still exports as Flatten\n");

    const char* path = test_tmp_path("cml_onnx_flat_full.onnx");
    int xshape[]     = {2, 3, 4};
    TensorConfig cfg = {0};
    static float xd2[24];
    for (int i = 0; i < 24; i++)
        xd2[i] = (float)i;
    Tensor* X = tensor_from_data(xd2, xshape, 3, &cfg);
    Tensor* F = uop_flatten(X, 1, 2);
    CHECK("full flatten built", F != NULL && F->ndim == 2);

    int rc = cml_onnx_export_graph(F->ir_context, (Tensor*[]){X}, 1, (Tensor*[]){F}, 1, path);
    CHECK("full flatten export succeeded", rc == 0);

    CMLONNXModel* m = reimport(path);
    if (m) {
        CHECK("final op is Flatten", last_op_is(m, "Flatten"));
        cml_onnx_free(m);
    }

    tensor_free(X);
    cml_reset_ir_context();
}

/**
 * Check a MaxPool export/import/run round-trip on the unexecuted graph.
 * @return (void)
 */
static void test_roundtrip_maxpool(void) {
    printf("Test: export/import/run round-trip (MaxPool 2x2 stride 2)\n");

    const char* path = test_tmp_path("cml_onnx_pool.onnx");
    TensorConfig cfg = {0};
    int xshape[]     = {1, 1, 4, 4};
    static float xd[16];
    for (int i = 0; i < 16; i++)
        xd[i] = (float)i;

    Tensor* X        = tensor_from_data(xd, xshape, 4, &cfg);
    Pool2DParams p   = {0};
    p.kernel_size[0] = p.kernel_size[1] = 2;
    p.stride[0] = p.stride[1] = 2;
    p.dilation[0] = p.dilation[1] = 1;
    Tensor* Y                     = uop_maxpool2d(X, &p);
    CHECK("maxpool built", Y != NULL && Y->ndim == 4);

    int rc = cml_onnx_export_graph(Y->ir_context, (Tensor*[]){X}, 1, (Tensor*[]){Y}, 1, path);
    CHECK("maxpool export succeeded", rc == 0);

    CMLONNXModel* m = reimport(path);

    if (m) {
        CHECK("op is MaxPool", last_op_is(m, "MaxPool"));

        Tensor* in_t  = tensor_from_data(xd, xshape, 4, &cfg);
        Tensor* out_t = NULL;
        int rrc       = cml_onnx_run(m, (Tensor*[]){in_t}, 1, &out_t, 1);
        CHECK("onnx run succeeded", rrc == 0);
        if (rrc == 0 && out_t) {
            CHECK("pooled shape is [1,1,2,2] (windowed, not global)",
                  out_t->ndim == 4 && out_t->shape[2] == 2 && out_t->shape[3] == 2);
            tensor_ensure_executed(out_t);
            float* od    = (float*)out_t->data;
            float ref[4] = {5, 7, 13, 15};
            int ok       = od != NULL && out_t->numel == 4;
            for (int i = 0; i < 4 && ok; i++)
                ok = APPROX(od[i], ref[i]);
            CHECK("pooled values match", ok);
        }
        tensor_free(out_t);
        tensor_free(in_t);
        cml_onnx_free(m);
    }

    tensor_free(X);
    cml_reset_ir_context();
}

/**
 * Softmax over every axis survives an export and reimport with the values the kernels produce.
 * @return (void)
 */
static void test_roundtrip_softmax(void) {
    printf("Test: export/import/run round-trip (Softmax over each axis)\n");
    int shape[] = {2, 3, 4};
    float xd[24];
    for (int i = 0; i < 24; i++)
        xd[i] = (float)((i * 7) % 11) * 0.3f - 1.0f;
    TensorConfig cfg = {0};

    for (int dim = 0; dim < 3; dim++) {
        const char* path = test_tmp_path("cml_onnx_softmax.onnx");
        Tensor* x        = tensor_from_data(xd, shape, 3, &cfg);
        Tensor* y        = uop_softmax(x, dim);
        int rc = cml_onnx_export_graph(y->ir_context, (Tensor*[]){x}, 1, (Tensor*[]){y}, 1, path);
        CHECK("export succeeded", rc == 0);
        CMLONNXModel* m = rc == 0 ? reimport(path) : NULL;
        Tensor* out     = NULL;
        CHECK("onnx run succeeded", m && cml_onnx_run(m, (Tensor*[]){x}, 1, &out, 1) == 0);
        const float *got = out ? tensor_data_ptr(out) : NULL, *want = tensor_data_ptr(y);
        bool ok = got && want;
        for (int i = 0; i < 24 && ok; i++)
            ok = APPROX(got[i], want[i]);
        CHECK("round-trip values match", ok);
        tensor_free(out);
        tensor_free(y);
        tensor_free(x);
        cml_onnx_free(m);
    }
}

/**
 * A graph large enough to use the name and tensor indexes keeps names unique and values intact.
 * @return (void)
 */
static void test_roundtrip_indexed_names(void) {
    printf("Test: export/import round-trip with many named tensors\n");
    const char* path = test_tmp_path("cml_onnx_names.onnx");
    float xd[2] = {1.0f, 2.0f}, wd[2] = {0.5f, 0.25f};
    int shape[1] = {2};
    Tensor* x    = tensor_from_data(xd, shape, 1, &(TensorConfig){0});
    Tensor* w    = tensor_from_data(wd, shape, 1, &(TensorConfig){0});
    Tensor* y    = x;
    float ref[2] = {1.0f, 2.0f};
    for (int i = 0; i < 40; i++) {
        y = uop_add(uop_neg(uop_neg(y)), w);
        for (int k = 0; k < 2; k++)
            ref[k] += wd[k];
    }
    CHECK("export succeeded",
          cml_onnx_export_graph((struct CMLGraph*)y->ir_context, &x, 1, &y, 1, path) == 0);

    CMLONNXModel* m = reimport(path);
    if (m) {
        int clashes = 0;
        for (int i = 0; i < m->graph.num_nodes; i++)
            for (int j = 0; j < i; j++)
                clashes += strcmp(m->graph.nodes[i].outputs[0], m->graph.nodes[j].outputs[0]) == 0;
        CHECK("node output names are unique", clashes == 0);
        Tensor* out = NULL;
        CHECK("run succeeded", cml_onnx_run(m, &x, 1, &out, 1) == 0);
        CHECK("values match", out && APPROX(((float*)tensor_data_ptr(out))[0] / ref[0], 1.0f) &&
                                  APPROX(((float*)tensor_data_ptr(out))[1] / ref[1], 1.0f));
        tensor_free(out);
        cml_onnx_free(m);
    }
    cml_reset_ir_context();
}

int main(void) {
    printf("=== ONNX Export Tests ===\n\n");

    test_roundtrip_matmul_add_relu();
    test_roundtrip_linear();
    test_partial_flatten_lowers_to_reshape();
    test_full_flatten_stays_flatten();
    test_roundtrip_maxpool();
    test_roundtrip_softmax();
    test_roundtrip_indexed_names();

    return TEST_SUMMARY();
}
