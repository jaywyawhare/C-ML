#include <math.h>
#include <stdio.h>
#include <string.h>
#include "cml.h"
#include "ops/uops.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/execution.h"
#include "test_harness.h"

/**
 * Fill a tensor's data with a deterministic signed pattern.
 * @param t (Tensor*)
 * @param seed (int)
 * @return (void)
 */
static void fill_pattern(Tensor* t, int seed) {
    float* d = (float*)tensor_data_ptr(t);
    for (size_t i = 0; i < t->numel; i++)
        d[i] = (float)((int)((i * 7 + (size_t)seed * 13) % 17) - 8) * 0.125f;
}

/**
 * Build relu(A@B + bias) with bias on either side; check it fused into one matmul, matches an
 * unfused matmul plus host bias+relu bit for bit, and a later plain A@B is not served the fused
 * node.
 * @param bias_first (bool)
 * @param fused (int*)
 * @return (int)
 */
static int epilogue_case(bool bias_first, int* fused) {
    int M = 37, K = 19, N = 23;
    int as[] = {M, K}, bs[] = {K, N}, cs[] = {1, N};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* A    = tensor_empty(as, 2, &cfg);
    Tensor* B    = tensor_empty(bs, 2, &cfg);
    Tensor* bias = tensor_empty(cs, 2, &cfg);
    fill_pattern(A, 1);
    fill_pattern(B, 2);
    fill_pattern(bias, 3);

    Tensor* ref = tensor_matmul(A, B);
    float plain[37 * 23], want[37 * 23];
    memcpy(plain, tensor_data_ptr(ref), sizeof(plain));
    tensor_free(ref);
    cml_reset_ir_context();
    const float* bd = (const float*)bias->data;
    for (int i = 0; i < M * N; i++) {
        float v = bias_first ? bd[i % N] + plain[i] : plain[i] + bd[i % N];
        want[i] = v < 0.0f ? 0.0f : v;
    }

    Tensor* mm    = tensor_matmul(A, B);
    Tensor* sum   = bias_first ? tensor_add(bias, mm) : tensor_add(mm, bias);
    Tensor* out   = tensor_relu(sum);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_decompose(ir);
    cml_ir_fuse_elementwise(ir);
    *fused          = cml_ir_fuse_into_consumers(ir);
    const float* od = (const float*)tensor_data_ptr(out);
    int ok          = od && memcmp(od, want, sizeof(want)) == 0;
    Tensor* again   = tensor_matmul(A, B);
    const float* ad = (const float*)tensor_data_ptr(again);
    ok              = ok && ad && memcmp(ad, plain, sizeof(plain)) == 0;

    tensor_free(again);
    tensor_free(out);
    tensor_free(sum);
    tensor_free(mm);
    tensor_free(A);
    tensor_free(B);
    tensor_free(bias);
    cml_reset_ir_context();
    return ok;
}

/**
 * Check a broadcast binary op against a scalar reference for both operand orders.
 * @param op (int)
 * @return (int)
 */
static int bcast_case(int op) {
    int xs[] = {2, 3, 4}, ys[] = {4}, rs[] = {1, 4};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* x   = tensor_empty(xs, 3, &cfg);
    Tensor* y   = tensor_empty(ys, 1, &cfg);
    Tensor* row = tensor_empty(rs, 2, &cfg);
    fill_pattern(x, 4);
    fill_pattern(y, 5);
    fill_pattern(row, 6);
    for (size_t i = 0; i < y->numel; i++)
        ((float*)y->data)[i] += 3.0f;
    for (size_t i = 0; i < row->numel; i++)
        ((float*)row->data)[i] += 3.0f;

    Tensor* xy       = op == 0 ? tensor_sub(x, y) : tensor_div(x, y);
    Tensor* rx       = op == 0 ? tensor_sub(row, x) : tensor_div(row, x);
    const float* xd  = (const float*)x->data;
    const float* yd  = (const float*)y->data;
    const float* rd  = (const float*)row->data;
    const float* xyd = (const float*)tensor_data_ptr(xy);
    const float* rxd = (const float*)tensor_data_ptr(rx);
    int ok           = xyd && rxd;
    for (int i = 0; ok && i < 24; i++) {
        float a = op == 0 ? xd[i] - yd[i % 4] : xd[i] / yd[i % 4];
        float b = op == 0 ? rd[i % 4] - xd[i] : rd[i % 4] / xd[i];
        ok      = memcmp(&a, &xyd[i], 4) == 0 && (xd[i] == 0.0f || memcmp(&b, &rxd[i], 4) == 0);
    }
    tensor_free(xy);
    tensor_free(rx);
    tensor_free(x);
    tensor_free(y);
    tensor_free(row);
    cml_reset_ir_context();
    return ok;
}

/**
 * Fold a 2-D transpose into a matmul (optionally with a bias+relu epilogue) and check it against a
 * host reference, with the PERMUTE node gone from the graph.
 * @param trans_a (bool)
 * @param epilogue (bool)
 * @return (int)
 */
static int transpose_case(bool trans_a, bool epilogue) {
    int M = 29, K = 17, N = 21;
    int as[] = {trans_a ? K : M, trans_a ? M : K}, bs[] = {trans_a ? K : N, trans_a ? N : K};
    int cs[]         = {1, N};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* A    = tensor_empty(as, 2, &cfg);
    Tensor* B    = tensor_empty(bs, 2, &cfg);
    Tensor* bias = tensor_empty(cs, 2, &cfg);
    fill_pattern(A, 4);
    fill_pattern(B, 5);
    fill_pattern(bias, 6);
    const float* ad = (const float*)A->data;
    const float* bd = (const float*)B->data;
    float want[29 * 21];
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)(trans_a ? ad[k * M + i] : ad[i * K + k]) *
                       (double)(trans_a ? bd[k * N + j] : bd[j * K + k]);
            if (epilogue) {
                acc += ((const float*)bias->data)[j];
                acc = acc < 0.0 ? 0.0 : acc;
            }
            want[i * N + j] = (float)acc;
        }

    Tensor* mm    = trans_a ? tensor_matmul(cml_transpose(A, 0, 1), B)
                            : tensor_matmul(A, cml_transpose(B, 0, 1));
    Tensor* out   = epilogue ? tensor_relu(tensor_add(mm, bias)) : mm;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_decompose(ir);
    cml_ir_fuse_elementwise(ir);
    int folds = cml_ir_fuse_into_consumers(ir);
    int ok    = folds == (epilogue ? 2 : 1);
    for (struct IRNode* p = ir->head; p; p = p->next)
        ok = ok && p->type != UOP_PERMUTE;
    const float* od = (const float*)tensor_data_ptr(out);
    for (int i = 0; ok && i < M * N; i++)
        ok = od && fabsf(od[i] - want[i]) <= 1e-4f * (1.0f + fabsf(want[i]));
    cml_reset_ir_context();
    tensor_free(A);
    tensor_free(B);
    tensor_free(bias);
    return ok;
}

/**
 * An epilogue operand created after the matmul is read after it is computed.
 * @return (int)
 */
static int test_late_operand(void) {
    float av[] = {1, 0, 0, 2}, wv[] = {1, 2, 3, 4}, half = 0.5f;
    int one = 1, sh[] = {2, 2};
    Tensor* mm  = uop_matmul(cml_tensor_2d(av, 2, 2), cml_tensor_2d(wv, 2, 2));
    Tensor* w   = uop_const(wv, sizeof(wv), sh, 2, DTYPE_FLOAT32, DEVICE_CPU);
    Tensor* k   = uop_const(&half, sizeof(half), &one, 1, DTYPE_FLOAT32, DEVICE_CPU);
    Tensor* out = uop_add(w, uop_mul(mm, k));
    int ok      = tensor_get_float(out, 0) == 1.5f && tensor_get_float(out, 1) == 3.0f &&
             tensor_get_float(out, 2) == 6.0f && tensor_get_float(out, 3) == 8.0f;
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    cml_init();
    printf("test_matmul_epilogue\n\n");
    int fused = 0;
    CHECK("bias+relu epilogue matches unfused", epilogue_case(false, &fused));
    CHECK("bias+relu fuses into the matmul", fused == 1);
    CHECK("bias-first epilogue matches unfused", epilogue_case(true, &fused));
    CHECK("bias-first add fuses into the matmul", fused == 1);
    CHECK("trailing broadcast sub, both operand orders", bcast_case(0));
    CHECK("trailing broadcast div, both operand orders", bcast_case(1));
    CHECK("x @ W.T reads W in place", transpose_case(false, false));
    CHECK("x.T @ y reads x in place", transpose_case(true, false));
    CHECK("x @ W.T with bias+relu epilogue", transpose_case(false, true));
    CHECK("operand created after the matmul", test_late_operand());
    return TEST_SUMMARY();
}
