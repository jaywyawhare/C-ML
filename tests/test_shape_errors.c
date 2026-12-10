#include "cml.h"
#include "autograd/forward_ops.h"
#include "ops/ir/ir.h"
#include "test_require.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/**
 * Float32 CPU tensor of the given shape filled with a deterministic ramp.
 * @param shape (const int*)
 * @param ndim (int)
 * @param seed (float)
 * @return (Tensor*)
 */
static Tensor* ramp(const int* shape, int ndim, float seed) {
    TensorConfig c = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_zeros((int*)shape, ndim, &c);
    REQUIRE(t);
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, seed + 0.25f * (float)(i % 13) - 0.5f * (float)(i % 3));
    return t;
}

/**
 * True when the last recorded error mentions every given substring.
 * @param a (const char*)
 * @param b (const char*)
 * @return (int)
 */
static int last_error_mentions(const char* a, const char* b) {
    const char* msg = cml_get_last_error();
    return msg && strstr(msg, a) && strstr(msg, b);
}

/**
 * Check r has shape want and matches a naive batched matmul (batch stride 0 = shared matrix).
 * @param r (Tensor*)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param want (const int*)
 * @param want_ndim (int)
 * @param a_stride (int)
 * @param b_stride (int)
 * @return (void)
 */
static void check_matmul(Tensor* r, Tensor* a, Tensor* b, const int* want, int want_ndim,
                         int a_stride, int b_stride) {
    REQUIRE(r);
    REQUIRE(r->ndim == want_ndim);
    for (int i = 0; i < want_ndim; i++)
        REQUIRE(r->shape[i] == want[i]);
    tensor_ensure_executed(r);
    int M = want[want_ndim - 2], N = want[want_ndim - 1], K = a->shape[a->ndim - 1];
    int batch = (int)(r->numel / ((size_t)M * (size_t)N));
    for (int bi = 0; bi < batch; bi++)
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++)
                    acc += tensor_get_float(a, (size_t)(bi * a_stride + m * K + k)) *
                           tensor_get_float(b, (size_t)(bi * b_stride + k * N + n));
                float got = tensor_get_float(r, (size_t)((bi * M + m) * N + n));
                REQUIRE(fabsf(got - acc) <= 1e-4f * (1.0f + fabsf(acc)));
            }
    cml_reset_ir_context();
}

int main(void) {
    cml_init();

    char buf[64];
    int s3[3] = {5, 3, 6};
    REQUIRE(strcmp(cml_shape_format(s3, 3, buf, sizeof(buf)), "[5, 3, 6]") == 0);
    REQUIRE(strcmp(cml_shape_format(s3, 0, buf, sizeof(buf)), "[]") == 0);

    {
        int as[2] = {2, 3}, bs[2] = {4, 5};
        cml_clear_last_error();
        REQUIRE(tensor_matmul(ramp(as, 2, 1.0f), ramp(bs, 2, 2.0f)) == NULL);
        REQUIRE(last_error_mentions("[2, 3]", "[4, 5]"));
        cml_reset_ir_context();
    }
    {
        int as[2] = {2, 3}, bs[2] = {3, 5}, want[2] = {2, 5};
        Tensor *a = ramp(as, 2, 1.0f), *b = ramp(bs, 2, -1.0f);
        check_matmul(tensor_matmul(a, b), a, b, want, 2, 0, 0);
    }
    {
        int as[3] = {5, 2, 3}, bs[3] = {5, 3, 4}, want[3] = {5, 2, 4};
        Tensor *a = ramp(as, 3, 0.5f), *b = ramp(bs, 3, 1.5f);
        check_matmul(tensor_matmul(a, b), a, b, want, 3, 2 * 3, 3 * 4);
    }
    {
        int as[2] = {3, 4}, bs[3] = {5, 4, 6}, want[3] = {5, 3, 6};
        Tensor *a = ramp(as, 2, 0.75f), *b = ramp(bs, 3, -0.25f);
        check_matmul(tensor_matmul(a, b), a, b, want, 3, 0, 4 * 6);
    }
    {
        int as[3] = {2, 3, 4}, bs[3] = {3, 4, 6};
        cml_clear_last_error();
        REQUIRE(tensor_matmul(ramp(as, 3, 1.0f), ramp(bs, 3, 1.0f)) == NULL);
        REQUIRE(last_error_mentions("[2, 3, 4]", "[3, 4, 6]"));
        cml_reset_ir_context();
    }
    {
        int as[2] = {2, 3}, bs[2] = {4, 3};
        cml_clear_last_error();
        REQUIRE(uop_add(ramp(as, 2, 1.0f), ramp(bs, 2, 1.0f)) == NULL);
        REQUIRE(last_error_mentions("[2, 3]", "[4, 3]"));
        cml_reset_ir_context();
    }

    printf("test_shape_errors: all checks passed\n");
    cml_clear_last_error();
    cml_cleanup();
    return 0;
}
