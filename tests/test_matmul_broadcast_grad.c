#include "cml.h"
#include "test_require.h"
#include <math.h>
#include <stdio.h>

static const TensorConfig F32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/** Make a float32 leaf tensor. @param v float* @param shape int* @param ndim int @return Tensor* */
static Tensor* leaf(float* v, int* shape, int ndim) {
    Tensor* t = tensor_from_data(v, shape, ndim, &F32);
    REQUIRE(t != NULL);
    t->requires_grad = true;
    return t;
}

/** Read element i of a realized gradient. @param g Tensor* @param i size_t @return float */
static float grad_at(Tensor* g, size_t i) {
    REQUIRE(g != NULL);
    REQUIRE(tensor_ensure_executed(g) == 0);
    return tensor_get_float(g, i);
}

/**
 * Check the gradients of sum(A @ B) when A or B is shared across the batch.
 * @param ab (int) - batch size of A, 0 for 2-D
 * @param bb (int) - batch size of B, 0 for 2-D
 * @return (void)
 */
static void check_case(int ab, int bb) {
    enum { M = 3, K = 4, N = 5 };
    int batch = ab > bb ? ab : bb;
    float av[2 * M * K], bv[2 * K * N];
    for (int i = 0; i < 2 * M * K; i++)
        av[i] = (float)((i * 7) % 11) * 0.25f - 1.0f;
    for (int i = 0; i < 2 * K * N; i++)
        bv[i] = (float)((i * 5) % 13) * 0.125f - 0.5f;
    int ashape[3] = {ab, M, K}, bshape[3] = {bb, K, N};
    Tensor* a = ab ? leaf(av, ashape, 3) : leaf(av, ashape + 1, 2);
    Tensor* b = bb ? leaf(bv, bshape, 3) : leaf(bv, bshape + 1, 2);
    Tensor* y = uop_matmul(a, b);
    REQUIRE(y != NULL);
    REQUIRE(y->ndim == 3 && y->shape[0] == batch && y->shape[1] == M && y->shape[2] == N);
    Tensor* L = uop_sum(y, &(ReduceParams){NULL, 0, false});
    REQUIRE(tensor_ensure_executed(L) == 0);
    cml_backward(L, NULL, false, false);
    for (int bi = 0; bi < (ab ? ab : 1); bi++)
        for (int m = 0; m < M; m++)
            for (int k = 0; k < K; k++) {
                double want = 0.0;
                for (int o = 0; o < batch; o++) {
                    if (ab && o != bi)
                        continue;
                    for (int n = 0; n < N; n++)
                        want += bv[(bb ? o : 0) * K * N + k * N + n];
                }
                REQUIRE(fabs(grad_at(a->grad, (size_t)bi * M * K + m * K + k) - want) < 1e-4);
            }
    for (int bi = 0; bi < (bb ? bb : 1); bi++)
        for (int k = 0; k < K; k++)
            for (int n = 0; n < N; n++) {
                double want = 0.0;
                for (int o = 0; o < batch; o++) {
                    if (bb && o != bi)
                        continue;
                    for (int m = 0; m < M; m++)
                        want += av[(ab ? o : 0) * M * K + m * K + k];
                }
                REQUIRE(fabs(grad_at(b->grad, (size_t)bi * K * N + k * N + n) - want) < 1e-4);
            }
    tensor_free(a);
    tensor_free(b);
    cml_reset_ir_context();
}

int main(void) {
    printf("Broadcast matmul gradient tests\n");
    check_case(2, 0);
    check_case(0, 2);
    check_case(2, 2);
    printf("All broadcast matmul gradient tests passed.\n");
    return 0;
}
