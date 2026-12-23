#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "cml.h"
#include "distributed/tensor_parallel.h"
#include "test_harness.h"

#define EPSILON 1e-4f

/**
 * C = A @ B^T: A is [M, K], B is [N, K], C is [M, N]
 * @param A (const float*)
 * @param M (int)
 * @param K (int)
 * @param B (const float*)
 * @param N (int)
 * @param C (float*)
 * @return (void)
 */
static void ref_matmul_transposed(const float* A, int M, int K, const float* B, int N, float* C) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                s += A[i * K + k] * B[j * K + k];
            }
            C[i * N + j] = s;
        }
    }
}

/**
 * Whether splitting the matrix 1..8 in two along dim gives the 2x2 shards want0 and want1.
 * @param rows (int)
 * @param cols (int)
 * @param dim (int)
 * @param want0 (const float*)
 * @param want1 (const float*)
 * @return (bool)
 */
static bool shards_match(int rows, int cols, int dim, const float* want0, const float* want1) {
    float w_data[] = {1, 2, 3, 4, 5, 6, 7, 8};
    Tensor* weight = f32_mat(w_data, rows, cols);
    if (!weight)
        return false;

    Tensor* shard0 = cml_tp_shard_weight(weight, dim, 2, 0);
    Tensor* shard1 = cml_tp_shard_weight(weight, dim, 2, 1);
    bool ok        = shard0 && shard1 && shard0->shape[0] == 2 && shard0->shape[1] == 2 &&
              shard1->shape[0] == 2 && shard1->shape[1] == 2 &&
              tensor_matches(shard0, want0, 4, EPSILON) &&
              tensor_matches(shard1, want1, 4, EPSILON);
    tensor_free(weight);
    tensor_free(shard0);
    tensor_free(shard1);
    return ok;
}

static bool test_weight_shard_dim0(void) {
    return shards_match(4, 2, 0, (float[]){1, 2, 3, 4}, (float[]){5, 6, 7, 8});
}

static bool test_weight_shard_dim1(void) {
    return shards_match(2, 4, 1, (float[]){1, 2, 5, 6}, (float[]){3, 4, 7, 8});
}

/**
 * Whether a [4, 2] weight split over two ranks maps [batch, 2] inputs to the [batch, 2] outputs.
 * @param w (const float*)
 * @param b (const float*) - 4 biases, or NULL
 * @param x (const float*)
 * @param batch (int)
 * @param want0 (const float*) - rank 0 output
 * @param want1 (const float*) - rank 1 output
 * @return (bool)
 */
static bool column_parallel_matches(const float* w, const float* b, const float* x, int batch,
                                    const float* want0, const float* want1) {
    Tensor* weight = f32_mat(w, 4, 2);
    Tensor* bias   = b ? f32_vec(b, 4) : NULL;
    Tensor* input  = f32_mat(x, batch, 2);
    bool ok        = weight && input && (bias || !b);

    CMLColumnParallelLinear* cp0 = ok ? cml_column_parallel_create(weight, bias, 2, 0) : NULL;
    CMLColumnParallelLinear* cp1 = ok ? cml_column_parallel_create(weight, bias, 2, 1) : NULL;
    ok           = cp0 && cp1 && cp0->weight->shape[0] == 2 && cp0->weight->shape[1] == 2;
    Tensor* out0 = ok ? cml_column_parallel_forward(cp0, input) : NULL;
    Tensor* out1 = ok ? cml_column_parallel_forward(cp1, input) : NULL;
    ok           = out0 && out1 && out0->shape[0] == batch && out0->shape[1] == 2 &&
         out1->shape[0] == batch && out1->shape[1] == 2 &&
         tensor_matches(out0, want0, 2 * batch, EPSILON) &&
         tensor_matches(out1, want1, 2 * batch, EPSILON);

    tensor_free(weight);
    tensor_free(bias);
    tensor_free(input);
    cml_column_parallel_free(cp0);
    cml_column_parallel_free(cp1);
    tensor_free(out0);
    tensor_free(out1);
    return ok;
}

static bool test_column_parallel_forward(void) {
    float w[] = {1, 0, 0, 1, 2, 0, 0, 2};
    return column_parallel_matches(w, NULL, (float[]){3, 4}, 1, (float[]){3, 4}, (float[]){6, 8});
}

/**
 * Whether a [2, 4] weight split over two ranks gives the partial outputs and their sum.
 * @param weight (Tensor*)
 * @param in0 (Tensor*) - rank 0 input, [1, 2]
 * @param in1 (Tensor*) - rank 1 input, [1, 2]
 * @param want0 (const float*) - rank 0 partial output, or NULL to check only the sum
 * @param want1 (const float*) - rank 1 partial output
 * @param want (const float*) - reduced output
 * @return (bool)
 */
static bool row_parallel_matches(Tensor* weight, Tensor* in0, Tensor* in1, const float* want0,
                                 const float* want1, const float* want) {
    CMLRowParallelLinear* rp0 = cml_row_parallel_create(weight, NULL, 2, 0);
    CMLRowParallelLinear* rp1 = cml_row_parallel_create(weight, NULL, 2, 1);
    bool ok                   = rp0 && rp1 && in0 && in1;
    Tensor* partials[2]       = {NULL, NULL};
    if (ok) {
        partials[0] = cml_row_parallel_forward(rp0, in0);
        partials[1] = cml_row_parallel_forward(rp1, in1);
        ok          = partials[0] && partials[1];
    }
    if (ok && want0)
        ok = tensor_matches(partials[0], want0, 2, EPSILON) &&
             tensor_matches(partials[1], want1, 2, EPSILON);
    Tensor* reduced = partials[0] && partials[1] ? cml_tp_all_reduce_sum(partials, 2) : NULL;
    ok              = ok && tensor_matches(reduced, want, 2, EPSILON);

    cml_row_parallel_free(rp0);
    cml_row_parallel_free(rp1);
    tensor_free(partials[0]);
    tensor_free(partials[1]);
    tensor_free(reduced);
    return ok;
}

static bool test_row_parallel_forward_allreduce(void) {
    float w_data[] = {1, 2, 3, 4, 5, 6, 7, 8};
    float x_data[] = {1, 1};
    Tensor* weight = f32_mat(w_data, 2, 4);
    Tensor* in0    = f32_mat(x_data, 1, 2);
    Tensor* in1    = f32_mat(x_data, 1, 2);
    bool ok = weight && row_parallel_matches(weight, in0, in1, (float[]){3, 11}, (float[]){7, 15},
                                             (float[]){10, 26});
    tensor_free(weight);
    tensor_free(in0);
    tensor_free(in1);
    return ok;
}

static bool test_full_tp_simulation(void) {
    float w1_data[] = {1, 0, 0, 1, 1, 1, 2, -1};
    float w2_data[] = {1, 0, 1, 0, 0, 1, 0, 1};
    float x_data[]  = {2, 3};

    float ref_hidden[4], ref_output[2];
    ref_matmul_transposed(x_data, 1, 2, w1_data, 4, ref_hidden);
    ref_matmul_transposed(ref_hidden, 1, 4, w2_data, 2, ref_output);

    Tensor* W1    = f32_mat(w1_data, 4, 2);
    Tensor* W2    = f32_mat(w2_data, 2, 4);
    Tensor* input = f32_mat(x_data, 1, 2);
    bool ok       = W1 && W2 && input;

    CMLColumnParallelLinear* cp0 = ok ? cml_column_parallel_create(W1, NULL, 2, 0) : NULL;
    CMLColumnParallelLinear* cp1 = ok ? cml_column_parallel_create(W1, NULL, 2, 1) : NULL;
    Tensor* h0                   = cp0 && cp1 ? cml_column_parallel_forward(cp0, input) : NULL;
    Tensor* h1                   = cp0 && cp1 ? cml_column_parallel_forward(cp1, input) : NULL;
    ok = h0 && h1 && row_parallel_matches(W2, h0, h1, NULL, NULL, ref_output);

    tensor_free(W1);
    tensor_free(W2);
    tensor_free(input);
    cml_column_parallel_free(cp0);
    cml_column_parallel_free(cp1);
    tensor_free(h0);
    tensor_free(h1);
    return ok;
}

static bool test_column_parallel_with_bias(void) {
    float w[] = {1, 0, 0, 1, 2, 0, 0, 2};
    float b[] = {10, 20, 30, 40};
    return column_parallel_matches(w, b, (float[]){1, 1}, 1, (float[]){11, 21}, (float[]){32, 42});
}

static bool test_all_reduce_sum(void) {
    float a_data[] = {1, 2, 3, 4, 5, 6};
    float b_data[] = {10, 20, 30, 40, 50, 60};
    float c_data[] = {100, 200, 300, 400, 500, 600};

    Tensor* a = f32_mat(a_data, 2, 3);
    Tensor* b = f32_mat(b_data, 2, 3);
    Tensor* c = f32_mat(c_data, 2, 3);
    if (!a || !b || !c) {
        tensor_free(a);
        tensor_free(b);
        tensor_free(c);
        return false;
    }

    Tensor* partials[] = {a, b, c};
    Tensor* result     = cml_tp_all_reduce_sum(partials, 3);
    if (!result) {
        tensor_free(a);
        tensor_free(b);
        tensor_free(c);
        return false;
    }

    bool ok = tensor_matches(result, (float[]){111, 222, 333, 444, 555, 666}, 6, EPSILON);
    tensor_free(a);
    tensor_free(b);
    tensor_free(c);
    tensor_free(result);
    return ok;
}

static bool test_column_parallel_batch(void) {
    float w[] = {1, 0, 0, 1, 1, 1, -1, 1};
    float x[] = {1, 0, 0, 1, 2, 3};
    return column_parallel_matches(w, NULL, x, 3, (float[]){1, 0, 0, 1, 2, 3},
                                   (float[]){1, -1, 1, 1, 5, 1});
}

int main(void) {
    printf("Tensor Parallel Tests\n\n");

    printf("Weight sharding:\n");
    TEST(weight_shard_dim0);
    TEST(weight_shard_dim1);

    printf("\nColumn-parallel:\n");
    TEST(column_parallel_forward);
    TEST(column_parallel_with_bias);
    TEST(column_parallel_batch);

    printf("\nRow-parallel + all-reduce:\n");
    TEST(row_parallel_forward_allreduce);

    printf("\nAll-reduce:\n");
    TEST(all_reduce_sum);

    printf("\nFull TP simulation:\n");
    TEST(full_tp_simulation);

    return TEST_SUMMARY();
}
