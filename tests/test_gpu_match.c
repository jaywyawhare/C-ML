#include "ops/ir/gpu/gpu_match.h"
#include "ops/ir/internal.h"
#include "test_require.h"
#include <stdio.h>
#include <string.h>

/**
 * @brief Fill a stack f32 tensor descriptor with the given shape.
 * @param t Tensor*
 * @param shape int*
 * @param ndim int
 */
static void fake_tensor(Tensor* t, int* shape, int ndim) {
    memset(t, 0, sizeof(*t));
    t->shape = shape;
    t->ndim  = ndim;
    t->dtype = DTYPE_FLOAT32;
    t->numel = 1;
    for (int i = 0; i < ndim; i++)
        t->numel *= (size_t)shape[i];
}

/**
 * @brief Match accepts a clean chain and rejects pinned, shared, or self-added intermediates.
 */
static void test_matmul_bias_relu(void) {
    printf("  test_matmul_bias_relu...");
    int s_a[2] = {4, 3}, s_b[2] = {3, 8}, s_mm[2] = {4, 8}, s_bias[1] = {8};
    Tensor a, b, mm, bias, sum, act;
    fake_tensor(&a, s_a, 2);
    fake_tensor(&b, s_b, 2);
    fake_tensor(&mm, s_mm, 2);
    fake_tensor(&bias, s_bias, 1);
    fake_tensor(&sum, s_mm, 2);
    fake_tensor(&act, s_mm, 2);

    Tensor* mm_in[2]     = {&a, &b};
    Tensor* add_in[2]    = {&mm, &bias};
    Tensor* relu_in[1]   = {&sum};
    struct IRNode n_relu = {.type = UOP_RELU, .num_inputs = 1, .inputs = relu_in, .output = &act};
    struct IRNode n_add  = {
         .type = UOP_ADD, .num_inputs = 2, .inputs = add_in, .output = &sum, .next = &n_relu};
    struct IRNode n_mm = {
        .type = UOP_MATMUL, .num_inputs = 2, .inputs = mm_in, .output = &mm, .next = &n_add};

    struct IRNode *add = NULL, *relu = NULL;
    REQUIRE(cml_gpu_match_matmul_bias_relu(&n_mm, &add, &relu) == &bias);
    REQUIRE(add == &n_add && relu == &n_relu);

    mm.external_refs = 1;
    REQUIRE(cml_gpu_match_matmul_bias_relu(&n_mm, &add, &relu) == NULL);
    mm.external_refs  = 0;
    sum.external_refs = 1;
    REQUIRE(cml_gpu_match_matmul_bias_relu(&n_mm, &add, &relu) == NULL);
    sum.external_refs = 0;

    Tensor* tail_in[1]   = {&mm};
    struct IRNode n_tail = {.type = UOP_NEG, .num_inputs = 1, .inputs = tail_in, .output = &a};
    n_relu.next          = &n_tail;
    REQUIRE(cml_gpu_match_matmul_bias_relu(&n_mm, &add, &relu) == NULL);
    n_relu.next = NULL;

    add_in[1] = &mm;
    REQUIRE(cml_gpu_match_matmul_bias_relu(&n_mm, &add, &relu) == NULL);
    printf(" PASS\n");
}

/**
 * @brief Modulo broadcast accepts trailing-dim tiling and scalars, and rejects inner broadcasts.
 */
static void test_modulo_bcast(void) {
    printf("  test_modulo_bcast...");
    int s_out[2] = {4, 8}, s_row[2] = {1, 8}, s_col[2] = {4, 1}, s_one[1] = {1}, s_empty[1] = {0};
    Tensor out, row, col, one, empty;
    fake_tensor(&out, s_out, 2);
    fake_tensor(&row, s_row, 2);
    fake_tensor(&col, s_col, 2);
    fake_tensor(&one, s_one, 1);
    fake_tensor(&empty, s_empty, 1);
    REQUIRE(cml_gpu_modulo_bcast_ok(&out, &out));
    REQUIRE(cml_gpu_modulo_bcast_ok(&row, &out));
    REQUIRE(cml_gpu_modulo_bcast_ok(&one, &out));
    REQUIRE(!cml_gpu_modulo_bcast_ok(&col, &out));
    REQUIRE(!cml_gpu_modulo_bcast_ok(&empty, &out));
    printf(" PASS\n");
}

/**
 * @brief Run the shared GPU graph-matching helper tests.
 * @return int
 */
int main(void) {
    printf("Shared GPU match helper tests\n");
    test_matmul_bias_relu();
    test_modulo_bcast();
    printf("All gpu_match tests passed.\n");
    return 0;
}
