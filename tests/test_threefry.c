#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "core/threefry.h"
#include "ops/ir/internal.h"
#include "cml.h"
#include "test_harness.h"

static int test_deterministic(void) {
    CMLRNGState s1, s2;
    cml_rng_init(&s1, 42);
    cml_rng_init(&s2, 42);

    float a[100], b[100];
    cml_rng_uniform(&s1, a, 100);
    cml_rng_uniform(&s2, b, 100);
    return memcmp(a, b, sizeof(a)) == 0;
}

static int test_different_seeds(void) {
    CMLRNGState s1, s2;
    cml_rng_init(&s1, 42);
    cml_rng_init(&s2, 43);

    float a[100], b[100];
    cml_rng_uniform(&s1, a, 100);
    cml_rng_uniform(&s2, b, 100);
    return memcmp(a, b, sizeof(a)) != 0;
}

static int test_uniform_range(void) {
    CMLRNGState state;
    cml_rng_init(&state, 123);

    float buf[10000];
    cml_rng_uniform(&state, buf, 10000);

    for (int i = 0; i < 10000; i++) {
        if (buf[i] < 0.0f || buf[i] >= 1.0f)
            return 0;
    }
    return 1;
}

static int test_uniform_mean(void) {
    CMLRNGState state;
    cml_rng_init(&state, 7);

    float buf[50000];
    cml_rng_uniform(&state, buf, 50000);

    double sum = 0;
    for (int i = 0; i < 50000; i++)
        sum += buf[i];
    double mean = sum / 50000.0;
    return fabs(mean - 0.5) < 0.01;
}

static int test_normal_moments(void) {
    CMLRNGState state;
    cml_rng_init(&state, 99);

    float buf[50000];
    cml_rng_normal(&state, buf, 50000);

    double sum = 0, sum2 = 0;
    for (int i = 0; i < 50000; i++) {
        sum += buf[i];
        sum2 += (double)buf[i] * buf[i];
    }
    double mean = sum / 50000.0;
    double var  = sum2 / 50000.0 - mean * mean;

    return fabs(mean) < 0.02 && fabs(var - 1.0) < 0.05;
}

static int test_uint32_output(void) {
    CMLRNGState state;
    cml_rng_init(&state, 55);

    uint32_t buf[1000];
    cml_rng_uint32(&state, buf, 1000);

    int has_high = 0, has_low = 0;
    for (int i = 0; i < 1000; i++) {
        if (buf[i] > 0x80000000U)
            has_high = 1;
        if (buf[i] < 0x80000000U)
            has_low = 1;
    }
    return has_high && has_low;
}

static int test_fork_independence(void) {
    CMLRNGState parent;
    cml_rng_init(&parent, 42);

    CMLRNGState child1 = cml_rng_fork(&parent);
    CMLRNGState child2 = cml_rng_fork(&parent);

    float a[100], b[100];
    cml_rng_uniform(&child1, a, 100);
    cml_rng_uniform(&child2, b, 100);
    return memcmp(a, b, sizeof(a)) != 0;
}

static int test_global_state(void) {
    cml_rng_set_global_seed(12345);
    float a[50];
    cml_rng_uniform(cml_rng_get_global(), a, 50);

    cml_rng_set_global_seed(12345);
    float b[50];
    cml_rng_uniform(cml_rng_get_global(), b, 50);

    return memcmp(a, b, sizeof(a)) == 0;
}

static int test_single_element(void) {
    CMLRNGState state;
    cml_rng_init(&state, 1);
    float val;
    cml_rng_uniform(&state, &val, 1);
    return val >= 0.0f && val < 1.0f;
}

static int test_normal_single(void) {
    CMLRNGState state;
    cml_rng_init(&state, 1);
    float val;
    cml_rng_normal(&state, &val, 1);
    return fabsf(val) < 10.0f;
}

/**
 * Draw two lazy random tensors and realize them in the given order.
 * @param a_first (bool)
 * @param a (float*)
 * @param b (float*)
 * @param c (float*)
 * @return (int)
 */
static int draw_pair(bool a_first, float* a, float* b, float* c) {
    int shape[]      = {5};
    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    cml_rng_set_global_seed(42);
    Tensor* ta = tensor_rand(shape, 1, &cfg);
    Tensor* tb = tensor_randn(shape, 1, &cfg);
    Tensor* tc = tensor_randint(0, 1000, shape, 1, &cfg);
    if (!ta || !tb || !tc)
        return 0;
    Tensor* order[3] = {a_first ? ta : tc, tb, a_first ? tc : ta};
    for (int i = 0; i < 3; i++)
        tensor_ensure_executed(order[i]);
    memcpy(a, tensor_data_ptr(ta), sizeof(float) * 5);
    memcpy(b, tensor_data_ptr(tb), sizeof(float) * 5);
    memcpy(c, tensor_data_ptr(tc), sizeof(float) * 5);
    tensor_free(ta);
    tensor_free(tb);
    tensor_free(tc);
    cml_reset_ir_context();
    return 1;
}

static int test_lazy_draw_order_independent(void) {
    float a1[5], b1[5], c1[5], a2[5], b2[5], c2[5];
    if (!draw_pair(true, a1, b1, c1) || !draw_pair(false, a2, b2, c2))
        return 0;
    return memcmp(a1, a2, sizeof(a1)) == 0 && memcmp(b1, b2, sizeof(b1)) == 0 &&
           memcmp(c1, c2, sizeof(c1)) == 0 && memcmp(a1, b1, sizeof(a1)) != 0;
}

static int test_lazy_draw_consumes_at_creation(void) {
    int shape[]      = {4};
    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    cml_rng_set_global_seed(7);
    Tensor* t        = tensor_rand(shape, 1, &cfg);
    uint64_t counter = cml_rng_get_global()->counter;
    tensor_free(t);
    cml_reset_ir_context();
    return counter == 2;
}

static int test_large_fill_keeps_its_numbers(void) {
    int shape[] = {70001};
    cml_rng_set_global_seed(42);
    Tensor* t = tensor_rand(shape, 1, &cpu_f32);
    int ok    = t && tensor_ensure_executed(t) == 0 &&
             cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS, tensor_data_ptr(t), 70001 * sizeof(float)) ==
                 0x4308feb888f16099ULL;
    tensor_free(t);
    cml_reset_ir_context();
    return ok;
}

static int test_large_fill_matches_single_draws(void) {
    enum { N = 5003 };
    float* batch = malloc(N * sizeof(float));
    CMLRNGState a, b;
    cml_rng_init(&a, 11);
    cml_rng_init(&b, 11);
    cml_rng_normal(&a, batch, N);
    int ok = 1;
    for (int i = 0; ok && i + 1 < N; i += 2) {
        float pair[2];
        cml_rng_normal(&b, pair, 2);
        ok = memcmp(pair, batch + i, sizeof(pair)) == 0;
    }
    free(batch);
    return ok;
}

int main(void) {
    printf("Threefry PRNG Tests\n");

    TEST(deterministic);
    TEST(different_seeds);
    TEST(uniform_range);
    TEST(uniform_mean);
    TEST(normal_moments);
    TEST(uint32_output);
    TEST(fork_independence);
    TEST(global_state);
    TEST(single_element);
    TEST(normal_single);
    TEST(lazy_draw_order_independent);
    TEST(lazy_draw_consumes_at_creation);
    TEST(large_fill_keeps_its_numbers);
    TEST(large_fill_matches_single_draws);

    return TEST_SUMMARY();
}
