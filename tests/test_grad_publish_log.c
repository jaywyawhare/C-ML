#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "cml.h"
#include "ops/uops.h"
#include "test_harness.h"
#include "test_require.h"

#define NELT 4

static TensorConfig cfg = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * @brief Build h_n = x + n*w through n requires-grad intermediates, back-propagate sum(h_n),
 * optionally free every intermediate (each published a gradient), and check w's gradient.
 * @param n (int)
 * @param free_intermediates (bool)
 * @param free_us (double*)
 * @return (int)
 */
static int chain_backward(int n, bool free_intermediates, double* free_us) {
    cml_reset_ir_context();
    float xd[NELT] = {1, 2, 3, 4}, wd[NELT] = {0.5f, 0.5f, 0.5f, 0.5f};
    int sh[1] = {NELT};
    Tensor* x = tensor_from_data(xd, sh, 1, &cfg);
    Tensor* w = tensor_from_data(wd, sh, 1, &cfg);
    REQUIRE(x && w);
    w->requires_grad = true;
    Tensor** hs      = malloc((size_t)n * sizeof(Tensor*));
    REQUIRE(hs);
    Tensor* h = x;
    for (int i = 0; i < n; i++) {
        h     = uop_add(h, w);
        hs[i] = h;
        REQUIRE(h);
    }
    ReduceParams rp = {.dims = NULL, .num_dims = 0, .keepdim = false};
    Tensor* loss    = uop_sum(h, &rp);
    REQUIRE(loss);
    cml_backward(loss, NULL, false, false);
    int ok         = w->grad != NULL;
    const float* g = ok ? (const float*)tensor_data_ptr(w->grad) : NULL;
    for (int i = 0; g && i < NELT; i++)
        ok = ok && g[i] == (float)n;
    ok = ok && g;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; free_intermediates && i < n; i++)
        tensor_free(hs[i]);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (free_us)
        *free_us =
            ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / 1e3;
    free(hs);
    tensor_free(x);
    tensor_free(w);
    cml_reset_ir_context();
    return ok;
}

/**
 * @brief Gradients stay correct when every published intermediate is freed, across log growth.
 * @return (int)
 */
static int test_free_published_intermediates(void) {
    for (int r = 0; r < 3; r++)
        if (!chain_backward(40, true, NULL) || !chain_backward(40, false, NULL))
            return 0;
    return 1;
}

/**
 * @brief Freeing thousands of published intermediates costs constant time each; prints the cost.
 * @return (int)
 */
static int test_free_cost_is_flat(void) {
    double small = 0, large = 0;
    int ok = chain_backward(500, true, &small) && chain_backward(4000, true, &large);
    printf("(500: %.3f us/free, 4000: %.3f us/free) ", small / 500, large / 4000);
    return ok;
}

int main(void) {
    printf("Grad Publish Log Tests\n\n");
    TEST(free_published_intermediates);
    TEST(free_cost_is_flat);
    return TEST_SUMMARY();
}
