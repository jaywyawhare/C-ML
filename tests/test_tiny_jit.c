#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "ops/ir/ir.h"
#include "ops/ir/tiny_jit.h"
#include "ops/uops.h"
#include "test_harness.h"
#include "test_require.h"

static TensorConfig cfg = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

#define NELT 8

/**
 * y = (x + x) * x
 * @param x_out (Tensor**)
 * @param n (int)
 * @param base (float)
 * @return (Tensor*)
 */
static Tensor* build_graph(Tensor** x_out, int n, float base) {
    int sh[1] = {n};
    Tensor* x = tensor_zeros(sh, 1, &cfg);
    if (!x)
        return NULL;
    float* d = (float*)tensor_data_ptr(x);
    for (int i = 0; i < n; i++)
        d[i] = base + (float)i;

    Tensor* s = uop_add(x, x);
    Tensor* y = s ? uop_mul(s, x) : NULL;
    *x_out    = x;
    return y;
}

static int values_ok(Tensor* y, int n, float base) {
    if (!y || !y->data)
        return 0;
    const float* got = (const float*)y->data;
    for (int i = 0; i < n; i++) {
        float x    = base + (float)i;
        float want = (x + x) * x;
        if (fabsf(got[i] - want) > 1e-5f) {
            printf("(i=%d got=%g want=%g) ", i, (double)got[i], (double)want);
            return 0;
        }
    }
    return 1;
}

/**
 * Going through the JIT must produce the same numbers as plain execution.
 * @return (int)
 */
static int test_execute_is_correct(void) {
    cml_reset_ir_context();
    Tensor* x = NULL;
    Tensor* y = build_graph(&x, NELT, 1.0f);
    if (!y) {
        cml_reset_ir_context();
        return 0;
    }

    CMLTinyJit* jit = cml_tinyjit_create();
    REQUIRE(jit);

    int ok = cml_tinyjit_execute(jit, y->ir_context) == 0 && values_ok(y, NELT, 1.0f);

    cml_tinyjit_free(jit);
    cml_reset_ir_context();
    return ok;
}

/**
 * The first execute verifies the shape; later executes replay it and still see input updates.
 * @return (int)
 */
static int test_replay_engages_and_tracks_inputs(void) {
    cml_reset_ir_context();
    Tensor* x = NULL;
    Tensor* y = build_graph(&x, NELT, 2.0f);
    if (!y) {
        cml_reset_ir_context();
        return 0;
    }

    CMLTinyJit* jit = cml_tinyjit_create();
    REQUIRE(jit);

    int ok    = cml_tinyjit_execute(jit, y->ir_context) == 0 && values_ok(y, NELT, 2.0f);
    float* xd = (float*)x->data;
    for (int i = 0; ok && i < NELT; i++)
        xd[i] = 7.0f + (float)i;
    ok = ok && cml_tinyjit_execute(jit, y->ir_context) == 0 && values_ok(y, NELT, 7.0f);

    size_t hits = 0, misses = 0, inval = 0;
    cml_tinyjit_stats(jit, &hits, &misses, &inval);
    if (ok && (hits != 1 || misses != 1)) {
        printf("(hits=%zu misses=%zu) ", hits, misses);
        ok = 0;
    }

    cml_tinyjit_free(jit);
    cml_reset_ir_context();
    return ok;
}

/**
 * Results must stay correct across repeated executions, whichever path is taken.
 * @return (int)
 */
static int test_repeated_execution_stays_correct(void) {
    cml_reset_ir_context();
    Tensor* x = NULL;
    Tensor* y = build_graph(&x, NELT, 3.0f);
    if (!y) {
        cml_reset_ir_context();
        return 0;
    }

    CMLTinyJit* jit = cml_tinyjit_create();
    REQUIRE(jit);

    int ok = 1;
    for (int r = 0; r < 3 && ok; r++) {
        ok = cml_tinyjit_execute(jit, y->ir_context) == 0;
        ok = ok && values_ok(y, NELT, 3.0f);
    }

    cml_tinyjit_free(jit);
    cml_reset_ir_context();
    return ok;
}

static int test_bad_args(void) {
    CMLTinyJit* jit = cml_tinyjit_create();
    REQUIRE(jit);
    int ok = cml_tinyjit_execute(jit, NULL) == -1 && cml_tinyjit_execute(NULL, NULL) == -1;
    cml_tinyjit_stats(NULL, NULL, NULL, NULL);
    cml_tinyjit_free(jit);
    cml_tinyjit_free(NULL);
    return ok;
}

int main(void) {
    printf("TinyJit Replay Tests\n\n");

    printf("Execution:\n");
    TEST(bad_args);
    TEST(execute_is_correct);
    TEST(repeated_execution_stays_correct);

    printf("\nReplay:\n");
    TEST(replay_engages_and_tracks_inputs);

    return TEST_SUMMARY();
}
