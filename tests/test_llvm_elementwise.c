#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "ops/ir/internal.h"
#include "ops/ir/ir.h"
#include "ops/uops.h"
#include "tensor/dtype_access.h"
#include "llvm_hot.h"
#include "test_harness.h"

#ifdef CML_HAS_LLVM_BACKEND
typedef Tensor* (*BinaryOp)(Tensor*, Tensor*);

static CMLLLVMBackend* g_be;

/**
 * A rows x cols tensor holding a cycle of ordinary and special values.
 * @param dt (DType)
 * @param rows (int)
 * @param cols (int)
 * @param seed (int)
 * @return (Tensor*)
 */
static Tensor* special_tensor(DType dt, int rows, int cols, int seed) {
    static const double reals[] = {1.5,       -0.0, 0.0, NAN,  -2.25,  INFINITY, 3.0,
                                   -INFINITY, 0.1,  7.0, 1e30, -1e-30, 0.75};
    static const int64_t ints[] = {7,         0,         -1,  INT64_MIN, 3, INT32_MIN,
                                   INT32_MAX, INT64_MAX, -13, 2,         1};
    TensorConfig config         = {
                .dtype = dt, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int shape[] = {rows, cols};
    Tensor* t   = tensor_empty(shape, 2, &config);
    if (!t || tensor_ensure_executed(t) != 0)
        return NULL;
    for (size_t i = 0; i < t->numel; i++) {
        if (cml_dtype_is_int(dt))
            cml_store_i64(t->data, i, dt, ints[(i * 7 + (size_t)seed) % 11]);
        else
            cml_store_f64(t->data, i, dt, reals[(i * 5 + (size_t)seed) % 13]);
    }
    return t;
}

/**
 * True when t's node gives the same bytes compiled and interpreted.
 * @param t (Tensor*)
 * @return (bool)
 */
static bool matches_interpreter(Tensor* t) {
    if (!runs_compiled(g_be, t, 1))
        return false;
    size_t bytes = t->numel * cml_dtype_size(t->dtype);
    void* got    = malloc(bytes);
    memcpy(got, t->data, bytes);
    memset(t->data, 0x5a, bytes);
    bool same = cpu_execute_node(t->ir_node) == 0 && memcmp(got, t->data, bytes) == 0;
    free(got);
    return same;
}

/**
 * Heat each operand class of op on one shape, then compare unseen shapes with the interpreter.
 * @param op (BinaryOp)
 * @param dt (DType)
 * @return (int)
 */
static int check_binary(BinaryOp op, DType dt) {
    static const int shapes[][2] = {{1, 1}, {1, 9}, {5, 1}, {3, 4}, {31, 17}, {300, 233}};
    int ok                       = 1;
    for (int kind = 0; ok && kind < 5; kind++)
        for (int s = -1; ok && s < 6; s++) {
            int rows = s < 0 ? 4 : shapes[s][0], cols = s < 0 ? 6 : shapes[s][1];
            Tensor* full = special_tensor(dt, rows, cols, 1);
            Tensor* other =
                special_tensor(dt, kind ? 1 : rows, kind == 1 || kind == 2 ? 1 : cols, 4);
            Tensor* out = kind % 2 ? op(full, other) : op(other, full);
            ok          = s < 0 ? runs_compiled(g_be, out, HOT_CALLS) : matches_interpreter(out);
            if (!ok)
                printf("(dtype %d kind %d %dx%d) ", (int)dt, kind, rows, cols);
            cml_reset_ir_context();
        }
    return ok;
}

/**
 * check_binary for every dtype the JIT compiles.
 * @param op (BinaryOp)
 * @return (int)
 */
static int check_dtypes(BinaryOp op) {
    return check_binary(op, DTYPE_FLOAT32) && check_binary(op, DTYPE_FLOAT64) &&
           check_binary(op, DTYPE_INT32) && check_binary(op, DTYPE_INT64);
}

/**
 * New shapes of a cold op go to the interpreter instead of starting a compile each.
 * @return (int)
 */
static int test_cold_shapes_do_not_compile(void) {
    int ok = 1;
    for (int n = 1; ok && n <= 64; n++) {
        Tensor* x = special_tensor(DTYPE_FLOAT32, n, 3, 0);
        ok        = !runs_compiled(g_be, uop_add(x, x), 1) && !runs_compiled(g_be, uop_relu(x), 1);
        cml_reset_ir_context();
    }
    return ok;
}

static int test_add(void) { return check_dtypes(uop_add); }
static int test_sub(void) { return check_dtypes(uop_sub); }
static int test_mul(void) { return check_dtypes(uop_mul); }
static int test_max(void) { return check_dtypes(uop_max); }
static int test_div(void) {
    return check_binary(uop_div, DTYPE_FLOAT32) && check_binary(uop_div, DTYPE_FLOAT64);
}

/**
 * WHERE matches the interpreter for each mix of full, row and single-element operands.
 * @return (int)
 */
static int test_where(void) {
    int ok = 1;
    for (int mix = 0; ok && mix < 27; mix++)
        for (int s = 0; ok && s < 2; s++) {
            int rows = s ? 41 : 6, cols = s ? 7 : 5;
            Tensor* in[3];
            for (int k = 0, m = mix; k < 3; k++, m /= 3)
                in[k] = special_tensor(DTYPE_FLOAT32, m % 3 ? 1 : rows, m % 3 == 2 ? 1 : cols, k);
            WhereParams p = {in[0], in[1], in[2]};
            Tensor* out   = uop_where(&p);
            ok            = runs_compiled(g_be, out, HOT_CALLS) && matches_interpreter(out);
            cml_reset_ir_context();
        }
    return ok;
}
#endif

int main(void) {
#ifndef CML_HAS_LLVM_BACKEND
    printf("LLVM backend not built; skipped\n");
    return 0;
#else
    cml_init();
    g_be = cml_llvm_backend_init();
    printf("LLVM JIT elementwise kernels vs interpreter:\n");
    TEST(cold_shapes_do_not_compile);
    TEST(add);
    TEST(sub);
    TEST(mul);
    TEST(max);
    TEST(div);
    TEST(where);
    cml_llvm_backend_destroy(g_be);
    cml_cleanup();
    return TEST_SUMMARY();
#endif
}
