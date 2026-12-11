#include <math.h>
#include <stdio.h>
#include <string.h>
#include "cml.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/execution.h"
#include "test_harness.h"

typedef Tensor* (*ReduceFn)(Tensor*, int, bool);

/**
 * Fill a buffer with a deterministic, sign-varying pattern.
 * @param d (float*)
 * @param n (int)
 * @param seed (int)
 * @return (void)
 */
static void pattern(float* d, int n, int seed) {
    for (int i = 0; i < n; i++)
        d[i] = sinf((float)(i * 7 + seed) * 0.37f) * 3.0f;
}

/**
 * Reduce (x - y)^2 over one axis, either folded or with the square materialized first.
 * @param fn (ReduceFn)
 * @param shape (int*)
 * @param ndim (int)
 * @param axis (int)
 * @param fold (bool)
 * @param out (float*)
 * @param folded (int*)
 * @return (int)
 */
static int run(ReduceFn fn, int* shape, int ndim, int axis, bool fold, float* out, int* folded) {
    int n = 1;
    for (int i = 0; i < ndim; i++)
        n *= shape[i];
    float xd[4096], yd[4096];
    pattern(xd, n, 1);
    pattern(yd, n, 5);
    Tensor* x  = tensor_from_data(xd, shape, ndim, NULL);
    Tensor* y  = tensor_from_data(yd, shape, ndim, NULL);
    Tensor* d  = cml_sub(x, y);
    Tensor* sq = cml_mul(d, d);
    if (!fold)
        tensor_data_ptr(sq);
    Tensor* r     = fn(sq, axis, false);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_decompose(ir);
    cml_ir_fuse_elementwise(ir);
    *folded  = cml_ir_fuse_into_consumers(ir);
    float* p = (float*)tensor_data_ptr(r);
    int m    = p ? (int)r->numel : -1;
    if (p)
        memcpy(out, p, (size_t)m * sizeof(float));
    cml_reset_ir_context();
    tensor_free(x);
    tensor_free(y);
    return m;
}

/**
 * Check a reduce of an elementwise chain folds and matches the unfused result bit for bit.
 * @param fn (ReduceFn)
 * @param shape (int*)
 * @param ndim (int)
 * @param axis (int)
 * @return (int)
 */
static int fold_case(ReduceFn fn, int* shape, int ndim, int axis) {
    float a[4096], b[4096];
    int fa = 0, fb = 0;
    int na = run(fn, shape, ndim, axis, false, a, &fa);
    int nb = run(fn, shape, ndim, axis, true, b, &fb);
    return fa == 0 && fb == 1 && na > 0 && na == nb &&
           memcmp(a, b, (size_t)na * sizeof(float)) == 0;
}

/**
 * A later plain reduce over a folded node's input must not be served the folded node.
 * @return (int)
 */
static int no_cse_alias(void) {
    float xd[12];
    pattern(xd, 12, 3);
    int shape[2]  = {3, 4};
    Tensor* x     = tensor_from_data(xd, shape, 2, NULL);
    Tensor* s1    = cml_sum(cml_mul(x, x), 1, false);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_fuse_elementwise(ir);
    int ok     = cml_ir_fuse_into_consumers(ir) == 1;
    Tensor* s2 = cml_sum(x, 1, false);
    float* p1  = (float*)tensor_data_ptr(s1);
    float* p2  = (float*)tensor_data_ptr(s2);
    ok         = ok && p1 && p2 && s1 != s2;
    for (int r = 0; ok && r < 3; r++) {
        float sq = 0, pl = 0;
        for (int c = 0; c < 4; c++) {
            sq += xd[r * 4 + c] * xd[r * 4 + c];
            pl += xd[r * 4 + c];
        }
        ok = fabsf(p1[r] - sq) < 1e-4f && fabsf(p2[r] - pl) < 1e-4f;
    }
    cml_reset_ir_context();
    tensor_free(x);
    return ok;
}

/**
 * A reduce on the gradient path is left unfolded.
 * @return (int)
 */
static int grad_not_folded(void) {
    float xd[8];
    pattern(xd, 8, 2);
    int shape[2] = {2, 4};
    Tensor* x    = tensor_from_data(xd, shape, 2, NULL);
    tensor_set_requires_grad(x, true);
    Tensor* s     = cml_sum(cml_mul(x, x), 1, false);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_fuse_elementwise(ir);
    int ok = s && cml_ir_fuse_into_consumers(ir) == 0;
    cml_reset_ir_context();
    tensor_free(x);
    return ok;
}

/**
 * A pinned single-use intermediate is never folded away and stays readable after its consumer runs.
 * @param into_reduce (bool)
 * @return (int)
 */
static int pinned_survives(bool into_reduce) {
    float xd[12];
    pattern(xd, 12, 4);
    int shape[2] = {3, 4};
    Tensor* x    = tensor_from_data(xd, shape, 2, NULL);
    Tensor* a    = cml_mul(x, x);
    tensor_pin(a);
    Tensor* c     = into_reduce ? cml_sum(a, 1, false) : cml_add(a, x);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_decompose(ir);
    cml_ir_fuse_elementwise(ir);
    cml_ir_fuse_into_consumers(ir);
    int ok   = tensor_data_ptr(c) != NULL;
    float* p = (float*)tensor_data_ptr(a);
    for (int i = 0; ok && i < 12; i++)
        ok = p && p[i] == xd[i] * xd[i];
    cml_reset_ir_context();
    tensor_release(a);
    tensor_free(x);
    return ok;
}

/**
 * Sum of squares over a transposed view, folded or with the square materialized first.
 * @param fold (bool)
 * @param out (float*)
 * @param nodes_left (int*)
 * @return (int)
 */
static int run_transposed(bool fold, float* out, int* nodes_left) {
    float xd[37 * 70];
    pattern(xd, 37 * 70, 6);
    int shape[2] = {37, 70};
    Tensor* x    = tensor_from_data(xd, shape, 2, NULL);
    Tensor* xt   = cml_transpose(x, 0, 1);
    Tensor* sq   = cml_mul(xt, xt);
    if (!fold)
        tensor_data_ptr(sq);
    Tensor* s     = cml_sum(sq, 1, false);
    CMLGraph_t ir = cml_ir_get_or_create_context();
    cml_ir_decompose(ir);
    cml_ir_fuse_elementwise(ir);
    cml_ir_fuse_into_consumers(ir);
    *nodes_left = 0;
    for (struct IRNode* p = ir->head; p; p = p->next)
        *nodes_left += !p->is_executed;
    float* p = (float*)tensor_data_ptr(s);
    int m    = p ? (int)s->numel : -1;
    if (p)
        memcpy(out, p, (size_t)m * sizeof(float));
    cml_reset_ir_context();
    tensor_free(x);
    return m;
}

/**
 * A transpose feeding a reduce is read through an index map, never materialized, bit exact.
 * @return (int)
 */
static int transposed_folds(void) {
    float a[70], b[70];
    int left_a = 0, left_b = 0;
    int na = run_transposed(false, a, &left_a);
    int nb = run_transposed(true, b, &left_b);
    return na == 70 && nb == 70 && left_b == 1 && memcmp(a, b, sizeof(a)) == 0;
}

int main(void) {
    cml_init();
    printf("test_reduce_prologue\n\n");
    int s2[2] = {7, 300};
    int s3[3] = {3, 5, 130};
    int sw[2] = {2, 1100};
    int sc[3] = {2, 9, 150};
    CHECK("sum of squared diff folds, bit exact", fold_case(cml_sum, s2, 2, 1));
    CHECK("mean of squared diff folds, bit exact", fold_case(cml_mean, s2, 2, 1));
    CHECK("max of squared diff folds, bit exact", fold_case(cml_max, s2, 2, 1));
    CHECK("3-D last-axis sum folds, bit exact", fold_case(cml_sum, s3, 3, 2));
    CHECK("rows wider than one block fold, bit exact", fold_case(cml_mean, sw, 2, 1));
    CHECK("2-D axis-0 sum folds, bit exact", fold_case(cml_sum, s2, 2, 0));
    CHECK("2-D axis-0 max folds, bit exact", fold_case(cml_max, s2, 2, 0));
    CHECK("3-D middle-axis sum folds, bit exact", fold_case(cml_sum, s3, 3, 1));
    CHECK("3-D middle-axis mean over wide slabs, bit exact", fold_case(cml_mean, sc, 3, 1));
    CHECK("3-D leading-axis max folds, bit exact", fold_case(cml_max, s3, 3, 0));
    CHECK("transpose feeding a reduce folds as an index map", transposed_folds());
    CHECK("plain sum after fold reads x, not x*x", no_cse_alias());
    CHECK("requires_grad reduce is not folded", grad_not_folded());
    CHECK("pinned producer of a reduce is not folded away", pinned_survives(true));
    CHECK("pinned member of a chain is not fused away", pinned_survives(false));
    cml_cleanup();
    return TEST_SUMMARY();
}
