#include "cml.h"
#include "ops/uops.h"
#include "ops/ir/context.h"
#include "nn.h"
#include "optim.h"
#include "autograd/autograd.h"
#include "tensor/realize.h"
#include "test_harness.h"

#include <stdio.h>

static int test_expand_drops_storage(void) {
    float src[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor* a    = cml_tensor_2d(src, 1, 4);
    tensor_ensure_executed(a);

    int shape[2]     = {3, 4};
    ExpandParams prm = {.new_shape = shape, .new_ndim = 2};
    Tensor* e        = uop_expand(a, &prm);
    int ok           = e != NULL && e->storage != NULL;

    tensor_ensure_executed(e);
    const float* d = (const float*)tensor_data_ptr(e);
    for (int r = 0; ok && d && r < 3; r++)
        for (int c = 0; c < 4; c++)
            ok = ok && d[r * 4 + c] == src[c];

    ok = ok && d && e->owns_data && e->storage == NULL;
    ok = ok && a->storage && a->storage->refs == 1;

    tensor_free(e);
    tensor_free(a);
    cml_ir_reset_global_context();
    return ok;
}

static int test_slice_drops_storage(void) {
    float src[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    Tensor* a    = cml_tensor_2d(src, 2, 4);
    tensor_ensure_executed(a);

    int start[2] = {0, 1}, end[2] = {2, 3}, step[2] = {1, 1};
    SliceParams prm = {.start = start, .end = end, .step = step, .num_dims = 2};
    Tensor* s       = uop_slice(a, &prm);
    int ok          = s != NULL;

    tensor_ensure_executed(s);
    const float* d = (const float*)tensor_data_ptr(s);
    ok             = ok && d && d[0] == 1 && d[1] == 2 && d[2] == 5 && d[3] == 6;
    ok             = ok && (s->storage == NULL || !s->owns_data);

    tensor_free(s);
    tensor_free(a);
    cml_ir_reset_global_context();
    return ok;
}

enum { ROWS = 256, COLS = 32 };

/**
 * ROWS x COLS tensor holding 0, 1, 2, ... whose writes are declared tracked.
 */
static Tensor* tracked_grid(void) {
    static float v[ROWS * COLS];
    for (int i = 0; i < ROWS * COLS; i++)
        v[i] = (float)i;
    Tensor* t = f32_mat(v, ROWS, COLS);
    tensor_track_writes(t);
    return t;
}

/**
 * Executed slice of rows [from, to).
 */
static Tensor* rows(Tensor* t, int from, int to) {
    Tensor* s = uop_shrink(t, (int[]){from, 0}, (int[]){to, t->shape[1]}, 2);
    tensor_ensure_executed(s);
    return s;
}

#define DROP(...)                                                                                  \
    do {                                                                                           \
        Tensor* drop[] = {__VA_ARGS__};                                                            \
        for (size_t d = 0; d < sizeof(drop) / sizeof(drop[0]); d++)                                \
            tensor_free(drop[d]);                                                                  \
        cml_ir_reset_global_context();                                                             \
    } while (0)

/**
 * Whether t holds consecutive numbers from `first`, reading through the public accessor.
 */
static int counts_from(Tensor* t, float first) {
    for (size_t i = 0; i < t->numel; i++)
        if (tensor_get_float(t, i) != first + (float)i)
            return 0;
    return 1;
}

static int test_slice_shares_until_base_write(void) {
    Tensor* a = tracked_grid();
    Tensor* s = rows(a, 64, 192);
    Tensor* n = rows(s, 8, 100);
    int ok    = s->data == (float*)a->data + 64 * COLS && n->data == (float*)a->data + 72 * COLS;
    ok        = ok && !s->owns_data && tensor_is_contiguous(s) && a->storage->num_snapshots == 2;

    tensor_set_float(a, 80 * COLS, -1.0f);
    ok = ok && s->owns_data && n->owns_data && a->storage->num_snapshots == 0;
    ok = ok && counts_from(s, 64 * COLS) && counts_from(n, 72 * COLS);
    ok = ok && tensor_get_float(a, 80 * COLS) == -1.0f;

    Tensor* k   = rows(a, 0, 200);
    ok          = ok && k->data == a->data && tensor_get_float(k, 80 * COLS) == -1.0f;
    Tensor* one = tensor_ones((int[]){1}, 1, NULL);
    tensor_add_(a, one);
    ok = ok && k->data != a->data && tensor_get_float(k, 0) == 0.0f;
    ok = ok && tensor_get_float(a, 0) == 1.0f && tensor_get_float(k, 80 * COLS) == -1.0f;

    DROP(one, k, n, s, a);
    return ok;
}

static int test_slice_write_leaves_base(void) {
    Tensor* a = tracked_grid();
    Tensor* s = rows(a, 64, 192);
    Tensor* n = rows(s, 0, 100);
    tensor_set_float(s, 0, -5.0f);
    int ok = tensor_get_float(s, 0) == -5.0f && counts_from(a, 0) && counts_from(n, 64 * COLS);

    Tensor* r = tensor_reshape(n, (int[]){50, 2 * COLS}, 2);
    tensor_set_float(r, 3, -7.0f);
    ok = ok && tensor_get_float(n, 3) == -7.0f && counts_from(a, 0);

    DROP(r, n, s, a);
    return ok;
}

static int test_slice_outlives_base(void) {
    Tensor* a = tracked_grid();
    Tensor* s = rows(a, 64, 192);
    Tensor* t = rows(a, 0, 40);
    tensor_pin(s);
    tensor_pin(t);
    DROP(s, t, a);
    int ok = s->owns_data && !s->storage && counts_from(s, 64 * COLS) && counts_from(t, 0);
    tensor_release(s);
    tensor_release(t);
    return ok;
}

static int test_raw_pointer_ends_sharing(void) {
    Tensor* a    = tracked_grid();
    Tensor* s    = rows(a, 64, 192);
    float* d     = tensor_data_ptr(a);
    d[64 * COLS] = -1.0f;
    Tensor* late = rows(a, 0, 128);
    d[0]         = -2.0f;
    int ok = counts_from(s, 64 * COLS) && late->owns_data && tensor_get_float(late, 0) == 0.0f;

    Tensor* b                       = tracked_grid();
    Tensor* v                       = rows(b, 0, 128);
    ((float*)tensor_data_ptr(v))[0] = 9.0f;
    ok                              = ok && counts_from(b, 0) && rows(b, 0, 128)->data == b->data;

    DROP(v, b, late, s, a);
    return ok;
}

static int test_untracked_and_grad_slices_copy(void) {
    Tensor* a        = tracked_grid();
    a->write_tracked = false;
    Tensor* s        = rows(a, 64, 192);
    int ok           = s->owns_data && !s->storage;
    Tensor* g        = tracked_grid();
    g->requires_grad = true;
    Tensor* t        = rows(g, 64, 192);
    ok               = ok && t->data != (float*)g->data + 64 * COLS;
    DROP(t, g, s, a);
    return ok;
}

static int test_optimizer_step_keeps_slice(void) {
    int ok = 1;
    for (int kind = 0; kind < 2; kind++) {
        Tensor* w = tracked_grid();
        Tensor* s = rows(w, 0, 128);
        tensor_pin(s);
        w->requires_grad = true;
        Parameter param  = {.tensor = w, .requires_grad = true};
        Parameter* ps[1] = {&param};
        Optimizer* opt   = kind ? cml_optim_adam(ps, 1, 0.1f, 0.0f, 0.9f, 0.999f, 1e-8f)
                                : cml_optim_sgd(ps, 1, 0.1f, 0.0f, 0.0f);
        for (int step = 0; step < 3; step++) {
            optimizer_zero_grad(opt);
            Tensor* loss = uop_sum(uop_mul(w, w), NULL);
            tensor_backward(loss, NULL, false, false);
            optimizer_step(opt);
            cml_autograd_step_end(loss);
        }
        ok = ok && counts_from(s, 0) && tensor_get_float(w, 5) != 5.0f;
        optimizer_free(opt);
        tensor_release(s);
        tensor_free(w);
        cml_ir_reset_global_context();
    }
    return ok;
}

static int test_backward_reads_the_slice(void) {
    Tensor* a = tracked_grid();
    Tensor* w = tensor_ones((int[]){COLS, 1}, 2, NULL);
    tensor_realize(w);
    w->requires_grad = true;
    Tensor* s        = rows(a, 64, 192);
    Tensor* loss     = uop_sum(uop_matmul(s, w), NULL);
    tensor_ensure_executed(loss);
    tensor_set_float(a, 100 * COLS, 1e6f);
    tensor_backward(loss, NULL, false, false);
    float want = 0.0f;
    for (int r = 64; r < 192; r++)
        want += (float)(r * COLS);
    int ok = w->grad && tensor_get_float(w->grad, 0) == want;
    cml_ir_reset_global_context();
    tensor_free(a);
    return ok;
}

static int test_fused_reader_of_executed_slice(void) {
    Tensor* a = tracked_grid();
    Tensor* s = uop_shrink(a, (int[]){0, 1}, (int[]){ROWS, COLS - 1}, 2);
    tensor_ensure_executed(s);
    tensor_set_float(a, 2, -100.0f);
    Tensor* y = uop_neg(uop_mul(s, s));
    int ok    = tensor_get_float(s, 1) == 2.0f && tensor_get_float(y, 1) == -4.0f;
    DROP(y, s, a);
    return ok;
}

static int test_reshape_chain_with_plan(void) {
    Tensor* a = tracked_grid();
    Tensor* w = tensor_ones((int[]){COLS, COLS}, 2, NULL);
    tensor_realize(w);
    int ok = 1;
    Tensor* kept[6];
    for (int i = 0; i < 6; i++) {
        tensor_lend_results(1);
        Tensor* p = uop_matmul(a, w);
        Tensor* r =
            uop_reshape(p, &(ReshapeParams){.new_shape = (int[]){COLS, ROWS}, .new_ndim = 2});
        tensor_lend_results(0);
        kept[i] = uop_neg(r);
        tensor_ensure_executed(kept[i]);
        Tensor* again = uop_matmul(a, w);
        for (int q = 0; q < ROWS; q++) {
            float row = (float)COLS * (float)(q * COLS) + (float)(COLS * (COLS - 1) / 2);
            ok        = ok && tensor_get_float(kept[i], (size_t)q * COLS) == -row;
            ok        = ok && tensor_get_float(again, (size_t)q * COLS) == row;
            for (int k = 0; k < i; k++)
                ok = ok && tensor_get_float(kept[k], (size_t)q * COLS) == -row;
        }
        tensor_free(again);
    }
    for (int i = 0; i < 6; i++)
        tensor_free(kept[i]);
    cml_ir_reset_global_context();
    tensor_free(w);
    tensor_free(a);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== view materialization drops shared storage ===\n");
    TEST(expand_drops_storage);
    TEST(slice_drops_storage);
    TEST(slice_shares_until_base_write);
    TEST(slice_write_leaves_base);
    TEST(slice_outlives_base);
    TEST(raw_pointer_ends_sharing);
    TEST(untracked_and_grad_slices_copy);
    TEST(optimizer_step_keeps_slice);
    TEST(backward_reads_the_slice);
    TEST(fused_reader_of_executed_slice);
    TEST(reshape_chain_with_plan);
    cml_cleanup();
    return TEST_SUMMARY();
}
