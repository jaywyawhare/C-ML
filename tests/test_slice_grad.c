#include "cml.h"
#include "ops/uops.h"
#include "ops/ir/autodiff.h"
#include "ops/ir/internal.h"
#include "test_harness.h"

#define ROWS 24
#define COLS 6

typedef struct {
    int r0, r1, c0, c1;
} Box;

/**
 * Backward through sum(k * x[r0:r1, c0:c1]) over n boxes and compare with direct accumulation.
 * @param box (const Box*)
 * @param n (int)
 * @return (int)
 */
static int check_boxes(const Box* box, int n) {
    static float data[ROWS * COLS];
    float want[ROWS * COLS] = {0};
    Tensor* x               = f32_mat(data, ROWS, COLS);
    cml_set_requires_grad(x, true);
    Tensor* loss = NULL;
    for (int i = 0; i < n; i++) {
        int starts[2] = {box[i].r0, box[i].c0}, ends[2] = {box[i].r1, box[i].c1};
        int size[2]    = {ends[0] - starts[0], ends[1] - starts[1]};
        Tensor* scaled = uop_mul(uop_shrink(x, starts, ends, 2), uop_fill(size, 2, (float)(i + 1)));
        Tensor* term   = cml_sum(cml_sum(scaled, 1, false), 0, false);
        loss           = loss ? uop_add(loss, term) : term;
        for (int r = starts[0]; r < ends[0]; r++)
            for (int c = starts[1]; c < ends[1]; c++)
                want[r * COLS + c] += (float)(i + 1);
    }
    tensor_backward(loss, NULL, false, false);
    Tensor* g = tensor_get_grad(x);
    int ok    = g && tensor_ensure_executed(g) == 0;
    for (int i = 0; ok && i < ROWS * COLS; i++)
        ok = tensor_get_float(g, (size_t)i) == want[i];
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

static int test_disjoint_rows(void) {
    Box box[ROWS];
    for (int i = 0; i < ROWS; i++) {
        int r  = (i * 7) % ROWS;
        box[i] = (Box){r, r + 1, 0, COLS};
    }
    return check_boxes(box, ROWS);
}

static int test_gaps_overlaps_and_repeats(void) {
    static const Box box[] = {{2, 5, 0, COLS},    {9, 10, 0, COLS}, {4, 9, 0, COLS},
                              {2, 5, 0, COLS},    {0, ROWS, 1, 3},  {0, ROWS, 2, 6},
                              {0, ROWS, 0, COLS}, {3, 7, 1, 4},     {20, 24, 0, COLS}};
    return check_boxes(box, (int)(sizeof(box) / sizeof(box[0])));
}

static int test_sliding_windows(void) {
    Box box[ROWS - 4];
    for (int i = 0; i < ROWS - 4; i++)
        box[i] = (Box){i, i + 5, 0, COLS};
    return check_boxes(box, ROWS - 4);
}

/**
 * The backward graph of a loop over n rows holds O(n) elements, not one full tensor per row.
 * @return (int)
 */
static int test_backward_size_is_linear(void) {
    enum { N = 256, WIDTH = 8 };
    int shape[2] = {N, WIDTH};
    Tensor* x    = tensor_ones(shape, 2, &cpu_f32);
    cml_set_requires_grad(x, true);
    Tensor* total = NULL;
    for (int i = 0; i < N; i++) {
        Tensor* row = uop_shrink(x, (int[]){i, 0}, (int[]){i + 1, WIDTH}, 2);
        total       = total ? uop_add(total, row) : row;
    }
    Tensor* loss = cml_sum(cml_sum(total, 1, false), 0, false);
    int ok       = cml_ir_grad(loss->ir_context, loss->ir_node, NULL, false) == 0;
    size_t cells = 0;
    for (struct IRNode* n = loss->ir_context->head; n; n = n->next)
        if (n->output && n->output->graph_internal)
            cells += n->output->numel;
    ok = ok && cells < (size_t)16 * N * WIDTH;
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    cml_init();
    printf("=== slice gradients ===\n");
    TEST(disjoint_rows);
    TEST(gaps_overlaps_and_repeats);
    TEST(sliding_windows);
    TEST(backward_size_is_linear);
    cml_cleanup();
    return TEST_SUMMARY();
}
