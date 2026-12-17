#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cml.h"
#include "core/cml_flags.h"
#include "ops/ir/aot.h"
#include "ops/ir/context.h"
#include "ops/ir/execution.h"
#include "ops/ir/index_map.h"
#include "ops/ir/internal.h"
#include "test_harness.h"

enum { SIDE = 1024, NUMEL = SIDE * SIDE };

typedef Tensor* (*MoveFn)(Tensor*, int);

/**
 * Transpose a square [side, side] tensor.
 * @param x (Tensor*)
 * @param side (int)
 * @return (Tensor*)
 */
static Tensor* mv_transpose(Tensor* x, int side) {
    (void)side;
    return cml_transpose(x, 0, 1);
}

/**
 * Read a [side/2, 2*side] tensor transposed, reshaped to [side, side] and flipped on its last axis:
 * a reshape of a non-contiguous view that one strided view cannot express.
 * @param x (Tensor*)
 * @param side (int)
 * @return (Tensor*)
 */
static Tensor* mv_reshape_flip(Tensor* x, int side) {
    int sq[2] = {side, side};
    return cml_flip(cml_reshape(cml_transpose(x, 0, 1), sq, 2), 1);
}

/**
 * Fill a buffer with distinct, sign-varying floats.
 * @param d (float*)
 * @param n (int)
 * @param seed (int)
 * @return (void)
 */
static void pattern(float* d, int n, int seed) {
    for (int i = 0; i < n; i++)
        d[i] = (float)((i * 2654435761u + (unsigned)seed) % 100003u) * 0.013f - 650.0f;
}

/**
 * Build relu(mv(x) + y) over side*side elements, optionally fusing it, and copy the result to out.
 * When fused, also report the fused node's index map words and view count and check the
 * compiled kernel (where available) matches the interpreter bit for bit.
 * @param mv (MoveFn)
 * @param side (int)
 * @param fuse (bool)
 * @param out (float*)
 * @param words (int64_t*)
 * @param views (int64_t*)
 * @return (int)
 */
static int run(MoveFn mv, int side, bool fuse, float* out, int64_t* words, int64_t* views) {
    int n     = side * side;
    float* xd = malloc((size_t)n * sizeof(float));
    float* yd = malloc((size_t)n * sizeof(float));
    int ok    = xd && yd;
    int xs[2] = {mv == mv_transpose ? side : side / 2, mv == mv_transpose ? side : 2 * side};
    int ys[2] = {side, side};
    int prev  = cml_flag_push(CML_FLAG_ST_FUSE, fuse ? 1 : 0);
    Tensor* x = NULL;
    Tensor* y = NULL;
    Tensor* z = NULL;
    *words    = 0;
    *views    = 0;
    if (ok) {
        pattern(xd, n, 1);
        pattern(yd, n, 7);
        x  = tensor_from_data(xd, xs, 2, NULL);
        y  = tensor_from_data(yd, ys, 2, NULL);
        z  = cml_relu(cml_add(mv(x, side), y));
        ok = x && y && z;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (ok) {
        cml_ir_decompose(ir);
        cml_ir_fuse_elementwise(ir);
    }
    struct IRNode* fused = NULL;
    float* got           = NULL;
    for (struct IRNode* p = ir ? ir->head : NULL; ok && p; p = p->next)
        if (p->type == UOP_FUSED_ELEMENTWISE)
            fused = p;
    if (ok && fuse) {
        FusedElementwiseParams* fp = fused ? fused->params : NULL;
        const int64_t* m           = NULL;
        for (int k = 0; fp && fp->in_map && k < fp->num_in; k++)
            if (fp->in_map[k])
                m = fp->in_map[k];
        ok = m != NULL;
        if (ok) {
            *words = m[0];
            *views = m[1];
        }
#ifdef CML_HAS_LLVM_BACKEND
        got       = ok ? malloc((size_t)n * sizeof(float)) : NULL;
        Tensor gt = {
            .data = got, .dtype = DTYPE_FLOAT32, .numel = (size_t)n, .ndim = 2, .shape = ys};
        CMLAOTModel* model = got ? cml_aot_compile_fused(fused) : NULL;
        ok                 = model && cml_aot_execute_fused(model, fused, &gt) == 0;
        if (model)
            cml_aot_free(model);
#endif
    } else if (ok) {
        ok = fused == NULL || !((FusedElementwiseParams*)fused->params)->in_map;
    }
    float* p = ok ? (float*)tensor_data_ptr(z) : NULL;
    ok       = ok && p;
    if (ok)
        memcpy(out, p, (size_t)n * sizeof(float));
    if (ok && got)
        ok = memcmp(got, out, (size_t)n * sizeof(float)) == 0;
    free(got);
    for (int i = 0; ok && i < n; i++) {
        int r = i / side, c = i % side;
        int at;
        if (mv == mv_transpose) {
            at = c * side + r;
        } else {
            int k = r * side + (side - 1 - c);
            at    = (k % (side / 2)) * (2 * side) + k / (side / 2);
        }
        float sum = xd[at] + yd[i];
        ok        = out[i] == (sum > 0.0f ? sum : 0.0f);
    }
    cml_reset_ir_context();
    cml_flag_pop(CML_FLAG_ST_FUSE, prev);
    tensor_free(x);
    tensor_free(y);
    free(xd);
    free(yd);
    return ok;
}

/**
 * A movement+add+relu fusion carries an O(ndim) index map whose size does not grow with numel, and
 * its result (interpreter and compiled kernel) equals the unfused interpreter's bit for bit.
 * @param mv (MoveFn)
 * @param want_views (int64_t)
 * @return (int)
 */
static int compact_case(MoveFn mv, int64_t want_views) {
    float* ref = malloc((size_t)NUMEL * sizeof(float));
    float* fus = malloc((size_t)NUMEL * sizeof(float));
    float small[64];
    int64_t w_big = 0, v_big = 0, w_small = 0, v_small = 0, w_ref = 0, v_ref = 0;
    int ok = ref && fus && run(mv, SIDE, false, ref, &w_ref, &v_ref) &&
             run(mv, SIDE, true, fus, &w_big, &v_big) &&
             run(mv, 8, true, small, &w_small, &v_small) &&
             memcmp(ref, fus, (size_t)NUMEL * sizeof(float)) == 0;
    ok = ok && v_big == want_views && w_big == w_small && v_big == v_small &&
         w_big <= 2 + v_big * (2 + 2 * 2);
    printf("    views=%lld words=%lld (%zu bytes) for %d elements\n", (long long)v_big,
           (long long)w_big, (size_t)w_big * sizeof(int64_t), NUMEL);
    free(ref);
    free(fus);
    return ok;
}

/**
 * Permute + add over 1M elements: a single strided view.
 * @return (int)
 */
static int test_permute_add_1m(void) { return compact_case(mv_transpose, 1); }

/**
 * Reshape of a transposed view, flipped, + add over 1M elements: two chained views.
 * @return (int)
 */
static int test_reshape_noncontig_add_1m(void) { return compact_case(mv_reshape_flip, 2); }

/**
 * The cursor walk agrees with per-index evaluation from any start, including wrapped coordinates.
 * @return (int)
 */
static int test_cursor_seek(void) {
    int64_t m[] = {12, 2, 2, 12, 3, 4, 4, -4, 1, 0, 7, 2};
    if (!cml_ixmap_valid(m, 100))
        return 0;
    int64_t all[40];
    cml_ixmap_offsets(m, 0, 40, all);
    for (int s = 0; s < 40; s++)
        for (int j = 0; j < 40 - s; j++) {
            int64_t one;
            cml_ixmap_offsets(m, s + j, 1, &one);
            if (one != all[s + j])
                return 0;
        }
    for (int i = 0; i < 40; i++) {
        int64_t a = 12 + ((i / 4) % 3) * 4 + (i % 4) * -4;
        if (all[i] != (a % 7) * 2)
            return 0;
    }
    int64_t bad[] = {6, 1, 1, -1, 4, 1};
    return !cml_ixmap_valid(bad, 100);
}

int main(void) {
    cml_init();
    printf("=== compact fused index maps ===\n");
    TEST(cursor_seek);
    TEST(permute_add_1m);
    TEST(reshape_noncontig_add_1m);
    cml_cleanup();
    return TEST_SUMMARY();
}
