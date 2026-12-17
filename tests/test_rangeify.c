#include "cml.h"
#include "tensor/tensor.h"
#include "ops/ir/rangeify.h"
#include "ops/ir/index_map.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/internal.h"
#include "test_harness.h"
#include <stdlib.h>

static int feq(float a, float b) {
    float d = a - b;
    if (d < 0)
        d = -d;
    return d <= 1e-5f;
}

static int test_permute_flip(void) {
    float d[12];
    for (int i = 0; i < 12; i++)
        d[i] = (float)i;
    int sh[2] = {3, 4};
    Tensor* a = cml_tensor(d, sh, 2, NULL);
    Tensor* t = cml_transpose(a, 0, 1);
    Tensor* f = cml_flip(t, 0);
    Tensor* c = cml_contiguous(f);
    int ok    = 1;
    for (int i = 0; i < 4 && ok; i++)
        for (int j = 0; j < 3; j++) {
            float want = d[j * 4 + (3 - i)];
            if (!feq(tensor_get_float(c, (size_t)(i * 3 + j)), want))
                ok = 0;
        }
    tensor_free(a);
    tensor_free(t);
    tensor_free(f);
    tensor_free(c);
    return ok;
}

static int test_shrink_reshape(void) {
    float d[20];
    for (int i = 0; i < 20; i++)
        d[i] = (float)(i * 2);
    int sh[2] = {4, 5};
    Tensor* a = cml_tensor(d, sh, 2, NULL);
    Tensor* t = cml_transpose(a, 0, 1);
    Tensor* s = tensor_narrow(t, 0, 1, 3);
    Tensor* c = cml_contiguous(s);
    int ok    = 1;
    for (int i = 0; i < 3 && ok; i++)
        for (int j = 0; j < 4; j++) {
            float want = d[j * 5 + (i + 1)];
            if (!feq(tensor_get_float(c, (size_t)(i * 4 + j)), want))
                ok = 0;
        }
    tensor_free(a);
    tensor_free(t);
    tensor_free(s);
    tensor_free(c);
    return ok;
}

static int test_pad_constant(void) {
    float d[6] = {1, 2, 3, 4, 5, 6};
    int sh[2]  = {2, 3};
    Tensor* a  = cml_tensor(d, sh, 2, NULL);
    int pw[4]  = {1, 1, 1, 1};
    Tensor* p  = cml_pad(a, pw, 2, -9.0f);
    Tensor* c  = cml_contiguous(p);
    int ok     = (p->shape[0] == 4 && p->shape[1] == 5);
    for (int i = 0; i < 4 && ok; i++)
        for (int j = 0; j < 5; j++) {
            float got  = tensor_get_float(c, (size_t)(i * 5 + j));
            int inside = (i >= 1 && i < 3 && j >= 1 && j < 4);
            float want = inside ? d[(i - 1) * 3 + (j - 1)] : -9.0f;
            if (!feq(got, want))
                ok = 0;
        }
    tensor_free(a);
    tensor_free(p);
    tensor_free(c);
    return ok;
}

static int64_t brute_sum(int64_t lo, int64_t hi, RangeSummandKind k, int64_t a, int64_t a2) {
    int64_t s = 0;
    for (int64_t i = lo; i < hi; i++) {
        if (k == RG_SUMMAND_CONST)
            s += a;
        else if (k == RG_SUMMAND_LINEAR)
            s += i;
        else
            s += (i >= a && i < a2) ? 1 : 0;
    }
    return s;
}

static int test_reduce_collapse(void) {
    struct {
        int64_t lo, hi, a, a2;
        RangeSummandKind k;
    } cases[] = {
        {0, 10, 3, 0, RG_SUMMAND_CONST},   {2, 9, 0, 0, RG_SUMMAND_LINEAR},
        {0, 100, 0, 0, RG_SUMMAND_LINEAR}, {0, 20, 5, 12, RG_SUMMAND_GATE},
        {3, 15, 0, 8, RG_SUMMAND_GATE},    {0, 7, 10, 20, RG_SUMMAND_GATE},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int64_t got  = -1;
        int ok       = cml_range_sum_collapse(cases[i].lo, cases[i].hi, cases[i].k, cases[i].a,
                                              cases[i].a2, &got);
        int64_t want = brute_sum(cases[i].lo, cases[i].hi, cases[i].k, cases[i].a, cases[i].a2);
        if (!ok || got != want)
            return 0;
    }
    return 1;
}

/**
 * @brief Base offsets the cml_rangeify_chain_map of the movement chain ending at y over x yields.
 * @param y Tensor*
 * @param x Tensor*
 * @param off int64_t*
 * @return int
 */
static int chain_offsets_of(Tensor* y, Tensor* x, int64_t* off) {
    struct IRNode* chain[8];
    int nc       = 0;
    Tensor* base = y;
    while (base && base->ir_node && nc < 8) {
        struct IRNode* mv = base->ir_node;
        if (mv->type != UOP_RESHAPE && mv->type != UOP_PERMUTE && mv->type != UOP_EXPAND &&
            mv->type != UOP_SHRINK && mv->type != UOP_FLIP)
            break;
        chain[nc++] = mv;
        base        = mv->inputs[0];
    }
    if (nc == 0 || base != x)
        return 0;
    int64_t* m =
        cml_rangeify_chain_map(chain, nc, base, chain[0]->output_shape, chain[0]->output_ndim);
    if (!m)
        return 0;
    cml_ixmap_offsets(m, 0, (int64_t)y->numel, off);
    cml_free(m);
    return 1;
}

/**
 * @brief Chain offsets through a reshape of a transposed (non-contiguous) view, then flip and
 * narrow.
 * @return int
 */
static int test_chain_offsets_reshape_noncontig(void) {
    float d[12] = {0};
    int sh[2]   = {3, 4};
    int rs[2]   = {2, 6};
    Tensor* x   = cml_tensor(d, sh, 2, NULL);
    Tensor* t   = cml_transpose(x, 0, 1);
    Tensor* r   = cml_reshape(t, rs, 2);
    Tensor* f   = cml_flip(r, 1);
    Tensor* n   = tensor_narrow(f, 1, 1, 4);
    int64_t off[8];
    int ok = n && chain_offsets_of(n, x, off);
    for (int p = 0; ok && p < 2; p++)
        for (int q = 0; q < 4; q++) {
            int64_t fl = p * 6 + (4 - q);
            ok &= off[p * 4 + q] == (fl % 3) * 4 + fl / 3;
        }
    tensor_free(n);
    tensor_free(f);
    tensor_free(r);
    tensor_free(t);
    tensor_free(x);
    return ok;
}

/**
 * @brief Chain offsets through permute, flip and narrow composed into one strided view.
 * @return int
 */
static int test_chain_offsets_strided(void) {
    float d[24] = {0};
    int sh[3]   = {2, 3, 4};
    Tensor* x   = cml_tensor(d, sh, 3, NULL);
    Tensor* t   = cml_transpose(x, 0, 2);
    Tensor* f   = cml_flip(t, 1);
    Tensor* n   = tensor_narrow(f, 0, 1, 2);
    int64_t off[12];
    int ok = n && chain_offsets_of(n, x, off);
    for (int i = 0; ok && i < 2; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 2; k++)
                ok &= off[(i * 3 + j) * 2 + k] == k * 12 + (2 - j) * 4 + (i + 1);
    tensor_free(n);
    tensor_free(f);
    tensor_free(t);
    tensor_free(x);
    return ok;
}

int main(void) {
    setenv("CML_RANGEIFY", "1", 1);
    cml_init();
    printf("=== rangeify movement executor ===\n");
    TEST(permute_flip);
    TEST(shrink_reshape);
    TEST(pad_constant);
    TEST(reduce_collapse);
    TEST(chain_offsets_reshape_noncontig);
    TEST(chain_offsets_strided);
    cml_cleanup();
    return TEST_SUMMARY();
}
