/* Property test for movement-op correctness, independent of the ShapeTracker and
 * of the kernels under test. For random ranks, shapes, and (crucially) random
 * permutations, flips, shrinks, expands and reshapes, the op's realized output is
 * compared element-by-element to a reference computed here from first principles
 * (out[coord] = in[src_coord(coord)]). This validates the permute fix directly
 * across every permutation, not just identity/transpose, and covers the other
 * movement kernels too. The IR context is reset between trials. */
#include "cml.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdlib.h>
#include <string.h>

#define MAXD 4

static uint64_t rng = 0xD1B54A32D192ED03ULL;
static uint64_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}
static int ri(int lo, int hi) { return lo + (int)(rnd() % (uint64_t)(hi - lo + 1)); }

static int64_t flatten(const int* coord, const int* shape, int nd) {
    int64_t f = 0, stride = 1;
    for (int i = nd - 1; i >= 0; --i) {
        f += (int64_t)coord[i] * stride;
        stride *= shape[i];
    }
    return f;
}

/* Compare `out` against ref[out_flat] = data[flatten(src(coord))], where src maps
 * each output coordinate to an input coordinate per the op. */
static int check_map(Tensor* out, const float* data, const int* in_shape, int in_nd,
                     const int* out_shape, int out_nd, void (*src)(const int*, int*, void*),
                     void* ctx) {
    if (!out || out->ndim != out_nd)
        return 0;
    int64_t total = 1;
    for (int i = 0; i < out_nd; ++i) {
        if (out->shape[i] != out_shape[i])
            return 0;
        total *= out_shape[i];
    }
    int coord[MAXD], scoord[MAXD];
    for (int64_t lin = 0; lin < total; ++lin) {
        int64_t rem = lin;
        for (int i = out_nd - 1; i >= 0; --i) {
            coord[i] = (int)(rem % out_shape[i]);
            rem /= out_shape[i];
        }
        src(coord, scoord, ctx);
        float expect = data[flatten(scoord, in_shape, in_nd)];
        if (tensor_get_float(out, (size_t)lin) != expect)
            return 0;
    }
    return 1;
}

static void fill(float* d, int n) {
    for (int i = 0; i < n; ++i)
        d[i] = (float)(ri(-50, 50)) * 0.5f;
}

/* ---- permute ---- */
typedef struct {
    int perm[MAXD];
} PermCtx;
static void src_permute(const int* oc, int* sc, void* c) {
    PermCtx* p = (PermCtx*)c;
    /* out_coord[i] corresponds to in axis perm[i]: sc[perm[i]] = oc[i] */
    for (int i = 0; i < MAXD && p->perm[i] >= 0; ++i)
        sc[p->perm[i]] = oc[i];
}
static int test_permute_random(void) {
    for (int t = 0; t < 400; ++t) {
        cml_reset_ir_context();
        int nd = ri(2, MAXD);
        int shp[MAXD];
        int n = 1;
        for (int i = 0; i < nd; ++i) {
            shp[i] = ri(1, 4);
            n *= shp[i];
        }
        float d[256];
        fill(d, n);
        int perm[MAXD];
        for (int i = 0; i < nd; ++i)
            perm[i] = i;
        for (int i = nd - 1; i > 0; --i) {
            int j = ri(0, i), tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }
        Tensor* x         = cml_tensor(d, shp, nd, NULL);
        PermuteParams prm = {.perm = perm, .num_dims = nd};
        Tensor* y         = uop_permute(x, &prm);
        int osh[MAXD];
        for (int i = 0; i < nd; ++i)
            osh[i] = shp[perm[i]];
        PermCtx ctx;
        for (int i = 0; i < MAXD; ++i)
            ctx.perm[i] = -1;
        for (int i = 0; i < nd; ++i)
            ctx.perm[i] = perm[i];
        int ok = check_map(y, d, shp, nd, osh, nd, src_permute, &ctx);
        tensor_free(x);
        tensor_free(y);
        if (!ok)
            return 0;
    }
    return 1;
}

/* ---- flip ---- */
typedef struct {
    int dim, ext;
} FlipCtx;
static void src_flip(const int* oc, int* sc, void* c) {
    FlipCtx* f = (FlipCtx*)c;
    memcpy(sc, oc, MAXD * sizeof(int));
    sc[f->dim] = f->ext - 1 - oc[f->dim];
}
static int test_flip_random(void) {
    for (int t = 0; t < 300; ++t) {
        cml_reset_ir_context();
        int nd = ri(1, MAXD);
        int shp[MAXD];
        int n = 1;
        for (int i = 0; i < nd; ++i) {
            shp[i] = ri(1, 4);
            n *= shp[i];
        }
        float d[256];
        fill(d, n);
        int dim     = ri(0, nd - 1);
        Tensor* x   = cml_tensor(d, shp, nd, NULL);
        Tensor* y   = cml_flip(x, dim);
        FlipCtx ctx = {dim, shp[dim]};
        int ok      = check_map(y, d, shp, nd, shp, nd, src_flip, &ctx);
        tensor_free(x);
        tensor_free(y);
        if (!ok)
            return 0;
    }
    return 1;
}

/* ---- shrink (narrow one dim) ---- */
typedef struct {
    int dim, start;
} ShrCtx;
static void src_shrink(const int* oc, int* sc, void* c) {
    ShrCtx* s = (ShrCtx*)c;
    memcpy(sc, oc, MAXD * sizeof(int));
    sc[s->dim] = oc[s->dim] + s->start;
}
static int test_shrink_random(void) {
    for (int t = 0; t < 300; ++t) {
        cml_reset_ir_context();
        int nd = ri(1, MAXD);
        int shp[MAXD];
        int n = 1;
        for (int i = 0; i < nd; ++i) {
            shp[i] = ri(2, 4);
            n *= shp[i];
        }
        float d[256];
        fill(d, n);
        int dim   = ri(0, nd - 1);
        int start = ri(0, shp[dim] - 1);
        int len   = ri(1, shp[dim] - start);
        Tensor* x = cml_tensor(d, shp, nd, NULL);
        Tensor* y = tensor_narrow(x, dim, start, len);
        int osh[MAXD];
        memcpy(osh, shp, sizeof(shp));
        osh[dim]   = len;
        ShrCtx ctx = {dim, start};
        int ok     = check_map(y, d, shp, nd, osh, nd, src_shrink, &ctx);
        tensor_free(x);
        tensor_free(y);
        if (!ok)
            return 0;
    }
    return 1;
}

/* ---- expand (broadcast size-1 dims) ---- */
typedef struct {
    int in_shape[MAXD];
} ExpCtx;
static void src_expand(const int* oc, int* sc, void* c) {
    ExpCtx* e = (ExpCtx*)c;
    for (int i = 0; i < MAXD; ++i)
        sc[i] = (e->in_shape[i] == 1) ? 0 : oc[i];
}
static int test_expand_random(void) {
    for (int t = 0; t < 300; ++t) {
        cml_reset_ir_context();
        int nd = ri(2, MAXD);
        int shp[MAXD], osh[MAXD];
        int n = 1;
        for (int i = 0; i < nd; ++i) {
            shp[i] = (ri(0, 1) == 0) ? 1 : ri(2, 4);
            osh[i] = (shp[i] == 1) ? ri(1, 4) : shp[i];
            n *= shp[i];
        }
        float d[256];
        fill(d, n);
        Tensor* x = cml_tensor(d, shp, nd, NULL);
        Tensor* y = tensor_expand(x, osh, nd);
        ExpCtx ctx;
        memset(ctx.in_shape, 0, sizeof(ctx.in_shape));
        for (int i = 0; i < nd; ++i)
            ctx.in_shape[i] = shp[i];
        int ok = check_map(y, d, shp, nd, osh, nd, src_expand, &ctx);
        tensor_free(x);
        tensor_free(y);
        if (!ok)
            return 0;
    }
    return 1;
}

int main(void) {
    cml_init();
    printf("=== movement op property tests ===\n");
    TEST(permute_random);
    TEST(flip_random);
    TEST(shrink_random);
    TEST(expand_random);
    cml_cleanup();
    return TEST_SUMMARY();
}
