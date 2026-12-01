/* Property test for movement fusion into fused elementwise kernels. For many
 * random trials it picks a random movement op (transpose/flip/narrow) on a random
 * shape, then builds a RANDOM elementwise chain (relu followed by 1-3 add/sub/mul
 * steps against random biases) over it. The fused result (default-on) is compared
 * against the same chain recomputed in C from the movement materialized by the
 * ordinary non-fused kernel - an independent path. Each trial asserts fusion
 * actually fired. This generalizes well beyond the fixed relu+add coverage cases:
 * random shapes, random chain shapes/ops, and random movement params. */
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdlib.h>
#include <string.h>

extern long cml_st_fuse_hits;

#define MAXD 4
#define MAXN 64

static uint64_t rng = 0x94D049BB133111EBULL;
static uint64_t rnd(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}
static int ri(int lo, int hi) { return lo + (int)(rnd() % (uint64_t)(hi - lo + 1)); }
static float rf(void) { return (float)ri(-40, 40) * 0.25f; }

/* Apply a random movement op to a fresh tensor built from d/shp. Returns the
 * movement tensor; writes the output numel. Both ax/params come from the shared
 * spec so the reference and fused builds are identical. */
typedef struct {
    int op; /* 0 transpose, 1 flip, 2 narrow */
    int a0, a1, start, len;
} MovSpec;

static Tensor* build_mov(const float* d, const int* shp, int nd, const MovSpec* s, size_t* onumel) {
    Tensor* x = cml_tensor(d, shp, nd, NULL);
    Tensor* y = NULL;
    if (s->op == 0)
        y = cml_transpose(x, s->a0, s->a1);
    else if (s->op == 1)
        y = cml_flip(x, s->a0);
    else
        y = tensor_narrow(x, s->a0, s->start, s->len);
    if (y && onumel)
        *onumel = y->numel;
    tensor_free(x);
    return y;
}

/* One chain step: result = op(x, bias) with op in {+,-,*}. */
typedef struct {
    int op; /* 0 add, 1 sub, 2 mul */
    float bias[MAXN];
} ChainStep;

static float apply_step(const ChainStep* st, float x, int i) {
    float b = st->bias[i];
    if (st->op == 0)
        return x + b;
    if (st->op == 1)
        return x - b;
    return x * b;
}

static int test_fusion_random(void) {
    for (int t = 0; t < 400; ++t) {
        cml_reset_ir_context();
        int nd = ri(2, MAXD);
        int shp[MAXD];
        int n = 1;
        for (int i = 0; i < nd; ++i) {
            shp[i] = ri(2, 3);
            n *= shp[i];
        }
        if (n > MAXN)
            continue;
        float d[MAXN];
        for (int i = 0; i < n; ++i)
            d[i] = rf();

        MovSpec s;
        s.op = ri(0, 2);
        if (s.op == 0) { /* transpose two distinct axes */
            s.a0 = ri(0, nd - 1);
            s.a1 = ri(0, nd - 1);
            if (s.a0 == s.a1)
                s.a1 = (s.a1 + 1) % nd;
        } else if (s.op == 1) {
            s.a0 = ri(0, nd - 1);
        } else {
            s.a0    = ri(0, nd - 1);
            s.start = ri(0, shp[s.a0] - 1);
            s.len   = ri(1, shp[s.a0] - s.start);
        }

        size_t on   = 0;
        Tensor* mvf = build_mov(d, shp, nd, &s, &on);
        if (!mvf || on == 0 || on > MAXN) {
            tensor_free(mvf);
            continue;
        }
        /* bias tensors share the movement's output shape so the elementwise ops
         * are full-size (no broadcast). */
        int osh[MAXD], ond = mvf->ndim;
        for (int i = 0; i < ond; ++i)
            osh[i] = mvf->shape[i];

        /* random chain: relu then 1..3 binary steps against random biases */
        int steps = ri(1, 3);
        ChainStep ch[3];
        for (int k = 0; k < steps; ++k) {
            ch[k].op = ri(0, 2);
            for (size_t i = 0; i < on; ++i)
                ch[k].bias[i] = rf();
        }

        long hits0  = cml_st_fuse_hits;
        Tensor* cur = cml_relu(mvf);
        for (int k = 0; k < steps; ++k) {
            Tensor* bt = cml_tensor(ch[k].bias, osh, ond, NULL);
            Tensor* nx = (ch[k].op == 0)   ? cml_add(cur, bt)
                         : (ch[k].op == 1) ? cml_sub(cur, bt)
                                           : cml_mul(cur, bt);
            tensor_free(bt);
            tensor_free(cur);
            cur = nx;
        }
        float got[MAXN];
        for (size_t i = 0; i < on; ++i)
            got[i] = tensor_get_float(cur, i);
        int fired = cml_st_fuse_hits > hits0;
        tensor_free(cur);
        tensor_free(mvf);

        /* reference: movement via the ordinary kernel, chain recomputed in C */
        size_t on2  = 0;
        Tensor* mvr = build_mov(d, shp, nd, &s, &on2);
        int ok      = (mvr && on2 == on && fired);
        for (size_t i = 0; ok && i < on; ++i) {
            float v = tensor_get_float(mvr, i);
            float r = v > 0.0f ? v : 0.0f; /* relu */
            for (int k = 0; k < steps; ++k)
                r = apply_step(&ch[k], r, (int)i);
            if (got[i] != r)
                ok = 0;
        }
        tensor_free(mvr);
        if (!ok)
            return 0;
    }
    return 1;
}

/* Apply a chain of TWO movement ops, then relu(.)+relu(.) through the fuser, and
 * compare to the same chain materialized by the ordinary kernel. The whole
 * 2-movement chain must fuse into one base read. */
static Tensor* chain2(const float* d, const int* shp, int nd, int which) {
    Tensor* x  = cml_tensor(d, shp, nd, NULL);
    Tensor* m1 = NULL;
    switch (which) {
    case 0:
        m1 = cml_transpose(x, 0, 1);
        break; /* then flip */
    case 1:
        m1 = cml_flip(x, 0);
        break; /* then transpose */
    default:
        m1 = tensor_narrow(x, 1, 1, shp[1] - 1);
        break; /* then flip */
    }
    tensor_free(x);
    Tensor* m2 = NULL;
    switch (which) {
    case 0:
        m2 = cml_flip(m1, 1);
        break;
    case 1:
        m2 = cml_transpose(m1, 0, 1);
        break;
    default:
        m2 = cml_flip(m1, 0);
        break;
    }
    tensor_free(m1);
    return m2;
}

static int test_chain_fusion(void) {
    float d[24];
    for (int i = 0; i < 24; i++)
        d[i] = (float)(i - 11) * 0.5f;
    int shp[2] = {4, 6};
    for (int which = 0; which < 3; which++) {
        cml_reset_ir_context();
        Tensor* mvf = chain2(d, shp, 2, which);
        size_t on   = mvf->numel;
        long h0     = cml_st_fuse_hits;
        Tensor* a   = cml_relu(mvf);
        Tensor* y   = cml_add(a, a);
        float got[24];
        for (size_t i = 0; i < on; i++)
            got[i] = tensor_get_float(y, i);
        int fired = cml_st_fuse_hits > h0;
        tensor_free(a);
        tensor_free(y);
        tensor_free(mvf);

        Tensor* mvr = chain2(d, shp, 2, which);
        int ok      = (mvr && mvr->numel == on && fired);
        for (size_t i = 0; ok && i < on; i++) {
            float v = tensor_get_float(mvr, i);
            float r = 2.0f * (v > 0.0f ? v : 0.0f);
            if (got[i] != r)
                ok = 0;
        }
        tensor_free(mvr);
        if (!ok)
            return 0;
    }
    return 1;
}

int main(void) {
    setenv("CML_ST_FUSE", "1", 1); /* exercise fusion regardless of the ambient setting */
    cml_init();
    printf("=== movement fusion property test ===\n");
    TEST(fusion_random);
    TEST(chain_fusion);
    printf("  total fusion hits: %ld\n", cml_st_fuse_hits);
    cml_cleanup();
    return TEST_SUMMARY();
}
