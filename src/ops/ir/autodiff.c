/*
 * Graph-level reverse-mode autodiff.
 *
 * Instead of the eager cpu_backward_node engine (which writes ->grad->data
 * directly), this computes gradients by walking the primitive UOP graph in
 * reverse and emitting each primitive's VJP as *more UOP nodes* into the same
 * lazy graph, via the ordinary uop_* builders. The result: every parameter's
 * ->grad becomes a lazy IR subgraph, realized (and fusable) alongside forward.
 *
 * Run AFTER cml_ir_decompose so we only need VJPs for the minimal primitive
 * set. Covered here: ADD MUL MAX MATMUL SUM RESHAPE PERMUTE EXPAND EXP LOG
 * RECIP SQRT SIN NEG; FILL/CONST/CMPLT contribute no gradient. Ops without a
 * rule yet are skipped (grad does not flow through them) - the eager engine
 * remains the default until coverage is complete.
 */
#include "ops/ir/autodiff.h"
#include "ops/ir/internal.h"
#include "ops/ir/decompose.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Backward-mode selector: graph-level autodiff is now the DEFAULT (gradients
 * emitted as UOPs into the same lazy graph). The eager cpu_backward_node engine
 * remains available as a fallback via GRAD_MODE=eager (or =0). Cached.
 * @return (int)
 */
int cml_autodiff_use_graph(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* m = getenv("GRAD_MODE");
        cached        = (m && (strcmp(m, "eager") == 0 || strcmp(m, "0") == 0)) ? 0 : 1;
    }
    return cached;
}

/**
 * Strict-gradient policy: when CML_STRICT_GRAD=1, a backward walk that
 * reaches an op with no VJP records an error and fails the backward instead
 * of silently producing no gradient - silent zero-flow is the single most
 * dangerous correctness class for users. Default off for backwards
 * compatibility with graphs that intentionally detach exotic ops.
 * @return (int)
 */
static int autodiff_strict_grad(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* s = getenv("CML_STRICT_GRAD");
        cached        = (s && s[0] == '1') ? 1 : 0;
    }
    return cached;
}

/* ── value→grad map (linear scan; graphs are modest) ──────────────────── */
typedef struct {
    Tensor* val;
    Tensor* grad;
} GradPair;
typedef struct {
    GradPair* items;
    int count, cap;
} GradMap;

/**
 * Look up the accumulated gradient for a value tensor, or NULL if none.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @return (Tensor*)
 */
static Tensor* gm_get(GradMap* m, Tensor* v) {
    for (int i = 0; i < m->count; i++)
        if (m->items[i].val == v)
            return m->items[i].grad;
    return NULL;
}
/**
 * Set (or insert) the gradient for a value tensor, growing the map as needed.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @param g (Tensor*)
 * @return (void)
 */
static void gm_put(GradMap* m, Tensor* v, Tensor* g) {
    for (int i = 0; i < m->count; i++)
        if (m->items[i].val == v) {
            m->items[i].grad = g;
            return;
        }
    if (m->count == m->cap) {
        m->cap   = m->cap ? m->cap * 2 : 16;
        m->items = cml_realloc(m->items, (size_t)m->cap * sizeof(GradPair));
    }
    m->items[m->count].val  = v;
    m->items[m->count].grad = g;
    m->count++;
}
/**
 * accumulate: grad[v] += contrib (sum on fan-out)
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @param contrib (Tensor*)
 * @return (void)
 */
static void gm_accum(GradMap* m, Tensor* v, Tensor* contrib) {
    if (!contrib)
        return;
    Tensor* g = gm_get(m, v);
    gm_put(m, v, g ? uop_add(g, contrib) : contrib);
}

/* ── param'd movement builders ────────────────────────────────────────── */
/**
 * A constant shaped like `t`, for gradient expressions that need one.
 * @param t (Tensor*)
 * @param v (float)
 * @return (Tensor*)
 */
static Tensor* ad_k(Tensor* t, float v) { return uop_fill(t->shape, t->ndim, v); }

/**
 * Reshape helper that packs shape into ReshapeParams and emits a RESHAPE uop.
 * @param x (Tensor*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* ad_reshape(Tensor* x, const int* shape, int ndim) {
    ReshapeParams p;
    int buf[16];
    memcpy(buf, shape, (size_t)ndim * sizeof(int));
    p.new_shape = buf;
    p.new_ndim  = ndim;
    return uop_reshape(x, &p);
}
/**
 * Expand (broadcast) helper that packs shape into ExpandParams and emits EXPAND.
 * @param x (Tensor*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* ad_expand(Tensor* x, const int* shape, int ndim) {
    ExpandParams p;
    int buf[16];
    memcpy(buf, shape, (size_t)ndim * sizeof(int));
    p.new_shape = buf;
    p.new_ndim  = ndim;
    return uop_expand(x, &p);
}
/**
 * Reverse cumulative sum along `dim`: revcum(x)[i] = sum over j >= i of x[j].
 *
 * The cumulative ops all need it and there is no flip primitive, so it is built
 * from the identity revcum = total - cumsum + x, which needs only a reduction
 * and a forward cumsum.
 * @param x (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* ad_revcumsum(Tensor* x, int dim) {
    if (!x)
        return NULL;
    int d[1]        = {dim};
    ReduceParams rp = {d, 1, true};
    Tensor* total   = uop_sum(x, &rp); /* keepdim, broadcasts back */
    if (!total)
        return NULL;
    Tensor* tot_b = ad_expand(total, x->shape, x->ndim);
    Tensor* cum   = uop_cumsum(x, dim);
    if (!tot_b || !cum)
        return NULL;
    return uop_add(uop_sub(tot_b, cum), x);
}

/**
 * Permute helper that packs perm into PermuteParams and emits a PERMUTE uop.
 * @param x (Tensor*)
 * @param perm (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* ad_permute(Tensor* x, const int* perm, int ndim) {
    PermuteParams p;
    int buf[16];
    memcpy(buf, perm, (size_t)ndim * sizeof(int));
    p.perm     = buf;
    p.num_dims = ndim;
    return uop_permute(x, &p);
}
/**
 * Sum helper that packs dims/keepdim into ReduceParams and emits a SUM uop.
 * @param x (Tensor*)
 * @param dims (const int*)
 * @param ndims (int)
 * @param keepdim (bool)
 * @return (Tensor*)
 */
static Tensor* ad_sum(Tensor* x, const int* dims, int ndims, bool keepdim) {
    ReduceParams p;
    int buf[16];
    if (dims && ndims > 0) {
        memcpy(buf, dims, (size_t)ndims * sizeof(int));
        p.dims = buf;
    } else
        p.dims = NULL;
    p.num_dims = ndims;
    p.keepdim  = keepdim;
    return uop_sum(x, &p);
}
/* transpose the last two axes of an ndim tensor */
/**
 * Sum over several axes.
 *
 * The reduce kernels only implement num_dims == 1 -- a ReduceParams naming two
 * axes does not reduce both -- so this peels them one at a time. Highest axis
 * first, because dropping an axis shifts every index above it.
 * @param x (Tensor*)
 * @param axes (int*)
 * @param n (int)
 * @return (Tensor*)
 */
static Tensor* ad_sum_axes(Tensor* x, int* axes, int n) {
    if (!x || n <= 0)
        return x;
    int a[16];
    memcpy(a, axes, (size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) /* descending */
        for (int j = i + 1; j < n; j++)
            if (a[j] > a[i]) {
                int t = a[i];
                a[i]  = a[j];
                a[j]  = t;
            }
    Tensor* r = x;
    for (int i = 0; i < n && r; i++) {
        int d[1] = {a[i]};
        r        = ad_sum(r, d, 1, false);
    }
    return r;
}

/**
 * Transpose the last two axes of an ndim tensor (identity perm for ndim < 2).
 * @param x (Tensor*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* ad_transpose(Tensor* x, int ndim) {
    int perm[16];
    for (int i = 0; i < ndim; i++)
        perm[i] = i;
    if (ndim >= 2) {
        perm[ndim - 2] = ndim - 1;
        perm[ndim - 1] = ndim - 2;
    }
    return ad_permute(x, perm, ndim);
}

/**
 * Reduce `g` (whose shape == some broadcast of `tshape`) back down to tshape:
 * sum over any leading extra axes and any axis where the target size is 1.
 * @param g (Tensor*)
 * @param tshape (const int*)
 * @param tndim (int)
 * @return (Tensor*)
 */
static Tensor* unbroadcast(Tensor* g, const int* tshape, int tndim) {
    if (!g)
        return NULL;
    int gnd = g->ndim;
    if (gnd == tndim) {
        bool same = true;
        for (int i = 0; i < tndim; i++)
            if (g->shape[i] != tshape[i]) {
                same = false;
                break;
            }
        if (same)
            return g;
    }
    /* sum leading extra dims */
    int lead = gnd - tndim;
    for (int i = 0; i < lead; i++) {
        int d0[1] = {0};
        g         = ad_sum(g, d0, 1, false); /* drop axis 0 */
    }
    /* now g->ndim == tndim; sum axes where target is 1 but g is not */
    for (int i = 0; i < tndim; i++) {
        if (tshape[i] == 1 && g->shape[i] != 1) {
            int di[1] = {i};
            g         = ad_sum(g, di, 1, true); /* keepdim to preserve rank */
        }
    }
    return g;
}

/* Vector-Jacobian product for one op: accumulate each input's gradient from the
 * output gradient g. The derivative of an op is defined once here as a table
 * entry rather than a switch case, so the reverse pass dispatches through VJP[]
 * and new ops register by adding a row. */
typedef void (*CMLVjpFn)(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b);

/** @brief d(a+b): grad flows unchanged to both. */
static void vjp_add(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(g, a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(g, b->shape, b->ndim));
}
/** @brief d(a-b): +g to a, -g to b. */
static void vjp_sub(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(g, a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_neg(g), b->shape, b->ndim));
}
/** @brief d(a*b): g*b to a, g*a to b. */
static void vjp_mul(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(uop_mul(g, b), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_mul(g, a), b->shape, b->ndim));
}
/** @brief d(max(a,b)): grad flows to the larger operand (ties to a). */
static void vjp_max(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(uop_mul(g, uop_cmpge(a, b)), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_mul(g, uop_cmplt(a, b)), b->shape, b->ndim));
}
/** @brief d(-a): -g. */
static void vjp_neg(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_neg(g));
}
/** @brief d(A@B): dA = g@Bᵀ, dB = Aᵀ@g (last two axes transposed). */
static void vjp_matmul(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, uop_matmul(g, ad_transpose(b, b->ndim)));
    gm_accum(m, b, uop_matmul(ad_transpose(a, a->ndim), g));
}

/** @brief d(e^a) = e^a = out. */
static void vjp_exp(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    gm_accum(m, a, uop_mul(g, nd->output));
}
/** @brief d(log a) = 1/a. */
static void vjp_log(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(a)));
}
/** @brief d(sqrt a) = 0.5/out. */
static void vjp_sqrt(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_mul(uop_fill(out->shape, out->ndim, 0.5f), uop_recip(out))));
}
/** @brief d(1/a) = -out². */
static void vjp_recip(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_neg(uop_mul(out, out))));
}
/** @brief d(|a|) = sign(a). */
static void vjp_abs(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sign(a)));
}
/** @brief d(sin a) = cos a. */
static void vjp_sin(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_cos(a)));
}
/** @brief d(cos a) = -sin a. */
static void vjp_cos(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_neg(uop_mul(g, uop_sin(a))));
}

/** @brief d(asin a) = 1/sqrt(1-a²). */
static void vjp_asin(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(
        m, a,
        uop_mul(g, uop_rsqrt(uop_max(uop_sub(ad_k(a, 1.0f), uop_square(a)), ad_k(a, 1e-12f)))));
}
/** @brief d(acos a) = -1/sqrt(1-a²). */
static void vjp_acos(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a,
             uop_neg(uop_mul(
                 g, uop_rsqrt(uop_max(uop_sub(ad_k(a, 1.0f), uop_square(a)), ad_k(a, 1e-12f))))));
}
/** @brief d(atan a) = 1/(1+a²). */
static void vjp_atan(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_add(ad_k(a, 1.0f), uop_square(a)))));
}
/** @brief d(asinh a) = 1/sqrt(a²+1). */
static void vjp_asinh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_rsqrt(uop_add(uop_square(a), ad_k(a, 1.0f)))));
}
/** @brief d(acosh a) = 1/sqrt(a²-1). */
static void vjp_acosh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(
        m, a,
        uop_mul(g, uop_rsqrt(uop_max(uop_sub(uop_square(a), ad_k(a, 1.0f)), ad_k(a, 1e-12f)))));
}
/** @brief d(atanh a) = 1/(1-a²). */
static void vjp_atanh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(
        m, a,
        uop_mul(g, uop_recip(uop_max(uop_sub(ad_k(a, 1.0f), uop_square(a)), ad_k(a, 1e-12f)))));
}
/** @brief d(erf a) = 2/sqrt(pi)·e^(-a²). */
static void vjp_erf(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a,
             uop_mul(g, uop_mul(ad_k(a, 1.1283791670955126f), uop_exp(uop_neg(uop_square(a))))));
}
/** @brief d(sinh a) = cosh a. */
static void vjp_sinh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_cosh(a)));
}
/** @brief d(cosh a) = sinh a. */
static void vjp_cosh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sinh(a)));
}
/** @brief d(log2 a) = 1/(a·ln2). */
static void vjp_log2(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_mul(a, ad_k(a, 0.6931471805599453f)))));
}
/** @brief d(log10 a) = 1/(a·ln10). */
static void vjp_log10(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_mul(a, ad_k(a, 2.302585092994046f)))));
}
/** @brief d(2^a) = out·ln2. */
static void vjp_exp2(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_mul(nd->output, ad_k(a, 0.6931471805599453f))));
}

/** @brief d(sigmoid a) = out·(1-out). */
static void vjp_sigmoid(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_mul(out, uop_sub(ad_k(a, 1.0f), out))));
}
/** @brief d(tanh a) = 1-out². */
static void vjp_tanh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_sub(ad_k(a, 1.0f), uop_square(out))));
}
/** @brief d(rsqrt a) = -½·out³. */
static void vjp_rsqrt(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_neg(uop_mul(g, uop_mul(ad_k(a, 0.5f), uop_mul(out, uop_mul(out, out))))));
}
/** @brief d(a²) = 2a. */
static void vjp_square(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_mul(ad_k(a, 2.0f), a)));
}
/** @brief d(tan a) = 1+out². */
static void vjp_tan(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_add(ad_k(a, 1.0f), uop_square(out))));
}
/** @brief d(softplus a) = sigmoid(a). */
static void vjp_softplus(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sigmoid(a)));
}
/** @brief d(softsign a) = 1/(1+|a|)². */
static void vjp_softsign(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_square(uop_add(ad_k(a, 1.0f), uop_abs(a))))));
}
/** @brief d(logsigmoid a) = sigmoid(-a). */
static void vjp_logsigmoid(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sigmoid(uop_neg(a))));
}
/** @brief d(floor/ceil/round/sign) = 0. */
static void vjp_zero(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)g;
    (void)b;
    gm_accum(m, a, ad_k(a, 0.0f));
}

static const CMLVjpFn VJP[UOP_COUNT] = {
    [UOP_ADD] = vjp_add,           [UOP_SUB] = vjp_sub,           [UOP_MUL] = vjp_mul,
    [UOP_MAX] = vjp_max,           [UOP_NEG] = vjp_neg,           [UOP_MATMUL] = vjp_matmul,
    [UOP_EXP] = vjp_exp,           [UOP_LOG] = vjp_log,           [UOP_SQRT] = vjp_sqrt,
    [UOP_RECIP] = vjp_recip,       [UOP_ABS] = vjp_abs,           [UOP_SIN] = vjp_sin,
    [UOP_COS] = vjp_cos,           [UOP_ASIN] = vjp_asin,         [UOP_ACOS] = vjp_acos,
    [UOP_ATAN] = vjp_atan,         [UOP_ASINH] = vjp_asinh,       [UOP_ACOSH] = vjp_acosh,
    [UOP_ATANH] = vjp_atanh,       [UOP_ERF] = vjp_erf,           [UOP_SINH] = vjp_sinh,
    [UOP_COSH] = vjp_cosh,         [UOP_LOG2] = vjp_log2,         [UOP_LOG10] = vjp_log10,
    [UOP_EXP2] = vjp_exp2,         [UOP_SIGMOID] = vjp_sigmoid,   [UOP_TANH] = vjp_tanh,
    [UOP_RSQRT] = vjp_rsqrt,       [UOP_SQUARE] = vjp_square,     [UOP_TAN] = vjp_tan,
    [UOP_SOFTPLUS] = vjp_softplus, [UOP_SOFTSIGN] = vjp_softsign, [UOP_LOGSIGMOID] = vjp_logsigmoid,
    [UOP_FLOOR] = vjp_zero,        [UOP_CEIL] = vjp_zero,         [UOP_ROUND] = vjp_zero,
    [UOP_SIGN] = vjp_zero,
};

/**
 * ── the reverse pass ───────────────────────────────────────────────────
 * @param ir (CMLGraph_t)
 * @param loss_node (struct IRNode*)
 * @param seed (Tensor*)
 * @param differentiable_grads (bool)
 * @return (int)
 */
int cml_ir_grad(CMLGraph_t ir, struct IRNode* loss_node, Tensor* seed, bool differentiable_grads) {
    if (!ir || !loss_node || !loss_node->output)
        return -1;

    /* Ensure the FORWARD graph is fully decomposed to primitives before the
     * reverse walk. The is_decomposed flag is sticky per context; if the
     * context was realized early (e.g. weight init) any composites added
     * afterward (TANH, SIGMOID, …) stay un-lowered and would have no VJP.
     * Once backward nodes DO exist (double-backward) a whole-graph re-lower
     * would corrupt them, so only ops appended after the previous pass's
     * frontier are lowered instead. */
    Tensor* loss_out        = loss_node->output; /* survives decompose (kept tensor) */
    bool had_backward_nodes = ir->has_backward_nodes;
    if (!ir->has_backward_nodes) {
        ir->is_decomposed = false;
        cml_ir_decompose(ir);
    } else if (ir->decomposed_frontier && ir->tail != ir->decomposed_frontier) {
        cml_ir_decompose_from(ir, ir->decomposed_frontier->next);
    }
    ir->decomposed_frontier = NULL; /* refreshed at the end of this pass */
    struct IRNode* resolved = (struct IRNode*)loss_out->ir_node;
    if (resolved)
        loss_node = resolved;

    /* collect nodes in forward (topological) order */
    int n = 0;
    for (struct IRNode* p = ir->head; p; p = p->next)
        n++;
    if (n == 0)
        return 0;
    struct IRNode** nodes = cml_malloc((size_t)n * sizeof(struct IRNode*));
    if (!nodes)
        return -1;
    {
        int i = 0;
        for (struct IRNode* p = ir->head; p; p = p->next)
            nodes[i++] = p;
    }

    GradMap map = {0};

    /* seed: the caller's d loss / d loss, else ones (loss dtype: an fp32 seed zeroes out
     * half/bf16 graphs - the executor drops mismatched-dtype grads) */
    Tensor* lo = loss_node->output;
    gm_put(&map, lo, seed ? seed : uop_fill_ex(lo->shape, lo->ndim, 1.0f, lo->dtype, lo->device));

    for (int i = n - 1; i >= 0; i--) {
        struct IRNode* nd = nodes[i];
        Tensor* out       = nd->output;
        Tensor* g         = gm_get(&map, out);
        if (!g)
            continue; /* nothing downstream needs this */

        Tensor* a = nd->num_inputs > 0 ? nd->inputs[0] : NULL;
        Tensor* b = nd->num_inputs > 1 ? nd->inputs[1] : NULL;

        /* Table-dispatched VJP: the op's derivative is a registered rule. */
        if ((int)nd->type >= 0 && (int)nd->type < UOP_COUNT && VJP[nd->type]) {
            VJP[nd->type](&map, nd, g, a, b);
            continue;
        }

        switch (nd->type) {
        case UOP_SPMM: {
            /* C = A_coo @ B ([M,K] sparse COO times [K,N] dense), expressed
             * with the primitive gather/mul/sum/scatter_add uops:
             *   dA_values[m] = Σ_j g[row_m, j]·B[col_m, j]
             *   dB           = Aᵀ g  (scatter-add of value-scaled gathered
             *                          rows of g along axis 0)
             * indices (input 0) is discrete; rows/cols (inputs 3/4) are eager
             * int32 columns of it. */
            SpMMParams* spp = (SpMMParams*)nd->params;
            if (spp && nd->num_inputs >= 5) {
                Tensor* vals = nd->inputs[1];
                Tensor* B    = nd->inputs[2];
                Tensor* rows = nd->inputs[3];
                Tensor* cols = nd->inputs[4];
                if (vals->numel == 0) {
                    /* No entries contribute; publish explicit zeros rather
                     * than routing through gathers of empty tensors (whose
                     * zero-element kernels just log errors). */
                    gm_accum(&map, vals,
                             uop_fill_ex(vals->shape, vals->ndim, 0.0f, vals->dtype, vals->device));
                    gm_accum(&map, B, uop_fill_ex(B->shape, B->ndim, 0.0f, B->dtype, B->device));
                    break;
                }
                Tensor* gr   = uop_gather(g, rows, 0); /* [nnz, N] */
                Tensor* bc   = uop_gather(B, cols, 0); /* [nnz, N] */
                Tensor* prod = (gr && bc) ? uop_mul(gr, bc) : NULL;
                if (prod)
                    gm_accum(&map, vals, uop_sum_dim(prod, 1, false));
                if (gr && vals->ndim == 1) {
                    int vsh[2] = {vals->shape[0], 1};
                    Tensor* vb = ad_expand(ad_reshape(vals, vsh, 2), gr->shape, 2);
                    if (vb)
                        gm_accum(&map, B, uop_scatter_add(cols, uop_mul(gr, vb), 0, spp->K));
                }
            }
            break;
        }
        case UOP_LINEAR: {
            /* out = x @ Wᵀ + b, W=[N,K]. dX = g@W, dW = (flatten g)ᵀ @ (flatten x),
             * db = sum(flatten g over rows). Flatten batch dims to rows. */
            Tensor* W = b; /* inputs[1] */
            int Kf    = a->shape[a->ndim - 1];
            int Nf    = W->shape[0];
            int TR    = (int)(a->numel / (size_t)Kf);
            gm_accum(&map, a, uop_matmul(g, W));
            int gf_s[2] = {TR, Nf}, xf_s[2] = {TR, Kf};
            Tensor* gf = ad_reshape(g, gf_s, 2);
            Tensor* xf = ad_reshape(a, xf_s, 2);
            gm_accum(&map, W, uop_matmul(ad_transpose(gf, 2), xf));
            if (nd->num_inputs > 2 && nd->inputs[2]) {
                int d0[1] = {0};
                gm_accum(&map, nd->inputs[2], ad_sum(gf, d0, 1, false));
            }
            break;
        }
        case UOP_CONV2D: {
            /* out = conv2d(x, w, bias), kept whole so the forward runs the direct
             * / Winograd / im2col executor instead of a lowered im2col+matmul
             * chain. The VJP is the adjoint of that equivalent lowering:
             *   im = im2col(x) [N*M,K], w2 = reshape(w,[Cout,K])
             *   mm = im @ w2ᵀ [N*M,Cout] -> out (reshape+permute to NCHW) + bias
             * so dx = col2im(g_mm @ w2), dw = reshape((imᵀ @ g_mm)ᵀ),
             * dbias = Σ_rows g_mm. groups==1 only (grouped convs stay on the
             * eager path). */
            Conv2DParams* cp = (Conv2DParams*)nd->params;
            Tensor* w        = b; /* inputs[1] */
            if (!cp || !a || !w || a->ndim != 4 || w->ndim != 4)
                break;
            if ((cp->groups > 0 ? cp->groups : 1) != 1)
                break;
            int N = a->shape[0], Cin = a->shape[1], H = a->shape[2], Wd = a->shape[3];
            int Cout = w->shape[0], kh = w->shape[2], kw = w->shape[3];
            int sh = cp->stride ? cp->stride[0] : 1, sw = cp->stride ? cp->stride[1] : 1;
            int ph = cp->padding ? cp->padding[0] : 0, pw = cp->padding ? cp->padding[1] : 0;
            int dh = cp->dilation ? cp->dilation[0] : 1, dw = cp->dilation ? cp->dilation[1] : 1;
            int OH = out->shape[2], OW = out->shape[3];
            int M = OH * OW, K = Cin * kh * kw;

            int gp[4]      = {0, 2, 3, 1};
            Tensor* g_nhwc = ad_permute(g, gp, 4); /* [N,OH,OW,Cout] */
            int gmm_s[2]   = {N * M, Cout};
            Tensor* g_mm   = ad_reshape(g_nhwc, gmm_s, 2); /* [N*M,Cout] */

            if (nd->num_inputs > 2 && nd->inputs[2]) {
                int d0[1] = {0};
                gm_accum(&map, nd->inputs[2], ad_sum(g_mm, d0, 1, false));
            }

            int w2_s[2] = {Cout, K};
            Tensor* w2  = ad_reshape(w, w2_s, 2); /* [Cout,K] */

            if (a->requires_grad) {
                Tensor* grad_im  = uop_matmul(g_mm, w2); /* [N*M,K] */
                Col2imParams cim = {kh, kw, sh, sw, ph, pw, dh, dw, Cin, H, Wd};
                gm_accum(&map, a, uop_col2im(grad_im, &cim));
            }
            if (w->requires_grad) {
                Im2colParams ip = {kh, kw, sh, sw, ph, pw, dh, dw};
                Tensor* im      = uop_im2col(a, &ip);                    /* [N*M,K] */
                Tensor* grad_wt = uop_matmul(ad_transpose(im, 2), g_mm); /* [K,Cout] */
                int w_s[4]      = {Cout, Cin, kh, kw};
                gm_accum(&map, w, ad_reshape(ad_transpose(grad_wt, 2), w_s, 4));
            }
            break;
        }
        case UOP_GRU_CELL: {
            /* Fused backward packs [dih(3H) | dhh(3H) | dhidden(H)] into [B,7H];
             * slice it back to the three inputs. The ih/hh grads then flow on
             * through the LINEAR VJPs that produced them. */
            Tensor* ih     = a;
            Tensor* hh     = b;
            Tensor* hidden = nd->num_inputs > 2 ? nd->inputs[2] : NULL;
            if (!ih || !hh || !hidden)
                break;
            int B = hidden->shape[0];
            int H = hidden->shape[1];
            if (differentiable_grads) {
                /* Differentiable primitive GRU backward for correct double-
                 * backward: recompute the gates, then the adjoints, concatenating
                 * the per-gate grads back into dih/dhh. */
                int sr[2] = {0, 0}, er[2] = {B, H};
                int sz[2] = {0, H}, ez[2] = {B, 2 * H};
                int sn[2] = {0, 2 * H}, en[2] = {B, 3 * H};
                Tensor* ihr          = uop_shrink(ih, sr, er, 2);
                Tensor* ihz          = uop_shrink(ih, sz, ez, 2);
                Tensor* ihn          = uop_shrink(ih, sn, en, 2);
                Tensor* hhr          = uop_shrink(hh, sr, er, 2);
                Tensor* hhz          = uop_shrink(hh, sz, ez, 2);
                Tensor* hhn          = uop_shrink(hh, sn, en, 2);
                Tensor* r            = uop_sigmoid(uop_add(ihr, hhr));
                Tensor* z            = uop_sigmoid(uop_add(ihz, hhz));
                Tensor* n            = uop_tanh(uop_add(ihn, uop_mul(r, hhn)));
                Tensor* one          = ad_k(r, 1.0f);
                Tensor* dn           = uop_mul(g, uop_sub(one, z));
                Tensor* dz           = uop_mul(g, uop_sub(hidden, n));
                Tensor* dhd          = uop_mul(g, z);
                Tensor* dan          = uop_mul(dn, uop_sub(one, uop_mul(n, n)));
                Tensor* dr           = uop_mul(dan, hhn);
                Tensor* daz          = uop_mul(dz, uop_mul(z, uop_sub(one, z)));
                Tensor* dar          = uop_mul(dr, uop_mul(r, uop_sub(one, r)));
                Tensor* dih_parts[3] = {dar, daz, dan};
                Tensor* dhh_parts[3] = {dar, daz, uop_mul(dan, r)};
                gm_accum(&map, ih, uop_cat(dih_parts, 3, 1));
                gm_accum(&map, hh, uop_cat(dhh_parts, 3, 1));
                gm_accum(&map, hidden, dhd);
                break;
            }
            Tensor* packed = uop_gru_cell_bwd(g, ih, hh, hidden);
            if (!packed)
                break;
            int s_ih[2] = {0, 0}, e_ih[2] = {B, 3 * H};
            int s_hh[2] = {0, 3 * H}, e_hh[2] = {B, 6 * H};
            int s_hd[2] = {0, 6 * H}, e_hd[2] = {B, 7 * H};
            gm_accum(&map, ih, uop_shrink(packed, s_ih, e_ih, 2));
            gm_accum(&map, hh, uop_shrink(packed, s_hh, e_hh, 2));
            gm_accum(&map, hidden, uop_shrink(packed, s_hd, e_hd, 2));
            break;
        }
        case UOP_LSTM_CELL: {
            /* g is the grad of the packed [h_new | c_new] output; the fused
             * backward returns [dgates(4H) | dc_prev(H)]. */
            Tensor* gates  = a;
            Tensor* c_prev = b;
            if (!gates || !c_prev)
                break;
            int B = c_prev->shape[0];
            int H = c_prev->shape[1];
            if (differentiable_grads) {
                /* Differentiable primitive LSTM backward for correct double-
                 * backward. g is the grad of the packed [h_new | c_new] output. */
                int sgh[2] = {0, 0}, egh[2] = {B, H};
                int sgc[2] = {0, H}, egc[2] = {B, 2 * H};
                Tensor* gh = uop_shrink(g, sgh, egh, 2);
                Tensor* gc = uop_shrink(g, sgc, egc, 2);
                int si[2] = {0, 0}, ei[2] = {B, H};
                int sf[2] = {0, H}, ef[2] = {B, 2 * H};
                int sgt[2] = {0, 2 * H}, egt[2] = {B, 3 * H};
                int so[2] = {0, 3 * H}, eo[2] = {B, 4 * H};
                Tensor* ig       = uop_sigmoid(uop_shrink(gates, si, ei, 2));
                Tensor* fg       = uop_sigmoid(uop_shrink(gates, sf, ef, 2));
                Tensor* gg       = uop_tanh(uop_shrink(gates, sgt, egt, 2));
                Tensor* og       = uop_sigmoid(uop_shrink(gates, so, eo, 2));
                Tensor* cn       = uop_add(uop_mul(fg, c_prev), uop_mul(ig, gg));
                Tensor* tc       = uop_tanh(cn);
                Tensor* one      = ad_k(ig, 1.0f);
                Tensor* dtc      = uop_mul(gh, og);
                Tensor* dcn      = uop_add(gc, uop_mul(dtc, uop_sub(one, uop_mul(tc, tc))));
                Tensor* dgi      = uop_mul(uop_mul(dcn, gg), uop_mul(ig, uop_sub(one, ig)));
                Tensor* dgf      = uop_mul(uop_mul(dcn, c_prev), uop_mul(fg, uop_sub(one, fg)));
                Tensor* dgg      = uop_mul(uop_mul(dcn, ig), uop_sub(one, uop_mul(gg, gg)));
                Tensor* dgo      = uop_mul(uop_mul(gh, tc), uop_mul(og, uop_sub(one, og)));
                Tensor* dc       = uop_mul(dcn, fg);
                Tensor* parts[4] = {dgi, dgf, dgg, dgo};
                gm_accum(&map, gates, uop_cat(parts, 4, 1));
                gm_accum(&map, c_prev, dc);
                break;
            }
            Tensor* packed = uop_lstm_cell_bwd(g, gates, c_prev);
            if (!packed)
                break;
            int s_g[2] = {0, 0}, e_g[2] = {B, 4 * H};
            int s_c[2] = {0, 4 * H}, e_c[2] = {B, 5 * H};
            gm_accum(&map, gates, uop_shrink(packed, s_g, e_g, 2));
            gm_accum(&map, c_prev, uop_shrink(packed, s_c, e_c, 2));
            break;
        }
        case UOP_RNN_CELL: {
            /* da = g*(1-h_new^2) is the shared grad for both ih and hh. Fused
             * kernel for 1st-order; differentiable primitive form under
             * create_graph so double-backward stays correct. */
            Tensor* ih = a;
            Tensor* hh = b;
            if (!ih || !hh)
                break;
            Tensor* da;
            if (differentiable_grads)
                da = uop_mul(g, uop_sub(ad_k(out, 1.0f), uop_mul(out, out)));
            else
                da = uop_rnn_cell_bwd(g, out);
            if (!da)
                break;
            gm_accum(&map, ih, da);
            gm_accum(&map, hh, da);
            break;
        }
        case UOP_LAYERNORM: {
            /* Fused backward packs [dx (rows*D) | dgamma (D) | dbeta (D)]. */
            Tensor* x     = a;
            Tensor* gamma = (nd->num_inputs >= 3) ? nd->inputs[1] : NULL;
            Tensor* beta  = (nd->num_inputs >= 3) ? nd->inputs[2] : NULL;
            if (!x)
                break;
            LayerNormUOpParams* lp = (LayerNormUOpParams*)nd->params;
            float eps              = lp ? lp->eps : 1e-5f;
            int D                  = x->shape[x->ndim - 1];
            int rd                 = (int)(x->numel / (size_t)D);

            if (differentiable_grads) {
                /* Differentiable primitive LN backward for correct double-backward
                 * (the fused UOP_LAYERNORM_BWD is monolithic). Recompute the
                 * normalization statistics from x. */
                int ld[1]       = {x->ndim - 1};
                ReduceParams rk = {ld, 1, true};
                Tensor* mean    = ad_expand(uop_mean(x, &rk), x->shape, x->ndim);
                Tensor* xc      = uop_sub(x, mean);
                Tensor* var     = uop_mean(uop_mul(xc, xc), &rk);
                Tensor* inv = ad_expand(uop_rsqrt(uop_add(var, ad_k(var, eps))), x->shape, x->ndim);
                Tensor* xhat  = uop_mul(xc, inv);
                Tensor* dxhat = gamma ? uop_mul(g, ad_expand(gamma, x->shape, x->ndim)) : g;
                Tensor* m1    = ad_expand(uop_mean(dxhat, &rk), x->shape, x->ndim);
                Tensor* m2    = ad_expand(uop_mean(uop_mul(dxhat, xhat), &rk), x->shape, x->ndim);
                Tensor* dx    = uop_mul(inv, uop_sub(uop_sub(dxhat, m1), uop_mul(xhat, m2)));
                gm_accum(&map, x, dx);
                if (gamma && beta) {
                    int lead[16], nlead = 0;
                    for (int ax = 0; ax < x->ndim - 1; ax++)
                        lead[nlead++] = ax;
                    gm_accum(&map, gamma, ad_sum_axes(uop_mul(g, xhat), lead, nlead));
                    gm_accum(&map, beta, ad_sum_axes(g, lead, nlead));
                }
                break;
            }

            Tensor* packed = uop_layernorm_bwd(g, x, gamma, eps);
            if (!packed)
                break;
            int sdx[1] = {0}, edx[1] = {rd * D};
            gm_accum(&map, x, ad_reshape(uop_shrink(packed, sdx, edx, 1), x->shape, x->ndim));
            if (gamma && beta) {
                int sg[1] = {rd * D}, eg[1] = {rd * D + D};
                int sb[1] = {rd * D + D}, eb[1] = {rd * D + 2 * D};
                gm_accum(&map, gamma, uop_shrink(packed, sg, eg, 1));
                gm_accum(&map, beta, uop_shrink(packed, sb, eb, 1));
            }
            break;
        }
        case UOP_RMSNORM: {
            /* y = x * rsqrt(mean(x^2)+eps) * weight. Fused backward packs
             * [dx (rows*D) | dweight (D)]. */
            Tensor* x      = a;
            Tensor* weight = (nd->num_inputs >= 2) ? nd->inputs[1] : NULL;
            if (!x || !weight)
                break;
            LayerNormUOpParams* lp = (LayerNormUOpParams*)nd->params;
            float eps              = lp ? lp->eps : 1e-5f;
            int D                  = x->shape[x->ndim - 1];
            int rd                 = (int)(x->numel / (size_t)D);

            if (differentiable_grads) {
                /* Differentiable primitive form for correct double-backward (the
                 * fused UOP_RMSNORM_BWD is monolithic). */
                int ld[1]       = {x->ndim - 1};
                ReduceParams rk = {ld, 1, true};
                Tensor* ms      = uop_mean(uop_mul(x, x), &rk);
                Tensor* inv  = ad_expand(uop_rsqrt(uop_add(ms, ad_k(ms, eps))), x->shape, x->ndim);
                Tensor* xhat = uop_mul(x, inv);
                Tensor* gw   = uop_mul(g, ad_expand(weight, x->shape, x->ndim));
                Tensor* m2   = ad_expand(uop_mean(uop_mul(gw, xhat), &rk), x->shape, x->ndim);
                Tensor* dx   = uop_mul(inv, uop_sub(gw, uop_mul(xhat, m2)));
                gm_accum(&map, x, dx);
                int lead[16], nlead = 0;
                for (int ax = 0; ax < x->ndim - 1; ax++)
                    lead[nlead++] = ax;
                gm_accum(&map, weight, ad_sum_axes(uop_mul(g, xhat), lead, nlead));
                break;
            }

            Tensor* packed = uop_rmsnorm_bwd(g, x, weight, eps);
            if (!packed)
                break;
            int sdx[1] = {0}, edx[1] = {rd * D};
            gm_accum(&map, x, ad_reshape(uop_shrink(packed, sdx, edx, 1), x->shape, x->ndim));
            int sw[1] = {rd * D}, ew[1] = {rd * D + D};
            gm_accum(&map, weight, uop_shrink(packed, sw, ew, 1));
            break;
        }
        case UOP_SDPA: {
            /* Attention VJP, built from primitive (differentiable) ops so it is
             * correct and supports higher-order. Recompute P = softmax(scale*q@k^T
             * [+bias][mask]); then dq = dscores@k, dk = dscores^T@q, dv = P^T@g,
             * where dscores = scale * maskgrad(softmax_bwd(g@v^T, P)). */
            SDPAUOpParams* sp = (SDPAUOpParams*)nd->params;
            if (nd->num_inputs < 3)
                break;
            Tensor* q = nd->inputs[0];
            Tensor* k = nd->inputs[1];
            Tensor* v = nd->inputs[2];
            if (!q || !k || !v)
                break;
            Tensor* mask = (sp && sp->has_mask) ? nd->inputs[3] : NULL;
            Tensor* bias = (sp && sp->has_bias) ? nd->inputs[sp->has_mask ? 4 : 3] : NULL;
            float scale  = sp ? sp->scale : 1.0f;
            int swap[4]  = {0, 1, 3, 2};
            Tensor* kt   = ad_permute(k, swap, 4);
            Tensor* sc   = uop_mul(uop_matmul(q, kt), ad_k(uop_matmul(q, kt), scale));
            if (bias)
                sc = uop_add(sc, bias);
            if (mask)
                sc = uop_masked_fill(sc, mask, -1e9f);
            Tensor* P  = uop_softmax(sc, -1);
            Tensor* dV = uop_matmul(ad_permute(P, swap, 4), g);
            Tensor* dP = uop_matmul(g, ad_permute(v, swap, 4));
            Tensor* ds = uop_softmax_bwd(dP, P);
            if (mask)
                ds = uop_masked_fill(ds, mask, 0.0f);
            Tensor* dscores = uop_mul(ds, ad_k(ds, scale));
            gm_accum(&map, q, uop_matmul(dscores, k));
            gm_accum(&map, k, uop_matmul(ad_permute(dscores, swap, 4), q));
            gm_accum(&map, v, dV);
            if (bias)
                gm_accum(&map, bias, unbroadcast(ds, bias->shape, bias->ndim));
            break;
        }
        case UOP_SOFTMAX: {
            /* dx = y*(g - rowsum(g*y)); out is the softmax output y. The fused
             * backward kernel is fast but monolithic (no VJP of its own), so for
             * create_graph (higher-order) emit the differentiable primitive form
             * instead, keeping double-backward correct. */
            if (!a)
                break;
            Tensor* dx;
            if (differentiable_grads) {
                int ld[1] = {out->ndim - 1};
                Tensor* s = ad_sum(uop_mul(g, out), ld, 1, true);
                dx        = uop_mul(out, uop_sub(g, ad_expand(s, out->shape, out->ndim)));
            } else {
                dx = uop_softmax_bwd(g, out);
            }
            if (dx)
                gm_accum(&map, a, dx);
            break;
        }
        case UOP_LOG_SOFTMAX: {
            /* dx = g - exp(y)*rowsum(g); out is the log-softmax output y.
             * Primitive (differentiable) form under create_graph. */
            if (!a)
                break;
            Tensor* dx;
            if (differentiable_grads) {
                int ld[1]  = {out->ndim - 1};
                Tensor* sg = ad_sum(g, ld, 1, true);
                dx = uop_sub(g, uop_mul(uop_exp(out), ad_expand(sg, out->shape, out->ndim)));
            } else {
                dx = uop_log_softmax_bwd(g, out);
            }
            if (dx)
                gm_accum(&map, a, dx);
            break;
        }
        case UOP_SUM: {
            /* dX = broadcast(dOut) back to X's shape (via keepdim reshape) */
            ReduceParams* rp = (ReduceParams*)nd->params;
            int ks[16];
            for (int d = 0; d < a->ndim; d++)
                ks[d] = a->shape[d];
            if (rp && rp->dims && rp->num_dims > 0)
                for (int k = 0; k < rp->num_dims; k++) {
                    int d = rp->dims[k];
                    if (d < 0)
                        d += a->ndim;
                    if (d >= 0 && d < a->ndim)
                        ks[d] = 1;
                }
            else
                for (int d = 0; d < a->ndim; d++)
                    ks[d] = 1;
            Tensor* gk = ad_reshape(g, ks, a->ndim); /* to keepdim shape */
            gm_accum(&map, a, ad_expand(gk, a->shape, a->ndim));
            break;
        }
        case UOP_RESHAPE:
            gm_accum(&map, a, ad_reshape(g, a->shape, a->ndim));
            break;
        case UOP_PERMUTE: {
            PermuteParams* pp = (PermuteParams*)nd->params;
            int inv[16];
            if (pp && pp->perm) {
                for (int d = 0; d < pp->num_dims; d++)
                    inv[pp->perm[d]] = d;
                gm_accum(&map, a, ad_permute(g, inv, pp->num_dims));
            }
            break;
        }
        case UOP_EXPAND:
            gm_accum(&map, a, unbroadcast(g, a->shape, a->ndim));
            break;
        case UOP_UNFOLD: { /* dX = fold(g) - scatter windows back */
            UnfoldParams* up = (UnfoldParams*)nd->params;
            if (up)
                gm_accum(&map, a, uop_fold(g, up->kernel_size, up->stride, a->shape[a->ndim - 1]));
            break;
        }
        case UOP_FOLD: { /* dX = unfold(g) - the adjoint */
            FoldParams* fp = (FoldParams*)nd->params;
            if (fp)
                gm_accum(&map, a, uop_unfold(g, fp->kernel_size, fp->stride));
            break;
        }
        case UOP_IM2COL: { /* dX = col2im(g) - scatter windows back */
            Im2colParams* ip = (Im2colParams*)nd->params;
            if (ip && a->ndim == 4) {
                Col2imParams cp = {ip->kh, ip->kw, ip->sh,      ip->sw,      ip->ph,     ip->pw,
                                   ip->dh, ip->dw, a->shape[1], a->shape[2], a->shape[3]};
                gm_accum(&map, a, uop_col2im(g, &cp));
            }
            break;
        }
        case UOP_COL2IM: { /* dX = im2col(g) - the adjoint */
            Col2imParams* cp = (Col2imParams*)nd->params;
            if (cp) {
                Im2colParams ip = {cp->kh, cp->kw, cp->sh, cp->sw, cp->ph, cp->pw, cp->dh, cp->dw};
                gm_accum(&map, a, uop_im2col(g, &ip));
            }
            break;
        }
        case UOP_GATHER: { /* dInput = scatter_add(idx, g); idx no grad */
            GatherParams* gp = (GatherParams*)nd->params;
            int dim          = gp ? gp->dim : -1;
            if (dim < 0)
                dim += a->ndim;
            if (dim >= 0 && dim < a->ndim && nd->num_inputs > 1) {
                Tensor* idx = nd->inputs[1];
                /* NumPy-style gather with a 1-D index collapses the gathered dim,
                 * so g and idx have rank a->ndim-1. scatter_add is same-rank, so
                 * reshape both to a's shape with a size-1 slot at `dim` - the
                 * scatter then expands that slot back to a->shape[dim]. (This is
                 * the cross-entropy path: a=[N,C], dim=1, g/idx=[N] -> [N,1].)
                 * When g already matches a's rank (same-rank gather), fall through
                 * to the direct scatter. */
                int rshape[16];
                size_t want = 1;
                if (a->ndim <= 16) {
                    for (int i = 0; i < a->ndim; i++)
                        rshape[i] = a->shape[i];
                    rshape[dim] = 1;
                    for (int i = 0; i < a->ndim; i++)
                        want *= (size_t)rshape[i];
                }
                if (a->ndim <= 16 && g->numel == want && idx->numel == want) {
                    /* Reshape only the gradient: scatter_add's rank check is
                     * against src(=g), and its execution reads idx linearly, so
                     * the 1-D index can be passed as-is (no extra reshape node on
                     * the integer index tensor). */
                    Tensor* g2 = ad_reshape(g, rshape, a->ndim);
                    gm_accum(&map, a, uop_scatter_add(idx, g2, dim, a->shape[dim]));
                } else {
                    gm_accum(&map, a, uop_scatter_add(idx, g, dim, a->shape[dim]));
                }
            }
            break;
        }
        case UOP_STACK: { /* each input is slice t along stack dim */
            StackParams* sp = (StackParams*)nd->params;
            int sd          = sp ? sp->dim : 0;
            if (sd < 0)
                sd += out->ndim;
            for (int t = 0; t < nd->num_inputs; t++) {
                Tensor* inp = nd->inputs[t];
                if (!inp)
                    continue;
                int st[16], en[16];
                for (int d = 0; d < out->ndim; d++) {
                    st[d] = 0;
                    en[d] = out->shape[d];
                }
                st[sd]     = t;
                en[sd]     = t + 1;
                Tensor* sl = uop_shrink(g, st, en, out->ndim); /* [.., 1, ..] */
                gm_accum(&map, inp, ad_reshape(sl, inp->shape, inp->ndim));
            }
            break;
        }
        case UOP_CAT: { /* each input is a contiguous span */
            CatParams* cp = (CatParams*)nd->params;
            int cd        = cp ? cp->dim : 0;
            if (cd < 0)
                cd += out->ndim;
            int off = 0;
            for (int t = 0; t < nd->num_inputs; t++) {
                Tensor* inp = nd->inputs[t];
                if (!inp)
                    continue;
                int sz = inp->shape[cd];
                int st[16], en[16];
                for (int d = 0; d < out->ndim; d++) {
                    st[d] = 0;
                    en[d] = out->shape[d];
                }
                st[cd] = off;
                en[cd] = off + sz;
                gm_accum(&map, inp, uop_shrink(g, st, en, out->ndim));
                off += sz;
            }
            break;
        }
        case UOP_SLICE: { /* dX: g scattered back to the sliced positions */
            /* Axis by axis: a step k spreads g's elements k apart (interleave
             * k-1 zeros: reshape [.., n, ..] -> [.., n, 1, ..], pad the new
             * axis to k, merge to [.., n*k, ..]), then the result is shifted to
             * `start` and trimmed or zero-filled to the input length. The old
             * rule handled only step 1, so stepped slices got no gradient. */
            SliceParams* sp = (SliceParams*)nd->params;
            int ndim        = a->ndim;
            if (!sp || !sp->start || !sp->end || ndim > 16)
                break;
            Tensor* dx = g;
            for (int d = 0; d < ndim && dx; d++) {
                int L = a->shape[d];
                int s = sp->start[d];
                if (s < 0)
                    s += L;
                s     = s < 0 ? 0 : (s > L ? L : s);
                int k = sp->step ? sp->step[d] : 1;
                int n = dx->shape[d];
                if (k > 1 && n > 0) {
                    int sh[17], pw[34] = {0};
                    for (int i = 0, j = 0; i < ndim; i++) {
                        sh[j++] = dx->shape[i];
                        if (i == d)
                            sh[j++] = 1;
                    }
                    pw[2 * (d + 1) + 1] = k - 1;
                    dx = uop_pad(uop_reshape_to(dx, sh, ndim + 1), pw, ndim + 1, 0.0f);
                    if (!dx)
                        break;
                    int merged[16];
                    for (int i = 0; i < ndim; i++)
                        merged[i] = dx->shape[i < d ? i : i + 1];
                    merged[d] = n * k;
                    dx        = uop_reshape_to(dx, merged, ndim);
                    if (!dx)
                        break;
                }
                int len = dx->shape[d];
                if (s + len > L) {
                    int st[16] = {0}, en[16];
                    for (int i = 0; i < ndim; i++)
                        en[i] = dx->shape[i];
                    en[d] = L - s;
                    len   = L - s;
                    dx    = uop_shrink(dx, st, en, ndim);
                    if (!dx)
                        break;
                }
                int pw[32]    = {0};
                pw[2 * d]     = s;
                pw[2 * d + 1] = L - s - len;
                dx            = uop_pad(dx, pw, ndim, 0.0f);
            }
            if (dx)
                gm_accum(&map, a, dx);
            break;
        }
        /* ── Inverse trig / hyperbolic, erf, saturating activations ────────
         * These had rules in the eager backward but not here, and this is the
         * path tensor_backward takes -- so a model using any of them trained
         * with no gradient and no error at all.
         *
         * The radicand is floored before the reciprocal square root, matching
         * the eager versions: asin/acos at |x|=1 and acosh at x=1 have an
         * infinite derivative, and clamping after would already have produced
         * an inf to propagate. */
        /* Saturating activations: the derivative is a constant inside the
         * linear band and zero outside it, so the mask is built from the
         * comparisons rather than from the (already clamped) output. */
        case UOP_HARD_SIGMOID: /* 1/6 on (-3, 3), else 0 */
            gm_accum(&map, a,
                     uop_mul(uop_mul(g, ad_k(a, 1.0f / 6.0f)),
                             uop_mul(uop_cmpgt(a, ad_k(a, -3.0f)), uop_cmplt(a, ad_k(a, 3.0f)))));
            break;
        case UOP_HARD_TANH: /* 1 on (-1, 1), else 0 */
            gm_accum(
                &map, a,
                uop_mul(g, uop_mul(uop_cmpgt(a, ad_k(a, -1.0f)), uop_cmplt(a, ad_k(a, 1.0f)))));
            break;
        case UOP_RELU6: /* 1 on (0, 6), else 0 */
            gm_accum(&map, a,
                     uop_mul(g, uop_mul(uop_cmpgt(a, ad_k(a, 0.0f)), uop_cmplt(a, ad_k(a, 6.0f)))));
            break;
        case UOP_QUICK_GELU: { /* x·s(1.702x): s + 1.702·x·s·(1-s) */
            Tensor* sg = uop_sigmoid(uop_mul(a, ad_k(a, 1.702f)));
            Tensor* d  = uop_add(
                sg, uop_mul(uop_mul(ad_k(a, 1.702f), a), uop_mul(sg, uop_sub(ad_k(a, 1.0f), sg))));
            gm_accum(&map, a, uop_mul(g, d));
            break;
        }
        case UOP_LEAKY_RELU: { /* 1 if x>0, else slope */
            ClampParams* cp = (ClampParams*)nd->params;
            float slope     = cp ? cp->min_val : 0.01f;
            Tensor* pos     = uop_cmpgt(a, ad_k(a, 0.0f)); /* 1 where x>0 */
            Tensor* neg     = uop_sub(ad_k(a, 1.0f), pos); /* 1 where x<=0 */
            Tensor* d       = uop_add(pos, uop_mul(neg, ad_k(a, slope)));
            gm_accum(&map, a, uop_mul(g, d));
            break;
        }
        /* Derivative is zero almost everywhere. Emitting *zeros* rather than
         * nothing matters: returning no gradient leaves the upstream chain
         * unwritten, so every parameter feeding a rounded value silently stops
         * training. This terminates the chain instead of breaking it. */
        /* ── Composite ops as direct VJPs ─────────────────────────────── */
        /* VJP emission itself produces composites (a sigmoid inside
         * quick-gelu's derivative, a SUB inside a mask expression, …).
         * Under double-backward those nodes are differentiated WITHOUT an
         * intervening decompose pass (re-lowering backward nodes corrupts
         * them), so the composites that actually occur inside first-order
         * backward subgraphs need their own rules here. */
        case UOP_DIV:
            /* out = a/b: da = g/b, db = -g·out/b */
            gm_accum(&map, a, unbroadcast(uop_div(g, b), a->shape, a->ndim));
            gm_accum(&map, b, unbroadcast(uop_neg(uop_div(uop_mul(g, out), b)), b->shape, b->ndim));
            break;
        case UOP_RELU: {
            Tensor* zero = ad_k(a, 0.0f);
            gm_accum(&map, a, uop_mul(g, uop_cmpge(a, zero)));
            break;
        }
        case UOP_MINIMUM: {
            Tensor* ma = uop_cmple(a, b); /* 1 where a<=b */
            Tensor* mb = uop_cmpgt(a, b); /* 1 where a>b */
            gm_accum(&map, a, unbroadcast(uop_mul(g, ma), a->shape, a->ndim));
            gm_accum(&map, b, unbroadcast(uop_mul(g, mb), b->shape, b->ndim));
            break;
        }
        /* ── Structural / masking ops ─────────────────────────────────── */
        case UOP_TRIU:
        case UOP_TRIL: { /* masked entries contributed nothing */
            TriParams* tp = (TriParams*)nd->params;
            int k         = tp ? tp->diagonal : 0;
            gm_accum(&map, a, nd->type == UOP_TRIU ? uop_triu(g, k) : uop_tril(g, k));
            break;
        }
        case UOP_ROLL: { /* shift the gradient back */
            RollParams* rp = (RollParams*)nd->params;
            gm_accum(&map, a, uop_roll(g, rp ? -rp->shift : 0, rp ? rp->dim : 0));
            break;
        }
        case UOP_FLIP: { /* flip is its own inverse */
            FlipParams* fp = (FlipParams*)nd->params;
            gm_accum(&map, a, uop_flip(g, fp ? fp->dim : 0));
            break;
        }
        case UOP_UNFLATTEN: /* pure relayout */
        case UOP_FLATTEN:
            gm_accum(&map, a, ad_reshape(g, a->shape, a->ndim));
            break;
        case UOP_MASKED_FILL: /* filled positions are constants */
            if (nd->num_inputs >= 2 && b)
                gm_accum(&map, a, uop_mul(g, uop_sub(ad_k(g, 1.0f), b)));
            else
                gm_accum(&map, a, g);
            break;
        /* ── Reductions ───────────────────────────────────────────────── */
        case UOP_PROD: { /* d/dx_i prod = prod / x_i */
            /* out and g are reduced; reshape to the keepdim shape before
             * broadcasting back, or a non-keepdim reduce (e.g. [3,4]->[3])
             * fails to right-align onto [3,4] (see UOP_SUM). */
            ReduceParams* rp = (ReduceParams*)nd->params;
            int ks[16];
            for (int d = 0; d < a->ndim; d++)
                ks[d] = a->shape[d];
            if (rp && rp->dims && rp->num_dims > 0)
                for (int k = 0; k < rp->num_dims; k++) {
                    int d = rp->dims[k];
                    if (d < 0)
                        d += a->ndim;
                    if (d >= 0 && d < a->ndim)
                        ks[d] = 1;
                }
            else
                for (int d = 0; d < a->ndim; d++)
                    ks[d] = 1;
            Tensor* ob = ad_expand(ad_reshape(out, ks, a->ndim), a->shape, a->ndim);
            Tensor* gb = ad_expand(ad_reshape(g, ks, a->ndim), a->shape, a->ndim);
            if (ob && gb)
                gm_accum(&map, a, uop_mul(gb, uop_div(ob, a)));
            break;
        }
        case UOP_LOGSUMEXP: { /* softmax(x) = e^(x - out) */
            Tensor* ob = ad_expand(out, a->shape, a->ndim);
            Tensor* gb = ad_expand(g, a->shape, a->ndim);
            if (ob && gb)
                gm_accum(&map, a, uop_mul(gb, uop_exp(uop_sub(a, ob))));
            break;
        }
        case UOP_TRACE: { /* only the diagonal contributes */
            Tensor* eye = uop_eye_op(a->shape[a->ndim - 2], a->dtype, a->device);
            Tensor* gb  = ad_expand(g, a->shape, a->ndim);
            if (eye && gb)
                gm_accum(&map, a, uop_mul(gb, eye));
            break;
        }
        /* ── Cumulative ops ───────────────────────────────────────────── */
        case UOP_CUMSUM: { /* each x_i feeds every later output */
            CumsumParams* cp = (CumsumParams*)nd->params;
            gm_accum(&map, a, ad_revcumsum(g, cp ? cp->dim : 0));
            break;
        }
        case UOP_CUMPROD: { /* revcum(g·out)/x */
            CumsumParams* cp = (CumsumParams*)nd->params;
            Tensor* r        = ad_revcumsum(uop_mul(g, out), cp ? cp->dim : 0);
            if (r)
                gm_accum(&map, a, uop_div(r, a));
            break;
        }
        case UOP_LOGCUMSUMEXP: { /* e^x_i · revcum(g·e^-out) */
            CumsumParams* cp = (CumsumParams*)nd->params;
            Tensor* r        = ad_revcumsum(uop_mul(g, uop_exp(uop_neg(out))), cp ? cp->dim : 0);
            if (r)
                gm_accum(&map, a, uop_mul(uop_exp(a), r));
            break;
        }
        case UOP_CUMMAX:
        case UOP_CUMMIN: {
            /* The running extremum is carried by whichever element set it, so
             * the gradient goes to the positions where input equals output.
             * On a tie this spreads across the tied positions instead of
             * picking the first, because the op does not surface its indices. */
            CumsumParams* cp = (CumsumParams*)nd->params;
            (void)cp;
            gm_accum(&map, a, uop_mul(g, uop_cmpeq(a, out)));
            break;
        }
        /* ── Repetition: fold the copies back together ────────────────── */
        case UOP_TILE: {
            /* Exact rather than the eager rule's flat `i % numel` fold, which
             * only lands correctly when the repeats sit on the leading axis.
             * out[i0,i1,..] = in[i0 % s0, i1 % s1, ..], so viewing the gradient
             * as [r0,s0,r1,s1,..] puts every copy of an element on the even
             * axes; summing those is the fold, whatever the layout. */
            TileParams* tp = (TileParams*)nd->params;
            if (tp && tp->repeats && a->ndim <= 8 && a->ndim == out->ndim) {
                int vs[16], sd[8], nsd = 0;
                for (int d = 0; d < a->ndim; d++) {
                    vs[2 * d]     = tp->repeats[d];
                    vs[2 * d + 1] = a->shape[d];
                    if (tp->repeats[d] > 1)
                        sd[nsd++] = 2 * d;
                }
                Tensor* v = ad_reshape(g, vs, a->ndim * 2);
                Tensor* r = nsd ? ad_sum_axes(v, sd, nsd) : v;
                if (r)
                    gm_accum(&map, a, ad_reshape(r, a->shape, a->ndim));
            }
            break;
        }
        case UOP_REPEAT_INTERLEAVE: {
            /* Each element became `reps` adjacent copies along `dim`, so that
             * axis views as [size, reps] and the gradient sums over reps. */
            RepeatInterleaveParams* rp = (RepeatInterleaveParams*)nd->params;
            int reps                   = rp && rp->repeats > 0 ? rp->repeats : 1;
            int dim                    = rp ? rp->dim : 0;
            if (dim < 0)
                dim += a->ndim;
            if (reps > 1 && dim >= 0 && dim < a->ndim && a->ndim < 8) {
                int vs[16], k = 0;
                for (int d = 0; d < a->ndim; d++) {
                    vs[k++] = a->shape[d];
                    if (d == dim)
                        vs[k++] = reps;
                }
                int sd[1] = {dim + 1};
                Tensor* v = ad_reshape(g, vs, k);
                Tensor* r = ad_sum_axes(v, sd, 1);
                if (r)
                    gm_accum(&map, a, ad_reshape(r, a->shape, a->ndim));
            } else {
                gm_accum(&map, a, ad_reshape(g, a->shape, a->ndim));
            }
            break;
        }
        /* ── Diagonals: diag and diagonal are each other's gradient ────── */
        case UOP_DIAG: {
            DiagParams* dp = (DiagParams*)nd->params;
            int off        = dp ? dp->offset : 0;
            if (a->ndim == 1)
                gm_accum(&map, a, uop_diagonal(g, off, 0, 1)); /* 1-D -> matrix */
            else
                gm_accum(&map, a, uop_diag(g, off)); /* matrix -> 1-D */
            break;
        }
        case UOP_DIAGONAL: {
            DiagParams* dp = (DiagParams*)nd->params;
            int off        = dp ? dp->offset : 0;
            if (a->ndim == 2)
                gm_accum(&map, a, uop_diag(g, off));
            break;
        }
        /* ── Interpolation ────────────────────────────────────────────── */
        case UOP_LERP: { /* a + t·(b-a) */
            Tensor* t = (nd->num_inputs >= 3) ? nd->inputs[2] : NULL;
            if (t) {
                gm_accum(&map, a,
                         unbroadcast(uop_mul(g, uop_sub(ad_k(g, 1.0f), t)), a->shape, a->ndim));
                if (b)
                    gm_accum(&map, b, unbroadcast(uop_mul(g, t), b->shape, b->ndim));
                if (b)
                    gm_accum(&map, t, unbroadcast(uop_mul(g, uop_sub(b, a)), t->shape, t->ndim));
            }
            break;
        }
        /* ── Scatter: the destination keeps everything it was not overwritten
         * at, and the source picks up the gradient at the positions it wrote. */
        case UOP_SCATTER: {
            if (nd->num_inputs >= 3) {
                Tensor* idx       = nd->inputs[1];
                Tensor* src       = nd->inputs[2];
                ScatterParams* sp = (ScatterParams*)nd->params;
                int dim           = sp ? sp->dim : 0;
                if (dim < 0)
                    dim += a->ndim;
                if (idx && src) {
                    gm_accum(&map, src, uop_gather(g, idx, dim));
                    gm_accum(&map, a, uop_scatter(g, dim, idx, ad_k(src, 0.0f)));
                }
            }
            break;
        }
        /* ── Permutations: send each output back where it came from ───── */
        case UOP_SORT: {
            /* sorted[i] = a[perm[i]], so the gradient of a[perm[i]] is g[i].
             * The node keeps only (dim, descending), not the permutation, so it
             * is recomputed -- sorting is deterministic, so recomputing gives
             * the same perm the forward used. */
            SortParams* sp = (SortParams*)nd->params;
            int dim        = sp ? sp->dim : 0;
            if (dim < 0)
                dim += a->ndim;
            if (dim >= 0 && dim < a->ndim) {
                Tensor* perm = uop_argsort(a, dim, sp ? sp->descending : false);
                if (perm)
                    gm_accum(&map, a, uop_scatter_add(perm, g, dim, a->shape[dim]));
            }
            break;
        }
        case UOP_TOPK: {
            /* Same idea, restricted to the k winners: the first k of the full
             * ordering are exactly the indices topk returned. */
            TopkParams* tp = (TopkParams*)nd->params;
            int dim        = tp ? tp->dim : 0;
            if (dim < 0)
                dim += a->ndim;
            int k = tp ? tp->k : 0;
            if (tp && dim >= 0 && dim < a->ndim && k > 0 && k <= a->shape[dim] && a->ndim <= 16) {
                Tensor* order = uop_argsort(a, dim, tp->largest);
                if (order) {
                    int st[16], en[16];
                    for (int d = 0; d < a->ndim; d++) {
                        st[d] = 0;
                        en[d] = a->shape[d];
                    }
                    en[dim]     = k;
                    Tensor* idx = uop_shrink(order, st, en, a->ndim);
                    if (idx)
                        gm_accum(&map, a, uop_scatter_add(idx, g, dim, a->shape[dim]));
                }
            }
            break;
        }
        case UOP_SCATTER_ADD: {
            /* out[index[i]] += src[i]; index carries no gradient. */
            if (nd->num_inputs >= 2) {
                Tensor* idx          = nd->inputs[0];
                Tensor* src          = nd->inputs[1];
                ScatterAddParams* sp = (ScatterAddParams*)nd->params;
                int dim              = sp ? sp->dim : 0;
                if (dim < 0 && src)
                    dim += src->ndim;
                if (idx && src)
                    gm_accum(&map, src, uop_gather(g, idx, dim));
            }
            break;
        }
        case UOP_MASKED_SELECT: {
            /* out is the selected elements (over the flattened input) in order,
             * so the j-th selected element takes g[j]. flat cumsum(mask)-1 is
             * that j; clamp to 0 for leading-unselected positions (they gather a
             * dummy index but the mask multiply discards it), then reshape the
             * scattered grad back to the input's shape. gather needs 1-D indices,
             * so this must run on the flattened mask, not an N-D one. */
            if (nd->num_inputs >= 2 && b) {
                int flat[1] = {(int)a->numel};
                Tensor* bf  = ad_reshape(b, flat, 1);
                Tensor* pos = uop_sub(uop_cumsum(bf, 0), ad_k(bf, 1.0f));
                pos         = uop_max(pos, ad_k(bf, 0.0f)); /* clamp index >= 0 */
                Tensor* gg  = uop_gather(g, pos, 0);
                if (gg)
                    gm_accum(&map, a, ad_reshape(uop_mul(gg, bf), a->shape, a->ndim));
            }
            break;
        }
        case UOP_STRIDE:
            /* A restride is a relayout of the same elements. */
            if (a->numel == out->numel)
                gm_accum(&map, a, ad_reshape(g, a->shape, a->ndim));
            break;
        case UOP_POW: { /* out=aᵇ: da=g·b·out/a, db=g·out·ln(a) */
            gm_accum(
                &map, a,
                unbroadcast(uop_mul(uop_mul(uop_mul(g, b), out), uop_recip(a)), a->shape, a->ndim));
            gm_accum(&map, b, unbroadcast(uop_mul(uop_mul(g, out), uop_log(a)), b->shape, b->ndim));
            break;
        }
        case UOP_WHERE: { /* inputs [cond,a,b]; grad only to a,b */
            Tensor* cond = nd->inputs[0];
            Tensor *ta = nd->inputs[1], *tb = nd->inputs[2];
            Tensor* one   = uop_fill(cond->shape, cond->ndim, 1.0f);
            Tensor* ncond = uop_sub(one, cond);
            gm_accum(&map, ta, unbroadcast(uop_mul(g, cond), ta->shape, ta->ndim));
            gm_accum(&map, tb, unbroadcast(uop_mul(g, ncond), tb->shape, tb->ndim));
            break;
        }
        case UOP_MAX_REDUCE: { /* grad to the max position(s) */
            ReduceParams* rp = (ReduceParams*)nd->params;
            int ks[16];
            for (int d = 0; d < a->ndim; d++)
                ks[d] = a->shape[d];
            if (rp && rp->dims && rp->num_dims > 0)
                for (int k = 0; k < rp->num_dims; k++) {
                    int d = rp->dims[k];
                    if (d < 0)
                        d += a->ndim;
                    if (d >= 0 && d < a->ndim)
                        ks[d] = 1;
                }
            else
                for (int d = 0; d < a->ndim; d++)
                    ks[d] = 1;
            Tensor* ge   = ad_expand(ad_reshape(g, ks, a->ndim), a->shape, a->ndim);
            Tensor* oe   = ad_expand(ad_reshape(out, ks, a->ndim), a->shape, a->ndim);
            Tensor* mask = uop_cmpge(a, oe); /* 1 at max positions */
            gm_accum(&map, a, uop_mul(ge, mask));
            break;
        }
        case UOP_PAD: { /* dX = shrink(g) to the interior */
            PadParams* pp = (PadParams*)nd->params;
            if (pp && pp->pad_widths) {
                int st[16], en[16];
                for (int d = 0; d < a->ndim; d++) {
                    st[d] = pp->pad_widths[2 * d];
                    en[d] = st[d] + a->shape[d];
                }
                gm_accum(&map, a, uop_shrink(g, st, en, a->ndim));
            }
            break;
        }
        case UOP_SHRINK: { /* dX = pad(g) back to full */
            ShrinkParams* sp = (ShrinkParams*)nd->params;
            if (sp && sp->starts && sp->ends) {
                int pw[32];
                for (int d = 0; d < a->ndim; d++) {
                    pw[2 * d]     = sp->starts[d];
                    pw[2 * d + 1] = a->shape[d] - sp->ends[d];
                }
                gm_accum(&map, a, uop_pad(g, pw, a->ndim, 0.0f));
            }
            break;
        }
        /* no gradient: constants and boolean-producing ops */
        case UOP_FILL:
        case UOP_CONST:
        case UOP_CMPLT:
        case UOP_CMPGE:
        case UOP_CMPLE:
        case UOP_CMPGT:
        case UOP_CMPEQ:
        case UOP_CMPNE:
            /* A comparison is flat wherever it is differentiable, so no
             * gradient flows through it.
             *
             * Emitting an explicit zero here instead would be closer to what
             * other frameworks report, and would give sign() -- which lowers to
             * (x>0)-(x<0) -- zeros rather than nothing. It is not done because
             * feeding a fresh constant back into the gradient map from inside
             * the backward walk expands the graph without bound and hangs. The
             * ops that need zero-terminating do it directly (see FLOOR/CEIL/
             * ROUND below). */
            break;

        case UOP_FUSED_ELEMENTWISE:
            if (1)
                break;
            else {
                /* Differentiate the fused chain step by step. The fuser only ever
                 * records primitives with closed-form derivatives (see
                 * fused_eval_block), so the chain VJP is expressible with the
                 * same primitive uops: recompute each step's value, then walk the
                 * steps backwards accumulating local partials. */
                FusedElementwiseParams* fp = (FusedElementwiseParams*)nd->params;
                if (!fp || fp->num_steps <= 0)
                    break;
                int ns = fp->num_steps;

                /* forward values of every step (as lazy uop subgraphs) */
                Tensor* val[256];
                /* per-step gradient (lazily created on first contribution) */
                Tensor* gstep[256];
                for (int st = 0; st < ns; st++) {
                    val[st]   = NULL;
                    gstep[st] = NULL;
                }

#define FE_OPERAND(ref)                                                                            \
    ((ref) >= 0 ? ((ref) < nd->num_inputs && nd->inputs[ref] ? nd->inputs[ref] : NULL)             \
                : (-(ref) - 1 < ns ? val[-(ref) - 1] : NULL))
                /* resolve an operand ref to its Tensor; external refs index node->inputs */

                /* forward pass over the steps */
                bool fe_ok = true;
                for (int st = 0; st < ns && fe_ok; st++) {
                    Tensor* va = FE_OPERAND(fp->a[st]);
                    Tensor* vb = fp->b ? FE_OPERAND(fp->b[st]) : NULL;
                    Tensor* vc = fp->c ? FE_OPERAND(fp->c[st]) : NULL;
                    if (!va) {
                        fe_ok = false;
                        break;
                    }
                    Tensor* r = NULL;
                    switch (fp->op[st]) {
                    case UOP_ADD:
                        r = vb ? uop_add(va, vb) : NULL;
                        break;
                    case UOP_SUB:
                        r = vb ? uop_sub(va, vb) : NULL;
                        break;
                    case UOP_MUL:
                        r = vb ? uop_mul(va, vb) : NULL;
                        break;
                    case UOP_DIV:
                        r = vb ? uop_div(va, vb) : NULL;
                        break;
                    case UOP_MAX:
                        r = vb ? uop_max(va, vb) : NULL;
                        break;
                    case UOP_MINIMUM:
                        r = vb ? uop_minimum(va, vb) : NULL;
                        break;
                    case UOP_POW:
                        r = vb ? uop_pow(va, vb) : NULL;
                        break;
                    case UOP_NEG:
                        r = uop_neg(va);
                        break;
                    case UOP_RECIP:
                        r = uop_recip(va);
                        break;
                    case UOP_EXP:
                        r = uop_exp(va);
                        break;
                    case UOP_LOG:
                        r = uop_log(va);
                        break;
                    case UOP_SQRT:
                        r = uop_sqrt(va);
                        break;
                    case UOP_SIN:
                        r = uop_sin(va);
                        break;
                    case UOP_COS:
                        r = uop_cos(va);
                        break;
                    case UOP_ABS:
                        r = uop_abs(va);
                        break;
                    case UOP_RELU:
                        r = uop_relu(va);
                        break;
                    case UOP_WHERE: {
                        if (!vb || !vc) {
                            fe_ok = false;
                            break;
                        }
                        WhereParams wp = {.cond = va, .a = vb, .b = vc};
                        r              = uop_where(&wp);
                        break;
                    }
                    case UOP_FILL:
                        r = ad_k(out, fp->konst[st]);
                        break;
                    default:
                        fe_ok = false; /* unknown op: cannot differentiate */
                        break;
                    }
                    val[st] = r;
                    if (!r)
                        fe_ok = false;
                }
                if (!fe_ok)
                    break;

                /* backwards pass over the steps */
                gstep[ns - 1] = g;
                for (int st = ns - 1; st >= 0 && gstep[st]; st--) {
                    Tensor* gg = gstep[st];
                    Tensor* va = FE_OPERAND(fp->a[st]);
                    Tensor* vb = fp->b ? FE_OPERAND(fp->b[st]) : NULL;
                    Tensor* vc = fp->c ? FE_OPERAND(fp->c[st]) : NULL;
                    Tensor* vs = val[st];
                    Tensor *ca = NULL, *cb = NULL, *cc = NULL;

                    switch (fp->op[st]) {
                    case UOP_ADD:
                        ca = gg;
                        cb = gg;
                        break;
                    case UOP_SUB:
                        ca = gg;
                        cb = uop_neg(gg);
                        break;
                    case UOP_MUL:
                        ca = uop_mul(gg, vb);
                        cb = uop_mul(gg, va);
                        break;
                    case UOP_DIV:
                        ca = uop_div(gg, vb);
                        cb = uop_neg(uop_div(uop_mul(gg, vs), vb));
                        break;
                    case UOP_MAX: {
                        ca = uop_mul(gg, uop_cmpge(va, vb));
                        cb = uop_mul(gg, uop_cmplt(va, vb));
                        break;
                    }
                    case UOP_MINIMUM: {
                        ca = uop_mul(gg, uop_cmple(va, vb));
                        cb = uop_mul(gg, uop_cmpgt(va, vb));
                        break;
                    }
                    case UOP_POW:
                        ca = unbroadcast(uop_mul(uop_mul(gg, vb), vs), va->shape, va->ndim);
                        cb =
                            unbroadcast(uop_mul(uop_mul(gg, vs), uop_log(va)), vb->shape, vb->ndim);
                        break;
                    case UOP_NEG:
                        ca = uop_neg(gg);
                        break;
                    case UOP_RECIP:
                        ca = uop_neg(uop_mul(gg, uop_mul(vs, vs)));
                        break;
                    case UOP_EXP:
                        ca = uop_mul(gg, vs);
                        break;
                    case UOP_LOG:
                        ca = uop_div(gg, va);
                        break;
                    case UOP_SQRT:
                        ca = uop_mul(gg, uop_mul(vs, ad_k(va, 0.5f)));
                        break;
                    case UOP_SIN:
                        ca = uop_mul(gg, uop_cos(va));
                        break;
                    case UOP_COS:
                        ca = uop_neg(uop_mul(gg, uop_sin(va)));
                        break;
                    case UOP_ABS:
                        ca = uop_mul(gg, uop_sign(va));
                        break;
                    case UOP_RELU: {
                        Tensor* zero = ad_k(va, 0.0f);
                        ca           = uop_mul(gg, uop_cmpge(va, zero));
                        break;
                    }
                    case UOP_WHERE:
                        /* refs: a=cond, b=then, c=else (mirrors fused_eval_block) */
                        if (vc)
                            cc = uop_mul(gg, uop_sub(ad_k(vc, 1.0f), vc));
                        if (vb)
                            cb = uop_mul(gg, va);
                        break;
                    case UOP_FILL:
                    default:
                        break; /* constant / flat: no gradient */
                    }

                    /* accumulate into operands */
                    if (ca && fp->a[st] >= 0) {
                        Tensor* t = nd->inputs[fp->a[st]];
                        gm_accum(&map, t, unbroadcast(ca, t->shape, t->ndim));
                    } else if (ca && -(fp->a[st]) - 1 < ns) {
                        int k2    = -(fp->a[st]) - 1;
                        gstep[k2] = gstep[k2] ? uop_add(gstep[k2], ca) : ca;
                    }
                    if (cb && fp->b && fp->b[st] != FUSED_UNUSED_REF) {
                        if (fp->b[st] >= 0) {
                            Tensor* t = nd->inputs[fp->b[st]];
                            gm_accum(&map, t, unbroadcast(cb, t->shape, t->ndim));
                        } else if (-(fp->b[st]) - 1 < ns) {
                            int k2    = -(fp->b[st]) - 1;
                            gstep[k2] = gstep[k2] ? uop_add(gstep[k2], cb) : cb;
                        }
                    }
                    if (cc && fp->c && fp->c[st] != FUSED_UNUSED_REF) {
                        if (fp->c[st] >= 0) {
                            Tensor* t = nd->inputs[fp->c[st]];
                            gm_accum(&map, t, unbroadcast(cc, t->shape, t->ndim));
                        } else if (-(fp->c[st]) - 1 < ns) {
                            int k2    = -(fp->c[st]) - 1;
                            gstep[k2] = gstep[k2] ? uop_add(gstep[k2], cc) : cc;
                        }
                    }
                }
#undef FE_OPERAND
                break;
            }
        default: {
            /* Uncovered primitive: gradient does not flow (yet). Under the
             * strict policy this is an error, not a silent zero. */
            if (autodiff_strict_grad()) {
                LOG_ERROR("autograd: no VJP for op '%s' - gradient would "
                          "silently not flow (CML_STRICT_GRAD=1)",
                          uop_type_to_string(nd->type));
                error_stack_push(CM_NOT_IMPLEMENTED,
                                 "autograd: no VJP for this op under CML_STRICT_GRAD=1", __FILE__,
                                 __LINE__, __func__);
                return -1;
            }
            break;
        }
        }
    }

    /* publish: every value with requires_grad gets its lazy grad tensor.
     * Pin the grad as an external reference of its parent value. A grad may be
     * (or alias) a graph node output; without the pin, the graph teardown frees
     * it while the surviving parent still holds it via ->grad and frees it again
     * on destruction - a double free that corrupts the exec buffer cache across
     * models. Pinning makes the teardown detach-and-keep it instead; the parent
     * then owns it and releases the pin in tensor_free. Each parent takes a
     * reference along with the pin, since tensor_release drops both: a grad
     * shared by several parents (identity VJPs) must not lose the graph's own
     * references when they let go. Release any prior grad (e.g. a parameter's
     * grad from the previous step) first. */
    for (int i = 0; i < map.count; i++) {
        Tensor* v = map.items[i].val;
        if (v && v->requires_grad) {
            /* record for the double-backward stale-grad sweep below */
            if (ir->grad_publish_count == ir->grad_publish_cap) {
                ir->grad_publish_cap = ir->grad_publish_cap ? ir->grad_publish_cap * 2 : 16;
                ir->grad_publish_log = cml_realloc(ir->grad_publish_log,
                                                   (size_t)ir->grad_publish_cap * sizeof(Tensor*));
            }
            ir->grad_publish_log[ir->grad_publish_count++] = v;

            Tensor* newg = map.items[i].grad;
            /* Honor the create_graph contract here, where the grad node's
             * build-time-propagated requires_grad is still in our hands:
             * constants (FILL seeds) stay inert either way. */
            struct IRNode* gn = newg ? newg->ir_node : NULL;
            if (newg && gn && gn->type != UOP_FILL && gn->type != UOP_CONST)
                newg->requires_grad = differentiable_grads;
            if (v->grad != newg) {
                if (v->grad)
                    tensor_release(v->grad);
                v->grad = newg;
                if (newg) {
                    newg->ref_count++;
                    tensor_pin(newg);
                }
            }
        }
    }

    /* Double-backward: a value that an EARLIER grad pass of this context
     * gave a differentiable grad but that this pass never reached must not
     * keep the stale grad - consumers would read d(previous root)/dv as if
     * it were d(current root)/dv. Replace it with explicit zeros. Only
     * values this context itself published are candidates; foreign/eager
     * grads and non-requiring values are left alone. */
    if (had_backward_nodes) {
        for (int i = 0; i < ir->grad_publish_count; i++) {
            Tensor* t = ir->grad_publish_log[i];
            if (!t || !t->requires_grad || !t->grad || !t->grad->requires_grad)
                continue;
            if (t->grad->ir_context != ir)
                continue;
            bool touched = false;
            for (int j = 0; j < map.count; j++)
                if (map.items[j].val == t) {
                    touched = true;
                    break;
                }
            if (touched)
                continue;
            Tensor* z = uop_fill_ex(t->shape, t->ndim, 0.0f, t->dtype, t->device);
            if (!z)
                continue;
            tensor_release(t->grad);
            t->grad = z;
            z->ref_count++;
            tensor_pin(z);
        }
    }

    cml_free(map.items);
    cml_free(nodes);

    ir->has_backward_nodes  = true;
    ir->decomposed_frontier = ir->tail;

    /* NOTE: the VJPs may emit a few composite ops (NEG/SUB/CMPGE/COS…). We do
     * NOT re-run cml_ir_decompose here - a second decompose pass over the mixed
     * forward+backward graph corrupts references (e.g. zeroes MAX_REDUCE masks).
     * The emitted composites execute correctly via the executor's own kernels;
     * lowering the backward to pure primitives is deferred. */
    return 0;
}
