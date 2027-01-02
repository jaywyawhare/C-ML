#include <pthread.h>
#include <stdatomic.h>
#include "ops/ir/autodiff.h"
#include "ops/ir/internal.h"
#include "ops/ir/decompose.h"
#include "core/cml_flags.h"
#include "ops/ir/pattern_matcher.h"
#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "tensor/tensor.h"
#include "autograd/autograd.h"
#include "core/logging.h"
#include "core/error_stack.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Return whether CML_STRICT_GRAD makes a missing VJP fail the backward pass.
 * @return (int)
 */
static int autodiff_strict_grad(void) { return cml_flag_enabled(CML_FLAG_STRICT_GRAD); }

typedef struct {
    Tensor* val;
    Tensor* grad;
    int pieces;
} GradPair;

typedef struct {
    Tensor* grad;
    int axis, start, end, next;
} GradPiece;

typedef struct GradMap {
    GradPair* items;
    int count, cap;
    int* slots;
    int nslots;
    bool oom;
    long accums;
    bool failed;
    bool differentiable;
    GradPiece* pieces;
    int num_pieces, cap_pieces;
    struct GradMap* live;
} GradMap;

/**
 * Hash slot of a value tensor in a power-of-two table.
 * @param v (Tensor*)
 * @param nslots (int)
 * @return (int)
 */
static int gm_hash(Tensor* v, int nslots) {
    uintptr_t h = (uintptr_t)v;
    h ^= h >> 17;
    h *= (uintptr_t)0x9E3779B97F4A7C15ULL;
    return (int)(h >> 7) & (nslots - 1);
}

/**
 * Index of a value in the map's item array, or -1.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @return (int)
 */
static int gm_find(GradMap* m, Tensor* v) {
    if (!m->nslots)
        return -1;
    for (int h = gm_hash(v, m->nslots);; h = (h + 1) & (m->nslots - 1)) {
        int i = m->slots[h];
        if (i < 0)
            return -1;
        if (m->items[i].val == v)
            return i;
    }
}

/**
 * Rebuild the hash index at twice the item capacity.
 * @param m (GradMap*)
 * @return (bool)
 */
static bool gm_rehash(GradMap* m) {
    int n    = m->cap * 2;
    int* tab = cml_malloc((size_t)n * sizeof(int));
    if (!tab)
        return false;
    for (int i = 0; i < n; i++)
        tab[i] = -1;
    for (int i = 0; i < m->count; i++) {
        int h = gm_hash(m->items[i].val, n);
        while (tab[h] >= 0)
            h = (h + 1) & (n - 1);
        tab[h] = i;
    }
    cml_free(m->slots);
    m->slots  = tab;
    m->nslots = n;
    return true;
}

/**
 * Release a map's storage.
 * @param m (GradMap*)
 * @return (void)
 */
static void gm_free(GradMap* m) {
    cml_free(m->items);
    cml_free(m->slots);
    cml_free(m->pieces);
}

/**
 * Look up the accumulated gradient for a value tensor, or NULL if none.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @return (Tensor*)
 */
static Tensor* gm_get(GradMap* m, Tensor* v) {
    int i = gm_find(m, v);
    return i >= 0 ? m->items[i].grad : NULL;
}
/**
 * Set (or insert) the gradient for a value tensor, growing the map as needed.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @param g (Tensor*)
 * @return (void)
 */
static void gm_put(GradMap* m, Tensor* v, Tensor* g) {
    int found = gm_find(m, v);
    if (found >= 0) {
        m->items[found].grad = g;
        return;
    }
    if (m->count == m->cap) {
        int ncap       = m->cap ? m->cap * 2 : 16;
        GradPair* grow = cml_realloc(m->items, (size_t)ncap * sizeof(GradPair));
        if (!grow) {
            m->oom = true;
            return;
        }
        m->items = grow;
        m->cap   = ncap;
        if (!gm_rehash(m)) {
            m->oom = true;
            return;
        }
    }
    m->items[m->count] = (GradPair){v, g, -1};
    int h              = gm_hash(v, m->nslots);
    while (m->slots[h] >= 0)
        h = (h + 1) & (m->nslots - 1);
    m->slots[h] = m->count;
    m->count++;
}
/**
 * Add a contribution to the gradient of `v`; a NULL contribution marks the map failed.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @param contrib (Tensor*)
 * @return (void)
 */
static void gm_accum_add(GradMap* m, Tensor* v, Tensor* contrib) {
    m->accums++;
    if (!contrib) {
        m->failed = true;
        return;
    }
    Tensor* g = gm_get(m, v);
    gm_put(m, v, g ? uop_add(g, contrib) : contrib);
}

/**
 * Order gradient pieces by axis and then by the range they cover.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int grad_piece_cmp(const void* a, const void* b) {
    const GradPiece *x = a, *y = b;
    if (x->axis != y->axis)
        return x->axis < y->axis ? -1 : 1;
    if (x->start != y->start)
        return x->start < y->start ? -1 : 1;
    return (x->end > y->end) - (x->end < y->end);
}

/**
 * Join pieces of one axis that do not overlap, with zeros between them, into a full gradient.
 * @param v (Tensor*) - the tensor the pieces were sliced from
 * @param piece (const GradPiece*) - sorted
 * @param n (int)
 * @return (Tensor*)
 */
static Tensor* grad_pieces_join(Tensor* v, const GradPiece* piece, int n) {
    int axis = piece->axis, size = v->shape[axis], shape[CML_MAX_NDIM], pw[2 * CML_MAX_NDIM] = {0};
    if (n == 1) {
        pw[2 * axis]     = piece->start;
        pw[2 * axis + 1] = size - piece->end;
        return uop_pad(piece->grad, pw, v->ndim, 0.0f);
    }
    Tensor** parts = cml_malloc((size_t)(2 * n + 1) * sizeof(Tensor*));
    if (!parts)
        return NULL;
    memcpy(shape, v->shape, (size_t)v->ndim * sizeof(int));
    int count = 0, at = 0;
    for (int i = 0; i <= n; i++) {
        int start = i < n ? piece[i].start : size;
        if (start > at) {
            shape[axis]    = start - at;
            parts[count++] = uop_fill_ex(shape, v->ndim, 0.0f, piece->grad->dtype, v->device);
        }
        if (i < n) {
            parts[count++] = piece[i].grad;
            at             = piece[i].end;
        }
    }
    Tensor* joined = uop_cat(parts, count, axis);
    cml_free(parts);
    return joined;
}

/**
 * Fold the pieces recorded for item @p i into its gradient, in as few full-size terms as possible.
 * @param m (GradMap*)
 * @param i (int)
 * @return (Tensor*) - the gradient, NULL if there is none
 */
static Tensor* gm_resolve(GradMap* m, int i) {
    if (i < 0 || m->items[i].pieces < 0)
        return i < 0 ? NULL : m->items[i].grad;
    int n = 0;
    for (int p = m->items[i].pieces; p >= 0; p = m->pieces[p].next)
        n++;
    GradPiece* left = cml_malloc((size_t)n * 2 * sizeof(GradPiece));
    if (!left) {
        m->oom = true;
        return NULL;
    }
    GradPiece* term = left + n;
    n               = 0;
    for (int p = m->items[i].pieces; p >= 0; p = m->pieces[p].next)
        left[n++] = m->pieces[p];
    m->items[i].pieces = -1;
    qsort(left, (size_t)n, sizeof(GradPiece), grad_piece_cmp);
    int unique = 0;
    for (int p = 1; p < n; p++) {
        if (grad_piece_cmp(&left[unique], &left[p]) == 0)
            left[unique].grad = uop_add(left[unique].grad, left[p].grad);
        else
            left[++unique] = left[p];
    }
    for (n = unique + 1; n > 0;) {
        int taken = 0, kept = 0;
        for (int p = 0; p < n; p++) {
            if (!taken || (left[p].axis == term->axis && left[p].start >= term[taken - 1].end))
                term[taken++] = left[p];
            else
                left[kept++] = left[p];
        }
        n = kept;
        gm_accum_add(m, m->items[i].val, grad_pieces_join(m->items[i].val, term, taken));
    }
    cml_free(left);
    return m->items[i].grad;
}

/**
 * Whether @p v requires grad or is in @p live, the set of outputs computed from one that does.
 * @param live (GradMap*)
 * @param v (Tensor*)
 * @return (bool)
 */
static bool gm_reaches_grad(GradMap* live, Tensor* v) {
    return v && (v->requires_grad || gm_find(live, v) >= 0);
}

/**
 * Whether a gradient for @p v can reach a requires_grad tensor (always, without a live set).
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @return (bool)
 */
static bool gm_wants(GradMap* m, Tensor* v) { return !m->live || gm_reaches_grad(m->live, v); }

/** Accumulate @p contrib into grad[v], building it only when gm_wants(m, v). */
#define gm_accum(m, v, contrib)                                                                    \
    do {                                                                                           \
        if (gm_wants((m), (v)))                                                                    \
            gm_accum_add((m), (v), (contrib));                                                     \
        else                                                                                       \
            (m)->accums++;                                                                         \
    } while (0)

/**
 * Accumulate @p g, zero-padded by @p pw, into grad[v], deferring a slice of one axis as a piece.
 * @param m (GradMap*)
 * @param v (Tensor*)
 * @param g (Tensor*)
 * @param pw (int*) - [before, after] per axis, none negative
 * @return (void)
 */
static void gm_accum_padded(GradMap* m, Tensor* v, Tensor* g, int* pw) {
    int axis = -1, axes = 0;
    for (int d = 0; d < v->ndim; d++)
        if (pw[2 * d] || pw[2 * d + 1])
            axis = d, axes++;
    if (axes != 1 || !g || !gm_wants(m, v)) {
        gm_accum(m, v, axes ? uop_pad(g, pw, v->ndim, 0.0f) : g);
        return;
    }
    if (m->num_pieces == m->cap_pieces) {
        int cap         = m->cap_pieces ? m->cap_pieces * 2 : 16;
        GradPiece* grow = cml_realloc(m->pieces, (size_t)cap * sizeof(GradPiece));
        if (!grow) {
            m->oom = true;
            return;
        }
        m->pieces     = grow;
        m->cap_pieces = cap;
    }
    if (gm_find(m, v) < 0)
        gm_put(m, v, NULL);
    int i = gm_find(m, v);
    if (i < 0)
        return;
    m->accums++;
    m->pieces[m->num_pieces] =
        (GradPiece){g, axis, pw[2 * axis], v->shape[axis] - pw[2 * axis + 1], m->items[i].pieces};
    m->items[i].pieces = m->num_pieces++;
}

/**
 * A constant shaped like `t`, for gradient expressions that need one.
 * @param t (Tensor*)
 * @param v (float)
 * @return (Tensor*)
 */
static Tensor* ad_k(Tensor* t, float v) { return uop_fill(t->shape, t->ndim, v); }

/**
 * Emit cond ? x : y.
 * @param cond (Tensor*)
 * @param x (Tensor*)
 * @param y (Tensor*)
 * @return (Tensor*)
 */
static Tensor* ad_where(Tensor* cond, Tensor* x, Tensor* y) {
    WhereParams wp = {.cond = cond, .a = x, .b = y};
    return uop_where(&wp);
}

/**
 * Whether t is a constant fill of value v that nobody has written to since.
 * @param t (const Tensor*)
 * @param v (float)
 * @return (bool)
 */
static bool ad_is_fill(const Tensor* t, float v) {
    const struct IRNode* n = t->ir_node;
    if (!n || n->type != UOP_FILL || !n->params || ((const FillParams*)n->params)->value != v)
        return false;
    if (!t->data)
        return true;
    const float* d = t->dtype == DTYPE_FLOAT32 ? (const float*)t->data : NULL;
    size_t i       = 0;
    while (d && i < t->numel && d[i] == v)
        i++;
    return d && i == t->numel;
}

/**
 * Reshape helper that packs shape into ReshapeParams and emits a RESHAPE uop.
 * @param x (Tensor*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* ad_reshape(Tensor* x, const int* shape, int ndim) {
    ReshapeParams p;
    int buf[CML_MAX_NDIM];
    if (!x || ndim > CML_MAX_NDIM)
        return NULL;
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
    int buf[CML_MAX_NDIM];
    if (!x || ndim > CML_MAX_NDIM)
        return NULL;
    memcpy(buf, shape, (size_t)ndim * sizeof(int));
    p.new_shape = buf;
    p.new_ndim  = ndim;
    return uop_expand(x, &p);
}
/**
 * Reverse cumulative sum along dim, computed as total - cumsum + x.
 * @param x (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* ad_revcumsum(Tensor* x, int dim) {
    if (!x)
        return NULL;
    int d[1]        = {dim};
    ReduceParams rp = {d, 1, true};
    Tensor* total   = uop_sum(x, &rp);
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
    int buf[CML_MAX_NDIM];
    if (!x || ndim > CML_MAX_NDIM)
        return NULL;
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
/**
 * Sum away the first @p n axes, one axis at a time from the highest down.
 * @param x (Tensor*)
 * @param n (int)
 * @return (Tensor*)
 */
static Tensor* ad_sum_leading(Tensor* x, int n) {
    for (int d = n - 1; d >= 0 && x; d--)
        x = ad_sum(x, &d, 1, false);
    return x;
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
 * Compute input and weight gradients of one conv2d group through its im2col and matmul form.
 * @param cp Conv2DParams*
 * @param x Tensor*
 * @param w Tensor*
 * @param g Tensor*
 * @param out Tensor*
 * @param dx Tensor**
 * @param dw Tensor**
 * @return void
 */
static void conv2d_group_vjp(Conv2DParams* cp, Tensor* x, Tensor* w, Tensor* g, Tensor* out,
                             Tensor** dx, Tensor** dw) {
    int N = x->shape[0], Cin = x->shape[1], H = x->shape[2], Wd = x->shape[3];
    int Cout = w->shape[0], kh = w->shape[2], kw = w->shape[3];
    int sh = cp->stride ? cp->stride[0] : 1, sw = cp->stride ? cp->stride[1] : 1;
    int ph = cp->padding ? cp->padding[0] : 0, pw = cp->padding ? cp->padding[1] : 0;
    int dh = cp->dilation ? cp->dilation[0] : 1, dwl = cp->dilation ? cp->dilation[1] : 1;
    int OH = out->shape[2], OW = out->shape[3];
    int M = OH * OW, K = Cin * kh * kw;

    int gp[4]      = {0, 2, 3, 1};
    Tensor* g_nhwc = ad_permute(g, gp, 4);
    int gmm_s[2]   = {N * M, Cout};
    Tensor* g_mm   = ad_reshape(g_nhwc, gmm_s, 2);
    int w2_s[2]    = {Cout, K};
    Tensor* w2     = ad_reshape(w, w2_s, 2);

    if (x->requires_grad) {
        Tensor* grad_im  = uop_matmul(g_mm, w2);
        Col2imParams cim = {kh, kw, sh, sw, ph, pw, dh, dwl, Cin, H, Wd};
        *dx              = uop_col2im(grad_im, &cim);
    }
    if (w->requires_grad) {
        Im2colParams ip = {kh, kw, sh, sw, ph, pw, dh, dwl};
        Tensor* im      = uop_im2col(x, &ip);
        Tensor* grad_wt = uop_matmul(ad_transpose(im, 2), g_mm);
        int w_s[4]      = {Cout, Cin, kh, kw};
        *dw             = ad_reshape(ad_transpose(grad_wt, 2), w_s, 4);
    }
}

typedef struct {
    int nsp, groups;
    const int *stride, *padding, *dilation;
} ConvGeom;

/**
 * Emit a convolution, or a transposed one when `extra` holds its output padding.
 * @param c (const ConvGeom*)
 * @param x (Tensor*)
 * @param w (Tensor*)
 * @param extra (const int*)
 * @return (Tensor*)
 */
static Tensor* ad_conv(const ConvGeom* c, Tensor* x, Tensor* w, const int* extra) {
    if (!x || !w)
        return NULL;
    if (c->nsp == 2 && !extra) {
        Conv2DParams p = {.stride   = (int*)c->stride,
                          .padding  = (int*)c->padding,
                          .dilation = (int*)c->dilation,
                          .groups   = c->groups};
        return uop_conv2d(x, w, NULL, &p);
    }
    ConvTranspose2DParams t2 = {.groups = c->groups};
    ConvTranspose3DParams t3 = {0};
    Conv3DParams p3          = {0};
    for (int i = 0; i < c->nsp; i++) {
        t3.stride[i] = p3.stride[i] = c->stride[i];
        t3.padding[i] = p3.padding[i] = c->padding[i];
        t3.dilation[i] = p3.dilation[i] = c->dilation[i];
        t3.output_padding[i]            = extra ? extra[i] : 0;
    }
    if (!extra)
        return uop_conv3d(x, w, NULL, &p3);
    if (c->nsp == 3)
        return uop_conv_transpose3d(x, w, NULL, &t3);
    for (int i = 0; i < 2; i++) {
        t2.stride[i]         = c->stride[i];
        t2.padding[i]        = c->padding[i];
        t2.dilation[i]       = c->dilation[i];
        t2.output_padding[i] = extra[i];
    }
    return uop_conv_transpose2d(x, w, NULL, &t2);
}

/**
 * Crop the trailing spatial axes of `t` to those of `like`.
 * @param t (Tensor*)
 * @param like (const Tensor*)
 * @return (Tensor*)
 */
static Tensor* ad_crop_spatial(Tensor* t, const Tensor* like) {
    if (!t)
        return NULL;
    int start[CML_MAX_NDIM] = {0}, end[CML_MAX_NDIM];
    bool same               = true;
    for (int i = 0; i < t->ndim; i++) {
        end[i] = i < 2 ? t->shape[i] : like->shape[i];
        same &= end[i] == t->shape[i];
    }
    return same ? t : uop_shrink(t, start, end, t->ndim);
}

/**
 * Gradient of conv(x, w) = y with respect to x, a transposed convolution of g.
 * @param c (const ConvGeom*)
 * @param x (const Tensor*)
 * @param w (Tensor*)
 * @param g (Tensor*)
 * @return (Tensor*)
 */
static Tensor* conv_input_vjp(const ConvGeom* c, const Tensor* x, Tensor* w, Tensor* g) {
    int extra[3];
    for (int i = 0; i < c->nsp; i++)
        extra[i] = x->shape[2 + i] - ((g->shape[2 + i] - 1) * c->stride[i] - 2 * c->padding[i] +
                                      c->dilation[i] * (w->shape[2 + i] - 1) + 1);
    return ad_conv(c, g, w, extra);
}

/**
 * Gradient of conv(x, w) = y with respect to w, a convolution of x by g over the batch axis.
 * @param c (const ConvGeom*)
 * @param x (Tensor*)
 * @param w (const Tensor*)
 * @param g (Tensor*)
 * @return (Tensor*)
 */
static Tensor* conv_weight_vjp(const ConvGeom* c, Tensor* x, const Tensor* w, Tensor* g) {
    int swap[5] = {1, 0, 2, 3, 4}, nd = c->nsp + 2;
    Tensor* xt;
    if (c->groups > 1) {
        int split[5] = {x->shape[0], c->groups, w->shape[1], x->shape[2], x->shape[3]};
        int perm[5]  = {2, 1, 0, 3, 4};
        int flat[4]  = {w->shape[1], c->groups * x->shape[0], x->shape[2], x->shape[3]};
        xt           = ad_reshape(ad_permute(ad_reshape(x, split, 5), perm, 5), flat, 4);
    } else {
        xt = ad_permute(x, swap, nd);
    }
    ConvGeom t = *c;
    t.stride   = c->dilation;
    t.dilation = c->stride;
    Tensor* dw = ad_conv(&t, xt, ad_permute(g, swap, nd), NULL);
    return ad_permute(ad_crop_spatial(dw, w), swap, nd);
}

/**
 * Accumulate the gradients of a float32 convolution or transposed convolution node.
 * @param m (GradMap*)
 * @param nd (struct IRNode*)
 * @param c (const ConvGeom*)
 * @param g (Tensor*)
 * @param transposed (bool)
 * @return (void)
 */
static void conv_vjp(GradMap* m, struct IRNode* nd, const ConvGeom* c, Tensor* g, bool transposed) {
    Tensor *x = nd->inputs[0], *w = nd->inputs[1];
    Tensor* bias = nd->num_inputs > 2 ? nd->inputs[2] : NULL;
    if (x->requires_grad)
        gm_accum(m, x,
                 transposed ? ad_crop_spatial(ad_conv(c, g, w, NULL), x)
                            : conv_input_vjp(c, x, w, g));
    if (w->requires_grad)
        gm_accum(m, w, transposed ? conv_weight_vjp(c, g, w, x) : conv_weight_vjp(c, x, w, g));
    if (bias) {
        int dims[4] = {0, 2, 3, 4};
        gm_accum(m, bias, ad_sum(g, dims, c->nsp + 1, false));
    }
}

/** d(conv3d). */
static void vjp_conv3d(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a, (void)b;
    const Conv3DParams* p = nd->params;
    conv_vjp(m, nd, &(ConvGeom){3, 1, p->stride, p->padding, p->dilation}, g, false);
}

/** d(conv_transpose2d). */
static void vjp_conv_transpose2d(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a, (void)b;
    const ConvTranspose2DParams* p = nd->params;
    conv_vjp(m, nd, &(ConvGeom){2, p->groups, p->stride, p->padding, p->dilation}, g, true);
}

/** d(conv_transpose3d). */
static void vjp_conv_transpose3d(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a, (void)b;
    const ConvTranspose3DParams* p = nd->params;
    conv_vjp(m, nd, &(ConvGeom){3, 1, p->stride, p->padding, p->dilation}, g, true);
}

/**
 * Sum `g` over its broadcast axes so it has the target shape again.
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
    int lead = gnd - tndim;
    for (int i = 0; i < lead; i++) {
        int d0[1] = {0};
        g         = ad_sum(g, d0, 1, false);
    }
    for (int i = 0; i < tndim; i++) {
        if (tshape[i] == 1 && g->shape[i] != 1) {
            int di[1] = {i};
            g         = ad_sum(g, di, 1, true);
        }
    }
    return g;
}

/**
 * Broadcast a reduce node's output-shaped tensor back over its input's shape.
 * @param nd struct IRNode* reduce node (params are ReduceParams or NULL for a full reduce)
 * @param t Tensor* tensor shaped like the reduce output (keepdim or not)
 * @param a Tensor* the reduce input
 * @return Tensor* t reshaped to keepdim form and expanded to a's shape
 */
static Tensor* ad_reduced_to_input(struct IRNode* nd, Tensor* t, Tensor* a) {
    ReduceParams* rp = (ReduceParams*)nd->params;
    int ks[16];
    if (!t || a->ndim > 16)
        return NULL;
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
    return ad_expand(ad_reshape(t, ks, a->ndim), a->shape, a->ndim);
}

typedef void (*CMLVjpFn)(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b);

/** d(a+b): grad flows unchanged to both. */
static void vjp_add(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(g, a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(g, b->shape, b->ndim));
}
/** d(a-b): +g to a, -g to b. */
static void vjp_sub(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(g, a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_neg(g), b->shape, b->ndim));
}
/** d(a*b): g*b to a, g*a to b. */
static void vjp_mul(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(uop_mul(g, b), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_mul(g, a), b->shape, b->ndim));
}
/** d(max(a,b)): grad flows to the larger operand (ties to a). */
static void vjp_max(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(uop_mul(g, uop_cmpge(a, b)), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_mul(g, uop_cmplt(a, b)), b->shape, b->ndim));
}
/** d(-a): -g. */
static void vjp_neg(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_neg(g));
}
/** d(A@B): dA = g@Bᵀ, dB = Aᵀ@g, each summed back over broadcast batch axes. */
static void vjp_matmul(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(uop_matmul(g, ad_transpose(b, b->ndim)), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_matmul(ad_transpose(a, a->ndim), g), b->shape, b->ndim));
}

/** d(e^a) = e^a = out. */
static void vjp_exp(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    gm_accum(m, a, uop_mul(g, nd->output));
}
/** d(log a) = 1/a. */
static void vjp_log(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(a)));
}
/** d(sqrt a) = 0.5/out. */
static void vjp_sqrt(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_mul(uop_fill(out->shape, out->ndim, 0.5f), uop_recip(out))));
}
/** d(1/a) = -out². */
static void vjp_recip(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_neg(uop_mul(out, out))));
}
/** d(|a|) = sign(a). */
static void vjp_abs(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sign(a)));
}
/** d(sin a) = cos a. */
static void vjp_sin(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_cos(a)));
}
/** d(cos a) = -sin a. */
static void vjp_cos(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_neg(uop_mul(g, uop_sin(a))));
}

/** d(asin a) = 1/sqrt(1-a²). */
static void vjp_asin(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(
        m, a,
        uop_mul(g, uop_rsqrt(uop_max(uop_sub(ad_k(a, 1.0f), uop_square(a)), ad_k(a, 1e-12f)))));
}
/** d(acos a) = -1/sqrt(1-a²). */
static void vjp_acos(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a,
             uop_neg(uop_mul(
                 g, uop_rsqrt(uop_max(uop_sub(ad_k(a, 1.0f), uop_square(a)), ad_k(a, 1e-12f))))));
}
/** d(atan a) = 1/(1+a²). */
static void vjp_atan(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_add(ad_k(a, 1.0f), uop_square(a)))));
}
/** d(asinh a) = 1/sqrt(a²+1). */
static void vjp_asinh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_rsqrt(uop_add(uop_square(a), ad_k(a, 1.0f)))));
}
/** d(acosh a) = 1/sqrt(a²-1). */
static void vjp_acosh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(
        m, a,
        uop_mul(g, uop_rsqrt(uop_max(uop_sub(uop_square(a), ad_k(a, 1.0f)), ad_k(a, 1e-12f)))));
}
/** d(atanh a) = 1/(1-a²). */
static void vjp_atanh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(
        m, a,
        uop_mul(g, uop_recip(uop_max(uop_sub(ad_k(a, 1.0f), uop_square(a)), ad_k(a, 1e-12f)))));
}
/** d(erf a) = 2/sqrt(pi)·e^(-a²). */
static void vjp_erf(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a,
             uop_mul(g, uop_mul(ad_k(a, 1.1283791670955126f), uop_exp(uop_neg(uop_square(a))))));
}
/** d(erfc a) = -2/sqrt(pi) * exp(-a^2). */
static void vjp_erfc(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a,
             uop_mul(g, uop_mul(ad_k(a, -1.1283791670955126f), uop_exp(uop_neg(uop_square(a))))));
}
/** d(cast a) = g converted back to a's dtype. */
static void vjp_cast(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, g->dtype == a->dtype ? g : uop_cast(g, a->dtype));
}
/** d(sinh a) = cosh a. */
static void vjp_sinh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_cosh(a)));
}
/** d(cosh a) = sinh a. */
static void vjp_cosh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sinh(a)));
}
/** d(log2 a) = 1/(a·ln2). */
static void vjp_log2(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_mul(a, ad_k(a, 0.6931471805599453f)))));
}
/** d(log10 a) = 1/(a·ln10). */
static void vjp_log10(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_mul(a, ad_k(a, 2.302585092994046f)))));
}
/** d(2^a) = out·ln2. */
static void vjp_exp2(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_mul(nd->output, ad_k(a, 0.6931471805599453f))));
}

/** d(sigmoid a) = out·(1-out). */
static void vjp_sigmoid(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_mul(out, uop_sub(ad_k(a, 1.0f), out))));
}
/** d(tanh a) = 1-out². */
static void vjp_tanh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_sub(ad_k(a, 1.0f), uop_square(out))));
}
/** d(rsqrt a) = -½·out³. */
static void vjp_rsqrt(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_neg(uop_mul(g, uop_mul(ad_k(a, 0.5f), uop_mul(out, uop_mul(out, out))))));
}
/** d(a²) = 2a. */
static void vjp_square(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_mul(ad_k(a, 2.0f), a)));
}
/** d(tan a) = 1+out². */
static void vjp_tan(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* out = nd->output;
    gm_accum(m, a, uop_mul(g, uop_add(ad_k(a, 1.0f), uop_square(out))));
}
/** d(softplus a) = sigmoid(a). */
static void vjp_softplus(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sigmoid(a)));
}
/** d(mish a) = tanh(sp) + a·sigmoid(a)·(1-tanh(sp)²), sp = softplus(a). */
static void vjp_mish(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    Tensor* t = uop_tanh(uop_softplus(a));
    Tensor* d = uop_mul(uop_mul(a, uop_sigmoid(a)), uop_sub(ad_k(a, 1.0f), uop_square(t)));
    gm_accum(m, a, uop_mul(g, uop_add(t, d)));
}
/** d(softsign a) = 1/(1+|a|)². */
static void vjp_softsign(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_recip(uop_square(uop_add(ad_k(a, 1.0f), uop_abs(a))))));
}
/** d(logsigmoid a) = sigmoid(-a). */
static void vjp_logsigmoid(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_sigmoid(uop_neg(a))));
}
/** d(floor/ceil/round/sign) = 0. */
static void vjp_zero(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)g;
    (void)b;
    gm_accum(m, a, ad_k(a, 0.0f));
}

/** d(roll): shift the gradient back by the inverse shift. */
static void vjp_roll(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    RollParams* rp = (RollParams*)nd->params;
    gm_accum(m, a, uop_roll(g, rp ? -rp->shift : 0, rp ? rp->dim : 0));
}

/** d(flip): flip is its own inverse. */
static void vjp_flip(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    FlipParams* fp = (FlipParams*)nd->params;
    gm_accum(m, a, uop_flip(g, fp ? fp->dim : 0));
}

/** d(flatten/unflatten): pure relayout, grad reshaped back to the input. */
static void vjp_reshape_like(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, ad_reshape(g, a->shape, a->ndim));
}

/** d(masked_fill): filled positions are constants, grad passes elsewhere. */
static void vjp_masked_fill(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    if (nd->num_inputs >= 2 && b)
        gm_accum(m, a, ad_where(b, ad_k(g, 0.0f), g));
    else
        gm_accum(m, a, g);
}

/** d(trace): only the diagonal contributes. */
static void vjp_trace(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    int r = a->shape[a->ndim - 2], c = a->shape[a->ndim - 1];
    Tensor* eye = uop_eye_op(r > c ? r : c, a->dtype, a->device);
    if (eye && r != c) {
        int st[2] = {0, 0}, en[2] = {r, c};
        eye = uop_shrink(eye, st, en, 2);
    }
    Tensor* gb = ad_expand(g, a->shape, a->ndim);
    if (eye && gb)
        gm_accum(m, a, uop_mul(gb, eye));
}

/** d(cumsum): each x_i feeds every later output. */
static void vjp_cumsum(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    CumsumParams* cp = (CumsumParams*)nd->params;
    gm_accum(m, a, ad_revcumsum(g, cp ? cp->dim : 0));
}

/**
 * Backward rule for cumprod, exact when the input contains zeros.
 */
static void vjp_cumprod(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    CumsumParams* cp = (CumsumParams*)nd->params;
    int dim          = cp ? cp->dim : 0;
    Tensor* zero     = ad_k(a, 0.0f);
    Tensor* is_zero  = uop_cast(uop_cmpeq(a, zero), DTYPE_FLOAT32);
    Tensor* seen     = uop_cumsum(is_zero, dim);
    Tensor* first    = uop_mul(is_zero, uop_cmpeq(seen, ad_k(a, 1.0f)));
    Tensor* before   = ad_revcumsum(uop_mul(g, nd->output), dim);
    Tensor* skip     = uop_cumprod(ad_where(first, ad_k(a, 1.0f), a), dim);
    Tensor* at       = ad_revcumsum(ad_where(uop_cmpeq(seen, zero), zero, uop_mul(g, skip)), dim);
    if (!before || !at)
        return;
    before = uop_div(before, ad_where(is_zero, ad_k(a, 1.0f), a));
    gm_accum(m, a, ad_where(first, at, ad_where(uop_cmpeq(seen, zero), before, zero)));
}

/** d(logcumsumexp): e^x_i * revcum(g*e^-out). */
static void vjp_logcumsumexp(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    CumsumParams* cp = (CumsumParams*)nd->params;
    Tensor* r        = ad_revcumsum(uop_mul(g, uop_exp(uop_neg(nd->output))), cp ? cp->dim : 0);
    if (r)
        gm_accum(m, a, uop_mul(uop_exp(a), r));
}

/**
 * Sum the @p reps copies of each element along one axis, tiled as whole blocks or interleaved.
 * @param g (Tensor*) tensor whose axis `dim` has extent reps * n
 * @param dim (int)
 * @param reps (int)
 * @param interleaved (bool) copies of an element are adjacent
 * @return (Tensor*) tensor whose axis `dim` has extent n
 */
static Tensor* ad_fold_copies(Tensor* g, int dim, int reps, bool interleaved) {
    if (!g || reps <= 1)
        return g;
    int out[CML_MAX_NDIM], outer = 1, inner = 1, n = g->shape[dim] / reps,
                           axis = interleaved ? 2 : 1;
    for (int i = 0; i < g->ndim; i++) {
        out[i] = i == dim ? n : g->shape[i];
        outer *= i < dim ? g->shape[i] : 1;
        inner *= i > dim ? g->shape[i] : 1;
    }
    int split[4] = {outer, interleaved ? n : reps, interleaved ? reps : n, inner};
    Tensor* s    = ad_sum(ad_reshape(g, split, 4), &axis, 1, false);
    return ad_reshape(s, out, g->ndim);
}

/** d(tile): fold the repeated copies back together. */
static void vjp_tile(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    TileParams* tp = (TileParams*)nd->params;
    if (!tp || !tp->repeats || a->ndim != nd->output->ndim)
        return;
    for (int d = 0; d < a->ndim; d++)
        g = ad_fold_copies(g, d, tp->repeats[d], false);
    gm_accum(m, a, g);
}

/** d(repeat_interleave): sum the reps copies along the repeated axis. */
static void vjp_repeat_interleave(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    RepeatInterleaveParams* rp = (RepeatInterleaveParams*)nd->params;
    int dim                    = rp ? rp->dim : 0;
    dim += dim < 0 ? a->ndim : 0;
    gm_accum(m, a, ad_fold_copies(g, dim, rp ? rp->repeats : 1, true));
}

/**
 * Place the last axis of `g` on the (dim1, dim2) diagonal of zeros shaped like `a`.
 * @param g (Tensor*)
 * @param a (Tensor*)
 * @param off (int)
 * @param dim1 (int)
 * @param dim2 (int)
 * @return (Tensor*)
 */
static Tensor* ad_embed_diagonal(Tensor* g, Tensor* a, int off, int dim1, int dim2) {
    int n = a->ndim, rows = a->shape[dim1], cols = a->shape[dim2], k = g->shape[n - 2];
    int lead = off < 0 ? -off : 0, shift = off > 0 ? off : 0;
    if (n > 15)
        return NULL;
    if (k == 0)
        return ad_k(a, 0.0f);
    int pw[32] = {0}, sh[16], inv[16], at = 0;
    pw[2 * (n - 2)]     = lead;
    pw[2 * (n - 2) + 1] = rows - lead - k;
    Tensor* v           = uop_pad(g, pw, n - 1, 0.0f);
    int big             = (rows > cols ? rows : cols) + lead + shift;
    int st[2] = {shift, lead}, en[2] = {shift + rows, lead + cols};
    Tensor* eye = uop_shrink(uop_eye_op(big, DTYPE_FLOAT32, a->device), st, en, 2);
    for (int d = 0; d < n; d++)
        if (d != dim1 && d != dim2) {
            inv[d]   = at;
            sh[at++] = a->shape[d];
        }
    inv[dim1] = n - 2;
    inv[dim2] = n - 1;
    sh[n - 2] = rows;
    sh[n - 1] = 1;
    v         = v ? ad_reshape(v, sh, n) : NULL;
    sh[n - 1] = cols;
    v         = v ? ad_expand(v, sh, n) : NULL;
    v         = v && eye ? ad_where(ad_expand(eye, sh, n), v, ad_k(v, 0.0f)) : NULL;
    return v ? ad_permute(v, inv, n) : NULL;
}

/** d(diag): diag and diagonal are each other's gradient. */
static void vjp_diag(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    DiagParams* dp = (DiagParams*)nd->params;
    int off        = dp ? dp->offset : 0;
    if (a->ndim == 1)
        gm_accum(m, a, uop_diagonal(g, off, 0, 1));
    else
        gm_accum(m, a, ad_embed_diagonal(g, a, off, 0, 1));
}

/** d(diagonal): the gradient goes back onto the diagonal it was read from. */
static void vjp_diagonal(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    DiagParams* dp = (DiagParams*)nd->params;
    if (dp)
        gm_accum(m, a, ad_embed_diagonal(g, a, dp->offset, dp->dim1, dp->dim2));
}

/** d(lerp): a + t*(b-a); grads to a, b and the weight t. */
static void vjp_lerp(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    Tensor* t = (nd->num_inputs >= 3) ? nd->inputs[2] : NULL;
    if (t) {
        gm_accum(m, a, unbroadcast(uop_mul(g, uop_sub(ad_k(g, 1.0f), t)), a->shape, a->ndim));
        if (b)
            gm_accum(m, b, unbroadcast(uop_mul(g, t), b->shape, b->ndim));
        if (b)
            gm_accum(m, t, unbroadcast(uop_mul(g, uop_sub(b, a)), t->shape, t->ndim));
    }
}

/**
 * Backward rule for reflect or replicate padding: add each padded value to the element it copied.
 * @param g (Tensor*)
 * @param mode (PadMode)
 * @param before (int)
 * @param size (int) input extent along the axis
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* ad_unpad_copies(Tensor* g, PadMode mode, int before, int size, int dim) {
    int n    = g->shape[dim], sh[16];
    int* src = cml_malloc((size_t)n * sizeof(int));
    if (!src)
        return NULL;
    for (int i = 0; i < n; i++)
        src[i] = cml_pad_source_index(mode, i - before, size);
    Tensor* idx = uop_const(src, (size_t)n * sizeof(int), &n, 1, DTYPE_INT32, g->device);
    cml_free(src);
    for (int d = 0; d < g->ndim; d++)
        sh[d] = d == dim ? n : 1;
    idx = idx ? ad_reshape(idx, sh, g->ndim) : NULL;
    idx = idx ? ad_expand(idx, g->shape, g->ndim) : NULL;
    return idx ? uop_scatter_add(idx, g, dim, size) : NULL;
}

/** d(pad): dX = the interior of g, plus the padded copies when reflecting or replicating. */
static void vjp_pad(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    PadParams* pp = (PadParams*)nd->params;
    if (!pp || !pp->pad_widths || a->ndim > 16)
        return;
    if (pp->mode == PAD_CONSTANT) {
        int back[32];
        for (int d = 0; d < 2 * a->ndim; d++)
            back[d] = -pp->pad_widths[d];
        gm_accum(m, a, uop_pad(g, back, a->ndim, 0.0f));
        return;
    }
    Tensor* v = g;
    for (int d = 0; d < a->ndim && v; d++)
        if (pp->pad_widths[2 * d] || pp->pad_widths[2 * d + 1])
            v = ad_unpad_copies(v, pp->mode, pp->pad_widths[2 * d], a->shape[d], d);
    if (v)
        gm_accum(m, a, v);
}

/** d(shrink): dX = pad(g) back to full. */
static void vjp_shrink(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    ShrinkParams* sp = (ShrinkParams*)nd->params;
    if (sp && sp->starts && sp->ends) {
        int pw[32];
        for (int d = 0; d < a->ndim; d++) {
            pw[2 * d]     = sp->starts[d];
            pw[2 * d + 1] = a->shape[d] - sp->ends[d];
        }
        gm_accum_padded(m, a, g, pw);
    }
}

/** d(hard_sigmoid): slope 1/6 on (-3, 3), else 0. */
static void vjp_hard_sigmoid(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a,
             uop_mul(uop_mul(g, ad_k(a, 1.0f / 6.0f)),
                     uop_mul(uop_cmpgt(a, ad_k(a, -3.0f)), uop_cmplt(a, ad_k(a, 3.0f)))));
}

/** d(hard_tanh): 1 on (-1, 1), else 0. */
static void vjp_hard_tanh(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_mul(uop_cmpgt(a, ad_k(a, -1.0f)), uop_cmplt(a, ad_k(a, 1.0f)))));
}

/** d(relu6): 1 on (0, 6), else 0. */
static void vjp_relu6(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_mul(uop_cmpgt(a, ad_k(a, 0.0f)), uop_cmplt(a, ad_k(a, 6.0f)))));
}

/** d(quick_gelu): x*s(1.702x) derivative s + 1.702*x*s*(1-s). */
static void vjp_quick_gelu(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    Tensor* sg = uop_sigmoid(uop_mul(a, ad_k(a, 1.702f)));
    Tensor* d =
        uop_add(sg, uop_mul(uop_mul(ad_k(a, 1.702f), a), uop_mul(sg, uop_sub(ad_k(a, 1.0f), sg))));
    gm_accum(m, a, uop_mul(g, d));
}

/** d(leaky_relu): 1 if x>0, else slope. */
static void vjp_leaky_relu(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    ClampParams* cp = (ClampParams*)nd->params;
    float slope     = cp ? cp->min_val : 0.01f;
    Tensor* pos     = uop_cmpgt(a, ad_k(a, 0.0f));
    Tensor* neg     = uop_sub(ad_k(a, 1.0f), pos);
    Tensor* d       = uop_add(pos, uop_mul(neg, ad_k(a, slope)));
    gm_accum(m, a, uop_mul(g, d));
}

/** d(a/b): da = g/b, db = -g*out/b (kept for double-backward subgraphs). */
static void vjp_div(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    gm_accum(m, a, unbroadcast(uop_div(g, b), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_neg(uop_div(uop_mul(g, nd->output), b)), b->shape, b->ndim));
}

/** d(relu): grad passes where x > 0. */
static void vjp_relu(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, uop_mul(g, uop_cmpgt(a, ad_k(a, 0.0f))));
}

/** d(minimum): grad to whichever operand is the smaller. */
static void vjp_minimum(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    gm_accum(m, a, unbroadcast(uop_mul(g, uop_cmple(a, b)), a->shape, a->ndim));
    gm_accum(m, b, unbroadcast(uop_mul(g, uop_cmpgt(a, b)), b->shape, b->ndim));
}

/** d(triu/tril): masked entries contributed nothing. */
static void vjp_tri(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    TriParams* tp = (TriParams*)nd->params;
    int k         = tp ? tp->diagonal : 0;
    gm_accum(m, a, nd->type == UOP_TRIU ? uop_triu(g, k) : uop_tril(g, k));
}

/** d(sum): broadcast the gradient back to the reduced input's shape. */
static void vjp_sum(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    gm_accum(m, a, ad_reduced_to_input(nd, g, a));
}

/** d(permute): apply the inverse permutation to the gradient. */
static void vjp_permute(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    PermuteParams* pp = (PermuteParams*)nd->params;
    int inv[16];
    if (pp && pp->perm) {
        for (int d = 0; d < pp->num_dims; d++)
            inv[pp->perm[d]] = d;
        gm_accum(m, a, ad_permute(g, inv, pp->num_dims));
    }
}

/** d(expand): sum the broadcast copies back to the input shape. */
static void vjp_expand(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)nd;
    (void)b;
    gm_accum(m, a, unbroadcast(g, a->shape, a->ndim));
}

/** d(unfold): dX = fold(g), scattering windows back. */
static void vjp_unfold(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    UnfoldParams* up = (UnfoldParams*)nd->params;
    if (up)
        gm_accum(m, a, uop_fold(g, up->kernel_size, up->stride, a->shape[a->ndim - 1]));
}

/** d(fold): dX = unfold(g), the adjoint. */
static void vjp_fold(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    FoldParams* fp = (FoldParams*)nd->params;
    if (fp)
        gm_accum(m, a, uop_unfold(g, fp->kernel_size, fp->stride));
}

/** d(im2col): dX = col2im(g), scattering windows back. */
static void vjp_im2col(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Im2colParams* ip = (Im2colParams*)nd->params;
    if (ip && a->ndim == 4) {
        Col2imParams cp = {ip->kh, ip->kw, ip->sh,      ip->sw,      ip->ph,     ip->pw,
                           ip->dh, ip->dw, a->shape[1], a->shape[2], a->shape[3]};
        gm_accum(m, a, uop_col2im(g, &cp));
    }
}

/** d(col2im): dX = im2col(g), the adjoint. */
static void vjp_col2im(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Col2imParams* cp = (Col2imParams*)nd->params;
    if (cp) {
        Im2colParams ip = {cp->kh, cp->kw, cp->sh, cp->sw, cp->ph, cp->pw, cp->dh, cp->dw};
        gm_accum(m, a, uop_im2col(g, &ip));
    }
}

/** d(gather): dInput = scatter_add(idx, g); index carries no gradient. */
static void vjp_gather(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    GatherParams* gp = (GatherParams*)nd->params;
    int dim          = gp ? gp->dim : -1;
    if (dim < 0)
        dim += a->ndim;
    if (dim >= 0 && dim < a->ndim && a->ndim <= 16 && nd->num_inputs > 1) {
        Tensor* idx = nd->inputs[1];
        int sh[16];
        size_t outer = 1;
        for (int d = 0; d < a->ndim; d++)
            sh[d] = a->shape[d];
        for (int d = 0; d < dim; d++)
            outer *= (size_t)a->shape[d];
        sh[dim] = outer == 1 ? (int)idx->numel : 1;
        gm_accum(m, a, uop_scatter_add(idx, ad_reshape(g, sh, a->ndim), dim, a->shape[dim]));
    }
}

/** d(stack): each input is slice t along the stack dim. */
static void vjp_stack(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a;
    (void)b;
    Tensor* out     = nd->output;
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
        Tensor* sl = uop_shrink(g, st, en, out->ndim);
        gm_accum(m, inp, ad_reshape(sl, inp->shape, inp->ndim));
    }
}

/** d(cat): each input is a contiguous span of the gradient. */
static void vjp_cat(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a;
    (void)b;
    Tensor* out   = nd->output;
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
        gm_accum(m, inp, uop_shrink(g, st, en, out->ndim));
        off += sz;
    }
}

/** d(slice): scatter the gradient back to the sliced positions. */
static void vjp_slice(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    SliceParams* sp = (SliceParams*)nd->params;
    int ndim        = a->ndim;
    if (!sp || !sp->start || !sp->end || ndim > 16)
        return;
    Tensor* dx = g;
    int pw[32];
    for (int d = 0; d < ndim && dx; d++) {
        int L = a->shape[d];
        int s = sp->start[d];
        if (s < 0)
            s += L;
        s     = s < 0 ? 0 : (s > L ? L : s);
        int k = sp->step ? sp->step[d] : 1;
        dx    = uop_dilate_axis(dx, d, k);
        if (!dx)
            break;
        pw[2 * d]     = s;
        pw[2 * d + 1] = L - s - dx->shape[d];
    }
    if (dx)
        gm_accum_padded(m, a, dx, pw);
}

/** d(prod): the product of the other elements, exact when some elements are zero. */
static void vjp_prod(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    ReduceParams* rp = (ReduceParams*)nd->params;
    Tensor* zero     = ad_k(a, 0.0f);
    Tensor* is_zero  = uop_cast(uop_cmpeq(a, zero), DTYPE_FLOAT32);
    Tensor* safe     = ad_where(is_zero, ad_k(a, 1.0f), a);
    Tensor* prod     = ad_reduced_to_input(nd, uop_prod(safe, rp), a);
    Tensor* zeros    = ad_reduced_to_input(nd, uop_sum(is_zero, rp), a);
    Tensor* gb       = ad_reduced_to_input(nd, g, a);
    if (prod && zeros && gb)
        gm_accum(m, a, ad_where(uop_cmpne(zeros, is_zero), zero, uop_mul(gb, uop_div(prod, safe))));
}

/** d(mean): the gradient spread evenly over the averaged elements. */
static void vjp_mean(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* gb = ad_reduced_to_input(nd, g, a);
    if (gb && a->numel > 0)
        gm_accum(m, a, uop_mul(gb, ad_k(a, (float)nd->output->numel / (float)a->numel)));
}

/** d(var) = 2(x - mean)/n; d(std) = (x - mean)/(n std), 0 where std is 0 (population). */
static void vjp_spread(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    if (a->numel == 0)
        return;
    bool std  = nd->type == UOP_STD;
    float n   = (float)a->numel / (float)nd->output->numel;
    Tensor* w = uop_mul(g, ad_k(g, (std ? 1.0f : 2.0f) / n));
    if (std) {
        Tensor* flat = uop_cmpeq(nd->output, ad_k(nd->output, 0.0f));
        w            = uop_div(w, ad_where(flat, ad_k(nd->output, INFINITY), nd->output));
    }
    w         = ad_reduced_to_input(nd, w, a);
    Tensor* c = ad_reduced_to_input(nd, uop_mean(a, (ReduceParams*)nd->params), a);
    if (w && c)
        gm_accum(m, a, uop_mul(w, uop_sub(a, c)));
}

/** d(logsumexp): softmax(x) = e^(x - out). */
static void vjp_logsumexp(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* ob = ad_reduced_to_input(nd, nd->output, a);
    Tensor* gb = ad_reduced_to_input(nd, g, a);
    if (ob && gb)
        gm_accum(m, a, uop_mul(gb, uop_exp(uop_sub(a, ob))));
}

/**
 * Element-wise gather: @p t read at idx's own coordinates with the index value along @p dim.
 * @param t (Tensor*)
 * @param idx (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* ad_take_along(Tensor* t, Tensor* idx, int dim) {
    int64_t* base = cml_malloc((idx->numel ? idx->numel : 1) * sizeof(int64_t));
    if (!base || idx->numel == 0 || idx->numel > INT_MAX || t->numel > INT_MAX) {
        cml_free(base);
        return NULL;
    }
    int last = t->ndim - 1, n = idx->shape[last];
    int64_t along = 1;
    for (int d = last; d > dim; d--)
        along *= t->shape[d];
    for (size_t i = 0; i < idx->numel; i += (size_t)n) {
        size_t rem     = i / (size_t)n;
        int64_t stride = t->shape[last], row = 0;
        for (int d = last - 1; d >= 0; d--) {
            if (d != dim)
                row += (int64_t)(rem % (size_t)idx->shape[d]) * stride;
            rem /= (size_t)idx->shape[d];
            stride *= t->shape[d];
        }
        for (int c = 0; c < n; c++)
            base[i + (size_t)c] = row + (dim == last ? 0 : c);
    }
    int flat_t = (int)t->numel, flat_i = (int)idx->numel;
    Tensor* off = uop_const(base, idx->numel * sizeof(int64_t), &flat_i, 1, DTYPE_INT64, t->device);
    Tensor* step = uop_const(&along, sizeof(along), (int[]){1}, 1, DTYPE_INT64, t->device);
    cml_free(base);
    Tensor* at = ad_reshape(idx, &flat_i, 1);
    at         = at && step ? uop_mul(uop_cast(at, DTYPE_INT64), step) : NULL;
    at         = at && off ? uop_add(at, off) : NULL;
    Tensor* v  = at ? uop_gather(ad_reshape(t, &flat_t, 1), at, 0) : NULL;
    return v ? ad_reshape(v, idx->shape, idx->ndim) : NULL;
}

/** d(scatter): dst keeps unwritten positions, src picks up written ones. */
static void vjp_scatter(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    if (nd->num_inputs >= 3) {
        Tensor* idx       = nd->inputs[1];
        Tensor* src       = nd->inputs[2];
        ScatterParams* sp = (ScatterParams*)nd->params;
        int dim           = sp ? sp->dim : 0;
        if (dim < 0)
            dim += a->ndim;
        if (idx && src && a->ndim <= 16) {
            int pw[32] = {0};
            for (int d = 0; d < a->ndim; d++)
                pw[2 * d + 1] = src->shape[d] - idx->shape[d];
            gm_accum(m, src, uop_pad(ad_take_along(g, idx, dim), pw, a->ndim, 0.0f));
            gm_accum(m, a, uop_scatter(g, dim, idx, ad_k(src, 0.0f)));
        }
    }
}

/** d(cummax/cummin): each g_j flows to the latest i <= j where x_i set the running extremum.
 */
static void vjp_cummax_min(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    CumsumParams* cp = (CumsumParams*)nd->params;
    int dim          = cp ? cp->dim : 0;
    if (dim < 0)
        dim += a->ndim;
    if (dim < 0 || dim >= a->ndim)
        return;
    Tensor* mask = uop_cmpeq(a, nd->output);
    Tensor* seg  = mask ? uop_cumsum(mask, dim) : NULL;
    Tensor* sums = seg ? uop_scatter_add(seg, g, dim, a->shape[dim] + 1) : NULL;
    Tensor* s    = sums ? ad_take_along(sums, seg, dim) : NULL;
    if (s)
        gm_accum(m, a, uop_mul(mask, s));
}

/** d(sort): route each gradient back through the recomputed permutation. */
static void vjp_sort(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    SortParams* sp = (SortParams*)nd->params;
    int dim        = sp ? sp->dim : 0;
    if (dim < 0)
        dim += a->ndim;
    if (dim >= 0 && dim < a->ndim) {
        Tensor* perm = uop_argsort(a, dim, sp ? sp->descending : false);
        if (perm)
            gm_accum(m, a, uop_scatter_add(perm, g, dim, a->shape[dim]));
    }
}

/** d(topk): scatter the k winners' gradients back to their positions. */
static void vjp_topk(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    TopkParams* tp = (TopkParams*)nd->params;
    if (!tp)
        return;
    if (tp->indices) {
        vjp_zero(m, nd, g, a, NULL);
        return;
    }
    Tensor* idx = NULL;
    if (uop_topk(a, tp->k, tp->dim, tp->largest, &idx) && idx)
        gm_accum(m, a, uop_scatter_add(idx, g, tp->dim, a->shape[tp->dim]));
}

/** d(scatter_add): out[index[i]] += src[i]; index carries no gradient. */
static void vjp_scatter_add(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a;
    (void)b;
    if (nd->num_inputs >= 2) {
        Tensor* idx          = nd->inputs[0];
        Tensor* src          = nd->inputs[1];
        ScatterAddParams* sp = (ScatterAddParams*)nd->params;
        int dim              = sp ? sp->dim : 0;
        if (dim < 0 && src)
            dim += src->ndim;
        if (!idx || !src || src->ndim > 16)
            return;
        int sh[16];
        size_t outer = 1;
        for (int d = 0; d < src->ndim; d++)
            sh[d] = d <= dim || idx->numel == src->numel ? src->shape[d] : 1;
        for (int d = 0; d < dim; d++)
            outer *= (size_t)src->shape[d];
        if (outer == 1 && idx->ndim == 1 && idx->numel != src->numel) {
            gm_accum(m, src, ad_reshape(uop_gather(g, idx, dim), src->shape, src->ndim));
            return;
        }
        Tensor* at = ad_expand(ad_reshape(idx, sh, src->ndim), src->shape, src->ndim);
        gm_accum(m, src, ad_take_along(g, at, dim));
    }
}

/** d(masked_select): scatter selected gradients back via cumsum positions. */
static void vjp_masked_select(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    if (nd->num_inputs >= 2 && b) {
        int flat[1] = {(int)a->numel};
        Tensor* bf  = ad_reshape(b, flat, 1);
        Tensor* pos = uop_sub(uop_cumsum(bf, 0), ad_k(bf, 1.0f));
        pos         = uop_max(pos, ad_k(bf, 0.0f));
        Tensor* gg  = uop_gather(g, pos, 0);
        if (gg)
            gm_accum(m, a, ad_reshape(uop_mul(gg, bf), a->shape, a->ndim));
    }
}

/** d(pow): da = g*b*a^(b-1), 0 where b=0; db = g*out*ln(a), 0 where a=0 and b>=0. */
static void vjp_pow(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    bool wants_b = gm_wants(m, b);
    if (gm_wants(m, a)) {
        Tensor* da = uop_mul(g, b);
        if (!wants_b && ad_is_fill(b, 2.0f)) {
            da = uop_mul(da, a);
        } else {
            da = uop_mul(da, uop_pow(a, uop_sub(b, ad_k(b, 1.0f))));
            da = ad_where(uop_cmpeq(b, ad_k(b, 0.0f)), ad_k(g, 0.0f), da);
        }
        gm_accum(m, a, unbroadcast(da, a->shape, a->ndim));
    }
    if (wants_b) {
        Tensor* db   = uop_mul(uop_mul(g, nd->output), uop_log(a));
        Tensor* flat = uop_mul(uop_cmpeq(a, ad_k(a, 0.0f)), uop_cmpge(b, ad_k(b, 0.0f)));
        db           = ad_where(flat, ad_k(g, 0.0f), db);
        gm_accum(m, b, unbroadcast(db, b->shape, b->ndim));
    }
}

/** d(where): inputs [cond,a,b]; gradient flows only to a and b. */
static void vjp_where(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)a;
    (void)b;
    Tensor* cond = nd->inputs[0];
    Tensor *ta = nd->inputs[1], *tb = nd->inputs[2];
    Tensor* zero = ad_k(g, 0.0f);
    gm_accum(m, ta, unbroadcast(ad_where(cond, g, zero), ta->shape, ta->ndim));
    gm_accum(m, tb, unbroadcast(ad_where(cond, zero, g), tb->shape, tb->ndim));
}

/** d(max_reduce): gradient split evenly between tied maxima. */
static void vjp_max_reduce(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b) {
    (void)b;
    Tensor* packed = !m->differentiable && a->dtype == DTYPE_FLOAT32 && cml_ir_targets_cpu()
                         ? uop_max_reduce_bwd(g, a, nd->output, (ReduceParams*)nd->params)
                         : NULL;
    if (packed) {
        gm_accum(m, a, packed);
        return;
    }
    Tensor* ge = ad_reduced_to_input(nd, g, a);
    Tensor* oe = ad_reduced_to_input(nd, nd->output, a);
    if (!ge || !oe)
        return;
    Tensor* hit  = uop_cast(uop_cmpge(a, oe), DTYPE_FLOAT32);
    Tensor* hits = ad_reduced_to_input(nd, uop_sum(hit, (ReduceParams*)nd->params), a);
    if (hits)
        gm_accum(m, a, uop_mul(ge, uop_div(hit, hits)));
}

typedef struct {
    CMLPatternNode* pattern;
    CMLVjpFn fn;
} CMLGradRule;

static CMLGradRule g_grad_rules[UOP_COUNT];
static int g_grad_rule_count = 0;
static int g_grad_by_op[UOP_COUNT];
static pthread_once_t g_grad_pm_once = PTHREAD_ONCE_INIT;

/**
 * Register one gradient rewrite rule (op pattern -> VJP emitter).
 * @param op UOpType forward op the rule matches
 * @param fn CMLVjpFn emitter for the op's input gradients
 * @return void
 */
static void grad_rule_register(UOpType op, CMLVjpFn fn) {
    g_grad_by_op[op]                        = g_grad_rule_count;
    g_grad_rules[g_grad_rule_count].pattern = cml_pattern_op_any(op);
    g_grad_rules[g_grad_rule_count].fn      = fn;
    g_grad_rule_count++;
}

/**
 * Build pm_gradient once: the registry of op-pattern -> VJP rules.
 * @return void
 */
static void grad_pm_build_once(void) {
    for (int i = 0; i < UOP_COUNT; i++)
        g_grad_by_op[i] = -1;
    grad_rule_register(UOP_ADD, vjp_add);
    grad_rule_register(UOP_SUB, vjp_sub);
    grad_rule_register(UOP_MUL, vjp_mul);
    grad_rule_register(UOP_MAX, vjp_max);
    grad_rule_register(UOP_NEG, vjp_neg);
    grad_rule_register(UOP_MATMUL, vjp_matmul);
    grad_rule_register(UOP_EXP, vjp_exp);
    grad_rule_register(UOP_LOG, vjp_log);
    grad_rule_register(UOP_SQRT, vjp_sqrt);
    grad_rule_register(UOP_RECIP, vjp_recip);
    grad_rule_register(UOP_ABS, vjp_abs);
    grad_rule_register(UOP_SIN, vjp_sin);
    grad_rule_register(UOP_COS, vjp_cos);
    grad_rule_register(UOP_ASIN, vjp_asin);
    grad_rule_register(UOP_ACOS, vjp_acos);
    grad_rule_register(UOP_ATAN, vjp_atan);
    grad_rule_register(UOP_ASINH, vjp_asinh);
    grad_rule_register(UOP_ACOSH, vjp_acosh);
    grad_rule_register(UOP_ATANH, vjp_atanh);
    grad_rule_register(UOP_ERF, vjp_erf);
    grad_rule_register(UOP_ERFC, vjp_erfc);
    grad_rule_register(UOP_CAST, vjp_cast);
    grad_rule_register(UOP_SINH, vjp_sinh);
    grad_rule_register(UOP_COSH, vjp_cosh);
    grad_rule_register(UOP_LOG2, vjp_log2);
    grad_rule_register(UOP_LOG10, vjp_log10);
    grad_rule_register(UOP_EXP2, vjp_exp2);
    grad_rule_register(UOP_SIGMOID, vjp_sigmoid);
    grad_rule_register(UOP_TANH, vjp_tanh);
    grad_rule_register(UOP_RSQRT, vjp_rsqrt);
    grad_rule_register(UOP_SQUARE, vjp_square);
    grad_rule_register(UOP_TAN, vjp_tan);
    grad_rule_register(UOP_SOFTPLUS, vjp_softplus);
    grad_rule_register(UOP_MISH, vjp_mish);
    grad_rule_register(UOP_SOFTSIGN, vjp_softsign);
    grad_rule_register(UOP_LOGSIGMOID, vjp_logsigmoid);
    grad_rule_register(UOP_FLOOR, vjp_zero);
    grad_rule_register(UOP_CEIL, vjp_zero);
    grad_rule_register(UOP_ROUND, vjp_zero);
    grad_rule_register(UOP_SIGN, vjp_zero);
    grad_rule_register(UOP_TRUNC, vjp_zero);
    grad_rule_register(UOP_ROLL, vjp_roll);
    grad_rule_register(UOP_FLIP, vjp_flip);
    grad_rule_register(UOP_FLATTEN, vjp_reshape_like);
    grad_rule_register(UOP_UNFLATTEN, vjp_reshape_like);
    grad_rule_register(UOP_MASKED_FILL, vjp_masked_fill);
    grad_rule_register(UOP_TRACE, vjp_trace);
    grad_rule_register(UOP_CUMSUM, vjp_cumsum);
    grad_rule_register(UOP_CUMPROD, vjp_cumprod);
    grad_rule_register(UOP_LOGCUMSUMEXP, vjp_logcumsumexp);
    grad_rule_register(UOP_CUMMAX, vjp_cummax_min);
    grad_rule_register(UOP_CUMMIN, vjp_cummax_min);
    grad_rule_register(UOP_TILE, vjp_tile);
    grad_rule_register(UOP_REPEAT_INTERLEAVE, vjp_repeat_interleave);
    grad_rule_register(UOP_DIAG, vjp_diag);
    grad_rule_register(UOP_DIAGONAL, vjp_diagonal);
    grad_rule_register(UOP_LERP, vjp_lerp);
    grad_rule_register(UOP_PAD, vjp_pad);
    grad_rule_register(UOP_SHRINK, vjp_shrink);
    grad_rule_register(UOP_HARD_SIGMOID, vjp_hard_sigmoid);
    grad_rule_register(UOP_HARD_TANH, vjp_hard_tanh);
    grad_rule_register(UOP_RELU6, vjp_relu6);
    grad_rule_register(UOP_QUICK_GELU, vjp_quick_gelu);
    grad_rule_register(UOP_LEAKY_RELU, vjp_leaky_relu);
    grad_rule_register(UOP_DIV, vjp_div);
    grad_rule_register(UOP_RELU, vjp_relu);
    grad_rule_register(UOP_MINIMUM, vjp_minimum);
    grad_rule_register(UOP_TRIU, vjp_tri);
    grad_rule_register(UOP_TRIL, vjp_tri);
    grad_rule_register(UOP_SUM, vjp_sum);
    grad_rule_register(UOP_RESHAPE, vjp_reshape_like);
    grad_rule_register(UOP_PERMUTE, vjp_permute);
    grad_rule_register(UOP_EXPAND, vjp_expand);
    grad_rule_register(UOP_UNFOLD, vjp_unfold);
    grad_rule_register(UOP_FOLD, vjp_fold);
    grad_rule_register(UOP_CONV3D, vjp_conv3d);
    grad_rule_register(UOP_CONV_TRANSPOSE2D, vjp_conv_transpose2d);
    grad_rule_register(UOP_CONV_TRANSPOSE3D, vjp_conv_transpose3d);
    grad_rule_register(UOP_IM2COL, vjp_im2col);
    grad_rule_register(UOP_COL2IM, vjp_col2im);
    grad_rule_register(UOP_GATHER, vjp_gather);
    grad_rule_register(UOP_STACK, vjp_stack);
    grad_rule_register(UOP_CAT, vjp_cat);
    grad_rule_register(UOP_SLICE, vjp_slice);
    grad_rule_register(UOP_PROD, vjp_prod);
    grad_rule_register(UOP_LOGSUMEXP, vjp_logsumexp);
    grad_rule_register(UOP_MEAN, vjp_mean);
    grad_rule_register(UOP_VAR, vjp_spread);
    grad_rule_register(UOP_STD, vjp_spread);
    grad_rule_register(UOP_SCATTER, vjp_scatter);
    grad_rule_register(UOP_SORT, vjp_sort);
    grad_rule_register(UOP_TOPK, vjp_topk);
    grad_rule_register(UOP_SCATTER_ADD, vjp_scatter_add);
    grad_rule_register(UOP_MASKED_SELECT, vjp_masked_select);
    grad_rule_register(UOP_POW, vjp_pow);
    grad_rule_register(UOP_WHERE, vjp_where);
    grad_rule_register(UOP_MAX_REDUCE, vjp_max_reduce);
}

/**
 * Build the gradient rule table exactly once across threads.
 * @return void
 */
static void grad_pm_build(void) { pthread_once(&g_grad_pm_once, grad_pm_build_once); }

/**
 * Find the VJP emitter whose gradient rule matches @p nd, or NULL.
 * @param ir CMLGraph_t graph the node lives in
 * @param nd struct IRNode* forward node to differentiate
 * @return CMLVjpFn matched emitter, or NULL when no rule applies
 */
static CMLVjpFn grad_pm_match(CMLGraph_t ir, struct IRNode* nd) {
    if ((int)nd->type < 0 || (int)nd->type >= UOP_COUNT)
        return NULL;
    int ri = g_grad_by_op[nd->type];
    if (ri < 0)
        return NULL;
    CMLMatchResult mr = {0};
    if (cml_pattern_match(ir, g_grad_rules[ri].pattern, nd, &mr))
        return g_grad_rules[ri].fn;
    return NULL;
}

/**
 * Split packed [B, S, H * D] attention operands into [B, H, S, D].
 * @param x (Tensor*)
 * @param heads (int)
 * @return (Tensor*)
 */
static Tensor* ad_split_heads(Tensor* x, int heads) {
    int split[4] = {x->shape[0], x->shape[1], heads, x->shape[2] / heads};
    return ad_permute(ad_reshape(x, split, 4), (int[]){0, 2, 1, 3}, 4);
}

/**
 * Pack a [B, H, S, D] gradient back into the [B, S, H * D] shape of its operand.
 * @param g (Tensor*)
 * @param like (const Tensor*)
 * @return (Tensor*)
 */
static Tensor* ad_merge_heads(Tensor* g, const Tensor* like) {
    return ad_reshape(ad_permute(g, (int[]){0, 2, 1, 3}, 4), like->shape, like->ndim);
}

/**
 * Row `row` of a stacked [2, C] tensor, reshaped like `like`.
 * @param pair (Tensor*)
 * @param row (int)
 * @param like (const Tensor*)
 * @return (Tensor*)
 */
static Tensor* ad_pair_row(Tensor* pair, int row, const Tensor* like) {
    if (!pair)
        return NULL;
    int from[2] = {row, 0}, to[2] = {row + 1, pair->shape[1]};
    return ad_reshape(uop_shrink(pair, from, to, 2), like->shape, like->ndim);
}

/**
 * Channel normalization gradients from ops that can be differentiated again.
 * @param m (GradMap*)
 * @param nd (struct IRNode*)
 * @param g (Tensor*)
 * @return (void)
 */
static void channel_norm_vjp_differentiable(GradMap* m, struct IRNode* nd, Tensor* g) {
    const ChannelNormUOpParams* p = nd->params;
    Tensor* x                     = nd->inputs[0];
    Tensor* weight                = nd->num_inputs > 3 ? nd->inputs[3] : NULL;
    int N = x->shape[0], C = x->shape[1], S = (int)(x->numel / ((size_t)N * (size_t)C));
    int runs[3] = {N, C, S}, channel[3] = {1, C, 1}, axes[2] = {0, 2};
    int grouped[3]  = {1, N * p->groups, p->groups ? C / p->groups * S : 0};
    int* view       = p->groups ? grouped : runs;
    ReduceParams rk = {axes, 2, true};
    Tensor* xv      = ad_reshape(x, view, 3);
    Tensor* xc      = uop_sub(xv, uop_mean(xv, &rk));
    Tensor* var     = uop_mean(uop_mul(xc, xc), &rk);
    Tensor* inv     = uop_rsqrt(uop_add(var, ad_k(var, p->eps)));
    Tensor* xhat    = uop_mul(xc, inv);
    Tensor* gr      = ad_reshape(g, runs, 3);
    Tensor* gw      = weight ? uop_mul(gr, ad_reshape(weight, channel, 3)) : gr;
    Tensor* gv      = ad_reshape(gw, view, 3);
    Tensor* along   = uop_mul(xhat, uop_mean(uop_mul(gv, xhat), &rk));
    Tensor* dx      = uop_mul(inv, uop_sub(uop_sub(gv, uop_mean(gv, &rk)), along));
    gm_accum(m, x, ad_reshape(dx, x->shape, x->ndim));
    if (weight) {
        Tensor* dw = ad_sum(uop_mul(gr, ad_reshape(xhat, runs, 3)), axes, 2, false);
        gm_accum(m, weight, ad_reshape(dw, weight->shape, weight->ndim));
        gm_accum(m, nd->inputs[4], ad_sum(gr, axes, 2, false));
    }
}

/**
 * Accumulate the gradients of a channel normalization's input, weight and bias.
 * @param m (GradMap*)
 * @param nd (struct IRNode*)
 * @param g (Tensor*)
 * @return (void)
 */
static void channel_norm_vjp(GradMap* m, struct IRNode* nd, Tensor* g) {
    const ChannelNormUOpParams* p = nd->params;
    if (p->part != CHANNEL_NORM_APPLY)
        return;
    if (m->differentiable) {
        channel_norm_vjp_differentiable(m, nd, g);
        return;
    }
    Tensor* x      = nd->inputs[0];
    Tensor* weight = nd->num_inputs > 3 ? nd->inputs[3] : NULL;
    Tensor* in[6]  = {g, x, nd->inputs[1], nd->inputs[2], NULL, weight};
    in[4]          = uop_channel_norm(CHANNEL_NORM_SUMS, in, 4, p->groups, p->eps);
    gm_accum(m, x, uop_channel_norm(CHANNEL_NORM_DX, in, weight ? 6 : 5, p->groups, p->eps));
    if (weight) {
        Tensor* totals = ad_sum(in[4], (int[]){1}, 1, false);
        gm_accum(m, nd->inputs[4], ad_pair_row(totals, 0, nd->inputs[4]));
        gm_accum(m, weight, ad_pair_row(totals, 1, weight));
    }
}

/**
 * Apply the backward rule of an op that has no entry in the VJP table.
 * @param m GradMap*
 * @param nd struct IRNode*
 * @param g Tensor*
 * @param a Tensor*
 * @param b Tensor*
 * @param differentiable_grads bool
 * @return int
 */
static int vjp_default(GradMap* m, struct IRNode* nd, Tensor* g, Tensor* a, Tensor* b,
                       bool differentiable_grads) {
    Tensor* out = nd->output;
    (void)out;
    (void)g;
    (void)a;
    (void)b;
    (void)differentiable_grads;
    switch (nd->type) {
    case UOP_SPMM: {
        SpMMParams* spp = (SpMMParams*)nd->params;
        if (spp && nd->num_inputs >= 5) {
            Tensor* vals = nd->inputs[1];
            Tensor* B    = nd->inputs[2];
            Tensor* rows = nd->inputs[3];
            Tensor* cols = nd->inputs[4];
            if (vals->numel == 0) {
                gm_accum(m, vals,
                         uop_fill_ex(vals->shape, vals->ndim, 0.0f, vals->dtype, vals->device));
                gm_accum(m, B, uop_fill_ex(B->shape, B->ndim, 0.0f, B->dtype, B->device));
                break;
            }
            Tensor* gr   = uop_gather(g, rows, 0);
            Tensor* bc   = uop_gather(B, cols, 0);
            Tensor* prod = (gr && bc) ? uop_mul(gr, bc) : NULL;
            if (prod)
                gm_accum(m, vals, uop_sum_dim(prod, 1, false));
            if (gr && vals->ndim == 1) {
                int vsh[2] = {vals->shape[0], 1};
                Tensor* vb = ad_expand(ad_reshape(vals, vsh, 2), gr->shape, 2);
                if (vb)
                    gm_accum(m, B, uop_scatter_add(cols, uop_mul(gr, vb), 0, spp->K));
            }
        }
        break;
    }
    case UOP_LINEAR: {
        Tensor* W = b;
        int Kf    = a->shape[a->ndim - 1];
        int Nf    = W->shape[0];
        int TR    = (int)(a->numel / (size_t)Kf);
        gm_accum(m, a, uop_matmul(g, W));
        int gf_s[2] = {TR, Nf}, xf_s[2] = {TR, Kf};
        Tensor* gf = g->ndim == 2 ? g : ad_reshape(g, gf_s, 2);
        Tensor* xf = a->ndim == 2 ? a : ad_reshape(a, xf_s, 2);
        gm_accum(m, W, uop_matmul(ad_transpose(gf, 2), xf));
        if (nd->num_inputs > 2 && nd->inputs[2]) {
            int d0[1] = {0};
            gm_accum(m, nd->inputs[2], ad_sum(gf, d0, 1, false));
        }
        break;
    }
    case UOP_CONV2D: {
        Conv2DParams* cp = (Conv2DParams*)nd->params;
        Tensor* w        = b;
        if (!cp || !a || !w || a->ndim != 4 || w->ndim != 4)
            break;
        int G    = cp->groups > 0 ? cp->groups : 1;
        int Cin  = a->shape[1];
        int Cout = w->shape[0];
        if (Cin % G != 0 || Cout % G != 0 || w->shape[1] != Cin / G)
            break;
        if (cml_conv_has_f32_kernel(a, w)) {
            conv_vjp(m, nd, &(ConvGeom){2, G, cp->stride, cp->padding, cp->dilation}, g, false);
            break;
        }

        if (nd->num_inputs > 2 && nd->inputs[2]) {
            int gp[4]    = {0, 2, 3, 1};
            int gmm_s[2] = {g->shape[0] * g->shape[2] * g->shape[3], Cout};
            int d0[1]    = {0};
            gm_accum(m, nd->inputs[2],
                     ad_sum(ad_reshape(ad_permute(g, gp, 4), gmm_s, 2), d0, 1, false));
        }
        if (G == 1) {
            Tensor *dx = NULL, *dw = NULL;
            conv2d_group_vjp(cp, a, w, g, out, &dx, &dw);
            if (dx)
                gm_accum(m, a, dx);
            if (dw)
                gm_accum(m, w, dw);
            break;
        }

        int N = a->shape[0], H = a->shape[2], Wd = a->shape[3];
        int Cin_g = Cin / G, Cout_g = Cout / G;
        int kh = w->shape[2], kw = w->shape[3];
        int OH = g->shape[2], OW = g->shape[3];
        Tensor** dxs = cml_calloc((size_t)G, sizeof(Tensor*));
        Tensor** dws = cml_calloc((size_t)G, sizeof(Tensor*));
        if (!dxs || !dws) {
            cml_free(dxs);
            cml_free(dws);
            break;
        }
        bool ok = true;
        for (int gi = 0; gi < G && ok; gi++) {
            int xs[4] = {0, gi * Cin_g, 0, 0}, xe[4] = {N, (gi + 1) * Cin_g, H, Wd};
            int ws[4] = {gi * Cout_g, 0, 0, 0}, we[4] = {(gi + 1) * Cout_g, Cin_g, kh, kw};
            int gs[4] = {0, gi * Cout_g, 0, 0}, ge[4] = {N, (gi + 1) * Cout_g, OH, OW};
            Tensor* xg = uop_shrink(a, xs, xe, 4);
            Tensor* wg = uop_shrink(w, ws, we, 4);
            Tensor* gg = uop_shrink(g, gs, ge, 4);
            if (!xg || !wg || !gg) {
                ok = false;
                break;
            }
            xg->requires_grad = a->requires_grad;
            wg->requires_grad = w->requires_grad;
            conv2d_group_vjp(cp, xg, wg, gg, gg, &dxs[gi], &dws[gi]);
            ok = (!a->requires_grad || dxs[gi]) && (!w->requires_grad || dws[gi]);
        }
        if (ok && a->requires_grad)
            gm_accum(m, a, uop_cat(dxs, G, 1));
        if (ok && w->requires_grad)
            gm_accum(m, w, uop_cat(dws, G, 0));
        cml_free(dxs);
        cml_free(dws);
        break;
    }
    case UOP_GRU_CELL: {
        Tensor* ih     = a;
        Tensor* hh     = b;
        Tensor* hidden = nd->num_inputs > 2 ? nd->inputs[2] : NULL;
        if (!ih || !hh || !hidden)
            break;
        int B = hidden->shape[0];
        int H = hidden->shape[1];
        if (differentiable_grads) {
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
            gm_accum(m, ih, uop_cat(dih_parts, 3, 1));
            gm_accum(m, hh, uop_cat(dhh_parts, 3, 1));
            gm_accum(m, hidden, dhd);
            break;
        }
        Tensor* packed = uop_gru_cell_bwd(g, ih, hh, hidden);
        if (!packed)
            break;
        int s_ih[2] = {0, 0}, e_ih[2] = {B, 3 * H};
        int s_hh[2] = {0, 3 * H}, e_hh[2] = {B, 6 * H};
        int s_hd[2] = {0, 6 * H}, e_hd[2] = {B, 7 * H};
        gm_accum(m, ih, uop_shrink(packed, s_ih, e_ih, 2));
        gm_accum(m, hh, uop_shrink(packed, s_hh, e_hh, 2));
        gm_accum(m, hidden, uop_shrink(packed, s_hd, e_hd, 2));
        break;
    }
    case UOP_LSTM_CELL: {
        Tensor* gates  = a;
        Tensor* c_prev = b;
        if (!gates || !c_prev)
            break;
        int B = c_prev->shape[0];
        int H = c_prev->shape[1];
        if (differentiable_grads) {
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
            gm_accum(m, gates, uop_cat(parts, 4, 1));
            gm_accum(m, c_prev, dc);
            break;
        }
        Tensor* packed = uop_lstm_cell_bwd(g, gates, c_prev);
        if (!packed)
            break;
        int s_g[2] = {0, 0}, e_g[2] = {B, 4 * H};
        int s_c[2] = {0, 4 * H}, e_c[2] = {B, 5 * H};
        gm_accum(m, gates, uop_shrink(packed, s_g, e_g, 2));
        gm_accum(m, c_prev, uop_shrink(packed, s_c, e_c, 2));
        break;
    }
    case UOP_RNN_CELL: {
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
        gm_accum(m, ih, da);
        gm_accum(m, hh, da);
        break;
    }
    case UOP_LAYERNORM: {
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
            int ld[1]       = {x->ndim - 1};
            ReduceParams rk = {ld, 1, true};
            Tensor* mean    = ad_expand(uop_mean(x, &rk), x->shape, x->ndim);
            Tensor* xc      = uop_sub(x, mean);
            Tensor* var     = uop_mean(uop_mul(xc, xc), &rk);
            Tensor* inv     = ad_expand(uop_rsqrt(uop_add(var, ad_k(var, eps))), x->shape, x->ndim);
            Tensor* xhat    = uop_mul(xc, inv);
            Tensor* dxhat   = gamma ? uop_mul(g, ad_expand(gamma, x->shape, x->ndim)) : g;
            Tensor* m1      = ad_expand(uop_mean(dxhat, &rk), x->shape, x->ndim);
            Tensor* m2      = ad_expand(uop_mean(uop_mul(dxhat, xhat), &rk), x->shape, x->ndim);
            Tensor* dx      = uop_mul(inv, uop_sub(uop_sub(dxhat, m1), uop_mul(xhat, m2)));
            gm_accum(m, x, dx);
            if (gamma && beta) {
                gm_accum(m, gamma, ad_sum_leading(uop_mul(g, xhat), x->ndim - 1));
                gm_accum(m, beta, ad_sum_leading(g, x->ndim - 1));
            }
            break;
        }

        Tensor* packed = uop_layernorm_bwd(g, x, gamma, eps);
        if (!packed)
            break;
        int sdx[1] = {0}, edx[1] = {rd * D};
        gm_accum(m, x, ad_reshape(uop_shrink(packed, sdx, edx, 1), x->shape, x->ndim));
        if (gamma && beta) {
            int sg[1] = {rd * D}, eg[1] = {rd * D + D};
            int sb[1] = {rd * D + D}, eb[1] = {rd * D + 2 * D};
            gm_accum(m, gamma, uop_shrink(packed, sg, eg, 1));
            gm_accum(m, beta, uop_shrink(packed, sb, eb, 1));
        }
        break;
    }
    case UOP_CHANNEL_NORM:
        channel_norm_vjp(m, nd, g);
        break;
    case UOP_RMSNORM: {
        Tensor* x      = a;
        Tensor* weight = (nd->num_inputs >= 2) ? nd->inputs[1] : NULL;
        if (!x || !weight)
            break;
        LayerNormUOpParams* lp = (LayerNormUOpParams*)nd->params;
        float eps              = lp ? lp->eps : 1e-5f;
        int D                  = x->shape[x->ndim - 1];
        int rd                 = (int)(x->numel / (size_t)D);

        if (differentiable_grads) {
            int ld[1]       = {x->ndim - 1};
            ReduceParams rk = {ld, 1, true};
            Tensor* ms      = uop_mean(uop_mul(x, x), &rk);
            Tensor* inv     = ad_expand(uop_rsqrt(uop_add(ms, ad_k(ms, eps))), x->shape, x->ndim);
            Tensor* xhat    = uop_mul(x, inv);
            Tensor* gw      = uop_mul(g, ad_expand(weight, x->shape, x->ndim));
            Tensor* m2      = ad_expand(uop_mean(uop_mul(gw, xhat), &rk), x->shape, x->ndim);
            Tensor* dx      = uop_mul(inv, uop_sub(gw, uop_mul(xhat, m2)));
            gm_accum(m, x, dx);
            gm_accum(m, weight, ad_sum_leading(uop_mul(g, xhat), x->ndim - 1));
            break;
        }

        Tensor* packed = uop_rmsnorm_bwd(g, x, weight, eps);
        if (!packed)
            break;
        int sdx[1] = {0}, edx[1] = {rd * D};
        gm_accum(m, x, ad_reshape(uop_shrink(packed, sdx, edx, 1), x->shape, x->ndim));
        int sw[1] = {rd * D}, ew[1] = {rd * D + D};
        gm_accum(m, weight, uop_shrink(packed, sw, ew, 1));
        break;
    }
    case UOP_SDPA: {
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
        int heads    = sp ? sp->packed_heads : 0;
        Tensor *q0 = q, *k0 = k, *v0 = v;
        if (heads) {
            q = ad_split_heads(q, heads);
            k = ad_split_heads(k, heads);
            v = ad_split_heads(v, heads);
            g = ad_split_heads(g, heads);
        }
        Tensor* kt = ad_permute(k, swap, 4);
        Tensor* qk = uop_matmul(q, kt);
        if (!qk)
            break;
        Tensor* sc = uop_mul(qk, ad_k(qk, scale));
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
        Tensor* dQ      = unbroadcast(uop_matmul(dscores, k), q->shape, q->ndim);
        Tensor* dK = unbroadcast(uop_matmul(ad_permute(dscores, swap, 4), q), k->shape, k->ndim);
        dV         = unbroadcast(dV, v->shape, v->ndim);
        gm_accum(m, q0, heads ? ad_merge_heads(dQ, q0) : dQ);
        gm_accum(m, k0, heads ? ad_merge_heads(dK, k0) : dK);
        gm_accum(m, v0, heads ? ad_merge_heads(dV, v0) : dV);
        if (bias)
            gm_accum(m, bias, unbroadcast(ds, bias->shape, bias->ndim));
        break;
    }
    case UOP_SOFTMAX: {
        if (!a)
            break;
        Tensor* dx;
        CumsumParams* p = nd->params;
        if (differentiable_grads || p) {
            int ld[1] = {p ? p->dim : out->ndim - 1};
            Tensor* s = ad_sum(uop_mul(g, out), ld, 1, true);
            dx        = uop_mul(out, uop_sub(g, ad_expand(s, out->shape, out->ndim)));
        } else {
            dx = uop_softmax_bwd(g, out);
        }
        if (dx)
            gm_accum(m, a, dx);
        break;
    }
    case UOP_LOG_SOFTMAX: {
        if (!a)
            break;
        Tensor* dx;
        if (differentiable_grads) {
            int ld[1]  = {out->ndim - 1};
            Tensor* sg = ad_sum(g, ld, 1, true);
            dx         = uop_sub(g, uop_mul(uop_exp(out), ad_expand(sg, out->shape, out->ndim)));
        } else {
            dx = uop_log_softmax_bwd(g, out);
        }
        if (dx)
            gm_accum(m, a, dx);
        break;
    }

    case UOP_FILL:
    case UOP_CONST:
    case UOP_CMPLT:
    case UOP_CMPGE:
    case UOP_CMPLE:
    case UOP_CMPGT:
    case UOP_CMPEQ:
    case UOP_CMPNE:
        break;

    case UOP_FUSED_ELEMENTWISE:
        break;
    default:
        break;
    }
    return 0;
}

/**
 * Report an op that dropped a needed gradient: error under CML_STRICT_GRAD, else warn once per op.
 * @param nd struct IRNode*
 * @return int
 */
static int report_dropped_grad(struct IRNode* nd) {
    static _Atomic unsigned char warned[UOP_COUNT];
    if (autodiff_strict_grad()) {
        LOG_ERROR("autograd: no gradient for op '%s' (CML_STRICT_GRAD=1)",
                  uop_type_to_string(nd->type));
        error_stack_push(CM_NOT_IMPLEMENTED,
                         "autograd: no gradient for this op under CML_STRICT_GRAD=1", __FILE__,
                         __LINE__, __func__);
        return -1;
    }
    if ((unsigned)nd->type < UOP_COUNT && !atomic_exchange(&warned[nd->type], 1))
        LOG_WARNING("autograd: op '%s' produced no gradient for its inputs; they will not train",
                    uop_type_to_string(nd->type));
    return 0;
}

/**
 * Whether an op is non-differentiable by definition (its inputs correctly get no gradient).
 * @param type UOpType
 * @return bool
 */
static bool op_has_zero_grad(UOpType type) {
    switch (type) {
    case UOP_FILL:
    case UOP_CONST:
    case UOP_CMPLT:
    case UOP_CMPGE:
    case UOP_CMPLE:
    case UOP_CMPGT:
    case UOP_CMPEQ:
    case UOP_CMPNE:
        return true;
    default:
        return false;
    }
}

/**
 * Whether any input of a node requires a gradient.
 * @param nd struct IRNode*
 * @return bool
 */
static bool node_inputs_need_grad(struct IRNode* nd) {
    for (int i = 0; i < nd->num_inputs; i++)
        if (nd->inputs[i] && nd->inputs[i]->requires_grad)
            return true;
    return false;
}

/**
 * List @p root and every node it depends on, in graph order; caller frees, NULL if out of memory.
 * @param ir (CMLGraph_t)
 * @param root (struct IRNode*)
 * @param count (int*)
 * @return (struct IRNode**)
 */
static struct IRNode** collect_ancestors(CMLGraph_t ir, struct IRNode* root, int* count) {
    for (struct IRNode* p = ir->head; p; p = p->next)
        p->scratch_idx = -1;
    int cap = 256, n = 0;
    struct IRNode** list = cml_malloc((size_t)cap * sizeof(*list));
    if (!list)
        return NULL;
    root->scratch_idx = 0;
    list[n++]         = root;
    for (int i = 0; i < n; i++) {
        struct IRNode* nd = list[i];
        for (int k = 0; nd->inputs && k < nd->num_inputs; k++) {
            struct IRNode* src = nd->inputs[k] ? nd->inputs[k]->ir_node : NULL;
            if (!src || nd->inputs[k]->ir_context != ir || src->scratch_idx != -1)
                continue;
            if (n == cap) {
                struct IRNode** grown = cml_realloc(list, (size_t)cap * 2 * sizeof(*list));
                if (!grown) {
                    cml_free(list);
                    return NULL;
                }
                list = grown;
                cap *= 2;
            }
            src->scratch_idx = 0;
            list[n++]        = src;
        }
    }
    *count = n;
    n      = 0;
    for (struct IRNode* p = ir->head; p && n < *count; p = p->next)
        if (p->scratch_idx == 0)
            list[n++] = p;
    *count = n;
    return list;
}

/**
 * Build the reverse pass of @p loss_node into @p ir and publish each leaf's gradient.
 * @param ir (CMLGraph_t)
 * @param loss_node (struct IRNode*)
 * @param seed (Tensor*)
 * @param differentiable_grads (bool)
 * @param vjp_first (uint64_t*)
 * @param vjp_start (struct IRNode**) - receives the last node before the reverse pass
 * @return (int)
 */
static int build_reverse_pass(CMLGraph_t ir, struct IRNode* loss_node, Tensor* seed,
                              bool differentiable_grads, uint64_t* vjp_first,
                              struct IRNode** vjp_start) {
    Tensor* loss_out        = loss_node->output;
    bool had_backward_nodes = ir->has_backward_nodes;
    if (!ir->has_backward_nodes) {
        ir->is_decomposed = false;
        cml_ir_decompose(ir);
    } else if (ir->decomposed_frontier && ir->tail != ir->decomposed_frontier) {
        cml_ir_decompose(ir);
    }
    ir->decomposed_frontier = NULL;
    *vjp_first              = ir->node_seq;
    *vjp_start              = ir->tail;
    struct IRNode* resolved = (struct IRNode*)loss_out->ir_node;
    if (resolved)
        loss_node = resolved;

    int n                 = 0;
    struct IRNode** nodes = collect_ancestors(ir, loss_node, &n);
    if (!nodes)
        return -1;

    GradMap map  = {.differentiable = differentiable_grads};
    GradMap live = {0};
    grad_pm_build();

    for (int i = 0; i < n; i++)
        for (int k = 0; nodes[i]->output && nodes[i]->inputs && k < nodes[i]->num_inputs; k++)
            if (gm_reaches_grad(&live, nodes[i]->inputs[k])) {
                gm_put(&live, nodes[i]->output, nodes[i]->output);
                break;
            }
    map.live = live.oom ? NULL : &live;

    Tensor* lo             = loss_node->output;
    ir->graph_owns_results = true;
    gm_put(&map, lo, seed ? seed : uop_fill_ex(lo->shape, lo->ndim, 1.0f, lo->dtype, lo->device));

    for (int i = n - 1; i >= 0; i--) {
        struct IRNode* nd = nodes[i];
        Tensor* out       = nd->output;
        Tensor* g         = gm_resolve(&map, gm_find(&map, out));
        if (!g)
            continue;

        bool released = nd->grad_released;
        for (int k = 0; !released && k < nd->num_inputs; k++)
            released =
                nd->inputs[k] && nd->inputs[k]->requires_grad && nd->inputs[k]->grad_released;
        if (released) {
            LOG_ERROR("autograd: backward through a graph a previous backward already released "
                      "(pass retain_graph=true to backward the same graph twice)");
            error_stack_push(CM_INVALID_ARGUMENT, "backward through a released graph", __FILE__,
                             __LINE__, __func__);
            goto fail;
        }

        Tensor* a = nd->num_inputs > 0 ? nd->inputs[0] : NULL;
        Tensor* b = nd->num_inputs > 1 ? nd->inputs[1] : NULL;

        long accums_before = map.accums;
        CMLVjpFn gfn       = grad_pm_match(ir, nd);
        if (gfn) {
            gfn(&map, nd, g, a, b);
        } else if (vjp_default(&map, nd, g, a, b, differentiable_grads) != 0) {
            goto fail;
        }
        if (map.failed) {
            LOG_ERROR("autograd: could not build the gradient of op '%s'",
                      uop_type_to_string(nd->type));
            error_stack_push(CM_OPERATION_FAILED, "gradient expression could not be built",
                             __FILE__, __LINE__, __func__);
            goto fail;
        }
        if (map.accums == accums_before && !op_has_zero_grad(nd->type) &&
            node_inputs_need_grad(nd) && report_dropped_grad(nd) != 0) {
            goto fail;
        }
    }
    for (int i = 0; i < map.count; i++)
        gm_resolve(&map, i);
    ir->graph_owns_results = false;
    if (map.failed)
        goto fail;
    if (map.oom) {
        LOG_ERROR("autograd: out of memory growing the gradient map");
        goto fail;
    }
    gm_free(&live);
    map.live = NULL;

    for (int i = 0; i < map.count; i++) {
        Tensor* v = map.items[i].val;
        if (v && v->requires_grad) {
            cml_ir_grad_log_append(ir, v);
            v->grad_nonleaf = !tensor_is_leaf(v);

            Tensor* newg = map.items[i].grad;
            if (newg && v->grad && v->grad != newg && !v->grad->requires_grad &&
                v->grad->numel == newg->numel && (tensor_is_leaf(v) || v->retains_grad))
                newg = uop_add(v->grad, newg);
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

    if (had_backward_nodes) {
        for (int i = 0; i < ir->grad_publish_count; i++) {
            Tensor* t = ir->grad_publish_log[i];
            if (!t || !t->requires_grad || !t->grad || !t->grad->requires_grad)
                continue;
            if (t->grad->ir_context != ir)
                continue;
            if (gm_find(&map, t) >= 0)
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

    gm_free(&map);
    cml_free(nodes);

    ir->has_backward_nodes  = true;
    ir->decomposed_frontier = ir->tail;

    return 0;

fail:
    ir->graph_owns_results = false;
    gm_free(&map);
    gm_free(&live);
    cml_free(nodes);
    return -1;
}

/**
 * Differentiate loss_node; grads are graph nodes only when differentiable_grads is set.
 * @param ir (CMLGraph_t)
 * @param loss_node (struct IRNode*)
 * @param seed (Tensor*)
 * @param differentiable_grads (bool)
 * @return (int)
 */
int cml_ir_grad(CMLGraph_t ir, struct IRNode* loss_node, Tensor* seed, bool differentiable_grads) {
    if (!ir || !loss_node || !loss_node->output)
        return -1;
    uint64_t vjp_first       = 0;
    struct IRNode* vjp_start = NULL;
    int rc = build_reverse_pass(ir, loss_node, seed, differentiable_grads, &vjp_first, &vjp_start);
    for (struct IRNode* n = vjp_start; rc == 0 && !differentiable_grads && n; n = n->next) {
        if (n->id <= vjp_first)
            continue;
        n->grad_inert = true;
        if (n->output)
            n->output->graph_internal = true;
    }
    return rc;
}
