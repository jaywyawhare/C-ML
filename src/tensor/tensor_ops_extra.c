#include "tensor/tensor.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"
#include "core/threefry.h"

/**
 * Dense row-major float32 data of a realized float32 tensor; strided views are copied into `*tmp`.
 * @param t (Tensor*)
 * @param tmp (Tensor**)
 * @return (const float*)
 */
static const float* dense_f32(Tensor* t, Tensor** tmp) {
    *tmp = NULL;
    if (!t || !t->data || t->dtype != DTYPE_FLOAT32)
        return NULL;
    if (t->is_contiguous || !t->strides)
        return (const float*)t->data + t->storage_offset;
    *tmp = tensor_clone(t);
    return *tmp ? (const float*)(*tmp)->data : NULL;
}

/**
 * Element-wise select: `condition` ? `x` : `y` (lazy, via uop_where).
 * @param condition (Tensor*)
 * @param x (Tensor*)
 * @param y (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_where(Tensor* condition, Tensor* x, Tensor* y) {
    if (!condition || !x || !y)
        return NULL;

    WhereParams params = {.cond = condition, .a = x, .b = y};
    return uop_where(&params);
}

/**
 * One-hot encode integer `indices` into a trailing `num_classes` dimension (lazy).
 * @param indices (Tensor*)
 * @param num_classes (int)
 * @return (Tensor*)
 */
Tensor* tensor_one_hot(Tensor* indices, int num_classes) {
    if (!indices)
        return NULL;
    return uop_one_hot(indices, num_classes);
}

/**
 * Circularly shift elements by `shift` along `axis` (lazy, via uop_roll).
 * @param t (Tensor*)
 * @param shift (int)
 * @param axis (int)
 * @return (Tensor*)
 */
Tensor* tensor_roll(Tensor* t, int shift, int axis) {
    if (!t)
        return NULL;
    return uop_roll(t, shift, axis);
}

/**
 * Return the coordinates of the non-zero elements of `t` (lazy, via uop_nonzero).
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_nonzero(Tensor* t) {
    if (!t)
        return NULL;
    return uop_nonzero(t);
}

/**
 * Element-wise copysign: magnitude of `a` with the sign of `b` (lazy).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_copysign(Tensor* a, Tensor* b) {
    if (!a || !b)
        return NULL;
    return uop_copysign(a, b);
}

/**
 * Element-wise log(exp(a) + exp(b)), computed stably (lazy, via uop_logaddexp).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_logaddexp(Tensor* a, Tensor* b) {
    if (!a || !b)
        return NULL;
    return uop_logaddexp(a, b);
}

/**
 * Sample category indices from [n] or [batch, n] probabilities; NULL on bad args.
 * @param probs (Tensor*)
 * @param num_samples (int)
 * @param replacement (bool)
 * @return (Tensor*)
 */
Tensor* tensor_multinomial(Tensor* probs, int num_samples, bool replacement) {
    if (!probs || num_samples < 0)
        return NULL;
    if (probs->ndim != 1 && probs->ndim != 2) {
        LOG_ERROR("tensor_multinomial: probs must be 1D or 2D");
        return NULL;
    }

    tensor_ensure_executed(probs);
    if (!probs->data)
        return NULL;

    bool batched       = (probs->ndim == 2);
    int batch_size     = batched ? probs->shape[0] : 1;
    int num_categories = batched ? probs->shape[1] : probs->shape[0];

    if (!replacement && num_samples > num_categories) {
        LOG_ERROR("tensor_multinomial: num_samples > num_categories without replacement");
        return NULL;
    }

    int out_shape[2];
    int out_ndim;
    if (batched) {
        out_shape[0] = batch_size;
        out_shape[1] = num_samples;
        out_ndim     = 2;
    } else {
        out_shape[0] = num_samples;
        out_ndim     = 1;
    }

    TensorConfig config = {
        .dtype = DTYPE_INT32, .device = probs->device, .has_dtype = true, .has_device = true};
    Tensor* output = tensor_empty(out_shape, out_ndim, &config);
    if (!output)
        return NULL;

    float* cumsum = (float*)cml_malloc(num_categories * sizeof(float));
    if (!cumsum) {
        tensor_free(output);
        return NULL;
    }

    int32_t* out_data = (int32_t*)tensor_data_ptr(output);
    CMLRNGState rng   = cml_rng_reserve((size_t)batch_size * (size_t)num_samples, 1);

    for (int b = 0; b < batch_size; b++) {
        float total = 0.0f;
        for (int c = 0; c < num_categories; c++) {
            size_t idx = batched ? (size_t)b * num_categories + c : (size_t)c;
            total += tensor_get_float(probs, idx);
            cumsum[c] = total;
        }

        if (total <= 0.0f) {
            LOG_ERROR("tensor_multinomial: probabilities sum to zero");
            cml_free(cumsum);
            tensor_free(output);
            return NULL;
        }

        bool ascending = true;
        for (int c = 0; c < num_categories; c++) {
            cumsum[c] /= total;
            ascending &= c == 0 || cumsum[c] >= cumsum[c - 1];
        }

        bool* used   = NULL;
        double* tree = NULL;
        int top      = 1;
        if (!replacement) {
            used = (bool*)cml_calloc(num_categories, sizeof(bool));
            tree = (double*)cml_calloc((size_t)num_categories + 1, sizeof(double));
            if (!used || !tree) {
                cml_free(used);
                cml_free(tree);
                cml_free(cumsum);
                tensor_free(output);
                return NULL;
            }
            while (top <= num_categories / 2)
                top *= 2;
            for (int c = 1; c <= num_categories; c++) {
                size_t idx = batched ? (size_t)b * num_categories + c - 1 : (size_t)(c - 1);
                tree[c] += tensor_get_float(probs, idx);
                if (c + (c & -c) <= num_categories)
                    tree[c + (c & -c)] += tree[c];
            }
        }

        for (int s = 0; s < num_samples; s++) {
            float u;
            cml_rng_uniform(&rng, &u, 1);
            int selected = num_categories - 1;

            if (!replacement && used) {
                double remaining = 0.0;
                for (int c = num_categories; c > 0; c -= c & -c)
                    remaining += tree[c];
                double target = u * remaining;
                int at        = 0;
                for (int step = top; step > 0; step /= 2)
                    if (at + step <= num_categories && tree[at + step] <= target) {
                        at += step;
                        target -= tree[at];
                    }
                selected = at < num_categories ? at : num_categories - 1;
                while (selected < num_categories - 1 && used[selected])
                    selected++;
                while (used[selected])
                    selected--;
                used[selected] = true;
                size_t idx     = batched ? (size_t)b * num_categories + selected : (size_t)selected;
                double weight  = tensor_get_float(probs, idx);
                for (int c = selected + 1; c <= num_categories; c += c & -c)
                    tree[c] -= weight;
            } else if (ascending) {
                int lo = 0, hi = num_categories;
                while (lo < hi) {
                    int mid = lo + (hi - lo) / 2;
                    if (u < cumsum[mid])
                        hi = mid;
                    else
                        lo = mid + 1;
                }
                selected = lo < num_categories ? lo : num_categories - 1;
            } else {
                for (int c = 0; c < num_categories; c++) {
                    if (u < cumsum[c]) {
                        selected = c;
                        break;
                    }
                }
            }

            size_t out_idx    = batched ? (size_t)b * num_samples + s : (size_t)s;
            out_data[out_idx] = selected;
        }

        cml_free(used);
        cml_free(tree);
    }

    cml_free(cumsum);
    return output;
}

#define EINSUM_MAX_DIMS 16

typedef struct {
    Tensor* t;
    char l[2 * EINSUM_MAX_DIMS];
    int n;
} EinsumTerm;

/**
 * Whether label @p c is one of the @p n labels in @p l.
 * @param l (const char*)
 * @param n (int)
 * @param c (char)
 * @return (bool)
 */
static bool einsum_has(const char* l, int n, char c) { return memchr(l, c, (size_t)n) != NULL; }

/**
 * Parse one subscript of @p len characters, ignoring spaces; -1 on a non-letter or too many labels.
 * @param s (const char*)
 * @param len (int)
 * @param x (EinsumTerm*)
 * @return (int)
 */
static int einsum_parse(const char* s, int len, EinsumTerm* x) {
    x->n = 0;
    for (int i = 0; i < len; i++) {
        if (s[i] == ' ')
            continue;
        if (!isalpha((unsigned char)s[i]) || x->n == EINSUM_MAX_DIMS)
            return -1;
        x->l[x->n++] = s[i];
    }
    return 0;
}

/**
 * Replace every repeated label of a term by its diagonal.
 * @param x (EinsumTerm*)
 * @return (void)
 */
static void einsum_diagonals(EinsumTerm* x) {
    for (int i = 0; i < x->n; i++)
        for (int j = i + 1; j < x->n && x->t; j++) {
            if (x->l[i] != x->l[j])
                continue;
            char c = x->l[i];
            x->t   = uop_diagonal(x->t, 0, i, j);
            memmove(x->l + j, x->l + j + 1, (size_t)(x->n - j - 1));
            memmove(x->l + i, x->l + i + 1, (size_t)(x->n - i - 2));
            x->n--;
            x->l[x->n - 1] = c;
            i              = -1;
            break;
        }
}

/**
 * Sum out the labels of a term that nothing in @p keep needs.
 * @param x (EinsumTerm*)
 * @param keep (const char*)
 * @param nkeep (int)
 * @return (void)
 */
static void einsum_sum_out(EinsumTerm* x, const char* keep, int nkeep) {
    int dims[EINSUM_MAX_DIMS], nd = 0, n = 0;
    for (int i = 0; i < x->n; i++) {
        if (einsum_has(keep, nkeep, x->l[i]))
            x->l[n++] = x->l[i];
        else
            dims[nd++] = i;
    }
    x->n            = n;
    ReduceParams rp = {dims, nd, false};
    if (nd > 0 && x->t)
        x->t = uop_sum(x->t, &rp);
}

/**
 * Permute a term's axes into the order of @p l and reshape it to @p shape.
 * @param x (const EinsumTerm*)
 * @param l (const char*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* einsum_layout(const EinsumTerm* x, const char* l, const int* shape, int ndim) {
    int perm[EINSUM_MAX_DIMS], k = 0;
    bool moved = false;
    for (int i = 0; k < x->n; i++) {
        const char* at = memchr(x->l, l[i], (size_t)x->n);
        if (!at)
            continue;
        perm[k] = (int)(at - x->l);
        moved |= perm[k] != k;
        k++;
    }
    PermuteParams pp = {perm, x->n};
    Tensor* t        = moved ? uop_permute(x->t, &pp) : x->t;
    return t ? uop_reshape_to(t, shape, ndim) : NULL;
}

/**
 * Contract two terms into @p a: labels shared by both and absent from @p keep are summed over.
 * @param a (EinsumTerm*)
 * @param b (const EinsumTerm*)
 * @param keep (const char*)
 * @param nkeep (int)
 * @param size (const int*) extent per label
 * @return (int)
 */
static int einsum_contract(EinsumTerm* a, const EinsumTerm* b, const char* keep, int nkeep,
                           const int* size) {
    EinsumTerm r = {0};
    char con[EINSUM_MAX_DIMS];
    int nc = 0, nb = 0, fa = 1, fb = 1, k = 1;
    DType dt = cml_promote_dtype(a->t->dtype, b->t->dtype);
    bool mm  = cml_dtype_is_float(dt);
    for (int i = 0; i < a->n; i++)
        if (einsum_has(b->l, b->n, a->l[i])) {
            if (mm && !einsum_has(keep, nkeep, a->l[i]))
                con[nc++] = a->l[i];
            else
                r.l[r.n++] = a->l[i];
        }
    nb = r.n;
    for (int i = 0; i < a->n; i++)
        if (!einsum_has(b->l, b->n, a->l[i])) {
            r.l[r.n++] = a->l[i];
            fa *= size[(unsigned char)a->l[i]];
        }
    for (int i = 0; i < b->n; i++)
        if (!einsum_has(a->l, a->n, b->l[i])) {
            r.l[r.n++] = b->l[i];
            fb *= size[(unsigned char)b->l[i]];
        }
    if (r.n > EINSUM_MAX_DIMS) {
        LOG_ERROR("tensor_einsum: intermediate result needs more than %d dims", EINSUM_MAX_DIMS);
        return -1;
    }
    int full[EINSUM_MAX_DIMS] = {1}, sa[EINSUM_MAX_DIMS + 2] = {1}, sb[EINSUM_MAX_DIMS + 2] = {1};
    for (int i = 0; i < r.n; i++)
        full[i] = size[(unsigned char)r.l[i]];
    for (int i = 0; i < nc; i++)
        k *= size[(unsigned char)con[i]];
    char la[2 * EINSUM_MAX_DIMS], lb[2 * EINSUM_MAX_DIMS];
    memcpy(la, r.l, (size_t)r.n);
    memcpy(la + r.n, con, (size_t)nc);
    memcpy(lb, r.l, (size_t)nb);
    memcpy(lb + nb, con, (size_t)nc);
    memcpy(lb + nb + nc, r.l + nb, (size_t)(r.n - nb));
    if (nc > 0) {
        for (int i = 0; i < nb; i++)
            sa[i] = sb[i] = full[i];
        sa[nb]     = fa;
        sa[nb + 1] = sb[nb] = k;
        sb[nb + 1]          = fb;
    } else {
        for (int i = 0; i < r.n; i++) {
            sa[i] = einsum_has(a->l, a->n, r.l[i]) ? full[i] : 1;
            sb[i] = einsum_has(b->l, b->n, r.l[i]) ? full[i] : 1;
        }
    }
    int nd    = nc > 0 ? nb + 2 : (r.n > 0 ? r.n : 1);
    Tensor* x = einsum_layout(a, la, sa, nd);
    Tensor* y = einsum_layout(b, lb, sb, nd);
    if (x && x->dtype != dt)
        x = uop_cast(x, dt);
    if (y && y->dtype != dt)
        y = uop_cast(y, dt);
    if (!x || !y)
        return -1;
    r.t = nc > 0 ? uop_matmul(x, y) : uop_mul(x, y);
    if (r.t && nc > 0)
        r.t = uop_reshape_to(r.t, full, r.n > 0 ? r.n : 1);
    if (!r.t)
        return -1;
    *a = r;
    einsum_sum_out(a, keep, nkeep);
    return a->t ? 0 : -1;
}

/**
 * Evaluate an einsum equation lazily, left to right; NULL on malformed input.
 * @param equation (const char*) - must contain "->"
 * @param tensors (Tensor**)
 * @param num_tensors (int)
 * @return (Tensor*)
 */
Tensor* tensor_einsum(const char* equation, Tensor** tensors, int num_tensors) {
    const char* arrow = equation ? strstr(equation, "->") : NULL;
    if (!arrow || !tensors || num_tensors <= 0 || num_tensors > 16) {
        LOG_ERROR("tensor_einsum: needs an equation with '->' and 1 to 16 operands");
        return NULL;
    }
    EinsumTerm in[16], out = {0};
    int size[256] = {0}, count = 0;
    bool empty = false;
    for (const char* s = equation; count < num_tensors; count++) {
        const char* e = memchr(s, ',', (size_t)(arrow - s));
        int len       = (int)((e ? e : arrow) - s);
        EinsumTerm* x = &in[count];
        x->t          = tensors[count];
        if (!x->t || einsum_parse(s, len, x) != 0 || x->n != x->t->ndim) {
            LOG_ERROR("tensor_einsum: subscript %d of '%s' does not fit its operand", count,
                      equation);
            return NULL;
        }
        for (int d = 0; d < x->n; d++) {
            int* have = &size[(unsigned char)x->l[d]];
            if (*have && *have != x->t->shape[d] + 1) {
                LOG_ERROR("tensor_einsum: inconsistent size for label '%c'", x->l[d]);
                return NULL;
            }
            *have = x->t->shape[d] + 1;
            empty |= x->t->shape[d] == 0;
        }
        if (!e != (count == num_tensors - 1)) {
            LOG_ERROR("tensor_einsum: '%s' does not have %d operands", equation, num_tensors);
            return NULL;
        }
        s = e ? e + 1 : s;
    }
    int shape[EINSUM_MAX_DIMS] = {1};
    bool ok                    = einsum_parse(arrow + 2, (int)strlen(arrow + 2), &out) == 0;
    for (int i = 0; ok && i < out.n; i++) {
        shape[i] = size[(unsigned char)out.l[i]] - 1;
        ok       = shape[i] >= 0 && !einsum_has(out.l, i, out.l[i]);
    }
    if (!ok) {
        LOG_ERROR("tensor_einsum: output of '%s' must name distinct input labels", equation);
        return NULL;
    }
    int ndim = out.n > 0 ? out.n : 1;
    if (empty) {
        TensorConfig cfg = {.dtype      = tensors[0]->dtype,
                            .device     = tensors[0]->device,
                            .has_dtype  = true,
                            .has_device = true};
        return tensor_zeros(shape, ndim, &cfg);
    }
    for (int c = 0; c < 256; c++)
        size[c]--;
    for (int i = 0; i < num_tensors; i++)
        einsum_diagonals(&in[i]);
    for (int left = num_tensors; left > 0; left--) {
        int a = 0, b = left > 1 ? 1 : 0;
        double least = INFINITY;
        for (int i = 0; left > 2 && i < left; i++)
            for (int j = i + 1; j < left; j++) {
                double cost = 1.0;
                for (int c = 0; c < 128; c++)
                    if (einsum_has(in[i].l, in[i].n, (char)c) ||
                        einsum_has(in[j].l, in[j].n, (char)c))
                        cost *= size[c];
                if (cost < least) {
                    least = cost;
                    a     = i;
                    b     = j;
                }
            }
        char keep[128], lone[256];
        int nkeep = 0;
        for (int c = 0; c < 128; c++) {
            bool need = einsum_has(out.l, out.n, (char)c);
            for (int j = 0; j < left && !need; j++)
                need = j != a && j != b && einsum_has(in[j].l, in[j].n, (char)c);
            if (need)
                keep[nkeep++] = (char)c;
        }
        if (left == 1) {
            einsum_sum_out(&in[0], keep, nkeep);
            break;
        }
        memcpy(lone, keep, (size_t)nkeep);
        memcpy(lone + nkeep, in[b].l, (size_t)in[b].n);
        einsum_sum_out(&in[a], lone, nkeep + in[b].n);
        memcpy(lone + nkeep, in[a].l, (size_t)in[a].n);
        einsum_sum_out(&in[b], lone, nkeep + in[a].n);
        if (!in[a].t || !in[b].t || einsum_contract(&in[a], &in[b], keep, nkeep, size) != 0)
            return NULL;
        memmove(&in[b], &in[b + 1], (size_t)(left - b - 1) * sizeof(EinsumTerm));
    }
    if (!in[0].t)
        return NULL;
    return einsum_layout(&in[0], out.l, shape, ndim);
}

#include "tensor/realize.h"
#include "ops/simd_math.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/execution.h"

typedef enum { CML_IP_ADD, CML_IP_SUB, CML_IP_MUL, CML_IP_DIV } CMLInplaceKind;

#define CML_INPLACE_MAX_DIMS 16

/**
 * Execute the graph if a pending node still reads t; returns 0 on success.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (int)
 */
static int inplace_flush_readers(CMLGraph_t ir, Tensor* t) {
    for (struct IRNode* n = ir ? ir->head : NULL; n; n = n->next) {
        if (n->is_executed)
            continue;
        for (int i = 0; i < n->num_inputs; i++)
            if (n->inputs[i] == t)
                return cml_ir_execute(ir);
    }
    return 0;
}

/**
 * Apply a binary op to a's float32 buffer in place and return a; NULL on failure.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param k (CMLInplaceKind)
 * @return (Tensor*)
 */
static Tensor* cml_inplace_binary(Tensor* a, Tensor* b, CMLInplaceKind k) {
    if (!a || !b)
        return NULL;
    CMLGraph_t current = cml_ir_get_or_create_context();
    if (inplace_flush_readers(a->ir_context, a) != 0 ||
        (current != a->ir_context && inplace_flush_readers(current, a) != 0)) {
        LOG_ERROR("in-place: failed to run pending ops that read the destination");
        return NULL;
    }
    if (tensor_realize(a) != 0 || tensor_realize(b) != 0)
        return NULL;
    if (!a->data || !b->data || tensor_before_write(a) != 0)
        return NULL;
    if (a->dtype != DTYPE_FLOAT32 || b->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("in-place ops are float32-only");
        return NULL;
    }
    if (!a->is_contiguous && a->strides) {
        LOG_ERROR("in-place ops need a contiguous destination");
        return NULL;
    }
    Tensor* btmp    = NULL;
    float* ad       = (float*)a->data + a->storage_offset;
    const float* bd = dense_f32(b, &btmp);
    if (!bd)
        return NULL;
    size_t an                            = a->numel;
    size_t bstride[CML_INPLACE_MAX_DIMS] = {0};
    bool same                            = b->ndim == a->ndim;
    bool ok                              = b->ndim <= a->ndim && a->ndim <= CML_INPLACE_MAX_DIMS;
    size_t st                            = 1;
    for (int d = 1; ok && d <= b->ndim; d++) {
        int bs = b->shape[b->ndim - d], as = a->shape[a->ndim - d];
        ok                   = bs == as || bs == 1;
        same                 = same && bs == as;
        bstride[a->ndim - d] = bs == 1 ? 0 : st;
        st *= (size_t)bs;
    }
    if (!ok) {
        LOG_ERROR("in-place: operand does not broadcast to the destination shape");
        tensor_free(btmp);
        return NULL;
    }
    if (same) {
        switch (k) {
        case CML_IP_ADD:
            simd_add_f32(ad, bd, ad, an);
            break;
        case CML_IP_SUB:
            simd_sub_f32(ad, bd, ad, an);
            break;
        case CML_IP_MUL:
            simd_mul_f32(ad, bd, ad, an);
            break;
        case CML_IP_DIV:
            simd_div_f32(ad, bd, ad, an);
            break;
        }
    } else if (b->numel == 1) {
        float sv = bd[0];
        switch (k) {
        case CML_IP_ADD:
            simd_add_scalar_f32(ad, sv, ad, an);
            break;
        case CML_IP_SUB:
            simd_add_scalar_f32(ad, -sv, ad, an);
            break;
        case CML_IP_MUL:
            simd_mul_scalar_f32(ad, sv, ad, an);
            break;
        case CML_IP_DIV:
            for (size_t i = 0; i < an; i++)
                ad[i] /= sv;
            break;
        }
    } else {
        size_t len = (size_t)a->shape[a->ndim - 1], step = bstride[a->ndim - 1];
        for (size_t row = 0; row * len < an; row++) {
            size_t rem = row, bi = 0;
            for (int d = a->ndim - 2; d >= 0; d--) {
                bi += (rem % (size_t)a->shape[d]) * bstride[d];
                rem /= (size_t)a->shape[d];
            }
            float* restrict out = ad + row * len;
            const float* in     = bd + bi;
#define IP_ROW(OP)                                                                                 \
    if (step)                                                                                      \
        for (size_t i = 0; i < len; i++)                                                           \
            out[i] OP in[i];                                                                       \
    else                                                                                           \
        for (size_t i = 0; i < len; i++)                                                           \
            out[i] OP in[0];                                                                       \
    break;
            switch (k) {
            case CML_IP_ADD:
                IP_ROW(+=)
            case CML_IP_SUB:
                IP_ROW(-=)
            case CML_IP_MUL:
                IP_ROW(*=)
            case CML_IP_DIV:
                IP_ROW(/=)
            }
#undef IP_ROW
        }
    }
    tensor_free(btmp);
    return a;
}

/**
 * In-place `a += b`, mutating `a`'s buffer; returns `a`. Not differentiable.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_add_(Tensor* a, Tensor* b) { return cml_inplace_binary(a, b, CML_IP_ADD); }
/**
 * In-place `a -= b`, mutating `a`'s buffer; returns `a`. Not differentiable.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_sub_(Tensor* a, Tensor* b) { return cml_inplace_binary(a, b, CML_IP_SUB); }
/**
 * In-place `a *= b`, mutating `a`'s buffer; returns `a`. Not differentiable.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_mul_(Tensor* a, Tensor* b) { return cml_inplace_binary(a, b, CML_IP_MUL); }
/**
 * In-place `a /= b`, mutating `a`'s buffer; returns `a`. Not differentiable.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_div_(Tensor* a, Tensor* b) { return cml_inplace_binary(a, b, CML_IP_DIV); }
