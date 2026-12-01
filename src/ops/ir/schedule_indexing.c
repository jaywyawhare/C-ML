#include "ops/ir/schedule_indexing.h"
#include "core/logging.h"
#include "symbolic/divandmod.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

/**
 * Create an IndexMap holding a (retained) flat-index expression and optional validity mask.
 * @param flat_index (SymExpr*)
 * @param valid (SymExpr*)
 * @param num_vars (int)
 * @return (IndexMap*)
 */
IndexMap* index_map_create(SymExpr* flat_index, SymExpr* valid, int num_vars) {
    if (!flat_index)
        return NULL;
    IndexMap* im = cml_calloc(1, sizeof(IndexMap));
    if (!im)
        return NULL;
    sym_expr_retain(flat_index);
    im->flat_index = flat_index;
    if (valid) {
        sym_expr_retain(valid);
        im->valid = valid;
    }
    im->num_vars = num_vars;
    return im;
}

/**
 * Release the index/validity expressions and free the IndexMap.
 * @param im (IndexMap*)
 * @return (void)
 */
void index_map_free(IndexMap* im) {
    if (!im)
        return;
    sym_expr_release(im->flat_index);
    if (im->valid)
        sym_expr_release(im->valid);
    cml_free(im);
}

/**
 * Shallow copy that re-retains the shared symbolic expressions.
 * @param im (const IndexMap*)
 * @return (IndexMap*)
 */
IndexMap* index_map_copy(const IndexMap* im) {
    if (!im)
        return NULL;
    return index_map_create(im->flat_index, im->valid, im->num_vars);
}

/**
 * Build `n` loop variables idx0..idx(n-1), each ranging over its axis extent.
 * @param shape (const int*)
 * @param n (int)
 * @return (LoopVar*)
 */
LoopVar* loop_vars_create(const int* shape, int n) {
    if (!shape || n <= 0)
        return NULL;
    LoopVar* vars = cml_malloc((size_t)n * sizeof(LoopVar));
    if (!vars)
        return NULL;
    for (int i = 0; i < n; ++i) {
        char name[16];
        snprintf(name, sizeof(name), "idx%d", i);
        vars[i].expr  = sym_var(name, 0, (int64_t)shape[i] - 1);
        vars[i].begin = 0;
        vars[i].end   = shape[i];
        if (!vars[i].expr) {
            for (int j = 0; j < i; ++j)
                sym_expr_release(vars[j].expr);
            cml_free(vars);
            return NULL;
        }
    }
    return vars;
}

/**
 * Release each loop variable's symbolic expression and free the array.
 * @param vars (LoopVar*)
 * @param n (int)
 * @return (void)
 */
void loop_vars_free(LoopVar* vars, int n) {
    if (!vars)
        return;
    for (int i = 0; i < n; ++i)
        sym_expr_release(vars[i].expr);
    cml_free(vars);
}

/**
 * Symbolic flat offset for a view from explicit per-dim index expressions:
 * offset + sum(idx_i * stride_i). The idx exprs are borrowed, not consumed.
 * @param v (const STView*)
 * @param idx (SymExpr* const*)
 * @param n (int)
 * @return (SymExpr*)
 */
static SymExpr* view_flat_index_e(const STView* v, SymExpr* const* idx, int n) {
    SymExpr* acc = sym_const((int64_t)v->offset);
    for (int i = 0; i < v->ndim && i < n; ++i) {
        if (v->strides[i] == 0)
            continue;
        SymExpr* stride = sym_const(v->strides[i]);
        SymExpr* term   = sym_mul(idx[i], stride);
        sym_expr_release(stride);
        SymExpr* new_acc = sym_add(acc, term);
        sym_expr_release(acc);
        sym_expr_release(term);
        acc = new_acc;
    }
    return acc;
}

/**
 * Symbolic validity mask for a masked view from explicit per-dim index
 * expressions: min of per-axis in-bounds guards, or NULL. idx is borrowed.
 * @param v (const STView*)
 * @param idx (SymExpr* const*)
 * @param n (int)
 * @return (SymExpr*)
 */
static SymExpr* view_valid_e(const STView* v, SymExpr* const* idx, int n) {
    if (!v->has_mask)
        return NULL;
    SymExpr* acc = NULL;
    for (int i = 0; i < v->ndim && i < n; ++i) {
        if (v->mask_begin[i] == 0 && v->mask_end[i] == (int64_t)v->shape[i])
            continue;

        SymExpr* cond = NULL;
        if (v->mask_begin[i] > 0) {
            /* In-bounds iff idx >= begin. Encode as max(idx - begin + 1, 0) so
             * the value is 0 (falsy) only below begin and positive from begin
             * up; the plain idx - begin form wrongly reads begin itself as 0. */
            SymExpr* shift = sym_const(1 - v->mask_begin[i]);
            SymExpr* diff  = sym_add(idx[i], shift);
            sym_expr_release(shift);
            cond = sym_max_expr(diff, sym_const(0));
            sym_expr_release(diff);
        }
        if (v->mask_end[i] < (int64_t)v->shape[i]) {
            SymExpr* end  = sym_const(v->mask_end[i]);
            SymExpr* diff = sym_add(end, sym_mul(sym_const(-1), idx[i]));
            sym_expr_release(end);
            SymExpr* guard = sym_max_expr(diff, sym_const(0));
            sym_expr_release(diff);
            if (cond) {
                SymExpr* both = sym_min_expr(cond, guard);
                sym_expr_release(cond);
                sym_expr_release(guard);
                cond = both;
            } else {
                cond = guard;
            }
        }
        if (!cond)
            continue;
        if (!acc) {
            acc = cond;
        } else {
            SymExpr* both = sym_min_expr(acc, cond);
            sym_expr_release(acc);
            sym_expr_release(cond);
            acc = both;
        }
    }
    return acc;
}

/**
 * Unflatten a scalar flat index into per-dim index expressions over `shape`
 * (row-major): idx_i = (flat / prod(shape[i+1:])) mod shape[i]. The caller owns
 * every returned expr and the array. Returns NULL on OOM.
 * @param flat (SymExpr*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (SymExpr**)
 */
static SymExpr** unflatten_index(SymExpr* flat, const int* shape, int ndim) {
    SymExpr** idx = cml_malloc((size_t)ndim * sizeof(SymExpr*));
    if (!idx)
        return NULL;
    int64_t suffix = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        SymExpr* q = (suffix == 1) ? flat : sym_floordiv_const(flat, suffix);
        if (suffix == 1)
            sym_expr_retain(q);
        idx[i] = sym_mod_pos_const(q, (int64_t)shape[i]);
        sym_expr_release(q);
        suffix *= shape[i];
    }
    return idx;
}

/**
 * Build the index map for a ShapeTracker by composing its entire view stack.
 * The loop vars index the outermost (top) view; each lower view re-splits the
 * running flat index via div/mod over its shape (tinygrad views_to_indexed).
 * The result maps an output coordinate to one memory offset and one validity.
 * @param st (const ShapeTracker*)
 * @param loop_vars (const LoopVar*)
 * @param num_vars (int)
 * @return (IndexMap*)
 */
IndexMap* schedule_build_index_map(const ShapeTracker* st, const LoopVar* loop_vars, int num_vars) {
    if (!st || !loop_vars || num_vars <= 0 || st->num_views <= 0)
        return NULL;

    int nv            = st->num_views;
    const STView* top = st->views[nv - 1];
    if (!top)
        return NULL;

    SymExpr** tidx = cml_malloc((size_t)top->ndim * sizeof(SymExpr*));
    if (!tidx)
        return NULL;
    for (int i = 0; i < top->ndim; ++i)
        tidx[i] = (i < num_vars) ? loop_vars[i].expr : sym_const(0);

    SymExpr* acc   = view_flat_index_e(top, tidx, top->ndim);
    SymExpr* valid = view_valid_e(top, tidx, top->ndim);
    for (int i = 0; i < top->ndim; ++i)
        if (i >= num_vars)
            sym_expr_release(tidx[i]);
    cml_free(tidx);

    for (int k = nv - 2; k >= 0; --k) {
        const STView* v = st->views[k];
        SymExpr** vidx  = unflatten_index(acc, v->shape, v->ndim);
        if (!vidx) {
            sym_expr_release(acc);
            if (valid)
                sym_expr_release(valid);
            return NULL;
        }
        SymExpr* vflat  = view_flat_index_e(v, vidx, v->ndim);
        SymExpr* vvalid = view_valid_e(v, vidx, v->ndim);
        for (int i = 0; i < v->ndim; ++i)
            sym_expr_release(vidx[i]);
        cml_free(vidx);

        sym_expr_release(acc);
        acc = vflat;
        if (vvalid) {
            if (valid) {
                SymExpr* both = sym_min_expr(valid, vvalid);
                sym_expr_release(valid);
                sym_expr_release(vvalid);
                valid = both;
            } else {
                valid = vvalid;
            }
        }
    }

    IndexMap* im = index_map_create(acc, valid, num_vars);
    sym_expr_release(acc);
    if (valid)
        sym_expr_release(valid);
    return im;
}

/**
 * Like schedule_build_index_map but algebraically simplifies the flat/valid expressions.
 * @param st (const ShapeTracker*)
 * @param loop_vars (const LoopVar*)
 * @param num_vars (int)
 * @return (IndexMap*)
 */
IndexMap* schedule_build_index_map_simplified(const ShapeTracker* st, const LoopVar* loop_vars,
                                              int num_vars) {
    IndexMap* im = schedule_build_index_map(st, loop_vars, num_vars);
    if (!im)
        return NULL;
    SymExpr* sf = sym_simplify(im->flat_index);
    sym_expr_release(im->flat_index);
    im->flat_index = sf;
    if (im->valid) {
        SymExpr* sv = sym_simplify(im->valid);
        sym_expr_release(im->valid);
        im->valid = sv;
    }
    return im;
}

/**
 * Render the flat-index and validity (default "1") expressions as C strings; 0 on success.
 * @param im (const IndexMap*)
 * @param var_names (const char* const*)
 * @param num_vars (int)
 * @param index_buf (char*)
 * @param index_buf_size (size_t)
 * @param valid_buf (char*)
 * @param valid_buf_size (size_t)
 * @return (int)
 */
int index_map_to_c(const IndexMap* im, const char* const* var_names, int num_vars, char* index_buf,
                   size_t index_buf_size, char* valid_buf, size_t valid_buf_size) {
    if (!im || !var_names || !index_buf || index_buf_size == 0)
        return -1;
    (void)num_vars;

    int r = sym_expr_to_string(im->flat_index, index_buf, (int)index_buf_size);
    if (r < 0)
        return -1;

    if (valid_buf && valid_buf_size > 0) {
        if (!im->valid) {
            snprintf(valid_buf, valid_buf_size, "1");
        } else {
            r = sym_expr_to_string(im->valid, valid_buf, (int)valid_buf_size);
            if (r < 0)
                return -1;
        }
    }
    return 0;
}

/**
 * Compose two index maps by adding their offsets and anding their validity masks.
 * @param outer (const IndexMap*)
 * @param inner (const IndexMap*)
 * @return (IndexMap*)
 */
IndexMap* index_map_compose(const IndexMap* outer, const IndexMap* inner) {
    if (!outer || !inner)
        return NULL;

    SymExpr* composed = sym_add(outer->flat_index, inner->flat_index);
    SymExpr* valid    = NULL;
    if (outer->valid && inner->valid)
        valid = sym_min_expr(outer->valid, inner->valid);
    else if (outer->valid)
        valid = outer->valid;
    else if (inner->valid)
        valid = inner->valid;
    if (valid)
        sym_expr_retain(valid);
    IndexMap* im = index_map_create(composed, valid, inner->num_vars);
    sym_expr_release(composed);
    if (valid)
        sym_expr_release(valid);
    return im;
}

/**
 * Build a row-major contiguous symbolic view: strides[i] = product of the
 * symbolic sizes to its right, offset 0. The shape exprs are retained, not
 * consumed. Returns NULL on OOM.
 * @param shape (SymExpr* const*)
 * @param ndim (int)
 * @return (STSymView*)
 */
STSymView* st_sym_view_contiguous(SymExpr* const* shape, int ndim) {
    if (!shape || ndim <= 0)
        return NULL;
    STSymView* v = cml_calloc(1, sizeof(STSymView));
    if (!v)
        return NULL;
    v->ndim    = ndim;
    v->offset  = sym_const(0);
    v->shape   = cml_malloc((size_t)ndim * sizeof(SymExpr*));
    v->strides = cml_malloc((size_t)ndim * sizeof(SymExpr*));
    if (!v->offset || !v->shape || !v->strides) {
        st_sym_view_free(v);
        return NULL;
    }
    for (int i = 0; i < ndim; ++i) {
        v->shape[i] = shape[i];
        sym_expr_retain(shape[i]);
    }
    SymExpr* acc = sym_const(1);
    for (int i = ndim - 1; i >= 0; --i) {
        v->strides[i] = acc;
        sym_expr_retain(acc);
        SymExpr* next = sym_mul(acc, shape[i]);
        sym_expr_release(acc);
        acc = next;
    }
    sym_expr_release(acc);
    return v;
}

/**
 * Release a symbolic view and every expression it retains.
 * @param v (STSymView*)
 * @return (void)
 */
void st_sym_view_free(STSymView* v) {
    if (!v)
        return;
    if (v->shape)
        for (int i = 0; i < v->ndim; ++i)
            sym_expr_release(v->shape[i]);
    if (v->strides)
        for (int i = 0; i < v->ndim; ++i)
            sym_expr_release(v->strides[i]);
    sym_expr_release(v->offset);
    cml_free(v->shape);
    cml_free(v->strides);
    cml_free(v);
}

/**
 * Symbolic flat offset for a symbolic view: offset + sum(idx_i * stride_i),
 * where strides may themselves be symbolic. Caller owns the result.
 * @param v (const STSymView*)
 * @param loop_vars (const LoopVar*)
 * @param num_vars (int)
 * @return (SymExpr*)
 */
SymExpr* schedule_sym_index(const STSymView* v, const LoopVar* loop_vars, int num_vars) {
    if (!v || !loop_vars || num_vars <= 0)
        return NULL;
    SymExpr* acc = v->offset;
    sym_expr_retain(acc);
    for (int i = 0; i < v->ndim && i < num_vars; ++i) {
        SymExpr* term    = sym_mul(loop_vars[i].expr, v->strides[i]);
        SymExpr* new_acc = sym_add(acc, term);
        sym_expr_release(acc);
        sym_expr_release(term);
        acc = new_acc;
    }
    return acc;
}

/**
 * Index map expressed over a single flat output index variable "i" instead of
 * per-dimension loop vars: idx_k = (i / suffix_k) mod shape_k is substituted so
 * the result maps one fused-loop counter to a base offset (and validity). This
 * is the form a fused kernel renders into buf[<expr>] to read a movement input
 * straight from its base, no intermediate buffer. Caller frees the map.
 * @param st (const ShapeTracker*)
 * @return (IndexMap*)
 */
IndexMap* schedule_flat_index_map(const ShapeTracker* st) {
    if (!st)
        return NULL;
    int fd        = shape_tracker_ndim(st);
    const int* fs = shape_tracker_shape(st);
    if (fd <= 0 || !fs)
        return NULL;

    int64_t total = 1;
    for (int i = 0; i < fd; ++i)
        total *= fs[i];
    SymExpr* iv = sym_var("i", 0, total - 1);
    if (!iv)
        return NULL;

    LoopVar* vars = cml_malloc((size_t)fd * sizeof(LoopVar));
    if (!vars) {
        sym_expr_release(iv);
        return NULL;
    }
    int64_t suffix = 1;
    int64_t suf[64];
    for (int k = fd - 1; k >= 0 && k < 64; --k) {
        suf[k] = suffix;
        suffix *= fs[k];
    }
    for (int k = 0; k < fd; ++k) {
        SymExpr* q    = sym_floordiv_const(iv, suf[k]);
        vars[k].expr  = sym_mod_pos_const(q, (int64_t)fs[k]);
        vars[k].begin = 0;
        vars[k].end   = fs[k];
        sym_expr_release(q);
    }

    IndexMap* im = schedule_build_index_map_simplified(st, vars, fd);
    for (int k = 0; k < fd; ++k)
        sym_expr_release(vars[k].expr);
    cml_free(vars);
    sym_expr_release(iv);
    return im;
}

/**
 * Debug-print an IndexMap's flat/valid expressions and variable count to stderr.
 * @param im (const IndexMap*)
 * @return (void)
 */
void index_map_print(const IndexMap* im) {
    if (!im) {
        fprintf(stderr, "IndexMap(NULL)\n");
        return;
    }
    char buf[512] = {0};
    sym_expr_to_string(im->flat_index, buf, sizeof(buf));
    fprintf(stderr, "IndexMap: flat=%s", buf);
    if (im->valid) {
        char vbuf[512] = {0};
        sym_expr_to_string(im->valid, vbuf, sizeof(vbuf));
        fprintf(stderr, " valid=%s", vbuf);
    }
    fprintf(stderr, " vars=%d\n", im->num_vars);
}
