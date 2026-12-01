/* ShapeTracker symbolic index composition (schedule_build_index_map) checked
 * against independent references.
 *
 * The codegen index path builds one (offset, valid) symbolic expression for a
 * whole stack of views by re-splitting the running flat index via div/mod over
 * each lower view's shape. A movement chain such as permute-then-reshape pushes
 * a second view, so this exercises real multi-view composition, not just a
 * single strided view. Every output coordinate is evaluated symbolically and
 * compared to a reference computed here, not by the same code path. */
#include "cml.h"
#include "ops/ir/schedule_indexing.h"
#include "symbolic/symbolic.h"
#include "tensor/shape_tracker.h"
#include "test_harness.h"
#include <stdlib.h>
#include <string.h>

#define MAXD 6

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static uint64_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static int rng_int(int lo, int hi) {
    if (hi <= lo)
        return lo;
    return lo + (int)(rng_next() % (uint64_t)(hi - lo + 1));
}

/* Independent concrete reference: compose the view stack with plain integer
 * arithmetic (no symbolic expressions), mirroring the layout semantics. */
static int64_t ref_eval(const ShapeTracker* st, const int64_t* coord, int* valid_out) {
    int nv            = st->num_views;
    const STView* top = st->views[nv - 1];
    int64_t flat      = top->offset;
    int valid         = 1;
    for (int i = 0; i < top->ndim; ++i)
        flat += coord[i] * top->strides[i];
    if (top->has_mask)
        for (int i = 0; i < top->ndim; ++i)
            if (coord[i] < top->mask_begin[i] || coord[i] >= top->mask_end[i])
                valid = 0;

    for (int k = nv - 2; k >= 0; --k) {
        const STView* v = st->views[k];
        int64_t a[MAXD];
        int64_t suffix = 1;
        for (int i = v->ndim - 1; i >= 0; --i) {
            a[i] = (flat / suffix) % v->shape[i];
            suffix *= v->shape[i];
        }
        int64_t f = v->offset;
        for (int i = 0; i < v->ndim; ++i)
            f += a[i] * v->strides[i];
        if (v->has_mask)
            for (int i = 0; i < v->ndim; ++i)
                if (a[i] < v->mask_begin[i] || a[i] >= v->mask_end[i])
                    valid = 0;
        flat = f;
    }
    *valid_out = valid;
    return flat;
}

/* Evaluate the symbolic index map at every output coordinate and compare to the
 * concrete reference. Returns 1 if they agree everywhere. */
static int check_against_ref(const ShapeTracker* st) {
    const int* shape = shape_tracker_shape(st);
    int ndim         = shape_tracker_ndim(st);
    if (ndim <= 0 || ndim > MAXD)
        return 0;

    LoopVar* vars = loop_vars_create(shape, ndim);
    IndexMap* im  = schedule_build_index_map_simplified(st, vars, ndim);
    if (!im) {
        loop_vars_free(vars, ndim);
        return 0;
    }

    const char* names[MAXD];
    char namebuf[MAXD][16];
    for (int i = 0; i < ndim; ++i) {
        snprintf(namebuf[i], sizeof(namebuf[i]), "idx%d", i);
        names[i] = namebuf[i];
    }

    int64_t total = 1;
    for (int i = 0; i < ndim; ++i)
        total *= shape[i];

    int ok = 1;
    int64_t coord[MAXD];
    for (int64_t lin = 0; lin < total && ok; ++lin) {
        int64_t rem = lin;
        for (int i = ndim - 1; i >= 0; --i) {
            coord[i] = rem % shape[i];
            rem /= shape[i];
        }
        int ref_valid       = 0;
        int64_t ref_off     = ref_eval(st, coord, &ref_valid);
        int64_t sym_off     = 0;
        int64_t sym_valid_v = 1;
        sym_eval(im->flat_index, names, coord, ndim, &sym_off);
        if (im->valid)
            sym_eval(im->valid, names, coord, ndim, &sym_valid_v);
        int sym_valid = (sym_valid_v > 0) ? 1 : 0;

        if (sym_valid != ref_valid) {
            ok = 0;
        } else if (ref_valid && sym_off != ref_off) {
            ok = 0;
        }
    }

    index_map_free(im);
    loop_vars_free(vars, ndim);
    return ok;
}

static void gen_reshape(int64_t n, int* out, int* out_ndim) {
    int d       = 0;
    int64_t rem = n;
    while (rem > 1 && d < MAXD - 1) {
        int divs[64], nd = 0;
        for (int f = 2; f <= rem && nd < 64; ++f)
            if (rem % f == 0)
                divs[nd++] = f;
        if (nd == 0)
            break;
        if (rng_int(0, 2) == 0)
            break;
        int f    = divs[rng_int(0, nd - 1)];
        out[d++] = f;
        rem /= f;
    }
    out[d++]  = (int)rem;
    *out_ndim = d;
}

/* Build a random movement chain and check composition after every op. */
static int test_random_chains(void) {
    for (int trial = 0; trial < 300; ++trial) {
        int ndim = rng_int(1, 3);
        int shape[MAXD];
        int64_t numel = 1;
        for (int i = 0; i < ndim; ++i) {
            shape[i] = (rng_int(0, 4) == 0) ? 1 : rng_int(2, 4);
            numel *= shape[i];
        }
        ShapeTracker* st = shape_tracker_create(shape, ndim);
        if (!st)
            return 0;

        int steps = rng_int(1, 4);
        for (int s = 0; s < steps; ++s) {
            int cur_ndim   = shape_tracker_ndim(st);
            const int* cur = shape_tracker_shape(st);
            int op         = rng_int(0, 4);
            if (op == 0) { /* permute */
                int perm[MAXD];
                for (int i = 0; i < cur_ndim; ++i)
                    perm[i] = i;
                for (int i = cur_ndim - 1; i > 0; --i) {
                    int j   = rng_int(0, i);
                    int t   = perm[i];
                    perm[i] = perm[j];
                    perm[j] = t;
                }
                shape_tracker_permute(st, perm);
            } else if (op == 1) { /* reshape */
                int64_t n = 1;
                for (int i = 0; i < cur_ndim; ++i)
                    n *= cur[i];
                int ns[MAXD], nnd;
                gen_reshape(n, ns, &nnd);
                shape_tracker_reshape(st, ns, nnd);
            } else if (op == 2) { /* flip */
                bool fl[MAXD];
                for (int i = 0; i < cur_ndim; ++i)
                    fl[i] = rng_int(0, 1);
                shape_tracker_flip(st, fl);
            } else if (op == 3) { /* pad */
                int64_t bef[MAXD], aft[MAXD];
                for (int i = 0; i < cur_ndim; ++i) {
                    bef[i] = rng_int(0, 1);
                    aft[i] = rng_int(0, 1);
                }
                shape_tracker_pad(st, bef, aft);
            } else { /* shrink */
                int64_t beg[MAXD], end[MAXD];
                for (int i = 0; i < cur_ndim; ++i) {
                    int ext = cur[i];
                    int b   = rng_int(0, ext - 1);
                    int e   = rng_int(b + 1, ext);
                    beg[i]  = b;
                    end[i]  = e;
                }
                shape_tracker_shrink(st, beg, end);
            }
            if (!check_against_ref(st)) {
                shape_tracker_print(st);
                shape_tracker_free(st);
                return 0;
            }
        }
        shape_tracker_free(st);
    }
    return 1;
}

/* Independent oracle for permute-then-reshape: the expected memory offset uses
 * the base row-major strides and the permutation directly, never the stacked
 * ShapeTracker, so it catches a wrong composition design, not just a wrong
 * symbolic transcription. */
static int oracle_permute_reshape(const int* S, int ds, const int* perm, const int* R, int dr) {
    int64_t base_stride[MAXD];
    int64_t s = 1;
    for (int i = ds - 1; i >= 0; --i) {
        base_stride[i] = s;
        s *= S[i];
    }
    int t1_shape[MAXD], t1_stride[MAXD];
    for (int i = 0; i < ds; ++i) {
        t1_shape[i]  = S[perm[i]];
        t1_stride[i] = (int)base_stride[perm[i]];
    }

    ShapeTracker* st = shape_tracker_create(S, ds);
    shape_tracker_permute(st, perm);
    shape_tracker_reshape(st, R, dr);

    LoopVar* vars = loop_vars_create(R, dr);
    IndexMap* im  = schedule_build_index_map_simplified(st, vars, dr);
    const char* names[MAXD];
    char nb[MAXD][16];
    for (int i = 0; i < dr; ++i) {
        snprintf(nb[i], sizeof(nb[i]), "idx%d", i);
        names[i] = nb[i];
    }

    int64_t total = 1;
    for (int i = 0; i < dr; ++i)
        total *= R[i];

    int ok = 1;
    for (int64_t lin = 0; lin < total && ok; ++lin) {
        int64_t coord[MAXD], rem = lin;
        for (int i = dr - 1; i >= 0; --i) {
            coord[i] = rem % R[i];
            rem /= R[i];
        }
        /* flatten coord over R, then unflatten over T1 shape, then dot T1 strides */
        int64_t f = lin;
        int64_t a[MAXD], suf = 1;
        for (int i = ds - 1; i >= 0; --i) {
            a[i] = (f / suf) % t1_shape[i];
            suf *= t1_shape[i];
        }
        int64_t expect = 0;
        for (int i = 0; i < ds; ++i)
            expect += a[i] * t1_stride[i];

        int64_t got = 0;
        sym_eval(im->flat_index, names, coord, dr, &got);
        if (got != expect)
            ok = 0;
    }
    index_map_free(im);
    loop_vars_free(vars, dr);
    shape_tracker_free(st);
    return ok;
}

static int test_permute_reshape_oracle(void) {
    int ok = 1;
    {
        int S[] = {2, 3, 4}, p[] = {2, 0, 1}, R[] = {4, 6};
        ok &= oracle_permute_reshape(S, 3, p, R, 2);
    }
    {
        int S[] = {2, 3, 4}, p[] = {1, 2, 0}, R[] = {24};
        ok &= oracle_permute_reshape(S, 3, p, R, 1);
    }
    {
        int S[] = {3, 5}, p[] = {1, 0}, R[] = {5, 3};
        ok &= oracle_permute_reshape(S, 2, p, R, 2);
    }
    {
        int S[] = {2, 2, 2}, p[] = {2, 1, 0}, R[] = {2, 4};
        ok &= oracle_permute_reshape(S, 3, p, R, 2);
    }
    return ok;
}

/* Merge must keep a mergeable reshape to one view, not stack a second one. An
 * expanded (non-contiguous) tensor reshaped within its contiguous runs is the
 * case the old code copied/stacked and the merge now collapses. */
static int test_merge_keeps_single_view(void) {
    int base[]       = {1, 4};
    ShapeTracker* st = shape_tracker_create(base, 2);
    int exp[]        = {3, 4};
    shape_tracker_expand(st, exp, 2);
    int r[] = {3, 2, 2};
    shape_tracker_reshape(st, r, 3);
    int ok = (st->num_views == 1) && check_against_ref(st);
    shape_tracker_free(st);
    return ok;
}

/* Symbolic-shape view: a dim is a variable S. Substituting a concrete S must
 * reproduce the concrete contiguous offset, including when a symbolic size sits
 * inside a stride (shape [.., S, ..] makes the outer strides symbolic). */
static int sym_case(const int* concrete, int ndim, int sym_axis) {
    SymExpr* S      = sym_var("S", 1, 100);
    SymExpr** shape = malloc((size_t)ndim * sizeof(SymExpr*));
    for (int i = 0; i < ndim; ++i)
        shape[i] = (i == sym_axis) ? S : sym_const(concrete[i]);

    STSymView* v  = st_sym_view_contiguous(shape, ndim);
    LoopVar* vars = loop_vars_create(concrete, ndim);
    SymExpr* raw  = schedule_sym_index(v, vars, ndim);
    SymExpr* idx  = sym_simplify(raw);

    const char* names[MAXD + 1];
    char nb[MAXD][16];
    for (int i = 0; i < ndim; ++i) {
        snprintf(nb[i], sizeof(nb[i]), "idx%d", i);
        names[i] = nb[i];
    }
    names[ndim] = "S";

    int64_t total = 1, cstride[MAXD];
    for (int i = ndim - 1; i >= 0; --i) {
        cstride[i] = total;
        total *= concrete[i];
    }

    int ok = 1;
    for (int64_t lin = 0; lin < total && ok; ++lin) {
        int64_t vals[MAXD + 1], rem = lin, expect = 0;
        for (int i = ndim - 1; i >= 0; --i) {
            vals[i] = rem % concrete[i];
            rem /= concrete[i];
            expect += vals[i] * cstride[i];
        }
        vals[ndim]  = concrete[sym_axis]; /* substitute S with its concrete size */
        int64_t got = 0;
        sym_eval(idx, names, vals, ndim + 1, &got);
        if (got != expect)
            ok = 0;
    }

    sym_expr_release(raw);
    sym_expr_release(idx);
    for (int i = 0; i < ndim; ++i)
        sym_expr_release(shape[i]); /* shape[sym_axis] is S; released here once */
    free(shape);
    loop_vars_free(vars, ndim);
    st_sym_view_free(v);
    return ok;
}

static int test_symbolic_shape(void) {
    int ok  = 1;
    int a[] = {4, 3};
    ok &= sym_case(a, 2, 1); /* [4, S], S on inner axis -> outer stride = S */
    int b[] = {2, 3, 4};
    ok &= sym_case(b, 3, 1); /* [2, S, 4], S in the middle -> dim0 stride = S*4 */
    int c[] = {2, 3, 4};
    ok &= sym_case(c, 3, 0); /* [S, 3, 4], S outermost */
    return ok;
}

int main(void) {
    cml_init();
    printf("=== ShapeTracker index composition ===\n");
    TEST(permute_reshape_oracle);
    TEST(merge_keeps_single_view);
    TEST(symbolic_shape);
    TEST(random_chains);
    cml_cleanup();
    return TEST_SUMMARY();
}
