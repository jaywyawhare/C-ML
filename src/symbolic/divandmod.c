#include "symbolic/divandmod.h"
#include <stdlib.h>
#include <limits.h>
#include <string.h>

/**
 * True if `e` is the constant `v`.
 * @param e (const SymExpr*)
 * @param v (int64_t)
 * @return (bool)
 */
static bool is_const(const SymExpr* e, int64_t v) {
    return e && e->type == SYM_CONST && e->const_val == v;
}

/**
 * True if `e` is any constant, writing its value to `out` when `out` is non-NULL.
 * @param e (const SymExpr*)
 * @param out (int64_t*)
 * @return (bool)
 */
static bool is_const_any(const SymExpr* e, int64_t* out) {
    if (!e || e->type != SYM_CONST)
        return false;
    if (out)
        *out = e->const_val;
    return true;
}

/**
 * Floor division rounding toward negative infinity; returns 0 on divide by zero.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t floordiv_i64(int64_t a, int64_t b) {
    if (b == 0)
        return 0;
    if (a == INT64_MIN && b == -1)
        return INT64_MAX;
    int64_t q = a / b;
    if ((a ^ b) < 0 && q * b != a)
        --q;
    return q;
}

/**
 * Ceiling division rounding toward positive infinity; returns 0 on divide by zero.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t ceildiv_i64(int64_t a, int64_t b) {
    if (b == 0)
        return 0;
    int64_t q = floordiv_i64(a, b);
    int64_t prod;
    bool exact = !__builtin_mul_overflow(q, b, &prod) && prod == a;
    return (q != INT64_MAX && !exact) ? q + 1 : q;
}

/**
 * Remainder normalized to the non-negative range [0, |b|); returns 0 on divide by zero.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t mod_pos_i64(int64_t a, int64_t b) {
    if (b == 0)
        return 0;
    if (b == -1)
        return 0;
    int64_t r = a % b;
    if (r < 0)
        r += (b > 0 ? b : -b);
    return r;
}

/**
 * Floor modulo for a positive divisor as truncating nodes: ((a % b) + b) % b.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
static SymExpr* floor_mod_node(SymExpr* a, SymExpr* b) {
    SymExpr* t = sym_mod(a, b);
    SymExpr* u = sym_add(t, b);
    SymExpr* r = sym_mod(u, b);
    sym_expr_release(t);
    sym_expr_release(u);
    return r;
}

/**
 * Floor division for a positive divisor as truncating nodes: (a - floor_mod(a, b)) / b.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
static SymExpr* floor_div_node(SymExpr* a, SymExpr* b) {
    if (sym_expr_min(a) >= 0)
        return sym_div(a, b);
    SymExpr* m    = floor_mod_node(a, b);
    SymExpr* neg1 = sym_const(-1);
    SymExpr* nm   = sym_mul(m, neg1);
    SymExpr* d    = sym_add(a, nm);
    SymExpr* r    = sym_div(d, b);
    sym_expr_release(m);
    sym_expr_release(neg1);
    sym_expr_release(nm);
    sym_expr_release(d);
    return r;
}

/**
 * Build a simplified floor-division node; NULL unless b is constant or provably positive.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_floordiv(SymExpr* a, SymExpr* b) {
    if (!a || !b)
        return NULL;

    int64_t av, bv;
    if (is_const(b, 0))
        return NULL;
    if (is_const_any(a, &av) && is_const_any(b, &bv))
        return sym_const(floordiv_i64(av, bv));
    if (sym_expr_min(b) <= 0)
        return NULL;

    if (is_const(b, 1)) {
        sym_expr_retain(a);
        return a;
    }

    if (is_const(a, 0))
        return sym_const(0);

    if (is_const_any(b, &bv) && bv > 0 && a->type == SYM_MUL) {
        int64_t cv;
        if (is_const_any(a->binop.right, &cv) && cv == bv) {
            sym_expr_retain(a->binop.left);
            return a->binop.left;
        }
        if (is_const_any(a->binop.left, &cv) && cv == bv) {
            sym_expr_retain(a->binop.right);
            return a->binop.right;
        }
    }

    if (is_const_any(b, &bv) && bv > 0 && a->type == SYM_ADD) {
        SymExpr* terms[2] = {a->binop.left, a->binop.right};
        for (int t = 0; t < 2; ++t) {
            SymExpr* term = terms[t];
            SymExpr* rest = terms[1 - t];
            int64_t cv;
            bool term_is_multiple = false;
            SymExpr* quotient     = NULL;
            if (is_const_any(term, &cv) && cv % bv == 0) {
                term_is_multiple = true;
                quotient         = sym_const(cv / bv);
            } else if (term->type == SYM_MUL) {
                if (is_const_any(term->binop.right, &cv) && cv % bv == 0) {
                    term_is_multiple = true;
                    SymExpr* q       = sym_const(cv / bv);
                    quotient         = sym_mul(term->binop.left, q);
                    sym_expr_release(q);
                } else if (is_const_any(term->binop.left, &cv) && cv % bv == 0) {
                    term_is_multiple = true;
                    SymExpr* q       = sym_const(cv / bv);
                    quotient         = sym_mul(q, term->binop.right);
                    sym_expr_release(q);
                }
            }
            if (term_is_multiple && quotient) {
                int64_t rmin = sym_expr_min(rest);
                int64_t rmax = sym_expr_max(rest);
                if (rmin >= 0 && rmax < bv) {
                    return quotient;
                }
                sym_expr_release(quotient);
            }
        }
    }

    if (is_const_any(b, &bv) && bv > 0 && a->type == SYM_DIV) {
        int64_t inner_b;
        int64_t prod;
        if (is_const_any(a->binop.right, &inner_b) && inner_b > 0 &&
            sym_expr_min(a->binop.left) >= 0 && !__builtin_mul_overflow(bv, inner_b, &prod)) {
            SymExpr* combined = sym_const(prod);
            SymExpr* result   = sym_floordiv(a->binop.left, combined);
            sym_expr_release(combined);
            return result;
        }
    }

    return floor_div_node(a, b);
}

/**
 * sym_floordiv against a constant divisor `b`.
 * @param a (SymExpr*)
 * @param b (int64_t)
 * @return (SymExpr*)
 */
SymExpr* sym_floordiv_const(SymExpr* a, int64_t b) {
    SymExpr* bc = sym_const(b);
    SymExpr* r  = sym_floordiv(a, bc);
    sym_expr_release(bc);
    return r;
}

/**
 * Ceiling-division node, built as floordiv(a + b - 1, b) so it inherits sym_floordiv's
 * simplifications; folds directly when both operands are constant.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_ceildiv(SymExpr* a, SymExpr* b) {
    if (!a || !b)
        return NULL;
    int64_t av, bv;
    if (is_const(b, 0))
        return NULL;
    if (is_const_any(a, &av) && is_const_any(b, &bv))
        return sym_const(ceildiv_i64(av, bv));

    SymExpr* neg1 = sym_const(-1);
    SymExpr* bm1  = sym_add(b, neg1);
    sym_expr_release(neg1);
    SymExpr* a_plus = sym_add(a, bm1);
    sym_expr_release(bm1);
    SymExpr* result = sym_floordiv(a_plus, b);
    sym_expr_release(a_plus);
    return result;
}

/**
 * sym_ceildiv against a constant divisor `b`.
 * @param a (SymExpr*)
 * @param b (int64_t)
 * @return (SymExpr*)
 */
SymExpr* sym_ceildiv_const(SymExpr* a, int64_t b) {
    SymExpr* bc = sym_const(b);
    SymExpr* r  = sym_ceildiv(a, bc);
    sym_expr_release(bc);
    return r;
}

/**
 * Build a simplified non-negative modulo node; NULL unless b is constant or provably positive.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_mod_pos(SymExpr* a, SymExpr* b) {
    if (!a || !b)
        return NULL;
    int64_t av, bv;
    if (is_const(b, 0))
        return NULL;
    if (is_const_any(a, &av) && is_const_any(b, &bv))
        return sym_const(mod_pos_i64(av, bv));
    if (sym_expr_min(b) <= 0)
        return NULL;

    if (is_const(b, 1))
        return sym_const(0);

    if (is_const(a, 0))
        return sym_const(0);

    if (is_const_any(b, &bv) && bv > 0 && a->type == SYM_MUL) {
        int64_t cv;
        if ((is_const_any(a->binop.right, &cv) && cv % bv == 0) ||
            (is_const_any(a->binop.left, &cv) && cv % bv == 0))
            return sym_const(0);
    }

    if (is_const_any(b, &bv) && bv > 0 && a->type == SYM_ADD) {
        SymExpr* terms[2] = {a->binop.left, a->binop.right};
        for (int t = 0; t < 2; ++t) {
            SymExpr* term = terms[t];
            SymExpr* rest = terms[1 - t];
            int64_t cv;
            bool divisible = false;
            if (is_const_any(term, &cv) && cv % bv == 0)
                divisible = true;
            else if (term->type == SYM_MUL) {
                if ((is_const_any(term->binop.right, &cv) && cv % bv == 0) ||
                    (is_const_any(term->binop.left, &cv) && cv % bv == 0))
                    divisible = true;
            }
            if (divisible) {
                int64_t rmin = sym_expr_min(rest);
                int64_t rmax = sym_expr_max(rest);
                if (rmin >= 0 && rmax < bv) {
                    sym_expr_retain(rest);
                    return rest;
                }

                return sym_mod_pos(rest, b);
            }
        }
    }

    if (is_const_any(b, &bv) && bv > 0) {
        int64_t amin = sym_expr_min(a);
        int64_t amax = sym_expr_max(a);
        if (amin >= 0 && amax < bv) {
            sym_expr_retain(a);
            return a;
        }
    }

    return sym_expr_min(a) >= 0 ? sym_mod(a, b) : floor_mod_node(a, b);
}

/**
 * sym_mod_pos against a constant modulus `b`.
 * @param a (SymExpr*)
 * @param b (int64_t)
 * @return (SymExpr*)
 */
SymExpr* sym_mod_pos_const(SymExpr* a, int64_t b) {
    SymExpr* bc = sym_const(b);
    SymExpr* r  = sym_mod_pos(a, bc);
    sym_expr_release(bc);
    return r;
}

/**
 * Conservatively decide whether `expr` is a guaranteed multiple of `divisor`:
 * a product needs one divisible factor, a sum needs every term divisible.
 * @param expr (const SymExpr*)
 * @param divisor (int64_t)
 * @return (bool)
 */
bool sym_divisible_by(const SymExpr* expr, int64_t divisor) {
    if (!expr || divisor == 0)
        return false;
    if (divisor == 1)
        return true;
    switch (expr->type) {
    case SYM_CONST:
        return expr->const_val % divisor == 0;
    case SYM_MUL: {
        int64_t cv;
        if (is_const_any(expr->binop.right, &cv) && cv % divisor == 0)
            return true;
        if (is_const_any(expr->binop.left, &cv) && cv % divisor == 0)
            return true;
        return sym_divisible_by(expr->binop.left, divisor) ||
               sym_divisible_by(expr->binop.right, divisor);
    }
    case SYM_ADD:
        return sym_divisible_by(expr->binop.left, divisor) &&
               sym_divisible_by(expr->binop.right, divisor);
    default:
        return false;
    }
}

/**
 * Whether `expr` divides exactly by `divisor`; thin alias for sym_divisible_by.
 * @param expr (const SymExpr*)
 * @param divisor (int64_t)
 * @return (bool)
 */
bool sym_divmod_exact(const SymExpr* expr, int64_t divisor) {
    return sym_divisible_by(expr, divisor);
}

/**
 * True if two expressions are structurally identical (vars match by name, as sym_eval binds).
 * @param a (const SymExpr*)
 * @param b (const SymExpr*)
 * @return (bool)
 */
static bool exprs_equal(const SymExpr* a, const SymExpr* b) {
    if (a == b)
        return true;
    if (!a || !b || a->type != b->type)
        return false;
    switch (a->type) {
    case SYM_CONST:
        return a->const_val == b->const_val;
    case SYM_VAR:
        return strcmp(a->var.name, b->var.name) == 0;
    default:
        return exprs_equal(a->binop.left, b->binop.left) &&
               exprs_equal(a->binop.right, b->binop.right);
    }
}

/**
 * If `mul` is `(X // c) * c` or `c * (X // c)` for a constant c, return (X, c).
 * @param mul (const SymExpr*)
 * @param x_out (const SymExpr**)
 * @param c_out (int64_t*)
 * @return (bool)
 */
static bool match_quotient_times_divisor(const SymExpr* mul, const SymExpr** x_out,
                                         int64_t* c_out) {
    if (!mul || mul->type != SYM_MUL)
        return false;
    const SymExpr* ops[2] = {mul->binop.left, mul->binop.right};
    for (int i = 0; i < 2; i++) {
        int64_t c;
        const SymExpr* other = ops[1 - i];
        if (!is_const_any(ops[i], &c) || c == 0)
            continue;
        if (other && other->type == SYM_DIV && is_const(other->binop.right, c)) {
            *x_out = other->binop.left;
            *c_out = c;
            return true;
        }
    }
    return false;
}

/**
 * Recover a flattened index: `(X % c) + (X // c) * c` is just `X` for c != 0.
 * Returns X retained on a match, NULL otherwise. Either addend order is handled.
 * @param l (SymExpr*)
 * @param r (SymExpr*)
 * @return (SymExpr*)
 */
static SymExpr* try_divmod_recombine(SymExpr* l, SymExpr* r) {
    SymExpr* sides[2] = {l, r};
    for (int i = 0; i < 2; i++) {
        SymExpr* mod_side = sides[i];
        SymExpr* mul_side = sides[1 - i];
        if (!mod_side || mod_side->type != SYM_MOD)
            continue;
        int64_t mc;
        if (!is_const_any(mod_side->binop.right, &mc) || mc == 0)
            continue;
        const SymExpr* qx = NULL;
        int64_t qc        = 0;
        if (!match_quotient_times_divisor(mul_side, &qx, &qc))
            continue;
        if (qc == mc && exprs_equal(mod_side->binop.left, qx)) {
            SymExpr* x = mod_side->binop.left;
            sym_expr_retain(x);
            return x;
        }
    }
    return NULL;
}

/**
 * True when truncating and floor division agree: a >= 0 and b > 0 over all bounds.
 * @param a (const SymExpr*)
 * @param b (const SymExpr*)
 * @return (bool)
 */
static bool trunc_is_floor(const SymExpr* a, const SymExpr* b) {
    return sym_expr_min(a) >= 0 && sym_expr_min(b) > 0;
}

/**
 * Rebuild an expression bottom-up, routing DIV/MOD through the divisibility-aware builders.
 * @param e (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_simplify_divmod(SymExpr* e) {
    if (!e)
        return NULL;

    if (e->type == SYM_ADD || e->type == SYM_MUL || e->type == SYM_DIV || e->type == SYM_MOD ||
        e->type == SYM_MIN || e->type == SYM_MAX) {
        SymExpr* sl = sym_simplify_divmod(e->binop.left);
        SymExpr* sr = sym_simplify_divmod(e->binop.right);

        SymExpr* rebuilt = NULL;
        switch (e->type) {
        case SYM_ADD: {
            SymExpr* recombined = try_divmod_recombine(sl, sr);
            if (recombined) {
                sym_expr_release(sl);
                sym_expr_release(sr);
                return recombined;
            }
            rebuilt = sym_add(sl, sr);
            break;
        }
        case SYM_MUL:
            rebuilt = sym_mul(sl, sr);
            break;
        case SYM_DIV:
            rebuilt = trunc_is_floor(sl, sr) ? sym_floordiv(sl, sr) : sym_div(sl, sr);
            break;
        case SYM_MOD:
            rebuilt = trunc_is_floor(sl, sr) ? sym_mod_pos(sl, sr) : sym_mod(sl, sr);
            break;
        case SYM_MIN:
            rebuilt = sym_min_expr(sl, sr);
            break;
        case SYM_MAX:
            rebuilt = sym_max_expr(sl, sr);
            break;
        default:
            break;
        }
        sym_expr_release(sl);
        sym_expr_release(sr);
        if (rebuilt)
            return rebuilt;
    }
    sym_expr_retain(e);
    return e;
}

/**
 * Alternate sym_simplify and sym_simplify_divmod to a fixed point (at most 8 passes),
 * comparing rendered string forms to detect convergence. Caller releases the result.
 * @param e (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_simplify_full(SymExpr* e) {
    if (!e)
        return NULL;
    SymExpr* prev = NULL;
    sym_expr_retain(e);
    SymExpr* cur = e;

    for (int iter = 0; iter < 8; ++iter) {
        SymExpr* s1 = sym_simplify(cur);
        SymExpr* s2 = sym_simplify_divmod(s1);
        sym_expr_release(s1);

        if (prev) {
            char buf_cur[256] = {0}, buf_prv[256] = {0};
            sym_expr_to_string(s2, buf_cur, sizeof(buf_cur));
            sym_expr_to_string(prev, buf_prv, sizeof(buf_prv));
            sym_expr_release(prev);
            prev = s2;
            if (strcmp(buf_cur, buf_prv) == 0)
                break;
        } else {
            prev = s2;
        }
        sym_expr_release(cur);
        sym_expr_retain(prev);
        cur = prev;
    }
    sym_expr_release(cur);
    return prev;
}
