#include "symbolic/symbolic.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>
#include <stdatomic.h>

static _Atomic int g_var_id_counter = 0;

/**
 * Allocate a zeroed expression node of `type` with its reference count set to 1.
 * @param type (SymExprType)
 * @return (SymExpr*)
 */
static SymExpr* sym_alloc(SymExprType type) {
    SymExpr* e = (SymExpr*)calloc(1, sizeof(SymExpr));
    if (!e)
        return NULL;
    e->type      = type;
    e->ref_count = 1;
    return e;
}

/**
 * Signed 64-bit minimum.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t i64_min(int64_t a, int64_t b) { return a < b ? a : b; }
/**
 * Signed 64-bit maximum.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t i64_max(int64_t a, int64_t b) { return a > b ? a : b; }

/**
 * Saturating signed 64-bit addition.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t i64_sat_add(int64_t a, int64_t b) {
    int64_t r;
    if (__builtin_add_overflow(a, b, &r))
        return b > 0 ? INT64_MAX : INT64_MIN;
    return r;
}

/**
 * Saturating signed 64-bit multiplication.
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t i64_sat_mul(int64_t a, int64_t b) {
    int64_t r;
    if (__builtin_mul_overflow(a, b, &r))
        return ((a < 0) != (b < 0)) ? INT64_MIN : INT64_MAX;
    return r;
}

/**
 * Saturating truncating signed 64-bit division (b != 0).
 * @param a (int64_t)
 * @param b (int64_t)
 * @return (int64_t)
 */
static int64_t i64_sat_div(int64_t a, int64_t b) {
    if (a == INT64_MIN && b == -1)
        return INT64_MAX;
    return a / b;
}

/**
 * Largest |b| over the interval [b_min, b_max], saturated to INT64_MAX.
 * @param b_min (int64_t)
 * @param b_max (int64_t)
 * @return (int64_t)
 */
static int64_t i64_abs_max(int64_t b_min, int64_t b_max) {
    int64_t lo = b_min == INT64_MIN ? INT64_MAX : (b_min < 0 ? -b_min : b_min);
    int64_t hi = b_max == INT64_MIN ? INT64_MAX : (b_max < 0 ? -b_max : b_max);
    return i64_max(lo, hi);
}

/**
 * Fold a binary op over two concrete operands into `out`. Returns 1 on success and
 * 0 for division/modulo by zero or an op type that cannot be folded here.
 * @param type (SymExprType)
 * @param left (int64_t)
 * @param right (int64_t)
 * @param out (int64_t*)
 * @return (int)
 */
static int sym_fold_binop(SymExprType type, int64_t left, int64_t right, int64_t* out) {
    if (!out)
        return 0;
    switch (type) {
    case SYM_ADD:
        return !__builtin_add_overflow(left, right, out);
    case SYM_MUL:
        return !__builtin_mul_overflow(left, right, out);
    case SYM_DIV:
        if (right == 0 || (left == INT64_MIN && right == -1))
            return 0;
        *out = left / right;
        return 1;
    case SYM_MOD:
        if (right == 0 || (left == INT64_MIN && right == -1))
            return 0;
        *out = left % right;
        return 1;
    case SYM_MIN:
        *out = i64_min(left, right);
        return 1;
    case SYM_MAX:
        *out = i64_max(left, right);
        return 1;
    default:
        return 0;
    }
}

/**
 * Build a constant-valued expression node.
 * @param value (int64_t)
 * @return (SymExpr*)
 */
SymExpr* sym_const(int64_t value) {
    SymExpr* e = sym_alloc(SYM_CONST);
    if (e)
        e->const_val = value;
    return e;
}

/**
 * Build a named variable bounded by [vmin, vmax], tagged with a process-unique id.
 * @param name (const char*)
 * @param vmin (int64_t)
 * @param vmax (int64_t)
 * @return (SymExpr*)
 */
SymExpr* sym_var(const char* name, int64_t vmin, int64_t vmax) {
    if (!name)
        return NULL;
    SymExpr* e = sym_alloc(SYM_VAR);
    if (!e)
        return NULL;
    strncpy(e->var.name, name, sizeof(e->var.name) - 1);
    e->var.name[sizeof(e->var.name) - 1] = '\0';
    e->var.vmin                          = vmin;
    e->var.vmax                          = vmax;
    e->var.id                            = atomic_fetch_add(&g_var_id_counter, 1);
    return e;
}

/**
 * Build a binary-op node, constant-folding when both operands are constants.
 * @param type (SymExprType)
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
static SymExpr* sym_binop(SymExprType type, SymExpr* a, SymExpr* b) {
    if (!a || !b)
        return NULL;

    if (a->type == SYM_CONST && b->type == SYM_CONST) {
        int64_t result;
        if (sym_fold_binop(type, a->const_val, b->const_val, &result))
            return sym_const(result);
        return NULL;
    }

    SymExpr* e = sym_alloc(type);
    if (!e)
        return NULL;
    sym_expr_retain(a);
    sym_expr_retain(b);
    e->binop.left  = a;
    e->binop.right = b;
    return e;
}

/**
 * Symbolic addition a + b.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_add(SymExpr* a, SymExpr* b) { return sym_binop(SYM_ADD, a, b); }
/**
 * Symbolic multiplication a * b.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_mul(SymExpr* a, SymExpr* b) { return sym_binop(SYM_MUL, a, b); }
/**
 * Symbolic truncating division a / b.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_div(SymExpr* a, SymExpr* b) { return sym_binop(SYM_DIV, a, b); }
/**
 * Symbolic remainder a % b.
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_mod(SymExpr* a, SymExpr* b) { return sym_binop(SYM_MOD, a, b); }
/**
 * Symbolic minimum min(a, b).
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_min_expr(SymExpr* a, SymExpr* b) { return sym_binop(SYM_MIN, a, b); }
/**
 * Symbolic maximum max(a, b).
 * @param a (SymExpr*)
 * @param b (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_max_expr(SymExpr* a, SymExpr* b) { return sym_binop(SYM_MAX, a, b); }

/**
 * Lower bound of an expression over its variable ranges via interval arithmetic.
 * @param e (const SymExpr*)
 * @return (int64_t)
 */
int64_t sym_expr_min(const SymExpr* e) {
    if (!e)
        return 0;
    switch (e->type) {
    case SYM_CONST:
        return e->const_val;
    case SYM_VAR:
        return e->var.vmin;
    case SYM_ADD:
        return i64_sat_add(sym_expr_min(e->binop.left), sym_expr_min(e->binop.right));
    case SYM_MUL: {
        int64_t a_min = sym_expr_min(e->binop.left);
        int64_t a_max = sym_expr_max(e->binop.left);
        int64_t b_min = sym_expr_min(e->binop.right);
        int64_t b_max = sym_expr_max(e->binop.right);
        int64_t p1 = i64_sat_mul(a_min, b_min), p2 = i64_sat_mul(a_min, b_max);
        int64_t p3 = i64_sat_mul(a_max, b_min), p4 = i64_sat_mul(a_max, b_max);
        return i64_min(i64_min(p1, p2), i64_min(p3, p4));
    }
    case SYM_DIV: {
        int64_t b_min = sym_expr_min(e->binop.right);
        int64_t b_max = sym_expr_max(e->binop.right);
        int64_t a_min = sym_expr_min(e->binop.left);
        int64_t a_max = sym_expr_max(e->binop.left);
        if (b_min <= 0 && b_max >= 0)
            return INT64_MIN;
        int64_t p1 = i64_sat_div(a_min, b_min), p2 = i64_sat_div(a_min, b_max);
        int64_t p3 = i64_sat_div(a_max, b_min), p4 = i64_sat_div(a_max, b_max);
        return i64_min(i64_min(p1, p2), i64_min(p3, p4));
    }
    case SYM_MOD: {
        int64_t m = i64_abs_max(sym_expr_min(e->binop.right), sym_expr_max(e->binop.right));
        if (m <= 0)
            return 0;
        int64_t a_min = sym_expr_min(e->binop.left);
        if (a_min >= 0)
            return 0;
        return i64_max(a_min, -(m - 1));
    }
    case SYM_MIN:
        return i64_min(sym_expr_min(e->binop.left), sym_expr_min(e->binop.right));
    case SYM_MAX:
        return i64_max(sym_expr_min(e->binop.left), sym_expr_min(e->binop.right));
    }
    return 0;
}

/**
 * Upper bound of an expression over its variable ranges via interval arithmetic.
 * @param e (const SymExpr*)
 * @return (int64_t)
 */
int64_t sym_expr_max(const SymExpr* e) {
    if (!e)
        return 0;
    switch (e->type) {
    case SYM_CONST:
        return e->const_val;
    case SYM_VAR:
        return e->var.vmax;
    case SYM_ADD:
        return i64_sat_add(sym_expr_max(e->binop.left), sym_expr_max(e->binop.right));
    case SYM_MUL: {
        int64_t a_min = sym_expr_min(e->binop.left);
        int64_t a_max = sym_expr_max(e->binop.left);
        int64_t b_min = sym_expr_min(e->binop.right);
        int64_t b_max = sym_expr_max(e->binop.right);
        int64_t p1 = i64_sat_mul(a_min, b_min), p2 = i64_sat_mul(a_min, b_max);
        int64_t p3 = i64_sat_mul(a_max, b_min), p4 = i64_sat_mul(a_max, b_max);
        return i64_max(i64_max(p1, p2), i64_max(p3, p4));
    }
    case SYM_DIV: {
        int64_t b_min = sym_expr_min(e->binop.right);
        int64_t b_max = sym_expr_max(e->binop.right);
        int64_t a_min = sym_expr_min(e->binop.left);
        int64_t a_max = sym_expr_max(e->binop.left);
        if (b_min <= 0 && b_max >= 0)
            return INT64_MAX;
        int64_t p1 = i64_sat_div(a_min, b_min), p2 = i64_sat_div(a_min, b_max);
        int64_t p3 = i64_sat_div(a_max, b_min), p4 = i64_sat_div(a_max, b_max);
        return i64_max(i64_max(p1, p2), i64_max(p3, p4));
    }
    case SYM_MOD: {
        int64_t m = i64_abs_max(sym_expr_min(e->binop.right), sym_expr_max(e->binop.right));
        if (m <= 0)
            return 0;
        int64_t a_max_val = sym_expr_max(e->binop.left);
        if (a_max_val > 0)
            return i64_min(a_max_val, m - 1);
        return 0;
    }
    case SYM_MIN:
        return i64_min(sym_expr_max(e->binop.left), sym_expr_max(e->binop.right));
    case SYM_MAX:
        return i64_max(sym_expr_max(e->binop.left), sym_expr_max(e->binop.right));
    }
    return 0;
}

/**
 * Evaluate an expression with the given variable bindings; returns 0 or -1.
 * @param e (const SymExpr*)
 * @param var_names (const char**)
 * @param values (const int64_t*)
 * @param num_vars (int)
 * @param out (int64_t*)
 * @return (int)
 */
int sym_eval(const SymExpr* e, const char** var_names, const int64_t* values, int num_vars,
             int64_t* out) {
    if (!e || !out)
        return -1;
    switch (e->type) {
    case SYM_CONST:
        *out = e->const_val;
        return 0;
    case SYM_VAR:
        for (int i = 0; i < num_vars; i++) {
            if (var_names[i] && strcmp(var_names[i], e->var.name) == 0) {
                *out = values[i];
                return 0;
            }
        }
        return -1;
    case SYM_ADD:
    case SYM_MUL:
    case SYM_DIV:
    case SYM_MOD:
    case SYM_MIN:
    case SYM_MAX: {
        int64_t left, right;
        if (sym_eval(e->binop.left, var_names, values, num_vars, &left) != 0)
            return -1;
        if (sym_eval(e->binop.right, var_names, values, num_vars, &right) != 0)
            return -1;
        return sym_fold_binop(e->type, left, right, out) ? 0 : -1;
    }
    }
    return -1;
}

/**
 * Return a freshly-owned simplified expression: recursively folds constant subtrees
 * and applies identity rules (x+0, x*1, x*0, x/1, 0/x, x%1). Caller releases the result.
 * @param e (SymExpr*)
 * @return (SymExpr*)
 */
SymExpr* sym_simplify(SymExpr* e) {
    if (!e)
        return NULL;

    if (e->type == SYM_CONST || e->type == SYM_VAR) {
        sym_expr_retain(e);
        return e;
    }

    SymExpr* left  = sym_simplify(e->binop.left);
    SymExpr* right = sym_simplify(e->binop.right);
    if (!left || !right) {
        if (left)
            sym_expr_release(left);
        if (right)
            sym_expr_release(right);
        return NULL;
    }

    if (left->type == SYM_CONST && right->type == SYM_CONST) {
        int64_t result;
        bool valid = sym_fold_binop(e->type, left->const_val, right->const_val, &result);
        sym_expr_release(left);
        sym_expr_release(right);
        if (valid)
            return sym_const(result);
        return NULL;
    }

    switch (e->type) {
    case SYM_ADD:
        if (left->type == SYM_CONST && left->const_val == 0) {
            sym_expr_release(left);
            return right;
        }
        if (right->type == SYM_CONST && right->const_val == 0) {
            sym_expr_release(right);
            return left;
        }
        break;
    case SYM_MUL:
        if (left->type == SYM_CONST && left->const_val == 1) {
            sym_expr_release(left);
            return right;
        }
        if (right->type == SYM_CONST && right->const_val == 1) {
            sym_expr_release(right);
            return left;
        }
        if (left->type == SYM_CONST && left->const_val == 0) {
            sym_expr_release(right);
            return left;
        }
        if (right->type == SYM_CONST && right->const_val == 0) {
            sym_expr_release(left);
            return right;
        }
        break;
    case SYM_DIV:
        if (right->type == SYM_CONST && right->const_val == 1) {
            sym_expr_release(right);
            return left;
        }
        if (left->type == SYM_CONST && left->const_val == 0) {
            sym_expr_release(right);
            return left;
        }
        if (right->type == SYM_CONST && right->const_val > 0 && sym_expr_min(left) >= 0 &&
            sym_expr_max(left) < right->const_val) {
            sym_expr_release(left);
            sym_expr_release(right);
            return sym_const(0);
        }
        break;
    case SYM_MOD:
        if (right->type == SYM_CONST && right->const_val == 1) {
            sym_expr_release(left);
            sym_expr_release(right);
            return sym_const(0);
        }
        if (right->type == SYM_CONST && right->const_val > 0 && sym_expr_min(left) >= 0 &&
            sym_expr_max(left) < right->const_val) {
            sym_expr_release(right);
            return left;
        }
        break;
    default:
        break;
    }

    SymExpr* out = sym_alloc(e->type);
    if (!out) {
        sym_expr_release(left);
        sym_expr_release(right);
        return NULL;
    }
    out->binop.left  = left;
    out->binop.right = right;

    int64_t lo = sym_expr_min(out), hi = sym_expr_max(out);
    if (lo == hi && lo != INT64_MIN && lo != INT64_MAX) {
        SymExpr* folded = sym_const(lo);
        if (folded) {
            sym_expr_release(out);
            return folded;
        }
    }
    return out;
}

/**
 * Increment the expression's reference count.
 * @param e (SymExpr*)
 * @return (void)
 */
void sym_expr_retain(SymExpr* e) {
    if (e)
        e->ref_count++;
}

/**
 * Drop one reference; frees the node and recursively releases children at zero.
 * @param e (SymExpr*)
 * @return (void)
 */
void sym_expr_release(SymExpr* e) {
    if (!e)
        return;
    if (--e->ref_count > 0)
        return;

    if (e->type != SYM_CONST && e->type != SYM_VAR) {
        sym_expr_release(e->binop.left);
        sym_expr_release(e->binop.right);
    }
    free(e);
}

/**
 * Render the expression into `buf`; binary ops print infix as "(a op b)" while min/max
 * print as "min(a, b)". Returns the snprintf length (bytes that would be written).
 * @param e (const SymExpr*)
 * @param buf (char*)
 * @param buf_size (int)
 * @return (int)
 */
int sym_expr_to_string(const SymExpr* e, char* buf, int buf_size) {
    if (!e || !buf || buf_size <= 0)
        return 0;

    switch (e->type) {
    case SYM_CONST:
        return snprintf(buf, (size_t)buf_size, "%lld", (long long)e->const_val);
    case SYM_VAR:
        return snprintf(buf, (size_t)buf_size, "%s", e->var.name);
    default: {
        const char* op;
        switch (e->type) {
        case SYM_ADD:
            op = "+";
            break;
        case SYM_MUL:
            op = "*";
            break;
        case SYM_DIV:
            op = "/";
            break;
        case SYM_MOD:
            op = "%";
            break;
        case SYM_MIN:
            op = "min";
            break;
        case SYM_MAX:
            op = "max";
            break;
        default:
            op = "?";
            break;
        }

        char left_buf[256], right_buf[256];
        sym_expr_to_string(e->binop.left, left_buf, sizeof(left_buf));
        sym_expr_to_string(e->binop.right, right_buf, sizeof(right_buf));

        if (e->type == SYM_MIN || e->type == SYM_MAX) {
            return snprintf(buf, (size_t)buf_size, "%s(%s, %s)", op, left_buf, right_buf);
        }
        return snprintf(buf, (size_t)buf_size, "(%s %s %s)", left_buf, op, right_buf);
    }
    }
}

/**
 * Wrap a fixed integer extent as a concrete (non-symbolic) dimension.
 * @param value (int)
 * @return (SymDim)
 */
SymDim sym_dim_concrete(int value) {
    SymDim d;
    d.is_symbolic = false;
    d.concrete    = value;
    return d;
}

/**
 * Wrap an expression as a symbolic dimension, retaining a reference to it.
 * @param expr (SymExpr*)
 * @return (SymDim)
 */
SymDim sym_dim_symbolic(SymExpr* expr) {
    SymDim d;
    d.is_symbolic = true;
    d.expr        = expr;
    if (expr)
        sym_expr_retain(expr);
    return d;
}

/**
 * Release the expression backing a symbolic dimension, if any, and clear it.
 * @param dim (SymDim*)
 * @return (void)
 */
void sym_dim_release(SymDim* dim) {
    if (dim && dim->is_symbolic && dim->expr) {
        sym_expr_release(dim->expr);
        dim->expr = NULL;
    }
}

/**
 * Build a shape of `ndim` concrete dimensions from a plain int array.
 * @param dims (const int*)
 * @param ndim (int)
 * @return (SymShape*)
 */
SymShape* sym_shape_from_concrete(const int* dims, int ndim) {
    if (!dims || ndim <= 0)
        return NULL;

    SymShape* s = (SymShape*)calloc(1, sizeof(SymShape));
    if (!s)
        return NULL;
    s->dims = (SymDim*)calloc((size_t)ndim, sizeof(SymDim));
    if (!s->dims) {
        free(s);
        return NULL;
    }

    s->ndim      = ndim;
    s->ref_count = 1;
    for (int i = 0; i < ndim; i++) {
        s->dims[i] = sym_dim_concrete(dims[i]);
    }
    return s;
}

/**
 * Broadcast two symbolic shapes NumPy-style; NULL if incompatible.
 * @param a (const SymShape*)
 * @param b (const SymShape*)
 * @return (SymShape*)
 */
SymShape* sym_shape_broadcast(const SymShape* a, const SymShape* b) {
    if (!a || !b)
        return NULL;

    int max_ndim  = a->ndim > b->ndim ? a->ndim : b->ndim;
    SymShape* out = (SymShape*)calloc(1, sizeof(SymShape));
    if (!out)
        return NULL;
    out->dims = (SymDim*)calloc((size_t)max_ndim, sizeof(SymDim));
    if (!out->dims) {
        free(out);
        return NULL;
    }
    out->ndim      = max_ndim;
    out->ref_count = 1;

    for (int i = 0; i < max_ndim; i++) {
        int ai = i - (max_ndim - a->ndim);
        int bi = i - (max_ndim - b->ndim);

        bool a_present = (ai >= 0 && ai < a->ndim);
        bool b_present = (bi >= 0 && bi < b->ndim);

        if (!a_present) {
            if (b->dims[bi].is_symbolic) {
                out->dims[i] = sym_dim_symbolic(b->dims[bi].expr);
            } else {
                out->dims[i] = sym_dim_concrete(b->dims[bi].concrete);
            }
        } else if (!b_present) {
            if (a->dims[ai].is_symbolic) {
                out->dims[i] = sym_dim_symbolic(a->dims[ai].expr);
            } else {
                out->dims[i] = sym_dim_concrete(a->dims[ai].concrete);
            }
        } else {
            bool a_sym = a->dims[ai].is_symbolic;
            bool b_sym = b->dims[bi].is_symbolic;

            if (!a_sym && !b_sym) {
                int av = a->dims[ai].concrete;
                int bv = b->dims[bi].concrete;
                if (av == bv) {
                    out->dims[i] = sym_dim_concrete(av);
                } else if (av == 1) {
                    out->dims[i] = sym_dim_concrete(bv);
                } else if (bv == 1) {
                    out->dims[i] = sym_dim_concrete(av);
                } else {
                    sym_shape_release(out);
                    return NULL;
                }
            } else if (!a_sym && a->dims[ai].concrete == 1) {
                if (b_sym) {
                    out->dims[i] = sym_dim_symbolic(b->dims[bi].expr);
                } else {
                    out->dims[i] = sym_dim_concrete(b->dims[bi].concrete);
                }
            } else if (!b_sym && b->dims[bi].concrete == 1) {
                if (a_sym) {
                    out->dims[i] = sym_dim_symbolic(a->dims[ai].expr);
                } else {
                    out->dims[i] = sym_dim_concrete(a->dims[ai].concrete);
                }
            } else if (a_sym && b_sym) {
                SymExpr* mx  = sym_max_expr(a->dims[ai].expr, b->dims[bi].expr);
                out->dims[i] = sym_dim_symbolic(mx);
                sym_expr_release(mx);
            } else {
                SymExpr* sym_e = a_sym ? a->dims[ai].expr : b->dims[bi].expr;
                out->dims[i]   = sym_dim_symbolic(sym_e);
            }
        }
    }

    return out;
}

/**
 * Resolve every dimension to a concrete int using the variable table, writing results
 * into `out_dims`. Returns 0 on success, or -1 if a symbolic dim fails to evaluate.
 * @param shape (const SymShape*)
 * @param var_names (const char**)
 * @param values (const int64_t*)
 * @param num_vars (int)
 * @param out_dims (int*)
 * @return (int)
 */
int sym_shape_eval(const SymShape* shape, const char** var_names, const int64_t* values,
                   int num_vars, int* out_dims) {
    if (!shape || !out_dims)
        return -1;

    for (int i = 0; i < shape->ndim; i++) {
        if (shape->dims[i].is_symbolic) {
            int64_t val;
            if (sym_eval(shape->dims[i].expr, var_names, values, num_vars, &val) != 0 ||
                val < INT_MIN || val > INT_MAX)
                return -1;
            out_dims[i] = (int)val;
        } else {
            out_dims[i] = shape->dims[i].concrete;
        }
    }
    return 0;
}

/**
 * Render the shape as "(d0, d1, ...)" into `buf`; returns total chars written.
 * @param shape (const SymShape*)
 * @param buf (char*)
 * @param buf_size (int)
 * @return (int)
 */
int sym_shape_to_string(const SymShape* shape, char* buf, int buf_size) {
    if (!shape || !buf || buf_size <= 0)
        return 0;

    int written = 0;
#define SHAPE_REM() (written < buf_size ? buf_size - written : 0)
#define SHAPE_DST() (written < buf_size ? buf + written : NULL)
    written += snprintf(SHAPE_DST(), (size_t)SHAPE_REM(), "(");

    for (int i = 0; i < shape->ndim; i++) {
        if (i > 0)
            written += snprintf(SHAPE_DST(), (size_t)SHAPE_REM(), ", ");

        if (shape->dims[i].is_symbolic) {
            if (SHAPE_REM() > 0)
                written += sym_expr_to_string(shape->dims[i].expr, buf + written, SHAPE_REM());
        } else {
            written += snprintf(SHAPE_DST(), (size_t)SHAPE_REM(), "%d", shape->dims[i].concrete);
        }
    }

    written += snprintf(SHAPE_DST(), (size_t)SHAPE_REM(), ")");
#undef SHAPE_REM
#undef SHAPE_DST
    return written;
}

/**
 * Increment the shape's reference count.
 * @param shape (SymShape*)
 * @return (void)
 */
void sym_shape_retain(SymShape* shape) {
    if (shape)
        shape->ref_count++;
}

/**
 * Drop one reference; releases each dim and frees the shape at zero.
 * @param shape (SymShape*)
 * @return (void)
 */
void sym_shape_release(SymShape* shape) {
    if (!shape)
        return;
    if (--shape->ref_count > 0)
        return;

    for (int i = 0; i < shape->ndim; i++) {
        sym_dim_release(&shape->dims[i]);
    }
    free(shape->dims);
    free(shape);
}
