#include "alloc/cml_allocator.h"
#include "backend/blas.h"
#include "core/logging.h"
#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "tensor/dtype_access.h"
#include "tensor/numeric_internal.h"
#include "tensor/tensor.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#define LAPACK_MIN_ORDER 64
#define LAPACK_MIN_SPECTRAL 32

/** True when all n entries of x are finite. */
static bool all_finite(const double* x, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isfinite(x[i]))
            return false;
    return true;
}

/** Transpose an n-by-n buffer in place. */
static void transpose_square(double* a, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++) {
            double t             = a[(size_t)i * n + j];
            a[(size_t)i * n + j] = a[(size_t)j * n + i];
            a[(size_t)j * n + i] = t;
        }
}

/**
 * True when t is an n-by-n matrix, logging on behalf of op otherwise.
 * @param t (Tensor*)
 * @param op (const char*)
 * @return (bool)
 */
static bool is_square(Tensor* t, const char* op) {
    if (t && t->ndim == 2 && t->shape[0] == t->shape[1] && t->shape[0] > 0)
        return true;
    LOG_ERROR("%s: input must be a square matrix", op);
    return false;
}

/**
 * True when b is a right-hand side [rows] or [rows, k], logging on behalf of op otherwise.
 * @param b (Tensor*)
 * @param rows (int)
 * @param op (const char*)
 * @return (bool)
 */
static bool is_rhs(Tensor* b, int rows, const char* op) {
    if (b && (b->ndim == 1 || b->ndim == 2) && b->shape[0] == rows && b->numel > 0)
        return true;
    LOG_ERROR("%s: b must be [%d] or [%d, k] matching A", op, rows, rows);
    return false;
}

/**
 * Bring two operands to one shared floating-point dtype in place; false on failure.
 * @param a (Tensor**)
 * @param b (Tensor**)
 * @return (bool)
 */
static bool same_float(Tensor** a, Tensor** b) {
    *a = num_float(*a);
    *b = num_float(*b);
    if (!*a || !*b)
        return false;
    DType dt = cml_promote_dtype((*a)->dtype, (*b)->dtype);
    *a       = (*a)->dtype == dt ? *a : uop_cast(*a, dt);
    *b       = (*b)->dtype == dt ? *b : uop_cast(*b, dt);
    return *a && *b;
}

/**
 * Fresh n-by-n identity buffer.
 * @param n (int)
 * @return (double*)
 */
static double* identity(int n) {
    double* out = cml_calloc((size_t)n * n, sizeof(double));
    for (int i = 0; out && i < n; i++)
        out[(size_t)i * n + i] = 1.0;
    return out;
}

/**
 * C = A B for row-major buffers of shape [m, k] and [k, n].
 * @param A (const double*)
 * @param B (const double*)
 * @param C (double*)
 * @param m (int)
 * @param k (int)
 * @param n (int)
 * @return (void)
 */
static void host_matmul(const double* A, const double* B, double* C, int m, int k, int n) {
    memset(C, 0, (size_t)m * n * sizeof(double));
    for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++) {
            double v = A[(size_t)i * k + p];
            for (int j = 0; j < n; j++)
                C[(size_t)i * n + j] += v * B[(size_t)p * n + j];
        }
}

/**
 * Subtract f * x from y.
 * @param y (double*)
 * @param x (const double*)
 * @param f (double)
 * @param n (int)
 * @return (void)
 */
static void sub_scaled(double* restrict y, const double* restrict x, double f, int n) {
    for (int i = 0; i < n; i++)
        y[i] -= f * x[i];
}

/** lu_decompose through LAPACK dgetrf; returns 1, leaving a untouched, if LAPACK cannot decide. */
static int lu_lapack(double* a, int n, int* piv, double* sign) {
    if (n < LAPACK_MIN_ORDER || !all_finite(a, (size_t)n * n))
        return 1;
    size_t bytes = (size_t)n * n * sizeof(double);
    int* swaps   = cml_malloc((size_t)n * sizeof(int));
    double* kept = cml_malloc(bytes);
    bool ok      = swaps && kept;
    if (ok) {
        memcpy(kept, a, bytes);
        transpose_square(a, n);
        ok = cml_blas_dgetrf(a, n, swaps) == 0;
        transpose_square(a, n);
        double top = 0.0, low = INFINITY;
        for (int i = 0; ok && i < n; i++) {
            low = fmin(low, fabs(a[(size_t)i * n + i]));
            for (int j = i; j < n; j++)
                top = fmax(top, fabs(a[(size_t)i * n + j]));
        }
        ok = ok && low > top * n * DBL_EPSILON;
        if (!ok)
            memcpy(a, kept, bytes);
    }
    for (int i = 0; ok && i < n; i++) {
        int p = swaps[i] - 1;
        if (p != i) {
            int t  = piv[i];
            piv[i] = piv[p];
            piv[p] = t;
            *sign  = -*sign;
        }
    }
    cml_free(swaps);
    cml_free(kept);
    return ok ? 0 : 1;
}

/**
 * Factor a in place into L and U with partial pivoting; returns -1 if it is singular.
 * @param a (double*)
 * @param n (int)
 * @param piv (int*) - receives the row permutation
 * @param sign (double*) - receives its parity
 * @return (int)
 */
static int lu_decompose(double* a, int n, int* piv, double* sign) {
    *sign = 1.0;
    for (int i = 0; i < n; i++)
        piv[i] = i;
    int done = lu_lapack(a, n, piv, sign);
    if (done <= 0)
        return done;
    for (int col = 0; col < n; col++) {
        int p = col;
        for (int r = col + 1; r < n; r++)
            if (fabs(a[(size_t)r * n + col]) > fabs(a[(size_t)p * n + col]))
                p = r;
        if (!(fabs(a[(size_t)p * n + col]) > 0.0))
            return -1;
        if (p != col) {
            for (int c = 0; c < n; c++) {
                double t               = a[(size_t)col * n + c];
                a[(size_t)col * n + c] = a[(size_t)p * n + c];
                a[(size_t)p * n + c]   = t;
            }
            int t    = piv[col];
            piv[col] = piv[p];
            piv[p]   = t;
            *sign    = -*sign;
        }
        for (int r = col + 1; r < n; r++) {
            double f               = a[(size_t)r * n + col] / a[(size_t)col * n + col];
            a[(size_t)r * n + col] = f;
            sub_scaled(a + (size_t)r * n + col + 1, a + (size_t)col * n + col + 1, f, n - col - 1);
        }
    }
    return 0;
}

/**
 * Solve A X = B in place from an LU factorization; returns false if allocation fails.
 * @param lu (const double*)
 * @param n (int)
 * @param piv (const int*)
 * @param b (double*) row-major [n, k]
 * @param k (int)
 * @return (bool)
 */
static bool lu_solve(const double* lu, int n, const int* piv, double* b, int k) {
    double* x = cml_malloc(((size_t)n * k + 1) * sizeof(double));
    for (int i = 0; x && i < n; i++)
        memcpy(x + (size_t)i * k, b + (size_t)piv[i] * k, (size_t)k * sizeof(double));
    bool blas = x && n >= LAPACK_MIN_ORDER && cml_blas_dtrsm(lu, x, n, k, false, true) == 0 &&
                cml_blas_dtrsm(lu, x, n, k, true, false) == 0;
    for (int i = 1; x && !blas && i < n; i++)
        for (int j = 0; j < i; j++)
            sub_scaled(x + (size_t)i * k, x + (size_t)j * k, lu[(size_t)i * n + j], k);
    for (int i = n - 1; x && !blas && i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            sub_scaled(x + (size_t)i * k, x + (size_t)j * k, lu[(size_t)i * n + j], k);
        for (int c = 0; c < k; c++)
            x[(size_t)i * k + c] /= lu[(size_t)i * n + i];
    }
    if (x)
        memcpy(b, x, (size_t)n * k * sizeof(double));
    cml_free(x);
    return x != NULL;
}

/**
 * LU-factor a square tensor into a fresh buffer; NULL when singular or unreadable.
 * @param a (Tensor*)
 * @param piv (int**) receives the pivots (cml_free)
 * @param sign (double*)
 * @return (double*)
 */
static double* lu_of(Tensor* a, int** piv, double* sign) {
    int n      = a->shape[0];
    double* lu = num_load(a);
    *piv       = cml_malloc((size_t)n * sizeof(int));
    if (lu && *piv && lu_decompose(lu, n, *piv, sign) == 0)
        return lu;
    cml_free(lu);
    cml_free(*piv);
    *piv = NULL;
    return NULL;
}

/**
 * Inverse of a square host matrix in a fresh buffer; NULL when singular.
 * @param a (const double*)
 * @param n (int)
 * @return (double*)
 */
static double* host_inverse(const double* a, int n) {
    double sign, *lu = cml_malloc((size_t)n * n * sizeof(double)), *inv = identity(n);
    int* piv = cml_malloc((size_t)n * sizeof(int));
    bool ok  = lu && inv && piv;
    if (ok) {
        memcpy(lu, a, (size_t)n * n * sizeof(double));
        ok = lu_decompose(lu, n, piv, &sign) == 0 && lu_solve(lu, n, piv, inv, n);
    }
    cml_free(lu);
    cml_free(piv);
    if (ok)
        return inv;
    cml_free(inv);
    return NULL;
}

/**
 * Package a host solution x of A x = b, adding inv (db - dA x) when gradients are wanted.
 * @param x (const double*) solution [n, k]
 * @param inv (const double*) A inverse, or NULL when no gradient is wanted
 * @param da (Tensor*) tangent of A
 * @param b (Tensor*)
 * @return (Tensor*)
 */
static Tensor* solution(const double* x, const double* inv, Tensor* da, Tensor* b) {
    if (!inv)
        return num_store(x, b->shape, b->ndim, b);
    int n = b->shape[0], xs[] = {n, b->ndim == 2 ? b->shape[1] : 1}, is[] = {n, n};
    Tensor* x0 = num_const(x, xs, 2, b);
    Tensor* db = num_tangent(b);
    Tensor* r  = db && x0 ? uop_sub(uop_reshape_to(db, xs, 2), uop_matmul(da, x0)) : NULL;
    r          = r ? uop_add(x0, uop_matmul(num_const(inv, is, 2, b), r)) : NULL;
    return r ? uop_reshape_to(r, b->shape, b->ndim) : NULL;
}

/**
 * Compute the lower Cholesky factor of a matrix; NULL if it is not positive definite.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cholesky(Tensor* a) {
    if (!is_square(a, "tensor_cholesky") || !(a = num_float(a)))
        return NULL;
    int n = a->shape[0], shape[] = {n, n};
    double *A = num_load(a), *L = cml_calloc((size_t)n * n, sizeof(double));
    bool ok = A && L;
    for (int j = 0; ok && j < n; j++) {
        for (int i = j; ok && i < n; i++) {
            double s = A[(size_t)i * n + j];
            for (int c = 0; c < j; c++)
                s -= L[(size_t)i * n + c] * L[(size_t)j * n + c];
            if (i == j && !(s > 0.0)) {
                LOG_ERROR("tensor_cholesky: matrix is not positive-definite");
                ok = false;
            }
            L[(size_t)i * n + j] = i == j ? sqrt(s) : s / L[(size_t)j * n + j];
        }
    }
    Tensor* out = NULL;
    if (ok && !num_wants_grad(a)) {
        out = num_store(L, shape, 2, a);
    } else if (ok) {
        double *inv = host_inverse(L, n), *phi = cml_calloc((size_t)n * n, sizeof(double));
        for (int i = 0; phi && i < n; i++)
            for (int j = 0; j <= i; j++)
                phi[(size_t)i * n + j] = i == j ? 0.5 : 1.0;
        Tensor* d  = num_tangent(a);
        Tensor* ds = d ? uop_add(uop_tril(d, 0), num_t(uop_tril(d, -1))) : NULL;
        Tensor* li = num_const(inv, shape, 2, a);
        Tensor* l0 = num_const(L, shape, 2, a);
        if (ds && li && l0 && phi) {
            Tensor* w = uop_matmul(uop_matmul(li, ds), num_t(li));
            out       = uop_add(l0, uop_matmul(l0, uop_mul(w, num_const(phi, shape, 2, a))));
        }
        cml_free(inv);
        cml_free(phi);
    }
    cml_free(A);
    cml_free(L);
    return out;
}

/**
 * Solve A x = b, returning x shaped like b; NULL if A is singular or shapes mismatch.
 * @param a (Tensor*) - [n, n]
 * @param b (Tensor*) - [n] or [n, k]
 * @return (Tensor*)
 */
Tensor* tensor_solve(Tensor* a, Tensor* b) {
    if (!is_square(a, "tensor_solve") || !is_rhs(b, a->shape[0], "tensor_solve") ||
        !same_float(&a, &b))
        return NULL;
    int n = a->shape[0], k = b->ndim == 2 ? b->shape[1] : 1, *piv;
    double sign, *lu = lu_of(a, &piv, &sign), *x = num_load(b), *inv = NULL;
    Tensor* out = NULL;
    bool grad   = num_wants_grad(a) || num_wants_grad(b);
    if (!lu)
        LOG_ERROR("tensor_solve: matrix is singular");
    bool ok = lu && x && lu_solve(lu, n, piv, x, k);
    if (ok && grad) {
        inv = identity(n);
        ok  = inv && lu_solve(lu, n, piv, inv, n);
    }
    if (ok)
        out = solution(x, inv, grad ? num_tangent(a) : NULL, b);
    cml_free(lu);
    cml_free(piv);
    cml_free(x);
    cml_free(inv);
    return out;
}

/**
 * Inverse of a square matrix, computed by solving A X = I. NULL if A is singular.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_inverse(Tensor* a) {
    if (!is_square(a, "tensor_inverse") || !(a = num_float(a)))
        return NULL;
    int shape[] = {a->shape[0], a->shape[0]};
    double *A = num_load(a), *inv = A ? host_inverse(A, a->shape[0]) : NULL;
    cml_free(A);
    if (!inv) {
        LOG_ERROR("tensor_inverse: matrix is singular");
        return NULL;
    }
    Tensor* out;
    if (num_wants_grad(a)) {
        Tensor* c = num_const(inv, shape, 2, a);
        out       = uop_sub(c, uop_matmul(uop_matmul(c, num_tangent(a)), c));
    } else {
        out = num_store(inv, shape, 2, a);
    }
    cml_free(inv);
    return out;
}

/**
 * Determinant of a square matrix via LU with partial pivoting. 0 if singular or non-square.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_det(Tensor* a) {
    if (!is_square(a, "tensor_det"))
        return 0.0f;
    int n = a->shape[0], *piv;
    double det, *lu = lu_of(a, &piv, &det);
    for (int i = 0; lu && i < n; i++)
        det *= lu[(size_t)i * n + i];
    cml_free(piv);
    if (!lu)
        return 0.0f;
    cml_free(lu);
    return (float)det;
}

/**
 * Sign and log-absolute determinant of a square matrix via LU (stable where det overflows).
 * @param a (Tensor*)
 * @return (SlogdetResult)
 */
SlogdetResult tensor_slogdet(Tensor* a) {
    SlogdetResult r = {0.0f, -INFINITY};
    if (!is_square(a, "tensor_slogdet"))
        return r;
    int n = a->shape[0], *piv;
    double sign, logabs = 0.0, *lu = lu_of(a, &piv, &sign);
    for (int i = 0; lu && i < n; i++) {
        double d = lu[(size_t)i * n + i];
        sign     = d < 0.0 ? -sign : sign;
        logabs += log(fabs(d));
    }
    if (lu)
        r = (SlogdetResult){(float)sign, (float)logabs};
    cml_free(lu);
    cml_free(piv);
    return r;
}

/**
 * Solve A x = b by least squares, returning [n] or [n, k]; NULL on failure.
 * @param a (Tensor*) - [m, n] with m >= n
 * @param b (Tensor*) - [m] or [m, k]
 * @return (Tensor*)
 */
Tensor* tensor_lstsq(Tensor* a, Tensor* b) {
    if (!a || a->ndim != 2 || a->shape[0] < a->shape[1] || a->shape[1] < 1) {
        LOG_ERROR("tensor_lstsq: A must be an [m, n] matrix with m >= n");
        return NULL;
    }
    if (!is_rhs(b, a->shape[0], "tensor_lstsq") || !same_float(&a, &b))
        return NULL;
    int m = a->shape[0], n = a->shape[1], k = b->ndim == 2 ? b->shape[1] : 1;
    double *A = num_load(a), *B = num_load(b);
    double* At  = cml_malloc((size_t)n * m * sizeof(double));
    double* AtA = cml_malloc((size_t)n * n * sizeof(double));
    double* P   = cml_malloc((size_t)n * m * sizeof(double));
    double* x   = cml_malloc((size_t)n * k * sizeof(double));
    double* inv = NULL;
    Tensor* out = NULL;
    if (A && B && At && AtA && P && x) {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                At[(size_t)j * m + i] = A[(size_t)i * n + j];
        host_matmul(At, A, AtA, n, m, n);
        inv = host_inverse(AtA, n);
        if (!inv)
            LOG_ERROR("tensor_lstsq: A does not have full column rank");
    }
    if (inv) {
        int xs[] = {n, k}, bs[] = {m, k}, ps[] = {n, m}, gs[] = {n, n}, vec[] = {n};
        host_matmul(inv, At, P, n, n, m);
        host_matmul(P, B, x, n, m, k);
        if (num_wants_grad(a) || num_wants_grad(b)) {
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    for (int c = 0; c < k; c++)
                        B[(size_t)i * k + c] -= A[(size_t)i * n + j] * x[(size_t)j * k + c];
            Tensor *da = num_tangent(a), *db = num_tangent(b), *x0 = num_const(x, xs, 2, b);
            Tensor* r = num_const(B, bs, 2, b);
            if (da && db && x0 && r) {
                Tensor* fit = uop_sub(uop_reshape_to(db, bs, 2), uop_matmul(da, x0));
                Tensor* t1  = uop_matmul(num_const(P, ps, 2, b), fit);
                Tensor* t2  = uop_matmul(num_const(inv, gs, 2, b), uop_matmul(num_t(da), r));
                out         = uop_add(x0, uop_add(t1, t2));
                out         = out && b->ndim == 1 ? uop_reshape_to(out, vec, 1) : out;
            }
        } else {
            out = num_store(x, b->ndim == 2 ? xs : vec, b->ndim, b);
        }
    }
    cml_free(A);
    cml_free(B);
    cml_free(At);
    cml_free(AtA);
    cml_free(P);
    cml_free(x);
    cml_free(inv);
    return out;
}

/**
 * Frobenius norm (square root of the sum of squared entries) of a tensor.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_matrix_norm(Tensor* a) {
    double s = 0.0;
    if (!num_ready(a))
        return 0.0f;
    for (size_t i = 0; i < a->numel; i++)
        s += num_at(a, i) * num_at(a, i);
    return (float)sqrt(s);
}

/**
 * Sum of the main-diagonal entries of a 2D matrix (0 if not 2D).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_trace(Tensor* a) {
    double s = 0.0;
    if (!a || a->ndim != 2 || !num_ready(a))
        return 0.0f;
    for (int i = 0; i < a->shape[0] && i < a->shape[1]; i++)
        s += num_at(a, (size_t)i * a->shape[1] + i);
    return (float)s;
}

/**
 * Apply the reflection I - 2 v v^T / vv from the left to a row-major [rows, cols] block.
 * @param a (double*) first row of the block
 * @param rows (int)
 * @param cols (int)
 * @param stride (int)
 * @param v (const double*)
 * @param vv (double)
 * @param dot (double*) scratch of cols entries
 * @return (void)
 */
static void reflect_rows(double* a, int rows, int cols, int stride, const double* v, double vv,
                         double* dot) {
    memset(dot, 0, (size_t)cols * sizeof(double));
    for (int i = 0; i < rows; i++)
        sub_scaled(dot, a + (size_t)i * stride, -v[i], cols);
    for (int c = 0; c < cols; c++)
        dot[c] = 2.0 * dot[c] / vv;
    for (int i = 0; i < rows; i++)
        sub_scaled(a + (size_t)i * stride, dot, v[i], cols);
}

/**
 * Reduced Householder QR of an [m, n] host matrix into Q [m, k] and R [k, n], k = min(m, n).
 * @param a (const double*)
 * @param m (int)
 * @param n (int)
 * @param Q (double**) receives a fresh buffer
 * @param R (double**) receives a fresh buffer
 * @return (bool)
 */
static bool host_qr(const double* a, int m, int n, double** Q, double** R) {
    int k       = m < n ? m : n;
    double* r   = cml_malloc((size_t)m * n * sizeof(double));
    double* q   = cml_calloc((size_t)m * k, sizeof(double));
    double* v   = cml_calloc((size_t)k * m, sizeof(double));
    double* vv  = cml_calloc((size_t)k, sizeof(double));
    double* dot = cml_malloc((size_t)n * sizeof(double));
    bool ok     = r && q && v && vv && dot;
    if (ok)
        memcpy(r, a, (size_t)m * n * sizeof(double));
    for (int j = 0; ok && j < k; j++) {
        double* vj  = v + (size_t)j * m;
        double norm = 0.0;
        for (int i = j; i < m; i++) {
            vj[i] = r[(size_t)i * n + j];
            norm += vj[i] * vj[i];
        }
        vj[j] += r[(size_t)j * n + j] >= 0.0 ? sqrt(norm) : -sqrt(norm);
        for (int i = j; i < m; i++)
            vv[j] += vj[i] * vj[i];
        if (!(vv[j] > 0.0))
            continue;
        reflect_rows(r + (size_t)j * n + j, m - j, n - j, n, vj + j, vv[j], dot);
        for (int i = j + 1; i < m; i++)
            r[(size_t)i * n + j] = 0.0;
    }
    for (int j = 0; ok && j < k; j++)
        q[(size_t)j * k + j] = 1.0;
    for (int j = k - 1; ok && j >= 0; j--)
        if (vv[j] > 0.0)
            reflect_rows(q + (size_t)j * k + j, m - j, k - j, k, v + (size_t)j * m + j, vv[j], dot);
    cml_free(v);
    cml_free(vv);
    cml_free(dot);
    if (!ok) {
        cml_free(r);
        cml_free(q);
        return false;
    }
    *Q = q;
    *R = r;
    return true;
}

/**
 * Compute the reduced QR decomposition, Q [m, k] and R [k, n]; both are NULL on failure.
 * @param a (Tensor*)
 * @return (QRResult)
 */
QRResult tensor_qr(Tensor* a) {
    QRResult out = {NULL, NULL};
    if (!a || a->ndim != 2 || a->numel == 0) {
        LOG_ERROR("tensor_qr: input must be a 2D matrix");
        return out;
    }
    if (!(a = num_float(a)))
        return out;
    int m = a->shape[0], n = a->shape[1], k = m < n ? m : n;
    int qs[] = {m, k}, rs[] = {k, n}, ks[] = {k, k};
    double *A = num_load(a), *Q = NULL, *R = NULL;
    if (!A || !host_qr(A, m, n, &Q, &R)) {
        cml_free(A);
        return out;
    }
    if (!num_wants_grad(a)) {
        out.Q = num_store(Q, qs, 2, a);
        out.R = num_store(R, rs, 2, a);
    } else {
        double* r1 = cml_malloc((size_t)k * k * sizeof(double));
        for (int i = 0; r1 && i < k; i++)
            memcpy(r1 + (size_t)i * k, R + (size_t)i * n, (size_t)k * sizeof(double));
        double* inv = r1 ? host_inverse(r1, k) : NULL;
        if (!inv) {
            LOG_ERROR("tensor_qr: the leading %d columns are dependent, so the factors have no "
                      "gradient",
                      k);
        } else {
            Tensor *d = num_tangent(a), *q0 = num_const(Q, qs, 2, a);
            Tensor* w  = uop_matmul(num_range(d, 1, 0, k), num_const(inv, ks, 2, a));
            Tensor* p  = uop_matmul(num_t(q0), w);
            Tensor* l  = uop_tril(p, -1);
            Tensor* u  = uop_sub(p, uop_sub(l, num_t(l)));
            Tensor* dq = uop_sub(w, uop_matmul(q0, u));
            Tensor* dr = uop_add(uop_matmul(num_t(dq), num_const(A, a->shape, 2, a)),
                                 uop_matmul(num_t(q0), d));
            out.Q      = uop_add(q0, dq);
            out.R      = uop_add(num_const(R, rs, 2, a), uop_triu(dr, 0));
        }
        cml_free(r1);
        cml_free(inv);
    }
    cml_free(A);
    cml_free(Q);
    cml_free(R);
    if (!out.Q || !out.R) {
        tensor_free(out.Q);
        tensor_free(out.R);
        out = (QRResult){NULL, NULL};
    }
    return out;
}

/**
 * Rotate two vectors in place: x, y = c x - s y, s x + c y.
 * @param x (double*)
 * @param y (double*)
 * @param n (int)
 * @param c (double)
 * @param s (double)
 * @return (void)
 */
static void rotate_pair(double* restrict x, double* restrict y, int n, double c, double s) {
    for (int i = 0; i < n; i++) {
        double u = x[i], v = y[i];
        x[i] = c * u - s * v;
        y[i] = s * u + c * v;
    }
}

/**
 * Return the sign that makes a vector's largest-magnitude entry positive.
 * @param a (const double*)
 * @param n (int)
 * @return (double)
 */
static double leading_sign(const double* a, int n) {
    double top = 0.0;
    for (int i = 0; i < n; i++)
        if (fabs(a[i]) > fabs(top) * (1.0 + 1e-6))
            top = a[i];
    return top < 0.0 ? -1.0 : 1.0;
}

/**
 * Gradient factor 1/(b - a) of a spectral pair, 0 for a repeated value.
 * @param a (double)
 * @param b (double)
 * @return (double)
 */
static double gap_inverse(double a, double b) { return a == b ? 0.0 : 1.0 / (b - a); }

/** Magnitude under which LAPACK-sized spectra are rounding noise; 0 below that size. */
static double noise_level(double largest, int order) {
    return order >= LAPACK_MIN_SPECTRAL ? fabs(largest) * order * DBL_EPSILON : 0.0;
}

/**
 * Reduced one-sided Jacobi SVD of an [m, n] host matrix: U [m, k], S [k] descending, V [n, k].
 * @param a (const double*)
 * @param m (int)
 * @param n (int)
 * @param U (double*)
 * @param S (double*)
 * @param V (double*)
 * @return (bool)
 */
static bool host_svd_core(const double* a, int m, int n, double* U, double* S, double* V);

/**
 * Sign of column `j` of a row-major [rows, k] factor, matching leading_sign on a packed vector.
 * @param V (const double*)
 * @param rows (int)
 * @param k (int)
 * @param j (int)
 * @return (double)
 */
static double leading_sign_col(const double* V, int rows, int k, int j) {
    double top = 0.0;
    for (int i = 0; i < rows; i++) {
        double v = V[(size_t)i * (size_t)k + (size_t)j];
        if (fabs(v) > fabs(top) * (1.0 + 1e-6))
            top = v;
    }
    return top < 0.0 ? -1.0 : 1.0;
}

/** host_svd through LAPACK dgesdd with the same sign convention; false when it cannot. */
static bool lapack_svd(const double* a, int m, int n, double* U, double* S, double* V) {
    int k = m < n ? m : n;
    if (k < LAPACK_MIN_SPECTRAL || !all_finite(a, (size_t)m * n))
        return false;
    double* work = cml_malloc((size_t)m * n * sizeof(double));
    double* vc   = cml_malloc((size_t)n * k * sizeof(double));
    bool ok      = work && vc;
    if (ok) {
        memcpy(work, a, (size_t)m * n * sizeof(double));
        ok = cml_blas_dgesdd(work, n, m, S, vc, U) == 0;
    }
    for (int j = 0; ok && j < k; j++) {
        double sign = leading_sign(vc + (size_t)j * n, n);
        for (int i = 0; i < n; i++)
            V[(size_t)i * k + j] = sign * vc[(size_t)j * n + i];
        for (int i = 0; i < m; i++)
            U[(size_t)i * k + j] *= sign;
    }
    cml_free(work);
    cml_free(vc);
    return ok;
}

/**
 * Reduced SVD; wide matrices run Jacobi on the transpose so the iteration is over min(m, n).
 * @param a (const double*)
 * @param m (int)
 * @param n (int)
 * @param U (double*)
 * @param S (double*)
 * @param V (double*)
 * @return (bool)
 */
static bool host_svd(const double* a, int m, int n, double* U, double* S, double* V) {
    if (lapack_svd(a, m, n, U, S, V))
        return true;
    if (m < n) {
        int k      = m;
        double* at = cml_malloc((size_t)n * (size_t)m * sizeof(double));
        double* Ut = cml_malloc((size_t)n * (size_t)k * sizeof(double));
        double* Vt = cml_malloc((size_t)m * (size_t)k * sizeof(double));
        bool ok    = at && Ut && Vt;
        for (int i = 0; ok && i < m; i++)
            for (int j = 0; j < n; j++)
                at[(size_t)j * (size_t)m + (size_t)i] = a[(size_t)i * (size_t)n + (size_t)j];
        ok = ok && host_svd_core(at, n, m, Ut, S, Vt);
        if (ok) {
            memcpy(U, Vt, (size_t)m * (size_t)k * sizeof(double));
            memcpy(V, Ut, (size_t)n * (size_t)k * sizeof(double));
            for (int j = 0; j < k; j++) {
                double sign = leading_sign_col(V, n, k, j);
                if (sign < 0.0) {
                    for (int i = 0; i < m; i++)
                        U[(size_t)i * (size_t)k + (size_t)j] *= -1.0;
                    for (int i = 0; i < n; i++)
                        V[(size_t)i * (size_t)k + (size_t)j] *= -1.0;
                }
            }
        }
        cml_free(at);
        cml_free(Ut);
        cml_free(Vt);
        return ok;
    }
    return host_svd_core(a, m, n, U, S, V);
}

static bool host_svd_core(const double* a, int m, int n, double* U, double* S, double* V) {
    int k       = m < n ? m : n;
    double* W   = cml_malloc((size_t)m * n * sizeof(double));
    double* R   = identity(n);
    double* len = cml_calloc((size_t)n, sizeof(double));
    int* order  = cml_malloc((size_t)n * sizeof(int));
    bool ok = W && R && len && order, moved = true;
    for (int j = 0; ok && j < n; j++)
        for (int i = 0; i < m; i++)
            W[(size_t)j * m + i] = a[(size_t)i * n + j];
    for (int sweep = 0; ok && moved && sweep < 100; sweep++) {
        moved = false;
        for (int p = 0; p < n - 1; p++)
            for (int q = p + 1; q < n; q++) {
                double *wp = W + (size_t)p * m, *wq = W + (size_t)q * m;
                double pp = 0.0, qq = 0.0, pq = 0.0;
                for (int i = 0; i < m; i++) {
                    double x = wp[i], y = wq[i];
                    pp += x * x;
                    qq += y * y;
                    pq += x * y;
                }
                if (!(fabs(pq) > 1e-15 * sqrt(pp * qq)))
                    continue;
                double tau = (qq - pp) / (2.0 * pq);
                double t   = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                double c   = 1.0 / sqrt(1.0 + t * t);
                rotate_pair(wp, wq, m, c, t * c);
                rotate_pair(R + (size_t)p * n, R + (size_t)q * n, n, c, t * c);
                moved = true;
            }
    }
    for (int j = 0; ok && j < n; j++) {
        for (int i = 0; i < m; i++)
            len[j] += W[(size_t)j * m + i] * W[(size_t)j * m + i];
        len[j]   = sqrt(len[j]);
        int slot = j;
        for (; slot > 0 && len[order[slot - 1]] < len[j]; slot--)
            order[slot] = order[slot - 1];
        order[slot] = j;
    }
    for (int j = 0; ok && j < k; j++) {
        int src     = order[j];
        double sign = leading_sign(R + (size_t)src * n, n);
        S[j]        = len[src];
        for (int i = 0; i < m; i++)
            U[(size_t)i * k + j] = S[j] > 1e-300 ? sign * W[(size_t)src * m + i] / S[j] : 0.0;
        for (int i = 0; i < n; i++)
            V[(size_t)i * k + j] = sign * R[(size_t)src * n + i];
    }
    cml_free(W);
    cml_free(R);
    cml_free(len);
    cml_free(order);
    return ok;
}

/**
 * Differential of one side of an SVD: X (F o (P S + S P^T)) + (I - X X^T) D Y S^-1.
 * @param x (Tensor*) the side being differentiated [r, k]
 * @param y (Tensor*) the other side [c, k]
 * @param d (Tensor*) tangent [r, c]
 * @param p (Tensor*) x^T d y
 * @param f (Tensor*) spectral gap factors [k, k]
 * @param s (Tensor*) singular values [1, k]
 * @param si (Tensor*) their inverses [1, k]
 * @return (Tensor*)
 */
static Tensor* svd_side(Tensor* x, Tensor* y, Tensor* d, Tensor* p, Tensor* f, Tensor* s,
                        Tensor* si) {
    Tensor* ps  = uop_mul(p, s);
    Tensor* mix = uop_matmul(x, uop_mul(f, uop_add(ps, num_t(ps))));
    Tensor* w   = uop_mul(uop_matmul(d, y), si);
    Tensor* out = uop_sub(w, uop_matmul(x, uop_matmul(num_t(x), w)));
    return uop_add(mix, out);
}

/**
 * Compute the SVD as U [m, k], descending S [k] and Vt [k, n]; all are NULL on failure.
 * @param a (Tensor*)
 * @return (SVDResult)
 */
SVDResult tensor_svd(Tensor* a) {
    SVDResult out = {NULL, NULL, NULL};
    if (!a || a->ndim != 2 || a->numel == 0) {
        LOG_ERROR("tensor_svd: input must be a 2D matrix");
        return out;
    }
    if (!(a = num_float(a)))
        return out;
    int m = a->shape[0], n = a->shape[1], k = m < n ? m : n;
    int us[] = {m, k}, vs[] = {n, k}, ts[] = {k, n}, ks[] = {k, k}, row[] = {1, k};
    double* A  = num_load(a);
    double* U  = cml_malloc((size_t)m * k * sizeof(double));
    double* S  = cml_malloc((size_t)k * sizeof(double));
    double* V  = cml_malloc((size_t)n * k * sizeof(double));
    double* F  = cml_malloc((size_t)k * k * sizeof(double));
    double* Vt = cml_malloc((size_t)n * k * sizeof(double));
    if (A && U && S && V && F && Vt && host_svd(A, m, n, U, S, V)) {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < k; j++)
                Vt[(size_t)j * n + i] = V[(size_t)i * k + j];
        if (num_wants_grad(a)) {
            double noise = noise_level(S[0], m > n ? m : n);
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                    F[(size_t)i * k + j] = S[i] <= noise && S[j] <= noise
                                               ? 0.0
                                               : gap_inverse(S[i] * S[i], S[j] * S[j]);
            Tensor *d = num_tangent(a), *f = num_const(F, ks, 2, a), *s = num_const(S, row, 2, a);
            Tensor *u = num_const(U, us, 2, a), *v = num_const(V, vs, 2, a);
            for (int i = 0; i < k; i++)
                F[i] = S[i] > fmax(noise, 1e-300) ? 1.0 / S[i] : 0.0;
            Tensor* si = num_const(F, row, 2, a);
            Tensor* p  = uop_matmul(uop_matmul(num_t(u), d), v);
            out.U      = uop_add(u, svd_side(u, v, d, p, f, s, si));
            out.S      = uop_add(uop_reshape_to(s, &k, 1), uop_diagonal(p, 0, 0, 1));
            out.Vt     = uop_add(num_const(Vt, ts, 2, a),
                                 num_t(svd_side(v, u, num_t(d), num_t(p), f, s, si)));
        } else {
            out.U  = num_store(U, us, 2, a);
            out.S  = num_store(S, &k, 1, a);
            out.Vt = num_store(Vt, ts, 2, a);
        }
    }
    cml_free(A);
    cml_free(U);
    cml_free(S);
    cml_free(V);
    cml_free(F);
    cml_free(Vt);
    if (!out.U || !out.S || !out.Vt) {
        tensor_free(out.U);
        tensor_free(out.S);
        tensor_free(out.Vt);
        out = (SVDResult){NULL, NULL, NULL};
    }
    return out;
}

/**
 * Descending singular values of a matrix in a fresh buffer; NULL on failure.
 * @param a (Tensor*)
 * @param k (int*) receives their count
 * @return (double*)
 */
static double* singular_values(Tensor* a, int* k) {
    if (!a || a->ndim != 2 || a->numel == 0)
        return NULL;
    int m = a->shape[0], n = a->shape[1];
    *k        = m < n ? m : n;
    double* A = num_load(a);
    double* U = cml_malloc((size_t)m * *k * sizeof(double));
    double* V = cml_malloc((size_t)n * *k * sizeof(double));
    double* S = cml_malloc((size_t)*k * sizeof(double));
    bool ok   = A && U && V && S && host_svd(A, m, n, U, S, V);
    cml_free(A);
    cml_free(U);
    cml_free(V);
    if (ok)
        return S;
    cml_free(S);
    return NULL;
}

/**
 * Default singular-value cutoff: the largest one times max(m, n) times the dtype's epsilon.
 * @param a (Tensor*)
 * @param largest (double)
 * @return (double)
 */
static double rank_tolerance(Tensor* a, double largest) {
    int big = a->shape[0] > a->shape[1] ? a->shape[0] : a->shape[1];
    return largest * big * (a->dtype == DTYPE_FLOAT64 ? DBL_EPSILON : FLT_EPSILON);
}

/**
 * Numerical rank: count of singular values above @p tol (tol<0 uses the default tolerance).
 * @param a (Tensor*)
 * @param tol (float)
 * @return (int)
 */
int tensor_matrix_rank(Tensor* a, float tol) {
    int k = 0, rank = 0;
    double* s = singular_values(a, &k);
    for (int i = 0; s && i < k; i++)
        rank += s[i] > (tol >= 0.0f ? tol : rank_tolerance(a, s[0]));
    cml_free(s);
    return rank;
}

/**
 * 2-norm condition number (ratio of largest to smallest singular value) of a matrix.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_cond(Tensor* a) {
    int k     = 0;
    double* s = singular_values(a, &k);
    float out = !s ? 0.0f : (s[k - 1] > 0.0 ? (float)(s[0] / s[k - 1]) : INFINITY);
    cml_free(s);
    return out;
}

/**
 * Moore-Penrose pseudo-inverse [n,m] of an [m,n] matrix via its SVD.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_pinv(Tensor* a) {
    if (!a || a->ndim != 2 || a->numel == 0) {
        LOG_ERROR("tensor_pinv: input must be a 2D matrix");
        return NULL;
    }
    if (!(a = num_float(a)))
        return NULL;
    int m = a->shape[0], n = a->shape[1], k = m < n ? m : n, ps[] = {n, m};
    double* A   = num_load(a);
    double* U   = cml_malloc((size_t)m * k * sizeof(double));
    double* S   = cml_malloc((size_t)k * sizeof(double));
    double* V   = cml_malloc((size_t)n * k * sizeof(double));
    double* P   = cml_calloc((size_t)n * m, sizeof(double));
    Tensor* out = NULL;
    if (A && U && S && V && P && host_svd(A, m, n, U, S, V)) {
        for (int r = 0; r < k && S[r] > rank_tolerance(a, S[0]); r++)
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    P[(size_t)i * m + j] += V[(size_t)i * k + r] * U[(size_t)j * k + r] / S[r];
        if (num_wants_grad(a)) {
            Tensor *d = num_tangent(a), *dt = num_t(d), *p = num_const(P, ps, 2, a);
            Tensor *a0 = num_const(A, a->shape, 2, a), *pt = num_t(p);
            Tensor* t1 = uop_matmul(uop_matmul(p, d), p);
            Tensor* t2 = uop_matmul(uop_matmul(p, pt), dt);
            Tensor* t3 = uop_matmul(dt, uop_matmul(pt, p));
            t2         = uop_sub(t2, uop_matmul(uop_matmul(t2, a0), p));
            t3         = uop_sub(t3, uop_matmul(p, uop_matmul(a0, t3)));
            out        = uop_add(uop_sub(p, t1), uop_add(t2, t3));
        } else {
            out = num_store(P, ps, 2, a);
        }
    }
    cml_free(A);
    cml_free(U);
    cml_free(S);
    cml_free(V);
    cml_free(P);
    return out;
}

typedef struct {
    int q;
    double c, s;
} Rotation;

/**
 * Apply column rotations [from, to) to consecutive rows, all rows of one rotation at a time.
 * @param a (double*) first row
 * @param n (int) row length
 * @param rows (int) at most 4
 * @param p (int) column shared by every rotation
 * @param rot (const Rotation*)
 * @param from (int)
 * @param to (int)
 * @return (void)
 */
static inline void rotate_rows(double* restrict a, int n, int rows, int p,
                               const Rotation* restrict rot, int from, int to) {
    double x[4];
    for (int r = 0; r < rows; r++)
        x[r] = a[(size_t)r * n + p];
    for (int t = from; t < to; t++) {
        double* col = a + rot[t].q;
        double c = rot[t].c, s = rot[t].s;
        for (int r = 0; r < rows; r++) {
            double u = x[r], v = col[(size_t)r * n];
            x[r]               = c * u - s * v;
            col[(size_t)r * n] = s * u + c * v;
        }
    }
    for (int r = 0; r < rows; r++)
        a[(size_t)r * n + p] = x[r];
}

/**
 * Apply column rotations [from, to) to rows [lo, hi), four rows at a time.
 * @param a (double*) row-major [n, n]
 * @param n (int)
 * @param lo (int)
 * @param hi (int)
 * @param p (int)
 * @param rot (const Rotation*)
 * @param from (int)
 * @param to (int)
 * @return (void)
 */
static void rotate_block(double* a, int n, int lo, int hi, int p, const Rotation* rot, int from,
                         int to) {
    for (; lo + 4 <= hi && from < to; lo += 4)
        rotate_rows(a + (size_t)lo * n, n, 4, p, rot, from, to);
    for (; lo < hi && from < to; lo++)
        rotate_rows(a + (size_t)lo * n, n, 1, p, rot, from, to);
}

/**
 * One cyclic Jacobi sweep over a symmetric A, accumulating eigenvectors as rows of R.
 * @param A (double*) [n, n]
 * @param R (double*) [n, n]
 * @param n (int)
 * @param rot (Rotation*) scratch of n entries
 * @param done (int*) scratch of n entries, the rotations each row has had
 * @return (bool) whether anything was rotated
 */
static bool jacobi_sweep(double* A, double* R, int n, Rotation* rot, int* done) {
    bool moved = false;
    for (int p = 0; p < n; p++) {
        double* ap = A + (size_t)p * n;
        int count  = 0;
        for (int lo = p + 1; lo < n; lo += 4) {
            int hi = lo + 4 < n ? lo + 4 : n, before = count;
            rotate_block(A, n, lo, hi, p, rot, 0, before);
            for (int q = lo; q < hi; q++) {
                double* aq = A + (size_t)q * n;
                double pq = ap[q], pp = ap[p], qq = aq[q];
                done[q] = before;
                if (!(fabs(pq) > 1e-16 * (fabs(pp) + fabs(qq))) || fabs(pq) < 1e-300)
                    continue;
                double tau = (qq - pp) / (2.0 * pq);
                double t   = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                rot[count++] = (Rotation){q, c, s};
                rotate_rows(ap, n, 1, p, rot, count - 1, count);
                rotate_rows(aq, n, 1, p, rot, before, count);
                done[q] = count;
                rotate_pair(ap, aq, n, c, s);
                rotate_pair(R + (size_t)p * n, R + (size_t)q * n, n, c, s);
            }
            for (int q = lo; q < hi; q++) {
                rotate_block(A, n, q, q + 1, p, rot, done[q], count);
                done[q] = count;
            }
        }
        rotate_block(A, n, 0, p, p, rot, 0, count);
        for (int lo = p + 1; lo < n; lo += 4)
            rotate_block(A, n, lo, lo + 4 < n ? lo + 4 : n, p, rot, done[lo], count);
        moved |= count > 0;
    }
    return moved;
}

/**
 * Compute ascending eigenvalues and column eigenvectors of a symmetric matrix; NULL on failure.
 * @param a (Tensor*)
 * @return (EigResult)
 */
EigResult tensor_eigh(Tensor* a) {
    EigResult out = {NULL, NULL};
    if (!is_square(a, "tensor_eigh") || !(a = num_float(a)))
        return out;
    int n = a->shape[0], shape[] = {n, n};
    double *A = num_load(a), *R = identity(n);
    double* w     = cml_malloc((size_t)n * sizeof(double));
    double* V     = cml_malloc((size_t)n * n * sizeof(double));
    int* idx      = cml_malloc((size_t)n * sizeof(int));
    Rotation* rot = cml_malloc((size_t)n * sizeof(Rotation));
    bool ok = A && R && w && V && idx && rot, moved = true;
    for (int i = 0; ok && i < n; i++)
        for (int j = 0; j < i; j++)
            A[(size_t)i * n + j] = A[(size_t)j * n + i] =
                0.5 * (A[(size_t)i * n + j] + A[(size_t)j * n + i]);
    if (ok && n >= LAPACK_MIN_SPECTRAL && all_finite(A, (size_t)n * n)) {
        memcpy(V, A, (size_t)n * n * sizeof(double));
        if (cml_blas_dsyevd(V, w, n) == 0) {
            memcpy(R, V, (size_t)n * n * sizeof(double));
            for (int i = 0; i < n; i++)
                A[(size_t)i * (n + 1)] = w[i];
            moved = false;
        }
    }
    for (int sweep = 0; ok && moved && sweep < 100; sweep++)
        moved = jacobi_sweep(A, R, n, rot, idx);
    cml_free(rot);
    for (int j = 0; ok && j < n; j++) {
        int slot = j;
        for (; slot > 0 && A[(size_t)idx[slot - 1] * (n + 1)] > A[(size_t)j * (n + 1)]; slot--)
            idx[slot] = idx[slot - 1];
        idx[slot] = j;
    }
    for (int j = 0; ok && j < n; j++) {
        double sign = leading_sign(R + (size_t)idx[j] * n, n);
        w[j]        = A[(size_t)idx[j] * (n + 1)];
        for (int i = 0; i < n; i++)
            V[(size_t)i * n + j] = sign * R[(size_t)idx[j] * n + i];
    }
    if (ok && num_wants_grad(a)) {
        double noise = noise_level(fmax(fabs(w[0]), fabs(w[n - 1])), n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                R[(size_t)i * n + j] =
                    fabs(w[i]) <= noise && fabs(w[j]) <= noise ? 0.0 : gap_inverse(w[i], w[j]);
        Tensor *d = num_tangent(a), *v = num_const(V, shape, 2, a);
        Tensor* ds  = d ? num_scale(uop_add(d, num_t(d)), 0.5) : NULL;
        Tensor* s   = uop_matmul(uop_matmul(num_t(v), ds), v);
        out.values  = uop_add(num_const(w, &n, 1, a), uop_diagonal(s, 0, 0, 1));
        out.vectors = uop_add(v, uop_matmul(v, uop_mul(num_const(R, shape, 2, a), s)));
    } else if (ok) {
        out.values  = num_store(w, &n, 1, a);
        out.vectors = num_store(V, shape, 2, a);
    }
    cml_free(A);
    cml_free(R);
    cml_free(w);
    cml_free(V);
    cml_free(idx);
    if (!out.values || !out.vectors) {
        tensor_free(out.values);
        tensor_free(out.vectors);
        out = (EigResult){NULL, NULL};
    }
    return out;
}

/**
 * Solve a triangular system A x = b by substitution (lower true = forward, else back).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param lower (bool)
 * @return (Tensor*)
 */
Tensor* tensor_solve_triangular(Tensor* a, Tensor* b, bool lower) {
    if (!is_square(a, "tensor_solve_triangular") ||
        !is_rhs(b, a->shape[0], "tensor_solve_triangular") || !same_float(&a, &b))
        return NULL;
    int n = a->shape[0], k = b->ndim == 2 ? b->shape[1] : 1;
    bool grad = num_wants_grad(a) || num_wants_grad(b);
    double *A = num_load(a), *x = num_load(b), *inv = grad ? identity(n) : NULL;
    bool ok = A && x && (inv || !grad);
    for (int pass = 0; ok && pass <= grad; pass++) {
        double* y = pass ? inv : x;
        int cols  = pass ? n : k;
        for (int step = 0; step < n; step++) {
            int i = lower ? step : n - 1 - step;
            for (int j = lower ? 0 : i + 1; j < (lower ? i : n); j++)
                sub_scaled(y + (size_t)i * cols, y + (size_t)j * cols, A[(size_t)i * n + j], cols);
            for (int c = 0; c < cols; c++)
                y[(size_t)i * cols + c] /= A[(size_t)i * n + i];
        }
    }
    Tensor* out = NULL;
    if (ok) {
        Tensor* d = grad ? num_tangent(a) : NULL;
        d         = !d ? NULL : (lower ? uop_tril(d, 0) : uop_triu(d, 0));
        out       = solution(x, inv, d, b);
    }
    cml_free(A);
    cml_free(x);
    cml_free(inv);
    return out;
}

/**
 * Integer matrix power a^p of a square matrix (p<0 uses the inverse; p=0 is the identity).
 * @param a (Tensor*)
 * @param p (int)
 * @return (Tensor*)
 */
Tensor* tensor_matrix_power(Tensor* a, int p) {
    if (!is_square(a, "tensor_matrix_power"))
        return NULL;
    if (p == INT_MIN) {
        LOG_ERROR("tensor_matrix_power: exponent out of range");
        return NULL;
    }
    int n        = a->shape[0];
    Tensor* base = p < 0 ? tensor_inverse(a) : num_float(a);
    Tensor* acc  = NULL;
    if (p == 0 && base) {
        double* eye = identity(n);
        acc         = num_store(eye, base->shape, 2, base);
        cml_free(eye);
        return acc;
    }
    for (int e = p < 0 ? -p : p; e > 0 && base; e >>= 1) {
        if (e & 1)
            acc = acc ? uop_matmul(acc, base) : base;
        if (e > 1)
            base = uop_matmul(base, base);
    }
    return base && acc == a ? uop_reshape_to(a, a->shape, 2) : (base ? acc : NULL);
}

/**
 * Matrix exponential of a square matrix via scaling-and-squaring with a Taylor series.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_expm(Tensor* a) {
    if (!is_square(a, "tensor_expm") || !(a = num_float(a)))
        return NULL;
    int n = a->shape[0], shape[] = {n, n}, squarings = 0;
    double* A   = num_load(a);
    double norm = A ? 0.0 : NAN;
    for (int i = 0; A && i < n; i++) {
        double row = 0.0;
        for (int j = 0; j < n; j++)
            row += fabs(A[(size_t)i * n + j]);
        norm = row > norm || isnan(row) ? row : norm;
    }
    cml_free(A);
    if (!isfinite(norm)) {
        LOG_ERROR("tensor_expm: input has non-finite entries");
        return NULL;
    }
    for (; norm > 0.5; norm *= 0.5)
        squarings++;
    double* host = identity(n);
    Tensor* eye  = num_const(host, shape, 2, a);
    Tensor* x    = squarings ? num_scale(a, ldexp(1.0, -squarings)) : a;
    Tensor* out  = eye;
    cml_free(host);
    for (int k = a->dtype == DTYPE_FLOAT64 ? 14 : 9; k > 0 && out; k--)
        out = uop_add(eye, num_scale(uop_matmul(x, out), 1.0 / k));
    while (squarings-- > 0 && out)
        out = uop_matmul(out, out);
    return out;
}

/**
 * Kronecker product of two 2D matrices: [ma,na] x [mb,nb] -> [ma*mb, na*nb].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_kron(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 2 || b->ndim != 2) {
        LOG_ERROR("tensor_kron: both inputs must be 2D matrices");
        return NULL;
    }
    int as[] = {a->shape[0], 1, a->shape[1], 1}, bs[] = {1, b->shape[0], 1, b->shape[1]};
    int shape[] = {a->shape[0] * b->shape[0], a->shape[1] * b->shape[1]};
    Tensor* t   = uop_mul(uop_reshape_to(a, as, 4), uop_reshape_to(b, bs, 4));
    return t ? uop_reshape_to(t, shape, 2) : NULL;
}

/**
 * Cross product of two length-3 vectors, returned as a length-3 vector.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cross(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 1 || b->ndim != 1 || a->shape[0] != 3 || b->shape[0] != 3) {
        LOG_ERROR("tensor_cross: both inputs must be length-3 vectors");
        return NULL;
    }
    int up[] = {1, 2, 0}, down[] = {2, 0, 1};
    return uop_sub(uop_mul(uop_index_select(a, 0, up, 3), uop_index_select(b, 0, down, 3)),
                   uop_mul(uop_index_select(a, 0, down, 3), uop_index_select(b, 0, up, 3)));
}

/**
 * Outer product of two 1-D vectors: [len(a), len(b)] with out[i,j]=a[i]*b[j].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_outer(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 1 || b->ndim != 1) {
        LOG_ERROR("tensor_outer: both inputs must be 1-D vectors");
        return NULL;
    }
    int as[] = {a->shape[0], 1}, bs[] = {1, b->shape[0]};
    return uop_mul(uop_reshape_to(a, as, 2), uop_reshape_to(b, bs, 2));
}

/**
 * Vandermonde matrix [len(x), N] of a 1-D x; column j is x^(N-1-j), or x^j when increasing.
 * @param x (Tensor*)
 * @param N (int)
 * @param increasing (bool)
 * @return (Tensor*)
 */
Tensor* tensor_vander(Tensor* x, int N, bool increasing) {
    if (!x || x->ndim != 1 || N < 1 || N > 1024) {
        LOG_ERROR("tensor_vander: x must be 1-D and 1 <= N <= 1024");
        return NULL;
    }
    Tensor** cols = cml_malloc((size_t)N * sizeof(Tensor*));
    Tensor* t     = cols ? uop_fill_ex(x->shape, 1, 1.0f, x->dtype, x->device) : NULL;
    for (int j = 0; t && j < N; j++) {
        t                                = j == 0 ? t : (j == 1 ? x : uop_mul(t, x));
        cols[increasing ? j : N - 1 - j] = t;
    }
    Tensor* out = t ? uop_stack(cols, N, 1) : NULL;
    cml_free(cols);
    return out;
}

/**
 * Matrix [m, n] whose entry (i, j) is src[index(i, j)] for a 1-D src.
 * @param src (Tensor*)
 * @param m (int)
 * @param n (int)
 * @param index (int (*)(int, int, int))
 * @return (Tensor*)
 */
static Tensor* structured(Tensor* src, int m, int n, int (*index)(int i, int j, int m)) {
    int shape[] = {m, n}, *idx = src ? cml_malloc((size_t)m * n * sizeof(int) + 1) : NULL;
    for (int i = 0; idx && i < m; i++)
        for (int j = 0; j < n; j++)
            idx[(size_t)i * n + j] = index(i, j, m);
    Tensor* t = idx ? uop_index_select(src, 0, idx, m * n) : NULL;
    cml_free(idx);
    return t ? uop_reshape_to(t, shape, 2) : NULL;
}

/**
 * Join a first column and an edge row end to end in their common dtype.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @param op (const char*)
 * @return (Tensor*)
 */
static Tensor* join_vectors(Tensor* c, Tensor* r, const char* op) {
    if (!c || !r || c->ndim != 1 || r->ndim != 1 || c->numel == 0 || r->numel == 0) {
        LOG_ERROR("%s: c and r must be non-empty 1-D tensors", op);
        return NULL;
    }
    DType dt     = cml_promote_dtype(c->dtype, r->dtype);
    Tensor* v[2] = {c->dtype == dt ? c : uop_cast(c, dt), r->dtype == dt ? r : uop_cast(r, dt)};
    return v[0] && v[1] ? uop_cat(v, 2, 0) : NULL;
}

/** Toeplitz entry in the joined [c, r] vector. */
static int toeplitz_at(int i, int j, int m) { return i >= j ? i - j : m + j - i; }

/** Hankel entry in the joined [c, r] vector. */
static int hankel_at(int i, int j, int m) { return i + j < m ? i + j : i + j + 1; }

/** Circulant entry in c. */
static int circulant_at(int i, int j, int m) { return (i - j + m) % m; }

/**
 * Toeplitz matrix [len(c), len(r)] with first column c and first row r.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_toeplitz(Tensor* c, Tensor* r) {
    Tensor* v = join_vectors(c, r, "tensor_toeplitz");
    return v ? structured(v, c->shape[0], r->shape[0], toeplitz_at) : NULL;
}

/**
 * Hankel matrix [len(c), len(r)] with first column c and last row r.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_hankel(Tensor* c, Tensor* r) {
    Tensor* v = join_vectors(c, r, "tensor_hankel");
    return v ? structured(v, c->shape[0], r->shape[0], hankel_at) : NULL;
}

/**
 * Circulant matrix [n,n] whose first column is c (column j is c rotated down by j).
 * @param c (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_circulant(Tensor* c) {
    if (!c || c->ndim != 1 || c->numel == 0) {
        LOG_ERROR("tensor_circulant: c must be a non-empty 1-D tensor");
        return NULL;
    }
    return structured(c, c->shape[0], c->shape[0], circulant_at);
}

/**
 * Pairwise Euclidean distances [m,n] between rows of [m,d] a and [n,d] b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cdist(Tensor* a, Tensor* b) {
    if (!a || !b || a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[1]) {
        LOG_ERROR("tensor_cdist: inputs must be [m,d] and [n,d] with matching d");
        return NULL;
    }
    if (!same_float(&a, &b))
        return NULL;
    int m = a->shape[0], n = b->shape[0], d = a->shape[1], shape[] = {m, n};
    if (!num_wants_grad(a) && !num_wants_grad(b)) {
        double* host = num_pairwise(a, b);
        Tensor* out  = num_store(host, shape, 2, a);
        cml_free(host);
        return out;
    }
    int as[] = {m, 1, d}, bs[] = {1, n, d};
    Tensor* diff = uop_sub(uop_reshape_to(a, as, 3), uop_reshape_to(b, bs, 3));
    return num_safe_sqrt(diff ? uop_sum_dim(uop_square(diff), 2, false) : NULL);
}
