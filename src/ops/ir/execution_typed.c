#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ops/ir/execution_typed.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "tensor/dtype_access.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/cpu_lazy_materialize.h"
#include "ops/ir/index_map.h"

static bool cml_exec_out_dtype_is_role(UOpType t);
static size_t cml_bcast_index(const Tensor* inp, const Tensor* out, size_t flat_i);

/**
 * Broadcast an index into an operand of `n` elements (0 when the operand is scalar/empty).
 * @param i (size_t)
 * @param n (size_t)
 * @return (size_t)
 */
static inline size_t bidx(size_t i, size_t n) { return n ? i % n : 0; }

/**
 * Return input `i` of a node, or NULL if out of range.
 * @param node (struct IRNode*)
 * @param i (int)
 * @return (Tensor*)
 */
static Tensor* in_at(struct IRNode* node, int i) {
    if (!node->inputs || node->num_inputs <= i || !node->inputs[i])
        return NULL;
    return node->inputs[i];
}

/**
 * Resolve a possibly-negative axis against `ndim`; -1 if out of range.
 * @param dim (int)
 * @param ndim (int)
 * @return (int)
 */
static int axis_of(int dim, int ndim) {
    if (dim < 0)
        dim += ndim;
    return (dim < 0 || dim >= ndim) ? -1 : dim;
}

/**
 * Split a tensor into (outer, count, inner) around `dim`: element (o,j,i) lives
 * at (o*count + j)*inner + i. Every axis-wise kernel below uses this.
 * @param t (const Tensor*)
 * @param dim (int)
 * @param outer (size_t*)
 * @param count (size_t*)
 * @param inner (size_t*)
 * @return (void)
 */
void cml_lanes_of(const Tensor* t, int dim, size_t* outer, size_t* count, size_t* inner) {
    size_t o = 1, n = 1;
    for (int d = 0; d < dim; d++)
        o *= (size_t)t->shape[d];
    for (int d = dim + 1; d < t->ndim; d++)
        n *= (size_t)t->shape[d];
    *outer = o;
    *count = (size_t)t->shape[dim];
    *inner = n;
}

/**
 * nonzero for any input dtype: one row of `ndim` coordinates per non-zero element, unused rows
 * filled with -1. Returns the number of coordinates written.
 * @param inp (const Tensor*)
 * @param out (void*)
 * @param odt (DType)
 * @param out_numel (size_t)
 * @return (size_t)
 */
size_t cml_nonzero_nd(const Tensor* inp, void* out, DType odt, size_t out_numel) {
    int nd = inp->ndim;
    if (nd <= 0 || nd > CML_MAX_NDIM)
        return 0;
    size_t w = 0;
    for (size_t i = 0; i < inp->numel; i++) {
        if (cml_load_f64(inp->data, i, inp->dtype) == 0.0)
            continue;
        if (w + (size_t)nd > out_numel)
            break;
        size_t rem = i;
        for (int d = nd - 1; d >= 0; d--) {
            cml_store_f64(out, w + (size_t)d, odt, (double)(rem % (size_t)inp->shape[d]));
            rem /= (size_t)inp->shape[d];
        }
        w += (size_t)nd;
    }
    for (size_t i = w; i < out_numel; i++)
        cml_store_f64(out, i, odt, -1.0);
    return w;
}

/**
 * Return true for ops whose main-switch kernel already handles or rejects non-f32 dtypes.
 * @param t (UOpType)
 * @return (bool)
 */
static bool handles_own_dtype(UOpType t) {
    switch (t) {
    case UOP_MATMUL:
    case UOP_CONV2D:
    case UOP_SOFTMAX:
    case UOP_SOFTMAX_BWD:
    case UOP_LOG_SOFTMAX:
    case UOP_LOG_SOFTMAX_BWD:
    case UOP_GRU_CELL:
    case UOP_GRU_CELL_BWD:
    case UOP_LSTM_CELL:
    case UOP_LSTM_CELL_BWD:
    case UOP_RNN_CELL:
    case UOP_RNN_CELL_BWD:
    case UOP_LAYERNORM:
    case UOP_LAYERNORM_BWD:
    case UOP_RMSNORM:
    case UOP_RMSNORM_BWD:
    case UOP_SDPA:
        return true;
    default:
        return false;
    }
}

/**
 * Decide whether a node must take the dtype-generic typed path instead of the f32 fast path.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
bool cml_exec_needs_typed(struct IRNode* node, Tensor* out) {
    if (!node)
        return false;
    if (handles_own_dtype(node->type))
        return false;
    if (node->type == UOP_CAST || node->type == UOP_SORT || node->type == UOP_ARGSORT ||
        node->type == UOP_TOPK)
        return true;
    for (int i = 0; i < node->num_inputs && node->inputs; i++) {
        Tensor* t = node->inputs[i];
        if (t && t->data && t->dtype != DTYPE_FLOAT32)
            return true;
    }
    return out && out->dtype != DTYPE_FLOAT32 && !cml_exec_out_dtype_is_role(node->type);
}

/**
 * Output dtype is determined by the op's role rather than by its inputs, so an
 * f32-in/non-f32-out node is still a pure f32 kernel.
 * @param t (UOpType)
 * @return (bool)
 */
static bool cml_exec_out_dtype_is_role(UOpType t) {
    switch (t) {
    case UOP_CMPLT:
    case UOP_CMPGT:
    case UOP_CMPLE:
    case UOP_CMPGE:
    case UOP_CMPEQ:
    case UOP_CMPNE:
    case UOP_ARGMAX:
    case UOP_ARGMIN:
    case UOP_ARGSORT:
    case UOP_NONZERO:
    case UOP_ALL:
    case UOP_ANY:
    case UOP_ISNAN:
    case UOP_ISINF:
    case UOP_ISFINITE:
    case UOP_LOGICAL_AND:
    case UOP_LOGICAL_OR:
    case UOP_LOGICAL_NOT:
        return true;
    default:
        return false;
    }
}

/**
 * Evaluate a float-domain unary op in double.
 * @param type (UOpType)
 * @param x (double)
 * @param r (double*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int unary_f64(UOpType type, double x, double* r, struct IRNode* node) {
    ClampParams* cp = (ClampParams*)node->params;
    switch (type) {
    case UOP_CAST:
        *r = x;
        return 0;
    case UOP_NEG:
        *r = -x;
        return 0;
    case UOP_ABS:
        *r = fabs(x);
        return 0;
    case UOP_SQUARE:
        *r = x * x;
        return 0;
    case UOP_EXP:
        *r = exp(x);
        return 0;
    case UOP_LOG:
        *r = log(x);
        return 0;
    case UOP_SQRT:
        *r = sqrt(x);
        return 0;
    case UOP_RSQRT:
        *r = 1.0 / sqrt(x);
        return 0;
    case UOP_RECIP:
        *r = 1.0 / x;
        return 0;
    case UOP_SIN:
        *r = sin(x);
        return 0;
    case UOP_COS:
        *r = cos(x);
        return 0;
    case UOP_TAN:
        *r = tan(x);
        return 0;
    case UOP_TANH:
        *r = tanh(x);
        return 0;
    case UOP_SIGMOID:
        *r = 1.0 / (1.0 + exp(-x));
        return 0;
    case UOP_FLOOR:
        *r = floor(x);
        return 0;
    case UOP_CEIL:
        *r = ceil(x);
        return 0;
    case UOP_ROUND:
        *r = rint(x);
        return 0;
    case UOP_TRUNC:
        *r = trunc(x);
        return 0;
    case UOP_LOG2:
        *r = log2(x);
        return 0;
    case UOP_LOG10:
        *r = log10(x);
        return 0;
    case UOP_EXP2:
        *r = exp2(x);
        return 0;
    case UOP_ASIN:
        *r = asin(x);
        return 0;
    case UOP_ACOS:
        *r = acos(x);
        return 0;
    case UOP_ATAN:
        *r = atan(x);
        return 0;
    case UOP_SINH:
        *r = sinh(x);
        return 0;
    case UOP_COSH:
        *r = cosh(x);
        return 0;
    case UOP_ASINH:
        *r = asinh(x);
        return 0;
    case UOP_ACOSH:
        *r = acosh(x);
        return 0;
    case UOP_ATANH:
        *r = atanh(x);
        return 0;
    case UOP_ERF:
        *r = erf(x);
        return 0;
    case UOP_ERFC:
        *r = erfc(x);
        return 0;
    case UOP_SIGN:
        *r = (x > 0.0) ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
        return 0;
    case UOP_ISINF:
        *r = isinf(x) ? 1.0 : 0.0;
        return 0;
    case UOP_ISNAN:
        *r = isnan(x) ? 1.0 : 0.0;
        return 0;
    case UOP_ISFINITE:
        *r = isfinite(x) ? 1.0 : 0.0;
        return 0;
    case UOP_RELU:
        *r = x < 0.0 ? 0.0 : x;
        return 0;
    case UOP_RELU6:
        *r = isnan(x) ? x : fmin(fmax(x, 0.0), 6.0);
        return 0;
    case UOP_HARD_TANH:
        *r = isnan(x) ? x : fmin(fmax(x, -1.0), 1.0);
        return 0;
    case UOP_SOFTSIGN:
        *r = x / (1.0 + fabs(x));
        return 0;
    case UOP_SILU:
        *r = x / (1.0 + exp(-x));
        return 0;
    case UOP_HARD_SIGMOID:
        *r = fmin(fmax((x + 3.0) / 6.0, 0.0), 1.0);
        return 0;
    case UOP_QUICK_GELU:
        *r = x * (1.0 / (1.0 + exp(-1.702 * x)));
        return 0;
    case UOP_SOFTPLUS:
        *r = fmax(x, 0.0) + log1p(exp(-fabs(x)));
        return 0;
    case UOP_LOGSIGMOID:
        *r = fmin(x, 0.0) - log1p(exp(-fabs(x)));
        return 0;
    case UOP_MISH:
        *r = x * tanh(fmax(x, 0.0) + log1p(exp(-fabs(x))));
        return 0;
    case UOP_GELU: {
        double inner = 0.7978845608 * (x + 0.044715 * x * x * x);
        *r           = 0.5 * x * (1.0 + tanh(inner));
        return 0;
    }
    case UOP_HARDSWISH:
        *r = (x >= 3.0) ? x : (x <= -3.0 ? 0.0 : x * (x + 3.0) / 6.0);
        return 0;
    case UOP_SELU: {
        const double a = 1.6732632423543772, s = 1.0507009873554805;
        *r = s * (x > 0.0 ? x : a * (exp(x) - 1.0));
        return 0;
    }
    case UOP_ELU: {
        double alpha = cp ? (double)cp->min_val : 1.0;
        *r           = x > 0.0 ? x : alpha * (exp(x) - 1.0);
        return 0;
    }
    case UOP_CELU: {
        double alpha = cp ? (double)cp->min_val : 1.0;
        *r           = x > 0.0 ? x : alpha * (exp(x / alpha) - 1.0);
        return 0;
    }
    case UOP_LEAKY_RELU: {
        double slope = cp ? (double)cp->min_val : 0.01;
        *r           = x > 0.0 ? x : slope * x;
        return 0;
    }
    case UOP_CLAMP: {
        double lo = cp ? (double)cp->min_val : -INFINITY;
        double hi = cp ? (double)cp->max_val : INFINITY;
        *r        = isnan(x) ? x : fmin(fmax(x, lo), hi);
        return 0;
    }
    case UOP_LOGICAL_NOT:
        *r = (x == 0.0) ? 1.0 : 0.0;
        return 0;
    default:
        return -1;
    }
}

/**
 * Evaluate one binary op in double precision; returns 0 on success, -1 if unsupported.
 * @param type (UOpType)
 * @param x (double)
 * @param y (double)
 * @param r (double*)
 * @return (int)
 */
static int binary_f64(UOpType type, double x, double y, double* r) {
    switch (type) {
    case UOP_ADD:
        *r = x + y;
        return 0;
    case UOP_SUB:
        *r = x - y;
        return 0;
    case UOP_MUL:
        *r = x * y;
        return 0;
    case UOP_DIV:
        *r = x / y;
        return 0;
    case UOP_POW:
        *r = pow(x, y);
        return 0;
    case UOP_MAX:
        *r = (isnan(x) || isnan(y)) ? (x + y) : (x > y ? x : y);
        return 0;
    case UOP_MINIMUM:
        *r = (isnan(x) || isnan(y)) ? (x + y) : (x < y ? x : y);
        return 0;
    case UOP_MOD:
        *r = fmod(x, y);
        return 0;
    case UOP_IDIV:
        *r = (y != 0.0) ? floor(x / y) : 0.0;
        return 0;
    case UOP_COPYSIGN:
        *r = copysign(x, y);
        return 0;
    case UOP_LOGADDEXP: {
        double m = fmax(x, y);
        *r       = isinf(m) ? m : m + log(exp(x - m) + exp(y - m));
        return 0;
    }
    case UOP_CMPLT:
        *r = (x < y) ? 1.0 : 0.0;
        return 0;
    case UOP_CMPGT:
        *r = (x > y) ? 1.0 : 0.0;
        return 0;
    case UOP_CMPLE:
        *r = (x <= y) ? 1.0 : 0.0;
        return 0;
    case UOP_CMPGE:
        *r = (x >= y) ? 1.0 : 0.0;
        return 0;
    case UOP_CMPEQ:
        *r = (x == y) ? 1.0 : 0.0;
        return 0;
    case UOP_CMPNE:
        *r = (x != y) ? 1.0 : 0.0;
        return 0;
    case UOP_LOGICAL_AND:
        *r = (x != 0.0 && y != 0.0) ? 1.0 : 0.0;
        return 0;
    case UOP_LOGICAL_OR:
        *r = (x != 0.0 || y != 0.0) ? 1.0 : 0.0;
        return 0;
    default:
        return -1;
    }
}

/**
 * Integer power by squaring with wrapping multiplication; negative exponents give 0 except for
 * bases 1 and -1, matching torch integer pow.
 * @param x (int64_t)
 * @param y (int64_t)
 * @return (int64_t)
 */
static int64_t ipow_wrap(int64_t x, int64_t y) {
    if (y < 0)
        return x == 1 ? 1 : x == -1 ? ((y & 1) ? -1 : 1) : 0;
    uint64_t base = (uint64_t)x, acc = 1;
    for (uint64_t e = (uint64_t)y; e; e >>= 1) {
        if (e & 1)
            acc *= base;
        base *= base;
    }
    return (int64_t)acc;
}

/**
 * Evaluate one binary op with exact integer semantics: arithmetic wraps modulo 2^64 and the store
 * truncates to the output width; division truncates and yields 0 for a zero divisor, like the
 * typed fast path. `uns` selects unsigned comparison and division for uint64 operands.
 * @param type (UOpType)
 * @param x (int64_t)
 * @param y (int64_t)
 * @param uns (bool)
 * @param r (int64_t*)
 * @return (int)
 */
static int binary_i64(UOpType type, int64_t x, int64_t y, bool uns, int64_t* r) {
    uint64_t ux = (uint64_t)x, uy = (uint64_t)y;
    bool lt = uns ? ux < uy : x < y;
    bool gt = uns ? ux > uy : x > y;
    switch (type) {
    case UOP_ADD:
        *r = (int64_t)(ux + uy);
        return 0;
    case UOP_SUB:
        *r = (int64_t)(ux - uy);
        return 0;
    case UOP_MUL:
        *r = (int64_t)(ux * uy);
        return 0;
    case UOP_DIV:
        if (y == 0)
            *r = 0;
        else if (uns)
            *r = (int64_t)(ux / uy);
        else
            *r = y == -1 ? (int64_t)(0 - ux) : x / y;
        return 0;
    case UOP_POW:
        *r = ipow_wrap(x, y);
        return 0;
    case UOP_MAX:
        *r = gt ? x : y;
        return 0;
    case UOP_MINIMUM:
        *r = lt ? x : y;
        return 0;
    case UOP_CMPLT:
        *r = lt;
        return 0;
    case UOP_CMPGT:
        *r = gt;
        return 0;
    case UOP_CMPLE:
        *r = !gt;
        return 0;
    case UOP_CMPGE:
        *r = !lt;
        return 0;
    case UOP_CMPEQ:
        *r = x == y;
        return 0;
    case UOP_CMPNE:
        *r = x != y;
        return 0;
    case UOP_LOGICAL_AND:
        *r = x != 0 && y != 0;
        return 0;
    case UOP_LOGICAL_OR:
        *r = x != 0 || y != 0;
        return 0;
    case UOP_BITWISE_AND:
        *r = x & y;
        return 0;
    case UOP_BITWISE_OR:
        *r = x | y;
        return 0;
    case UOP_BITWISE_XOR:
        *r = x ^ y;
        return 0;
    case UOP_LSHIFT:
        *r = (y >= 0 && y < 64) ? (int64_t)(ux << y) : 0;
        return 0;
    case UOP_RSHIFT:
        if (uns)
            *r = (y >= 0 && y < 64) ? (int64_t)(ux >> y) : 0;
        else
            *r = (y >= 0 && y < 64) ? (x >> y) : (x < 0 ? -1 : 0);
        return 0;
    case UOP_IDIV: {
        if (y == 0) {
            *r = 0;
            return 0;
        }
        if (uns) {
            *r = (int64_t)(ux / uy);
            return 0;
        }
        if (y == -1) {
            *r = (int64_t)(0 - ux);
            return 0;
        }
        int64_t q = x / y;
        if ((x % y != 0) && ((x < 0) != (y < 0)))
            q--;
        *r = q;
        return 0;
    }
    case UOP_MOD:
        if (uns)
            *r = y != 0 ? (int64_t)(ux % uy) : 0;
        else
            *r = (y != 0 && y != -1) ? x % y : 0;
        return 0;
    default:
        return -1;
    }
}

/**
 * True for the integer bitwise/shift UOps.
 * @param t (UOpType)
 * @return (int)
 */
static int is_bitwise_op(UOpType t) {
    return t == UOP_BITWISE_AND || t == UOP_BITWISE_OR || t == UOP_BITWISE_XOR ||
           t == UOP_BITWISE_NOT || t == UOP_LSHIFT || t == UOP_RSHIFT;
}

/**
 * Return whether an op on dtype dt should run with int64 semantics rather than f64.
 * @param t (UOpType)
 * @param dt (DType)
 * @return (int)
 */
static int prefers_i64(UOpType t, DType dt) {
    if (!cml_dtype_is_int(dt))
        return 0;
    int64_t probe;
    return binary_i64(t, 4, 2, false, &probe) == 0;
}

static int exec_unary(struct IRNode* node, Tensor* out) {
    Tensor* a = in_at(node, 0);
    if (!a || !a->data || !out->data)
        return -1;

    if (node->type == UOP_CAST && cml_dtype_is_int(a->dtype) && cml_dtype_is_int(out->dtype)) {
        for (size_t i = 0; i < out->numel; i++)
            cml_store_i64(out->data, i, out->dtype,
                          cml_load_i64(a->data, cml_bcast_index(a, out, i), a->dtype));
        return 0;
    }

    if (node->type == UOP_BITWISE_NOT) {
        if (!cml_dtype_is_int(a->dtype))
            return -1;
        for (size_t i = 0; i < out->numel; i++)
            cml_store_i64(out->data, i, out->dtype,
                          ~cml_load_i64(a->data, cml_bcast_index(a, out, i), a->dtype));
        return 0;
    }

    double probe;
    if (unary_f64(node->type, 0.5, &probe, node) != 0)
        return -1;

    for (size_t i = 0; i < out->numel; i++) {
        double x = cml_load_f64(a->data, cml_bcast_index(a, out, i), a->dtype), r;
        if (unary_f64(node->type, x, &r, node) != 0)
            return -1;
        cml_store_f64(out->data, i, out->dtype, r);
    }
    return 0;
}

static int exec_binary(struct IRNode* node, Tensor* out) {
    Tensor* a = in_at(node, 0);
    Tensor* b = in_at(node, 1);
    if (!a || !b || !a->data || !b->data || !out->data)
        return -1;

    if (prefers_i64(node->type, a->dtype) && prefers_i64(node->type, b->dtype) &&
        (cml_dtype_is_int(out->dtype) || out->dtype == DTYPE_BOOL)) {
        bool uns = a->dtype == DTYPE_UINT64 || b->dtype == DTYPE_UINT64;
        for (size_t i = 0; i < out->numel; i++) {
            int64_t x = cml_load_i64(a->data, cml_bcast_index(a, out, i), a->dtype);
            int64_t y = cml_load_i64(b->data, cml_bcast_index(b, out, i), b->dtype);
            int64_t r;
            binary_i64(node->type, x, y, uns, &r);
            cml_store_i64(out->data, i, out->dtype, r);
        }
        return 0;
    }
    if (is_bitwise_op(node->type))
        return -1;

    double probe;
    if (binary_f64(node->type, 1.0, 2.0, &probe) != 0)
        return -1;
    for (size_t i = 0; i < out->numel; i++) {
        double x = cml_load_f64(a->data, cml_bcast_index(a, out, i), a->dtype);
        double y = cml_load_f64(b->data, cml_bcast_index(b, out, i), b->dtype);
        double r;
        if (binary_f64(node->type, x, y, &r) != 0)
            return -1;
        cml_store_f64(out->data, i, out->dtype, r);
    }
    return 0;
}

#define ELEM_COPY(dst, di, src, si, esz)                                                           \
    memcpy((uint8_t*)(dst) + (di) * (esz), (const uint8_t*)(src) + (si) * (esz), (esz))

/**
 * Read operand `i` element `j` as a number, whatever its dtype.
 * @param node (struct IRNode*)
 * @param i (int)
 * @param j (size_t)
 * @return (double)
 */
static double num_at(struct IRNode* node, int i, size_t j) {
    Tensor* t = in_at(node, i);
    return (t && t->data) ? cml_load_f64(t->data, j, t->dtype) : 0.0;
}

/**
 * Compute contiguous row-major strides for an n-d shape.
 * @param shape (const int*)
 * @param ndim (int)
 * @param st (size_t*)
 * @return (void)
 */
static void strides_nd(const int* shape, int ndim, size_t* st) {
    size_t acc = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        st[d] = acc;
        acc *= (size_t)shape[d];
    }
}

/**
 * Dtype-generic N-D pad kernel copying the input into the (zero-filled) padded output.
 * @param ad (const void*)
 * @param a (const Tensor*)
 * @param out (const Tensor*)
 * @param od (void*)
 * @param p (const PadParams*)
 * @param esz (size_t)
 * @return (void)
 */
static void pad_nd_typed(const void* ad, const Tensor* a, const Tensor* out, void* od,
                         const PadParams* p, size_t esz) {
    int nd = a->ndim;
    size_t in_str[CML_MAX_NDIM], out_str[CML_MAX_NDIM];
    strides_nd(a->shape, nd, in_str);
    strides_nd(out->shape, out->ndim, out_str);

    for (size_t i = 0; i < out->numel; i++) {
        size_t rem = i, src = 0;
        int ok = 1;
        for (int d = 0; d < nd; d++) {
            int coord = (int)(rem / out_str[d]);
            rem %= out_str[d];
            int sc = coord - p->pad_widths[2 * d];
            sc     = cml_pad_source_index(p->mode, sc, a->shape[d]);
            if (sc < 0) {
                ok = 0;
                break;
            }
            src += (size_t)sc * in_str[d];
        }
        if (ok)
            ELEM_COPY(od, i, ad, src, esz);
        else
            cml_store_f64(od, i, out->dtype, (double)p->value);
    }
}

/**
 * Dtype-generic N-D scatter: copy the base, then write src at the same coordinates as each
 * index element, with the index value replacing the coordinate along `dim`.
 * @param node (struct IRNode*)
 * @param ad (const void*)
 * @param idx_t (const Tensor*)
 * @param src_t (const Tensor*)
 * @param out (const Tensor*)
 * @param od (void*)
 * @param dim (int)
 * @param esz (size_t)
 * @return (int)
 */
static int scatter_nd_typed(struct IRNode* node, const void* ad, const Tensor* idx_t,
                            const Tensor* src_t, const Tensor* out, void* od, int dim, size_t esz) {
    int nd = out->ndim;
    if (nd <= 0 || nd > CML_MAX_NDIM || dim < 0 || dim >= nd || idx_t->ndim != nd ||
        src_t->ndim != nd)
        return -1;
    for (int d = 0; d < nd; d++)
        if (idx_t->shape[d] > src_t->shape[d] || (d != dim && idx_t->shape[d] > out->shape[d]))
            return -1;
    if (od != ad)
        memcpy(od, ad, out->numel * esz);

    size_t out_str[CML_MAX_NDIM], src_str[CML_MAX_NDIM];
    strides_nd(out->shape, nd, out_str);
    strides_nd(src_t->shape, nd, src_str);
    bool same = src_t->dtype == out->dtype;

    for (size_t j = 0; j < idx_t->numel; j++) {
        size_t rem = j, off = 0, soff = 0;
        for (int d = nd - 1; d >= 0; d--) {
            size_t c = rem % (size_t)idx_t->shape[d];
            rem /= (size_t)idx_t->shape[d];
            soff += c * src_str[d];
            if (d == dim) {
                double v = num_at(node, 1, j);
                if (!(v >= 0.0 && v < (double)out->shape[d]))
                    return -1;
                c = (size_t)v;
            }
            off += c * out_str[d];
        }
        if (same)
            ELEM_COPY(od, off, src_t->data, soff, esz);
        else
            cml_store_f64(od, off, out->dtype, cml_load_f64(src_t->data, soff, src_t->dtype));
    }
    return 0;
}

/**
 * Dtype-generic N-D diagonal extraction along two axes at the given offset; 0 on success.
 * @param ad (const void*)
 * @param a (const Tensor*)
 * @param out (const Tensor*)
 * @param od (void*)
 * @param offset (int)
 * @param dim1 (int)
 * @param dim2 (int)
 * @param esz (size_t)
 * @return (int)
 */
static int diagonal_nd_typed(const void* ad, const Tensor* a, const Tensor* out, void* od,
                             int offset, int dim1, int dim2, size_t esz) {
    int nd = a->ndim;
    if (nd < 2 || nd > CML_MAX_NDIM || dim1 == dim2)
        return -1;
    if (dim1 < 0 || dim1 >= nd || dim2 < 0 || dim2 >= nd)
        return -1;

    size_t in_str[CML_MAX_NDIM];
    strides_nd(a->shape, nd, in_str);

    int map[CML_MAX_NDIM], oi = 0;
    for (int d = 0; d < nd; d++)
        if (d != dim1 && d != dim2)
            map[oi++] = d;

    for (size_t i = 0; i < out->numel; i++) {
        size_t rem = i, src = 0, k = 0;
        for (int j = oi; j >= 0; j--) {
            size_t c = rem % (size_t)out->shape[j];
            rem /= (size_t)out->shape[j];
            if (j == oi)
                k = c;
            else
                src += c * in_str[map[j]];
        }
        size_t r = (offset >= 0) ? k : k + (size_t)(-offset);
        size_t c = (offset >= 0) ? k + (size_t)offset : k;
        if (r >= (size_t)a->shape[dim1] || c >= (size_t)a->shape[dim2])
            cml_store_f64(od, i, out->dtype, 0.0);
        else
            ELEM_COPY(od, i, ad, src + r * in_str[dim1] + c * in_str[dim2], esz);
    }
    return 0;
}

/**
 * Dtype-generic element copy for movement/layout ops on non-f32 tensors; 0 on success, -1 if
 * unsupported.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @param od (void*)
 * @return (int)
 */
static int layout_kernel(struct IRNode* node, Tensor* out, void* od) {
    Tensor* a  = in_at(node, 0);
    size_t esz = cml_dtype_size(out->dtype);
    if (!od || esz == 0)
        return -1;
    const void* ad = a ? a->data : NULL;
    size_t an      = a ? a->numel : 0;

    switch (node->type) {
    case UOP_FILL: {
        FillParams* p = (FillParams*)node->params;
        return cml_cpu_lazy_fill(out, p ? p->value : 0.0f);
    }
    case UOP_CONST: {
        ConstParams* p = (ConstParams*)node->params;
        if (!p || !p->data)
            return -1;
        return cml_cpu_lazy_const(out, p->data, p->data_size);
    }
    case UOP_ARANGE_OP: {
        ArangeParams* p = (ArangeParams*)node->params;
        return p ? cml_cpu_lazy_arange(out, p->start, p->step) : -1;
    }
    case UOP_EYE_OP: {
        EyeParams* p = (EyeParams*)node->params;
        return p ? cml_cpu_lazy_eye(out, p->n) : -1;
    }
    case UOP_RAND_UNIFORM:
    case UOP_RAND_NORMAL: {
        RandParams* p = (RandParams*)node->params;
        if (!p)
            return -1;
        return node->type == UOP_RAND_UNIFORM ? cml_cpu_lazy_rand_uniform(out, p->rng)
                                              : cml_cpu_lazy_rand_normal(out, p->rng);
    }
    case UOP_RAND_INT: {
        RandIntParams* p = (RandIntParams*)node->params;
        return p ? cml_cpu_lazy_rand_int(out, p->low, p->high, p->rng) : -1;
    }
    case UOP_ALLOC:
        return 0;

    case UOP_RESHAPE:
    case UOP_FLATTEN:
    case UOP_UNFLATTEN:
        if (!ad)
            return -1;
        if (od == ad)
            return 0;
        if (an == out->numel) {
            memcpy(od, ad, out->numel * esz);
            return 0;
        }
        for (size_t i = 0; i < out->numel; i++)
            ELEM_COPY(od, i, ad, bidx(i, an), esz);
        return 0;

    case UOP_MESHGRID: {
        if (!ad || an == 0)
            return -1;
        for (size_t r = 0; r < out->numel / an; r++)
            memcpy((uint8_t*)od + r * an * esz, ad, an * esz);
        return 0;
    }

    case UOP_EXPAND: {
        if (!ad)
            return -1;
        if (an == out->numel) {
            if (od != ad)
                memcpy(od, ad, out->numel * esz);
            return 0;
        }
        if (od == ad) {
            void* nb = cml_buffer_cache_alloc(out->numel * esz);
            if (!nb)
                return -1;
            out->data              = nb;
            out->owns_data         = true;
            out->from_buffer_cache = true;
            od                     = nb;
        }
        for (size_t i = 0; i < out->numel; i++)
            ELEM_COPY(od, i, ad, cml_bcast_index(a, out, i), esz);
        return 0;
    }

    case UOP_PERMUTE: {
        PermuteParams* p = (PermuteParams*)node->params;
        int nd           = a ? a->ndim : 0;
        if (!ad || !p || !p->perm || nd <= 0 || nd > 16)
            return -1;
        size_t in_str[16], pstr[16];
        size_t s = 1;
        for (int i = nd - 1; i >= 0; i--) {
            in_str[i] = s;
            s *= (size_t)a->shape[i];
        }
        for (int i = 0; i < nd; i++)
            pstr[i] = in_str[p->perm[i]];
        int coord[16] = {0};
        size_t lin    = 0;
        for (size_t o = 0; o < out->numel; o++) {
            ELEM_COPY(od, o, ad, lin, esz);
            for (int i = nd - 1; i >= 0; i--) {
                lin += pstr[i];
                if (++coord[i] < out->shape[i])
                    break;
                coord[i] = 0;
                lin -= pstr[i] * (size_t)out->shape[i];
            }
        }
        return 0;
    }

    case UOP_SLICE: {
        SliceParams* p = (SliceParams*)node->params;
        if (!ad)
            return -1;
        if (!p || !p->start || !p->end) {
            size_t n = out->numel < an ? out->numel : an;
            memcpy(od, ad, n * esz);
            return 0;
        }
        memset(od, 0, out->numel * esz);
        for (size_t i = 0; i < out->numel; i++) {
            size_t src;
            if (cml_slice_src(a, a, out, p, i, &src))
                ELEM_COPY(od, i, ad, src, esz);
        }
        return 0;
    }

    case UOP_SHRINK: {
        ShrinkParams* p = (ShrinkParams*)node->params;
        int nd          = a ? a->ndim : 0;
        if (!ad || !p || nd <= 0 || nd > 16)
            return -1;
        size_t in_str[16], s = 1;
        for (int d = nd - 1; d >= 0; d--) {
            in_str[d] = s;
            s *= (size_t)a->shape[d];
        }
        size_t src    = 0;
        int coord[16] = {0};
        for (int d = 0; d < nd; d++)
            src += (size_t)p->starts[d] * in_str[d];
        for (size_t i = 0; i < out->numel; i++) {
            if (src < an)
                ELEM_COPY(od, i, ad, src, esz);
            for (int d = nd - 1; d >= 0; d--) {
                src += in_str[d];
                if (++coord[d] < out->shape[d])
                    break;
                coord[d] = 0;
                src -= in_str[d] * (size_t)out->shape[d];
            }
        }
        return 0;
    }

    case UOP_CAT:
    case UOP_STACK: {
        bool stack = node->type == UOP_STACK;
        int pdim   = stack ? (node->params ? ((StackParams*)node->params)->dim : 0)
                           : (node->params ? ((CatParams*)node->params)->dim : 0);
        int dim    = axis_of(pdim, out->ndim);
        if (dim < 0 || node->num_inputs < 1)
            return -1;

        size_t outer = 1, inner = 1;
        for (int d = 0; d < dim; d++)
            outer *= (size_t)out->shape[d];
        for (int d = dim + 1; d < out->ndim; d++)
            inner *= (size_t)out->shape[d];
        size_t out_count = (size_t)out->shape[dim];

        size_t placed = 0;
        for (int t = 0; t < node->num_inputs; t++) {
            Tensor* s = in_at(node, t);
            if (!s || !s->data || s->ndim != out->ndim - (stack ? 1 : 0))
                return -1;
            size_t cnt = stack ? 1 : (size_t)s->shape[dim];
            if (placed + cnt > out_count)
                return -1;
            size_t run = cnt * inner;
            for (size_t o = 0; o < outer; o++) {
                size_t dst = (o * out_count + placed) * inner, from = o * run;
                if (s->dtype == out->dtype)
                    memcpy((uint8_t*)od + dst * esz, (const uint8_t*)s->data + from * esz,
                           run * esz);
                else
                    for (size_t k = 0; k < run; k++)
                        cml_store_f64(od, dst + k, out->dtype,
                                      cml_load_f64(s->data, from + k, s->dtype));
            }
            placed += cnt;
        }
        return (placed == out_count) ? 0 : -1;
    }

    case UOP_SCATTER: {
        Tensor* idx = in_at(node, 1);
        Tensor* src = in_at(node, 2);
        if (!ad || !idx || !idx->data || !src || !src->data)
            return -1;
        {
            ScatterParams* p = (ScatterParams*)node->params;
            int dim          = p ? p->dim : 0;
            if (dim < 0)
                dim += out->ndim;
            return scatter_nd_typed(node, ad, idx, src, out, od, dim, esz);
        }
    }

    case UOP_GATHER: {
        Tensor* idx = in_at(node, 1);
        if (!ad || !od || !idx || !idx->data || idx->numel == 0)
            return -1;
        GatherParams* p = (GatherParams*)node->params;
        int dim         = p ? p->dim : -1;
        if (dim < 0)
            dim += a->ndim;
        if (dim < 0 || dim >= a->ndim)
            return -1;

        size_t outer = 1, inner = 1;
        for (int d = 0; d < dim; d++)
            outer *= (size_t)a->shape[d];
        for (int d = dim + 1; d < a->ndim; d++)
            inner *= (size_t)a->shape[d];
        size_t dim_size = (size_t)a->shape[dim];

        size_t picks = outer == 1 ? idx->numel : outer;
        if ((outer != 1 && idx->numel != outer) || picks * inner != out->numel)
            return -1;
        for (size_t j = 0; j < picks; j++) {
            int64_t iv = cml_load_i64(idx->data, j, idx->dtype);
            if (iv < 0 || (size_t)iv >= dim_size) {
                LOG_ERROR("typed GATHER: index %lld out of bounds [0, %zu)", (long long)iv,
                          dim_size);
                return -1;
            }
            size_t row = outer == 1 ? 0 : j;
            for (size_t k = 0; k < inner; k++)
                ELEM_COPY(od, j * inner + k, ad, (row * dim_size + (size_t)iv) * inner + k, esz);
        }
        return 0;
    }

    case UOP_ROLL: {
        RollParams* p = (RollParams*)node->params;
        if (!ad || !p)
            return -1;
        int dim = axis_of(a->ndim == 1 ? 0 : p->dim, a->ndim);
        if (dim < 0)
            return -1;
        size_t outer, cnt, inner;
        cml_lanes_of(a, dim, &outer, &cnt, &inner);
        if (cnt == 0)
            return 0;
        int s = (int)(((p->shift % (int)cnt) + (int)cnt) % (int)cnt);
        for (size_t o = 0; o < outer; o++)
            for (size_t j = 0; j < cnt; j++)
                for (size_t m = 0; m < inner; m++)
                    ELEM_COPY(od, (o * cnt + (j + (size_t)s) % cnt) * inner + m, ad,
                              (o * cnt + j) * inner + m, esz);
        return 0;
    }

    case UOP_FLIP: {
        FlipParams* p = (FlipParams*)node->params;
        if (!ad || !p)
            return -1;
        int dim = axis_of(a->ndim == 1 ? 0 : p->dim, a->ndim);
        if (dim < 0)
            return -1;
        size_t outer, cnt, inner;
        cml_lanes_of(a, dim, &outer, &cnt, &inner);
        for (size_t o = 0; o < outer; o++)
            for (size_t j = 0; j < cnt; j++)
                for (size_t m = 0; m < inner; m++)
                    ELEM_COPY(od, (o * cnt + (cnt - 1 - j)) * inner + m, ad,
                              (o * cnt + j) * inner + m, esz);
        return 0;
    }

    case UOP_TILE: {
        TileParams* p = (TileParams*)node->params;
        if (!ad || !p)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t src = 0, rem = i, str = 1;
            for (int d = out->ndim - 1; d >= 0; d--) {
                int coord = (int)(rem % (size_t)out->shape[d]);
                rem /= (size_t)out->shape[d];
                src += (size_t)(coord % a->shape[d]) * str;
                str *= (size_t)a->shape[d];
            }
            ELEM_COPY(od, i, ad, src, esz);
        }
        return 0;
    }

    case UOP_REPEAT_INTERLEAVE: {
        RepeatInterleaveParams* p = (RepeatInterleaveParams*)node->params;
        if (!ad || !p || p->repeats <= 0)
            return -1;
        int dim = axis_of(a->ndim == 1 ? 0 : p->dim, a->ndim);
        if (dim < 0)
            return -1;
        size_t outer, cnt, inner;
        cml_lanes_of(a, dim, &outer, &cnt, &inner);
        size_t reps = (size_t)p->repeats;
        for (size_t o = 0; o < outer; o++)
            for (size_t j = 0; j < cnt; j++)
                for (size_t r = 0; r < reps; r++)
                    for (size_t m = 0; m < inner; m++)
                        ELEM_COPY(od, ((o * cnt + j) * reps + r) * inner + m, ad,
                                  (o * cnt + j) * inner + m, esz);
        return 0;
    }

    case UOP_DIAG: {
        DiagParams* p = (DiagParams*)node->params;
        int off       = p ? p->offset : 0;
        if (!ad)
            return -1;
        memset(od, 0, out->numel * esz);
        if (a->ndim == 1) {
            int n = out->shape[0];
            for (int i = 0; i < a->shape[0]; i++) {
                int r = (off >= 0) ? i : i - off, c = (off >= 0) ? i + off : i;
                if (r >= 0 && r < n && c >= 0 && c < n)
                    ELEM_COPY(od, (size_t)r * n + c, ad, (size_t)i, esz);
            }
            return 0;
        }
        if (a->ndim == 2) {
            int rows = a->shape[0], cols = a->shape[1];
            for (int i = 0, oi = 0; oi < (int)out->numel; i++) {
                int r = (off >= 0) ? i : i - off, c = (off >= 0) ? i + off : i;
                if (r < 0 || r >= rows || c < 0 || c >= cols)
                    break;
                ELEM_COPY(od, (size_t)oi++, ad, (size_t)r * cols + c, esz);
            }
            return 0;
        }
        return -1;
    }

    case UOP_DIAGONAL: {
        DiagParams* p = (DiagParams*)node->params;
        if (!ad)
            return -1;
        return diagonal_nd_typed(ad, a, out, od, p ? p->offset : 0, p ? p->dim1 : 0,
                                 p ? p->dim2 : 1, esz);
    }

    case UOP_TRIU:
    case UOP_TRIL: {
        TriParams* p = (TriParams*)node->params;
        int diag     = p ? p->diagonal : 0;
        if (!ad || a->ndim < 2)
            return -1;
        int rows = a->shape[a->ndim - 2], cols = a->shape[a->ndim - 1];
        size_t plane = (size_t)rows * (size_t)cols;
        bool upper   = (node->type == UOP_TRIU);
        if (plane == 0)
            return 0;
        for (size_t b = 0; b < an / plane; b++)
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) {
                    size_t i  = b * plane + (size_t)r * cols + c;
                    bool keep = upper ? (c >= r + diag) : (c <= r + diag);
                    if (keep)
                        ELEM_COPY(od, i, ad, i, esz);
                    else
                        cml_store_f64(od, i, out->dtype, 0.0);
                }
        return 0;
    }

    case UOP_WHERE: {
        Tensor* x = in_at(node, 1);
        Tensor* y = in_at(node, 2);
        Tensor* c = in_at(node, 0);
        if (!c || !x || !y || !c->data || !x->data || !y->data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            bool t    = num_at(node, 0, cml_bcast_index(c, out, i)) != 0.0;
            Tensor* s = t ? x : y;
            size_t si = cml_bcast_index(s, out, i);
            if (s->dtype == out->dtype)
                ELEM_COPY(od, i, s->data, si, esz);
            else
                cml_store_f64(od, i, out->dtype, cml_load_f64(s->data, si, s->dtype));
        }
        return 0;
    }

    case UOP_MASKED_FILL: {
        Tensor* m           = in_at(node, 1);
        MaskedFillParams* p = (MaskedFillParams*)node->params;
        if (!ad || !m || !m->data)
            return -1;
        double fv = p ? (double)p->value : 0.0;
        for (size_t i = 0; i < out->numel; i++) {
            if (num_at(node, 1, cml_bcast_index(m, out, i)) != 0.0)
                cml_store_f64(od, i, out->dtype, fv);
            else
                ELEM_COPY(od, i, ad, cml_bcast_index(a, out, i), esz);
        }
        return 0;
    }

    case UOP_MASKED_SELECT: {
        Tensor* m = in_at(node, 1);
        if (!ad || !m || !m->data)
            return -1;
        size_t cnt = 0;
        for (size_t i = 0; i < an && i < m->numel; i++)
            if (num_at(node, 1, i) != 0.0)
                ELEM_COPY(od, cnt++, ad, i, esz);
        for (size_t i = cnt; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        if (node->output_shape && node->output_ndim == 1)
            node->output_shape[0] = (int)cnt;
        out->numel    = cnt;
        out->shape[0] = (int)cnt;
        return 0;
    }

    case UOP_ONE_HOT: {
        OneHotParams* p = (OneHotParams*)node->params;
        int nc          = p ? p->num_classes : 0;
        if (!ad || nc <= 0)
            return -1;
        memset(od, 0, out->numel * esz);
        for (size_t i = 0; i < an; i++) {
            int cls = (int)num_at(node, 0, i);
            if (cls >= 0 && cls < nc)
                cml_store_f64(od, i * (size_t)nc + (size_t)cls, out->dtype, 1.0);
        }
        return 0;
    }

    case UOP_PAD: {
        PadParams* p = (PadParams*)node->params;
        if ((!ad && a->numel > 0) || !p || a->ndim <= 0 || a->ndim > CML_MAX_NDIM ||
            out->ndim != a->ndim)
            return -1;
        pad_nd_typed(ad, a, out, od, p, esz);
        return 0;
    }

    default:
        return -1;
    }
}

/**
 * Typed dispatch for movement/layout ops (reshape/permute/slice/pad/...).
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
static int exec_layout(struct IRNode* node, Tensor* out) {
    return layout_kernel(node, out, out->data);
}

/**
 * Reduce axis: the params' first dim, or -1 for a whole-tensor reduction.
 * @param node (struct IRNode*)
 * @param a (const Tensor*)
 * @return (int)
 */
static int reduce_dim_of(struct IRNode* node, const Tensor* a) {
    ReduceParams* rp = (ReduceParams*)node->params;
    if (!rp || !rp->dims || rp->num_dims <= 0)
        return -1;
    return axis_of(rp->dims[0], a->ndim);
}

/**
 * Typed dispatch for reduction ops, resolving the reduced axis and output dtype.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
static int exec_reduce_like(struct IRNode* node, Tensor* out) {
    Tensor* a = in_at(node, 0);
    if (!a || !a->data || !out->data)
        return -1;
    UOpType t = node->type;

    if (t == UOP_TRACE) {
        if (a->ndim != 2)
            return -1;
        int rows = a->shape[0], cols = a->shape[1];
        int n    = rows < cols ? rows : cols;
        double s = 0;
        for (int i = 0; i < n; i++)
            s += cml_load_f64(a->data, (size_t)i * cols + i, a->dtype);
        cml_store_f64(out->data, 0, out->dtype, s);
        return 0;
    }

    switch (t) {
    case UOP_PROD:
    case UOP_LOGSUMEXP:
    case UOP_VAR:
    case UOP_STD:
    case UOP_ALL:
    case UOP_ANY:
    case UOP_ARGMAX:
    case UOP_ARGMIN:
        break;
    default:
        return -1;
    }

    int dim      = reduce_dim_of(node, a);
    size_t outer = 1, cnt = a->numel, inner = 1;
    if (dim >= 0)
        cml_lanes_of(a, dim, &outer, &cnt, &inner);
    if (cnt == 0)
        return -1;

    for (size_t o = 0; o < outer; o++) {
        for (size_t m = 0; m < inner; m++) {
            size_t base = o * cnt * inner + m;
            double acc;
            switch (t) {
            case UOP_PROD:
                acc = 1.0;
                for (size_t j = 0; j < cnt; j++)
                    acc *= cml_load_f64(a->data, base + j * inner, a->dtype);
                break;
            case UOP_ALL:
                acc = 1.0;
                for (size_t j = 0; j < cnt; j++)
                    if (cml_load_f64(a->data, base + j * inner, a->dtype) == 0.0) {
                        acc = 0.0;
                        break;
                    }
                break;
            case UOP_ANY:
                acc = 0.0;
                for (size_t j = 0; j < cnt; j++)
                    if (cml_load_f64(a->data, base + j * inner, a->dtype) != 0.0) {
                        acc = 1.0;
                        break;
                    }
                break;
            case UOP_LOGSUMEXP: {
                double mx = cml_load_f64(a->data, base, a->dtype);
                for (size_t j = 1; j < cnt; j++) {
                    double v = cml_load_f64(a->data, base + j * inner, a->dtype);
                    if (v > mx)
                        mx = v;
                }
                double s = 0;
                for (size_t j = 0; j < cnt; j++)
                    s += exp(cml_load_f64(a->data, base + j * inner, a->dtype) - mx);
                acc = isinf(mx) ? mx : mx + log(s);
                break;
            }
            case UOP_VAR:
            case UOP_STD: {
                double mean = 0;
                for (size_t j = 0; j < cnt; j++)
                    mean += cml_load_f64(a->data, base + j * inner, a->dtype);
                mean /= (double)cnt;
                double v = 0;
                for (size_t j = 0; j < cnt; j++) {
                    double d = cml_load_f64(a->data, base + j * inner, a->dtype) - mean;
                    v += d * d;
                }
                v /= (double)cnt;
                acc = (t == UOP_STD) ? sqrt(v) : v;
                break;
            }
            default: {
                bool want_max = (t == UOP_ARGMAX);
                double best   = cml_load_f64(a->data, base, a->dtype);
                size_t bi     = 0;
                for (size_t j = 1; j < cnt; j++) {
                    double v = cml_load_f64(a->data, base + j * inner, a->dtype);
                    if (best == best && (v != v || (want_max ? v > best : v < best))) {
                        best = v;
                        bi   = j;
                    }
                }
                acc = (double)bi;
                break;
            }
            }
            size_t oi = o * inner + m;
            if (oi < out->numel)
                cml_store_f64(out->data, oi, out->dtype, acc);
        }
    }
    return 0;
}

/**
 * Typed dispatch for cumulative ops (cumsum/cumprod) along an axis.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
static int exec_cumulative(struct IRNode* node, Tensor* out) {
    Tensor* a = in_at(node, 0);
    if (!a || !a->data || !out->data)
        return -1;
    UOpType t = node->type;
    switch (t) {
    case UOP_CUMSUM:
    case UOP_CUMPROD:
    case UOP_CUMMAX:
    case UOP_CUMMIN:
    case UOP_LOGCUMSUMEXP:
        break;
    default:
        return -1;
    }
    CumsumParams* p = (CumsumParams*)node->params;
    int dim         = axis_of(p ? p->dim : (a->ndim - 1), a->ndim);
    if (dim < 0)
        return -1;

    size_t outer, cnt, inner;
    cml_lanes_of(a, dim, &outer, &cnt, &inner);
    for (size_t o = 0; o < outer; o++)
        for (size_t m = 0; m < inner; m++) {
            size_t base = o * cnt * inner + m;
            double acc  = (t == UOP_CUMPROD)        ? 1.0
                          : (t == UOP_CUMMAX)       ? -INFINITY
                          : (t == UOP_CUMMIN)       ? INFINITY
                          : (t == UOP_LOGCUMSUMEXP) ? -INFINITY
                                                    : 0.0;
            for (size_t j = 0; j < cnt; j++) {
                size_t k = base + j * inner;
                double v = cml_load_f64(a->data, k, a->dtype);
                switch (t) {
                case UOP_CUMSUM:
                    acc += v;
                    break;
                case UOP_CUMPROD:
                    acc *= v;
                    break;
                case UOP_CUMMAX:
                    if (v != v || v > acc)
                        acc = v;
                    break;
                case UOP_CUMMIN:
                    if (v != v || v < acc)
                        acc = v;
                    break;
                default: {
                    double mx = fmax(acc, v);
                    acc       = isinf(mx) && mx < 0 ? mx : mx + log(exp(acc - mx) + exp(v - mx));
                    break;
                }
                }
                cml_store_f64(out->data, k, out->dtype, acc);
            }
        }
    return 0;
}

typedef struct {
    double f;
    int64_t i;
    size_t at;
} SortKey;

/**
 * Strict ascending order of two sort keys, with NaN above every number.
 * @param x (const SortKey*)
 * @param y (const SortKey*)
 * @return (bool)
 */
static bool key_less(const SortKey* x, const SortKey* y) {
    if (y->f != y->f)
        return x->f == x->f;
    return x->f < y->f || (x->f == y->f && x->i < y->i);
}

/**
 * Stable bottom-up merge sort.
 * @param keys (SortKey*) sorted in place
 * @param scratch (SortKey*) room for @p n keys
 * @param n (size_t)
 * @param desc (bool)
 * @return (void)
 */
static void sort_keys(SortKey* keys, SortKey* scratch, size_t n, bool desc) {
    SortKey *from = keys, *to = scratch;
    for (size_t width = 1; width < n; width *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * width) {
            size_t mid = lo + width < n ? lo + width : n, hi = mid + width < n ? mid + width : n;
            size_t l = lo, r = mid;
            for (size_t o = lo; o < hi; o++) {
                bool right = l == mid || (r < hi && (desc ? key_less(&from[l], &from[r])
                                                          : key_less(&from[r], &from[l])));
                to[o]      = from[right ? r++ : l++];
            }
        }
        SortKey* swap = from;
        from          = to;
        to            = swap;
    }
    if (from != keys)
        memcpy(keys, from, n * sizeof(*keys));
}

/**
 * Typed dispatch for ordering ops (sort/argsort/topk) along an axis.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
static int exec_order(struct IRNode* node, Tensor* out) {
    Tensor* a = in_at(node, 0);
    if (!a || !a->data || !out->data)
        return -1;

    int dim;
    size_t k;
    bool desc;
    bool want_idx;
    if (node->type == UOP_SORT || node->type == UOP_ARGSORT) {
        SortParams* p = (SortParams*)node->params;
        dim           = axis_of(p ? p->dim : (a->ndim - 1), a->ndim);
        desc          = p ? p->descending : false;
        want_idx      = (node->type == UOP_ARGSORT);
        k             = (dim >= 0) ? (size_t)a->shape[dim] : 0;
    } else if (node->type == UOP_TOPK) {
        TopkParams* p = (TopkParams*)node->params;
        dim           = axis_of(p ? p->dim : (a->ndim - 1), a->ndim);
        desc          = p ? p->largest : true;
        want_idx      = false;
        k             = p ? (size_t)p->k : 1;
    } else {
        return -1;
    }
    if (dim < 0)
        return -1;

    size_t outer, cnt, inner;
    cml_lanes_of(a, dim, &outer, &cnt, &inner);
    if (k > cnt)
        k = cnt;
    if (cnt == 0)
        return 0;
    SortKey* keys = cml_malloc(2 * cnt * sizeof(SortKey));
    if (!keys)
        return -1;
    bool is_float = cml_dtype_is_float(a->dtype);
    for (size_t o = 0; o < outer; o++)
        for (size_t m = 0; m < inner; m++) {
            size_t base = o * cnt * inner + m;
            for (size_t j = 0; j < cnt; j++) {
                size_t at = base + j * inner;
                int64_t v = is_float ? 0 : cml_load_i64(a->data, at, a->dtype);
                keys[j]   = (SortKey){.f  = is_float ? cml_load_f64(a->data, at, a->dtype) : 0.0,
                                      .i  = a->dtype == DTYPE_UINT64 ? v ^ INT64_MIN : v,
                                      .at = j};
            }
            sort_keys(keys, keys + cnt, cnt, desc);
            for (size_t i = 0; i < k; i++) {
                size_t oi = (o * k + i) * inner + m;
                if (want_idx)
                    cml_store_f64(out->data, oi, out->dtype, (double)keys[i].at);
                else
                    ELEM_COPY(out->data, oi, a->data, base + keys[i].at * inner,
                              cml_dtype_size(a->dtype));
            }
        }
    cml_free(keys);
    return 0;
}

static int exec_compute(struct IRNode* node, Tensor* out) {
    Tensor* a = in_at(node, 0);
    void* od  = out->data;
    if (!od)
        return -1;

    switch (node->type) {
    case UOP_NONZERO:
        if (!a || !a->data)
            return -1;
        cml_nonzero_nd(a, od, out->dtype, out->numel);
        return 0;

    case UOP_LERP: {
        Tensor* b  = in_at(node, 1);
        Tensor* tt = in_at(node, 2);
        if (!a || !b || !a->data || !b->data)
            return -1;
        bool tensor_t = tt && tt->data;
        for (size_t i = 0; i < out->numel; i++) {
            double x = num_at(node, 0, cml_bcast_index(a, out, i));
            double y = num_at(node, 1, cml_bcast_index(b, out, i));
            double w = tensor_t ? num_at(node, 2, cml_bcast_index(tt, out, i)) : 0.5;
            cml_store_f64(od, i, out->dtype, x + w * (y - x));
        }
        return 0;
    }

    case UOP_LINEAR: {
        Tensor* w = in_at(node, 1);
        Tensor* b = in_at(node, 2);
        if (!a || !w || !a->data || !w->data)
            return -1;
        if (a->ndim < 2 || w->ndim != 2)
            return -1;
        size_t K = (size_t)a->shape[a->ndim - 1];
        size_t N = (size_t)w->shape[0];
        if (K == 0 || (size_t)w->shape[1] != K)
            return -1;
        size_t rows = a->numel / K;
        for (size_t m = 0; m < rows; m++)
            for (size_t n = 0; n < N; n++) {
                double s = 0;
                for (size_t k = 0; k < K; k++)
                    s += cml_load_f64(a->data, m * K + k, a->dtype) *
                         cml_load_f64(w->data, n * K + k, w->dtype);
                if (b && b->data)
                    s += cml_load_f64(b->data, n, b->dtype);
                cml_store_f64(od, m * N + n, out->dtype, s);
            }
        return 0;
    }

    case UOP_MAXPOOL2D:
    case UOP_AVGPOOL2D: {
        Pool2DParams* p = (Pool2DParams*)node->params;
        if (!a || !a->data || !p || a->ndim != 4)
            return -1;
        bool is_max = (node->type == UOP_MAXPOOL2D);
        int N = a->shape[0], C = a->shape[1], H = a->shape[2], W = a->shape[3];
        int kh = p->kernel_size[0], kw = p->kernel_size[1];
        int sh = p->stride[0] > 0 ? p->stride[0] : kh;
        int sw = p->stride[1] > 0 ? p->stride[1] : kw;
        int ph = p->padding[0], pw = p->padding[1];
        int dh = p->dilation[0] > 0 ? p->dilation[0] : 1;
        int dw = p->dilation[1] > 0 ? p->dilation[1] : 1;
        int OH = out->shape[2], OW = out->shape[3];
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
                for (int oh = 0; oh < OH; oh++)
                    for (int ow = 0; ow < OW; ow++) {
                        double acc = is_max ? -INFINITY : 0.0;
                        int count  = 0;
                        for (int i = 0; i < kh; i++) {
                            int ih = oh * sh - ph + i * dh;
                            for (int j = 0; j < kw; j++) {
                                int iw = ow * sw - pw + j * dw;
                                if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                                    if (!is_max && p->count_include_pad)
                                        count++;
                                    continue;
                                }
                                size_t si = (((size_t)n * C + c) * H + ih) * W + iw;
                                double v  = cml_load_f64(a->data, si, a->dtype);
                                if (is_max) {
                                    if (v != v || v > acc || count == 0)
                                        acc = v;
                                    count++;
                                } else {
                                    acc += v;
                                    count++;
                                }
                            }
                        }
                        size_t oi = (((size_t)n * C + c) * OH + oh) * OW + ow;
                        cml_store_f64(od, oi, out->dtype,
                                      count ? (is_max ? acc : acc / count) : 0.0);
                    }
        return 0;
    }

    case UOP_UNFOLD: {
        UnfoldParams* p = (UnfoldParams*)node->params;
        if (!a || !a->data || !p || p->stride <= 0)
            return -1;
        int ks = p->kernel_size, st = p->stride;
        int last     = a->shape[a->ndim - 1];
        int nw       = (last - ks) / st + 1;
        size_t batch = 1;
        for (int d = 0; d < a->ndim - 1; d++)
            batch *= (size_t)a->shape[d];
        for (size_t b = 0; b < batch; b++)
            for (int w = 0; w < nw; w++)
                for (int k = 0; k < ks; k++)
                    cml_store_f64(od, (b * (size_t)nw + w) * ks + k, out->dtype,
                                  cml_load_f64(a->data, b * (size_t)last + w * st + k, a->dtype));
        return 0;
    }

    case UOP_FOLD: {
        FoldParams* p = (FoldParams*)node->params;
        if (!a || !a->data || !p)
            return -1;
        int ks = p->kernel_size, st = p->stride, L = p->output_len;
        int nd = a->ndim, nw = a->shape[nd - 2];
        size_t batch = 1;
        for (int d = 0; d < nd - 2; d++)
            batch *= (size_t)a->shape[d];
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        for (size_t b = 0; b < batch; b++)
            for (int w = 0; w < nw; w++)
                for (int k = 0; k < ks; k++) {
                    size_t oi = b * (size_t)L + (size_t)(w * st + k);
                    cml_store_f64(
                        od, oi, out->dtype,
                        cml_load_f64(od, oi, out->dtype) +
                            cml_load_f64(a->data, (b * (size_t)nw + w) * ks + k, a->dtype));
                }
        return 0;
    }

    case UOP_IM2COL: {
        Im2colParams* p = (Im2colParams*)node->params;
        if (!a || !a->data || !p || a->ndim != 4)
            return -1;
        int N = a->shape[0], C = a->shape[1], H = a->shape[2], W = a->shape[3];
        int OH   = (H + 2 * p->ph - p->dh * (p->kh - 1) - 1) / p->sh + 1;
        int OW   = (W + 2 * p->pw - p->dw * (p->kw - 1) - 1) / p->sw + 1;
        size_t K = (size_t)C * p->kh * p->kw;
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
                for (int ki = 0; ki < p->kh; ki++)
                    for (int kj = 0; kj < p->kw; kj++) {
                        size_t col = ((size_t)c * p->kh + ki) * p->kw + kj;
                        for (int oh = 0; oh < OH; oh++) {
                            int ih = oh * p->sh + ki * p->dh - p->ph;
                            if (ih < 0 || ih >= H)
                                continue;
                            for (int ow = 0; ow < OW; ow++) {
                                int iw = ow * p->sw + kj * p->dw - p->pw;
                                if (iw < 0 || iw >= W)
                                    continue;
                                size_t row = (size_t)(n * OH + oh) * OW + ow;
                                size_t si  = (((size_t)n * C + c) * H + ih) * W + iw;
                                cml_store_f64(od, row * K + col, out->dtype,
                                              cml_load_f64(a->data, si, a->dtype));
                            }
                        }
                    }
        return 0;
    }

    case UOP_COL2IM: {
        Col2imParams* p = (Col2imParams*)node->params;
        if (!a || !a->data || !p)
            return -1;
        int C = p->C, H = p->H, W = p->W;
        int OH   = (H + 2 * p->ph - p->dh * (p->kh - 1) - 1) / p->sh + 1;
        int OW   = (W + 2 * p->pw - p->dw * (p->kw - 1) - 1) / p->sw + 1;
        size_t K = (size_t)C * p->kh * p->kw;
        int N    = (OH * OW > 0) ? (int)(a->shape[0] / (OH * OW)) : 0;
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++)
                for (int ki = 0; ki < p->kh; ki++)
                    for (int kj = 0; kj < p->kw; kj++) {
                        size_t col = ((size_t)c * p->kh + ki) * p->kw + kj;
                        for (int oh = 0; oh < OH; oh++) {
                            int ih = oh * p->sh + ki * p->dh - p->ph;
                            if (ih < 0 || ih >= H)
                                continue;
                            for (int ow = 0; ow < OW; ow++) {
                                int iw = ow * p->sw + kj * p->dw - p->pw;
                                if (iw < 0 || iw >= W)
                                    continue;
                                size_t row = (size_t)(n * OH + oh) * OW + ow;
                                size_t oi  = (((size_t)n * C + c) * H + ih) * W + iw;
                                cml_store_f64(od, oi, out->dtype,
                                              cml_load_f64(od, oi, out->dtype) +
                                                  cml_load_f64(a->data, row * K + col, a->dtype));
                            }
                        }
                    }
        return 0;
    }

    case UOP_SCATTER_ADD: {
        ScatterAddParams* p = (ScatterAddParams*)node->params;
        Tensor* src         = in_at(node, 1);
        if (!a || !a->data || !src || !src->data || !p)
            return -1;
        int dim = axis_of(p->dim, src->ndim);
        if (dim < 0)
            return -1;
        size_t outer = 1, inner = 1;
        for (int d = 0; d < dim; d++)
            outer *= (size_t)src->shape[d];
        for (int d = dim + 1; d < src->ndim; d++)
            inner *= (size_t)src->shape[d];
        size_t sdim = (size_t)src->shape[dim], odim = (size_t)p->dim_size;
        bool per_elem = a->numel == src->numel;
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        for (size_t o = 0; o < outer; o++)
            for (size_t j = 0; j < sdim; j++) {
                int k = 0;
                for (size_t m = 0; m < inner; m++) {
                    if (m == 0 || per_elem)
                        k = (int)num_at(node, 0,
                                        per_elem   ? (o * sdim + j) * inner + m
                                        : dim == 0 ? j
                                                   : o * sdim + j);
                    if (k < 0 || k >= (int)odim)
                        continue;
                    size_t oi = (o * odim + (size_t)k) * inner + m;
                    cml_store_f64(
                        od, oi, out->dtype,
                        cml_load_f64(od, oi, out->dtype) +
                            cml_load_f64(src->data, (o * sdim + j) * inner + m, src->dtype));
                }
            }
        return 0;
    }

    case UOP_CONV3D: {
        Conv3DParams* p = (Conv3DParams*)node->params;
        Tensor* w       = in_at(node, 1);
        Tensor* bi      = in_at(node, 2);
        if (!a || !w || !a->data || !w->data || !p)
            return -1;
        int B = a->shape[0], IC = a->shape[1], ID = a->shape[2], IH = a->shape[3], IW = a->shape[4];
        int OC = w->shape[0], KD = w->shape[2], KH = w->shape[3], KW = w->shape[4];
        int OD = out->shape[2], OH = out->shape[3], OW = out->shape[4];
        for (int b = 0; b < B; b++)
            for (int oc = 0; oc < OC; oc++)
                for (int odp = 0; odp < OD; odp++)
                    for (int oh = 0; oh < OH; oh++)
                        for (int ow = 0; ow < OW; ow++) {
                            double s = (bi && bi->data)
                                           ? cml_load_f64(bi->data, (size_t)oc, bi->dtype)
                                           : 0.0;
                            for (int ic = 0; ic < IC; ic++)
                                for (int kd = 0; kd < KD; kd++) {
                                    int iz =
                                        odp * p->stride[0] - p->padding[0] + kd * p->dilation[0];
                                    if (iz < 0 || iz >= ID)
                                        continue;
                                    for (int kh = 0; kh < KH; kh++) {
                                        int iy =
                                            oh * p->stride[1] - p->padding[1] + kh * p->dilation[1];
                                        if (iy < 0 || iy >= IH)
                                            continue;
                                        for (int kw = 0; kw < KW; kw++) {
                                            int ix = ow * p->stride[2] - p->padding[2] +
                                                     kw * p->dilation[2];
                                            if (ix < 0 || ix >= IW)
                                                continue;
                                            size_t ii =
                                                ((((size_t)b * IC + ic) * ID + iz) * IH + iy) * IW +
                                                ix;
                                            size_t wi =
                                                ((((size_t)oc * IC + ic) * KD + kd) * KH + kh) *
                                                    KW +
                                                kw;
                                            s += cml_load_f64(a->data, ii, a->dtype) *
                                                 cml_load_f64(w->data, wi, w->dtype);
                                        }
                                    }
                                }
                            size_t oi = ((((size_t)b * OC + oc) * OD + odp) * OH + oh) * OW + ow;
                            cml_store_f64(od, oi, out->dtype, s);
                        }
        return 0;
    }

    case UOP_CONV_TRANSPOSE2D: {
        ConvTranspose2DParams* p = (ConvTranspose2DParams*)node->params;
        Tensor* w                = in_at(node, 1);
        Tensor* bi               = in_at(node, 2);
        if (!a || !w || !a->data || !w->data || !p)
            return -1;
        int B = a->shape[0], IC = a->shape[1], IH = a->shape[2], IW = a->shape[3];
        int OC = w->shape[1], KH = w->shape[2], KW = w->shape[3];
        int OH = out->shape[2], OW = out->shape[3];
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        for (int b = 0; b < B; b++)
            for (int ic = 0; ic < IC; ic++)
                for (int ih = 0; ih < IH; ih++)
                    for (int iw = 0; iw < IW; iw++) {
                        double v = cml_load_f64(
                            a->data, (((size_t)b * IC + ic) * IH + ih) * IW + iw, a->dtype);
                        for (int oc = 0; oc < OC; oc++)
                            for (int kh = 0; kh < KH; kh++) {
                                int oh = ih * p->stride[0] - p->padding[0] + kh * p->dilation[0];
                                if (oh < 0 || oh >= OH)
                                    continue;
                                for (int kw = 0; kw < KW; kw++) {
                                    int ow =
                                        iw * p->stride[1] - p->padding[1] + kw * p->dilation[1];
                                    if (ow < 0 || ow >= OW)
                                        continue;
                                    size_t wi = (((size_t)ic * OC + oc) * KH + kh) * KW + kw;
                                    size_t oi = (((size_t)b * OC + oc) * OH + oh) * OW + ow;
                                    cml_store_f64(od, oi, out->dtype,
                                                  cml_load_f64(od, oi, out->dtype) +
                                                      v * cml_load_f64(w->data, wi, w->dtype));
                                }
                            }
                    }
        if (bi && bi->data)
            for (int b = 0; b < B; b++)
                for (int oc = 0; oc < OC; oc++)
                    for (int oh = 0; oh < OH; oh++)
                        for (int ow = 0; ow < OW; ow++) {
                            size_t oi = (((size_t)b * OC + oc) * OH + oh) * OW + ow;
                            cml_store_f64(od, oi, out->dtype,
                                          cml_load_f64(od, oi, out->dtype) +
                                              cml_load_f64(bi->data, (size_t)oc, bi->dtype));
                        }
        return 0;
    }

    case UOP_CONV_TRANSPOSE3D: {
        ConvTranspose3DParams* p = (ConvTranspose3DParams*)node->params;
        Tensor* w                = in_at(node, 1);
        Tensor* bi               = in_at(node, 2);
        if (!a || !w || !a->data || !w->data || !p)
            return -1;
        int B = a->shape[0], IC = a->shape[1], ID = a->shape[2], IH = a->shape[3], IW = a->shape[4];
        int OC = w->shape[1], KD = w->shape[2], KH = w->shape[3], KW = w->shape[4];
        int OD = out->shape[2], OH = out->shape[3], OW = out->shape[4];
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(od, i, out->dtype, 0.0);
        for (int b = 0; b < B; b++)
            for (int ic = 0; ic < IC; ic++)
                for (int id = 0; id < ID; id++)
                    for (int ih = 0; ih < IH; ih++)
                        for (int iw = 0; iw < IW; iw++) {
                            double v = cml_load_f64(
                                a->data, ((((size_t)b * IC + ic) * ID + id) * IH + ih) * IW + iw,
                                a->dtype);
                            for (int oc = 0; oc < OC; oc++)
                                for (int kd = 0; kd < KD; kd++) {
                                    int odp =
                                        id * p->stride[0] - p->padding[0] + kd * p->dilation[0];
                                    if (odp < 0 || odp >= OD)
                                        continue;
                                    for (int kh = 0; kh < KH; kh++) {
                                        int oh =
                                            ih * p->stride[1] - p->padding[1] + kh * p->dilation[1];
                                        if (oh < 0 || oh >= OH)
                                            continue;
                                        for (int kw = 0; kw < KW; kw++) {
                                            int ow = iw * p->stride[2] - p->padding[2] +
                                                     kw * p->dilation[2];
                                            if (ow < 0 || ow >= OW)
                                                continue;
                                            size_t wi =
                                                ((((size_t)ic * OC + oc) * KD + kd) * KH + kh) *
                                                    KW +
                                                kw;
                                            size_t oi =
                                                ((((size_t)b * OC + oc) * OD + odp) * OH + oh) *
                                                    OW +
                                                ow;
                                            cml_store_f64(
                                                od, oi, out->dtype,
                                                cml_load_f64(od, oi, out->dtype) +
                                                    v * cml_load_f64(w->data, wi, w->dtype));
                                        }
                                    }
                                }
                        }
        if (bi && bi->data)
            for (size_t i = 0; i < out->numel; i++) {
                size_t oc = (i / ((size_t)OD * OH * OW)) % (size_t)OC;
                cml_store_f64(od, i, out->dtype,
                              cml_load_f64(od, i, out->dtype) +
                                  cml_load_f64(bi->data, oc, bi->dtype));
            }
        return 0;
    }

    case UOP_SGD_STEP: {
        SgdStepParams* p = (SgdStepParams*)node->params;
        Tensor* g        = in_at(node, 1);
        Tensor* buf      = in_at(node, 2);
        if (!p || !a || !a->data || !g || !g->data)
            return -1;
        for (size_t j = 0; j < out->numel; j++) {
            double pv = cml_load_f64(a->data, j, a->dtype);
            double gv = cml_load_f64(g->data, j, g->dtype) + (double)p->weight_decay * pv;
            double upd;
            if (p->momentum > 0.0f && buf && buf->data) {
                double b = (double)p->momentum * cml_load_f64(buf->data, j, buf->dtype) +
                           (1.0 - (double)p->dampening) * gv;
                cml_store_f64(buf->data, j, buf->dtype, b);
                upd = p->nesterov ? (gv + (double)p->momentum * b) : b;
            } else {
                upd = gv;
            }
            cml_store_f64(od, j, out->dtype, pv - (double)p->lr * upd);
        }
        return 0;
    }

    case UOP_ADAM_STEP: {
        AdamStepParams* p = (AdamStepParams*)node->params;
        Tensor* g         = in_at(node, 1);
        Tensor* m1        = in_at(node, 2);
        Tensor* m2        = in_at(node, 3);
        Tensor* mx        = in_at(node, 4);
        if (!p || !a || !a->data || !g || !g->data || !m1 || !m1->data || !m2 || !m2->data)
            return -1;
        double b1 = p->beta1, b2 = p->beta2;
        double bc1  = 1.0 - pow(b1, (double)p->step);
        double bc2  = 1.0 - pow(b2, (double)p->step);
        double lr_t = (double)p->lr * sqrt(bc2) / bc1;
        for (size_t j = 0; j < out->numel; j++) {
            double pv = cml_load_f64(a->data, j, a->dtype);
            double gv = cml_load_f64(g->data, j, g->dtype) + (double)p->weight_decay * pv;
            double e1 = b1 * cml_load_f64(m1->data, j, m1->dtype) + (1.0 - b1) * gv;
            double e2 = b2 * cml_load_f64(m2->data, j, m2->dtype) + (1.0 - b2) * gv * gv;
            cml_store_f64(m1->data, j, m1->dtype, e1);
            cml_store_f64(m2->data, j, m2->dtype, e2);
            double denom;
            if (mx && mx->data) {
                double mv = fmax(cml_load_f64(mx->data, j, mx->dtype), e2);
                cml_store_f64(mx->data, j, mx->dtype, mv);
                denom = sqrt(mv) + (double)p->eps;
            } else {
                denom = sqrt(e2) + (double)p->eps;
            }
            cml_store_f64(od, j, out->dtype, pv - lr_t * e1 / denom);
        }
        return 0;
    }

    case UOP_FUSED_ELEMENTWISE: {
        FusedElementwiseParams* p = (FusedElementwiseParams*)node->params;
        if (!p || p->num_steps <= 0 || p->num_steps > 256)
            return -1;
        int ns = p->num_steps;
        if (!p->op || !p->a || !p->b || !p->c || !p->konst)
            return -1;
        for (int s = 0; s < ns; s++) {
            int refs[3] = {p->a[s], p->b[s], p->c[s]};
            for (int r = 0; r < 3; r++)
                if (refs[r] != FUSED_UNUSED_REF && refs[r] < 0 && -refs[r] - 1 >= s)
                    return -1;
        }
        int nmap = p->in_map ? p->num_in : 0;
        if (nmap > 32)
            return -1;
        CmlIxCursor cur[32];
        uint32_t live = 0;
        for (int k = 0; k < nmap; k++) {
            Tensor* it = in_at(node, k);
            if (!p->in_map[k] || !it || !it->data || it->numel == 0)
                continue;
            if (!cml_ixmap_valid(p->in_map[k], (int64_t)it->numel))
                return -1;
            cml_ixmap_seek(p->in_map[k], &cur[k], 0);
            live |= 1u << k;
        }
        double* step = (double*)cml_malloc((size_t)ns * sizeof(double));
        if (!step)
            return -1;

        for (size_t i = 0; i < out->numel; i++) {
            for (int s = 0; s < ns; s++) {
                double va = 0, vb = 0, vc = 0;
                int refs[3]    = {p->a[s], p->b[s], p->c[s]};
                double* dst[3] = {&va, &vb, &vc};
                for (int r = 0; r < 3; r++) {
                    int ref = refs[r];
                    if (ref == FUSED_UNUSED_REF)
                        continue;
                    if (ref < 0) {
                        *dst[r] = step[-ref - 1];
                        continue;
                    }
                    Tensor* it = in_at(node, ref);
                    if (!it || !it->data || it->numel == 0)
                        continue;
                    size_t at = ref < nmap && (live >> ref & 1u)
                                    ? (size_t)cml_ixmap_at(p->in_map[ref], &cur[ref])
                                    : bidx(i, it->numel);
                    if (at >= it->numel) {
                        cml_free(step);
                        return -1;
                    }
                    *dst[r] = cml_load_f64(it->data, at, it->dtype);
                }
                double r;
                UOpType t = p->op[s];
                if (t == UOP_FILL)
                    r = (double)p->konst[s];
                else if (t == UOP_WHERE)
                    r = (va != 0.0) ? vb : vc;
                else if (binary_f64(t, va, vb, &r) != 0 && unary_f64(t, va, &r, node) != 0) {
                    cml_free(step);
                    return -1;
                }
                step[s] = r;
            }
            cml_store_f64(od, i, out->dtype, step[ns - 1]);
            for (int k = 0; k < nmap; k++)
                if (live >> k & 1u)
                    cml_ixmap_next(p->in_map[k], &cur[k]);
        }
        cml_free(step);
        return 0;
    }

    default:
        return -1;
    }
}

static int dispatch(struct IRNode* node, Tensor* out) {
    if (exec_layout(node, out) == 0)
        return 0;
    if (exec_cumulative(node, out) == 0)
        return 0;
    if (exec_reduce_like(node, out) == 0)
        return 0;
    if (exec_order(node, out) == 0)
        return 0;
    if (exec_compute(node, out) == 0)
        return 0;
    if (node->num_inputs == 1 && exec_unary(node, out) == 0)
        return 0;
    if (node->num_inputs == 2 && exec_binary(node, out) == 0)
        return 0;
    return -1;
}

/**
 * Return true when the output may alias an input buffer, so the node must compute into scratch.
 * @param node (struct IRNode*)
 * @return (bool)
 */
static bool writes_may_clobber_reads(struct IRNode* node) {
    switch (node->type) {
    case UOP_RESHAPE:
    case UOP_FLATTEN:
    case UOP_UNFLATTEN:
        return false;
    case UOP_EXPAND:
        return false;
    default:
        return true;
    }
}

/**
 * Give a view output (SLICE/EXPAND) a dense row-major layout, moving it off storage it shares so
 * the kernel never writes through the view.
 * @param out (Tensor*)
 * @param shared (bool) whether out->data belongs to another tensor
 * @return (int)
 */
static int typed_unview_output(Tensor* out, bool shared) {
    if (shared) {
        void* nb = cml_buffer_cache_alloc(out->numel * cml_dtype_size(out->dtype));
        if (!nb)
            return -1;
        out->data              = nb;
        out->owns_data         = true;
        out->from_buffer_cache = true;
    }
    out->storage_offset = 0;
    if (out->strides) {
        size_t st = 1;
        for (int d = out->ndim - 1; d >= 0; d--) {
            out->strides[d] = st;
            st *= (size_t)out->shape[d];
        }
    }
    out->is_contiguous = true;
    return 0;
}

/**
 * Entry point for dtype-generic node execution: route to the matching typed kernel group,
 * buffering through a temp when the output aliases an input the kernel may clobber.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
int cml_exec_typed(struct IRNode* node, Tensor* out) {
    if (!node || !out || !out->data)
        return -1;

    bool aliases = false;
    for (int i = 0; i < node->num_inputs && node->inputs; i++)
        if (node->inputs[i] && node->inputs[i]->data == out->data)
            aliases = true;

    if (node->type == UOP_SLICE || node->type == UOP_EXPAND) {
        if (typed_unview_output(out, aliases || !out->owns_data) != 0)
            return -1;
        aliases = false;
    }

    if (!aliases || !writes_may_clobber_reads(node))
        return dispatch(node, out);

    size_t esz  = cml_dtype_size(out->dtype);
    void* saved = out->data;
    void* tmp   = cml_malloc(out->numel * esz);
    if (!tmp)
        return -1;
    out->data      = tmp;
    int rc         = dispatch(node, out);
    void* produced = out->data;
    out->data      = saved;
    if (rc == 0 && produced)
        memcpy(saved, produced, out->numel * esz);
    if (produced == tmp)
        cml_free(tmp);
    return rc;
}
