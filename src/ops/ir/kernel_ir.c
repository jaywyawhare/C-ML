#include "ops/ir/kernel_ir.h"

#include <math.h>
#include <string.h>

typedef struct {
    CMLKirType type;
    int num_srcs;
    CMLKirType srcs[3];
} KirOpInfo;

#define U CML_KIR_U32
#define F CML_KIR_F32
#define B CML_KIR_BOOL
#define N CML_KIR_NONE

static const KirOpInfo g_kir_ops[CML_KIR_OP_COUNT] = {
    [CML_KIR_CONST_U32] = {U, 0, {N}},       [CML_KIR_CONST_F32] = {F, 0, {N}},
    [CML_KIR_PARAM] = {U, 0, {N}},           [CML_KIR_GLOBAL_ID] = {U, 0, {N}},
    [CML_KIR_LOCAL_ID] = {U, 0, {N}},        [CML_KIR_SHARED_LOAD] = {F, 1, {U}},
    [CML_KIR_SHARED_STORE] = {N, 2, {U, F}}, [CML_KIR_BARRIER] = {N, 0, {N}},
    [CML_KIR_UADD] = {U, 2, {U, U}},         [CML_KIR_UMUL] = {U, 2, {U, U}},
    [CML_KIR_ULT] = {B, 2, {U, U}},          [CML_KIR_FADD] = {F, 2, {F, F}},
    [CML_KIR_FSUB] = {F, 2, {F, F}},         [CML_KIR_FMUL] = {F, 2, {F, F}},
    [CML_KIR_FDIV] = {F, 2, {F, F}},         [CML_KIR_FMA] = {F, 3, {F, F, F}},
    [CML_KIR_FMOD] = {F, 2, {F, F}},         [CML_KIR_FLOORDIV] = {F, 2, {F, F}},
    [CML_KIR_POW] = {F, 2, {F, F}},          [CML_KIR_FLT] = {B, 2, {F, F}},
    [CML_KIR_FLE] = {B, 2, {F, F}},          [CML_KIR_FGT] = {B, 2, {F, F}},
    [CML_KIR_FGE] = {B, 2, {F, F}},          [CML_KIR_FEQ] = {B, 2, {F, F}},
    [CML_KIR_FNE] = {B, 2, {F, F}},          [CML_KIR_OR] = {B, 2, {B, B}},
    [CML_KIR_SELECT] = {F, 3, {B, F, F}},    [CML_KIR_LOAD] = {F, 1, {U}},
    [CML_KIR_STORE] = {N, 2, {U, F}},        [CML_KIR_VAR] = {F, 1, {F}},
    [CML_KIR_SET] = {N, 2, {F, F}},          [CML_KIR_LOOP] = {U, 1, {U}},
    [CML_KIR_ENDLOOP] = {N, 0, {N}},         [CML_KIR_IF] = {N, 1, {B}},
    [CML_KIR_ENDIF] = {N, 0, {N}},
};

#undef U
#undef F
#undef B
#undef N

/**
 * Append an instruction and return its value number.
 * @param k (CMLKernelIR*)
 * @param op (CMLKirOp)
 * @param a (int)
 * @param b (int)
 * @param c (int)
 * @return (int)
 */
static int emit(CMLKernelIR* k, CMLKirOp op, int a, int b, int c) {
    if (k->num_insts >= CML_KIR_MAX_INSTS) {
        k->overflow = true;
        return 0;
    }
    k->insts[k->num_insts] = (CMLKirInst){.op = op, .type = g_kir_ops[op].type, .src = {a, b, c}};
    return k->num_insts++;
}

/**
 * Append an instruction that carries an integer immediate.
 * @param k (CMLKernelIR*)
 * @param op (CMLKirOp)
 * @param imm (uint32_t)
 * @param a (int)
 * @param b (int)
 * @return (int)
 */
static int emit_imm(CMLKernelIR* k, CMLKirOp op, uint32_t imm, int a, int b) {
    int v = emit(k, op, a, b, 0);
    if (!k->overflow)
        k->insts[v].imm.u = imm;
    return v;
}

/**
 * Append an f32 constant.
 * @param k (CMLKernelIR*)
 * @param value (float)
 * @return (int)
 */
static int const_f32(CMLKernelIR* k, float value) {
    int v = emit(k, CML_KIR_CONST_F32, 0, 0, 0);
    if (!k->overflow)
        k->insts[v].imm.f = value;
    return v;
}

/**
 * Append a * b + c on u32 values.
 * @param k (CMLKernelIR*)
 * @param a (int)
 * @param b (int)
 * @param c (int)
 * @return (int)
 */
static int umad(CMLKernelIR* k, int a, int b, int c) {
    return emit(k, CML_KIR_UADD, emit(k, CML_KIR_UMUL, a, b, 0), c, 0);
}

/**
 * Start an elementwise kernel over the named buffers: if (gid < n) {; returns gid.
 * @param k (CMLKernelIR*)
 * @param buffers (const char* const*)
 * @param num_buffers (int)
 * @return (int)
 */
static int begin_elementwise(CMLKernelIR* k, const char* const* buffers, int num_buffers) {
    memset(k, 0, sizeof(*k));
    memcpy(k->buffers, buffers, (size_t)num_buffers * sizeof(*buffers));
    k->num_buffers = num_buffers;
    k->params[0]   = "n";
    k->num_params  = 1;

    int gid = emit_imm(k, CML_KIR_GLOBAL_ID, 0, 0, 0);
    int n   = emit_imm(k, CML_KIR_PARAM, 0, 0, 0);
    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, gid, n, 0), 0, 0);
    return gid;
}

/**
 * Store the result in the last buffer and close an elementwise kernel.
 * @param k (CMLKernelIR*)
 * @param gid (int)
 * @param value (int)
 * @return (void)
 */
static void end_elementwise(CMLKernelIR* k, int gid, int value) {
    emit_imm(k, CML_KIR_STORE, (uint32_t)k->num_buffers - 1, gid, value);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
}

/**
 * Append 1.0 where cmp holds for a and b, else 0.0.
 * @param k (CMLKernelIR*)
 * @param cmp (CMLKirOp)
 * @param a (int)
 * @param b (int)
 * @return (int)
 */
static int compare(CMLKernelIR* k, CMLKirOp cmp, int a, int b) {
    int one = const_f32(k, 1.0f), zero = const_f32(k, 0.0f);
    return emit(k, CML_KIR_SELECT, emit(k, cmp, a, b, 0), one, zero);
}

/**
 * Append a when cmp holds, else b, with NaN whenever either operand is NaN.
 * @param k (CMLKernelIR*)
 * @param cmp (CMLKirOp)
 * @param a (int)
 * @param b (int)
 * @return (int)
 */
static int pick_keep_nan(CMLKernelIR* k, CMLKirOp cmp, int a, int b) {
    int a_nan  = emit(k, CML_KIR_FNE, a, a, 0);
    int b_nan  = emit(k, CML_KIR_FNE, b, b, 0);
    int any    = emit(k, CML_KIR_OR, a_nan, b_nan, 0);
    int picked = emit(k, CML_KIR_SELECT, emit(k, cmp, a, b, 0), a, b);
    return emit(k, CML_KIR_SELECT, any, emit(k, CML_KIR_FADD, a, b, 0), picked);
}

/**
 * Append C fmod; with an infinite divisor a finite a is returned unchanged and an infinite a is
 * NaN.
 * @param k (CMLKernelIR*)
 * @param a (int)
 * @param b (int)
 * @return (int)
 */
static int fmod_any_divisor(CMLKernelIR* k, int a, int b) {
    int pos  = emit(k, CML_KIR_FEQ, b, const_f32(k, INFINITY), 0);
    int neg  = emit(k, CML_KIR_FEQ, b, const_f32(k, -INFINITY), 0);
    int inf  = emit(k, CML_KIR_OR, pos, neg, 0);
    int same = emit(k, CML_KIR_FADD, emit(k, CML_KIR_FSUB, a, a, 0), a, 0);
    return emit(k, CML_KIR_SELECT, inf, same, emit(k, CML_KIR_FMOD, a, b, 0));
}

/**
 * Build out[i] = op(a[i], b[i]); false if op is not an elementwise binary op.
 * @param k (CMLKernelIR*)
 * @param op (UOpType)
 * @return (bool)
 */
bool cml_kir_build_binary(CMLKernelIR* k, UOpType op) {
    static const char* const buffers[] = {"a", "b", "out"};
    int gid                            = begin_elementwise(k, buffers, 3);
    int a                              = emit_imm(k, CML_KIR_LOAD, 0, gid, 0);
    int b                              = emit_imm(k, CML_KIR_LOAD, 1, gid, 0);
    int v;

    switch (op) {
    case UOP_ADD:
        v = emit(k, CML_KIR_FADD, a, b, 0);
        break;
    case UOP_SUB:
        v = emit(k, CML_KIR_FSUB, a, b, 0);
        break;
    case UOP_MUL:
        v = emit(k, CML_KIR_FMUL, a, b, 0);
        break;
    case UOP_DIV:
        v = emit(k, CML_KIR_FDIV, a, b, 0);
        break;
    case UOP_MOD:
        v = fmod_any_divisor(k, a, b);
        break;
    case UOP_IDIV:
        v = emit(k, CML_KIR_FLOORDIV, a, b, 0);
        break;
    case UOP_POW:
        v = emit(k, CML_KIR_POW, a, b, 0);
        break;
    case UOP_MAX:
        v = pick_keep_nan(k, CML_KIR_FGT, a, b);
        break;
    case UOP_MINIMUM:
        v = pick_keep_nan(k, CML_KIR_FLT, a, b);
        break;
    case UOP_CMPLT:
        v = compare(k, CML_KIR_FLT, a, b);
        break;
    case UOP_CMPLE:
        v = compare(k, CML_KIR_FLE, a, b);
        break;
    case UOP_CMPGT:
        v = compare(k, CML_KIR_FGT, a, b);
        break;
    case UOP_CMPGE:
        v = compare(k, CML_KIR_FGE, a, b);
        break;
    case UOP_CMPEQ:
        v = compare(k, CML_KIR_FEQ, a, b);
        break;
    case UOP_CMPNE:
        v = compare(k, CML_KIR_FNE, a, b);
        break;
    default:
        return false;
    }
    end_elementwise(k, gid, v);
    return true;
}

/**
 * Build out[i] = cond[i] != 0 ? a[i] : b[i].
 * @param k (CMLKernelIR*)
 * @return (void)
 */
void cml_kir_build_where(CMLKernelIR* k) {
    static const char* const buffers[] = {"cond", "a", "b", "out"};
    int gid                            = begin_elementwise(k, buffers, 4);
    int cond                           = emit_imm(k, CML_KIR_LOAD, 0, gid, 0);
    int a                              = emit_imm(k, CML_KIR_LOAD, 1, gid, 0);
    int b                              = emit_imm(k, CML_KIR_LOAD, 2, gid, 0);
    int is                             = emit(k, CML_KIR_FNE, cond, const_f32(k, 0.0f), 0);
    end_elementwise(k, gid, emit(k, CML_KIR_SELECT, is, a, b));
}

/**
 * Build out[i] = value.
 * @param k (CMLKernelIR*)
 * @param value (float)
 * @return (void)
 */
void cml_kir_build_fill(CMLKernelIR* k, float value) {
    static const char* const buffers[] = {"out"};
    int gid                            = begin_elementwise(k, buffers, 1);
    end_elementwise(k, gid, const_f32(k, value));
}

/**
 * Append buffer[r * cols + c] where r < rows and c < cols, else 0.
 * @param k (CMLKernelIR*)
 * @param buffer (uint32_t)
 * @param r (int)
 * @param rows (int)
 * @param c (int)
 * @param cols (int)
 * @return (int)
 */
static int load_or_zero(CMLKernelIR* k, uint32_t buffer, int r, int rows, int c, int cols) {
    int v = emit(k, CML_KIR_VAR, const_f32(k, 0.0f), 0, 0);
    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, r, rows, 0), 0, 0);
    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, c, cols, 0), 0, 0);
    emit(k, CML_KIR_SET, v, emit_imm(k, CML_KIR_LOAD, buffer, umad(k, r, cols, c), 0), 0);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
    return v;
}

/**
 * Build c[M,N] = a[M,K] x b[K,N] with grid axis 0 the column and axis 1 the row. Each group of
 * CML_KIR_MATMUL_TILE squared threads copies one tile of a and b at a time into group memory.
 * The tiles parameter is ceil(K / CML_KIR_MATMUL_TILE).
 * @param k (CMLKernelIR*)
 * @return (void)
 */
void cml_kir_build_matmul(CMLKernelIR* k) {
    static const char* const buffers[] = {"a", "b", "c"};
    static const char* const params[]  = {"M", "N", "K", "tiles"};
    memset(k, 0, sizeof(*k));
    memcpy(k->buffers, buffers, sizeof(buffers));
    memcpy(k->params, params, sizeof(params));
    k->num_buffers = 3;
    k->num_params  = 4;
    k->shared_size = 2 * CML_KIR_MATMUL_TILE * CML_KIR_MATMUL_TILE;

    int col    = emit_imm(k, CML_KIR_GLOBAL_ID, 0, 0, 0);
    int row    = emit_imm(k, CML_KIR_GLOBAL_ID, 1, 0, 0);
    int x      = emit_imm(k, CML_KIR_LOCAL_ID, 0, 0, 0);
    int y      = emit_imm(k, CML_KIR_LOCAL_ID, 1, 0, 0);
    int rows   = emit_imm(k, CML_KIR_PARAM, 0, 0, 0);
    int cols   = emit_imm(k, CML_KIR_PARAM, 1, 0, 0);
    int inner  = emit_imm(k, CML_KIR_PARAM, 2, 0, 0);
    int tiles  = emit_imm(k, CML_KIR_PARAM, 3, 0, 0);
    int tile   = emit_imm(k, CML_KIR_CONST_U32, CML_KIR_MATMUL_TILE, 0, 0);
    int b_base = emit_imm(k, CML_KIR_CONST_U32, CML_KIR_MATMUL_TILE * CML_KIR_MATMUL_TILE, 0, 0);
    int a_slot = umad(k, y, tile, x);
    int b_slot = emit(k, CML_KIR_UADD, a_slot, b_base, 0);
    int b_col  = emit(k, CML_KIR_UADD, b_base, x, 0);
    int acc    = emit(k, CML_KIR_VAR, const_f32(k, 0.0f), 0, 0);

    int t = emit(k, CML_KIR_LOOP, tiles, 0, 0);
    int a = load_or_zero(k, 0, row, rows, umad(k, t, tile, x), inner);
    int b = load_or_zero(k, 1, umad(k, t, tile, y), inner, col, cols);
    emit(k, CML_KIR_SHARED_STORE, a_slot, a, 0);
    emit(k, CML_KIR_SHARED_STORE, b_slot, b, 0);
    emit(k, CML_KIR_BARRIER, 0, 0, 0);
    int i = emit(k, CML_KIR_LOOP, tile, 0, 0);
    a     = emit(k, CML_KIR_SHARED_LOAD, umad(k, y, tile, i), 0, 0);
    b     = emit(k, CML_KIR_SHARED_LOAD, umad(k, i, tile, b_col), 0, 0);
    emit(k, CML_KIR_SET, acc, emit(k, CML_KIR_FMA, a, b, acc), 0);
    emit(k, CML_KIR_ENDLOOP, 0, 0, 0);
    emit(k, CML_KIR_BARRIER, 0, 0, 0);
    emit(k, CML_KIR_ENDLOOP, 0, 0, 0);

    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, row, rows, 0), 0, 0);
    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, col, cols, 0), 0, 0);
    emit_imm(k, CML_KIR_STORE, 2, umad(k, row, cols, col), acc);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
}

/**
 * Build one pass of a reduction: out[i] folds in[i], in[i + out_n], in[i + 2 out_n], ...
 * With out_n = ceil(n / CML_KIR_REDUCE_FOLD) a pass shrinks n to out_n; repeat until one value is
 * left. Thread i only touches elements congruent to i, so in and out may be the same buffer. MEAN
 * builds the sum, and the caller divides by the element count.
 * @param k (CMLKernelIR*)
 * @param op (UOpType)
 * @return (bool)
 */
bool cml_kir_build_reduce(CMLKernelIR* k, UOpType op) {
    static const char* const buffers[] = {"in", "out"};
    float start;
    switch (op) {
    case UOP_SUM:
    case UOP_MEAN:
        start = 0.0f;
        break;
    case UOP_PROD:
        start = 1.0f;
        break;
    case UOP_MAX_REDUCE:
        start = -INFINITY;
        break;
    case UOP_MIN_REDUCE:
        start = INFINITY;
        break;
    default:
        return false;
    }
    memset(k, 0, sizeof(*k));
    memcpy(k->buffers, buffers, sizeof(buffers));
    k->num_buffers = 2;
    k->params[0]   = "n";
    k->params[1]   = "out_n";
    k->num_params  = 2;

    int gid   = emit_imm(k, CML_KIR_GLOBAL_ID, 0, 0, 0);
    int n     = emit_imm(k, CML_KIR_PARAM, 0, 0, 0);
    int out_n = emit_imm(k, CML_KIR_PARAM, 1, 0, 0);
    int fold  = emit_imm(k, CML_KIR_CONST_U32, CML_KIR_REDUCE_FOLD, 0, 0);
    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, gid, out_n, 0), 0, 0);
    int acc = emit(k, CML_KIR_VAR, const_f32(k, start), 0, 0);
    int at  = umad(k, emit(k, CML_KIR_LOOP, fold, 0, 0), out_n, gid);
    emit(k, CML_KIR_IF, emit(k, CML_KIR_ULT, at, n, 0), 0, 0);
    int x = emit_imm(k, CML_KIR_LOAD, 0, at, 0);
    int v;
    if (op == UOP_MAX_REDUCE)
        v = pick_keep_nan(k, CML_KIR_FGT, acc, x);
    else if (op == UOP_MIN_REDUCE)
        v = pick_keep_nan(k, CML_KIR_FLT, acc, x);
    else
        v = emit(k, op == UOP_PROD ? CML_KIR_FMUL : CML_KIR_FADD, acc, x, 0);
    emit(k, CML_KIR_SET, acc, v, 0);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
    emit(k, CML_KIR_ENDLOOP, 0, 0, 0);
    emit_imm(k, CML_KIR_STORE, 1, gid, acc);
    emit(k, CML_KIR_ENDIF, 0, 0, 0);
    return true;
}

/**
 * Number of value operands an op reads.
 * @param op (CMLKirOp)
 * @return (int)
 */
int cml_kir_num_srcs(CMLKirOp op) { return g_kir_ops[op].num_srcs; }

/**
 * Check types, operand scope, argument indices, bracket nesting and that every thread reaches
 * every barrier; NULL if valid, else the reason.
 * @param k (const CMLKernelIR*)
 * @return (const char*)
 */
const char* cml_kir_verify(const CMLKernelIR* k) {
    bool visible[CML_KIR_MAX_INSTS] = {false};
    int open[CML_KIR_MAX_INSTS];
    int depth = 0;

    if (k->overflow)
        return "too many instructions";
    for (int i = 0; i < k->num_insts; i++) {
        const CMLKirInst* in  = &k->insts[i];
        const KirOpInfo* info = &g_kir_ops[in->op];
        if (in->type != info->type)
            return "result type does not match the op";
        for (int s = 0; s < info->num_srcs; s++) {
            int src = in->src[s];
            if (src < 0 || src >= i || !visible[src])
                return "operand used before its definition or outside its scope";
            if (k->insts[src].type != info->srcs[s])
                return "operand has the wrong type";
        }
        visible[i] = true;

        switch (in->op) {
        case CML_KIR_PARAM:
            if (in->imm.u >= (uint32_t)k->num_params)
                return "parameter index out of range";
            break;
        case CML_KIR_GLOBAL_ID:
        case CML_KIR_LOCAL_ID:
            if (in->imm.u > 1)
                return "grid axis out of range";
            break;
        case CML_KIR_LOAD:
        case CML_KIR_STORE:
            if (in->imm.u >= (uint32_t)k->num_buffers)
                return "buffer index out of range";
            break;
        case CML_KIR_SHARED_LOAD:
        case CML_KIR_SHARED_STORE:
            if (k->shared_size <= 0)
                return "kernel has no group memory";
            break;
        case CML_KIR_BARRIER:
            for (int d = 0; d < depth; d++) {
                const CMLKirInst* outer = &k->insts[open[d]];
                CMLKirOp extent         = k->insts[outer->src[0]].op;
                if (outer->op != CML_KIR_LOOP ||
                    (extent != CML_KIR_PARAM && extent != CML_KIR_CONST_U32))
                    return "barrier that some threads of a group may not reach";
            }
            break;
        case CML_KIR_SET:
            if (k->insts[in->src[0]].op != CML_KIR_VAR)
                return "set target is not a variable";
            break;
        case CML_KIR_LOOP:
        case CML_KIR_IF:
            open[depth++] = i;
            break;
        case CML_KIR_ENDLOOP:
        case CML_KIR_ENDIF: {
            CMLKirOp want = in->op == CML_KIR_ENDLOOP ? CML_KIR_LOOP : CML_KIR_IF;
            if (depth == 0 || k->insts[open[depth - 1]].op != want)
                return "mismatched loop or if";
            for (int v = open[--depth]; v <= i; v++)
                visible[v] = false;
            break;
        }
        default:
            break;
        }
    }
    return depth ? "unclosed loop or if" : NULL;
}
