#include "ops/ir/kernel_ir.h"
#include "core/logging.h"

#include <stdarg.h>
#include <stdio.h>

typedef struct {
    char* buf;
    size_t cap;
    size_t len;
    bool full;
} KirText;

/**
 * Append formatted text, setting full when it does not fit.
 * @param t (KirText*)
 * @param fmt (const char*)
 * @return (void)
 */
static void put(KirText* t, const char* fmt, ...) {
    if (t->full)
        return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(t->buf + t->len, t->cap - t->len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= t->cap - t->len)
        t->full = true;
    else
        t->len += (size_t)n;
}

/**
 * True if the kernel is valid; logs the reason if not.
 * @param k (const CMLKernelIR*)
 * @return (bool)
 */
static bool printable(const CMLKernelIR* k) {
    const char* why = cml_kir_verify(k);
    if (why)
        LOG_ERROR("kernel IR: %s", why);
    return !why;
}

/**
 * Print the PTX for C pow: 2^(b log2|a|), with the sign and the exact cases fixed up after.
 * @param t (KirText*)
 * @param d (int)
 * @param a (int)
 * @param b (int)
 * @param tmp (int)
 * @return (void)
 */
static void ptx_pow(KirText* t, int d, int a, int b, int tmp) {
    int half = tmp + 1, whole = tmp + 2, neg = tmp + 3;
    put(t, "    abs.f32 %%f%d, %%f%d;\n", d, a);
    put(t, "    lg2.approx.f32 %%f%d, %%f%d;\n", d, d);
    put(t, "    mul.f32 %%f%d, %%f%d, %%f%d;\n", d, b, d);
    put(t, "    ex2.approx.f32 %%f%d, %%f%d;\n", d, d);
    put(t, "    cvt.rzi.f32.f32 %%f%d, %%f%d;\n", tmp, b);
    put(t, "    setp.eq.f32 %%p%d, %%f%d, %%f%d;\n", tmp, tmp, b);
    put(t, "    mul.f32 %%f%d, %%f%d, 0f3F000000;\n", half, b);
    put(t, "    cvt.rzi.f32.f32 %%f%d, %%f%d;\n", whole, half);
    put(t, "    setp.ne.f32 %%p%d, %%f%d, %%f%d;\n", tmp + 1, whole, half);
    put(t, "    neg.f32 %%f%d, %%f%d;\n", neg, d);
    put(t, "    selp.f32 %%f%d, %%f%d, %%f%d, %%p%d;\n", neg, neg, d, tmp + 1);
    put(t, "    selp.f32 %%f%d, %%f%d, 0f7FC00000, %%p%d;\n", neg, neg, tmp);
    put(t, "    setp.lt.f32 %%p%d, %%f%d, 0f00000000;\n", tmp, a);
    put(t, "    selp.f32 %%f%d, %%f%d, %%f%d, %%p%d;\n", d, neg, d, tmp);
    put(t, "    setp.eq.f32 %%p%d, %%f%d, 0f00000000;\n", tmp, b);
    put(t, "    setp.eq.f32 %%p%d, %%f%d, 0f3F800000;\n", tmp + 1, a);
    put(t, "    selp.f32 %%f%d, 0f3F800000, %%f%d, %%p%d;\n", d, d, tmp);
    put(t, "    selp.f32 %%f%d, 0f3F800000, %%f%d, %%p%d;\n", d, d, tmp + 1);
}

/**
 * Print the PTX for exact C fmod by subtracting |b| times falling powers of two from |a|.
 * @param t (KirText*)
 * @param d (int)
 * @param a (int)
 * @param b (int)
 * @param tmp (int)
 * @return (void)
 */
static void ptx_fmod(KirText* t, int d, int a, int b, int tmp) {
    int x = tmp, y = tmp + 1, s = tmp + 2, h = tmp + 3, p = tmp;
    put(t, "    abs.f32 %%f%d, %%f%d;\n", x, a);
    put(t, "    abs.f32 %%f%d, %%f%d;\n", y, b);
    put(t, "    mov.f32 %%f%d, 0f7FC00000;\n", d);
    put(t, "    setp.lt.f32 %%p%d, %%f%d, 0f7F800000;\n", p, x);
    put(t, "    @!%%p%d bra FMOD%d_DONE;\n", p, d);
    put(t, "    setp.gt.f32 %%p%d, %%f%d, 0f00000000;\n", p, y);
    put(t, "    @!%%p%d bra FMOD%d_DONE;\n", p, d);
    put(t, "    mov.f32 %%f%d, %%f%d;\n", d, a);
    put(t, "    setp.lt.f32 %%p%d, %%f%d, %%f%d;\n", p, x, y);
    put(t, "    @%%p%d bra FMOD%d_DONE;\n", p, d);
    put(t, "    mov.f32 %%f%d, %%f%d;\nFMOD%d_UP:\n", s, y, d);
    put(t, "    add.f32 %%f%d, %%f%d, %%f%d;\n", h, s, s);
    put(t, "    setp.le.f32 %%p%d, %%f%d, %%f%d;\n", p, h, x);
    put(t, "    @!%%p%d bra FMOD%d_DOWN;\n", p, d);
    put(t, "    mov.f32 %%f%d, %%f%d;\n", s, h);
    put(t, "    bra FMOD%d_UP;\nFMOD%d_DOWN:\n", d, d);
    put(t, "    setp.ge.f32 %%p%d, %%f%d, %%f%d;\n", p, x, s);
    put(t, "    @%%p%d sub.f32 %%f%d, %%f%d, %%f%d;\n", p, x, x, s);
    put(t, "    mul.f32 %%f%d, %%f%d, 0f3F000000;\n", s, s);
    put(t, "    setp.ge.f32 %%p%d, %%f%d, %%f%d;\n", p, s, y);
    put(t, "    @%%p%d bra FMOD%d_DOWN;\n", p, d);
    put(t, "    neg.f32 %%f%d, %%f%d;\n", h, x);
    put(t, "    setp.lt.f32 %%p%d, %%f%d, 0f00000000;\n", p, a);
    put(t, "    selp.f32 %%f%d, %%f%d, %%f%d, %%p%d;\nFMOD%d_DONE:\n", d, h, x, p, d);
}

/**
 * Print one instruction as PTX; value i lives in register i of the bank for its type.
 * @param t (KirText*)
 * @param k (const CMLKernelIR*)
 * @param i (int)
 * @param open (int)
 * @return (void)
 */
static void ptx_inst(KirText* t, const CMLKernelIR* k, int i, int open) {
    static const char* const simple[CML_KIR_OP_COUNT] = {
        [CML_KIR_UADD] = "add.u32 %r",    [CML_KIR_UMUL] = "mul.lo.u32 %r",
        [CML_KIR_ULT] = "setp.lt.u32 %p", [CML_KIR_FADD] = "add.f32 %f",
        [CML_KIR_FSUB] = "sub.f32 %f",    [CML_KIR_FMUL] = "mul.f32 %f",
        [CML_KIR_FDIV] = "div.rn.f32 %f", [CML_KIR_FMA] = "fma.rn.f32 %f",
        [CML_KIR_FLT] = "setp.lt.f32 %p", [CML_KIR_FLE] = "setp.le.f32 %p",
        [CML_KIR_FGT] = "setp.gt.f32 %p", [CML_KIR_FGE] = "setp.ge.f32 %p",
        [CML_KIR_FEQ] = "setp.eq.f32 %p", [CML_KIR_FNE] = "setp.neu.f32 %p",
        [CML_KIR_OR] = "or.pred %p",
    };
    static const char bank[] = {[CML_KIR_U32] = 'r', [CML_KIR_F32] = 'f', [CML_KIR_BOOL] = 'p'};
    const CMLKirInst* in     = &k->insts[i];
    const int* s             = in->src;
    int tmp                  = k->num_insts;

    if (simple[in->op]) {
        put(t, "    %s%d", simple[in->op], i);
        for (int j = 0; j < cml_kir_num_srcs(in->op); j++)
            put(t, ", %%%c%d", bank[k->insts[s[j]].type], s[j]);
        put(t, ";\n");
        return;
    }
    switch (in->op) {
    case CML_KIR_CONST_U32:
        put(t, "    mov.u32 %%r%d, %u;\n", i, in->imm.u);
        break;
    case CML_KIR_CONST_F32:
        put(t, "    mov.f32 %%f%d, 0f%08X;\n", i, in->imm.u);
        break;
    case CML_KIR_PARAM:
        put(t, "    ld.param.u32 %%r%d, [param_%s];\n", i, k->params[in->imm.u]);
        break;
    case CML_KIR_GLOBAL_ID: {
        char axis = in->imm.u ? 'y' : 'x';
        put(t, "    mov.u32 %%r%d, %%tid.%c;\n", i, axis);
        put(t, "    mov.u32 %%r%d, %%ctaid.%c;\n", tmp, axis);
        put(t, "    mov.u32 %%r%d, %%ntid.%c;\n", tmp + 1, axis);
        put(t, "    mad.lo.u32 %%r%d, %%r%d, %%r%d, %%r%d;\n", i, tmp, tmp + 1, i);
        break;
    }
    case CML_KIR_LOCAL_ID:
        put(t, "    mov.u32 %%r%d, %%tid.%c;\n", i, in->imm.u ? 'y' : 'x');
        break;
    case CML_KIR_FMOD:
        ptx_fmod(t, i, s[0], s[1], tmp);
        break;
    case CML_KIR_FLOORDIV:
        put(t, "    div.rn.f32 %%f%d, %%f%d, %%f%d;\n", i, s[0], s[1]);
        put(t, "    cvt.rmi.f32.f32 %%f%d, %%f%d;\n", i, i);
        break;
    case CML_KIR_POW:
        ptx_pow(t, i, s[0], s[1], tmp);
        break;
    case CML_KIR_SELECT:
        put(t, "    selp.f32 %%f%d, %%f%d, %%f%d, %%p%d;\n", i, s[1], s[2], s[0]);
        break;
    case CML_KIR_LOAD:
    case CML_KIR_STORE:
    case CML_KIR_SHARED_LOAD:
    case CML_KIR_SHARED_STORE: {
        bool shared       = in->op == CML_KIR_SHARED_LOAD || in->op == CML_KIR_SHARED_STORE;
        const char* space = shared ? "shared" : "global";
        int base          = tmp + (shared ? CML_KIR_MAX_ARGS : (int)in->imm.u);
        put(t, "    cvt.u64.u32 %%rd%d, %%r%d;\n", i, s[0]);
        put(t, "    shl.b64 %%rd%d, %%rd%d, 2;\n", i, i);
        put(t, "    add.u64 %%rd%d, %%rd%d, %%rd%d;\n", i, base, i);
        if (in->type == CML_KIR_F32)
            put(t, "    ld.%s.f32 %%f%d, [%%rd%d];\n", space, i, i);
        else
            put(t, "    st.%s.f32 [%%rd%d], %%f%d;\n", space, i, s[1]);
        break;
    }
    case CML_KIR_BARRIER:
        put(t, "    bar.sync 0;\n");
        break;
    case CML_KIR_VAR:
        put(t, "    mov.f32 %%f%d, %%f%d;\n", i, s[0]);
        break;
    case CML_KIR_SET:
        put(t, "    mov.f32 %%f%d, %%f%d;\n", s[0], s[1]);
        break;
    case CML_KIR_LOOP:
        put(t, "    mov.u32 %%r%d, 0;\nLOOP_%d:\n", i, i);
        put(t, "    setp.ge.u32 %%p%d, %%r%d, %%r%d;\n", i, i, s[0]);
        put(t, "    @%%p%d bra END_%d;\n", i, i);
        break;
    case CML_KIR_ENDLOOP:
        put(t, "    add.u32 %%r%d, %%r%d, 1;\n", open, open);
        put(t, "    bra LOOP_%d;\nEND_%d:\n", open, open);
        break;
    case CML_KIR_IF:
        put(t, "    @!%%p%d bra END_%d;\n", s[0], i);
        break;
    case CML_KIR_ENDIF:
        put(t, "END_%d:\n", open);
        break;
    default:
        t->full = true;
        break;
    }
}

/**
 * Print the kernel as a PTX entry without the module header; bytes written, or -1.
 * @param k (const CMLKernelIR*)
 * @param name (const char*)
 * @param buf (char*)
 * @param cap (size_t)
 * @return (int)
 */
int cml_kir_print_ptx(const CMLKernelIR* k, const char* name, char* buf, size_t cap) {
    if (!printable(k))
        return -1;
    KirText t = {buf, cap, 0, cap == 0};
    int regs  = k->num_insts + CML_KIR_MAX_ARGS + 1;
    int open[CML_KIR_MAX_INSTS];
    int depth = 0;

    put(&t, ".visible .entry %s(\n", name);
    for (int i = 0; i < k->num_buffers; i++)
        put(&t, "    .param .u64 param_%s%s\n", k->buffers[i],
            i + 1 < k->num_buffers + k->num_params ? "," : "");
    for (int i = 0; i < k->num_params; i++)
        put(&t, "    .param .u32 param_%s%s\n", k->params[i], i + 1 < k->num_params ? "," : "");
    put(&t, ") {\n    .reg .pred %%p<%d>;\n    .reg .b32 %%r<%d>;\n", regs, regs);
    put(&t, "    .reg .b64 %%rd<%d>;\n    .reg .f32 %%f<%d>;\n\n", regs, regs);
    if (k->shared_size) {
        put(&t, "    .shared .align 4 .b8 group_mem[%d];\n", k->shared_size * 4);
        put(&t, "    mov.u64 %%rd%d, group_mem;\n", k->num_insts + CML_KIR_MAX_ARGS);
    }
    for (int i = 0; i < k->num_buffers; i++)
        put(&t, "    ld.param.u64 %%rd%d, [param_%s];\n", k->num_insts + i, k->buffers[i]);

    for (int i = 0; i < k->num_insts; i++) {
        CMLKirOp op = k->insts[i].op;
        bool closes = op == CML_KIR_ENDLOOP || op == CML_KIR_ENDIF;
        ptx_inst(&t, k, i, closes ? open[--depth] : -1);
        if (op == CML_KIR_LOOP || op == CML_KIR_IF)
            open[depth++] = i;
    }
    put(&t, "    ret;\n}\n");
    return t.full ? -1 : (int)t.len;
}

/**
 * Print one instruction as Metal Shading Language.
 * @param t (KirText*)
 * @param k (const CMLKernelIR*)
 * @param i (int)
 * @return (void)
 */
static void msl_inst(KirText* t, const CMLKernelIR* k, int i) {
    static const char* const infix[CML_KIR_OP_COUNT] = {
        [CML_KIR_UADD] = "+", [CML_KIR_UMUL] = "*", [CML_KIR_ULT] = "<",  [CML_KIR_FADD] = "+",
        [CML_KIR_FSUB] = "-", [CML_KIR_FMUL] = "*", [CML_KIR_FDIV] = "/", [CML_KIR_FLT] = "<",
        [CML_KIR_FLE] = "<=", [CML_KIR_FGT] = ">",  [CML_KIR_FGE] = ">=", [CML_KIR_FEQ] = "==",
        [CML_KIR_FNE] = "!=", [CML_KIR_OR] = "||",
    };
    static const char* const types[] = {
        [CML_KIR_U32] = "uint", [CML_KIR_F32] = "float", [CML_KIR_BOOL] = "bool"};
    const CMLKirInst* in = &k->insts[i];
    const int* s         = in->src;

    put(t, "    ");
    if (in->type != CML_KIR_NONE && in->op != CML_KIR_LOOP)
        put(t, "%s v%d = ", types[in->type], i);
    if (infix[in->op]) {
        put(t, "v%d %s v%d;\n", s[0], infix[in->op], s[1]);
        return;
    }
    switch (in->op) {
    case CML_KIR_CONST_U32:
        put(t, "%uu;\n", in->imm.u);
        break;
    case CML_KIR_CONST_F32:
        put(t, "as_type<float>(0x%08Xu);\n", in->imm.u);
        break;
    case CML_KIR_PARAM:
        put(t, "param_%s;\n", k->params[in->imm.u]);
        break;
    case CML_KIR_GLOBAL_ID:
        put(t, "gid.%c;\n", in->imm.u ? 'y' : 'x');
        break;
    case CML_KIR_LOCAL_ID:
        put(t, "lid.%c;\n", in->imm.u ? 'y' : 'x');
        break;
    case CML_KIR_SHARED_LOAD:
        put(t, "group_mem[v%d];\n", s[0]);
        break;
    case CML_KIR_SHARED_STORE:
        put(t, "group_mem[v%d] = v%d;\n", s[0], s[1]);
        break;
    case CML_KIR_BARRIER:
        put(t, "threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        break;
    case CML_KIR_FMA:
        put(t, "fma(v%d, v%d, v%d);\n", s[0], s[1], s[2]);
        break;
    case CML_KIR_FMOD:
        put(t, "fmod(v%d, v%d);\n", s[0], s[1]);
        break;
    case CML_KIR_FLOORDIV:
        put(t, "floor(v%d / v%d);\n", s[0], s[1]);
        break;
    case CML_KIR_POW:
        put(t, "pow(v%d, v%d);\n", s[0], s[1]);
        break;
    case CML_KIR_SELECT:
        put(t, "v%d ? v%d : v%d;\n", s[0], s[1], s[2]);
        break;
    case CML_KIR_LOAD:
        put(t, "buf_%s[v%d];\n", k->buffers[in->imm.u], s[0]);
        break;
    case CML_KIR_STORE:
        put(t, "buf_%s[v%d] = v%d;\n", k->buffers[in->imm.u], s[0], s[1]);
        break;
    case CML_KIR_VAR:
        put(t, "v%d;\n", s[0]);
        break;
    case CML_KIR_SET:
        put(t, "v%d = v%d;\n", s[0], s[1]);
        break;
    case CML_KIR_LOOP:
        put(t, "for (uint v%d = 0; v%d < v%d; v%d++) {\n", i, i, s[0], i);
        break;
    case CML_KIR_IF:
        put(t, "if (v%d) {\n", s[0]);
        break;
    case CML_KIR_ENDLOOP:
    case CML_KIR_ENDIF:
        put(t, "}\n");
        break;
    default:
        t->full = true;
        break;
    }
}

/**
 * Print the kernel as a complete Metal source file; bytes written, or -1.
 * Arguments bind in order: buffers, then scalar parameters.
 * @param k (const CMLKernelIR*)
 * @param name (const char*)
 * @param buf (char*)
 * @param cap (size_t)
 * @return (int)
 */
int cml_kir_print_msl(const CMLKernelIR* k, const char* name, char* buf, size_t cap) {
    if (!printable(k))
        return -1;
    KirText t = {buf, cap, 0, cap == 0};
    put(&t, "#include <metal_stdlib>\nusing namespace metal;\n\nkernel void %s(\n", name);
    for (int i = 0; i < k->num_buffers; i++)
        put(&t, "    device float* buf_%s [[buffer(%d)]],\n", k->buffers[i], i);
    for (int i = 0; i < k->num_params; i++)
        put(&t, "    constant uint& param_%s [[buffer(%d)]],\n", k->params[i], k->num_buffers + i);
    put(&t, "    uint3 lid [[thread_position_in_threadgroup]],\n");
    put(&t, "    uint3 gid [[thread_position_in_grid]]) {\n");
    if (k->shared_size)
        put(&t, "    threadgroup float group_mem[%d];\n", k->shared_size);
    for (int i = 0; i < k->num_insts; i++)
        msl_inst(&t, k, i);
    put(&t, "}\n");
    return t.full ? -1 : (int)t.len;
}
