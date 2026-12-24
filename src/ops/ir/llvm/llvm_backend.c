#ifdef CML_HAS_LLVM_BACKEND

#include "ops/ir/llvm/llvm_backend.h"
#include "ops/ir/gpu/gpu_match.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/process_replay.h"
#include "core/cml_flags.h"
#include "core/logging.h"
#include "backend/blas.h"
#include "backend/threadpool.h"

#include <llvm-c/Core.h>
#include <llvm-c/Analysis.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Orc.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <stdbool.h>
#include <pthread.h>
#include "alloc/cml_allocator.h"

#define JIT_DTYPES 4
#define JIT_MAX_INPUTS 3

#define LIBM_WORK 8
#define JIT_CALL_WORK 1024
#define JIT_HOT_WORK (1 << 22)

typedef void (*kernel_fn_t)(void);

typedef struct {
    kernel_fn_t fn;
    size_t work;
} KernelSlot;

struct CMLLLVMBackend {
    LLVMOrcLLJITRef jit;
    LLVMTargetMachineRef tm;
    bool failed;
    int kernel_count;
    pthread_mutex_t lock;
    KernelSlot kernels[UOP_COUNT][JIT_DTYPES][1 << JIT_MAX_INPUTS];
};

#define JIT_UNHANDLED 1

CMLLLVMBackend* cml_llvm_backend_init(void) {
    CMLLLVMBackend* b = cml_calloc(1, sizeof(CMLLLVMBackend));
    if (b)
        pthread_mutex_init(&b->lock, NULL);
    return b;
}

/**
 * Create the target machine and LLJIT before the first compile.
 * @param b (CMLLLVMBackend*) - locked
 * @return (bool) - false when LLVM cannot target this machine
 */
static bool start_llvm(CMLLLVMBackend* b) {
    if (b->jit || b->failed)
        return b->jit != NULL;
    b->failed = true;

    LLVMInitializeNativeTarget();
    LLVMInitializeNativeAsmPrinter();
    LLVMInitializeNativeAsmParser();

    char* triple = LLVMGetDefaultTargetTriple();
    LLVMTargetRef target;
    char* err = NULL;
    if (LLVMGetTargetFromTriple(triple, &target, &err) != 0) {
        LOG_ERROR("LLVM: Failed to get target: %s", err ? err : "unknown");
        LLVMDisposeMessage(err);
        LLVMDisposeMessage(triple);
        return false;
    }

    char* cpu      = LLVMGetHostCPUName();
    char* features = LLVMGetHostCPUFeatures();
    b->tm = LLVMCreateTargetMachine(target, triple, cpu, features, LLVMCodeGenLevelAggressive,
                                    LLVMRelocDefault, LLVMCodeModelDefault);
    LLVMDisposeMessage(cpu);
    LLVMDisposeMessage(features);
    LLVMDisposeMessage(triple);

    if (!b->tm) {
        LOG_ERROR("LLVM: Failed to create target machine");
        return false;
    }

    LLVMErrorRef jit_err = LLVMOrcCreateLLJIT(&b->jit, NULL);
    if (jit_err) {
        char* msg = LLVMGetErrorMessage(jit_err);
        LOG_ERROR("LLVM: Failed to create LLJIT: %s", msg);
        LLVMDisposeErrorMessage(msg);
        b->jit = NULL;
        return false;
    }

    LOG_DEBUG("LLVM JIT backend initialized (native CPU, persistent JIT)");
    return true;
}

/**
 * Dispose the LLJIT and target machine and free the backend.
 * @param backend (CMLLLVMBackend*)
 * @return (void)
 */
void cml_llvm_backend_destroy(CMLLLVMBackend* backend) {
    if (!backend)
        return;
    if (backend->jit)
        LLVMOrcDisposeLLJIT(backend->jit);
    if (backend->tm)
        LLVMDisposeTargetMachine(backend->tm);
    pthread_mutex_destroy(&backend->lock);
    cml_free(backend);
}

/**
 * Add noalias to the first n_ptrs pointer parameters (0-indexed).
 * @param ctx (LLVMContextRef)
 * @param fn (LLVMValueRef)
 * @param n_ptrs (unsigned)
 * @return (void)
 */
static void add_noalias(LLVMContextRef ctx, LLVMValueRef fn, unsigned n_ptrs) {
    unsigned kind = LLVMGetEnumAttributeKindForName("noalias", 7);
    if (!kind)
        return;
    for (unsigned i = 0; i < n_ptrs; i++) {
        LLVMAttributeRef a = LLVMCreateEnumAttribute(ctx, kind, 0);
        LLVMAddAttributeAtIndex(fn, i + 1, a);
    }
}

/**
 * Element LLVM type for a tensor dtype the JIT emits kernels for (f32/f64/int).
 * @param ctx (LLVMContextRef)
 * @param dt (DType)
 * @return (LLVMTypeRef)
 */
static LLVMTypeRef elem_type(LLVMContextRef ctx, DType dt) {
    switch (dt) {
    case DTYPE_FLOAT64:
        return LLVMDoubleTypeInContext(ctx);
    case DTYPE_INT64:
        return LLVMInt64TypeInContext(ctx);
    case DTYPE_INT32:
        return LLVMInt32TypeInContext(ctx);
    default:
        return LLVMFloatTypeInContext(ctx);
    }
}
/**
 * True if the dtype is an integer type the JIT emits integer ops for.
 * @param dt (DType)
 * @return (int)
 */
static int dtype_is_int_jit(DType dt) { return dt == DTYPE_INT32 || dt == DTYPE_INT64; }

typedef struct {
    LLVMBasicBlockRef header, exit;
    LLVMValueRef i;
    uint64_t step;
} KernelLoop;

typedef struct {
    LLVMModuleRef mod;
    LLVMValueRef fn;
    LLVMBuilderRef bld;
    LLVMTypeRef f32, i64;
    KernelLoop elems;
} LLVMKernel;

#define JIT_MAX_KERNEL_PARAMS 6

/**
 * Start a kernel taking `n_ptrs` noalias pointers then `n_ints` i64s, positioned in its entry.
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @param dt (DType) - element type
 * @param n_ptrs (unsigned)
 * @param n_ints (unsigned)
 * @return (LLVMKernel)
 */
static LLVMKernel begin_kernel(LLVMContextRef ctx, const char* fn_name, DType dt, unsigned n_ptrs,
                               unsigned n_ints) {
    LLVMKernel k = {
        .mod = LLVMModuleCreateWithNameInContext(fn_name, ctx),
        .bld = LLVMCreateBuilderInContext(ctx),
        .f32 = elem_type(ctx, dt),
        .i64 = LLVMInt64TypeInContext(ctx),
    };
    LLVMTypeRef params[JIT_MAX_KERNEL_PARAMS];
    for (unsigned i = 0; i < n_ptrs + n_ints; i++)
        params[i] = i < n_ptrs ? LLVMPointerTypeInContext(ctx, 0) : k.i64;
    k.fn = LLVMAddFunction(
        k.mod, fn_name, LLVMFunctionType(LLVMVoidTypeInContext(ctx), params, n_ptrs + n_ints, 0));
    add_noalias(ctx, k.fn, n_ptrs);
    LLVMPositionBuilderAtEnd(k.bld, LLVMAppendBasicBlockInContext(ctx, k.fn, "entry"));
    return k;
}

/**
 * Discard a kernel whose op has no emitter.
 * @param k (LLVMKernel*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef abort_kernel(LLVMKernel* k) {
    LLVMDisposeBuilder(k->bld);
    LLVMDisposeModule(k->mod);
    return NULL;
}

/**
 * i64 constant.
 * @param k (LLVMKernel*)
 * @param v (uint64_t)
 * @return (LLVMValueRef)
 */
static LLVMValueRef const_i64(LLVMKernel* k, uint64_t v) { return LLVMConstInt(k->i64, v, 0); }

/**
 * Open a loop over i = start, start + step, ... while i < end, positioned in its body.
 * @param k (LLVMKernel*)
 * @param start (LLVMValueRef)
 * @param end (LLVMValueRef)
 * @param step (uint64_t)
 * @return (KernelLoop)
 */
static KernelLoop open_loop(LLVMKernel* k, LLVMValueRef start, LLVMValueRef end, uint64_t step) {
    LLVMContextRef ctx     = LLVMGetModuleContext(k->mod);
    LLVMBasicBlockRef from = LLVMGetInsertBlock(k->bld);
    LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(ctx, k->fn, "body");
    KernelLoop loop        = {.header = LLVMInsertBasicBlockInContext(ctx, body, "header"),
                              .exit   = LLVMAppendBasicBlockInContext(ctx, k->fn, "exit"),
                              .step   = step};
    LLVMBuildBr(k->bld, loop.header);
    LLVMPositionBuilderAtEnd(k->bld, loop.header);
    loop.i = LLVMBuildPhi(k->bld, k->i64, "i");
    LLVMAddIncoming(loop.i, &start, &from, 1);
    LLVMBuildCondBr(k->bld, LLVMBuildICmp(k->bld, LLVMIntULT, loop.i, end, "more"), body,
                    loop.exit);
    LLVMPositionBuilderAtEnd(k->bld, body);
    return loop;
}

/**
 * Close a loop, positioned after it.
 * @param k (LLVMKernel*)
 * @param loop (KernelLoop*)
 * @return (void)
 */
static void close_loop(LLVMKernel* k, KernelLoop* loop) {
    LLVMBasicBlockRef last = LLVMGetInsertBlock(k->bld);
    LLVMValueRef next      = LLVMBuildNUWAdd(k->bld, loop->i, const_i64(k, loop->step), "next");
    LLVMBuildBr(k->bld, loop->header);
    LLVMAddIncoming(loop->i, &next, &last, 1);
    LLVMPositionBuilderAtEnd(k->bld, loop->exit);
}

/**
 * Return from a finished kernel and hand over its module.
 * @param k (LLVMKernel*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef end_kernel(LLVMKernel* k) {
    LLVMBuildRetVoid(k->bld);
    LLVMDisposeBuilder(k->bld);
    return k->mod;
}

/**
 * Start an elementwise kernel (inputs..., out, n), positioned in the body of its loop over n.
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @param dt (DType) - element type
 * @return (LLVMKernel)
 */
static LLVMKernel begin_elementwise(LLVMContextRef ctx, const char* fn_name, DType dt) {
    LLVMKernel k = begin_kernel(ctx, fn_name, dt, JIT_MAX_INPUTS + 1, 1);
    k.elems      = open_loop(&k, const_i64(&k, 0), LLVMGetParam(k.fn, JIT_MAX_INPUTS + 1), 1);
    return k;
}

/**
 * Load an input's value for the current element.
 * @param k (LLVMKernel*)
 * @param input (unsigned)
 * @param scalars (unsigned) - bit per input that holds a single element
 * @return (LLVMValueRef)
 */
static LLVMValueRef load_input(LLVMKernel* k, unsigned input, unsigned scalars) {
    LLVMValueRef p = LLVMGetParam(k->fn, input);
    if (!(scalars >> input & 1))
        p = LLVMBuildGEP2(k->bld, k->f32, p, &k->elems.i, 1, "pin");
    return LLVMBuildLoad2(k->bld, k->f32, p, "v");
}

/**
 * Store the current element, close the loop, return from the kernel and hand over its module.
 * @param k (LLVMKernel*)
 * @param result (LLVMValueRef)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef end_elementwise(LLVMKernel* k, LLVMValueRef result) {
    LLVMValueRef out = LLVMGetParam(k->fn, JIT_MAX_INPUTS);
    LLVMBuildStore(k->bld, result, LLVMBuildGEP2(k->bld, k->f32, out, &k->elems.i, 1, "pout"));
    close_loop(k, &k->elems);
    return end_kernel(k);
}

#define INTR1(mod, name, name_len, f32)                                                            \
    LLVMGetIntrinsicDeclaration(mod, LLVMLookupIntrinsicID(name, name_len), (LLVMTypeRef[]){f32}, 1)

/**
 * Emit a call to a single-argument float intrinsic (e.g. llvm.exp.f32).
 * @param bld (LLVMBuilderRef)
 * @param f32 (LLVMTypeRef)
 * @param intr (LLVMValueRef)
 * @param arg (LLVMValueRef)
 * @param res (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef call1(LLVMBuilderRef bld, LLVMTypeRef f32, LLVMValueRef intr, LLVMValueRef arg,
                          const char* res) {
    LLVMTypeRef ft = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
    return LLVMBuildCall2(bld, ft, intr, (LLVMValueRef[]){arg}, 1, res);
}

/**
 * Declare the libm function matching the element type (e.g. erff for f32, erf for f64).
 * @param mod (LLVMModuleRef)
 * @param ctx (LLVMContextRef)
 * @param base (const char*)
 * @param dt (DType)
 * @return (LLVMValueRef)
 */
static LLVMValueRef extern_libm(LLVMModuleRef mod, LLVMContextRef ctx, const char* base, DType dt) {
    char name[32];
    int is_f32 = (dt != DTYPE_FLOAT64);
    snprintf(name, sizeof(name), "%s%s", base, is_f32 ? "f" : "");

    LLVMValueRef fn = LLVMGetNamedFunction(mod, name);
    if (fn)
        return fn;
    LLVMTypeRef ety = is_f32 ? LLVMFloatTypeInContext(ctx) : LLVMDoubleTypeInContext(ctx);
    LLVMTypeRef ft  = LLVMFunctionType(ety, (LLVMTypeRef[]){ety}, 1, 0);
    fn              = LLVMAddFunction(mod, name, ft);
    LLVMSetLinkage(fn, LLVMExternalLinkage);
    return fn;
}

/**
 * Build the elementwise kernel of a binary op.
 * @param ctx (LLVMContextRef)
 * @param type (UOpType)
 * @param fn_name (const char*)
 * @param dt (DType)
 * @param scalars (unsigned) - bit per input that holds a single element
 * @return (LLVMModuleRef) - NULL when the op has no emitter
 */
static LLVMModuleRef build_binary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                     DType dt, unsigned scalars) {
    LLVMKernel k       = begin_elementwise(ctx, fn_name, dt);
    LLVMModuleRef mod  = k.mod;
    LLVMBuilderRef bld = k.bld;
    LLVMTypeRef f32    = k.f32;
    LLVMValueRef v0    = load_input(&k, 0, scalars);
    LLVMValueRef v1    = load_input(&k, 1, scalars);

    LLVMValueRef result = NULL;
    if (dtype_is_int_jit(dt)) {
        switch (type) {
        case UOP_ADD:
            result = LLVMBuildAdd(bld, v0, v1, "r");
            break;
        case UOP_SUB:
            result = LLVMBuildSub(bld, v0, v1, "r");
            break;
        case UOP_MUL:
            result = LLVMBuildMul(bld, v0, v1, "r");
            break;
        case UOP_DIV: {
            LLVMValueRef zero = LLVMConstInt(f32, 0, 0);
            LLVMValueRef isz  = LLVMBuildICmp(bld, LLVMIntEQ, v1, zero, "isz");
            LLVMValueRef ism1 = LLVMBuildICmp(bld, LLVMIntEQ, v1, LLVMConstAllOnes(f32), "ism1");
            LLVMValueRef bad  = LLVMBuildOr(bld, isz, ism1, "bad");
            LLVMValueRef safe = LLVMBuildSelect(bld, bad, LLVMConstInt(f32, 1, 0), v1, "safe");
            LLVMValueRef q    = LLVMBuildSDiv(bld, v0, safe, "q");
            LLVMValueRef negx = LLVMBuildSub(bld, zero, v0, "negx");
            LLVMValueRef qm1  = LLVMBuildSelect(bld, ism1, negx, q, "qm1");
            result            = LLVMBuildSelect(bld, isz, zero, qm1, "r");
            break;
        }
        case UOP_MAX: {
            LLVMValueRef cmp = LLVMBuildICmp(bld, LLVMIntSGT, v0, v1, "gt");
            result           = LLVMBuildSelect(bld, cmp, v0, v1, "r");
            break;
        }
        default:
            return abort_kernel(&k);
        }
    } else
        switch (type) {
        case UOP_ADD:
            result = LLVMBuildFAdd(bld, v0, v1, "r");
            break;
        case UOP_SUB:
            result = LLVMBuildFSub(bld, v0, v1, "r");
            break;
        case UOP_MUL:
            result = LLVMBuildFMul(bld, v0, v1, "r");
            break;
        case UOP_DIV:
            result = LLVMBuildFDiv(bld, v0, v1, "r");
            break;
        case UOP_MAX: {
            LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOGT, v0, v1, "gt");
            LLVMValueRef m   = LLVMBuildSelect(bld, cmp, v0, v1, "m");
            LLVMValueRef uno = LLVMBuildFCmp(bld, LLVMRealUNO, v0, v1, "uno");
            LLVMValueRef sum = LLVMBuildFAdd(bld, v0, v1, "nanprop");
            result           = LLVMBuildSelect(bld, uno, sum, m, "r");
            break;
        }
        case UOP_CMPLT: {
            LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOLT, v0, v1, "lt");
            result           = LLVMBuildUIToFP(bld, cmp, f32, "r");
            break;
        }
        case UOP_POW: {
            LLVMValueRef pow_fn = INTR1(mod, "llvm.pow", 8, f32);
            LLVMTypeRef ft      = LLVMFunctionType(f32, (LLVMTypeRef[]){f32, f32}, 2, 0);
            result              = LLVMBuildCall2(bld, ft, pow_fn, (LLVMValueRef[]){v0, v1}, 2, "r");
            break;
        }
        default:
            return abort_kernel(&k);
        }

    return end_elementwise(&k, result);
}

/**
 * Build the elementwise kernel of a unary op.
 * @param ctx (LLVMContextRef)
 * @param type (UOpType)
 * @param fn_name (const char*)
 * @param dt (DType)
 * @param scalars (unsigned) - bit per input that holds a single element
 * @return (LLVMModuleRef) - NULL when the op has no emitter
 */
static LLVMModuleRef build_unary_op(LLVMContextRef ctx, UOpType type, const char* fn_name, DType dt,
                                    unsigned scalars) {
    LLVMKernel k       = begin_elementwise(ctx, fn_name, dt);
    LLVMModuleRef mod  = k.mod;
    LLVMBuilderRef bld = k.bld;
    LLVMTypeRef f32    = k.f32;
    LLVMValueRef val   = load_input(&k, 0, scalars);

    LLVMValueRef result = NULL;
    if (dtype_is_int_jit(dt)) {
        LLVMValueRef zero = LLVMConstInt(f32, 0, 0);
        switch (type) {
        case UOP_NEG:
            result = LLVMBuildSub(bld, zero, val, "r");
            break;
        case UOP_SQUARE:
            result = LLVMBuildMul(bld, val, val, "r");
            break;
        case UOP_ABS: {
            LLVMValueRef neg = LLVMBuildSub(bld, zero, val, "neg");
            LLVMValueRef isn = LLVMBuildICmp(bld, LLVMIntSLT, val, zero, "isn");
            result           = LLVMBuildSelect(bld, isn, neg, val, "r");
            break;
        }
        default:
            return abort_kernel(&k);
        }
        return end_elementwise(&k, result);
    }

    LLVMValueRef zero_f = LLVMConstReal(f32, 0.0);
    LLVMValueRef one_f  = LLVMConstReal(f32, 1.0);

    switch (type) {
    case UOP_NEG:
        result = LLVMBuildFNeg(bld, val, "r");
        break;

    case UOP_ABS:
        result = call1(bld, f32, INTR1(mod, "llvm.fabs", 9, f32), val, "r");
        break;

    case UOP_SQRT:
        result = call1(bld, f32, INTR1(mod, "llvm.sqrt", 9, f32), val, "r");
        break;

    case UOP_RSQRT: {
        LLVMValueRef sq = call1(bld, f32, INTR1(mod, "llvm.sqrt", 9, f32), val, "sq");
        result          = LLVMBuildFDiv(bld, one_f, sq, "r");
        break;
    }

    case UOP_SQUARE:
        result = LLVMBuildFMul(bld, val, val, "r");
        break;

    case UOP_EXP:
        result = call1(bld, f32, INTR1(mod, "llvm.exp", 8, f32), val, "r");
        break;

    case UOP_EXP2:
        result = call1(bld, f32, INTR1(mod, "llvm.exp2", 9, f32), val, "r");
        break;

    case UOP_LOG:
        result = call1(bld, f32, INTR1(mod, "llvm.log", 8, f32), val, "r");
        break;

    case UOP_LOG2:
        result = call1(bld, f32, INTR1(mod, "llvm.log2", 9, f32), val, "r");
        break;

    case UOP_SIN:
        result = call1(bld, f32, INTR1(mod, "llvm.sin", 8, f32), val, "r");
        break;

    case UOP_COS:
        result = call1(bld, f32, INTR1(mod, "llvm.cos", 8, f32), val, "r");
        break;

    case UOP_TAN: {
        LLVMValueRef s = call1(bld, f32, INTR1(mod, "llvm.sin", 8, f32), val, "s");
        LLVMValueRef c = call1(bld, f32, INTR1(mod, "llvm.cos", 8, f32), val, "c");
        result         = LLVMBuildFDiv(bld, s, c, "r");
        break;
    }

    case UOP_ASIN:
        result = call1(bld, f32, extern_libm(mod, ctx, "asin", dt), val, "r");
        break;

    case UOP_ACOS:
        result = call1(bld, f32, extern_libm(mod, ctx, "acos", dt), val, "r");
        break;

    case UOP_ATAN:
        result = call1(bld, f32, extern_libm(mod, ctx, "atan", dt), val, "r");
        break;

    case UOP_ERF:
        result = call1(bld, f32, extern_libm(mod, ctx, "erf", dt), val, "r");
        break;
    case UOP_ERFC:
        result = call1(bld, f32, extern_libm(mod, ctx, "erfc", dt), val, "r");
        break;

    case UOP_FLOOR:
        result = call1(bld, f32, INTR1(mod, "llvm.floor", 10, f32), val, "r");
        break;

    case UOP_CEIL:
        result = call1(bld, f32, INTR1(mod, "llvm.ceil", 9, f32), val, "r");
        break;

    case UOP_ROUND:
        result = call1(bld, f32, INTR1(mod, "llvm.roundeven", 14, f32), val, "r");
        break;

    case UOP_SIGN: {
        LLVMValueRef gt = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero_f, "gt");
        LLVMValueRef lt = LLVMBuildFCmp(bld, LLVMRealOLT, val, zero_f, "lt");
        LLVMValueRef gf = LLVMBuildUIToFP(bld, gt, f32, "gf");
        LLVMValueRef lf = LLVMBuildUIToFP(bld, lt, f32, "lf");
        result          = LLVMBuildFSub(bld, gf, lf, "r");
        break;
    }

    case UOP_RECIP: {
        result = LLVMBuildFDiv(bld, one_f, val, "r");
        break;
    }

    case UOP_RELU: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOLT, val, zero_f, "lt");
        result           = LLVMBuildSelect(bld, cmp, zero_f, val, "r");
        break;
    }

    case UOP_SIGMOID: {
        LLVMValueRef neg   = LLVMBuildFNeg(bld, val, "nx");
        LLVMValueRef e     = call1(bld, f32, INTR1(mod, "llvm.exp", 8, f32), neg, "e");
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "d");
        result             = LLVMBuildFDiv(bld, one_f, denom, "r");
        break;
    }

    case UOP_TANH:
        result = call1(bld, f32, extern_libm(mod, ctx, "tanh", dt), val, "r");
        break;

    case UOP_SILU: {
        LLVMValueRef neg   = LLVMBuildFNeg(bld, val, "nx");
        LLVMValueRef e     = call1(bld, f32, INTR1(mod, "llvm.exp", 8, f32), neg, "e");
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "d");
        LLVMValueRef sig   = LLVMBuildFDiv(bld, one_f, denom, "sig");
        result             = LLVMBuildFMul(bld, val, sig, "r");
        break;
    }

    default:
        return abort_kernel(&k);
    }

    return end_elementwise(&k, result);
}

/**
 * Build the elementwise kernel of WHERE(cond, a, b).
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @param dt (DType)
 * @param scalars (unsigned) - bit per input that holds a single element
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef build_where_op(LLVMContextRef ctx, const char* fn_name, DType dt,
                                    unsigned scalars) {
    LLVMKernel k         = begin_elementwise(ctx, fn_name, dt);
    LLVMValueRef cond    = load_input(&k, 0, scalars);
    LLVMValueRef a       = load_input(&k, 1, scalars);
    LLVMValueRef b       = load_input(&k, 2, scalars);
    LLVMValueRef is_true = LLVMBuildFCmp(k.bld, LLVMRealUNE, cond, LLVMConstReal(k.f32, 0.0), "it");
    return end_elementwise(&k, LLVMBuildSelect(k.bld, is_true, a, b, "r"));
}

/**
 * Pointer to element (row, col) of a row-major matrix.
 * @param k (LLVMKernel*)
 * @param base (LLVMValueRef)
 * @param row (LLVMValueRef)
 * @param cols (LLVMValueRef) - row length
 * @param col (LLVMValueRef)
 * @return (LLVMValueRef)
 */
static LLVMValueRef matrix_at(LLVMKernel* k, LLVMValueRef base, LLVMValueRef row, LLVMValueRef cols,
                              LLVMValueRef col) {
    LLVMValueRef at = LLVMBuildAdd(k->bld, LLVMBuildMul(k->bld, row, cols, "row"), col, "at");
    return LLVMBuildGEP2(k->bld, k->f32, base, &at, 1, "p");
}

/**
 * Emit C[m, c] = sum over r, in order, of A[m, r] * B[r, c] for c in [start, end).
 * @param k (LLVMKernel*)
 * @param m (LLVMValueRef)
 * @param start (LLVMValueRef)
 * @param end (LLVMValueRef)
 * @param width (unsigned) - columns summed together, divides end - start
 * @return (void)
 */
static void emit_matmul_columns(LLVMKernel* k, LLVMValueRef m, LLVMValueRef start, LLVMValueRef end,
                                unsigned width) {
    LLVMValueRef A = LLVMGetParam(k->fn, 0), B = LLVMGetParam(k->fn, 1);
    LLVMValueRef C = LLVMGetParam(k->fn, 2);
    LLVMValueRef N = LLVMGetParam(k->fn, 4), K = LLVMGetParam(k->fn, 5);
    LLVMTypeRef vec   = LLVMVectorType(k->f32, width);
    LLVMValueRef zero = LLVMConstNull(vec);
    LLVMValueRef lane =
        LLVMConstNull(LLVMVectorType(LLVMInt32TypeInContext(LLVMGetModuleContext(k->mod)), width));

    KernelLoop cols          = open_loop(k, start, end, width);
    LLVMBasicBlockRef before = LLVMGetInsertBlock(k->bld);
    KernelLoop rows          = open_loop(k, const_i64(k, 0), K, 1);
    LLVMBasicBlockRef body   = LLVMGetInsertBlock(k->bld);
    LLVMPositionBuilderBefore(k->bld, LLVMGetFirstInstruction(rows.header));
    LLVMValueRef sum = LLVMBuildPhi(k->bld, vec, "sum");
    LLVMPositionBuilderAtEnd(k->bld, body);

    LLVMValueRef a = LLVMBuildLoad2(k->bld, k->f32, matrix_at(k, A, m, K, rows.i), "a");
    a              = LLVMBuildInsertElement(k->bld, zero, a, const_i64(k, 0), "a0");
    a              = LLVMBuildShuffleVector(k->bld, a, zero, lane, "splat");
    LLVMValueRef b = LLVMBuildLoad2(k->bld, vec, matrix_at(k, B, rows.i, N, cols.i), "b");
    LLVMSetAlignment(b, sizeof(float));
    LLVMValueRef next = LLVMBuildFAdd(k->bld, sum, LLVMBuildFMul(k->bld, a, b, "ab"), "next");
    LLVMAddIncoming(sum, (LLVMValueRef[]){zero, next}, (LLVMBasicBlockRef[]){before, body}, 2);
    close_loop(k, &rows);

    LLVMValueRef store = LLVMBuildStore(k->bld, sum, matrix_at(k, C, m, N, cols.i));
    LLVMSetAlignment(store, sizeof(float));
    close_loop(k, &cols);
}

/**
 * Build the kernel of C = A * B for an M x K by K x N product.
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef build_matmul_kernel(LLVMContextRef ctx, const char* fn_name) {
    static const unsigned widths[] = {32, 8, 4, 2, 1};
    LLVMKernel k                   = begin_kernel(ctx, fn_name, DTYPE_FLOAT32, 3, 3);
    LLVMValueRef N                 = LLVMGetParam(k.fn, 4);
    KernelLoop m                   = open_loop(&k, const_i64(&k, 0), LLVMGetParam(k.fn, 3), 1);

    LLVMValueRef start = const_i64(&k, 0);
    for (size_t w = 0; w < sizeof(widths) / sizeof(widths[0]); w++) {
        LLVMValueRef end = LLVMBuildAnd(k.bld, N, const_i64(&k, ~(uint64_t)(widths[w] - 1)), "end");
        emit_matmul_columns(&k, m.i, start, end, widths[w]);
        start = end;
    }
    close_loop(&k, &m);
    return end_kernel(&k);
}

#if !defined(CML_HAVE_ORC_FROM_LLVM_CONTEXT) && !defined(CML_HAVE_ORC_TSC_GET_CONTEXT)
#ifdef CML_ORC_DETECTED
#error                                                                                             \
    "No usable ORC ThreadSafeContext C API on this LLVM (neither LLVMOrcCreateNewThreadSafeContextFromLLVMContext nor LLVMOrcThreadSafeContextGetContext compiled cleanly)"
#else
#define CML_HAVE_ORC_FROM_LLVM_CONTEXT 1
#endif
#endif

/**
 * Create a per-kernel LLVM context and the ThreadSafeContext ORC will own.
 * @param out_tsc (LLVMOrcThreadSafeContextRef*)
 * @return (LLVMContextRef)
 */
static LLVMContextRef open_kernel_ctx(LLVMOrcThreadSafeContextRef* out_tsc) {
#if defined(CML_HAVE_ORC_FROM_LLVM_CONTEXT)
    *out_tsc = NULL;
    return LLVMContextCreate();
#else
    LLVMOrcThreadSafeContextRef tsc = LLVMOrcCreateNewThreadSafeContext();
    *out_tsc                        = tsc;
    if (!tsc)
        return NULL;
    LLVMContextRef c;
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    c = LLVMOrcThreadSafeContextGetContext(tsc);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
    return c;
#endif
}

/**
 * Dispose a per-kernel context that ORC never adopted.
 * @param ctx (LLVMContextRef)
 * @param tsc (LLVMOrcThreadSafeContextRef)
 * @return (void)
 */
static void dispose_kernel_ctx(LLVMContextRef ctx, LLVMOrcThreadSafeContextRef tsc) {
#if defined(CML_HAVE_ORC_FROM_LLVM_CONTEXT)
    (void)tsc;
    if (ctx)
        LLVMContextDispose(ctx);
#else
    (void)ctx;
    if (tsc)
        LLVMOrcDisposeThreadSafeContext(tsc);
#endif
}

/**
 * Verify, optimize and JIT a module, returning `fn_name`; NULL on failure, takes the module.
 * @param backend (CMLLLVMBackend*)
 * @param mod (LLVMModuleRef)
 * @param tsc (LLVMOrcThreadSafeContextRef)
 * @param fn_name (const char*)
 * @return (kernel_fn_t)
 */
static kernel_fn_t compile_and_lookup(CMLLLVMBackend* backend, LLVMModuleRef mod,
                                      LLVMOrcThreadSafeContextRef tsc, const char* fn_name) {
    char* err = NULL;
    if (LLVMVerifyModule(mod, LLVMReturnStatusAction, &err) != 0) {
        LOG_ERROR("LLVM: Module verification failed: %s", err ? err : "?");
        LLVMDisposeMessage(err);
        LLVMContextRef mctx = LLVMGetModuleContext(mod);
        LLVMDisposeModule(mod);
        dispose_kernel_ctx(mctx, tsc);
        return NULL;
    }
    LLVMDisposeMessage(err);

    LLVMPassBuilderOptionsRef opts = LLVMCreatePassBuilderOptions();
    LLVMPassBuilderOptionsSetLoopVectorization(opts, 1);
    LLVMPassBuilderOptionsSetSLPVectorization(opts, 1);
    LLVMPassBuilderOptionsSetLoopUnrolling(opts, 1);
    LLVMErrorRef opt_err = LLVMRunPasses(mod, "default<O3>", backend->tm, opts);
    LLVMDisposePassBuilderOptions(opts);
    if (opt_err) {
        char* msg = LLVMGetErrorMessage(opt_err);
        LOG_WARNING("LLVM: O3 pass failed (%s), continuing", msg);
        LLVMDisposeErrorMessage(msg);
    }

#ifdef CML_PROCESS_REPLAY_LLVM
    {
        char* ir = LLVMPrintModuleToString(mod);
        if (ir) {
            cml_process_replay_record(fn_name, ir, strlen(ir));
            LLVMDisposeMessage(ir);
        }
    }
#endif

#if defined(CML_HAVE_ORC_FROM_LLVM_CONTEXT)
    tsc = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(LLVMGetModuleContext(mod));
#endif
    LLVMOrcThreadSafeModuleRef tsm = LLVMOrcCreateNewThreadSafeModule(mod, tsc);
    LLVMOrcDisposeThreadSafeContext(tsc);

    LLVMOrcJITDylibRef jd = LLVMOrcLLJITGetMainJITDylib(backend->jit);
    LLVMErrorRef add_err  = LLVMOrcLLJITAddLLVMIRModule(backend->jit, jd, tsm);
    if (add_err) {
        char* msg = LLVMGetErrorMessage(add_err);
        LOG_ERROR("LLVM: AddLLVMIRModule failed: %s", msg);
        LLVMDisposeErrorMessage(msg);
        return NULL;
    }

    LLVMOrcExecutorAddress addr = 0;
    LLVMErrorRef lkp_err        = LLVMOrcLLJITLookup(backend->jit, &addr, fn_name);
    if (lkp_err) {
        char* msg = LLVMGetErrorMessage(lkp_err);
        LOG_ERROR("LLVM: Lookup '%s' failed: %s", fn_name, msg);
        LLVMDisposeErrorMessage(msg);
        return NULL;
    }

    return (kernel_fn_t)(uintptr_t)addr;
}

static bool is_binary_op(UOpType t) {
    return t == UOP_ADD || t == UOP_SUB || t == UOP_MUL || t == UOP_DIV || t == UOP_MAX ||
           t == UOP_CMPLT || t == UOP_POW;
}

/**
 * True for unary ops the JIT has an elementwise kernel for.
 * @param t (UOpType)
 * @return (bool)
 */
static bool is_unary_op(UOpType t) {
    switch (t) {
    case UOP_NEG:
    case UOP_EXP:
    case UOP_EXP2:
    case UOP_LOG:
    case UOP_LOG2:
    case UOP_SQRT:
    case UOP_RSQRT:
    case UOP_SQUARE:
    case UOP_ABS:
    case UOP_SIGN:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_ASIN:
    case UOP_ACOS:
    case UOP_ATAN:
    case UOP_TANH:
    case UOP_SIGMOID:
    case UOP_RECIP:
    case UOP_RELU:
    case UOP_SILU:
    case UOP_FLOOR:
    case UOP_CEIL:
    case UOP_ROUND:
    case UOP_ERF:
    case UOP_ERFC:
        return true;
    default:
        return false;
    }
}

/**
 * True for the ops that call libm once per element.
 * @param t (UOpType)
 * @return (bool)
 */
static bool calls_libm(UOpType t) {
    switch (t) {
    case UOP_EXP:
    case UOP_EXP2:
    case UOP_LOG:
    case UOP_LOG2:
    case UOP_POW:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_ASIN:
    case UOP_ACOS:
    case UOP_ATAN:
    case UOP_TANH:
    case UOP_SIGMOID:
    case UOP_SILU:
    case UOP_ERF:
    case UOP_ERFC:
        return true;
    default:
        return false;
    }
}

/**
 * True for the libm ops the interpreter vectorizes for f32, which LLVM would call per element.
 * @param t (UOpType)
 * @return (bool)
 */
static bool has_vector_libm(UOpType t) {
    return t == UOP_LOG || t == UOP_SIN || t == UOP_TANH || t == UOP_SIGMOID || t == UOP_ERF ||
           t == UOP_ATAN || t == UOP_POW || (t == UOP_EXP && cml_flag(CML_FLAG_TRANSCENDENTAL) < 2);
}

/**
 * True for the ops the interpreter rounds differently, which must not switch kernels midway.
 * @param t (UOpType)
 * @return (bool)
 */
static bool compiles_at_once(UOpType t) { return t == UOP_MATMUL || t == UOP_TAN || t == UOP_SILU; }

typedef void (*elementwise_fn_t)(const char*, const char*, const char*, char*, size_t);

typedef struct {
    elementwise_fn_t fn;
    const char* in[JIT_MAX_INPUTS];
    size_t in_n[JIT_MAX_INPUTS];
    int num_inputs;
    char* out;
    size_t esz;
} ElementwiseJob;

/**
 * Run an elementwise kernel over [start, end), one call per stretch where no input wraps around.
 * @param data (void*) - ElementwiseJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void elementwise_task(void* data, size_t start, size_t end) {
    const ElementwiseJob* j = data;
    size_t at[JIT_MAX_INPUTS];
    for (int k = 0; k < j->num_inputs; k++)
        at[k] = start ? start % j->in_n[k] : 0;
    const char* in[JIT_MAX_INPUTS] = {NULL};
    for (size_t i = start, n; i < end; i += n) {
        n = end - i;
        for (int k = 0; k < j->num_inputs; k++) {
            in[k] = j->in[k] + at[k] * j->esz;
            if (j->in_n[k] > 1 && j->in_n[k] - at[k] < n)
                n = j->in_n[k] - at[k];
        }
        j->fn(in[0], in[1], in[2], j->out + i * j->esz, n);
        for (int k = 0; k < j->num_inputs; k++)
            at[k] = j->in_n[k] > 1 && at[k] + n < j->in_n[k] ? at[k] + n : 0;
    }
}

/**
 * Build the kernel of an op for one element type and set of single-element inputs.
 * @param ctx (LLVMContextRef)
 * @param type (UOpType)
 * @param fn_name (const char*)
 * @param dt (DType)
 * @param scalars (unsigned) - bit per input that holds a single element
 * @return (LLVMModuleRef) - NULL when the op has no emitter
 */
static LLVMModuleRef build_kernel(LLVMContextRef ctx, UOpType type, const char* fn_name, DType dt,
                                  unsigned scalars) {
    if (type == UOP_MATMUL)
        return build_matmul_kernel(ctx, fn_name);
    if (type == UOP_WHERE)
        return build_where_op(ctx, fn_name, dt, scalars);
    if (is_binary_op(type))
        return build_binary_op(ctx, type, fn_name, dt, scalars);
    return build_unary_op(ctx, type, fn_name, dt, scalars);
}

/**
 * Kernel for an op, element type and set of single-element inputs, compiled once enough work ran.
 * @param backend (CMLLLVMBackend*)
 * @param type (UOpType)
 * @param dt (DType)
 * @param scalars (unsigned) - bit per input that holds a single element
 * @param numel (size_t) - elements this call produces
 * @return (kernel_fn_t) - NULL when the interpreter should run the node
 */
static kernel_fn_t get_kernel(CMLLLVMBackend* backend, UOpType type, DType dt, unsigned scalars,
                              size_t numel) {
    pthread_mutex_lock(&backend->lock);
    KernelSlot* slot = &backend->kernels[type][dt][scalars];
    if (!slot->fn)
        slot->work += numel + JIT_CALL_WORK;
    if (!slot->fn && (slot->work >= JIT_HOT_WORK || compiles_at_once(type)) &&
        start_llvm(backend)) {
        char fn_name[64];
        snprintf(fn_name, sizeof(fn_name), "cml_k%d", backend->kernel_count++);
        LLVMOrcThreadSafeContextRef tsc = NULL;
        LLVMContextRef ctx              = open_kernel_ctx(&tsc);
        LLVMModuleRef mod = ctx ? build_kernel(ctx, type, fn_name, dt, scalars) : NULL;
        if (mod)
            slot->fn = compile_and_lookup(backend, mod, tsc, fn_name);
        else
            dispose_kernel_ctx(ctx, tsc);
        LOG_DEBUG("LLVM: compiled kernel op=%d dtype=%d scalars=%u ('%s')", type, (int)dt, scalars,
                  fn_name);
    }
    kernel_fn_t fn = slot->fn;
    pthread_mutex_unlock(&backend->lock);
    return fn;
}

/**
 * JIT-compile and run one node; returns -1 for ops it cannot JIT.
 * @param backend (CMLLLVMBackend*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int llvm_execute_node(CMLLLVMBackend* backend, struct IRNode* node) {
    if (!node || !node->output)
        return -1;

    Tensor* out = node->output;

    if (node->type == UOP_EXPAND)
        return JIT_UNHANDLED;

    if (!out->data && out->numel > 0) {
        out->data = cml_buffer_cache_alloc(out->numel * cml_dtype_size(out->dtype));
        if (!out->data) {
            LOG_ERROR("LLVM: OOM for output tensor");
            return -1;
        }
        out->owns_data         = true;
        out->from_buffer_cache = true;
    }

    UOpType type = node->type;

    DType edt  = out->dtype;
    int f64_ok = (edt == DTYPE_FLOAT64) && (is_binary_op(type) || is_unary_op(type));
    int int_ok = (edt == DTYPE_INT32 || edt == DTYPE_INT64) &&
                 (type == UOP_ADD || type == UOP_SUB || type == UOP_MUL || type == UOP_DIV ||
                  type == UOP_MAX || type == UOP_NEG || type == UOP_ABS || type == UOP_SQUARE);
    if (edt != DTYPE_FLOAT32 && !f64_ok && !int_ok)
        return JIT_UNHANDLED;
    for (int _i = 0; _i < node->num_inputs && node->inputs; _i++) {
        if (node->inputs[_i] && node->inputs[_i]->dtype != edt)
            return JIT_UNHANDLED;
    }

    for (int _i = 0; _i < node->num_inputs && node->inputs; _i++) {
        Tensor* _in = node->inputs[_i];
        if (_in && (!_in->is_contiguous || _in->storage_offset != 0))
            return JIT_UNHANDLED;
    }

    for (int _i = 0; type != UOP_MATMUL && _i < node->num_inputs && node->inputs; _i++) {
        if (node->inputs[_i] && !cml_gpu_modulo_bcast_ok(node->inputs[_i], out))
            return JIT_UNHANDLED;
    }

    if (edt == DTYPE_FLOAT32 && has_vector_libm(type))
        return JIT_UNHANDLED;

    if (type == UOP_MATMUL) {
        if (node->num_inputs >= 2 && node->inputs[1] &&
            node->inputs[1]->quant_type != CML_QUANT_NONE)
            return JIT_UNHANDLED;
        extern CMLBlasContext* get_blas_context(void);
        CMLBlasContext* blas = get_blas_context();
        if (blas && blas->initialized)
            return JIT_UNHANDLED;
    }

    int num_inputs = type == UOP_WHERE                          ? 3
                     : is_binary_op(type) || type == UOP_MATMUL ? 2
                     : is_unary_op(type) || type == UOP_RESHAPE ? 1
                                                                : 0;
    if (!num_inputs || node->num_inputs < num_inputs || cml_ir_node_host_fused(node))
        return JIT_UNHANDLED;
    for (int i = 0; i < num_inputs; i++)
        if (!node->inputs[i] || !node->inputs[i]->data)
            return JIT_UNHANDLED;

    if (type == UOP_RESHAPE) {
        if (node->inputs[0]->numel != out->numel)
            return JIT_UNHANDLED;
        if (out->data != node->inputs[0]->data)
            threadpool_memcpy(out->data, node->inputs[0]->data, out->numel * sizeof(float));
    } else if (type == UOP_MATMUL) {
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim < 2 || b->ndim < 2 || a->shape[a->ndim - 1] != b->shape[b->ndim - 2])
            return JIT_UNHANDLED;
        int64_t m = a->shape[a->ndim - 2], n = b->shape[b->ndim - 1], k = a->shape[a->ndim - 1];
        typedef void (*matmul_fn_t)(float*, float*, float*, int64_t, int64_t, int64_t);
        matmul_fn_t fn = out->numel == (size_t)m * (size_t)n
                             ? (matmul_fn_t)get_kernel(backend, type, edt, 0, out->numel)
                             : NULL;
        if (!fn)
            return JIT_UNHANDLED;
        fn(a->data, b->data, out->data, m, n, k);
    } else if (out->numel) {
        ElementwiseJob job = {
            .num_inputs = num_inputs, .out = out->data, .esz = cml_dtype_size(edt)};
        unsigned scalars = 0;
        for (int i = 0; i < num_inputs; i++) {
            job.in[i]   = node->inputs[i]->data;
            job.in_n[i] = node->inputs[i]->numel;
            scalars |= (unsigned)(job.in_n[i] == 1 && out->numel > 1) << i;
        }
        job.fn = (elementwise_fn_t)get_kernel(backend, type, edt, scalars, out->numel);
        if (!job.fn)
            return JIT_UNHANDLED;
        cpu_parallel(elementwise_task, &job, out->numel,
                     out->numel * (calls_libm(type) ? LIBM_WORK : 1));
    }

    node->is_executed = true;
    out->is_executed  = true;
    return 0;
}

/**
 * Execute a single node via the JIT; nonzero means the caller must run it elsewhere.
 * @param backend (CMLLLVMBackend*)
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_llvm_execute_node(CMLLLVMBackend* backend, struct IRNode* node) {
    if (!backend || !node)
        return -1;
    return llvm_execute_node(backend, node);
}

/**
 * Execute the whole graph node-by-node via the JIT, falling back to the CPU interpreter.
 * @param backend (CMLLLVMBackend*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_llvm_execute(CMLLLVMBackend* backend, CMLGraph_t ir) {
    if (!backend || !ir)
        return -1;
    struct IRNode* node = ir->head;
    while (node) {
        if (!node->is_executed) {
            if (llvm_execute_node(backend, node) != 0 && cpu_execute_node(node) != 0) {
                LOG_ERROR("LLVM: node %s failed on JIT and interpreter",
                          uop_type_to_string(node->type));
                return -1;
            }
        }
        node = node->next;
    }
    ir->is_executed = true;
    return 0;
}

#endif
