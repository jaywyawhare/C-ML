#ifdef CML_HAS_LLVM_BACKEND

#include "ops/ir/llvm/llvm_backend.h"
#include "ops/ir/gpu/gpu_match.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/process_replay.h"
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

#define OP_CACHE_SIZE 1024
#define OP_CACHE_PROBE 8

typedef void (*kernel_fn_t)(void);

typedef struct {
    uint64_t key;
    int64_t dims[5];
    kernel_fn_t fn;
} KernelCacheSlot;

struct CMLLLVMBackend {
    LLVMOrcLLJITRef jit;
    LLVMTargetMachineRef tm;
    bool initialized;
    int kernel_count;
    pthread_mutex_t lock;
    KernelCacheSlot op_cache[OP_CACHE_SIZE];
};

#define JIT_UNHANDLED 1

/**
 * FNV-1a over (type, up to four shape dims). key 0 is reserved for "empty".
 * @param type (UOpType)
 * @param a (int64_t)
 * @param b (int64_t)
 * @param c (int64_t)
 * @param d (int64_t)
 * @return (uint64_t)
 */
static uint64_t shape_key(UOpType type, int64_t a, int64_t b, int64_t c, int64_t d) {
    uint64_t h    = 1469598103934665603ULL;
    uint64_t v[5] = {(uint64_t)type, (uint64_t)a, (uint64_t)b, (uint64_t)c, (uint64_t)d};
    for (int i = 0; i < 5; i++) {
        h ^= v[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1;
}

/**
 * Look up a cached kernel; on miss return NULL and set *slot to the slot to fill.
 * @param b (struct CMLLLVMBackend*)
 * @param key (uint64_t)
 * @param dims (const int64_t*)
 * @param slot (unsigned*)
 * @return (kernel_fn_t)
 */
static kernel_fn_t cache_lookup(struct CMLLLVMBackend* b, uint64_t key, const int64_t* dims,
                                unsigned* slot) {
    unsigned home = (unsigned)(key % OP_CACHE_SIZE);
    for (unsigned p = 0; p < OP_CACHE_PROBE; p++) {
        unsigned idx = (home + p) % OP_CACHE_SIZE;
        if (b->op_cache[idx].key == key &&
            memcmp(b->op_cache[idx].dims, dims, sizeof(b->op_cache[idx].dims)) == 0) {
            *slot = idx;
            return b->op_cache[idx].fn;
        }
        if (b->op_cache[idx].key == 0) {
            *slot = idx;
            return NULL;
        }
    }
    *slot = home;
    return NULL;
}

static bool g_llvm_targets_initialized = false;

CMLLLVMBackend* cml_llvm_backend_init(void) {
    if (!g_llvm_targets_initialized) {
        LLVMInitializeNativeTarget();
        LLVMInitializeNativeAsmPrinter();
        LLVMInitializeNativeAsmParser();
        g_llvm_targets_initialized = true;
    }

    CMLLLVMBackend* b = cml_calloc(1, sizeof(CMLLLVMBackend));
    if (!b)
        return NULL;
    pthread_mutex_init(&b->lock, NULL);

    char* triple = LLVMGetDefaultTargetTriple();
    LLVMTargetRef target;
    char* err = NULL;
    if (LLVMGetTargetFromTriple(triple, &target, &err) != 0) {
        LOG_ERROR("LLVM: Failed to get target: %s", err ? err : "unknown");
        LLVMDisposeMessage(err);
        LLVMDisposeMessage(triple);
        cml_free(b);
        return NULL;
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
        cml_free(b);
        return NULL;
    }

    LLVMErrorRef jit_err = LLVMOrcCreateLLJIT(&b->jit, NULL);
    if (jit_err) {
        char* msg = LLVMGetErrorMessage(jit_err);
        LOG_ERROR("LLVM: Failed to create LLJIT: %s", msg);
        LLVMDisposeErrorMessage(msg);
        LLVMDisposeTargetMachine(b->tm);
        cml_free(b);
        return NULL;
    }

    b->initialized = true;
    LOG_DEBUG("LLVM JIT backend initialized (native CPU, persistent JIT)");
    return b;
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

typedef struct {
    LLVMValueRef i;
    LLVMValueRef start;
    LLVMBasicBlockRef body;
    LLVMBasicBlockRef exit;
    LLVMBasicBlockRef header;
} LoopInfo;

/**
 * Emit a counted loop over i in [start, end).
 * @param bld (LLVMBuilderRef)
 * @param ctx (LLVMContextRef)
 * @param fn (LLVMValueRef)
 * @param start (LLVMValueRef)
 * @param end (LLVMValueRef)
 * @param name (const char*)
 * @return (LoopInfo)
 */
static LoopInfo emit_loop(LLVMBuilderRef bld, LLVMContextRef ctx, LLVMValueRef fn,
                          LLVMValueRef start, LLVMValueRef end, const char* name) {
    LoopInfo info;
    LLVMTypeRef i64 = LLVMInt64TypeInContext(ctx);

    char h[64], body[64], ex[64];
    snprintf(h, sizeof(h), "%s.hdr", name);
    snprintf(body, sizeof(body), "%s.body", name);
    snprintf(ex, sizeof(ex), "%s.exit", name);

    info.header = LLVMAppendBasicBlockInContext(ctx, fn, h);
    info.body   = LLVMAppendBasicBlockInContext(ctx, fn, body);
    info.exit   = LLVMAppendBasicBlockInContext(ctx, fn, ex);
    info.start  = start;

    LLVMBuildBr(bld, info.header);

    LLVMPositionBuilderAtEnd(bld, info.header);
    info.i            = LLVMBuildPhi(bld, i64, "i");
    LLVMValueRef cond = LLVMBuildICmp(bld, LLVMIntULT, info.i, end, "cond");
    LLVMBuildCondBr(bld, cond, info.body, info.exit);

    LLVMPositionBuilderAtEnd(bld, info.body);
    return info;
}

/**
 * Close a counted loop: emit i++ and wire the header phi's incoming edges.
 * @param bld (LLVMBuilderRef)
 * @param info (LoopInfo*)
 * @param entry_bb (LLVMBasicBlockRef)
 * @return (void)
 */
static void close_loop(LLVMBuilderRef bld, LoopInfo* info, LLVMBasicBlockRef entry_bb) {
    LLVMTypeRef i64     = LLVMInt64TypeInContext(LLVMGetTypeContext(LLVMTypeOf(info->i)));
    LLVMValueRef one    = LLVMConstInt(i64, 1, 0);
    LLVMValueRef i_next = LLVMBuildAdd(bld, info->i, one, "i.next");
    LLVMBuildBr(bld, info->header);

    LLVMValueRef in_vals[]     = {info->start, i_next};
    LLVMBasicBlockRef in_bbs[] = {entry_bb, info->body};
    LLVMAddIncoming(info->i, in_vals, in_bbs, 2);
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

/**
 * Emit an input's element index at loop position i for a shape known at codegen time.
 * @param bld (LLVMBuilderRef)
 * @param ctx (LLVMContextRef)
 * @param i (LLVMValueRef)
 * @param in_n (int64_t)
 * @param out_n (int64_t)
 * @return (LLVMValueRef)
 */
static LLVMValueRef bcast_index(LLVMBuilderRef bld, LLVMContextRef ctx, LLVMValueRef i,
                                int64_t in_n, int64_t out_n) {
    LLVMTypeRef i64 = LLVMInt64TypeInContext(ctx);
    if (in_n == out_n || in_n <= 0)
        return i;
    if (in_n == 1)
        return LLVMConstInt(i64, 0, 0);
    return LLVMBuildURem(bld, i, LLVMConstInt(i64, (unsigned long long)in_n, 0), "bidx");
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

static LLVMModuleRef build_binary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                     int64_t out_numel, int64_t in0_numel, int64_t in1_numel,
                                     DType dt) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = elem_type(ctx, dt);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, ptr, i64, i64, i64, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 8, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 3);

    LLVMValueRef in0   = LLVMGetParam(fn, 0);
    LLVMValueRef in1   = LLVMGetParam(fn, 1);
    LLVMValueRef out   = LLVMGetParam(fn, 2);
    LLVMValueRef start = LLVMGetParam(fn, 6);
    LLVMValueRef end   = LLVMGetParam(fn, 7);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop = emit_loop(bld, ctx, fn, start, end, "elem");

    LLVMValueRef i0 = bcast_index(bld, ctx, loop.i, in0_numel, out_numel);
    LLVMValueRef i1 = bcast_index(bld, ctx, loop.i, in1_numel, out_numel);

    LLVMValueRef gep0 = LLVMBuildGEP2(bld, f32, in0, &i0, 1, "p0");
    LLVMValueRef gep1 = LLVMBuildGEP2(bld, f32, in1, &i1, 1, "p1");
    LLVMValueRef v0   = LLVMBuildLoad2(bld, f32, gep0, "v0");
    LLVMValueRef v1   = LLVMBuildLoad2(bld, f32, gep1, "v1");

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
            LLVMDisposeBuilder(bld);
            LLVMDisposeModule(mod);
            return NULL;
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
            LLVMDisposeBuilder(bld);
            LLVMDisposeModule(mod);
            return NULL;
        }

    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "pout");
    LLVMBuildStore(bld, result, gep_out);
    close_loop(bld, &loop, entry);

    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_unary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                    int64_t out_numel, int64_t in_numel, DType dt) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = elem_type(ctx, dt);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, i64, i64, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 6, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 2);

    LLVMValueRef in_p  = LLVMGetParam(fn, 0);
    LLVMValueRef out   = LLVMGetParam(fn, 1);
    LLVMValueRef start = LLVMGetParam(fn, 4);
    LLVMValueRef end   = LLVMGetParam(fn, 5);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop = emit_loop(bld, ctx, fn, start, end, "elem");

    LLVMValueRef idx    = bcast_index(bld, ctx, loop.i, in_numel, out_numel);
    LLVMValueRef gep_in = LLVMBuildGEP2(bld, f32, in_p, &idx, 1, "pin");
    LLVMValueRef val    = LLVMBuildLoad2(bld, f32, gep_in, "val");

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
            LLVMDisposeBuilder(bld);
            LLVMDisposeModule(mod);
            return NULL;
        }
        goto store_result;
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

    case UOP_ASIN: {
        LLVMValueRef f = extern_libm(mod, ctx, "asin", dt);
        LLVMTypeRef t  = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
        result         = LLVMBuildCall2(bld, t, f, (LLVMValueRef[]){val}, 1, "r");
        break;
    }

    case UOP_ACOS: {
        LLVMValueRef f = extern_libm(mod, ctx, "acos", dt);
        LLVMTypeRef t  = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
        result         = LLVMBuildCall2(bld, t, f, (LLVMValueRef[]){val}, 1, "r");
        break;
    }

    case UOP_ATAN: {
        LLVMValueRef f = extern_libm(mod, ctx, "atan", dt);
        LLVMTypeRef t  = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
        result         = LLVMBuildCall2(bld, t, f, (LLVMValueRef[]){val}, 1, "r");
        break;
    }

    case UOP_ERF: {
        LLVMValueRef f = extern_libm(mod, ctx, "erf", dt);
        LLVMTypeRef t  = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
        result         = LLVMBuildCall2(bld, t, f, (LLVMValueRef[]){val}, 1, "r");
        break;
    }
    case UOP_ERFC: {
        LLVMValueRef f = extern_libm(mod, ctx, "erfc", dt);
        LLVMTypeRef t  = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
        result         = LLVMBuildCall2(bld, t, f, (LLVMValueRef[]){val}, 1, "r");
        break;
    }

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

    case UOP_RELU6: {
        LLVMValueRef six = LLVMConstReal(f32, 6.0f);
        LLVMValueRef g0  = LLVMBuildFCmp(bld, LLVMRealOLT, val, zero_f, "l0");
        LLVMValueRef cl  = LLVMBuildSelect(bld, g0, zero_f, val, "cl");
        LLVMValueRef l6  = LLVMBuildFCmp(bld, LLVMRealOLT, cl, six, "l6");
        LLVMValueRef c6  = LLVMBuildSelect(bld, l6, cl, six, "c6");
        LLVMValueRef uno = LLVMBuildFCmp(bld, LLVMRealUNO, val, val, "isnan");
        result           = LLVMBuildSelect(bld, uno, val, c6, "r");
        break;
    }

    case UOP_SIGMOID: {
        LLVMValueRef neg   = LLVMBuildFNeg(bld, val, "nx");
        LLVMValueRef e     = call1(bld, f32, INTR1(mod, "llvm.exp", 8, f32), neg, "e");
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "d");
        result             = LLVMBuildFDiv(bld, one_f, denom, "r");
        break;
    }

    case UOP_TANH: {
        LLVMValueRef f = extern_libm(mod, ctx, "tanh", dt);
        LLVMTypeRef t  = LLVMFunctionType(f32, (LLVMTypeRef[]){f32}, 1, 0);
        result         = LLVMBuildCall2(bld, t, f, (LLVMValueRef[]){val}, 1, "r");
        break;
    }

    case UOP_SILU: {
        LLVMValueRef neg   = LLVMBuildFNeg(bld, val, "nx");
        LLVMValueRef e     = call1(bld, f32, INTR1(mod, "llvm.exp", 8, f32), neg, "e");
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "d");
        LLVMValueRef sig   = LLVMBuildFDiv(bld, one_f, denom, "sig");
        result             = LLVMBuildFMul(bld, val, sig, "r");
        break;
    }

    case UOP_QUICK_GELU: {
        LLVMValueRef c     = LLVMConstReal(f32, 1.702f);
        LLVMValueRef cx    = LLVMBuildFMul(bld, c, val, "cx");
        LLVMValueRef neg   = LLVMBuildFNeg(bld, cx, "ncx");
        LLVMValueRef e     = call1(bld, f32, INTR1(mod, "llvm.exp", 8, f32), neg, "e");
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "d");
        LLVMValueRef sig   = LLVMBuildFDiv(bld, one_f, denom, "sig");
        result             = LLVMBuildFMul(bld, val, sig, "r");
        break;
    }

    default:
        LLVMDisposeBuilder(bld);
        LLVMDisposeModule(mod);
        return NULL;
    }

store_result:;
    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "pout");
    LLVMBuildStore(bld, result, gep_out);
    close_loop(bld, &loop, entry);

    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

typedef struct {
    LLVMModuleRef mod;
    LLVMValueRef fn;
    LLVMValueRef in_p, out_p;
    LLVMTypeRef f32, ptr, i64, void_t;
} LLVMKernel;

/**
 * Start a new module with the standard `void(in, out, n)` kernel skeleton.
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @return (LLVMKernel)
 */
static LLVMKernel begin_unary_kernel(LLVMContextRef ctx, const char* fn_name) {
    LLVMKernel k;
    k.mod    = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    k.f32    = LLVMFloatTypeInContext(ctx);
    k.ptr    = LLVMPointerTypeInContext(ctx, 0);
    k.i64    = LLVMInt64TypeInContext(ctx);
    k.void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {k.ptr, k.ptr, k.i64};
    k.fn = LLVMAddFunction(k.mod, fn_name, LLVMFunctionType(k.void_t, params, 3, 0));
    add_noalias(ctx, k.fn, 2);

    k.in_p  = LLVMGetParam(k.fn, 0);
    k.out_p = LLVMGetParam(k.fn, 1);
    return k;
}

/**
 * Build a module computing a full-tensor MAX_REDUCE into out[0].
 * @param ctx (LLVMContextRef)
 * @param type (UOpType)
 * @param fn_name (const char*)
 * @param n_elems (int64_t)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef build_reduction(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                     int64_t n_elems) {
    LLVMKernel k       = begin_unary_kernel(ctx, fn_name);
    LLVMModuleRef mod  = k.mod;
    LLVMTypeRef f32    = k.f32;
    LLVMTypeRef ptr    = k.ptr;
    LLVMTypeRef i64    = k.i64;
    LLVMTypeRef void_t = k.void_t;
    LLVMValueRef fn    = k.fn;
    LLVMValueRef in_p  = k.in_p;
    LLVMValueRef out_p = k.out_p;
    (void)ptr;
    (void)void_t;
    LLVMValueRef n = LLVMConstInt(i64, (unsigned long long)n_elems, 0);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBasicBlockRef loop  = LLVMAppendBasicBlockInContext(ctx, fn, "loop");
    LLVMBasicBlockRef done  = LLVMAppendBasicBlockInContext(ctx, fn, "done");

    LLVMBuilderRef bld = LLVMCreateBuilderInContext(ctx);

    LLVMValueRef zero_i64 = LLVMConstInt(i64, 0, 0);
    LLVMValueRef one_i64  = LLVMConstInt(i64, 1, 0);

    LLVMValueRef init = LLVMConstReal(f32, -INFINITY);

    LLVMPositionBuilderAtEnd(bld, entry);
    LLVMBuildBr(bld, loop);

    LLVMPositionBuilderAtEnd(bld, loop);
    LLVMValueRef i   = LLVMBuildPhi(bld, i64, "i");
    LLVMValueRef acc = LLVMBuildPhi(bld, f32, "acc");

    LLVMValueRef gep = LLVMBuildGEP2(bld, f32, in_p, &i, 1, "p");
    LLVMValueRef val = LLVMBuildLoad2(bld, f32, gep, "v");

    (void)type;
    LLVMValueRef cmp     = LLVMBuildFCmp(bld, LLVMRealOGT, val, acc, "gt");
    LLVMValueRef m       = LLVMBuildSelect(bld, cmp, val, acc, "mx");
    LLVMValueRef uno     = LLVMBuildFCmp(bld, LLVMRealUNO, val, acc, "uno");
    LLVMValueRef nanprop = LLVMBuildFAdd(bld, val, acc, "nanprop");
    LLVMValueRef new_acc = LLVMBuildSelect(bld, uno, nanprop, m, "mxn");

    LLVMValueRef i_next = LLVMBuildAdd(bld, i, one_i64, "i.next");
    LLVMValueRef cond   = LLVMBuildICmp(bld, LLVMIntULT, i_next, n, "cond");
    LLVMBuildCondBr(bld, cond, loop, done);

    LLVMValueRef i_vals[]     = {zero_i64, i_next};
    LLVMBasicBlockRef i_bbs[] = {entry, loop};
    LLVMAddIncoming(i, i_vals, i_bbs, 2);
    LLVMValueRef acc_vals[] = {init, new_acc};
    LLVMAddIncoming(acc, acc_vals, i_bbs, 2);

    LLVMPositionBuilderAtEnd(bld, done);
    LLVMValueRef out_gep = LLVMBuildGEP2(bld, f32, out_p, &zero_i64, 1, "outp");
    LLVMBuildStore(bld, new_acc, out_gep);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_reduction_axis(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                          int64_t outer, int64_t inner, int64_t count) {
    LLVMKernel k       = begin_unary_kernel(ctx, fn_name);
    LLVMModuleRef mod  = k.mod;
    LLVMTypeRef f32    = k.f32;
    LLVMTypeRef ptr    = k.ptr;
    LLVMTypeRef i64    = k.i64;
    LLVMTypeRef void_t = k.void_t;
    LLVMValueRef fn    = k.fn;
    LLVMValueRef in_p  = k.in_p;
    LLVMValueRef out_p = k.out_p;
    (void)ptr;
    (void)void_t;

    LLVMValueRef c_nout   = LLVMConstInt(i64, (unsigned long long)(outer * inner), 0);
    LLVMValueRef c_inner  = LLVMConstInt(i64, (unsigned long long)inner, 0);
    LLVMValueRef c_count  = LLVMConstInt(i64, (unsigned long long)count, 0);
    LLVMValueRef c_cinner = LLVMConstInt(i64, (unsigned long long)(count * inner), 0);
    LLVMValueRef z        = LLVMConstInt(i64, 0, 0);
    LLVMValueRef one      = LLVMConstInt(i64, 1, 0);
    LLVMValueRef init     = LLVMConstReal(f32, -INFINITY);
    (void)type;

    LLVMBasicBlockRef entry  = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBasicBlockRef p_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "p.hdr");
    LLVMBasicBlockRef p_body = LLVMAppendBasicBlockInContext(ctx, fn, "p.body");
    LLVMBasicBlockRef r_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "r.hdr");
    LLVMBasicBlockRef r_body = LLVMAppendBasicBlockInContext(ctx, fn, "r.body");
    LLVMBasicBlockRef r_done = LLVMAppendBasicBlockInContext(ctx, fn, "r.done");
    LLVMBasicBlockRef p_exit = LLVMAppendBasicBlockInContext(ctx, fn, "p.exit");

    LLVMBuilderRef bld = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);
    LLVMBuildBr(bld, p_hdr);

    LLVMPositionBuilderAtEnd(bld, p_hdr);
    LLVMValueRef p = LLVMBuildPhi(bld, i64, "p");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, p, c_nout, "pc"), p_body, p_exit);

    LLVMPositionBuilderAtEnd(bld, p_body);
    LLVMValueRef base =
        LLVMBuildAdd(bld, LLVMBuildMul(bld, LLVMBuildUDiv(bld, p, c_inner, "pd"), c_cinner, "b0"),
                     LLVMBuildURem(bld, p, c_inner, "pm"), "base");
    LLVMBuildBr(bld, r_hdr);

    LLVMPositionBuilderAtEnd(bld, r_hdr);
    LLVMValueRef r   = LLVMBuildPhi(bld, i64, "r");
    LLVMValueRef acc = LLVMBuildPhi(bld, f32, "acc");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, r, c_count, "rc"), r_body, r_done);

    LLVMPositionBuilderAtEnd(bld, r_body);
    LLVMValueRef idx = LLVMBuildAdd(bld, base, LLVMBuildMul(bld, r, c_inner, "ri"), "idx");
    LLVMValueRef v   = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, in_p, &idx, 1, "gp"), "v");
    LLVMValueRef c   = LLVMBuildFCmp(bld, LLVMRealOGT, v, acc, "gt");
    LLVMValueRef m   = LLVMBuildSelect(bld, c, v, acc, "mx");
    LLVMValueRef uno = LLVMBuildFCmp(bld, LLVMRealUNO, v, acc, "uno");
    LLVMValueRef nanprop = LLVMBuildFAdd(bld, v, acc, "nanprop");
    LLVMValueRef nacc    = LLVMBuildSelect(bld, uno, nanprop, m, "mxn");
    LLVMValueRef rnext   = LLVMBuildAdd(bld, r, one, "rn");
    LLVMBuildBr(bld, r_hdr);

    LLVMValueRef r_in[]    = {z, rnext};
    LLVMBasicBlockRef rb[] = {p_body, r_body};
    LLVMAddIncoming(r, r_in, rb, 2);
    LLVMValueRef acc_in[] = {init, nacc};
    LLVMAddIncoming(acc, acc_in, rb, 2);

    LLVMPositionBuilderAtEnd(bld, r_done);
    LLVMBuildStore(bld, acc, LLVMBuildGEP2(bld, f32, out_p, &p, 1, "op"));
    LLVMValueRef pnext = LLVMBuildAdd(bld, p, one, "pn");
    LLVMBuildBr(bld, p_hdr);

    LLVMValueRef p_in[]    = {z, pnext};
    LLVMBasicBlockRef pb[] = {entry, r_done};
    LLVMAddIncoming(p, p_in, pb, 2);

    LLVMPositionBuilderAtEnd(bld, p_exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_fill_op(LLVMContextRef ctx, const char* fn_name) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, i64, f32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 3, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 1);

    LLVMValueRef out   = LLVMGetParam(fn, 0);
    LLVMValueRef out_n = LLVMGetParam(fn, 1);
    LLVMValueRef fval  = LLVMGetParam(fn, 2);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop    = emit_loop(bld, ctx, fn, LLVMConstInt(i64, 0, 0), out_n, "fill");
    LLVMValueRef gep = LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "p");
    LLVMBuildStore(bld, fval, gep);
    close_loop(bld, &loop, entry);

    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_where_op(LLVMContextRef ctx, const char* fn_name, int64_t out_numel,
                                    int64_t cond_numel, int64_t a_numel, int64_t b_numel) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, ptr, ptr, i64, i64, i64, i64, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 10, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 4);

    LLVMValueRef cond_p = LLVMGetParam(fn, 0);
    LLVMValueRef a_p    = LLVMGetParam(fn, 1);
    LLVMValueRef b_p    = LLVMGetParam(fn, 2);
    LLVMValueRef out    = LLVMGetParam(fn, 3);
    LLVMValueRef start  = LLVMGetParam(fn, 8);
    LLVMValueRef end    = LLVMGetParam(fn, 9);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop = emit_loop(bld, ctx, fn, start, end, "where");

    LLVMValueRef zf = LLVMConstReal(f32, 0.0);

    LLVMValueRef ic = bcast_index(bld, ctx, loop.i, cond_numel, out_numel);
    LLVMValueRef ia = bcast_index(bld, ctx, loop.i, a_numel, out_numel);
    LLVMValueRef ib = bcast_index(bld, ctx, loop.i, b_numel, out_numel);

    LLVMValueRef vc = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, cond_p, &ic, 1, "pc"), "vc");
    LLVMValueRef va = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, a_p, &ia, 1, "pa"), "va");
    LLVMValueRef vb = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, b_p, &ib, 1, "pb"), "vb");

    LLVMValueRef is_true = LLVMBuildFCmp(bld, LLVMRealUNE, vc, zf, "it");
    LLVMValueRef result  = LLVMBuildSelect(bld, is_true, va, vb, "r");

    LLVMBuildStore(bld, result, LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "pout"));
    close_loop(bld, &loop, entry);

    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_gather_op(LLVMContextRef ctx, const char* fn_name, int64_t n_rows,
                                     int64_t n_cols) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, ptr, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 5, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 3);

    LLVMValueRef input   = LLVMGetParam(fn, 0);
    LLVMValueRef indices = LLVMGetParam(fn, 1);
    LLVMValueRef out     = LLVMGetParam(fn, 2);
    LLVMValueRef N       = LLVMConstInt(i64, (unsigned long long)n_rows, 0);
    LLVMValueRef C       = LLVMConstInt(i64, (unsigned long long)n_cols, 0);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop = emit_loop(bld, ctx, fn, LLVMConstInt(i64, 0, 0), N, "gather");

    LLVMValueRef idx_f =
        LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, indices, &loop.i, 1, "pidx"), "idxf");
    LLVMValueRef idx    = LLVMBuildFPToSI(bld, idx_f, i64, "idx");
    LLVMValueRef offset = LLVMBuildAdd(bld, LLVMBuildMul(bld, loop.i, C, "row"), idx, "off");
    LLVMValueRef val =
        LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, input, &offset, 1, "pin"), "v");
    LLVMBuildStore(bld, val, LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "pout"));

    close_loop(bld, &loop, entry);
    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_permute_2d(LLVMContextRef ctx, const char* fn_name, int64_t rows,
                                      int64_t cols) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 4, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 2);

    LLVMValueRef in_p = LLVMGetParam(fn, 0);
    LLVMValueRef out  = LLVMGetParam(fn, 1);
    LLVMValueRef M    = LLVMConstInt(i64, (unsigned long long)rows, 0);
    LLVMValueRef N    = LLVMConstInt(i64, (unsigned long long)cols, 0);

    LLVMBuilderRef bld = LLVMCreateBuilderInContext(ctx);

    LLVMBasicBlockRef entry  = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBasicBlockRef i_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "i.hdr");
    LLVMBasicBlockRef j_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "j.hdr");
    LLVMBasicBlockRef j_body = LLVMAppendBasicBlockInContext(ctx, fn, "j.body");
    LLVMBasicBlockRef j_exit = LLVMAppendBasicBlockInContext(ctx, fn, "j.exit");
    LLVMBasicBlockRef i_exit = LLVMAppendBasicBlockInContext(ctx, fn, "i.exit");

    LLVMValueRef zero = LLVMConstInt(i64, 0, 0);
    LLVMValueRef one  = LLVMConstInt(i64, 1, 0);

    LLVMPositionBuilderAtEnd(bld, entry);
    LLVMBuildBr(bld, i_hdr);

    LLVMPositionBuilderAtEnd(bld, i_hdr);
    LLVMValueRef iv = LLVMBuildPhi(bld, i64, "i");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, iv, M, "ic"), j_hdr, i_exit);

    LLVMPositionBuilderAtEnd(bld, j_hdr);
    LLVMValueRef jv = LLVMBuildPhi(bld, i64, "j");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, jv, N, "jc"), j_body, j_exit);

    LLVMPositionBuilderAtEnd(bld, j_body);
    LLVMValueRef in_off  = LLVMBuildAdd(bld, LLVMBuildMul(bld, iv, N, "iN"), jv, "io");
    LLVMValueRef out_off = LLVMBuildAdd(bld, LLVMBuildMul(bld, jv, M, "jM"), iv, "oo");
    LLVMValueRef vv =
        LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, in_p, &in_off, 1, "pin"), "v");
    LLVMBuildStore(bld, vv, LLVMBuildGEP2(bld, f32, out, &out_off, 1, "pout"));
    LLVMValueRef jn = LLVMBuildAdd(bld, jv, one, "j.next");
    LLVMBuildBr(bld, j_hdr);

    LLVMPositionBuilderAtEnd(bld, j_exit);
    LLVMValueRef in2 = LLVMBuildAdd(bld, iv, one, "i.next");
    LLVMBuildBr(bld, i_hdr);

    LLVMPositionBuilderAtEnd(bld, i_exit);
    LLVMBuildRetVoid(bld);

    LLVMValueRef jv_in[]   = {zero, jn};
    LLVMBasicBlockRef jb[] = {i_hdr, j_body};
    LLVMAddIncoming(jv, jv_in, jb, 2);
    LLVMValueRef iv_in[]   = {zero, in2};
    LLVMBasicBlockRef ib[] = {entry, j_exit};
    LLVMAddIncoming(iv, iv_in, ib, 2);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_expand_op(LLVMContextRef ctx, const char* fn_name, int64_t out_numel,
                                     int64_t in_numel) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 4, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 2);

    LLVMValueRef in_p  = LLVMGetParam(fn, 0);
    LLVMValueRef out   = LLVMGetParam(fn, 1);
    LLVMValueRef out_n = LLVMConstInt(i64, (unsigned long long)out_numel, 0);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop    = emit_loop(bld, ctx, fn, LLVMConstInt(i64, 0, 0), out_n, "expand");
    LLVMValueRef idx = bcast_index(bld, ctx, loop.i, in_numel, out_numel);
    LLVMValueRef v   = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, in_p, &idx, 1, "pin"), "v");
    LLVMBuildStore(bld, v, LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "pout"));
    close_loop(bld, &loop, entry);

    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef build_reshape_op(LLVMContextRef ctx, const char* fn_name, int64_t n_elems) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 3, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 2);

    LLVMValueRef in_p = LLVMGetParam(fn, 0);
    LLVMValueRef out  = LLVMGetParam(fn, 1);
    LLVMValueRef n    = LLVMConstInt(i64, (unsigned long long)n_elems, 0);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LoopInfo loop = emit_loop(bld, ctx, fn, LLVMConstInt(i64, 0, 0), n, "copy");
    LLVMValueRef v =
        LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, in_p, &loop.i, 1, "pin"), "v");
    LLVMBuildStore(bld, v, LLVMBuildGEP2(bld, f32, out, &loop.i, 1, "pout"));
    close_loop(bld, &loop, entry);

    LLVMPositionBuilderAtEnd(bld, loop.exit);
    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return mod;
}

/**
 * Build C = A * B in i-k-j order so the inner loop walks rows of B and C contiguously (and
 * vectorizes); each C element still sums its products for k = 0..K-1 in order from 0.
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @param dim_m (int64_t)
 * @param dim_n (int64_t)
 * @param dim_k (int64_t)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef build_matmul_kernel(LLVMContextRef ctx, const char* fn_name, int64_t dim_m,
                                         int64_t dim_n, int64_t dim_k) {
    LLVMModuleRef mod  = LLVMModuleCreateWithNameInContext(fn_name, ctx);
    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef ptr    = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef i64    = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr, ptr, ptr, i64, i64, i64};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 6, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    add_noalias(ctx, fn, 3);

    LLVMValueRef A = LLVMGetParam(fn, 0);
    LLVMValueRef B = LLVMGetParam(fn, 1);
    LLVMValueRef C = LLVMGetParam(fn, 2);
    LLVMValueRef M = LLVMConstInt(i64, (unsigned long long)dim_m, 0);
    LLVMValueRef N = LLVMConstInt(i64, (unsigned long long)dim_n, 0);
    LLVMValueRef K = LLVMConstInt(i64, (unsigned long long)dim_k, 0);

    LLVMBuilderRef bld = LLVMCreateBuilderInContext(ctx);

    LLVMBasicBlockRef entry  = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBasicBlockRef m_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "m.hdr");
    LLVMBasicBlockRef z_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "z.hdr");
    LLVMBasicBlockRef z_body = LLVMAppendBasicBlockInContext(ctx, fn, "z.body");
    LLVMBasicBlockRef z_exit = LLVMAppendBasicBlockInContext(ctx, fn, "z.exit");
    LLVMBasicBlockRef k_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "k.hdr");
    LLVMBasicBlockRef k_body = LLVMAppendBasicBlockInContext(ctx, fn, "k.body");
    LLVMBasicBlockRef n_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "n.hdr");
    LLVMBasicBlockRef n_body = LLVMAppendBasicBlockInContext(ctx, fn, "n.body");
    LLVMBasicBlockRef n_exit = LLVMAppendBasicBlockInContext(ctx, fn, "n.exit");
    LLVMBasicBlockRef k_exit = LLVMAppendBasicBlockInContext(ctx, fn, "k.exit");
    LLVMBasicBlockRef m_exit = LLVMAppendBasicBlockInContext(ctx, fn, "m.exit");

    LLVMValueRef z64 = LLVMConstInt(i64, 0, 0);
    LLVMValueRef o64 = LLVMConstInt(i64, 1, 0);
    LLVMValueRef zf  = LLVMConstReal(f32, 0.0);

    LLVMPositionBuilderAtEnd(bld, entry);
    LLVMBuildBr(bld, m_hdr);

    LLVMPositionBuilderAtEnd(bld, m_hdr);
    LLVMValueRef mi = LLVMBuildPhi(bld, i64, "m");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, mi, M, "mc"), z_hdr, m_exit);

    LLVMPositionBuilderAtEnd(bld, z_hdr);
    LLVMValueRef zi = LLVMBuildPhi(bld, i64, "z");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, zi, N, "zc"), z_body, z_exit);

    LLVMPositionBuilderAtEnd(bld, z_body);
    LLVMValueRef mNz = LLVMBuildAdd(bld, LLVMBuildMul(bld, mi, N, "mN0"), zi, "mNz");
    LLVMBuildStore(bld, zf, LLVMBuildGEP2(bld, f32, C, &mNz, 1, "Cz"));
    LLVMValueRef zn = LLVMBuildAdd(bld, zi, o64, "z.next");
    LLVMBuildBr(bld, z_hdr);

    LLVMPositionBuilderAtEnd(bld, z_exit);
    LLVMBuildBr(bld, k_hdr);

    LLVMPositionBuilderAtEnd(bld, k_hdr);
    LLVMValueRef ki = LLVMBuildPhi(bld, i64, "k");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, ki, K, "kc"), k_body, k_exit);

    LLVMPositionBuilderAtEnd(bld, k_body);
    LLVMValueRef mK = LLVMBuildAdd(bld, LLVMBuildMul(bld, mi, K, "mK"), ki, "mKk");
    LLVMValueRef av = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, A, &mK, 1, "Ap"), "av");
    LLVMBuildBr(bld, n_hdr);

    LLVMPositionBuilderAtEnd(bld, n_hdr);
    LLVMValueRef ni = LLVMBuildPhi(bld, i64, "n");
    LLVMBuildCondBr(bld, LLVMBuildICmp(bld, LLVMIntULT, ni, N, "nc"), n_body, n_exit);

    LLVMPositionBuilderAtEnd(bld, n_body);
    LLVMValueRef kN  = LLVMBuildAdd(bld, LLVMBuildMul(bld, ki, N, "kN"), ni, "kNn");
    LLVMValueRef bv  = LLVMBuildLoad2(bld, f32, LLVMBuildGEP2(bld, f32, B, &kN, 1, "Bp"), "bv");
    LLVMValueRef mN  = LLVMBuildAdd(bld, LLVMBuildMul(bld, mi, N, "mN"), ni, "mNn");
    LLVMValueRef cp  = LLVMBuildGEP2(bld, f32, C, &mN, 1, "Cp");
    LLVMValueRef acc = LLVMBuildLoad2(bld, f32, cp, "acc");
    LLVMBuildStore(bld, LLVMBuildFAdd(bld, acc, LLVMBuildFMul(bld, av, bv, "p"), "na"), cp);
    LLVMValueRef nn = LLVMBuildAdd(bld, ni, o64, "n.next");
    LLVMBuildBr(bld, n_hdr);

    LLVMPositionBuilderAtEnd(bld, n_exit);
    LLVMValueRef kn = LLVMBuildAdd(bld, ki, o64, "k.next");
    LLVMBuildBr(bld, k_hdr);

    LLVMPositionBuilderAtEnd(bld, k_exit);
    LLVMValueRef mn2 = LLVMBuildAdd(bld, mi, o64, "m.next");
    LLVMBuildBr(bld, m_hdr);

    LLVMPositionBuilderAtEnd(bld, m_exit);
    LLVMBuildRetVoid(bld);

    LLVMValueRef mv[]      = {z64, mn2};
    LLVMBasicBlockRef mb[] = {entry, k_exit};
    LLVMAddIncoming(mi, mv, mb, 2);
    LLVMValueRef zv[]      = {z64, zn};
    LLVMBasicBlockRef zb[] = {m_hdr, z_body};
    LLVMAddIncoming(zi, zv, zb, 2);
    LLVMValueRef kv[]      = {z64, kn};
    LLVMBasicBlockRef kb[] = {z_exit, n_exit};
    LLVMAddIncoming(ki, kv, kb, 2);
    LLVMValueRef nv[]      = {z64, nn};
    LLVMBasicBlockRef nb[] = {k_body, n_body};
    LLVMAddIncoming(ni, nv, nb, 2);

    LLVMDisposeBuilder(bld);
    return mod;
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
 * Verify and O3-optimize a module, add it to the JIT, and resolve `fn_name` to
 * a callable function pointer (NULL on any failure, disposing the module).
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
    case UOP_RELU6:
    case UOP_SILU:
    case UOP_QUICK_GELU:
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
 * True for the reductions the JIT builds; SUM/MEAN run on the shared pairwise kernel instead.
 * @param t (UOpType)
 * @return (bool)
 */
static bool is_reduction(UOpType t) { return t == UOP_MAX_REDUCE; }

#define JIT_PARALLEL_MIN_ELEMS (1 << 16)

typedef struct {
    void (*fn)(const float*, const float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t);
    const float* a;
    const float* b;
    float* out;
    int64_t n, na, nb;
} JBTaskCtx;

/**
 * Threadpool worker: run a binary kernel over the [start, end) slice.
 * @param d (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void jb_task(void* d, size_t start, size_t end) {
    JBTaskCtx* t = (JBTaskCtx*)d;
    t->fn(t->a, t->b, t->out, t->n, t->na, t->nb, (int64_t)start, (int64_t)end);
}

/**
 * Dispatch a binary JIT kernel, parallelizing over elements past a threshold.
 * @param fnv (void*)
 * @param a (float*)
 * @param b (float*)
 * @param out (float*)
 * @param n (int64_t)
 * @param na (int64_t)
 * @param nb (int64_t)
 * @return (void)
 */
static void jb_run(void* fnv, float* a, float* b, float* out, int64_t n, int64_t na, int64_t nb) {
    if (n >= JIT_PARALLEL_MIN_ELEMS) {
        JBTaskCtx ctx = {(void (*)(const float*, const float*, float*, int64_t, int64_t, int64_t,
                                   int64_t, int64_t))fnv,
                         a,
                         b,
                         out,
                         n,
                         na,
                         nb};
        threadpool_parallel_for(threadpool_get_global(), jb_task, &ctx, (size_t)n);
        return;
    }
    ((void (*)(const float*, const float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t))(
        void*)fnv)(a, b, out, n, na, nb, 0, n);
}

typedef struct {
    void (*fn)(const float*, float*, int64_t, int64_t, int64_t, int64_t);
    const float* a;
    float* out;
    int64_t n, na;
} JUTaskCtx;

/**
 * Threadpool worker: run a unary kernel over the [start, end) slice.
 * @param d (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void ju_task(void* d, size_t start, size_t end) {
    JUTaskCtx* t = (JUTaskCtx*)d;
    t->fn(t->a, t->out, t->n, t->na, (int64_t)start, (int64_t)end);
}

/**
 * Dispatch a unary JIT kernel, parallelizing over elements past a threshold.
 * @param fnv (void*)
 * @param a (float*)
 * @param out (float*)
 * @param n (int64_t)
 * @param na (int64_t)
 * @return (void)
 */
static void ju_run(void* fnv, float* a, float* out, int64_t n, int64_t na) {
    if (n >= JIT_PARALLEL_MIN_ELEMS) {
        JUTaskCtx ctx = {(void (*)(const float*, float*, int64_t, int64_t, int64_t, int64_t))fnv, a,
                         out, n, na};
        threadpool_parallel_for(threadpool_get_global(), ju_task, &ctx, (size_t)n);
        return;
    }
    ((void (*)(const float*, float*, int64_t, int64_t, int64_t, int64_t))(void*)fnv)(a, out, n, na,
                                                                                     0, n);
}

typedef struct {
    void (*fn)(float*, int64_t, float);
    float* out;
    int64_t n;
    float v;
} JVTaskCtx;

/**
 * Threadpool worker: run a scalar-valued kernel over the [start, end) slice.
 * @param d (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void jv_task(void* d, size_t start, size_t end) {
    JVTaskCtx* t = (JVTaskCtx*)d;
    t->fn(t->out + start, (int64_t)(end - start), t->v);
}

/**
 * Dispatch a scalar-valued JIT kernel, parallelizing over elements past a threshold.
 * @param fnv (void*)
 * @param out (float*)
 * @param n (int64_t)
 * @param v (float)
 * @return (void)
 */
static void jv_run(void* fnv, float* out, int64_t n, float v) {
    if (n >= JIT_PARALLEL_MIN_ELEMS) {
        JVTaskCtx ctx = {*(void (**)(float*, int64_t, float))&fnv, out, n, v};
        threadpool_parallel_for(threadpool_get_global(), jv_task, &ctx, (size_t)n);
        return;
    }
    ((void (*)(float*, int64_t, float))(void*)fnv)(out, n, v);
}

typedef struct {
    void (*fn)(const float*, const float*, const float*, float*, int64_t, int64_t, int64_t, int64_t,
               int64_t, int64_t);
    const float* c;
    const float* a;
    const float* b;
    float* out;
    int64_t n, nc, na, nb;
} JWTaskCtx;

/**
 * Threadpool worker: run a where/select kernel over the [start, end) slice.
 * @param d (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void jw_task(void* d, size_t start, size_t end) {
    JWTaskCtx* t = (JWTaskCtx*)d;
    t->fn(t->c, t->a, t->b, t->out, t->n, t->nc, t->na, t->nb, (int64_t)start, (int64_t)end);
}

/**
 * Dispatch a where/select JIT kernel, parallelizing over elements past a threshold.
 * @param fnv (void*)
 * @param cond (float*)
 * @param a (float*)
 * @param b (float*)
 * @param out (float*)
 * @param n (int64_t)
 * @param nc (int64_t)
 * @param na (int64_t)
 * @param nb (int64_t)
 * @return (void)
 */
static void jw_run(void* fnv, float* cond, float* a, float* b, float* out, int64_t n, int64_t nc,
                   int64_t na, int64_t nb) {
    if (n >= JIT_PARALLEL_MIN_ELEMS) {
        JWTaskCtx ctx = {(void (*)(const float*, const float*, const float*, float*, int64_t,
                                   int64_t, int64_t, int64_t, int64_t, int64_t))fnv,
                         cond,
                         a,
                         b,
                         out,
                         n,
                         nc,
                         na,
                         nb};
        threadpool_parallel_for(threadpool_get_global(), jw_task, &ctx, (size_t)n);
        return;
    }
    ((void (*)(const float*, const float*, const float*, float*, int64_t, int64_t, int64_t, int64_t,
               int64_t, int64_t))(void*)fnv)(cond, a, b, out, n, nc, na, nb, 0, n);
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

    if (type == UOP_CONV2D || type == UOP_STRIDE || type == UOP_SLICE ||
        cml_ir_node_host_fused(node))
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

    if (type == UOP_FUSED_ELEMENTWISE)
        return JIT_UNHANDLED;

    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;

    if (is_binary_op(type)) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            return JIT_UNHANDLED;
        s0 = (int64_t)out->numel;
        s1 = (int64_t)node->inputs[0]->numel;
        s2 = (int64_t)node->inputs[1]->numel;
    } else if (is_unary_op(type)) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        s0 = (int64_t)out->numel;
        s1 = (int64_t)node->inputs[0]->numel;
    } else if (is_reduction(type)) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        Tensor* inp   = node->inputs[0];
        int64_t outer = 1, inner = 1, count = (int64_t)inp->numel;
        ReduceParams* rp = (ReduceParams*)node->params;
        if (rp && rp->num_dims == 1 && inp->ndim >= 1) {
            int rdim = rp->dims[0];
            if (rdim < 0)
                rdim += inp->ndim;
            if (rdim >= 0 && rdim < inp->ndim) {
                count = (int64_t)inp->shape[rdim];
                inner = 1;
                for (int d = rdim + 1; d < inp->ndim; d++)
                    inner *= (int64_t)inp->shape[d];
                outer = 1;
                for (int d = 0; d < rdim; d++)
                    outer *= (int64_t)inp->shape[d];
            }
        }
        if ((int64_t)out->numel != outer * inner || count <= 0 || inp->numel == 0)
            return JIT_UNHANDLED;
        s0 = (int64_t)inp->numel;
        s1 = outer;
        s2 = inner;
        s3 = count;
    } else if (type == UOP_MATMUL) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            return JIT_UNHANDLED;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim < 2 || b->ndim < 2 || a->shape[a->ndim - 1] != b->shape[b->ndim - 2])
            return JIT_UNHANDLED;
        s0 = (int64_t)a->shape[a->ndim - 2];
        s1 = (int64_t)b->shape[b->ndim - 1];
        s2 = (int64_t)a->shape[a->ndim - 1];
    } else if (type == UOP_FILL) {
        s0 = 0;
    } else if (type == UOP_WHERE) {
        if (node->num_inputs < 3 || !node->inputs[0]->data || !node->inputs[1]->data ||
            !node->inputs[2]->data)
            return JIT_UNHANDLED;
        s0 = (int64_t)out->numel;
        s1 = (int64_t)node->inputs[0]->numel;
        s2 = (int64_t)node->inputs[1]->numel;
        s3 = (int64_t)node->inputs[2]->numel;
    } else if (type == UOP_GATHER) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            return JIT_UNHANDLED;
        Tensor* inp      = node->inputs[0];
        Tensor* idx      = node->inputs[1];
        GatherParams* gp = (GatherParams*)node->params;
        int dim          = gp ? gp->dim : -1;
        if (dim < 0)
            dim += inp->ndim;
        if (inp->ndim != 2 || idx->ndim != 1 || dim != inp->ndim - 1 ||
            out->numel != (size_t)inp->shape[0] || idx->numel != (size_t)inp->shape[0])
            return JIT_UNHANDLED;
        const float* _ix = (const float*)idx->data;
        for (size_t _k = 0; _k < idx->numel; _k++) {
            float _v = _ix[_k];
            if (!(_v >= 0.0f && _v < (float)inp->shape[1]) || _v != (float)(int64_t)_v)
                return JIT_UNHANDLED;
        }
        s0 = (int64_t)out->numel;
        s1 = (int64_t)inp->shape[inp->ndim - 1];
    } else if (type == UOP_PERMUTE) {
        PermuteParams* _pp = (PermuteParams*)node->params;
        if (node->num_inputs < 1 || !node->inputs[0]->data || node->inputs[0]->ndim != 2 || !_pp ||
            !_pp->perm || _pp->num_dims != 2 || _pp->perm[0] != 1 || _pp->perm[1] != 0)
            return JIT_UNHANDLED;
        s0 = (int64_t)node->inputs[0]->shape[0];
        s1 = (int64_t)node->inputs[0]->shape[1];
    } else if (type == UOP_RESHAPE || type == UOP_EXPAND) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        s0 = (int64_t)out->numel;
        s1 = (int64_t)node->inputs[0]->numel;
    } else {
        LOG_DEBUG("LLVM: Unsupported op %d, CPU fallback", type);
        return JIT_UNHANDLED;
    }

    uint64_t key    = shape_key(type, s0, s1, s2, s3) ^ ((uint64_t)edt * 0x9E3779B97F4A7C15ULL);
    int64_t dims[5] = {((int64_t)type << 8) | (int64_t)edt | (out->numel == 1 ? 1LL << 40 : 0), s0,
                       s1, s2, s3};
    unsigned slot   = 0;
    pthread_mutex_lock(&backend->lock);
    kernel_fn_t fn = cache_lookup(backend, key, dims, &slot);

    if (!fn) {
        char fn_name[64];
        snprintf(fn_name, sizeof(fn_name), "cml_k%d", backend->kernel_count++);

        LLVMOrcThreadSafeContextRef tsc = NULL;
        LLVMContextRef kern_ctx         = open_kernel_ctx(&tsc);
        if (!kern_ctx) {
            pthread_mutex_unlock(&backend->lock);
            return JIT_UNHANDLED;
        }

        LLVMModuleRef mod = NULL;

        if (is_binary_op(type)) {
            mod = build_binary_op(kern_ctx, type, fn_name, s0, s1, s2, edt);
        } else if (is_unary_op(type)) {
            mod = build_unary_op(kern_ctx, type, fn_name, s0, s1, edt);
        } else if (is_reduction(type)) {
            if (out->numel == 1)
                mod = build_reduction(kern_ctx, type, fn_name, s0);
            else
                mod = build_reduction_axis(kern_ctx, type, fn_name, s1, s2, s3);
        } else if (type == UOP_MATMUL) {
            mod = build_matmul_kernel(kern_ctx, fn_name, s0, s1, s2);
        } else if (type == UOP_FILL) {
            mod = build_fill_op(kern_ctx, fn_name);
        } else if (type == UOP_WHERE) {
            mod = build_where_op(kern_ctx, fn_name, s0, s1, s2, s3);
        } else if (type == UOP_GATHER) {
            mod = build_gather_op(kern_ctx, fn_name, s0, s1);
        } else if (type == UOP_PERMUTE) {
            mod = build_permute_2d(kern_ctx, fn_name, s0, s1);
        } else if (type == UOP_RESHAPE) {
            mod = build_reshape_op(kern_ctx, fn_name, s0);
        } else if (type == UOP_EXPAND) {
            mod = build_expand_op(kern_ctx, fn_name, s0, s1);
        }

        if (!mod) {
            dispose_kernel_ctx(kern_ctx, tsc);
            pthread_mutex_unlock(&backend->lock);
            return JIT_UNHANDLED;
        }

        fn = compile_and_lookup(backend, mod, tsc, fn_name);
        if (!fn) {
            pthread_mutex_unlock(&backend->lock);
            return JIT_UNHANDLED;
        }

        backend->op_cache[slot].key = key;
        memcpy(backend->op_cache[slot].dims, dims, sizeof(dims));
        backend->op_cache[slot].fn = fn;
        LOG_DEBUG(
            "LLVM: Compiled shape-specialized kernel op=%d shape=[%lld,%lld,%lld,%lld] ('%s')",
            type, (long long)s0, (long long)s1, (long long)s2, (long long)s3, fn_name);
    }
    pthread_mutex_unlock(&backend->lock);

    if (is_binary_op(type)) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            return JIT_UNHANDLED;
        jb_run((void*)fn, (float*)node->inputs[0]->data, (float*)node->inputs[1]->data,
               (float*)out->data, (int64_t)out->numel, (int64_t)node->inputs[0]->numel,
               (int64_t)node->inputs[1]->numel);
    } else if (is_unary_op(type)) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        ju_run((void*)fn, (float*)node->inputs[0]->data, (float*)out->data, (int64_t)out->numel,
               (int64_t)node->inputs[0]->numel);
    } else if (is_reduction(type)) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        typedef void (*rfn_t)(float*, float*, int64_t);
        ((rfn_t)(void*)fn)((float*)node->inputs[0]->data, (float*)out->data,
                           (int64_t)node->inputs[0]->numel);
    } else if (type == UOP_MATMUL) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            return JIT_UNHANDLED;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim < 2 || b->ndim < 2)
            return JIT_UNHANDLED;
        size_t mn = (size_t)a->shape[a->ndim - 2] * (size_t)b->shape[b->ndim - 1];
        if (out->numel != mn)
            return JIT_UNHANDLED;
        typedef void (*mfn_t)(float*, float*, float*, int64_t, int64_t, int64_t);
        ((mfn_t)(void*)fn)((float*)a->data, (float*)b->data, (float*)out->data,
                           (int64_t)a->shape[a->ndim - 2], (int64_t)b->shape[b->ndim - 1],
                           (int64_t)a->shape[a->ndim - 1]);
    } else if (type == UOP_FILL) {
        FillParams* p = (FillParams*)node->params;
        float fv      = p ? p->value : 0.0f;
        jv_run((void*)fn, (float*)out->data, (int64_t)out->numel, fv);
    } else if (type == UOP_WHERE) {
        if (node->num_inputs < 3 || !node->inputs[0]->data || !node->inputs[1]->data ||
            !node->inputs[2]->data)
            return JIT_UNHANDLED;
        jw_run((void*)fn, (float*)node->inputs[0]->data, (float*)node->inputs[1]->data,
               (float*)node->inputs[2]->data, (float*)out->data, (int64_t)out->numel,
               (int64_t)node->inputs[0]->numel, (int64_t)node->inputs[1]->numel,
               (int64_t)node->inputs[2]->numel);
    } else if (type == UOP_GATHER) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            return JIT_UNHANDLED;
        Tensor* inp = node->inputs[0];
        if (inp->ndim < 2)
            return JIT_UNHANDLED;
        typedef void (*gfn_t)(float*, float*, float*, int64_t, int64_t);
        ((gfn_t)(void*)fn)((float*)inp->data, (float*)node->inputs[1]->data, (float*)out->data,
                           (int64_t)out->numel, (int64_t)inp->shape[inp->ndim - 1]);
    } else if (type == UOP_PERMUTE) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        Tensor* inp = node->inputs[0];
        typedef void (*pfn_t)(float*, float*, int64_t, int64_t);
        ((pfn_t)(void*)fn)((float*)inp->data, (float*)out->data, (int64_t)inp->shape[0],
                           (int64_t)inp->shape[1]);
    } else if (type == UOP_RESHAPE || type == UOP_EXPAND) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            return JIT_UNHANDLED;
        typedef void (*cfn_t)(float*, float*, int64_t, int64_t);
        ((cfn_t)(void*)fn)((float*)node->inputs[0]->data, (float*)out->data, (int64_t)out->numel,
                           (int64_t)node->inputs[0]->numel);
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

/**
 * Execute graph nodes via the JIT up to and including `target_node`.
 * @param backend (CMLLLVMBackend*)
 * @param ir (CMLGraph_t)
 * @param target_node (struct IRNode*)
 * @return (int)
 */
int cml_llvm_execute_up_to(CMLLLVMBackend* backend, CMLGraph_t ir, struct IRNode* target_node) {
    if (!backend || !ir || !target_node)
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
        if (node == target_node)
            break;
        node = node->next;
    }
    return 0;
}

#endif
