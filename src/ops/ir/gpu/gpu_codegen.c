#ifdef CML_HAS_LLVM_BACKEND

#include "ops/ir/gpu/gpu_codegen.h"
#include "ops/ir/gpu/gpu_match.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/process_replay.h"
#include "core/logging.h"

#include <llvm-c/Core.h>
#include <llvm-c/Analysis.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdbool.h>
#include "alloc/cml_allocator.h"

static bool g_amdgpu_initialized = false;

/**
 * Register LLVM's AMDGPU target/MC/asm-printer once (idempotent).
 * @return (void)
 */
static void init_amdgpu_target(void) {
    if (g_amdgpu_initialized)
        return;
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
    g_amdgpu_initialized = true;
}

/**
 * Create an LLVM AMDGPU codegen for a ROCm backend; NULL if `rocm` is NULL or allocation fails.
 * @param rocm (CMLROCmBackend*)
 * @return (CMLGPUCodegen*)
 */
CMLGPUCodegen* cml_gpu_codegen_create(CMLROCmBackend* rocm) {
    if (!rocm)
        return NULL;

    CMLGPUCodegen* cg = cml_calloc(1, sizeof(CMLGPUCodegen));
    if (!cg)
        return NULL;

    init_amdgpu_target();
    cg->rocm               = rocm;
    cg->default_block_size = 256;
    strncpy(cg->target_triple, "amdgcn-amd-amdhsa", sizeof(cg->target_triple) - 1);
    strncpy(cg->target_cpu, "gfx900", sizeof(cg->target_cpu) - 1);
    LOG_INFO("GPU codegen: ROCm target %s", cg->target_cpu);

    cg->initialized  = true;
    cg->kernel_count = 0;
    return cg;
}

/**
 * Free the GPU codegen context.
 * @param cg (CMLGPUCodegen*)
 * @return (void)
 */
void cml_gpu_codegen_destroy(CMLGPUCodegen* cg) { cml_free(cg); }

#define CC_AMDGPU_KERNEL 91

#define GPU_MAX_KERNEL_PARAMS 17

/**
 * Emit the flat global thread id as an i32: workgroup id * 256 + workitem id.
 * @param bld (LLVMBuilderRef)
 * @param mod (LLVMModuleRef)
 * @param ctx (LLVMContextRef)
 * @return (LLVMValueRef)
 */
static LLVMValueRef emit_global_thread_id(LLVMBuilderRef bld, LLVMModuleRef mod,
                                          LLVMContextRef ctx) {
    LLVMTypeRef i32       = LLVMInt32TypeInContext(ctx);
    LLVMTypeRef intr_type = LLVMFunctionType(i32, NULL, 0, 0);

    LLVMValueRef wid_fn = LLVMGetNamedFunction(mod, "llvm.amdgcn.workitem.id.x");
    if (!wid_fn)
        wid_fn = LLVMAddFunction(mod, "llvm.amdgcn.workitem.id.x", intr_type);

    LLVMValueRef gid_fn = LLVMGetNamedFunction(mod, "llvm.amdgcn.workgroup.id.x");
    if (!gid_fn)
        gid_fn = LLVMAddFunction(mod, "llvm.amdgcn.workgroup.id.x", intr_type);

    LLVMValueRef wid  = LLVMBuildCall2(bld, intr_type, wid_fn, NULL, 0, "wid");
    LLVMValueRef wgid = LLVMBuildCall2(bld, intr_type, gid_fn, NULL, 0, "wgid");

    LLVMValueRef block_size = LLVMConstInt(i32, 256, 0);
    LLVMValueRef block_off  = LLVMBuildMul(bld, wgid, block_size, "block_off");
    return LLVMBuildAdd(bld, block_off, wid, "gid");
}

/**
 * Set the module's target triple, AMDGPU data layout, and kernel calling convention.
 * @param mod (LLVMModuleRef)
 * @param fn (LLVMValueRef)
 * @param cg (CMLGPUCodegen*)
 * @return (void)
 */
static void configure_gpu_module(LLVMModuleRef mod, LLVMValueRef fn, CMLGPUCodegen* cg) {
    LLVMSetTarget(mod, cg->target_triple);
    LLVMSetDataLayout(mod, "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-"
                           "p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-"
                           "v48:64-v96:128-v192:256-v256:256-v512:512-"
                           "v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7");
    LLVMSetFunctionCallConv(fn, CC_AMDGPU_KERNEL);
}

/**
 * Emit an early return for threads with gid >= n and return the kernel body block.
 * @param bld (LLVMBuilderRef)
 * @param ctx (LLVMContextRef)
 * @param fn (LLVMValueRef)
 * @param gid (LLVMValueRef)
 * @param n (LLVMValueRef)
 * @return (LLVMBasicBlockRef)
 */
static LLVMBasicBlockRef emit_bounds_check(LLVMBuilderRef bld, LLVMContextRef ctx, LLVMValueRef fn,
                                           LLVMValueRef gid, LLVMValueRef n) {
    LLVMBasicBlockRef body    = LLVMAppendBasicBlockInContext(ctx, fn, "body");
    LLVMBasicBlockRef exit_bb = LLVMAppendBasicBlockInContext(ctx, fn, "exit");

    LLVMValueRef cond = LLVMBuildICmp(bld, LLVMIntULT, gid, n, "in_bounds");
    LLVMBuildCondBr(bld, cond, body, exit_bb);

    LLVMPositionBuilderAtEnd(bld, exit_bb);
    LLVMBuildRetVoid(bld);

    LLVMPositionBuilderAtEnd(bld, body);
    return body;
}

typedef struct {
    LLVMModuleRef mod;
    LLVMValueRef fn;
    LLVMBuilderRef bld;
    LLVMTypeRef f32, i32, i64;
    LLVMValueRef gid;
} GPUKernel;

/**
 * Start a kernel taking `n_ptrs` global pointers then `n_ints` i32s, positioned after its gid.
 * @param ctx (LLVMContextRef)
 * @param fn_name (const char*)
 * @param cg (CMLGPUCodegen*)
 * @param n_ptrs (unsigned)
 * @param n_ints (unsigned)
 * @return (GPUKernel)
 */
static GPUKernel gpu_kernel_begin(LLVMContextRef ctx, const char* fn_name, CMLGPUCodegen* cg,
                                  unsigned n_ptrs, unsigned n_ints) {
    GPUKernel k = {
        .mod = LLVMModuleCreateWithNameInContext(fn_name, ctx),
        .f32 = LLVMFloatTypeInContext(ctx),
        .i32 = LLVMInt32TypeInContext(ctx),
        .i64 = LLVMInt64TypeInContext(ctx),
        .bld = LLVMCreateBuilderInContext(ctx),
    };
    LLVMTypeRef params[GPU_MAX_KERNEL_PARAMS];
    for (unsigned i = 0; i < n_ptrs + n_ints; i++)
        params[i] = i < n_ptrs ? LLVMPointerTypeInContext(ctx, 1) : k.i32;
    k.fn = LLVMAddFunction(
        k.mod, fn_name, LLVMFunctionType(LLVMVoidTypeInContext(ctx), params, n_ptrs + n_ints, 0));
    configure_gpu_module(k.mod, k.fn, cg);
    LLVMPositionBuilderAtEnd(k.bld, LLVMAppendBasicBlockInContext(ctx, k.fn, "entry"));
    k.gid = emit_global_thread_id(k.bld, k.mod, ctx);
    return k;
}

/**
 * Discard a kernel whose op has no emitter.
 * @param k (GPUKernel*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef gpu_kernel_abort(GPUKernel* k) {
    LLVMDisposeBuilder(k->bld);
    LLVMDisposeModule(k->mod);
    return NULL;
}

/**
 * Store `val` at `ptr[idx]`, return from the kernel and hand over its module.
 * @param k (GPUKernel*)
 * @param ptr (LLVMValueRef)
 * @param idx (LLVMValueRef) - i64 element index
 * @param val (LLVMValueRef)
 * @param gep_name (const char*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef gpu_kernel_store_end(GPUKernel* k, LLVMValueRef ptr, LLVMValueRef idx,
                                          LLVMValueRef val, const char* gep_name) {
    LLVMBuildStore(k->bld, val, LLVMBuildGEP2(k->bld, k->f32, ptr, &idx, 1, gep_name));
    LLVMBuildRetVoid(k->bld);
    LLVMDisposeBuilder(k->bld);
    return k->mod;
}

/**
 * Load the f32 at `ptr[idx]`.
 * @param k (GPUKernel*)
 * @param ptr (LLVMValueRef)
 * @param idx (LLVMValueRef) - i64 element index
 * @param gep_name (const char*)
 * @param name (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef gpu_load(GPUKernel* k, LLVMValueRef ptr, LLVMValueRef idx, const char* gep_name,
                             const char* name) {
    LLVMValueRef gep = LLVMBuildGEP2(k->bld, k->f32, ptr, &idx, 1, gep_name);
    return LLVMBuildLoad2(k->bld, k->f32, gep, name);
}

/**
 * Call the one-argument f32 intrinsic `intr`, declaring it on first use.
 * @param k (GPUKernel*)
 * @param intr (const char*)
 * @param arg (LLVMValueRef)
 * @param name (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef gpu_intrinsic1(GPUKernel* k, const char* intr, LLVMValueRef arg,
                                   const char* name) {
    LLVMTypeRef ft  = LLVMFunctionType(k->f32, &k->f32, 1, 0);
    LLVMValueRef fn = LLVMGetNamedFunction(k->mod, intr);
    if (!fn)
        fn = LLVMAddFunction(k->mod, intr, ft);
    return LLVMBuildCall2(k->bld, ft, fn, &arg, 1, name);
}

/**
 * Emit `num / (1 + exp(neg))`.
 * @param k (GPUKernel*)
 * @param num (LLVMValueRef)
 * @param neg (LLVMValueRef)
 * @param exp_name (const char*)
 * @param name (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef gpu_logistic(GPUKernel* k, LLVMValueRef num, LLVMValueRef neg,
                                 const char* exp_name, const char* name) {
    LLVMValueRef e     = gpu_intrinsic1(k, "llvm.exp.f32", neg, exp_name);
    LLVMValueRef denom = LLVMBuildFAdd(k->bld, LLVMConstReal(k->f32, 1.0), e, "denom");
    return LLVMBuildFDiv(k->bld, num, denom, name);
}

/**
 * Emit `val > 0 ? val : alpha * (exp(val) - 1)`.
 * @param k (GPUKernel*)
 * @param val (LLVMValueRef)
 * @param alpha (double)
 * @param name (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef gpu_elu(GPUKernel* k, LLVMValueRef val, double alpha, const char* name) {
    LLVMValueRef cmp  = LLVMBuildFCmp(k->bld, LLVMRealOGT, val, LLVMConstReal(k->f32, 0.0), "gt0");
    LLVMValueRef expv = gpu_intrinsic1(k, "llvm.exp.f32", val, "expv");
    LLVMValueRef em1  = LLVMBuildFSub(k->bld, expv, LLVMConstReal(k->f32, 1.0), "em1");
    LLVMValueRef neg  = LLVMBuildFMul(k->bld, LLVMConstReal(k->f32, alpha), em1, "aem1");
    return LLVMBuildSelect(k->bld, cmp, val, neg, name);
}

/**
 * Emit `val` clamped to [lo, hi].
 * @param k (GPUKernel*)
 * @param val (LLVMValueRef)
 * @param lo (double)
 * @param hi (double)
 * @param name (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef gpu_clamp(GPUKernel* k, LLVMValueRef val, double lo, double hi,
                              const char* name) {
    LLVMValueRef lo_f = LLVMConstReal(k->f32, lo);
    LLVMValueRef hi_f = LLVMConstReal(k->f32, hi);
    LLVMValueRef lt   = LLVMBuildFCmp(k->bld, LLVMRealOLT, val, lo_f, "lt");
    LLVMValueRef t1   = LLVMBuildSelect(k->bld, lt, lo_f, val, "t1");
    LLVMValueRef gt   = LLVMBuildFCmp(k->bld, LLVMRealOGT, t1, hi_f, "gt");
    return LLVMBuildSelect(k->bld, gt, hi_f, t1, name);
}

/**
 * Emit a comparison of two f32 values as 0.0 or 1.0.
 * @param k (GPUKernel*)
 * @param pred (LLVMRealPredicate)
 * @param a (LLVMValueRef)
 * @param b (LLVMValueRef)
 * @param cmp_name (const char*)
 * @param name (const char*)
 * @return (LLVMValueRef)
 */
static LLVMValueRef gpu_fcmp(GPUKernel* k, LLVMRealPredicate pred, LLVMValueRef a, LLVMValueRef b,
                             const char* cmp_name, const char* name) {
    return LLVMBuildUIToFP(k->bld, LLVMBuildFCmp(k->bld, pred, a, b, cmp_name), k->f32, name);
}

static LLVMModuleRef gpu_build_binary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 3, 3);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i64 = k.i64;

    LLVMValueRef in0 = LLVMGetParam(k.fn, 0);
    LLVMValueRef in1 = LLVMGetParam(k.fn, 1);
    LLVMValueRef out = LLVMGetParam(k.fn, 2);
    LLVMValueRef n   = LLVMGetParam(k.fn, 3);
    LLVMValueRef n0  = LLVMGetParam(k.fn, 4);
    LLVMValueRef n1  = LLVMGetParam(k.fn, 5);

    emit_bounds_check(bld, ctx, k.fn, gid, n);

    LLVMValueRef i0 = LLVMBuildURem(bld, gid, n0, "i0");
    LLVMValueRef i1 = LLVMBuildURem(bld, gid, n1, "i1");

    LLVMValueRef i0_64  = LLVMBuildZExt(bld, i0, i64, "i0_64");
    LLVMValueRef i1_64  = LLVMBuildZExt(bld, i1, i64, "i1_64");
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef gep0 = LLVMBuildGEP2(bld, f32, in0, &i0_64, 1, "p0");
    LLVMValueRef gep1 = LLVMBuildGEP2(bld, f32, in1, &i1_64, 1, "p1");
    LLVMValueRef v0   = LLVMBuildLoad2(bld, f32, gep0, "v0");
    LLVMValueRef v1   = LLVMBuildLoad2(bld, f32, gep1, "v1");

    LLVMValueRef result = NULL;
    switch (type) {
    case UOP_ADD:
        result = LLVMBuildFAdd(bld, v0, v1, "add");
        break;
    case UOP_SUB:
        result = LLVMBuildFSub(bld, v0, v1, "sub");
        break;
    case UOP_MUL:
        result = LLVMBuildFMul(bld, v0, v1, "mul");
        break;
    case UOP_DIV:
        result = LLVMBuildFDiv(bld, v0, v1, "div");
        break;
    case UOP_MAX: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOGT, v0, v1, "gt");
        LLVMValueRef m   = LLVMBuildSelect(bld, cmp, v0, v1, "max");
        LLVMValueRef uno = LLVMBuildFCmp(bld, LLVMRealUNO, v0, v1, "uno");
        LLVMValueRef sum = LLVMBuildFAdd(bld, v0, v1, "nanprop");
        result           = LLVMBuildSelect(bld, uno, sum, m, "maxn");
        break;
    }
    case UOP_MINIMUM: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOLT, v0, v1, "lt");
        LLVMValueRef m   = LLVMBuildSelect(bld, cmp, v0, v1, "min");
        LLVMValueRef uno = LLVMBuildFCmp(bld, LLVMRealUNO, v0, v1, "uno");
        LLVMValueRef sum = LLVMBuildFAdd(bld, v0, v1, "nanprop");
        result           = LLVMBuildSelect(bld, uno, sum, m, "minn");
        break;
    }
    case UOP_CMPLT:
        result = gpu_fcmp(&k, LLVMRealOLT, v0, v1, "lt", "cmplt");
        break;
    case UOP_CMPGT:
        result = gpu_fcmp(&k, LLVMRealOGT, v0, v1, "gt", "cmpgt");
        break;
    case UOP_CMPGE:
        result = gpu_fcmp(&k, LLVMRealOGE, v0, v1, "ge", "cmpge");
        break;
    case UOP_CMPLE:
        result = gpu_fcmp(&k, LLVMRealOLE, v0, v1, "le", "cmple");
        break;
    case UOP_CMPEQ:
        result = gpu_fcmp(&k, LLVMRealOEQ, v0, v1, "eq", "cmpeq");
        break;
    case UOP_CMPNE:
        result = gpu_fcmp(&k, LLVMRealUNE, v0, v1, "ne", "cmpne");
        break;
    case UOP_POW: {
        LLVMTypeRef pow_params[] = {f32, f32};
        LLVMTypeRef pow_ft       = LLVMFunctionType(f32, pow_params, 2, 0);
        LLVMValueRef pow_fn      = LLVMGetNamedFunction(k.mod, "llvm.pow.f32");
        if (!pow_fn)
            pow_fn = LLVMAddFunction(k.mod, "llvm.pow.f32", pow_ft);
        LLVMValueRef args[] = {v0, v1};
        result              = LLVMBuildCall2(bld, pow_ft, pow_fn, args, 2, "pow");
        break;
    }
    case UOP_IDIV:
        result = gpu_intrinsic1(&k, "llvm.floor.f32", LLVMBuildFDiv(bld, v0, v1, "fdiv"), "idiv");
        break;
    case UOP_MOD:
        result = LLVMBuildFRem(bld, v0, v1, "mod");
        break;
    default:
        LOG_WARNING("GPU codegen: no binary emitter for op %d, deferring to CPU", type);
        return gpu_kernel_abort(&k);
    }

    return gpu_kernel_store_end(&k, out, gid_64, result, "pout");
}

/**
 * Build an LLVM module for an elementwise unary kernel, or NULL for an unsupported op.
 * @param ctx (LLVMContextRef)
 * @param type (UOpType)
 * @param fn_name (const char*)
 * @param param (float) - ELU alpha or LeakyReLU slope
 * @param cg (CMLGPUCodegen*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef gpu_build_unary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                        float param, CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 2, 2);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i64 = k.i64;

    LLVMValueRef in   = LLVMGetParam(k.fn, 0);
    LLVMValueRef out  = LLVMGetParam(k.fn, 1);
    LLVMValueRef n    = LLVMGetParam(k.fn, 2);
    LLVMValueRef in_n = LLVMGetParam(k.fn, 3);

    emit_bounds_check(bld, ctx, k.fn, gid, n);

    LLVMValueRef idx    = LLVMBuildURem(bld, gid, in_n, "idx");
    LLVMValueRef idx_64 = LLVMBuildZExt(bld, idx, i64, "idx_64");
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef val = gpu_load(&k, in, idx_64, "pin", "val");

    LLVMValueRef zero  = LLVMConstReal(f32, 0.0);
    LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
    LLVMValueRef two   = LLVMConstReal(f32, 2.0);

    LLVMValueRef result = NULL;
    switch (type) {
    case UOP_NEG:
        result = LLVMBuildFNeg(bld, val, "neg");
        break;
    case UOP_EXP:
        result = gpu_intrinsic1(&k, "llvm.exp.f32", val, "exp");
        break;
    case UOP_LOG:
        result = gpu_intrinsic1(&k, "llvm.log.f32", val, "log");
        break;
    case UOP_SQRT:
        result = gpu_intrinsic1(&k, "llvm.sqrt.f32", val, "sqrt");
        break;
    case UOP_ABS:
        result = gpu_intrinsic1(&k, "llvm.fabs.f32", val, "abs");
        break;
    case UOP_SIN:
        result = gpu_intrinsic1(&k, "llvm.sin.f32", val, "sin");
        break;
    case UOP_COS:
        result = gpu_intrinsic1(&k, "llvm.cos.f32", val, "cos");
        break;
    case UOP_TAN: {
        LLVMValueRef s = gpu_intrinsic1(&k, "llvm.sin.f32", val, "s");
        LLVMValueRef c = gpu_intrinsic1(&k, "llvm.cos.f32", val, "c");
        result         = LLVMBuildFDiv(bld, s, c, "tan");
        break;
    }
    case UOP_RECIP: {
        result = LLVMBuildFDiv(bld, one_f, val, "recip");
        break;
    }
    case UOP_SIGMOID:
        result = gpu_logistic(&k, one_f, LLVMBuildFNeg(bld, val, "neg"), "e", "sigmoid");
        break;
    case UOP_TANH: {
        LLVMValueRef two_x  = LLVMBuildFMul(bld, two, val, "2x");
        LLVMValueRef neg    = LLVMBuildFNeg(bld, two_x, "neg2x");
        LLVMValueRef sig    = gpu_logistic(&k, one_f, neg, "e", "sig");
        LLVMValueRef scaled = LLVMBuildFMul(bld, two, sig, "scaled");
        result              = LLVMBuildFSub(bld, scaled, one_f, "tanh");
        break;
    }
    case UOP_ELU:
        result = gpu_elu(&k, val, (double)param, "elu");
        break;
    case UOP_SELU: {
        LLVMValueRef scale = LLVMConstReal(f32, 1.0507009873554804934193349852946);
        LLVMValueRef inner = gpu_elu(&k, val, 1.6732632423543772848170429916717, "inner");
        result             = LLVMBuildFMul(bld, scale, inner, "selu");
        break;
    }
    case UOP_SILU:
        result = gpu_logistic(&k, val, LLVMBuildFNeg(bld, val, "neg"), "expneg", "silu");
        break;
    case UOP_MISH: {
        LLVMValueRef absv     = gpu_intrinsic1(&k, "llvm.fabs.f32", val, "absv");
        LLVMValueRef neg_abs  = LLVMBuildFNeg(bld, absv, "negabs");
        LLVMValueRef ea       = gpu_intrinsic1(&k, "llvm.exp.f32", neg_abs, "ea");
        LLVMValueRef one_ea   = LLVMBuildFAdd(bld, one_f, ea, "onea");
        LLVMValueRef log_part = gpu_intrinsic1(&k, "llvm.log.f32", one_ea, "logea");
        LLVMValueRef cmp      = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        LLVMValueRef max_val  = LLVMBuildSelect(bld, cmp, val, zero, "maxv");
        LLVMValueRef sp       = LLVMBuildFAdd(bld, max_val, log_part, "sp");
        LLVMValueRef two_sp   = LLVMBuildFMul(bld, two, sp, "2sp");
        LLVMValueRef neg_2sp  = LLVMBuildFNeg(bld, two_sp, "neg2sp");
        LLVMValueRef sig      = gpu_logistic(&k, one_f, neg_2sp, "e2sp", "sig");
        LLVMValueRef scaled   = LLVMBuildFMul(bld, two, sig, "sc");
        LLVMValueRef tanh_sp  = LLVMBuildFSub(bld, scaled, one_f, "tsp");
        result                = LLVMBuildFMul(bld, val, tanh_sp, "mish");
        break;
    }
    case UOP_HARDSWISH: {
        LLVMValueRef three     = LLVMConstReal(f32, 3.0);
        LLVMValueRef neg_three = LLVMConstReal(f32, -3.0);
        LLVMValueRef six       = LLVMConstReal(f32, 6.0);
        LLVMValueRef cmp_ge3   = LLVMBuildFCmp(bld, LLVMRealOGE, val, three, "ge3");
        LLVMValueRef cmp_le_n3 = LLVMBuildFCmp(bld, LLVMRealOLE, val, neg_three, "len3");
        LLVMValueRef xp3       = LLVMBuildFAdd(bld, val, three, "xp3");
        LLVMValueRef xp3x      = LLVMBuildFMul(bld, val, xp3, "xp3x");
        LLVMValueRef mid       = LLVMBuildFDiv(bld, xp3x, six, "mid");
        LLVMValueRef sel1      = LLVMBuildSelect(bld, cmp_le_n3, zero, mid, "s1");
        result                 = LLVMBuildSelect(bld, cmp_ge3, val, sel1, "hardswish");
        break;
    }
    case UOP_GELU: {
        LLVMValueRef x2        = LLVMBuildFMul(bld, val, val, "x2");
        LLVMValueRef x3        = LLVMBuildFMul(bld, x2, val, "x3");
        LLVMValueRef c         = LLVMConstReal(f32, 0.044715);
        LLVMValueRef cx3       = LLVMBuildFMul(bld, c, x3, "cx3");
        LLVMValueRef inner_sum = LLVMBuildFAdd(bld, val, cx3, "isum");
        LLVMValueRef y      = LLVMBuildFMul(bld, LLVMConstReal(f32, 0.7978845608), inner_sum, "y");
        LLVMValueRef two_y  = LLVMBuildFMul(bld, two, y, "2y");
        LLVMValueRef neg    = LLVMBuildFNeg(bld, two_y, "neg2y");
        LLVMValueRef sig    = gpu_logistic(&k, one_f, neg, "e", "sig");
        LLVMValueRef sc     = LLVMBuildFMul(bld, two, sig, "sc");
        LLVMValueRef tanh_y = LLVMBuildFSub(bld, sc, one_f, "tanhy");
        LLVMValueRef one_pt = LLVMBuildFAdd(bld, one_f, tanh_y, "1pt");
        LLVMValueRef half   = LLVMConstReal(f32, 0.5);
        LLVMValueRef hx     = LLVMBuildFMul(bld, half, val, "hx");
        result              = LLVMBuildFMul(bld, hx, one_pt, "gelu");
        break;
    }
    case UOP_QUICK_GELU: {
        LLVMValueRef kx = LLVMBuildFMul(bld, LLVMConstReal(f32, 1.702), val, "kx");
        result          = gpu_logistic(&k, val, LLVMBuildFNeg(bld, kx, "negkx"), "e", "qgelu");
        break;
    }
    case UOP_LEAKY_RELU: {
        LLVMValueRef slope = LLVMConstReal(f32, (double)param);
        LLVMValueRef sx    = LLVMBuildFMul(bld, slope, val, "sx");
        LLVMValueRef cmp   = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        result             = LLVMBuildSelect(bld, cmp, val, sx, "leaky");
        break;
    }
    case UOP_HARD_SIGMOID: {
        LLVMValueRef xp3 = LLVMBuildFAdd(bld, val, LLVMConstReal(f32, 3.0), "xp3");
        LLVMValueRef s   = LLVMBuildFDiv(bld, xp3, LLVMConstReal(f32, 6.0), "s");
        result           = gpu_clamp(&k, s, 0.0, 1.0, "hsig");
        break;
    }
    case UOP_HARD_TANH:
        result = gpu_clamp(&k, val, -1.0, 1.0, "htanh");
        break;
    case UOP_RELU6:
        result = gpu_clamp(&k, val, 0.0, 6.0, "relu6");
        break;
    case UOP_SQUARE:
        result = LLVMBuildFMul(bld, val, val, "square");
        break;
    case UOP_RSQRT: {
        LLVMValueRef sq = gpu_intrinsic1(&k, "llvm.sqrt.f32", val, "sq");
        result          = LLVMBuildFDiv(bld, one_f, sq, "rsqrt");
        break;
    }
    case UOP_EXP2:
        result = gpu_intrinsic1(&k, "llvm.exp2.f32", val, "exp2");
        break;
    case UOP_LOG2:
        result = gpu_intrinsic1(&k, "llvm.log2.f32", val, "log2");
        break;
    case UOP_FLOOR:
        result = gpu_intrinsic1(&k, "llvm.floor.f32", val, "floor");
        break;
    case UOP_CEIL:
        result = gpu_intrinsic1(&k, "llvm.ceil.f32", val, "ceil");
        break;
    case UOP_SIGN: {
        LLVMValueRef neg_one     = LLVMConstReal(f32, -1.0);
        LLVMValueRef gt0         = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        LLVMValueRef lt0         = LLVMBuildFCmp(bld, LLVMRealOLT, val, zero, "lt0");
        LLVMValueRef neg_or_zero = LLVMBuildSelect(bld, lt0, neg_one, zero, "noz");
        result                   = LLVMBuildSelect(bld, gt0, one_f, neg_or_zero, "sign");
        break;
    }
    default:
        LOG_WARNING("GPU codegen: no unary emitter for op %d, deferring to CPU", type);
        return gpu_kernel_abort(&k);
    }

    return gpu_kernel_store_end(&k, out, gid_64, result, "pout");
}

static LLVMModuleRef gpu_build_fill_op(LLVMContextRef ctx, const char* fn_name, float fill_value,
                                       CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 1, 1);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i64 = k.i64;

    LLVMValueRef out = LLVMGetParam(k.fn, 0);
    LLVMValueRef n   = LLVMGetParam(k.fn, 1);

    emit_bounds_check(bld, ctx, k.fn, gid, n);

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef val    = LLVMConstReal(f32, (double)fill_value);
    return gpu_kernel_store_end(&k, out, gid_64, val, "pout");
}

static LLVMModuleRef gpu_build_where_op(LLVMContextRef ctx, const char* fn_name,
                                        CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 4, 4);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i64 = k.i64;

    LLVMValueRef cond_p = LLVMGetParam(k.fn, 0);
    LLVMValueRef a      = LLVMGetParam(k.fn, 1);
    LLVMValueRef b      = LLVMGetParam(k.fn, 2);
    LLVMValueRef out    = LLVMGetParam(k.fn, 3);
    LLVMValueRef n      = LLVMGetParam(k.fn, 4);
    LLVMValueRef cn     = LLVMGetParam(k.fn, 5);
    LLVMValueRef an     = LLVMGetParam(k.fn, 6);
    LLVMValueRef bn     = LLVMGetParam(k.fn, 7);

    emit_bounds_check(bld, ctx, k.fn, gid, n);

    LLVMValueRef ic = LLVMBuildURem(bld, gid, cn, "ic");
    LLVMValueRef ia = LLVMBuildURem(bld, gid, an, "ia");
    LLVMValueRef ib = LLVMBuildURem(bld, gid, bn, "ib");

    LLVMValueRef ic_64  = LLVMBuildZExt(bld, ic, i64, "ic_64");
    LLVMValueRef ia_64  = LLVMBuildZExt(bld, ia, i64, "ia_64");
    LLVMValueRef ib_64  = LLVMBuildZExt(bld, ib, i64, "ib_64");
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef gep_c = LLVMBuildGEP2(bld, f32, cond_p, &ic_64, 1, "pc");
    LLVMValueRef gep_a = LLVMBuildGEP2(bld, f32, a, &ia_64, 1, "pa");
    LLVMValueRef gep_b = LLVMBuildGEP2(bld, f32, b, &ib_64, 1, "pb");

    LLVMValueRef vc = LLVMBuildLoad2(bld, f32, gep_c, "vc");
    LLVMValueRef va = LLVMBuildLoad2(bld, f32, gep_a, "va");
    LLVMValueRef vb = LLVMBuildLoad2(bld, f32, gep_b, "vb");

    LLVMValueRef zero_f  = LLVMConstReal(f32, 0.0);
    LLVMValueRef is_true = LLVMBuildFCmp(bld, LLVMRealUNE, vc, zero_f, "is_true");
    LLVMValueRef result  = LLVMBuildSelect(bld, is_true, va, vb, "sel");

    return gpu_kernel_store_end(&k, out, gid_64, result, "pout");
}

static LLVMModuleRef gpu_build_reduction(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 2, 1);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i32 = k.i32, i64 = k.i64;

    LLVMValueRef in_p  = LLVMGetParam(k.fn, 0);
    LLVMValueRef out_p = LLVMGetParam(k.fn, 1);
    LLVMValueRef n     = LLVMGetParam(k.fn, 2);

    emit_bounds_check(bld, ctx, k.fn, gid, n);

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef val    = gpu_load(&k, in_p, gid_64, "pin", "val");

    if (type == UOP_MEAN) {
        LLVMValueRef n_f = LLVMBuildUIToFP(bld, n, f32, "n_f");
        val              = LLVMBuildFDiv(bld, val, n_f, "mean_val");
    }

    LLVMValueRef zero_64 = LLVMConstInt(i64, 0, 0);
    LLVMValueRef out_gep = LLVMBuildGEP2(bld, f32, out_p, &zero_64, 1, "outp");

    if (type == UOP_SUM || type == UOP_MEAN) {
        LLVMBuildAtomicRMW(bld, LLVMAtomicRMWBinOpFAdd, out_gep, val, LLVMAtomicOrderingMonotonic,
                           0);
    } else if (type == UOP_PROD || type == UOP_MAX_REDUCE || type == UOP_MIN_REDUCE) {
        LLVMBasicBlockRef pre     = LLVMGetInsertBlock(bld);
        LLVMBasicBlockRef loop_bb = LLVMAppendBasicBlockInContext(ctx, k.fn, "cas_loop");
        LLVMBasicBlockRef done_bb = LLVMAppendBasicBlockInContext(ctx, k.fn, "cas_done");

        LLVMValueRef init = LLVMBuildLoad2(bld, i32, out_gep, "cur0");
        LLVMBuildBr(bld, loop_bb);

        LLVMPositionBuilderAtEnd(bld, loop_bb);
        LLVMValueRef cur_bits = LLVMBuildPhi(bld, i32, "cur_bits");
        LLVMValueRef cur      = LLVMBuildBitCast(bld, cur_bits, f32, "cur");
        LLVMValueRef desired;
        if (type == UOP_PROD) {
            desired = LLVMBuildFMul(bld, cur, val, "prod");
        } else {
            LLVMValueRef better = LLVMBuildFCmp(
                bld, type == UOP_MAX_REDUCE ? LLVMRealOGT : LLVMRealOLT, val, cur, "better");
            LLVMValueRef pick    = LLVMBuildSelect(bld, better, val, cur, "pick");
            LLVMValueRef val_nan = LLVMBuildFCmp(bld, LLVMRealUNO, val, val, "val_nan");
            LLVMValueRef cur_nan = LLVMBuildFCmp(bld, LLVMRealUNO, cur, cur, "cur_nan");
            LLVMValueRef nv      = LLVMBuildSelect(bld, val_nan, val, pick, "nv");
            desired              = LLVMBuildSelect(bld, cur_nan, cur, nv, "minmax");
        }
        LLVMValueRef desired_bits = LLVMBuildBitCast(bld, desired, i32, "desired_bits");
        LLVMValueRef xchg =
            LLVMBuildAtomicCmpXchg(bld, out_gep, cur_bits, desired_bits,
                                   LLVMAtomicOrderingMonotonic, LLVMAtomicOrderingMonotonic, 0);
        LLVMValueRef old           = LLVMBuildExtractValue(bld, xchg, 0, "old");
        LLVMValueRef ok            = LLVMBuildExtractValue(bld, xchg, 1, "ok");
        LLVMValueRef in_vals[]     = {init, old};
        LLVMBasicBlockRef in_bbs[] = {pre, loop_bb};
        LLVMAddIncoming(cur_bits, in_vals, in_bbs, 2);
        LLVMBuildCondBr(bld, ok, done_bb, loop_bb);

        LLVMPositionBuilderAtEnd(bld, done_bb);
    }

    LLVMBuildRetVoid(bld);
    LLVMDisposeBuilder(bld);
    return k.mod;
}

static LLVMModuleRef gpu_build_matmul(LLVMContextRef ctx, const char* fn_name, CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 3, 3);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i32 = k.i32, i64 = k.i64;

    LLVMValueRef A = LLVMGetParam(k.fn, 0);
    LLVMValueRef B = LLVMGetParam(k.fn, 1);
    LLVMValueRef C = LLVMGetParam(k.fn, 2);
    LLVMValueRef M = LLVMGetParam(k.fn, 3);
    LLVMValueRef N = LLVMGetParam(k.fn, 4);
    LLVMValueRef K = LLVMGetParam(k.fn, 5);

    LLVMValueRef total = LLVMBuildMul(bld, M, N, "total");
    emit_bounds_check(bld, ctx, k.fn, gid, total);

    LLVMValueRef row = LLVMBuildUDiv(bld, gid, N, "row");
    LLVMValueRef col = LLVMBuildURem(bld, gid, N, "col");

    LLVMBasicBlockRef k_hdr  = LLVMAppendBasicBlockInContext(ctx, k.fn, "k.hdr");
    LLVMBasicBlockRef k_body = LLVMAppendBasicBlockInContext(ctx, k.fn, "k.body");
    LLVMBasicBlockRef k_exit = LLVMAppendBasicBlockInContext(ctx, k.fn, "k.exit");

    LLVMValueRef zero_i32 = LLVMConstInt(i32, 0, 0);
    LLVMValueRef one_i32  = LLVMConstInt(i32, 1, 0);
    LLVMValueRef zero_f32 = LLVMConstReal(f32, 0.0);

    LLVMBasicBlockRef k_pre = LLVMGetInsertBlock(bld);
    LLVMBuildBr(bld, k_hdr);

    LLVMPositionBuilderAtEnd(bld, k_hdr);
    LLVMValueRef k_i    = LLVMBuildPhi(bld, i32, "k");
    LLVMValueRef acc    = LLVMBuildPhi(bld, f32, "acc");
    LLVMValueRef k_cond = LLVMBuildICmp(bld, LLVMIntULT, k_i, K, "k.cond");
    LLVMBuildCondBr(bld, k_cond, k_body, k_exit);

    LLVMPositionBuilderAtEnd(bld, k_body);
    LLVMValueRef rk      = LLVMBuildMul(bld, row, K, "rk");
    LLVMValueRef rk_k    = LLVMBuildAdd(bld, rk, k_i, "rk_k");
    LLVMValueRef rk_k_64 = LLVMBuildZExt(bld, rk_k, i64, "rk_k_64");
    LLVMValueRef a_val   = gpu_load(&k, A, rk_k_64, "A.p", "A.v");

    LLVMValueRef kn      = LLVMBuildMul(bld, k_i, N, "kn");
    LLVMValueRef kn_c    = LLVMBuildAdd(bld, kn, col, "kn_c");
    LLVMValueRef kn_c_64 = LLVMBuildZExt(bld, kn_c, i64, "kn_c_64");
    LLVMValueRef b_val   = gpu_load(&k, B, kn_c_64, "B.p", "B.v");

    LLVMValueRef prod    = LLVMBuildFMul(bld, a_val, b_val, "prod");
    LLVMValueRef new_acc = LLVMBuildFAdd(bld, acc, prod, "new_acc");
    LLVMValueRef k_next  = LLVMBuildAdd(bld, k_i, one_i32, "k.next");
    LLVMBuildBr(bld, k_hdr);

    LLVMValueRef k_vals[]     = {zero_i32, k_next};
    LLVMBasicBlockRef k_bbs[] = {k_pre, k_body};
    LLVMAddIncoming(k_i, k_vals, k_bbs, 2);
    LLVMValueRef acc_vals[] = {zero_f32, new_acc};
    LLVMAddIncoming(acc, acc_vals, k_bbs, 2);

    LLVMPositionBuilderAtEnd(bld, k_exit);
    LLVMValueRef rc      = LLVMBuildMul(bld, row, N, "rc");
    LLVMValueRef rc_c    = LLVMBuildAdd(bld, rc, col, "rc_c");
    LLVMValueRef rc_c_64 = LLVMBuildZExt(bld, rc_c, i64, "rc_c_64");
    return gpu_kernel_store_end(&k, C, rc_c_64, acc, "C.p");
}

static LLVMModuleRef gpu_build_conv2d(LLVMContextRef ctx, const char* fn_name, CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 4, 13);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef f32 = k.f32, i32 = k.i32, i64 = k.i64;

    LLVMValueRef p_input  = LLVMGetParam(k.fn, 0);
    LLVMValueRef p_weight = LLVMGetParam(k.fn, 1);
    LLVMValueRef p_bias   = LLVMGetParam(k.fn, 2);
    LLVMValueRef p_output = LLVMGetParam(k.fn, 3);
    LLVMValueRef p_batch  = LLVMGetParam(k.fn, 4);
    LLVMValueRef p_in_c   = LLVMGetParam(k.fn, 5);
    LLVMValueRef p_in_h   = LLVMGetParam(k.fn, 6);
    LLVMValueRef p_in_w   = LLVMGetParam(k.fn, 7);
    LLVMValueRef p_out_c  = LLVMGetParam(k.fn, 8);
    LLVMValueRef p_out_h  = LLVMGetParam(k.fn, 9);
    LLVMValueRef p_out_w  = LLVMGetParam(k.fn, 10);
    LLVMValueRef p_kh     = LLVMGetParam(k.fn, 11);
    LLVMValueRef p_kw     = LLVMGetParam(k.fn, 12);
    LLVMValueRef p_sh     = LLVMGetParam(k.fn, 13);
    LLVMValueRef p_sw     = LLVMGetParam(k.fn, 14);
    LLVMValueRef p_ph     = LLVMGetParam(k.fn, 15);
    LLVMValueRef p_pw     = LLVMGetParam(k.fn, 16);

    (void)p_batch;

    LLVMValueRef oc_oh    = LLVMBuildMul(bld, p_out_c, p_out_h, "oc_oh");
    LLVMValueRef oc_oh_ow = LLVMBuildMul(bld, oc_oh, p_out_w, "oc_oh_ow");
    LLVMValueRef total    = LLVMBuildMul(bld, p_batch, oc_oh_ow, "total");
    emit_bounds_check(bld, ctx, k.fn, gid, total);

    LLVMValueRef zero_i32 = LLVMConstInt(i32, 0, 0);
    LLVMValueRef one_i32  = LLVMConstInt(i32, 1, 0);

    LLVMValueRef oh_ow = LLVMBuildMul(bld, p_out_h, p_out_w, "oh_ow");

    LLVMValueRef b_val  = LLVMBuildUDiv(bld, gid, oc_oh_ow, "b");
    LLVMValueRef rem1   = LLVMBuildURem(bld, gid, oc_oh_ow, "rem1");
    LLVMValueRef oc_val = LLVMBuildUDiv(bld, rem1, oh_ow, "oc");
    LLVMValueRef rem2   = LLVMBuildURem(bld, rem1, oh_ow, "rem2");
    LLVMValueRef oh_val = LLVMBuildUDiv(bld, rem2, p_out_w, "oh");
    LLVMValueRef ow_val = LLVMBuildURem(bld, rem2, p_out_w, "ow");

    LLVMValueRef oc_64    = LLVMBuildZExt(bld, oc_val, i64, "oc_64");
    LLVMValueRef bias_val = gpu_load(&k, p_bias, oc_64, "bias_p", "bias_v");

    LLVMValueRef in_hw    = LLVMBuildMul(bld, p_in_h, p_in_w, "in_hw");
    LLVMValueRef in_c_hw  = LLVMBuildMul(bld, p_in_c, in_hw, "in_c_hw");
    LLVMValueRef kh_kw    = LLVMBuildMul(bld, p_kh, p_kw, "kh_kw");
    LLVMValueRef ic_kh_kw = LLVMBuildMul(bld, p_in_c, kh_kw, "ic_kh_kw");

    LLVMBasicBlockRef ic_hdr  = LLVMAppendBasicBlockInContext(ctx, k.fn, "ic.hdr");
    LLVMBasicBlockRef ic_body = LLVMAppendBasicBlockInContext(ctx, k.fn, "ic.body");
    LLVMBasicBlockRef ic_exit = LLVMAppendBasicBlockInContext(ctx, k.fn, "ic.exit");
    LLVMBasicBlockRef body_bb = LLVMGetInsertBlock(bld);

    LLVMBuildBr(bld, ic_hdr);

    LLVMPositionBuilderAtEnd(bld, ic_hdr);
    LLVMValueRef ic_phi  = LLVMBuildPhi(bld, i32, "ic");
    LLVMValueRef acc_ic  = LLVMBuildPhi(bld, f32, "acc_ic");
    LLVMValueRef ic_cond = LLVMBuildICmp(bld, LLVMIntULT, ic_phi, p_in_c, "ic.cond");
    LLVMBuildCondBr(bld, ic_cond, ic_body, ic_exit);

    LLVMPositionBuilderAtEnd(bld, ic_body);

    LLVMBasicBlockRef kh_hdr  = LLVMAppendBasicBlockInContext(ctx, k.fn, "kh.hdr");
    LLVMBasicBlockRef kh_body = LLVMAppendBasicBlockInContext(ctx, k.fn, "kh.body");
    LLVMBasicBlockRef kh_exit = LLVMAppendBasicBlockInContext(ctx, k.fn, "kh.exit");

    LLVMBuildBr(bld, kh_hdr);

    LLVMPositionBuilderAtEnd(bld, kh_hdr);
    LLVMValueRef kh_phi  = LLVMBuildPhi(bld, i32, "kh");
    LLVMValueRef acc_kh  = LLVMBuildPhi(bld, f32, "acc_kh");
    LLVMValueRef kh_cond = LLVMBuildICmp(bld, LLVMIntULT, kh_phi, p_kh, "kh.cond");
    LLVMBuildCondBr(bld, kh_cond, kh_body, kh_exit);

    LLVMPositionBuilderAtEnd(bld, kh_body);

    LLVMBasicBlockRef kw_hdr  = LLVMAppendBasicBlockInContext(ctx, k.fn, "kw.hdr");
    LLVMBasicBlockRef kw_body = LLVMAppendBasicBlockInContext(ctx, k.fn, "kw.body");
    LLVMBasicBlockRef kw_exit = LLVMAppendBasicBlockInContext(ctx, k.fn, "kw.exit");
    LLVMBasicBlockRef kw_pad  = LLVMAppendBasicBlockInContext(ctx, k.fn, "kw.pad");

    LLVMBuildBr(bld, kw_hdr);

    LLVMPositionBuilderAtEnd(bld, kw_hdr);
    LLVMValueRef kw_phi    = LLVMBuildPhi(bld, i32, "kw");
    LLVMValueRef acc_kw    = LLVMBuildPhi(bld, f32, "acc_kw");
    LLVMValueRef kw_cond_v = LLVMBuildICmp(bld, LLVMIntULT, kw_phi, p_kw, "kw.cond");
    LLVMBuildCondBr(bld, kw_cond_v, kw_body, kw_exit);

    LLVMPositionBuilderAtEnd(bld, kw_body);

    LLVMValueRef oh_sh     = LLVMBuildMul(bld, oh_val, p_sh, "oh_sh");
    LLVMValueRef oh_sh_sub = LLVMBuildSub(bld, oh_sh, p_ph, "oh_sh_sub");
    LLVMValueRef ih_val    = LLVMBuildAdd(bld, oh_sh_sub, kh_phi, "ih");

    LLVMValueRef ow_sw     = LLVMBuildMul(bld, ow_val, p_sw, "ow_sw");
    LLVMValueRef ow_sw_sub = LLVMBuildSub(bld, ow_sw, p_pw, "ow_sw_sub");
    LLVMValueRef iw_val    = LLVMBuildAdd(bld, ow_sw_sub, kw_phi, "iw");

    LLVMValueRef ih_ge0    = LLVMBuildICmp(bld, LLVMIntSGE, ih_val, zero_i32, "ih_ge0");
    LLVMValueRef ih_lt     = LLVMBuildICmp(bld, LLVMIntSLT, ih_val, p_in_h, "ih_lt");
    LLVMValueRef iw_ge0    = LLVMBuildICmp(bld, LLVMIntSGE, iw_val, zero_i32, "iw_ge0");
    LLVMValueRef iw_lt     = LLVMBuildICmp(bld, LLVMIntSLT, iw_val, p_in_w, "iw_lt");
    LLVMValueRef h_ok      = LLVMBuildAnd(bld, ih_ge0, ih_lt, "h_ok");
    LLVMValueRef w_ok      = LLVMBuildAnd(bld, iw_ge0, iw_lt, "w_ok");
    LLVMValueRef in_bounds = LLVMBuildAnd(bld, h_ok, w_ok, "in_bounds");

    LLVMBasicBlockRef kw_load = LLVMAppendBasicBlockInContext(ctx, k.fn, "kw.load");
    LLVMBuildCondBr(bld, in_bounds, kw_load, kw_pad);

    LLVMPositionBuilderAtEnd(bld, kw_load);

    LLVMValueRef b_off     = LLVMBuildMul(bld, b_val, in_c_hw, "b_off");
    LLVMValueRef ic_off    = LLVMBuildMul(bld, ic_phi, in_hw, "ic_off");
    LLVMValueRef ih_off    = LLVMBuildMul(bld, ih_val, p_in_w, "ih_off");
    LLVMValueRef in_idx    = LLVMBuildAdd(bld, b_off, ic_off, "in1");
    in_idx                 = LLVMBuildAdd(bld, in_idx, ih_off, "in2");
    in_idx                 = LLVMBuildAdd(bld, in_idx, iw_val, "in_idx");
    LLVMValueRef in_idx_64 = LLVMBuildZExt(bld, in_idx, i64, "in_idx_64");
    LLVMValueRef in_val    = gpu_load(&k, p_input, in_idx_64, "in_p", "in_v");

    LLVMValueRef oc_w_off = LLVMBuildMul(bld, oc_val, ic_kh_kw, "oc_w_off");
    LLVMValueRef ic_w_off = LLVMBuildMul(bld, ic_phi, kh_kw, "ic_w_off");
    LLVMValueRef kh_w_off = LLVMBuildMul(bld, kh_phi, p_kw, "kh_w_off");
    LLVMValueRef w_idx    = LLVMBuildAdd(bld, oc_w_off, ic_w_off, "w1");
    w_idx                 = LLVMBuildAdd(bld, w_idx, kh_w_off, "w2");
    w_idx                 = LLVMBuildAdd(bld, w_idx, kw_phi, "w_idx");
    LLVMValueRef w_idx_64 = LLVMBuildZExt(bld, w_idx, i64, "w_idx_64");
    LLVMValueRef w_val    = gpu_load(&k, p_weight, w_idx_64, "w_p", "w_v");

    LLVMValueRef prod         = LLVMBuildFMul(bld, in_val, w_val, "prod");
    LLVMValueRef new_acc_load = LLVMBuildFAdd(bld, acc_kw, prod, "new_acc_load");
    LLVMBuildBr(bld, kw_pad);

    LLVMPositionBuilderAtEnd(bld, kw_pad);
    LLVMValueRef acc_merge        = LLVMBuildPhi(bld, f32, "acc_merge");
    LLVMValueRef merge_vals[]     = {acc_kw, new_acc_load};
    LLVMBasicBlockRef merge_bbs[] = {kw_body, kw_load};
    LLVMAddIncoming(acc_merge, merge_vals, merge_bbs, 2);

    LLVMValueRef kw_next = LLVMBuildAdd(bld, kw_phi, one_i32, "kw.next");
    LLVMBuildBr(bld, kw_hdr);

    LLVMValueRef kw_phi_vals[]     = {zero_i32, kw_next};
    LLVMBasicBlockRef kw_phi_bbs[] = {kh_body, kw_pad};
    LLVMAddIncoming(kw_phi, kw_phi_vals, kw_phi_bbs, 2);
    LLVMValueRef acc_kw_vals[] = {acc_kh, acc_merge};
    LLVMAddIncoming(acc_kw, acc_kw_vals, kw_phi_bbs, 2);

    LLVMPositionBuilderAtEnd(bld, kw_exit);
    LLVMValueRef kh_next = LLVMBuildAdd(bld, kh_phi, one_i32, "kh.next");
    LLVMBuildBr(bld, kh_hdr);

    LLVMValueRef kh_phi_vals[]     = {zero_i32, kh_next};
    LLVMBasicBlockRef kh_phi_bbs[] = {ic_body, kw_exit};
    LLVMAddIncoming(kh_phi, kh_phi_vals, kh_phi_bbs, 2);
    LLVMValueRef acc_kh_vals[] = {acc_ic, acc_kw};
    LLVMAddIncoming(acc_kh, acc_kh_vals, kh_phi_bbs, 2);

    LLVMPositionBuilderAtEnd(bld, kh_exit);
    LLVMValueRef ic_next = LLVMBuildAdd(bld, ic_phi, one_i32, "ic.next");
    LLVMBuildBr(bld, ic_hdr);

    LLVMValueRef ic_phi_vals[]     = {zero_i32, ic_next};
    LLVMBasicBlockRef ic_phi_bbs[] = {body_bb, kh_exit};
    LLVMAddIncoming(ic_phi, ic_phi_vals, ic_phi_bbs, 2);
    LLVMValueRef acc_ic_vals[] = {bias_val, acc_kh};
    LLVMAddIncoming(acc_ic, acc_ic_vals, ic_phi_bbs, 2);

    LLVMPositionBuilderAtEnd(bld, ic_exit);
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    return gpu_kernel_store_end(&k, p_output, gid_64, acc_ic, "out_p");
}

static LLVMModuleRef gpu_build_gather_op(LLVMContextRef ctx, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 3, 2);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef i32 = k.i32, i64 = k.i64;

    LLVMValueRef input   = LLVMGetParam(k.fn, 0);
    LLVMValueRef indices = LLVMGetParam(k.fn, 1);
    LLVMValueRef out     = LLVMGetParam(k.fn, 2);
    LLVMValueRef N       = LLVMGetParam(k.fn, 3);
    LLVMValueRef C_val   = LLVMGetParam(k.fn, 4);

    emit_bounds_check(bld, ctx, k.fn, gid, N);

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef idx_f = gpu_load(&k, indices, gid_64, "pidx", "idx_f");
    LLVMValueRef idx   = LLVMBuildFPToSI(bld, idx_f, i32, "idx");

    LLVMValueRef row       = LLVMBuildMul(bld, gid, C_val, "row");
    LLVMValueRef offset    = LLVMBuildAdd(bld, row, idx, "offset");
    LLVMValueRef offset_64 = LLVMBuildZExt(bld, offset, i64, "offset_64");

    LLVMValueRef val = gpu_load(&k, input, offset_64, "pin", "val");

    return gpu_kernel_store_end(&k, out, gid_64, val, "pout");
}

static LLVMModuleRef gpu_build_permute_2d(LLVMContextRef ctx, const char* fn_name,
                                          CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 2, 2);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef i64    = k.i64;

    LLVMValueRef in_p = LLVMGetParam(k.fn, 0);
    LLVMValueRef out  = LLVMGetParam(k.fn, 1);
    LLVMValueRef rows = LLVMGetParam(k.fn, 2);
    LLVMValueRef cols = LLVMGetParam(k.fn, 3);

    LLVMValueRef total = LLVMBuildMul(bld, rows, cols, "total");
    emit_bounds_check(bld, ctx, k.fn, gid, total);

    LLVMValueRef row = LLVMBuildUDiv(bld, gid, cols, "row");
    LLVMValueRef col = LLVMBuildURem(bld, gid, cols, "col");

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef val    = gpu_load(&k, in_p, gid_64, "pin", "v");

    LLVMValueRef out_off    = LLVMBuildAdd(bld, LLVMBuildMul(bld, col, rows, "cr"), row, "out_off");
    LLVMValueRef out_off_64 = LLVMBuildZExt(bld, out_off, i64, "out_off_64");
    return gpu_kernel_store_end(&k, out, out_off_64, val, "pout");
}

static LLVMModuleRef gpu_build_expand_op(LLVMContextRef ctx, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 2, 2);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef i64    = k.i64;

    LLVMValueRef in_p  = LLVMGetParam(k.fn, 0);
    LLVMValueRef out   = LLVMGetParam(k.fn, 1);
    LLVMValueRef out_n = LLVMGetParam(k.fn, 2);
    LLVMValueRef in_n  = LLVMGetParam(k.fn, 3);

    emit_bounds_check(bld, ctx, k.fn, gid, out_n);

    LLVMValueRef idx    = LLVMBuildURem(bld, gid, in_n, "idx");
    LLVMValueRef idx_64 = LLVMBuildZExt(bld, idx, i64, "idx_64");
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef val = gpu_load(&k, in_p, idx_64, "pin", "v");

    return gpu_kernel_store_end(&k, out, gid_64, val, "pout");
}

static LLVMModuleRef gpu_build_reshape_op(LLVMContextRef ctx, const char* fn_name,
                                          CMLGPUCodegen* cg) {
    GPUKernel k        = gpu_kernel_begin(ctx, fn_name, cg, 2, 1);
    LLVMBuilderRef bld = k.bld;
    LLVMValueRef gid   = k.gid;
    LLVMTypeRef i64    = k.i64;

    LLVMValueRef in_p = LLVMGetParam(k.fn, 0);
    LLVMValueRef out  = LLVMGetParam(k.fn, 1);
    LLVMValueRef n    = LLVMGetParam(k.fn, 2);

    emit_bounds_check(bld, ctx, k.fn, gid, n);

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef val    = gpu_load(&k, in_p, gid_64, "pin", "v");
    return gpu_kernel_store_end(&k, out, gid_64, val, "pout");
}

/**
 * Verify a module and compile it to an HSACO buffer; NULL on failure.
 * @param cg (CMLGPUCodegen*)
 * @param mod (LLVMModuleRef)
 * @param out_size (size_t*)
 * @return (char*)
 */
static char* emit_gpu_code(CMLGPUCodegen* cg, LLVMModuleRef mod, size_t* out_size) {
    char* err = NULL;
    if (LLVMVerifyModule(mod, LLVMReturnStatusAction, &err) != 0) {
        LOG_ERROR("GPU codegen: Module verification failed: %s", err ? err : "unknown");
        LLVMDisposeMessage(err);
        return NULL;
    }
    LLVMDisposeMessage(err);

    LLVMTargetRef target = NULL;
    err                  = NULL;
    if (LLVMGetTargetFromTriple(cg->target_triple, &target, &err) != 0) {
        LOG_ERROR("GPU codegen: Failed to get target for '%s': %s", cg->target_triple,
                  err ? err : "unknown");
        LLVMDisposeMessage(err);
        return NULL;
    }

    LLVMTargetMachineRef tm =
        LLVMCreateTargetMachine(target, cg->target_triple, cg->target_cpu, "",
                                LLVMCodeGenLevelDefault, LLVMRelocDefault, LLVMCodeModelDefault);

    if (!tm) {
        LOG_ERROR("GPU codegen: Failed to create target machine");
        return NULL;
    }

    LLVMMemoryBufferRef buf = NULL;
    err                     = NULL;
    if (LLVMTargetMachineEmitToMemoryBuffer(tm, mod, LLVMObjectFile, &err, &buf) != 0) {
        LOG_ERROR("GPU codegen: Emission failed: %s", err ? err : "unknown");
        LLVMDisposeMessage(err);
        LLVMDisposeTargetMachine(tm);
        return NULL;
    }

    size_t size      = LLVMGetBufferSize(buf);
    const char* data = LLVMGetBufferStart(buf);

    char* result = cml_malloc(size + 1);
    if (!result) {
        LLVMDisposeMemoryBuffer(buf);
        LLVMDisposeTargetMachine(tm);
        return NULL;
    }
    memcpy(result, data, size);
    result[size] = '\0';

    if (out_size)
        *out_size = size;

    LLVMDisposeMemoryBuffer(buf);
    LLVMDisposeTargetMachine(tm);

    LOG_DEBUG("GPU codegen: Emitted %zu bytes of HSACO code", size);

    return result;
}

/**
 * True for element-wise binary ops (arithmetic, comparisons) handled by the binary builder.
 * @param type (UOpType)
 * @return (bool)
 */
static bool is_binary_op(UOpType type) {
    return type == UOP_ADD || type == UOP_SUB || type == UOP_MUL || type == UOP_DIV ||
           type == UOP_MAX || type == UOP_CMPLT || type == UOP_POW || type == UOP_IDIV ||
           type == UOP_MOD || type == UOP_MINIMUM || type == UOP_CMPGT || type == UOP_CMPGE ||
           type == UOP_CMPLE || type == UOP_CMPNE || type == UOP_CMPEQ;
}

/**
 * True for element-wise unary ops (activations, math) handled by the unary builder.
 * @param type (UOpType)
 * @return (bool)
 */
static bool is_unary_op(UOpType type) {
    return type == UOP_NEG || type == UOP_EXP || type == UOP_LOG || type == UOP_SQRT ||
           type == UOP_ABS || type == UOP_SIN || type == UOP_COS || type == UOP_TAN ||
           type == UOP_RECIP || type == UOP_SIGMOID || type == UOP_TANH || type == UOP_ELU ||
           type == UOP_SELU || type == UOP_MISH || type == UOP_SILU || type == UOP_HARDSWISH ||
           type == UOP_GELU || type == UOP_QUICK_GELU || type == UOP_LEAKY_RELU ||
           type == UOP_HARD_SIGMOID || type == UOP_HARD_TANH || type == UOP_RELU6 ||
           type == UOP_SQUARE || type == UOP_RSQRT || type == UOP_EXP2 || type == UOP_LOG2 ||
           type == UOP_FLOOR || type == UOP_CEIL || type == UOP_SIGN;
}

/**
 * Allocate device memory and copy `numel` host floats to it; returns the device ptr or NULL.
 * @param cg (CMLGPUCodegen*)
 * @param host_data (float*)
 * @param numel (size_t)
 * @return (void*)
 */
static void* gpu_upload(CMLGPUCodegen* cg, float* host_data, size_t numel) {
    if (numel > SIZE_MAX / sizeof(float))
        return NULL;
    size_t size         = numel * sizeof(float);
    hipDeviceptr_t dptr = cml_rocm_malloc(cg->rocm, size);
    if (!dptr)
        return NULL;
    if (cml_rocm_memcpy_h2d(cg->rocm, dptr, host_data, size) != 0) {
        cml_rocm_free(cg->rocm, dptr);
        return NULL;
    }
    return dptr;
}

/**
 * Allocate `numel` device floats initialized to `fill_val`; returns the device pointer or NULL.
 * @param cg (CMLGPUCodegen*)
 * @param numel (size_t)
 * @param fill_val (float)
 * @return (void*)
 */
static void* gpu_alloc_filled(CMLGPUCodegen* cg, size_t numel, float fill_val) {
    float* buf = cml_calloc(numel ? numel : 1, sizeof(float));
    if (!buf)
        return NULL;
    for (size_t i = 0; i < numel; i++)
        buf[i] = fill_val;
    void* dptr = gpu_upload(cg, buf, numel);
    cml_free(buf);
    return dptr;
}

/**
 * Copy `numel` floats from device memory back to host; returns the backend status.
 * @param cg (CMLGPUCodegen*)
 * @param dptr (void*)
 * @param host_data (float*)
 * @param numel (size_t)
 * @return (int)
 */
static int gpu_download(CMLGPUCodegen* cg, void* dptr, float* host_data, size_t numel) {
    size_t size = numel * sizeof(float);
    return cml_rocm_memcpy_d2h(cg->rocm, host_data, dptr, size);
}

/**
 * Free a device allocation on the active backend.
 * @param cg (CMLGPUCodegen*)
 * @param dptr (void*)
 * @return (void)
 */
static void gpu_free(CMLGPUCodegen* cg, void* dptr) {
    if (!dptr)
        return;
    cml_rocm_free(cg->rocm, dptr);
}

/**
 * Block until the active backend's queued work completes.
 * @param cg (CMLGPUCodegen*)
 * @return (int)
 */
static int gpu_sync(CMLGPUCodegen* cg) { return cml_rocm_synchronize(cg->rocm); }

/**
 * True when `t` is a dense float32 buffer whose element count fits the kernels' i32 indexing.
 * @param t Tensor*
 * @return bool
 */
static bool gpu_tensor_ok(const Tensor* t) {
    return t && t->dtype == DTYPE_FLOAT32 && t->numel <= (size_t)INT32_MAX && t->is_contiguous &&
           t->storage_offset == 0;
}

/**
 * Check that a node's dtypes, shapes, and params match what the generated GPU kernel computes.
 * @param node struct IRNode*
 * @return bool
 */
static bool gpu_node_supported(struct IRNode* node) {
    Tensor* out  = node->output;
    UOpType type = node->type;
    if (!gpu_tensor_ok(out) || out->numel == 0)
        return false;
    for (int i = 0; i < node->num_inputs; i++)
        if (!gpu_tensor_ok(node->inputs[i]))
            return false;

    if (is_binary_op(type) || is_unary_op(type) || type == UOP_WHERE || type == UOP_EXPAND) {
        int arity = type == UOP_WHERE ? 3 : is_binary_op(type) ? 2 : 1;
        if (node->num_inputs < arity)
            return false;
        for (int i = 0; i < arity; i++)
            if (!cml_gpu_modulo_bcast_ok(node->inputs[i], out))
                return false;
        return true;
    }
    if (cml_gpu_is_full_reduce(type))
        return node->num_inputs >= 1 && out->numel == 1 && node->inputs[0]->numel > 0;
    if (type == UOP_MATMUL) {
        if (node->num_inputs < 2)
            return false;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        return a->ndim == 2 && b->ndim == 2 && a->shape[1] == b->shape[0] &&
               out->numel == (size_t)a->shape[0] * (size_t)b->shape[1];
    }
    if (type == UOP_CONV2D) {
        Conv2DParams* cp = (Conv2DParams*)node->params;
        if (!cp || node->num_inputs < 2 || cp->groups > 1)
            return false;
        if (cp->dilation && (cp->dilation[0] != 1 || cp->dilation[1] != 1))
            return false;
        Tensor* in = node->inputs[0];
        Tensor* w  = node->inputs[1];
        if (in->ndim != 4 || w->ndim != 4 || out->ndim != 4 || w->shape[1] != in->shape[1] ||
            out->shape[0] != in->shape[0] || out->shape[1] != w->shape[0])
            return false;
        if (node->num_inputs >= 3 && node->inputs[2] &&
            node->inputs[2]->numel != (size_t)w->shape[0])
            return false;
        return true;
    }
    if (type == UOP_GATHER) {
        if (node->num_inputs < 2)
            return false;
        Tensor* in      = node->inputs[0];
        Tensor* idx     = node->inputs[1];
        GatherParams* p = (GatherParams*)node->params;
        int dim         = p ? p->dim : -1;
        if (dim < 0)
            dim += in->ndim;
        if (in->ndim != 2 || idx->ndim != 1 || dim != 1 || !idx->data ||
            out->numel != (size_t)in->shape[0] || idx->numel < out->numel)
            return false;
        const float* iv = (const float*)idx->data;
        for (size_t i = 0; i < out->numel; i++)
            if (!(iv[i] >= 0.0f && iv[i] < (float)in->shape[1]))
                return false;
        return true;
    }
    if (type == UOP_PERMUTE) {
        PermuteParams* p = (PermuteParams*)node->params;
        return p && p->perm && p->num_dims == 2 && p->perm[0] == 1 && p->perm[1] == 0;
    }
    if (type == UOP_RESHAPE)
        return node->num_inputs >= 1 && node->inputs[0]->numel == out->numel;
    return true;
}

/**
 * Wait for the launched kernel and copy its output back into `out`.
 * @param cg CMLGPUCodegen*
 * @param d_out void*
 * @param out Tensor*
 * @return int
 */
static int gpu_finish(CMLGPUCodegen* cg, void* d_out, Tensor* out) {
    if (gpu_sync(cg) != 0)
        return -1;
    return gpu_download(cg, d_out, (float*)out->data, out->numel) == 0 ? 0 : -1;
}

/**
 * JIT-compile @p modp and launch one grid over @p numel, always disposing the module.
 * @param cg (CMLGPUCodegen*)
 * @param modp (LLVMModuleRef*)
 * @param fn_name (const char*)
 * @param numel (int)
 * @param args (void**)
 * @param num_args (int)
 * @return (int)
 */
static int gpu_compile_and_launch(CMLGPUCodegen* cg, LLVMModuleRef* modp, const char* fn_name,
                                  int numel, void** args, int num_args) {
    size_t code_size = 0;
    char* code       = emit_gpu_code(cg, *modp, &code_size);
    LLVMDisposeModule(*modp);
    *modp = NULL;
    if (!code)
        return -1;

    cml_process_replay_record(fn_name, code, code_size);

    int block_size = cg->default_block_size;
    int grid_size  = (numel + block_size - 1) / block_size;

    int result = -1;

    CMLROCmKernel* kernel = cml_rocm_compile_hsaco(cg->rocm, code, fn_name);
    if (kernel) {
        kernel->grid_dim[0]  = grid_size;
        kernel->grid_dim[1]  = 1;
        kernel->grid_dim[2]  = 1;
        kernel->block_dim[0] = block_size;
        kernel->block_dim[1] = 1;
        kernel->block_dim[2] = 1;
        result               = cml_rocm_launch_kernel(cg->rocm, kernel, args, num_args);
        cml_rocm_kernel_free(cg->rocm, kernel);
    }

    cml_free(code);
    return result;
}

/**
 * Execute one IR node on the GPU, or on the CPU when the node is unsupported.
 * @param cg (CMLGPUCodegen*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int gpu_execute_node(CMLGPUCodegen* cg, struct IRNode* node) {
    if (!node || !node->output)
        return -1;

    Tensor* out  = node->output;
    UOpType type = node->type;

    if (type == UOP_STRIDE || type == UOP_SLICE || !gpu_node_supported(node)) {
        return cpu_execute_node(node);
    }

    if (!out->data && out->numel > 0) {
        size_t size = out->numel * sizeof(float);
        out->data   = cml_buffer_cache_alloc(size);
        if (!out->data) {
            LOG_ERROR("GPU codegen: Failed to allocate output tensor");
            return -1;
        }
        out->owns_data         = true;
        out->from_buffer_cache = true;
    }

    char fn_name[64];
    snprintf(fn_name, sizeof(fn_name), "gpu_k%d", cg->kernel_count++);

    LLVMContextRef ctx = LLVMContextCreate();
    LLVMModuleRef mod  = NULL;

    if (is_binary_op(type)) {
        mod = gpu_build_binary_op(ctx, type, fn_name, cg);
    } else if (is_unary_op(type)) {
        const ClampParams* cp = (const ClampParams*)node->params;
        float param           = type == UOP_ELU          ? (cp ? cp->min_val : 1.0f)
                                : type == UOP_LEAKY_RELU ? (cp ? cp->min_val : 0.01f)
                                                         : 0.0f;
        mod                   = gpu_build_unary_op(ctx, type, fn_name, param, cg);
    } else if (cml_gpu_is_full_reduce(type)) {
        mod = gpu_build_reduction(ctx, type, fn_name, cg);
    } else if (type == UOP_MATMUL) {
        mod = gpu_build_matmul(ctx, fn_name, cg);
    } else if (type == UOP_CONV2D) {
        mod = gpu_build_conv2d(ctx, fn_name, cg);
    } else if (type == UOP_FILL) {
        FillParams* p  = (FillParams*)node->params;
        float fill_val = p ? p->value : 0.0f;
        mod            = gpu_build_fill_op(ctx, fn_name, fill_val, cg);
    } else if (type == UOP_WHERE) {
        mod = gpu_build_where_op(ctx, fn_name, cg);
    } else if (type == UOP_GATHER) {
        mod = gpu_build_gather_op(ctx, fn_name, cg);
    } else if (type == UOP_PERMUTE) {
        if (node->num_inputs >= 1 && node->inputs[0] && node->inputs[0]->ndim == 2) {
            mod = gpu_build_permute_2d(ctx, fn_name, cg);
        } else {
            LLVMContextDispose(ctx);
            return cpu_execute_node(node);
        }
    } else if (type == UOP_RESHAPE) {
        mod = gpu_build_reshape_op(ctx, fn_name, cg);
    } else if (type == UOP_EXPAND) {
        mod = gpu_build_expand_op(ctx, fn_name, cg);
    } else {
        LOG_DEBUG("GPU codegen: Unsupported op %d, falling back to CPU", type);
        LLVMContextDispose(ctx);
        return cpu_execute_node(node);
    }

    if (!mod) {
        LLVMContextDispose(ctx);
        return cpu_execute_node(node);
    }

    int result = -1;
    int n_in   = 1;
    if (type == UOP_FILL)
        n_in = 0;
    else if (type == UOP_WHERE)
        n_in = 3;
    else if (is_binary_op(type) || type == UOP_MATMUL || type == UOP_CONV2D || type == UOP_GATHER)
        n_in = 2;
    if (node->num_inputs < n_in)
        goto fallback;
    for (int i = 0; i < n_in; i++)
        if (!node->inputs[i]->data)
            goto fallback;

    void* bufs[4];
    int n_bufs = 0;
    for (; n_bufs < n_in; n_bufs++)
        bufs[n_bufs] =
            gpu_upload(cg, (float*)node->inputs[n_bufs]->data, node->inputs[n_bufs]->numel);

    int32_t dims[GPU_MAX_KERNEL_PARAMS] = {(int32_t)out->numel};
    int n_dims                          = 1;
    int grid                            = dims[0];
    float init                          = 0.0f;
    if (cml_gpu_is_full_reduce(type)) {
        grid = dims[0] = (int32_t)node->inputs[0]->numel;
        init           = type == UOP_MIN_REDUCE   ? INFINITY
                         : type == UOP_MAX_REDUCE ? -INFINITY
                         : type == UOP_PROD       ? 1.0f
                                                  : 0.0f;
    } else if (type == UOP_MATMUL) {
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        dims[0]   = (int32_t)a->shape[0];
        dims[1]   = (int32_t)b->shape[1];
        dims[2]   = (int32_t)a->shape[1];
        n_dims    = 3;
        grid      = dims[0] * dims[1];
    } else if (type == UOP_CONV2D) {
        Conv2DParams* cp = (Conv2DParams*)node->params;
        Tensor* in       = node->inputs[0];
        Tensor* w        = node->inputs[1];
        Tensor* bias     = node->num_inputs >= 3 ? node->inputs[2] : NULL;
        bufs[n_bufs++]   = bias && bias->data ? gpu_upload(cg, (float*)bias->data, bias->numel)
                                              : gpu_alloc_filled(cg, w->shape[0], 0.0f);
        int32_t vals[]   = {(int32_t)in->shape[0],
                            (int32_t)in->shape[1],
                            (int32_t)in->shape[2],
                            (int32_t)in->shape[3],
                            (int32_t)w->shape[0],
                            (int32_t)out->shape[2],
                            (int32_t)out->shape[3],
                            (int32_t)w->shape[2],
                            (int32_t)w->shape[3],
                          cp->stride ? (int32_t)cp->stride[0] : 1,
                          cp->stride ? (int32_t)cp->stride[1] : 1,
                          cp->padding ? (int32_t)cp->padding[0] : 0,
                          cp->padding ? (int32_t)cp->padding[1] : 0};
        memcpy(dims, vals, sizeof(vals));
        n_dims = 13;
        grid   = dims[0] * dims[4] * dims[5] * dims[6];
    } else if (type == UOP_GATHER) {
        dims[1] = (int32_t)node->inputs[0]->shape[1];
        n_dims  = 2;
    } else if (type == UOP_PERMUTE) {
        dims[0] = (int32_t)node->inputs[0]->shape[0];
        dims[1] = (int32_t)node->inputs[0]->shape[1];
        n_dims  = 2;
        grid    = dims[0] * dims[1];
    } else if (type != UOP_RESHAPE) {
        for (int i = 0; i < n_in; i++)
            dims[n_dims++] = (int32_t)node->inputs[i]->numel;
    }
    bufs[n_bufs++] = gpu_alloc_filled(cg, out->numel, init);

    void* args[GPU_MAX_KERNEL_PARAMS];
    bool have_bufs = true;
    for (int i = 0; i < n_bufs; i++) {
        args[i] = &bufs[i];
        have_bufs &= bufs[i] != NULL;
    }
    for (int i = 0; i < n_dims; i++)
        args[n_bufs + i] = &dims[i];
    if (have_bufs && gpu_compile_and_launch(cg, &mod, fn_name, grid, args, n_bufs + n_dims) == 0)
        result = gpu_finish(cg, bufs[n_bufs - 1], out);
    for (int i = 0; i < n_bufs; i++)
        gpu_free(cg, bufs[i]);

    if (result == 0) {
        LLVMContextDispose(ctx);
        node->is_executed = true;
        out->is_executed  = true;
        return 0;
    }

fallback:
    if (mod)
        LLVMDisposeModule(mod);
    LLVMContextDispose(ctx);
    LOG_DEBUG("GPU codegen: Falling back to CPU for op %d", type);
    return cpu_execute_node(node);
}

/**
 * Execute unexecuted nodes in order up to `target`; -1 at the first one that fails.
 * @param cg (CMLGPUCodegen*)
 * @param ir (CMLGraph_t)
 * @param target (struct IRNode*) - last node to run, NULL for all
 * @return (int)
 */
static int gpu_execute_through(CMLGPUCodegen* cg, CMLGraph_t ir, struct IRNode* target) {
    for (struct IRNode* node = ir->head; node; node = node->next) {
        if (!node->is_executed && gpu_execute_node(cg, node) != 0) {
            LOG_ERROR("GPU codegen: op %d failed on the GPU and on the CPU", (int)node->type);
            return -1;
        }
        if (node == target)
            break;
    }
    return 0;
}

/**
 * Execute every unexecuted node of an IR graph on the GPU, with a CPU fallback per node.
 * @param cg (CMLGPUCodegen*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_gpu_execute(CMLGPUCodegen* cg, CMLGraph_t ir) {
    if (!cg || !ir || !cg->initialized)
        return -1;
    if (gpu_execute_through(cg, ir, NULL) != 0)
        return -1;
    ir->is_executed = true;
    return 0;
}

#endif
