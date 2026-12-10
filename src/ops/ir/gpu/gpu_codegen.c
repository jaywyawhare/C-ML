#ifdef CML_HAS_LLVM_BACKEND

#include "ops/ir/gpu/gpu_codegen.h"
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

static bool g_nvptx_initialized  = false;
static bool g_amdgpu_initialized = false;

/**
 * Register LLVM's NVPTX target/MC/asm-printer once (idempotent).
 * @return (void)
 */
static void init_nvptx_target(void) {
    if (g_nvptx_initialized)
        return;
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
    g_nvptx_initialized = true;
}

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
 * Create an LLVM GPU codegen for CUDA (NVPTX) or ROCm (AMDGPU), wiring the target triple,
 * CPU, and backend handle. NULL if `backend` is NULL or allocation fails.
 * @param target (GPUTarget)
 * @param backend (void*)
 * @return (CMLGPUCodegen*)
 */
CMLGPUCodegen* cml_gpu_codegen_create(GPUTarget target, void* backend) {
    if (!backend)
        return NULL;

    CMLGPUCodegen* cg = cml_calloc(1, sizeof(CMLGPUCodegen));
    if (!cg)
        return NULL;

    cg->target             = target;
    cg->default_block_size = 256;

    if (target == GPU_TARGET_CUDA) {
        init_nvptx_target();
        cg->cuda = (CMLCUDABackend*)backend;
        strncpy(cg->target_triple, "nvptx64-nvidia-cuda", sizeof(cg->target_triple) - 1);
        snprintf(cg->target_cpu, sizeof(cg->target_cpu), "sm_%d%d",
                 cg->cuda->compute_capability_major, cg->cuda->compute_capability_minor);
        LOG_INFO("GPU codegen: CUDA target %s", cg->target_cpu);
    } else {
        init_amdgpu_target();
        cg->rocm = (CMLROCmBackend*)backend;
        strncpy(cg->target_triple, "amdgcn-amd-amdhsa", sizeof(cg->target_triple) - 1);
        strncpy(cg->target_cpu, "gfx900", sizeof(cg->target_cpu) - 1);
        LOG_INFO("GPU codegen: ROCm target %s", cg->target_cpu);
    }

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

#define CC_PTX_KERNEL 71
#define CC_AMDGPU_KERNEL 91

/**
 * Emit the flat global thread id (blockIdx*blockDim + threadIdx) using the target's
 * intrinsics; returns the resulting i32 value.
 * @param bld (LLVMBuilderRef)
 * @param mod (LLVMModuleRef)
 * @param ctx (LLVMContextRef)
 * @param target (GPUTarget)
 * @return (LLVMValueRef)
 */
static LLVMValueRef emit_global_thread_id(LLVMBuilderRef bld, LLVMModuleRef mod, LLVMContextRef ctx,
                                          GPUTarget target) {
    LLVMTypeRef i32 = LLVMInt32TypeInContext(ctx);

    if (target == GPU_TARGET_CUDA) {
        LLVMTypeRef intr_type = LLVMFunctionType(i32, NULL, 0, 0);

        LLVMValueRef tid_fn = LLVMGetNamedFunction(mod, "llvm.nvvm.read.ptx.sreg.tid.x");
        if (!tid_fn)
            tid_fn = LLVMAddFunction(mod, "llvm.nvvm.read.ptx.sreg.tid.x", intr_type);

        LLVMValueRef ctaid_fn = LLVMGetNamedFunction(mod, "llvm.nvvm.read.ptx.sreg.ctaid.x");
        if (!ctaid_fn)
            ctaid_fn = LLVMAddFunction(mod, "llvm.nvvm.read.ptx.sreg.ctaid.x", intr_type);

        LLVMValueRef ntid_fn = LLVMGetNamedFunction(mod, "llvm.nvvm.read.ptx.sreg.ntid.x");
        if (!ntid_fn)
            ntid_fn = LLVMAddFunction(mod, "llvm.nvvm.read.ptx.sreg.ntid.x", intr_type);

        LLVMValueRef tid   = LLVMBuildCall2(bld, intr_type, tid_fn, NULL, 0, "tid");
        LLVMValueRef ctaid = LLVMBuildCall2(bld, intr_type, ctaid_fn, NULL, 0, "ctaid");
        LLVMValueRef ntid  = LLVMBuildCall2(bld, intr_type, ntid_fn, NULL, 0, "ntid");

        LLVMValueRef block_off = LLVMBuildMul(bld, ctaid, ntid, "block_off");
        return LLVMBuildAdd(bld, block_off, tid, "gid");
    } else {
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
}

/**
 * Set the module's target triple, data layout, and kernel calling convention, and add the
 * nvvm.annotations "kernel" metadata on CUDA.
 * @param mod (LLVMModuleRef)
 * @param fn (LLVMValueRef)
 * @param cg (CMLGPUCodegen*)
 * @return (void)
 */
static void configure_gpu_module(LLVMModuleRef mod, LLVMValueRef fn, CMLGPUCodegen* cg) {
    LLVMSetTarget(mod, cg->target_triple);

    if (cg->target == GPU_TARGET_CUDA) {
        LLVMSetDataLayout(mod, "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-"
                               "i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-"
                               "v64:64:64-v128:128:128-n16:32:64");
        LLVMSetFunctionCallConv(fn, CC_PTX_KERNEL);

        LLVMContextRef ctx = LLVMGetModuleContext(mod);
        LLVMValueRef md_vals[3];
        md_vals[0]           = fn;
        md_vals[1]           = LLVMMDStringInContext(ctx, "kernel", 6);
        md_vals[2]           = LLVMConstInt(LLVMInt32TypeInContext(ctx), 1, 0);
        LLVMValueRef md_node = LLVMMDNodeInContext(ctx, md_vals, 3);

        LLVMAddNamedMetadataOperand(mod, "nvvm.annotations", md_node);
    } else {
        LLVMSetDataLayout(mod, "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-"
                               "p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-"
                               "v48:64-v96:128-v192:256-v256:256-v512:512-"
                               "v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7");
        LLVMSetFunctionCallConv(fn, CC_AMDGPU_KERNEL);
    }
}

/**
 * Emit `if (gid < n)` guarding the kernel body: return the body block (builder left
 * positioned there) with the early-return exit block already wired up.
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

static LLVMModuleRef gpu_build_binary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    LLVMTypeRef f32    = LLVMFloatTypeInContext(ctx);
    LLVMTypeRef i32    = LLVMInt32TypeInContext(ctx);
    LLVMTypeRef ptr1   = LLVMPointerTypeInContext(ctx, 1);
    LLVMTypeRef void_t = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef params[] = {ptr1, ptr1, ptr1, i32, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 6, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef in0 = LLVMGetParam(fn, 0);
    LLVMValueRef in1 = LLVMGetParam(fn, 1);
    LLVMValueRef out = LLVMGetParam(fn, 2);
    LLVMValueRef n   = LLVMGetParam(fn, 3);
    LLVMValueRef n0  = LLVMGetParam(fn, 4);
    LLVMValueRef n1  = LLVMGetParam(fn, 5);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, n);

    LLVMValueRef i0 = LLVMBuildURem(bld, gid, n0, "i0");
    LLVMValueRef i1 = LLVMBuildURem(bld, gid, n1, "i1");

    LLVMTypeRef i64     = LLVMInt64TypeInContext(ctx);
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
    case UOP_CMPLT: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOLT, v0, v1, "lt");
        result           = LLVMBuildUIToFP(bld, cmp, f32, "cmplt");
        break;
    }
    case UOP_CMPGT: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOGT, v0, v1, "gt");
        result           = LLVMBuildUIToFP(bld, cmp, f32, "cmpgt");
        break;
    }
    case UOP_CMPGE: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOGE, v0, v1, "ge");
        result           = LLVMBuildUIToFP(bld, cmp, f32, "cmpge");
        break;
    }
    case UOP_CMPLE: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOLE, v0, v1, "le");
        result           = LLVMBuildUIToFP(bld, cmp, f32, "cmple");
        break;
    }
    case UOP_CMPEQ: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealOEQ, v0, v1, "eq");
        result           = LLVMBuildUIToFP(bld, cmp, f32, "cmpeq");
        break;
    }
    case UOP_CMPNE: {
        LLVMValueRef cmp = LLVMBuildFCmp(bld, LLVMRealUNE, v0, v1, "ne");
        result           = LLVMBuildUIToFP(bld, cmp, f32, "cmpne");
        break;
    }
    case UOP_POW: {
        LLVMTypeRef pow_params[] = {f32, f32};
        LLVMTypeRef pow_ft       = LLVMFunctionType(f32, pow_params, 2, 0);
        LLVMValueRef pow_fn      = LLVMGetNamedFunction(mod, "llvm.pow.f32");
        if (!pow_fn)
            pow_fn = LLVMAddFunction(mod, "llvm.pow.f32", pow_ft);
        LLVMValueRef args[] = {v0, v1};
        result              = LLVMBuildCall2(bld, pow_ft, pow_fn, args, 2, "pow");
        break;
    }
    case UOP_IDIV: {
        LLVMValueRef div           = LLVMBuildFDiv(bld, v0, v1, "fdiv");
        LLVMTypeRef floor_params[] = {f32};
        LLVMTypeRef floor_ft       = LLVMFunctionType(f32, floor_params, 1, 0);
        LLVMValueRef floor_fn      = LLVMGetNamedFunction(mod, "llvm.floor.f32");
        if (!floor_fn)
            floor_fn = LLVMAddFunction(mod, "llvm.floor.f32", floor_ft);
        LLVMValueRef floor_args[] = {div};
        result                    = LLVMBuildCall2(bld, floor_ft, floor_fn, floor_args, 1, "idiv");
        break;
    }
    case UOP_MOD:
        result = LLVMBuildFRem(bld, v0, v1, "mod");
        break;
    default:
        LOG_WARNING("GPU codegen: no binary emitter for op %d, deferring to CPU", type);
        LLVMDisposeBuilder(bld);
        LLVMDisposeModule(mod);
        return NULL;
    }

    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, result, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

typedef struct {
    LLVMTypeRef f32, i32, i64, ptr1, void_t;
} GPUTypes;

/**
 * Bundle the common LLVM scalar/pointer/void types used across kernel builders.
 * @param ctx (LLVMContextRef)
 * @return (GPUTypes)
 */
static GPUTypes gpu_types(LLVMContextRef ctx) {
    return (GPUTypes){
        .f32    = LLVMFloatTypeInContext(ctx),
        .i32    = LLVMInt32TypeInContext(ctx),
        .i64    = LLVMInt64TypeInContext(ctx),
        .ptr1   = LLVMPointerTypeInContext(ctx, 1),
        .void_t = LLVMVoidTypeInContext(ctx),
    };
}

/**
 * Build an LLVM module for an element-wise unary kernel: void kernel(ptr in, ptr out, i32 n).
 * NULL if `type` is not a supported unary op.
 * @param ctx (LLVMContextRef)
 * @param type (UOpType)
 * @param fn_name (const char*)
 * @param cg (CMLGPUCodegen*)
 * @return (LLVMModuleRef)
 */
static LLVMModuleRef gpu_build_unary_op(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                        CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 4, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef in   = LLVMGetParam(fn, 0);
    LLVMValueRef out  = LLVMGetParam(fn, 1);
    LLVMValueRef n    = LLVMGetParam(fn, 2);
    LLVMValueRef in_n = LLVMGetParam(fn, 3);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, n);

    LLVMValueRef idx    = LLVMBuildURem(bld, gid, in_n, "idx");
    LLVMValueRef idx_64 = LLVMBuildZExt(bld, idx, i64, "idx_64");
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef gep_in = LLVMBuildGEP2(bld, f32, in, &idx_64, 1, "pin");
    LLVMValueRef val    = LLVMBuildLoad2(bld, f32, gep_in, "val");

#define GPU_INTRINSIC1(name_str, arg, res_name)                                                    \
    do {                                                                                           \
        LLVMTypeRef _params[] = {f32};                                                             \
        LLVMTypeRef _ft       = LLVMFunctionType(f32, _params, 1, 0);                              \
        LLVMValueRef _fn      = LLVMGetNamedFunction(mod, name_str);                               \
        if (!_fn)                                                                                  \
            _fn = LLVMAddFunction(mod, name_str, _ft);                                             \
        LLVMValueRef _args[] = {arg};                                                              \
        result               = LLVMBuildCall2(bld, _ft, _fn, _args, 1, res_name);                  \
    } while (0)

    LLVMValueRef result = NULL;
    switch (type) {
    case UOP_NEG:
        result = LLVMBuildFNeg(bld, val, "neg");
        break;
    case UOP_EXP:
        GPU_INTRINSIC1("llvm.exp.f32", val, "exp");
        break;
    case UOP_LOG:
        GPU_INTRINSIC1("llvm.log.f32", val, "log");
        break;
    case UOP_SQRT:
        GPU_INTRINSIC1("llvm.sqrt.f32", val, "sqrt");
        break;
    case UOP_ABS:
        GPU_INTRINSIC1("llvm.fabs.f32", val, "abs");
        break;
    case UOP_SIN:
        GPU_INTRINSIC1("llvm.sin.f32", val, "sin");
        break;
    case UOP_COS:
        GPU_INTRINSIC1("llvm.cos.f32", val, "cos");
        break;
    case UOP_TAN: {
        LLVMTypeRef ft1_params[] = {f32};
        LLVMTypeRef ft1          = LLVMFunctionType(f32, ft1_params, 1, 0);
        LLVMValueRef sin_fn      = LLVMGetNamedFunction(mod, "llvm.sin.f32");
        if (!sin_fn)
            sin_fn = LLVMAddFunction(mod, "llvm.sin.f32", ft1);
        LLVMValueRef cos_fn = LLVMGetNamedFunction(mod, "llvm.cos.f32");
        if (!cos_fn)
            cos_fn = LLVMAddFunction(mod, "llvm.cos.f32", ft1);
        LLVMValueRef s_args[] = {val};
        LLVMValueRef s        = LLVMBuildCall2(bld, ft1, sin_fn, s_args, 1, "s");
        LLVMValueRef c_args[] = {val};
        LLVMValueRef c        = LLVMBuildCall2(bld, ft1, cos_fn, c_args, 1, "c");
        result                = LLVMBuildFDiv(bld, s, c, "tan");
        break;
    }
    case UOP_RECIP: {
        LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
        result             = LLVMBuildFDiv(bld, one_f, val, "recip");
        break;
    }
    case UOP_SIGMOID: {
        LLVMValueRef neg = LLVMBuildFNeg(bld, val, "neg");
        GPU_INTRINSIC1("llvm.exp.f32", neg, "e");
        LLVMValueRef e     = result;
        LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "denom");
        result             = LLVMBuildFDiv(bld, one_f, denom, "sigmoid");
        break;
    }
    case UOP_TANH: {
        LLVMValueRef two   = LLVMConstReal(f32, 2.0);
        LLVMValueRef two_x = LLVMBuildFMul(bld, two, val, "2x");
        LLVMValueRef neg   = LLVMBuildFNeg(bld, two_x, "neg2x");
        GPU_INTRINSIC1("llvm.exp.f32", neg, "e");
        LLVMValueRef e      = result;
        LLVMValueRef one_f  = LLVMConstReal(f32, 1.0);
        LLVMValueRef denom  = LLVMBuildFAdd(bld, one_f, e, "denom");
        LLVMValueRef sig    = LLVMBuildFDiv(bld, one_f, denom, "sig");
        LLVMValueRef scaled = LLVMBuildFMul(bld, two, sig, "scaled");
        result              = LLVMBuildFSub(bld, scaled, one_f, "tanh");
        break;
    }
    case UOP_ELU: {
        LLVMValueRef alpha = LLVMConstReal(f32, 1.0);
        LLVMValueRef zero  = LLVMConstReal(f32, 0.0);
        LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
        LLVMValueRef cmp   = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        GPU_INTRINSIC1("llvm.exp.f32", val, "expv");
        LLVMValueRef expv       = result;
        LLVMValueRef em1        = LLVMBuildFSub(bld, expv, one_f, "em1");
        LLVMValueRef neg_branch = LLVMBuildFMul(bld, alpha, em1, "aem1");
        result                  = LLVMBuildSelect(bld, cmp, val, neg_branch, "elu");
        break;
    }
    case UOP_SELU: {
        LLVMValueRef scale = LLVMConstReal(f32, 1.0507009873554804934193349852946);
        LLVMValueRef alpha = LLVMConstReal(f32, 1.6732632423543772848170429916717);
        LLVMValueRef zero  = LLVMConstReal(f32, 0.0);
        LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
        LLVMValueRef cmp   = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        GPU_INTRINSIC1("llvm.exp.f32", val, "expv");
        LLVMValueRef expv       = result;
        LLVMValueRef em1        = LLVMBuildFSub(bld, expv, one_f, "em1");
        LLVMValueRef neg_branch = LLVMBuildFMul(bld, alpha, em1, "aem1");
        LLVMValueRef inner      = LLVMBuildSelect(bld, cmp, val, neg_branch, "inner");
        result                  = LLVMBuildFMul(bld, scale, inner, "selu");
        break;
    }
    case UOP_SILU: {
        LLVMValueRef neg_v = LLVMBuildFNeg(bld, val, "neg");
        GPU_INTRINSIC1("llvm.exp.f32", neg_v, "expneg");
        LLVMValueRef expneg = result;
        LLVMValueRef one_f  = LLVMConstReal(f32, 1.0);
        LLVMValueRef denom  = LLVMBuildFAdd(bld, one_f, expneg, "denom");
        result              = LLVMBuildFDiv(bld, val, denom, "silu");
        break;
    }
    case UOP_MISH: {
        GPU_INTRINSIC1("llvm.fabs.f32", val, "absv");
        LLVMValueRef absv    = result;
        LLVMValueRef neg_abs = LLVMBuildFNeg(bld, absv, "negabs");
        GPU_INTRINSIC1("llvm.exp.f32", neg_abs, "ea");
        LLVMValueRef ea     = result;
        LLVMValueRef one_f  = LLVMConstReal(f32, 1.0);
        LLVMValueRef one_ea = LLVMBuildFAdd(bld, one_f, ea, "onea");
        GPU_INTRINSIC1("llvm.log.f32", one_ea, "logea");
        LLVMValueRef log_part = result;
        LLVMValueRef zero     = LLVMConstReal(f32, 0.0);
        LLVMValueRef cmp      = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        LLVMValueRef max_val  = LLVMBuildSelect(bld, cmp, val, zero, "maxv");
        LLVMValueRef sp       = LLVMBuildFAdd(bld, max_val, log_part, "sp");
        LLVMValueRef two      = LLVMConstReal(f32, 2.0);
        LLVMValueRef two_sp   = LLVMBuildFMul(bld, two, sp, "2sp");
        LLVMValueRef neg_2sp  = LLVMBuildFNeg(bld, two_sp, "neg2sp");
        GPU_INTRINSIC1("llvm.exp.f32", neg_2sp, "e2sp");
        LLVMValueRef e2sp    = result;
        LLVMValueRef denom   = LLVMBuildFAdd(bld, one_f, e2sp, "denom");
        LLVMValueRef sig     = LLVMBuildFDiv(bld, one_f, denom, "sig");
        LLVMValueRef scaled  = LLVMBuildFMul(bld, two, sig, "sc");
        LLVMValueRef tanh_sp = LLVMBuildFSub(bld, scaled, one_f, "tsp");
        result               = LLVMBuildFMul(bld, val, tanh_sp, "mish");
        break;
    }
    case UOP_HARDSWISH: {
        LLVMValueRef three     = LLVMConstReal(f32, 3.0);
        LLVMValueRef neg_three = LLVMConstReal(f32, -3.0);
        LLVMValueRef six       = LLVMConstReal(f32, 6.0);
        LLVMValueRef zero      = LLVMConstReal(f32, 0.0);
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
        LLVMValueRef k         = LLVMConstReal(f32, 0.7978845608);
        LLVMValueRef y         = LLVMBuildFMul(bld, k, inner_sum, "y");
        LLVMValueRef two       = LLVMConstReal(f32, 2.0);
        LLVMValueRef one_f     = LLVMConstReal(f32, 1.0);
        LLVMValueRef two_y     = LLVMBuildFMul(bld, two, y, "2y");
        LLVMValueRef neg       = LLVMBuildFNeg(bld, two_y, "neg2y");
        GPU_INTRINSIC1("llvm.exp.f32", neg, "e");
        LLVMValueRef e      = result;
        LLVMValueRef denom  = LLVMBuildFAdd(bld, one_f, e, "denom");
        LLVMValueRef sig    = LLVMBuildFDiv(bld, one_f, denom, "sig");
        LLVMValueRef sc     = LLVMBuildFMul(bld, two, sig, "sc");
        LLVMValueRef tanh_y = LLVMBuildFSub(bld, sc, one_f, "tanhy");
        LLVMValueRef one_pt = LLVMBuildFAdd(bld, one_f, tanh_y, "1pt");
        LLVMValueRef half   = LLVMConstReal(f32, 0.5);
        LLVMValueRef hx     = LLVMBuildFMul(bld, half, val, "hx");
        result              = LLVMBuildFMul(bld, hx, one_pt, "gelu");
        break;
    }
    case UOP_QUICK_GELU: {
        LLVMValueRef k   = LLVMConstReal(f32, 1.702);
        LLVMValueRef kx  = LLVMBuildFMul(bld, k, val, "kx");
        LLVMValueRef neg = LLVMBuildFNeg(bld, kx, "negkx");
        GPU_INTRINSIC1("llvm.exp.f32", neg, "e");
        LLVMValueRef e     = result;
        LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
        LLVMValueRef denom = LLVMBuildFAdd(bld, one_f, e, "denom");
        result             = LLVMBuildFDiv(bld, val, denom, "qgelu");
        break;
    }
    case UOP_LEAKY_RELU: {
        LLVMValueRef zero  = LLVMConstReal(f32, 0.0);
        LLVMValueRef slope = LLVMConstReal(f32, 0.01);
        LLVMValueRef sx    = LLVMBuildFMul(bld, slope, val, "sx");
        LLVMValueRef cmp   = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        result             = LLVMBuildSelect(bld, cmp, val, sx, "leaky");
        break;
    }
    case UOP_HARD_SIGMOID: {
        LLVMValueRef three       = LLVMConstReal(f32, 3.0);
        LLVMValueRef six         = LLVMConstReal(f32, 6.0);
        LLVMValueRef zero        = LLVMConstReal(f32, 0.0);
        LLVMValueRef one_f       = LLVMConstReal(f32, 1.0);
        LLVMValueRef xp3         = LLVMBuildFAdd(bld, val, three, "xp3");
        LLVMValueRef s           = LLVMBuildFDiv(bld, xp3, six, "s");
        LLVMTypeRef bin_params[] = {f32, f32};
        LLVMTypeRef bin_ft       = LLVMFunctionType(f32, bin_params, 2, 0);
        LLVMValueRef maxn        = LLVMGetNamedFunction(mod, "llvm.maxnum.f32");
        if (!maxn)
            maxn = LLVMAddFunction(mod, "llvm.maxnum.f32", bin_ft);
        LLVMValueRef minn = LLVMGetNamedFunction(mod, "llvm.minnum.f32");
        if (!minn)
            minn = LLVMAddFunction(mod, "llvm.minnum.f32", bin_ft);
        LLVMValueRef mx_args[] = {s, zero};
        LLVMValueRef mx        = LLVMBuildCall2(bld, bin_ft, maxn, mx_args, 2, "mx");
        LLVMValueRef mn_args[] = {mx, one_f};
        result                 = LLVMBuildCall2(bld, bin_ft, minn, mn_args, 2, "hsig");
        break;
    }
    case UOP_HARD_TANH: {
        LLVMValueRef lo = LLVMConstReal(f32, -1.0);
        LLVMValueRef hi = LLVMConstReal(f32, 1.0);
        LLVMValueRef lt = LLVMBuildFCmp(bld, LLVMRealOLT, val, lo, "lt");
        LLVMValueRef t1 = LLVMBuildSelect(bld, lt, lo, val, "t1");
        LLVMValueRef gt = LLVMBuildFCmp(bld, LLVMRealOGT, t1, hi, "gt");
        result          = LLVMBuildSelect(bld, gt, hi, t1, "htanh");
        break;
    }
    case UOP_RELU6: {
        LLVMValueRef lo = LLVMConstReal(f32, 0.0);
        LLVMValueRef hi = LLVMConstReal(f32, 6.0);
        LLVMValueRef lt = LLVMBuildFCmp(bld, LLVMRealOLT, val, lo, "lt");
        LLVMValueRef t1 = LLVMBuildSelect(bld, lt, lo, val, "t1");
        LLVMValueRef gt = LLVMBuildFCmp(bld, LLVMRealOGT, t1, hi, "gt");
        result          = LLVMBuildSelect(bld, gt, hi, t1, "relu6");
        break;
    }
    case UOP_SQUARE:
        result = LLVMBuildFMul(bld, val, val, "square");
        break;
    case UOP_RSQRT: {
        GPU_INTRINSIC1("llvm.sqrt.f32", val, "sq");
        LLVMValueRef sq    = result;
        LLVMValueRef one_f = LLVMConstReal(f32, 1.0);
        result             = LLVMBuildFDiv(bld, one_f, sq, "rsqrt");
        break;
    }
    case UOP_EXP2:
        GPU_INTRINSIC1("llvm.exp2.f32", val, "exp2");
        break;
    case UOP_LOG2:
        GPU_INTRINSIC1("llvm.log2.f32", val, "log2");
        break;
    case UOP_FLOOR:
        GPU_INTRINSIC1("llvm.floor.f32", val, "floor");
        break;
    case UOP_CEIL:
        GPU_INTRINSIC1("llvm.ceil.f32", val, "ceil");
        break;
    case UOP_SIGN: {
        LLVMValueRef zero        = LLVMConstReal(f32, 0.0);
        LLVMValueRef one_f       = LLVMConstReal(f32, 1.0);
        LLVMValueRef neg_one     = LLVMConstReal(f32, -1.0);
        LLVMValueRef gt0         = LLVMBuildFCmp(bld, LLVMRealOGT, val, zero, "gt0");
        LLVMValueRef lt0         = LLVMBuildFCmp(bld, LLVMRealOLT, val, zero, "lt0");
        LLVMValueRef neg_or_zero = LLVMBuildSelect(bld, lt0, neg_one, zero, "noz");
        result                   = LLVMBuildSelect(bld, gt0, one_f, neg_or_zero, "sign");
        break;
    }
    default:
        LOG_WARNING("GPU codegen: no unary emitter for op %d, deferring to CPU", type);
        LLVMDisposeBuilder(bld);
        LLVMDisposeModule(mod);
        return NULL;
    }

#undef GPU_INTRINSIC1

    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, result, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_fill_op(LLVMContextRef ctx, const char* fn_name, float fill_value,
                                       CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 2, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef out = LLVMGetParam(fn, 0);
    LLVMValueRef n   = LLVMGetParam(fn, 1);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, n);

    LLVMValueRef gid_64  = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef val     = LLVMConstReal(f32, (double)fill_value);
    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, val, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_where_op(LLVMContextRef ctx, const char* fn_name,
                                        CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, ptr1, ptr1, i32, i32, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 8, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef cond_p = LLVMGetParam(fn, 0);
    LLVMValueRef a      = LLVMGetParam(fn, 1);
    LLVMValueRef b      = LLVMGetParam(fn, 2);
    LLVMValueRef out    = LLVMGetParam(fn, 3);
    LLVMValueRef n      = LLVMGetParam(fn, 4);
    LLVMValueRef cn     = LLVMGetParam(fn, 5);
    LLVMValueRef an     = LLVMGetParam(fn, 6);
    LLVMValueRef bn     = LLVMGetParam(fn, 7);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, n);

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

    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, result, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_reduction(LLVMContextRef ctx, UOpType type, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 3, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef in_p  = LLVMGetParam(fn, 0);
    LLVMValueRef out_p = LLVMGetParam(fn, 1);
    LLVMValueRef n     = LLVMGetParam(fn, 2);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, n);

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef gep_in = LLVMBuildGEP2(bld, f32, in_p, &gid_64, 1, "pin");
    LLVMValueRef val    = LLVMBuildLoad2(bld, f32, gep_in, "val");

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
        LLVMBasicBlockRef loop_bb = LLVMAppendBasicBlockInContext(ctx, fn, "cas_loop");
        LLVMBasicBlockRef done_bb = LLVMAppendBasicBlockInContext(ctx, fn, "cas_done");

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
    return mod;
}

static LLVMModuleRef gpu_build_matmul(LLVMContextRef ctx, const char* fn_name, CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, ptr1, i32, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 6, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef A = LLVMGetParam(fn, 0);
    LLVMValueRef B = LLVMGetParam(fn, 1);
    LLVMValueRef C = LLVMGetParam(fn, 2);
    LLVMValueRef M = LLVMGetParam(fn, 3);
    LLVMValueRef N = LLVMGetParam(fn, 4);
    LLVMValueRef K = LLVMGetParam(fn, 5);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid   = emit_global_thread_id(bld, mod, ctx, cg->target);
    LLVMValueRef total = LLVMBuildMul(bld, M, N, "total");
    emit_bounds_check(bld, ctx, fn, gid, total);

    LLVMValueRef row = LLVMBuildUDiv(bld, gid, N, "row");
    LLVMValueRef col = LLVMBuildURem(bld, gid, N, "col");

    LLVMBasicBlockRef k_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "k.hdr");
    LLVMBasicBlockRef k_body = LLVMAppendBasicBlockInContext(ctx, fn, "k.body");
    LLVMBasicBlockRef k_exit = LLVMAppendBasicBlockInContext(ctx, fn, "k.exit");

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
    LLVMValueRef a_gep   = LLVMBuildGEP2(bld, f32, A, &rk_k_64, 1, "A.p");
    LLVMValueRef a_val   = LLVMBuildLoad2(bld, f32, a_gep, "A.v");

    LLVMValueRef kn      = LLVMBuildMul(bld, k_i, N, "kn");
    LLVMValueRef kn_c    = LLVMBuildAdd(bld, kn, col, "kn_c");
    LLVMValueRef kn_c_64 = LLVMBuildZExt(bld, kn_c, i64, "kn_c_64");
    LLVMValueRef b_gep   = LLVMBuildGEP2(bld, f32, B, &kn_c_64, 1, "B.p");
    LLVMValueRef b_val   = LLVMBuildLoad2(bld, f32, b_gep, "B.v");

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
    LLVMValueRef c_gep   = LLVMBuildGEP2(bld, f32, C, &rc_c_64, 1, "C.p");
    LLVMBuildStore(bld, acc, c_gep);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_conv2d(LLVMContextRef ctx, const char* fn_name, CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, ptr1, ptr1, i32, i32, i32, i32, i32,
                            i32,  i32,  i32,  i32,  i32, i32, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 17, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef p_input  = LLVMGetParam(fn, 0);
    LLVMValueRef p_weight = LLVMGetParam(fn, 1);
    LLVMValueRef p_bias   = LLVMGetParam(fn, 2);
    LLVMValueRef p_output = LLVMGetParam(fn, 3);
    LLVMValueRef p_batch  = LLVMGetParam(fn, 4);
    LLVMValueRef p_in_c   = LLVMGetParam(fn, 5);
    LLVMValueRef p_in_h   = LLVMGetParam(fn, 6);
    LLVMValueRef p_in_w   = LLVMGetParam(fn, 7);
    LLVMValueRef p_out_c  = LLVMGetParam(fn, 8);
    LLVMValueRef p_out_h  = LLVMGetParam(fn, 9);
    LLVMValueRef p_out_w  = LLVMGetParam(fn, 10);
    LLVMValueRef p_kh     = LLVMGetParam(fn, 11);
    LLVMValueRef p_kw     = LLVMGetParam(fn, 12);
    LLVMValueRef p_sh     = LLVMGetParam(fn, 13);
    LLVMValueRef p_sw     = LLVMGetParam(fn, 14);
    LLVMValueRef p_ph     = LLVMGetParam(fn, 15);
    LLVMValueRef p_pw     = LLVMGetParam(fn, 16);

    (void)p_batch;

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);

    LLVMValueRef oc_oh    = LLVMBuildMul(bld, p_out_c, p_out_h, "oc_oh");
    LLVMValueRef oc_oh_ow = LLVMBuildMul(bld, oc_oh, p_out_w, "oc_oh_ow");
    LLVMValueRef total    = LLVMBuildMul(bld, p_batch, oc_oh_ow, "total");
    emit_bounds_check(bld, ctx, fn, gid, total);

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
    LLVMValueRef bias_gep = LLVMBuildGEP2(bld, f32, p_bias, &oc_64, 1, "bias_p");
    LLVMValueRef bias_val = LLVMBuildLoad2(bld, f32, bias_gep, "bias_v");

    LLVMValueRef in_hw    = LLVMBuildMul(bld, p_in_h, p_in_w, "in_hw");
    LLVMValueRef in_c_hw  = LLVMBuildMul(bld, p_in_c, in_hw, "in_c_hw");
    LLVMValueRef kh_kw    = LLVMBuildMul(bld, p_kh, p_kw, "kh_kw");
    LLVMValueRef ic_kh_kw = LLVMBuildMul(bld, p_in_c, kh_kw, "ic_kh_kw");

    LLVMBasicBlockRef ic_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "ic.hdr");
    LLVMBasicBlockRef ic_body = LLVMAppendBasicBlockInContext(ctx, fn, "ic.body");
    LLVMBasicBlockRef ic_exit = LLVMAppendBasicBlockInContext(ctx, fn, "ic.exit");
    LLVMBasicBlockRef body_bb = LLVMGetInsertBlock(bld);

    LLVMBuildBr(bld, ic_hdr);

    LLVMPositionBuilderAtEnd(bld, ic_hdr);
    LLVMValueRef ic_phi  = LLVMBuildPhi(bld, i32, "ic");
    LLVMValueRef acc_ic  = LLVMBuildPhi(bld, f32, "acc_ic");
    LLVMValueRef ic_cond = LLVMBuildICmp(bld, LLVMIntULT, ic_phi, p_in_c, "ic.cond");
    LLVMBuildCondBr(bld, ic_cond, ic_body, ic_exit);

    LLVMPositionBuilderAtEnd(bld, ic_body);

    LLVMBasicBlockRef kh_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "kh.hdr");
    LLVMBasicBlockRef kh_body = LLVMAppendBasicBlockInContext(ctx, fn, "kh.body");
    LLVMBasicBlockRef kh_exit = LLVMAppendBasicBlockInContext(ctx, fn, "kh.exit");

    LLVMBuildBr(bld, kh_hdr);

    LLVMPositionBuilderAtEnd(bld, kh_hdr);
    LLVMValueRef kh_phi  = LLVMBuildPhi(bld, i32, "kh");
    LLVMValueRef acc_kh  = LLVMBuildPhi(bld, f32, "acc_kh");
    LLVMValueRef kh_cond = LLVMBuildICmp(bld, LLVMIntULT, kh_phi, p_kh, "kh.cond");
    LLVMBuildCondBr(bld, kh_cond, kh_body, kh_exit);

    LLVMPositionBuilderAtEnd(bld, kh_body);

    LLVMBasicBlockRef kw_hdr  = LLVMAppendBasicBlockInContext(ctx, fn, "kw.hdr");
    LLVMBasicBlockRef kw_body = LLVMAppendBasicBlockInContext(ctx, fn, "kw.body");
    LLVMBasicBlockRef kw_exit = LLVMAppendBasicBlockInContext(ctx, fn, "kw.exit");
    LLVMBasicBlockRef kw_pad  = LLVMAppendBasicBlockInContext(ctx, fn, "kw.pad");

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

    LLVMBasicBlockRef kw_load = LLVMAppendBasicBlockInContext(ctx, fn, "kw.load");
    LLVMBuildCondBr(bld, in_bounds, kw_load, kw_pad);

    LLVMPositionBuilderAtEnd(bld, kw_load);

    LLVMValueRef b_off     = LLVMBuildMul(bld, b_val, in_c_hw, "b_off");
    LLVMValueRef ic_off    = LLVMBuildMul(bld, ic_phi, in_hw, "ic_off");
    LLVMValueRef ih_off    = LLVMBuildMul(bld, ih_val, p_in_w, "ih_off");
    LLVMValueRef in_idx    = LLVMBuildAdd(bld, b_off, ic_off, "in1");
    in_idx                 = LLVMBuildAdd(bld, in_idx, ih_off, "in2");
    in_idx                 = LLVMBuildAdd(bld, in_idx, iw_val, "in_idx");
    LLVMValueRef in_idx_64 = LLVMBuildZExt(bld, in_idx, i64, "in_idx_64");
    LLVMValueRef in_gep    = LLVMBuildGEP2(bld, f32, p_input, &in_idx_64, 1, "in_p");
    LLVMValueRef in_val    = LLVMBuildLoad2(bld, f32, in_gep, "in_v");

    LLVMValueRef oc_w_off = LLVMBuildMul(bld, oc_val, ic_kh_kw, "oc_w_off");
    LLVMValueRef ic_w_off = LLVMBuildMul(bld, ic_phi, kh_kw, "ic_w_off");
    LLVMValueRef kh_w_off = LLVMBuildMul(bld, kh_phi, p_kw, "kh_w_off");
    LLVMValueRef w_idx    = LLVMBuildAdd(bld, oc_w_off, ic_w_off, "w1");
    w_idx                 = LLVMBuildAdd(bld, w_idx, kh_w_off, "w2");
    w_idx                 = LLVMBuildAdd(bld, w_idx, kw_phi, "w_idx");
    LLVMValueRef w_idx_64 = LLVMBuildZExt(bld, w_idx, i64, "w_idx_64");
    LLVMValueRef w_gep    = LLVMBuildGEP2(bld, f32, p_weight, &w_idx_64, 1, "w_p");
    LLVMValueRef w_val    = LLVMBuildLoad2(bld, f32, w_gep, "w_v");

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
    LLVMValueRef gid_64  = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef out_gep = LLVMBuildGEP2(bld, f32, p_output, &gid_64, 1, "out_p");
    LLVMBuildStore(bld, acc_ic, out_gep);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_gather_op(LLVMContextRef ctx, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, ptr1, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 5, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef input   = LLVMGetParam(fn, 0);
    LLVMValueRef indices = LLVMGetParam(fn, 1);
    LLVMValueRef out     = LLVMGetParam(fn, 2);
    LLVMValueRef N       = LLVMGetParam(fn, 3);
    LLVMValueRef C_val   = LLVMGetParam(fn, 4);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, N);

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef gep_idx = LLVMBuildGEP2(bld, f32, indices, &gid_64, 1, "pidx");
    LLVMValueRef idx_f   = LLVMBuildLoad2(bld, f32, gep_idx, "idx_f");
    LLVMValueRef idx     = LLVMBuildFPToSI(bld, idx_f, i32, "idx");

    LLVMValueRef row       = LLVMBuildMul(bld, gid, C_val, "row");
    LLVMValueRef offset    = LLVMBuildAdd(bld, row, idx, "offset");
    LLVMValueRef offset_64 = LLVMBuildZExt(bld, offset, i64, "offset_64");

    LLVMValueRef gep_in = LLVMBuildGEP2(bld, f32, input, &offset_64, 1, "pin");
    LLVMValueRef val    = LLVMBuildLoad2(bld, f32, gep_in, "val");

    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, val, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_permute_2d(LLVMContextRef ctx, const char* fn_name,
                                          CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 4, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef in_p = LLVMGetParam(fn, 0);
    LLVMValueRef out  = LLVMGetParam(fn, 1);
    LLVMValueRef rows = LLVMGetParam(fn, 2);
    LLVMValueRef cols = LLVMGetParam(fn, 3);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid   = emit_global_thread_id(bld, mod, ctx, cg->target);
    LLVMValueRef total = LLVMBuildMul(bld, rows, cols, "total");
    emit_bounds_check(bld, ctx, fn, gid, total);

    LLVMValueRef row = LLVMBuildUDiv(bld, gid, cols, "row");
    LLVMValueRef col = LLVMBuildURem(bld, gid, cols, "col");

    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef gep_in = LLVMBuildGEP2(bld, f32, in_p, &gid_64, 1, "pin");
    LLVMValueRef val    = LLVMBuildLoad2(bld, f32, gep_in, "v");

    LLVMValueRef out_off    = LLVMBuildAdd(bld, LLVMBuildMul(bld, col, rows, "cr"), row, "out_off");
    LLVMValueRef out_off_64 = LLVMBuildZExt(bld, out_off, i64, "out_off_64");
    LLVMValueRef gep_out    = LLVMBuildGEP2(bld, f32, out, &out_off_64, 1, "pout");
    LLVMBuildStore(bld, val, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_expand_op(LLVMContextRef ctx, const char* fn_name,
                                         CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, i32, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 4, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef in_p  = LLVMGetParam(fn, 0);
    LLVMValueRef out   = LLVMGetParam(fn, 1);
    LLVMValueRef out_n = LLVMGetParam(fn, 2);
    LLVMValueRef in_n  = LLVMGetParam(fn, 3);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, out_n);

    LLVMValueRef idx    = LLVMBuildURem(bld, gid, in_n, "idx");
    LLVMValueRef idx_64 = LLVMBuildZExt(bld, idx, i64, "idx_64");
    LLVMValueRef gid_64 = LLVMBuildZExt(bld, gid, i64, "gid_64");

    LLVMValueRef gep_in = LLVMBuildGEP2(bld, f32, in_p, &idx_64, 1, "pin");
    LLVMValueRef val    = LLVMBuildLoad2(bld, f32, gep_in, "v");

    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, val, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

static LLVMModuleRef gpu_build_reshape_op(LLVMContextRef ctx, const char* fn_name,
                                          CMLGPUCodegen* cg) {
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(fn_name, ctx);

    GPUTypes t      = gpu_types(ctx);
    LLVMTypeRef f32 = t.f32, i32 = t.i32, i64 = t.i64, ptr1 = t.ptr1, void_t = t.void_t;
    (void)f32;
    (void)i64;

    LLVMTypeRef params[] = {ptr1, ptr1, i32};
    LLVMTypeRef fn_type  = LLVMFunctionType(void_t, params, 3, 0);
    LLVMValueRef fn      = LLVMAddFunction(mod, fn_name, fn_type);
    configure_gpu_module(mod, fn, cg);

    LLVMValueRef in_p = LLVMGetParam(fn, 0);
    LLVMValueRef out  = LLVMGetParam(fn, 1);
    LLVMValueRef n    = LLVMGetParam(fn, 2);

    LLVMBasicBlockRef entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef bld      = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(bld, entry);

    LLVMValueRef gid = emit_global_thread_id(bld, mod, ctx, cg->target);
    emit_bounds_check(bld, ctx, fn, gid, n);

    LLVMValueRef gid_64  = LLVMBuildZExt(bld, gid, i64, "gid_64");
    LLVMValueRef gep_in  = LLVMBuildGEP2(bld, f32, in_p, &gid_64, 1, "pin");
    LLVMValueRef val     = LLVMBuildLoad2(bld, f32, gep_in, "v");
    LLVMValueRef gep_out = LLVMBuildGEP2(bld, f32, out, &gid_64, 1, "pout");
    LLVMBuildStore(bld, val, gep_out);
    LLVMBuildRetVoid(bld);

    LLVMDisposeBuilder(bld);
    return mod;
}

/**
 * Verify `mod`, then emit it to a fresh buffer as PTX text (CUDA) or an HSACO object
 * (ROCm); returns NULL on verification or emission failure.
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

    LLVMCodeGenFileType file_type;
    if (cg->target == GPU_TARGET_CUDA) {
        file_type = LLVMAssemblyFile;
    } else {
        file_type = LLVMObjectFile;
    }

    LLVMMemoryBufferRef buf = NULL;
    err                     = NULL;
    if (LLVMTargetMachineEmitToMemoryBuffer(tm, mod, file_type, &err, &buf) != 0) {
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

    LOG_DEBUG("GPU codegen: Emitted %zu bytes of %s code", size,
              cg->target == GPU_TARGET_CUDA ? "PTX" : "HSACO");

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
 * True for whole-tensor reduction ops (sum, mean, max/min, prod).
 * @param type (UOpType)
 * @return (bool)
 */
static bool is_reduction(UOpType type) {
    return type == UOP_SUM || type == UOP_MEAN || type == UOP_MAX_REDUCE ||
           type == UOP_MIN_REDUCE || type == UOP_PROD;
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
    size_t size = numel * sizeof(float);
    if (cg->target == GPU_TARGET_CUDA) {
        CUdeviceptr dptr = cml_cuda_malloc(cg->cuda, size);
        if (!dptr)
            return NULL;
        if (cml_cuda_memcpy_h2d(cg->cuda, dptr, host_data, size) != 0) {
            cml_cuda_free(cg->cuda, dptr);
            return NULL;
        }
        return (void*)(uintptr_t)dptr;
    } else {
        hipDeviceptr_t dptr = cml_rocm_malloc(cg->rocm, size);
        if (!dptr)
            return NULL;
        if (cml_rocm_memcpy_h2d(cg->rocm, dptr, host_data, size) != 0) {
            cml_rocm_free(cg->rocm, dptr);
            return NULL;
        }
        return dptr;
    }
}

/**
 * Allocate `numel` device floats initialized to zero; returns the device pointer or NULL.
 * @param cg (CMLGPUCodegen*)
 * @param numel (size_t)
 * @return (void*)
 */
static void* gpu_alloc_zero(CMLGPUCodegen* cg, size_t numel) {
    float* zeros = cml_calloc(numel ? numel : 1, sizeof(float));
    if (!zeros)
        return NULL;
    void* dptr = gpu_upload(cg, zeros, numel);
    cml_free(zeros);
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
    if (cg->target == GPU_TARGET_CUDA) {
        return cml_cuda_memcpy_d2h(cg->cuda, host_data, (CUdeviceptr)(uintptr_t)dptr, size);
    } else {
        return cml_rocm_memcpy_d2h(cg->rocm, host_data, dptr, size);
    }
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
    if (cg->target == GPU_TARGET_CUDA) {
        cml_cuda_free(cg->cuda, (CUdeviceptr)(uintptr_t)dptr);
    } else {
        cml_rocm_free(cg->rocm, dptr);
    }
}

/**
 * Block until the active backend's queued work completes.
 * @param cg (CMLGPUCodegen*)
 * @return (int)
 */
static int gpu_sync(CMLGPUCodegen* cg) {
    if (cg->target == GPU_TARGET_CUDA) {
        return cml_cuda_synchronize(cg->cuda);
    } else {
        return cml_rocm_synchronize(cg->rocm);
    }
}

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
 * True when reading `in` at flat index `gid % in->numel` equals broadcasting it to `out`.
 * @param in Tensor*
 * @param out Tensor*
 * @return bool
 */
static bool gpu_modulo_broadcast_ok(const Tensor* in, const Tensor* out) {
    if (!in || in->numel == 0)
        return false;
    if (in->numel == out->numel || in->numel == 1)
        return true;
    int lead = 0;
    while (lead < in->ndim && in->shape[lead] == 1)
        lead++;
    int rem = in->ndim - lead;
    if (rem > out->ndim)
        return false;
    for (int d = 0; d < rem; d++)
        if (in->shape[lead + d] != out->shape[out->ndim - rem + d])
            return false;
    return true;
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
            if (!gpu_modulo_broadcast_ok(node->inputs[i], out))
                return false;
        return true;
    }
    if (is_reduction(type))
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

    if (cg->target == GPU_TARGET_CUDA) {
        CMLCUDAKernel* kernel = cml_cuda_compile_ptx(cg->cuda, code, fn_name);
        if (kernel) {
            cml_cuda_kernel_set_launch_config(kernel, grid_size, 1, 1, block_size, 1, 1);
            result = cml_cuda_launch_kernel(cg->cuda, kernel, args, num_args);
            cml_cuda_kernel_free(cg->cuda, kernel);
        }
    } else {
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
    }

    cml_free(code);
    return result;
}

/**
 * Execute one IR node on the GPU: build the matching kernel, upload inputs, launch, and
 * download the result. Returns -1 for unsupported ops so the caller can fall back to CPU.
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
        mod = gpu_build_unary_op(ctx, type, fn_name, cg);
    } else if (is_reduction(type)) {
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

    if (is_binary_op(type)) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            goto fallback;

        void* d_in0 = gpu_upload(cg, (float*)node->inputs[0]->data, node->inputs[0]->numel);
        void* d_in1 = gpu_upload(cg, (float*)node->inputs[1]->data, node->inputs[1]->numel);
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_in0 || !d_in1 || !d_out)
            goto binary_cleanup;

        int32_t n    = (int32_t)out->numel;
        int32_t n0   = (int32_t)node->inputs[0]->numel;
        int32_t n1   = (int32_t)node->inputs[1]->numel;
        void* args[] = {&d_in0, &d_in1, &d_out, &n, &n0, &n1};
        if (gpu_compile_and_launch(cg, &mod, fn_name, n, args, 6) == 0)
            result = gpu_finish(cg, d_out, out);
    binary_cleanup:
        gpu_free(cg, d_in0);
        gpu_free(cg, d_in1);
        gpu_free(cg, d_out);
    } else if (is_unary_op(type)) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            goto fallback;

        void* d_in  = gpu_upload(cg, (float*)node->inputs[0]->data, node->inputs[0]->numel);
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_in || !d_out)
            goto unary_cleanup;

        int32_t n    = (int32_t)out->numel;
        int32_t in_n = (int32_t)node->inputs[0]->numel;
        void* args[] = {&d_in, &d_out, &n, &in_n};
        if (gpu_compile_and_launch(cg, &mod, fn_name, n, args, 4) == 0)
            result = gpu_finish(cg, d_out, out);
    unary_cleanup:
        gpu_free(cg, d_in);
        gpu_free(cg, d_out);
    } else if (is_reduction(type)) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            goto fallback;

        void* d_in = gpu_upload(cg, (float*)node->inputs[0]->data, node->inputs[0]->numel);
        void* d_out;
        if (type == UOP_MIN_REDUCE)
            d_out = gpu_alloc_filled(cg, out->numel, INFINITY);
        else if (type == UOP_MAX_REDUCE)
            d_out = gpu_alloc_filled(cg, out->numel, -INFINITY);
        else if (type == UOP_PROD)
            d_out = gpu_alloc_filled(cg, out->numel, 1.0f);
        else
            d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_in || !d_out)
            goto reduce_cleanup;

        int32_t n    = (int32_t)node->inputs[0]->numel;
        void* args[] = {&d_in, &d_out, &n};
        if (gpu_compile_and_launch(cg, &mod, fn_name, n, args, 3) == 0)
            result = gpu_finish(cg, d_out, out);
    reduce_cleanup:
        gpu_free(cg, d_in);
        gpu_free(cg, d_out);
    } else if (type == UOP_MATMUL) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            goto fallback;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim < 2 || b->ndim < 2)
            goto fallback;

        void* d_A = gpu_upload(cg, (float*)a->data, a->numel);
        void* d_B = gpu_upload(cg, (float*)b->data, b->numel);
        void* d_C = gpu_alloc_zero(cg, out->numel);
        if (!d_A || !d_B || !d_C)
            goto matmul_cleanup;

        int32_t M    = (int32_t)a->shape[a->ndim - 2];
        int32_t K    = (int32_t)a->shape[a->ndim - 1];
        int32_t N    = (int32_t)b->shape[b->ndim - 1];
        void* args[] = {&d_A, &d_B, &d_C, &M, &N, &K};
        if (gpu_compile_and_launch(cg, &mod, fn_name, M * N, args, 6) == 0)
            result = gpu_finish(cg, d_C, out);
    matmul_cleanup:
        gpu_free(cg, d_A);
        gpu_free(cg, d_B);
        gpu_free(cg, d_C);
    } else if (type == UOP_CONV2D) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            goto fallback;
        Conv2DParams* cp = (Conv2DParams*)node->params;
        if (!cp)
            goto fallback;

        Tensor* input  = node->inputs[0];
        Tensor* weight = node->inputs[1];
        Tensor* bias_t = (node->num_inputs >= 3) ? node->inputs[2] : NULL;

        if (input->ndim < 4 || weight->ndim < 4)
            goto fallback;

        void* d_input  = gpu_upload(cg, (float*)input->data, input->numel);
        void* d_weight = gpu_upload(cg, (float*)weight->data, weight->numel);
        void* d_bias   = NULL;
        if (bias_t && bias_t->data) {
            d_bias = gpu_upload(cg, (float*)bias_t->data, bias_t->numel);
        } else {
            d_bias = gpu_alloc_zero(cg, weight->shape[0]);
        }
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_input || !d_weight || !d_bias || !d_out)
            goto conv2d_cleanup;

        int32_t batch     = (int32_t)input->shape[0];
        int32_t in_c      = (int32_t)input->shape[1];
        int32_t in_h      = (int32_t)input->shape[2];
        int32_t in_w      = (int32_t)input->shape[3];
        int32_t out_c_val = (int32_t)weight->shape[0];
        int32_t out_h_val = (int32_t)out->shape[2];
        int32_t out_w_val = (int32_t)out->shape[3];
        int32_t kh        = (int32_t)weight->shape[2];
        int32_t kw        = (int32_t)weight->shape[3];
        int32_t sh        = cp->stride ? (int32_t)cp->stride[0] : 1;
        int32_t sw        = cp->stride ? (int32_t)cp->stride[1] : 1;
        int32_t ph        = cp->padding ? (int32_t)cp->padding[0] : 0;
        int32_t pw        = cp->padding ? (int32_t)cp->padding[1] : 0;

        void* args[] = {&d_input, &d_weight, &d_bias,    &d_out,     &batch,     &in_c,
                        &in_h,    &in_w,     &out_c_val, &out_h_val, &out_w_val, &kh,
                        &kw,      &sh,       &sw,        &ph,        &pw};

        int total_elems = batch * out_c_val * out_h_val * out_w_val;
        if (gpu_compile_and_launch(cg, &mod, fn_name, total_elems, args, 17) == 0)
            result = gpu_finish(cg, d_out, out);
    conv2d_cleanup:
        gpu_free(cg, d_input);
        gpu_free(cg, d_weight);
        gpu_free(cg, d_bias);
        gpu_free(cg, d_out);
    } else if (type == UOP_FILL) {
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_out)
            goto fill_cleanup;

        int32_t n    = (int32_t)out->numel;
        void* args[] = {&d_out, &n};
        if (gpu_compile_and_launch(cg, &mod, fn_name, n, args, 2) == 0)
            result = gpu_finish(cg, d_out, out);
    fill_cleanup:
        gpu_free(cg, d_out);
    } else if (type == UOP_WHERE) {
        if (node->num_inputs < 3 || !node->inputs[0]->data || !node->inputs[1]->data ||
            !node->inputs[2]->data)
            goto fallback;

        void* d_c   = gpu_upload(cg, (float*)node->inputs[0]->data, node->inputs[0]->numel);
        void* d_a   = gpu_upload(cg, (float*)node->inputs[1]->data, node->inputs[1]->numel);
        void* d_b   = gpu_upload(cg, (float*)node->inputs[2]->data, node->inputs[2]->numel);
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_c || !d_a || !d_b || !d_out)
            goto where_cleanup;

        int32_t n    = (int32_t)out->numel;
        int32_t cn   = (int32_t)node->inputs[0]->numel;
        int32_t an   = (int32_t)node->inputs[1]->numel;
        int32_t bn   = (int32_t)node->inputs[2]->numel;
        void* args[] = {&d_c, &d_a, &d_b, &d_out, &n, &cn, &an, &bn};
        if (gpu_compile_and_launch(cg, &mod, fn_name, n, args, 8) == 0)
            result = gpu_finish(cg, d_out, out);
    where_cleanup:
        gpu_free(cg, d_c);
        gpu_free(cg, d_a);
        gpu_free(cg, d_b);
        gpu_free(cg, d_out);
    } else if (type == UOP_GATHER) {
        if (node->num_inputs < 2 || !node->inputs[0]->data || !node->inputs[1]->data)
            goto fallback;
        Tensor* input = node->inputs[0];
        if (input->ndim < 2)
            goto fallback;

        void* d_input   = gpu_upload(cg, (float*)input->data, input->numel);
        void* d_indices = gpu_upload(cg, (float*)node->inputs[1]->data, node->inputs[1]->numel);
        void* d_out     = gpu_alloc_zero(cg, out->numel);
        if (!d_input || !d_indices || !d_out)
            goto gather_cleanup;

        int32_t N    = (int32_t)out->numel;
        int32_t C    = (int32_t)input->shape[input->ndim - 1];
        void* args[] = {&d_input, &d_indices, &d_out, &N, &C};
        if (gpu_compile_and_launch(cg, &mod, fn_name, N, args, 5) == 0)
            result = gpu_finish(cg, d_out, out);
    gather_cleanup:
        gpu_free(cg, d_input);
        gpu_free(cg, d_indices);
        gpu_free(cg, d_out);
    } else if (type == UOP_PERMUTE) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            goto fallback;
        Tensor* inp = node->inputs[0];

        void* d_in  = gpu_upload(cg, (float*)inp->data, inp->numel);
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_in || !d_out)
            goto permute_cleanup;

        int32_t rows = (int32_t)inp->shape[0];
        int32_t cols = (int32_t)inp->shape[1];
        void* args[] = {&d_in, &d_out, &rows, &cols};
        if (gpu_compile_and_launch(cg, &mod, fn_name, rows * cols, args, 4) == 0)
            result = gpu_finish(cg, d_out, out);
    permute_cleanup:
        gpu_free(cg, d_in);
        gpu_free(cg, d_out);
    } else if (type == UOP_RESHAPE || type == UOP_EXPAND) {
        if (node->num_inputs < 1 || !node->inputs[0]->data)
            goto fallback;

        void* d_in  = gpu_upload(cg, (float*)node->inputs[0]->data, node->inputs[0]->numel);
        void* d_out = gpu_alloc_zero(cg, out->numel);
        if (!d_in || !d_out)
            goto copy_cleanup;

        if (type == UOP_RESHAPE) {
            int32_t n    = (int32_t)out->numel;
            void* args[] = {&d_in, &d_out, &n};
            if (gpu_compile_and_launch(cg, &mod, fn_name, n, args, 3) == 0)
                result = gpu_finish(cg, d_out, out);
        } else {
            int32_t out_n = (int32_t)out->numel;
            int32_t in_n  = (int32_t)node->inputs[0]->numel;
            void* args[]  = {&d_in, &d_out, &out_n, &in_n};
            if (gpu_compile_and_launch(cg, &mod, fn_name, out_n, args, 4) == 0)
                result = gpu_finish(cg, d_out, out);
        }
    copy_cleanup:
        gpu_free(cg, d_in);
        gpu_free(cg, d_out);
    }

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
 * Execute every unexecuted node of an IR graph on the GPU, falling back to CPU per node
 * on failure.
 * @param cg (CMLGPUCodegen*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_gpu_execute(CMLGPUCodegen* cg, CMLGraph_t ir) {
    if (!cg || !ir || !cg->initialized)
        return -1;

    LOG_DEBUG("GPU codegen: Executing IR graph");

    struct IRNode* node = ir->head;
    while (node) {
        if (!node->is_executed) {
            if (gpu_execute_node(cg, node) != 0) {
                LOG_WARNING("GPU codegen: Node execution failed, using CPU fallback");
                cpu_execute_node(node);
                node->is_executed = true;
                if (node->output)
                    node->output->is_executed = true;
            }
        }
        node = node->next;
    }

    ir->is_executed = true;
    return 0;
}

/**
 * Like cml_gpu_execute but stops after executing `target` (for partial materialization).
 * @param cg (CMLGPUCodegen*)
 * @param ir (CMLGraph_t)
 * @param target (struct IRNode*)
 * @return (int)
 */
int cml_gpu_execute_up_to(CMLGPUCodegen* cg, CMLGraph_t ir, struct IRNode* target) {
    if (!cg || !ir || !target || !cg->initialized)
        return -1;

    struct IRNode* node = ir->head;
    while (node) {
        if (!node->is_executed) {
            if (gpu_execute_node(cg, node) != 0) {
                LOG_WARNING("GPU codegen: Node execution failed, using CPU fallback");
                cpu_execute_node(node);
                node->is_executed = true;
                if (node->output)
                    node->output->is_executed = true;
            }
        }
        if (node == target)
            break;
        node = node->next;
    }

    return 0;
}

#endif
