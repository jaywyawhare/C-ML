#ifndef CML_GPU_CODEGEN_H
#define CML_GPU_CODEGEN_H

#include "ops/ir/ir.h"
#include "ops/ir/gpu/cuda_backend.h"
#include "ops/ir/gpu/rocm_backend.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum GPUTarget { GPU_TARGET_CUDA, GPU_TARGET_ROCM } GPUTarget;

typedef struct CMLGPUCodegen {
    GPUTarget target;
    bool initialized;
    int kernel_count;

    char target_cpu[32];
    char target_triple[64];
    int default_block_size;

    CMLCUDABackend* cuda;
    CMLROCmBackend* rocm;
} CMLGPUCodegen;

CMLGPUCodegen* cml_gpu_codegen_create(GPUTarget target, void* backend);
void cml_gpu_codegen_destroy(CMLGPUCodegen* cg);

/**
 * Execute the IR graph on the GPU, falling back to CPU for unsupported ops.
 * @param cg (CMLGPUCodegen*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_gpu_execute(CMLGPUCodegen* cg, CMLGraph_t ir);
int cml_gpu_execute_up_to(CMLGPUCodegen* cg, CMLGraph_t ir, struct IRNode* target);

#ifdef __cplusplus
}
#endif

#endif
