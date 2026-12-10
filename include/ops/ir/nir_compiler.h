#ifndef CML_NIR_COMPILER_H
#define CML_NIR_COMPILER_H

#include "ops/ir/ir.h"
#include "ops/uops.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NIR_TARGET_RADEONSI = 0,
    NIR_TARGET_IRIS,
    NIR_TARGET_TURNIP,
    NIR_TARGET_PANFROST,
    NIR_TARGET_FREEDRENO,
    NIR_TARGET_NVK,
    NIR_TARGET_RADV,
    NIR_TARGET_LLVMPIPE,
    NIR_TARGET_COUNT,
} CMLNIRTarget;

typedef struct CMLNIRCompiler {
    bool initialized;
    CMLNIRTarget target;
    void* mesa_lib;
    void* nir_shader;
    void* compiler_options;
    int version;

    uint32_t* spirv_output;
    size_t spirv_size;

    void* (*nir_builder_init_simple_shader)(void* mem_ctx, void* options, int stage,
                                            const char* name);
    void* (*nir_fadd)(void* builder, void* a, void* b);
    void* (*nir_fmul)(void* builder, void* a, void* b);
    void* (*nir_fexp2)(void* builder, void* a);
    void* (*nir_load_ssbo)(void* builder, int components, int bit_size, void* index, void* offset);
    void (*nir_store_ssbo)(void* builder, void* value, void* index, void* offset);
    void* (*nir_load_global_invocation_id)(void* builder);
    void* (*nir_shader_to_spirv)(void* shader, size_t* size);
} CMLNIRCompiler;

bool cml_nir_available(void);
CMLNIRCompiler* cml_nir_compiler_create(CMLNIRTarget target);
void cml_nir_compiler_free(CMLNIRCompiler* compiler);
int cml_nir_compile(CMLNIRCompiler* compiler, CMLGraph_t ir);
size_t cml_nir_binary_size(const CMLNIRCompiler* compiler);
const void* cml_nir_binary_data(const CMLNIRCompiler* compiler);
const char* cml_nir_target_name(CMLNIRTarget target);
int cml_nir_emit_uop(CMLNIRCompiler* compiler, UOpType op, int num_inputs);

#ifdef __cplusplus
}
#endif

#endif
