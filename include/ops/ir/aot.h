#ifndef CML_AOT_H
#define CML_AOT_H

#include "ops/ir/ir.h"
#include "tensor/tensor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct Module;

typedef enum {
    AOT_FORMAT_OBJECT,
    AOT_FORMAT_SHARED_LIB,
    AOT_FORMAT_STATIC_LIB,
    AOT_FORMAT_HEADER_ONLY,
    AOT_FORMAT_LLVM_IR
} AOTOutputFormat;

typedef enum {
    AOT_OPT_O0 = 0,
    AOT_OPT_O1 = 1,
    AOT_OPT_O2 = 2,
    AOT_OPT_O3 = 3,
    AOT_OPT_Os = 4
} AOTOptLevel;

typedef struct {
    const char* target_triple;
    const char* cpu;
    const char* features;
    AOTOptLevel opt_level;
    bool include_weights;
    bool generate_header;
    const char* function_name;
    AOTOutputFormat format;
    bool position_independent;
    bool runtime_operands;
} AOTCompileOptions;

typedef struct CMLAOTModel {
    int ref_count;
    void* handle;
    void* forward_fn;
    const char* path;
    int num_inputs;
    const int64_t* input_numel;
    const int64_t* input_dtype;
    int num_outputs;
    int** input_shapes;
    int* input_ndims;
    int** output_shapes;
    int* output_ndims;
    DType output_dtype;
    bool weights_bundled;
    char* cache_key;
    size_t cache_key_len;
} CMLAOTModel;

AOTCompileOptions cml_aot_default_options(void);

int cml_aot_compile(CMLGraph_t ir, const char* output_path, const AOTCompileOptions* options);

/**
 * Traces the module's forward pass with sample input to capture IR, then compiles.
 * @param module (struct Module*)
 * @param sample_input (Tensor*)
 * @param output_path (const char*)
 * @param options (const AOTCompileOptions*)
 * @return (int)
 */
int cml_aot_compile_module(struct Module* module, Tensor* sample_input, const char* output_path,
                           const AOTCompileOptions* options);

/**
 * Uses dlopen/dlsym. Zero compilation dependency at runtime.
 * @param path (const char*)
 * @return (CMLAOTModel*)
 */
CMLAOTModel* cml_aot_load(const char* path);

int cml_aot_execute(CMLAOTModel* model, Tensor** inputs, int num_inputs, Tensor** outputs,
                    int num_outputs);
void cml_aot_free(CMLAOTModel* model);
CMLAOTModel* cml_aot_compile_fused(struct IRNode* node);
CMLAOTModel* cml_aot_select_fused(struct IRNode* node);
int cml_aot_execute_fused(CMLAOTModel* model, struct IRNode* node, Tensor* output);
int cml_aot_generate_header(CMLGraph_t ir, const char* header_path, const char* function_name);

#ifdef __cplusplus
}
#endif

#endif
