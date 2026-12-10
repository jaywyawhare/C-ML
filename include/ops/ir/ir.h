#ifndef CML_CORE_IR_H
#define CML_CORE_IR_H

#include "ops/uops.h"
#include "backend/device.h"
#include "autograd/autograd.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    IR_TARGET_C,
    IR_TARGET_C_SIMD,
    IR_TARGET_CUDA,
    IR_TARGET_METAL,
    IR_TARGET_OPENCL,
    IR_TARGET_WGSL,
} IRTarget;

typedef struct CMLGraph* CMLGraph_t;

struct IRNode;

CMLGraph_t cml_ir_new(IRTarget target);
/**
 * Copy of @p ir that cml_ir_optimize can rewrite without changing what @p ir executes; release
 * it with cml_ir_free.
 * @param ir (CMLGraph_t)
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_view(CMLGraph_t ir);
void cml_ir_free(CMLGraph_t ir);
int cml_ir_add_uop(CMLGraph_t ir, UOpType type, Tensor** inputs, int num_inputs, void* params);
struct IRNode* cml_ir_get_tail(CMLGraph_t ir);
const char* uop_type_to_string(UOpType type);

/**
 *
 * @param ir (CMLGraph_t)
 * @param output_file (const char*)
 * @return (char*)
 */
char* cml_ir_compile(CMLGraph_t ir, const char* output_file);
char* cml_ir_to_string(CMLGraph_t ir);

/**
 * Computes the output shape from input shapes using NumPy-style broadcasting rules.
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_ir_compute_broadcast_shape(struct IRNode* node);

/**
 * Format a shape as "[d0, d1, ...]" into buf, truncating to size.
 * @param shape (const int*)
 * @param ndim (int)
 * @param buf (char*)
 * @param size (size_t)
 * @return (const char*)
 */
const char* cml_shape_format(const int* shape, int ndim, char* buf, size_t size);

#ifdef __cplusplus
}
#endif

#include "ops/ir/execution.h"
#include "ops/ir/optimization.h"
#include "ops/ir/context.h"
#include "ops/ir/export.h"
#include "ops/ir/decompose.h"

#endif
