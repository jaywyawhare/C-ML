#ifndef CML_OPS_IR_LLVM_BACKEND_H
#define CML_OPS_IR_LLVM_BACKEND_H

#include "ops/ir/ir.h"
#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLLLVMBackend CMLLLVMBackend;

CMLLLVMBackend* cml_llvm_backend_init(void);
void cml_llvm_backend_destroy(CMLLLVMBackend* backend);

/**
 * Compile and run the graph's unexecuted nodes, falling back to the interpreter per node.
 * @param backend (CMLLLVMBackend*)
 * @param ir (CMLGraph_t)
 * @return (int) - 0 on success, -1 on error
 */
int cml_llvm_execute(CMLLLVMBackend* backend, CMLGraph_t ir);
int cml_llvm_execute_up_to(CMLLLVMBackend* backend, CMLGraph_t ir, struct IRNode* target_node);
/**
 * Execute one node via the JIT (falls back to the interpreter internally).
 * @param backend (CMLLLVMBackend*)
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_llvm_execute_node(CMLLLVMBackend* backend, struct IRNode* node);

#ifdef __cplusplus
}
#endif

#endif
