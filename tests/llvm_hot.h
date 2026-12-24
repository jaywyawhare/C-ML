#ifndef CML_TEST_LLVM_HOT_H
#define CML_TEST_LLVM_HOT_H

#include <stdbool.h>
#include "ops/ir/llvm/llvm_backend.h"
#include "tensor/tensor.h"

#define HOT_CALLS 8192

/**
 * Offer t's node to the JIT up to calls times; true once it ran compiled.
 * @param be (CMLLLVMBackend*)
 * @param t (Tensor*)
 * @param calls (int)
 * @return (bool)
 */
static inline bool runs_compiled(CMLLLVMBackend* be, Tensor* t, int calls) {
    for (int i = 0; t && i < calls; i++)
        if (cml_llvm_execute_node(be, t->ir_node) == 0)
            return true;
    return false;
}

#endif
