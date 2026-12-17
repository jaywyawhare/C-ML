#ifndef CML_OPS_IR_OPTIMIZATION_H
#define CML_OPS_IR_OPTIMIZATION_H

#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Optimize @p ir in place ahead of execution: dead-code elimination, then the executor's own
 * decomposition and fusion passes, leaving the graph execution will run.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_optimize(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif
