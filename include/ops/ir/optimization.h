#ifndef CML_OPS_IR_OPTIMIZATION_H
#define CML_OPS_IR_OPTIMIZATION_H

#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Remove dead nodes, then decompose and fuse the graph in place as the executor would.
 * @param ir (CMLGraph_t)
 * @return (int) - 0 on success, -1 on error
 */
int cml_ir_optimize(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif
