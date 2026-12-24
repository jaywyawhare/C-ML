#ifndef CML_OPS_IR_DECOMPOSE_H
#define CML_OPS_IR_DECOMPOSE_H

#include <stdbool.h>
#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Lower composite ops to primitives; later calls only visit nodes added since the last pass.
 * @param ir (CMLGraph_t)
 * @return (int) - negative on error
 */
int cml_ir_decompose(CMLGraph_t ir);

/**
 * Whether nodes appended since the last lowering pass still await lowering.
 * @param ir (CMLGraph_t)
 * @return (bool)
 */
bool cml_ir_decompose_pending(CMLGraph_t ir);

/**
 * Decompose only the nodes from start onward (NULL means head), leaving earlier nodes untouched.
 * @param ir (CMLGraph_t)
 * @param start (struct IRNode*)
 * @return (int)
 */
int cml_ir_decompose_from(CMLGraph_t ir, struct IRNode* start);

/**
 * Rewrite CPU-only normalization nodes with primitive ops, for code that writes graphs out.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_expand_channel_norms(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif
