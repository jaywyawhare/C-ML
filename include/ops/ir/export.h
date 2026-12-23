#ifndef CML_OPS_IR_EXPORT_H
#define CML_OPS_IR_EXPORT_H

#include "ops/ir/ir.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Kernels, dead code and fusion opportunities of a graph as JSON.
 * @param ir (CMLGraph_t)
 * @param optimized (bool)
 * @return (char*) - caller frees, NULL on error
 */
char* cml_ir_export_kernel_analysis(CMLGraph_t ir, bool optimized);

/**
 * Nodes and edges of a graph as JSON, in the node order of cml_ir_export_kernel_analysis.
 * @param ir (CMLGraph_t)
 * @return (char*) - caller frees, NULL on error
 */
char* cml_ir_export_graph_json(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif
