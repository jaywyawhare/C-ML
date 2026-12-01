#ifndef CML_OPS_IR_GPU_CSTYLE_H
#define CML_OPS_IR_GPU_CSTYLE_H

#include "ops/uops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Shared C-like kernel expression table for the cstyle renderer family (Metal,
 * OpenCL, CUDA). The elementwise op bodies -- a[idx]+b[idx], exp(a[idx]),
 * fabs(a[idx]) ... -- are identical across these languages, so each backend
 * reads them from here instead of carrying its own copy. Comparisons use a
 * C-style cast, which is valid in both C (OpenCL) and C++ (Metal MSL). */

/**
 * @brief Binary elementwise op body over a[idx], b[idx], or NULL if unsupported.
 * @param type UOpType
 * @return const char*
 */
const char* cml_cstyle_binary_expr(UOpType type);

/**
 * @brief Unary elementwise op body over a[idx], or NULL if unsupported.
 * @param type UOpType
 * @return const char*
 */
const char* cml_cstyle_unary_expr(UOpType type);

#ifdef __cplusplus
}
#endif

#endif
