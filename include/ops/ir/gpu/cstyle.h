#ifndef CML_OPS_IR_GPU_CSTYLE_H
#define CML_OPS_IR_GPU_CSTYLE_H

#include "ops/uops.h"
#include <stddef.h>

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

/**
 * @brief Apply a binary op to two operand EXPRESSIONS (any indexing), into @p out.
 * The single source of the C-like op table: a backend passes whatever operand
 * strings it indexes with (e.g. OpenCL's broadcast `a[sa?(i%sa):i]`), so the
 * op mapping is shared without baking in a fixed `[idx]` access.
 * @param type UOpType binary op
 * @param a const char* left operand expression
 * @param b const char* right operand expression
 * @param out char* destination buffer
 * @param cap size_t buffer capacity
 * @return int chars written (>0), or <=0 if unsupported or truncated
 */
int cml_cstyle_binary_apply(UOpType type, const char* a, const char* b, char* out, size_t cap);

/**
 * @brief Apply a unary op to one operand EXPRESSION (any indexing), into @p out.
 * @param type UOpType unary op
 * @param a const char* operand expression
 * @param out char* destination buffer
 * @param cap size_t buffer capacity
 * @return int chars written (>0), or <=0 if unsupported or truncated
 */
int cml_cstyle_unary_apply(UOpType type, const char* a, char* out, size_t cap);

int cml_cstyle_ternary_apply(UOpType type, const char* a, const char* b, const char* c, char* out,
                             size_t cap);

#ifdef __cplusplus
}
#endif

#endif
