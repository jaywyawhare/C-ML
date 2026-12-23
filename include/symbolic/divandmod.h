#ifndef CML_SYMBOLIC_DIVANDMOD_H
#define CML_SYMBOLIC_DIVANDMOD_H

#include "symbolic/symbolic.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

SymExpr* sym_floordiv(SymExpr* a, SymExpr* b);

SymExpr* sym_mod_pos(SymExpr* a, SymExpr* b);

bool sym_divisible_by(const SymExpr* expr, int64_t divisor);

SymExpr* sym_simplify_divmod(SymExpr* e);

#ifdef __cplusplus
}
#endif

#endif
