#include "ops/ir/gpu/cstyle.h"

/**
 * Binary elementwise op body over a[idx], b[idx], or NULL if unsupported.
 * @param type (UOpType)
 * @return (const char*)
 */
const char* cml_cstyle_binary_expr(UOpType type) {
    switch (type) {
    case UOP_ADD:
        return "a[idx] + b[idx]";
    case UOP_SUB:
        return "a[idx] - b[idx]";
    case UOP_MUL:
        return "a[idx] * b[idx]";
    case UOP_DIV:
        return "a[idx] / (b[idx] + 1e-8f)";
    case UOP_POW:
        return "pow(a[idx], b[idx])";
    case UOP_CMPLT:
        return "(float)(a[idx] < b[idx])";
    case UOP_MOD:
        return "fmod(a[idx], b[idx])";
    case UOP_IDIV:
        return "floor(a[idx] / (b[idx] + 1e-8f))";
    default:
        return (const char*)0;
    }
}

/**
 * Unary elementwise op body over a[idx], or NULL if unsupported.
 * @param type (UOpType)
 * @return (const char*)
 */
const char* cml_cstyle_unary_expr(UOpType type) {
    switch (type) {
    case UOP_NEG:
        return "-a[idx]";
    case UOP_EXP:
        return "exp(a[idx])";
    case UOP_LOG:
        return "log(a[idx] + 1e-8f)";
    case UOP_SQRT:
        return "sqrt(fabs(a[idx]))";
    case UOP_RECIP:
        return "1.0f / (a[idx] + 1e-8f)";
    case UOP_ABS:
        return "fabs(a[idx])";
    case UOP_SIN:
        return "sin(a[idx])";
    case UOP_COS:
        return "cos(a[idx])";
    case UOP_TAN:
        return "tan(a[idx])";
    case UOP_FLOOR:
        return "floor(a[idx])";
    case UOP_CEIL:
        return "ceil(a[idx])";
    default:
        return (const char*)0;
    }
}
