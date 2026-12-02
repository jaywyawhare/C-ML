#include "ops/ir/gpu/cstyle.h"
#include <stdio.h>

/** Apply a binary expression. @param type UOpType @param a const char* @param b const char* @param
 * out char* @param cap size_t @return int */
int cml_cstyle_binary_apply(UOpType type, const char* a, const char* b, char* out, size_t cap) {
    const char* fmt = (const char*)0;
    switch (type) {
    case UOP_ADD:
        fmt = "%s + %s";
        break;
    case UOP_SUB:
        fmt = "%s - %s";
        break;
    case UOP_MUL:
        fmt = "%s * %s";
        break;
    case UOP_DIV:
        fmt = "%s / %s";
        break;
    case UOP_POW:
        fmt = "pow(%s, %s)";
        break;
    case UOP_CMPLT:
        fmt = "(float)(%s < %s)";
        break;
    case UOP_MAX:
        fmt = "((%s != %s) || (%s != %s)) ? (%s + %s) : (%s > %s ? %s : %s)";
        break;
    case UOP_MINIMUM:
        fmt = "((%s != %s) || (%s != %s)) ? (%s + %s) : (%s < %s ? %s : %s)";
        break;
    case UOP_CMPLE:
        fmt = "(float)(%s <= %s)";
        break;
    case UOP_CMPGT:
        fmt = "(float)(%s > %s)";
        break;
    case UOP_CMPGE:
        fmt = "(float)(%s >= %s)";
        break;
    case UOP_CMPEQ:
        fmt = "(float)(%s == %s)";
        break;
    case UOP_CMPNE:
        fmt = "(float)(%s != %s)";
        break;
    case UOP_MOD:
        fmt = "fmod(%s, %s)";
        break;
    case UOP_IDIV:
        fmt = "floor(%s / %s)";
        break;
    default:
        return 0;
    }
    int w = (type == UOP_MAX || type == UOP_MINIMUM)
                ? snprintf(out, cap, fmt, a, a, b, b, a, b, a, b, a, b)
                : snprintf(out, cap, fmt, a, b);
    return (w > 0 && (size_t)w < cap) ? w : 0;
}

/** Apply a unary expression. @param type UOpType @param a const char* @param out char* @param cap
 * size_t @return int */
int cml_cstyle_unary_apply(UOpType type, const char* a, char* out, size_t cap) {
    const char* fmt = (const char*)0;
    switch (type) {
    case UOP_NEG:
        fmt = "-%s";
        break;
    case UOP_EXP:
        fmt = "exp(%s)";
        break;
    case UOP_LOG:
        fmt = "log(%s)";
        break;
    case UOP_SQRT:
        fmt = "sqrt(%s)";
        break;
    case UOP_RECIP:
        fmt = "1.0f / %s";
        break;
    case UOP_ABS:
        fmt = "fabs(%s)";
        break;
    case UOP_SIN:
        fmt = "sin(%s)";
        break;
    case UOP_COS:
        fmt = "cos(%s)";
        break;
    case UOP_TAN:
        fmt = "tan(%s)";
        break;
    case UOP_SIGN:
        fmt = "(float)((%s > 0.0f) - (%s < 0.0f))";
        break;
    case UOP_TANH:
        fmt = "tanh(%s)";
        break;
    case UOP_SIGMOID:
        fmt = "1.0f / (1.0f + exp(-%s))";
        break;
    case UOP_RELU:
        fmt = "%s < 0.0f ? 0.0f : %s";
        break;
    case UOP_FLOOR:
        fmt = "floor(%s)";
        break;
    case UOP_CEIL:
        fmt = "ceil(%s)";
        break;
    default:
        return 0;
    }
    int w = snprintf(out, cap, fmt, a, a);
    return (w > 0 && (size_t)w < cap) ? w : 0;
}

/**
 * Binary elementwise op body over a[idx], b[idx], or NULL if unsupported.
 * Same-shape convenience over cml_cstyle_binary_apply; cached per op so the
 * returned pointer stays valid (the content is a deterministic constant).
 * @param type (UOpType)
 * @return (const char*)
 */
const char* cml_cstyle_binary_expr(UOpType type) {
    static char buf[UOP_COUNT][512];
    if ((int)type < 0 || (int)type >= UOP_COUNT)
        return (const char*)0;
    if (!cml_cstyle_binary_apply(type, "a[idx]", "b[idx]", buf[type], sizeof(buf[type])))
        return (const char*)0;
    return buf[type];
}

/**
 * Unary elementwise op body over a[idx], or NULL if unsupported.
 * @param type (UOpType)
 * @return (const char*)
 */
const char* cml_cstyle_unary_expr(UOpType type) {
    static char buf[UOP_COUNT][512];
    if ((int)type < 0 || (int)type >= UOP_COUNT)
        return (const char*)0;
    if (!cml_cstyle_unary_apply(type, "a[idx]", buf[type], sizeof(buf[type])))
        return (const char*)0;
    return buf[type];
}

/** Apply a ternary expression. @param type UOpType @param a const char* @param b const char* @param
 * c const char* @param out char* @param cap size_t @return int */
int cml_cstyle_ternary_apply(UOpType type, const char* a, const char* b, const char* c, char* out,
                             size_t cap) {
    if (type != UOP_WHERE)
        return 0;
    int w = snprintf(out, cap, "%s != 0.0f ? %s : %s", a, b, c);
    return (w > 0 && (size_t)w < cap) ? w : 0;
}
