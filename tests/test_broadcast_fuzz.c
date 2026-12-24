#include "cml.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "fuzz_shape.h"

static uint64_t rng_state = 0x2545F4914F6CDD1DULL;

typedef enum {
    BOP_ADD,
    BOP_SUB,
    BOP_MUL,
    BOP_DIV,
    BOP_MAX,
    BOP_MIN,
    BOP_POW,
    BOP_CMPLT,
    BOP_CMPGT,
    BOP_CMPLE,
    BOP_CMPGE,
    BOP_CMPEQ,
    BOP_CMPNE,
    BOP_COPYSIGN,
    BOP_LOGADDEXP,
    BOP_LOGICAL_AND,
    BOP_LOGICAL_OR,
    BOP_IDIV,
    BOP_MOD,
    BOP_AND,
    BOP_OR,
    BOP_XOR,
    BOP_SHL,
    BOP_SHR,
    NUM_OPS
} OpSel;

static const char* op_name(int o) {
    static const char* n[NUM_OPS] = {
        "add",   "sub",         "mul",        "div",         "max",        "minimum",
        "pow",   "cmplt",       "cmpgt",      "cmple",       "cmpge",      "cmpeq",
        "cmpne", "copysign",    "logaddexp",  "logical_and", "logical_or", "idiv",
        "mod",   "bitwise_and", "bitwise_or", "bitwise_xor", "lshift",     "rshift"};
    return n[o];
}

static Tensor* build_op(int o, Tensor* a, Tensor* b) {
    switch (o) {
    case BOP_ADD:
        return uop_add(a, b);
    case BOP_SUB:
        return uop_sub(a, b);
    case BOP_MUL:
        return uop_mul(a, b);
    case BOP_DIV:
        return uop_div(a, b);
    case BOP_MAX:
        return uop_max(a, b);
    case BOP_MIN:
        return uop_minimum(a, b);
    case BOP_POW:
        return uop_pow(a, b);
    case BOP_CMPLT:
        return uop_cmplt(a, b);
    case BOP_CMPGT:
        return uop_cmpgt(a, b);
    case BOP_CMPLE:
        return uop_cmple(a, b);
    case BOP_CMPGE:
        return uop_cmpge(a, b);
    case BOP_CMPEQ:
        return uop_cmpeq(a, b);
    case BOP_CMPNE:
        return uop_cmpne(a, b);
    case BOP_COPYSIGN:
        return uop_copysign(a, b);
    case BOP_LOGADDEXP:
        return uop_logaddexp(a, b);
    case BOP_LOGICAL_AND:
        return uop_logical_and(a, b);
    case BOP_LOGICAL_OR:
        return uop_logical_or(a, b);
    case BOP_IDIV:
        return uop_idiv(a, b);
    case BOP_MOD:
        return uop_mod(a, b);
    case BOP_AND:
        return uop_bitwise_and(a, b);
    case BOP_OR:
        return uop_bitwise_or(a, b);
    case BOP_XOR:
        return uop_bitwise_xor(a, b);
    case BOP_SHL:
        return uop_lshift(a, b);
    case BOP_SHR:
        return uop_rshift(a, b);
    default:
        return NULL;
    }
}

static float ref_op(int o, float x, float y) {
    switch (o) {
    case BOP_ADD:
        return x + y;
    case BOP_SUB:
        return x - y;
    case BOP_MUL:
        return x * y;
    case BOP_DIV:
        return x / y;
    case BOP_MAX:
        return x > y ? x : y;
    case BOP_MIN:
        return x < y ? x : y;
    case BOP_POW:
        return powf(x, y);
    case BOP_CMPLT:
        return x < y ? 1.0f : 0.0f;
    case BOP_CMPGT:
        return x > y ? 1.0f : 0.0f;
    case BOP_CMPLE:
        return x <= y ? 1.0f : 0.0f;
    case BOP_CMPGE:
        return x >= y ? 1.0f : 0.0f;
    case BOP_CMPEQ:
        return x == y ? 1.0f : 0.0f;
    case BOP_CMPNE:
        return x != y ? 1.0f : 0.0f;
    case BOP_COPYSIGN:
        return copysignf(x, y);
    case BOP_LOGADDEXP: {
        float m = x > y ? x : y;
        return m + logf(expf(x - m) + expf(y - m));
    }
    case BOP_LOGICAL_AND:
        return (x != 0.0f && y != 0.0f) ? 1.0f : 0.0f;
    case BOP_LOGICAL_OR:
        return (x != 0.0f || y != 0.0f) ? 1.0f : 0.0f;
    case BOP_IDIV:
        return floorf(x / y);
    case BOP_MOD:
        return fmodf(x, y);
    case BOP_AND:
        return (float)((int32_t)x & (int32_t)y);
    case BOP_OR:
        return (float)((int32_t)x | (int32_t)y);
    case BOP_XOR:
        return (float)((int32_t)x ^ (int32_t)y);
    case BOP_SHL:
        return (float)((int32_t)x << (int32_t)y);
    case BOP_SHR:
        return (float)((int32_t)x >> (int32_t)y);
    default:
        return 0.0f;
    }
}

/**
 * Operand ranges that keep an op well defined (no zero divisor, negative pow base or large shift).
 * @param o (int)
 * @param alo (int*)
 * @param ahi (int*)
 * @param blo (int*)
 * @param bhi (int*)
 * @return (void)
 */
static void op_ranges(int o, int* alo, int* ahi, int* blo, int* bhi) {
    *alo = -5;
    *ahi = 5;
    *blo = -5;
    *bhi = 5;
    switch (o) {
    case BOP_DIV:
    case BOP_MOD:
    case BOP_IDIV:
        *blo = 1;
        *bhi = 5;
        break;
    case BOP_POW:
        *alo = 1;
        *ahi = 4;
        *blo = 0;
        *bhi = 3;
        break;
    case BOP_SHL:
    case BOP_SHR:
        *alo = 0;
        *ahi = 7;
        *blo = 0;
        *bhi = 3;
        break;
    case BOP_AND:
    case BOP_OR:
    case BOP_XOR:
        *alo = 0;
        *ahi = 15;
        *blo = 0;
        *bhi = 15;
        break;
    case BOP_LOGADDEXP:
        *alo = -3;
        *ahi = 3;
        *blo = -3;
        *bhi = 3;
        break;
    default:
        break;
    }
}

static void one_case(int iter, int opsel) {
    int and_ = rng_int(1, MAXD), bnd = rng_int(1, MAXD);
    int ash[MAXD], bsh[MAXD];
    for (int i = 0; i < and_; i++)
        ash[i] = rng_int(0, 2) ? rng_int(1, 4) : 1;
    for (int i = 0; i < bnd; i++)
        bsh[i] = rng_int(0, 2) ? rng_int(1, 4) : 1;

    int ond = and_ > bnd ? and_ : bnd;
    int osh[MAXD];
    for (int k = 1; k <= ond; k++) {
        int ai = and_ - k, bi = bnd - k;
        int av = (ai >= 0) ? ash[ai] : 1;
        int bv = (bi >= 0) ? bsh[bi] : 1;
        if (av != bv && av != 1 && bv != 1)
            return;
        osh[ond - k] = av > bv ? av : bv;
    }

    int alo, ahi, blo, bhi;
    op_ranges(opsel, &alo, &ahi, &blo, &bhi);
    Tensor* a = ints_tensor(ash, and_, iter + 1, alo, ahi);
    Tensor* b = ints_tensor(bsh, bnd, iter + 2, blo, bhi);
    if (!a || !b) {
        failures++;
        cml_reset_ir_context();
        return;
    }

    Tensor* r = build_op(opsel, a, b);
    checks++;
    if (!r) {
        printf("  iter %d op%d: returned NULL for a rank-%d/rank-%d pair\n", iter, opsel, and_,
               bnd);
        failures++;
        cml_reset_ir_context();
        return;
    }
    tensor_ensure_executed(r);

    if (!shape_is(r, osh, ond)) {
        printf("  %s iter %d: shape ", op_name(opsel), iter);
        print_dims("[", r->shape, r->ndim, "], expected ");
        print_dims("[", osh, ond, "]   ");
        print_dims("a=[", ash, and_, "] ");
        print_dims("b=[", bsh, bnd, "]\n");
        failures++;
        cml_reset_ir_context();
        return;
    }

    size_t as[MAXD], bs[MAXD];
    bcast_strides(ash, and_, osh, ond, as);
    bcast_strides(bsh, bnd, osh, ond, bs);
    for (size_t i = 0; i < r->numel; i++) {
        float av   = tensor_get_float(a, ref_index(as, osh, ond, i));
        float bv   = tensor_get_float(b, ref_index(bs, osh, ond, i));
        float want = ref_op(opsel, av, bv);
        float got  = tensor_get_float(r, i);
        float tol  = (opsel == BOP_POW || opsel == BOP_LOGADDEXP || opsel == BOP_DIV)
                         ? (fabsf(want) * 1e-5f + 1e-5f)
                         : 0.0f;
        if (fabsf(got - want) > tol) {
            printf("  %s iter %d: [%zu] = %g, expected %g   ", op_name(opsel), iter, i, got, want);
            print_dims("a=[", ash, and_, "] ");
            print_dims("b=[", bsh, bnd, "] ");
            print_dims("out=[", osh, ond, "]\n");
            failures++;
            break;
        }
    }
    cml_reset_ir_context();
}

int main(void) {
    cml_init();
    printf("Randomised broadcasting (shape + value vs an independent reference):\n");

    const int ITERS = 120;
    for (int op = 0; op < NUM_OPS && failures < 12; op++)
        for (int i = 0; i < ITERS && failures < 12; i++)
            one_case(i, op);

    printf("\n%d cases, %d failures\n", checks, failures);
    cml_cleanup();
    return failures ? 1 : 0;
}
