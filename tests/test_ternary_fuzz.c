#include "cml.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "fuzz_shape.h"

static uint64_t rng_state = 0xD1B54A32D192ED03ULL;

/**
 * opsel 0 = where(cond, a, b), 1 = lerp(a, b, t)
 * @param o (int)
 * @return (const char*)
 */
static const char* op_label(int o) {
    return o == 0 ? "uop_where" : o == 1 ? "lerp" : "UOP_WHERE(direct)";
}

static void one_case(int iter, int opsel) {
    int nd[3], sh[3][MAXD];
    for (int k = 0; k < 3; k++) {
        nd[k] = rng_int(1, MAXD);
        for (int i = 0; i < nd[k]; i++)
            sh[k][i] = rng_int(0, 2) ? rng_int(1, 3) : 1;
    }

    int ond = nd[0] > nd[1] ? nd[0] : nd[1];
    if (nd[2] > ond)
        ond = nd[2];
    int osh[MAXD];
    for (int k = 1; k <= ond; k++) {
        int mx = 1;
        for (int t = 0; t < 3; t++) {
            int idx = nd[t] - k;
            int v   = (idx >= 0) ? sh[t][idx] : 1;
            if (v != 1 && mx != 1 && v != mx)
                return;
            if (v > mx)
                mx = v;
        }
        osh[ond - k] = mx;
    }

    int cond_like = (opsel != 1);
    Tensor* t0    = ints_tensor(sh[0], nd[0], iter + 1, cond_like ? -2 : -4, cond_like ? 2 : 4);
    Tensor* t1    = ints_tensor(sh[1], nd[1], iter + 2, -4, 4);
    Tensor* t2    = ints_tensor(sh[2], nd[2], iter + 3, cond_like ? -4 : 0, cond_like ? 4 : 1);
    if (!t0 || !t1 || !t2) {
        failures++;
        cml_reset_ir_context();
        return;
    }

    Tensor* r;
    if (opsel == 0) {
        WhereParams wp = {.cond = t0, .a = t1, .b = t2};
        r              = uop_where(&wp);
    } else if (opsel == 1) {
        r = uop_lerp(t0, t1, t2);
    } else {
        CMLGraph_t ir  = cml_ir_get_or_create_context();
        Tensor* ins[3] = {t0, t1, t2};
        if (!ir || cml_ir_add_uop(ir, UOP_WHERE, ins, 3, NULL) != 0) {
            cml_reset_ir_context();
            return;
        }
        struct IRNode* node = cml_ir_get_tail(ir);
        if (cml_ir_compute_broadcast_shape(node) != 0) {
            cml_reset_ir_context();
            return;
        }
        r = tensor_from_ir_node(node, ir);
    }
    checks++;
    if (!r) {
        printf("  %s iter %d: returned NULL\n", op_label(opsel), iter);
        failures++;
        cml_reset_ir_context();
        return;
    }
    tensor_ensure_executed(r);

    if (!shape_is(r, osh, ond)) {
        printf("  %s iter %d: shape ", op_label(opsel), iter);
        print_dims("[", r->shape, r->ndim, "], expected ");
        print_dims("[", osh, ond, "]   operands");
        for (int k = 0; k < 3; k++)
            print_dims(" [", sh[k], nd[k], "]");
        printf("\n");
        failures++;
        cml_reset_ir_context();
        return;
    }

    size_t st[3][MAXD];
    for (int k = 0; k < 3; k++)
        bcast_strides(sh[k], nd[k], osh, ond, st[k]);
    Tensor* ops[3] = {t0, t1, t2};
    for (size_t i = 0; i < r->numel; i++) {
        float v[3];
        for (int k = 0; k < 3; k++)
            v[k] = tensor_get_float(ops[k], ref_index(st[k], osh, ond, i));
        float want = (opsel == 1) ? (v[0] + v[2] * (v[1] - v[0])) : (v[0] != 0.0f ? v[1] : v[2]);
        float got  = tensor_get_float(r, i);
        if (fabsf(got - want) > fabsf(want) * 1e-5f + 1e-5f) {
            printf("  %s iter %d: [%zu] = %g, expected %g   operands", op_label(opsel), iter, i,
                   got, want);
            for (int k = 0; k < 3; k++)
                print_dims(" [", sh[k], nd[k], "]");
            print_dims(" out=[", osh, ond, "]\n");
            failures++;
            break;
        }
    }
    cml_reset_ir_context();
}

int main(void) {
    cml_init();
    printf("Three-operand ops over random broadcast shapes:\n");

    const int ITERS = 200;
    for (int op = 0; op < 3 && failures < 10; op++)
        for (int i = 0; i < ITERS && failures < 10; i++)
            one_case(i, op);

    printf("\n%d cases, %d failures\n", checks, failures);
    cml_cleanup();
    return failures ? 1 : 0;
}
