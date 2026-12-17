#include "cml.h"
#include "ops/ir/ir.h"
#include "ops/ir/gpu/ptx_codegen.h"
#include "ptx_interp.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define N 37

static int checks = 0, failures = 0;
static CMLPTXCodegen* g_cg;

/**
 * Record one failed check.
 * @param name (const char*)
 * @param why (const char*)
 * @return (void)
 */
static void fail(const char* name, const char* why) {
    printf("  %-10s %s\n", name, why);
    failures++;
}

/**
 * Build `op` on fresh inputs, print its node's PTX, run it in the PTX interpreter and compare
 * with the CPU result; `need` must appear in the PTX and `banned` (if given) must not.
 * @param name (const char*)
 * @param op (UOpType)
 * @param nargs (int)
 * @param need (const char*)
 * @param banned (const char*)
 * @return (void)
 */
static void check(const char* name, UOpType op, int nargs, const char* need, const char* banned) {
    checks++;
    float a[N], b[N], out[N];
    for (int i = 0; i < N; i++) {
        a[i]   = 0.25f + 3.0f * ((float)i + 0.5f) / (float)N;
        b[i]   = (i % 3 == 0) ? a[i] : 2.5f - 4.0f * ((float)i + 0.25f) / (float)N;
        out[i] = -12345.0f;
    }
    Tensor* ta = cml_tensor_1d(a, N);
    Tensor* tb = cml_tensor_1d(b, N);
    Tensor* r  = NULL;
    switch (op) {
    case UOP_NEG:
        r = uop_neg(ta);
        break;
    case UOP_SQRT:
        r = uop_sqrt(ta);
        break;
    case UOP_EXP:
        r = uop_exp(ta);
        break;
    case UOP_LOG:
        r = uop_log(ta);
        break;
    case UOP_TANH:
        r = uop_tanh(ta);
        break;
    case UOP_SIGMOID:
        r = uop_sigmoid(ta);
        break;
    case UOP_SILU:
        r = uop_silu(ta);
        break;
    case UOP_ADD:
        r = uop_add(ta, tb);
        break;
    case UOP_SUB:
        r = uop_sub(ta, tb);
        break;
    case UOP_MUL:
        r = uop_mul(ta, tb);
        break;
    case UOP_DIV:
        r = uop_div(ta, tb);
        break;
    case UOP_MAX:
        r = uop_max(ta, tb);
        break;
    default:
        break;
    }

    int arity = 0;
    char* ptx =
        r && r->ir_node ? cml_ptx_gen_node(g_cg, (struct IRNode*)r->ir_node, "k", &arity) : NULL;
    if (!ptx) {
        fail(name, "generator returned NULL");
    } else if (arity != nargs) {
        fail(name, "wrong kernel arity");
    } else if (strstr(ptx, "%%")) {
        fail(name, "emits '%%' -- register names are not valid PTX");
    } else if (need && !strstr(ptx, need)) {
        fail(name, "missing expected instruction");
    } else if (banned && strstr(ptx, banned)) {
        fail(name, "emits a banned instruction");
    } else {
        PtxiState st;
        memset(&st, 0, sizeof(st));
        ptxi_add_buffer(&st, nargs == 1 ? "in" : "a", a, N);
        if (nargs == 2)
            ptxi_add_buffer(&st, "b", b, N);
        ptxi_add_buffer(&st, "out", out, N);
        const uint32_t grid[2] = {(N + 7) / 8, 1}, block[2] = {8, 1};
        if (!ptxi_run_grid(&st, ptx, N, grid, block)) {
            fail(name, st.err);
        } else if (tensor_ensure_executed(r) != 0 || !r->data) {
            fail(name, "CPU reference failed");
        } else {
            const float* want = (const float*)r->data;
            for (int i = 0; i < N; i++) {
                float tol = 2e-5f * fmaxf(1.0f, fabsf(want[i]));
                if (!(fabsf(out[i] - want[i]) <= tol)) {
                    printf("  %-10s i=%d got=%g want=%g\n", name, i, (double)out[i],
                           (double)want[i]);
                    failures++;
                    break;
                }
            }
        }
    }
    cml_free(ptx);
    tensor_free(ta);
    tensor_free(tb);
    cml_reset_ir_context();
}

int main(void) {
    cml_init();
    g_cg = cml_ptx_codegen_create(75, NULL);
    printf("Node-level PTX generation (CUDA and NV driver paths):\n");

    check("neg", UOP_NEG, 1, "neg.f32", NULL);
    check("sqrt", UOP_SQRT, 1, "sqrt.rn.f32", "sqrt.approx");
    check("exp", UOP_EXP, 1, "0f3FB8AA3B", NULL);
    check("log", UOP_LOG, 1, "0f3F317218", NULL);
    check("tanh", UOP_TANH, 1, "rcp.rn.f32", "rcp.approx");
    check("sigmoid", UOP_SIGMOID, 1, "rcp.rn.f32", "rcp.approx");
    check("silu", UOP_SILU, 1, "rcp.rn.f32", "rcp.approx");

    check("add", UOP_ADD, 2, "add.f32", NULL);
    check("sub", UOP_SUB, 2, "sub.f32", NULL);
    check("mul", UOP_MUL, 2, "mul.f32", NULL);
    check("div", UOP_DIV, 2, "div.rn.f32", "div.approx");
    check("max", UOP_MAX, 2, "selp.f32", NULL);

    printf("\n%d checks, %d failures\n", checks, failures);
    cml_ptx_codegen_destroy(g_cg);
    cml_cleanup();
    return failures ? 1 : 0;
}
