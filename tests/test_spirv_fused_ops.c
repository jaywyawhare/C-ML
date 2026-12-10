#include "cml.h"
#include "ops/ir/fused_codegen.h"
#include "test_harness.h"
#include <stdio.h>
#include <string.h>

#define SPIRV_MAGIC 0x07230203u
#define OP_EXT_INST 12u
#define OP_FADD 129u
#define OP_FSUB 131u
#define OP_FMUL 133u
#define OP_FDIV 136u
#define OP_FNEGATE 127u

#define GLSL_POW 26u
#define GLSL_EXP 27u
#define GLSL_FABS 4u
#define GLSL_FMAX 40u

#undef TEST
#define TEST(label, cond) CHECK(label, cond)

/**
 * Walk the instruction stream; returns 1 if the module is well formed.
 * @param w (const uint32_t*)
 * @param n (int)
 * @return (int)
 */
static int spirv_walk_ok(const uint32_t* w, int n) {
    if (!w || n < 5 || w[0] != SPIRV_MAGIC)
        return 0;
    int i = 5;
    while (i < n) {
        uint32_t wc = w[i] >> 16;
        if (wc == 0 || i + (int)wc > n)
            return 0;
        i += (int)wc;
    }
    return i == n;
}

/**
 * Does the module contain a core opcode with the given number?
 * @param w (const uint32_t*)
 * @param n (int)
 * @param opcode (uint32_t)
 * @return (int)
 */
static int has_opcode(const uint32_t* w, int n, uint32_t opcode) {
    int i = 5;
    while (i < n) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (wc == 0 || i + (int)wc > n)
            return 0;
        if (op == opcode)
            return 1;
        i += (int)wc;
    }
    return 0;
}

/**
 * Does the module contain an OpExtInst selecting the given GLSL.std.450 op?
 * Layout: [OpExtInst | resultType | resultId | set | instruction | operands...]
 * @param w (const uint32_t*)
 * @param n (int)
 * @param glsl_op (uint32_t)
 * @return (int)
 */
static int has_glsl_inst(const uint32_t* w, int n, uint32_t glsl_op) {
    int i = 5;
    while (i < n) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (wc == 0 || i + (int)wc > n)
            return 0;
        if (op == OP_EXT_INST && wc >= 5 && w[i + 4] == glsl_op)
            return 1;
        i += (int)wc;
    }
    return 0;
}

/**
 * One compute op with `n_src` sources, plus the loads and the store.
 * @param uop (UOpType)
 * @param n_src (int)
 * @param out_words (int*)
 * @return (uint32_t*)
 */
static uint32_t* gen_for_op(UOpType uop, int n_src, int* out_words) {
    CMLLinearOp ops[4];
    memset(ops, 0, sizeof(ops));
    int k = 0;

    for (int s = 0; s < n_src; s++) {
        ops[k].kind     = LINOP_LOAD;
        ops[k].dest_reg = s;
        k++;
    }
    ops[k].kind     = LINOP_COMPUTE;
    ops[k].uop      = uop;
    ops[k].dest_reg = n_src;
    ops[k].num_srcs = n_src;
    for (int s = 0; s < n_src; s++)
        ops[k].src_regs[s] = s;
    k++;

    ops[k].kind     = LINOP_STORE;
    ops[k].dest_reg = n_src;
    k++;

    CMLLinearProgram prog = {.ops = ops, .num_ops = k, .capacity = k, .next_vreg = n_src + 1};
    return cml_spirv_gen_fused_kernel(&prog, 256, out_words);
}

/**
 * Check a uop lowers to the expected GLSL.std.450 or core SPIR-V opcode.
 * @param name (const char*)
 * @param uop (UOpType)
 * @param n_src (int)
 * @param expect_core (uint32_t)
 * @param expect_glsl (uint32_t)
 * @return (void)
 */
static void check_op(const char* name, UOpType uop, int n_src, uint32_t expect_core,
                     uint32_t expect_glsl) {
    int n       = 0;
    uint32_t* w = gen_for_op(uop, n_src, &n);
    char label[96];

    snprintf(label, sizeof(label), "%s: module is well formed", name);
    TEST(label, w && spirv_walk_ok(w, n));

    snprintf(label, sizeof(label), "%s: emits the right instruction", name);
    if (!w) {
        TEST(label, 0);
        return;
    }
    TEST(label, expect_glsl ? has_glsl_inst(w, n, expect_glsl) : has_opcode(w, n, expect_core));
    cml_free(w);
}

/**
 * Check OpExtInstImport names exactly "GLSL.std.450".
 * @param w (const uint32_t*)
 * @param n (int)
 * @return (int)
 */
static int import_string_ok(const uint32_t* w, int n) {
    int i = 5;
    while (i < n) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (wc == 0 || i + (int)wc > n)
            return 0;
        if (op == 11u && wc >= 3)
            return memcmp(&w[i + 2], "GLSL.std.450", 13) == 0;
        i += (int)wc;
    }
    return 0;
}

static char* ptx_for(UOpType uop, int n_src) {
    CMLLinearOp ops[4];
    memset(ops, 0, sizeof(ops));
    int k = 0;
    for (int s = 0; s < n_src; s++) {
        ops[k].kind     = LINOP_LOAD;
        ops[k].dest_reg = s;
        k++;
    }
    ops[k].kind     = LINOP_COMPUTE;
    ops[k].uop      = uop;
    ops[k].dest_reg = n_src;
    ops[k].num_srcs = n_src;
    for (int s = 0; s < n_src; s++)
        ops[k].src_regs[s] = s;
    k++;
    ops[k].kind     = LINOP_STORE;
    ops[k].dest_reg = n_src;
    k++;
    CMLLinearProgram prog = {.ops = ops, .num_ops = k, .capacity = k, .next_vreg = n_src + 1};
    return cml_ptx_gen_fused_kernel(&prog, 256);
}

/**
 * Require both marker instructions/constants to appear in the emitted PTX.
 * @param name (const char*)
 * @param uop (UOpType)
 * @param n_src (int)
 * @param need1 (const char*)
 * @param need2 (const char*)
 * @return (void)
 */
static void check_ptx(const char* name, UOpType uop, int n_src, const char* need1,
                      const char* need2) {
    char* p = ptx_for(uop, n_src);
    char label[96];
    snprintf(label, sizeof(label), "ptx %s: emits %s", name, need1);
    TEST(label, p && strstr(p, need1) != NULL);
    if (need2) {
        snprintf(label, sizeof(label), "ptx %s: emits %s", name, need2);
        TEST(label, p && strstr(p, need2) != NULL);
    }
    cml_free(p);
}

int main(void) {
    cml_init();
    printf("SPIR-V fused-kernel op coverage:\n");

    {
        int n       = 0;
        uint32_t* w = gen_for_op(UOP_ADD, 2, &n);
        TEST("extension set imported as GLSL.std.450", w && import_string_ok(w, n));
        cml_free(w);
    }

    check_op("max", UOP_MAX, 2, 0, GLSL_FMAX);
    check_op("pow", UOP_POW, 2, 0, GLSL_POW);

    check_op("recip", UOP_RECIP, 1, OP_FDIV, 0);
    check_op("sigmoid", UOP_SIGMOID, 1, OP_FDIV, 0);
    check_op("silu", UOP_SILU, 1, OP_FMUL, 0);

    {
        int n       = 0;
        uint32_t* w = gen_for_op(UOP_SIGMOID, 1, &n);
        TEST("sigmoid: composes exp(-x)",
             w && has_glsl_inst(w, n, GLSL_EXP) && has_opcode(w, n, OP_FNEGATE));
        TEST("sigmoid: no substituted fabs", w && !has_glsl_inst(w, n, GLSL_FABS));
        cml_free(w);
    }
    {
        int n       = 0;
        uint32_t* w = gen_for_op(UOP_MAX, 2, &n);
        TEST("max: not emitted as an addition", w && !has_opcode(w, n, OP_FADD));
        cml_free(w);
    }

    check_op("add", UOP_ADD, 2, OP_FADD, 0);
    check_op("sub", UOP_SUB, 2, OP_FSUB, 0);
    check_op("mul", UOP_MUL, 2, OP_FMUL, 0);
    check_op("div", UOP_DIV, 2, OP_FDIV, 0);
    check_op("exp", UOP_EXP, 1, 0, GLSL_EXP);
    check_op("abs", UOP_ABS, 1, 0, GLSL_FABS);
    check_op("neg", UOP_NEG, 1, OP_FNEGATE, 0);

    printf("\nPTX fused-kernel op coverage:\n");
    check_ptx("exp", UOP_EXP, 1, "ex2.approx.f32", "0f3FB8AA3B");
    check_ptx("log", UOP_LOG, 1, "lg2.approx.f32", "0f3F317218");
    check_ptx("max", UOP_MAX, 2, "max.f32", NULL);
    check_ptx("pow", UOP_POW, 2, "lg2.approx.f32", "ex2.approx.f32");
    check_ptx("sin", UOP_SIN, 1, "sin.approx.f32", NULL);
    check_ptx("cos", UOP_COS, 1, "cos.approx.f32", NULL);
    check_ptx("sigmoid", UOP_SIGMOID, 1, "rcp.approx.f32", "0fBFB8AA3B");
    check_ptx("silu", UOP_SILU, 1, "rcp.approx.f32", "mul.f32");
    check_ptx("tanh", UOP_TANH, 1, "rcp.approx.f32", "sub.f32");

    {
        char* p = ptx_for(UOP_MAX, 2);
        TEST("ptx max: not emitted as a copy", p && !strstr(p, "unsupported"));
        cml_free(p);
    }

    cml_cleanup();
    return TEST_SUMMARY();
}
