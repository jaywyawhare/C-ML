/* Shared cstyle renderer op-expression table: the C-like kernel bodies the
 * Metal/OpenCL/CUDA backends share must be present for the core elementwise ops
 * and use builtins valid across those languages (so one table serves all). */
#include "ops/ir/gpu/cstyle.h"
#include "test_require.h"
#include <stdio.h>
#include <string.h>

static void test_binary_exprs(void) {
    printf("  test_binary_exprs...");
    REQUIRE(strcmp(cml_cstyle_binary_expr(UOP_ADD), "a[idx] + b[idx]") == 0);
    REQUIRE(strcmp(cml_cstyle_binary_expr(UOP_MUL), "a[idx] * b[idx]") == 0);
    REQUIRE(strstr(cml_cstyle_binary_expr(UOP_POW), "pow(") != NULL);
    /* comparison uses a C-style cast valid in both OpenCL C and Metal C++ */
    REQUIRE(strstr(cml_cstyle_binary_expr(UOP_CMPLT), "(float)(") != NULL);
    REQUIRE(cml_cstyle_binary_expr(UOP_MATMUL) == NULL); /* not an elementwise body */
    /* DIV/IDIV are raw (no epsilon guard): GPU must match the validated CPU
     * reference (execution.c: a / b, floorf(a / b)), not diverge from it. */
    REQUIRE(strcmp(cml_cstyle_binary_expr(UOP_DIV), "a[idx] / b[idx]") == 0);
    REQUIRE(strstr(cml_cstyle_binary_expr(UOP_DIV), "1e-8") == NULL);
    REQUIRE(strstr(cml_cstyle_binary_expr(UOP_IDIV), "1e-8") == NULL);
    printf(" PASS\n");
}

static void test_unary_exprs(void) {
    printf("  test_unary_exprs...");
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_NEG), "-a[idx]") == 0);
    REQUIRE(strstr(cml_cstyle_unary_expr(UOP_EXP), "exp(a[idx])") != NULL);
    REQUIRE(strstr(cml_cstyle_unary_expr(UOP_ABS), "fabs(") != NULL);
    REQUIRE(strstr(cml_cstyle_unary_expr(UOP_SQRT), "sqrt(") != NULL);
    REQUIRE(cml_cstyle_unary_expr(UOP_ADD) == NULL); /* not unary */
    /* LOG/SQRT/RECIP are raw: match the validated CPU reference (logf, sqrtf,
     * 1.0f/a), not epsilon-guarded variants that diverge from it. */
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_LOG), "log(a[idx])") == 0);
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_SQRT), "sqrt(a[idx])") == 0);
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_RECIP), "1.0f / a[idx]") == 0);
    printf(" PASS\n");
}

/* The op table is operand-parameterized: apply() takes operand EXPRESSIONS, so a
 * backend plugs in whatever it indexes with. This runs the exact substitution
 * OpenCL's broadcast kernels use, proving cstyle serves the broadcast model
 * (not just same-shape a[idx]) -- the binary kernel body keeps its on-device
 * a[sa?(i%sa):i] indexing while sharing the op mapping. */
static void test_apply_broadcast(void) {
    printf("  test_apply_broadcast...");
    char buf[96];
    const char* A = "a[sa ? (i % sa) : i]";
    const char* B = "b[sb ? (i % sb) : i]";

    REQUIRE(cml_cstyle_binary_apply(UOP_ADD, A, B, buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, "a[sa ? (i % sa) : i] + b[sb ? (i % sb) : i]") == 0);
    REQUIRE(cml_cstyle_binary_apply(UOP_DIV, A, B, buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, "a[sa ? (i % sa) : i] / b[sb ? (i % sb) : i]") == 0);

    /* apply with same-shape operands reproduces the baked expr form exactly. */
    REQUIRE(cml_cstyle_binary_apply(UOP_MUL, "a[idx]", "b[idx]", buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, cml_cstyle_binary_expr(UOP_MUL)) == 0);
    REQUIRE(cml_cstyle_unary_apply(UOP_EXP, "a[idx]", buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, cml_cstyle_unary_expr(UOP_EXP)) == 0);

    /* unsupported ops report 0 (no write). */
    REQUIRE(cml_cstyle_binary_apply(UOP_MATMUL, A, B, buf, sizeof(buf)) == 0);
    printf(" PASS\n");
}

int main(void) {
    printf("Shared cstyle renderer expression table tests\n");
    test_binary_exprs();
    test_unary_exprs();
    test_apply_broadcast();
    printf("All cstyle tests passed.\n");
    return 0;
}
