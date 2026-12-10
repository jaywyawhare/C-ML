#include "ops/ir/gpu/cstyle.h"
#include "test_require.h"
#include <stdio.h>
#include <string.h>

static void test_binary_exprs(void) {
    printf("  test_binary_exprs...");
    REQUIRE(strcmp(cml_cstyle_binary_expr(UOP_ADD), "a[idx] + b[idx]") == 0);
    REQUIRE(strcmp(cml_cstyle_binary_expr(UOP_MUL), "a[idx] * b[idx]") == 0);
    REQUIRE(strstr(cml_cstyle_binary_expr(UOP_POW), "pow(") != NULL);
    REQUIRE(strstr(cml_cstyle_binary_expr(UOP_CMPLT), "(float)(") != NULL);
    REQUIRE(cml_cstyle_binary_expr(UOP_MATMUL) == NULL);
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
    REQUIRE(cml_cstyle_unary_expr(UOP_ADD) == NULL);
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_LOG), "log(a[idx])") == 0);
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_SQRT), "sqrt(a[idx])") == 0);
    REQUIRE(strcmp(cml_cstyle_unary_expr(UOP_RECIP), "1.0f / a[idx]") == 0);
    printf(" PASS\n");
}

static void test_apply_broadcast(void) {
    printf("  test_apply_broadcast...");
    char buf[96];
    const char* A = "a[sa ? (i % sa) : i]";
    const char* B = "b[sb ? (i % sb) : i]";

    REQUIRE(cml_cstyle_binary_apply(UOP_ADD, A, B, buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, "a[sa ? (i % sa) : i] + b[sb ? (i % sb) : i]") == 0);
    REQUIRE(cml_cstyle_binary_apply(UOP_DIV, A, B, buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, "a[sa ? (i % sa) : i] / b[sb ? (i % sb) : i]") == 0);

    REQUIRE(cml_cstyle_binary_apply(UOP_MUL, "a[idx]", "b[idx]", buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, cml_cstyle_binary_expr(UOP_MUL)) == 0);
    REQUIRE(cml_cstyle_unary_apply(UOP_EXP, "a[idx]", buf, sizeof(buf)) > 0);
    REQUIRE(strcmp(buf, cml_cstyle_unary_expr(UOP_EXP)) == 0);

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
