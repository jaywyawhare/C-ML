#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

#include "cml.h"
#include "ops/ir/gpu/spirv_codegen.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

#define SPIRV_MAGIC 0x07230203u
#define OP_EXECUTION_MODE 16u
#define EXEC_MODE_LOCAL_SIZE 17u
#define OP_EXT_INST_IMPORT 11u
#define OP_CONSTANT 43u
#define OP_FUNCTION 54u
#define OP_LOOP_MERGE 246u
#define OP_BRANCH 249u
#define OP_BRANCH_CONDITIONAL 250u
#define GLSL_STD_450_WORD0 0x4C534C47u

/**
 * Returns 1 if the word stream is a well-formed SPIR-V module with a correct
 * LocalSize OpExecutionMode; 0 otherwise.
 * @param w (const uint32_t*)
 * @param nbytes (size_t)
 * @return (int)
 */
static int validate_spirv(const uint32_t* w, size_t nbytes) {
    if (!w || nbytes < 5 * sizeof(uint32_t))
        return 0;
    size_t n = nbytes / sizeof(uint32_t);
    if (w[0] != SPIRV_MAGIC) {
        printf("(bad magic 0x%08x) ", w[0]);
        return 0;
    }

    size_t i            = 5;
    int found_exec_mode = 0;
    while (i < n) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n) {
            printf("(desync at word %zu wc=%u) ", i, wc);
            return 0;
        }
        if (op == OP_EXECUTION_MODE) {
            if (wc != 6 || w[i + 2] != EXEC_MODE_LOCAL_SIZE) {
                printf("(bad ExecutionMode) ");
                return 0;
            }
            found_exec_mode = 1;
        }
        i += wc;
    }
    if (i != n) {
        printf("(instructions don't fill module) ");
        return 0;
    }
    if (!found_exec_mode) {
        printf("(no OpExecutionMode) ");
        return 0;
    }
    return 1;
}

/**
 * Checks the structural rules spirv-val enforces that the emitters once broke.
 * @param w const uint32_t* - module words
 * @param nbytes size_t - module size in bytes
 * @return int - 1 if the import is GLSL.std.450, no constant follows the first
 * function, and every OpLoopMerge is followed by a branch
 */
static int spirv_structure_ok(const uint32_t* w, size_t nbytes) {
    if (!w)
        return 0;
    size_t n        = nbytes / sizeof(uint32_t);
    int in_function = 0;
    int import_ok   = 0;
    for (size_t i = 5; i < n;) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n)
            return 0;
        if (op == OP_EXT_INST_IMPORT)
            import_ok = wc >= 3 && w[i + 2] == GLSL_STD_450_WORD0;
        if (op == OP_FUNCTION)
            in_function = 1;
        if (op == OP_CONSTANT && in_function) {
            printf("(constant inside function) ");
            return 0;
        }
        if (op == OP_LOOP_MERGE) {
            uint32_t next = i + wc < n ? (w[i + wc] & 0xFFFFu) : 0;
            if (next != OP_BRANCH && next != OP_BRANCH_CONDITIONAL) {
                printf("(loop merge not followed by branch) ");
                return 0;
            }
        }
        i += wc;
    }
    if (!import_ok)
        printf("(bad GLSL.std.450 import) ");
    return import_ok;
}

#undef TEST
#define TEST(label, cond)                                                                          \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-40s ", label);                                                                 \
        if (cond) {                                                                                \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else                                                                                     \
            printf("[FAIL]\n");                                                                    \
    } while (0)

int main(void) {
    printf("SPIR-V codegen validation:\n");
    CMLSPIRVCodegen* cg = cml_spirv_codegen_create();
    if (!cg) {
        printf("codegen_create failed\n");
        return 1;
    }

    size_t sz = 0;
    uint32_t* w;

    w = cml_spirv_gen_unary(cg, UOP_NEG, "neg", &sz);
    TEST("unary (neg)", validate_spirv(w, sz));
    if (w)
        cml_free(w);

    w = cml_spirv_gen_binary(cg, UOP_ADD, "add", &sz);
    TEST("binary (add)", validate_spirv(w, sz));
    if (w)
        cml_free(w);

    w = cml_spirv_gen_fill(cg, 1.5f, "fill", &sz);
    TEST("fill", validate_spirv(w, sz));
    if (w)
        cml_free(w);

    w = cml_spirv_gen_matmul(cg, "matmul", &sz);
    TEST("matmul", validate_spirv(w, sz));
    TEST("matmul structure", spirv_structure_ok(w, sz));
    if (w)
        cml_free(w);

    w = cml_spirv_gen_unary(cg, UOP_RECIP, "recip", &sz);
    TEST("unary (recip) structure", spirv_structure_ok(w, sz));
    if (w)
        cml_free(w);

    w = cml_spirv_gen_reduction(cg, UOP_SUM, "sum", &sz);
    TEST("reduction (sum)", validate_spirv(w, sz) && spirv_structure_ok(w, sz));
    if (w)
        cml_free(w);

    w = cml_spirv_gen_reduction(cg, UOP_MAX_REDUCE, "max", &sz);
    TEST("reduction (max) unsupported", w == NULL);
    if (w)
        cml_free(w);

    cml_spirv_codegen_destroy(cg);
    return TEST_SUMMARY();
}
