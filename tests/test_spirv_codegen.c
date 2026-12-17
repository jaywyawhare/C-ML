#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

#include "ops/ir/gpu/vk_shaders.h"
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
#define OP_EXT_INST 12u
#define OP_IS_NAN 156u
#define GLSL_FMIN 37u
#define GLSL_FMAX 40u
#define GLSL_NMIN 79u
#define GLSL_NMAX 80u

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

/**
 * Counts OpIsNan and GLSL.std.450 min/max instructions in a module.
 * @param w (const uint32_t*)
 * @param nbytes (size_t)
 * @param is_nan (int*)
 * @param minmax (int*)
 * @return (void)
 */
static void count_nan_ops(const uint32_t* w, size_t nbytes, int* is_nan, int* minmax) {
    size_t n = nbytes / sizeof(uint32_t);
    *is_nan = *minmax = 0;
    for (size_t i = 5; i < n;) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n)
            return;
        if (op == OP_IS_NAN)
            (*is_nan)++;
        if (op == OP_EXT_INST && wc >= 5) {
            uint32_t inst = w[i + 4];
            if (inst == GLSL_FMIN || inst == GLSL_FMAX || inst == GLSL_NMIN || inst == GLSL_NMAX)
                (*minmax)++;
        }
        i += wc;
    }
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
    printf("Vulkan SPIR-V module validation:\n");

    TEST("binary module", validate_spirv(VK_SPV_BINARY, VK_SPV_BINARY_SIZE) &&
                              spirv_structure_ok(VK_SPV_BINARY, VK_SPV_BINARY_SIZE));
    TEST("unary module", validate_spirv(VK_SPV_UNARY, VK_SPV_UNARY_SIZE) &&
                             spirv_structure_ok(VK_SPV_UNARY, VK_SPV_UNARY_SIZE));
    TEST("matmul module", validate_spirv(VK_SPV_MATMUL, VK_SPV_MATMUL_SIZE) &&
                              spirv_structure_ok(VK_SPV_MATMUL, VK_SPV_MATMUL_SIZE));

    int is_nan = 0, minmax = 0;
    count_nan_ops(VK_SPV_BINARY, VK_SPV_BINARY_SIZE, &is_nan, &minmax);
    TEST("binary max keeps NaN (OpIsNan, no FMax)", is_nan >= 2 && minmax == 0);
    count_nan_ops(VK_SPV_UNARY, VK_SPV_UNARY_SIZE, &is_nan, &minmax);
    TEST("unary has no GLSL min/max", minmax == 0);

    return TEST_SUMMARY();
}
