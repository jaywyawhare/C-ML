/**
 * Test counters and reporting macros shared by the test programs.
 */
#ifndef CML_TEST_HARNESS_H
#define CML_TEST_HARNESS_H

#include <stdio.h>

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST_CASE(name)                                                                            \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-55s ", #name);                                                                 \
        fflush(stdout);                    \
        if (test_##name()) {                                                                       \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else {                                                                                   \
            printf("[FAIL]\n");                                                                    \
        }                                                                                          \
    } while (0)

#define TEST(name) TEST_CASE(name)

#define CHECK(name, cond)                                                                          \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-55s ", name);                                                                  \
        if (cond) {                                                                                \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else {                                                                                   \
            printf("[FAIL]\n");                                                                    \
        }                                                                                          \
    } while (0)

#define TEST_SUMMARY()                                                                             \
    (printf("\nResults: %d/%d passed\n", tests_passed, tests_run),                                 \
     tests_passed == tests_run ? 0 : 1)

#endif
