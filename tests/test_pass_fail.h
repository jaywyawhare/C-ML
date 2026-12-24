#ifndef CML_TEST_PASS_FAIL_H
#define CML_TEST_PASS_FAIL_H

#include "test_harness.h"

#undef TEST
#define TEST(name)                                                                                 \
    do {                                                                                           \
        printf("  TEST: %-50s ", #name);                                                           \
    } while (0)

#define PASS()                                                                                     \
    do {                                                                                           \
        printf("[PASS]\n");                                                                        \
        tests_run++;                                                                               \
        tests_passed++;                                                                            \
    } while (0)

#define FAIL(msg)                                                                                  \
    do {                                                                                           \
        printf("[FAIL] %s\n", (msg));                                                              \
        tests_run++;                                                                               \
    } while (0)

#define ASSERT_NOT_NULL(ptr)                                                                       \
    do {                                                                                           \
        if ((ptr) == NULL) {                                                                       \
            FAIL(#ptr " is NULL");                                                                 \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#endif
