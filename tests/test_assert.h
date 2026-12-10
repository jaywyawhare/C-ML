/**
 * Bail-on-first-failure assertion helpers for the codegen suites; do not mix with test_harness.h.
 */
#ifndef CML_TEST_ASSERT_H
#define CML_TEST_ASSERT_H

#include <stdio.h>

static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT(cond, msg)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            printf("  FAIL: %s (line %d)\n", msg, __LINE__);                                       \
            tests_failed++;                                                                        \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#endif
