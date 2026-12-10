/**
 * REQUIRE: an assertion that evaluates its argument once and aborts on failure, even under NDEBUG.
 */
#ifndef CML_TEST_REQUIRE_H
#define CML_TEST_REQUIRE_H

#include <stdio.h>
#include <stdlib.h>

#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            fprintf(stderr, "%s:%d: REQUIRE failed: %s\n", __FILE__, __LINE__, #expr);             \
            fflush(stderr);                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

#endif
