#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "core/json.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

/**
 * True when `text` (NUL-terminated) parses; the tree is freed.
 * @param text (const char*)
 * @return (int)
 */
static int parses(const char* text) {
    CMLJsonValue* v = cml_json_parse(text, strlen(text), NULL, 0);
    cml_json_free(v);
    return v != NULL;
}

/**
 * Parse `text` and compare its string value against `want` of `want_len` bytes.
 * @param text (const char*)
 * @param want (const char*)
 * @param want_len (size_t)
 * @return (int)
 */
static int string_is(const char* text, const char* want, size_t want_len) {
    CMLJsonValue* v = cml_json_parse(text, strlen(text), NULL, 0);
    int ok          = v && cml_json_string(v) && v->length == want_len &&
             memcmp(v->string, want, want_len) == 0 && v->string[want_len] == '\0';
    cml_json_free(v);
    return ok;
}

/**
 * Scalars, objects, arrays and lookups of a well-formed document.
 * @return (int)
 */
static int test_structure(void) {
    const char* doc = " {\"a\": [1, -2.5e1, true, false, null], \"b\": {\"c\": \"d\"}, \"a\": 7} ";
    CMLJsonValue* v = cml_json_parse(doc, strlen(doc), NULL, 0);
    if (!v || v->type != CML_JSON_OBJECT || cml_json_count(v) != 3)
        return cml_json_free(v), 0;
    int64_t i               = 0;
    double d                = 0;
    bool b                  = true;
    const CMLJsonValue* arr = cml_json_at(v, 0);
    int ok = cml_json_count(arr) == 5 && cml_json_int64(cml_json_at(arr, 0), &i) && i == 1 &&
             cml_json_number(cml_json_at(arr, 1), &d) && d == -25.0 &&
             cml_json_bool(cml_json_at(arr, 2), &b) && b &&
             cml_json_bool(cml_json_at(arr, 3), &b) && !b &&
             cml_json_at(arr, 4)->type == CML_JSON_NULL && cml_json_at(arr, 5) == NULL &&
             strcmp(cml_json_string(cml_json_get(cml_json_get(v, "b"), "c")), "d") == 0 &&
             cml_json_int64(cml_json_get(v, "a"), &i) && i == 7 &&
             strcmp(cml_json_key_at(v, 1), "b") == 0 && cml_json_get(v, "zz") == NULL &&
             cml_json_get(arr, "a") == NULL && cml_json_string(arr) == NULL;
    cml_json_free(v);
    return ok;
}

/**
 * All simple escapes, \uXXXX in each UTF-8 width, surrogate pairs, lone surrogates and \u0000.
 * @return (int)
 */
static int test_escapes_and_unicode(void) {
    return string_is("\"\\\"\\\\\\/\\b\\f\\n\\r\\t\"", "\"\\/\b\f\n\r\t", 8) &&
           string_is("\"\\u0041\\u00e9\\u20AC\"", "A\xC3\xA9\xE2\x82\xAC", 6) &&
           string_is("\"\\uD83D\\uDE00\"", "\xF0\x9F\x98\x80", 4) &&
           string_is("\"\\uD800x\"", "\xEF\xBF\xBDx", 4) &&
           string_is("\"\\uDC00\"", "\xEF\xBF\xBD", 3) &&
           string_is("\"\\uD800\\u0041\"",
                     "\xEF\xBF\xBD"
                     "A",
                     4) &&
           string_is("\"a\\u0000b\"", "a\0b", 3) &&
           string_is("\"\xC3\xA9\xF0\x9F\x98\x80\"", "\xC3\xA9\xF0\x9F\x98\x80", 6);
}

/**
 * Numbers: exact int64 range, overflow to double, and RFC grammar violations.
 * @return (int)
 */
static int test_numbers(void) {
    const char* big = "[9223372036854775807, -9223372036854775808, 9223372036854775808, 4.0, 0.5,"
                      " 1E2, -0]";
    CMLJsonValue* v = cml_json_parse(big, strlen(big), NULL, 0);
    int64_t i       = 0;
    double d        = 0;
    int ok          = v && cml_json_int64(cml_json_at(v, 0), &i) && i == INT64_MAX &&
             cml_json_int64(cml_json_at(v, 1), &i) && i == INT64_MIN &&
             !cml_json_int64(cml_json_at(v, 2), &i) && cml_json_number(cml_json_at(v, 2), &d) &&
             d == 9223372036854775808.0 && cml_json_int64(cml_json_at(v, 3), &i) && i == 4 &&
             !cml_json_int64(cml_json_at(v, 4), &i) && cml_json_int64(cml_json_at(v, 5), &i) &&
             i == 100 && cml_json_int64(cml_json_at(v, 6), &i) && i == 0;
    cml_json_free(v);
    const char* bad[] = {"01", "+1",  ".5",   "1.",  "1e",      "1e+",
                         "-",  "--1", "0x10", "NaN", "Infinity"};
    for (size_t k = 0; k < sizeof(bad) / sizeof(bad[0]); k++)
        ok = ok && !parses(bad[k]);
    return ok;
}

/**
 * Malformed documents are rejected with an error message, never read past.
 * @return (int)
 */
static int test_malformed(void) {
    const char* bad[] = {"",
                         "   ",
                         "{",
                         "[1,]",
                         "[1 2]",
                         "{\"a\" 1}",
                         "{\"a\":}",
                         "{a:1}",
                         "{\"a\":1,}",
                         "\"abc",
                         "\"\\x\"",
                         "\"\\u12\"",
                         "\"\\uZZZZ\"",
                         "\"a\tb\"",
                         "tru",
                         "nul",
                         "[] []",
                         "{}x",
                         "\"\xC0\xAF\"",
                         "\"\xED\xA0\x80\"",
                         "\"\xF4\x90\x80\x80\"",
                         "\"\xE2\x82\"",
                         "'a'"};
    int ok            = 1;
    for (size_t k = 0; k < sizeof(bad) / sizeof(bad[0]); k++) {
        char err[128];
        CMLJsonValue* v = cml_json_parse(bad[k], strlen(bad[k]), err, sizeof(err));
        ok              = ok && v == NULL && err[0] != '\0';
        cml_json_free(v);
    }
    return ok && cml_json_parse(NULL, 4, NULL, 0) == NULL;
}

/**
 * Inputs cut at every length are rejected, and the parser honors `len` instead of the NUL.
 * @return (int)
 */
static int test_truncated(void) {
    const char* doc = "{\"k\": [\"\\uD83D\\uDE00\", 12.5e-3, {\"x\": null}], \"t\": true}";
    size_t n        = strlen(doc);
    int ok          = parses(doc);
    for (size_t cut = 0; cut < n && ok; cut++) {
        char* heap = cml_malloc(cut ? cut : 1);
        memcpy(heap, doc, cut);
        CMLJsonValue* v = cml_json_parse(heap, cut, NULL, 0);
        ok              = v == NULL;
        cml_json_free(v);
        cml_free(heap);
    }
    CMLJsonValue* v = cml_json_parse("[1]garbage", 3, NULL, 0);
    ok              = ok && v && cml_json_count(v) == 1;
    cml_json_free(v);
    return ok;
}

/**
 * Nesting of exactly CML_JSON_MAX_DEPTH containers parses; one more is rejected.
 * @return (int)
 */
static int test_depth_limit(void) {
    int ok = 1;
    for (int depth = CML_JSON_MAX_DEPTH; depth <= CML_JSON_MAX_DEPTH + 1; depth++) {
        char* doc = cml_malloc((size_t)depth * 2);
        memset(doc, '[', (size_t)depth);
        memset(doc + depth, ']', (size_t)depth);
        CMLJsonValue* v = cml_json_parse(doc, (size_t)depth * 2, NULL, 0);
        ok              = ok && (depth == CML_JSON_MAX_DEPTH ? v != NULL : v == NULL);
        cml_json_free(v);
        cml_free(doc);
    }
    char* deep = cml_malloc(100001);
    memset(deep, '[', 100000);
    deep[100000] = '\0';
    char err[128];
    CMLJsonValue* v = cml_json_parse(deep, 100000, err, sizeof(err));
    ok              = ok && v == NULL && strstr(err, "deep") != NULL;
    cml_free(deep);
    const char* mixed = "{\"a\":[{\"b\":[[{}]]}]}";
    return ok && parses(mixed);
}

/**
 * Entry point.
 * @return (int)
 */
int main(void) {
    printf("=== JSON Parser Tests ===\n");
    TEST(structure);
    TEST(escapes_and_unicode);
    TEST(numbers);
    TEST(malformed);
    TEST(truncated);
    TEST(depth_limit);
    return TEST_SUMMARY();
}
