#ifndef CML_CORE_JSON_H
#define CML_CORE_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_JSON_MAX_DEPTH 128

typedef enum CMLJsonType {
    CML_JSON_NULL,
    CML_JSON_BOOL,
    CML_JSON_NUMBER,
    CML_JSON_STRING,
    CML_JSON_ARRAY,
    CML_JSON_OBJECT,
} CMLJsonType;

typedef struct CMLJsonValue CMLJsonValue;

struct CMLJsonValue {
    CMLJsonType type;
    bool boolean;
    bool is_int;
    int64_t integer;
    double number;
    char* string;
    size_t length;
    size_t count;
    CMLJsonValue* items;
    char** keys;
    size_t* key_lengths;
};

/**
 * Parse exactly `len` bytes of RFC 8259 JSON (UTF-8, nesting at most CML_JSON_MAX_DEPTH) into a
 * tree the caller frees with cml_json_free; NULL on error with a message in `err` if given.
 * @param text (const char*)
 * @param len (size_t)
 * @param err (char*)
 * @param err_size (size_t)
 * @return (CMLJsonValue*)
 */
CMLJsonValue* cml_json_parse(const char* text, size_t len, char* err, size_t err_size);

/**
 * Free a tree returned by cml_json_parse (NULL is a no-op).
 * @param v (CMLJsonValue*)
 * @return (void)
 */
void cml_json_free(CMLJsonValue* v);

/**
 * Member `key` of object `obj` (the last one if repeated), or NULL if absent or not an object.
 * @param obj (const CMLJsonValue*)
 * @param key (const char*)
 * @return (const CMLJsonValue*)
 */
const CMLJsonValue* cml_json_get(const CMLJsonValue* obj, const char* key);

/**
 * Element `i` of an array or object, or NULL if out of range or not a container.
 * @param v (const CMLJsonValue*)
 * @param i (size_t)
 * @return (const CMLJsonValue*)
 */
const CMLJsonValue* cml_json_at(const CMLJsonValue* v, size_t i);

/**
 * Key of member `i` of an object, or NULL if out of range or not an object.
 * @param obj (const CMLJsonValue*)
 * @param i (size_t)
 * @return (const char*)
 */
const char* cml_json_key_at(const CMLJsonValue* obj, size_t i);

/**
 * Number of elements of an array or members of an object; 0 for anything else.
 * @param v (const CMLJsonValue*)
 * @return (size_t)
 */
size_t cml_json_count(const CMLJsonValue* v);

/**
 * Decoded UTF-8 contents of a string value, or NULL if `v` is not a string.
 * @param v (const CMLJsonValue*)
 * @return (const char*)
 */
const char* cml_json_string(const CMLJsonValue* v);

/**
 * Store an integer-valued number that fits int64 exactly in `out`; false otherwise.
 * @param v (const CMLJsonValue*)
 * @param out (int64_t*)
 * @return (bool)
 */
bool cml_json_int64(const CMLJsonValue* v, int64_t* out);

/**
 * Store a number value as a double in `out`; false if `v` is not a number.
 * @param v (const CMLJsonValue*)
 * @param out (double*)
 * @return (bool)
 */
bool cml_json_number(const CMLJsonValue* v, double* out);

/**
 * Store a true/false value in `out`; false if `v` is not a boolean.
 * @param v (const CMLJsonValue*)
 * @param out (bool*)
 * @return (bool)
 */
bool cml_json_bool(const CMLJsonValue* v, bool* out);

#ifdef __cplusplus
}
#endif

#endif
