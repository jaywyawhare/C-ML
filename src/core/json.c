#include "core/json.h"
#include "alloc/cml_allocator.h"
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct JsonParser {
    const unsigned char* s;
    size_t len;
    size_t pos;
    char* err;
    size_t err_size;
} JsonParser;

/**
 * Record `msg` with the current byte offset in the caller's error buffer and return false.
 * @param P (JsonParser*)
 * @param msg (const char*)
 * @return (bool)
 */
static bool json_fail(JsonParser* P, const char* msg) {
    if (P->err && P->err_size && !P->err[0])
        snprintf(P->err, P->err_size, "%s at byte %zu", msg, P->pos);
    return false;
}

/**
 * Free everything a value owns (not the value struct itself) and reset it to null.
 * @param v (CMLJsonValue*)
 * @return (void)
 */
static void json_clear(CMLJsonValue* v) {
    for (size_t i = 0; i < v->count; i++) {
        json_clear(&v->items[i]);
        if (v->keys)
            cml_free(v->keys[i]);
    }
    cml_free(v->items);
    cml_free(v->keys);
    cml_free(v->key_lengths);
    cml_free(v->string);
    memset(v, 0, sizeof(*v));
}

/**
 * Advance past JSON whitespace (space, tab, LF, CR).
 * @param P (JsonParser*)
 * @return (void)
 */
static void json_skip_ws(JsonParser* P) {
    while (P->pos < P->len) {
        unsigned char c = P->s[P->pos];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
            break;
        P->pos++;
    }
}

/**
 * Length of the well-formed UTF-8 sequence at `s` (at most `avail` bytes), or 0 if invalid.
 * @param s (const unsigned char*)
 * @param avail (size_t)
 * @return (size_t)
 */
static size_t json_utf8_len(const unsigned char* s, size_t avail) {
    unsigned char c  = s[0];
    unsigned char lo = 0x80, hi = 0xBF;
    size_t n;
    if (c < 0x80)
        return 1;
    if (c >= 0xC2 && c <= 0xDF)
        n = 2;
    else if (c >= 0xE0 && c <= 0xEF) {
        n = 3;
        if (c == 0xE0)
            lo = 0xA0;
        else if (c == 0xED)
            hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        n = 4;
        if (c == 0xF0)
            lo = 0x90;
        else if (c == 0xF4)
            hi = 0x8F;
    } else
        return 0;
    if (avail < n || s[1] < lo || s[1] > hi)
        return 0;
    for (size_t i = 2; i < n; i++)
        if ((s[i] & 0xC0) != 0x80)
            return 0;
    return n;
}

/**
 * Parse four hex digits at `s` into `out`; false if any is not a hex digit.
 * @param s (const unsigned char*)
 * @param out (unsigned*)
 * @return (bool)
 */
static bool json_hex4(const unsigned char* s, unsigned* out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9')
            v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f')
            v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F')
            v |= (unsigned)(c - 'A' + 10);
        else
            return false;
    }
    *out = v;
    return true;
}

/**
 * Encode code point `cp` as UTF-8 at `out`, returning the number of bytes written.
 * @param out (char*)
 * @param cp (unsigned)
 * @return (size_t)
 */
static size_t json_put_utf8(char* out, unsigned cp) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/**
 * Parse the string literal at the cursor into a new NUL-terminated buffer; lone surrogate
 * escapes decode to U+FFFD.
 * @param P (JsonParser*)
 * @param out (char**)
 * @param out_len (size_t*)
 * @return (bool)
 */
static bool json_parse_string(JsonParser* P, char** out, size_t* out_len) {
    size_t end = ++P->pos;
    while (end < P->len && P->s[end] != '"')
        end += P->s[end] == '\\' ? 2 : 1;
    if (end >= P->len)
        return json_fail(P, "unterminated string");
    char* buf = cml_malloc(end - P->pos + 1);
    if (!buf)
        return json_fail(P, "out of memory");
    size_t o = 0;
    while (P->pos < end) {
        unsigned char c = P->s[P->pos];
        if (c < 0x20) {
            cml_free(buf);
            return json_fail(P, "control character in string");
        }
        if (c != '\\') {
            size_t n = json_utf8_len(P->s + P->pos, end - P->pos);
            if (!n) {
                cml_free(buf);
                return json_fail(P, "invalid UTF-8 in string");
            }
            memcpy(buf + o, P->s + P->pos, n);
            o += n;
            P->pos += n;
            continue;
        }
        unsigned char e = P->s[P->pos + 1];
        P->pos += 2;
        unsigned cp;
        switch (e) {
        case '"':
        case '\\':
        case '/':
            cp = e;
            break;
        case 'b':
            cp = '\b';
            break;
        case 'f':
            cp = '\f';
            break;
        case 'n':
            cp = '\n';
            break;
        case 'r':
            cp = '\r';
            break;
        case 't':
            cp = '\t';
            break;
        case 'u': {
            if (end - P->pos < 4 || !json_hex4(P->s + P->pos, &cp)) {
                cml_free(buf);
                return json_fail(P, "invalid \\u escape");
            }
            P->pos += 4;
            unsigned lo;
            if (cp >= 0xD800 && cp < 0xDC00 && end - P->pos >= 6 && P->s[P->pos] == '\\' &&
                P->s[P->pos + 1] == 'u' && json_hex4(P->s + P->pos + 2, &lo) && lo >= 0xDC00 &&
                lo < 0xE000) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                P->pos += 6;
            } else if (cp >= 0xD800 && cp < 0xE000) {
                cp = 0xFFFD;
            }
            break;
        }
        default:
            cml_free(buf);
            return json_fail(P, "invalid escape");
        }
        o += json_put_utf8(buf + o, cp);
    }
    buf[o] = '\0';
    P->pos = end + 1;
    *out   = buf;
    if (out_len)
        *out_len = o;
    return true;
}

/**
 * Parse an RFC 8259 number at the cursor, keeping an exact int64 when the lexeme is an
 * integer that fits.
 * @param P (JsonParser*)
 * @param out (CMLJsonValue*)
 * @return (bool)
 */
static bool json_parse_number(JsonParser* P, CMLJsonValue* out) {
    const unsigned char* s = P->s;
    size_t start = P->pos, i = P->pos;
    bool neg = i < P->len && s[i] == '-';
    if (neg)
        i++;
    if (i >= P->len || s[i] < '0' || s[i] > '9')
        return json_fail(P, "invalid number");
    if (s[i] == '0')
        i++;
    else
        while (i < P->len && s[i] >= '0' && s[i] <= '9')
            i++;
    size_t int_end = i;
    if (i < P->len && s[i] == '.') {
        i++;
        if (i >= P->len || s[i] < '0' || s[i] > '9')
            return json_fail(P, "invalid number");
        while (i < P->len && s[i] >= '0' && s[i] <= '9')
            i++;
    }
    if (i < P->len && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < P->len && (s[i] == '+' || s[i] == '-'))
            i++;
        if (i >= P->len || s[i] < '0' || s[i] > '9')
            return json_fail(P, "invalid number");
        while (i < P->len && s[i] >= '0' && s[i] <= '9')
            i++;
    }

    out->type = CML_JSON_NUMBER;
    if (int_end == i) {
        uint64_t mag = 0;
        bool fits    = true;
        for (size_t k = start + neg; k < i && fits; k++) {
            unsigned d = (unsigned)(s[k] - '0');
            if (mag > (UINT64_MAX - d) / 10)
                fits = false;
            else
                mag = mag * 10 + d;
        }
        if (fits && (neg ? mag <= (uint64_t)INT64_MAX + 1 : mag <= (uint64_t)INT64_MAX)) {
            out->is_int  = true;
            out->integer = neg ? (int64_t)(0 - mag) : (int64_t)mag;
        }
    }

    size_t n = i - start;
    char small[64];
    char* lex = n < sizeof(small) ? small : cml_malloc(n + 1);
    if (!lex)
        return json_fail(P, "out of memory");
    memcpy(lex, s + start, n);
    lex[n]            = '\0';
    const char* point = localeconv()->decimal_point;
    if (point && point[0] && point[0] != '.' && !point[1]) {
        char* dot = strchr(lex, '.');
        if (dot)
            *dot = point[0];
    }
    out->number = strtod(lex, NULL);
    if (lex != small)
        cml_free(lex);
    P->pos = i;
    return true;
}

static bool json_parse_value(JsonParser* P, CMLJsonValue* out, int depth);

/**
 * Grow the parallel item (and, for objects, key) arrays of `v` to hold one more member.
 * @param P (JsonParser*)
 * @param v (CMLJsonValue*)
 * @param cap (size_t*)
 * @return (bool)
 */
static bool json_reserve(JsonParser* P, CMLJsonValue* v, size_t* cap) {
    if (v->count < *cap)
        return true;
    size_t ncap         = *cap ? *cap * 2 : 4;
    CMLJsonValue* items = cml_realloc(v->items, ncap * sizeof(*items));
    if (!items)
        return json_fail(P, "out of memory");
    v->items = items;
    if (v->type == CML_JSON_OBJECT) {
        char** keys = cml_realloc(v->keys, ncap * sizeof(*keys));
        if (!keys)
            return json_fail(P, "out of memory");
        v->keys      = keys;
        size_t* lens = cml_realloc(v->key_lengths, ncap * sizeof(*lens));
        if (!lens)
            return json_fail(P, "out of memory");
        v->key_lengths = lens;
    }
    *cap = ncap;
    return true;
}

/**
 * Parse the array or object at the cursor; members are appended before they are parsed so a
 * failure leaves `out` clearable.
 * @param P (JsonParser*)
 * @param out (CMLJsonValue*)
 * @param depth (int)
 * @return (bool)
 */
static bool json_parse_container(JsonParser* P, CMLJsonValue* out, int depth) {
    if (depth >= CML_JSON_MAX_DEPTH)
        return json_fail(P, "nesting too deep");
    bool is_obj = P->s[P->pos] == '{';
    char close  = is_obj ? '}' : ']';
    out->type   = is_obj ? CML_JSON_OBJECT : CML_JSON_ARRAY;
    size_t cap  = 0;
    P->pos++;
    json_skip_ws(P);
    if (P->pos < P->len && P->s[P->pos] == close) {
        P->pos++;
        return true;
    }
    for (;;) {
        if (!json_reserve(P, out, &cap))
            return false;
        if (is_obj) {
            json_skip_ws(P);
            if (P->pos >= P->len || P->s[P->pos] != '"')
                return json_fail(P, "expected object key");
            char* key = NULL;
            size_t klen;
            if (!json_parse_string(P, &key, &klen))
                return false;
            json_skip_ws(P);
            if (P->pos >= P->len || P->s[P->pos] != ':') {
                cml_free(key);
                return json_fail(P, "expected ':'");
            }
            P->pos++;
            out->keys[out->count]        = key;
            out->key_lengths[out->count] = klen;
        }
        CMLJsonValue* item = &out->items[out->count++];
        memset(item, 0, sizeof(*item));
        if (!json_parse_value(P, item, depth + 1))
            return false;
        json_skip_ws(P);
        if (P->pos >= P->len)
            return json_fail(P, is_obj ? "unterminated object" : "unterminated array");
        if (P->s[P->pos] == close) {
            P->pos++;
            return true;
        }
        if (P->s[P->pos] != ',')
            return json_fail(P, is_obj ? "expected ',' or '}'" : "expected ',' or ']'");
        P->pos++;
    }
}

/**
 * Consume the literal `word` at the cursor; false if the input does not match it.
 * @param P (JsonParser*)
 * @param word (const char*)
 * @return (bool)
 */
static bool json_literal(JsonParser* P, const char* word) {
    size_t n = strlen(word);
    if (P->len - P->pos < n || memcmp(P->s + P->pos, word, n) != 0)
        return json_fail(P, "invalid literal");
    P->pos += n;
    return true;
}

/**
 * Parse any JSON value at the cursor (after optional whitespace) into `out`.
 * @param P (JsonParser*)
 * @param out (CMLJsonValue*)
 * @param depth (int)
 * @return (bool)
 */
static bool json_parse_value(JsonParser* P, CMLJsonValue* out, int depth) {
    json_skip_ws(P);
    if (P->pos >= P->len)
        return json_fail(P, "unexpected end of input");
    switch (P->s[P->pos]) {
    case '{':
    case '[':
        return json_parse_container(P, out, depth);
    case '"':
        out->type = CML_JSON_STRING;
        return json_parse_string(P, &out->string, &out->length);
    case 't':
        out->type    = CML_JSON_BOOL;
        out->boolean = true;
        return json_literal(P, "true");
    case 'f':
        out->type = CML_JSON_BOOL;
        return json_literal(P, "false");
    case 'n':
        return json_literal(P, "null");
    default:
        return json_parse_number(P, out);
    }
}

/**
 * Parse exactly `len` bytes of RFC 8259 JSON (UTF-8, nesting at most CML_JSON_MAX_DEPTH) into a
 * tree the caller frees with cml_json_free; NULL on error with a message in `err` if given.
 * @param text (const char*)
 * @param len (size_t)
 * @param err (char*)
 * @param err_size (size_t)
 * @return (CMLJsonValue*)
 */
CMLJsonValue* cml_json_parse(const char* text, size_t len, char* err, size_t err_size) {
    if (err && err_size)
        err[0] = '\0';
    JsonParser P = {(const unsigned char*)text, text ? len : 0, 0, err, err_size};
    if (P.len >= 3 && memcmp(P.s, "\xEF\xBB\xBF", 3) == 0)
        P.pos = 3;
    CMLJsonValue* root = cml_calloc(1, sizeof(*root));
    if (!root) {
        json_fail(&P, "out of memory");
        return NULL;
    }
    bool ok = json_parse_value(&P, root, 0);
    if (ok) {
        json_skip_ws(&P);
        if (P.pos != P.len)
            ok = json_fail(&P, "trailing characters after value");
    }
    if (!ok) {
        cml_json_free(root);
        return NULL;
    }
    return root;
}

/**
 * Free a tree returned by cml_json_parse (NULL is a no-op).
 * @param v (CMLJsonValue*)
 * @return (void)
 */
void cml_json_free(CMLJsonValue* v) {
    if (!v)
        return;
    json_clear(v);
    cml_free(v);
}

/**
 * Member `key` of object `obj` (the last one if repeated), or NULL if absent or not an object.
 * @param obj (const CMLJsonValue*)
 * @param key (const char*)
 * @return (const CMLJsonValue*)
 */
const CMLJsonValue* cml_json_get(const CMLJsonValue* obj, const char* key) {
    if (!obj || obj->type != CML_JSON_OBJECT || !key)
        return NULL;
    size_t klen = strlen(key);
    for (size_t i = obj->count; i-- > 0;)
        if (obj->key_lengths[i] == klen && memcmp(obj->keys[i], key, klen) == 0)
            return &obj->items[i];
    return NULL;
}

/**
 * Element `i` of an array or object, or NULL if out of range or not a container.
 * @param v (const CMLJsonValue*)
 * @param i (size_t)
 * @return (const CMLJsonValue*)
 */
const CMLJsonValue* cml_json_at(const CMLJsonValue* v, size_t i) {
    return i < cml_json_count(v) ? &v->items[i] : NULL;
}

/**
 * Key of member `i` of an object, or NULL if out of range or not an object.
 * @param obj (const CMLJsonValue*)
 * @param i (size_t)
 * @return (const char*)
 */
const char* cml_json_key_at(const CMLJsonValue* obj, size_t i) {
    return obj && obj->type == CML_JSON_OBJECT && i < obj->count ? obj->keys[i] : NULL;
}

/**
 * Number of elements of an array or members of an object; 0 for anything else.
 * @param v (const CMLJsonValue*)
 * @return (size_t)
 */
size_t cml_json_count(const CMLJsonValue* v) {
    return v && (v->type == CML_JSON_ARRAY || v->type == CML_JSON_OBJECT) ? v->count : 0;
}

/**
 * Decoded UTF-8 contents of a string value, or NULL if `v` is not a string.
 * @param v (const CMLJsonValue*)
 * @return (const char*)
 */
const char* cml_json_string(const CMLJsonValue* v) {
    return v && v->type == CML_JSON_STRING ? v->string : NULL;
}

/**
 * Store an integer-valued number that fits int64 exactly in `out`; false otherwise.
 * @param v (const CMLJsonValue*)
 * @param out (int64_t*)
 * @return (bool)
 */
bool cml_json_int64(const CMLJsonValue* v, int64_t* out) {
    if (!v || v->type != CML_JSON_NUMBER)
        return false;
    if (v->is_int) {
        *out = v->integer;
        return true;
    }
    if (isfinite(v->number) && fabs(v->number) <= 9007199254740992.0 &&
        floor(v->number) == v->number) {
        *out = (int64_t)v->number;
        return true;
    }
    return false;
}

/**
 * Store a number value as a double in `out`; false if `v` is not a number.
 * @param v (const CMLJsonValue*)
 * @param out (double*)
 * @return (bool)
 */
bool cml_json_number(const CMLJsonValue* v, double* out) {
    if (!v || v->type != CML_JSON_NUMBER)
        return false;
    *out = v->number;
    return true;
}

/**
 * Store a true/false value in `out`; false if `v` is not a boolean.
 * @param v (const CMLJsonValue*)
 * @param out (bool*)
 * @return (bool)
 */
bool cml_json_bool(const CMLJsonValue* v, bool* out) {
    if (!v || v->type != CML_JSON_BOOL)
        return false;
    *out = v->boolean;
    return true;
}
