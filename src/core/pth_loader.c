#include "core/pth_loader.h"
#include "tensor/tensor.h"
#include "nn.h"
#include "core/logging.h"
#include "core/serialization.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include <stdarg.h>
#include "alloc/cml_allocator.h"

#define ZIP_LOCAL_HEADER_SIG 0x04034b50
#define ZIP_CENTRAL_DIR_SIG 0x02014b50
#define ZIP_END_CENTRAL_SIG 0x06054b50
#define ZIP64_END_CENTRAL_SIG 0x06064b50
#define ZIP64_LOCATOR_SIG 0x07064b50
#define PTH_MAX_NDIM 32

typedef struct {
    const char* name;
    size_t name_len;
    size_t offset;
    size_t size;
    bool stored;
} ZipMember;

typedef struct {
    const uint8_t* data;
    size_t size;
    ZipMember* members;
    size_t count;
} ZipArchive;

/**
 * Read the ZIP64 extended-information extra field for whichever of `uncomp`, `comp` and `local`
 * are saturated at 0xFFFFFFFF; false if the field is missing or truncated.
 * @param extra (const uint8_t*)
 * @param len (size_t)
 * @param uncomp (uint64_t*)
 * @param comp (uint64_t*)
 * @param local (uint64_t*)
 * @return (bool)
 */
static bool zip64_extra(const uint8_t* extra, size_t len, uint64_t* uncomp, uint64_t* comp,
                        uint64_t* local) {
    for (size_t p = 0; p + 4 <= len;) {
        uint16_t id = cml_rd_le16(extra + p), sz = cml_rd_le16(extra + p + 2);
        if (sz > len - p - 4)
            return false;
        if (id == 0x0001) {
            const uint8_t* f = extra + p + 4;
            size_t avail     = sz;
            uint64_t* want[] = {uncomp, comp, local};
            for (int k = 0; k < 3; k++) {
                if (*want[k] != 0xFFFFFFFFu)
                    continue;
                if (avail < 8)
                    return false;
                *want[k] = cml_rd_le64(f);
                f += 8;
                avail -= 8;
            }
            return true;
        }
        p += 4 + (size_t)sz;
    }
    return *uncomp != 0xFFFFFFFFu && *comp != 0xFFFFFFFFu && *local != 0xFFFFFFFFu;
}

/**
 * Index a zip archive through its (ZIP64-aware) central directory, resolving each member's data
 * range from its local header; false with a logged error for anything malformed or unsupported.
 * @param zip (ZipArchive*)
 * @param path (const char*)
 * @return (bool)
 */
static bool zip_index(ZipArchive* zip, const char* path) {
    const uint8_t* d = zip->data;
    size_t n         = zip->size;
    if (n < 22) {
        LOG_ERROR("pth: '%s' is not a zip archive (legacy torch.save format is unsupported)", path);
        return false;
    }
    size_t eocd = n - 22, stop = n - 22 > 65535 ? n - 22 - 65535 : 0;
    while (cml_rd_le32(d + eocd) != ZIP_END_CENTRAL_SIG) {
        if (eocd == stop) {
            LOG_ERROR("pth: '%s' is not a zip archive (legacy torch.save format is unsupported)",
                      path);
            return false;
        }
        eocd--;
    }
    uint64_t total = cml_rd_le16(d + eocd + 10);
    uint64_t cd_sz = cml_rd_le32(d + eocd + 12);
    uint64_t cd    = cml_rd_le32(d + eocd + 16);
    bool multi     = cml_rd_le16(d + eocd + 4) != 0 || cml_rd_le16(d + eocd + 6) != 0;
    if (total == 0xFFFF || cd_sz == 0xFFFFFFFFu || cd == 0xFFFFFFFFu) {
        if (eocd < 20 || cml_rd_le32(d + eocd - 20) != ZIP64_LOCATOR_SIG) {
            LOG_ERROR("pth: '%s' has a ZIP64 end record without a locator", path);
            return false;
        }
        uint64_t z = cml_rd_le64(d + eocd - 20 + 8);
        if (n < 56 || z > n - 56 || cml_rd_le32(d + z) != ZIP64_END_CENTRAL_SIG) {
            LOG_ERROR("pth: '%s' has a bad ZIP64 end record", path);
            return false;
        }
        multi = multi || cml_rd_le32(d + z + 16) != 0 || cml_rd_le32(d + z + 20) != 0;
        total = cml_rd_le64(d + z + 32);
        cd_sz = cml_rd_le64(d + z + 40);
        cd    = cml_rd_le64(d + z + 48);
    }
    if (multi || cd > n || cd_sz > n - cd || total > cd_sz / 46) {
        LOG_ERROR("pth: '%s' has a malformed or multi-disk central directory", path);
        return false;
    }
    zip->members = cml_calloc(total ? (size_t)total : 1, sizeof(ZipMember));
    if (!zip->members)
        return false;
    size_t p = (size_t)cd, end = (size_t)(cd + cd_sz);
    for (uint64_t i = 0; i < total; i++) {
        if (end - p < 46 || cml_rd_le32(d + p) != ZIP_CENTRAL_DIR_SIG)
            goto bad;
        uint16_t flags = cml_rd_le16(d + p + 8), method = cml_rd_le16(d + p + 10);
        uint64_t comp = cml_rd_le32(d + p + 20), uncomp = cml_rd_le32(d + p + 24);
        size_t fn = cml_rd_le16(d + p + 28), ex = cml_rd_le16(d + p + 30);
        size_t cm      = cml_rd_le16(d + p + 32);
        uint64_t local = cml_rd_le32(d + p + 42);
        if (fn + ex + cm > end - p - 46 ||
            !zip64_extra(d + p + 46 + fn, ex, &uncomp, &comp, &local) || (flags & 1) ||
            local > n - 30 || cml_rd_le32(d + local) != ZIP_LOCAL_HEADER_SIG)
            goto bad;
        size_t data =
            (size_t)local + 30 + cml_rd_le16(d + local + 26) + cml_rd_le16(d + local + 28);
        if (data > n || comp > n - data)
            goto bad;
        ZipMember* m = &zip->members[zip->count++];
        m->name      = (const char*)d + p + 46;
        m->name_len  = fn;
        m->offset    = data;
        m->size      = (size_t)uncomp;
        m->stored    = method == 0 && comp == uncomp;
        p += 46 + fn + ex + cm;
    }
    return true;
bad:
    LOG_ERROR("pth: '%s' has a malformed, encrypted or truncated zip entry", path);
    return false;
}

/**
 * Member whose name is `prefix` followed by `suffix`, or NULL if absent.
 * @param zip (const ZipArchive*)
 * @param prefix (const char*)
 * @param plen (size_t)
 * @param suffix (const char*)
 * @return (const ZipMember*)
 */
static const ZipMember* zip_find(const ZipArchive* zip, const char* prefix, size_t plen,
                                 const char* suffix) {
    size_t slen = strlen(suffix);
    for (size_t i = 0; i < zip->count; i++) {
        const ZipMember* m = &zip->members[i];
        if (m->name_len == plen + slen && memcmp(m->name, prefix, plen) == 0 &&
            memcmp(m->name + plen, suffix, slen) == 0)
            return m;
    }
    return NULL;
}

enum {
    PV_MARK,
    PV_NONE,
    PV_BOOL,
    PV_INT,
    PV_FLOAT,
    PV_STR,
    PV_TUPLE,
    PV_LIST,
    PV_DICT,
    PV_GLOBAL,
    PV_STORAGE,
    PV_TENSOR,
};

typedef struct PVal PVal;
struct PVal {
    int kind;
    int64_t i;
    char* s;
    size_t len;
    PVal** items;
    size_t n;
    size_t cap;
    DType dtype;
};

typedef struct {
    const uint8_t* p;
    size_t len;
    size_t pos;
    PVal** stack;
    size_t sp;
    size_t scap;
    PVal** memo;
    size_t memo_cap;
    size_t memo_count;
    PVal** arena;
    size_t an;
    size_t acap;
    char err[192];
} Pickle;

/**
 * Record a formatted error (first one wins) and return NULL.
 * @param P (Pickle*)
 * @param fmt (const char*)
 * @param ... (variadic)
 * @return (PVal*)
 */
static PVal* pk_fail(Pickle* P, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static PVal* pk_fail(Pickle* P, const char* fmt, ...) {
    if (!P->err[0]) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(P->err, sizeof(P->err), fmt, ap);
        va_end(ap);
    }
    return NULL;
}

/**
 * Allocate a value of `kind` owned by the pickle arena; NULL on OOM.
 * @param P (Pickle*)
 * @param kind (int)
 * @return (PVal*)
 */
static PVal* pk_new(Pickle* P, int kind) {
    if (P->an == P->acap) {
        size_t cap   = P->acap ? P->acap * 2 : 256;
        PVal** grown = cml_realloc(P->arena, cap * sizeof(PVal*));
        if (!grown)
            return pk_fail(P, "out of memory");
        P->arena = grown;
        P->acap  = cap;
    }
    PVal* v = cml_calloc(1, sizeof(PVal));
    if (!v)
        return pk_fail(P, "out of memory");
    v->kind           = kind;
    P->arena[P->an++] = v;
    return v;
}

/**
 * Free every value allocated by the pickle machine plus its stack and memo.
 * @param P (Pickle*)
 * @return (void)
 */
static void pk_destroy(Pickle* P) {
    for (size_t i = 0; i < P->an; i++) {
        cml_free(P->arena[i]->s);
        cml_free(P->arena[i]->items);
        cml_free(P->arena[i]);
    }
    cml_free(P->arena);
    cml_free(P->stack);
    cml_free(P->memo);
}

/**
 * Push `v` on the stack; false on OOM or a NULL value.
 * @param P (Pickle*)
 * @param v (PVal*)
 * @return (bool)
 */
static bool pk_push(Pickle* P, PVal* v) {
    if (!v)
        return false;
    if (P->sp == P->scap) {
        size_t cap   = P->scap ? P->scap * 2 : 64;
        PVal** grown = cml_realloc(P->stack, cap * sizeof(PVal*));
        if (!grown)
            return pk_fail(P, "out of memory") != NULL;
        P->stack = grown;
        P->scap  = cap;
    }
    P->stack[P->sp++] = v;
    return true;
}

/**
 * Pop the top non-mark value; NULL if the stack is empty or the top is a mark.
 * @param P (Pickle*)
 * @return (PVal*)
 */
static PVal* pk_pop(Pickle* P) {
    if (!P->sp || P->stack[P->sp - 1]->kind == PV_MARK)
        return pk_fail(P, "stack underflow at byte %zu", P->pos);
    return P->stack[--P->sp];
}

/**
 * Append `v` to the item list of container `c`; false on OOM.
 * @param P (Pickle*)
 * @param c (PVal*)
 * @param v (PVal*)
 * @return (bool)
 */
static bool pk_append(Pickle* P, PVal* c, PVal* v) {
    if (c->n == c->cap) {
        size_t cap   = c->cap ? c->cap * 2 : 8;
        PVal** grown = cml_realloc(c->items, cap * sizeof(PVal*));
        if (!grown)
            return pk_fail(P, "out of memory") != NULL;
        c->items = grown;
        c->cap   = cap;
    }
    c->items[c->n++] = v;
    return true;
}

/**
 * Stack index just above the topmost mark; false if there is no mark.
 * @param P (Pickle*)
 * @param out (size_t*)
 * @return (bool)
 */
static bool pk_mark(Pickle* P, size_t* out) {
    for (size_t i = P->sp; i-- > 0;)
        if (P->stack[i]->kind == PV_MARK) {
            *out = i + 1;
            return true;
        }
    return pk_fail(P, "missing MARK at byte %zu", P->pos) != NULL;
}

/**
 * Consume `n` bytes of opcode argument, returning a pointer to them or NULL if truncated.
 * @param P (Pickle*)
 * @param n (uint64_t)
 * @return (const uint8_t*)
 */
static const uint8_t* pk_take(Pickle* P, uint64_t n) {
    if (n > P->len - P->pos) {
        pk_fail(P, "truncated pickle at byte %zu", P->pos);
        return NULL;
    }
    const uint8_t* r = P->p + P->pos;
    P->pos += (size_t)n;
    return r;
}

/**
 * Little-endian unsigned integer of `n` (1, 2, 4 or 8) argument bytes; false if truncated.
 * @param P (Pickle*)
 * @param n (int)
 * @param out (uint64_t*)
 * @return (bool)
 */
static bool pk_uint(Pickle* P, int n, uint64_t* out) {
    const uint8_t* b = pk_take(P, (uint64_t)n);
    if (!b)
        return false;
    *out = 0;
    for (int k = 0; k < n; k++)
        *out |= (uint64_t)b[k] << (8 * k);
    return true;
}

/**
 * New string value holding a copy of `len` bytes at `s`.
 * @param P (Pickle*)
 * @param kind (int)
 * @param s (const void*)
 * @param len (size_t)
 * @return (PVal*)
 */
static PVal* pk_str(Pickle* P, int kind, const void* s, size_t len) {
    PVal* v = pk_new(P, kind);
    if (!v)
        return NULL;
    v->s = cml_malloc(len + 1);
    if (!v->s)
        return pk_fail(P, "out of memory");
    memcpy(v->s, s, len);
    v->s[len] = '\0';
    v->len    = len;
    return v;
}

/**
 * Tuple of the stack values from index `from` to the top, which are removed.
 * @param P (Pickle*)
 * @param from (size_t)
 * @return (PVal*)
 */
static PVal* pk_tuple_from(Pickle* P, size_t from) {
    PVal* t = pk_new(P, PV_TUPLE);
    for (size_t i = from; t && i < P->sp; i++)
        if (!pk_append(P, t, P->stack[i]))
            return NULL;
    P->sp = from;
    return t;
}

/**
 * Turn a ('storage', torch.<T>Storage, key, location, numel) persistent id into a storage value.
 * @param P (Pickle*)
 * @param pid (const PVal*)
 * @return (PVal*)
 */
static PVal* pk_storage(Pickle* P, const PVal* pid) {
    static const struct {
        const char* name;
        DType dtype;
    } types[] = {{"torch.FloatStorage", DTYPE_FLOAT32}, {"torch.DoubleStorage", DTYPE_FLOAT64},
                 {"torch.HalfStorage", DTYPE_FLOAT16},  {"torch.BFloat16Storage", DTYPE_BFLOAT16},
                 {"torch.LongStorage", DTYPE_INT64},    {"torch.IntStorage", DTYPE_INT32},
                 {"torch.ShortStorage", DTYPE_INT16},   {"torch.CharStorage", DTYPE_INT8},
                 {"torch.ByteStorage", DTYPE_UINT8},    {"torch.BoolStorage", DTYPE_BOOL}};
    if (!pid || pid->kind != PV_TUPLE || pid->n != 5 || pid->items[0]->kind != PV_STR ||
        strcmp(pid->items[0]->s, "storage") != 0 || pid->items[1]->kind != PV_GLOBAL ||
        pid->items[2]->kind != PV_STR || pid->items[4]->kind != PV_INT || pid->items[4]->i < 0)
        return pk_fail(P, "unsupported persistent id at byte %zu", P->pos);
    for (size_t k = 0; k < sizeof(types) / sizeof(types[0]); k++) {
        if (strcmp(pid->items[1]->s, types[k].name) != 0)
            continue;
        PVal* st = pk_str(P, PV_STORAGE, pid->items[2]->s, pid->items[2]->len);
        if (st) {
            st->dtype = types[k].dtype;
            st->i     = pid->items[4]->i;
        }
        return st;
    }
    return pk_fail(P, "unsupported storage type '%s'", pid->items[1]->s);
}

/**
 * Apply REDUCE for the few callables a state dict uses (OrderedDict, tensor and parameter
 * rebuilders); anything else is an error.
 * @param P (Pickle*)
 * @param fn (const PVal*)
 * @param args (PVal*)
 * @return (PVal*)
 */
static PVal* pk_reduce(Pickle* P, const PVal* fn, PVal* args) {
    if (!fn || fn->kind != PV_GLOBAL || !args || args->kind != PV_TUPLE)
        return pk_fail(P, "REDUCE needs a global and an argument tuple at byte %zu", P->pos);
    if (strcmp(fn->s, "collections.OrderedDict") == 0 && args->n == 0)
        return pk_new(P, PV_DICT);
    if (strcmp(fn->s, "torch._utils._rebuild_tensor_v2") == 0 ||
        strcmp(fn->s, "torch._utils._rebuild_tensor") == 0) {
        if (args->n < 4 || args->items[0]->kind != PV_STORAGE || args->items[1]->kind != PV_INT ||
            args->items[2]->kind != PV_TUPLE || args->items[3]->kind != PV_TUPLE)
            return pk_fail(P, "malformed %s arguments", fn->s);
        PVal* t = pk_new(P, PV_TENSOR);
        for (size_t k = 0; t && k < 4; k++)
            if (!pk_append(P, t, args->items[k]))
                return NULL;
        return t;
    }
    if ((strcmp(fn->s, "torch._utils._rebuild_parameter") == 0 ||
         strcmp(fn->s, "torch._utils._rebuild_parameter_with_state") == 0) &&
        args->n >= 1 && args->items[0]->kind == PV_TENSOR)
        return args->items[0];
    return pk_fail(P, "unsupported pickle callable '%s'", fn->s);
}

/**
 * Run the restricted pickle machine over a torch.save data.pkl and return the unpickled root
 * (owned by `P`); NULL with P->err set on any unsupported or malformed input.
 * @param P (Pickle*)
 * @return (PVal*)
 */
static PVal* pk_run(Pickle* P) {
    while (P->pos < P->len) {
        uint8_t op = P->p[P->pos++];
        uint64_t u = 0;
        size_t m   = 0;
        PVal *a, *b, *c;
        const uint8_t* bytes;
        switch (op) {
        case 0x80:
            if (!pk_uint(P, 1, &u))
                return NULL;
            if (u > 5)
                return pk_fail(P, "unsupported pickle protocol %u", (unsigned)u);
            break;
        case 0x95:
            if (!pk_uint(P, 8, &u))
                return NULL;
            break;
        case '.':
            return pk_pop(P);
        case '(':
            if (!pk_push(P, pk_new(P, PV_MARK)))
                return NULL;
            break;
        case ')':
        case ']':
        case '}':
            if (!pk_push(P, pk_new(P, op == ')' ? PV_TUPLE : op == ']' ? PV_LIST : PV_DICT)))
                return NULL;
            break;
        case 'N':
            if (!pk_push(P, pk_new(P, PV_NONE)))
                return NULL;
            break;
        case 0x88:
        case 0x89:
            a = pk_new(P, PV_BOOL);
            if (!pk_push(P, a))
                return NULL;
            a->i = op == 0x88;
            break;
        case 't':
            if (!pk_mark(P, &m) || !(a = pk_tuple_from(P, m)))
                return NULL;
            P->stack[m - 1] = a;
            break;
        case 0x85:
        case 0x86:
        case 0x87:
            m = (size_t)(op - 0x84);
            if (P->sp < m)
                return pk_fail(P, "stack underflow at byte %zu", P->pos);
            for (size_t k = P->sp - m; k < P->sp; k++)
                if (P->stack[k]->kind == PV_MARK)
                    return pk_fail(P, "stack underflow at byte %zu", P->pos);
            if (!pk_push(P, pk_tuple_from(P, P->sp - m)))
                return NULL;
            break;
        case 'a':
            a = pk_pop(P);
            b = a ? pk_pop(P) : NULL;
            if (!b || b->kind != PV_LIST || !pk_append(P, b, a) || !pk_push(P, b))
                return pk_fail(P, "APPEND to a non-list at byte %zu", P->pos);
            break;
        case 'e':
        case 'u':
            if (!pk_mark(P, &m) || m < 2)
                return pk_fail(P, "missing MARK at byte %zu", P->pos);
            c = P->stack[m - 2];
            if (c->kind != (op == 'e' ? PV_LIST : PV_DICT) || (op == 'u' && (P->sp - m) % 2))
                return pk_fail(P, "bad APPENDS/SETITEMS at byte %zu", P->pos);
            for (size_t k = m; k < P->sp; k++)
                if (!pk_append(P, c, P->stack[k]))
                    return NULL;
            P->sp = m - 1;
            break;
        case 's':
            a = pk_pop(P);
            b = a ? pk_pop(P) : NULL;
            c = b ? pk_pop(P) : NULL;
            if (!c || c->kind != PV_DICT || !pk_append(P, c, b) || !pk_append(P, c, a) ||
                !pk_push(P, c))
                return pk_fail(P, "SETITEM on a non-dict at byte %zu", P->pos);
            break;
        case 'K':
        case 'M':
        case 'J':
            if (!pk_uint(P, op == 'K' ? 1 : op == 'M' ? 2 : 4, &u))
                return NULL;
            a = pk_new(P, PV_INT);
            if (!pk_push(P, a))
                return NULL;
            a->i = op == 'J' ? (int64_t)(int32_t)(uint32_t)u : (int64_t)u;
            break;
        case 0x8a:
            if (!pk_uint(P, 1, &u))
                return NULL;
            if (u > 8)
                return pk_fail(P, "integer wider than 64 bits at byte %zu", P->pos);
            m = (size_t)u;
            if (!pk_uint(P, (int)m, &u))
                return NULL;
            a = pk_new(P, PV_INT);
            if (!pk_push(P, a))
                return NULL;
            a->i =
                m && m < 8 && (u >> (8 * m - 1)) ? (int64_t)(u | (~0ULL << (8 * m))) : (int64_t)u;
            break;
        case 'G':
            if (!pk_take(P, 8) || !pk_push(P, pk_new(P, PV_FLOAT)))
                return NULL;
            break;
        case 'X':
        case 0x8c:
        case 0x8d:
        case 'T':
        case 'U':
        case 'B':
        case 'C':
            if (!pk_uint(P,
                         op == 0x8c || op == 'U' || op == 'C' ? 1
                         : op == 0x8d                         ? 8
                                                              : 4,
                         &u) ||
                !(bytes = pk_take(P, u)) || !pk_push(P, pk_str(P, PV_STR, bytes, (size_t)u)))
                return NULL;
            break;
        case 'c': {
            const uint8_t* s  = P->p + P->pos;
            const uint8_t* e  = P->p + P->len;
            const uint8_t* n1 = memchr(s, '\n', (size_t)(e - s));
            const uint8_t* n2 = n1 ? memchr(n1 + 1, '\n', (size_t)(e - n1 - 1)) : NULL;
            if (!n2)
                return pk_fail(P, "truncated GLOBAL at byte %zu", P->pos);
            a = pk_str(P, PV_GLOBAL, s, (size_t)(n2 - s));
            if (!pk_push(P, a))
                return NULL;
            a->s[n1 - s] = '.';
            P->pos       = (size_t)(n2 + 1 - P->p);
            break;
        }
        case 0x93:
            a = pk_pop(P);
            b = a ? pk_pop(P) : NULL;
            if (!b || a->kind != PV_STR || b->kind != PV_STR)
                return pk_fail(P, "bad STACK_GLOBAL at byte %zu", P->pos);
            c = pk_new(P, PV_GLOBAL);
            if (!pk_push(P, c) || !(c->s = cml_malloc(a->len + b->len + 2)))
                return pk_fail(P, "out of memory");
            c->len = (size_t)snprintf(c->s, a->len + b->len + 2, "%s.%s", b->s, a->s);
            break;
        case 'R':
            a = pk_pop(P);
            b = a ? pk_pop(P) : NULL;
            if (!b || !pk_push(P, pk_reduce(P, b, a)))
                return NULL;
            break;
        case 'b':
            a = pk_pop(P);
            if (!a || !P->sp ||
                (P->stack[P->sp - 1]->kind != PV_DICT && P->stack[P->sp - 1]->kind != PV_TENSOR))
                return pk_fail(P, "unsupported BUILD at byte %zu", P->pos);
            break;
        case 'Q':
            a = pk_pop(P);
            if (!a || !pk_push(P, pk_storage(P, a)))
                return NULL;
            break;
        case 'q':
        case 'r':
        case 0x94:
            if (op == 0x94)
                u = P->memo_count;
            else if (!pk_uint(P, op == 'q' ? 1 : 4, &u))
                return NULL;
            if (!P->sp || P->stack[P->sp - 1]->kind == PV_MARK || u >= P->len)
                return pk_fail(P, "bad memo store at byte %zu", P->pos);
            if (u >= P->memo_cap) {
                size_t cap   = (size_t)u + 1 > P->memo_cap * 2 ? (size_t)u + 1 : P->memo_cap * 2;
                PVal** grown = cml_realloc(P->memo, cap * sizeof(PVal*));
                if (!grown)
                    return pk_fail(P, "out of memory");
                memset(grown + P->memo_cap, 0, (cap - P->memo_cap) * sizeof(PVal*));
                P->memo     = grown;
                P->memo_cap = cap;
            }
            P->memo_count += !P->memo[u];
            P->memo[u] = P->stack[P->sp - 1];
            break;
        case 'h':
        case 'j':
            if (!pk_uint(P, op == 'h' ? 1 : 4, &u))
                return NULL;
            if (u >= P->memo_cap || !P->memo[u])
                return pk_fail(P, "memo key %llu missing at byte %zu", (unsigned long long)u,
                               P->pos);
            if (!pk_push(P, P->memo[u]))
                return NULL;
            break;
        case '0':
            if (!P->sp)
                return pk_fail(P, "stack underflow at byte %zu", P->pos);
            P->sp--;
            break;
        case '1':
            if (!pk_mark(P, &m))
                return NULL;
            P->sp = m - 1;
            break;
        case '2':
            if (!P->sp || !pk_push(P, P->stack[P->sp - 1]))
                return pk_fail(P, "stack underflow at byte %zu", P->pos);
            break;
        default:
            return pk_fail(P, "unsupported pickle opcode 0x%02x at byte %zu", op, P->pos - 1);
        }
    }
    return pk_fail(P, "pickle ended without STOP");
}

/**
 * Materialize a rebuilt tensor (storage, element offset, size, stride) as a dense CPU tensor,
 * bounds-checking the view against its storage and byte-swapping big-endian archives.
 * @param zip (const ZipArchive*)
 * @param prefix (const char*)
 * @param plen (size_t)
 * @param tv (const PVal*)
 * @param big_endian (bool)
 * @param key (const char*)
 * @return (Tensor*)
 */
static Tensor* pth_build_tensor(const ZipArchive* zip, const char* prefix, size_t plen,
                                const PVal* tv, bool big_endian, const char* key) {
    const PVal* st     = tv->items[0];
    const PVal* size   = tv->items[2];
    const PVal* stride = tv->items[3];
    int64_t offset     = tv->items[1]->i;
    size_t es          = cml_dtype_size(st->dtype);
    char member[64];
    if (snprintf(member, sizeof(member), "data/%s", st->s) >= (int)sizeof(member)) {
        LOG_ERROR("pth: '%s' names an over-long storage key", key);
        return NULL;
    }
    const ZipMember* m = zip_find(zip, prefix, plen, member);
    if (!m || !m->stored || (uint64_t)st->i > m->size / es) {
        LOG_ERROR("pth: storage '%s' of '%s' is missing, compressed or shorter than %lld elements",
                  st->s, key, (long long)st->i);
        return NULL;
    }
    if (size->n != stride->n || size->n > PTH_MAX_NDIM || offset < 0) {
        LOG_ERROR("pth: '%s' has an unsupported size/stride/offset", key);
        return NULL;
    }
    int ndim = (int)size->n;
    int shape[PTH_MAX_NDIM + 1];
    uint64_t numel = 1, last = (uint64_t)offset;
    for (int d = 0; d < ndim; d++) {
        const PVal* sz = size->items[d];
        const PVal* sd = stride->items[d];
        if (sz->kind != PV_INT || sd->kind != PV_INT || sz->i < 0 || sz->i > INT_MAX || sd->i < 0) {
            LOG_ERROR("pth: '%s' has a non-integer, negative or oversized dimension", key);
            return NULL;
        }
        shape[d] = (int)sz->i;
        numel    = sz->i == 0 || numel <= (uint64_t)INT64_MAX / (uint64_t)sz->i
                       ? numel * (uint64_t)sz->i
                       : UINT64_MAX;
        if (sz->i > 0 && (uint64_t)sd->i > ((uint64_t)INT64_MAX - last) / (uint64_t)sz->i) {
            LOG_ERROR("pth: '%s' view overflows", key);
            return NULL;
        }
        if (sz->i > 0)
            last += (uint64_t)(sz->i - 1) * (uint64_t)sd->i;
    }
    if (numel > (uint64_t)INT_MAX || (numel > 0 && last >= (uint64_t)st->i)) {
        LOG_ERROR("pth: '%s' view [offset %lld] exceeds its %lld-element storage", key,
                  (long long)offset, (long long)st->i);
        return NULL;
    }

    TensorConfig tc = {
        .dtype = st->dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(shape, ndim, &tc);
    if (t)
        tensor_ensure_executed(t);
    if (!t || (numel && !t->data)) {
        tensor_free(t);
        return NULL;
    }
    const uint8_t* base = zip->data + m->offset;
    uint8_t* dst        = (uint8_t*)t->data;
    bool contiguous     = true;
    int64_t expect      = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        contiguous = contiguous && (shape[d] == 1 || stride->items[d]->i == expect);
        expect *= shape[d];
    }
    int idx[PTH_MAX_NDIM + 1] = {0};
    if (contiguous && numel)
        memcpy(dst, base + (uint64_t)offset * es, numel * es);
    for (uint64_t e = 0; !contiguous && e < numel; e++) {
        uint64_t src = (uint64_t)offset;
        for (int d = 0; d < ndim; d++)
            src += (uint64_t)idx[d] * (uint64_t)stride->items[d]->i;
        memcpy(dst + e * es, base + src * es, es);
        for (int d = ndim - 1; d >= 0 && ++idx[d] == shape[d]; d--)
            idx[d] = 0;
    }
    if (big_endian && es > 1) {
        for (uint64_t e = 0; e < numel; e++)
            for (size_t lo = 0, hi = es - 1; lo < hi; lo++, hi--) {
                uint8_t tmp      = dst[e * es + lo];
                dst[e * es + lo] = dst[e * es + hi];
                dst[e * es + hi] = tmp;
            }
    }
    return t;
}

/**
 * Load a zip-format torch.save state dict (pickle protocol <= 5, stored members) with each
 * tensor's real dtype, shape and strided view; NULL with a logged reason for legacy, compressed,
 * malformed or unsupported (quantized, sparse, custom-class) checkpoints.
 * @param path (const char*)
 * @return (CMLPthStateDict*)
 */
CMLPthStateDict* cml_pth_load(const char* path) {
    if (!path)
        return NULL;

    size_t file_size   = 0;
    uint8_t* file_data = cml_read_file(path, (size_t)2 * 1024 * 1024 * 1024, &file_size);
    if (!file_data) {
        LOG_ERROR("pth: cannot read '%s' (missing or larger than 2 GiB)", path);
        return NULL;
    }
    ZipArchive zip = {file_data, file_size, NULL, 0};
    Pickle P;
    memset(&P, 0, sizeof(P));
    CMLPthStateDict* sd  = NULL;
    const ZipMember* pkl = NULL;
    if (!zip_index(&zip, path))
        goto done;
    for (size_t i = 0; i < zip.count && !pkl; i++) {
        const ZipMember* m = &zip.members[i];
        if (m->name_len >= 8 && memcmp(m->name + m->name_len - 8, "data.pkl", 8) == 0 &&
            (m->name_len == 8 || m->name[m->name_len - 9] == '/'))
            pkl = m;
    }
    if (!pkl || !pkl->stored) {
        LOG_ERROR("pth: '%s' has no uncompressed data.pkl", path);
        goto done;
    }
    const char* prefix  = pkl->name;
    size_t plen         = pkl->name_len - 8;
    bool big_endian     = false;
    const ZipMember* bo = zip_find(&zip, prefix, plen, "byteorder");
    if (bo) {
        const char* s = (const char*)file_data + bo->offset;
        big_endian    = bo->stored && bo->size == 3 && memcmp(s, "big", 3) == 0;
        if (!bo->stored || (!big_endian && (bo->size != 6 || memcmp(s, "little", 6) != 0))) {
            LOG_ERROR("pth: '%s' has an unrecognized byteorder record", path);
            goto done;
        }
    }

    P.p        = file_data + pkl->offset;
    P.len      = pkl->size;
    PVal* root = pk_run(&P);
    if (!root || root->kind != PV_DICT) {
        LOG_ERROR("pth: cannot unpickle '%s': %s", path, root ? "top level is not a dict" : P.err);
        goto done;
    }

    sd = cml_calloc(1, sizeof(CMLPthStateDict));
    if (!sd)
        goto done;
    sd->entry_capacity = root->n / 2 ? (int)(root->n / 2) : 1;
    sd->entries        = cml_calloc((size_t)sd->entry_capacity, sizeof(CMLPthEntry));
    if (!sd->entries || root->n / 2 > INT_MAX)
        goto fail;
    for (size_t k = 0; k + 1 < root->n; k += 2) {
        const PVal* key = root->items[k];
        const PVal* val = root->items[k + 1];
        if (key->kind != PV_STR || val->kind != PV_TENSOR) {
            LOG_WARNING("pth: skipping non-tensor entry %s in '%s'",
                        key->kind == PV_STR ? key->s : "(non-string key)", path);
            continue;
        }
        if (key->len >= CML_PTH_MAX_KEY_LEN || strlen(key->s) != key->len ||
            cml_pth_has_key(sd, key->s)) {
            LOG_ERROR("pth: '%s' has an over-long, NUL-containing or duplicate key", path);
            goto fail;
        }
        CMLPthEntry* entry = &sd->entries[sd->num_entries];
        entry->tensor      = pth_build_tensor(&zip, prefix, plen, val, big_endian, key->s);
        if (!entry->tensor)
            goto fail;
        memcpy(entry->key, key->s, key->len + 1);
        entry->original_dtype = entry->tensor->dtype;
        entry->storage_offset = (size_t)val->items[1]->i;
        entry->num_elements   = entry->tensor->numel;
        sd->is_half_precision |=
            entry->original_dtype == DTYPE_FLOAT16 || entry->original_dtype == DTYPE_BFLOAT16;
        sd->num_entries++;
    }
    goto done;
fail:
    cml_pth_free(sd);
    sd = NULL;
done:
    pk_destroy(&P);
    cml_free(zip.members);
    cml_free(file_data);
    return sd;
}

/**
 * Free a state dict, its entry tensors, and the model-name string.
 * @param sd (CMLPthStateDict*)
 * @return (void)
 */
void cml_pth_free(CMLPthStateDict* sd) {
    if (!sd)
        return;
    for (int i = 0; i < sd->num_entries; i++) {
        if (sd->entries[i].tensor)
            tensor_free(sd->entries[i].tensor);
    }
    cml_free(sd->entries);
    cml_free(sd->model_name);
    cml_free(sd);
}

/**
 * Look up a tensor by exact key; NULL if absent.
 * @param sd (const CMLPthStateDict*)
 * @param key (const char*)
 * @return (Tensor*)
 */
Tensor* cml_pth_get_tensor(const CMLPthStateDict* sd, const char* key) {
    if (!sd || !key)
        return NULL;
    for (int i = 0; i < sd->num_entries; i++) {
        if (strcmp(sd->entries[i].key, key) == 0)
            return sd->entries[i].tensor;
    }
    return NULL;
}

/**
 * Number of entries in the state dict (0 if NULL).
 * @param sd (const CMLPthStateDict*)
 * @return (int)
 */
int cml_pth_num_entries(const CMLPthStateDict* sd) { return sd ? sd->num_entries : 0; }

/**
 * Key string at the given entry index, or NULL if out of range.
 * @param sd (const CMLPthStateDict*)
 * @param index (int)
 * @return (const char*)
 */
const char* cml_pth_get_key(const CMLPthStateDict* sd, int index) {
    if (!sd || index < 0 || index >= sd->num_entries)
        return NULL;
    return sd->entries[index].key;
}

/**
 * True if the state dict contains the given key.
 * @param sd (const CMLPthStateDict*)
 * @param key (const char*)
 * @return (bool)
 */
bool cml_pth_has_key(const CMLPthStateDict* sd, const char* key) {
    return cml_pth_get_tensor(sd, key) != NULL;
}

/**
 * Return a newly allocated array of key pointers (borrowed strings); caller frees
 * the array. Sets *count to the number of entries.
 * @param sd (const CMLPthStateDict*)
 * @param count (int*)
 * @return (const char**)
 */
const char** cml_pth_list_keys(const CMLPthStateDict* sd, int* count) {
    if (!sd || !count)
        return NULL;
    *count            = sd->num_entries;
    const char** keys = (const char**)cml_malloc((size_t)sd->num_entries * sizeof(char*));
    if (!keys)
        return NULL;
    for (int i = 0; i < sd->num_entries; i++)
        keys[i] = sd->entries[i].key;
    return keys;
}

/**
 * Copy matching tensors into a module's parameters (exact name, else dotted-suffix match),
 * converting dtype and requiring equal shapes; -1 if nothing loaded.
 * @param sd (const CMLPthStateDict*)
 * @param module (struct Module*)
 * @return (int)
 */
int cml_pth_load_into_module(const CMLPthStateDict* sd, struct Module* module) {
    if (!sd || !module)
        return -1;
    if (!module->parameters || module->num_parameters == 0)
        return -1;

    int loaded = 0;

    for (int i = 0; i < module->num_parameters; i++) {
        Parameter* param = module->parameters[i];
        if (!param || !param->name)
            continue;

        Tensor* t = cml_pth_get_tensor(sd, param->name);

        if (!t) {
            size_t pname_len = strlen(param->name);
            for (int j = 0; j < sd->num_entries; j++) {
                const char* key = sd->entries[j].key;
                size_t klen     = strlen(key);
                if (klen >= pname_len) {
                    const char* suffix = key + klen - pname_len;
                    if (strcmp(suffix, param->name) == 0 &&
                        (suffix == key || *(suffix - 1) == '.')) {
                        t = sd->entries[j].tensor;
                        break;
                    }
                }
            }
        }

        if (!t)
            continue;

        if (param->tensor && tensor_load_checked(param->tensor, t, param->name) == 0)
            loaded++;
    }

    return loaded > 0 ? 0 : -1;
}

/**
 * Print a summary of the state dict (entry count, totals, per-key sizes).
 * @param sd (const CMLPthStateDict*)
 * @return (void)
 */
void cml_pth_print(const CMLPthStateDict* sd) {
    if (!sd) {
        printf("PthStateDict: NULL\n");
        return;
    }

    printf("PyTorch State Dict\n");
    printf("Entries: %d\n", sd->num_entries);
    printf("Total params: %zu\n", cml_pth_total_params(sd));
    printf("Total bytes: %.2f MB\n", (double)cml_pth_total_bytes(sd) / (1024.0 * 1024.0));
    printf("\nParameters:\n");
    for (int i = 0; i < sd->num_entries; i++) {
        CMLPthEntry* e = &sd->entries[i];
        printf("  %-40s elements=%zu\n", e->key, e->num_elements);
    }
    printf("\n");
}

/**
 * Sum of element counts across all entries.
 * @param sd (const CMLPthStateDict*)
 * @return (size_t)
 */
size_t cml_pth_total_params(const CMLPthStateDict* sd) {
    if (!sd)
        return 0;
    size_t total = 0;
    for (int i = 0; i < sd->num_entries; i++)
        total += sd->entries[i].num_elements;
    return total;
}

/**
 * Total byte footprint of all entries in their stored dtypes.
 * @param sd (const CMLPthStateDict*)
 * @return (size_t)
 */
size_t cml_pth_total_bytes(const CMLPthStateDict* sd) {
    if (!sd)
        return 0;
    size_t total = 0;
    for (int i = 0; i < sd->num_entries; i++)
        total += sd->entries[i].num_elements * cml_dtype_size(sd->entries[i].original_dtype);
    return total;
}
