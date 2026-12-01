#include "core/content_store.h"
#include "alloc/cml_allocator.h"
#include <string.h>

#define CAS_MAXDIM 16

typedef struct CasEntry {
    CMLCasKey key;
    int ndim;
    int shape[CAS_MAXDIM];
    DType dtype;
    size_t nbytes;
    void* bytes;
    struct CasEntry* next;
} CasEntry;

struct CMLContentStore {
    CasEntry** buckets;
    size_t nbuckets;
    size_t count;
    size_t payload_bytes;
};

/**
 * @brief Hash a byte range into a 128-bit content key (two mixed FNV-1a lanes).
 * @param data const void*
 * @param bytes size_t
 * @return CMLCasKey
 */
CMLCasKey cml_cas_hash_bytes(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t hi      = 1469598103934665603ULL;
    uint64_t lo      = 1099511628211ULL ^ (uint64_t)bytes;
    for (size_t i = 0; i < bytes; i++) {
        hi = (hi ^ p[i]) * 1099511628211ULL;
        lo = (lo ^ ((uint64_t)p[i] + i)) * 1099511628211ULL;
        lo ^= lo >> 29;
    }
    hi ^= hi >> 32;
    lo ^= lo >> 32;
    CMLCasKey k = {hi, lo};
    return k;
}

/**
 * @brief Write a key as 32 lowercase hex chars plus NUL into out (>=33 bytes).
 * @param key CMLCasKey
 * @param out char*
 * @return void
 */
void cml_cas_key_hex(CMLCasKey key, char* out) {
    static const char* h = "0123456789abcdef";
    uint64_t parts[2]    = {key.hi, key.lo};
    int o                = 0;
    for (int w = 0; w < 2; w++)
        for (int s = 60; s >= 0; s -= 4)
            out[o++] = h[(parts[w] >> s) & 0xF];
    out[o] = '\0';
}

/**
 * @brief Compare two keys for equality.
 * @param a CMLCasKey
 * @param b CMLCasKey
 * @return int
 */
int cml_cas_key_eq(CMLCasKey a, CMLCasKey b) { return a.hi == b.hi && a.lo == b.lo; }

/**
 * @brief Create an empty in-memory content store.
 * @return CMLContentStore*
 */
CMLContentStore* cml_cas_create(void) {
    CMLContentStore* s = (CMLContentStore*)cml_calloc(1, sizeof(CMLContentStore));
    if (!s)
        return NULL;
    s->nbuckets = 256;
    s->buckets  = (CasEntry**)cml_calloc(s->nbuckets, sizeof(CasEntry*));
    if (!s->buckets) {
        cml_free(s);
        return NULL;
    }
    return s;
}

/**
 * @brief Free a store and every entry it owns.
 * @param store CMLContentStore*
 * @return void
 */
void cml_cas_free(CMLContentStore* store) {
    if (!store)
        return;
    for (size_t b = 0; b < store->nbuckets; b++) {
        CasEntry* e = store->buckets[b];
        while (e) {
            CasEntry* n = e->next;
            cml_free(e->bytes);
            cml_free(e);
            e = n;
        }
    }
    cml_free(store->buckets);
    cml_free(store);
}

/**
 * @brief Locate an entry by key, or NULL.
 * @param store const CMLContentStore*
 * @param key CMLCasKey
 * @return CasEntry*
 */
static CasEntry* cas_find(const CMLContentStore* store, CMLCasKey key) {
    size_t b    = (size_t)(key.hi ^ key.lo) % store->nbuckets;
    CasEntry* e = store->buckets[b];
    while (e) {
        if (cml_cas_key_eq(e->key, key))
            return e;
        e = e->next;
    }
    return NULL;
}

/**
 * @brief Store a tensor's realized bytes by content hash, deduped; writes the key.
 * @param store CMLContentStore*
 * @param t Tensor*
 * @param out_key CMLCasKey*
 * @return int
 */
int cml_cas_put(CMLContentStore* store, Tensor* t, CMLCasKey* out_key) {
    if (!store || !t || t->ndim <= 0 || t->ndim > CAS_MAXDIM)
        return -1;
    if (tensor_ensure_executed(t) != 0)
        return -1;
    void* data = tensor_data_ptr(t);
    if (!data)
        return -1;
    size_t nbytes = t->numel * cml_dtype_size(t->dtype);
    CMLCasKey key = cml_cas_hash_bytes(data, nbytes);
    if (out_key)
        *out_key = key;

    CasEntry* existing = cas_find(store, key);
    if (existing)
        return 0; /* deduped: identical content already held */

    CasEntry* e = (CasEntry*)cml_calloc(1, sizeof(CasEntry));
    if (!e)
        return -1;
    e->bytes = cml_malloc(nbytes ? nbytes : 1);
    if (!e->bytes) {
        cml_free(e);
        return -1;
    }
    memcpy(e->bytes, data, nbytes);
    e->key    = key;
    e->ndim   = t->ndim;
    e->dtype  = t->dtype;
    e->nbytes = nbytes;
    for (int i = 0; i < t->ndim; i++)
        e->shape[i] = t->shape[i];

    size_t b          = (size_t)(key.hi ^ key.lo) % store->nbuckets;
    e->next           = store->buckets[b];
    store->buckets[b] = e;
    store->count++;
    store->payload_bytes += nbytes;
    return 0;
}

/**
 * @brief Report whether a key is present.
 * @param store const CMLContentStore*
 * @param key CMLCasKey
 * @return int
 */
int cml_cas_contains(const CMLContentStore* store, CMLCasKey key) {
    return store && cas_find(store, key) != NULL;
}

/**
 * @brief Materialize a stored entry as a new tensor, or NULL if absent.
 * @param store CMLContentStore*
 * @param key CMLCasKey
 * @return Tensor*
 */
Tensor* cml_cas_get(CMLContentStore* store, CMLCasKey key) {
    if (!store)
        return NULL;
    CasEntry* e = cas_find(store, key);
    if (!e)
        return NULL;
    TensorConfig cfg = {.dtype = e->dtype, .has_dtype = true};
    return tensor_from_data(e->bytes, e->shape, e->ndim, &cfg);
}

/**
 * @brief Number of distinct entries held.
 * @param store const CMLContentStore*
 * @return size_t
 */
size_t cml_cas_count(const CMLContentStore* store) { return store ? store->count : 0; }

/**
 * @brief Total bytes of value payloads held (deduped).
 * @param store const CMLContentStore*
 * @return size_t
 */
size_t cml_cas_bytes(const CMLContentStore* store) { return store ? store->payload_bytes : 0; }
