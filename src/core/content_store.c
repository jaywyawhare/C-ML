#include "core/content_store.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/internal.h"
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
 * @brief Hash a byte range into a 128-bit content key (two FNV-1a lanes).
 * @param data const void* - bytes to hash
 * @param bytes size_t - length
 * @return CMLCasKey - 128-bit key
 */
CMLCasKey cml_cas_hash_bytes(const void* data, size_t bytes) {
    CMLCasKey k;
    k.hi = cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS, data, bytes);
    k.lo = cml_fnv1a_bytes(cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS ^ (uint64_t)bytes, data, bytes),
                           &bytes, sizeof(bytes));
    return k;
}

/**
 * @brief Key a tensor by dtype, rank, shape and bytes, so equal bytes under another shape or
 * dtype never share an entry.
 * @param dtype DType
 * @param ndim int
 * @param shape const int*
 * @param data const void*
 * @param bytes size_t
 * @return CMLCasKey
 */
static CMLCasKey cas_tensor_key(DType dtype, int ndim, const int* shape, const void* data,
                                size_t bytes) {
    int64_t hdr[2 + CAS_MAXDIM] = {(int64_t)dtype, (int64_t)ndim};
    for (int i = 0; i < ndim; i++)
        hdr[2 + i] = shape[i];
    size_t hlen = (size_t)(2 + ndim) * sizeof(int64_t);
    CMLCasKey k;
    k.hi = cml_fnv1a_bytes(cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS, hdr, hlen), data, bytes);
    k.lo = cml_fnv1a_bytes(
        cml_fnv1a_bytes(cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS ^ (uint64_t)bytes, data, bytes), hdr,
                        hlen),
        &bytes, sizeof(bytes));
    return k;
}

/**
 * @brief True when entry e holds exactly this dtype, shape and byte content.
 * @param e const CasEntry*
 * @param t const Tensor*
 * @param data const void*
 * @param nbytes size_t
 * @return int
 */
static int cas_entry_matches(const CasEntry* e, const Tensor* t, const void* data, size_t nbytes) {
    if (e->dtype != t->dtype || e->ndim != t->ndim || e->nbytes != nbytes)
        return 0;
    for (int i = 0; i < t->ndim; i++)
        if (e->shape[i] != t->shape[i])
            return 0;
    return memcmp(e->bytes, data, nbytes) == 0;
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
 * @brief Store a tensor's realized bytes keyed by dtype, shape and content, deduped; writes the
 * key. A key hit whose stored content differs (a hash collision) fails instead of aliasing.
 * @param store CMLContentStore*
 * @param t Tensor*
 * @param out_key CMLCasKey*
 * @return int
 */
int cml_cas_put(CMLContentStore* store, Tensor* t, CMLCasKey* out_key) {
    if (!store || !t || t->ndim <= 0 || t->ndim > CAS_MAXDIM)
        return -1;
    if (!device_is_host(t->device))
        return -1;
    Tensor* src = tensor_dense(t);
    if (!src || !src->data) {
        if (src && src != t)
            tensor_free(src);
        return -1;
    }
    size_t nbytes = t->numel * cml_dtype_size(t->dtype);
    CMLCasKey key = cas_tensor_key(t->dtype, t->ndim, t->shape, src->data, nbytes);
    CasEntry* hit = cas_find(store, key);
    int hit_ok    = hit && cas_entry_matches(hit, t, src->data, nbytes);
    CasEntry* e   = hit ? NULL : (CasEntry*)cml_calloc(1, sizeof(CasEntry));
    void* bytes   = e ? cml_malloc(nbytes ? nbytes : 1) : NULL;
    if (bytes)
        memcpy(bytes, src->data, nbytes);
    if (src != t)
        tensor_free(src);
    if (hit) {
        if (!hit_ok)
            return -1;
        if (out_key)
            *out_key = key;
        return 0;
    }
    if (!e || !bytes) {
        cml_free(e);
        return -1;
    }
    e->bytes  = bytes;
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
    if (out_key)
        *out_key = key;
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
