#ifndef CML_CORE_CONTENT_STORE_H
#define CML_CORE_CONTENT_STORE_H

#include "tensor/tensor.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Content-addressable tensor store: the key of a value is the hash of the value.
 *
 * Hotz's "hash value store" / content-addressable tensors: weights identical by
 * content are stored once and addressed by a 128-bit hash of their bytes, so
 * reloading the same checkpoint, or two models sharing an embedding, dedupe for
 * free, and a stored tensor is portable (the key regenerates from the bytes).
 * A key is printed as 32 lowercase hex chars.
 */
typedef struct CMLCasKey {
    uint64_t hi;
    uint64_t lo;
} CMLCasKey;

typedef struct CMLContentStore CMLContentStore;

/**
 * @brief Hash a byte range into a 128-bit content key (two mixed FNV-1a lanes).
 * @param data const void*
 * @param bytes size_t
 * @return CMLCasKey
 */
CMLCasKey cml_cas_hash_bytes(const void* data, size_t bytes);

/**
 * @brief Write a key as 32 lowercase hex chars plus NUL into out (>=33 bytes).
 * @param key CMLCasKey
 * @param out char*
 * @return void
 */
void cml_cas_key_hex(CMLCasKey key, char* out);

/**
 * @brief Compare two keys for equality.
 * @param a CMLCasKey
 * @param b CMLCasKey
 * @return int
 */
int cml_cas_key_eq(CMLCasKey a, CMLCasKey b);

/**
 * @brief Create an empty in-memory content store.
 * @return CMLContentStore*
 */
CMLContentStore* cml_cas_create(void);

/**
 * @brief Free a store and every entry it owns.
 * @param store CMLContentStore*
 * @return void
 */
void cml_cas_free(CMLContentStore* store);

/**
 * @brief Store a tensor's realized bytes by content hash, deduped; writes the key.
 * @param store CMLContentStore*
 * @param t Tensor*
 * @param out_key CMLCasKey*
 * @return int
 */
int cml_cas_put(CMLContentStore* store, Tensor* t, CMLCasKey* out_key);

/**
 * @brief Report whether a key is present.
 * @param store CMLContentStore*
 * @param key CMLCasKey
 * @return int
 */
int cml_cas_contains(const CMLContentStore* store, CMLCasKey key);

/**
 * @brief Materialize a stored entry as a new tensor, or NULL if absent.
 * @param store CMLContentStore*
 * @param key CMLCasKey
 * @return Tensor*
 */
Tensor* cml_cas_get(CMLContentStore* store, CMLCasKey key);

/**
 * @brief Number of distinct entries held.
 * @param store CMLContentStore*
 * @return size_t
 */
size_t cml_cas_count(const CMLContentStore* store);

/**
 * @brief Total bytes of value payloads held (deduped).
 * @param store CMLContentStore*
 * @return size_t
 */
size_t cml_cas_bytes(const CMLContentStore* store);

#ifdef __cplusplus
}
#endif

#endif
