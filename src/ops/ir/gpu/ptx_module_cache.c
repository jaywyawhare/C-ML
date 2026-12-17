#include "ops/ir/gpu/ptx_module_cache.h"
#include "ops/ir/internal.h"
#include "alloc/cml_allocator.h"

#include <string.h>

/**
 * Set the compile/release hooks and entry cap (0 = unbounded) of an empty cache.
 * @param cache (CMLPTXModuleCache*)
 * @param compile (CMLPTXCompileFn)
 * @param release (CMLPTXReleaseFn)
 * @param ctx (void*)
 * @param max_entries (size_t)
 * @return (void)
 */
void cml_ptx_cache_init(CMLPTXModuleCache* cache, CMLPTXCompileFn compile, CMLPTXReleaseFn release,
                        void* ctx, size_t max_entries) {
    if (!cache)
        return;
    memset(cache, 0, sizeof(*cache));
    cache->compile     = compile;
    cache->release     = release;
    cache->ctx         = ctx;
    cache->max_entries = max_entries;
}

/**
 * Release one entry's kernel and strings.
 * @param cache (CMLPTXModuleCache*)
 * @param e (CMLPTXCacheEntry*)
 * @return (void)
 */
static void ptx_cache_drop(CMLPTXModuleCache* cache, CMLPTXCacheEntry* e) {
    if (cache->release && e->kernel)
        cache->release(cache->ctx, e->kernel);
    cml_free(e->ptx);
    cml_free(e->kernel_name);
}

/**
 * Cached kernel for (device, PTX text, entry name), compiling it on a miss; the cache owns
 * it and it stays valid until a later miss evicts it or the cache is cleared.
 * @param cache (CMLPTXModuleCache*)
 * @param device (int)
 * @param ptx (const char*)
 * @param kernel_name (const char*)
 * @return (void*)
 */
void* cml_ptx_cache_get(CMLPTXModuleCache* cache, int device, const char* ptx,
                        const char* kernel_name) {
    if (!cache || !cache->compile || !ptx || !kernel_name)
        return NULL;

    uint64_t h = cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS, &device, sizeof(device));
    h          = cml_fnv1a_bytes(h, ptx, strlen(ptx) + 1);
    h          = cml_fnv1a_bytes(h, kernel_name, strlen(kernel_name) + 1);

    for (size_t i = 0; i < cache->count; i++) {
        CMLPTXCacheEntry* e = &cache->entries[i];
        if (e->hash == h && e->device == device && strcmp(e->kernel_name, kernel_name) == 0 &&
            strcmp(e->ptx, ptx) == 0) {
            e->last_used = ++cache->tick;
            cache->hits++;
            return e->kernel;
        }
    }

    void* kernel = cache->compile(cache->ctx, ptx, kernel_name);
    if (!kernel)
        return NULL;
    cache->compiles++;

    CMLPTXCacheEntry entry = {h,      device,       cml_strdup(ptx), cml_strdup(kernel_name),
                              kernel, ++cache->tick};
    if (!entry.ptx || !entry.kernel_name) {
        ptx_cache_drop(cache, &entry);
        return NULL;
    }

    if (cache->max_entries && cache->count >= cache->max_entries) {
        size_t lru = 0;
        for (size_t i = 1; i < cache->count; i++)
            if (cache->entries[i].last_used < cache->entries[lru].last_used)
                lru = i;
        ptx_cache_drop(cache, &cache->entries[lru]);
        cache->entries[lru] = entry;
        return kernel;
    }

    if (cache->count == cache->capacity) {
        size_t cap              = cache->capacity ? cache->capacity * 2 : 16;
        CMLPTXCacheEntry* grown = cml_realloc(cache->entries, cap * sizeof(*grown));
        if (!grown) {
            ptx_cache_drop(cache, &entry);
            return NULL;
        }
        cache->entries  = grown;
        cache->capacity = cap;
    }
    cache->entries[cache->count++] = entry;
    return kernel;
}

/**
 * Release every cached kernel and the entry storage; the hooks stay set.
 * @param cache (CMLPTXModuleCache*)
 * @return (void)
 */
void cml_ptx_cache_clear(CMLPTXModuleCache* cache) {
    if (!cache)
        return;
    for (size_t i = 0; i < cache->count; i++)
        ptx_cache_drop(cache, &cache->entries[i]);
    cml_free(cache->entries);
    cache->entries  = NULL;
    cache->count    = 0;
    cache->capacity = 0;
}
