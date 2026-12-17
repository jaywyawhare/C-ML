#include "ops/ir/kernel_cache.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "tensor/tensor.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

#define DEFAULT_NUM_BUCKETS 256

static CMLKernelFreeFn g_kernel_free_fns[CML_KERNEL_BACKEND_COUNT] = {0};

static CMLKernelCache* g_default_cache     = NULL;
static pthread_once_t g_default_cache_once = PTHREAD_ONCE_INIT;

static int evict_lru_locked(CMLKernelCache* cache);

/**
 * Seed value for an FNV-1a hash.
 * @return (uint64_t)
 */
static uint64_t fnv1a_hash_init(void) { return CML_FNV_OFFSET_BASIS; }

/**
 * Fold an int into an FNV-1a hash.
 * @param hash (uint64_t)
 * @param value (int)
 * @return (uint64_t)
 */
static uint64_t fnv1a_hash_int(uint64_t hash, int value) {
    return cml_fnv1a_bytes(hash, &value, sizeof(value));
}

/**
 * Fold a size_t into an FNV-1a hash.
 * @param hash (uint64_t)
 * @param value (size_t)
 * @return (uint64_t)
 */
static uint64_t fnv1a_hash_size(uint64_t hash, size_t value) {
    return cml_fnv1a_bytes(hash, &value, sizeof(value));
}

/**
 * Create a kernel cache with an entry cap and no memory cap.
 * @param max_entries (size_t)
 * @return (CMLKernelCache*)
 */
CMLKernelCache* cml_kernel_cache_create(size_t max_entries) {
    return cml_kernel_cache_create_with_limits(max_entries, 0);
}

/**
 * Create a kernel cache bounded by max entries and/or max memory (0 = unbounded).
 * @param max_entries (size_t)
 * @param max_memory (size_t)
 * @return (CMLKernelCache*)
 */
CMLKernelCache* cml_kernel_cache_create_with_limits(size_t max_entries, size_t max_memory) {
    CMLKernelCache* cache = (CMLKernelCache*)cml_calloc(1, sizeof(CMLKernelCache));
    if (!cache) {
        LOG_ERROR("Failed to allocate kernel cache");
        return NULL;
    }

    cache->num_buckets = DEFAULT_NUM_BUCKETS;
    cache->buckets     = (CMLKernelEntry**)cml_calloc(cache->num_buckets, sizeof(CMLKernelEntry*));
    if (!cache->buckets) {
        LOG_ERROR("Failed to allocate kernel cache buckets");
        cml_free(cache);
        return NULL;
    }

    cache->max_entries  = max_entries;
    cache->max_memory   = max_memory;
    cache->count        = 0;
    cache->total_memory = 0;
    cache->hits         = 0;
    cache->misses       = 0;
    cache->evictions    = 0;
    cache->timestamp    = 0;

    if (pthread_mutex_init(&cache->lock, NULL) != 0) {
        LOG_ERROR("Failed to initialize kernel cache mutex");
        cml_free(cache->buckets);
        cml_free(cache);
        return NULL;
    }
    cache->lock_initialized = true;
    return cache;
}

/**
 * Free a cache entry, invoking the backend-specific free fn on its compiled kernel.
 * @param entry (CMLKernelEntry*)
 * @return (void)
 */
static void free_entry(CMLKernelEntry* entry) {
    if (!entry)
        return;

    if (entry->compiled && g_kernel_free_fns[entry->backend]) {
        g_kernel_free_fns[entry->backend](entry->compiled);
    }

    cml_free(entry);
}

/**
 * Clear and destroy a kernel cache, including its mutex.
 * @param cache (CMLKernelCache*)
 * @return (void)
 */
void cml_kernel_cache_free(CMLKernelCache* cache) {
    if (!cache)
        return;

    kernel_cache_clear(cache);

    if (cache->lock_initialized) {
        pthread_mutex_destroy(&cache->lock);
    }

    cml_free(cache->buckets);
    cml_free(cache);
}

/**
 * Evict and free every entry, leaving the cache empty.
 * @param cache (CMLKernelCache*)
 * @return (void)
 */
void kernel_cache_clear(CMLKernelCache* cache) {
    if (!cache)
        return;

    pthread_mutex_lock(&cache->lock);

    for (size_t i = 0; i < cache->num_buckets; i++) {
        CMLKernelEntry* entry = cache->buckets[i];
        while (entry) {
            CMLKernelEntry* next = entry->next;
            free_entry(entry);
            entry = next;
        }
        cache->buckets[i] = NULL;
    }

    cache->count        = 0;
    cache->total_memory = 0;

    pthread_mutex_unlock(&cache->lock);
}

/**
 * Hash a graph plus input shapes/dtypes and backend into a cache key.
 * @param ir (CMLGraph_t)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param backend (CMLKernelBackend)
 * @return (uint64_t)
 */
uint64_t cml_kernel_cache_compute_hash(CMLGraph_t ir, Tensor** inputs, int num_inputs,
                                       CMLKernelBackend backend) {
    uint64_t hash = fnv1a_hash_init();

    hash = fnv1a_hash_int(hash, (int)backend);

    hash = fnv1a_hash_int(hash, num_inputs);

    for (int i = 0; i < num_inputs; i++) {
        if (inputs && inputs[i]) {
            Tensor* t = inputs[i];
            hash      = fnv1a_hash_int(hash, t->ndim);
            for (int d = 0; d < t->ndim; d++) {
                hash = fnv1a_hash_int(hash, t->shape[d]);
            }
            hash = fnv1a_hash_int(hash, (int)t->dtype);
        }
    }

    if (ir) {
        hash = fnv1a_hash_size(hash, ir->node_count);

        struct IRNode* node = ir->head;
        while (node) {
            hash = fnv1a_hash_int(hash, (int)node->type);
            hash = fnv1a_hash_int(hash, node->num_inputs);

            if (node->output) {
                hash = fnv1a_hash_int(hash, node->output->ndim);
                for (int d = 0; d < node->output->ndim; d++) {
                    hash = fnv1a_hash_int(hash, node->output->shape[d]);
                }
            }

            node = node->next;
        }
    }

    return hash;
}

/**
 * Look up an entry by hash, bumping its LRU timestamp and hit/miss stats.
 * @param cache (CMLKernelCache*)
 * @param hash (uint64_t)
 * @return (CMLKernelEntry*)
 */
CMLKernelEntry* cml_kernel_cache_lookup(CMLKernelCache* cache, uint64_t hash) {
    if (!cache)
        return NULL;

    pthread_mutex_lock(&cache->lock);

    size_t bucket_idx     = hash % cache->num_buckets;
    CMLKernelEntry* entry = cache->buckets[bucket_idx];

    while (entry) {
        if (entry->hash == hash) {
            entry->last_used = ++cache->timestamp;
            cache->hits++;
            pthread_mutex_unlock(&cache->lock);
            return entry;
        }
        entry = entry->next;
    }

    cache->misses++;
    pthread_mutex_unlock(&cache->lock);
    return NULL;
}

/**
 * Look up a compiled kernel for an IR graph and its inputs.
 * @param cache (CMLKernelCache*)
 * @param ir (CMLGraph_t)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param backend (CMLKernelBackend)
 * @return (CMLKernelEntry*)
 */
CMLKernelEntry* cml_kernel_cache_lookup_ir(CMLKernelCache* cache, CMLGraph_t ir, Tensor** inputs,
                                           int num_inputs, CMLKernelBackend backend) {
    uint64_t hash = cml_kernel_cache_compute_hash(ir, inputs, num_inputs, backend);
    return cml_kernel_cache_lookup(cache, hash);
}

/**
 * Insert a compiled kernel under @p hash, evicting LRU entries to honor limits.
 * @param cache (CMLKernelCache*)
 * @param hash (uint64_t)
 * @param backend (CMLKernelBackend)
 * @param compiled (void*)
 * @param memory_size (size_t)
 * @return (int)
 */
int cml_kernel_cache_insert(CMLKernelCache* cache, uint64_t hash, CMLKernelBackend backend,
                            void* compiled, size_t memory_size) {
    if (!cache || !compiled || (int)backend < 0 || backend >= CML_KERNEL_BACKEND_COUNT)
        return -1;

    pthread_mutex_lock(&cache->lock);

    while (cache->max_entries > 0 && cache->count >= cache->max_entries) {
        if (evict_lru_locked(cache) != 0)
            break;
    }

    while (cache->max_memory > 0 && cache->total_memory + memory_size > cache->max_memory &&
           cache->count > 0) {
        if (evict_lru_locked(cache) != 0)
            break;
    }

    CMLKernelEntry* entry = (CMLKernelEntry*)cml_calloc(1, sizeof(CMLKernelEntry));
    if (!entry) {
        pthread_mutex_unlock(&cache->lock);
        LOG_ERROR("Failed to allocate kernel cache entry");
        return -1;
    }

    entry->hash        = hash;
    entry->backend     = backend;
    entry->compiled    = compiled;
    entry->memory_size = memory_size;
    entry->last_used   = ++cache->timestamp;

    size_t bucket_idx          = hash % cache->num_buckets;
    entry->next                = cache->buckets[bucket_idx];
    cache->buckets[bucket_idx] = entry;

    cache->count++;
    cache->total_memory += memory_size;

    pthread_mutex_unlock(&cache->lock);

    return 0;
}

/**
 * Insert a compiled kernel keyed on an IR graph, recording its op and io counts.
 * @param cache (CMLKernelCache*)
 * @param ir (CMLGraph_t)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param backend (CMLKernelBackend)
 * @param compiled (void*)
 * @param memory_size (size_t)
 * @return (int)
 */
int cml_kernel_cache_insert_ir(CMLKernelCache* cache, CMLGraph_t ir, Tensor** inputs,
                               int num_inputs, CMLKernelBackend backend, void* compiled,
                               size_t memory_size) {
    uint64_t hash = cml_kernel_cache_compute_hash(ir, inputs, num_inputs, backend);

    int result = cml_kernel_cache_insert(cache, hash, backend, compiled, memory_size);

    if (result == 0 && ir) {
        pthread_mutex_lock(&cache->lock);

        size_t bucket_idx     = hash % cache->num_buckets;
        CMLKernelEntry* entry = cache->buckets[bucket_idx];
        while (entry) {
            if (entry->hash == hash) {
                entry->num_ops      = (int)ir->node_count;
                entry->num_inputs   = num_inputs;
                struct IRNode* node = ir->head;
                while (node && node->next)
                    node = node->next;
                entry->num_outputs = node ? 1 : 0;
                break;
            }
            entry = entry->next;
        }

        pthread_mutex_unlock(&cache->lock);
    }

    return result;
}

/**
 * Remove and free the entry matching @p hash; returns -1 if absent.
 * @param cache (CMLKernelCache*)
 * @param hash (uint64_t)
 * @return (int)
 */
int cml_kernel_cache_remove(CMLKernelCache* cache, uint64_t hash) {
    if (!cache)
        return -1;

    pthread_mutex_lock(&cache->lock);

    size_t bucket_idx   = hash % cache->num_buckets;
    CMLKernelEntry** pp = &cache->buckets[bucket_idx];

    while (*pp) {
        if ((*pp)->hash == hash) {
            CMLKernelEntry* entry = *pp;
            *pp                   = entry->next;

            cache->count--;
            cache->total_memory -= entry->memory_size;

            free_entry(entry);

            pthread_mutex_unlock(&cache->lock);
            return 0;
        }
        pp = &(*pp)->next;
    }

    pthread_mutex_unlock(&cache->lock);
    return -1;
}

/**
 * Evict the single least-recently-used entry.
 * @param cache (CMLKernelCache*)
 * @return (int)
 */
int cml_kernel_cache_evict_lru(CMLKernelCache* cache) {
    if (!cache)
        return -1;

    pthread_mutex_lock(&cache->lock);
    int rc = evict_lru_locked(cache);
    pthread_mutex_unlock(&cache->lock);
    return rc;
}

/**
 * Evict the single least-recently-used entry; the caller must hold cache->lock.
 * @param cache (CMLKernelCache*)
 * @return (int)
 */
static int evict_lru_locked(CMLKernelCache* cache) {
    CMLKernelEntry* lru_entry = NULL;
    size_t lru_bucket         = 0;
    uint64_t oldest_time      = UINT64_MAX;

    for (size_t i = 0; i < cache->num_buckets; i++) {
        CMLKernelEntry* entry = cache->buckets[i];
        while (entry) {
            if (entry->last_used < oldest_time) {
                oldest_time = entry->last_used;
                lru_entry   = entry;
                lru_bucket  = i;
            }
            entry = entry->next;
        }
    }

    if (!lru_entry)
        return -1;

    CMLKernelEntry** pp = &cache->buckets[lru_bucket];
    while (*pp != lru_entry) {
        pp = &(*pp)->next;
    }
    *pp = lru_entry->next;

    cache->count--;
    cache->total_memory -= lru_entry->memory_size;
    cache->evictions++;

    free_entry(lru_entry);

    return 0;
}

/**
 * Evict LRU entries until entry and memory limits hold; returns the number evicted.
 * @param cache (CMLKernelCache*)
 * @return (int)
 */
int cml_kernel_cache_enforce_limits(CMLKernelCache* cache) {
    if (!cache)
        return 0;

    int evicted = 0;

    pthread_mutex_lock(&cache->lock);

    while (cache->max_entries > 0 && cache->count > cache->max_entries) {
        if (evict_lru_locked(cache) != 0)
            break;
        evicted++;
    }

    while (cache->max_memory > 0 && cache->total_memory > cache->max_memory) {
        if (evict_lru_locked(cache) != 0)
            break;
        evicted++;
    }

    pthread_mutex_unlock(&cache->lock);

    return evicted;
}

/**
 * Read back hit/miss/entry/memory counters (any out-param may be NULL).
 * @param cache (CMLKernelCache*)
 * @param hits (size_t*)
 * @param misses (size_t*)
 * @param count (size_t*)
 * @param memory (size_t*)
 * @return (void)
 */
void kernel_cache_stats(CMLKernelCache* cache, size_t* hits, size_t* misses, size_t* count,
                        size_t* memory) {
    if (!cache) {
        if (hits)
            *hits = 0;
        if (misses)
            *misses = 0;
        if (count)
            *count = 0;
        if (memory)
            *memory = 0;
        return;
    }

    pthread_mutex_lock(&cache->lock);

    if (hits)
        *hits = cache->hits;
    if (misses)
        *misses = cache->misses;
    if (count)
        *count = cache->count;
    if (memory)
        *memory = cache->total_memory;

    pthread_mutex_unlock(&cache->lock);
}

/**
 * Fraction of lookups that hit, or 0 when there have been none.
 * @param cache (CMLKernelCache*)
 * @return (double)
 */
double kernel_cache_hit_rate(CMLKernelCache* cache) {
    if (!cache)
        return 0.0;

    pthread_mutex_lock(&cache->lock);

    size_t total = cache->hits + cache->misses;
    double rate  = (total > 0) ? (double)cache->hits / (double)total : 0.0;

    pthread_mutex_unlock(&cache->lock);

    return rate;
}

/**
 * Print human-readable cache statistics to stdout.
 * @param cache (CMLKernelCache*)
 * @return (void)
 */
void kernel_cache_print_stats(CMLKernelCache* cache) {
    if (!cache) {
        printf("Kernel Cache: (null)\n");
        return;
    }

    pthread_mutex_lock(&cache->lock);

    size_t total    = cache->hits + cache->misses;
    double hit_rate = (total > 0) ? 100.0 * cache->hits / total : 0.0;

    printf("Kernel Cache Statistics:\n");
    printf("  Entries:    %zu / %zu (max)\n", cache->count,
           cache->max_entries ? cache->max_entries : SIZE_MAX);
    printf("  Memory:     %zu / %zu bytes\n", cache->total_memory,
           cache->max_memory ? cache->max_memory : SIZE_MAX);
    printf("  Hits:       %zu\n", cache->hits);
    printf("  Misses:     %zu\n", cache->misses);
    printf("  Hit Rate:   %.1f%%\n", hit_rate);
    printf("  Evictions:  %zu\n", cache->evictions);

    pthread_mutex_unlock(&cache->lock);
}

/**
 * Register the free function used to release a backend's compiled kernels.
 * @param backend (CMLKernelBackend)
 * @param free_fn (CMLKernelFreeFn)
 * @return (void)
 */
void cml_kernel_cache_set_free_fn(CMLKernelBackend backend, CMLKernelFreeFn free_fn) {
    if (backend >= 0 && backend < CML_KERNEL_BACKEND_COUNT) {
        g_kernel_free_fns[backend] = free_fn;
    }
}

/**
 * Free the process-wide default kernel cache at exit.
 * @return (void)
 */
static void default_cache_free(void) {
    cml_kernel_cache_free(g_default_cache);
    g_default_cache = NULL;
}

/**
 * Create the default cache and free it at exit.
 * @return (void)
 */
static void default_cache_init(void) {
    g_default_cache = cml_kernel_cache_create(256);
    if (g_default_cache)
        atexit(default_cache_free);
}

/**
 * Lazily-created process-wide default kernel cache.
 * @return (CMLKernelCache*)
 */
CMLKernelCache* cml_kernel_cache_get_default(void) {
    pthread_once(&g_default_cache_once, default_cache_init);
    return g_default_cache;
}

/**
 * Public wrapper around kernel_cache_clear.
 * @param cache (CMLKernelCache*)
 * @return (void)
 */
void cml_kernel_cache_clear_impl(CMLKernelCache* cache) { kernel_cache_clear(cache); }

/**
 * Public wrapper around kernel_cache_stats.
 * @param cache (CMLKernelCache*)
 * @param hits (size_t*)
 * @param misses (size_t*)
 * @param count (size_t*)
 * @param memory (size_t*)
 * @return (void)
 */
void cml_kernel_cache_stats_impl(CMLKernelCache* cache, size_t* hits, size_t* misses, size_t* count,
                                 size_t* memory) {
    kernel_cache_stats(cache, hits, misses, count, memory);
}

/**
 * Public wrapper around kernel_cache_hit_rate.
 * @param cache (CMLKernelCache*)
 * @return (double)
 */
double cml_kernel_cache_hit_rate_impl(CMLKernelCache* cache) {
    return kernel_cache_hit_rate(cache);
}

/**
 * Public wrapper around kernel_cache_print_stats.
 * @param cache (CMLKernelCache*)
 * @return (void)
 */
void cml_kernel_cache_print_stats_impl(CMLKernelCache* cache) { kernel_cache_print_stats(cache); }
