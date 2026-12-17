#include "ops/ir/graph_cache.h"
#include "core/cml_flags.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "tensor/tensor.h"
#include "core/logging.h"
#include "ops/simd_utils.h"
#include "ops/simd_math.h"
#include "backend/blas.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

#define CACHE_NUM_BUCKETS 64

/**
 * Round @p size up to a multiple of @p alignment.
 * @param size (size_t)
 * @param alignment (size_t)
 * @return (size_t)
 */
static size_t cml_alloc_size_aligned(size_t size, size_t alignment) {
    return (size + alignment - 1) & ~(alignment - 1);
}

static _Thread_local CMLGraphCache* g_graph_cache = NULL;

/**
 * Fold @p val into an FNV-style running hash.
 * @param h (uint64_t)
 * @param val (uint64_t)
 * @return (uint64_t)
 */
static uint64_t hash_combine(uint64_t h, uint64_t val) {
    h ^= val;
    h *= CML_FNV_PRIME;
    return h;
}

/**
 * Allocate a graph execution-plan cache holding up to @p max_entries plans.
 * @param max_entries (size_t)
 * @return (CMLGraphCache*)
 */
CMLGraphCache* cml_graph_cache_create(size_t max_entries) {
    CMLGraphCache* cache = cml_calloc(1, sizeof(CMLGraphCache));
    if (!cache)
        return NULL;

    cache->num_buckets = CACHE_NUM_BUCKETS;
    cache->buckets     = cml_calloc(cache->num_buckets, sizeof(CMLGraphCacheEntry*));
    if (!cache->buckets) {
        cml_free(cache);
        return NULL;
    }

    cache->max_entries = max_entries;
    cache->count       = 0;
    cache->timestamp   = 0;
    cache->hits        = 0;
    cache->misses      = 0;

    return cache;
}

/**
 * Free the cache and every cached execution plan.
 * @param cache (CMLGraphCache*)
 * @return (void)
 */
void cml_graph_cache_destroy(CMLGraphCache* cache) {
    if (!cache)
        return;

    for (size_t i = 0; i < cache->num_buckets; i++) {
        CMLGraphCacheEntry* entry = cache->buckets[i];
        while (entry) {
            CMLGraphCacheEntry* next = entry->next;
            cml_free_execution_plan(entry->plan);
            cml_free(entry);
            entry = next;
        }
    }

    cml_free(cache->buckets);
    cml_free(cache);
}

/**
 * Return the cached valid plan for @p signature, updating LRU/stats, or NULL.
 * @param cache (CMLGraphCache*)
 * @param signature (uint64_t)
 * @return (CMLExecutionPlan*)
 */
CMLExecutionPlan* cml_graph_cache_lookup(CMLGraphCache* cache, uint64_t signature) {
    if (!cache)
        return NULL;

    size_t bucket             = signature % cache->num_buckets;
    CMLGraphCacheEntry* entry = cache->buckets[bucket];

    while (entry) {
        if (entry->signature == signature && entry->plan && entry->plan->valid) {
            cache->hits++;
            entry->last_used = cache->timestamp++;
            return entry->plan;
        }
        entry = entry->next;
    }

    cache->misses++;
    return NULL;
}

/**
 * Evict the least-recently-used plan, detaching its tensor buffers.
 * @param cache (CMLGraphCache*)
 * @return (void)
 */
static void evict_lru_entry(CMLGraphCache* cache) {
    if (!cache || cache->count == 0)
        return;

    uint64_t oldest_time             = UINT64_MAX;
    size_t oldest_bucket             = 0;
    CMLGraphCacheEntry* oldest_entry = NULL;
    CMLGraphCacheEntry* oldest_prev  = NULL;

    for (size_t b = 0; b < cache->num_buckets; b++) {
        CMLGraphCacheEntry* prev  = NULL;
        CMLGraphCacheEntry* entry = cache->buckets[b];
        while (entry) {
            if (entry->last_used < oldest_time) {
                oldest_time   = entry->last_used;
                oldest_bucket = b;
                oldest_entry  = entry;
                oldest_prev   = prev;
            }
            prev  = entry;
            entry = entry->next;
        }
    }

    if (oldest_entry) {
        if (oldest_prev) {
            oldest_prev->next = oldest_entry->next;
        } else {
            cache->buckets[oldest_bucket] = oldest_entry->next;
        }
        cache->bytes -= oldest_entry->plan ? oldest_entry->plan->total_bytes : 0;
        cml_free_execution_plan(oldest_entry->plan);
        cml_free(oldest_entry);
        cache->count--;
        cml_cpu_execute_cache_reset();
    }
}

/**
 * Insert @p plan under @p signature, evicting LRU first when at capacity.
 * @param cache (CMLGraphCache*)
 * @param signature (uint64_t)
 * @param plan (CMLExecutionPlan*)
 * @return (int)
 */
int cml_graph_cache_insert(CMLGraphCache* cache, uint64_t signature, CMLExecutionPlan* plan) {
    if (!cache || !plan)
        return -1;

    size_t budget = (size_t)cml_flag(CML_FLAG_PLAN_CACHE_MB) << 20;
    if (plan->total_bytes > budget)
        return -1;
    while (cache->count > 0 &&
           (cache->count >= cache->max_entries || cache->bytes + plan->total_bytes > budget))
        evict_lru_entry(cache);

    size_t bucket = signature % cache->num_buckets;

    CMLGraphCacheEntry* entry = cml_calloc(1, sizeof(CMLGraphCacheEntry));
    if (!entry)
        return -1;

    entry->signature       = signature;
    entry->plan            = plan;
    entry->last_used       = cache->timestamp++;
    entry->next            = cache->buckets[bucket];
    cache->buckets[bucket] = entry;
    cache->count++;
    cache->bytes += plan->total_bytes;

    return 0;
}

/**
 * Number of nodes in the graph's forward list.
 * @param ir (CMLGraph_t)
 * @return (size_t)
 */
static size_t count_nodes(CMLGraph_t ir) {
    size_t count        = 0;
    struct IRNode* node = ir->head;
    while (node) {
        count++;
        node = node->next;
    }
    return count;
}

/**
 * Build a reusable execution plan, preallocating an output buffer for each node
 * that owns a full buffer and skipping aliasing movement ops.
 * @param ir (CMLGraph_t)
 * @return (CMLExecutionPlan*)
 */
CMLExecutionPlan* cml_create_execution_plan(CMLGraph_t ir) {
    if (!ir)
        return NULL;

    CMLExecutionPlan* plan = cml_calloc(1, sizeof(CMLExecutionPlan));
    if (!plan)
        return NULL;

    plan->num_nodes = count_nodes(ir);
    if (plan->num_nodes == 0) {
        cml_free(plan);
        return NULL;
    }

    plan->buffers        = cml_calloc(plan->num_nodes, sizeof(float*));
    plan->buffer_sizes   = cml_calloc(plan->num_nodes, sizeof(size_t));
    plan->output_tensors = cml_calloc(plan->num_nodes, sizeof(Tensor*));

    if (!plan->buffers || !plan->buffer_sizes || !plan->output_tensors) {
        cml_free_execution_plan(plan);
        return NULL;
    }

    struct IRNode* node = ir->head;
    size_t idx          = 0;
    while (node && idx < plan->num_nodes) {
        if (node->output && node->output->numel > 0 && node->output->owns_data &&
            (int)node->output->dtype >= 0 && (int)node->output->dtype < 32 &&
            node->output->numel < ((size_t)1 << 40)) {
            size_t nbytes = (size_t)node->output->numel * cml_dtype_size(node->output->dtype);
            plan->buffer_sizes[idx] = nbytes;
            plan->total_bytes += nbytes;
            cml_plan_record_tensor(plan, idx, node->output);
            plan->buffers[idx] = cml_aligned_alloc(cml_alloc_size_aligned(nbytes, 32), 32);
            if (!plan->buffers[idx]) {
                cml_free_execution_plan(plan);
                return NULL;
            }
        }

        idx++;
        node = node->next;
    }

    plan->signature = cml_ir_graph_hash(ir);
    plan->valid     = true;

    return plan;
}

/**
 * Give t its own copy of plan buffer i if it still reads from it.
 * @param plan CMLExecutionPlan* - plan owning the buffer
 * @param i size_t - buffer slot
 * @param t Tensor* - tensor that may point into the slot, or NULL
 * @return void
 */
static void plan_detach_tensor(CMLExecutionPlan* plan, size_t i, Tensor* t) {
    if (!t || t->data != plan->buffers[i])
        return;
    void* owned = cml_malloc(plan->buffer_sizes[i]);
    if (owned)
        memcpy(owned, plan->buffers[i], plan->buffer_sizes[i]);
    t->data        = owned;
    t->owns_data   = owned != NULL;
    t->is_executed = owned != NULL;
}

/**
 * Free an execution plan, copying out any buffer a live output tensor still points into.
 * @param plan (CMLExecutionPlan*)
 * @return (void)
 */
void cml_free_execution_plan(CMLExecutionPlan* plan) {
    if (!plan)
        return;

    if (plan->buffers) {
        for (size_t i = 0; i < plan->num_nodes; i++) {
            if (plan->buffers[i]) {
                Tensor* t = plan->output_tensors ? plan->output_tensors[i] : NULL;
                if (t && t->plan_slot == &plan->output_tensors[i])
                    t->plan_slot = NULL;
                plan_detach_tensor(plan, i, t);
                cml_aligned_free(plan->buffers[i]);
            }
        }
        cml_free(plan->buffers);
    }

    cml_free(plan->output_tensors);
    cml_free(plan->buffer_sizes);
    cml_free(plan);
}

/**
 * Lazily-created per-thread default graph cache, matching the per-thread IR context.
 * @return (CMLGraphCache*)
 */
CMLGraphCache* cml_get_graph_cache(void) {
    if (!g_graph_cache) {
        g_graph_cache = cml_graph_cache_create(32);
    }
    return g_graph_cache;
}

/**
 * Print graph-cache hit/miss statistics (defaults to the global cache).
 * @param cache (CMLGraphCache*)
 * @return (void)
 */
void cml_graph_cache_print_stats(CMLGraphCache* cache) {
    if (!cache) {
        cache = g_graph_cache;
    }
    if (!cache) {
        printf("Graph cache not initialized\n");
        return;
    }

    printf("Graph Cache Stats:\n");
    printf("  Entries: %zu / %zu\n", cache->count, cache->max_entries);
    printf("  Hits: %zu\n", cache->hits);
    printf("  Misses: %zu\n", cache->misses);
    if (cache->hits + cache->misses > 0) {
        printf("  Hit rate: %.1f%%\n", 100.0 * cache->hits / (cache->hits + cache->misses));
    }
}

/**
 * Drop all cached plans (whose tensor pointers would dangle after an IR free)
 * while keeping the cache struct and hit/miss counters alive.
 * @return (void)
 */
void cml_graph_cache_reset_global(void) {
    if (!g_graph_cache)
        return;

    for (size_t i = 0; i < g_graph_cache->num_buckets; i++) {
        CMLGraphCacheEntry* entry = g_graph_cache->buckets[i];
        while (entry) {
            CMLGraphCacheEntry* next = entry->next;
            cml_free_execution_plan(entry->plan);
            cml_free(entry);
            entry = next;
        }
        g_graph_cache->buckets[i] = NULL;
    }
    g_graph_cache->count = 0;
}

/**
 * Null out references to @p t in every cached plan so it is not later dereferenced.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_graph_cache_forget_tensor(Tensor* t) {
    if (!t || !t->plan_slot)
        return;
    if (*t->plan_slot == t)
        *t->plan_slot = NULL;
    t->plan_slot = NULL;
}

void cml_plan_record_tensor(CMLExecutionPlan* plan, size_t idx, Tensor* t) {
    Tensor** slot = &plan->output_tensors[idx];
    if (*slot && *slot != t && (*slot)->plan_slot == slot)
        (*slot)->plan_slot = NULL;
    if (t && t->plan_slot && t->plan_slot != slot && *t->plan_slot == t)
        *t->plan_slot = NULL;
    *slot = t;
    if (t)
        t->plan_slot = slot;
}
