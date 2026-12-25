#ifndef CML_GRAPH_CACHE_H
#define CML_GRAPH_CACHE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

struct IRNode;
struct Tensor;
typedef struct CMLGraph* CMLGraph_t;

typedef struct CMLExecutionPlan {
    size_t num_nodes;
    size_t total_bytes;
    float** buffers;
    size_t* buffer_sizes;
    struct Tensor** output_tensors;
    uint64_t signature;
    bool valid;
} CMLExecutionPlan;

typedef struct CMLGraphCacheEntry {
    uint64_t signature;
    CMLExecutionPlan* plan;
    struct CMLGraphCacheEntry* next;
    size_t last_used;
} CMLGraphCacheEntry;

typedef struct CMLGraphCache {
    CMLGraphCacheEntry** buckets;
    size_t num_buckets;
    size_t count;
    size_t max_entries;
    size_t bytes;
    size_t timestamp;
    size_t hits;
    size_t misses;
} CMLGraphCache;

CMLGraphCache* cml_graph_cache_create(size_t max_entries);
CMLExecutionPlan* cml_graph_cache_lookup(CMLGraphCache* cache, uint64_t signature);
int cml_graph_cache_insert(CMLGraphCache* cache, uint64_t signature, CMLExecutionPlan* plan);
CMLExecutionPlan* cml_create_execution_plan(struct IRNode* start, uint64_t signature);
void cml_free_execution_plan(CMLExecutionPlan* plan);
CMLGraphCache* cml_get_graph_cache(void);
void cml_graph_cache_print_stats(CMLGraphCache* cache);

/**
 * Drop all cached plans (call when the IR graph is torn down).
 * @return (void)
 */
void cml_graph_cache_reset_global(void);

/**
 * Clear cached references to @a t (call when @a t is about to be destroyed).
 * @param t (struct Tensor*)
 * @return (void)
 */
void cml_graph_cache_forget_tensor(struct Tensor* t);

/**
 * Record @p t as the holder of plan slot @p idx.
 * @param plan (CMLExecutionPlan*)
 * @param idx (size_t)
 * @param t (struct Tensor*)
 * @return (void)
 */
void cml_plan_record_tensor(CMLExecutionPlan* plan, size_t idx, struct Tensor* t);

/**
 * Give @p to the plan buffer that @p from holds; nothing may read @p from afterwards.
 * @param plan (CMLExecutionPlan*)
 * @param from (struct Tensor*)
 * @param to (struct Tensor*) - without a buffer of its own
 * @return (bool) - false when @p from holds no buffer of @p plan
 */
bool cml_plan_hand_over(CMLExecutionPlan* plan, struct Tensor* from, struct Tensor* to);

#endif
