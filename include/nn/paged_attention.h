#ifndef CML_NN_PAGED_ATTENTION_H
#define CML_NN_PAGED_ATTENTION_H

#include "tensor/tensor.h"
#include "nn/llm_ops.h"
#include "core/logging.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_PAGE_BLOCK_SIZE 16
#define CML_MAX_BLOCKS 4096
#define CML_MAX_SEQUENCES 256

typedef struct CMLPageBlock {
    float* key_data;
    float* value_data;
    int num_tokens;
    int block_id;
    bool in_use;
} CMLPageBlock;

typedef struct CMLBlockTable {
    int* block_ids;
    int num_blocks;
    int capacity;
    int seq_len;
} CMLBlockTable;

typedef struct CMLPagedKVCache {
    CMLPageBlock* blocks;
    int num_blocks;
    int max_blocks;

    int* free_list;
    int free_count;

    CMLBlockTable* sequences;
    int num_sequences;
    int max_sequences;

    int num_kv_heads;
    int head_dim;
    int block_size;

    size_t total_allocated;
    size_t total_freed;
} CMLPagedKVCache;

CMLPagedKVCache* cml_paged_kv_cache_create(int max_blocks, int max_sequences, int num_kv_heads,
                                           int head_dim);

void cml_paged_kv_cache_free(CMLPagedKVCache* cache);

/**
 * Returns block ID >= 0, or -1 if pool exhausted.
 * @param cache (CMLPagedKVCache*)
 * @return (int)
 */
int cml_paged_cache_alloc_block(CMLPagedKVCache* cache);

void cml_paged_cache_free_block(CMLPagedKVCache* cache, int block_id);

/**
 * Returns sequence ID >= 0, or -1 if max sequences reached.
 * @param cache (CMLPagedKVCache*)
 * @return (int)
 */
int cml_paged_cache_init_sequence(CMLPagedKVCache* cache);

void cml_paged_cache_free_sequence(CMLPagedKVCache* cache, int seq_id);

/**
 * Allocates a new block automatically when the current tail block is full.
 * @param cache (CMLPagedKVCache*)
 * @param seq_id (int)
 * @param key (const float*)
 * @param value (const float*)
 * @return (int)
 */
int cml_paged_cache_append(CMLPagedKVCache* cache, int seq_id, const float* key,
                           const float* value);

Tensor* cml_paged_gqa_forward(CMLPagedKVCache* cache, int seq_id, Tensor* Q,
                              const CMLGQAConfig* config);

/**
 * Batched paged attention: Q [batch, seq_len, num_heads*head_dim], seq_ids[b] per row.
 * @param cache (CMLPagedKVCache*)
 * @param seq_ids (const int*)
 * @param Q (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
Tensor* cml_paged_gqa_forward_batch(CMLPagedKVCache* cache, const int* seq_ids, Tensor* Q,
                                    const CMLGQAConfig* config);

#ifdef __cplusplus
}
#endif

#endif
