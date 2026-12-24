#include "nn/paged_attention.h"
#include "tensor/tensor.h"
#include "backend/threadpool.h"
#include "core/logging.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Floats of K (or V) stored per token: num_kv_heads * head_dim.
 * @param cache (const CMLPagedKVCache*)
 * @return (size_t)
 */
static inline size_t token_kv_size(const CMLPagedKVCache* cache) {
    return (size_t)cache->num_kv_heads * cache->head_dim;
}

/**
 * Floats in one block's key (or value) buffer: block_size * token_kv_size.
 * @param cache (const CMLPagedKVCache*)
 * @return (size_t)
 */
static inline size_t block_buf_size(const CMLPagedKVCache* cache) {
    return (size_t)cache->block_size * token_kv_size(cache);
}

/**
 * Create a KV cache of fixed-size blocks with one block table per sequence; NULL on failure.
 * @param max_blocks (int)
 * @param max_sequences (int)
 * @param num_kv_heads (int)
 * @param head_dim (int)
 * @return (CMLPagedKVCache*)
 */
CMLPagedKVCache* cml_paged_kv_cache_create(int max_blocks, int max_sequences, int num_kv_heads,
                                           int head_dim) {
    if (max_blocks <= 0 || max_sequences <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        LOG_ERROR("cml_paged_kv_cache_create: invalid parameters "
                  "(max_blocks=%d, max_sequences=%d, num_kv_heads=%d, head_dim=%d)",
                  max_blocks, max_sequences, num_kv_heads, head_dim);
        return NULL;
    }

    CMLPagedKVCache* cache = (CMLPagedKVCache*)cml_calloc(1, sizeof(CMLPagedKVCache));
    if (!cache) {
        LOG_ERROR("cml_paged_kv_cache_create: allocation failed");
        return NULL;
    }

    cache->max_blocks    = max_blocks;
    cache->max_sequences = max_sequences;
    cache->num_kv_heads  = num_kv_heads;
    cache->head_dim      = head_dim;
    cache->block_size    = CML_PAGE_BLOCK_SIZE;
    cache->blocks        = (CMLPageBlock*)cml_calloc((size_t)max_blocks, sizeof(CMLPageBlock));
    if (!cache->blocks) {
        LOG_ERROR("cml_paged_kv_cache_create: block array allocation failed");
        cml_free(cache);
        return NULL;
    }

    cache->num_blocks = max_blocks;
    size_t buf_floats = block_buf_size(cache);
    for (int i = 0; i < max_blocks; i++) {
        cache->blocks[i].key_data   = (float*)cml_calloc(buf_floats, sizeof(float));
        cache->blocks[i].value_data = (float*)cml_calloc(buf_floats, sizeof(float));
        if (!cache->blocks[i].key_data || !cache->blocks[i].value_data) {
            LOG_ERROR("cml_paged_kv_cache_create: block %d data allocation failed", i);
            cml_paged_kv_cache_free(cache);
            return NULL;
        }
        cache->blocks[i].block_id   = i;
        cache->blocks[i].num_tokens = 0;
        cache->blocks[i].in_use     = false;
    }
    cache->free_list = (int*)cml_malloc((size_t)max_blocks * sizeof(int));
    if (!cache->free_list) {
        LOG_ERROR("cml_paged_kv_cache_create: free list allocation failed");
        cml_paged_kv_cache_free(cache);
        return NULL;
    }
    for (int i = 0; i < max_blocks; i++) {
        cache->free_list[i] = i;
    }
    cache->free_count = max_blocks;
    cache->sequences  = (CMLBlockTable*)cml_calloc((size_t)max_sequences, sizeof(CMLBlockTable));
    if (!cache->sequences) {
        LOG_ERROR("cml_paged_kv_cache_create: sequence table allocation failed");
        cml_paged_kv_cache_free(cache);
        return NULL;
    }
    cache->num_sequences = 0;

    cache->total_allocated = 0;
    cache->total_freed     = 0;

    LOG_DEBUG("cml_paged_kv_cache_create: created cache with %d blocks "
              "(block_size=%d, kv_heads=%d, head_dim=%d)",
              max_blocks, cache->block_size, num_kv_heads, head_dim);

    return cache;
}

/**
 * Free all sequence tables, block buffers and the free list.
 * @param cache (CMLPagedKVCache*)
 * @return (void)
 */
void cml_paged_kv_cache_free(CMLPagedKVCache* cache) {
    if (!cache)
        return;

    if (cache->sequences) {
        for (int i = 0; i < cache->max_sequences; i++) {
            cml_free(cache->sequences[i].block_ids);
        }
        cml_free(cache->sequences);
    }

    if (cache->blocks) {
        for (int i = 0; i < cache->num_blocks; i++) {
            cml_free(cache->blocks[i].key_data);
            cml_free(cache->blocks[i].value_data);
        }
        cml_free(cache->blocks);
    }

    cml_free(cache->free_list);
    cml_free(cache);
}

/**
 * Pop a zeroed block off the free list; returns its block id or -1 if none free.
 * @param cache (CMLPagedKVCache*)
 * @return (int)
 */
int cml_paged_cache_alloc_block(CMLPagedKVCache* cache) {
    if (!cache) {
        LOG_ERROR("cml_paged_cache_alloc_block: NULL cache");
        return -1;
    }
    if (cache->free_count <= 0) {
        LOG_ERROR("cml_paged_cache_alloc_block: no free blocks");
        return -1;
    }

    int block_id      = cache->free_list[--cache->free_count];
    CMLPageBlock* blk = &cache->blocks[block_id];
    blk->in_use       = true;
    blk->num_tokens   = 0;
    memset(blk->key_data, 0, block_buf_size(cache) * sizeof(float));
    memset(blk->value_data, 0, block_buf_size(cache) * sizeof(float));

    cache->total_allocated++;
    return block_id;
}

/**
 * Return a block to the free list, marking it unused.
 * @param cache (CMLPagedKVCache*)
 * @param block_id (int)
 * @return (void)
 */
void cml_paged_cache_free_block(CMLPagedKVCache* cache, int block_id) {
    if (!cache) {
        LOG_ERROR("cml_paged_cache_free_block: NULL cache");
        return;
    }
    if (block_id < 0 || block_id >= cache->num_blocks) {
        LOG_ERROR("cml_paged_cache_free_block: invalid block_id %d", block_id);
        return;
    }
    if (!cache->blocks[block_id].in_use) {
        LOG_WARNING("cml_paged_cache_free_block: block %d already free", block_id);
        return;
    }

    cache->blocks[block_id].in_use     = false;
    cache->blocks[block_id].num_tokens = 0;

    cache->free_list[cache->free_count++] = block_id;
    cache->total_freed++;
}

/**
 * Claim a free sequence slot and give it an empty block table; returns its seq id.
 * @param cache (CMLPagedKVCache*)
 * @return (int)
 */
int cml_paged_cache_init_sequence(CMLPagedKVCache* cache) {
    if (!cache) {
        LOG_ERROR("cml_paged_cache_init_sequence: NULL cache");
        return -1;
    }

    int seq_id = -1;
    for (int i = 0; i < cache->max_sequences; i++) {
        if (cache->sequences[i].block_ids == NULL) {
            seq_id = i;
            break;
        }
    }

    if (seq_id < 0) {
        LOG_ERROR("cml_paged_cache_init_sequence: no free sequence slots "
                  "(max=%d)",
                  cache->max_sequences);
        return -1;
    }

    int initial_capacity = 8;
    CMLBlockTable* bt    = &cache->sequences[seq_id];
    bt->block_ids        = (int*)cml_malloc((size_t)initial_capacity * sizeof(int));
    if (!bt->block_ids) {
        LOG_ERROR("cml_paged_cache_init_sequence: allocation failed");
        return -1;
    }
    bt->num_blocks = 0;
    bt->capacity   = initial_capacity;
    bt->seq_len    = 0;
    cache->num_sequences++;

    LOG_DEBUG("cml_paged_cache_init_sequence: created sequence %d", seq_id);
    return seq_id;
}

/**
 * Release a sequence, returning all its blocks to the free pool.
 * @param cache (CMLPagedKVCache*)
 * @param seq_id (int)
 * @return (void)
 */
void cml_paged_cache_free_sequence(CMLPagedKVCache* cache, int seq_id) {
    if (!cache) {
        LOG_ERROR("cml_paged_cache_free_sequence: NULL cache");
        return;
    }
    if (seq_id < 0 || seq_id >= cache->max_sequences) {
        LOG_ERROR("cml_paged_cache_free_sequence: invalid seq_id %d", seq_id);
        return;
    }

    CMLBlockTable* bt = &cache->sequences[seq_id];
    if (!bt->block_ids) {
        LOG_WARNING("cml_paged_cache_free_sequence: sequence %d not initialised", seq_id);
        return;
    }

    for (int i = 0; i < bt->num_blocks; i++) {
        cml_paged_cache_free_block(cache, bt->block_ids[i]);
    }

    cml_free(bt->block_ids);
    bt->block_ids  = NULL;
    bt->num_blocks = 0;
    bt->capacity   = 0;
    bt->seq_len    = 0;
    cache->num_sequences--;
}

/**
 * Append one token's K/V to a sequence, allocating a new block when the tail fills.
 * @param cache (CMLPagedKVCache*)
 * @param seq_id (int)
 * @param key (const float*)
 * @param value (const float*)
 * @return (int)
 */
int cml_paged_cache_append(CMLPagedKVCache* cache, int seq_id, const float* key,
                           const float* value) {
    if (!cache || !key || !value) {
        LOG_ERROR("cml_paged_cache_append: NULL argument");
        return -1;
    }
    if (seq_id < 0 || seq_id >= cache->max_sequences) {
        LOG_ERROR("cml_paged_cache_append: invalid seq_id %d", seq_id);
        return -1;
    }

    CMLBlockTable* bt = &cache->sequences[seq_id];
    if (!bt->block_ids) {
        LOG_ERROR("cml_paged_cache_append: sequence %d not initialised", seq_id);
        return -1;
    }

    bool need_new_block = (bt->num_blocks == 0);
    if (!need_new_block) {
        int tail_block_id = bt->block_ids[bt->num_blocks - 1];
        if (cache->blocks[tail_block_id].num_tokens >= cache->block_size) {
            need_new_block = true;
        }
    }

    if (need_new_block) {
        int new_bid = cml_paged_cache_alloc_block(cache);
        if (new_bid < 0) {
            LOG_ERROR("cml_paged_cache_append: failed to allocate new block for seq %d", seq_id);
            return -1;
        }

        if (bt->num_blocks >= bt->capacity) {
            int new_cap  = bt->capacity * 2;
            int* new_ids = (int*)cml_realloc(bt->block_ids, (size_t)new_cap * sizeof(int));
            if (!new_ids) {
                LOG_ERROR("cml_paged_cache_append: block table realloc failed");
                cml_paged_cache_free_block(cache, new_bid);
                return -1;
            }
            bt->block_ids = new_ids;
            bt->capacity  = new_cap;
        }

        bt->block_ids[bt->num_blocks++] = new_bid;
    }

    int tail_bid      = bt->block_ids[bt->num_blocks - 1];
    CMLPageBlock* blk = &cache->blocks[tail_bid];
    size_t kv_floats  = token_kv_size(cache);
    size_t offset     = (size_t)blk->num_tokens * kv_floats;

    memcpy(blk->key_data + offset, key, kv_floats * sizeof(float));
    memcpy(blk->value_data + offset, value, kv_floats * sizeof(float));
    blk->num_tokens++;
    bt->seq_len++;

    return 0;
}

typedef struct {
    const CMLPagedKVCache* cache;
    const CMLBlockTable* bt;
    const CMLGQAConfig* cfg;
    const float* q;
    float* out;
    int seq_q;
    float scale;
    _Atomic bool failed;
} PagedJob;

/**
 * Attend from query rows [start, end), counted over head and query position.
 * @param data (void*) - PagedJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void paged_rows_task(void* data, size_t start, size_t end) {
    PagedJob* j            = data;
    const CMLBlockTable* t = j->bt;
    int H = j->cfg->num_heads, G = j->cfg->num_kv_heads, D = j->cfg->head_dim, nk = t->seq_len;
    size_t stride = (size_t)G * D;
    float* scores = cml_malloc((size_t)nk * sizeof(float));
    if (!scores) {
        j->failed = true;
        return;
    }
    for (size_t r = start; r < end; r++) {
        int h = (int)(r / (size_t)j->seq_q), sq = (int)(r % (size_t)j->seq_q), at = 0;
        size_t q_at = ((size_t)sq * H + h) * D, head = (size_t)(h / (H / G)) * D;
        for (int bi = 0; bi < t->num_blocks; bi++) {
            const CMLPageBlock* blk = &j->cache->blocks[t->block_ids[bi]];
            for (int k = 0; k < blk->num_tokens; k++)
                scores[at++] =
                    cml_attn_dot(j->q + q_at, blk->key_data + head + (size_t)k * stride, D) *
                    j->scale;
        }
        for (int sk = nk - j->seq_q + sq + 1; j->cfg->causal && sk < nk; sk++)
            if (sk >= 0)
                scores[sk] = -1e9f;
        cml_softmax_rows_inplace(scores, 1, nk);
        at = 0;
        for (int bi = 0; bi < t->num_blocks; bi++) {
            const CMLPageBlock* blk = &j->cache->blocks[t->block_ids[bi]];
            cml_attn_mix_rows(scores + at, blk->value_data + head, stride, blk->num_tokens, D,
                              j->out + q_at);
            at += blk->num_tokens;
        }
    }
    cml_free(scores);
}

/**
 * Paged GQA attention over one cache sequence, writing one batch row of output.
 * @param cache (CMLPagedKVCache*)
 * @param bt (CMLBlockTable*)
 * @param q_row (const float*)
 * @param out_row (float*)
 * @param seq_q (int)
 * @param config (const CMLGQAConfig*)
 * @return (int)
 */
static int paged_gqa_forward_seq(CMLPagedKVCache* cache, CMLBlockTable* bt, const float* q_row,
                                 float* out_row, int seq_q, const CMLGQAConfig* config) {
    if (bt->seq_len == 0) {
        LOG_ERROR("paged attention: sequence has no cached tokens");
        return -1;
    }
    PagedJob job = {.cache = cache,
                    .bt    = bt,
                    .cfg   = config,
                    .q     = q_row,
                    .out   = out_row,
                    .seq_q = seq_q,
                    .scale = config->scale > 0.0f ? config->scale
                                                  : 1.0f / sqrtf((float)config->head_dim)};
    size_t rows  = (size_t)config->num_heads * seq_q;
    cpu_parallel(paged_rows_task, &job, rows, rows * bt->seq_len * config->head_dim);
    if (job.failed)
        LOG_ERROR("paged attention: scores allocation failed");
    return job.failed ? -1 : 0;
}

/**
 * Run grouped-query attention over each batch row's cached blocks; NULL on failure.
 * @param cache (CMLPagedKVCache*)
 * @param seq_ids (const int*) - one cached sequence per batch row
 * @param Q (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
static Tensor* paged_gqa_forward_impl(CMLPagedKVCache* cache, const int* seq_ids, Tensor* Q,
                                      const CMLGQAConfig* config) {
    if (!cache || !Q || !config) {
        LOG_ERROR("cml_paged_gqa_forward: NULL argument");
        return NULL;
    }

    tensor_ensure_executed(Q);

    if (Q->ndim != 3) {
        LOG_ERROR("cml_paged_gqa_forward: Q must be 3D [batch, seq_len, num_heads*head_dim], "
                  "got ndim=%d",
                  Q->ndim);
        return NULL;
    }

    int num_heads    = config->num_heads;
    int num_kv_heads = config->num_kv_heads;
    int head_dim     = config->head_dim;

    if (num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        LOG_ERROR("cml_paged_gqa_forward: invalid config "
                  "(num_heads=%d, kv_heads=%d, head_dim=%d)",
                  num_heads, num_kv_heads, head_dim);
        return NULL;
    }
    if (num_heads % num_kv_heads != 0) {
        LOG_ERROR("cml_paged_gqa_forward: num_heads (%d) must be divisible by num_kv_heads (%d)",
                  num_heads, num_kv_heads);
        return NULL;
    }
    if (num_kv_heads != cache->num_kv_heads || head_dim != cache->head_dim) {
        LOG_ERROR("cml_paged_gqa_forward: config mismatch with cache "
                  "(config kv_heads=%d vs cache %d, config head_dim=%d vs cache %d)",
                  num_kv_heads, cache->num_kv_heads, head_dim, cache->head_dim);
        return NULL;
    }

    int batch = Q->shape[0];
    int seq_q = Q->shape[1];
    if (Q->shape[2] != num_heads * head_dim) {
        LOG_ERROR("cml_paged_gqa_forward: Q last dim %d != num_heads*head_dim %d", Q->shape[2],
                  num_heads * head_dim);
        return NULL;
    }

    for (int b = 0; b < batch; b++) {
        if (seq_ids[b] < 0 || seq_ids[b] >= cache->max_sequences ||
            !cache->sequences[seq_ids[b]].block_ids) {
            LOG_ERROR("cml_paged_gqa_forward: batch row %d uses invalid or "
                      "uninitialised sequence %d",
                      b, seq_ids[b]);
            return NULL;
        }
    }

    float* q_data = (float*)tensor_data_ptr(Q);
    if (!q_data) {
        LOG_ERROR("cml_paged_gqa_forward: failed to get Q data pointer");
        return NULL;
    }

    size_t row_floats = (size_t)seq_q * num_heads * head_dim;
    float* output     = (float*)cml_calloc((size_t)batch * row_floats, sizeof(float));
    if (!output) {
        LOG_ERROR("cml_paged_gqa_forward: output allocation failed");
        return NULL;
    }

    for (int b = 0; b < batch; b++) {
        CMLBlockTable* bt = &cache->sequences[seq_ids[b]];
        if (paged_gqa_forward_seq(cache, bt, q_data + (size_t)b * row_floats,
                                  output + (size_t)b * row_floats, seq_q, config) != 0) {
            cml_free(output);
            return NULL;
        }
    }

    int out_shape[]      = {batch, seq_q, num_heads * head_dim};
    TensorConfig out_cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_data(output, out_shape, 3, &out_cfg);
    cml_free(output);

    if (!result) {
        LOG_ERROR("cml_paged_gqa_forward: failed to create output tensor");
    }
    return result;
}

/**
 * Paged GQA where each batch row `b` attends to its own cached sequence seq_ids[b].
 * @param cache (CMLPagedKVCache*)
 * @param seq_ids (const int*)
 * @param Q (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
Tensor* cml_paged_gqa_forward_batch(CMLPagedKVCache* cache, const int* seq_ids, Tensor* Q,
                                    const CMLGQAConfig* config) {
    if (!seq_ids) {
        LOG_ERROR("cml_paged_gqa_forward_batch: NULL seq_ids");
        return NULL;
    }
    return paged_gqa_forward_impl(cache, seq_ids, Q, config);
}

/**
 * Paged GQA where every batch row attends to the same cached sequence `seq_id`.
 * @param cache (CMLPagedKVCache*)
 * @param seq_id (int)
 * @param Q (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
Tensor* cml_paged_gqa_forward(CMLPagedKVCache* cache, int seq_id, Tensor* Q,
                              const CMLGQAConfig* config) {
    if (!cache || !Q || !config) {
        LOG_ERROR("cml_paged_gqa_forward: NULL argument");
        return NULL;
    }
    if (seq_id < 0 || seq_id >= cache->max_sequences) {
        LOG_ERROR("cml_paged_gqa_forward: invalid seq_id %d", seq_id);
        return NULL;
    }

    int batch = Q ? Q->ndim == 3 ? Q->shape[0] : 0 : 0;
    int* ids  = (int*)cml_malloc((size_t)(batch > 0 ? batch : 1) * sizeof(int));
    if (!ids)
        return NULL;
    for (int b = 0; b < (batch > 0 ? batch : 1); b++)
        ids[b] = seq_id;
    Tensor* result = paged_gqa_forward_impl(cache, ids, Q, config);
    cml_free(ids);
    return result;
}
