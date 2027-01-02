#include "nn/llm_ops.h"
#include "nn/init.h"
#include "core/threefry.h"
#include "tensor/tensor.h"
#include "tensor/realize.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdio.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include "alloc/cml_allocator.h"
#include "cml.h"
#include "ops/simd_math.h"
#include "ops/simd_utils.h"
#include "ops/uops_internal.h"
#include "tensor/numeric_internal.h"
#include "backend/threadpool.h"

/**
 * Numerically stable row-wise softmax over a [rows, cols] array, in place.
 * @param data (float*)
 * @param rows (int)
 * @param cols (int)
 * @return (void)
 */
void cml_softmax_rows_inplace(float* data, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float* row    = data + (size_t)r * cols;
        float max_val = row[0];
        for (int c = 1; c < cols; c++) {
            if (row[c] > max_val)
                max_val = row[c];
        }
        for (int c = 0; c < cols; c++)
            row[c] -= max_val;
        simd_libm_exp_f32(row, row, (size_t)cols);
        float sum = 0.0f;
        for (int c = 0; c < cols; c++)
            sum += row[c];
        if (sum > 0.0f) {
            float inv = 1.0f / sum;
            for (int c = 0; c < cols; c++) {
                row[c] *= inv;
            }
        }
    }
}

/**
 * Write the softmax of n logits divided by temperature t to out.
 * @param in (const float*)
 * @param n (int)
 * @param t (float) - must be > 0
 * @param out (float*)
 * @return (void)
 */
void cml_softmax_row_temp(const float* in, int n, float t, float* out) {
    float maxl = in[0];
    for (int i = 1; i < n; i++)
        if (in[i] > maxl)
            maxl = in[i];
    for (int i = 0; i < n; i++)
        out[i] = (in[i] - maxl) / t;
    simd_libm_exp_f32(out, out, (size_t)n);
    double denom = 0.0;
    for (int i = 0; i < n; i++)
        denom += out[i];
    float inv = denom > 0.0 ? (float)(1.0 / denom) : 0.0f;
    for (int i = 0; i < n; i++)
        out[i] *= inv;
}

/**
 * Dot product of two attention vectors, summed over eight lanes.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (int)
 * @return (float)
 */
CML_SIMD_CLONES float cml_attn_dot(const float* a, const float* b, int n) {
    enum { LANES = 8 };
    float lane[LANES] = {0}, sum = 0.0f;
    int i = 0;
    for (; i + LANES <= n; i += LANES)
        for (int l = 0; l < LANES; l++)
            lane[l] += a[i + l] * b[i + l];
    for (int l = 0; l < LANES; l++)
        sum += lane[l];
    for (; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

/**
 * Add n weighted value rows to out, in row order.
 * @param w (const float*)
 * @param rows (const float*) - row i starts at rows + i*stride
 * @param stride (size_t)
 * @param n (int)
 * @param dim (int)
 * @param out (float*)
 * @return (void)
 */
CML_SIMD_CLONES void cml_attn_mix_rows(const float* w, const float* rows, size_t stride, int n,
                                       int dim, float* restrict out) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *a = rows + (size_t)i * stride, *b = a + stride, *c = b + stride,
                    *e = c + stride;
        float wa = w[i], wb = w[i + 1], wc = w[i + 2], we = w[i + 3];
        for (int d = 0; d < dim; d++)
            out[d] = (((out[d] + wa * a[d]) + wb * b[d]) + wc * c[d]) + we * e[d];
    }
    for (; i < n; i++)
        for (int d = 0; d < dim; d++)
            out[d] += w[i] * rows[(size_t)i * stride + d];
}

#define HASH_EMPTY (-1)

/**
 * FNV-1a hash of a NUL-terminated string, used for the tokenizer's vocab table.
 * @param str (const char*)
 * @return (unsigned int)
 */
static unsigned int fnv1a_hash(const char* str) {
    unsigned int hash = 2166136261u;
    while (*str) {
        hash ^= (unsigned char)*str++;
        hash *= 16777619u;
    }
    return hash;
}

/**
 * Insert key->value into the open-addressed vocab hash table; -1 if the table is full.
 * @param table (int*)
 * @param table_size (int)
 * @param vocab (char**)
 * @param key (const char*)
 * @param value (int)
 * @return (int)
 */
static int hash_insert(int* table, int table_size, char** vocab, const char* key, int value) {
    unsigned int h = fnv1a_hash(key) % (unsigned int)table_size;
    for (int probe = 0; probe < table_size; probe++) {
        unsigned int idx = (h + (unsigned int)probe) % (unsigned int)table_size;
        if (table[idx] == HASH_EMPTY) {
            table[idx] = value;
            return 0;
        }
        if (table[idx] >= 0 && strcmp(vocab[table[idx]], key) == 0) {
            table[idx] = value;
            return 0;
        }
    }
    return -1;
}

/**
 * Look up a token string in the vocab hash table; returns its id or -1 if absent.
 * @param table (const int*)
 * @param table_size (int)
 * @param vocab (char**)
 * @param key (const char*)
 * @return (int)
 */
static int hash_lookup(const int* table, int table_size, char** vocab, const char* key) {
    unsigned int h = fnv1a_hash(key) % (unsigned int)table_size;
    for (int probe = 0; probe < table_size; probe++) {
        unsigned int idx = (h + (unsigned int)probe) % (unsigned int)table_size;
        if (table[idx] == HASH_EMPTY) {
            return -1;
        }
        if (table[idx] >= 0 && strcmp(vocab[table[idx]], key) == 0) {
            return table[idx];
        }
    }
    return -1;
}

/**
 * Allocate a contiguous KV cache sized [max_seq_len, num_kv_heads, head_dim].
 * @param max_seq_len (int)
 * @param num_kv_heads (int)
 * @param head_dim (int)
 * @return (CMLKVCache*)
 */
CMLKVCache* cml_kv_cache_create(int max_seq_len, int num_kv_heads, int head_dim) {
    if (max_seq_len <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
        LOG_ERROR("cml_kv_cache_create: invalid parameters (max_seq=%d, kv_heads=%d, head_dim=%d)",
                  max_seq_len, num_kv_heads, head_dim);
        return NULL;
    }

    CMLKVCache* cache = (CMLKVCache*)cml_calloc(1, sizeof(CMLKVCache));
    if (!cache) {
        LOG_ERROR("cml_kv_cache_create: allocation failed");
        return NULL;
    }

    cache->max_seq_len  = max_seq_len;
    cache->num_kv_heads = num_kv_heads;
    cache->head_dim     = head_dim;
    cache->current_len  = 0;

    int shape[]      = {max_seq_len, num_kv_heads, head_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    cache->key_cache   = tensor_zeros(shape, 3, &cfg);
    cache->value_cache = tensor_zeros(shape, 3, &cfg);

    if (!cache->key_cache || !cache->value_cache || tensor_realize(cache->key_cache) != 0 ||
        tensor_realize(cache->value_cache) != 0) {
        LOG_ERROR("cml_kv_cache_create: failed to allocate cache tensors");
        if (cache->key_cache)
            tensor_free(cache->key_cache);
        if (cache->value_cache)
            tensor_free(cache->value_cache);
        cml_free(cache);
        return NULL;
    }
    return cache;
}

/**
 * Free the key and value cache tensors and the cache struct.
 * @param cache (CMLKVCache*)
 * @return (void)
 */
void cml_kv_cache_free(CMLKVCache* cache) {
    if (!cache)
        return;
    if (cache->key_cache)
        tensor_free(cache->key_cache);
    if (cache->value_cache)
        tensor_free(cache->value_cache);
    cml_free(cache);
}

/**
 * Append new K/V rows at the current position; returns the new length or -1 on overflow.
 * @param cache (CMLKVCache*)
 * @param new_key (Tensor*)
 * @param new_value (Tensor*)
 * @return (int)
 */
int cml_kv_cache_append(CMLKVCache* cache, Tensor* new_key, Tensor* new_value) {
    if (!cache || !new_key || !new_value) {
        LOG_ERROR("cml_kv_cache_append: NULL argument");
        return -1;
    }

    tensor_ensure_executed(new_key);
    tensor_ensure_executed(new_value);

    float* k_cache_data = (float*)tensor_data_ptr(cache->key_cache);
    float* v_cache_data = (float*)tensor_data_ptr(cache->value_cache);
    float* k_new_data   = (float*)tensor_data_ptr(new_key);
    float* v_new_data   = (float*)tensor_data_ptr(new_value);

    if (!k_cache_data || !v_cache_data || !k_new_data || !v_new_data) {
        LOG_ERROR("cml_kv_cache_append: failed to get data pointers");
        return -1;
    }

    size_t row_size = (size_t)cache->num_kv_heads * cache->head_dim;
    if (new_key->numel == 0 || new_key->numel % row_size != 0 ||
        new_value->numel != new_key->numel ||
        new_key->numel / row_size > (size_t)cache->max_seq_len) {
        LOG_ERROR("cml_kv_cache_append: K/V shape does not match cache row size");
        return -1;
    }
    int append_len = (int)(new_key->numel / row_size);

    if (cache->window > 0) {
        int cap  = cache->num_sink + cache->window;
        int drop = cache->current_len + append_len - cap;
        if (drop > cache->current_len - cache->num_sink)
            drop = cache->current_len - cache->num_sink;
        if (drop > 0) {
            size_t keep_rows = (size_t)(cache->current_len - cache->num_sink - drop);
            float* kbase     = k_cache_data + (size_t)cache->num_sink * row_size;
            float* vbase     = v_cache_data + (size_t)cache->num_sink * row_size;
            size_t src_off   = (size_t)drop * row_size;
            memmove(kbase, kbase + src_off, keep_rows * row_size * sizeof(float));
            memmove(vbase, vbase + src_off, keep_rows * row_size * sizeof(float));
            cache->current_len -= drop;
        }
    }

    if (cache->current_len + append_len > cache->max_seq_len) {
        LOG_ERROR("cml_kv_cache_append: cache overflow (%d + %d > %d)", cache->current_len,
                  append_len, cache->max_seq_len);
        return -1;
    }

    size_t offset     = (size_t)cache->current_len * row_size;
    size_t copy_bytes = (size_t)append_len * row_size * sizeof(float);

    memcpy(k_cache_data + offset, k_new_data, copy_bytes);
    memcpy(v_cache_data + offset, v_new_data, copy_bytes);

    cache->current_len += append_len;
    return cache->current_len;
}

void cml_kv_cache_set_window(CMLKVCache* cache, int window, int num_sink) {
    if (!cache)
        return;
    if (window <= 0) {
        cache->window   = 0;
        cache->num_sink = 0;
        return;
    }
    if (num_sink < 0)
        num_sink = 0;
    if (num_sink + window > cache->max_seq_len) {
        LOG_ERROR("cml_kv_cache_set_window: sink+window %d exceeds max_seq_len %d",
                  num_sink + window, cache->max_seq_len);
        return;
    }
    cache->window   = window;
    cache->num_sink = num_sink;
}

/**
 * Reset the cache to empty by zeroing its length (buffers are not cleared).
 * @param cache (CMLKVCache*)
 * @return (void)
 */
void cml_kv_cache_reset(CMLKVCache* cache) {
    if (!cache)
        return;
    cache->current_len = 0;
}

/**
 * View the populated keys as a [current_len, num_kv_heads, head_dim] tensor.
 * @param cache (CMLKVCache*)
 * @return (Tensor*)
 */
Tensor* cml_kv_cache_get_keys(CMLKVCache* cache) {
    if (!cache || cache->current_len == 0)
        return NULL;

    float* k_data = (float*)tensor_data_ptr(cache->key_cache);
    if (!k_data)
        return NULL;

    int shape[]      = {cache->current_len, cache->num_kv_heads, cache->head_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    return tensor_from_data(k_data, shape, 3, &cfg);
}

/**
 * View the populated values as a [current_len, num_kv_heads, head_dim] tensor.
 * @param cache (CMLKVCache*)
 * @return (Tensor*)
 */
Tensor* cml_kv_cache_get_values(CMLKVCache* cache) {
    if (!cache || cache->current_len == 0)
        return NULL;

    float* v_data = (float*)tensor_data_ptr(cache->value_cache);
    if (!v_data)
        return NULL;

    int shape[]      = {cache->current_len, cache->num_kv_heads, cache->head_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    return tensor_from_data(v_data, shape, 3, &cfg);
}

/**
 * Whether an attention mask is absent, or 2-D [q, kv] / 3-D [batch, q, kv] and large enough.
 * @param mask (Tensor*)
 * @param batch (int)
 * @param seq_q (int)
 * @param kv_len (int)
 * @return (bool)
 */
static bool gqa_mask_fits(Tensor* mask, int batch, int seq_q, int kv_len) {
    if (!mask)
        return true;
    int nd = mask->ndim;
    if ((nd != 2 && nd != 3) || (nd == 3 && mask->shape[0] < batch) ||
        mask->shape[nd - 2] < seq_q || mask->shape[nd - 1] < kv_len) {
        LOG_ERROR("cml_gqa_forward: mask must be [>=%d,>=%d] or [>=%d,>=%d,>=%d]", seq_q, kv_len,
                  batch, seq_q, kv_len);
        return false;
    }
    if (tensor_ensure_executed(mask) != 0 || !tensor_data_ptr(mask)) {
        LOG_ERROR("cml_gqa_forward: failed to read the mask");
        return false;
    }
    return true;
}

/**
 * Differentiable grouped-query attention built from tensor ops; same result as gqa_attend.
 * @param Q (Tensor*) [batch, seq_q, heads*dim]
 * @param K (Tensor*) [batch, kv_len, kv_heads*dim]
 * @param V (Tensor*) [batch, kv_len, kv_heads*dim]
 * @param cfg (const CMLGQAConfig*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
static Tensor* gqa_lazy(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* cfg, Tensor* mask) {
    int B = Q->shape[0], nq = Q->shape[1], nk = K->shape[1], H = cfg->num_heads;
    int G = cfg->num_kv_heads, D = cfg->head_dim, q_off = nk > nq ? nk - nq : 0;
    if (!gqa_mask_fits(mask, B, nq, nk))
        return NULL;
    int mb = mask && mask->ndim == 3 ? B : 1, bias_shape[4] = {mb, H, nq, nk};
    double* bias  = cml_malloc((size_t)mb * H * nq * nk * sizeof(double));
    float* slopes = cml_calloc((size_t)H, sizeof(float));
    if (!bias || !slopes) {
        cml_free(bias);
        cml_free(slopes);
        return NULL;
    }
    if (cfg->use_alibi)
        cml_alibi_slopes(H, slopes);
    size_t at = 0;
    for (int b = 0; b < mb; b++)
        for (int h = 0; h < H; h++)
            for (int i = 0; i < nq; i++)
                for (int j = 0; j < nk; j++) {
                    int dist    = i + q_off - j;
                    bool hidden = (cfg->causal && dist < 0) ||
                                  (cfg->window_size > 0 && j >= cfg->num_sink_tokens &&
                                   abs(dist) >= cfg->window_size);
                    if (mask && !hidden) {
                        int cols = mask->shape[mask->ndim - 1], rows = mask->shape[mask->ndim - 2];
                        hidden = num_at(mask, ((size_t)b * rows + i) * cols + j) == 0.0;
                    }
                    bias[at++] = hidden ? -1e9 : -(double)slopes[h] * dist;
                }
    Tensor* add = num_const(bias, bias_shape, 4, Q);
    cml_free(bias);
    cml_free(slopes);

    float scale        = cfg->scale > 0.0f ? cfg->scale : 1.0f / sqrtf((float)D);
    PermuteParams swap = {(int[]){0, 2, 1, 3}, 4};
    Tensor* heads[3]   = {Q, K, V};
    for (int i = 0; i < 3; i++) {
        int n = i ? G : H, len = i ? nk : nq;
        Tensor* t = uop_permute(uop_reshape_to(heads[i], (int[]){B, len, n, D}, 4), &swap);
        if (i && H > G && t)
            t = uop_repeat_interleave(t, H / G, 1);
        heads[i] = t;
        if (!t)
            return NULL;
    }
    Tensor* scores = uop_matmul(heads[0], cml_transpose(heads[1], 2, 3));
    scores         = uop_add(num_scale(scores, scale), add);
    Tensor* out    = scores ? uop_matmul(uop_softmax(scores, 3), heads[2]) : NULL;
    return out ? uop_reshape_to(uop_permute(out, &swap), (int[]){B, nq, H * D}, 3) : NULL;
}

/**
 * Whether attention over Q, K, V has to be recorded for a backward pass.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @return (bool)
 */
static bool gqa_wants_grad(Tensor* Q, Tensor* K, Tensor* V) {
    return num_wants_grad(Q) || num_wants_grad(K) || num_wants_grad(V);
}

typedef struct {
    const float *q, *k, *v, *alibi, *mask;
    size_t mask_rs, mask_bs;
    const CMLGQAConfig* cfg;
    int seq_q, kv_len, tile_q, tile_kv;
    float scale;
    float* out;
    _Atomic bool failed;
} GqaJob;

/**
 * Attend from query rows [start, end), counted over batch, head and query position.
 * @param data (void*) - GqaJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void gqa_rows_task(void* data, size_t start, size_t end) {
    GqaJob* j               = data;
    const CMLGQAConfig* cfg = j->cfg;
    int H = cfg->num_heads, G = cfg->num_kv_heads, D = cfg->head_dim, nq = j->seq_q, nk = j->kv_len;
    size_t stride = (size_t)G * D;
    int q_off     = nk > nq ? nk - nq : 0;
    int sink      = cfg->num_sink_tokens > 0 ? cfg->num_sink_tokens : 0;
    float* scores = cml_malloc((size_t)nk * sizeof(float));
    if (!scores) {
        j->failed = true;
        return;
    }
    for (size_t r = start; r < end; r++) {
        size_t b = r / ((size_t)H * nq);
        int h = (int)(r / (size_t)nq % (size_t)H), sq = (int)(r % (size_t)nq);
        size_t kv_at   = b * nk * stride + (size_t)(h / (H / G)) * D;
        size_t q_at    = ((b * nq + sq) * H + h) * D;
        const float* k = j->k + kv_at;
        int last       = sq + q_off;
        int seen       = cfg->causal && last < nk ? last + 1 : nk;
        for (int sk = 0; sk < seen; sk++) {
            float s = cml_attn_dot(j->q + q_at, k + (size_t)sk * stride, D) * j->scale;
            if (j->alibi)
                s += -j->alibi[h] * (float)(last - sk);
            scores[sk] = s;
        }
        for (int sk = sink; cfg->window_size > 0 && sk < seen; sk++)
            if (abs(last - sk) >= cfg->window_size)
                scores[sk] = -1e9f;
        const float* mask = j->mask ? j->mask + b * j->mask_bs + sq * j->mask_rs : NULL;
        for (int sk = 0; mask && sk < seen; sk++)
            if (mask[sk] == 0.0f)
                scores[sk] = -1e9f;
        cml_softmax_rows_inplace(scores, 1, seen);
        cml_attn_mix_rows(scores, j->v + kv_at, stride, seen, D, j->out + q_at);
    }
    cml_free(scores);
}

/**
 * Run an attention task over a zeroed output and return it as a [batch, seq_q, heads*dim] tensor.
 * @param job (GqaJob*) - operands, cfg, lengths and task options; the rest is filled in here
 * @param task (TaskFunc)
 * @param batch (int)
 * @param items (size_t) - length of the range the task splits
 * @return (Tensor*) - NULL when out of memory
 */
static Tensor* gqa_run(GqaJob* job, TaskFunc task, int batch, size_t items) {
    const CMLGQAConfig* cfg = job->cfg;
    int H = cfg->num_heads, D = cfg->head_dim;
    size_t cells   = (size_t)batch * job->seq_q * H * D;
    float* output  = cml_calloc(cells, sizeof(float));
    float* alibi   = cfg->use_alibi ? cml_malloc((size_t)H * sizeof(float)) : NULL;
    Tensor* result = NULL;
    if (output && (alibi || !cfg->use_alibi)) {
        cml_alibi_slopes(H, alibi);
        job->alibi = alibi;
        job->out   = output;
        job->scale = cfg->scale > 0.0f ? cfg->scale : 1.0f / sqrtf((float)D);
        cpu_parallel(task, job, items, cells * job->kv_len);
        TensorConfig out_cfg = {
            .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
        if (!job->failed)
            result = tensor_from_data(output, (int[]){batch, job->seq_q, H * D}, 3, &out_cfg);
    }
    cml_free(alibi);
    cml_free(output);
    if (!result)
        LOG_ERROR("cml_gqa_forward: failed to create output tensor");
    return result;
}

/**
 * Compute grouped-query attention over raw buffers, returning a [batch, seq_q, heads*dim] tensor.
 * @param q_data (const float*) - [batch, seq_q, heads*dim]
 * @param k_data (const float*) - [batch, kv_len, kv_heads*dim]
 * @param v_data (const float*) - same layout as k_data
 * @param batch (int)
 * @param seq_q (int)
 * @param kv_len (int)
 * @param config (const CMLGQAConfig*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
static Tensor* gqa_attend(const float* q_data, const float* k_data, const float* v_data, int batch,
                          int seq_q, int kv_len, const CMLGQAConfig* config, Tensor* mask) {
    if (!gqa_mask_fits(mask, batch, seq_q, kv_len))
        return NULL;
    GqaJob job = {
        .q = q_data, .k = k_data, .v = v_data, .cfg = config, .seq_q = seq_q, .kv_len = kv_len};
    if (mask) {
        job.mask    = (const float*)tensor_data_ptr(mask);
        job.mask_rs = (size_t)mask->shape[mask->ndim - 1];
        job.mask_bs = mask->ndim == 3 ? (size_t)mask->shape[1] * job.mask_rs : 0;
    }
    return gqa_run(&job, gqa_rows_task, batch, (size_t)batch * config->num_heads * seq_q);
}

/**
 * True when the GQA head configuration is usable (positive sizes, heads divisible by kv heads).
 * @param config (const CMLGQAConfig*)
 * @return (bool)
 */
static bool gqa_config_valid(const CMLGQAConfig* config) {
    if (config->num_heads <= 0 || config->num_kv_heads <= 0 || config->head_dim <= 0 ||
        config->num_heads % config->num_kv_heads != 0) {
        LOG_ERROR("cml_gqa_forward: invalid config (num_heads=%d, kv_heads=%d, head_dim=%d)",
                  config->num_heads, config->num_kv_heads, config->head_dim);
        return false;
    }
    return true;
}

/**
 * Compute grouped-query attention with causal, window and external masks; NULL on bad shapes.
 * @param Q (Tensor*) - [batch, seq, heads*dim]
 * @param K (Tensor*) - [batch, kv_len, kv_heads*dim]
 * @param V (Tensor*) - same shape as K
 * @param config (const CMLGQAConfig*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_gqa_forward(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* config, Tensor* mask) {
    if (!Q || !K || !V || !config) {
        LOG_ERROR("cml_gqa_forward: NULL argument");
        return NULL;
    }

    tensor_ensure_executed(Q);
    tensor_ensure_executed(K);
    tensor_ensure_executed(V);

    if (Q->ndim != 3 || K->ndim != 3 || V->ndim != 3) {
        LOG_ERROR("cml_gqa_forward: expected 3D tensors [batch, seq, dim]");
        return NULL;
    }
    if (!gqa_config_valid(config))
        return NULL;

    int num_heads    = config->num_heads;
    int num_kv_heads = config->num_kv_heads;
    int head_dim     = config->head_dim;
    int batch        = Q->shape[0];
    int kv_len       = K->shape[1];

    if (Q->shape[2] != num_heads * head_dim || K->shape[2] != num_kv_heads * head_dim ||
        V->shape[2] != num_kv_heads * head_dim || K->shape[0] != batch || V->shape[0] != batch ||
        V->shape[1] != kv_len) {
        LOG_ERROR("cml_gqa_forward: Q/K/V shapes do not match config");
        return NULL;
    }
    if (gqa_wants_grad(Q, K, V))
        return gqa_lazy(Q, K, V, config, mask);

    float* q_data = (float*)tensor_data_ptr(Q);
    float* k_data = (float*)tensor_data_ptr(K);
    float* v_data = (float*)tensor_data_ptr(V);
    if (!q_data || !k_data || !v_data) {
        LOG_ERROR("cml_gqa_forward: failed to get data pointers");
        return NULL;
    }
    return gqa_attend(q_data, k_data, v_data, batch, Q->shape[1], kv_len, config, mask);
}

/**
 * Default FlashAttention tiling config (64x64 tiles, enabled).
 * @return (CMLFlashAttentionConfig)
 */
CMLFlashAttentionConfig cml_flash_attention_default_config(void) {
    CMLFlashAttentionConfig cfg = {.tile_size_q = 64, .tile_size_kv = 64, .enabled = true};
    return cfg;
}

/**
 * Fold one key/value tile into a query tile's running softmax state.
 * @param row_max (float*)
 * @param row_sum (float*)
 * @param acc (float*)
 * @param scores (float*)
 * @param q_head (const float*)
 * @param q_stride (int)
 * @param tq_len (int)
 * @param q_pos0 (int) - global position, used for masking
 * @param k_head (const float*)
 * @param v_head (const float*)
 * @param kv_stride (int)
 * @param tkv_len (int)
 * @param kv_pos0 (int) - global position, used for masking
 * @param head_dim (int)
 * @param scale (float)
 * @param causal (bool)
 * @param window_size (int)
 * @param num_sink (int)
 * @param alibi_slope (float)
 * @return (void)
 */
void cml_flash_attention_fold_tile(float* row_max, float* row_sum, float* acc, float* scores,
                                   const float* q_head, int q_stride, int tq_len, int q_pos0,
                                   const float* k_head, const float* v_head, int kv_stride,
                                   int tkv_len, int kv_pos0, int head_dim, float scale, bool causal,
                                   int window_size, int num_sink, float alibi_slope) {
    for (int qi = 0; qi < tq_len; qi++) {
        int sq            = q_pos0 + qi;
        const float* qrow = q_head + (size_t)qi * q_stride;
        for (int ki = 0; ki < tkv_len; ki++) {
            int sk            = kv_pos0 + ki;
            const float* krow = k_head + (size_t)ki * kv_stride;
            float s           = cml_attn_dot(qrow, krow, head_dim) * scale;
            if (alibi_slope != 0.0f)
                s += -alibi_slope * (float)(sq - sk);
            if (causal && sk > sq)
                s = -1e30f;
            if (window_size > 0 && sk >= num_sink) {
                int dist = sq - sk;
                if (dist < 0)
                    dist = -dist;
                if (dist >= window_size)
                    s = -1e30f;
            }
            scores[qi * tkv_len + ki] = s;
        }
    }

    for (int qi = 0; qi < tq_len; qi++) {
        float tile_max = -1e30f;
        for (int ki = 0; ki < tkv_len; ki++) {
            float s = scores[qi * tkv_len + ki];
            if (s > tile_max)
                tile_max = s;
        }

        float old_max = row_max[qi];
        float new_max = (tile_max > old_max) ? tile_max : old_max;
        float rescale = expf(old_max - new_max);
        row_sum[qi] *= rescale;
        float* arow = acc + (size_t)qi * head_dim;
        for (int d = 0; d < head_dim; d++)
            arow[d] *= rescale;

        float* p       = scores + (size_t)qi * tkv_len;
        float tile_sum = 0.0f;
        for (int ki = 0; ki < tkv_len; ki++)
            p[ki] -= new_max;
        simd_libm_exp_f32(p, p, (size_t)tkv_len);
        for (int ki = 0; ki < tkv_len; ki++)
            tile_sum += p[ki];
        cml_attn_mix_rows(p, v_head, (size_t)kv_stride, tkv_len, head_dim, arow);
        row_sum[qi] += tile_sum;
        row_max[qi] = new_max;
    }
}

/**
 * Write one ALiBi slope per attention head to out.
 * @param num_heads (int)
 * @param out (float*)
 * @return (void)
 */
void cml_alibi_slopes(int num_heads, float* out) {
    if (num_heads <= 0 || !out)
        return;
    int closest = 1;
    while (closest * 2 <= num_heads)
        closest *= 2;
    float base = powf(2.0f, -8.0f / (float)closest);
    for (int i = 0; i < closest; i++)
        out[i] = powf(base, (float)(i + 1));
    float extra = powf(2.0f, -8.0f / (float)(2 * closest));
    for (int i = 0, idx = closest; idx < num_heads; i++, idx++)
        out[idx] = powf(extra, (float)(2 * i + 1));
}

/**
 * Attend from query tiles [start, end), counted over batch, head and tile.
 * @param data (void*) - GqaJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void gqa_flash_task(void* data, size_t start, size_t end) {
    GqaJob* j               = data;
    const CMLGQAConfig* cfg = j->cfg;
    int H = cfg->num_heads, G = cfg->num_kv_heads, D = cfg->head_dim, nq = j->seq_q, nk = j->kv_len;
    size_t tiles = ((size_t)nq + j->tile_q - 1) / j->tile_q, tq = (size_t)j->tile_q;
    int q_off      = nk > nq ? nk - nq : 0;
    float* row_max = cml_malloc((tq * (2 + (size_t)j->tile_kv + D)) * sizeof(float));
    if (!row_max) {
        j->failed = true;
        return;
    }
    float *row_sum = row_max + tq, *scores = row_sum + tq, *acc = scores + tq * j->tile_kv;
    for (size_t t = start; t < end; t++) {
        size_t b = t / (tiles * H);
        int h = (int)(t / tiles % (size_t)H), q0 = (int)(t % tiles) * j->tile_q;
        int tq_len   = nq - q0 < j->tile_q ? nq - q0 : j->tile_q;
        size_t kv_at = (b * nk * G + (size_t)(h / (H / G))) * D;
        size_t q_at  = ((b * nq + q0) * H + h) * D;
        for (int i = 0; i < tq_len; i++) {
            row_max[i] = -1e30f;
            row_sum[i] = 0.0f;
        }
        memset(acc, 0, (size_t)tq_len * D * sizeof(float));
        for (int k0 = 0; k0 < nk; k0 += j->tile_kv) {
            size_t at = kv_at + (size_t)k0 * G * D;
            cml_flash_attention_fold_tile(
                row_max, row_sum, acc, scores, j->q + q_at, H * D, tq_len, q0 + q_off, j->k + at,
                j->v + at, G * D, nk - k0 < j->tile_kv ? nk - k0 : j->tile_kv, k0, D, j->scale,
                cfg->causal, cfg->window_size, cfg->num_sink_tokens, j->alibi ? j->alibi[h] : 0.0f);
        }
        for (int qi = 0; qi < tq_len; qi++) {
            float inv_sum = (row_sum[qi] > 0.0f) ? 1.0f / row_sum[qi] : 0.0f;
            for (int d = 0; d < D; d++)
                j->out[q_at + (size_t)qi * H * D + d] = acc[qi * D + d] * inv_sum;
        }
    }
    cml_free(row_max);
}

/**
 * Compute grouped-query attention tile by tile, returning a [batch, seq_q, heads*dim] tensor.
 * @param q_data (const float*) - [batch, seq_q, heads*dim]
 * @param k_data (const float*) - [batch, kv_len, kv_heads*dim]
 * @param v_data (const float*) - same layout as k_data
 * @param batch (int)
 * @param seq_q (int)
 * @param kv_len (int)
 * @param config (const CMLGQAConfig*)
 * @param flash_config (const CMLFlashAttentionConfig*)
 * @return (Tensor*)
 */
static Tensor* gqa_flash_attend(const float* q_data, const float* k_data, const float* v_data,
                                int batch, int seq_q, int kv_len, const CMLGQAConfig* config,
                                const CMLFlashAttentionConfig* flash_config) {
    int tile_q   = flash_config->tile_size_q > 0 ? flash_config->tile_size_q : 64;
    GqaJob job   = {.q       = q_data,
                    .k       = k_data,
                    .v       = v_data,
                    .cfg     = config,
                    .seq_q   = seq_q,
                    .kv_len  = kv_len,
                    .tile_q  = tile_q,
                    .tile_kv = flash_config->tile_size_kv > 0 ? flash_config->tile_size_kv : 64};
    size_t tiles = ((size_t)seq_q + tile_q - 1) / tile_q;
    return gqa_run(&job, gqa_flash_task, batch, (size_t)batch * config->num_heads * tiles);
}

/**
 * Compute grouped-query attention in tiles without storing the full score matrix; NULL on error.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @param flash_config (const CMLFlashAttentionConfig*)
 * @return (Tensor*)
 */
Tensor* cml_gqa_flash_forward(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* config,
                              const CMLFlashAttentionConfig* flash_config) {
    if (!Q || !K || !V || !config || !flash_config) {
        LOG_ERROR("cml_gqa_flash_forward: NULL argument");
        return NULL;
    }

    tensor_ensure_executed(Q);
    tensor_ensure_executed(K);
    tensor_ensure_executed(V);

    if (Q->ndim != 3 || K->ndim != 3 || V->ndim != 3) {
        LOG_ERROR("cml_gqa_flash_forward: expected 3D tensors");
        return NULL;
    }
    if (!gqa_config_valid(config))
        return NULL;

    int batch  = Q->shape[0];
    int kv_len = K->shape[1];
    if (Q->shape[2] != config->num_heads * config->head_dim ||
        K->shape[2] != config->num_kv_heads * config->head_dim ||
        V->shape[2] != config->num_kv_heads * config->head_dim || K->shape[0] != batch ||
        V->shape[0] != batch || V->shape[1] != kv_len) {
        LOG_ERROR("cml_gqa_flash_forward: Q/K/V shapes do not match config");
        return NULL;
    }
    if (gqa_wants_grad(Q, K, V))
        return gqa_lazy(Q, K, V, config, NULL);

    float* q_data = (float*)tensor_data_ptr(Q);
    float* k_data = (float*)tensor_data_ptr(K);
    float* v_data = (float*)tensor_data_ptr(V);
    if (!q_data || !k_data || !v_data) {
        LOG_ERROR("cml_gqa_flash_forward: failed to get data pointers");
        return NULL;
    }
    return gqa_flash_attend(q_data, k_data, v_data, batch, Q->shape[1], kv_len, config,
                            flash_config);
}

/**
 * Append K and V to the cache and return its buffers; false on a mismatch or overflow.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param kv_cache (CMLKVCache*)
 * @param config (const CMLGQAConfig*)
 * @param q_out (const float**)
 * @param k_out (const float**)
 * @param v_out (const float**)
 * @return (bool)
 */
static bool gqa_cache_step(Tensor* Q, Tensor* K, Tensor* V, CMLKVCache* kv_cache,
                           const CMLGQAConfig* config, const float** q_out, const float** k_out,
                           const float** v_out) {
    if (!Q || !K || !V || !kv_cache || !config) {
        LOG_ERROR("cml_gqa_forward_cached: NULL argument");
        return false;
    }
    if (!gqa_config_valid(config))
        return false;
    tensor_ensure_executed(Q);
    if (Q->ndim != 3 || Q->shape[0] != 1 || Q->shape[2] != config->num_heads * config->head_dim ||
        config->num_kv_heads != kv_cache->num_kv_heads || config->head_dim != kv_cache->head_dim) {
        LOG_ERROR("cml_gqa_forward_cached: Q/config do not match the cache layout");
        return false;
    }
    if (cml_kv_cache_append(kv_cache, K, V) < 0)
        return false;
    *q_out = (const float*)tensor_data_ptr(Q);
    *k_out = (const float*)tensor_data_ptr(kv_cache->key_cache);
    *v_out = (const float*)tensor_data_ptr(kv_cache->value_cache);
    if (!*q_out || !*k_out || !*v_out) {
        LOG_ERROR("cml_gqa_forward_cached: failed to get data pointers");
        return false;
    }
    return true;
}

/**
 * Append K and V to the cache, then attend from Q over all cached rows; NULL on failure.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param kv_cache (CMLKVCache*)
 * @param config (const CMLGQAConfig*)
 * @return (Tensor*)
 */
Tensor* cml_gqa_forward_cached(Tensor* Q, Tensor* K, Tensor* V, CMLKVCache* kv_cache,
                               const CMLGQAConfig* config) {
    const float *q, *k, *v;
    if (!gqa_cache_step(Q, K, V, kv_cache, config, &q, &k, &v))
        return NULL;
    return gqa_attend(q, k, v, 1, Q->shape[1], kv_cache->current_len, config, NULL);
}

/**
 * Append K and V to the cache, then attend from Q over cached rows in tiles; NULL on failure.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param kv_cache (CMLKVCache*)
 * @param config (const CMLGQAConfig*)
 * @param flash_config (const CMLFlashAttentionConfig*)
 * @return (Tensor*)
 */
Tensor* cml_gqa_flash_forward_cached(Tensor* Q, Tensor* K, Tensor* V, CMLKVCache* kv_cache,
                                     const CMLGQAConfig* config,
                                     const CMLFlashAttentionConfig* flash_config) {
    const float *q, *k, *v;
    if (!flash_config || !gqa_cache_step(Q, K, V, kv_cache, config, &q, &k, &v))
        return NULL;
    return gqa_flash_attend(q, k, v, 1, Q->shape[1], kv_cache->current_len, config, flash_config);
}

/**
 * cos/sin of every (position, pair) rotation angle, row-major [seq_len, half_dim].
 * @param config (const CMLRoPEConfig*)
 * @param start_pos (int)
 * @param seq_len (int)
 * @param half_dim (int)
 * @param sin_out (float**) points into the returned buffer
 * @return (float*) cos table to cml_free, or NULL
 */
static float* rope_table(const CMLRoPEConfig* config, int start_pos, int seq_len, int half_dim,
                         float** sin_out) {
    size_t n   = (size_t)seq_len * half_dim;
    float* cos = cml_malloc((2 * n + 1) * sizeof(float));
    if (!cos)
        return NULL;
    int dim         = config->dim;
    float base      = config->base > 0.0f ? config->base : 10000.0f;
    float pos_scale = 1.0f, factor = config->scaling_factor;
    if (factor > 1.0f) {
        if (config->scaling == CML_ROPE_SCALING_LINEAR)
            pos_scale = 1.0f / factor;
        else if (config->scaling == CML_ROPE_SCALING_NTK && dim > 2)
            base *= powf(factor, (float)dim / (float)(dim - 2));
    }
    *sin_out = cos + n;
    for (int i = 0; i < half_dim; i++) {
        float freq = 1.0f / powf(base, (float)(2 * i) / (float)dim);
        for (int s = 0; s < seq_len; s++) {
            float theta                          = (float)(start_pos + s) * pos_scale * freq;
            cos[(size_t)s * half_dim + i]        = cosf(theta);
            (*sin_out)[(size_t)s * half_dim + i] = sinf(theta);
        }
    }
    return cos;
}

/**
 * Differentiable rotary embedding: x * cos + pair_swap(x) * (-sin, +sin).
 * @param x (Tensor*) [..., seq, D], or [batch, seq, heads, D] at rank 4
 * @param cos (const float*) [seq_len, half_dim]
 * @param sin (const float*) [seq_len, half_dim]
 * @param half_dim (int)
 * @return (Tensor*) a new tensor; x is left unchanged
 */
static Tensor* rope_lazy(Tensor* x, const float* cos, const float* sin, int half_dim) {
    int last = x->ndim - 1, D = x->shape[last], seq_len = x->shape[x->ndim == 2 ? 0 : 1];
    int shape[3] = {seq_len, x->ndim == 4 ? 1 : D, D}, rank = x->ndim == 4 ? 3 : 2;
    double* c = cml_calloc(2 * (size_t)seq_len * D + 1, sizeof(double));
    int* swap = cml_malloc((size_t)D * sizeof(int));
    if (!c || !swap) {
        cml_free(c);
        cml_free(swap);
        return NULL;
    }
    double* s = c + (size_t)seq_len * D;
    for (int d = 0; d < D; d++)
        swap[d] = d < 2 * half_dim ? d ^ 1 : d;
    for (int p = 0; p < seq_len; p++)
        for (int d = 0; d < D; d++) {
            size_t at = (size_t)p * D + d, src = (size_t)p * half_dim + d / 2;
            c[at] = d < 2 * half_dim ? cos[src] : 1.0;
            s[at] = d < 2 * half_dim ? (d & 1 ? sin[src] : -sin[src]) : 0.0;
        }
    Tensor* swapped = uop_index_select(x, last, swap, D);
    Tensor* direct  = uop_mul(x, num_const(c, shape, rank, x));
    Tensor* out     = uop_add(direct, uop_mul(swapped, num_const(s, shape, rank, x)));
    cml_free(c);
    cml_free(swap);
    return out;
}

/**
 * Apply rotary position embeddings to x in place, or to a new tensor when x needs a gradient.
 * @param x (Tensor*) - [seq, D], [batch, seq, D] or [batch, seq, heads, D]
 * @param start_pos (int)
 * @param config (const CMLRoPEConfig*)
 * @return (Tensor*)
 */
Tensor* cml_rope_forward(Tensor* x, int start_pos, const CMLRoPEConfig* config) {
    if (!x || !config) {
        LOG_ERROR("cml_rope_forward: NULL argument");
        return NULL;
    }
    if (x->ndim < 2 || x->ndim > 4 || x->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("cml_rope_forward: expected a float32 tensor of rank 2 to 4");
        return NULL;
    }
    int D        = x->shape[x->ndim - 1];
    int half_dim = (config->dim < D ? config->dim : D) / 2;
    int batch    = x->ndim > 2 ? x->shape[0] : 1;
    int seq_len  = x->ndim > 2 ? x->shape[1] : x->shape[0];
    int heads    = x->ndim == 4 ? x->shape[2] : 1;
    float* sin   = NULL;
    float* cos   = rope_table(config, start_pos, seq_len, half_dim, &sin);
    if (!cos)
        return NULL;
    if (num_wants_grad(x)) {
        Tensor* out = rope_lazy(x, cos, sin, half_dim);
        cml_free(cos);
        return out;
    }
    float* data = tensor_ensure_executed(x) == 0 ? (float*)tensor_data_ptr(x) : NULL;
    if (!data) {
        LOG_ERROR("cml_rope_forward: failed to get data pointer");
        cml_free(cos);
        return NULL;
    }
    for (int b = 0; b < batch; b++)
        for (int s = 0; s < seq_len; s++) {
            const float* c = cos + (size_t)s * half_dim;
            const float* z = sin + (size_t)s * half_dim;
            for (int h = 0; h < heads; h++, data += D)
                for (int i = 0; i < half_dim; i++) {
                    float x0 = data[2 * i], x1 = data[2 * i + 1];
                    data[2 * i]     = x0 * c[i] - x1 * z[i];
                    data[2 * i + 1] = x0 * z[i] + x1 * c[i];
                }
        }
    cml_free(cos);
    return x;
}

/**
 * Create a mixture-of-experts layer with a gate and two-matrix FFN experts; NULL on failure.
 * @param config (const CMLMoEConfig*)
 * @return (CMLMoELayer*)
 */
CMLMoELayer* cml_moe_create(const CMLMoEConfig* config) {
    if (!config) {
        LOG_ERROR("cml_moe_create: NULL config");
        return NULL;
    }

    if (config->num_experts <= 0 || config->top_k <= 0 || config->input_dim <= 0 ||
        config->hidden_dim <= 0) {
        LOG_ERROR("cml_moe_create: invalid config (experts=%d, top_k=%d, in=%d, hid=%d)",
                  config->num_experts, config->top_k, config->input_dim, config->hidden_dim);
        return NULL;
    }

    if (config->top_k > config->num_experts) {
        LOG_ERROR("cml_moe_create: top_k (%d) > num_experts (%d)", config->top_k,
                  config->num_experts);
        return NULL;
    }

    CMLMoELayer* moe = (CMLMoELayer*)cml_calloc(1, sizeof(CMLMoELayer));
    if (!moe) {
        LOG_ERROR("cml_moe_create: allocation failed");
        return NULL;
    }

    moe->config    = *config;
    moe->ref_count = 1;

    int input_dim   = config->input_dim;
    int hidden_dim  = config->hidden_dim;
    int num_experts = config->num_experts;

    TensorConfig tcfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    int gate_shape[] = {input_dim, num_experts};
    moe->gate_weight = tensor_empty(gate_shape, 2, &tcfg);
    if (!moe->gate_weight) {
        LOG_ERROR("cml_moe_create: failed to create gate weight");
        cml_free(moe);
        return NULL;
    }
    nn_init_xavier(moe->gate_weight, input_dim, num_experts);

    moe->expert_w1 = (Tensor**)cml_calloc((size_t)num_experts, sizeof(Tensor*));
    moe->expert_w2 = (Tensor**)cml_calloc((size_t)num_experts, sizeof(Tensor*));
    if (!moe->expert_w1 || !moe->expert_w2) {
        LOG_ERROR("cml_moe_create: failed to allocate expert arrays");
        cml_moe_free(moe);
        return NULL;
    }

    int w1_shape[] = {input_dim, hidden_dim};
    int w2_shape[] = {hidden_dim, input_dim};

    for (int e = 0; e < num_experts; e++) {
        moe->expert_w1[e] = tensor_empty(w1_shape, 2, &tcfg);
        moe->expert_w2[e] = tensor_empty(w2_shape, 2, &tcfg);

        if (!moe->expert_w1[e] || !moe->expert_w2[e]) {
            LOG_ERROR("cml_moe_create: failed to create expert %d weights", e);
            cml_moe_free(moe);
            return NULL;
        }

        nn_init_xavier(moe->expert_w1[e], input_dim, hidden_dim);
        nn_init_xavier(moe->expert_w2[e], hidden_dim, input_dim);
    }
    return moe;
}

/**
 * Free the gate weight and every expert's weight matrices.
 * @param moe (CMLMoELayer*)
 * @return (void)
 */
void cml_moe_free(CMLMoELayer* moe) {
    if (!moe)
        return;

    if (moe->gate_weight)
        tensor_free(moe->gate_weight);

    int num_experts = moe->config.num_experts;
    if (moe->expert_w1) {
        for (int e = 0; e < num_experts; e++) {
            if (moe->expert_w1[e])
                tensor_free(moe->expert_w1[e]);
        }
        cml_free(moe->expert_w1);
    }
    if (moe->expert_w2) {
        for (int e = 0; e < num_experts; e++) {
            if (moe->expert_w2[e])
                tensor_free(moe->expert_w2[e]);
        }
        cml_free(moe->expert_w2);
    }
    cml_free(moe);
}

/**
 * Whether the router, any expert or the input is being differentiated.
 * @param moe (CMLMoELayer*)
 * @param input (Tensor*)
 * @return (bool)
 */
static bool moe_wants_grad(CMLMoELayer* moe, Tensor* input) {
    bool wants = num_wants_grad(input) || num_wants_grad(moe->gate_weight);
    for (int e = 0; !wants && e < moe->config.num_experts; e++)
        wants = num_wants_grad(moe->expert_w1[e]) || num_wants_grad(moe->expert_w2[e]);
    return wants;
}

/**
 * Differentiable per-token gate probabilities [tokens, num_experts].
 * @param moe (CMLMoELayer*)
 * @param tokens (Tensor*) [tokens, input_dim]
 * @return (Tensor*)
 */
static Tensor* moe_routing_lazy(CMLMoELayer* moe, Tensor* tokens) {
    Tensor* logits = tokens ? uop_matmul(tokens, moe->gate_weight) : NULL;
    return logits ? uop_softmax(logits, 1) : NULL;
}

/**
 * Run every expert on every token, weighted by the top-k gate probabilities, with gradients.
 * @param moe (CMLMoELayer*)
 * @param input (Tensor*) [batch, seq_len, input_dim]
 * @return (Tensor*)
 */
static Tensor* moe_lazy(CMLMoELayer* moe, Tensor* input) {
    int n = input->shape[0] * input->shape[1], E = moe->config.num_experts;
    Tensor* x     = uop_reshape_to(input, (int[]){n, moe->config.input_dim}, 2);
    Tensor* gate  = moe_routing_lazy(moe, x);
    double* probs = gate ? num_load(gate) : NULL;
    double* keep  = probs ? cml_calloc((size_t)n * E + 1, sizeof(double)) : NULL;
    for (int t = 0; keep && t < n; t++)
        for (int k = 0; k < moe->config.top_k; k++) {
            int best = -1;
            for (int e = 0; e < E; e++)
                if (keep[(size_t)t * E + e] == 0.0 &&
                    (best < 0 || probs[(size_t)t * E + e] > probs[(size_t)t * E + best]))
                    best = e;
            keep[(size_t)t * E + best] = 1.0;
        }
    Tensor* w = keep ? uop_mul(gate, num_const(keep, (int[]){n, E}, 2, gate)) : NULL;
    cml_free(probs);
    cml_free(keep);
    if (w && moe->config.normalize_weights)
        w = uop_div(w, uop_sum_dim(w, 1, true));
    Tensor* out = NULL;
    for (int e = 0; w && e < E; e++) {
        Tensor* y = uop_matmul(uop_relu(uop_matmul(x, moe->expert_w1[e])), moe->expert_w2[e]);
        y         = y ? uop_mul(y, num_range(w, 1, e, e + 1)) : NULL;
        out       = out ? uop_add(out, y) : y;
        if (!out)
            return NULL;
    }
    return out ? uop_reshape_to(out, input->shape, 3) : NULL;
}
/**
 * Softmax gate probabilities [total_tokens, num_experts] in a fresh buffer; NULL on failure.
 * @param in_data (const float*) - [total_tokens, input_dim]
 * @param gate_w (const float*) - [input_dim, num_experts]
 * @param total_tokens (int)
 * @param input_dim (int)
 * @param num_experts (int)
 * @return (float*)
 */
static float* moe_gate_probs(const float* in_data, const float* gate_w, int total_tokens,
                             int input_dim, int num_experts) {
    float* probs = (float*)cml_calloc((size_t)total_tokens * num_experts, sizeof(float));
    if (!probs)
        return NULL;

    for (int t = 0; t < total_tokens; t++) {
        for (int e = 0; e < num_experts; e++) {
            float sum = 0.0f;
            for (int d = 0; d < input_dim; d++) {
                sum += in_data[t * input_dim + d] * gate_w[d * num_experts + e];
            }
            probs[t * num_experts + e] = sum;
        }
    }

    cml_softmax_rows_inplace(probs, total_tokens, num_experts);
    return probs;
}

/**
 * Run each token through its top-k experts and sum the outputs by gate weight; NULL on failure.
 * @param moe (CMLMoELayer*)
 * @param input (Tensor*) - [batch, seq_len, input_dim]
 * @return (Tensor*)
 */
Tensor* cml_moe_forward(CMLMoELayer* moe, Tensor* input) {
    if (!moe || !input) {
        LOG_ERROR("cml_moe_forward: NULL argument");
        return NULL;
    }

    tensor_ensure_executed(input);

    if (input->ndim != 3) {
        LOG_ERROR("cml_moe_forward: expected 3D input [batch, seq_len, input_dim], got %dD",
                  input->ndim);
        return NULL;
    }

    if (input->shape[2] != moe->config.input_dim) {
        LOG_ERROR("cml_moe_forward: input dim %d != config input_dim %d", input->shape[2],
                  moe->config.input_dim);
        return NULL;
    }
    if (moe_wants_grad(moe, input))
        return moe_lazy(moe, input);

    int batch        = input->shape[0];
    int seq_len      = input->shape[1];
    int input_dim    = moe->config.input_dim;
    int hidden_dim   = moe->config.hidden_dim;
    int num_experts  = moe->config.num_experts;
    int top_k        = moe->config.top_k;
    int total_tokens = batch * seq_len;

    float* in_data = (float*)tensor_data_ptr(input);
    float* gate_w  = (float*)tensor_data_ptr(moe->gate_weight);

    if (!in_data || !gate_w) {
        LOG_ERROR("cml_moe_forward: failed to get data pointers");
        return NULL;
    }

    float* gate_scores = moe_gate_probs(in_data, gate_w, total_tokens, input_dim, num_experts);
    if (!gate_scores) {
        LOG_ERROR("cml_moe_forward: allocation failed");
        return NULL;
    }

    int* top_k_indices   = (int*)cml_malloc((size_t)total_tokens * top_k * sizeof(int));
    float* top_k_weights = (float*)cml_malloc((size_t)total_tokens * top_k * sizeof(float));
    if (!top_k_indices || !top_k_weights) {
        LOG_ERROR("cml_moe_forward: allocation failed");
        cml_free(gate_scores);
        cml_free(top_k_indices);
        cml_free(top_k_weights);
        return NULL;
    }

    for (int t = 0; t < total_tokens; t++) {
        float* row = gate_scores + t * num_experts;

        bool* selected = (bool*)cml_calloc((size_t)num_experts, sizeof(bool));
        if (!selected) {
            cml_free(gate_scores);
            cml_free(top_k_indices);
            cml_free(top_k_weights);
            return NULL;
        }

        for (int ki = 0; ki < top_k; ki++) {
            int best_idx   = -1;
            float best_val = -1e30f;
            for (int e = 0; e < num_experts; e++) {
                if (!selected[e] && row[e] > best_val) {
                    best_val = row[e];
                    best_idx = e;
                }
            }
            top_k_indices[t * top_k + ki] = best_idx;
            top_k_weights[t * top_k + ki] = best_val;
            if (best_idx >= 0)
                selected[best_idx] = true;
        }
        cml_free(selected);

        if (moe->config.normalize_weights) {
            float w_sum = 0.0f;
            for (int ki = 0; ki < top_k; ki++) {
                w_sum += top_k_weights[t * top_k + ki];
            }
            if (w_sum > 0.0f) {
                float inv = 1.0f / w_sum;
                for (int ki = 0; ki < top_k; ki++) {
                    top_k_weights[t * top_k + ki] *= inv;
                }
            }
        }
    }

    cml_free(gate_scores);

    float* output        = (float*)cml_calloc((size_t)total_tokens * input_dim, sizeof(float));
    float* expert_hidden = (float*)cml_malloc((size_t)hidden_dim * sizeof(float));
    float* expert_out    = (float*)cml_malloc((size_t)input_dim * sizeof(float));

    if (!output || !expert_hidden || !expert_out) {
        LOG_ERROR("cml_moe_forward: allocation failed");
        cml_free(output);
        cml_free(expert_hidden);
        cml_free(expert_out);
        cml_free(top_k_indices);
        cml_free(top_k_weights);
        return NULL;
    }

    for (int t = 0; t < total_tokens; t++) {
        float* token_in  = in_data + t * input_dim;
        float* token_out = output + t * input_dim;

        for (int ki = 0; ki < top_k; ki++) {
            int expert_idx = top_k_indices[t * top_k + ki];
            float weight   = top_k_weights[t * top_k + ki];

            if (expert_idx < 0 || expert_idx >= num_experts)
                continue;

            float* w1_data = (float*)tensor_data_ptr(moe->expert_w1[expert_idx]);
            float* w2_data = (float*)tensor_data_ptr(moe->expert_w2[expert_idx]);
            if (!w1_data || !w2_data)
                continue;

            for (int h = 0; h < hidden_dim; h++) {
                float sum = 0.0f;
                for (int d = 0; d < input_dim; d++) {
                    sum += token_in[d] * w1_data[d * hidden_dim + h];
                }
                expert_hidden[h] = sum > 0.0f ? sum : 0.0f;
            }

            for (int d = 0; d < input_dim; d++) {
                float sum = 0.0f;
                for (int h = 0; h < hidden_dim; h++) {
                    sum += expert_hidden[h] * w2_data[h * input_dim + d];
                }
                expert_out[d] = sum;
            }

            for (int d = 0; d < input_dim; d++) {
                token_out[d] += weight * expert_out[d];
            }
        }
    }

    cml_free(expert_hidden);
    cml_free(expert_out);
    cml_free(top_k_indices);
    cml_free(top_k_weights);

    int out_shape[]      = {batch, seq_len, input_dim};
    TensorConfig out_cfg = {
        .dtype = input->dtype, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_data(output, out_shape, 3, &out_cfg);
    cml_free(output);

    if (!result) {
        LOG_ERROR("cml_moe_forward: failed to create output tensor");
    }
    return result;
}

/**
 * Return the per-token gate probabilities [total_tokens, num_experts] without running experts.
 * @param moe (CMLMoELayer*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_moe_get_routing(CMLMoELayer* moe, Tensor* input) {
    if (!moe || !input) {
        LOG_ERROR("cml_moe_get_routing: NULL argument");
        return NULL;
    }

    tensor_ensure_executed(input);

    int total_tokens;
    if (input->ndim == 3) {
        total_tokens = input->shape[0] * input->shape[1];
    } else if (input->ndim == 2) {
        total_tokens = input->shape[0];
    } else {
        LOG_ERROR("cml_moe_get_routing: expected 2D or 3D input");
        return NULL;
    }

    int input_dim   = moe->config.input_dim;
    int num_experts = moe->config.num_experts;
    if (input->shape[input->ndim - 1] != input_dim) {
        LOG_ERROR("cml_moe_get_routing: input dim %d != config input_dim %d",
                  input->shape[input->ndim - 1], input_dim);
        return NULL;
    }
    if (num_wants_grad(input) || num_wants_grad(moe->gate_weight))
        return moe_routing_lazy(moe, uop_reshape_to(input, (int[]){total_tokens, input_dim}, 2));

    float* in_data = (float*)tensor_data_ptr(input);
    float* gate_w  = (float*)tensor_data_ptr(moe->gate_weight);

    if (!in_data || !gate_w) {
        LOG_ERROR("cml_moe_get_routing: failed to get data pointers");
        return NULL;
    }

    float* routing = moe_gate_probs(in_data, gate_w, total_tokens, input_dim, num_experts);
    if (!routing) {
        LOG_ERROR("cml_moe_get_routing: allocation failed");
        return NULL;
    }

    int out_shape[]      = {total_tokens, num_experts};
    TensorConfig out_cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_data(routing, out_shape, 2, &out_cfg);
    cml_free(routing);
    return result;
}

/**
 * Return a new string with the token a merge rule produces.
 * @param rule (const char*) - "left right", or an already joined token
 * @return (char*)
 */
static char* merge_joined(const char* rule) {
    const char* sp = strchr(rule, ' ');
    if (!sp)
        return cml_strdup(rule);
    size_t n1 = (size_t)(sp - rule), n2 = strlen(sp + 1);
    char* out = (char*)cml_malloc(n1 + n2 + 1);
    if (!out)
        return NULL;
    memcpy(out, rule, n1);
    memcpy(out + n1, sp + 1, n2 + 1);
    return out;
}

/**
 * Index every merge rule string by its rank (earlier rule wins on duplicates). 0 on success.
 * @param tok (CMLTokenizer*)
 * @return (int)
 */
static int tokenizer_build_merge_ranks(CMLTokenizer* tok) {
    if (tok->num_merges <= 0 || tok->merge_rank)
        return 0;
    int size        = 2 * tok->num_merges;
    tok->merge_rank = cml_malloc((size_t)size * sizeof(int));
    tok->merge_keys = cml_malloc((size_t)tok->num_merges * sizeof(char*));
    if (!tok->merge_rank || !tok->merge_keys) {
        cml_free(tok->merge_rank);
        cml_free(tok->merge_keys);
        tok->merge_rank = NULL;
        tok->merge_keys = NULL;
        return -1;
    }
    for (int i = 0; i < size; i++)
        tok->merge_rank[i] = HASH_EMPTY;
    for (int i = tok->num_merges - 1; i >= 0; i--) {
        tok->merge_keys[i] = tok->merges[i].pair;
        if (tok->merge_keys[i])
            hash_insert(tok->merge_rank, size, tok->merge_keys, tok->merge_keys[i], i);
    }
    return 0;
}

/**
 * Create a BPE tokenizer from copies of the vocab and merge rules; NULL on failure.
 * @param vocab (char**)
 * @param vocab_size (int)
 * @param merge_pairs (char**)
 * @param num_merges (int)
 * @return (CMLTokenizer*)
 */
CMLTokenizer* cml_tokenizer_create(char** vocab, int vocab_size, char** merge_pairs,
                                   int num_merges) {
    if (!vocab || vocab_size <= 0) {
        LOG_ERROR("cml_tokenizer_create: invalid vocab (ptr=%p, size=%d)", (void*)vocab,
                  vocab_size);
        return NULL;
    }

    CMLTokenizer* tok = (CMLTokenizer*)cml_calloc(1, sizeof(CMLTokenizer));
    if (!tok) {
        LOG_ERROR("cml_tokenizer_create: allocation failed");
        return NULL;
    }

    tok->vocab_size   = vocab_size;
    tok->bos_token_id = -1;
    tok->eos_token_id = -1;
    tok->pad_token_id = -1;
    tok->unk_token_id = -1;

    tok->vocab = (char**)cml_calloc((size_t)vocab_size, sizeof(char*));
    if (!tok->vocab) {
        LOG_ERROR("cml_tokenizer_create: failed to allocate vocab array");
        cml_free(tok);
        return NULL;
    }

    for (int i = 0; i < vocab_size; i++) {
        if (vocab[i]) {
            tok->vocab[i] = cml_strdup(vocab[i]);
            if (!tok->vocab[i]) {
                LOG_ERROR("cml_tokenizer_create: strdup failed for token %d", i);
                cml_tokenizer_free(tok);
                return NULL;
            }
        }
    }

    tok->hash_size = vocab_size * 2;
    if (tok->hash_size < 64)
        tok->hash_size = 64;
    tok->token_to_id = (int*)cml_malloc((size_t)tok->hash_size * sizeof(int));
    if (!tok->token_to_id) {
        LOG_ERROR("cml_tokenizer_create: failed to allocate hash table");
        cml_tokenizer_free(tok);
        return NULL;
    }

    for (int i = 0; i < tok->hash_size; i++) {
        tok->token_to_id[i] = HASH_EMPTY;
    }

    for (int i = 0; i < vocab_size; i++) {
        if (tok->vocab[i]) {
            hash_insert(tok->token_to_id, tok->hash_size, tok->vocab, tok->vocab[i], i);
        }
    }

    tok->num_merges = num_merges;
    if (num_merges > 0 && merge_pairs) {
        tok->merges = (CMLBPEMerge*)cml_calloc((size_t)num_merges, sizeof(CMLBPEMerge));
        if (!tok->merges) {
            LOG_ERROR("cml_tokenizer_create: failed to allocate merges");
            cml_tokenizer_free(tok);
            return NULL;
        }

        for (int i = 0; i < num_merges; i++) {
            tok->merges[i].new_token_id = -1;
            if (merge_pairs[i]) {
                tok->merges[i].pair = cml_strdup(merge_pairs[i]);
                if (!tok->merges[i].pair) {
                    LOG_ERROR("cml_tokenizer_create: strdup failed for merge %d", i);
                    cml_tokenizer_free(tok);
                    return NULL;
                }
                char* joined = merge_joined(merge_pairs[i]);
                if (joined) {
                    tok->merges[i].new_token_id =
                        hash_lookup(tok->token_to_id, tok->hash_size, tok->vocab, joined);
                    cml_free(joined);
                }
                if (!strchr(merge_pairs[i], ' '))
                    tok->legacy_merges = true;
            }
        }
        if (tokenizer_build_merge_ranks(tok) != 0) {
            cml_tokenizer_free(tok);
            return NULL;
        }
    } else {
        tok->merges = NULL;
    }
    return tok;
}

/**
 * Free the tokenizer's vocab strings, merge rules and hash table.
 * @param tok (CMLTokenizer*)
 * @return (void)
 */
void cml_tokenizer_free(CMLTokenizer* tok) {
    if (!tok)
        return;

    if (tok->vocab) {
        for (int i = 0; i < tok->vocab_size; i++) {
            cml_free(tok->vocab[i]);
        }
        cml_free(tok->vocab);
    }

    if (tok->merges) {
        for (int i = 0; i < tok->num_merges; i++) {
            cml_free(tok->merges[i].pair);
        }
        cml_free(tok->merges);
    }

    cml_free(tok->token_to_id);
    cml_free(tok->scores);
    cml_free(tok->merge_rank);
    cml_free(tok->merge_keys);
    cml_free(tok);
}

typedef struct {
    double rank;
    int left;
    int right;
    int left_len;
    int right_len;
} BPEHeapItem;

/**
 * True when heap item x should pop before y (lower rank, then leftmost position).
 * @param x (const BPEHeapItem*)
 * @param y (const BPEHeapItem*)
 * @return (bool)
 */
static bool bpe_heap_less(const BPEHeapItem* x, const BPEHeapItem* y) {
    return x->rank < y->rank || (x->rank == y->rank && x->left < y->left);
}

/**
 * Push an item onto the binary min-heap.
 * @param heap (BPEHeapItem*)
 * @param n (int*)
 * @param item (BPEHeapItem)
 * @return (void)
 */
static void bpe_heap_push(BPEHeapItem* heap, int* n, BPEHeapItem item) {
    int i   = (*n)++;
    heap[i] = item;
    while (i > 0 && bpe_heap_less(&heap[i], &heap[(i - 1) / 2])) {
        BPEHeapItem t     = heap[i];
        heap[i]           = heap[(i - 1) / 2];
        heap[(i - 1) / 2] = t;
        i                 = (i - 1) / 2;
    }
}

/**
 * Pop the minimum item from the binary min-heap.
 * @param heap (BPEHeapItem*)
 * @param n (int*)
 * @return (BPEHeapItem)
 */
static BPEHeapItem bpe_heap_pop(BPEHeapItem* heap, int* n) {
    BPEHeapItem top = heap[0];
    heap[0]         = heap[--(*n)];
    for (int i = 0;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < *n && bpe_heap_less(&heap[l], &heap[m]))
            m = l;
        if (r < *n && bpe_heap_less(&heap[r], &heap[m]))
            m = r;
        if (m == i)
            break;
        BPEHeapItem t = heap[i];
        heap[i]       = heap[m];
        heap[m]       = t;
        i             = m;
    }
    return top;
}

#define SPM_SPACE "\xe2\x96\x81"

/**
 * Look up the vocab id of the n bytes at s.
 * @param tok CMLTokenizer* - tokenizer
 * @param s const char* - piece start
 * @param n size_t - piece length
 * @param buf char* - scratch of at least n + 1 bytes
 * @return int - id, or -1 if absent
 */
static int spm_lookup(CMLTokenizer* tok, const char* s, size_t n, char* buf) {
    memcpy(buf, s, n);
    buf[n] = '\0';
    return hash_lookup(tok->token_to_id, tok->hash_size, tok->vocab, buf);
}

/**
 * Priority of merging the n1 bytes at a with the n2 bytes that follow; higher merges first.
 * @param tok CMLTokenizer* - SentencePiece tokenizer
 * @param a const char* - left piece, contiguous with the right piece
 * @param n1 size_t - left length
 * @param n2 size_t - right length
 * @param buf char* - scratch of at least n1 + n2 + 2 bytes
 * @param prio double* - receives the priority
 * @return bool - false if the pair cannot merge
 */
static bool spm_pair(CMLTokenizer* tok, const char* a, size_t n1, size_t n2, char* buf,
                     double* prio) {
    int id = spm_lookup(tok, a, n1 + n2, buf);
    if (id < 0)
        return false;
    if (!tok->merge_rank) {
        *prio = tok->scores[id];
        return true;
    }
    memcpy(buf, a, n1);
    buf[n1] = ' ';
    memcpy(buf + n1 + 1, a + n1, n2);
    buf[n1 + n2 + 1] = '\0';
    int rank         = hash_lookup(tok->merge_rank, 2 * tok->num_merges, tok->merge_keys, buf);
    *prio            = -(double)rank;
    return rank >= 0;
}

/**
 * SentencePiece BPE encode: merge the best-ranked adjacent pair until none can merge.
 * @param tok CMLTokenizer* - tokenizer with scores
 * @param text const char* - UTF-8 input
 * @param num_tokens int* - receives the id count
 * @return int* - malloc'd ids, NULL on failure
 */
static int* spm_encode(CMLTokenizer* tok, const char* text, int* num_tokens) {
    size_t tl   = strlen(text);
    size_t cap  = (tl + 1) * 3 + 1;
    char* norm  = cml_malloc(cap);
    char* buf   = cml_malloc(cap + 2);
    size_t* beg = cml_malloc(cap * sizeof(size_t));
    int* ids    = cml_malloc((cap * 2 + 1) * sizeof(int));
    size_t nl   = 0;
    *num_tokens = 0;
    if (!norm || !buf || !beg || !ids) {
        cml_free(norm);
        cml_free(buf);
        cml_free(beg);
        cml_free(ids);
        return NULL;
    }
    if (tok->add_space_prefix) {
        memcpy(norm, SPM_SPACE, 3);
        nl = 3;
    }
    for (size_t i = 0; i < tl; i++) {
        if (text[i] == ' ') {
            memcpy(norm + nl, SPM_SPACE, 3);
            nl += 3;
        } else {
            norm[nl++] = text[i];
        }
    }

    int n = 0;
    for (size_t i = 0; i < nl; n++) {
        beg[n]             = i;
        unsigned char lead = (unsigned char)norm[i];
        size_t w           = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
        i += w < nl - i ? w : nl - i;
    }
    beg[n] = nl;

    int* link       = cml_malloc((size_t)(3 * n + 1) * sizeof(int));
    BPEHeapItem* hp = cml_malloc((size_t)(2 * n + 1) * sizeof(BPEHeapItem));
    if (!link || !hp) {
        cml_free(link);
        cml_free(hp);
        cml_free(norm);
        cml_free(buf);
        cml_free(beg);
        cml_free(ids);
        return NULL;
    }
    int *len = link, *next = link + n, *prev = next + n, heap_n = 0;
    double prio;
    for (int i = 0; i < n; i++) {
        len[i]  = (int)(beg[i + 1] - beg[i]);
        next[i] = i + 1 < n ? i + 1 : -1;
        prev[i] = i - 1;
    }
    for (int i = 0; i + 1 < n; i++)
        if (spm_pair(tok, norm + beg[i], (size_t)len[i], (size_t)len[i + 1], buf, &prio))
            bpe_heap_push(hp, &heap_n, (BPEHeapItem){-prio, i, i + 1, len[i], len[i + 1]});
    while (heap_n > 0) {
        BPEHeapItem it = bpe_heap_pop(hp, &heap_n);
        int l = it.left, r = it.right;
        if (len[l] != it.left_len || next[l] != r || len[r] != it.right_len)
            continue;
        len[l] += len[r];
        len[r]  = 0;
        next[l] = next[r];
        if (next[l] >= 0)
            prev[next[l]] = l;
        int pair[2] = {prev[l], l};
        for (int k = 0; k < 2; k++) {
            int a = pair[k], b = a >= 0 ? next[a] : -1;
            if (b >= 0 && spm_pair(tok, norm + beg[a], (size_t)len[a], (size_t)len[b], buf, &prio))
                bpe_heap_push(hp, &heap_n, (BPEHeapItem){-prio, a, b, len[a], len[b]});
        }
    }
    int kept = 0;
    for (int i = 0; n > 0 && i >= 0; i = next[i])
        beg[kept++] = beg[i];
    if (n > 0)
        beg[kept] = nl;
    n = kept;
    cml_free(link);
    cml_free(hp);

    int count = 0;
    if (tok->add_bos && tok->bos_token_id >= 0)
        ids[count++] = tok->bos_token_id;
    int unk = tok->unk_token_id >= 0 ? tok->unk_token_id : 0;
    for (int i = 0; i < n; i++) {
        int id = spm_lookup(tok, norm + beg[i], beg[i + 1] - beg[i], buf);
        if (id >= 0) {
            ids[count++] = id;
            continue;
        }
        for (size_t k = beg[i]; k < beg[i + 1]; k++) {
            char byte[8];
            snprintf(byte, sizeof(byte), "<0x%02X>", (unsigned char)norm[k]);
            id           = hash_lookup(tok->token_to_id, tok->hash_size, tok->vocab, byte);
            ids[count++] = id >= 0 ? id : unk;
        }
    }
    cml_free(norm);
    cml_free(buf);
    cml_free(beg);
    *num_tokens = count;
    return ids;
}

/**
 * Decode one SentencePiece piece into out: byte tokens become their byte, U+2581 a space.
 * @param piece const char* - vocab string
 * @param out char* - destination with room for strlen(piece) bytes
 * @return size_t - bytes written
 */
static size_t spm_piece(const char* piece, char* out) {
    unsigned int byte;
    char end;
    if (strlen(piece) == 6 && sscanf(piece, "<0x%2X%c", &byte, &end) == 2 && end == '>') {
        out[0] = (char)byte;
        return 1;
    }
    size_t n = 0;
    for (const char* p = piece; *p;) {
        if (strncmp(p, SPM_SPACE, 3) == 0) {
            out[n++] = ' ';
            p += 3;
        } else {
            out[n++] = *p++;
        }
    }
    return n;
}

/**
 * Switch tok to SentencePiece BPE: score-ranked merges, U+2581 spaces, byte fallback.
 * @param tok CMLTokenizer* - tokenizer to switch
 * @param scores const float* - one merge score per vocab entry
 * @param add_bos bool - prepend the BOS id when encoding
 * @param add_space_prefix bool - prepend a space before encoding
 * @return int - 0 on success, -1 on bad arguments or allocation failure
 */
int cml_tokenizer_set_sentencepiece(CMLTokenizer* tok, const float* scores, bool add_bos,
                                    bool add_space_prefix) {
    if (!tok || !scores)
        return -1;
    float* copy = cml_malloc((size_t)tok->vocab_size * sizeof(float));
    if (!copy)
        return -1;
    memcpy(copy, scores, (size_t)tok->vocab_size * sizeof(float));
    if (tokenizer_build_merge_ranks(tok) != 0) {
        cml_free(copy);
        return -1;
    }
    cml_free(tok->scores);
    tok->scores           = copy;
    tok->add_bos          = add_bos;
    tok->add_space_prefix = add_space_prefix;
    return 0;
}

/**
 * Return the merge rank of two adjacent symbols in text, or -1 if no rule applies.
 * @param tok (CMLTokenizer*)
 * @param text (const char*)
 * @param a (int) - start of the first symbol
 * @param na (int) - its byte length
 * @param nb (int) - byte length of the second symbol
 * @param buf (char*) - scratch space
 * @return (int)
 */
static int bpe_pair_rank(CMLTokenizer* tok, const char* text, int a, int na, int nb, char* buf) {
    memcpy(buf, text + a, (size_t)na);
    buf[na] = ' ';
    memcpy(buf + na + 1, text + a + na, (size_t)nb);
    buf[na + nb + 1] = '\0';
    int rank         = hash_lookup(tok->merge_rank, 2 * tok->num_merges, tok->merge_keys, buf);
    if (rank < 0 && tok->legacy_merges) {
        memmove(buf + na, buf + na + 1, (size_t)nb + 1);
        rank = hash_lookup(tok->merge_rank, 2 * tok->num_merges, tok->merge_keys, buf);
    }
    return rank;
}

/**
 * Encode text into a new array of token ids that the caller frees; NULL on failure.
 * @param tok (CMLTokenizer*)
 * @param text (const char*)
 * @param num_tokens (int*) - receives the id count
 * @return (int*)
 */
int* cml_tokenizer_encode(CMLTokenizer* tok, const char* text, int* num_tokens) {
    if (!tok || !text || !num_tokens) {
        LOG_ERROR("cml_tokenizer_encode: NULL argument");
        if (num_tokens)
            *num_tokens = 0;
        return NULL;
    }
    *num_tokens = 0;
    size_t tl   = strlen(text);
    if (tl == 0)
        return NULL;
    if (tl > (size_t)INT_MAX / 4) {
        LOG_ERROR("cml_tokenizer_encode: input too long");
        return NULL;
    }
    if (tok->scores)
        return spm_encode(tok, text, num_tokens);

    int n           = (int)tl;
    int* start      = (int*)cml_malloc((size_t)n * sizeof(int));
    int* len        = (int*)cml_malloc((size_t)n * sizeof(int));
    int* next       = (int*)cml_malloc((size_t)n * sizeof(int));
    int* prev       = (int*)cml_malloc((size_t)n * sizeof(int));
    BPEHeapItem* hp = (BPEHeapItem*)cml_malloc((size_t)(2 * n + 1) * sizeof(BPEHeapItem));
    char* buf       = (char*)cml_malloc(tl + 2);
    int* ids        = (int*)cml_malloc((size_t)n * sizeof(int));
    int count       = 0;
    if (!start || !len || !next || !prev || !hp || !buf || !ids) {
        cml_free(ids);
        ids = NULL;
        goto done;
    }

    int sym = 0;
    for (int i = 0; i < n;) {
        unsigned char lead = (unsigned char)text[i];
        int w              = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
        if (w > n - i)
            w = n - i;
        if (w > 1) {
            memcpy(buf, text + i, (size_t)w);
            buf[w] = '\0';
            if (hash_lookup(tok->token_to_id, tok->hash_size, tok->vocab, buf) < 0)
                w = 1;
        }
        start[sym] = i;
        len[sym]   = w;
        prev[sym]  = sym - 1;
        next[sym]  = -1;
        if (sym > 0)
            next[sym - 1] = sym;
        sym++;
        i += w;
    }

    int heap_n = 0;
    if (tok->merge_rank) {
        for (int i = 0; i + 1 < sym; i++) {
            int r = bpe_pair_rank(tok, text, start[i], len[i], len[i + 1], buf);
            if (r >= 0)
                bpe_heap_push(hp, &heap_n, (BPEHeapItem){r, i, i + 1, len[i], len[i + 1]});
        }
    }
    while (heap_n > 0) {
        BPEHeapItem it = bpe_heap_pop(hp, &heap_n);
        if (len[it.left] != it.left_len || next[it.left] != it.right ||
            len[it.right] != it.right_len)
            continue;
        len[it.left] += len[it.right];
        len[it.right] = 0;
        next[it.left] = next[it.right];
        if (next[it.right] >= 0)
            prev[next[it.right]] = it.left;
        int p = prev[it.left], q = next[it.left];
        if (p >= 0) {
            int r = bpe_pair_rank(tok, text, start[p], len[p], len[it.left], buf);
            if (r >= 0 && heap_n < 2 * n)
                bpe_heap_push(hp, &heap_n, (BPEHeapItem){r, p, it.left, len[p], len[it.left]});
        }
        if (q >= 0) {
            int r = bpe_pair_rank(tok, text, start[it.left], len[it.left], len[q], buf);
            if (r >= 0 && heap_n < 2 * n)
                bpe_heap_push(hp, &heap_n, (BPEHeapItem){r, it.left, q, len[it.left], len[q]});
        }
    }

    int unk = tok->unk_token_id >= 0 ? tok->unk_token_id : 0;
    for (int i = 0; sym > 0 && i >= 0; i = next[i]) {
        memcpy(buf, text + start[i], (size_t)len[i]);
        buf[len[i]]  = '\0';
        int id       = hash_lookup(tok->token_to_id, tok->hash_size, tok->vocab, buf);
        ids[count++] = id >= 0 ? id : unk;
    }
    *num_tokens = count;

done:
    cml_free(start);
    cml_free(len);
    cml_free(next);
    cml_free(prev);
    cml_free(hp);
    cml_free(buf);
    return ids;
}

/**
 * Decode token ids back to a newly allocated string by concatenating their vocab strings.
 * @param tok (CMLTokenizer*)
 * @param tokens (const int*)
 * @param num_tokens (int)
 * @return (char*)
 */
char* cml_tokenizer_decode(CMLTokenizer* tok, const int* tokens, int num_tokens) {
    if (!tok || !tokens || num_tokens <= 0) {
        LOG_ERROR("cml_tokenizer_decode: invalid arguments");
        return NULL;
    }

    size_t total_len = 0;
    for (int i = 0; i < num_tokens; i++) {
        int id = tokens[i];
        if (id >= 0 && id < tok->vocab_size && tok->vocab[id]) {
            total_len += strlen(tok->vocab[id]);
        }
    }

    char* result = (char*)cml_malloc(total_len + 1);
    if (!result) {
        LOG_ERROR("cml_tokenizer_decode: allocation failed");
        return NULL;
    }

    size_t pos = 0;
    for (int i = 0; i < num_tokens; i++) {
        int id = tokens[i];
        if (id < 0 || id >= tok->vocab_size || !tok->vocab[id])
            continue;
        if (!tok->scores) {
            size_t len = strlen(tok->vocab[id]);
            memcpy(result + pos, tok->vocab[id], len);
            pos += len;
        } else if (id != tok->bos_token_id && id != tok->eos_token_id && id != tok->pad_token_id) {
            pos += spm_piece(tok->vocab[id], result + pos);
        }
    }
    result[pos] = '\0';
    if (tok->scores && tok->add_space_prefix && tokens[0] == tok->bos_token_id && result[0] == ' ')
        memmove(result, result + 1, pos);

    return result;
}

/**
 * Set the BOS/EOS/PAD/UNK special-token ids.
 * @param tok (CMLTokenizer*)
 * @param bos (int)
 * @param eos (int)
 * @param pad (int)
 * @param unk (int)
 * @return (void)
 */
void cml_tokenizer_set_special(CMLTokenizer* tok, int bos, int eos, int pad, int unk) {
    if (!tok)
        return;
    tok->bos_token_id = bos;
    tok->eos_token_id = eos;
    tok->pad_token_id = pad;
    tok->unk_token_id = unk;
}

/**
 * Number of tokens in the tokenizer's vocabulary.
 * @param tok (const CMLTokenizer*)
 * @return (int)
 */
int cml_tokenizer_vocab_size(const CMLTokenizer* tok) {
    if (!tok)
        return 0;
    return tok->vocab_size;
}

typedef struct {
    int a, b, count;
    int* at;
    int num_at, cap_at;
} BPEPair;

typedef struct {
    int *sym, *next, *prev;
    int len;
    BPEPair* pairs;
    int num_pairs, cap_pairs;
    int* table;
    int table_size;
} BPETrainer;

/**
 * Table slot holding pair (a, b), or the empty slot where it belongs.
 * @param t (const BPETrainer*)
 * @param a (int)
 * @param b (int)
 * @return (int)
 */
static int bpe_pair_slot(const BPETrainer* t, int a, int b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    int slot     = (int)(((key * 0x9E3779B97F4A7C15ULL) >> 33) & (uint64_t)(t->table_size - 1));
    while (t->table[slot] >= 0 &&
           (t->pairs[t->table[slot]].a != a || t->pairs[t->table[slot]].b != b))
        slot = (slot + 1) & (t->table_size - 1);
    return slot;
}

/**
 * Make room for one more pair; false when out of memory.
 * @param t (BPETrainer*)
 * @return (bool)
 */
static bool bpe_pairs_reserve(BPETrainer* t) {
    if (t->num_pairs < t->cap_pairs)
        return true;
    int cap        = t->cap_pairs ? t->cap_pairs * 2 : 512;
    BPEPair* pairs = cml_realloc(t->pairs, (size_t)cap * sizeof(BPEPair));
    if (!pairs)
        return false;
    t->pairs   = pairs;
    int* table = cml_malloc((size_t)cap * 2 * sizeof(int));
    if (!table)
        return false;
    cml_free(t->table);
    t->table      = table;
    t->table_size = cap * 2;
    t->cap_pairs  = cap;
    memset(table, -1, (size_t)cap * 2 * sizeof(int));
    for (int i = 0; i < t->num_pairs; i++)
        table[bpe_pair_slot(t, pairs[i].a, pairs[i].b)] = i;
    return true;
}

/**
 * Count the pair starting at place at; false when out of memory.
 * @param t (BPETrainer*)
 * @param at (int)
 * @return (bool)
 */
static bool bpe_pair_add(BPETrainer* t, int at) {
    if (!bpe_pairs_reserve(t))
        return false;
    int a = t->sym[at], b = t->sym[t->next[at]], slot = bpe_pair_slot(t, a, b);
    if (t->table[slot] < 0) {
        t->table[slot]           = t->num_pairs;
        t->pairs[t->num_pairs++] = (BPEPair){.a = a, .b = b};
    }
    BPEPair* pair = &t->pairs[t->table[slot]];
    if (pair->num_at == pair->cap_at) {
        int cap = pair->cap_at ? pair->cap_at * 2 : 4;
        int* to = cml_realloc(pair->at, (size_t)cap * sizeof(int));
        if (!to)
            return false;
        pair->at     = to;
        pair->cap_at = cap;
    }
    pair->at[pair->num_at++] = at;
    pair->count++;
    return true;
}

/**
 * Whether pair still starts at place at.
 * @param t (const BPETrainer*)
 * @param pair (const BPEPair*)
 * @param at (int)
 * @return (bool)
 */
static bool bpe_pair_live(const BPETrainer* t, const BPEPair* pair, int at) {
    return t->sym[at] == pair->a && t->next[at] >= 0 && t->sym[t->next[at]] == pair->b;
}

/**
 * Heap entry of a pair: the highest count first, then the pair whose last place comes first.
 * @param t (BPETrainer*)
 * @param index (int)
 * @return (BPEHeapItem)
 */
static BPEHeapItem bpe_pair_entry(BPETrainer* t, int index) {
    BPEPair* pair = &t->pairs[index];
    while (pair->num_at > 0 && !bpe_pair_live(t, pair, pair->at[pair->num_at - 1]))
        pair->num_at--;
    int last = pair->num_at > 0 ? pair->at[pair->num_at - 1] : -1;
    return (BPEHeapItem){-pair->count, last, index, 0, 0};
}

/**
 * Pop the pair to merge next, re-pushing entries whose key is stale; -1 when none occurs twice.
 * @param t (BPETrainer*)
 * @param heap (BPEHeapItem*)
 * @param heap_n (int*)
 * @return (int)
 */
static int bpe_pop_pair(BPETrainer* t, BPEHeapItem* heap, int* heap_n) {
    while (*heap_n > 0) {
        BPEHeapItem top = bpe_heap_pop(heap, heap_n), now = bpe_pair_entry(t, top.right);
        if (now.rank > -2)
            continue;
        if (now.rank == top.rank && now.left == top.left)
            return top.right;
        bpe_heap_push(heap, heap_n, now);
    }
    return -1;
}

/**
 * Replace every occurrence of a pair, left to right, by symbol id; false when out of memory.
 * @param t (BPETrainer*)
 * @param index (int)
 * @param id (int)
 * @return (bool)
 */
static bool bpe_merge_pair(BPETrainer* t, int index, int id) {
    BPEPair pair = t->pairs[index];
    for (int i = 0; i < pair.num_at; i++) {
        int at = pair.at[i];
        if (!bpe_pair_live(t, &pair, at))
            continue;
        int left = t->prev[at], gone = t->next[at], right = t->next[gone];
        t->pairs[index].count--;
        if (left >= 0)
            t->pairs[t->table[bpe_pair_slot(t, t->sym[left], pair.a)]].count--;
        if (right >= 0) {
            t->pairs[t->table[bpe_pair_slot(t, pair.b, t->sym[right])]].count--;
            t->prev[right] = at;
        }
        t->sym[at]   = id;
        t->sym[gone] = -1;
        t->next[at]  = right;
        if ((left >= 0 && !bpe_pair_add(t, left)) || (right >= 0 && !bpe_pair_add(t, at)))
            return false;
    }
    return true;
}

/**
 * Push pairs [from, num_pairs) onto a heap grown to hold every pair; false when out of memory.
 * @param t (BPETrainer*)
 * @param heap (BPEHeapItem**)
 * @param heap_n (int*)
 * @param from (int)
 * @return (bool)
 */
static bool bpe_push_pairs(BPETrainer* t, BPEHeapItem** heap, int* heap_n, int from) {
    BPEHeapItem* grown = cml_realloc(*heap, (size_t)(t->cap_pairs + 1) * sizeof(BPEHeapItem));
    if (!grown)
        return false;
    *heap = grown;
    for (; from < t->num_pairs; from++)
        bpe_heap_push(grown, heap_n, bpe_pair_entry(t, from));
    return true;
}

/**
 * Free the arrays of a trainer.
 * @param t (BPETrainer*)
 * @return (void)
 */
static void bpe_trainer_free(BPETrainer* t) {
    for (int i = 0; i < t->num_pairs; i++)
        cml_free(t->pairs[i].at);
    cml_free(t->pairs);
    cml_free(t->table);
    cml_free(t->sym);
    cml_free(t->next);
    cml_free(t->prev);
}

/**
 * Load a corpus as linked symbols, dropping bytes without an id, and count its pairs.
 * @param t (BPETrainer*) zeroed
 * @param corpus (const char**)
 * @param num_docs (int)
 * @param byte_id (const int*) symbol of each byte, or -1
 * @return (bool) false when out of memory
 */
static bool bpe_trainer_load(BPETrainer* t, const char** corpus, int num_docs, const int* byte_id) {
    size_t total = 1;
    for (int d = 0; d < num_docs; d++)
        total += corpus[d] ? strlen(corpus[d]) : 0;
    if (total > INT_MAX / 2)
        return false;
    t->sym  = cml_malloc(total * sizeof(int));
    t->next = cml_malloc(total * sizeof(int));
    t->prev = cml_malloc(total * sizeof(int));
    if (!t->sym || !t->next || !t->prev)
        return false;
    for (int d = 0; d < num_docs; d++)
        for (int i = 0, last = -1; corpus[d] && corpus[d][i]; i++) {
            int id = byte_id[(unsigned char)corpus[d][i]];
            if (id < 0)
                continue;
            t->sym[t->len]  = id;
            t->next[t->len] = -1;
            t->prev[t->len] = last;
            if (last >= 0)
                t->next[last] = t->len;
            last = t->len++;
        }
    for (int i = 0; i < t->len; i++)
        if (t->next[i] >= 0 && !bpe_pair_add(t, i))
            return false;
    return true;
}

/**
 * Train a byte-level BPE tokenizer on a corpus up to target_vocab_size; NULL on error.
 * @param corpus (const char**)
 * @param num_docs (int)
 * @param target_vocab_size (int)
 * @return (CMLTokenizer*)
 */
CMLTokenizer* cml_tokenizer_train(const char** corpus, int num_docs, int target_vocab_size) {
    if (!corpus || num_docs <= 0 || target_vocab_size < 1) {
        LOG_ERROR("cml_tokenizer_train: invalid arguments");
        return NULL;
    }

    char** vocab       = cml_calloc((size_t)target_vocab_size, sizeof(char*));
    char** merge_pairs = cml_calloc((size_t)target_vocab_size, sizeof(char*));
    if (!vocab || !merge_pairs) {
        cml_free(vocab);
        cml_free(merge_pairs);
        return NULL;
    }
    int vocab_size = 0, num_merges = 0;

    int byte_id[256];
    for (int i = 0; i < 256; i++)
        byte_id[i] = -1;
    for (int d = 0; d < num_docs; d++) {
        const char* s = corpus[d];
        if (!s)
            continue;
        for (int i = 0; s[i]; i++) {
            unsigned char c = (unsigned char)s[i];
            if (byte_id[c] < 0 && vocab_size < target_vocab_size) {
                char buf[2]       = {(char)c, '\0'};
                vocab[vocab_size] = cml_strdup(buf);
                byte_id[c]        = vocab_size++;
            }
        }
    }

    BPETrainer trainer = {0};
    BPEHeapItem* heap  = NULL;
    int heap_n = 0, seen = 0;
    bool ok = bpe_trainer_load(&trainer, corpus, num_docs, byte_id);
    while (ok && vocab_size < target_vocab_size) {
        ok       = bpe_push_pairs(&trainer, &heap, &heap_n, seen);
        seen     = trainer.num_pairs;
        int best = ok ? bpe_pop_pair(&trainer, heap, &heap_n) : -1;
        if (best < 0)
            break;
        int a = trainer.pairs[best].a, b = trainer.pairs[best].b;

        size_t na = strlen(vocab[a]), nb = strlen(vocab[b]);
        char* ns = cml_malloc(na + nb + 1);
        if (!ns)
            break;
        memcpy(ns, vocab[a], na);
        memcpy(ns + na, vocab[b], nb + 1);
        char* rule = cml_malloc(na + nb + 2);
        if (!rule) {
            cml_free(ns);
            break;
        }
        memcpy(rule, vocab[a], na);
        rule[na] = ' ';
        memcpy(rule + na + 1, vocab[b], nb + 1);
        int new_id                = vocab_size;
        vocab[vocab_size++]       = ns;
        merge_pairs[num_merges++] = rule;

        ok = bpe_merge_pair(&trainer, best, new_id);
    }
    bpe_trainer_free(&trainer);
    cml_free(heap);

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, merge_pairs, num_merges);

    for (int i = 0; i < vocab_size; i++)
        cml_free(vocab[i]);
    for (int i = 0; i < num_merges; i++)
        cml_free(merge_pairs[i]);
    cml_free(vocab);
    cml_free(merge_pairs);
    return tok;
}
