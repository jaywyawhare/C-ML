#include "ops/ir/graph_cache.h"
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

static CMLGraphCache* g_graph_cache = NULL;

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
 * Plan-cache signature over every node (type, output shape and dtype, arity), matching the
 * positional buffer assignment.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_graph_compute_signature(CMLGraph_t ir) {
    if (!ir || !ir->head)
        return 0;
    uint64_t hash = CML_FNV_OFFSET_BASIS;
    for (struct IRNode* node = ir->head; node; node = node->next) {
        hash = hash_combine(hash, (uint64_t)node->type);
        hash = hash_combine(hash, (uint64_t)node->num_inputs);
        if (node->output) {
            hash = hash_combine(hash, (uint64_t)node->output->dtype);
            hash = hash_combine(hash, (uint64_t)node->output->ndim);
            for (int i = 0; i < node->output->ndim; i++)
                hash = hash_combine(hash, (uint64_t)node->output->shape[i]);
        }
    }
    return hash;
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

static void free_execution_plan_impl(CMLExecutionPlan* plan, bool detach_tensor_buffers);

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
            free_execution_plan_impl(entry->plan, false);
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
        free_execution_plan_impl(oldest_entry->plan, true);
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

    if (cache->count >= cache->max_entries) {
        evict_lru_entry(cache);
    }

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

    plan->nodes          = cml_calloc(plan->num_nodes, sizeof(struct IRNode*));
    plan->buffers        = cml_calloc(plan->num_nodes, sizeof(float*));
    plan->buffer_sizes   = cml_calloc(plan->num_nodes, sizeof(size_t));
    plan->output_tensors = cml_calloc(plan->num_nodes, sizeof(Tensor*));

    if (!plan->nodes || !plan->buffers || !plan->buffer_sizes || !plan->output_tensors) {
        cml_free_execution_plan(plan);
        return NULL;
    }

    struct IRNode* node = ir->head;
    size_t idx          = 0;
    while (node && idx < plan->num_nodes) {
        plan->nodes[idx] = node;

        if (node->output && node->output->numel > 0 && node->output->owns_data &&
            (int)node->output->dtype >= 0 && (int)node->output->dtype < 32 &&
            node->output->numel < ((size_t)1 << 40)) {
            size_t nbytes = (size_t)node->output->numel * cml_dtype_size(node->output->dtype);
            plan->buffer_sizes[idx] = nbytes;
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

    plan->signature = cml_graph_compute_signature(ir);
    plan->valid     = true;

    return plan;
}

/**
 * Free a plan; when @p detach_tensor_buffers, also unbind buffers still owned
 * by their output tensors before releasing them.
 * @param plan (CMLExecutionPlan*)
 * @param detach_tensor_buffers (bool)
 * @return (void)
 */
static void free_execution_plan_impl(CMLExecutionPlan* plan, bool detach_tensor_buffers) {
    if (!plan)
        return;

    if (plan->buffers) {
        for (size_t i = 0; i < plan->num_nodes; i++) {
            if (plan->buffers[i]) {
                Tensor* t = plan->output_tensors ? plan->output_tensors[i] : NULL;
                if (t && t->plan_slot == &plan->output_tensors[i])
                    t->plan_slot = NULL;
                if (detach_tensor_buffers) {
                    if (t && t->data == plan->buffers[i]) {
                        void* owned = cml_malloc(plan->buffer_sizes[i]);
                        if (owned) {
                            memcpy(owned, plan->buffers[i], plan->buffer_sizes[i]);
                            t->data      = owned;
                            t->owns_data = true;
                        } else {
                            t->data        = NULL;
                            t->is_executed = false;
                        }
                    }
                }
                cml_aligned_free(plan->buffers[i]);
            }
        }
        cml_free(plan->buffers);
    }

    cml_free(plan->output_tensors);
    cml_free(plan->nodes);
    cml_free(plan->buffer_sizes);
    cml_free(plan);
}

/**
 * Free an execution plan, detaching its buffers from output tensors.
 * @param plan (CMLExecutionPlan*)
 * @return (void)
 */
void cml_free_execution_plan(CMLExecutionPlan* plan) { free_execution_plan_impl(plan, true); }

/**
 * True when @p in reaches @p out's elements as in[i % numel]: same size, scalar, or a trailing-dim
 * tile.
 * @param in (const Tensor*)
 * @param out (const Tensor*)
 * @return (bool)
 */
static bool fast_bcast_ok(const Tensor* in, const Tensor* out) {
    if (!in || !out || in->dtype != DTYPE_FLOAT32)
        return false;
    if (in->numel == out->numel || in->numel == 1)
        return true;
    if (!in->shape || !out->shape || in->ndim <= 0 || in->ndim > out->ndim || in->numel == 0)
        return false;
    for (int i = 0; i < in->ndim; i++)
        if (in->shape[i] != out->shape[out->ndim - in->ndim + i])
            return false;
    return true;
}

/**
 * Fast-path CPU execution of a single supported node into @p out_buf;
 * returns -1 for unhandled op types.
 * @param node (struct IRNode*)
 * @param out_buf (float*)
 * @return (int)
 */
int cml_execute_node_fast(struct IRNode* node, float* out_buf) {
    if (!node || !out_buf || !node->output || node->output->dtype != DTYPE_FLOAT32 ||
        cml_ir_node_host_fused(node))
        return -1;
    for (int k = 0; k < node->num_inputs; k++)
        if (!node->inputs || !node->inputs[k] || !fast_bcast_ok(node->inputs[k], node->output))
            if (node->type != UOP_MATMUL && node->type != UOP_LINEAR && node->type != UOP_SUM &&
                node->type != UOP_MEAN && node->type != UOP_MAX_REDUCE)
                return -1;

    float* in1   = NULL;
    float* in2   = NULL;
    size_t in1_n = 0, in2_n = 0;
    size_t out_n = node->output ? node->output->numel : 0;

    if (node->num_inputs >= 1 && node->inputs[0]) {
        in1   = (float*)node->inputs[0]->data;
        in1_n = node->inputs[0]->numel;
    }
    if (node->num_inputs >= 2 && node->inputs[1]) {
        in2   = (float*)node->inputs[1]->data;
        in2_n = node->inputs[1]->numel;
    }

    switch (node->type) {
    case UOP_ADD:
        if (!in1 || !in2)
            return -1;
        if (in1_n == in2_n && in1_n == out_n) {
            simd_add_f32(in1, in2, out_buf, out_n);
        } else {
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] = in1[in1_n == 1 ? 0 : i % in1_n] + in2[in2_n == 1 ? 0 : i % in2_n];
            }
        }
        break;

    case UOP_SUB:
        if (!in1 || !in2)
            return -1;
        if (in1_n == in2_n && in1_n == out_n) {
            simd_sub_f32(in1, in2, out_buf, out_n);
        } else {
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] = in1[in1_n == 1 ? 0 : i % in1_n] - in2[in2_n == 1 ? 0 : i % in2_n];
            }
        }
        break;

    case UOP_MUL:
        if (!in1 || !in2)
            return -1;
        if (in1_n == in2_n && in1_n == out_n) {
            simd_mul_f32(in1, in2, out_buf, out_n);
        } else {
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] = in1[in1_n == 1 ? 0 : i % in1_n] * in2[in2_n == 1 ? 0 : i % in2_n];
            }
        }
        break;

    case UOP_DIV:
        if (!in1 || !in2)
            return -1;
        if (in1_n == in2_n && in1_n == out_n) {
            simd_div_f32(in1, in2, out_buf, out_n);
        } else {
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] = in1[in1_n == 1 ? 0 : i % in1_n] / in2[in2_n == 1 ? 0 : i % in2_n];
            }
        }
        break;

    case UOP_NEG:
        if (!in1)
            return -1;
        simd_neg_f32(in1, out_buf, out_n);
        break;

    case UOP_EXP:
        if (!in1)
            return -1;
        simd_exp_f32(in1, out_buf, out_n);
        break;

    case UOP_LOG:
        if (!in1)
            return -1;
        simd_log_f32(in1, out_buf, out_n);
        break;

    case UOP_SQRT:
        if (!in1)
            return -1;
        simd_sqrt_f32(in1, out_buf, out_n);
        break;

    case UOP_ABS:
        if (!in1)
            return -1;
        simd_abs_f32(in1, out_buf, out_n);
        break;

    case UOP_SIGMOID:
        if (!in1)
            return -1;
        simd_sigmoid_f32(in1, out_buf, out_n);
        break;

    case UOP_TANH:
        if (!in1)
            return -1;
        simd_tanh_f32(in1, out_buf, out_n);
        break;

    case UOP_MATMUL: {
        if (!in1 || !in2)
            return -1;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim != 2 || b->ndim != 2 || a->dtype != DTYPE_FLOAT32 || b->dtype != DTYPE_FLOAT32)
            return -1;

        int M = a->shape[a->ndim - 2];
        int K = a->shape[a->ndim - 1];
        int N = b->shape[b->ndim - 1];
        if (b->shape[0] != K || out_n != (size_t)M * (size_t)N)
            return -1;

        memset(out_buf, 0, out_n * sizeof(float));

        CMLBlasContext* blas = cml_blas_get_context();
        if (blas && blas->initialized) {
            if (cml_blas_sgemm(blas, in1, in2, out_buf, M, N, K, 1.0f, 0.0f) == 0) {
                break;
            }
        }

        const int BLOCK = 32;
        for (int i0 = 0; i0 < M; i0 += BLOCK) {
            for (int j0 = 0; j0 < N; j0 += BLOCK) {
                for (int k0 = 0; k0 < K; k0 += BLOCK) {
                    int i_end = (i0 + BLOCK < M) ? i0 + BLOCK : M;
                    int j_end = (j0 + BLOCK < N) ? j0 + BLOCK : N;
                    int k_end = (k0 + BLOCK < K) ? k0 + BLOCK : K;
                    for (int i = i0; i < i_end; i++) {
                        for (int k = k0; k < k_end; k++) {
                            float a_ik = in1[i * K + k];
                            for (int j = j0; j < j_end; j++) {
                                out_buf[i * N + j] += a_ik * in2[k * N + j];
                            }
                        }
                    }
                }
            }
        }
        break;
    }

    case UOP_LINEAR: {
        if (!in1 || !in2)
            return -1;
        Tensor* input_t  = node->inputs[0];
        Tensor* weight_t = node->inputs[1];
        if (!input_t || !weight_t || input_t->ndim < 2 || weight_t->ndim != 2 ||
            input_t->dtype != DTYPE_FLOAT32 || weight_t->dtype != DTYPE_FLOAT32)
            return -1;
        int K = input_t->shape[input_t->ndim - 1];
        int N = weight_t->shape[0];
        if (K <= 0 || weight_t->shape[1] != K || out_n != (input_t->numel / (size_t)K) * N)
            return -1;
        if (node->num_inputs >= 3 && node->inputs[2] &&
            (node->inputs[2]->dtype != DTYPE_FLOAT32 || node->inputs[2]->numel != (size_t)N))
            return -1;
        size_t total_rows    = input_t->numel / (size_t)K;
        CMLBlasContext* blas = cml_blas_get_context();
        if (blas && blas->initialized) {
            cml_blas_sgemm_ex(blas, in1, in2, out_buf, (int)total_rows, N, K, 1.0f, 0.0f, false,
                              true);
        } else {
            memset(out_buf, 0, out_n * sizeof(float));
            for (size_t m = 0; m < total_rows; m++)
                for (int n = 0; n < N; n++) {
                    float s = 0.0f;
                    for (int k = 0; k < K; k++)
                        s += in1[m * (size_t)K + k] * in2[n * K + k];
                    out_buf[m * (size_t)N + n] = s;
                }
        }
        if (node->num_inputs >= 3 && node->inputs[2] && node->inputs[2]->data) {
            float* bias = (float*)node->inputs[2]->data;
            for (size_t m = 0; m < total_rows; m++)
                for (int n = 0; n < N; n++)
                    out_buf[m * (size_t)N + n] += bias[n];
        }
        break;
    }

    case UOP_SUM: {
        if (!in1 || node->inputs[0]->dtype != DTYPE_FLOAT32)
            return -1;
        ReduceParams* params = (ReduceParams*)node->params;
        if (params && params->num_dims > 0)
            return -1;
        out_buf[0] = simd_sum_float(in1, in1_n);
        break;
    }

    case UOP_MAX: {
        if (!in1 || !in2)
            return -1;
        for (size_t i = 0; i < out_n; i++) {
            float v1   = in1[in1_n == 1 ? 0 : i % in1_n];
            float v2   = in2[in2_n == 1 ? 0 : i % in2_n];
            out_buf[i] = ((v1 != v1) || (v2 != v2)) ? (v1 + v2) : (v1 > v2 ? v1 : v2);
        }
        break;
    }

    case UOP_RESHAPE:
    case UOP_EXPAND:
        if (!in1 || (node->type == UOP_RESHAPE && in1_n != out_n))
            return -1;
        if (in1_n == out_n) {
            memcpy(out_buf, in1, out_n * sizeof(float));
        } else if (in1_n == 1) {
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] = in1[0];
            }
        } else {
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] = in1[i % in1_n];
            }
        }
        break;

    case UOP_CMPLT:
        if (!in1 || !in2)
            return -1;
        for (size_t i = 0; i < out_n; i++) {
            float v1   = in1[in1_n == 1 ? 0 : i % in1_n];
            float v2   = in2[in2_n == 1 ? 0 : i % in2_n];
            out_buf[i] = v1 < v2 ? 1.0f : 0.0f;
        }
        break;

    case UOP_RECIP:
        if (!in1)
            return -1;
        for (size_t i = 0; i < out_n; i++) {
            out_buf[i] = 1.0f / in1[i % in1_n];
        }
        break;

    case UOP_MEAN: {
        if (!in1 || node->inputs[0]->dtype != DTYPE_FLOAT32)
            return -1;
        ReduceParams* params = (ReduceParams*)node->params;
        if (params && params->num_dims > 0)
            return -1;
        if (!params || params->num_dims == 0) {
            float sum = 0.0f;
            for (size_t i = 0; i < in1_n; i++) {
                sum += in1[i];
            }
            out_buf[0] = sum / (float)in1_n;
        } else {
            memset(out_buf, 0, out_n * sizeof(float));
            for (size_t i = 0; i < in1_n; i++) {
                out_buf[i % out_n] += in1[i];
            }
            float scale = (float)in1_n / (float)out_n;
            for (size_t i = 0; i < out_n; i++) {
                out_buf[i] /= scale;
            }
        }
        break;
    }

    case UOP_MAX_REDUCE: {
        if (!in1 || in1_n == 0 || node->inputs[0]->dtype != DTYPE_FLOAT32 || out_n != 1)
            return -1;
        float max_val = in1[0];
        for (size_t i = 1; i < in1_n; i++) {
            if (in1[i] != in1[i] || in1[i] > max_val)
                max_val = in1[i];
        }
        out_buf[0] = max_val;
        break;
    }

    case UOP_WHERE: {
        if (node->num_inputs < 3 || !node->inputs[0] || !node->inputs[1] || !node->inputs[2])
            return -1;
        float* cond = (float*)node->inputs[0]->data;
        float* a    = (float*)node->inputs[1]->data;
        float* b    = (float*)node->inputs[2]->data;
        if (!cond || !a || !b)
            return -1;
        size_t cond_n = node->inputs[0]->numel;
        size_t a_n    = node->inputs[1]->numel;
        size_t b_n    = node->inputs[2]->numel;
        for (size_t i = 0; i < out_n; i++) {
            float c    = cond[cond_n == 1 ? 0 : i % cond_n];
            out_buf[i] = (c != 0.0f) ? a[a_n == 1 ? 0 : i % a_n] : b[b_n == 1 ? 0 : i % b_n];
        }
        break;
    }

    default:
        LOG_WARNING("Unhandled op in fast path: %d", node->type);
        return -1;
    }

    return 0;
}

/**
 * Execute every node of a cached plan into its preallocated buffers.
 * @param plan (CMLExecutionPlan*)
 * @param inputs (Tensor**)
 * @param num_inputs (size_t)
 * @return (int)
 */
int cml_execute_plan(CMLExecutionPlan* plan, Tensor** inputs, size_t num_inputs) {
    if (!plan || !plan->valid)
        return -1;

    (void)inputs;
    (void)num_inputs;

    for (size_t i = 0; i < plan->num_nodes; i++) {
        struct IRNode* node = plan->nodes[i];
        float* out_buf      = plan->buffers[i];

        int ret = cml_execute_node_fast(node, out_buf);
        if (ret != 0) {
            LOG_ERROR("Failed to execute node %zu (type %d)", i, node->type);
            return -1;
        }

        if (node->output) {
            node->output->data        = out_buf;
            node->output->is_executed = true;
        }
    }

    return 0;
}

/**
 * Lazily-created process-wide default graph cache.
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
            free_execution_plan_impl(entry->plan, false);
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
