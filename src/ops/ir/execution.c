#include "ops/ir/ir.h"
#include "ops/ir/execution.h"
#include "ops/ir/export.h"
#include "ops/uops.h"
#include "optim/kernels.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/execution_typed.h"
#include "core/error_stack.h"
#include "tensor/dtype_access.h"
#include "ops/ir/gpu/lds_tiling.h"
#include "ops/ir/gpu/amx.h"
#include "ops/ir/rangeify.h"
#include "ops/ir/index_map.h"

#include "ops/ir/tiny_jit.h"
#include "ops/ir/graph_cache.h"
#include "ops/ir/schedule.h"
#include "core/logging.h"
#include "core/cml_flags.h"
#ifdef CML_HAS_LLVM_BACKEND
#include "ops/ir/llvm/llvm_backend.h"
#include "ops/ir/aot.h"
#endif
#ifdef CML_HAS_VULKAN
#include "ops/ir/gpu/vulkan_backend.h"
#endif
#include "backend/blas.h"
#include "backend/threadpool.h"
#include "backend/device.h"
#include "ops/simd_utils.h"
#include "ops/simd_math.h"
#include "ops/winograd.h"
#include "ops/ir/dispatch.h"
#include "ops/ir/flamegraph.h"
#include "backend/profiling.h"
#include "ops/ir/cpu_lazy_materialize.h"
#include "core/gguf_quant.h"
#include "core/quantization.h"
#include "alloc/tlsf_alloc.h"
#include "alloc/cml_allocator.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <strings.h>
#include <math.h>

#ifdef __SSE__
#include <xmmintrin.h>
#include <emmintrin.h>
#endif

#ifdef __AVX__
#include <immintrin.h>
#include "alloc/cml_allocator.h"
#endif

static CMLBlasContext* g_exec_blas_ctx = NULL;

#ifdef CML_HAS_LLVM_BACKEND
static CMLLLVMBackend* g_llvm_backend     = NULL;
static pthread_once_t g_llvm_backend_once = PTHREAD_ONCE_INIT;
static int g_jit_flags_enabled            = 1;

/**
 * Create the LLVM backend and read the JIT flags; runs once per process.
 * @return (void)
 */
static void llvm_backend_once(void) {
    g_llvm_backend = cml_llvm_backend_init();
    if (cml_flag_enabled(CML_FLAG_DISABLE_JIT) || cml_flag(CML_FLAG_JIT) == 0 ||
        cml_flag_enabled(CML_FLAG_VALIDATE_WITH_CPU))
        g_jit_flags_enabled = 0;
}

/**
 * Return the process-wide LLVM JIT backend, initializing it on first use.
 * @return (CMLLLVMBackend*)
 */
CMLLLVMBackend* cml_get_llvm_backend(void) {
    pthread_once(&g_llvm_backend_once, llvm_backend_once);
    return g_llvm_backend;
}

#endif

#ifdef CML_HAS_VULKAN
/**
 * Whether USE_VULKAN=1 routes supported float32 nodes to the Vulkan backend; read once.
 * @return (int)
 */
static int cml_ir_use_vulkan(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("USE_VULKAN");
        cached        = (e && e[0] == '1') ? 1 : 0;
    }
    return cached;
}
#endif

#define BUFFER_CACHE_MIN_BUCKET 6
#define BUFFER_CACHE_MAX_BUCKET 26
#define BUFFER_CACHE_NUM_BUCKETS (BUFFER_CACHE_MAX_BUCKET - BUFFER_CACHE_MIN_BUCKET + 1)
#define BUFFER_CACHE_MAX_PER_BUCKET 32

typedef struct CachedBuffer {
    struct CachedBuffer* next;
} CachedBuffer;

#define BUCKET_SIZE(i) ((size_t)1 << ((i) + BUFFER_CACHE_MIN_BUCKET))

typedef struct {
    CachedBuffer* free_list;
    int count;
} BufferBucket;

typedef struct {
    BufferBucket buckets[BUFFER_CACHE_NUM_BUCKETS];
    size_t cache_hits;
    size_t cache_misses;
    size_t bytes_cached;
    size_t bytes_allocated;
} BufferCache;

static BufferCache g_buffer_cache        = {0};
static CMLTLSFAllocator* g_exec_tlsf     = NULL;
static bool g_exec_tlsf_destroyed        = false;
static pthread_mutex_t g_exec_alloc_lock = PTHREAD_MUTEX_INITIALIZER;
static uintptr_t g_retired_pool_lo       = 0;
static uintptr_t g_retired_pool_hi       = 0;

/**
 * Allocate from the shared TLSF execution pool, falling back to malloc on exhaustion.
 * @param size (size_t)
 * @return (void*)
 */
static void* exec_pool_alloc(size_t size) {
    pthread_mutex_lock(&g_exec_alloc_lock);
    if (!g_exec_tlsf && !g_exec_tlsf_destroyed) {
        g_exec_tlsf = cml_tlsf_create(256u * 1024u * 1024u);
    }
    void* ptr = g_exec_tlsf ? cml_tlsf_alloc(g_exec_tlsf, size) : NULL;
    pthread_mutex_unlock(&g_exec_alloc_lock);
    if (ptr)
        return ptr;
    return malloc(size);
}

/**
 * Return a buffer to the TLSF pool, or free() it when it came from the malloc fallback.
 * @param ptr (void*)
 * @param size (size_t)
 * @return (void)
 */
static void exec_pool_free(void* ptr, size_t size) {
    (void)size;
    if (!ptr)
        return;
    pthread_mutex_lock(&g_exec_alloc_lock);
    if (g_exec_tlsf && g_exec_tlsf->pool && (char*)ptr >= (char*)g_exec_tlsf->pool &&
        (char*)ptr < (char*)g_exec_tlsf->pool + g_exec_tlsf->pool_size) {
        cml_tlsf_free(g_exec_tlsf, ptr);
        pthread_mutex_unlock(&g_exec_alloc_lock);
        return;
    }
    bool retired = (uintptr_t)ptr >= g_retired_pool_lo && (uintptr_t)ptr < g_retired_pool_hi;
    pthread_mutex_unlock(&g_exec_alloc_lock);
    if (!retired)
        free(ptr);
}

/**
 * Map an allocation size to its power-of-two cache bucket index, or -1 if too small/large.
 * @param size (size_t)
 * @return (int)
 */
static int get_bucket_index(size_t size) {
    if (size == 0)
        return -1;

    int bucket = 0;
    size_t s   = size - 1;
    while (s > 0) {
        s >>= 1;
        bucket++;
    }

    if (bucket < BUFFER_CACHE_MIN_BUCKET)
        bucket = BUFFER_CACHE_MIN_BUCKET;
    if (bucket > BUFFER_CACHE_MAX_BUCKET)
        return -1;

    return bucket - BUFFER_CACHE_MIN_BUCKET;
}

/**
 * Allocate a scratch buffer, reusing a cached same-bucket buffer when available.
 * @param size (size_t)
 * @return (void*)
 */
void* cml_buffer_cache_alloc(size_t size) {
    if (size == 0)
        return NULL;

    int bucket_idx = get_bucket_index(size);
    if (bucket_idx < 0) {
        pthread_mutex_lock(&g_exec_alloc_lock);
        g_buffer_cache.cache_misses++;
        g_buffer_cache.bytes_allocated += size;
        pthread_mutex_unlock(&g_exec_alloc_lock);
        return exec_pool_alloc(size);
    }

    pthread_mutex_lock(&g_exec_alloc_lock);
    BufferBucket* bucket = &g_buffer_cache.buckets[bucket_idx];

    if (bucket->free_list) {
        CachedBuffer* cached = bucket->free_list;
        bucket->free_list    = cached->next;
        bucket->count--;
        g_buffer_cache.cache_hits++;
        g_buffer_cache.bytes_cached -= BUCKET_SIZE(bucket_idx);
        pthread_mutex_unlock(&g_exec_alloc_lock);
        return cached;
    }

    g_buffer_cache.cache_misses++;
    size_t alloc_size = BUCKET_SIZE(bucket_idx);
    g_buffer_cache.bytes_allocated += alloc_size;
    pthread_mutex_unlock(&g_exec_alloc_lock);
    return exec_pool_alloc(alloc_size);
}

/**
 * Return a buffer to its size bucket's free list (or to the pool when the bucket is full).
 * @param ptr (void*)
 * @param size (size_t)
 * @return (void)
 */
void cml_buffer_cache_free(void* ptr, size_t size) {
    if (!ptr)
        return;

    int bucket_idx = get_bucket_index(size);
    if (bucket_idx < 0) {
        exec_pool_free(ptr, size);
        return;
    }

    pthread_mutex_lock(&g_exec_alloc_lock);
    BufferBucket* bucket = &g_buffer_cache.buckets[bucket_idx];

    if (bucket->count >= BUFFER_CACHE_MAX_PER_BUCKET) {
        pthread_mutex_unlock(&g_exec_alloc_lock);
        exec_pool_free(ptr, BUCKET_SIZE(bucket_idx));
        return;
    }

    CachedBuffer* cached = ptr;
    cached->next         = bucket->free_list;
    bucket->free_list    = cached;
    bucket->count++;
    g_buffer_cache.bytes_cached += BUCKET_SIZE(bucket_idx);
    pthread_mutex_unlock(&g_exec_alloc_lock);
}

/**
 * Release all cached buffers back to the pool; the TLSF pool itself is kept alive.
 * @return (void)
 */
void cml_cleanup_buffer_cache(void) {
    CachedBuffer* lists[BUFFER_CACHE_NUM_BUCKETS];
    pthread_mutex_lock(&g_exec_alloc_lock);
    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        lists[i]                            = g_buffer_cache.buckets[i].free_list;
        g_buffer_cache.buckets[i].free_list = NULL;
        g_buffer_cache.buckets[i].count     = 0;
    }
    g_buffer_cache.bytes_cached = 0;
    pthread_mutex_unlock(&g_exec_alloc_lock);

    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        CachedBuffer* current = lists[i];
        while (current) {
            CachedBuffer* next = current->next;
            exec_pool_free(current, BUCKET_SIZE(i));
            current = next;
        }
    }
}

/**
 * Destroy the TLSF execution pool; call only after all tensors backed by it are freed.
 * @return (void)
 */
void cml_exec_pool_shutdown(void) {
    pthread_mutex_lock(&g_exec_alloc_lock);
    if (g_exec_tlsf) {
        if (g_exec_tlsf->pool) {
            g_retired_pool_lo = (uintptr_t)g_exec_tlsf->pool;
            g_retired_pool_hi = g_retired_pool_lo + g_exec_tlsf->pool_size;
        }
        cml_tlsf_destroy(g_exec_tlsf);
        g_exec_tlsf           = NULL;
        g_exec_tlsf_destroyed = true;
    }
    pthread_mutex_unlock(&g_exec_alloc_lock);
}

/**
 * Print buffer-cache hit rate and occupancy to stdout.
 * @return (void)
 */
void cml_print_buffer_cache_stats(void) {
    pthread_mutex_lock(&g_exec_alloc_lock);
    size_t total_cached = 0;
    int total_buffers   = 0;
    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        if (g_buffer_cache.buckets[i].count > 0) {
            total_buffers += g_buffer_cache.buckets[i].count;
            total_cached += (size_t)g_buffer_cache.buckets[i].count * BUCKET_SIZE(i);
        }
    }
    size_t hits   = g_buffer_cache.cache_hits;
    size_t misses = g_buffer_cache.cache_misses;
    size_t alloc  = g_buffer_cache.bytes_allocated;
    pthread_mutex_unlock(&g_exec_alloc_lock);

    size_t total_requests = hits + misses;
    float hit_rate = total_requests > 0 ? (100.0f * (float)hits / (float)total_requests) : 0.0f;

    printf("Buffer Cache Stats:\n");
    printf("  Cache hits:    %zu\n", hits);
    printf("  Cache misses:  %zu\n", misses);
    printf("  Hit rate:      %.1f%%\n", hit_rate);
    printf("  Cached now:    %d buffers (%.2f KB)\n", total_buffers, total_cached / 1024.0f);
    printf("  Total alloc:   %.2f KB\n", alloc / 1024.0f);
}

/**
 * Return the shared BLAS context, initializing acceleration on first use.
 * @return (CMLBlasContext*)
 */
CMLBlasContext* get_blas_context(void) {
    if (!g_exec_blas_ctx) {
        g_exec_blas_ctx = cml_blas_init();
        if (g_exec_blas_ctx) {
            LOG_INFO("BLAS acceleration enabled: %s", cml_blas_get_library_name(g_exec_blas_ctx));
        }
    }
    return g_exec_blas_ctx;
}

#ifdef __SSE__
static inline void wino_f23_input_transform(const float d[16], float V[16]) {
    __m128 d0 = _mm_loadu_ps(&d[0]);
    __m128 d1 = _mm_loadu_ps(&d[4]);
    __m128 d2 = _mm_loadu_ps(&d[8]);
    __m128 d3 = _mm_loadu_ps(&d[12]);

    __m128 t0 = _mm_sub_ps(d0, d2);
    __m128 t1 = _mm_add_ps(d1, d2);
    __m128 t2 = _mm_sub_ps(d2, d1);
    __m128 t3 = _mm_sub_ps(d1, d3);

    _MM_TRANSPOSE4_PS(t0, t1, t2, t3);

    __m128 v0 = _mm_sub_ps(t0, t2);
    __m128 v1 = _mm_add_ps(t1, t2);
    __m128 v2 = _mm_sub_ps(t2, t1);
    __m128 v3 = _mm_sub_ps(t1, t3);

    _MM_TRANSPOSE4_PS(v0, v1, v2, v3);

    _mm_storeu_ps(&V[0], v0);
    _mm_storeu_ps(&V[4], v1);
    _mm_storeu_ps(&V[8], v2);
    _mm_storeu_ps(&V[12], v3);
}
#else
static inline void wino_f23_input_transform(const float d[16], float V[16]) {
    float t[16];
    for (int j = 0; j < 4; j++) {
        t[0 * 4 + j] = d[0 * 4 + j] - d[2 * 4 + j];
        t[1 * 4 + j] = d[1 * 4 + j] + d[2 * 4 + j];
        t[2 * 4 + j] = -d[1 * 4 + j] + d[2 * 4 + j];
        t[3 * 4 + j] = d[1 * 4 + j] - d[3 * 4 + j];
    }
    for (int i = 0; i < 4; i++) {
        V[i * 4 + 0] = t[i * 4 + 0] - t[i * 4 + 2];
        V[i * 4 + 1] = t[i * 4 + 1] + t[i * 4 + 2];
        V[i * 4 + 2] = -t[i * 4 + 1] + t[i * 4 + 2];
        V[i * 4 + 3] = t[i * 4 + 1] - t[i * 4 + 3];
    }
}
#endif

/**
 * Compute the Winograd F(2,3) weight transform U = G * g * G^T of a 3x3 filter.
 * @param g (const float[9])
 * @param U (float[16])
 * @return (void)
 */
static inline void wino_f23_weight_transform(const float g[9], float U[16]) {
    float t[12];
    for (int j = 0; j < 3; j++) {
        t[0 * 3 + j] = g[0 * 3 + j];
        t[1 * 3 + j] = 0.5f * (g[0 * 3 + j] + g[1 * 3 + j] + g[2 * 3 + j]);
        t[2 * 3 + j] = 0.5f * (g[0 * 3 + j] - g[1 * 3 + j] + g[2 * 3 + j]);
        t[3 * 3 + j] = g[2 * 3 + j];
    }
    for (int i = 0; i < 4; i++) {
        U[i * 4 + 0] = t[i * 3 + 0];
        U[i * 4 + 1] = 0.5f * (t[i * 3 + 0] + t[i * 3 + 1] + t[i * 3 + 2]);
        U[i * 4 + 2] = 0.5f * (t[i * 3 + 0] - t[i * 3 + 1] + t[i * 3 + 2]);
        U[i * 4 + 3] = t[i * 3 + 2];
    }
}

#ifdef __SSE__
static inline void wino_f23_output_transform(const float M[16], float Y[4]) {
    __m128 m0 = _mm_loadu_ps(&M[0]);
    __m128 m1 = _mm_loadu_ps(&M[4]);
    __m128 m2 = _mm_loadu_ps(&M[8]);
    __m128 m3 = _mm_loadu_ps(&M[12]);

    __m128 t0 = _mm_add_ps(_mm_add_ps(m0, m1), m2);
    __m128 t1 = _mm_sub_ps(_mm_sub_ps(m1, m2), m3);

    float t0v[4], t1v[4];
    _mm_storeu_ps(t0v, t0);
    _mm_storeu_ps(t1v, t1);
    Y[0] = t0v[0] + t0v[1] + t0v[2];
    Y[1] = t0v[1] - t0v[2] - t0v[3];
    Y[2] = t1v[0] + t1v[1] + t1v[2];
    Y[3] = t1v[1] - t1v[2] - t1v[3];
}
#else
static inline void wino_f23_output_transform(const float M[16], float Y[4]) {
    float t[8];
    for (int j = 0; j < 4; j++) {
        t[0 * 4 + j] = M[0 * 4 + j] + M[1 * 4 + j] + M[2 * 4 + j];
        t[1 * 4 + j] = M[1 * 4 + j] - M[2 * 4 + j] - M[3 * 4 + j];
    }
    Y[0] = t[0] + t[1] + t[2];
    Y[1] = t[1] - t[2] - t[3];
    Y[2] = t[4] + t[5] + t[6];
    Y[3] = t[5] - t[6] - t[7];
}
#endif

/**
 * Flag a node and its output as executed.
 * @param node (struct IRNode*)
 * @return (int) - always 0
 */
static int mark_executed(struct IRNode* node) {
    node->is_executed         = true;
    node->output->is_executed = true;
    return 0;
}

/**
 * Read element i of an index tensor of any integer or float dtype as an int.
 * @param t (const Tensor*)
 * @param i (size_t)
 * @return (int)
 */
static int cml_index_read(const Tensor* t, size_t i) {
    const void* d = t ? t->data : NULL;
    if (!d)
        return 0;
    switch (t->dtype) {
    case DTYPE_INT32:
        return ((const int32_t*)d)[i];
    case DTYPE_INT64:
        return (int)((const int64_t*)d)[i];
    case DTYPE_INT16:
        return ((const int16_t*)d)[i];
    case DTYPE_INT8:
        return ((const int8_t*)d)[i];
    case DTYPE_UINT8:
        return (int)((const uint8_t*)d)[i];
    case DTYPE_UINT16:
        return (int)((const uint16_t*)d)[i];
    case DTYPE_UINT32:
        return (int)((const uint32_t*)d)[i];
    case DTYPE_FLOAT64:
        return (int)((const double*)d)[i];
    case DTYPE_FLOAT32:
    default:
        return (int)((const float*)d)[i];
    }
}

#define WINO_BLOCK 64

typedef struct {
    const float *input, *bias, *U;
    float* output;
    int in_channels, out_channels, H, W, out_h, out_w, pad_h, pad_w, groups, tiles_h, tiles_w;
    size_t total_tiles;
    atomic_bool failed;
} WinoJob;

/**
 * M = U * V for one Winograd point, with rows of WINO_BLOCK tiles.
 * @param U (const float*) - [oc, ic]
 * @param V (const float*) - [ic, WINO_BLOCK]
 * @param M (float*) - [oc, WINO_BLOCK]
 * @param oc (int)
 * @param ic (int)
 * @return (void)
 */
static void wino_point_matmul(const float* restrict U, const float* restrict V, float* restrict M,
                              int oc, int ic) {
    for (int o = 0; o < oc; o++) {
        const float* u    = U + (size_t)o * ic;
        float* restrict m = M + (size_t)o * WINO_BLOCK;
        memset(m, 0, WINO_BLOCK * sizeof(float));
        int k = 0;
        for (; k + 4 <= ic; k += 4) {
            const float* v = V + (size_t)k * WINO_BLOCK;
            for (int t = 0; t < WINO_BLOCK; t++)
                m[t] += u[k] * v[t] + u[k + 1] * v[WINO_BLOCK + t] +
                        u[k + 2] * v[2 * WINO_BLOCK + t] + u[k + 3] * v[3 * WINO_BLOCK + t];
        }
        for (; k < ic; k++)
            for (int t = 0; t < WINO_BLOCK; t++)
                m[t] += u[k] * V[(size_t)k * WINO_BLOCK + t];
    }
}

/**
 * Transform, multiply and write back blocks [start, end) of WINO_BLOCK tiles.
 * @param data (void*) - WinoJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void wino_task(void* data, size_t start, size_t end) {
    WinoJob* job = data;
    int ic_pg = job->in_channels / job->groups, oc_pg = job->out_channels / job->groups;
    int H = job->H, W = job->W, out_h = job->out_h, out_w = job->out_w;
    size_t per_image = (size_t)job->tiles_h * job->tiles_w;
    float* V         = cml_calloc((size_t)16 * (ic_pg + oc_pg) * WINO_BLOCK, sizeof(float));
    if (!V) {
        atomic_store(&job->failed, true);
        return;
    }
    float* M = V + (size_t)16 * ic_pg * WINO_BLOCK;

    for (size_t blk = start; blk < end; blk++) {
        size_t first = blk * WINO_BLOCK;
        int tiles =
            (int)(job->total_tiles - first < WINO_BLOCK ? job->total_tiles - first : WINO_BLOCK);
        for (int g = 0; g < job->groups; g++) {
            for (int t = 0; t < tiles; t++) {
                size_t b = (first + t) / per_image, tile = (first + t) % per_image;
                int top     = (int)(tile / job->tiles_w) * 2 - job->pad_h;
                int left    = (int)(tile % job->tiles_w) * 2 - job->pad_w;
                bool inside = top >= 0 && left >= 0 && top + 4 <= H && left + 4 <= W;
                for (int ic = 0; ic < ic_pg; ic++) {
                    const float* plane =
                        job->input + ((b * job->in_channels + (size_t)g * ic_pg + ic) * H) * W;
                    float d[16], v[16];
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) {
                            int y = top + i, x = left + j;
                            d[i * 4 + j] = inside || (y >= 0 && y < H && x >= 0 && x < W)
                                               ? plane[(size_t)y * W + x]
                                               : 0.0f;
                        }
                    wino_f23_input_transform(d, v);
                    for (int p = 0; p < 16; p++)
                        V[((size_t)p * ic_pg + ic) * WINO_BLOCK + t] = v[p];
                }
            }

            const float* U = job->U + (size_t)g * 16 * oc_pg * ic_pg;
            for (int p = 0; p < 16; p++)
                wino_point_matmul(U + (size_t)p * oc_pg * ic_pg, V + (size_t)p * ic_pg * WINO_BLOCK,
                                  M + (size_t)p * oc_pg * WINO_BLOCK, oc_pg, ic_pg);

            for (int t = 0; t < tiles; t++) {
                size_t b = (first + t) / per_image, tile = (first + t) % per_image;
                int row = (int)(tile / job->tiles_w) * 2, col = (int)(tile % job->tiles_w) * 2;
                for (int oc = 0; oc < oc_pg; oc++) {
                    int channel = g * oc_pg + oc;
                    float m[16], y[4];
                    for (int p = 0; p < 16; p++)
                        m[p] = M[((size_t)p * oc_pg + oc) * WINO_BLOCK + t];
                    wino_f23_output_transform(m, y);
                    float bias = job->bias ? job->bias[channel] : 0.0f;
                    float* plane =
                        job->output + ((b * job->out_channels + channel) * out_h) * out_w;
                    for (int i = 0; i < 2 && row + i < out_h; i++)
                        for (int j = 0; j < 2 && col + j < out_w; j++)
                            plane[(size_t)(row + i) * out_w + col + j] = y[i * 2 + j] + bias;
                }
            }
        }
    }
    cml_free(V);
}

/**
 * Winograd F(2,3) conv2d over cache-sized blocks of tiles, spread across the thread pool.
 * @param input (const float*)
 * @param weight (const float*)
 * @param bias (const float*)
 * @param output (float*)
 * @param batch (int)
 * @param in_channels (int)
 * @param out_channels (int)
 * @param H (int)
 * @param W (int)
 * @param pad_h (int)
 * @param pad_w (int)
 * @param groups (int)
 * @return (int)
 */
static int winograd_conv2d_blocked(const float* input, const float* weight, const float* bias,
                                   float* output, int batch, int in_channels, int out_channels,
                                   int H, int W, int pad_h, int pad_w, int groups) {
    int out_h = H + 2 * pad_h - 2, out_w = W + 2 * pad_w - 2;
    if (out_h <= 0 || out_w <= 0)
        return -1;
    int ic_pg = in_channels / groups, oc_pg = out_channels / groups;
    size_t pairs = (size_t)oc_pg * ic_pg;
    float* U     = cml_malloc((size_t)groups * 16 * pairs * sizeof(float));
    if (!U)
        return -1;
    for (int g = 0; g < groups; g++)
        for (size_t k = 0; k < pairs; k++) {
            float u[16];
            wino_f23_weight_transform(weight + (g * pairs + k) * 9, u);
            for (int p = 0; p < 16; p++)
                U[((size_t)g * 16 + p) * pairs + k] = u[p];
        }

    WinoJob job     = {.input        = input,
                       .bias         = bias,
                       .U            = U,
                       .output       = output,
                       .in_channels  = in_channels,
                       .out_channels = out_channels,
                       .H            = H,
                       .W            = W,
                       .out_h        = out_h,
                       .out_w        = out_w,
                       .pad_h        = pad_h,
                       .pad_w        = pad_w,
                       .groups       = groups,
                       .tiles_h      = (out_h + 1) / 2,
                       .tiles_w      = (out_w + 1) / 2};
    job.total_tiles = (size_t)batch * job.tiles_h * job.tiles_w;
    cpu_parallel(wino_task, &job, (job.total_tiles + WINO_BLOCK - 1) / WINO_BLOCK,
                 job.total_tiles * 16 * (pairs * groups));
    cml_free(U);
    return atomic_load(&job.failed) ? -1 : 0;
}

typedef struct {
    size_t src;
    size_t coord[CML_MAX_NDIM];
    size_t stride[CML_MAX_NDIM];
    const int* shape;
    int ndim;
} BcastIter;

/**
 * Start an iterator over the broadcast source index of `inp`; false above CML_MAX_NDIM dims.
 * @param it (BcastIter*)
 * @param inp (Tensor*)
 * @param out_t (Tensor*)
 * @return (bool)
 */
static bool bcast_iter_init(BcastIter* it, Tensor* inp, Tensor* out_t) {
    int ndim = out_t->ndim, inp_ndim = inp->ndim;
    if (ndim > CML_MAX_NDIM || inp_ndim > CML_MAX_NDIM || inp_ndim > ndim)
        return false;
    memset(it, 0, sizeof(*it));
    it->shape   = out_t->shape;
    it->ndim    = ndim;
    size_t step = 1;
    if (inp->numel == out_t->numel || inp->numel == 1) {
        bool same = inp->numel == out_t->numel;
        for (int d = ndim - 1; d >= 0; d--) {
            it->stride[d] = same ? step : 0;
            step *= (size_t)out_t->shape[d];
        }
        return true;
    }
    for (int d = ndim - 1; d >= 0; d--) {
        int inp_d     = d - (ndim - inp_ndim);
        int extent    = inp_d >= 0 ? inp->shape[inp_d] : 1;
        it->stride[d] = extent > 1 ? step : 0;
        step *= (size_t)(extent > 0 ? extent : 1);
    }
    return true;
}

/**
 * Position the iterator at output element i.
 * @param it (BcastIter*)
 * @param i (size_t)
 * @return (void)
 */
static void bcast_iter_seek(BcastIter* it, size_t i) {
    it->src = 0;
    for (int d = it->ndim - 1; d >= 0; d--) {
        it->coord[d] = i % (size_t)it->shape[d];
        it->src += it->coord[d] * it->stride[d];
        i /= (size_t)it->shape[d];
    }
}

/**
 * Drop the trailing dims over which both sources step uniformly, leaving iterators over runs.
 * @param a (BcastIter*)
 * @param b (BcastIter*)
 * @param sa (size_t*) - step of a within a run, 0 or 1
 * @param sb (size_t*) - step of b within a run, 0 or 1
 * @return (size_t) elements per run
 */
static size_t bcast_split_runs(BcastIter* a, BcastIter* b, size_t* sa, size_t* sb) {
    int d      = a->ndim;
    size_t run = 1;
    while (d > 0 && a->shape[d - 1] == 1)
        d--;
    *sa = d > 0 ? a->stride[d - 1] : 0;
    *sb = d > 0 ? b->stride[d - 1] : 0;
    while (d > 0 && (a->shape[d - 1] == 1 ||
                     (a->stride[d - 1] == *sa * run && b->stride[d - 1] == *sb * run)))
        run *= (size_t)a->shape[--d];
    a->ndim = b->ndim = d;
    return run;
}

/**
 * Current broadcast source index, then advance to the next output element.
 * @param it (BcastIter*)
 * @return (size_t)
 */
static inline size_t bcast_iter_next(BcastIter* it) {
    size_t cur = it->src;
    for (int d = it->ndim - 1; d >= 0; d--) {
        it->src += it->stride[d];
        if (++it->coord[d] < (size_t)it->shape[d])
            break;
        it->src -= it->stride[d] * it->coord[d];
        it->coord[d] = 0;
    }
    return cur;
}

static int is_half_dtype(DType d) { return d == DTYPE_FLOAT16 || d == DTYPE_BFLOAT16; }

/**
 * True for the six comparison UOps.
 * @param t (UOpType)
 * @return (int)
 */
static int is_comparison_op(UOpType t) {
    return t == UOP_CMPLT || t == UOP_CMPGT || t == UOP_CMPLE || t == UOP_CMPGE || t == UOP_CMPEQ ||
           t == UOP_CMPNE;
}

/**
 * True for the element-wise binary arithmetic UOps handled by cpu_binary_generic.
 * @param t (UOpType)
 * @return (int)
 */
static int is_elementwise_binary(UOpType t) {
    return t == UOP_ADD || t == UOP_SUB || t == UOP_MUL || t == UOP_DIV || t == UOP_MAX;
}

#define CML_BCAST_BINARY(CTYPE, EXPR)                                                              \
    do {                                                                                           \
        const CTYPE* A = (const CTYPE*)in1;                                                        \
        const CTYPE* B = (const CTYPE*)in2;                                                        \
        CTYPE* O       = (CTYPE*)out;                                                              \
        if (s1 && s2)                                                                              \
            for (size_t i = 0; i < n; i++) {                                                       \
                CTYPE x = A[i], y = B[i];                                                          \
                O[i] = (EXPR);                                                                     \
            }                                                                                      \
        else if (s1)                                                                               \
            for (size_t i = 0; i < n; i++) {                                                       \
                CTYPE x = A[i], y = B[0];                                                          \
                O[i] = (EXPR);                                                                     \
            }                                                                                      \
        else                                                                                       \
            for (size_t i = 0; i < n; i++) {                                                       \
                CTYPE x = A[0], y = B[i * s2];                                                     \
                O[i] = (EXPR);                                                                     \
            }                                                                                      \
    } while (0)

#define CML_FIRST_NAN(x, r) (sizeof(x) == sizeof(float) && (x) != (x) ? (x) + (x) : (r))

#define CML_BINARY_FLOAT(CTYPE)                                                                    \
    switch (type) {                                                                                \
    case UOP_ADD:                                                                                  \
        CML_BCAST_BINARY(CTYPE, CML_FIRST_NAN(x, x + y));                                          \
        return 0;                                                                                  \
    case UOP_SUB:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x - y);                                                            \
        return 0;                                                                                  \
    case UOP_MUL:                                                                                  \
        CML_BCAST_BINARY(CTYPE, CML_FIRST_NAN(x, x * y));                                          \
        return 0;                                                                                  \
    case UOP_DIV:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x / y);                                                            \
        return 0;                                                                                  \
    case UOP_MAX:                                                                                  \
        CML_BCAST_BINARY(CTYPE,                                                                    \
                         ((x != x) || (y != y)) ? CML_FIRST_NAN(x, x + y) : (x > y ? x : y));      \
        return 0;                                                                                  \
    default:                                                                                       \
        return -1;                                                                                 \
    }

#define CML_BINARY_INT(CTYPE)                                                                      \
    switch (type) {                                                                                \
    case UOP_ADD:                                                                                  \
        CML_BCAST_BINARY(CTYPE, (CTYPE)((uint64_t)x + (uint64_t)y));                               \
        return 0;                                                                                  \
    case UOP_SUB:                                                                                  \
        CML_BCAST_BINARY(CTYPE, (CTYPE)((uint64_t)x - (uint64_t)y));                               \
        return 0;                                                                                  \
    case UOP_MUL:                                                                                  \
        CML_BCAST_BINARY(CTYPE, (CTYPE)((uint64_t)x * (uint64_t)y));                               \
        return 0;                                                                                  \
    case UOP_DIV:                                                                                  \
        CML_BCAST_BINARY(CTYPE, y == 0                                  ? (CTYPE)0                 \
                                : ((CTYPE) - 1 < 0 && y == (CTYPE) - 1) ? (CTYPE)(0 - (uint64_t)x) \
                                                                        : (CTYPE)(x / y));         \
        return 0;                                                                                  \
    case UOP_MAX:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x > y ? x : y);                                                    \
        return 0;                                                                                  \
    default:                                                                                       \
        return -1;                                                                                 \
    }

#define CML_BINARY_BOOL(CTYPE)                                                                     \
    switch (type) {                                                                                \
    case UOP_ADD:                                                                                  \
    case UOP_MAX:                                                                                  \
        CML_BCAST_BINARY(CTYPE, (x | y) != 0);                                                     \
        return 0;                                                                                  \
    case UOP_MUL:                                                                                  \
        CML_BCAST_BINARY(CTYPE, (x != 0) & (y != 0));                                              \
        return 0;                                                                                  \
    default:                                                                                       \
        return -1;                                                                                 \
    }

/**
 * Dtype-generic element-wise binary kernel over operands stepping by 0 or 1; -1 on bad dtype.
 * @param type (UOpType)
 * @param in1 (const void*)
 * @param s1 (size_t)
 * @param in2 (const void*)
 * @param s2 (size_t)
 * @param out (void*)
 * @param n (size_t)
 * @param dt (DType)
 * @return (int)
 */
static int cpu_binary_generic(UOpType type, const void* in1, size_t s1, const void* in2, size_t s2,
                              void* out, size_t n, DType dt) {
    switch (dt) {
    case DTYPE_FLOAT32:
        CML_BINARY_FLOAT(float);
    case DTYPE_FLOAT64:
        CML_BINARY_FLOAT(double);
    case DTYPE_INT64:
        CML_BINARY_INT(int64_t);
    case DTYPE_INT32:
        CML_BINARY_INT(int32_t);
    case DTYPE_INT16:
        CML_BINARY_INT(int16_t);
    case DTYPE_INT8:
        CML_BINARY_INT(int8_t);
    case DTYPE_UINT8:
        CML_BINARY_INT(uint8_t);
    case DTYPE_UINT16:
        CML_BINARY_INT(uint16_t);
    case DTYPE_UINT32:
        CML_BINARY_INT(uint32_t);
    case DTYPE_UINT64:
        CML_BINARY_INT(uint64_t);
    case DTYPE_BOOL:
        CML_BINARY_BOOL(uint8_t);
    default:
        return -1;
    }
}

typedef struct {
    UOpType type;
    DType dt;
    const char *a, *b;
    char* out;
    size_t run, sa, sb;
    BcastIter ia, ib;
} TypedBinaryJob;

/**
 * Evaluate output elements [start, end) of a broadcast binary op of any dtype.
 * @param data (void*) - TypedBinaryJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void typed_binary_task(void* data, size_t start, size_t end) {
    const TypedBinaryJob* j = data;
    BcastIter ia = j->ia, ib = j->ib;
    size_t esz = cml_dtype_size(j->dt), at = start % j->run;
    bcast_iter_seek(&ia, start / j->run);
    bcast_iter_seek(&ib, start / j->run);
    for (size_t n; start < end; start += n, at = 0) {
        n = j->run - at < end - start ? j->run - at : end - start;
        cpu_binary_generic(j->type, j->a + (bcast_iter_next(&ia) + at * j->sa) * esz, j->sa,
                           j->b + (bcast_iter_next(&ib) + at * j->sb) * esz, j->sb,
                           j->out + start * esz, n, j->dt);
    }
}

/**
 * True for the element-wise unary UOps handled by the generic path.
 * @param t (UOpType)
 * @return (int)
 */
static int is_elementwise_unary(UOpType t) {
    switch (t) {
    case UOP_NEG:
    case UOP_ABS:
    case UOP_SQUARE:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_RSQRT:
    case UOP_RECIP:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TANH:
    case UOP_SIGMOID:
        return true;
    default:
        return false;
    }
}

#define CML_UNARY_MAP(CTYPE, EXPR)                                                                 \
    do {                                                                                           \
        const CTYPE* A = (const CTYPE*)in;                                                         \
        CTYPE* O       = (CTYPE*)out;                                                              \
        for (size_t i = 0; i < n; i++) {                                                           \
            CTYPE x = A[i];                                                                        \
            O[i]    = (EXPR);                                                                      \
        }                                                                                          \
    } while (0)

#define CML_UNARY_FLOAT(CTYPE, SUF)                                                                \
    switch (type) {                                                                                \
    case UOP_NEG:                                                                                  \
        CML_UNARY_MAP(CTYPE, -x);                                                                  \
        return 0;                                                                                  \
    case UOP_ABS:                                                                                  \
        CML_UNARY_MAP(CTYPE, fabs##SUF(x));                                                        \
        return 0;                                                                                  \
    case UOP_SQUARE:                                                                               \
        CML_UNARY_MAP(CTYPE, x * x);                                                               \
        return 0;                                                                                  \
    case UOP_EXP:                                                                                  \
        CML_UNARY_MAP(CTYPE, exp##SUF(x));                                                         \
        return 0;                                                                                  \
    case UOP_LOG:                                                                                  \
        CML_UNARY_MAP(CTYPE, log##SUF(x));                                                         \
        return 0;                                                                                  \
    case UOP_SQRT:                                                                                 \
        CML_UNARY_MAP(CTYPE, sqrt##SUF(x));                                                        \
        return 0;                                                                                  \
    case UOP_RSQRT:                                                                                \
        CML_UNARY_MAP(CTYPE, (CTYPE)1 / sqrt##SUF(x));                                             \
        return 0;                                                                                  \
    case UOP_RECIP:                                                                                \
        CML_UNARY_MAP(CTYPE, (CTYPE)1 / x);                                                        \
        return 0;                                                                                  \
    case UOP_SIN:                                                                                  \
        CML_UNARY_MAP(CTYPE, sin##SUF(x));                                                         \
        return 0;                                                                                  \
    case UOP_COS:                                                                                  \
        CML_UNARY_MAP(CTYPE, cos##SUF(x));                                                         \
        return 0;                                                                                  \
    case UOP_TANH:                                                                                 \
        CML_UNARY_MAP(CTYPE, tanh##SUF(x));                                                        \
        return 0;                                                                                  \
    case UOP_SIGMOID:                                                                              \
        CML_UNARY_MAP(CTYPE, (CTYPE)1 / ((CTYPE)1 + exp##SUF(-x)));                                \
        return 0;                                                                                  \
    default:                                                                                       \
        return -1;                                                                                 \
    }

#define CML_UNARY_INT(CTYPE)                                                                       \
    switch (type) {                                                                                \
    case UOP_NEG:                                                                                  \
        CML_UNARY_MAP(CTYPE, (CTYPE)(0 - (uint64_t)x));                                            \
        return 0;                                                                                  \
    case UOP_ABS:                                                                                  \
        CML_UNARY_MAP(CTYPE, (x > 0 || x == 0) ? x : (CTYPE)(0 - (uint64_t)x));                    \
        return 0;                                                                                  \
    case UOP_SQUARE:                                                                               \
        CML_UNARY_MAP(CTYPE, (CTYPE)((uint64_t)x * (uint64_t)x));                                  \
        return 0;                                                                                  \
    default:                                                                                       \
        return -1;                                                                                 \
    }

/**
 * Dtype-generic element-wise unary kernel (half types compute in f32); 0, -1 on bad dtype/op.
 * @param type (UOpType)
 * @param in (const void*)
 * @param out (void*)
 * @param n (size_t)
 * @param dt (DType)
 * @return (int)
 */
static int cpu_unary_generic(UOpType type, const void* in, void* out, size_t n, DType dt) {
    switch (dt) {
    case DTYPE_FLOAT32:
        CML_UNARY_FLOAT(float, f);
    case DTYPE_FLOAT64:
        CML_UNARY_FLOAT(double, );
    case DTYPE_INT64:
        CML_UNARY_INT(int64_t);
    case DTYPE_INT32:
        CML_UNARY_INT(int32_t);
    case DTYPE_INT16:
        CML_UNARY_INT(int16_t);
    case DTYPE_INT8:
        CML_UNARY_INT(int8_t);
    case DTYPE_UINT8:
        CML_UNARY_INT(uint8_t);
    case DTYPE_UINT16:
        CML_UNARY_INT(uint16_t);
    case DTYPE_UINT32:
        CML_UNARY_INT(uint32_t);
    case DTYPE_UINT64:
        CML_UNARY_INT(uint64_t);
    default:
        return -1;
    }
}

typedef struct {
    UOpType type;
    DType dt;
    const char* in;
    char* out;
    size_t in_n;
} TypedUnaryJob;

/**
 * Evaluate output elements [start, end) of a unary op of any dtype, repeating a shorter input.
 * @param data (void*) - TypedUnaryJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void typed_unary_task(void* data, size_t start, size_t end) {
    const TypedUnaryJob* j = data;
    size_t esz             = cml_dtype_size(j->dt);
    for (size_t at, n; start < end; start += n) {
        at = start % j->in_n;
        n  = j->in_n - at < end - start ? j->in_n - at : end - start;
        cpu_unary_generic(j->type, j->in + at * esz, j->out + start * esz, n, j->dt);
    }
}

/**
 * True for the reductions handled by cpu_reduce_generic (sum/mean/max/min).
 * @param t (UOpType)
 * @return (int)
 */
static int is_reduction_op(UOpType t) {
    return t == UOP_SUM || t == UOP_MEAN || t == UOP_MAX_REDUCE || t == UOP_MIN_REDUCE;
}

#define LANE_BLOCK 64

typedef struct {
    UOpType type;
    DType dt;
    const void* in;
    void* out;
    size_t count, inner;
} TypedReduceJob;

/**
 * Reduce lanes [start, end), up to LANE_BLOCK neighbouring columns at a time.
 * @param data (void*) - TypedReduceJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void typed_reduce_task(void* data, size_t start, size_t end) {
    const TypedReduceJob* j = data;
    UOpType type            = j->type;
    size_t count = j->count, inner = j->inner;
#define REDUCE_EXTREME(CTYPE, OP, W)                                                               \
    for (size_t c = 0; c < W; c++)                                                                 \
        m[c] = A[c];                                                                               \
    for (size_t r = 1; r < count; r++)                                                             \
        for (size_t c = 0; c < W; c++) {                                                           \
            CTYPE v = A[r * inner + c];                                                            \
            if (v != v || v OP m[c])                                                               \
                m[c] = v;                                                                          \
        }                                                                                          \
    memcpy(O, m, W * sizeof(CTYPE));
#define REDUCE_WIDTHS(LOOP, ...)                                                                   \
    if (w == 1) {                                                                                  \
        LOOP(__VA_ARGS__, 1)                                                                       \
    } else {                                                                                       \
        LOOP(__VA_ARGS__, w)                                                                       \
    }
#define REDUCE_CASE(DT, CTYPE, ...)                                                                \
    case DT: {                                                                                     \
        const CTYPE* A = (const CTYPE*)j->in + base;                                               \
        CTYPE* O       = (CTYPE*)j->out + p;                                                       \
        CTYPE m[LANE_BLOCK];                                                                       \
        if (type == UOP_MAX_REDUCE) {                                                              \
            REDUCE_WIDTHS(REDUCE_EXTREME, CTYPE, >)                                                \
        } else if (type == UOP_MIN_REDUCE) {                                                       \
            REDUCE_WIDTHS(REDUCE_EXTREME, CTYPE, <)                                                \
        } else {                                                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
        break;                                                                                     \
    }
#define REDUCE_FLOAT(DT, CTYPE, SUM)                                                               \
    REDUCE_CASE(DT, CTYPE, {                                                                       \
        SUM(A, count, w, inner, O);                                                                \
        for (size_t c = 0; c < w; c++) {                                                           \
            if (O[c] != O[c])                                                                      \
                SUM(A + c, count, 1, inner, O + c);                                                \
            if (type == UOP_MEAN)                                                                  \
                O[c] /= (CTYPE)count;                                                              \
        }                                                                                          \
    })
#define REDUCE_INT_SUM(CTYPE, W)                                                                   \
    uint64_t sum[LANE_BLOCK] = {0};                                                                \
    for (size_t r = 0; r < count; r++)                                                             \
        for (size_t c = 0; c < W; c++)                                                             \
            sum[c] += (uint64_t)A[r * inner + c];                                                  \
    for (size_t c = 0; c < W; c++)                                                                 \
        O[c] = type == UOP_MEAN ? (CTYPE)((double)(int64_t)sum[c] / (double)count) : (CTYPE)sum[c];
#define REDUCE_INT(DT, CTYPE) REDUCE_CASE(DT, CTYPE, REDUCE_WIDTHS(REDUCE_INT_SUM, CTYPE))
    for (size_t p = start, w; p < end; p += w) {
        size_t col = p % inner, base = p / inner * count * inner + col;
        w = inner - col < end - p ? inner - col : end - p;
        w = w < LANE_BLOCK ? w : LANE_BLOCK;
        switch (j->dt) {
            REDUCE_FLOAT(DTYPE_FLOAT32, float, simd_sum_float_columns)
            REDUCE_FLOAT(DTYPE_FLOAT64, double, simd_sum_double_columns)
            REDUCE_INT(DTYPE_INT64, int64_t)
            REDUCE_INT(DTYPE_INT32, int32_t)
            REDUCE_INT(DTYPE_INT16, int16_t)
            REDUCE_INT(DTYPE_INT8, int8_t)
            REDUCE_INT(DTYPE_BOOL, uint8_t)
            REDUCE_INT(DTYPE_UINT8, uint8_t)
            REDUCE_INT(DTYPE_UINT16, uint16_t)
            REDUCE_INT(DTYPE_UINT32, uint32_t)
            REDUCE_INT(DTYPE_UINT64, uint64_t)
        default:
            break;
        }
    }
#undef REDUCE_INT
#undef REDUCE_INT_SUM
#undef REDUCE_FLOAT
#undef REDUCE_CASE
#undef REDUCE_WIDTHS
#undef REDUCE_EXTREME
}

/**
 * Dtype-generic sum/mean/max/min reduction over an (outer, inner, count) layout.
 * @param node (struct IRNode*)
 * @param in (const void*)
 * @param outp (void*)
 * @param dt (DType)
 * @return (int)
 */
static int cpu_reduce_generic(struct IRNode* node, const void* in, void* outp, DType dt) {
    Tensor* inp = node->inputs[0];
    if (!inp || !in || !outp)
        return -1;

    UOpType type = node->type;
    if (!is_reduction_op(type))
        return -1;

    size_t outer = 1, inner = 1, count = inp->numel;
    ReduceParams* rp = (ReduceParams*)node->params;
    if (rp && rp->num_dims == 1 && inp->ndim >= 1) {
        int rdim = rp->dims[0];
        if (rdim < 0)
            rdim += inp->ndim;
        if (rdim >= 0 && rdim < inp->ndim)
            cml_lanes_of(inp, rdim, &outer, &count, &inner);
    }
    size_t nout = outer * inner;
    if (count == 0)
        return -1;

    if (!cml_dtype_is_int(dt) && dt != DTYPE_FLOAT32 && dt != DTYPE_FLOAT64)
        return -1;
    TypedReduceJob job = {type, dt, in, outp, count, inner};
    cpu_parallel(typed_reduce_task, &job, nout, inp->numel);
    return 0;
}

/**
 * Dtype-generic batched matmul C[b] = A[b] @ B[b]; a zero batch stride broadcasts that operand.
 * @param A (const void*)
 * @param B (const void*)
 * @param C (void*)
 * @param batch (int)
 * @param a_stride (size_t)
 * @param b_stride (size_t)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @param dt (DType)
 * @return (int)
 */
static int cpu_matmul_generic(const void* A, const void* B, void* C, int batch, size_t a_stride,
                              size_t b_stride, int M, int K, int N, DType dt) {
#define CML_MATMUL(CTYPE, ACC, LOAD, STORE)                                                        \
    do {                                                                                           \
        const CTYPE* a = (const CTYPE*)A;                                                          \
        const CTYPE* b = (const CTYPE*)B;                                                          \
        CTYPE* c       = (CTYPE*)C;                                                                \
        for (int bt = 0; bt < batch; bt++) {                                                       \
            const CTYPE* ab = a + (size_t)bt * a_stride;                                           \
            const CTYPE* bb = b + (size_t)bt * b_stride;                                           \
            CTYPE* cb       = c + (size_t)bt * (size_t)M * N;                                      \
            for (int m = 0; m < M; m++)                                                            \
                for (int n = 0; n < N; n++) {                                                      \
                    ACC s = 0;                                                                     \
                    for (int k = 0; k < K; k++)                                                    \
                        s += LOAD(ab[(size_t)m * K + k]) * LOAD(bb[(size_t)k * N + n]);            \
                    cb[(size_t)m * N + n] = STORE(s);                                              \
                }                                                                                  \
        }                                                                                          \
    } while (0)

#define CML_MATMUL_T(CTYPE, ACC) CML_MATMUL(CTYPE, ACC, (ACC), (CTYPE))

    switch (dt) {
    case DTYPE_FLOAT32:
        CML_MATMUL_T(float, float);
        return 0;
    case DTYPE_FLOAT64:
        CML_MATMUL_T(double, double);
        return 0;
    case DTYPE_FLOAT16:
        CML_MATMUL(uint16_t, float, fp16_to_float, float_to_fp16);
        return 0;
    case DTYPE_BFLOAT16:
        CML_MATMUL(uint16_t, float, bf16_to_float, float_to_bf16);
        return 0;
    case DTYPE_INT64:
        CML_MATMUL_T(int64_t, int64_t);
        return 0;
    case DTYPE_INT32:
        CML_MATMUL_T(int32_t, int64_t);
        return 0;
    case DTYPE_INT16:
        CML_MATMUL_T(int16_t, int64_t);
        return 0;
    case DTYPE_INT8:
        CML_MATMUL_T(int8_t, int64_t);
        return 0;
    case DTYPE_UINT8:
        CML_MATMUL_T(uint8_t, uint64_t);
        return 0;
    case DTYPE_UINT16:
        CML_MATMUL_T(uint16_t, uint64_t);
        return 0;
    case DTYPE_UINT32:
        CML_MATMUL_T(uint32_t, uint64_t);
        return 0;
    case DTYPE_UINT64:
        CML_MATMUL_T(uint64_t, uint64_t);
        return 0;
    default:
        return -1;
    }
#undef CML_MATMUL_T
#undef CML_MATMUL
}

/**
 * Run direct conv2d for non-float32 dtypes, with groups, stride, padding, dilation and bias.
 * @param node (struct IRNode*)
 * @param dt (DType)
 * @return (int)
 */
static int cpu_conv2d_generic(struct IRNode* node, DType dt) {
    Tensor* input_t  = node->inputs[0];
    Tensor* weight_t = node->inputs[1];
    Tensor* out      = node->output;
    if (!input_t || !weight_t || !out)
        return -1;
    if (!input_t->data || !weight_t->data || !out->data)
        return -1;
    if (input_t->ndim != 4 || weight_t->ndim != 4)
        return -1;
    if (input_t->dtype != dt || weight_t->dtype != dt)
        return -1;

    const void* bias = NULL;
    if (node->num_inputs >= 3 && node->inputs[2]) {
        if (node->inputs[2]->dtype != dt)
            return -1;
        bias = node->inputs[2]->data;
    }

    Conv2DParams* p = (Conv2DParams*)node->params;
    int batch = input_t->shape[0], in_ch = input_t->shape[1];
    int in_h = input_t->shape[2], in_w = input_t->shape[3];
    int out_ch = weight_t->shape[0], kh = weight_t->shape[2], kw = weight_t->shape[3];
    int sh = p && p->stride ? p->stride[0] : 1, sw = p && p->stride ? p->stride[1] : 1;
    int ph = p && p->padding ? p->padding[0] : 0, pw = p && p->padding ? p->padding[1] : 0;
    int dh = p && p->dilation ? p->dilation[0] : 1, dw = p && p->dilation ? p->dilation[1] : 1;
    int groups = p ? p->groups : 1;
    if (groups < 1)
        groups = 1;
    int out_h = out->shape[2], out_w = out->shape[3];
    int icg = in_ch / groups, ocg = out_ch / groups;
    if (icg <= 0 || ocg <= 0)
        return -1;

#define CML_CONV(CTYPE, ACC, LOAD, STORE)                                                          \
    do {                                                                                           \
        const CTYPE* I = (const CTYPE*)input_t->data;                                              \
        const CTYPE* W = (const CTYPE*)weight_t->data;                                             \
        const CTYPE* B = (const CTYPE*)bias;                                                       \
        CTYPE* O       = (CTYPE*)out->data;                                                        \
        for (int b = 0; b < batch; b++)                                                            \
            for (int oc = 0; oc < out_ch; oc++) {                                                  \
                int g = oc / ocg;                                                                  \
                for (int oh = 0; oh < out_h; oh++)                                                 \
                    for (int ow = 0; ow < out_w; ow++) {                                           \
                        ACC acc = B ? LOAD(B[oc]) : (ACC)0;                                        \
                        for (int ci = 0; ci < icg; ci++) {                                         \
                            int ic = g * icg + ci;                                                 \
                            for (int r = 0; r < kh; r++)                                           \
                                for (int s = 0; s < kw; s++) {                                     \
                                    int ih = oh * sh - ph + r * dh;                                \
                                    int iw = ow * sw - pw + s * dw;                                \
                                    if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)              \
                                        continue;                                                  \
                                    ACC iv = LOAD(                                                 \
                                        I[(((size_t)b * in_ch + ic) * in_h + ih) * in_w + iw]);    \
                                    ACC wv = LOAD(W[(((size_t)oc * icg + ci) * kh + r) * kw + s]); \
                                    acc += iv * wv;                                                \
                                }                                                                  \
                        }                                                                          \
                        O[(((size_t)b * out_ch + oc) * out_h + oh) * out_w + ow] = STORE(acc);     \
                    }                                                                              \
            }                                                                                      \
    } while (0)

#define CML_CONV_T(CTYPE, ACC) CML_CONV(CTYPE, ACC, (ACC), (CTYPE))

    switch (dt) {
    case DTYPE_FLOAT64:
        CML_CONV_T(double, double);
        return 0;
    case DTYPE_FLOAT16:
        CML_CONV(uint16_t, float, fp16_to_float, float_to_fp16);
        return 0;
    case DTYPE_BFLOAT16:
        CML_CONV(uint16_t, float, bf16_to_float, float_to_bf16);
        return 0;
    case DTYPE_INT64:
        CML_CONV_T(int64_t, int64_t);
        return 0;
    case DTYPE_INT32:
        CML_CONV_T(int32_t, int64_t);
        return 0;
    case DTYPE_INT16:
        CML_CONV_T(int16_t, int64_t);
        return 0;
    case DTYPE_INT8:
        CML_CONV_T(int8_t, int64_t);
        return 0;
    case DTYPE_UINT8:
        CML_CONV_T(uint8_t, uint64_t);
        return 0;
    case DTYPE_UINT16:
        CML_CONV_T(uint16_t, uint64_t);
        return 0;
    case DTYPE_UINT32:
        CML_CONV_T(uint32_t, uint64_t);
        return 0;
    case DTYPE_UINT64:
        CML_CONV_T(uint64_t, uint64_t);
        return 0;
    default:
        return -1;
    }
#undef CML_CONV_T
#undef CML_CONV
}

#define FE_BLK 512

/**
 * Resolve a fused operand to `bs` contiguous floats, or NULL when the operand is unused.
 * @param ref (int) - negative for an earlier step, else an external input index
 * @param ind (const float* const*)
 * @param innum (const size_t*)
 * @param tmp (const float*)
 * @param i0 (size_t)
 * @param bs (int)
 * @param splat (float*)
 * @param in_map (int64_t* const*)
 * @return (const float*)
 */
static inline const float* fused_operand_block(int ref, const float* const* ind,
                                               const size_t* innum, const float* tmp, size_t i0,
                                               int bs, float* splat, int64_t* const* in_map) {
    if (ref == FUSED_UNUSED_REF)
        return NULL;
    if (ref < 0)
        return tmp + (size_t)(-ref - 1) * FE_BLK;
    if (in_map && in_map[ref]) {
        const float* b   = ind[ref];
        const int64_t* m = in_map[ref];
        if (!b) {
            for (int j = 0; j < bs; j++)
                splat[j] = 0.0f;
            return splat;
        }
        CmlIxCursor cur;
        cml_ixmap_seek(m, &cur, (int64_t)i0);
        int64_t last = m[1] == 1 ? m[2] - 1 : -1, step = last < 0 ? 0 : m[4 + m[2] + last];
        for (int64_t j = 0, run; j < bs; j += run) {
            const float* p = b + cml_ixmap_at(m, &cur);
            run            = last < 0 ? 1 : m[4 + last] - cur.c[last];
            run            = run < bs - j ? run : bs - j;
            if (step == 1)
                memcpy(splat + j, p, (size_t)run * sizeof(float));
            else
                for (int64_t i = 0; i < run; i++)
                    splat[j + i] = step ? p[i * step] : p[0];
            if (last >= 0) {
                cur.c[last] += run - 1;
                cur.a += (run - 1) * step;
            }
            cml_ixmap_next(m, &cur);
        }
        return splat;
    }
    const float* d = ind[ref];
    size_t n       = innum[ref];
    if (!d || n == 0) {
        for (int j = 0; j < bs; j++)
            splat[j] = 0.0f;
        return splat;
    }
    if (n == 1) {
        float v = d[0];
        for (int j = 0; j < bs; j++)
            splat[j] = v;
        return splat;
    }
    size_t p = i0 % n;
    if (p + (size_t)bs <= n)
        return d + p;
    for (int j = 0; j < bs; j++) {
        splat[j] = d[p];
        if (++p == n)
            p = 0;
    }
    return splat;
}

#define FUSED_CASE(uop, expr)                                                                      \
    case uop:                                                                                      \
        for (int j = 0; j < bs; j++)                                                               \
            dst[j] = (expr);                                                                       \
        break;

#define FUSED_ARITH(uop, finite, nan)                                                              \
    case uop:                                                                                      \
        if (block_has_nan(pa, pb, bs))                                                             \
            for (int j = 0; j < bs; j++) {                                                         \
                float a = pa[j], b = pb[j];                                                        \
                dst[j] = a != a ? a + a : (nan);                                                   \
            }                                                                                      \
        else                                                                                       \
            for (int j = 0; j < bs; j++) {                                                         \
                float a = pa[j], b = pb[j];                                                        \
                dst[j] = (finite);                                                                 \
            }                                                                                      \
        break;

/**
 * Whether either operand block holds a NaN, whose payload depends on the operand order.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (int)
 * @return (bool)
 */
static bool block_has_nan(const float* a, const float* b, int n) {
    int nan = 0;
    for (int j = 0; j < n; j++)
        nan |= (a[j] != a[j]) | (b[j] != b[j]);
    return nan;
}

/**
 * Evaluate one elementwise op over a block of `bs` floats.
 * @param t (UOpType)
 * @param pa (const float*)
 * @param pb (const float*)
 * @param pc (const float*)
 * @param k (float)
 * @param dst (float*)
 * @param bs (int)
 * @return (void)
 */
static void fused_eval_block(UOpType t, const float* pa, const float* pb, const float* pc, float k,
                             float* dst, int bs) {
    switch (t) {
        FUSED_ARITH(UOP_ADD, a + b, a + b)
        FUSED_ARITH(UOP_SUB, a - b, a - b)
        FUSED_ARITH(UOP_MUL, a * b, a * b)
        FUSED_ARITH(UOP_DIV, a / b, a / b)
        FUSED_ARITH(UOP_MAX, a > b ? a : b, b != b ? b + b : (a > b ? a : b))
        FUSED_ARITH(UOP_MINIMUM, a < b ? a : b, b != b ? b + b : (a < b ? a : b))
    case UOP_POW:
        simd_pow_f32(pa, pb, dst, (size_t)bs);
        break;
        FUSED_CASE(UOP_NEG, -pa[j])
        FUSED_CASE(UOP_RECIP, 1.0f / pa[j])
    case UOP_EXP:
        simd_libm_exp_f32(pa, dst, (size_t)bs);
        break;
    case UOP_LOG:
        simd_log_f32(pa, dst, (size_t)bs);
        break;
    case UOP_SQRT:
        simd_sqrt_f32(pa, dst, (size_t)bs);
        break;
    case UOP_TANH:
        simd_tanh_f32(pa, dst, (size_t)bs);
        break;
    case UOP_SIN:
        simd_sin_f32(pa, dst, (size_t)bs);
        break;
        FUSED_CASE(UOP_COS, cosf(pa[j]))
        FUSED_CASE(UOP_ABS, fabsf(pa[j]))
        FUSED_CASE(UOP_RELU, pa[j] < 0.0f ? 0.0f : pa[j])
        FUSED_CASE(UOP_CMPLT, pa[j] < pb[j] ? 1.0f : 0.0f)
        FUSED_CASE(UOP_CMPLE, pa[j] <= pb[j] ? 1.0f : 0.0f)
        FUSED_CASE(UOP_CMPGT, pa[j] > pb[j] ? 1.0f : 0.0f)
        FUSED_CASE(UOP_CMPGE, pa[j] >= pb[j] ? 1.0f : 0.0f)
        FUSED_CASE(UOP_CMPEQ, pa[j] == pb[j] ? 1.0f : 0.0f)
        FUSED_CASE(UOP_CMPNE, pa[j] != pb[j] ? 1.0f : 0.0f)
    case UOP_WHERE:
        simd_where_f32(pa, pb, pc, dst, (size_t)bs);
        break;
        FUSED_CASE(UOP_FILL, k)
    default:
        break;
    }
}

#undef FUSED_CASE
#undef FUSED_ARITH

/**
 * Check every fused step's operand refs against the op's arity, prior steps and the input count.
 * @param fp (const FusedElementwiseParams*)
 * @param ni (int)
 * @param acc_ok (bool)
 * @return (bool)
 */
static bool fused_refs_valid(const FusedElementwiseParams* fp, int ni, bool acc_ok) {
    for (int s = 0; s < fp->num_steps; s++) {
        UOpType t   = fp->op[s];
        int arity   = t == UOP_FILL    ? 0
                      : t == UOP_WHERE ? 3
                      : (t == UOP_ADD || t == UOP_SUB || t == UOP_MUL || t == UOP_DIV ||
                       t == UOP_MAX || t == UOP_MINIMUM || t == UOP_POW || is_comparison_op(t))
                          ? 2
                          : 1;
        int refs[3] = {fp->a[s], fp->b[s], fp->c[s]};
        for (int k = 0; k < 3; k++) {
            int r = refs[k];
            if (r == FUSED_UNUSED_REF) {
                if (k < arity)
                    return false;
                continue;
            }
            if (r == MATMUL_ACC_REF && acc_ok)
                continue;
            if (r < 0 ? (-r - 1 >= s) : (r >= ni))
                return false;
        }
    }
    return true;
}

/**
 * Validate a fused step program and bind its external operands from node inputs.
 * @param node (const struct IRNode*)
 * @param fp (const FusedElementwiseParams*)
 * @param first (int)
 * @param acc_ok (bool)
 * @param ind (const float**)
 * @param innum (size_t*)
 * @return (int)
 */
static int fused_bind(const struct IRNode* node, const FusedElementwiseParams* fp, int first,
                      bool acc_ok, const float** ind, size_t* innum) {
    int ne = node->num_inputs - first;
    if (!fp || fp->num_steps <= 0 || fp->num_steps > 256 || ne < 0 || ne > 32 ||
        (ne > 0 && !node->inputs) || !fp->op || !fp->a || !fp->b || !fp->c || !fp->konst ||
        !fused_refs_valid(fp, ne, acc_ok))
        return -1;
    for (int s = 0; s < fp->num_steps; s++)
        if (!cml_fuse_elementwise_supported(fp->op[s])) {
            LOG_ERROR("fused f32 elementwise: unsupported op %s", uop_type_to_string(fp->op[s]));
            return -1;
        }
    for (int k = 0; k < ne; k++) {
        Tensor* it = node->inputs[first + k];
        if (!it || (!it->data && it->numel > 0))
            return -1;
        ind[k]   = (const float*)it->data;
        innum[k] = it->numel;
    }
    return ne;
}

/**
 * Check every movement index map of a fused program is well formed and stays inside its source.
 * @param fp (const FusedElementwiseParams*)
 * @param ni (int)
 * @param innum (const size_t*)
 * @return (bool)
 */
static bool fused_index_maps_valid(const FusedElementwiseParams* fp, int ni, const size_t* innum) {
    for (int k = 0; fp->in_map && k < ni; k++)
        if (k < fp->num_in && fp->in_map[k] && !cml_ixmap_valid(fp->in_map[k], (int64_t)innum[k]))
            return false;
    return true;
}

/**
 * Run every fused step over one block starting at flat index i0, writing the last step to dst.
 * @param fp (const FusedElementwiseParams*)
 * @param ind (const float* const*)
 * @param innum (const size_t*)
 * @param tmp (float*)
 * @param i0 (size_t)
 * @param bs (int)
 * @param acc (const float*)
 * @param dst (float*)
 * @return (void)
 */
static void fused_run_block(const FusedElementwiseParams* fp, const float* const* ind,
                            const size_t* innum, float* tmp, size_t i0, int bs, const float* acc,
                            float* dst) {
    float sa[FE_BLK], sb[FE_BLK], sc[FE_BLK];
    int ns = fp->num_steps;
    for (int s = 0; s < ns; s++) {
        const float* pa =
            fp->a[s] == MATMUL_ACC_REF
                ? acc
                : fused_operand_block(fp->a[s], ind, innum, tmp, i0, bs, sa, fp->in_map);
        const float* pb =
            fp->b[s] == MATMUL_ACC_REF
                ? acc
                : fused_operand_block(fp->b[s], ind, innum, tmp, i0, bs, sb, fp->in_map);
        const float* pc =
            fp->c[s] == MATMUL_ACC_REF
                ? acc
                : fused_operand_block(fp->c[s], ind, innum, tmp, i0, bs, sc, fp->in_map);
        float* out = s == ns - 1 ? dst : tmp + (size_t)s * FE_BLK;
        fused_eval_block(fp->op[s], pa, pb, pc, fp->konst[s], out, bs);
    }
}

/**
 * Evaluate a fused program over flat indices [start, start + n) into dst, block by block.
 * @param fp (const FusedElementwiseParams*)
 * @param ind (const float* const*)
 * @param innum (const size_t*)
 * @param tmp (float*)
 * @param start (size_t)
 * @param n (size_t)
 * @param dst (float*)
 * @param dst_is_acc (bool)
 * @return (void)
 */
static void fused_eval_range(const FusedElementwiseParams* fp, const float* const* ind,
                             const size_t* innum, float* tmp, size_t start, size_t n, float* dst,
                             bool dst_is_acc) {
    for (size_t j = 0; j < n; j += FE_BLK) {
        int bs = (int)((n - j) < FE_BLK ? (n - j) : (size_t)FE_BLK);
        fused_run_block(fp, ind, innum, tmp, start + j, bs, dst_is_acc ? dst + j : NULL, dst + j);
    }
}

typedef struct {
    const FusedElementwiseParams* fp;
    const float* const* ind;
    const size_t* innum;
    float* out;
    size_t total;
    bool epilogue;
    atomic_bool failed;
} FusedJob;

/**
 * Evaluate blocks [start, end) of a fused program into the output.
 * @param data (void*) - FusedJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void fused_task(void* data, size_t start, size_t end) {
    FusedJob* job = data;
    float* tmp    = cml_malloc((size_t)job->fp->num_steps * FE_BLK * sizeof(float));
    if (!tmp) {
        atomic_store(&job->failed, true);
        return;
    }
    size_t i0 = start * FE_BLK, i1 = end * FE_BLK < job->total ? end * FE_BLK : job->total;
    fused_eval_range(job->fp, job->ind, job->innum, tmp, i0, i1 - i0, job->out + i0, job->epilogue);
    cml_free(tmp);
}

/**
 * Run a node's fused step program over the output, or over the GEMM result already in it.
 * @param node (struct IRNode*)
 * @param out_data (float*)
 * @param total (size_t)
 * @param epilogue (bool) - matmul epilogue: operands start at input 2 and steps read out_data
 * @return (int)
 */
static int run_fused_f32(struct IRNode* node, float* out_data, size_t total, bool epilogue) {
    const FusedElementwiseParams* fp = (const FusedElementwiseParams*)node->params;
    const float* ind[32];
    size_t innum[32];
    if (!out_data)
        return -1;
    int ni = fused_bind(node, fp, epilogue ? 2 : 0, epilogue, ind, innum);
    if (ni < 0 || (!epilogue && !fused_index_maps_valid(fp, ni, innum)))
        return -1;
    FusedJob job = {fp, ind, innum, out_data, total, epilogue, false};
    cpu_parallel(fused_task, &job, (total + FE_BLK - 1) / FE_BLK, total);
    return atomic_load(&job.failed) ? -1 : 0;
}

/**
 * Run a 2-D f32 matmul whose operands were folded from transposes, reading them in place.
 * @param node (struct IRNode*)
 * @param out_data (float*)
 * @return (int)
 */
static int matmul_transposed_f32(struct IRNode* node, float* out_data) {
    Tensor* a = node->inputs[0];
    Tensor* b = node->inputs[1];
    bool ta   = node->gemm_trans & 1;
    bool tb   = node->gemm_trans & 2;
    if (!out_data || a->ndim != 2 || b->ndim != 2 || a->dtype != DTYPE_FLOAT32 ||
        b->dtype != DTYPE_FLOAT32 || !a->data || !b->data)
        return -1;
    int M  = ta ? a->shape[1] : a->shape[0];
    int K  = ta ? a->shape[0] : a->shape[1];
    int N  = tb ? b->shape[0] : b->shape[1];
    int Kb = tb ? b->shape[1] : b->shape[0];
    if (K != Kb || node->output->numel != (size_t)M * (size_t)N)
        return -1;
    const float* A = (const float*)a->data;
    const float* B = (const float*)b->data;
    if (cml_blas_sgemm_ex(get_blas_context(), A, B, out_data, M, N, K, 1.0f, 0.0f, ta, tb) == 0)
        return 0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++)
                acc += A[ta ? (size_t)k * M + i : (size_t)i * K + k] *
                       B[tb ? (size_t)j * K + k : (size_t)k * N + j];
            out_data[(size_t)i * N + j] = acc;
        }
    return 0;
}

typedef struct {
    CMLBlasContext* blas;
    CMLGemm first;
    size_t a_stride, b_stride, c_stride;
} BatchGemmJob;

/**
 * Compute products [start, end) of a batch inside a serial BLAS region.
 * @param data (void*) - BatchGemmJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void batch_gemm_task(void* data, size_t start, size_t end) {
    const BatchGemmJob* j = data;
    for (size_t i = start; i < end; i++) {
        CMLGemm p = j->first;
        p.A += i * j->a_stride;
        p.B += i * j->b_stride;
        p.C += i * j->c_stride;
        cml_blas_sgemm_ld(j->blas, &p);
    }
}

/**
 * Maximum of a contiguous run where any NaN wins; the lanes only settle clear-cut results.
 * @param in (const float*)
 * @param len (size_t)
 * @return (float)
 */
static float max_run_f32(const float* in, size_t len) {
    enum { LANES = 32 };
    if (len >= 2 * LANES) {
        float lane[LANES];
        memcpy(lane, in, sizeof(lane));
        size_t r = LANES;
        for (; r + LANES <= len; r += LANES)
            for (int l = 0; l < LANES; l++) {
                float v = in[r + l];
                lane[l] = ((v != v) | (v > lane[l])) ? v : lane[l];
            }
        float mx = lane[0];
        for (int l = 1; l < LANES; l++)
            mx = lane[l] != lane[l] || lane[l] > mx ? lane[l] : mx;
        for (; r < len; r++)
            mx = in[r] != in[r] || in[r] > mx ? in[r] : mx;
        if (mx == mx && mx != 0.0f)
            return mx;
    }
    float mx = in[0];
    for (size_t r = 1; r < len; r++)
        if (in[r] != in[r] || in[r] > mx)
            mx = in[r];
    return mx;
}

/**
 * Reduce a [len, w] slab with row stride `stride` down its columns for SUM, MEAN or MAX_REDUCE.
 * @param t (UOpType)
 * @param in (const float*)
 * @param len (size_t)
 * @param w (size_t)
 * @param stride (size_t)
 * @param out (float*)
 * @return (void)
 */
static void reduce_slab_f32(UOpType t, const float* in, size_t len, size_t w, size_t stride,
                            float* out) {
    if (t == UOP_MAX_REDUCE) {
        if (w == 1 && stride == 1) {
            out[0] = max_run_f32(in, len);
            return;
        }
        float* restrict mx = out;
        memcpy(mx, in, w * sizeof(float));
        for (size_t r = 1; r < len; r++) {
            const float* v = in + r * stride;
            for (size_t c = 0; c < w; c++)
                mx[c] = ((v[c] != v[c]) | (v[c] > mx[c])) ? v[c] : mx[c];
        }
        return;
    }
    if (w == 1 && stride == 1)
        out[0] = simd_sum_float(in, len);
    else
        simd_sum_float_columns(in, len, w, stride, out);
    if (t == UOP_MEAN && len > 0)
        for (size_t c = 0; c < w; c++)
            out[c] /= (float)len;
}

#define PROLOGUE_WIDTH 64

typedef struct {
    const struct IRNode* node;
    const float* const* ind;
    const size_t* innum;
    float* out;
    size_t blocks;
    atomic_bool failed;
} PrologueJob;

/**
 * Evaluate and reduce column blocks [start, end), counted across all outer slabs.
 * @param data (void*) - PrologueJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void reduce_prologue_task(void* data, size_t start, size_t end) {
    PrologueJob* j                   = data;
    const FusedElementwiseParams* fp = j->node->prologue;
    size_t len = j->node->prologue_len, inner = j->node->prologue_inner;
    size_t width   = inner < PROLOGUE_WIDTH ? inner : PROLOGUE_WIDTH;
    size_t scratch = (size_t)fp->num_steps * FE_BLK;
    float* tmp     = cml_malloc((scratch + len * width) * sizeof(float));
    if (!tmp) {
        atomic_store(&j->failed, true);
        return;
    }
    float* slab = tmp + scratch;
    for (size_t b = start; b < end; b++) {
        size_t o = b / j->blocks, c0 = b % j->blocks * width;
        size_t w = inner - c0 < width ? inner - c0 : width;
        if (w == inner)
            fused_eval_range(fp, j->ind, j->innum, tmp, o * len * inner, len * inner, slab, false);
        else
            for (size_t r = 0; r < len; r++)
                fused_eval_range(fp, j->ind, j->innum, tmp, (o * len + r) * inner + c0, w,
                                 slab + r * w, false);
        reduce_slab_f32(j->node->type, slab, len, w, w, j->out + o * inner + c0);
    }
    cml_free(tmp);
}

#define RUN_LEAVES 256
#define RUN_LEAF_MIN 4096

typedef struct {
    UOpType type;
    const float* in;
    const PrologueJob* pro;
    size_t at[RUN_LEAVES + 1];
    float part[RUN_LEAVES];
    atomic_bool failed;
} RunJob;

/**
 * Reduce leaves [start, end) of a run, evaluating its prologue first when it has one.
 * @param data (void*) - RunJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void reduce_run_task(void* data, size_t start, size_t end) {
    RunJob* j                        = data;
    const FusedElementwiseParams* fp = j->pro ? j->pro->node->prologue : NULL;
    size_t scratch = fp ? (size_t)fp->num_steps * FE_BLK : 0, longest = 0;
    for (size_t k = start; k < end; k++)
        longest = j->at[k + 1] - j->at[k] > longest ? j->at[k + 1] - j->at[k] : longest;
    float* tmp = fp && start < end ? cml_malloc((scratch + longest) * sizeof(float)) : NULL;
    if (fp && start < end && !tmp) {
        atomic_store(&j->failed, true);
        return;
    }
    for (size_t k = start; k < end; k++) {
        size_t at = j->at[k], n = j->at[k + 1] - at;
        const float* in = fp ? tmp + scratch : j->in + at;
        if (fp)
            fused_eval_range(fp, j->pro->ind, j->pro->innum, tmp, at, n, tmp + scratch, false);
        j->part[k] = j->type == UOP_MAX_REDUCE ? max_run_f32(in, n) : simd_sum_float(in, n);
    }
    cml_free(tmp);
}

/**
 * SUM, MEAN or MAX_REDUCE of one run in parallel, redone whole when the sum is NaN.
 * @param t (UOpType)
 * @param in (const float*) - the run, unless a prologue produces it
 * @param pro (const PrologueJob*) - or NULL
 * @param n (size_t)
 * @param out (float*)
 * @return (int) 0, or -1 when out of memory
 */
static int reduce_run_f32(UOpType t, const float* in, const PrologueJob* pro, size_t n,
                          float* out) {
    RunJob job = {.type = t, .in = in, .pro = pro};
    for (size_t most = RUN_LEAVES;; most = 1) {
        size_t leaves = 1;
        while (leaves < most && n / leaves >= 2 * RUN_LEAF_MIN)
            leaves *= 2;
        job.at[leaves] = n;
        for (size_t step = leaves; step > 1; step /= 2)
            for (size_t k = 0; k < leaves; k += step)
                job.at[k + step / 2] = job.at[k] + (job.at[k + step] - job.at[k]) / 2;
        cpu_parallel(reduce_run_task, &job, leaves, n);
        if (atomic_load(&job.failed))
            return -1;
        if (t == UOP_MAX_REDUCE) {
            *out = max_run_f32(job.part, leaves);
            return 0;
        }
        for (size_t step = 1; step < leaves; step *= 2)
            for (size_t k = 0; k < leaves; k += 2 * step)
                job.part[k] += job.part[k + step];
        *out = t == UOP_MEAN ? job.part[0] / (float)n : job.part[0];
        if (*out == *out || leaves == 1)
            return 0;
    }
}

/**
 * Evaluate a folded elementwise prologue slab by slab and reduce each slab over its axis.
 * @param node (struct IRNode*)
 * @param out_data (float*)
 * @param total (size_t)
 * @return (int)
 */
static int cml_apply_reduce_prologue(struct IRNode* node, float* out_data, size_t total) {
    const FusedElementwiseParams* fp = node->prologue;
    size_t len = node->prologue_len, inner = node->prologue_inner;
    const float* ind[32];
    size_t innum[32];
    int ni = fused_bind(node, fp, 0, false, ind, innum);
    if (!out_data || ni < 0 || len == 0 || inner == 0 || total % inner ||
        !fused_index_maps_valid(fp, ni, innum))
        return -1;
    PrologueJob job = {.node = node, .ind = ind, .innum = innum, .out = out_data};
    if (total == 1)
        return reduce_run_f32(node->type, NULL, &job, len, out_data);
    job.blocks = (inner + PROLOGUE_WIDTH - 1) / PROLOGUE_WIDTH;
    cpu_parallel(reduce_prologue_task, &job, total / inner * job.blocks, total * len);
    return atomic_load(&job.failed) ? -1 : 0;
}

typedef struct {
    UOpType type;
    const float* in;
    float* out;
    size_t len, inner;
} ReduceJob;

/**
 * Reduce outer slabs [start, end).
 * @param data (void*) - ReduceJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void reduce_outer_task(void* data, size_t start, size_t end) {
    enum { SHORT = 16, ROWS = 64 };
    const ReduceJob* j = data;
    size_t o           = start;
    if (j->inner == 1 && j->len <= SHORT)
        for (; o + ROWS <= end; o += ROWS) {
            float cols[SHORT * ROWS];
            const float* in = j->in + o * j->len;
            for (size_t k = 0; k < j->len; k++)
                for (size_t r = 0; r < ROWS; r++)
                    cols[k * ROWS + r] = in[r * j->len + k];
            reduce_slab_f32(j->type, cols, j->len, ROWS, ROWS, j->out + o);
        }
    for (; o < end; o++)
        reduce_slab_f32(j->type, j->in + o * j->len * j->inner, j->len, j->inner, j->inner,
                        j->out + o * j->inner);
}

/**
 * Reduce columns [start, end) of a single slab.
 * @param data (void*) - ReduceJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void reduce_columns_task(void* data, size_t start, size_t end) {
    const ReduceJob* j = data;
    if (start < end)
        reduce_slab_f32(j->type, j->in + start, j->len, end - start, j->inner, j->out + start);
}

/**
 * Write exp(in[i] - top) for a contiguous run.
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @param top (float)
 * @return (void)
 */
static void exp_shifted(const float* in, float* out, size_t n, float top) {
    for (size_t i = 0; i < n; i++)
        out[i] = in[i] - top;
    simd_libm_exp_f32(out, out, n);
}

/**
 * Softmax of lanes [start, end), walking neighbouring lanes together row by row.
 * @param data (void*) - ReduceJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void softmax_lanes_task(void* data, size_t start, size_t end) {
    const ReduceJob* j = data;
    float top[LANE_BLOCK], sum[LANE_BLOCK];
    for (size_t lane = start, w; lane < end; lane += w) {
        size_t m     = lane % j->inner;
        w            = end - lane < j->inner - m ? end - lane : j->inner - m;
        w            = w < LANE_BLOCK ? w : LANE_BLOCK;
        size_t base  = (lane - m) * j->len + m;
        size_t limit = base + j->len * j->inner;
        reduce_slab_f32(UOP_MAX_REDUCE, j->in + base, j->len, w, j->inner, top);
        if (j->inner == 1) {
            float* run = j->out + base;
            exp_shifted(j->in + base, run, j->len, top[0]);
            reduce_slab_f32(UOP_SUM, run, j->len, 1, 1, sum);
            float total = sum[0];
            for (size_t i = 0; i < j->len; i++)
                run[i] /= total;
            continue;
        }
        for (size_t r = base; r < limit; r += j->inner) {
            for (size_t c = 0; c < w; c++)
                j->out[r + c] = j->in[r + c] - top[c];
            if (w < j->inner)
                simd_libm_exp_f32(j->out + r, j->out + r, w);
        }
        if (w == j->inner)
            simd_libm_exp_f32(j->out + base, j->out + base, limit - base);
        reduce_slab_f32(UOP_SUM, j->out + base, j->len, w, j->inner, sum);
        for (size_t r = base; r < limit; r += j->inner)
            for (size_t c = 0; c < w; c++)
                j->out[r + c] /= sum[c];
    }
}

typedef struct {
    const float* in;
    const float* w;
    const float* bias;
    float* out;
    int batch, in_channels, out_channels, in_h, in_w, out_h, out_w;
    int kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w;
} DirectConvData;

#define LANE_GATHER 16

/**
 * Index of the extreme of each of w neighbouring lanes; the first NaN or first best value wins.
 * @param in (const float*)
 * @param len (size_t)
 * @param w (size_t) - at most LANE_BLOCK
 * @param stride (size_t) - elements between rows
 * @param largest (bool)
 * @param best (float*)
 * @param at (uint32_t*)
 * @return (void)
 */
static void arg_lanes(const float* in, size_t len, size_t w, size_t stride, bool largest,
                      float* restrict best, uint32_t* restrict at) {
    float sign = largest ? 1.0f : -1.0f;
    for (size_t c = 0; c < w; c++) {
        best[c] = in[c] * sign;
        at[c]   = 0;
    }
    for (size_t r = 1; r < len; r++) {
        const float* row = in + r * stride;
        for (size_t c = 0; c < w; c++) {
            float v    = row[c] * sign;
            int better = (best[c] == best[c]) & ((v != v) | (v > best[c]));
            best[c]    = better ? v : best[c];
            at[c]      = better ? (uint32_t)r : at[c];
        }
    }
}

/**
 * Index of the extreme of one contiguous run, by the same rule as arg_lanes.
 * @param in (const float*)
 * @param len (size_t)
 * @param largest (bool)
 * @return (size_t)
 */
static size_t arg_run(const float* in, size_t len, bool largest) {
    float best[LANE_BLOCK];
    uint32_t at[LANE_BLOCK];
    size_t rows = len / LANE_BLOCK, w = rows ? LANE_BLOCK : 1, pick = 0;
    arg_lanes(in, rows ? rows : len, w, w, largest, best, at);
    if (!rows)
        return at[0];
    for (size_t c = 0; c < w; c++) {
        size_t p = (size_t)at[c] * w + c;
        float a = in[p], b = in[pick];
        bool beats = a == b ? p < pick : largest ? a > b : a < b;
        if (a != a ? b == b || p < pick : b == b && beats)
            pick = p;
    }
    for (size_t p = rows * w; p < len && in[pick] == in[pick]; p++)
        if (in[p] != in[p] || (largest ? in[p] > in[pick] : in[p] < in[pick]))
            pick = p;
    return pick;
}

/**
 * Reduce w lanes together in double precision, each folded in element order.
 * @param t (UOpType)
 * @param in (const float*)
 * @param len (size_t)
 * @param w (size_t) - at most LANE_BLOCK, or LANE_GATHER unless lanes are adjacent
 * @param stride (size_t) - elements between rows
 * @param step (size_t) - elements between lanes
 * @param out (float*)
 * @return (void)
 */
static void fold_lanes(UOpType t, const float* in, size_t len, size_t w, size_t stride, size_t step,
                       float* out) {
    double acc[LANE_BLOCK], aux[LANE_BLOCK] = {0};
    float tmp[LANE_GATHER];
    int passes = t == UOP_LOGSUMEXP || t == UOP_VAR || t == UOP_STD ? 2 : 1;
    for (size_t c = 0; c < w; c++)
        acc[c] = t == UOP_PROD || t == UOP_ALL               ? 1.0
                 : t == UOP_MIN_REDUCE || t == UOP_LOGSUMEXP ? (double)in[c * step]
                                                             : 0.0;
#define LANES(cond, expr)                                                                          \
    if (cond) {                                                                                    \
        for (size_t c = 0; c < w; c++) {                                                           \
            double v = row[c];                                                                     \
            expr;                                                                                  \
        }                                                                                          \
        break;                                                                                     \
    }
    for (int pass = 0; pass < passes; pass++) {
        for (size_t r = 0; r < len; r++) {
            const float* row = in + r * stride;
            if (step != 1 && w > 1) {
                for (size_t c = 0; c < w; c++)
                    tmp[c] = row[c * step];
                row = tmp;
            }
            switch (t) {
            case UOP_PROD:
                LANES(true, acc[c] = acc[c] != acc[c] ? acc[c] : acc[c] * v)
            case UOP_ANY:
                LANES(true, acc[c] = v != 0.0 ? 1.0 : acc[c])
            case UOP_ALL:
                LANES(true, acc[c] = v == 0.0 ? 0.0 : acc[c])
            case UOP_MIN_REDUCE:
                LANES(true, acc[c] = v != v || v < acc[c] ? v : acc[c])
            case UOP_LOGSUMEXP:
                LANES(pass == 0, acc[c] = v > acc[c] ? v : acc[c])
                LANES(true, aux[c] = aux[c] != aux[c] ? aux[c] : aux[c] + exp(v - acc[c]))
            default:
                LANES(pass == 0, acc[c] += v)
                LANES(true, aux[c] += (v - acc[c]) * (v - acc[c]))
            }
            if (w == 1 && ((t == UOP_ANY && acc[0] == 1.0) || (t == UOP_ALL && acc[0] == 0.0)))
                break;
        }
        if (passes == 2 && pass == 0 && t != UOP_LOGSUMEXP)
            for (size_t c = 0; c < w; c++)
                acc[c] /= (double)len;
    }
#undef LANES
    for (size_t c = 0; c < w; c++) {
        double v = aux[c] / (double)len;
        out[c]   = (float)(passes == 1          ? acc[c]
                           : t == UOP_LOGSUMEXP ? (isinf(acc[c]) ? acc[c] : acc[c] + log(aux[c]))
                           : t == UOP_STD       ? sqrt(v)
                                                : v);
    }
}

/**
 * Reduce lanes [start, end), walking neighbouring lanes together row by row.
 * @param data (void*) - ReduceJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void reduce_lanes_task(void* data, size_t start, size_t end) {
    const ReduceJob* j = data;
    bool arg = j->type == UOP_ARGMAX || j->type == UOP_ARGMIN, largest = j->type == UOP_ARGMAX;
    for (size_t lane = start, w; lane < end; lane += w) {
        size_t m        = lane % j->inner;
        const float* in = j->in + (lane - m) * j->len + m;
        if (j->inner == 1) {
            w = arg ? 1 : end - lane < LANE_GATHER ? end - lane : LANE_GATHER;
            if (arg)
                j->out[lane] = (float)arg_run(in, j->len, largest);
            else
                fold_lanes(j->type, in, j->len, w, 1, j->len, j->out + lane);
            continue;
        }
        w = end - lane < j->inner - m ? end - lane : j->inner - m;
        w = w < LANE_BLOCK ? w : LANE_BLOCK;
        if (arg) {
            float best[LANE_BLOCK];
            uint32_t at[LANE_BLOCK];
            arg_lanes(in, j->len, w, j->inner, largest, best, at);
            for (size_t c = 0; c < w; c++)
                j->out[lane + c] = (float)at[c];
        } else {
            fold_lanes(j->type, in, j->len, w, j->inner, 1, j->out + lane);
        }
    }
}

/**
 * f32 reduction `kind` over the axis named by the node params, or over the whole tensor.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param rp (const ReduceParams*)
 * @param out (float*)
 * @param kind (UOpType)
 * @return (void)
 */
static void reduce_axis_f32(const float* in, const Tensor* inp, const ReduceParams* rp, float* out,
                            UOpType kind) {
    int dim = -1;
    if (rp && rp->dims && rp->num_dims > 0)
        dim = rp->dims[0] < 0 ? rp->dims[0] + inp->ndim : rp->dims[0];
    size_t outer  = 1;
    ReduceJob job = {.type = kind, .in = in, .out = out, .len = inp->numel, .inner = 1};
    if (dim >= 0 && dim < inp->ndim)
        cml_lanes_of(inp, dim, &outer, &job.len, &job.inner);
    if (job.len == 0)
        return;
    size_t cost = kind == UOP_LOGSUMEXP ? 8 : 1;
    cpu_parallel(reduce_lanes_task, &job, outer * job.inner, inp->numel * cost);
}

#define CUM_BLOCK 256

typedef struct {
    UOpType kind;
    const float* in;
    float* out;
    size_t count, inner;
} CumJob;

/**
 * Fold one value into a running cumulative scan.
 * @param kind (UOpType)
 * @param run (double)
 * @param v (double)
 * @return (double)
 */
static inline double cum_step(UOpType kind, double run, double v) {
    switch (kind) {
    case UOP_CUMSUM:
        return run + v;
    case UOP_CUMPROD:
        return run * v;
    case UOP_CUMMAX:
        return v != v || v > run ? v : run;
    case UOP_CUMMIN:
        return v != v || v < run ? v : run;
    default: {
        double mx = run > v ? run : v;
        return isinf(mx) && mx < 0 ? mx : mx + log(exp(run - mx) + exp(v - mx));
    }
    }
}

/**
 * Scan lanes [start, end), walking neighbouring lanes together row by row.
 * @param data (void*) - CumJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void cum_task(void* data, size_t start, size_t end) {
    const CumJob j = *(const CumJob*)data;
    double init    = j.kind == UOP_CUMPROD  ? 1.0
                     : j.kind == UOP_CUMSUM ? 0.0
                     : j.kind == UOP_CUMMIN ? INFINITY
                                            : -INFINITY;
    double run[CUM_BLOCK];
    for (size_t lane = start, w; lane < end; lane += w) {
        size_t m    = lane % j.inner;
        size_t base = (lane - m) * j.count + m;
        w           = end - lane < j.inner - m ? end - lane : j.inner - m;
        if (w == 1) {
            double acc = init;
            for (size_t i = base, n = 0; n < j.count; n++, i += j.inner) {
                acc      = cum_step(j.kind, acc, j.in[i]);
                j.out[i] = (float)acc;
            }
            continue;
        }
        w = w < CUM_BLOCK ? w : CUM_BLOCK;
        for (size_t c = 0; c < w; c++)
            run[c] = init;
        for (size_t n = 0; n < j.count; n++) {
            const float* in = j.in + base + n * j.inner;
            float* out      = j.out + base + n * j.inner;
            for (size_t c = 0; c < w; c++) {
                run[c] = cum_step(j.kind, run[c], in[c]);
                out[c] = (float)run[c];
            }
        }
    }
}

/**
 * f32 cumulative scan `kind` along the axis named by the node params, the last one by default.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param cp (const CumsumParams*)
 * @param out (float*)
 * @param kind (UOpType)
 * @return (void)
 */
static void cum_axis_f32(const float* in, const Tensor* inp, const CumsumParams* cp, float* out,
                         UOpType kind) {
    int dim = cp ? cp->dim : inp->ndim - 1;
    if (dim < 0)
        dim += inp->ndim;
    if (dim < 0 || dim >= inp->ndim)
        dim = inp->ndim - 1;
    size_t outer;
    CumJob job = {.kind = kind, .in = in, .out = out};
    cml_lanes_of(inp, dim, &outer, &job.count, &job.inner);
    cpu_parallel(cum_task, &job, outer * job.inner, inp->numel);
}

/**
 * Extract the diagonal over the (dim1, dim2) plane of a rank-N input into a trailing axis.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param out_t (const Tensor*)
 * @param offset (int)
 * @param dim1 (int)
 * @param dim2 (int)
 * @param out (float*)
 * @return (int) 0, or -1 on an unsupported shape
 */
static int diagonal_nd_f32(const float* in, const Tensor* inp, const Tensor* out_t, int offset,
                           int dim1, int dim2, float* out) {
    int nd = inp->ndim;
    if (nd < 2 || nd > CML_MAX_NDIM || dim1 == dim2)
        return -1;
    if (dim1 < 0 || dim1 >= nd || dim2 < 0 || dim2 >= nd)
        return -1;

    size_t in_str[CML_MAX_NDIM];
    cml_strides_nd(inp->shape, nd, in_str);

    int map[CML_MAX_NDIM], oi = 0;
    for (int d = 0; d < nd; d++)
        if (d != dim1 && d != dim2)
            map[oi++] = d;

    for (size_t i = 0; i < out_t->numel; i++) {
        size_t rem = i, src = 0, k = 0;
        for (int j = oi; j >= 0; j--) {
            size_t c = rem % (size_t)out_t->shape[j];
            rem /= (size_t)out_t->shape[j];
            if (j == oi)
                k = c;
            else
                src += c * in_str[map[j]];
        }
        size_t r = (offset >= 0) ? k : k + (size_t)(-offset);
        size_t c = (offset >= 0) ? k + (size_t)offset : k;
        if (r >= (size_t)inp->shape[dim1] || c >= (size_t)inp->shape[dim2]) {
            out[i] = 0.0f;
            continue;
        }
        out[i] = in[src + r * in_str[dim1] + c * in_str[dim2]];
    }
    return 0;
}

/**
 * Thread-pool task computing a contiguous range of (batch, out_channel, out_row) conv outputs.
 * @param vd (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void direct_conv_task(void* vd, size_t start, size_t end) {
    DirectConvData* d = (DirectConvData*)vd;
    int OC = d->out_channels, OH = d->out_h, OW = d->out_w, IC = d->in_channels;
    int IH = d->in_h, IW = d->in_w, KH = d->kernel_h, KW = d->kernel_w;
    for (size_t idx = start; idx < end; idx++) {
        int oh           = (int)(idx % (size_t)OH);
        size_t t         = idx / (size_t)OH;
        int oc           = (int)(t % (size_t)OC);
        int n            = (int)(t / (size_t)OC);
        const float* woc = d->w + (size_t)oc * IC * KH * KW;
        float b0         = d->bias ? d->bias[oc] : 0.0f;
        float* orow      = d->out + (((size_t)n * OC + oc) * OH + oh) * OW;
        for (int ow = 0; ow < OW; ow++)
            orow[ow] = b0;
        for (int ic = 0; ic < IC; ic++) {
            const float* inb = d->in + ((size_t)n * IC + ic) * IH * IW;
            const float* win = woc + (size_t)ic * KH * KW;
            for (int kh_i = 0; kh_i < KH; kh_i++) {
                int ih = oh * d->stride_h + kh_i * d->dilation_h - d->pad_h;
                if (ih < 0 || ih >= IH)
                    continue;
                const float* irow = inb + (size_t)ih * IW;
                const float* wrow = win + (size_t)kh_i * KW;
                for (int kw_i = 0; kw_i < KW; kw_i++) {
                    float wv = wrow[kw_i];
                    if (d->stride_w == 1 && d->dilation_w == 1) {
                        int off   = kw_i - d->pad_w;
                        int ow_lo = off < 0 ? -off : 0;
                        int ow_hi = IW - off;
                        if (ow_hi > OW)
                            ow_hi = OW;
                        for (int ow = ow_lo; ow < ow_hi; ow++)
                            orow[ow] += wv * irow[ow + off];
                    } else {
                        for (int ow = 0; ow < OW; ow++) {
                            int iw = ow * d->stride_w + kw_i * d->dilation_w - d->pad_w;
                            if (iw >= 0 && iw < IW)
                                orow[ow] += wv * irow[iw];
                        }
                    }
                }
            }
        }
    }
}

/**
 * Return the data of `t` as `dt`: in place if it matches, else a copy in *tmp (caller frees).
 * @param t (const Tensor*)
 * @param dt (DType)
 * @param tmp (void**) - receives the copy, or NULL
 * @return (void*) - NULL on failure
 */
static void* operand_as(const Tensor* t, DType dt, void** tmp) {
    *tmp = NULL;
    if (!t || !t->data)
        return NULL;
    if (t->dtype == dt)
        return t->data;
    void* b = cml_malloc(t->numel * cml_dtype_size(dt));
    if (!b)
        return NULL;
    if (cml_cast_buffer(t->data, t->dtype, b, dt, t->numel) != 0) {
        cml_free(b);
        return NULL;
    }
    *tmp = b;
    return b;
}

/**
 * Return a `dt` output buffer; for other dtypes a temporary the caller casts back and frees.
 * @param out (Tensor*)
 * @param dt (DType)
 * @param tmp (void**) - receives the temporary, or NULL
 * @return (void*)
 */
static void* result_as(Tensor* out, DType dt, void** tmp) {
    *tmp = NULL;
    if (out->dtype == dt)
        return out->data;
    *tmp = cml_malloc(out->numel * cml_dtype_size(dt));
    return *tmp;
}

/**
 * Return the flat offset into a broadcast mask or bias tensor for one attention position.
 * @param t (const Tensor*)
 * @param b (int)
 * @param h (int)
 * @param sq (int)
 * @param sk (int)
 * @return (size_t)
 */
static size_t sdpa_bcast_index(const Tensor* t, int b, int h, int sq, int sk) {
    int coord[4] = {b, h, sq, sk};
    int offset   = 4 - t->ndim;
    size_t off   = 0;
    for (int d = 0; d < t->ndim; d++) {
        int c  = coord[d + offset];
        int sz = t->shape[d];
        off    = off * (size_t)sz + (size_t)(sz == 1 ? 0 : c);
    }
    return off;
}

typedef struct {
    const float* in;
    float* out;
    int N, C, H, W, kh, kw, sh, sw, ph, pw, dh, dw, OH, OW;
    size_t K;
    int fast;
} Im2colData;

/**
 * Parallel im2col task over disjoint (n,c) channels; `fast` selects the unpadded contiguous path.
 * @param vd (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void im2col_task(void* vd, size_t start, size_t end) {
    Im2colData* d = (Im2colData*)vd;
    int C = d->C, H = d->H, W = d->W, kh = d->kh, kw = d->kw, OH = d->OH, OW = d->OW;
    size_t K = d->K;
    for (size_t unit = start; unit < end; unit++) {
        int n            = (int)(unit / (size_t)C);
        int c            = (int)(unit % (size_t)C);
        const float* xch = d->in + ((size_t)n * C + c) * H * W;
        if (d->fast) {
            for (int ki = 0; ki < kh; ki++)
                for (int kj = 0; kj < kw; kj++) {
                    size_t col = ((size_t)c * kh + ki) * kw + kj;
                    for (int oh = 0; oh < OH; oh++) {
                        const float* src = xch + (size_t)(oh + ki) * W + kj;
                        float* dst       = d->out + ((size_t)(n * OH + oh) * OW) * K + col;
                        for (int ow = 0; ow < OW; ow++)
                            dst[(size_t)ow * K] = src[ow];
                    }
                }
        } else {
            for (int ki = 0; ki < kh; ki++)
                for (int kj = 0; kj < kw; kj++) {
                    size_t col = ((size_t)c * kh + ki) * kw + kj;
                    for (int oh = 0; oh < OH; oh++) {
                        int ih      = oh * d->sh + ki * d->dh - d->ph;
                        bool row_ok = (ih >= 0 && ih < H);
                        for (int ow = 0; ow < OW; ow++) {
                            int iw     = ow * d->sw + kj * d->dw - d->pw;
                            size_t row = (size_t)(n * OH + oh) * OW + ow;
                            d->out[row * K + col] =
                                (row_ok && iw >= 0 && iw < W) ? xch[(size_t)ih * W + iw] : 0.0f;
                        }
                    }
                }
        }
    }
}

float* cml_unview_output(Tensor* out, const float* in_data) {
    if (!out->owns_data || out->data == (const void*)in_data) {
        size_t size    = out->numel * cml_dtype_size(out->dtype);
        float* new_buf = (float*)cml_buffer_cache_alloc(size);
        if (!new_buf)
            return NULL;
        out->data              = new_buf;
        out->owns_data         = true;
        out->from_buffer_cache = true;
    }
    out->storage_offset = 0;
    if (out->strides)
        cml_strides_nd(out->shape, out->ndim, out->strides);
    out->is_contiguous = true;
    return (float*)out->data;
}

/**
 * Execute a movement node via the RANGE-indexed executor (CML_RANGEIFY).
 * @param node struct IRNode*
 * @return int
 */
static int try_rangeify_movement(struct IRNode* node) {
    if (!cml_flag_enabled(CML_FLAG_RANGEIFY) ||
        (!cml_ir_is_view_op(node->type) && node->type != UOP_PAD))
        return 0;
    Tensor* in  = node->num_inputs >= 1 && node->inputs ? node->inputs[0] : NULL;
    Tensor* out = node->output;
    if (!in || !out || in->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return 0;
    if (!in->data || !in->is_contiguous || in->storage_offset != 0 || in->ndim <= 0)
        return 0;
    const float* in_data = (const float*)in->data;
    if (!cml_unview_output(out, in_data))
        return 0;
    if (!cml_rangeify_exec_movement(node))
        return 0;
    tensor_storage_drop_if_detached(out);
    mark_executed(node);
    return 1;
}

#define UNARY_CASE(uop, expr)                                                                      \
    case uop:                                                                                      \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = in[i];                                                                       \
            out[i]  = (expr);                                                                      \
        }                                                                                          \
        return true;

#define UNARY_SIMD(uop, fn)                                                                        \
    case uop:                                                                                      \
        fn(in, out, n);                                                                            \
        return true;

/**
 * Evaluate an elementwise unary op over n <= FE_BLK contiguous floats.
 * @param t (UOpType)
 * @param cp (const ClampParams*) - op params, may be NULL
 * @param in (const float*)
 * @param out (float*) - must not overlap in
 * @param n (size_t)
 * @return (bool) - false when the op has no kernel here
 */
static bool unary_block_f32(UOpType t, const ClampParams* cp, const float* in, float* out,
                            size_t n) {
    switch (t) {
        UNARY_SIMD(UOP_NEG, simd_neg_f32)
        UNARY_SIMD(UOP_EXP, simd_exp_f32)
        UNARY_SIMD(UOP_LOG, simd_log_f32)
        UNARY_SIMD(UOP_SQRT, simd_sqrt_f32)
        UNARY_SIMD(UOP_ABS, simd_abs_f32)
        UNARY_SIMD(UOP_SIGMOID, simd_sigmoid_f32)
        UNARY_SIMD(UOP_TANH, simd_tanh_f32)
        UNARY_SIMD(UOP_SIN, simd_sin_f32)
        UNARY_SIMD(UOP_COS, simd_cos_f32)
        UNARY_SIMD(UOP_TAN, simd_tan_f32)
        UNARY_SIMD(UOP_RECIP, simd_recip_f32)
        UNARY_CASE(UOP_SIGN, (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f))
        UNARY_CASE(UOP_FLOOR, floorf(x))
        UNARY_CASE(UOP_CEIL, ceilf(x))
        UNARY_CASE(UOP_ROUND, rintf(x))
        UNARY_CASE(UOP_TRUNC, truncf(x))
        UNARY_CASE(UOP_LOG2, log2f(x))
        UNARY_CASE(UOP_LOG10, log10f(x))
        UNARY_CASE(UOP_EXP2, exp2f(x))
        UNARY_CASE(UOP_ASIN, asinf(x))
        UNARY_CASE(UOP_ACOS, acosf(x))
        UNARY_SIMD(UOP_ATAN, simd_atan_f32)
        UNARY_CASE(UOP_SINH, sinhf(x))
        UNARY_CASE(UOP_COSH, coshf(x))
        UNARY_CASE(UOP_ASINH, asinhf(x))
        UNARY_CASE(UOP_ACOSH, acoshf(x))
        UNARY_CASE(UOP_ATANH, atanhf(x))
        UNARY_CASE(UOP_SQUARE, x * x)
        UNARY_CASE(UOP_RSQRT, 1.0f / sqrtf(x))
        UNARY_SIMD(UOP_ERF, simd_erf_f32)
        UNARY_CASE(UOP_ERFC, erfcf(x))
        UNARY_CASE(UOP_ISINF, isinf(x) ? 1.0f : 0.0f)
        UNARY_CASE(UOP_ISNAN, isnan(x) ? 1.0f : 0.0f)
        UNARY_CASE(UOP_ISFINITE, isfinite(x) ? 1.0f : 0.0f)
        UNARY_CASE(UOP_LOGICAL_NOT, (x == 0.0f) ? 1.0f : 0.0f)
        UNARY_CASE(UOP_BITWISE_NOT, (float)(~(int32_t)x))
        UNARY_CASE(UOP_RELU, x < 0.0f ? 0.0f : x)
        UNARY_CASE(UOP_RELU6, isnan(x) ? x : fminf(fmaxf(x, 0.0f), 6.0f))
        UNARY_CASE(UOP_HARD_SIGMOID, isnan((x + 3.0f) / 6.0f)
                                         ? (x + 3.0f) / 6.0f
                                         : fminf(fmaxf((x + 3.0f) / 6.0f, 0.0f), 1.0f))
        UNARY_CASE(UOP_HARD_TANH, isnan(x) ? x : fminf(fmaxf(x, -1.0f), 1.0f))
        UNARY_CASE(UOP_QUICK_GELU, x * (1.0f / (1.0f + expf(-1.702f * x))))
        UNARY_CASE(UOP_SOFTSIGN, x / (1.0f + fabsf(x)))
        UNARY_CASE(UOP_SELU,
                   1.0507009873554805f * (x > 0.0f ? x : 1.6732632423543772f * (expf(x) - 1.0f)))
        UNARY_CASE(UOP_SILU, x / (1.0f + expf(-x)))
        UNARY_CASE(UOP_HARDSWISH, x >= 3.0f ? x : (x <= -3.0f ? 0.0f : x * (x + 3.0f) / 6.0f))
    case UOP_SOFTPLUS:
    case UOP_LOGSIGMOID:
    case UOP_MISH:
        for (size_t i = 0; i < n; i++)
            out[i] = -fabsf(in[i]);
        simd_libm_exp_f32(out, out, n);
        for (size_t i = 0; i < n; i++)
            out[i] = t == UOP_LOGSIGMOID ? fminf(in[i], 0.0f) - log1pf(out[i])
                                         : fmaxf(in[i], 0.0f) + log1pf(out[i]);
        if (t == UOP_MISH) {
            simd_tanh_f32(out, out, n);
            for (size_t i = 0; i < n; i++)
                out[i] = out[i] != out[i] ? out[i] : in[i] * out[i];
        }
        return true;
    case UOP_ELU:
    case UOP_CELU: {
        float alpha = cp ? cp->min_val : 1.0f, scale = t == UOP_CELU ? alpha : 1.0f;
        for (size_t i = 0; i < n; i++)
            out[i] = in[i] > 0.0f ? in[i] : alpha * (expf(in[i] / scale) - 1.0f);
        return true;
    }
    case UOP_CLAMP: {
        float lo = cp ? cp->min_val : -INFINITY, hi = cp ? cp->max_val : INFINITY;
        for (size_t i = 0; i < n; i++) {
            float x = in[i] < lo ? lo : in[i];
            out[i]  = x > hi ? hi : x;
        }
        return true;
    }
    default:
        return false;
    }
}

#undef UNARY_CASE
#undef UNARY_SIMD

typedef struct {
    UOpType type;
    const ClampParams* params;
    const float* in;
    float* out;
    size_t in_n;
} UnaryJob;

/**
 * Evaluate elements [start, end) of a unary op, repeating an input shorter than the output.
 * @param data (void*) - UnaryJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void unary_task(void* data, size_t start, size_t end) {
    const UnaryJob* j = data;
    float tmp[FE_BLK];
    for (size_t i = start, n; i < end; i += n) {
        n               = end - i < FE_BLK ? end - i : FE_BLK;
        size_t p        = i % j->in_n;
        const float* in = j->in + p;
        if (p + n > j->in_n || in == j->out + i) {
            for (size_t k = 0; k < n; k++)
                tmp[k] = j->in[(i + k) % j->in_n];
            in = tmp;
        }
        unary_block_f32(j->type, j->params, in, j->out + i, n);
    }
}

#define ELEMENTWISE_WORK 8

/**
 * Execute an elementwise unary f32 op.
 * @param node struct IRNode*
 * @param out Tensor*
 * @param out_data float*
 * @param in float*
 * @param in_n size_t
 * @return int 0 on success, -1 when there is no input or no kernel
 */
static int exec_unary_f32(struct IRNode* node, Tensor* out, float* out_data, const float* in,
                          size_t in_n) {
    UnaryJob job = {node->type, (const ClampParams*)node->params, in, out_data, in_n};
    if (!in || !in_n || !unary_block_f32(node->type, NULL, in, out_data, 0))
        return -1;
    cpu_parallel(unary_task, &job, out->numel, out->numel * ELEMENTWISE_WORK);
    return 0;
}

typedef struct {
    const char* data;
    size_t esz, run, step;
    BcastIter it;
} ElemSrc;

/**
 * Bind an operand of a broadcast elementwise op.
 * @param s (ElemSrc*)
 * @param t (Tensor*)
 * @param data (const void*) - values of t
 * @param esz (size_t) - element size of data
 * @param out (Tensor*)
 * @return (bool)
 */
static bool elem_src_init(ElemSrc* s, Tensor* t, const void* data, size_t esz, Tensor* out) {
    if (!data || !t->numel || !bcast_iter_init(&s->it, t, out))
        return false;
    BcastIter same = s->it;
    s->data        = data;
    s->esz         = esz;
    s->run         = bcast_split_runs(&s->it, &same, &s->step, &s->step);
    return true;
}

/**
 * Operand values for output elements [i, i + n), gathered into tmp unless already contiguous.
 * @param s (const ElemSrc*)
 * @param i (size_t)
 * @param n (size_t)
 * @param tmp (void*)
 * @param held (const char**) - source of the scalar that fills tmp, or NULL
 * @return (const void*)
 */
static const void* elem_src_block(const ElemSrc* s, size_t i, size_t n, void* tmp,
                                  const char** held) {
    BcastIter it = s->it;
    size_t skip  = i % s->run;
    bcast_iter_seek(&it, i / s->run);
    for (size_t k = 0, m; k < n; k += m, skip = 0) {
        const char* src = s->data + (bcast_iter_next(&it) + skip * s->step) * s->esz;
        char* dst       = (char*)tmp + k * s->esz;
        m               = s->run - skip < n - k ? s->run - skip : n - k;
        if (m == n && s->step)
            return src;
        if (m == n && *held == src)
            return tmp;
        *held = NULL;
        if (s->step) {
            memcpy(dst, src, m * s->esz);
            continue;
        }
        size_t bytes = (m == n ? FE_BLK : m) * s->esz;
        memcpy(dst, src, s->esz);
        for (size_t done = s->esz; done < bytes; done *= 2)
            memcpy(dst + done, dst, done < bytes - done ? done : bytes - done);
        *held = m == n ? src : NULL;
    }
    return tmp;
}

typedef struct {
    void (*kernel)(UOpType, DType, const void* const*, void*, size_t);
    UOpType type;
    DType dtype;
    int num_src;
    ElemSrc src[3];
    char* out;
    size_t out_esz;
} ElemJob;

/**
 * Evaluate output elements [start, end) of a broadcast elementwise op, a block at a time.
 * @param data (void*) - ElemJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void elem_task(void* data, size_t start, size_t end) {
    const ElemJob* j    = data;
    const char* held[3] = {NULL, NULL, NULL};
    uint64_t tmp[3][FE_BLK];
    for (size_t i = start, n; i < end; i += n) {
        const void* in[3] = {NULL, NULL, NULL};
        n                 = end - i < FE_BLK ? end - i : FE_BLK;
        for (int k = 0; k < j->num_src; k++)
            in[k] = elem_src_block(&j->src[k], i, n, tmp[k], &held[k]);
        j->kernel(j->type, j->dtype, in, j->out + i * j->out_esz, n);
    }
}

/**
 * log(exp(a) + exp(b)), infinite when the larger operand is.
 * @param a (float)
 * @param b (float)
 * @return (float)
 */
static inline float logaddexp_f32(float a, float b) {
    float mx = fmaxf(a, b);
    return isinf(mx) ? mx : mx + logf(expf(a - mx) + expf(b - mx));
}

/**
 * Shift the integer part of a by b bits; shifts outside [0, 64) leave only the sign.
 * @param a (float)
 * @param b (float)
 * @param left (bool)
 * @return (float)
 */
static inline float shift_f32(float a, float b, bool left) {
    int64_t v = (int64_t)a, sh = (int64_t)b;
    bool in_range = sh >= 0 && sh < 64;
    if (left)
        return (float)(in_range ? (int64_t)((uint64_t)v << sh) : 0);
    return (float)(in_range ? v >> sh : (v < 0 ? -1 : 0));
}

/**
 * Evaluate an elementwise binary op over n contiguous float pairs.
 * @param t (UOpType)
 * @param dt (DType)
 * @param in (const void* const*)
 * @param dst (void*)
 * @param n (size_t)
 * @return (void)
 */
static void binary_kernel_f32(UOpType t, DType dt, const void* const* in, void* dst, size_t n) {
    const float *pa = in[0], *pb = in[1];
    float* out = dst;
    (void)dt;
#define BINARY_CASE(uop, expr)                                                                     \
    case uop:                                                                                      \
        for (size_t i = 0; i < n; i++) {                                                           \
            float a = pa[i], b = pb[i];                                                            \
            out[i] = (expr);                                                                       \
        }                                                                                          \
        break;
    switch (t) {
        BINARY_CASE(UOP_ADD, a + b)
        BINARY_CASE(UOP_SUB, a - b)
        BINARY_CASE(UOP_MUL, a * b)
        BINARY_CASE(UOP_DIV, a / b)
    case UOP_MAX:
        simd_max_f32(pa, pb, out, n);
        break;
        BINARY_CASE(UOP_MINIMUM, ((a != a) || (b != b)) ? (a + b) : (a < b ? a : b))
        BINARY_CASE(UOP_IDIV, floorf(a / b))
        BINARY_CASE(UOP_MOD, fmodf(a, b))
        BINARY_CASE(UOP_COPYSIGN, copysignf(a, b))
        BINARY_CASE(UOP_LOGADDEXP, logaddexp_f32(a, b))
        BINARY_CASE(UOP_LSHIFT, shift_f32(a, b, true))
        BINARY_CASE(UOP_RSHIFT, shift_f32(a, b, false))
        BINARY_CASE(UOP_BITWISE_AND, (float)((int32_t)a & (int32_t)b))
        BINARY_CASE(UOP_BITWISE_OR, (float)((int32_t)a | (int32_t)b))
        BINARY_CASE(UOP_BITWISE_XOR, (float)((int32_t)a ^ (int32_t)b))
        BINARY_CASE(UOP_LOGICAL_AND, (a != 0.0f && b != 0.0f) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_LOGICAL_OR, (a != 0.0f || b != 0.0f) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_CMPLT, (a < b) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_CMPLE, (a <= b) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_CMPGT, (a > b) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_CMPGE, (a >= b) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_CMPEQ, (a == b) ? 1.0f : 0.0f)
        BINARY_CASE(UOP_CMPNE, (a != b) ? 1.0f : 0.0f)
    default:
        simd_pow_f32(pa, pb, out, n);
        break;
    }
#undef BINARY_CASE
}

/**
 * Execute an elementwise binary f32 op with broadcasting.
 * @param node struct IRNode*
 * @param out Tensor*
 * @param a const float*
 * @param b const float*
 * @return int 0 on success, -1 on a missing operand
 */
static int exec_binary_f32(struct IRNode* node, Tensor* out, const float* a, const float* b) {
    ElemJob job = {.kernel  = binary_kernel_f32,
                   .type    = node->type,
                   .num_src = 2,
                   .out     = out->data,
                   .out_esz = sizeof(float)};
    if (!a || !b || !elem_src_init(&job.src[0], node->inputs[0], a, sizeof(float), out) ||
        !elem_src_init(&job.src[1], node->inputs[1], b, sizeof(float), out))
        return -1;
    cpu_parallel(elem_task, &job, out->numel, out->numel);
    return 0;
}

/**
 * Compare n contiguous pairs of any real dtype, writing 0/1 bytes.
 * @param t (UOpType)
 * @param dt (DType) - dtype of both operands
 * @param in (const void* const*)
 * @param dst (void*)
 * @param n (size_t)
 * @return (void)
 */
static void compare_kernel(UOpType t, DType dt, const void* const* in, void* dst, size_t n) {
    bool swap     = t == UOP_CMPGT || t == UOP_CMPGE;
    const void *a = in[swap], *b = in[!swap];
    uint8_t* out = dst;
#define COMPARE_LOOP(CTYPE, op)                                                                    \
    for (size_t i = 0; i < n; i++)                                                                 \
        out[i] = ((const CTYPE*)a)[i] op((const CTYPE*)b)[i];
#define COMPARE_CASE(dtype, CTYPE)                                                                 \
    case dtype:                                                                                    \
        if (t == UOP_CMPLT || t == UOP_CMPGT)                                                      \
            COMPARE_LOOP(CTYPE, <)                                                                 \
        else if (t == UOP_CMPLE || t == UOP_CMPGE)                                                 \
            COMPARE_LOOP(CTYPE, <=)                                                                \
        else if (t == UOP_CMPEQ)                                                                   \
            COMPARE_LOOP(CTYPE, ==)                                                                \
        else                                                                                       \
            COMPARE_LOOP(CTYPE, !=)                                                                \
        break;
    switch (dt) {
        COMPARE_CASE(DTYPE_FLOAT32, float)
        COMPARE_CASE(DTYPE_FLOAT64, double)
        COMPARE_CASE(DTYPE_INT64, int64_t)
        COMPARE_CASE(DTYPE_INT32, int32_t)
        COMPARE_CASE(DTYPE_INT16, int16_t)
        COMPARE_CASE(DTYPE_INT8, int8_t)
        COMPARE_CASE(DTYPE_UINT16, uint16_t)
        COMPARE_CASE(DTYPE_UINT32, uint32_t)
        COMPARE_CASE(DTYPE_UINT64, uint64_t)
    default:
        COMPARE_CASE(DTYPE_UINT8, uint8_t)
    }
#undef COMPARE_CASE
#undef COMPARE_LOOP
}

/**
 * Whether promotion from one dtype to another keeps every value exactly.
 * @param from (DType)
 * @param to (DType) - result of cml_promote_dtype on `from`
 * @return (bool)
 */
static bool promotes_exactly(DType from, DType to) {
    size_t esz = cml_dtype_size(from);
    return from == to || esz <= 2 || (esz == 4 && cml_dtype_size(to) == 8);
}

/**
 * Execute a comparison in the operands' promoted dtype, writing 0 or 1 in the output's dtype.
 * @param node struct IRNode*
 * @param out Tensor*
 * @return bool - false when this kernel does not cover the operand dtypes
 */
static bool try_compare(struct IRNode* node, Tensor* out) {
    if (!is_comparison_op(node->type) || node->num_inputs < 2 || !node->inputs[0] ||
        !node->inputs[1])
        return false;
    DType dt = cml_promote_dtype(node->inputs[0]->dtype, node->inputs[1]->dtype);
    if (is_half_dtype(dt))
        dt = DTYPE_FLOAT32;
    if (dt != DTYPE_FLOAT32 && dt != DTYPE_FLOAT64 && !cml_dtype_is_int(dt))
        return false;
    if (out->dtype != DTYPE_BOOL &&
        (!cml_exec_needs_typed(node, out) || !promotes_exactly(node->inputs[0]->dtype, dt) ||
         !promotes_exactly(node->inputs[1]->dtype, dt)))
        return false;
    bool byte   = out->dtype == DTYPE_INT8 || out->dtype == DTYPE_UINT8;
    ElemJob job = {
        .kernel = compare_kernel, .type = node->type, .dtype = dt, .num_src = 2, .out_esz = 1};
    void* tmp[3] = {NULL, NULL, NULL};
    job.out      = byte ? out->data : result_as(out, DTYPE_BOOL, &tmp[2]);
    bool ok      = job.out != NULL;
    for (int k = 0; k < 2 && ok; k++) {
        const void* data = operand_as(node->inputs[k], dt, &tmp[k]);
        ok = data && elem_src_init(&job.src[k], node->inputs[k], data, cml_dtype_size(dt), out);
    }
    if (ok)
        cpu_parallel(elem_task, &job, out->numel, out->numel);
    if (ok && tmp[2])
        ok = cml_cast_buffer(tmp[2], DTYPE_BOOL, out->data, out->dtype, out->numel) == 0;
    for (int k = 0; k < 3; k++)
        cml_free(tmp[k]);
    return ok;
}

/**
 * Pick in[1] where the float mask in[0] is not zero and in[2] elsewhere, on float32 values.
 * @param t (UOpType)
 * @param dt (DType)
 * @param in (const void* const*)
 * @param dst (void*)
 * @param n (size_t)
 * @return (void)
 */
static void select_kernel_f32(UOpType t, DType dt, const void* const* in, void* dst, size_t n) {
    (void)t;
    (void)dt;
    simd_where_f32(in[0], in[1], in[2], dst, n);
}

/**
 * Pick in[1] where the byte mask in[0] is set and in[2] elsewhere, copying bits.
 * @param t (UOpType)
 * @param dt (DType) - dtype of the picked values, at most 8 bytes wide
 * @param in (const void* const*)
 * @param dst (void*)
 * @param n (size_t)
 * @return (void)
 */
static void select_kernel(UOpType t, DType dt, const void* const* in, void* dst, size_t n) {
    const uint8_t* mask = in[0];
    (void)t;
#define SELECT_CASE(esz, CTYPE)                                                                    \
    case esz: {                                                                                    \
        const CTYPE *a = in[1], *b = in[2];                                                        \
        CTYPE* out = dst;                                                                          \
        for (size_t i = 0; i < n; i++) {                                                           \
            CTYPE x = a[i], y = b[i];                                                              \
            out[i] = mask[i] ? x : y;                                                              \
        }                                                                                          \
        break;                                                                                     \
    }
    switch (cml_dtype_size(dt)) {
        SELECT_CASE(1, uint8_t)
        SELECT_CASE(2, uint16_t)
        SELECT_CASE(4, uint32_t)
    default:
        SELECT_CASE(8, uint64_t)
    }
#undef SELECT_CASE
}

/**
 * Bind an operand of a select as `dt`, converting it through a temporary the caller frees.
 * @param s (ElemSrc*)
 * @param t (Tensor*)
 * @param dt (DType)
 * @param out (Tensor*)
 * @param tmp (void**) - receives the converted copy, or NULL
 * @return (bool) - false when the typed kernel has to run instead
 */
static bool select_src_init(ElemSrc* s, Tensor* t, DType dt, Tensor* out, void** tmp) {
    bool wide = t->dtype == DTYPE_INT64 || t->dtype == DTYPE_UINT64;
    bool byte = t->dtype == DTYPE_INT8 || t->dtype == DTYPE_UINT8;
    if (t->numel > out->numel ||
        (t->data == out->data &&
         (t->numel != out->numel || cml_dtype_size(t->dtype) != cml_dtype_size(out->dtype))))
        return false;
    if (t->dtype != dt && wide && dt != DTYPE_BOOL && cml_dtype_is_int(dt))
        return false;
    const void* data = byte && dt == DTYPE_BOOL ? t->data : operand_as(t, dt, tmp);
    return elem_src_init(s, t, data, cml_dtype_size(dt), out);
}

/**
 * Execute WHERE or MASKED_FILL on values of at most 8 bytes.
 * @param node struct IRNode*
 * @param out Tensor*
 * @return bool - false when the node is another op or needs the typed kernel
 */
static bool try_select(struct IRNode* node, Tensor* out) {
    bool fill = node->type == UOP_MASKED_FILL;
    if ((!fill && node->type != UOP_WHERE) || node->num_inputs < (fill ? 2 : 3))
        return false;
    Tensor* mask = node->inputs[fill ? 1 : 0];
    Tensor* yes  = fill ? NULL : node->inputs[1];
    Tensor* no   = node->inputs[fill ? 0 : 2];
    size_t esz   = cml_dtype_size(out->dtype);
    if (!mask || !no || (!fill && !yes) || (fill && no->dtype != out->dtype) ||
        esz > sizeof(uint64_t))
        return false;
    bool f32          = mask->dtype == DTYPE_FLOAT32 && out->dtype == DTYPE_FLOAT32;
    void* tmp[3]      = {NULL, NULL, NULL};
    uint64_t value[2] = {0};
    ElemJob job       = {.kernel  = f32 ? select_kernel_f32 : select_kernel,
                         .dtype   = out->dtype,
                         .num_src = 3,
                         .out     = out->data,
                         .out_esz = esz};
    if (fill) {
        const MaskedFillParams* mp = node->params;
        cml_store_f64(value, 0, out->dtype, mp ? (double)mp->value : 0.0);
        job.src[1] = (ElemSrc){.data = (const char*)value, .esz = esz, .run = out->numel};
    }
    bool ok = select_src_init(&job.src[0], mask, f32 ? DTYPE_FLOAT32 : DTYPE_BOOL, out, &tmp[0]) &&
              (fill || select_src_init(&job.src[1], yes, out->dtype, out, &tmp[1])) &&
              select_src_init(&job.src[2], no, out->dtype, out, &tmp[2]);
    if (ok)
        cpu_parallel(elem_task, &job, out->numel, out->numel);
    for (int k = 0; k < 3; k++)
        cml_free(tmp[k]);
    return ok;
}

static int exec_default(struct IRNode* node, Tensor* out, float* out_data, float* in1_data,
                        float* in2_data, size_t in1_numel);

/**
 * Multiply by a Q4_K weight with the block kernel, or with BLAS on a dequantized copy.
 * @param node struct IRNode* - MATMUL node
 * @param x const float* - activations
 * @param out float* - output
 * @return int - 0 done, 1 not applicable, -1 on failure
 */
static int matmul_gguf_q4k(struct IRNode* node, const float* x, float* out) {
    Tensor* a = node->inputs[0];
    Tensor* b = node->num_inputs > 1 ? node->inputs[1] : NULL;
    if (!b || b->quant_type != CML_QUANT_GGUF_Q4_K || !b->quant_data || node->gemm_trans ||
        b->ndim != 2 || a->dtype != DTYPE_FLOAT32 || node->output->dtype != DTYPE_FLOAT32)
        return 1;
    int K = b->shape[0], N = b->shape[1];
    if (a->shape[a->ndim - 1] != K || a->numel % (size_t)K)
        return -1;
    int M = (int)(a->numel / (size_t)K);
    if (M > 12 && b->data)
        return 1;
    if (M <= 12)
        return gguf_q4_k_matmul(x, b->quant_data, out, M, K, N) == 0 ? 0 : -1;
    float* w = cml_malloc((size_t)N * (size_t)K * sizeof(float));
    int rc   = w && gguf_dequantize(GGUF_TENSOR_Q4_K, b->quant_data, w, (size_t)N * K) == 0 &&
                     cml_blas_sgemm_ex(NULL, x, w, out, M, N, K, 1.0f, 0.0f, false, true) == 0
                   ? 0
                   : -1;
    if (rc != 0 && w)
        rc = gguf_q4_k_matmul(x, b->quant_data, out, M, K, N) == 0 ? 0 : -1;
    cml_free(w);
    return rc;
}

/**
 * Execute one IR node on the CPU interpreter by dispatching on node->type.
 * @param node (struct IRNode*)
 * @return (int)
 */
int cpu_execute_node(struct IRNode* node) {
    if (!node || !node->output) {
        return -1;
    }

    Tensor* out = node->output;

    if ((int)out->dtype < 0 || (int)out->dtype >= 32 || out->numel > (size_t)1 << 40) {
        return -1;
    }

    if (out->numel == 0)
        return mark_executed(node);

    if (!out->data) {
        size_t size = out->numel * cml_dtype_size(out->dtype);
        out->data   = cml_buffer_cache_alloc(size);
        if (!out->data) {
            LOG_ERROR("Failed to allocate output tensor data");
            return -1;
        }
        out->owns_data         = true;
        out->from_buffer_cache = true;
    }

    float* out_data = (float*)out->data;

    if (cml_ir_reduce_prologue(node)) {
        if (out->dtype != DTYPE_FLOAT32 ||
            cml_apply_reduce_prologue(node, out_data, out->numel) != 0) {
            LOG_ERROR("reduce prologue: invalid fused params");
            return -1;
        }
        tensor_storage_drop_if_detached(out);
        return mark_executed(node);
    }

    float* in1_data  = NULL;
    float* in2_data  = NULL;
    size_t in1_numel = 0;

    for (int _i = 0; _i < node->num_inputs && node->inputs; _i++) {
        Tensor* inp = node->inputs[_i];
        if (inp && !inp->data && !inp->quant_data && inp->numel > 0) {
            LOG_ERROR("%s: input %d %s", uop_type_to_string(node->type), _i,
                      inp->ir_node      ? "has not been computed yet"
                      : inp->ir_context ? "was fused into its consumer; tensor_pin it before "
                                          "execution to reuse it"
                                        : "has no data");
            return -1;
        }
    }

    if (node->num_inputs >= 1 && node->inputs && node->inputs[0]) {
        in1_data  = (float*)node->inputs[0]->data;
        in1_numel = node->inputs[0]->numel;
    }
    if (node->num_inputs >= 2 && node->inputs && node->inputs[1])
        in2_data = (float*)node->inputs[1]->data;

    if (node->num_inputs >= 1 && node->inputs && node->inputs[0] && node->inputs[0]->numel == 0 &&
        out->numel > 0 && out->data) {
        double ident;
        switch (node->type) {
        case UOP_SUM:
        case UOP_MATMUL:
        case UOP_ANY:
            ident = 0.0;
            break;
        case UOP_MEAN:
        case UOP_VAR:
        case UOP_STD:
            ident = NAN;
            break;
        case UOP_PROD:
        case UOP_ALL:
            ident = 1.0;
            break;
        case UOP_LOGSUMEXP:
            ident = -INFINITY;
            break;
        case UOP_MAX_REDUCE:
        case UOP_MIN_REDUCE:
        case UOP_ARGMAX:
        case UOP_ARGMIN:
            LOG_ERROR("%s over an empty tensor has no defined result",
                      uop_type_to_string(node->type));
            return -1;
        default:
            ident = 0.0;
            goto not_empty_reduction;
        }
        for (size_t i = 0; i < out->numel; i++)
            cml_store_f64(out->data, i, out->dtype, ident);
        if (node->type == UOP_MATMUL && node->params && out->dtype == DTYPE_FLOAT32 &&
            run_fused_f32(node, out_data, out->numel, true) != 0)
            return -1;
        return mark_executed(node);
    }
not_empty_reduction:;

    if (try_rangeify_movement(node))
        return 0;

    int _mdt_binary = is_elementwise_binary(node->type) && node->num_inputs >= 2 && node->inputs &&
                      node->inputs[0] && node->inputs[1] &&
                      (out->dtype != DTYPE_FLOAT32 || node->inputs[0]->dtype != DTYPE_FLOAT32 ||
                       node->inputs[1]->dtype != DTYPE_FLOAT32) &&
                      (out->dtype != DTYPE_BOOL || (node->inputs[0]->dtype == DTYPE_BOOL &&
                                                    node->inputs[1]->dtype == DTYPE_BOOL));
    if (_mdt_binary && node->inputs[0]->data && node->inputs[1]->data) {
        DType odt = out->dtype;
        DType cdt = is_half_dtype(odt) ? DTYPE_FLOAT32 : odt;
        void *tmpa, *tmpb, *tmpo;
        const void* a      = operand_as(node->inputs[0], cdt, &tmpa);
        const void* b      = operand_as(node->inputs[1], cdt, &tmpb);
        void* obuf         = result_as(out, cdt, &tmpo);
        TypedBinaryJob job = {.type = node->type, .dt = cdt, .a = a, .b = b, .out = obuf};
        int rc             = -1;
        if (a && b && obuf && bcast_iter_init(&job.ia, node->inputs[0], out) &&
            bcast_iter_init(&job.ib, node->inputs[1], out))
            rc = cpu_binary_generic(node->type, a, 0, b, 0, obuf, 0, cdt);
        if (rc == 0) {
            job.run = bcast_split_runs(&job.ia, &job.ib, &job.sa, &job.sb);
            cpu_parallel(typed_binary_task, &job, out->numel, out->numel);
        }
        if (rc == 0 && tmpo)
            rc = cml_cast_buffer(obuf, cdt, out->data, odt, out->numel);
        cml_free(tmpa);
        cml_free(tmpb);
        cml_free(tmpo);
        if (rc == 0)
            return mark_executed(node);
    }
    if (out->dtype != DTYPE_FLOAT32 &&
        (is_elementwise_unary(node->type) || is_reduction_op(node->type)) &&
        node->num_inputs >= 1 && node->inputs && node->inputs[0] && node->inputs[0]->data &&
        node->inputs[0]->dtype == out->dtype) {
        DType cdt = is_half_dtype(out->dtype) ? DTYPE_FLOAT32 : out->dtype;
        void *tmpin, *tmpo;
        const void* in = operand_as(node->inputs[0], cdt, &tmpin);
        void* obuf     = result_as(out, cdt, &tmpo);
        int rc         = -1;
        if (in && obuf && is_reduction_op(node->type)) {
            rc = cpu_reduce_generic(node, in, obuf, cdt);
        } else if (in && obuf) {
            TypedUnaryJob job = {node->type, cdt, in, obuf, in1_numel};
            rc                = cpu_unary_generic(node->type, in, obuf, 0, cdt);
            if (rc == 0)
                cpu_parallel(typed_unary_task, &job, out->numel, out->numel);
        }
        if (rc == 0 && tmpo)
            rc = cml_cast_buffer(obuf, cdt, out->data, out->dtype, out->numel);
        cml_free(tmpin);
        cml_free(tmpo);
        if (rc == 0)
            return mark_executed(node);
    }

    if (cml_exec_indexed(node, out)) {
        tensor_storage_drop_if_detached(out);
        return mark_executed(node);
    }

    if (try_compare(node, out) || (cml_exec_needs_typed(node, out) && try_select(node, out)))
        return mark_executed(node);

    if (cml_exec_needs_typed(node, out)) {
        if (cml_exec_typed(node, out) == 0) {
            tensor_storage_drop_if_detached(out);
            return mark_executed(node);
        }
        LOG_ERROR("no typed kernel for %s (out dtype %d)", uop_type_to_string(node->type),
                  (int)out->dtype);
        return -1;
    }

    return exec_default(node, out, out_data, in1_data, in2_data, in1_numel);
}

#define NORM_LANES 8

/**
 * Mean and inverse standard deviation, eps added to the variance, of `rows` consecutive rows.
 * @param x (const float*)
 * @param n (int) - row length
 * @param rows (int) - 1 or NORM_LANES
 * @param eps (float)
 * @param mean (float*)
 * @param inv (float*)
 * @return (void)
 */
static inline void rows_inv_std(const float* x, int n, int rows, float eps, float* restrict mean,
                                float* restrict inv) {
    float sum[NORM_LANES] = {0}, var[NORM_LANES] = {0};
    for (int j = 0; j < n; j++)
        for (int r = 0; r < rows; r++)
            sum[r] += x[(size_t)r * n + j];
    for (int r = 0; r < rows; r++)
        mean[r] = sum[r] / (float)n;
    for (int j = 0; j < n; j++)
        for (int r = 0; r < rows; r++) {
            float d = x[(size_t)r * n + j] - mean[r];
            var[r] += d * d;
        }
    for (int r = 0; r < rows; r++)
        inv[r] = 1.0f / sqrtf(var[r] / (float)n + eps);
}

/**
 * Mean and inverse standard deviation of row r, computed NORM_LANES rows at a time.
 * @param x (const float*) - row 0
 * @param n (int) - row length
 * @param r (size_t) - row, visited in increasing order from lo
 * @param lo (size_t)
 * @param hi (size_t)
 * @param eps (float)
 * @param mean (float*) - NORM_LANES entries kept between calls
 * @param inv (float*) - NORM_LANES entries kept between calls
 * @return (int) lane holding row r
 */
static int norm_lane(const float* x, int n, size_t r, size_t lo, size_t hi, float eps, float* mean,
                     float* inv) {
    if (hi - lo < NORM_LANES) {
        rows_inv_std(x + r * n, n, 1, eps, mean, inv);
        return 0;
    }
    size_t group = r - (r - lo) % NORM_LANES;
    size_t first = group + NORM_LANES <= hi ? group : hi - NORM_LANES;
    if (r == group)
        rows_inv_std(x + first * n, n, NORM_LANES, eps, mean, inv);
    return (int)(r - first);
}

/**
 * Evaluate a recurrent cell, normalisation, softmax or attention node on f32 operands.
 * @param node (struct IRNode*)
 * @param in (const float* const*) - one entry per input, NULL for an absent optional one
 * @param out_f (float*)
 * @param lo (size_t) - first row, for the kinds composite_rows splits
 * @param hi (size_t)
 * @return (void)
 */
static void composite_f32(struct IRNode* node, const float* const* in, float* out_f, size_t lo,
                          size_t hi) {
    const Tensor* out = node->output;
    switch (node->type) {
    case UOP_GRU_CELL: {
        const float *ih = in[0], *hh = in[1], *hd = in[2];
        int B = node->inputs[0]->shape[0];
        int H = (int)out->shape[1];
        for (int b = 0; b < B; b++) {
            const float* ihb = ih + (size_t)b * 3 * H;
            const float* hhb = hh + (size_t)b * 3 * H;
            const float* hdb = hd + (size_t)b * H;
            float* ob        = out_f + (size_t)b * H;
            for (int j = 0; j < H; j++) {
                float r = 1.0f / (1.0f + expf(-(ihb[j] + hhb[j])));
                float z = 1.0f / (1.0f + expf(-(ihb[H + j] + hhb[H + j])));
                float n = tanhf(ihb[2 * H + j] + r * hhb[2 * H + j]);
                ob[j]   = n + z * (hdb[j] - n);
            }
        }
        break;
    }

    case UOP_GRU_CELL_BWD: {
        const float *g = in[0], *ih = in[1], *hh = in[2], *hd = in[3];
        int B = node->inputs[0]->shape[0];
        int H = node->inputs[0]->shape[1];
        for (int b = 0; b < B; b++) {
            const float* gb  = g + (size_t)b * H;
            const float* ihb = ih + (size_t)b * 3 * H;
            const float* hhb = hh + (size_t)b * 3 * H;
            const float* hdb = hd + (size_t)b * H;
            float* ob        = out_f + (size_t)b * 7 * H;
            for (int j = 0; j < H; j++) {
                float r       = 1.0f / (1.0f + expf(-(ihb[j] + hhb[j])));
                float z       = 1.0f / (1.0f + expf(-(ihb[H + j] + hhb[H + j])));
                float n       = tanhf(ihb[2 * H + j] + r * hhb[2 * H + j]);
                float gj      = gb[j];
                float dn      = gj * (1.0f - z);
                float dz      = gj * (hdb[j] - n);
                float dhidden = gj * z;
                float d_an    = dn * (1.0f - n * n);
                float dr      = d_an * hhb[2 * H + j];
                float d_az    = dz * z * (1.0f - z);
                float d_ar    = dr * r * (1.0f - r);
                ob[j]         = d_ar;
                ob[H + j]     = d_az;
                ob[2 * H + j] = d_an;
                ob[3 * H + j] = d_ar;
                ob[4 * H + j] = d_az;
                ob[5 * H + j] = d_an * r;
                ob[6 * H + j] = dhidden;
            }
        }
        break;
    }

    case UOP_LSTM_CELL: {
        const float *ga = in[0], *cp = in[1];
        int B = node->inputs[1]->shape[0];
        int H = node->inputs[1]->shape[1];
        for (int b = 0; b < B; b++) {
            const float* gb = ga + (size_t)b * 4 * H;
            const float* cb = cp + (size_t)b * H;
            float* ob       = out_f + (size_t)b * 2 * H;
            for (int j = 0; j < H; j++) {
                float ig  = 1.0f / (1.0f + expf(-gb[j]));
                float fg  = 1.0f / (1.0f + expf(-gb[H + j]));
                float gg  = tanhf(gb[2 * H + j]);
                float og  = 1.0f / (1.0f + expf(-gb[3 * H + j]));
                float cn  = fg * cb[j] + ig * gg;
                ob[j]     = og * tanhf(cn);
                ob[H + j] = cn;
            }
        }
        break;
    }

    case UOP_LSTM_CELL_BWD: {
        const float *gp = in[0], *ga = in[1], *cp = in[2];
        int B = node->inputs[2]->shape[0];
        int H = node->inputs[2]->shape[1];
        for (int b = 0; b < B; b++) {
            const float* gpb = gp + (size_t)b * 2 * H;
            const float* gb  = ga + (size_t)b * 4 * H;
            const float* cb  = cp + (size_t)b * H;
            float* ob        = out_f + (size_t)b * 5 * H;
            for (int j = 0; j < H; j++) {
                float ig      = 1.0f / (1.0f + expf(-gb[j]));
                float fg      = 1.0f / (1.0f + expf(-gb[H + j]));
                float gg      = tanhf(gb[2 * H + j]);
                float og      = 1.0f / (1.0f + expf(-gb[3 * H + j]));
                float cn      = fg * cb[j] + ig * gg;
                float tc      = tanhf(cn);
                float gh      = gpb[j];
                float gc      = gpb[H + j];
                float do_     = gh * tc;
                float dtc     = gh * og;
                float dcnew   = gc + dtc * (1.0f - tc * tc);
                float df      = dcnew * cb[j];
                float di      = dcnew * gg;
                float dg      = dcnew * ig;
                ob[j]         = di * ig * (1.0f - ig);
                ob[H + j]     = df * fg * (1.0f - fg);
                ob[2 * H + j] = dg * (1.0f - gg * gg);
                ob[3 * H + j] = do_ * og * (1.0f - og);
                ob[4 * H + j] = dcnew * fg;
            }
        }
        break;
    }

    case UOP_RNN_CELL: {
        const float *ih = in[0], *hh = in[1];
        for (size_t i = 0; i < out->numel; i++)
            out_f[i] = tanhf(ih[i] + hh[i]);
        break;
    }

    case UOP_RNN_CELL_BWD: {
        const float *g = in[0], *h = in[1];
        for (size_t i = 0; i < out->numel; i++)
            out_f[i] = g[i] * (1.0f - h[i] * h[i]);
        break;
    }

    case UOP_LAYERNORM: {
        const LayerNormUOpParams* p = (const LayerNormUOpParams*)node->params;
        const float *x = in[0], *gm = in[1], *bt = in[2];
        int D = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        float means[NORM_LANES], invs[NORM_LANES];
        for (size_t r = lo; r < hi; r++) {
            const float* xr = x + r * D;
            float* yr       = out_f + r * D;
            int lane        = norm_lane(x, D, r, lo, hi, p->eps, means, invs);
            float mean = means[lane], inv = invs[lane];
            for (int j = 0; j < D; j++) {
                float xh = (xr[j] - mean) * inv;
                yr[j]    = gm ? xh * gm[j] + (bt ? bt[j] : 0.0f) : xh;
            }
        }
        break;
    }

    case UOP_LAYERNORM_BWD: {
        const LayerNormUOpParams* p = (const LayerNormUOpParams*)node->params;
        const float *g = in[0], *x = in[1], *gm = in[2];
        int D         = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        size_t rows   = node->inputs[1]->numel / (size_t)D;
        float* dx     = out_f;
        float* dgamma = out_f + rows * (size_t)D;
        float* dbeta  = dgamma + D;
        for (int j = 0; j < D; j++) {
            dgamma[j] = 0.0f;
            dbeta[j]  = 0.0f;
        }
        float means[NORM_LANES], invs[NORM_LANES];
        for (size_t r = 0; r < rows; r++) {
            const float* xr = x + r * D;
            const float* gr = g + r * D;
            float* dxr      = dx + r * D;
            int lane        = norm_lane(x, D, r, 0, rows, p->eps, means, invs);
            float mean = means[lane], inv = invs[lane];
            float s1 = 0.0f, s2 = 0.0f;
            for (int j = 0; j < D; j++) {
                float xh    = (xr[j] - mean) * inv;
                float dxhat = gm ? gr[j] * gm[j] : gr[j];
                s1 += dxhat;
                s2 += dxhat * xh;
                dgamma[j] += gr[j] * xh;
                dbeta[j] += gr[j];
            }
            float m1 = s1 / (float)D, m2 = s2 / (float)D;
            for (int j = 0; j < D; j++) {
                float xh    = (xr[j] - mean) * inv;
                float dxhat = gm ? gr[j] * gm[j] : gr[j];
                dxr[j]      = inv * (dxhat - m1 - xh * m2);
            }
        }
        break;
    }

    case UOP_RMSNORM: {
        const LayerNormUOpParams* p = (const LayerNormUOpParams*)node->params;
        const float *x = in[0], *w = in[1];
        int D = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        for (size_t r = lo; r < hi; r++) {
            const float* xr = x + r * D;
            float* yr       = out_f + r * D;
            float ms        = 0.0f;
            for (int j = 0; j < D; j++)
                ms += xr[j] * xr[j];
            ms /= (float)D;
            float inv = 1.0f / sqrtf(ms + p->eps);
            for (int j = 0; j < D; j++)
                yr[j] = xr[j] * inv * w[j];
        }
        break;
    }

    case UOP_RMSNORM_BWD: {
        const LayerNormUOpParams* p = (const LayerNormUOpParams*)node->params;
        const float *g = in[0], *x = in[1], *w = in[2];
        int D          = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        size_t rows    = node->inputs[1]->numel / (size_t)D;
        float* dx      = out_f;
        float* dweight = out_f + rows * (size_t)D;
        for (int j = 0; j < D; j++)
            dweight[j] = 0.0f;
        for (size_t r = 0; r < rows; r++) {
            const float* xr = x + r * D;
            const float* gr = g + r * D;
            float* dxr      = dx + r * D;
            float ms        = 0.0f;
            for (int j = 0; j < D; j++)
                ms += xr[j] * xr[j];
            ms /= (float)D;
            float inv = 1.0f / sqrtf(ms + p->eps);
            float m2  = 0.0f;
            for (int j = 0; j < D; j++) {
                float xh = xr[j] * inv;
                dweight[j] += gr[j] * xh;
                m2 += gr[j] * w[j] * xh;
            }
            m2 /= (float)D;
            for (int j = 0; j < D; j++) {
                float xh = xr[j] * inv;
                dxr[j]   = inv * (gr[j] * w[j] - xh * m2);
            }
        }
        break;
    }

    case UOP_SOFTMAX: {
        const float* x = in[0];
        int D          = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        for (size_t r = lo; r < hi; r++) {
            const float* xr = x + r * D;
            float* yr       = out_f + r * D;
            float m         = xr[0];
            for (int j = 1; j < D; j++)
                if (xr[j] > m)
                    m = xr[j];
            float s = 0.0f;
            for (int j = 0; j < D; j++) {
                float e = expf(xr[j] - m);
                yr[j]   = e;
                s += e;
            }
            float inv = (s > 0.0f) ? 1.0f / s : 0.0f;
            for (int j = 0; j < D; j++)
                yr[j] *= inv;
        }
        break;
    }

    case UOP_SOFTMAX_BWD: {
        const float *g = in[0], *y = in[1];
        int D = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        for (size_t r = lo; r < hi; r++) {
            const float* gr = g + r * D;
            const float* yr = y + r * D;
            float* dxr      = out_f + r * D;
            float dot       = 0.0f;
            for (int j = 0; j < D; j++)
                dot += gr[j] * yr[j];
            for (int j = 0; j < D; j++)
                dxr[j] = yr[j] * (gr[j] - dot);
        }
        break;
    }

    case UOP_LOG_SOFTMAX: {
        const float* x = in[0];
        int D          = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        for (size_t r = lo; r < hi; r++) {
            const float* xr = x + r * D;
            float* yr       = out_f + r * D;
            float m         = xr[0];
            for (int j = 1; j < D; j++)
                if (xr[j] > m)
                    m = xr[j];
            float s = 0.0f;
            for (int j = 0; j < D; j++)
                s += expf(xr[j] - m);
            float logs = logf(s);
            for (int j = 0; j < D; j++)
                yr[j] = (xr[j] - m) - logs;
        }
        break;
    }

    case UOP_LOG_SOFTMAX_BWD: {
        const float *g = in[0], *y = in[1];
        int D = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        for (size_t r = lo; r < hi; r++) {
            const float* gr = g + r * D;
            const float* yr = y + r * D;
            float* dxr      = out_f + r * D;
            float sum       = 0.0f;
            for (int j = 0; j < D; j++)
                sum += gr[j];
            for (int j = 0; j < D; j++)
                dxr[j] = gr[j] - expf(yr[j]) * sum;
        }
        break;
    }

    case UOP_SDPA: {
        const SDPAUOpParams* p = (const SDPAUOpParams*)node->params;
        const float *q = in[0], *k = in[1], *v = in[2];
        int bias_at       = p->has_mask ? 4 : 3;
        const float* mask = p->has_mask ? in[3] : NULL;
        const float* bias = p->has_bias ? in[bias_at] : NULL;
        int H             = node->inputs[0]->shape[1];
        int Sq            = node->inputs[0]->shape[2];
        int Dq            = node->inputs[0]->shape[3];
        int Sk            = node->inputs[1]->shape[2];
        int Dv            = node->inputs[2]->shape[3];
        float scale       = p->scale;
        for (size_t r = lo; r < hi; r++) {
            size_t bh        = r / Sq;
            int b            = (int)(bh / H);
            int h            = (int)(bh % H);
            int sq           = (int)(r % Sq);
            const float* kbh = k + (bh * Sk) * Dq;
            const float* vbh = v + (bh * Sk) * Dv;
            const float* qr  = q + r * Dq;
            float* orow      = out_f + r * Dv;
            float m = -1e30f, l = 0.0f;
            for (int d = 0; d < Dv; d++)
                orow[d] = 0.0f;
            for (int sk = 0; sk < Sk; sk++) {
                const float* kr = kbh + (size_t)sk * Dq;
                float dot       = 0.0f;
                for (int d = 0; d < Dq; d++)
                    dot += qr[d] * kr[d];
                float s = dot * scale;
                if (bias)
                    s += bias[sdpa_bcast_index(node->inputs[bias_at], b, h, sq, sk)];
                if (mask && mask[sdpa_bcast_index(node->inputs[3], b, h, sq, sk)] != 0.0f)
                    s = -1e9f;
                float mnew      = (s > m) ? s : m;
                float resc      = expf(m - mnew);
                float pe        = expf(s - mnew);
                l               = l * resc + pe;
                const float* vr = vbh + (size_t)sk * Dv;
                for (int d = 0; d < Dv; d++)
                    orow[d] = orow[d] * resc + pe * vr[d];
                m = mnew;
            }
            float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
            for (int d = 0; d < Dv; d++)
                orow[d] *= inv;
        }
        break;
    }

    default:
        break;
    }
}

typedef struct {
    struct IRNode* node;
    const float* const* in;
    float* out;
} CompositeJob;

/**
 * Evaluate rows [start, end) of a composite node.
 * @param data (void*) - CompositeJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void composite_task(void* data, size_t start, size_t end) {
    const CompositeJob* j = data;
    composite_f32(j->node, j->in, j->out, start, end);
}

/**
 * Number of independent rows of a composite node, or 1 when it must run whole.
 * @param node (const struct IRNode*)
 * @return (size_t)
 */
static size_t composite_rows(const struct IRNode* node) {
    const Tensor* x = node->inputs[0];
    switch (node->type) {
    case UOP_LAYERNORM:
    case UOP_RMSNORM:
    case UOP_SOFTMAX:
    case UOP_SOFTMAX_BWD:
    case UOP_LOG_SOFTMAX:
    case UOP_LOG_SOFTMAX_BWD:
        return x->numel / (size_t)x->shape[x->ndim - 1];
    case UOP_SDPA:
        return (size_t)x->shape[0] * x->shape[1] * x->shape[2];
    default:
        return 1;
    }
}

/**
 * Run a composite f32 kernel, converting operands from and the result back to other dtypes.
 * @param node (struct IRNode*)
 * @param out (Tensor*)
 * @return (int)
 */
static int exec_composite_f32(struct IRNode* node, Tensor* out) {
    bool optional = false;
    int required;
    switch (node->type) {
    case UOP_SOFTMAX:
    case UOP_LOG_SOFTMAX:
        required = 1;
        break;
    case UOP_GRU_CELL:
    case UOP_LSTM_CELL_BWD:
    case UOP_RMSNORM_BWD:
        required = 3;
        break;
    case UOP_GRU_CELL_BWD:
        required = 4;
        break;
    case UOP_LAYERNORM:
    case UOP_LAYERNORM_BWD:
        optional = node->num_inputs >= 3;
        required = node->type == UOP_LAYERNORM ? 1 : 2;
        break;
    case UOP_SDPA: {
        const SDPAUOpParams* p = (const SDPAUOpParams*)node->params;
        required               = p ? 3 + (p->has_mask ? 1 : 0) + (p->has_bias ? 1 : 0) : 0;
        break;
    }
    default:
        required = 2;
        break;
    }
    bool needs_params = node->type == UOP_SDPA || node->type == UOP_LAYERNORM ||
                        node->type == UOP_LAYERNORM_BWD || node->type == UOP_RMSNORM ||
                        node->type == UOP_RMSNORM_BWD;
    if (node->num_inputs < required || (needs_params && !node->params))
        return -1;

    const float* in[5] = {NULL};
    void *tmp[5]       = {NULL}, *otmp;
    float* out_f       = result_as(out, DTYPE_FLOAT32, &otmp);
    bool ok            = out_f != NULL;
    int n              = optional ? 3 : required;
    for (int i = 0; i < n; i++) {
        in[i] = operand_as(node->inputs[i], DTYPE_FLOAT32, &tmp[i]);
        if (!in[i] && (i < required || node->inputs[i]))
            ok = false;
    }
    if (ok) {
        size_t work = node->inputs[0]->numel;
        if (node->type == UOP_SDPA)
            work *= (size_t)node->inputs[1]->shape[2];
        if (node->type == UOP_SOFTMAX && node->params) {
            size_t outer;
            ReduceJob lanes = {.type = node->type, .in = in[0], .out = out_f};
            cml_lanes_of(node->inputs[0], ((const CumsumParams*)node->params)->dim, &outer,
                         &lanes.len, &lanes.inner);
            cpu_parallel(softmax_lanes_task, &lanes, outer * lanes.inner, work);
        } else {
            CompositeJob job = {node, in, out_f};
            cpu_parallel(composite_task, &job, composite_rows(node), work);
        }
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
    }
    for (int i = 0; i < n; i++)
        cml_free(tmp[i]);
    cml_free(otmp);
    return ok ? 0 : -1;
}

typedef struct {
    const float* in;
    float* out;
    int len, windows, kernel, stride;
} UnfoldJob;

/**
 * Copy the sliding windows of input rows [start, end).
 * @param data (void*) - UnfoldJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void unfold_task(void* data, size_t start, size_t end) {
    const UnfoldJob* j = data;
    for (size_t b = start; b < end; b++) {
        const float* in = j->in + b * (size_t)j->len;
        float* out      = j->out + b * (size_t)j->windows * (size_t)j->kernel;
        for (int w = 0; w < j->windows; w++, in += j->stride, out += j->kernel)
            for (int k = 0; k < j->kernel; k++)
                out[k] = in[k];
    }
}

/**
 * Scatter-add windows back into output rows [start, end), the adjoint of unfold_task.
 * @param data (void*) - UnfoldJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void fold_task(void* data, size_t start, size_t end) {
    const UnfoldJob* j = data;
    for (size_t b = start; b < end; b++) {
        const float* in = j->in + b * (size_t)j->windows * (size_t)j->kernel;
        float* out      = j->out + b * (size_t)j->len;
        memset(out, 0, (size_t)j->len * sizeof(float));
        for (int w = 0; w < j->windows; w++, in += j->kernel, out += j->stride)
            for (int k = 0; k < j->kernel; k++)
                out[k] += in[k];
    }
}

typedef struct {
    const float* in;
    float* col;
    int in_h, in_w, out_h, out_w, kh, kw, sh, sw, ph, pw, dh, dw;
} ConvColJob;

/**
 * Fill the im2col rows of kernel taps [start, end), zero where the window leaves the image.
 * @param data (void*) - ConvColJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void conv_col_task(void* data, size_t start, size_t end) {
    const ConvColJob* j = data;
    size_t taps         = (size_t)j->kh * j->kw;
    for (size_t row = start; row < end; row++) {
        const float* plane = j->in + row / taps * j->in_h * j->in_w;
        int top            = (int)(row % taps) / j->kw * j->dh - j->ph;
        int left           = (int)(row % taps) % j->kw * j->dw - j->pw;
        float* dst         = j->col + row * j->out_h * j->out_w;
        for (int oh = 0; oh < j->out_h; oh++, dst += j->out_w) {
            int ih = top + oh * j->sh;
            if (ih < 0 || ih >= j->in_h) {
                memset(dst, 0, (size_t)j->out_w * sizeof(float));
                continue;
            }
            const float* src = plane + (size_t)ih * j->in_w;
            if (j->sw == 1 && left >= 0 && left + j->out_w <= j->in_w) {
                memcpy(dst, src + left, (size_t)j->out_w * sizeof(float));
                continue;
            }
            for (int ow = 0; ow < j->out_w; ow++) {
                int iw  = left + ow * j->sw;
                dst[ow] = iw >= 0 && iw < j->in_w ? src[iw] : 0.0f;
            }
        }
    }
}

/**
 * Interpreter fallback dispatch: runs one op by type when no table handler applies.
 * @param node struct IRNode* op node to execute
 * @param out Tensor* output tensor
 * @param out_data float* output f32 buffer (NULL for non-f32 outputs)
 * @param in1_data float* first input f32 buffer (NULL if absent)
 * @param in2_data float* second input f32 buffer (NULL if absent)
 * @param in1_numel size_t first input element count
 * @return int 0 on success, -1 on failure
 */
static int exec_default(struct IRNode* node, Tensor* out, float* out_data, float* in1_data,
                        float* in2_data, size_t in1_numel) {
    switch (node->type) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
    case UOP_POW:
    case UOP_MAX:
    case UOP_MINIMUM:
    case UOP_IDIV:
    case UOP_MOD:
    case UOP_COPYSIGN:
    case UOP_LOGADDEXP:
    case UOP_LSHIFT:
    case UOP_RSHIFT:
    case UOP_BITWISE_AND:
    case UOP_BITWISE_OR:
    case UOP_BITWISE_XOR:
    case UOP_LOGICAL_AND:
    case UOP_LOGICAL_OR:
    case UOP_CMPLT:
    case UOP_CMPLE:
    case UOP_CMPGT:
    case UOP_CMPGE:
    case UOP_CMPEQ:
    case UOP_CMPNE:
        if (exec_binary_f32(node, out, in1_data, in2_data) != 0)
            return -1;
        break;

    case UOP_SUM:
    case UOP_MEAN:
    case UOP_MAX_REDUCE: {
        if (!in1_data || (node->type == UOP_MAX_REDUCE && in1_numel == 0))
            return -1;
        Tensor* inp  = node->inputs[0];
        size_t outer = 0, len = 0, inner = 0;
        bool split = cml_reduce_axis_split(inp->shape, inp->ndim, (const ReduceParams*)node->params,
                                           &outer, &len, &inner);
        if (!split || outer * inner == 1) {
            if (reduce_run_f32(node->type, in1_data, NULL, in1_numel, out_data) != 0)
                return -1;
            for (size_t i = 0; !split && out_data[0] != out_data[0] && i < in1_numel; i++)
                if (node->type == UOP_MAX_REDUCE && in1_data[i] != in1_data[i]) {
                    out_data[0] = in1_data[i];
                    break;
                }
            break;
        }
        ReduceJob job = {node->type, in1_data, out_data, len, inner};
        if (outer == 1)
            cpu_parallel(reduce_columns_task, &job, inner, in1_numel);
        else
            cpu_parallel(reduce_outer_task, &job, outer, in1_numel);
        break;
    }

    case UOP_MATMUL: {
        int qrc = in1_data ? matmul_gguf_q4k(node, in1_data, out_data) : 1;
        if (qrc <= 0) {
            if (qrc < 0)
                return -1;
            break;
        }
        if (!in1_data || !in2_data)
            return -1;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim < 2 || b->ndim < 2)
            return -1;
        if (node->gemm_trans) {
            if (matmul_transposed_f32(node, out_data) != 0)
                return -1;
            break;
        }

        int M = a->shape[a->ndim - 2];
        int K = a->shape[a->ndim - 1];
        int N = b->shape[b->ndim - 1];
        if (b->shape[b->ndim - 2] != K)
            return -1;
        size_t mn      = (size_t)M * (size_t)N;
        size_t a_slice = (size_t)M * (size_t)K, b_slice = (size_t)K * (size_t)N;
        size_t nb = mn ? out->numel / mn : 1;
        if ((a->numel != a_slice && a->numel != nb * a_slice) ||
            (b->numel != b_slice && b->numel != nb * b_slice))
            return -1;
        int batch       = (int)nb < 1 ? 1 : (int)nb;
        size_t a_stride = a->numel == a_slice ? 0 : a_slice;
        size_t b_stride = b->numel == b_slice ? 0 : b_slice;

        if (b->quant_type == CML_QUANT_NONE &&
            (out->dtype != DTYPE_FLOAT32 || a->dtype != DTYPE_FLOAT32 ||
             b->dtype != DTYPE_FLOAT32)) {
            if (a->dtype != out->dtype || b->dtype != out->dtype)
                return -1;
            CMLBlasContext* dctx = get_blas_context();
            if (out->dtype == DTYPE_FLOAT64 && batch == 1 && !a_stride && !b_stride && dctx &&
                dctx->initialized &&
                cml_blas_dgemm(dctx, (const double*)a->data, (const double*)b->data,
                               (double*)out->data, M, N, K, 1.0, 0.0) == 0)
                return mark_executed(node);

            if (cpu_matmul_generic(a->data, b->data, out->data, batch, a_stride, b_stride, M, K, N,
                                   out->dtype) == 0)
                return mark_executed(node);
            return -1;
        }

        int QM = b->numel == b_slice ? (int)(a->numel / (size_t)K) : -1;
        if (b->quant_type != CML_QUANT_NONE && QM < 0) {
            LOG_ERROR("quantized matmul: weights must be a single [K, N] matrix");
            return -1;
        }
        if (b->quant_type == CML_QUANT_GGUF_Q8_0 && b->quant_data) {
            if (gguf_q8_0_matmul(in1_data, b->quant_data, out_data, QM, K, N) == 0)
                break;
        } else if (b->quant_type == CML_QUANT_GGUF_Q4_0 && b->quant_data) {
            if (gguf_q4_0_matmul(in1_data, b->quant_data, out_data, QM, K, N) == 0)
                break;
        } else if (b->quant_type == CML_QUANT_AFFINE_INT8 && b->data) {
            if (cml_qmatmul_affine_int8(in1_data, (const int8_t*)b->data, b->quant_scale,
                                        b->quant_zero_point, out_data, QM, K, N) == 0)
                break;
        } else if (b->quant_type == CML_QUANT_AFFINE_INT4 && b->quant_data) {
            if (cml_qmatmul_affine_int4(in1_data, (const uint8_t*)b->quant_data, b->quant_scale,
                                        b->quant_zero_point, out_data, QM, K, N) == 0)
                break;
        } else if (b->quant_type == CML_QUANT_NF4 && b->quant_data && b->quant_block_size > 0) {
            int num_scales =
                (int)((b_slice + (size_t)b->quant_block_size - 1) / (size_t)b->quant_block_size);
            const uint8_t* blob = (const uint8_t*)b->quant_data;
            if (cml_qmatmul_nf4(in1_data, blob + (size_t)num_scales * sizeof(float),
                                (const float*)blob, num_scales, b->quant_block_size, out_data, QM,
                                K, N) == 0)
                break;
        }

#ifdef CML_TRACE_MM
        fprintf(stderr,
                "TRACE-MM cpu node=%p M=%d N=%d K=%d batch=%d "
                "out=%p a=%p b=%p\n",
                (void*)node, M, N, K, batch, (void*)out_data, (void*)in1_data, (void*)in2_data);
#endif

        CMLBlasContext* blas = get_blas_context();
        bool use_blas        = blas && blas->initialized;

        if (cml_flag_enabled(CML_FLAG_TILED_MATMUL)) {
            for (int bi = 0; bi < batch; bi++)
                cml_lds_tiled_matmul_ref(in1_data + (size_t)bi * a_stride,
                                         in2_data + (size_t)bi * b_stride,
                                         out_data + (size_t)bi * mn, M, N, K, CML_LDS_TILE);
            break;
        }

        if (use_blas && batch == 1 && a_stride && b_stride) {
            if (cml_blas_sgemm(blas, in1_data, in2_data, out_data, M, N, K, 1.0f, 0.0f) != 0)
                LOG_WARNING("BLAS sgemm failed, falling back to naive matmul");
            else
                break;
        }

        if (use_blas && batch > 1 && out->numel * (size_t)K >= CML_CPU_PARALLEL_MIN &&
            cml_blas_serial_begin(blas)) {
            BatchGemmJob job = {
                blas,
                {in1_data, in2_data, out_data, M, N, K, K, N, N, 1.0f, 0.0f, false, false},
                a_stride,
                b_stride,
                mn};
            threadpool_parallel_for(NULL, batch_gemm_task, &job, (size_t)batch);
            cml_blas_serial_end(blas);
            break;
        }

        for (int bi = 0; bi < batch; bi++) {
            const float* ap = in1_data + (size_t)bi * a_stride;
            const float* bp = in2_data + (size_t)bi * b_stride;
            float* op_      = out_data + (size_t)bi * mn;

            if (use_blas && cml_blas_sgemm(blas, ap, bp, op_, M, N, K, 1.0f, 0.0f) == 0)
                continue;

            if (cml_amx_matmul_f32(ap, bp, op_, M, N, K, K, N, N) == 0)
                continue;
            cml_lds_tiled_matmul_ref(ap, bp, op_, M, N, K, CML_LDS_TILE);
        }
        break;
    }

    case UOP_WHERE:
    case UOP_MASKED_FILL:
        if (!try_select(node, out) && cml_exec_typed(node, out) != 0)
            return -1;
        break;

    case UOP_FILL: {
        FillParams* params = (FillParams*)node->params;
        float value        = params ? params->value : 0.0f;
        if (cml_cpu_lazy_fill(out, value) != 0)
            return -1;
        break;
    }

    case UOP_PROD:
    case UOP_ARGMAX:
    case UOP_ARGMIN:
    case UOP_MIN_REDUCE:
    case UOP_VAR:
    case UOP_STD:
    case UOP_ANY:
    case UOP_ALL:
    case UOP_LOGSUMEXP:
        if (!in1_data || in1_numel == 0)
            return -1;
        reduce_axis_f32(in1_data, node->inputs[0], (const ReduceParams*)node->params, out_data,
                        node->type);
        break;

    case UOP_CUMSUM:
    case UOP_CUMPROD:
    case UOP_CUMMAX:
    case UOP_CUMMIN:
    case UOP_LOGCUMSUMEXP:
        if (!in1_data)
            return -1;
        cum_axis_f32(in1_data, node->inputs[0], (const CumsumParams*)node->params, out_data,
                     node->type);
        break;

    case UOP_NONZERO: {
        if (!in1_data)
            return -1;
        cml_nonzero_nd(node->inputs[0], out_data, DTYPE_FLOAT32, out->numel);
        break;
    }

    case UOP_RESHAPE:
    case UOP_FLATTEN:
    case UOP_UNFLATTEN:
    case UOP_EXPAND:
    case UOP_PERMUTE:
    case UOP_SLICE:
    case UOP_SHRINK:
    case UOP_CAT:
    case UOP_STACK:
    case UOP_GATHER:
    case UOP_ROLL:
    case UOP_FLIP:
    case UOP_TILE:
    case UOP_REPEAT_INTERLEAVE:
    case UOP_MESHGRID:
    case UOP_TRIU:
    case UOP_TRIL:
    case UOP_PAD:
    case UOP_SCATTER:
        if (cml_exec_typed(node, out) != 0)
            return -1;
        break;

    case UOP_DIAG: {
        if (!in1_data)
            return -1;
        Tensor* inp    = node->inputs[0];
        DiagParams* dp = (DiagParams*)node->params;
        int offset     = dp ? dp->offset : 0;

        if (inp->ndim == 1) {
            int n = out->shape[0];
            memset(out_data, 0, out->numel * sizeof(float));
            for (int i = 0; i < inp->shape[0]; i++) {
                int r = (offset >= 0) ? i : i - offset;
                int c = (offset >= 0) ? i + offset : i;
                if (r >= 0 && r < n && c >= 0 && c < n)
                    out_data[r * n + c] = in1_data[i];
            }
        } else if (inp->ndim == 2) {
            int rows = inp->shape[0], cols = inp->shape[1];
            int oi = 0;
            for (int i = 0; oi < (int)out->numel; i++) {
                int r = (offset >= 0) ? i : i - offset;
                int c = (offset >= 0) ? i + offset : i;
                if (r >= 0 && r < rows && c >= 0 && c < cols)
                    out_data[oi++] = in1_data[r * cols + c];
                else
                    break;
            }
        }
        break;
    }

    case UOP_ONE_HOT: {
        if (!in1_data)
            return -1;
        OneHotParams* ohp = (OneHotParams*)node->params;
        int nc            = ohp ? ohp->num_classes : 0;
        Tensor* inp       = node->inputs[0];

        memset(out_data, 0, out->numel * sizeof(float));
        for (size_t i = 0; i < inp->numel; i++) {
            int cls = (int)in1_data[i];
            if (cls >= 0 && cls < nc)
                out_data[i * (size_t)nc + (size_t)cls] = 1.0f;
        }
        break;
    }

    case UOP_TRACE: {
        if (!in1_data)
            return -1;
        Tensor* inp = node->inputs[0];
        int rows = inp->shape[0], cols = inp->shape[1];
        int n     = rows < cols ? rows : cols;
        float sum = 0;
        for (int i = 0; i < n; i++)
            sum += in1_data[i * cols + i];
        out_data[0] = sum;
        break;
    }

    case UOP_MASKED_SELECT: {
        if (!in1_data)
            return -1;
        float* mask_data =
            (node->num_inputs >= 2 && node->inputs[1]) ? (float*)node->inputs[1]->data : NULL;
        if (!mask_data)
            return -1;
        size_t mask_numel = node->inputs[1]->numel;
        size_t cap        = out->numel;
        size_t count      = 0;
        for (size_t i = 0; i < in1_numel && i < mask_numel && count < cap; i++) {
            if (mask_data[i] != 0.0f) {
                out_data[count++] = in1_data[i];
            }
        }
        for (size_t i = count; i < cap; i++)
            out_data[i] = 0.0f;
        if (node->output_shape && node->output_ndim == 1)
            node->output_shape[0] = (int)count;
        out->numel    = count;
        out->shape[0] = (int)count;
        break;
    }

    case UOP_DIAGONAL: {
        if (!in1_data)
            return -1;
        DiagParams* dp = (DiagParams*)node->params;
        Tensor* inp    = node->inputs[0];
        if (diagonal_nd_f32(in1_data, inp, out, dp ? dp->offset : 0, dp ? dp->dim1 : 0,
                            dp ? dp->dim2 : 1, out_data) != 0)
            return -1;
        break;
    }

    case UOP_UNFOLD: {
        if (!in1_data || !node->params)
            return -1;
        UnfoldParams* up = (UnfoldParams*)node->params;
        int ks           = up->kernel_size;
        int stride       = up->stride;
        int ndim_in      = node->inputs[0]->ndim;
        int last_dim     = node->inputs[0]->shape[ndim_in - 1];
        int num_windows  = (last_dim - ks) / stride + 1;

        size_t batch_size = 1;
        for (int d = 0; d < ndim_in - 1; d++)
            batch_size *= (size_t)node->inputs[0]->shape[d];
        UnfoldJob job = {in1_data, out_data, last_dim, num_windows, ks, stride};
        cpu_parallel(unfold_task, &job, batch_size, out->numel);
        break;
    }

    case UOP_IM2COL: {
        if (!in1_data || !node->params)
            return -1;
        Im2colParams* ip = (Im2colParams*)node->params;
        Tensor* xin      = node->inputs[0];
        int N = xin->shape[0], C = xin->shape[1], H = xin->shape[2], W = xin->shape[3];
        int kh = ip->kh, kw = ip->kw, sh = ip->sh, sw = ip->sw;
        int ph = ip->ph, pw = ip->pw, dh = ip->dh, dw = ip->dw;
        int OH       = (H + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
        int OW       = (W + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
        size_t K     = (size_t)C * kh * kw;
        int fast     = (ph == 0 && pw == 0 && sh == 1 && sw == 1 && dh == 1 && dw == 1);
        Im2colData d = {in1_data, out_data, N,  C,  H,  W,  kh, kw, sh,
                        sw,       ph,       pw, dh, dw, OH, OW, K,  fast};
        size_t units = (size_t)N * C;
        if ((size_t)N * C * (size_t)OH * OW * K >= 4096)
            threadpool_parallel_for(threadpool_get_global(), im2col_task, &d, units);
        else
            im2col_task(&d, 0, units);
        break;
    }

    case UOP_COL2IM: {
        if (!in1_data || !node->params)
            return -1;
        Col2imParams* cp = (Col2imParams*)node->params;
        int C = cp->C, H = cp->H, W = cp->W;
        int kh = cp->kh, kw = cp->kw, sh = cp->sh, sw = cp->sw;
        int ph = cp->ph, pw = cp->pw, dh = cp->dh, dw = cp->dw;
        int OH   = (H + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
        int OW   = (W + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
        size_t K = (size_t)C * kh * kw;
        int N    = (OH * OW > 0) ? (int)(node->inputs[0]->shape[0] / (OH * OW)) : 0;
        memset(out_data, 0, out->numel * sizeof(float));
        for (int n = 0; n < N; n++)
            for (int c = 0; c < C; c++) {
                float* och = out_data + ((size_t)n * C + c) * H * W;
                for (int ki = 0; ki < kh; ki++)
                    for (int kj = 0; kj < kw; kj++) {
                        size_t col = ((size_t)c * kh + ki) * kw + kj;
                        for (int oh = 0; oh < OH; oh++) {
                            int ih = oh * sh + ki * dh - ph;
                            if (ih < 0 || ih >= H)
                                continue;
                            for (int ow = 0; ow < OW; ow++) {
                                int iw = ow * sw + kj * dw - pw;
                                if (iw < 0 || iw >= W)
                                    continue;
                                size_t row = (size_t)(n * OH + oh) * OW + ow;
                                och[(size_t)ih * W + iw] += in1_data[row * K + col];
                            }
                        }
                    }
            }
        break;
    }

    case UOP_FOLD: {
        if (!in1_data || !node->params)
            return -1;
        FoldParams* fp = (FoldParams*)node->params;
        int ks         = fp->kernel_size;
        int stride     = fp->stride;
        int L          = fp->output_len;
        int ndim_in    = node->inputs[0]->ndim;
        int nw         = node->inputs[0]->shape[ndim_in - 2];
        size_t batch   = 1;
        for (int d = 0; d < ndim_in - 2; d++)
            batch *= (size_t)node->inputs[0]->shape[d];
        UnfoldJob job = {in1_data, out_data, L, nw, ks, stride};
        cpu_parallel(fold_task, &job, batch, in1_numel);
        break;
    }

    case UOP_SCATTER_ADD: {
        if (node->num_inputs < 2 || !node->params)
            return -1;
        float* src_data = (float*)node->inputs[1]->data;
        if (!node->inputs[0]->data || !src_data)
            return -1;
        Tensor* idx_tensor   = node->inputs[0];
        ScatterAddParams* sp = (ScatterAddParams*)node->params;
        Tensor* src          = node->inputs[1];
        int dim              = sp->dim;
        if (dim < 0)
            dim += src->ndim;
        if (dim < 0 || dim >= src->ndim)
            return -1;
        size_t outer, src_dim, inner;
        cml_lanes_of(src, dim, &outer, &src_dim, &inner);
        size_t out_dim = (size_t)sp->dim_size;
        bool per_elem  = idx_tensor->numel == src->numel;
        memset(out_data, 0, out->numel * sizeof(float));
        for (size_t o = 0; o < outer; o++)
            for (size_t j = 0; j < src_dim; j++) {
                int idx = 0;
                for (size_t k = 0; k < inner; k++) {
                    if (k == 0 || per_elem)
                        idx = cml_index_read(idx_tensor, per_elem   ? (o * src_dim + j) * inner + k
                                                         : dim == 0 ? j
                                                                    : o * src_dim + j);
                    if (idx < 0 || idx >= (int)out_dim)
                        continue;
                    out_data[(o * out_dim + (size_t)idx) * inner + k] +=
                        src_data[(o * src_dim + j) * inner + k];
                }
            }
        break;
    }

    case UOP_LINEAR: {
        if (!in1_data || !in2_data)
            return -1;
        Tensor* input_t  = node->inputs[0];
        Tensor* weight_t = node->inputs[1];
        if (input_t->ndim < 2 || weight_t->ndim != 2)
            return -1;

        int K = input_t->shape[input_t->ndim - 1];
        int N = weight_t->shape[0];
        if (K <= 0 || weight_t->shape[1] != K)
            return -1;
        size_t total_rows = input_t->numel / (size_t)K;

        CMLBlasContext* blas = get_blas_context();
        if (!blas || !blas->initialized ||
            cml_blas_sgemm_ex(blas, in1_data, in2_data, out_data, (int)total_rows, N, K, 1.0f, 0.0f,
                              false, true) != 0) {
            memset(out_data, 0, out->numel * sizeof(float));
            for (size_t m = 0; m < total_rows; m++) {
                for (int n = 0; n < N; n++) {
                    float sum = 0.0f;
                    for (int k = 0; k < K; k++)
                        sum += in1_data[m * (size_t)K + k] * in2_data[n * K + k];
                    out_data[m * (size_t)N + n] = sum;
                }
            }
        }

        if (node->num_inputs >= 3 && node->inputs[2]) {
            float* bias_data = (float*)node->inputs[2]->data;
            if (bias_data) {
                for (size_t m = 0; m < total_rows; m++) {
                    float* row = out_data + m * (size_t)N;
                    for (int n = 0; n < N; n++)
                        row[n] += bias_data[n];
                }
            }
        }
        break;
    }

    case UOP_CONV2D: {
        if (!in1_data || !in2_data)
            return -1;
        Tensor* input_t  = node->inputs[0];
        Tensor* weight_t = node->inputs[1];
        if (input_t->ndim != 4 || weight_t->ndim != 4)
            return -1;

        if (out->dtype != DTYPE_FLOAT32) {
            if (cpu_conv2d_generic(node, out->dtype) == 0)
                return mark_executed(node);
            return -1;
        }

        Conv2DParams* p  = (Conv2DParams*)node->params;
        int batch        = input_t->shape[0];
        int in_channels  = input_t->shape[1];
        int in_h         = input_t->shape[2];
        int in_w         = input_t->shape[3];
        int out_channels = weight_t->shape[0];
        int kernel_h     = weight_t->shape[2];
        int kernel_w     = weight_t->shape[3];
        int stride_h     = p && p->stride ? p->stride[0] : 1;
        int stride_w     = p && p->stride ? p->stride[1] : 1;
        int pad_h        = p && p->padding ? p->padding[0] : 0;
        int pad_w        = p && p->padding ? p->padding[1] : 0;
        int dilation_h   = p && p->dilation ? p->dilation[0] : 1;
        int dilation_w   = p && p->dilation ? p->dilation[1] : 1;
        int groups       = p ? p->groups : 1;
        if (groups < 1)
            groups = 1;

        int out_h = out->shape[2];
        int out_w = out->shape[3];

        float* bias_data = NULL;
        if (node->num_inputs >= 3 && node->inputs[2])
            bias_data = (float*)node->inputs[2]->data;

        int ch_per_group_in  = in_channels / groups;
        int ch_per_group_out = out_channels / groups;

        CMLBlasContext* conv_blas = get_blas_context();

        if (groups == 1 && in_channels < 16 && out->dtype == DTYPE_FLOAT32) {
            DirectConvData dcd = {in1_data,    in2_data,     bias_data,  out_data,  batch,
                                  in_channels, out_channels, in_h,       in_w,      out_h,
                                  out_w,       kernel_h,     kernel_w,   stride_h,  stride_w,
                                  pad_h,       pad_w,        dilation_h, dilation_w};
            size_t units       = (size_t)batch * out_channels * out_h;
            if ((size_t)batch * out_channels * out_h * out_w >= 4096)
                threadpool_parallel_for(threadpool_get_global(), direct_conv_task, &dcd, units);
            else
                direct_conv_task(&dcd, 0, units);
            break;
        }

        bool wino_ok = cml_flag_was_set(CML_FLAG_WINO) ? (cml_flag(CML_FLAG_WINO) > 0)
                                                       : (p && p->use_winograd);
        if (p && wino_ok && ch_per_group_in >= 16 && kernel_h == 3 && kernel_w == 3 &&
            stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
            int ret =
                winograd_conv2d_blocked(in1_data, in2_data, bias_data, out_data, batch, in_channels,
                                        out_channels, in_h, in_w, pad_h, pad_w, groups);
            if (ret == 0)
                break;
        }

        size_t col_h    = (size_t)ch_per_group_in * kernel_h * kernel_w;
        size_t col_w    = (size_t)out_h * out_w;
        int spatial     = out_h * out_w;
        int fast_im2col = (stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1 &&
                           pad_h == 0 && pad_w == 0);

        int use_batched    = (groups == 1 && fast_im2col && batch > 1 && col_h * col_w < 4096);
        size_t total_col_w = use_batched ? col_w * batch : col_w;
        size_t needed      = col_h * total_col_w * sizeof(float);

        float* col_buf               = NULL;
        static float* s_col_buf      = NULL;
        static size_t s_col_buf_size = 0;

        if (conv_blas && conv_blas->initialized) {
            if (needed > s_col_buf_size) {
                cml_free(s_col_buf);
                s_col_buf      = (float*)cml_malloc(needed);
                s_col_buf_size = s_col_buf ? needed : 0;
            }
            col_buf = s_col_buf;
        }

        if (col_buf && use_batched) {
            for (int b = 0; b < batch; b++) {
                size_t b_offset = (size_t)b * col_w;
                for (int ic = 0; ic < ch_per_group_in; ic++) {
                    const float* in_ch = in1_data + ((size_t)b * in_channels + ic) * (in_h * in_w);
                    for (int kh_i = 0; kh_i < kernel_h; kh_i++) {
                        for (int kw_i = 0; kw_i < kernel_w; kw_i++) {
                            size_t col_row = ((size_t)ic * kernel_h + kh_i) * kernel_w + kw_i;
                            float* col_dst = col_buf + col_row * total_col_w + b_offset;
                            for (int oh_i = 0; oh_i < out_h; oh_i++) {
                                memcpy(col_dst + oh_i * out_w, in_ch + (oh_i + kh_i) * in_w + kw_i,
                                       (size_t)out_w * sizeof(float));
                            }
                        }
                    }
                }
            }

            static float* s_gemm_buf      = NULL;
            static size_t s_gemm_buf_size = 0;
            size_t gemm_sz                = (size_t)out_channels * total_col_w * sizeof(float);
            if (gemm_sz > s_gemm_buf_size) {
                cml_free(s_gemm_buf);
                s_gemm_buf      = (float*)cml_malloc(gemm_sz);
                s_gemm_buf_size = s_gemm_buf ? gemm_sz : 0;
            }

            if (!s_gemm_buf)
                return -1;
            {
                cml_blas_sgemm(conv_blas, in2_data, col_buf, s_gemm_buf, out_channels,
                               (int)total_col_w, (int)col_h, 1.0f, 0.0f);

                for (int oc = 0; oc < out_channels; oc++) {
                    const float* src_row = s_gemm_buf + (size_t)oc * total_col_w;
                    for (int b = 0; b < batch; b++) {
                        float* dst = out_data + ((size_t)b * out_channels + oc) * spatial;
                        memcpy(dst, src_row + (size_t)b * col_w, spatial * sizeof(float));
                    }
                }

                if (bias_data) {
                    for (int b = 0; b < batch; b++) {
                        for (int oc = 0; oc < out_channels; oc++) {
                            float bv   = bias_data[oc];
                            float* row = out_data + ((size_t)b * out_channels + oc) * spatial;
                            for (int j = 0; j < spatial; j++)
                                row[j] += bv;
                        }
                    }
                }
            }
        } else if (col_buf) {
            for (int b = 0; b < batch; b++) {
                for (int g = 0; g < groups; g++) {
                    ConvColJob job = {in1_data +
                                          ((size_t)b * in_channels + (size_t)g * ch_per_group_in) *
                                              in_h * in_w,
                                      col_buf,
                                      in_h,
                                      in_w,
                                      out_h,
                                      out_w,
                                      kernel_h,
                                      kernel_w,
                                      stride_h,
                                      stride_w,
                                      pad_h,
                                      pad_w,
                                      dilation_h,
                                      dilation_w};
                    cpu_parallel(conv_col_task, &job, col_h, col_h * col_w);

                    int oc_offset  = g * ch_per_group_out;
                    float* out_ptr = out_data + ((size_t)b * out_channels + oc_offset) * spatial;
                    const float* w_ptr = in2_data + (size_t)oc_offset * col_h;

                    cml_blas_sgemm(conv_blas, w_ptr, col_buf, out_ptr, ch_per_group_out, (int)col_w,
                                   (int)col_h, 1.0f, 0.0f);

                    if (bias_data) {
                        for (int oc = oc_offset; oc < oc_offset + ch_per_group_out; oc++) {
                            float bv   = bias_data[oc];
                            float* row = out_data + ((size_t)b * out_channels + oc) * spatial;
                            for (int j = 0; j < spatial; j++)
                                row[j] += bv;
                        }
                    }
                }
            }
        } else {
            for (int b = 0; b < batch; b++) {
                for (int g = 0; g < groups; g++) {
                    for (int oc = 0; oc < ch_per_group_out; oc++) {
                        int oc_abs = g * ch_per_group_out + oc;
                        for (int oh_i = 0; oh_i < out_h; oh_i++) {
                            for (int ow_i = 0; ow_i < out_w; ow_i++) {
                                float sum = 0.0f;
                                for (int ic = 0; ic < ch_per_group_in; ic++) {
                                    int ic_abs = g * ch_per_group_in + ic;
                                    for (int kh_i = 0; kh_i < kernel_h; kh_i++) {
                                        for (int kw_i = 0; kw_i < kernel_w; kw_i++) {
                                            int ih = oh_i * stride_h - pad_h + kh_i * dilation_h;
                                            int iw = ow_i * stride_w - pad_w + kw_i * dilation_w;
                                            if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                                                size_t in_idx = ((size_t)b * in_channels + ic_abs) *
                                                                    (in_h * in_w) +
                                                                ih * in_w + iw;
                                                size_t w_idx =
                                                    ((size_t)oc_abs * (in_channels / groups) + ic) *
                                                        (kernel_h * kernel_w) +
                                                    kh_i * kernel_w + kw_i;
                                                sum += in1_data[in_idx] * in2_data[w_idx];
                                            }
                                        }
                                    }
                                }
                                if (bias_data)
                                    sum += bias_data[oc_abs];
                                size_t out_idx =
                                    ((size_t)b * out_channels + oc_abs) * (out_h * out_w) +
                                    oh_i * out_w + ow_i;
                                out_data[out_idx] = sum;
                            }
                        }
                    }
                }
            }
        }
        break;
    }

    case UOP_CONV3D: {
        if (!in1_data || !in2_data || !node->params)
            return -1;
        Tensor* input_t  = node->inputs[0];
        Tensor* weight_t = node->inputs[1];
        Conv3DParams* p  = (Conv3DParams*)node->params;
        int batch = input_t->shape[0], in_channels = input_t->shape[1];
        int in_depth = input_t->shape[2], in_height = input_t->shape[3],
            in_width     = input_t->shape[4];
        int out_channels = weight_t->shape[0];
        int kernel_d = weight_t->shape[2], kernel_h = weight_t->shape[3],
            kernel_w  = weight_t->shape[4];
        int out_depth = out->shape[2], out_height = out->shape[3], out_width = out->shape[4];
        float* bias_data =
            (node->num_inputs >= 3 && node->inputs[2]) ? (float*)node->inputs[2]->data : NULL;

        for (int b = 0; b < batch; b++) {
            for (int oc = 0; oc < out_channels; oc++) {
                for (int od = 0; od < out_depth; od++) {
                    for (int oh = 0; oh < out_height; oh++) {
                        for (int ow = 0; ow < out_width; ow++) {
                            float sum = bias_data ? bias_data[oc] : 0.0f;
                            for (int ic = 0; ic < in_channels; ic++) {
                                for (int kd = 0; kd < kernel_d; kd++) {
                                    int iz =
                                        od * p->stride[0] - p->padding[0] + kd * p->dilation[0];
                                    if (iz < 0 || iz >= in_depth)
                                        continue;
                                    for (int kh = 0; kh < kernel_h; kh++) {
                                        int iy =
                                            oh * p->stride[1] - p->padding[1] + kh * p->dilation[1];
                                        if (iy < 0 || iy >= in_height)
                                            continue;
                                        for (int kw = 0; kw < kernel_w; kw++) {
                                            int ix = ow * p->stride[2] - p->padding[2] +
                                                     kw * p->dilation[2];
                                            if (ix < 0 || ix >= in_width)
                                                continue;
                                            size_t in_idx =
                                                ((((size_t)b * in_channels + ic) * in_depth + iz) *
                                                     in_height +
                                                 iy) *
                                                    in_width +
                                                ix;
                                            size_t w_idx =
                                                ((((size_t)oc * in_channels + ic) * kernel_d + kd) *
                                                     kernel_h +
                                                 kh) *
                                                    kernel_w +
                                                kw;
                                            sum += in1_data[in_idx] * in2_data[w_idx];
                                        }
                                    }
                                }
                            }
                            size_t out_idx =
                                ((((size_t)b * out_channels + oc) * out_depth + od) * out_height +
                                 oh) *
                                    out_width +
                                ow;
                            out_data[out_idx] = sum;
                        }
                    }
                }
            }
        }
        break;
    }

    case UOP_CONV_TRANSPOSE2D: {
        if (!in1_data || !in2_data || !node->params)
            return -1;
        Tensor* input_t          = node->inputs[0];
        Tensor* weight_t         = node->inputs[1];
        ConvTranspose2DParams* p = (ConvTranspose2DParams*)node->params;
        int batch = input_t->shape[0], in_channels = input_t->shape[1];
        int in_height = input_t->shape[2], in_width = input_t->shape[3];
        int out_channels = weight_t->shape[1];
        int kernel_h = weight_t->shape[2], kernel_w = weight_t->shape[3];
        int out_height = out->shape[2], out_width = out->shape[3];
        memset(out_data, 0, out->numel * sizeof(float));

        for (int b = 0; b < batch; b++) {
            for (int ic = 0; ic < in_channels; ic++) {
                for (int ih = 0; ih < in_height; ih++) {
                    for (int iw = 0; iw < in_width; iw++) {
                        float in_val =
                            in1_data[((b * in_channels + ic) * in_height + ih) * in_width + iw];
                        for (int oc = 0; oc < out_channels; oc++) {
                            for (int kh = 0; kh < kernel_h; kh++) {
                                int oh = ih * p->stride[0] - p->padding[0] + kh * p->dilation[0];
                                if (oh < 0 || oh >= out_height)
                                    continue;
                                for (int kw = 0; kw < kernel_w; kw++) {
                                    int ow =
                                        iw * p->stride[1] - p->padding[1] + kw * p->dilation[1];
                                    if (ow < 0 || ow >= out_width)
                                        continue;
                                    size_t w_idx =
                                        (((size_t)ic * out_channels + oc) * kernel_h + kh) *
                                            kernel_w +
                                        kw;
                                    size_t out_idx =
                                        (((size_t)b * out_channels + oc) * out_height + oh) *
                                            out_width +
                                        ow;
                                    out_data[out_idx] += in_val * in2_data[w_idx];
                                }
                            }
                        }
                    }
                }
            }
        }

        if (node->num_inputs >= 3 && node->inputs[2]) {
            float* bias_data = (float*)node->inputs[2]->data;
            if (bias_data) {
                for (int b = 0; b < batch; b++)
                    for (int oc = 0; oc < out_channels; oc++)
                        for (int oh = 0; oh < out_height; oh++)
                            for (int ow = 0; ow < out_width; ow++)
                                out_data[((b * out_channels + oc) * out_height + oh) * out_width +
                                         ow] += bias_data[oc];
            }
        }
        break;
    }

    case UOP_CONV_TRANSPOSE3D: {
        if (!in1_data || !in2_data || !node->params)
            return -1;
        Tensor* input_t          = node->inputs[0];
        Tensor* weight_t         = node->inputs[1];
        ConvTranspose3DParams* p = (ConvTranspose3DParams*)node->params;
        int batch = input_t->shape[0], in_channels = input_t->shape[1];
        int in_depth = input_t->shape[2], in_height = input_t->shape[3],
            in_width     = input_t->shape[4];
        int out_channels = weight_t->shape[1];
        int kernel_d = weight_t->shape[2], kernel_h = weight_t->shape[3],
            kernel_w  = weight_t->shape[4];
        int out_depth = out->shape[2], out_height = out->shape[3], out_width = out->shape[4];
        memset(out_data, 0, out->numel * sizeof(float));

        for (int b = 0; b < batch; b++) {
            for (int ic = 0; ic < in_channels; ic++) {
                for (int id = 0; id < in_depth; id++) {
                    for (int ih = 0; ih < in_height; ih++) {
                        for (int iw = 0; iw < in_width; iw++) {
                            float in_val =
                                in1_data[((((size_t)b * in_channels + ic) * in_depth + id) *
                                              in_height +
                                          ih) *
                                             in_width +
                                         iw];
                            for (int oc = 0; oc < out_channels; oc++) {
                                for (int kd = 0; kd < kernel_d; kd++) {
                                    int od =
                                        id * p->stride[0] - p->padding[0] + kd * p->dilation[0];
                                    if (od < 0 || od >= out_depth)
                                        continue;
                                    for (int kh = 0; kh < kernel_h; kh++) {
                                        int oh =
                                            ih * p->stride[1] - p->padding[1] + kh * p->dilation[1];
                                        if (oh < 0 || oh >= out_height)
                                            continue;
                                        for (int kw = 0; kw < kernel_w; kw++) {
                                            int ow = iw * p->stride[2] - p->padding[2] +
                                                     kw * p->dilation[2];
                                            if (ow < 0 || ow >= out_width)
                                                continue;
                                            size_t w_idx =
                                                ((((size_t)ic * out_channels + oc) * kernel_d +
                                                  kd) *
                                                     kernel_h +
                                                 kh) *
                                                    kernel_w +
                                                kw;
                                            size_t out_idx =
                                                ((((size_t)b * out_channels + oc) * out_depth +
                                                  od) *
                                                     out_height +
                                                 oh) *
                                                    out_width +
                                                ow;
                                            out_data[out_idx] += in_val * in2_data[w_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (node->num_inputs >= 3 && node->inputs[2]) {
            float* bias_data = (float*)node->inputs[2]->data;
            if (bias_data) {
                int spatial = out_depth * out_height * out_width;
                for (int b = 0; b < batch; b++)
                    for (int oc = 0; oc < out_channels; oc++) {
                        size_t base = ((size_t)b * out_channels + oc) * spatial;
                        for (int i = 0; i < spatial; i++)
                            out_data[base + i] += bias_data[oc];
                    }
            }
        }
        break;
    }

    case UOP_MAXPOOL2D:
    case UOP_AVGPOOL2D: {
        if (!in1_data || !node->params)
            return -1;
        Tensor* input_t = node->inputs[0];
        if (input_t->ndim != 4)
            return -1;

        Pool2DParams* p = (Pool2DParams*)node->params;
        int batch       = input_t->shape[0];
        int channels    = input_t->shape[1];
        int in_h        = input_t->shape[2];
        int in_w        = input_t->shape[3];
        int kernel_h    = p->kernel_size[0];
        int kernel_w    = p->kernel_size[1];
        int stride_h    = p->stride[0] > 0 ? p->stride[0] : kernel_h;
        int stride_w    = p->stride[1] > 0 ? p->stride[1] : kernel_w;
        int pad_h       = p->padding[0];
        int pad_w       = p->padding[1];
        int dilation_h  = p->dilation[0] > 0 ? p->dilation[0] : 1;
        int dilation_w  = p->dilation[1] > 0 ? p->dilation[1] : 1;
        int out_h       = out->shape[2];
        int out_w       = out->shape[3];

        for (int n = 0; n < batch; n++) {
            for (int c = 0; c < channels; c++) {
                for (int oh = 0; oh < out_h; oh++) {
                    for (int ow = 0; ow < out_w; ow++) {
                        float acc  = (node->type == UOP_MAXPOOL2D) ? -INFINITY : 0.0f;
                        int count  = 0;
                        int hstart = oh * stride_h - pad_h;
                        int wstart = ow * stride_w - pad_w;

                        for (int kh = 0; kh < kernel_h; kh++) {
                            int ih = hstart + kh * dilation_h;
                            for (int kw = 0; kw < kernel_w; kw++) {
                                int iw = wstart + kw * dilation_w;
                                if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                    if (node->type == UOP_AVGPOOL2D && p->count_include_pad)
                                        count++;
                                    continue;
                                }

                                size_t idx =
                                    (((size_t)n * channels + (size_t)c) * in_h + (size_t)ih) *
                                        in_w +
                                    (size_t)iw;
                                float v = in1_data[idx];
                                if (node->type == UOP_MAXPOOL2D) {
                                    if (v != v || v > acc || count == 0)
                                        acc = v;
                                    count++;
                                } else {
                                    acc += v;
                                    count++;
                                }
                            }
                        }

                        size_t out_idx =
                            (((size_t)n * channels + (size_t)c) * out_h + (size_t)oh) * out_w +
                            (size_t)ow;
                        if (node->type == UOP_AVGPOOL2D) {
                            out_data[out_idx] = count > 0 ? acc / (float)count : 0.0f;
                        } else {
                            out_data[out_idx] = count > 0 ? acc : 0.0f;
                        }
                    }
                }
            }
        }
        break;
    }

    case UOP_LERP: {
        if (!in1_data || !in2_data)
            return -1;
        float t_scalar   = 0.5f;
        bool t_is_tensor = (node->num_inputs >= 3 && node->inputs[2] && node->inputs[2]->data);
        if (!t_is_tensor && node->num_inputs >= 3 && node->inputs[2] && node->inputs[2]->ir_node) {
            t_scalar = 0.5f;
        }
        float* t_data = t_is_tensor ? (float*)node->inputs[2]->data : NULL;
        for (size_t i = 0; i < out->numel; i++) {
            float a     = in1_data[cml_bcast_index(node->inputs[0], out, i)];
            float b     = in2_data[cml_bcast_index(node->inputs[1], out, i)];
            float t     = t_data ? t_data[cml_bcast_index(node->inputs[2], out, i)] : t_scalar;
            out_data[i] = a + t * (b - a);
        }
        break;
    }

    case UOP_SPLIT:
    case UOP_CHUNK: {
        if (!in1_data)
            return -1;
        int dim      = 0;
        int idx      = 0;
        int in_dim   = node->inputs[0]->shape[dim];
        int chunk_sz = out->shape[dim];
        int offset   = idx * chunk_sz;
        if (offset >= in_dim) {
            memset(out_data, 0, out->numel * sizeof(float));
            break;
        }

        size_t outer = 1, inner = 1;
        for (int d = 0; d < dim; d++)
            outer *= (size_t)node->inputs[0]->shape[d];
        for (int d = dim + 1; d < node->inputs[0]->ndim; d++)
            inner *= (size_t)node->inputs[0]->shape[d];

        for (size_t o = 0; o < outer; o++) {
            for (int c = 0; c < chunk_sz && (offset + c) < in_dim; c++) {
                size_t src_base = (o * (size_t)in_dim + (size_t)(offset + c)) * inner;
                size_t dst_base = (o * (size_t)chunk_sz + (size_t)c) * inner;
                memcpy(out_data + dst_base, in1_data + src_base, inner * sizeof(float));
            }
        }
        break;
    }

    case UOP_CONST: {
        ConstParams* p = (ConstParams*)node->params;
        if (!p || !p->data)
            return -1;
        if (cml_cpu_lazy_const(out, p->data, p->data_size) != 0)
            return -1;
        break;
    }

    case UOP_RAND_UNIFORM: {
        RandParams* p = (RandParams*)node->params;
        if (!p || cml_cpu_lazy_rand_uniform(out, p->rng) != 0)
            return -1;
        break;
    }

    case UOP_RAND_NORMAL: {
        RandParams* p = (RandParams*)node->params;
        if (!p || cml_cpu_lazy_rand_normal(out, p->rng) != 0)
            return -1;
        break;
    }

    case UOP_ARANGE_OP: {
        ArangeParams* p = (ArangeParams*)node->params;
        if (!p)
            return -1;
        if (cml_cpu_lazy_arange(out, p->start, p->step) != 0)
            return -1;
        break;
    }

    case UOP_EYE_OP: {
        EyeParams* p = (EyeParams*)node->params;
        if (!p)
            return -1;
        if (cml_cpu_lazy_eye(out, p->n) != 0)
            return -1;
        break;
    }

    case UOP_RAND_INT: {
        RandIntParams* p = (RandIntParams*)node->params;
        if (!p)
            return -1;
        if (cml_cpu_lazy_rand_int(out, p->low, p->high, p->rng) != 0)
            return -1;
        break;
    }

    case UOP_ALLOC: {
        break;
    }

    case UOP_SGD_STEP: {
        SgdStepParams* p = (SgdStepParams*)node->params;
        if (!p || node->num_inputs < 2)
            return -1;
        float* param_data = node->inputs[0] ? (float*)node->inputs[0]->data : NULL;
        float* grad_data  = node->inputs[1] ? (float*)node->inputs[1]->data : NULL;
        if (!param_data || !grad_data)
            return -1;

        float lr   = p->lr;
        float wd   = p->weight_decay;
        float mu   = p->momentum;
        float damp = p->dampening;

        float* buf = (mu > 0.0f && node->num_inputs >= 3 && node->inputs[2])
                         ? (float*)node->inputs[2]->data
                         : NULL;
        for (size_t j = 0; j < out->numel; j++)
            out_data[j] = optim_sgd_update(param_data[j], grad_data[j], buf ? &buf[j] : NULL, lr,
                                           wd, mu, damp, p->nesterov);
        break;
    }

    case UOP_ADAM_STEP: {
        AdamStepParams* p = (AdamStepParams*)node->params;
        if (!p || node->num_inputs < 4)
            return -1;
        float* param_data = node->inputs[0] ? (float*)node->inputs[0]->data : NULL;
        float* grad_data  = node->inputs[1] ? (float*)node->inputs[1]->data : NULL;
        float* exp_avg    = node->inputs[2] ? (float*)node->inputs[2]->data : NULL;
        float* exp_avg_sq = node->inputs[3] ? (float*)node->inputs[3]->data : NULL;
        float* max_sq =
            (node->num_inputs >= 5 && node->inputs[4]) ? (float*)node->inputs[4]->data : NULL;
        if (!param_data || !grad_data || !exp_avg || !exp_avg_sq)
            return -1;

        float lr  = p->lr;
        float b1  = p->beta1;
        float b2  = p->beta2;
        float eps = p->eps;
        float wd  = p->weight_decay;
        int step  = p->step;

        float lr_t =
            optim_adam_lr_t(lr, optim_bias_correction(b1, step), optim_bias_correction(b2, step));
        for (size_t j = 0; j < out->numel; j++)
            out_data[j] =
                optim_adam_update(param_data[j], grad_data[j], &exp_avg[j], &exp_avg_sq[j],
                                  max_sq ? &max_sq[j] : NULL, b1, b2, eps, wd, lr_t);
        break;
    }

    case UOP_GRU_CELL:
    case UOP_GRU_CELL_BWD:
    case UOP_LSTM_CELL:
    case UOP_LSTM_CELL_BWD:
    case UOP_RNN_CELL:
    case UOP_RNN_CELL_BWD:
    case UOP_LAYERNORM:
    case UOP_LAYERNORM_BWD:
    case UOP_RMSNORM:
    case UOP_RMSNORM_BWD:
    case UOP_SOFTMAX:
    case UOP_SOFTMAX_BWD:
    case UOP_LOG_SOFTMAX:
    case UOP_LOG_SOFTMAX_BWD:
    case UOP_SDPA:
        if (exec_composite_f32(node, out) != 0)
            return -1;
        break;

    case UOP_FUSED_ELEMENTWISE:
        if (run_fused_f32(node, out_data, out->numel, false) != 0)
            return -1;
        break;

    default:
        if (exec_unary_f32(node, out, out_data, in1_data, in1_numel) != 0) {
            LOG_ERROR("CPU execute: unsupported op type %d (%s)", node->type,
                      uop_type_to_string(node->type));
            return -1;
        }
        break;
    }

    if (node->type == UOP_MATMUL && node->params && out->dtype == DTYPE_FLOAT32 && out_data &&
        run_fused_f32(node, out_data, out->numel, true) != 0) {
        LOG_ERROR("matmul epilogue: invalid fused params");
        return -1;
    }

    tensor_storage_drop_if_detached(out);
    return mark_executed(node);
}

static _Thread_local size_t g_cpu_exec_calls       = 0;
static _Thread_local size_t g_total_nodes_executed = 0;

static _Thread_local uint64_t g_cpu_exec_last_sig           = 0;
static _Thread_local CMLExecutionPlan* g_cpu_exec_last_plan = NULL;

/**
 * Reset the cached last-graph signature and execution plan.
 * @return (void)
 */
void cml_cpu_execute_cache_reset(void) {
    g_cpu_exec_last_sig  = 0;
    g_cpu_exec_last_plan = NULL;
}

typedef enum {
    CML_DISPATCH_CPU,
#ifdef CML_HAS_LLVM_BACKEND
    CML_DISPATCH_JIT,
    CML_DISPATCH_FUSED,
#endif
#ifdef CML_HAS_VULKAN
    CML_DISPATCH_VULKAN,
#endif
} CMLExecDispatch;

typedef struct {
    struct IRNode* node;
    CMLExecDispatch dispatch;
#ifdef CML_HAS_LLVM_BACKEND
    CMLAOTModel* kernel;
#endif
#ifdef CML_HAS_VULKAN
    CMLExecDispatch fallback_dispatch;
#endif
} CMLExecStep;

typedef struct {
    CMLExecStep* steps;
    size_t num_steps;
#ifdef CML_HAS_LLVM_BACKEND
    CMLLLVMBackend* jit;
#endif
} CMLExecProgram;

/**
 * Free a lowered program's step array.
 * @param p CMLExecProgram* program to release
 * @return void
 */
static void exec_program_free(CMLExecProgram* p) {
    if (p && p->steps) {
#ifdef CML_HAS_LLVM_BACKEND
        for (size_t i = 0; i < p->num_steps; i++)
            cml_aot_free(p->steps[i].kernel);
#endif
        cml_free(p->steps);
    }
    if (p) {
        p->steps     = NULL;
        p->num_steps = 0;
    }
}

static __thread int g_exec_depth = 0;
static __thread const char* g_exec_backend_name;
static __thread bool g_exec_backend_read;

/**
 * Enter an executor scope on this thread (nested realizations then never retire nodes).
 * @return (void)
 */
void cml_ir_exec_enter(void) {
    if (g_exec_depth++ == 0)
        g_exec_backend_read = false;
}

/**
 * Leave an executor scope entered with cml_ir_exec_enter.
 * @return (void)
 */
void cml_ir_exec_leave(void) {
    if (g_exec_depth > 0)
        g_exec_depth--;
}

/**
 * Value of the BACKEND variable, read once per outermost executor scope; may be NULL.
 * @return (const char*)
 */
static const char* exec_backend_name(void) {
    if (!g_exec_backend_read || g_exec_depth == 0) {
        g_exec_backend_name = getenv("BACKEND");
        g_exec_backend_read = true;
    }
    return g_exec_backend_name;
}

#ifdef CML_HAS_LLVM_BACKEND
/**
 * Whether the LLVM JIT is enabled; DISABLE_JIT=1, JIT=0 or BACKEND=interp turns it off.
 * @return (int)
 */
static int cml_ir_use_jit(void) {
    pthread_once(&g_llvm_backend_once, llvm_backend_once);
    if (!g_jit_flags_enabled)
        return 0;
    const char* be = exec_backend_name();
    return !(be && (strcasecmp(be, "interp") == 0 || strcasecmp(be, "interpreter") == 0));
}
#endif

/**
 * LOWER: collect start and the nodes after it into an ordered execution program.
 * @param start struct IRNode* first node to run in a decomposed graph
 * @param out CMLExecProgram* program to fill
 * @return int 0 on success, -1 on allocation failure
 */
static int cml_lower_to_program(struct IRNode* start, CMLExecProgram* out) {
    size_t n = 0;
    for (struct IRNode* p = start; p; p = p->next)
        n++;
    out->steps     = n ? (CMLExecStep*)cml_malloc(n * sizeof(CMLExecStep)) : NULL;
    out->num_steps = 0;
    if (n && !out->steps)
        return -1;
#ifdef CML_HAS_LLVM_BACKEND
    out->jit = cml_ir_use_jit() ? cml_get_llvm_backend() : NULL;
#endif
    for (struct IRNode* p = start; p; p = p->next) {
        CMLExecStep* step = &out->steps[out->num_steps++];
        step->node        = p;
        step->dispatch    = CML_DISPATCH_CPU;
#ifdef CML_HAS_LLVM_BACKEND
        step->kernel = NULL;
        if (out->jit) {
            step->dispatch = CML_DISPATCH_JIT;
            if (p->output && !(p->is_executed && p->output->is_executed) &&
                p->type == UOP_FUSED_ELEMENTWISE)
                step->kernel = cml_aot_select_fused(p);
            if (step->kernel)
                step->dispatch = CML_DISPATCH_FUSED;
        }
#endif
#ifdef CML_HAS_VULKAN
        step->fallback_dispatch = step->dispatch;
        if (cml_ir_use_vulkan())
            step->dispatch = CML_DISPATCH_VULKAN;
#endif
    }
    return 0;
}

/**
 * Name a dispatch class for debug output.
 * @param d CMLExecDispatch dispatch class
 * @return const char* short name
 */
static const char* exec_dispatch_name(CMLExecDispatch d) {
    switch (d) {
#ifdef CML_HAS_LLVM_BACKEND
    case CML_DISPATCH_JIT:
        return "jit";
    case CML_DISPATCH_FUSED:
        return "fused";
#endif
#ifdef CML_HAS_VULKAN
    case CML_DISPATCH_VULKAN:
        return "vulkan";
#endif
    default:
        return "cpu";
    }
}

/**
 * Print one DEBUG>=2 line for an executed step.
 * @param i size_t step index
 * @param node struct IRNode* executed node
 * @param d CMLExecDispatch dispatch class used
 * @param ms double wall time in milliseconds
 * @param rc int step result
 * @return void
 */
static void exec_debug_step(size_t i, struct IRNode* node, CMLExecDispatch d, double ms, int rc) {
    Tensor* out = node->output;
    char shape[96];
    int w = snprintf(shape, sizeof(shape), "[");
    for (int k = 0; out && k < out->ndim && w > 0 && (size_t)w < sizeof(shape); k++)
        w += snprintf(shape + w, sizeof(shape) - (size_t)w, k ? ", %d" : "%d", out->shape[k]);
    if (w > 0 && (size_t)w < sizeof(shape))
        snprintf(shape + w, sizeof(shape) - (size_t)w, "]");
    size_t bytes = out ? out->numel * cml_dtype_size(out->dtype) : 0;
    fprintf(stderr, "*** %4zu %-22s %-6s %9.3f ms  out %-18s %10zu B%s\n", i,
            uop_type_to_string(node->type), exec_dispatch_name(d), ms, shape, bytes,
            rc ? "  FAILED" : "");
}

/**
 * CHECK_NAN: report the first non-finite element of a float output.
 * @param node struct IRNode* executed node
 * @param first_error int* first error slot to fill
 * @return bool true when a non-finite value was found
 */
static bool exec_output_nonfinite(struct IRNode* node, int* first_error) {
    Tensor* out = node->output;
    if (!out || !out->data || !cml_dtype_is_float(out->dtype))
        return false;
    for (size_t k = 0; k < out->numel; k++) {
        if (isfinite(cml_load_f64(out->data, k, out->dtype)))
            continue;
        char msg[160];
        snprintf(msg, sizeof(msg), "CHECK_NAN: %s produced a non-finite value at element %zu",
                 uop_type_to_string(node->type), k);
        LOG_ERROR("%s", msg);
        CML_ERR(CM_OPERATION_FAILED, msg);
        if (*first_error == 0)
            *first_error = -1;
        return true;
    }
    return false;
}

/**
 * Whether any input of `node` comes from a node whose execution failed.
 * @param node struct IRNode*
 * @return bool
 */
static bool exec_inputs_failed(const struct IRNode* node) {
    for (int k = 0; k < node->num_inputs && node->inputs; k++) {
        Tensor* in = node->inputs[k];
        if (in && in->ir_node && in->ir_node != node && in->ir_node->exec_failed)
            return true;
    }
    return false;
}

/**
 * Mark a node failed so its consumers fail too, dropping its half-written buffer.
 * @param node struct IRNode*
 * @param quiet bool - the cause was already reported
 * @param first_error int* first error slot to fill
 * @return void
 */
static void exec_record_failure(struct IRNode* node, bool quiet, int* first_error) {
    node->exec_failed = true;
    node->is_executed = true;
    if (node->output && node->output->owns_data && node->output->from_buffer_cache)
        tensor_release_data(node->output);
    if (!quiet) {
        char msg[128];
        snprintf(msg, sizeof(msg), "execution failed for %s", uop_type_to_string(node->type));
        LOG_ERROR("%s", msg);
        CML_ERR(CM_OPERATION_FAILED, msg);
    }
    if (*first_error == 0)
        *first_error = -1;
}

/**
 * Give a reshape its input's buffer instead of a copy when nothing else holds that input.
 * @param node (struct IRNode*)
 * @return (bool) - false when the reshape still has to run
 */
static bool reshape_takes_input(struct IRNode* node) {
    Tensor *out = node->output,
           *in  = node->num_inputs == 1 && node->inputs ? node->inputs[0] : NULL;
    if ((node->type != UOP_RESHAPE && node->type != UOP_FLATTEN && node->type != UOP_UNFLATTEN) ||
        node->requires_grad || !in || !in->data || !in->ir_node || !in->ir_node->is_executed ||
        in->external_refs > 0 || in->ref_count > 1 + in->lent_refs + in->graph_internal ||
        !in->owns_data || !in->is_contiguous || in->storage_offset != 0 ||
        in->numel != out->numel || in->dtype != out->dtype || in->device != out->device ||
        out->storage || (out->data && out->owns_data))
        return false;
    tensor_storage_share(out, in);
    if (!out->storage)
        return false;
    out->data      = in->data;
    out->owns_data = false;
    mark_executed(node);
    return true;
}

/**
 * Run lowered steps, reporting the first failing step.
 * @param prog const CMLExecProgram*
 * @return int
 */
static int cml_run_program(const CMLExecProgram* prog) {
    int first_error     = 0;
    const int debug     = cml_flag(CML_FLAG_DEBUG);
    const int check_nan = cml_flag_enabled(CML_FLAG_CHECK_NAN);
    for (size_t i = 0; i < prog->num_steps; i++) {
        const CMLExecStep* step = &prog->steps[i];
        struct IRNode* node     = step->node;

        if (node->exec_failed || (node->is_executed && node->output && node->output->is_executed))
            continue;

        if (!node->output)
            continue;

        if (exec_inputs_failed(node)) {
            exec_record_failure(node, true, &first_error);
            continue;
        }

        if (reshape_takes_input(node)) {
            g_total_nodes_executed++;
            continue;
        }

        const int _flame       = cml_flame_enabled();
        const double _flame_t0 = (_flame || debug >= 2) ? cml_monotonic_ms() : 0.0;

        int _rc                  = -1;
        CMLExecDispatch dispatch = step->dispatch;
#ifdef CML_HAS_VULKAN
    dispatch_step:
#endif
        switch (dispatch) {
#ifdef CML_HAS_VULKAN
        case CML_DISPATCH_VULKAN: {
            CMLVulkanBackend* vk = cml_vulkan_get_backend();
            if (vk && cml_vulkan_execute_node(vk, node) == 0) {
                mark_executed(node);
                g_total_nodes_executed++;
                continue;
            }
            dispatch = step->fallback_dispatch;
            goto dispatch_step;
        }
#endif
#ifdef CML_HAS_LLVM_BACKEND
        case CML_DISPATCH_FUSED:
            _rc = cml_aot_execute_fused(step->kernel, node, node->output);
            if (_rc != 0)
                _rc = cpu_execute_node(node);
            else {
                tensor_storage_drop_if_detached(node->output);
                mark_executed(node);
            }
            break;
        case CML_DISPATCH_JIT:
            _rc = cml_llvm_execute_node(prog->jit, node);
            if (_rc != 0)
                _rc = cpu_execute_node(node);
            break;
#endif
        case CML_DISPATCH_CPU:
            _rc = cpu_execute_node(node);
            break;
        }
        if (_rc != 0)
            exec_record_failure(node, false, &first_error);
        else if (check_nan && exec_output_nonfinite(node, &first_error)) {
            exec_record_failure(node, true, &first_error);
            _rc = -1;
        }
        if (_flame)
            cml_flame_record(node, cml_monotonic_ms() - _flame_t0);
        if (debug >= 2)
            exec_debug_step(i, node, dispatch, cml_monotonic_ms() - _flame_t0, _rc);
        g_total_nodes_executed++;
    }
    return first_error;
}

/**
 * Hash the op, dtype and size of start and the nodes after it, which fix a plan's buffers.
 * @param start (const struct IRNode*)
 * @return (uint64_t)
 */
static uint64_t plan_signature(const struct IRNode* start) {
    uint64_t h = CML_FNV_OFFSET_BASIS;
    for (const struct IRNode* n = start; n; n = n->next) {
        uint64_t key[2] = {((uint64_t)n->type << 32) | (uint64_t)n->output_dtype,
                           n->output ? n->output->numel : 0};
        h               = cml_fnv1a_bytes(h, key, sizeof(key));
    }
    return h;
}

/**
 * Whether this graph signature was seen recently on this thread; records it if not.
 * @param sig uint64_t
 * @return bool
 */
static bool plan_signature_seen_before(uint64_t sig) {
    static _Thread_local uint64_t seen[8];
    static _Thread_local int next;
    for (int i = 0; i < 8; i++)
        if (seen[i] == sig)
            return true;
    seen[next] = sig;
    next       = (next + 1) & 7;
    return false;
}

/**
 * CPU driver body: decompose, reuse cached per-graph buffers, then lower-then-run.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int cpu_execute_ir_impl(CMLGraph_t ir) {
    if (!ir)
        return -1;

    g_cpu_exec_calls++;

    LOG_DEBUG("Executing IR using CPU fallback interpreter (call #%zu)", g_cpu_exec_calls);

    cml_ir_decompose(ir);

    struct IRNode* start   = cml_ir_first_pending(ir, NULL);
    uint64_t sig           = plan_signature(start);
    CMLGraphCache* cache   = start ? cml_get_graph_cache() : NULL;
    CMLExecutionPlan* plan = NULL;

    if (!cache) {
        plan = NULL;
    } else if (sig == g_cpu_exec_last_sig && g_cpu_exec_last_plan && g_cpu_exec_last_plan->valid) {
        plan = g_cpu_exec_last_plan;
    } else {
        plan = cml_graph_cache_lookup(cache, sig);
        if (plan) {
            g_cpu_exec_last_sig  = sig;
            g_cpu_exec_last_plan = plan;
        }
    }
    if (plan && plan->valid) {
        struct IRNode* node = start;
        size_t idx          = 0;
        while (node && idx < plan->num_nodes) {
            Tensor* holder = plan->output_tensors[idx];
            bool free_slot =
                !holder || holder == node->output || holder->data != plan->buffers[idx];
            if (free_slot && node->output && node->output->numel > 0 && !node->output->data &&
                plan->buffers[idx] &&
                plan->buffer_sizes[idx] ==
                    (size_t)node->output->numel * cml_dtype_size(node->output->dtype)) {
                node->output->data      = plan->buffers[idx];
                node->output->owns_data = false;
                cml_plan_record_tensor(plan, idx, node->output);
            }
            idx++;
            node = node->next;
        }
    }

    if (cml_flag(CML_FLAG_DEBUG) >= 5) {
        char* text = cml_ir_to_string(ir);
        if (text) {
            fprintf(stderr, "%s\n", text);
            cml_free(text);
        }
    }

    CMLExecProgram prog = {0};
    if (cml_lower_to_program(start, &prog) != 0)
        return -1;
    int rc = cml_run_program(&prog);
    exec_program_free(&prog);
    if (rc != 0)
        return rc;

    if (cache && (!plan || !plan->valid) && plan_signature_seen_before(sig)) {
        CMLExecutionPlan* new_plan = cml_create_execution_plan(start, sig);
        if (new_plan && cml_graph_cache_insert(cache, sig, new_plan) != 0)
            cml_free_execution_plan(new_plan);
    }

    ir->is_executed = true;
    return 0;
}

/**
 * CPU driver: decompose, reuse cached per-graph buffers, then lower-then-run.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cpu_execute_ir(CMLGraph_t ir) {
    cml_ir_exec_enter();
    int rc = cpu_execute_ir_impl(ir);
    cml_ir_exec_leave();
    return rc;
}

/**
 * Print cumulative execution counters (calls, nodes, average) to stdout.
 * @return (void)
 */
void cml_print_exec_stats(void) {
    printf("Execution Stats:\n");
    printf("  cpu_execute_ir calls: %zu\n", g_cpu_exec_calls);
    printf("  Total nodes executed: %zu\n", g_total_nodes_executed);
    if (g_cpu_exec_calls > 0) {
        printf("  Avg nodes per call: %.1f\n", (double)g_total_nodes_executed / g_cpu_exec_calls);
    }
}

/**
 * Zero the execution counters.
 * @return (void)
 */
void cml_reset_exec_stats(void) {
    g_cpu_exec_calls       = 0;
    g_total_nodes_executed = 0;
}

#define cml_ir_use_fusion_scheduler() cml_ir_fusion_enabled()

static _Thread_local CMLTinyJit* g_tinyjit = NULL;

/**
 * Return the replay hit count of the process-wide TinyJit, 0 when there is none.
 * @return (size_t)
 */
size_t cml_ir_tinyjit_replay_hits(void) {
    size_t h = 0;
    if (g_tinyjit)
        cml_tinyjit_stats(g_tinyjit, &h, NULL, NULL);
    return h;
}
static __thread int g_in_jit = 0;

/**
 * Whether CPU executes go through TinyJit: TINYJIT=1, or the TINYJIT_REPLAY opt-in.
 * @return (int)
 */
static int cml_tinyjit_active(void) {
    return cml_flag_enabled(CML_FLAG_TINYJIT) || cml_flag_enabled(CML_FLAG_TINYJIT_REPLAY);
}

/**
 * Reset executed flags on op nodes so the next execute recomputes them; leaves keep their data.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_clear_executed(CMLGraph_t ir) {
    if (!ir)
        return;
    cml_ir_set_retain_executed(ir, true);
    cml_ir_unsettle(ir);
    for (struct IRNode* p = ir->head; p; p = p->next) {
        if (p->num_inputs <= 0)
            continue;
        p->is_executed = false;
        p->exec_failed = false;
        if (p->output)
            p->output->is_executed = false;
    }
    ir->is_executed = false;
}

static __thread char* g_viz_kernels_before = NULL;
static __thread char* g_viz_kernels_after  = NULL;

/**
 * Decompose the graph and fuse its elementwise chains, ready for CPU execution.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_prepare_cpu(CMLGraph_t ir) {
    char* before = cml_viz_enabled() ? cml_ir_export_kernel_analysis(ir, false) : NULL;
    if (cml_ir_use_fusion_scheduler()) {
        bool lower = !ir->is_decomposed;
        for (struct IRNode* p = cml_ir_first_pending(ir, NULL); p && !lower; p = p->next)
            lower = !p->is_executed && p->output && p->output->numel >= CML_CPU_PARALLEL_MIN;
        for (struct IRNode* p = ir->head; p && lower; p = p->next)
            lower = !p->requires_grad;
        if (lower)
            cml_ir_decompose(ir);
        const struct IRNode* pending = cml_ir_first_pending(ir, NULL);
        if (pending && pending->next) {
            cml_ir_fuse_elementwise(ir);
            cml_ir_fuse_into_consumers(ir);
        }
    }
    cml_ir_decompose(ir);
    if (before) {
        cml_free(g_viz_kernels_before);
        cml_free(g_viz_kernels_after);
        g_viz_kernels_before = before;
        g_viz_kernels_after  = cml_ir_export_kernel_analysis(ir, false);
    }
}

/**
 * Return kernel analysis JSON before and after the last CPU preparation; caller frees, may be NULL.
 * @return (char*)
 */
char* cml_ir_viz_kernels_json(void) {
    if (!g_viz_kernels_before)
        return NULL;
    const char* after = g_viz_kernels_after ? g_viz_kernels_after : "{}";
    size_t n          = strlen(g_viz_kernels_before) + strlen(after) + 32;
    char* json        = cml_malloc(n);
    if (json)
        snprintf(json, n, "{\"unoptimized\":%s,\"optimized\":%s}", g_viz_kernels_before, after);
    return json;
}

/**
 * Run every op of an already built graph again on its current input buffers.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_reexecute(CMLGraph_t ir) {
    if (!ir)
        return -1;
    cml_ir_clear_executed(ir);
    cml_ir_prepare_cpu(ir);
    return cpu_execute_ir(ir);
}

static __thread int g_eager_realize_depth = 0;
void cml_begin_eager_realize(void) { g_eager_realize_depth++; }
void cml_end_eager_realize(void) {
    if (g_eager_realize_depth > 0)
        g_eager_realize_depth--;
}
int cml_in_eager_realize(void) { return g_eager_realize_depth > 0; }

/**
 * Retire dead executed nodes after a top-level run, unless the graph is pinned or still small.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void retire_after_execute(CMLGraph_t ir) {
    if (!ir || g_exec_depth > 0 || g_in_jit || ir->node_count < ir->retire_watermark ||
        cml_in_eager_realize() || cml_tinyjit_active() || cml_viz_enabled() ||
        ir == cml_ir_get_auto_capture_context())
        return;
    cml_ir_retire_executed(ir);
}

/**
 * Prepare the graph, then execute it on the CPU through TinyJit or the plain executor.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int ir_execute_cpu_impl(CMLGraph_t ir) {
    if (!ir) {
        LOG_ERROR("NULL IR passed to cml_ir_execute_cpu");
        return -1;
    }

    cml_ir_prepare_cpu(ir);

    if (cml_tinyjit_active() && !g_in_jit) {
        if (!g_tinyjit)
            g_tinyjit = cml_tinyjit_create();
        if (g_tinyjit) {
            g_in_jit = 1;
            int rc   = cml_tinyjit_execute(g_tinyjit, ir);
            g_in_jit = 0;
            return rc;
        }
    }

    return cpu_execute_ir(ir);
}

/**
 * Whole-graph CPU execute: decompose, run the fusion scheduler, then TinyJit or cpu_execute_ir.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_execute_cpu(CMLGraph_t ir) {
    cml_ir_exec_enter();
    int rc = ir_execute_cpu_impl(ir);
    cml_ir_exec_leave();
    return rc;
}

/**
 * Resolve the BACKEND variable to a backend and dispatch context, caching the last value seen.
 * @param out_backend (CMLBackendType*)
 * @param out_ctx (CMLDispatchContext**)
 * @return (int)
 */
static int ir_resolve_env_backend(CMLBackendType* out_backend, CMLDispatchContext** out_ctx) {
    static __thread int resolved             = 0;
    static __thread char seen[32]            = {0};
    static __thread CMLBackendType backend   = CML_BACKEND_CPU_FALLBACK;
    static __thread CMLDispatchContext* rctx = NULL;
    const char* env                          = exec_backend_name();
    if (!resolved || strncmp(seen, env ? env : "", sizeof(seen) - 1) != 0) {
        backend = CML_BACKEND_CPU_FALLBACK;
        rctx    = NULL;
        if (env) {
            rctx = cml_dispatch_get_global();
            if (rctx && cml_dispatch_set_from_env(rctx) == 0)
                backend = rctx->preferred;
        }
        snprintf(seen, sizeof(seen), "%s", env ? env : "");
        resolved = 1;
    }
    *out_backend = backend;
    *out_ctx     = rctx;
    return backend != CML_BACKEND_CPU_FALLBACK && rctx != NULL;
}

/**
 * Top-level execute body: decompose, route to a BACKEND= GPU path when requested, else CPU.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int ir_execute_impl(CMLGraph_t ir) {
    if (!ir) {
        LOG_ERROR("NULL IR passed to cml_ir_execute");
        return -1;
    }

    cml_ir_decompose(ir);

    CMLBackendType env_backend;
    CMLDispatchContext* env_ctx;
    if (ir_resolve_env_backend(&env_backend, &env_ctx)) {
        int r = cml_dispatch_execute_on(env_ctx, env_backend, ir, NULL, 0, NULL, 0);
        if (r == 0)
            return 0;
        LOG_WARNING("BACKEND=%d execution failed; falling back to CPU", (int)env_backend);
    }

    return cml_ir_execute_cpu(ir);
}

/**
 * Execute the graph on the BACKEND target or the CPU, then retire executed nodes no longer needed.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_execute(CMLGraph_t ir) {
    cml_ir_exec_enter();
    int rc = ir_execute_impl(ir);
    cml_ir_exec_leave();
    if (rc == 0)
        retire_after_execute(ir);
    return rc;
}

/**
 * Mark `target` and every not-yet-marked producer it transitively reads as used.
 * @param target (struct IRNode*)
 * @return (int)
 */
static int dce_mark_cone(struct IRNode* target) {
    size_t cap = 4096, top = 0;
    struct IRNode** stk = (struct IRNode**)cml_malloc(cap * sizeof(*stk));
    if (!stk)
        return -1;
    stk[top++] = target;
    while (top > 0) {
        struct IRNode* cur = stk[--top];
        if (!cur || cur->is_used)
            continue;
        cur->is_used = true;
        for (int i = 0; i < cur->num_inputs && cur->inputs; i++) {
            Tensor* inp = cur->inputs[i];
            if (!inp || !inp->ir_node || inp->ir_node->is_used)
                continue;
            if (top == cap) {
                struct IRNode** grown = (struct IRNode**)cml_realloc(stk, 2 * cap * sizeof(*stk));
                if (!grown) {
                    cml_free(stk);
                    return -1;
                }
                stk = grown;
                cap *= 2;
            }
            stk[top++] = inp->ir_node;
        }
    }
    cml_free(stk);
    return 0;
}

/**
 * Partial-graph materialization body: execute only the nodes needed to realize `target_node`.
 * @param ir (CMLGraph_t)
 * @param target_node (struct IRNode*)
 * @return (int)
 */
static int ir_execute_up_to_impl(CMLGraph_t ir, struct IRNode* target_node) {
    if (!ir || !target_node) {
        LOG_ERROR("Invalid arguments to cml_ir_execute_up_to");
        return -1;
    }

    CMLBackendType env_backend;
    CMLDispatchContext* s_dispatch_ctx;
    if (ir_resolve_env_backend(&env_backend, &s_dispatch_ctx)) {
        struct IRNode* saved_tail = ir->tail;
        struct IRNode* saved_next = target_node->next;
        int saved_count           = ir->node_count;
        ir->tail                  = target_node;
        target_node->next         = NULL;
        int cnt                   = 0;
        struct IRNode* _n         = ir->head;
        while (_n) {
            cnt++;
            if (_n == target_node)
                break;
            _n = _n->next;
        }
        ir->node_count = cnt;
        int r          = cml_dispatch_execute_on(s_dispatch_ctx, env_backend, ir, NULL, 0, NULL, 0);
        target_node->next = saved_next;
        ir->tail          = saved_tail;
        ir->node_count    = saved_count;
        if (r == 0)
            return 0;
    }

    if ((target_node == ir->tail || !target_node->next) && !cml_in_eager_realize()) {
        cml_ir_prepare_cpu(ir);
        return cpu_execute_ir(ir);
    }

    if (cml_ir_decompose_pending(ir)) {
        Tensor* target_output = target_node->output;
        cml_ir_decompose(ir);
        if (target_output && target_output->ir_node)
            target_node = target_output->ir_node;
    }

    struct IRNode* node = cml_ir_first_pending(ir, NULL);
    for (struct IRNode* n = node; n; n = n == target_node ? NULL : n->next)
        n->is_used = false;
    if (dce_mark_cone(target_node) != 0)
        return -1;

    int first_error     = 0;
    const int debug     = cml_flag(CML_FLAG_DEBUG);
    const int check_nan = cml_flag_enabled(CML_FLAG_CHECK_NAN);
    size_t step         = 0;
    while (node) {
        if (node->is_used && !node->is_executed && node->output) {
            const double t0 = debug >= 2 ? cml_monotonic_ms() : 0.0;
            bool upstream   = exec_inputs_failed(node);
            int rc          = upstream ? -1 : cpu_execute_node(node);
            bool nonfinite  = rc == 0 && check_nan && exec_output_nonfinite(node, &first_error);
            if (debug >= 2)
                exec_debug_step(step, node, CML_DISPATCH_CPU, cml_monotonic_ms() - t0,
                                nonfinite ? -1 : rc);
            step++;
            if (rc != 0 || nonfinite)
                exec_record_failure(node, upstream || nonfinite, &first_error);
            g_total_nodes_executed++;
        }
        if (node == target_node)
            break;
        node = node->next;
    }

    return first_error;
}

/**
 * Execute only the nodes `target_node` needs, then retire executed nodes no longer needed.
 * @param ir (CMLGraph_t)
 * @param target_node (struct IRNode*)
 * @return (int)
 */
int cml_ir_execute_up_to(CMLGraph_t ir, struct IRNode* target_node) {
    cml_ir_exec_enter();
    int rc = ir_execute_up_to_impl(ir, target_node);
    cml_ir_exec_leave();
    if (rc == 0)
        retire_after_execute(ir);
    return rc;
}
