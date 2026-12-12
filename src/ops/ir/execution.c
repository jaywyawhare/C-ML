#include "ops/ir/ir.h"
#include "ops/ir/execution.h"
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

#define CML_MATMUL_MAX_BLOCK 256
#include "ops/ir/tiny_jit.h"
#include "ops/ir/trace.h"
#include "ops/ir/graph_cache.h"
#include "ops/ir/schedule.h"
#include "ops/ir/beam_search.h"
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
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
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
static CMLLLVMBackend* g_llvm_backend = NULL;

/**
 * Return the process-wide LLVM JIT backend, initializing it on first use.
 * @return (CMLLLVMBackend*)
 */
CMLLLVMBackend* cml_get_llvm_backend(void) {
    if (!g_llvm_backend) {
        g_llvm_backend = cml_llvm_backend_init();
    }
    return g_llvm_backend;
}

/**
 * Report whether the LLVM JIT path is enabled; DISABLE_JIT=1 or BACKEND=interp forces the
 * interpreter.
 * @return (int)
 */
static int cml_ir_use_jit(void) {
    static int checked = 0, enabled = 1;
    if (!checked) {
        if (cml_flag_enabled(CML_FLAG_DISABLE_JIT))
            enabled = 0;
        if (cml_flag(CML_FLAG_JIT) == 0)
            enabled = 0;
        if (cml_flag_enabled(CML_FLAG_VALIDATE_WITH_CPU))
            enabled = 0;
        const char* be = getenv("BACKEND");
        if (be && (strcasecmp(be, "interp") == 0 || strcasecmp(be, "interpreter") == 0))
            enabled = 0;
        checked = 1;
    }
    return enabled;
}
#endif

#ifdef CML_HAS_VULKAN
/**
 * Opt-in GPU execution: USE_VULKAN=1 routes supported float32 nodes
 * (elementwise + 2D matmul) to the Vulkan compute backend; CPU/JIT otherwise.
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
    void* data;
    struct CachedBuffer* next;
} CachedBuffer;

typedef struct {
    CachedBuffer* free_list;
    int count;
    size_t bucket_size;
} BufferBucket;

typedef struct {
    BufferBucket buckets[BUFFER_CACHE_NUM_BUCKETS];
    size_t cache_hits;
    size_t cache_misses;
    size_t bytes_cached;
    size_t bytes_allocated;
    bool initialized;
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
 * Initialize the per-size free lists of the buffer cache (idempotent).
 * @return (void)
 */
static void init_buffer_cache(void) {
    if (g_buffer_cache.initialized)
        return;

    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        g_buffer_cache.buckets[i].free_list   = NULL;
        g_buffer_cache.buckets[i].count       = 0;
        g_buffer_cache.buckets[i].bucket_size = (size_t)1 << (i + BUFFER_CACHE_MIN_BUCKET);
    }
    g_buffer_cache.initialized = true;
}

/**
 * Allocate a scratch buffer, reusing a cached same-bucket buffer when available.
 * @param size (size_t)
 * @return (void*)
 */
void* cml_buffer_cache_alloc(size_t size) {
    if (size == 0)
        return NULL;

    init_buffer_cache();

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

        void* data = cached->data;
        g_buffer_cache.cache_hits++;
        g_buffer_cache.bytes_cached -= bucket->bucket_size;
        pthread_mutex_unlock(&g_exec_alloc_lock);

        cml_free(cached);
        return data;
    }

    g_buffer_cache.cache_misses++;
    size_t alloc_size = bucket->bucket_size;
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

    init_buffer_cache();

    int bucket_idx = get_bucket_index(size);
    if (bucket_idx < 0) {
        exec_pool_free(ptr, size);
        return;
    }

    CachedBuffer* cached = (CachedBuffer*)cml_malloc(sizeof(CachedBuffer));
    if (!cached) {
        exec_pool_free(ptr, size);
        return;
    }

    pthread_mutex_lock(&g_exec_alloc_lock);
    BufferBucket* bucket = &g_buffer_cache.buckets[bucket_idx];

    if (bucket->count >= BUFFER_CACHE_MAX_PER_BUCKET) {
        pthread_mutex_unlock(&g_exec_alloc_lock);
        cml_free(cached);
        exec_pool_free(ptr, bucket->bucket_size);
        return;
    }

    cached->data      = ptr;
    cached->next      = bucket->free_list;
    bucket->free_list = cached;
    bucket->count++;
    g_buffer_cache.bytes_cached += bucket->bucket_size;
    pthread_mutex_unlock(&g_exec_alloc_lock);
}

/**
 * Release all cached buffers back to the pool; the TLSF pool itself is kept alive.
 * @return (void)
 */
void cml_cleanup_buffer_cache(void) {
    if (!g_buffer_cache.initialized)
        return;

    CachedBuffer* lists[BUFFER_CACHE_NUM_BUCKETS];
    size_t sizes[BUFFER_CACHE_NUM_BUCKETS];
    pthread_mutex_lock(&g_exec_alloc_lock);
    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        BufferBucket* bucket = &g_buffer_cache.buckets[i];
        lists[i]             = bucket->free_list;
        sizes[i]             = bucket->bucket_size;
        bucket->free_list    = NULL;
        bucket->count        = 0;
    }
    g_buffer_cache.bytes_cached = 0;
    g_buffer_cache.initialized  = false;
    pthread_mutex_unlock(&g_exec_alloc_lock);

    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        CachedBuffer* current = lists[i];
        while (current) {
            CachedBuffer* next = current->next;
            exec_pool_free(current->data, sizes[i]);
            cml_free(current);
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
    if (!g_buffer_cache.initialized) {
        pthread_mutex_unlock(&g_exec_alloc_lock);
        printf("Buffer Cache Stats:\n  (Not initialized)\n");
        return;
    }

    size_t total_cached = 0;
    int total_buffers   = 0;
    for (int i = 0; i < BUFFER_CACHE_NUM_BUCKETS; i++) {
        if (g_buffer_cache.buckets[i].count > 0) {
            total_buffers += g_buffer_cache.buckets[i].count;
            total_cached +=
                (size_t)g_buffer_cache.buckets[i].count * g_buffer_cache.buckets[i].bucket_size;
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
 * Weight transform: U = G * g * G^T for 3x3 filter
 * G = [1,0,0; 0.5,0.5,0.5; 0.5,-0.5,0.5; 0,0,1]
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

/**
 * Winograd F(2,3) conv2d using add/sub-only transforms and batched GEMM at each of the 16 points.
 * @param blas (CMLBlasContext*)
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
static int winograd_conv2d_blas(CMLBlasContext* blas, const float* input, const float* weight,
                                const float* bias, float* output, int batch, int in_channels,
                                int out_channels, int H, int W, int pad_h, int pad_w, int groups) {
    const int ks = 3, ot = 2;
    int out_h = H + 2 * pad_h - ks + 1;
    int out_w = W + 2 * pad_w - ks + 1;
    if (out_h <= 0 || out_w <= 0)
        return -1;

    int tiles_h     = (out_h + ot - 1) / ot;
    int tiles_w     = (out_w + ot - 1) / ot;
    int total_tiles = batch * tiles_h * tiles_w;

    int ic_pg = in_channels / groups;
    int oc_pg = out_channels / groups;

    size_t U_sz  = (size_t)16 * oc_pg * ic_pg;
    size_t V_sz  = (size_t)16 * ic_pg * total_tiles;
    size_t M_sz  = (size_t)16 * oc_pg * total_tiles;
    float* U_buf = (float*)cml_malloc(U_sz * sizeof(float));
    float* V_buf = (float*)cml_malloc(V_sz * sizeof(float));
    float* M_buf = (float*)cml_malloc(M_sz * sizeof(float));
    if (!U_buf || !V_buf || !M_buf) {
        cml_free(U_buf);
        cml_free(V_buf);
        cml_free(M_buf);
        return -1;
    }

    memset(output, 0, (size_t)batch * out_channels * out_h * out_w * sizeof(float));

    for (int g = 0; g < groups; g++) {
        int ic_start = g * ic_pg;
        int oc_start = g * oc_pg;

        for (int oc = 0; oc < oc_pg; oc++) {
            for (int ic = 0; ic < ic_pg; ic++) {
                const float* w = weight + ((size_t)(oc_start + oc) * ic_pg + ic) * 9;
                float U[16];
                wino_f23_weight_transform(w, U);
                for (int p = 0; p < 16; p++)
                    U_buf[p * oc_pg * ic_pg + oc * ic_pg + ic] = U[p];
            }
        }

        for (int b = 0; b < batch; b++) {
            for (int th = 0; th < tiles_h; th++) {
                for (int tw = 0; tw < tiles_w; tw++) {
                    int tile_idx = b * tiles_h * tiles_w + th * tiles_w + tw;
                    int trow = th * ot, tcol = tw * ot;

                    for (int ic = 0; ic < ic_pg; ic++) {
                        const float* in_ch =
                            input + ((size_t)b * in_channels + ic_start + ic) * H * W;
                        float d[16];
                        for (int i = 0; i < 4; i++) {
                            int r = trow + i - pad_h;
                            for (int j = 0; j < 4; j++) {
                                int c = tcol + j - pad_w;
                                d[i * 4 + j] =
                                    (r >= 0 && r < H && c >= 0 && c < W) ? in_ch[r * W + c] : 0.0f;
                            }
                        }
                        float V[16];
                        wino_f23_input_transform(d, V);
                        for (int p = 0; p < 16; p++)
                            V_buf[p * ic_pg * total_tiles + ic * total_tiles + tile_idx] = V[p];
                    }
                }
            }
        }

        if (ic_pg >= 8) {
            for (int p = 0; p < 16; p++) {
                float* Up = U_buf + (size_t)p * oc_pg * ic_pg;
                float* Vp = V_buf + (size_t)p * ic_pg * total_tiles;
                float* Mp = M_buf + (size_t)p * oc_pg * total_tiles;
                cml_blas_sgemm(blas, Up, Vp, Mp, oc_pg, total_tiles, ic_pg, 1.0f, 0.0f);
            }
        } else {
            for (int p = 0; p < 16; p++) {
                const float* Up = U_buf + (size_t)p * oc_pg * ic_pg;
                const float* Vp = V_buf + (size_t)p * ic_pg * total_tiles;
                float* Mp       = M_buf + (size_t)p * oc_pg * total_tiles;
                for (int oc = 0; oc < oc_pg; oc++) {
                    const float* u_row = Up + oc * ic_pg;
                    float* m_row       = Mp + oc * total_tiles;
                    memset(m_row, 0, total_tiles * sizeof(float));
                    for (int ic = 0; ic < ic_pg; ic++) {
                        float u_val        = u_row[ic];
                        const float* v_row = Vp + ic * total_tiles;
                        for (int t = 0; t < total_tiles; t++)
                            m_row[t] += u_val * v_row[t];
                    }
                }
            }
        }

        for (int b = 0; b < batch; b++) {
            for (int th = 0; th < tiles_h; th++) {
                for (int tw = 0; tw < tiles_w; tw++) {
                    int tile_idx = b * tiles_h * tiles_w + th * tiles_w + tw;
                    int out_row = th * ot, out_col = tw * ot;

                    for (int oc = 0; oc < oc_pg; oc++) {
                        float Mtile[16];
                        for (int p = 0; p < 16; p++)
                            Mtile[p] = M_buf[p * oc_pg * total_tiles + oc * total_tiles + tile_idx];

                        float Y[4];
                        wino_f23_output_transform(Mtile, Y);

                        float* out_plane =
                            output + ((size_t)b * out_channels + oc_start + oc) * out_h * out_w;
                        for (int i = 0; i < 2 && out_row + i < out_h; i++)
                            for (int j = 0; j < 2 && out_col + j < out_w; j++)
                                out_plane[(out_row + i) * out_w + (out_col + j)] += Y[i * 2 + j];
                    }
                }
            }
        }

        if (bias) {
            for (int b = 0; b < batch; b++)
                for (int oc = 0; oc < oc_pg; oc++) {
                    float bv = bias[oc_start + oc];
                    float* out_plane =
                        output + ((size_t)b * out_channels + oc_start + oc) * out_h * out_w;
                    for (int i = 0; i < out_h * out_w; i++)
                        out_plane[i] += bv;
                }
        }
    }

    cml_free(U_buf);
    cml_free(V_buf);
    cml_free(M_buf);
    return 0;
}

/**
 * Map an output flat index to the matching input flat index under numpy broadcasting.
 * @param inp (Tensor*)
 * @param out_t (Tensor*)
 * @param flat_i (size_t)
 * @return (size_t)
 */
static inline size_t _broadcast_idx(Tensor* inp, Tensor* out_t, size_t flat_i) {
    if (inp->numel == 1)
        return 0;
    if (inp->numel == out_t->numel)
        return flat_i;

    size_t idx       = 0;
    size_t remaining = flat_i;
    size_t in_stride = 1;
    int ndim         = out_t->ndim;
    int inp_ndim     = inp->ndim;
    for (int d = ndim - 1; d >= 0; d--) {
        size_t extent = (size_t)out_t->shape[d];
        size_t coord  = extent ? remaining % extent : 0;
        remaining     = extent ? remaining / extent : 0;
        int inp_d     = d - (ndim - inp_ndim);
        if (inp_d >= 0 && inp_d < inp_ndim) {
            if (inp->shape[inp_d] > 1)
                idx += coord * in_stride;
            in_stride *= (size_t)inp->shape[inp_d];
        }
    }
    return idx;
}

typedef struct {
    size_t src;
    size_t coord[8];
    size_t stride[8];
    const int* shape;
    int ndim;
} BcastIter;

/**
 * Start an odometer over `out_t`'s elements yielding `inp`'s numpy-broadcast source index; false
 * for ranks above 8.
 * @param it (BcastIter*)
 * @param inp (Tensor*)
 * @param out_t (Tensor*)
 * @return (bool)
 */
static bool bcast_iter_init(BcastIter* it, Tensor* inp, Tensor* out_t) {
    int ndim = out_t->ndim, inp_ndim = inp->ndim;
    if (ndim > 8 || inp_ndim > 8 || inp_ndim > ndim)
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

/**
 * Materialize a numpy broadcast of `in` into contiguous `out` using precomputed strides and an
 * odometer.
 * @param out (float*)
 * @param in (const float*)
 * @param inp (Tensor*)
 * @param out_t (Tensor*)
 * @return (void)
 */
static void fast_broadcast_f32(float* out, const float* in, Tensor* inp, Tensor* out_t) {
    size_t n = out_t->numel;
    if (n == 0)
        return;
    if (inp->numel == 1) {
        float v = in[0];
        for (size_t i = 0; i < n; i++)
            out[i] = v;
        return;
    }
    if (inp->numel == n) {
        memcpy(out, in, n * sizeof(float));
        return;
    }

    int ndim     = out_t->ndim;
    int inp_ndim = inp->ndim;
    if (ndim <= 0 || ndim > 8 || inp_ndim > 8) {
        for (size_t i = 0; i < n; i++)
            out[i] = in[_broadcast_idx(inp, out_t, i)];
        return;
    }

    size_t inp_strides[8];
    if (inp_ndim > 0) {
        inp_strides[inp_ndim - 1] = 1;
        for (int d = inp_ndim - 2; d >= 0; d--)
            inp_strides[d] = inp_strides[d + 1] * (size_t)inp->shape[d + 1];
    }

    size_t src_stride[8];
    for (int d = 0; d < ndim; d++) {
        int inp_d = d - (ndim - inp_ndim);
        src_stride[d] =
            (inp_d >= 0 && inp_d < inp_ndim && inp->shape[inp_d] > 1) ? inp_strides[inp_d] : 0;
    }

    size_t block   = 1;
    int block_dims = 0;
    size_t expect  = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        if (src_stride[d] != expect)
            break;
        block *= (size_t)out_t->shape[d];
        expect *= (size_t)out_t->shape[d];
        block_dims++;
    }

    int outer = ndim - block_dims;
    if (outer == 0) {
        memcpy(out, in, n * sizeof(float));
        return;
    }

    size_t coord[8] = {0};
    size_t src      = 0;
    for (size_t off = 0; off < n; off += block) {
        if (block == 1)
            out[off] = in[src];
        else
            memcpy(out + off, in + src, block * sizeof(float));
        for (int d = outer - 1; d >= 0; d--) {
            coord[d]++;
            src += src_stride[d];
            if (coord[d] < (size_t)out_t->shape[d])
                break;
            src -= src_stride[d] * (size_t)out_t->shape[d];
            coord[d] = 0;
        }
    }
}

/**
 * Classify a binary op's broadcast: 1 = b repeats per row, 3 = a repeats per row, 2 = 2-D [R,C]
 * op [R,1], 0 = generic.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param out (Tensor*)
 * @param rows (size_t*)
 * @param cols (size_t*)
 * @return (int)
 */
static inline int _detect_broadcast_2d(Tensor* a, Tensor* b, Tensor* out, size_t* rows,
                                       size_t* cols) {
    if (out->ndim < 1 || out->numel == 0 || !out->is_contiguous)
        return 0;
    Tensor* full  = a->numel == out->numel ? a : b->numel == out->numel ? b : NULL;
    Tensor* small = full == a ? b : a;
    if (!full || small->numel == out->numel || !full->is_contiguous)
        return 0;
    size_t c = small->is_contiguous
                   ? tensor_trailing_bcast_numel(small->shape, small->ndim, out->shape, out->ndim)
                   : 0;
    if (c && c == small->numel) {
        *cols = c;
        *rows = out->numel / c;
        return small == b ? 1 : 3;
    }
    if (out->ndim == 2 && small == b && b->ndim == 2 && b->shape[0] == out->shape[0] &&
        b->shape[1] == 1 && b->is_contiguous) {
        *rows = (size_t)out->shape[0];
        *cols = (size_t)out->shape[1];
        return 2;
    }
    return 0;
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
 * True for element-wise binary arithmetic and comparison UOps.
 * @param t (UOpType)
 * @return (int)
 */
static int is_elementwise_binary(UOpType t) {
    return t == UOP_ADD || t == UOP_SUB || t == UOP_MUL || t == UOP_DIV || t == UOP_MAX ||
           t == UOP_CMPLT || t == UOP_CMPGT || t == UOP_CMPLE || t == UOP_CMPGE || t == UOP_CMPEQ ||
           t == UOP_CMPNE;
}

#define CML_BCAST_BINARY(CTYPE, EXPR)                                                              \
    do {                                                                                           \
        const CTYPE* A = (const CTYPE*)in1;                                                        \
        const CTYPE* B = (const CTYPE*)in2;                                                        \
        CTYPE* O       = (CTYPE*)out;                                                              \
        for (size_t i = 0; i < n; i++) {                                                           \
            size_t i1 = bmap1 ? bmap1[i] : i;                                                      \
            size_t i2 = bmap2 ? bmap2[i] : i;                                                      \
            CTYPE x = A[i1], y = B[i2];                                                            \
            O[i] = (EXPR);                                                                         \
        }                                                                                          \
    } while (0)

#define CML_CMP_CASES(CTYPE)                                                                       \
    case UOP_CMPLT:                                                                                \
        CML_BCAST_BINARY(CTYPE, (CTYPE)(x < y));                                                   \
        return 0;                                                                                  \
    case UOP_CMPGT:                                                                                \
        CML_BCAST_BINARY(CTYPE, (CTYPE)(x > y));                                                   \
        return 0;                                                                                  \
    case UOP_CMPLE:                                                                                \
        CML_BCAST_BINARY(CTYPE, (CTYPE)(x <= y));                                                  \
        return 0;                                                                                  \
    case UOP_CMPGE:                                                                                \
        CML_BCAST_BINARY(CTYPE, (CTYPE)(x >= y));                                                  \
        return 0;                                                                                  \
    case UOP_CMPEQ:                                                                                \
        CML_BCAST_BINARY(CTYPE, (CTYPE)(x == y));                                                  \
        return 0;                                                                                  \
    case UOP_CMPNE:                                                                                \
        CML_BCAST_BINARY(CTYPE, (CTYPE)(x != y));                                                  \
        return 0;

#define CML_BINARY_FLOAT(CTYPE)                                                                    \
    switch (type) {                                                                                \
    case UOP_ADD:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x + y);                                                            \
        return 0;                                                                                  \
    case UOP_SUB:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x - y);                                                            \
        return 0;                                                                                  \
    case UOP_MUL:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x * y);                                                            \
        return 0;                                                                                  \
    case UOP_DIV:                                                                                  \
        CML_BCAST_BINARY(CTYPE, x / y);                                                            \
        return 0;                                                                                  \
    case UOP_MAX:                                                                                  \
        CML_BCAST_BINARY(CTYPE, ((x != x) || (y != y)) ? (x + y) : (x > y ? x : y));               \
        return 0;                                                                                  \
        CML_CMP_CASES(CTYPE)                                                                       \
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
        CML_CMP_CASES(CTYPE)                                                                       \
    default:                                                                                       \
        return -1;                                                                                 \
    }

/**
 * Build a shape-aware broadcast index map for one operand, or NULL when it is already
 * output-shaped.
 * @param in (Tensor*)
 * @param out (Tensor*)
 * @return (size_t*)
 */
static size_t* build_bcast_map(Tensor* in, Tensor* out) {
    if (!in || !out || in->numel == out->numel)
        return NULL;
    size_t* m = (size_t*)cml_malloc(out->numel * sizeof(size_t));
    if (!m)
        return NULL;
    BcastIter it;
    if (bcast_iter_init(&it, in, out)) {
        for (size_t i = 0; i < out->numel; i++)
            m[i] = bcast_iter_next(&it);
    } else {
        for (size_t i = 0; i < out->numel; i++)
            m[i] = _broadcast_idx(in, out, i);
    }
    return m;
}

/**
 * Dtype-generic element-wise binary kernel with per-operand broadcast maps; 0, -1 on bad dtype.
 * @param type (UOpType)
 * @param in1 (const void*)
 * @param in1_n (size_t)
 * @param in2 (const void*)
 * @param in2_n (size_t)
 * @param out (void*)
 * @param n (size_t)
 * @param dt (DType)
 * @param bmap1 (const size_t*)
 * @param bmap2 (const size_t*)
 * @return (int)
 */
static int cpu_binary_generic(UOpType type, const void* in1, size_t in1_n, const void* in2,
                              size_t in2_n, void* out, size_t n, DType dt, const size_t* bmap1,
                              const size_t* bmap2) {
    (void)in1_n;
    (void)in2_n;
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
    default:
        return -1;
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
            size_t ii = (in_n == n) ? i : (in_n <= 1 ? 0 : i % in_n);                              \
            CTYPE x   = A[ii];                                                                     \
            O[i]      = (EXPR);                                                                    \
        }                                                                                          \
    } while (0)

#define CML_UNARY_INT(CTYPE)                                                                       \
    switch (type) {                                                                                \
    case UOP_NEG:                                                                                  \
        CML_UNARY_MAP(CTYPE, (CTYPE)(0 - (uint64_t)x));                                            \
        return 0;                                                                                  \
    case UOP_ABS:                                                                                  \
        CML_UNARY_MAP(CTYPE, x < 0 ? (CTYPE)(0 - (uint64_t)x) : x);                                \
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
 * @param in_n (size_t)
 * @param out (void*)
 * @param n (size_t)
 * @param dt (DType)
 * @return (int)
 */
static int cpu_unary_generic(UOpType type, const void* in, size_t in_n, void* out, size_t n,
                             DType dt) {
    if (dt == DTYPE_FLOAT32) {
        switch (type) {
        case UOP_NEG:
            CML_UNARY_MAP(float, -x);
            return 0;
        case UOP_ABS:
            CML_UNARY_MAP(float, fabsf(x));
            return 0;
        case UOP_SQUARE:
            CML_UNARY_MAP(float, x* x);
            return 0;
        case UOP_EXP:
            CML_UNARY_MAP(float, expf(x));
            return 0;
        case UOP_LOG:
            CML_UNARY_MAP(float, logf(x));
            return 0;
        case UOP_SQRT:
            CML_UNARY_MAP(float, sqrtf(x));
            return 0;
        case UOP_RSQRT:
            CML_UNARY_MAP(float, 1.0f / sqrtf(x));
            return 0;
        case UOP_RECIP:
            CML_UNARY_MAP(float, 1.0f / x);
            return 0;
        case UOP_SIN:
            CML_UNARY_MAP(float, sinf(x));
            return 0;
        case UOP_COS:
            CML_UNARY_MAP(float, cosf(x));
            return 0;
        case UOP_TANH:
            CML_UNARY_MAP(float, tanhf(x));
            return 0;
        case UOP_SIGMOID:
            CML_UNARY_MAP(float, 1.0f / (1.0f + expf(-x)));
            return 0;
        default:
            return -1;
        }
    }
    if (dt == DTYPE_FLOAT64) {
        switch (type) {
        case UOP_NEG:
            CML_UNARY_MAP(double, -x);
            return 0;
        case UOP_ABS:
            CML_UNARY_MAP(double, fabs(x));
            return 0;
        case UOP_SQUARE:
            CML_UNARY_MAP(double, x* x);
            return 0;
        case UOP_EXP:
            CML_UNARY_MAP(double, exp(x));
            return 0;
        case UOP_LOG:
            CML_UNARY_MAP(double, log(x));
            return 0;
        case UOP_SQRT:
            CML_UNARY_MAP(double, sqrt(x));
            return 0;
        case UOP_RSQRT:
            CML_UNARY_MAP(double, 1.0 / sqrt(x));
            return 0;
        case UOP_RECIP:
            CML_UNARY_MAP(double, 1.0 / x);
            return 0;
        case UOP_SIN:
            CML_UNARY_MAP(double, sin(x));
            return 0;
        case UOP_COS:
            CML_UNARY_MAP(double, cos(x));
            return 0;
        case UOP_TANH:
            CML_UNARY_MAP(double, tanh(x));
            return 0;
        case UOP_SIGMOID:
            CML_UNARY_MAP(double, 1.0 / (1.0 + exp(-x)));
            return 0;
        default:
            return -1;
        }
    }
    switch (dt) {
    case DTYPE_INT64:
        CML_UNARY_INT(int64_t);
    case DTYPE_INT32:
        CML_UNARY_INT(int32_t);
    case DTYPE_INT16:
        CML_UNARY_INT(int16_t);
    case DTYPE_INT8:
        CML_UNARY_INT(int8_t);
    default:
        return -1;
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

/**
 * Pairwise sum (or mean) of `count` floats at `start` with stride `inner`, accumulated in the
 * input's own float type.
 * @param in (const void*)
 * @param dt (DType)
 * @param start (size_t)
 * @param count (size_t)
 * @param inner (size_t)
 * @param mean (bool)
 * @return (double)
 */
static double reduce_fsum_at(const void* in, DType dt, size_t start, size_t count, size_t inner,
                             bool mean) {
    if (dt == DTYPE_FLOAT32) {
        float s = simd_sum_float_strided((const float*)in + start, count, inner);
        return mean ? (double)(s / (float)count) : (double)s;
    }
    double s = simd_sum_double_strided((const double*)in + start, count, inner);
    return mean ? s / (double)count : s;
}

/**
 * Exact 64-bit integer sum of `count` elements at `start` with stride `inner`.
 * @param in (const void*)
 * @param dt (DType)
 * @param start (size_t)
 * @param count (size_t)
 * @param inner (size_t)
 * @return (int64_t)
 */
static int64_t reduce_isum_at(const void* in, DType dt, size_t start, size_t count, size_t inner) {
    int64_t s = 0;
    for (size_t r = 0; r < count; r++) {
        size_t k = start + r * inner;
        switch (dt) {
        case DTYPE_INT64:
            s += ((const int64_t*)in)[k];
            break;
        case DTYPE_INT32:
            s += ((const int32_t*)in)[k];
            break;
        case DTYPE_INT16:
            s += ((const int16_t*)in)[k];
            break;
        case DTYPE_INT8:
            s += ((const int8_t*)in)[k];
            break;
        default:
            s += ((const uint8_t*)in)[k];
            break;
        }
    }
    return s;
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
    int op;
    if (type == UOP_SUM)
        op = 0;
    else if (type == UOP_MEAN)
        op = 1;
    else if (type == UOP_MAX_REDUCE)
        op = 2;
    else if (type == UOP_MIN_REDUCE)
        op = 3;
    else
        return -1;

    size_t outer = 1, inner = 1, count = inp->numel;
    ReduceParams* rp = (ReduceParams*)node->params;
    if (rp && rp->num_dims == 1 && inp->ndim >= 1) {
        int rdim = rp->dims[0];
        if (rdim < 0)
            rdim += inp->ndim;
        if (rdim >= 0 && rdim < inp->ndim) {
            count = (size_t)inp->shape[rdim];
            inner = 1;
            for (int d = rdim + 1; d < inp->ndim; d++)
                inner *= (size_t)inp->shape[d];
            outer = 1;
            for (int d = 0; d < rdim; d++)
                outer *= (size_t)inp->shape[d];
        }
    }
    size_t nout = outer * inner;
    if (count == 0)
        return -1;

#define CML_REDUCE_T(CTYPE)                                                                        \
    do {                                                                                           \
        const CTYPE* A = (const CTYPE*)in;                                                         \
        CTYPE* O       = (CTYPE*)outp;                                                             \
        for (size_t p = 0; p < nout; p++) {                                                        \
            size_t start = (p / inner) * count * inner + (p % inner);                              \
            if (op == 2) {                                                                         \
                CTYPE m = A[start];                                                                \
                for (size_t r = 1; r < count; r++) {                                               \
                    CTYPE v = A[start + r * inner];                                                \
                    if (v != v || v > m)                                                           \
                        m = v;                                                                     \
                }                                                                                  \
                O[p] = m;                                                                          \
            } else if (op == 3) {                                                                  \
                CTYPE m = A[start];                                                                \
                for (size_t r = 1; r < count; r++) {                                               \
                    CTYPE v = A[start + r * inner];                                                \
                    if (v != v || v < m)                                                           \
                        m = v;                                                                     \
                }                                                                                  \
                O[p] = m;                                                                          \
            } else {                                                                               \
                if (dt == DTYPE_FLOAT32 || dt == DTYPE_FLOAT64) {                                  \
                    O[p] = (CTYPE)reduce_fsum_at(A, dt, start, count, inner, op == 1);             \
                } else {                                                                           \
                    int64_t is = reduce_isum_at(A, dt, start, count, inner);                       \
                    O[p]       = op == 1 ? (CTYPE)((double)is / (double)count) : (CTYPE)is;        \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
    } while (0)

    switch (dt) {
    case DTYPE_FLOAT32:
        CML_REDUCE_T(float);
        return 0;
    case DTYPE_FLOAT64:
        CML_REDUCE_T(double);
        return 0;
    case DTYPE_INT64:
        CML_REDUCE_T(int64_t);
        return 0;
    case DTYPE_INT32:
        CML_REDUCE_T(int32_t);
        return 0;
    case DTYPE_INT16:
        CML_REDUCE_T(int16_t);
        return 0;
    case DTYPE_INT8:
        CML_REDUCE_T(int8_t);
        return 0;
    case DTYPE_UINT8:
        CML_REDUCE_T(uint8_t);
        return 0;
    default:
        return -1;
    }
#undef CML_REDUCE_T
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
#define CML_MATMUL_T(CTYPE, ACC)                                                                   \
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
                        s += (ACC)ab[(size_t)m * K + k] * (ACC)bb[(size_t)k * N + n];              \
                    cb[(size_t)m * N + n] = (CTYPE)s;                                              \
                }                                                                                  \
        }                                                                                          \
    } while (0)

#define CML_MATMUL_HALF(STYPE, LOAD, STORE)                                                        \
    do {                                                                                           \
        const STYPE* a = (const STYPE*)A;                                                          \
        const STYPE* b = (const STYPE*)B;                                                          \
        STYPE* c       = (STYPE*)C;                                                                \
        for (int bt = 0; bt < batch; bt++) {                                                       \
            const STYPE* ab = a + (size_t)bt * a_stride;                                           \
            const STYPE* bb = b + (size_t)bt * b_stride;                                           \
            STYPE* cb       = c + (size_t)bt * (size_t)M * N;                                      \
            for (int m = 0; m < M; m++)                                                            \
                for (int n = 0; n < N; n++) {                                                      \
                    float s = 0;                                                                   \
                    for (int k = 0; k < K; k++)                                                    \
                        s += LOAD(ab[(size_t)m * K + k]) * LOAD(bb[(size_t)k * N + n]);            \
                    cb[(size_t)m * N + n] = STORE(s);                                              \
                }                                                                                  \
        }                                                                                          \
    } while (0)

    switch (dt) {
    case DTYPE_FLOAT32:
        CML_MATMUL_T(float, float);
        return 0;
    case DTYPE_FLOAT64:
        CML_MATMUL_T(double, double);
        return 0;
    case DTYPE_FLOAT16:
        CML_MATMUL_HALF(uint16_t, fp16_to_float, float_to_fp16);
        return 0;
    case DTYPE_BFLOAT16:
        CML_MATMUL_HALF(uint16_t, bf16_to_float, float_to_bf16);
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
#undef CML_MATMUL_HALF
}

/**
 * Reference direct conv2d for non-f32 dtypes, supporting groups, stride, padding, dilation and
 * optional bias.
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

#define CML_CONV_T(CTYPE, ACC)                                                                     \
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
                        ACC acc = B ? (ACC)B[oc] : (ACC)0;                                         \
                        for (int ci = 0; ci < icg; ci++) {                                         \
                            int ic = g * icg + ci;                                                 \
                            for (int r = 0; r < kh; r++)                                           \
                                for (int s = 0; s < kw; s++) {                                     \
                                    int ih = oh * sh - ph + r * dh;                                \
                                    int iw = ow * sw - pw + s * dw;                                \
                                    if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)              \
                                        continue;                                                  \
                                    ACC iv = (ACC)                                                 \
                                        I[(((size_t)b * in_ch + ic) * in_h + ih) * in_w + iw];     \
                                    ACC wv = (ACC)W[(((size_t)oc * icg + ci) * kh + r) * kw + s];  \
                                    acc += iv * wv;                                                \
                                }                                                                  \
                        }                                                                          \
                        O[(((size_t)b * out_ch + oc) * out_h + oh) * out_w + ow] = (CTYPE)acc;     \
                    }                                                                              \
            }                                                                                      \
    } while (0)

#define CML_CONV_HALF(STYPE, LOAD, STORE)                                                          \
    do {                                                                                           \
        const STYPE* I = (const STYPE*)input_t->data;                                              \
        const STYPE* W = (const STYPE*)weight_t->data;                                             \
        const STYPE* B = (const STYPE*)bias;                                                       \
        STYPE* O       = (STYPE*)out->data;                                                        \
        for (int b = 0; b < batch; b++)                                                            \
            for (int oc = 0; oc < out_ch; oc++) {                                                  \
                int g = oc / ocg;                                                                  \
                for (int oh = 0; oh < out_h; oh++)                                                 \
                    for (int ow = 0; ow < out_w; ow++) {                                           \
                        float acc = B ? LOAD(B[oc]) : 0.0f;                                        \
                        for (int ci = 0; ci < icg; ci++) {                                         \
                            int ic = g * icg + ci;                                                 \
                            for (int r = 0; r < kh; r++)                                           \
                                for (int s = 0; s < kw; s++) {                                     \
                                    int ih = oh * sh - ph + r * dh;                                \
                                    int iw = ow * sw - pw + s * dw;                                \
                                    if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w)              \
                                        continue;                                                  \
                                    float iv = (float)LOAD(                                        \
                                        I[(((size_t)b * in_ch + ic) * in_h + ih) * in_w + iw]);    \
                                    float wv = (float)LOAD(                                        \
                                        W[(((size_t)oc * icg + ci) * kh + r) * kw + s]);           \
                                    acc += iv * wv;                                                \
                                }                                                                  \
                        }                                                                          \
                        O[(((size_t)b * out_ch + oc) * out_h + oh) * out_w + ow] = STORE(acc);     \
                    }                                                                              \
            }                                                                                      \
    } while (0)

    switch (dt) {
    case DTYPE_FLOAT64:
        CML_CONV_T(double, double);
        return 0;
    case DTYPE_FLOAT16:
        CML_CONV_HALF(uint16_t, fp16_to_float, float_to_fp16);
        return 0;
    case DTYPE_BFLOAT16:
        CML_CONV_HALF(uint16_t, bf16_to_float, float_to_bf16);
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
#undef CML_CONV_HALF
}

#define FE_BLK 512

/**
 * Resolve a fused operand ref to a contiguous block of `bs` floats: prior step row, external input,
 * or splat.
 * @param ref (int)
 * @param ind (const float* const*)
 * @param innum (const size_t*)
 * @param tmp (const float*)
 * @param i0 (size_t)
 * @param bs (int)
 * @param splat (float*)
 * @param in_index (int64_t* const*)
 * @return (const float*)
 */
static inline const float* fused_operand_block(int ref, const float* const* ind,
                                               const size_t* innum, const float* tmp, size_t i0,
                                               int bs, float* splat, int64_t* const* in_index) {
    if (ref == FUSED_UNUSED_REF)
        return NULL;
    if (ref < 0)
        return tmp + (size_t)(-ref - 1) * FE_BLK;
    if (in_index && in_index[ref]) {
        const float* b     = ind[ref];
        const int64_t* idx = in_index[ref];
        if (!b) {
            for (int j = 0; j < bs; j++)
                splat[j] = 0.0f;
            return splat;
        }
        for (int j = 0; j < bs; j++)
            splat[j] = b[idx[i0 + (size_t)j]];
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

/**
 * Evaluate one primitive elementwise op over a block. Operand block pointers
 * pa/pb/pc are broadcast-resolved (or NULL if unused). Tight per-op loops.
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
    case UOP_ADD:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] != pa[j] ? pa[j] + pa[j] : pa[j] + pb[j];
        break;
    case UOP_SUB:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] != pa[j] ? pa[j] + pa[j] : pa[j] - pb[j];
        break;
    case UOP_MUL:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] != pa[j] ? pa[j] + pa[j] : pa[j] * pb[j];
        break;
    case UOP_DIV:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] != pa[j] ? pa[j] + pa[j] : pa[j] / pb[j];
        break;
    case UOP_MAX:
        for (int j = 0; j < bs; j++) {
            float a = pa[j], b = pb[j];
            dst[j] = a != a ? a + a : b != b ? b + b : (a > b ? a : b);
        }
        break;
    case UOP_MINIMUM:
        for (int j = 0; j < bs; j++) {
            float a = pa[j], b = pb[j];
            dst[j] = a != a ? a + a : b != b ? b + b : (a < b ? a : b);
        }
        break;
    case UOP_POW:
        for (int j = 0; j < bs; j++)
            dst[j] = powf(pa[j], pb[j]);
        break;
    case UOP_NEG:
        for (int j = 0; j < bs; j++)
            dst[j] = -pa[j];
        break;
    case UOP_RECIP:
        for (int j = 0; j < bs; j++)
            dst[j] = 1.0f / pa[j];
        break;
    case UOP_EXP:
        for (int j = 0; j < bs; j++)
            dst[j] = expf(pa[j]);
        break;
    case UOP_LOG:
        for (int j = 0; j < bs; j++)
            dst[j] = logf(pa[j]);
        break;
    case UOP_SQRT:
        for (int j = 0; j < bs; j++)
            dst[j] = sqrtf(pa[j]);
        break;
    case UOP_SIN:
        for (int j = 0; j < bs; j++)
            dst[j] = sinf(pa[j]);
        break;
    case UOP_COS:
        for (int j = 0; j < bs; j++)
            dst[j] = cosf(pa[j]);
        break;
    case UOP_ABS:
        for (int j = 0; j < bs; j++)
            dst[j] = fabsf(pa[j]);
        break;
    case UOP_RELU:
        for (int j = 0; j < bs; j++) {
            float a = pa[j];
            dst[j]  = a < 0.0f ? 0.0f : a;
        }
        break;
    case UOP_CMPLT:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] < pb[j] ? 1.0f : 0.0f;
        break;
    case UOP_CMPLE:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] <= pb[j] ? 1.0f : 0.0f;
        break;
    case UOP_CMPGT:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] > pb[j] ? 1.0f : 0.0f;
        break;
    case UOP_CMPGE:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] >= pb[j] ? 1.0f : 0.0f;
        break;
    case UOP_CMPEQ:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] == pb[j] ? 1.0f : 0.0f;
        break;
    case UOP_CMPNE:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] != pb[j] ? 1.0f : 0.0f;
        break;
    case UOP_WHERE:
        for (int j = 0; j < bs; j++)
            dst[j] = pa[j] != 0.0f ? pb[j] : pc[j];
        break;
    case UOP_FILL:
        for (int j = 0; j < bs; j++)
            dst[j] = k;
        break;
    default:
        break;
    }
}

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
        ind[k]     = it ? (const float*)it->data : NULL;
        innum[k]   = it ? it->numel : 0;
    }
    return ne;
}

/**
 * Check every movement index map of a fused program stays inside its source buffer.
 * @param fp (const FusedElementwiseParams*)
 * @param ni (int)
 * @param innum (const size_t*)
 * @param total (size_t)
 * @return (bool)
 */
static bool fused_index_maps_valid(const FusedElementwiseParams* fp, int ni, const size_t* innum,
                                   size_t total) {
    for (int k = 0; fp->in_index && k < ni; k++) {
        if (k >= fp->num_in || !fp->in_index[k])
            continue;
        for (size_t i = 0; i < total; i++)
            if (fp->in_index[k][i] < 0 || (uint64_t)fp->in_index[k][i] >= innum[k])
                return false;
    }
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
                : fused_operand_block(fp->a[s], ind, innum, tmp, i0, bs, sa, fp->in_index);
        const float* pb =
            fp->b[s] == MATMUL_ACC_REF
                ? acc
                : fused_operand_block(fp->b[s], ind, innum, tmp, i0, bs, sb, fp->in_index);
        const float* pc =
            fp->c[s] == MATMUL_ACC_REF
                ? acc
                : fused_operand_block(fp->c[s], ind, innum, tmp, i0, bs, sc, fp->in_index);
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

/**
 * Apply a matmul epilogue (bias add and activation chain) in place over the GEMM output.
 * @param node (struct IRNode*)
 * @param out_data (float*)
 * @param total (size_t)
 * @return (int)
 */
static int cml_apply_matmul_epilogue(struct IRNode* node, float* out_data, size_t total) {
    const FusedElementwiseParams* fp = (const FusedElementwiseParams*)node->params;
    const float* ind[32];
    size_t innum[32];
    if (!out_data || fused_bind(node, fp, 2, true, ind, innum) < 0)
        return -1;
    float* tmp = (float*)cml_malloc((size_t)fp->num_steps * FE_BLK * sizeof(float));
    if (!tmp)
        return -1;
    fused_eval_range(fp, ind, innum, tmp, 0, total, out_data, true);
    cml_free(tmp);
    return 0;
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
        for (size_t c = 0; c < w; c++) {
            float mx = in[c];
            for (size_t r = 1; r < len; r++) {
                float v = in[r * stride + c];
                if (v != v || v > mx)
                    mx = v;
            }
            out[c] = mx;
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
        !fused_index_maps_valid(fp, ni, innum, total * len))
        return -1;
    size_t outer   = total / inner;
    size_t width   = inner < 64 ? inner : 64;
    size_t scratch = (size_t)fp->num_steps * FE_BLK;
    float* tmp     = (float*)cml_malloc((scratch + len * width) * sizeof(float));
    if (!tmp)
        return -1;
    float* slab = tmp + scratch;
    for (size_t o = 0; o < outer; o++) {
        for (size_t c0 = 0; c0 < inner; c0 += width) {
            size_t w = inner - c0 < width ? inner - c0 : width;
            if (inner == 1)
                fused_eval_range(fp, ind, innum, tmp, o * len, len, slab, false);
            else
                for (size_t r = 0; r < len; r++)
                    fused_eval_range(fp, ind, innum, tmp, (o * len + r) * inner + c0, w,
                                     slab + r * w, false);
            reduce_slab_f32(node->type, slab, len, w, w, out_data + o * inner + c0);
        }
    }
    cml_free(tmp);
    return 0;
}

typedef struct {
    const float* in;
    const float* w;
    const float* bias;
    float* out;
    int batch, in_channels, out_channels, in_h, in_w, out_h, out_w;
    int kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w;
} DirectConvData;

typedef enum {
    RAX_PROD,
    RAX_ANY,
    RAX_ALL,
    RAX_LOGSUMEXP,
    RAX_VAR,
    RAX_STD,
    RAX_MIN,
    RAX_ARGMAX,
    RAX_ARGMIN
} ReduceAxisKind;

/**
 * f32 single-axis (or whole-tensor) reduction over the (outer,count,inner) layout for `kind`.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param dim (int)
 * @param out (float*)
 * @param kind (ReduceAxisKind)
 * @return (void)
 */
static void reduce_axis_f32(const float* in, const Tensor* inp, int dim, float* out,
                            ReduceAxisKind kind) {
    size_t outer = 1, inner = 1, count;
    if (dim < 0 || dim >= inp->ndim) {
        count = inp->numel;
    } else {
        for (int i = 0; i < dim; i++)
            outer *= (size_t)inp->shape[i];
        for (int i = dim + 1; i < inp->ndim; i++)
            inner *= (size_t)inp->shape[i];
        count = (size_t)inp->shape[dim];
    }
    if (count == 0)
        return;

    for (size_t o = 0; o < outer; o++) {
        for (size_t m = 0; m < inner; m++) {
            size_t base = o * count * inner + m;
            double acc;
            switch (kind) {
            case RAX_PROD:
                acc = 1.0;
                for (size_t j = 0; j < count; j++)
                    acc *= in[base + j * inner];
                break;
            case RAX_ANY:
                acc = 0.0;
                for (size_t j = 0; j < count; j++)
                    if (in[base + j * inner] != 0.0f) {
                        acc = 1.0;
                        break;
                    }
                break;
            case RAX_ALL:
                acc = 1.0;
                for (size_t j = 0; j < count; j++)
                    if (in[base + j * inner] == 0.0f) {
                        acc = 0.0;
                        break;
                    }
                break;
            case RAX_ARGMAX:
            case RAX_ARGMIN: {
                double best = in[base];
                size_t bi   = 0;
                for (size_t j = 1; j < count; j++) {
                    double v   = in[base + j * inner];
                    int better = (kind == RAX_ARGMAX) ? (v > best) : (v < best);
                    if (better) {
                        best = v;
                        bi   = j;
                    }
                }
                acc = (double)bi;
                break;
            }
            case RAX_MIN: {
                double mn = in[base];
                for (size_t j = 1; j < count; j++) {
                    double v = in[base + j * inner];
                    if (v != v || v < mn)
                        mn = v;
                }
                acc = mn;
                break;
            }
            case RAX_LOGSUMEXP: {
                double mx = in[base];
                for (size_t j = 1; j < count; j++)
                    if (in[base + j * inner] > mx)
                        mx = in[base + j * inner];
                double sum = 0.0;
                for (size_t j = 0; j < count; j++)
                    sum += exp(in[base + j * inner] - mx);
                acc = isinf(mx) ? mx : mx + log(sum);
                break;
            }
            default: {
                double mean = 0.0;
                for (size_t j = 0; j < count; j++)
                    mean += in[base + j * inner];
                mean /= (double)count;
                double v = 0.0;
                for (size_t j = 0; j < count; j++) {
                    double d = in[base + j * inner] - mean;
                    v += d * d;
                }
                v /= (double)count;
                acc = (kind == RAX_STD) ? sqrt(v) : v;
                break;
            }
            }
            out[o * inner + m] = (float)acc;
        }
    }
}

typedef enum { CAX_SUM, CAX_PROD, CAX_MAX, CAX_MIN, CAX_LOGSUMEXP } CumAxisKind;

/**
 * f32 cumulative scan (cumsum/cumprod) along one axis.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param dim (int)
 * @param out (float*)
 * @param kind (CumAxisKind)
 * @return (void)
 */
static void cum_axis_f32(const float* in, const Tensor* inp, int dim, float* out,
                         CumAxisKind kind) {
    if (dim < 0)
        dim += inp->ndim;
    if (dim < 0 || dim >= inp->ndim)
        dim = inp->ndim - 1;
    size_t outer = 1, inner = 1, count = (size_t)inp->shape[dim];
    for (int i = 0; i < dim; i++)
        outer *= (size_t)inp->shape[i];
    for (int i = dim + 1; i < inp->ndim; i++)
        inner *= (size_t)inp->shape[i];

    for (size_t o = 0; o < outer; o++) {
        for (size_t m = 0; m < inner; m++) {
            size_t base = o * count * inner + m;
            double run  = (kind == CAX_PROD)        ? 1.0
                          : (kind == CAX_MAX)       ? -INFINITY
                          : (kind == CAX_MIN)       ? INFINITY
                          : (kind == CAX_LOGSUMEXP) ? -INFINITY
                                                    : 0.0;
            for (size_t j = 0; j < count; j++) {
                size_t idx = base + j * inner;
                double v   = in[idx];
                switch (kind) {
                case CAX_SUM:
                    run += v;
                    break;
                case CAX_PROD:
                    run *= v;
                    break;
                case CAX_MAX:
                    if (v != v || v > run)
                        run = v;
                    break;
                case CAX_MIN:
                    if (v != v || v < run)
                        run = v;
                    break;
                default: {
                    double mx = (run > v) ? run : v;
                    run       = (isinf(mx) && mx < 0) ? mx : mx + log(exp(run - mx) + exp(v - mx));
                    break;
                }
                }
                out[idx] = (float)run;
            }
        }
    }
}

/**
 * Stable per-axis sort over (outer, count, inner), producing sorted values or the permutation.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param dim (int)
 * @param descending (bool)
 * @param out (float*)
 * @param want_indices (bool)
 * @return (int)
 */
static int sort_axis_f32(const float* in, const Tensor* inp, int dim, bool descending, float* out,
                         bool want_indices) {
    if (dim < 0)
        dim += inp->ndim;
    if (dim < 0 || dim >= inp->ndim)
        return -1;
    size_t outer = 1, inner = 1, count = (size_t)inp->shape[dim];
    for (int i = 0; i < dim; i++)
        outer *= (size_t)inp->shape[i];
    for (int i = dim + 1; i < inp->ndim; i++)
        inner *= (size_t)inp->shape[i];
    if (count == 0)
        return 0;

    size_t* idx = (size_t*)cml_malloc(count * sizeof(size_t));
    if (!idx)
        return -1;

    for (size_t o = 0; o < outer; o++) {
        for (size_t m = 0; m < inner; m++) {
            size_t base = o * count * inner + m;
            for (size_t j = 0; j < count; j++)
                idx[j] = j;
            for (size_t x = 1; x < count; x++) {
                size_t cur = idx[x];
                float cv   = in[base + cur * inner];
                size_t y   = x;
                while (y > 0) {
                    float pv   = in[base + idx[y - 1] * inner];
                    int before = descending ? (cv > pv) : (cv < pv);
                    if (!before)
                        break;
                    idx[y] = idx[y - 1];
                    y--;
                }
                idx[y] = cur;
            }
            for (size_t j = 0; j < count; j++)
                out[base + j * inner] = want_indices ? (float)idx[j] : in[base + idx[j] * inner];
        }
    }
    cml_free(idx);
    return 0;
}

/**
 * Decompose a tensor into (outer, count, inner) lanes around `dim` for the movement kernels.
 * @param t (const Tensor*)
 * @param dim (int)
 * @param outer (size_t*)
 * @param count (size_t*)
 * @param inner (size_t*)
 * @return (void)
 */
static void movement_lanes(const Tensor* t, int dim, size_t* outer, size_t* count, size_t* inner) {
    size_t o = 1, n = 1;
    for (int i = 0; i < dim; i++)
        o *= (size_t)t->shape[i];
    for (int i = dim + 1; i < t->ndim; i++)
        n *= (size_t)t->shape[i];
    *outer = o;
    *count = (size_t)t->shape[dim];
    *inner = n;
}

/**
 * f32 circular shift of elements along one axis by `shift`.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param shift (int)
 * @param dim (int)
 * @param out (float*)
 * @return (void)
 */
static void roll_axis_f32(const float* in, const Tensor* inp, int shift, int dim, float* out) {
    if (dim < 0)
        dim += inp->ndim;
    if (dim < 0 || dim >= inp->ndim)
        return;
    size_t outer, count, inner;
    movement_lanes(inp, dim, &outer, &count, &inner);
    if (count == 0)
        return;
    size_t s = (size_t)(((shift % (int)count) + (int)count) % (int)count);
    for (size_t o = 0; o < outer; o++)
        for (size_t j = 0; j < count; j++)
            for (size_t m = 0; m < inner; m++)
                out[(o * count + (j + s) % count) * inner + m] = in[(o * count + j) * inner + m];
}

/**
 * f32 reversal of elements along one axis.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param dim (int)
 * @param out (float*)
 * @return (void)
 */
static void flip_axis_f32(const float* in, const Tensor* inp, int dim, float* out) {
    if (dim < 0)
        dim += inp->ndim;
    if (dim < 0 || dim >= inp->ndim)
        return;
    size_t outer, count, inner;
    movement_lanes(inp, dim, &outer, &count, &inner);
    if (count == 0)
        return;
    for (size_t o = 0; o < outer; o++)
        for (size_t j = 0; j < count; j++)
            for (size_t m = 0; m < inner; m++)
                out[(o * count + (count - 1 - j)) * inner + m] = in[(o * count + j) * inner + m];
}

/**
 * f32 repeat-interleave: each slice along `dim` is duplicated `reps` times.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param reps (int)
 * @param dim (int)
 * @param out (float*)
 * @return (void)
 */
static void repeat_interleave_axis_f32(const float* in, const Tensor* inp, int reps, int dim,
                                       float* out) {
    if (dim < 0)
        dim += inp->ndim;
    if (dim < 0 || dim >= inp->ndim || reps <= 0)
        return;
    size_t outer, count, inner;
    movement_lanes(inp, dim, &outer, &count, &inner);
    for (size_t o = 0; o < outer; o++)
        for (size_t j = 0; j < count; j++)
            for (int r = 0; r < reps; r++)
                for (size_t m = 0; m < inner; m++)
                    out[(((o * count + j) * (size_t)reps) + (size_t)r) * inner + m] =
                        in[(o * count + j) * inner + m];
}

/**
 * N-dimensional pad; pad_widths is [before0, after0, before1, after1, ...].
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param out_t (const Tensor*)
 * @param pad_widths (const int*)
 * @param mode (PadMode)
 * @param value (float)
 * @param out (float*)
 * @return (void)
 */
static void pad_nd_f32(const float* in, const Tensor* inp, const Tensor* out_t,
                       const int* pad_widths, PadMode mode, float value, float* out) {
    int nd = inp->ndim;
    if (nd <= 0 || nd > 8 || out_t->ndim != nd)
        return;
    size_t in_str[8], out_str[8];
    size_t acc = 1;
    for (int d = nd - 1; d >= 0; d--) {
        in_str[d] = acc;
        acc *= (size_t)inp->shape[d];
    }
    acc = 1;
    for (int d = out_t->ndim - 1; d >= 0; d--) {
        out_str[d] = acc;
        acc *= (size_t)out_t->shape[d];
    }

    for (size_t i = 0; i < out_t->numel; i++) {
        size_t rem = i, src = 0;
        int ok = 1;
        for (int d = 0; d < nd; d++) {
            int coord = (int)(rem / out_str[d]);
            rem %= out_str[d];
            int sc = coord - pad_widths[2 * d];
            int n  = inp->shape[d];
            if (sc < 0 || sc >= n) {
                if (mode == PAD_REFLECT) {
                    sc = (sc < 0) ? -sc : 2 * n - 2 - sc;
                    if (sc < 0)
                        sc = 0;
                    if (sc >= n)
                        sc = n - 1;
                } else if (mode == PAD_REPLICATE) {
                    sc = (sc < 0) ? 0 : n - 1;
                } else {
                    ok = 0;
                    break;
                }
            }
            src += (size_t)sc * in_str[d];
        }
        out[i] = ok ? in[src] : value;
    }
}

/**
 * Extract the diagonal over the (dim1, dim2) plane of a rank-N input into dim1's slot.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param out_t (const Tensor*)
 * @param offset (int)
 * @param dim1 (int)
 * @param dim2 (int)
 * @param out (float*)
 * @return (void)
 */
static void diagonal_nd_f32(const float* in, const Tensor* inp, const Tensor* out_t, int offset,
                            int dim1, int dim2, float* out) {
    int nd = inp->ndim;
    if (nd < 2 || nd > 8 || dim1 == dim2)
        return;
    if (dim1 < 0 || dim1 >= nd || dim2 < 0 || dim2 >= nd)
        return;

    size_t in_str[8];
    size_t acc = 1;
    for (int d = nd - 1; d >= 0; d--) {
        in_str[d] = acc;
        acc *= (size_t)inp->shape[d];
    }

    int map[8], diag_slot = 0, oi = 0;
    for (int d = 0; d < nd; d++) {
        if (d == dim2)
            continue;
        if (d == dim1)
            diag_slot = oi;
        map[oi++] = d;
    }
    int ond = oi;

    for (size_t i = 0; i < out_t->numel; i++) {
        size_t rem = i, src = 0, k = 0;
        for (int j = ond - 1; j >= 0; j--) {
            size_t c = rem % (size_t)out_t->shape[j];
            rem /= (size_t)out_t->shape[j];
            if (j == diag_slot)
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
}

/**
 * Rank-agnostic scatter: copy `base`, then write src[j] at index[j] along `dim`.
 * @param base (const float*)
 * @param idx (const float*)
 * @param src (const float*)
 * @param idx_t (const Tensor*)
 * @param out_t (const Tensor*)
 * @param dim (int)
 * @param out (float*)
 * @return (void)
 */
static void scatter_nd_f32(const float* base, const float* idx, const float* src,
                           const Tensor* idx_t, const Tensor* out_t, int dim, float* out) {
    int nd = out_t->ndim;
    if (nd <= 0 || nd > 8 || dim < 0 || dim >= nd)
        return;
    memcpy(out, base, out_t->numel * sizeof(float));

    size_t out_str[8];
    size_t acc = 1;
    for (int d = nd - 1; d >= 0; d--) {
        out_str[d] = acc;
        acc *= (size_t)out_t->shape[d];
    }

    for (size_t j = 0; j < idx_t->numel; j++) {
        size_t rem = j, off = 0;
        int ok = 1;
        for (int d = idx_t->ndim - 1; d >= 0; d--) {
            size_t c = rem % (size_t)idx_t->shape[d];
            rem /= (size_t)idx_t->shape[d];
            if (d >= nd) {
                ok = 0;
                break;
            }
            if (d == dim)
                c = (size_t)(int)idx[j];
            if (c >= (size_t)out_t->shape[d]) {
                ok = 0;
                break;
            }
            off += c * out_str[d];
        }
        if (ok && off < out_t->numel)
            out[off] = src[j];
    }
}

/**
 * nonzero: one row of `ndim` coordinates per non-zero element, unused rows
 * filled with -1. Returns the number of elements written.
 * @param in (const float*)
 * @param inp (const Tensor*)
 * @param out_numel (size_t)
 * @param out (float*)
 * @return (size_t)
 */
static size_t nonzero_nd_f32(const float* in, const Tensor* inp, size_t out_numel, float* out) {
    int nd = inp->ndim;
    if (nd <= 0 || nd > 8)
        return 0;
    size_t w = 0;
    for (size_t i = 0; i < inp->numel; i++) {
        if (in[i] == 0.0f)
            continue;
        if (w + (size_t)nd > out_numel)
            break;
        size_t rem = i;
        for (int d = nd - 1; d >= 0; d--) {
            out[w + (size_t)d] = (float)(rem % (size_t)inp->shape[d]);
            rem /= (size_t)inp->shape[d];
        }
        w += (size_t)nd;
    }
    for (size_t i = w; i < out_numel; i++)
        out[i] = -1.0f;
    return w;
}

#define UNARY_CASE(uop, expr)                                                                      \
    case uop:                                                                                      \
        if (!in1_data)                                                                             \
            return -1;                                                                             \
        for (size_t i = 0; i < out->numel; i++) {                                                  \
            float x     = in1_data[i % in1_numel];                                                 \
            out_data[i] = (expr);                                                                  \
        }                                                                                          \
        break;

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
 * Return an f32 view of `t`: its data if already f32, else a malloc'd copy in *tmp (caller frees).
 * @param t (Tensor*)
 * @param tmp (float**)
 * @return (float*)
 */
static float* fused_f32_in(Tensor* t, float** tmp) {
    *tmp = NULL;
    if (!t || !t->data)
        return NULL;
    if (t->dtype == DTYPE_FLOAT32)
        return (float*)t->data;
    float* b = (float*)cml_malloc(t->numel * sizeof(float));
    if (!b)
        return NULL;
    if (cml_cast_buffer(t->data, t->dtype, b, DTYPE_FLOAT32, t->numel) != 0) {
        cml_free(b);
        return NULL;
    }
    *tmp = b;
    return b;
}

/**
 * f32 output buffer: out->data directly for f32, else a malloc'd temp (*tmp) that
 * the caller casts back into out->data and frees.
 * @param out (Tensor*)
 * @param tmp (float**)
 * @return (float*)
 */
static float* fused_f32_out(Tensor* out, float** tmp) {
    *tmp = NULL;
    if (!out)
        return NULL;
    if (out->dtype == DTYPE_FLOAT32)
        return (float*)out->data;
    float* b = (float*)cml_malloc(out->numel * sizeof(float));
    *tmp     = b;
    return b;
}

/**
 * Flat offset into a mask/bias tensor for attention position (b,h,sq,sk) under right-aligned
 * broadcasting.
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

/**
 * Map output element i of a slice to its source offset through `layout`; false when out of bounds.
 * @param in (const Tensor*)
 * @param layout (const Tensor*)
 * @param out (const Tensor*)
 * @param sp (const SliceParams*)
 * @param i (size_t)
 * @param src (size_t*)
 * @return (bool)
 */
bool cml_slice_src(const Tensor* in, const Tensor* layout, const Tensor* out, const SliceParams* sp,
                   size_t i, size_t* src) {
    size_t off = layout->storage_offset, rem = i, contig = 1;
    for (int d = in->ndim - 1; d >= 0; d--) {
        size_t coord = rem % (size_t)out->shape[d];
        rem /= (size_t)out->shape[d];
        int sc = sp->start[d] + (int)coord * (sp->step ? sp->step[d] : 1);
        if (sc < 0 || sc >= in->shape[d])
            return false;
        off += (size_t)sc * (layout->strides ? layout->strides[d] : contig);
        contig *= (size_t)layout->shape[d];
    }
    *src = off;
    return true;
}

/**
 * Detach a view output onto its own contiguous buffer before a kernel writes it, and return that
 * buffer.
 * @param out (Tensor*)
 * @param in_data (const float*)
 * @return (float*)
 */
static float* unview_output(Tensor* out, const float* in_data) {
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
    if (out->strides) {
        size_t s = 1;
        for (int d = out->ndim - 1; d >= 0; d--) {
            out->strides[d] = s;
            s *= (size_t)out->shape[d];
        }
    }
    out->is_contiguous = true;
    return (float*)out->data;
}

/**
 * @brief Report whether a uop is a pure movement op.
 * @param type int
 * @return int
 */
static int is_movement_uop_exec(int type) {
    return type == UOP_RESHAPE || type == UOP_PERMUTE || type == UOP_EXPAND || type == UOP_SHRINK ||
           type == UOP_FLIP;
}

/**
 * @brief Execute a movement node via the RANGE-indexed executor (CML_RANGEIFY).
 * @param node struct IRNode*
 * @return int
 */
static int try_rangeify_movement(struct IRNode* node) {
    if (!cml_flag_enabled(CML_FLAG_RANGEIFY) ||
        (!is_movement_uop_exec(node->type) && node->type != UOP_PAD))
        return 0;
    Tensor* in  = node->num_inputs >= 1 && node->inputs ? node->inputs[0] : NULL;
    Tensor* out = node->output;
    if (!in || !out || in->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return 0;
    if (!in->data || !in->is_contiguous || in->storage_offset != 0 || in->ndim <= 0)
        return 0;
    const float* in_data = (const float*)in->data;
    if (!unview_output(out, in_data))
        return 0;
    if (!cml_rangeify_exec_movement(node))
        return 0;
    tensor_storage_drop_if_detached(out);
    node->is_executed = true;
    out->is_executed  = true;
    return 1;
}

typedef void (*SimdUnaryFn)(const float*, float*, size_t);
typedef float (*ScalarUnaryFn)(float);
typedef struct {
    int op;
    SimdUnaryFn simd;
    ScalarUnaryFn scalar;
} UnaryActEntry;

static float ua_neg(float x) { return -x; }
static float ua_exp(float x) { return expf(x); }
static float ua_log(float x) { return logf(x); }
static float ua_sqrt(float x) { return sqrtf(x); }
static float ua_abs(float x) { return fabsf(x); }
static float ua_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float ua_tanh(float x) { return tanhf(x); }
static float ua_sin(float x) { return sinf(x); }
static float ua_cos(float x) { return cosf(x); }
static float ua_tan(float x) { return tanf(x); }
static float ua_recip(float x) { return 1.0f / x; }

static const UnaryActEntry UNARY_ACTS[] = {
    {UOP_NEG, simd_neg_f32_parallel, ua_neg},
    {UOP_EXP, simd_exp_f32_parallel, ua_exp},
    {UOP_LOG, simd_log_f32_parallel, ua_log},
    {UOP_SQRT, simd_sqrt_f32_parallel, ua_sqrt},
    {UOP_ABS, simd_abs_f32_parallel, ua_abs},
    {UOP_SIGMOID, simd_sigmoid_f32_parallel, ua_sigmoid},
    {UOP_TANH, simd_tanh_f32_parallel, ua_tanh},
    {UOP_SIN, simd_sin_f32_parallel, ua_sin},
    {UOP_COS, simd_cos_f32_parallel, ua_cos},
    {UOP_TAN, simd_tan_f32_parallel, ua_tan},
    {UOP_RECIP, simd_recip_f32, ua_recip},
    {0, NULL, NULL},
};

/**
 * @brief Execute an elementwise-unary f32 op via the handler table.
 * @param node struct IRNode*
 * @param out Tensor*
 * @param out_data float*
 * @param in1_data const float*
 * @param in1_numel size_t
 * @return int
 */
static int try_unary_act(struct IRNode* node, Tensor* out, float* out_data, const float* in1_data,
                         size_t in1_numel) {
    for (const UnaryActEntry* e = UNARY_ACTS; e->simd; e++) {
        if (e->op != (int)node->type)
            continue;
        if (!in1_data)
            return 0;
        if (in1_numel == out->numel)
            e->simd(in1_data, out_data, out->numel);
        else
            for (size_t i = 0; i < out->numel; i++)
                out_data[i] = e->scalar(in1_data[i % in1_numel]);
        return 1;
    }
    return 0;
}

typedef void (*SimdBinFn)(const float*, const float*, float*, size_t);
typedef void (*ColBcastFn)(const float*, const float*, float*, size_t, size_t);
typedef float (*ScalarBinFn)(float, float);

static void col_add(const float* a, const float* b, float* o, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++)
        simd_add_scalar_f32(a + r * cols, b[r], o + r * cols, cols);
}
static void col_sub(const float* a, const float* b, float* o, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++)
        simd_add_scalar_f32(a + r * cols, -b[r], o + r * cols, cols);
}
static void col_mul(const float* a, const float* b, float* o, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++)
        simd_mul_scalar_f32(a + r * cols, b[r], o + r * cols, cols);
}
static float ba_add(float x, float y) { return x + y; }
static float ba_sub(float x, float y) { return x - y; }
static float ba_mul(float x, float y) { return x * y; }
static float ba_div(float x, float y) { return x / y; }

typedef struct {
    int op;
    SimdBinFn par;
    SimdBinFn row;
    ColBcastFn col;
    ScalarBinFn scalar;
} BinaryActEntry;

static const BinaryActEntry BINARY_ACTS[] = {
    {UOP_ADD, simd_add_f32_parallel, simd_add_f32, col_add, ba_add},
    {UOP_SUB, simd_sub_f32_parallel, simd_sub_f32, col_sub, ba_sub},
    {UOP_MUL, simd_mul_f32_parallel, simd_mul_f32, col_mul, ba_mul},
    {UOP_DIV, simd_div_f32_parallel, NULL, NULL, ba_div},
    {0, NULL, NULL, NULL, NULL},
};

/**
 * @brief Execute an elementwise-binary f32 op via the handler table.
 * @param node struct IRNode*
 * @param out Tensor*
 * @param out_data float*
 * @param in1_data const float*
 * @param in2_data const float*
 * @param in1_numel size_t
 * @param in2_numel size_t
 * @return int
 */
static int try_binary_act(struct IRNode* node, Tensor* out, float* out_data, const float* in1_data,
                          const float* in2_data, size_t in1_numel, size_t in2_numel) {
    for (const BinaryActEntry* e = BINARY_ACTS; e->par; e++) {
        if (e->op != (int)node->type)
            continue;
        if (!in1_data || !in2_data)
            return 0;
        if (in1_numel == in2_numel && in1_numel == out->numel) {
            e->par(in1_data, in2_data, out_data, out->numel);
            return 1;
        }
        size_t rows, cols;
        int bcast = (e->row && e->col)
                        ? _detect_broadcast_2d(node->inputs[0], node->inputs[1], out, &rows, &cols)
                        : 0;
        if (bcast == 1)
            for (size_t r = 0; r < rows; r++)
                e->row(in1_data + r * cols, in2_data, out_data + r * cols, cols);
        else if (bcast == 3)
            for (size_t r = 0; r < rows; r++)
                e->row(in1_data, in2_data + r * cols, out_data + r * cols, cols);
        else if (bcast == 2)
            e->col(in1_data, in2_data, out_data, rows, cols);
        else {
            BcastIter ia, ib;
            if (bcast_iter_init(&ia, node->inputs[0], out) &&
                bcast_iter_init(&ib, node->inputs[1], out)) {
                for (size_t i = 0; i < out->numel; i++) {
                    size_t ai   = bcast_iter_next(&ia);
                    out_data[i] = e->scalar(in1_data[ai], in2_data[bcast_iter_next(&ib)]);
                }
            } else {
                for (size_t i = 0; i < out->numel; i++)
                    out_data[i] = e->scalar(in1_data[_broadcast_idx(node->inputs[0], out, i)],
                                            in2_data[_broadcast_idx(node->inputs[1], out, i)]);
            }
        }
        return 1;
    }
    return 0;
}

static int exec_default(struct IRNode* node, Tensor* out, float* out_data, float* in1_data,
                        float* in2_data, size_t in1_numel, size_t in2_numel);

/**
 * Matmul against a Q4_K weight: the block kernel for up to 4 rows, else BLAS on a
 * dequantized copy when the weight keeps no float data.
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

    if (out->numel == 0) {
        node->is_executed = true;
        out->is_executed  = true;
        return 0;
    }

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
        node->is_executed = true;
        out->is_executed  = true;
        return 0;
    }

    float* in1_data  = NULL;
    float* in2_data  = NULL;
    size_t in1_numel = 0;
    size_t in2_numel = 0;

    for (int _i = 0; _i < node->num_inputs && node->inputs; _i++) {
        Tensor* inp = node->inputs[_i];
        if (inp && !inp->data && !inp->quant_data && !inp->ir_node && inp->numel > 0) {
            if (inp->ir_context) {
                LOG_ERROR("input was fused into its consumer; tensor_pin it before execution to "
                          "reuse it");
                return -1;
            }
            inp->data = cml_calloc(1, inp->numel * cml_dtype_size(inp->dtype));
            if (!inp->data)
                return -1;
            inp->owns_data = true;
        }
    }

    if (node->num_inputs >= 1 && node->inputs && node->inputs[0]) {
        in1_data  = (float*)node->inputs[0]->data;
        in1_numel = node->inputs[0]->numel;
    }
    if (node->num_inputs >= 2 && node->inputs && node->inputs[1]) {
        in2_data  = (float*)node->inputs[1]->data;
        in2_numel = node->inputs[1]->numel;
    }

#define BROADCAST_IDX(tensor_ptr, out_ptr, flat_i) _broadcast_idx(tensor_ptr, out_ptr, flat_i)

    if (node->num_inputs >= 1 && node->inputs && node->inputs[0] && node->inputs[0]->numel == 0 &&
        out->numel > 0 && out->data) {
        double ident;
        switch (node->type) {
        case UOP_SUM:
            ident = 0.0;
            break;
        case UOP_MEAN:
            ident = NAN;
            break;
        case UOP_PROD:
            ident = 1.0;
            break;
        case UOP_ANY:
            ident = 0.0;
            break;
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
        node->is_executed = true;
        out->is_executed  = true;
        return 0;
    }
not_empty_reduction:;

    if (try_rangeify_movement(node))
        return 0;

    int _mdt_binary = is_elementwise_binary(node->type) && node->num_inputs >= 2 && node->inputs &&
                      node->inputs[0] && node->inputs[1] &&
                      (out->dtype != DTYPE_FLOAT32 || node->inputs[0]->dtype != DTYPE_FLOAT32 ||
                       node->inputs[1]->dtype != DTYPE_FLOAT32);
    if (_mdt_binary && node->inputs[0]->data && node->inputs[1]->data) {
        DType odt = out->dtype;
        DType cdt;
        if (is_comparison_op(node->type)) {
            cdt = cml_promote_dtype(node->inputs[0]->dtype, node->inputs[1]->dtype);
            if (is_half_dtype(cdt))
                cdt = DTYPE_FLOAT32;
        } else {
            cdt = is_half_dtype(odt) ? DTYPE_FLOAT32 : odt;
        }
        size_t cesz   = cml_dtype_size(cdt);
        const void* a = node->inputs[0]->data;
        const void* b = node->inputs[1]->data;
        void *tmpa = NULL, *tmpb = NULL;
        int ok = 1;
        if (node->inputs[0]->dtype != cdt) {
            tmpa = cml_malloc(in1_numel * cesz);
            if (!tmpa || cml_cast_buffer(node->inputs[0]->data, node->inputs[0]->dtype, tmpa, cdt,
                                         in1_numel) != 0)
                ok = 0;
            a = tmpa;
        }
        if (ok && node->inputs[1]->dtype != cdt) {
            tmpb = cml_malloc(in2_numel * cesz);
            if (!tmpb || cml_cast_buffer(node->inputs[1]->data, node->inputs[1]->dtype, tmpb, cdt,
                                         in2_numel) != 0)
                ok = 0;
            b = tmpb;
        }
        int need_conv = (cdt != odt);
        void* obuf    = out->data;
        if (ok && need_conv) {
            obuf = cml_malloc(out->numel * cesz);
            if (!obuf)
                ok = 0;
        }
        size_t* bmap1 = ok ? build_bcast_map(node->inputs[0], out) : NULL;
        size_t* bmap2 = ok ? build_bcast_map(node->inputs[1], out) : NULL;
        if (ok && ((node->inputs[0]->numel != out->numel && !bmap1) ||
                   (node->inputs[1]->numel != out->numel && !bmap2)))
            ok = 0;
        int rc = ok ? cpu_binary_generic(node->type, a, in1_numel, b, in2_numel, obuf, out->numel,
                                         cdt, bmap1, bmap2)
                    : -1;
        cml_free(bmap1);
        cml_free(bmap2);
        if (rc == 0 && need_conv)
            rc = cml_cast_buffer(obuf, cdt, out->data, odt, out->numel);
        cml_free(tmpa);
        cml_free(tmpb);
        if (need_conv && obuf != out->data)
            cml_free(obuf);
        if (rc == 0) {
            node->is_executed = true;
            out->is_executed  = true;
            return 0;
        }
    }
    if (out->dtype != DTYPE_FLOAT32 && is_elementwise_unary(node->type) && node->num_inputs >= 1 &&
        node->inputs && node->inputs[0] && node->inputs[0]->data &&
        node->inputs[0]->dtype == out->dtype) {
        DType odt      = out->dtype;
        DType cdt      = is_half_dtype(odt) ? DTYPE_FLOAT32 : odt;
        const void* in = node->inputs[0]->data;
        void *tmpin = NULL, *obuf = out->data;
        int ok = 1;
        if (node->inputs[0]->dtype != cdt) {
            tmpin = cml_malloc(in1_numel * cml_dtype_size(cdt));
            if (!tmpin || cml_cast_buffer(node->inputs[0]->data, node->inputs[0]->dtype, tmpin, cdt,
                                          in1_numel) != 0)
                ok = 0;
            in = tmpin;
        }
        if (ok && is_half_dtype(odt)) {
            obuf = cml_malloc(out->numel * sizeof(float));
            if (!obuf)
                ok = 0;
        }
        int rc = ok ? cpu_unary_generic(node->type, in, in1_numel, obuf, out->numel, cdt) : -1;
        if (rc == 0 && is_half_dtype(odt))
            rc = cml_cast_buffer(obuf, DTYPE_FLOAT32, out->data, odt, out->numel);
        cml_free(tmpin);
        if (is_half_dtype(odt) && obuf != out->data)
            cml_free(obuf);
        if (rc == 0) {
            node->is_executed = true;
            out->is_executed  = true;
            return 0;
        }
    }
    if (out->dtype != DTYPE_FLOAT32 && is_reduction_op(node->type) && node->num_inputs >= 1 &&
        node->inputs && node->inputs[0] && node->inputs[0]->data &&
        node->inputs[0]->dtype == out->dtype) {
        DType odt = out->dtype;
        int rc;
        if (is_half_dtype(odt)) {
            float* fin  = cml_malloc(in1_numel * sizeof(float));
            float* fout = cml_malloc(out->numel * sizeof(float));
            rc          = (fin && fout &&
                  cml_cast_buffer(node->inputs[0]->data, odt, fin, DTYPE_FLOAT32, in1_numel) == 0)
                              ? cpu_reduce_generic(node, fin, fout, DTYPE_FLOAT32)
                              : -1;
            if (rc == 0)
                rc = cml_cast_buffer(fout, DTYPE_FLOAT32, out->data, odt, out->numel);
            cml_free(fin);
            cml_free(fout);
        } else {
            rc = cpu_reduce_generic(node, node->inputs[0]->data, out->data, odt);
        }
        if (rc == 0) {
            node->is_executed = true;
            out->is_executed  = true;
            return 0;
        }
    }

    if (cml_exec_needs_typed(node, out)) {
        if (cml_exec_typed(node, out) == 0) {
            tensor_storage_drop_if_detached(out);
            node->is_executed = true;
            out->is_executed  = true;
            return 0;
        }
        LOG_ERROR("no typed kernel for %s (out dtype %d)", uop_type_to_string(node->type),
                  (int)out->dtype);
        return -1;
    }

    return exec_default(node, out, out_data, in1_data, in2_data, in1_numel, in2_numel);
}

/**
 * @brief Interpreter fallback dispatch: runs one op by type when no table handler applies.
 * @param node struct IRNode* op node to execute
 * @param out Tensor* output tensor
 * @param out_data float* output f32 buffer (NULL for non-f32 outputs)
 * @param in1_data float* first input f32 buffer (NULL if absent)
 * @param in2_data float* second input f32 buffer (NULL if absent)
 * @param in1_numel size_t first input element count
 * @param in2_numel size_t second input element count
 * @return int 0 on success, -1 on failure
 */
static int exec_default(struct IRNode* node, Tensor* out, float* out_data, float* in1_data,
                        float* in2_data, size_t in1_numel, size_t in2_numel) {
    switch (node->type) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
        if (!try_binary_act(node, out, out_data, in1_data, in2_data, in1_numel, in2_numel))
            return -1;
        break;

    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_ABS:
    case UOP_SIGMOID:
    case UOP_TANH:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_RECIP:
        if (!try_unary_act(node, out, out_data, in1_data, in1_numel))
            return -1;
        break;

    case UOP_POW:
        if (!in1_data || !in2_data)
            return -1;
        if (in1_numel == out->numel && in2_numel == out->numel) {
            simd_pow_f32(in1_data, in2_data, out_data, out->numel);
        } else {
            for (size_t i = 0; i < out->numel; i++) {
                out_data[i] = powf(in1_data[BROADCAST_IDX(node->inputs[0], out, i)],
                                   in2_data[BROADCAST_IDX(node->inputs[1], out, i)]);
            }
        }
        break;

    case UOP_SUM:
    case UOP_MEAN:
    case UOP_MAX_REDUCE: {
        if (!in1_data || (node->type == UOP_MAX_REDUCE && in1_numel == 0))
            return -1;
        Tensor* inp  = node->inputs[0];
        size_t outer = 0, len = 0, inner = 0;
        if (cml_reduce_axis_split(inp->shape, inp->ndim, (const ReduceParams*)node->params, &outer,
                                  &len, &inner)) {
            for (size_t o = 0; o < outer; o++)
                reduce_slab_f32(node->type, in1_data + o * len * inner, len, inner, inner,
                                out_data + o * inner);
        } else if (node->type == UOP_MAX_REDUCE) {
            out_data[0] = simd_max_float(in1_data, in1_numel);
        } else {
            float sum = simd_sum_float(in1_data, in1_numel);
            if (node->type == UOP_MEAN && in1_numel > 0)
                sum /= (float)in1_numel;
            out_data[0] = sum;
        }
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
        {
            size_t mn_chk = (size_t)M * (size_t)N;
            size_t nb_chk = mn_chk ? out->numel / mn_chk : 1;
            size_t as_chk = (size_t)M * (size_t)K, bs_chk = (size_t)K * (size_t)N;
            if ((a->numel != as_chk && a->numel != nb_chk * as_chk) ||
                (b->numel != bs_chk && b->numel != nb_chk * bs_chk))
                return -1;
        }

        if (b->quant_type == CML_QUANT_NONE &&
            (out->dtype != DTYPE_FLOAT32 || a->dtype != DTYPE_FLOAT32 ||
             b->dtype != DTYPE_FLOAT32)) {
            if (a->dtype != out->dtype || b->dtype != out->dtype)
                return -1;
            size_t mn = (size_t)M * (size_t)N;
            int batch = (mn > 0) ? (int)(out->numel / mn) : 1;
            if (batch < 1)
                batch = 1;
            size_t a_stride = (a->numel == (size_t)M * (size_t)K) ? 0 : (size_t)M * (size_t)K;
            size_t b_stride = (b->numel == (size_t)K * (size_t)N) ? 0 : (size_t)K * (size_t)N;

            CMLBlasContext* dctx = get_blas_context();
            if (out->dtype == DTYPE_FLOAT64 && batch == 1 && !a_stride && !b_stride && dctx &&
                dctx->initialized &&
                cml_blas_dgemm(dctx, (const double*)a->data, (const double*)b->data,
                               (double*)out->data, M, N, K, 1.0, 0.0) == 0) {
                node->is_executed = true;
                out->is_executed  = true;
                return 0;
            }

            if (cpu_matmul_generic(a->data, b->data, out->data, batch, a_stride, b_stride, M, K, N,
                                   out->dtype) == 0) {
                node->is_executed = true;
                out->is_executed  = true;
                return 0;
            }
            return -1;
        }

        int QM = b->numel == (size_t)K * (size_t)N ? (int)(a->numel / (size_t)K) : -1;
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
            size_t wn = (size_t)K * (size_t)N;
            int num_scales =
                (int)((wn + (size_t)b->quant_block_size - 1) / (size_t)b->quant_block_size);
            const uint8_t* blob = (const uint8_t*)b->quant_data;
            if (cml_qmatmul_nf4(in1_data, blob + (size_t)num_scales * sizeof(float),
                                (const float*)blob, num_scales, b->quant_block_size, out_data, QM,
                                K, N) == 0)
                break;
        }

        {
            size_t mn = (size_t)M * (size_t)N;
            int batch = (mn > 0) ? (int)(out->numel / mn) : 1;
            if (batch < 1)
                batch = 1;
            size_t a_slice = (size_t)M * (size_t)K;
            size_t b_slice = (size_t)K * (size_t)N;
            bool a_bcast   = (a->numel == a_slice);
            bool b_bcast   = (b->numel == b_slice);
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
                    cml_lds_tiled_matmul_ref(in1_data + (size_t)bi * (a_bcast ? 0 : a_slice),
                                             in2_data + (size_t)bi * (b_bcast ? 0 : b_slice),
                                             out_data + (size_t)bi * mn, M, N, K, CML_LDS_TILE);
                break;
            }

            if (use_blas && batch == 1 && !a_bcast && !b_bcast) {
                if (cml_blas_sgemm(blas, in1_data, in2_data, out_data, M, N, K, 1.0f, 0.0f) != 0)
                    LOG_WARNING("BLAS sgemm failed, falling back to naive matmul");
                else
                    break;
            }

            for (int bi = 0; bi < batch; bi++) {
                const float* ap = in1_data + (size_t)bi * (a_bcast ? 0 : a_slice);
                const float* bp = in2_data + (size_t)bi * (b_bcast ? 0 : b_slice);
                float* op_      = out_data + (size_t)bi * mn;

                if (use_blas && cml_blas_sgemm(blas, ap, bp, op_, M, N, K, 1.0f, 0.0f) == 0)
                    continue;

                if (cml_amx_matmul_f32(ap, bp, op_, M, N, K, K, N, N) == 0)
                    continue;
                cml_lds_tiled_matmul_ref(ap, bp, op_, M, N, K, CML_LDS_TILE);
            }
            break;
        }
    }

    case UOP_CMPLT:
        if (!in1_data || !in2_data)
            return -1;
        if (in1_numel == in2_numel && in1_numel == out->numel) {
            simd_cmplt_f32(in1_data, in2_data, out_data, out->numel);
        } else {
            for (size_t i = 0; i < out->numel; i++) {
                size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
                size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
                out_data[i] = (in1_data[i1] < in2_data[i2]) ? 1.0f : 0.0f;
            }
        }
        break;

    case UOP_MAX:
        if (!in1_data || !in2_data)
            return -1;
        if (in1_numel == in2_numel && in1_numel == out->numel) {
            simd_max_f32_parallel(in1_data, in2_data, out_data, out->numel);
        } else {
            for (size_t i = 0; i < out->numel; i++) {
                size_t i1 = BROADCAST_IDX(node->inputs[0], out, i);
                size_t i2 = BROADCAST_IDX(node->inputs[1], out, i);
                float a = in1_data[i1], b = in2_data[i2];
                out_data[i] = ((a != a) || (b != b)) ? (a + b) : (a > b ? a : b);
            }
        }
        break;

    case UOP_WHERE: {
        if (node->num_inputs < 3)
            return -1;
        float* cond_data = (float*)node->inputs[0]->data;
        float* a_data    = (float*)node->inputs[1]->data;
        float* b_data    = (float*)node->inputs[2]->data;
        if (!cond_data || !a_data || !b_data)
            return -1;

        size_t cond_numel = node->inputs[0]->numel;
        size_t a_numel    = node->inputs[1]->numel;
        size_t b_numel    = node->inputs[2]->numel;

        float* cond_f32 = NULL;
        if (node->inputs[0]->dtype != DTYPE_FLOAT32) {
            cond_f32 = (float*)cml_malloc(cond_numel * sizeof(float));
            if (!cond_f32 || cml_cast_buffer(node->inputs[0]->data, node->inputs[0]->dtype,
                                             cond_f32, DTYPE_FLOAT32, cond_numel) != 0) {
                cml_free(cond_f32);
                return -1;
            }
            cond_data = cond_f32;
        }

        if (!cond_f32 && cond_numel == a_numel && a_numel == b_numel && a_numel == out->numel) {
            simd_where_f32(cond_data, a_data, b_data, out_data, out->numel);
        } else {
            for (size_t i = 0; i < out->numel; i++) {
                size_t ci   = BROADCAST_IDX(node->inputs[0], out, i);
                size_t ai   = BROADCAST_IDX(node->inputs[1], out, i);
                size_t bi   = BROADCAST_IDX(node->inputs[2], out, i);
                out_data[i] = (cond_data[ci] != 0.0f) ? a_data[ai] : b_data[bi];
            }
        }
        cml_free(cond_f32);
        break;
    }

    case UOP_PERMUTE: {
        Tensor* in = node->inputs[0];
        if (!in || !in->data) {
            LOG_WARNING("CPU fallback: UOP_PERMUTE missing input");
            for (size_t i = 0; i < out->numel; i++)
                out_data[i] = 0.0f;
            break;
        }
        float* in_data_perm = (float*)in->data;
        PermuteParams* pp   = (PermuteParams*)node->params;

        if (in->ndim == 2 && pp && pp->perm) {
            if (pp->perm[0] == 1 && pp->perm[1] == 0) {
                simd_transpose_f32(in_data_perm, out_data, in->shape[0], in->shape[1]);
                break;
            }
            if (pp->perm[0] == 0 && pp->perm[1] == 1) {
                memcpy(out_data, in_data_perm, out->numel * sizeof(float));
                break;
            }
        }

        int nd = in->ndim;
        if (!pp || !pp->perm || nd > 16) {
            LOG_WARNING("CPU fallback: UOP_PERMUTE bad params (ndim=%d)", nd);
            for (size_t i = 0; i < out->numel; i++)
                out_data[i] = 0.0f;
            break;
        }
        size_t in_strides[16];
        size_t s = 1;
        for (int i = nd - 1; i >= 0; i--) {
            in_strides[i] = s;
            s *= (size_t)in->shape[i];
        }
        size_t perm_stride[16];
        int out_dim[16];
        for (int i = 0; i < nd; i++) {
            perm_stride[i] = in_strides[pp->perm[i]];
            out_dim[i]     = out->shape[i];
        }
        int coord[16];
        for (int i = 0; i < nd; i++)
            coord[i] = 0;
        size_t in_lin = 0;
        size_t numel  = out->numel;
        for (size_t o = 0; o < numel; o++) {
            out_data[o] = in_data_perm[in_lin];
            for (int i = nd - 1; i >= 0; i--) {
                in_lin += perm_stride[i];
                if (++coord[i] < out_dim[i])
                    break;
                coord[i] = 0;
                in_lin -= perm_stride[i] * (size_t)out_dim[i];
            }
        }
        break;
    }

    case UOP_FILL: {
        FillParams* params = (FillParams*)node->params;
        float value        = params ? params->value : 0.0f;
        if (cml_cpu_lazy_fill(out, value) != 0)
            return -1;
        break;
    }

    case UOP_GATHER: {
        if (node->num_inputs < 2)
            return -1;
        const float* input_data = (const float*)node->inputs[0]->data;
        if (!input_data || !node->inputs[1]->data)
            return -1;

        GatherParams* params = (GatherParams*)node->params;
        int dim              = params ? params->dim : -1;
        Tensor* input        = node->inputs[0];
        Tensor* indices      = node->inputs[1];

        if (dim < 0)
            dim = input->ndim + dim;

        if (dim < 0 || dim >= input->ndim) {
            LOG_ERROR("UOP_GATHER: dim %d out of range for %d-dim input", dim, input->ndim);
            return -1;
        }
        size_t outer_size = 1, inner_size = 1;
        for (int d = 0; d < dim; d++)
            outer_size *= (size_t)input->shape[d];
        for (int d = dim + 1; d < input->ndim; d++)
            inner_size *= (size_t)input->shape[d];
        size_t dim_size = (size_t)input->shape[dim];
        size_t picks    = outer_size == 1 ? indices->numel : outer_size;
        if ((outer_size != 1 && indices->numel != outer_size) || picks * inner_size != out->numel) {
            LOG_ERROR("UOP_GATHER: %zu indices do not match %zu rows", indices->numel, outer_size);
            return -1;
        }
        for (size_t j = 0; j < picks; j++) {
            int idx = cml_index_read(indices, j);
            if (idx < 0 || idx >= (int)dim_size) {
                LOG_ERROR("UOP_GATHER: index %d out of bounds [0, %zu)", idx, dim_size);
                return -1;
            }
            size_t row = outer_size == 1 ? 0 : j;
            for (size_t k = 0; k < inner_size; k++)
                out_data[j * inner_size + k] =
                    input_data[(row * dim_size + (size_t)idx) * inner_size + k];
        }
        break;
    }

        UNARY_CASE(UOP_SIGN, (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f))

        UNARY_CASE(UOP_FLOOR, floorf(x))

        UNARY_CASE(UOP_CEIL, ceilf(x))

        UNARY_CASE(UOP_ROUND, rintf(x))

        UNARY_CASE(UOP_LOG2, log2f(x))

        UNARY_CASE(UOP_EXP2, exp2f(x))

        UNARY_CASE(UOP_ASIN, asinf(x))

        UNARY_CASE(UOP_ACOS, acosf(x))

        UNARY_CASE(UOP_ATAN, atanf(x))

        UNARY_CASE(UOP_SQUARE, x * x)

        UNARY_CASE(UOP_RSQRT, 1.0f / sqrtf(x))

        UNARY_CASE(UOP_ERF, erff(x))

    case UOP_CLAMP: {
        if (!in1_data)
            return -1;
        ClampParams* cp = (ClampParams*)node->params;
        float mn        = cp ? cp->min_val : -INFINITY;
        float mx        = cp ? cp->max_val : INFINITY;
        for (size_t i = 0; i < out->numel; i++) {
            float x = in1_data[i % in1_numel];
            if (x < mn)
                x = mn;
            if (x > mx)
                x = mx;
            out_data[i] = x;
        }
        break;
    }

    case UOP_PROD: {
        if (!in1_data)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data, RAX_PROD);
        }
        break;
    }

    case UOP_ARGMAX:
    case UOP_ARGMIN: {
        if (!in1_data || in1_numel == 0)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data,
                            node->type == UOP_ARGMIN ? RAX_ARGMIN : RAX_ARGMAX);
        }
        break;
    }

    case UOP_CUMSUM: {
        if (!in1_data)
            return -1;
        {
            CumsumParams* cp = (CumsumParams*)node->params;
            int dim          = cp ? cp->dim : (node->inputs[0]->ndim - 1);
            cum_axis_f32(in1_data, node->inputs[0], dim, out_data, CAX_SUM);
        }
        break;
    }

    case UOP_TRIU: {
        if (!in1_data || node->inputs[0]->ndim < 2)
            return -1;
        TriParams* tp = (TriParams*)node->params;
        int diagonal  = tp ? tp->diagonal : 0;
        Tensor* inp   = node->inputs[0];
        int rows      = inp->shape[inp->ndim - 2];
        int cols      = inp->shape[inp->ndim - 1];
        if (rows <= 0 || cols <= 0)
            break;
        size_t batch = in1_numel / ((size_t)rows * (size_t)cols);

        for (size_t b = 0; b < batch; b++) {
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    size_t idx    = b * (size_t)(rows * cols) + (size_t)(r * cols + c);
                    out_data[idx] = (c >= r + diagonal) ? in1_data[idx] : 0.0f;
                }
            }
        }
        break;
    }

    case UOP_TRIL: {
        if (!in1_data || node->inputs[0]->ndim < 2)
            return -1;
        TriParams* tp = (TriParams*)node->params;
        int diagonal  = tp ? tp->diagonal : 0;
        Tensor* inp   = node->inputs[0];
        int rows      = inp->shape[inp->ndim - 2];
        int cols      = inp->shape[inp->ndim - 1];
        if (rows <= 0 || cols <= 0)
            break;
        size_t batch = in1_numel / ((size_t)rows * (size_t)cols);

        for (size_t b = 0; b < batch; b++) {
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    size_t idx    = b * (size_t)(rows * cols) + (size_t)(r * cols + c);
                    out_data[idx] = (c <= r + diagonal) ? in1_data[idx] : 0.0f;
                }
            }
        }
        break;
    }

    case UOP_PAD: {
        if (!in1_data || !node->params)
            return -1;
        {
            PadParams* pp = (PadParams*)node->params;
            pad_nd_f32(in1_data, node->inputs[0], out, pp->pad_widths, pp->mode, pp->value,
                       out_data);
        }
        break;
    }

    case UOP_SORT: {
        if (!in1_data)
            return -1;
        {
            SortParams* sp = (SortParams*)node->params;
            int dim        = sp ? sp->dim : (node->inputs[0]->ndim - 1);
            bool desc      = sp ? sp->descending : false;
            if (sort_axis_f32(in1_data, node->inputs[0], dim, desc, out_data, false) != 0)
                return -1;
        }
        break;
    }

    case UOP_ARGSORT: {
        if (!in1_data)
            return -1;
        {
            SortParams* sp = (SortParams*)node->params;
            int dim        = sp ? sp->dim : (node->inputs[0]->ndim - 1);
            bool desc      = sp ? sp->descending : false;
            if (sort_axis_f32(in1_data, node->inputs[0], dim, desc, out_data, true) != 0)
                return -1;
        }
        break;
    }

    case UOP_TOPK: {
        if (!in1_data)
            return -1;
        TopkParams* tp = (TopkParams*)node->params;
        Tensor* inp    = node->inputs[0];
        int k          = tp ? tp->k : 1;
        bool largest   = tp ? tp->largest : true;
        (void)inp;

        if (node->inputs[0]->ndim == 1) {
            int n      = node->inputs[0]->shape[0];
            float* tmp = cml_malloc((size_t)n * sizeof(float));
            if (!tmp)
                return -1;
            memcpy(tmp, in1_data, (size_t)n * sizeof(float));
            for (int i = 0; i < k && i < n; i++) {
                int best = i;
                for (int j = i + 1; j < n; j++) {
                    if (largest ? tmp[j] > tmp[best] : tmp[j] < tmp[best])
                        best = j;
                }
                float t     = tmp[i];
                tmp[i]      = tmp[best];
                tmp[best]   = t;
                out_data[i] = tmp[i];
            }
            cml_free(tmp);
        } else {
            int dim = tp ? tp->dim : inp->ndim - 1;
            if (dim < 0)
                dim += inp->ndim;
            if (dim < 0 || dim >= inp->ndim)
                return -1;

            size_t outer = 1, inner = 1;
            for (int d = 0; d < dim; d++)
                outer *= (size_t)inp->shape[d];
            for (int d = dim + 1; d < inp->ndim; d++)
                inner *= (size_t)inp->shape[d];
            int count = inp->shape[dim];
            if (k > count)
                k = count;

            float* lane = (float*)cml_malloc((size_t)count * sizeof(float));
            int* ord    = (int*)cml_malloc((size_t)count * sizeof(int));
            if (!lane || !ord) {
                cml_free(lane);
                cml_free(ord);
                return -1;
            }

            for (size_t o = 0; o < outer; o++) {
                for (size_t i = 0; i < inner; i++) {
                    for (int j = 0; j < count; j++) {
                        lane[j] = in1_data[(o * (size_t)count + (size_t)j) * inner + i];
                        ord[j]  = j;
                    }
                    for (int t = 0; t < k; t++) {
                        int best = t;
                        for (int j = t + 1; j < count; j++)
                            if (largest ? lane[ord[j]] > lane[ord[best]]
                                        : lane[ord[j]] < lane[ord[best]])
                                best = j;
                        int sw                                            = ord[t];
                        ord[t]                                            = ord[best];
                        ord[best]                                         = sw;
                        out_data[(o * (size_t)k + (size_t)t) * inner + i] = lane[ord[t]];
                    }
                }
            }
            cml_free(lane);
            cml_free(ord);
        }
        break;
    }

    case UOP_CUMPROD: {
        if (!in1_data)
            return -1;
        {
            CumsumParams* cp = (CumsumParams*)node->params;
            int dim          = cp ? cp->dim : (node->inputs[0]->ndim - 1);
            cum_axis_f32(in1_data, node->inputs[0], dim, out_data, CAX_PROD);
        }
        break;
    }

    case UOP_BITWISE_AND: {
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            int32_t a   = (int32_t)in1_data[BROADCAST_IDX(node->inputs[0], out, i)];
            int32_t b   = (int32_t)in2_data[BROADCAST_IDX(node->inputs[1], out, i)];
            out_data[i] = (float)(a & b);
        }
        break;
    }

    case UOP_BITWISE_OR: {
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            int32_t a   = (int32_t)in1_data[BROADCAST_IDX(node->inputs[0], out, i)];
            int32_t b   = (int32_t)in2_data[BROADCAST_IDX(node->inputs[1], out, i)];
            out_data[i] = (float)(a | b);
        }
        break;
    }

    case UOP_BITWISE_XOR: {
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            int32_t a   = (int32_t)in1_data[BROADCAST_IDX(node->inputs[0], out, i)];
            int32_t b   = (int32_t)in2_data[BROADCAST_IDX(node->inputs[1], out, i)];
            out_data[i] = (float)(a ^ b);
        }
        break;
    }

    case UOP_BITWISE_NOT: {
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            int32_t a   = (int32_t)in1_data[i];
            out_data[i] = (float)(~a);
        }
        break;
    }

    case UOP_NONZERO: {
        if (!in1_data)
            return -1;
        nonzero_nd_f32(in1_data, node->inputs[0], out->numel, out_data);
        break;
    }

    case UOP_MASKED_FILL: {
        if (!in1_data || !in2_data)
            return -1;
        MaskedFillParams* mfp = (MaskedFillParams*)node->params;
        float fill_val        = mfp ? mfp->value : 0.0f;
        for (size_t i = 0; i < out->numel; i++) {
            size_t mask_idx = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i]     = (in2_data[mask_idx] != 0.0f) ? fill_val : in1_data[i];
        }
        break;
    }

        UNARY_CASE(UOP_LOG10, log10f(x))

        UNARY_CASE(UOP_SINH, sinhf(x))

        UNARY_CASE(UOP_COSH, coshf(x))

        UNARY_CASE(UOP_ASINH, asinhf(x))

        UNARY_CASE(UOP_ACOSH, acoshf(x))

        UNARY_CASE(UOP_ATANH, atanhf(x))

        UNARY_CASE(UOP_TRUNC, truncf(x))

        UNARY_CASE(UOP_ISINF, isinf(x) ? 1.0f : 0.0f)

        UNARY_CASE(UOP_ISNAN, isnan(x) ? 1.0f : 0.0f)

        UNARY_CASE(UOP_ISFINITE, isfinite(x) ? 1.0f : 0.0f)

        UNARY_CASE(UOP_LOGICAL_NOT, (x == 0.0f) ? 1.0f : 0.0f)

    case UOP_IDIV:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = floorf(in1_data[i1] / in2_data[i2]);
        }
        break;

    case UOP_MOD:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = fmodf(in1_data[i1], in2_data[i2]);
        }
        break;

    case UOP_MINIMUM:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1 = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2 = BROADCAST_IDX(node->inputs[1], out, i);
            float a = in1_data[i1], b = in2_data[i2];
            out_data[i] = ((a != a) || (b != b)) ? (a + b) : (a < b ? a : b);
        }
        break;

    case UOP_COPYSIGN:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = copysignf(in1_data[i1], in2_data[i2]);
        }
        break;

    case UOP_LOGADDEXP:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            float a_val = in1_data[i1], b_val = in2_data[i2];
            float mx    = fmaxf(a_val, b_val);
            out_data[i] = isinf(mx) ? mx : mx + logf(expf(a_val - mx) + expf(b_val - mx));
        }
        break;

    case UOP_LSHIFT:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1 = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2 = BROADCAST_IDX(node->inputs[1], out, i);
            int64_t a = (int64_t)in1_data[i1], sh = (int64_t)in2_data[i2];
            out_data[i] = (float)((sh >= 0 && sh < 64) ? (int64_t)((uint64_t)a << sh) : 0);
        }
        break;

    case UOP_RSHIFT:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1 = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2 = BROADCAST_IDX(node->inputs[1], out, i);
            int64_t a = (int64_t)in1_data[i1], sh = (int64_t)in2_data[i2];
            out_data[i] = (float)((sh >= 0 && sh < 64) ? (a >> sh) : (a < 0 ? -1 : 0));
        }
        break;

    case UOP_LOGICAL_AND:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] != 0.0f && in2_data[i2] != 0.0f) ? 1.0f : 0.0f;
        }
        break;

    case UOP_LOGICAL_OR:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] != 0.0f || in2_data[i2] != 0.0f) ? 1.0f : 0.0f;
        }
        break;

    case UOP_CMPEQ:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] == in2_data[i2]) ? 1.0f : 0.0f;
        }
        break;

    case UOP_CMPNE:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] != in2_data[i2]) ? 1.0f : 0.0f;
        }
        break;

    case UOP_CMPLE:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] <= in2_data[i2]) ? 1.0f : 0.0f;
        }
        break;

    case UOP_CMPGT:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] > in2_data[i2]) ? 1.0f : 0.0f;
        }
        break;

    case UOP_CMPGE:
        if (!in1_data || !in2_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            size_t i1   = BROADCAST_IDX(node->inputs[0], out, i);
            size_t i2   = BROADCAST_IDX(node->inputs[1], out, i);
            out_data[i] = (in1_data[i1] >= in2_data[i2]) ? 1.0f : 0.0f;
        }
        break;

    case UOP_MIN_REDUCE: {
        if (!in1_data)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data, RAX_MIN);
        }
        break;
    }

    case UOP_VAR:
    case UOP_STD: {
        if (!in1_data)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data,
                            node->type == UOP_STD ? RAX_STD : RAX_VAR);
        }
        break;
    }

    case UOP_ANY: {
        if (!in1_data)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data, RAX_ANY);
        }
        break;
    }

    case UOP_ALL: {
        if (!in1_data)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data, RAX_ALL);
        }
        break;
    }

    case UOP_LOGSUMEXP: {
        if (!in1_data)
            return -1;
        {
            ReduceParams* rp = (ReduceParams*)node->params;
            int dim          = (rp && rp->dims && rp->num_dims > 0) ? rp->dims[0] : -1;
            if (rp && rp->dims && rp->num_dims > 0 && dim < 0)
                dim += node->inputs[0]->ndim;
            reduce_axis_f32(in1_data, node->inputs[0], dim, out_data, RAX_LOGSUMEXP);
        }
        break;
    }

    case UOP_CUMMAX: {
        if (!in1_data)
            return -1;
        {
            CumsumParams* cp = (CumsumParams*)node->params;
            int dim          = cp ? cp->dim : (node->inputs[0]->ndim - 1);
            cum_axis_f32(in1_data, node->inputs[0], dim, out_data, CAX_MAX);
        }
        break;
    }

    case UOP_CUMMIN: {
        if (!in1_data)
            return -1;
        {
            CumsumParams* cp = (CumsumParams*)node->params;
            int dim          = cp ? cp->dim : (node->inputs[0]->ndim - 1);
            cum_axis_f32(in1_data, node->inputs[0], dim, out_data, CAX_MIN);
        }
        break;
    }

    case UOP_CAT: {
        {
            CatParams* cp = (CatParams*)node->params;
            int dim       = cp ? cp->dim : 0;
            if (dim < 0)
                dim += out->ndim;
            if (dim < 0 || dim >= out->ndim)
                return -1;
            size_t outer = 1, inner = 1;
            for (int i = 0; i < dim; i++)
                outer *= (size_t)out->shape[i];
            for (int i = dim + 1; i < out->ndim; i++)
                inner *= (size_t)out->shape[i];
            size_t out_dim = (size_t)out->shape[dim];
            size_t off     = 0;
            for (int t = 0; t < node->num_inputs; t++) {
                Tensor* it = node->inputs[t];
                if (!it || !it->data)
                    return -1;
                size_t cnt       = (size_t)it->shape[dim];
                const float* src = (const float*)it->data;
                for (size_t o = 0; o < outer; o++)
                    memcpy(out_data + (o * out_dim + off) * inner, src + o * cnt * inner,
                           cnt * inner * sizeof(float));
                off += cnt;
            }
        }
        break;
    }

    case UOP_STACK: {
        StackParams* sp = (StackParams*)node->params;
        int stack_dim   = sp ? sp->dim : 0;
        int num_t       = node->num_inputs;

        if (out->numel == 0 || num_t <= 0)
            break;
        if (stack_dim == 0) {
            size_t offset = 0;
            for (int t = 0; t < num_t; t++) {
                float* tdata = (float*)node->inputs[t]->data;
                if (!tdata)
                    return -1;
                size_t tlen = node->inputs[t]->numel;
                memcpy(out_data + offset, tdata, tlen * sizeof(float));
                offset += tlen;
            }
        } else {
            size_t out_numel  = out->numel;
            size_t per_tensor = out_numel / (size_t)num_t;
            size_t outer_size = 1;
            for (int d = 0; d < stack_dim; d++)
                outer_size *= (size_t)out->shape[d];
            size_t inner_size = per_tensor / outer_size;

            for (size_t o = 0; o < outer_size; o++) {
                for (int t = 0; t < num_t; t++) {
                    float* tdata = (float*)node->inputs[t]->data;
                    if (!tdata)
                        return -1;
                    memcpy(out_data + (o * (size_t)num_t + (size_t)t) * inner_size,
                           tdata + o * inner_size, inner_size * sizeof(float));
                }
            }
        }
        break;
    }

    case UOP_SCATTER: {
        if (!in1_data || !in2_data)
            return -1;
        ScatterParams* sp = (ScatterParams*)node->params;
        int sdim          = sp ? sp->dim : 0;
        float* src_data   = NULL;
        if (node->num_inputs >= 3 && node->inputs[2])
            src_data = (float*)node->inputs[2]->data;
        if (!src_data)
            return -1;

        if (sdim < 0)
            sdim += out->ndim;
        scatter_nd_f32(in1_data, in2_data, src_data, node->inputs[1], out, sdim, out_data);
        break;
    }

    case UOP_ROLL: {
        if (!in1_data)
            return -1;
        {
            RollParams* rp = (RollParams*)node->params;
            roll_axis_f32(in1_data, node->inputs[0], rp ? rp->shift : 0, rp ? rp->dim : 0,
                          out_data);
        }
        break;
    }

    case UOP_FLIP: {
        if (!in1_data)
            return -1;
        {
            FlipParams* fp = (FlipParams*)node->params;
            flip_axis_f32(in1_data, node->inputs[0], fp ? fp->dim : 0, out_data);
        }
        break;
    }

    case UOP_FLATTEN: {
        if (!in1_data)
            return -1;
        memcpy(out_data, in1_data, out->numel * sizeof(float));
        break;
    }

    case UOP_UNFLATTEN: {
        if (!in1_data)
            return -1;
        memcpy(out_data, in1_data, out->numel * sizeof(float));
        break;
    }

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

        UNARY_CASE(UOP_ERFC, erfcf(x))

    case UOP_TILE: {
        if (!in1_data)
            return -1;
        TileParams* tp = (TileParams*)node->params;
        Tensor* inp    = node->inputs[0];

        if (inp->ndim == 1) {
            int n    = inp->shape[0];
            int reps = tp->repeats[0];
            for (int r = 0; r < reps; r++)
                memcpy(out_data + r * n, in1_data, (size_t)n * sizeof(float));
        } else if (inp->ndim == 2) {
            int rows = inp->shape[0], cols = inp->shape[1];
            int rreps = tp->repeats[0], creps = tp->repeats[1];
            int out_cols = cols * creps;
            for (int rr = 0; rr < rreps; rr++) {
                for (int r = 0; r < rows; r++) {
                    for (int cr = 0; cr < creps; cr++) {
                        memcpy(out_data + (rr * rows + r) * out_cols + cr * cols,
                               in1_data + r * cols, (size_t)cols * sizeof(float));
                    }
                }
            }
        } else {
            for (size_t i = 0; i < out->numel; i++) {
                size_t src_idx   = 0;
                size_t remaining = i;
                size_t in_stride = 1;
                for (int d = out->ndim - 1; d >= 0; d--) {
                    int coord = (int)(remaining % (size_t)out->shape[d]);
                    remaining /= (size_t)out->shape[d];
                    int in_coord = coord % inp->shape[d];
                    src_idx += (size_t)in_coord * in_stride;
                    in_stride *= (size_t)inp->shape[d];
                }
                out_data[i] = in1_data[src_idx];
            }
        }
        break;
    }

    case UOP_REPEAT_INTERLEAVE: {
        if (!in1_data)
            return -1;
        {
            RepeatInterleaveParams* rip = (RepeatInterleaveParams*)node->params;
            repeat_interleave_axis_f32(in1_data, node->inputs[0], rip ? rip->repeats : 1,
                                       rip ? rip->dim : 0, out_data);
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

    case UOP_SHRINK: {
        if (!in1_data)
            return -1;
        ShrinkParams* sp = (ShrinkParams*)node->params;
        Tensor* inp      = node->inputs[0];

        if (inp->ndim == 1) {
            int start = sp->starts[0];
            int len   = sp->ends[0] - start;
            memcpy(out_data, in1_data + start, (size_t)len * sizeof(float));
        } else if (inp->ndim == 2) {
            int in_cols = inp->shape[1];
            int r_start = sp->starts[0], c_start = sp->starts[1];
            int out_rows = sp->ends[0] - r_start, out_cols = sp->ends[1] - c_start;
            for (int r = 0; r < out_rows; r++)
                memcpy(out_data + r * out_cols, in1_data + (r_start + r) * in_cols + c_start,
                       (size_t)out_cols * sizeof(float));
        } else if (inp->ndim <= 16) {
            int nd = inp->ndim;
            size_t in_str[16];
            size_t st = 1;
            for (int d = nd - 1; d >= 0; d--) {
                in_str[d] = st;
                st *= (size_t)inp->shape[d];
            }
            for (size_t i = 0; i < out->numel; i++) {
                size_t rem = i, src = 0;
                for (int d = nd - 1; d >= 0; d--) {
                    int osz = out->shape[d];
                    int c   = (int)(rem % (size_t)osz);
                    rem /= (size_t)osz;
                    src += (size_t)(sp->starts[d] + c) * in_str[d];
                }
                out_data[i] = in1_data[src];
            }
        }
        break;
    }

    case UOP_LOGCUMSUMEXP: {
        if (!in1_data)
            return -1;
        {
            CumsumParams* cp = (CumsumParams*)node->params;
            int dim          = cp ? cp->dim : (node->inputs[0]->ndim - 1);
            cum_axis_f32(in1_data, node->inputs[0], dim, out_data, CAX_LOGSUMEXP);
        }
        break;
    }

    case UOP_RELU:
        if (!in1_data)
            return -1;
        if (in1_numel == out->numel) {
            for (size_t i = 0; i < out->numel; i++) {
                float x     = in1_data[i];
                out_data[i] = x < 0.0f ? 0.0f : x;
            }
        } else {
            for (size_t i = 0; i < out->numel; i++) {
                float x     = in1_data[i % in1_numel];
                out_data[i] = x < 0.0f ? 0.0f : x;
            }
        }
        break;

        UNARY_CASE(UOP_RELU6, isnan(x) ? x : fminf(fmaxf(x, 0.0f), 6.0f))

    case UOP_HARD_SIGMOID:
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = (in1_data[i % in1_numel] + 3.0f) / 6.0f;
            out_data[i] = isnan(x) ? x : fminf(fmaxf(x, 0.0f), 1.0f);
        }
        break;

        UNARY_CASE(UOP_HARD_TANH, isnan(x) ? x : fminf(fmaxf(x, -1.0f), 1.0f))

    case UOP_CELU: {
        if (!in1_data)
            return -1;
        ClampParams* cp = (ClampParams*)node->params;
        float alpha     = cp ? cp->min_val : 1.0f;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = in1_data[i % in1_numel];
            out_data[i] = x > 0.0f ? x : alpha * (expf(x / alpha) - 1.0f);
        }
        break;
    }

    case UOP_QUICK_GELU:
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = in1_data[i % in1_numel];
            float sig   = 1.0f / (1.0f + expf(-1.702f * x));
            out_data[i] = x * sig;
        }
        break;

    case UOP_SOFTPLUS:
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = in1_data[i % in1_numel];
            out_data[i] = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
        }
        break;

        UNARY_CASE(UOP_SOFTSIGN, x / (1.0f + fabsf(x)))

    case UOP_LOGSIGMOID:
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            float x = in1_data[i % in1_numel];

            out_data[i] = fminf(x, 0.0f) - log1pf(expf(-fabsf(x)));
        }
        break;

    case UOP_ELU: {
        if (!in1_data)
            return -1;
        ClampParams* cp = (ClampParams*)node->params;
        float alpha     = cp ? cp->min_val : 1.0f;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = in1_data[i % in1_numel];
            out_data[i] = x > 0.0f ? x : alpha * (expf(x) - 1.0f);
        }
        break;
    }

    case UOP_SELU: {
        if (!in1_data)
            return -1;
        const float selu_alpha = 1.6732632423543772f;
        const float selu_scale = 1.0507009873554805f;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = in1_data[i % in1_numel];
            out_data[i] = selu_scale * (x > 0.0f ? x : selu_alpha * (expf(x) - 1.0f));
        }
        break;
    }

    case UOP_MISH:
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            float x     = in1_data[i % in1_numel];
            float sp    = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
            out_data[i] = x * tanhf(sp);
        }
        break;

        UNARY_CASE(UOP_SILU, x / (1.0f + expf(-x)))

    case UOP_HARDSWISH:
        if (!in1_data)
            return -1;
        for (size_t i = 0; i < out->numel; i++) {
            float x = in1_data[i % in1_numel];
            if (x >= 3.0f)
                out_data[i] = x;
            else if (x <= -3.0f)
                out_data[i] = 0.0f;
            else
                out_data[i] = x * (x + 3.0f) / 6.0f;
        }
        break;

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
        diagonal_nd_f32(in1_data, inp, out, dp ? dp->offset : 0, dp ? dp->dim1 : 0,
                        dp ? dp->dim2 : 1, out_data);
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

        if (ndim_in == 1) {
            for (int w = 0; w < num_windows; w++) {
                for (int k = 0; k < ks; k++) {
                    out_data[w * ks + k] = in1_data[w * stride + k];
                }
            }
        } else if (ndim_in == 2) {
            int N = node->inputs[0]->shape[0];
            for (int n = 0; n < N; n++) {
                for (int w = 0; w < num_windows; w++) {
                    for (int k = 0; k < ks; k++) {
                        out_data[(n * num_windows + w) * ks + k] =
                            in1_data[n * last_dim + w * stride + k];
                    }
                }
            }
        } else {
            size_t batch_size = 1;
            for (int d = 0; d < ndim_in - 1; d++)
                batch_size *= (size_t)node->inputs[0]->shape[d];
            for (size_t b = 0; b < batch_size; b++) {
                for (int w = 0; w < num_windows; w++) {
                    for (int k = 0; k < ks; k++) {
                        out_data[(b * (size_t)num_windows + w) * ks + k] =
                            in1_data[b * (size_t)last_dim + w * stride + k];
                    }
                }
            }
        }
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
        memset(out_data, 0, out->numel * sizeof(float));
        for (size_t b = 0; b < batch; b++)
            for (int w = 0; w < nw; w++)
                for (int k = 0; k < ks; k++)
                    out_data[b * (size_t)L + (size_t)(w * stride + k)] +=
                        in1_data[(b * (size_t)nw + w) * ks + k];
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
        size_t outer = 1, inner = 1;
        for (int d = 0; d < dim; d++)
            outer *= (size_t)src->shape[d];
        for (int d = dim + 1; d < src->ndim; d++)
            inner *= (size_t)src->shape[d];
        size_t src_dim = (size_t)src->shape[dim];
        size_t out_dim = (size_t)sp->dim_size;
        memset(out_data, 0, out->numel * sizeof(float));
        for (size_t o = 0; o < outer; o++)
            for (size_t j = 0; j < src_dim; j++) {
                int idx = cml_index_read(idx_tensor, dim == 0 ? j : (o * src_dim + j));
                if (idx < 0 || idx >= (int)out_dim)
                    continue;
                for (size_t k = 0; k < inner; k++)
                    out_data[(o * out_dim + (size_t)idx) * inner + k] +=
                        src_data[(o * src_dim + j) * inner + k];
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
            if (cpu_conv2d_generic(node, out->dtype) == 0) {
                node->is_executed = true;
                out->is_executed  = true;
                return 0;
            }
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
        if (p && wino_ok && conv_blas && conv_blas->initialized && ch_per_group_in >= 16 &&
            kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 &&
            dilation_w == 1) {
            int ret =
                winograd_conv2d_blas(conv_blas, in1_data, in2_data, bias_data, out_data, batch,
                                     in_channels, out_channels, in_h, in_w, pad_h, pad_w, groups);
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
                    if (fast_im2col) {
                        for (int ic = 0; ic < ch_per_group_in; ic++) {
                            int ic_abs = g * ch_per_group_in + ic;
                            const float* in_ch =
                                in1_data + ((size_t)b * in_channels + ic_abs) * (in_h * in_w);
                            for (int kh_i = 0; kh_i < kernel_h; kh_i++) {
                                for (int kw_i = 0; kw_i < kernel_w; kw_i++) {
                                    size_t col_row =
                                        ((size_t)ic * kernel_h + kh_i) * kernel_w + kw_i;
                                    float* col_dst = col_buf + col_row * col_w;
                                    for (int oh_i = 0; oh_i < out_h; oh_i++) {
                                        memcpy(col_dst + oh_i * out_w,
                                               in_ch + (oh_i + kh_i) * in_w + kw_i,
                                               (size_t)out_w * sizeof(float));
                                    }
                                }
                            }
                        }
                    } else {
                        for (int ic = 0; ic < ch_per_group_in; ic++) {
                            int ic_abs = g * ch_per_group_in + ic;
                            for (int kh_i = 0; kh_i < kernel_h; kh_i++) {
                                for (int kw_i = 0; kw_i < kernel_w; kw_i++) {
                                    size_t col_row =
                                        ((size_t)ic * kernel_h + kh_i) * kernel_w + kw_i;
                                    for (int oh_i = 0; oh_i < out_h; oh_i++) {
                                        for (int ow_i = 0; ow_i < out_w; ow_i++) {
                                            int ih = oh_i * stride_h - pad_h + kh_i * dilation_h;
                                            int iw = ow_i * stride_w - pad_w + kw_i * dilation_w;
                                            size_t col_col = (size_t)oh_i * out_w + ow_i;
                                            if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                                                size_t in_idx = ((size_t)b * in_channels + ic_abs) *
                                                                    (in_h * in_w) +
                                                                ih * in_w + iw;
                                                col_buf[col_row * col_w + col_col] =
                                                    in1_data[in_idx];
                                            } else {
                                                col_buf[col_row * col_w + col_col] = 0.0f;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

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

    case UOP_RESHAPE:
        if (!in1_data)
            return -1;
        if (out_data == in1_data) {
        } else if (in1_numel == out->numel) {
            memcpy(out_data, in1_data, out->numel * sizeof(float));
        } else {
            for (size_t i = 0; i < out->numel; i++)
                out_data[i] = in1_data[i % in1_numel];
        }
        break;

    case UOP_EXPAND: {
        if (!in1_data)
            return -1;
        out_data = unview_output(out, in1_data);
        if (!out_data)
            return -1;
        if (in1_numel == out->numel) {
            if (out_data != in1_data)
                memcpy(out_data, in1_data, out->numel * sizeof(float));
        } else {
            fast_broadcast_f32(out_data, in1_data, node->inputs[0], out);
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
            float a     = in1_data[BROADCAST_IDX(node->inputs[0], out, i)];
            float b     = in2_data[BROADCAST_IDX(node->inputs[1], out, i)];
            float t     = t_data ? t_data[BROADCAST_IDX(node->inputs[2], out, i)] : t_scalar;
            out_data[i] = a + t * (b - a);
        }
        break;
    }

    case UOP_STRIDE: {
        if (!in1_data)
            return -1;
        StrideParams* sp = node->params ? (StrideParams*)node->params : NULL;
        if (sp && sp->new_strides && sp->num_dims == out->ndim) {
            for (size_t i = 0; i < out->numel; i++) {
                size_t src = 0;
                size_t rem = i;
                for (int d = out->ndim - 1; d >= 0; d--) {
                    size_t coord = rem % (size_t)out->shape[d];
                    rem /= (size_t)out->shape[d];
                    src += coord * (size_t)sp->new_strides[d];
                }
                out_data[i] = (src < in1_numel) ? in1_data[src] : 0.0f;
            }
        } else {
            size_t n = out->numel < in1_numel ? out->numel : in1_numel;
            memcpy(out_data, in1_data, n * sizeof(float));
        }
        break;
    }

    case UOP_SLICE: {
        if (!in1_data)
            return -1;
        out_data = unview_output(out, in1_data);
        if (!out_data)
            return -1;
        SliceParams* sp = node->params ? (SliceParams*)node->params : NULL;
        if (!sp || !sp->start || !sp->end) {
            size_t n = out->numel < in1_numel ? out->numel : in1_numel;
            memcpy(out_data, in1_data, n * sizeof(float));
            break;
        }
        Tensor* in = node->inputs[0];
        for (size_t i = 0; i < out->numel; i++) {
            size_t src;
            out_data[i] = cml_slice_src(in, in, out, sp, i, &src) ? in1_data[src] : 0.0f;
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

    case UOP_MESHGRID: {
        if (!in1_data)
            return -1;
        size_t n      = node->inputs[0]->numel;
        size_t repeat = out->numel / (n > 0 ? n : 1);
        for (size_t r = 0; r < repeat; r++)
            memcpy(out_data + r * n, in1_data, n * sizeof(float));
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

    case UOP_GRU_CELL: {
        float *ihtmp, *hhtmp, *hdtmp, *otmp;
        if (node->num_inputs < 3)
            return -1;
        const float* ih = fused_f32_in(node->inputs[0], &ihtmp);
        const float* hh = fused_f32_in(node->inputs[1], &hhtmp);
        const float* hd = fused_f32_in(node->inputs[2], &hdtmp);
        float* out_f    = fused_f32_out(out, &otmp);
        if (!ih || !hh || !hd || !out_f) {
            cml_free(ihtmp);
            cml_free(hhtmp);
            cml_free(hdtmp);
            cml_free(otmp);
            return -1;
        }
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(ihtmp);
        cml_free(hhtmp);
        cml_free(hdtmp);
        cml_free(otmp);
        break;
    }

    case UOP_GRU_CELL_BWD: {
        float *gtmp, *ihtmp, *hhtmp, *hdtmp, *otmp;
        if (node->num_inputs < 4)
            return -1;
        const float* g  = fused_f32_in(node->inputs[0], &gtmp);
        const float* ih = fused_f32_in(node->inputs[1], &ihtmp);
        const float* hh = fused_f32_in(node->inputs[2], &hhtmp);
        const float* hd = fused_f32_in(node->inputs[3], &hdtmp);
        float* out_f    = fused_f32_out(out, &otmp);
        if (!g || !ih || !hh || !hd || !out_f) {
            cml_free(gtmp);
            cml_free(ihtmp);
            cml_free(hhtmp);
            cml_free(hdtmp);
            cml_free(otmp);
            return -1;
        }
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gtmp);
        cml_free(ihtmp);
        cml_free(hhtmp);
        cml_free(hdtmp);
        cml_free(otmp);
        break;
    }

    case UOP_LSTM_CELL: {
        float *gatmp, *cptmp, *otmp;
        if (node->num_inputs < 2)
            return -1;
        const float* ga = fused_f32_in(node->inputs[0], &gatmp);
        const float* cp = fused_f32_in(node->inputs[1], &cptmp);
        float* out_f    = fused_f32_out(out, &otmp);
        if (!ga || !cp || !out_f) {
            cml_free(gatmp);
            cml_free(cptmp);
            cml_free(otmp);
            return -1;
        }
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gatmp);
        cml_free(cptmp);
        cml_free(otmp);
        break;
    }

    case UOP_LSTM_CELL_BWD: {
        float *gptmp, *gatmp, *cptmp, *otmp;
        if (node->num_inputs < 3)
            return -1;
        const float* gp = fused_f32_in(node->inputs[0], &gptmp);
        const float* ga = fused_f32_in(node->inputs[1], &gatmp);
        const float* cp = fused_f32_in(node->inputs[2], &cptmp);
        float* out_f    = fused_f32_out(out, &otmp);
        if (!gp || !ga || !cp || !out_f) {
            cml_free(gptmp);
            cml_free(gatmp);
            cml_free(cptmp);
            cml_free(otmp);
            return -1;
        }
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gptmp);
        cml_free(gatmp);
        cml_free(cptmp);
        cml_free(otmp);
        break;
    }

    case UOP_RNN_CELL: {
        float *ihtmp, *hhtmp, *otmp;
        const float* ih = fused_f32_in(node->inputs[0], &ihtmp);
        const float* hh = fused_f32_in(node->inputs[1], &hhtmp);
        float* out_f    = fused_f32_out(out, &otmp);
        if (!ih || !hh || !out_f) {
            cml_free(ihtmp);
            cml_free(hhtmp);
            cml_free(otmp);
            return -1;
        }
        for (size_t i = 0; i < out->numel; i++)
            out_f[i] = tanhf(ih[i] + hh[i]);
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(ihtmp);
        cml_free(hhtmp);
        cml_free(otmp);
        break;
    }

    case UOP_RNN_CELL_BWD: {
        float *gtmp, *htmp, *otmp;
        const float* g = fused_f32_in(node->inputs[0], &gtmp);
        const float* h = fused_f32_in(node->inputs[1], &htmp);
        float* out_f   = fused_f32_out(out, &otmp);
        if (!g || !h || !out_f) {
            cml_free(gtmp);
            cml_free(htmp);
            cml_free(otmp);
            return -1;
        }
        for (size_t i = 0; i < out->numel; i++)
            out_f[i] = g[i] * (1.0f - h[i] * h[i]);
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gtmp);
        cml_free(htmp);
        cml_free(otmp);
        break;
    }

    case UOP_LAYERNORM: {
        LayerNormUOpParams* p = (LayerNormUOpParams*)node->params;
        bool want_gm          = node->num_inputs >= 3 && node->inputs[1];
        bool want_bt          = node->num_inputs >= 3 && node->inputs[2];
        float *xtmp, *gmtmp = NULL, *bttmp = NULL, *otmp;
        const float* x  = fused_f32_in(node->inputs[0], &xtmp);
        const float* gm = want_gm ? fused_f32_in(node->inputs[1], &gmtmp) : NULL;
        const float* bt = want_bt ? fused_f32_in(node->inputs[2], &bttmp) : NULL;
        float* out_f    = fused_f32_out(out, &otmp);
        if (!x || !p || !out_f || (want_gm && !gm) || (want_bt && !bt)) {
            cml_free(xtmp);
            cml_free(gmtmp);
            cml_free(bttmp);
            cml_free(otmp);
            return -1;
        }
        int D       = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        size_t rows = node->inputs[0]->numel / (size_t)D;
        for (size_t r = 0; r < rows; r++) {
            const float* xr = x + r * D;
            float* yr       = out_f + r * D;
            float mean      = 0.0f;
            for (int j = 0; j < D; j++)
                mean += xr[j];
            mean /= (float)D;
            float var = 0.0f;
            for (int j = 0; j < D; j++) {
                float d = xr[j] - mean;
                var += d * d;
            }
            var /= (float)D;
            float inv = 1.0f / sqrtf(var + p->eps);
            for (int j = 0; j < D; j++) {
                float xh = (xr[j] - mean) * inv;
                yr[j]    = gm ? xh * gm[j] + (bt ? bt[j] : 0.0f) : xh;
            }
        }
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(xtmp);
        cml_free(gmtmp);
        cml_free(bttmp);
        cml_free(otmp);
        break;
    }

    case UOP_LAYERNORM_BWD: {
        LayerNormUOpParams* p = (LayerNormUOpParams*)node->params;
        bool want_gm          = node->num_inputs >= 3 && node->inputs[2];
        float *gtmp, *xtmp, *gmtmp = NULL, *otmp;
        const float* g  = fused_f32_in(node->inputs[0], &gtmp);
        const float* x  = fused_f32_in(node->inputs[1], &xtmp);
        const float* gm = want_gm ? fused_f32_in(node->inputs[2], &gmtmp) : NULL;
        float* out_f    = fused_f32_out(out, &otmp);
        if (!g || !x || !p || !out_f || (want_gm && !gm)) {
            cml_free(gtmp);
            cml_free(xtmp);
            cml_free(gmtmp);
            cml_free(otmp);
            return -1;
        }
        int D         = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        size_t rows   = node->inputs[1]->numel / (size_t)D;
        float* dx     = out_f;
        float* dgamma = out_f + rows * (size_t)D;
        float* dbeta  = dgamma + D;
        for (int j = 0; j < D; j++) {
            dgamma[j] = 0.0f;
            dbeta[j]  = 0.0f;
        }
        for (size_t r = 0; r < rows; r++) {
            const float* xr = x + r * D;
            const float* gr = g + r * D;
            float* dxr      = dx + r * D;
            float mean      = 0.0f;
            for (int j = 0; j < D; j++)
                mean += xr[j];
            mean /= (float)D;
            float var = 0.0f;
            for (int j = 0; j < D; j++) {
                float d = xr[j] - mean;
                var += d * d;
            }
            var /= (float)D;
            float inv = 1.0f / sqrtf(var + p->eps);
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gtmp);
        cml_free(xtmp);
        cml_free(gmtmp);
        cml_free(otmp);
        break;
    }

    case UOP_RMSNORM: {
        LayerNormUOpParams* p = (LayerNormUOpParams*)node->params;
        float *xtmp, *wtmp, *otmp;
        const float* x = fused_f32_in(node->inputs[0], &xtmp);
        const float* w = fused_f32_in(node->inputs[1], &wtmp);
        float* out_f   = fused_f32_out(out, &otmp);
        if (!x || !w || !p || !out_f) {
            cml_free(xtmp);
            cml_free(wtmp);
            cml_free(otmp);
            return -1;
        }
        int D       = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        size_t rows = node->inputs[0]->numel / (size_t)D;
        for (size_t r = 0; r < rows; r++) {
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(xtmp);
        cml_free(wtmp);
        cml_free(otmp);
        break;
    }

    case UOP_RMSNORM_BWD: {
        LayerNormUOpParams* p = (LayerNormUOpParams*)node->params;
        float *gtmp, *xtmp, *wtmp, *otmp;
        const float* g = fused_f32_in(node->inputs[0], &gtmp);
        const float* x = fused_f32_in(node->inputs[1], &xtmp);
        const float* w = fused_f32_in(node->inputs[2], &wtmp);
        float* out_f   = fused_f32_out(out, &otmp);
        if (!g || !x || !w || !p || !out_f) {
            cml_free(gtmp);
            cml_free(xtmp);
            cml_free(wtmp);
            cml_free(otmp);
            return -1;
        }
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
        if (otmp)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gtmp);
        cml_free(xtmp);
        cml_free(wtmp);
        cml_free(otmp);
        break;
    }

    case UOP_SOFTMAX: {
        float *xtmp, *ytmp;
        const float* x = fused_f32_in(node->inputs[0], &xtmp);
        float* y       = fused_f32_out(out, &ytmp);
        if (!x || !y) {
            cml_free(xtmp);
            cml_free(ytmp);
            return -1;
        }
        int D       = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        size_t rows = node->inputs[0]->numel / (size_t)D;
        for (size_t r = 0; r < rows; r++) {
            const float* xr = x + r * D;
            float* yr       = y + r * D;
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
        if (ytmp)
            cml_cast_buffer(ytmp, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(xtmp);
        cml_free(ytmp);
        break;
    }

    case UOP_SOFTMAX_BWD: {
        float *gtmp, *ytmp2, *dtmp;
        const float* g = fused_f32_in(node->inputs[0], &gtmp);
        const float* y = fused_f32_in(node->inputs[1], &ytmp2);
        float* dxo     = fused_f32_out(out, &dtmp);
        if (!g || !y || !dxo) {
            cml_free(gtmp);
            cml_free(ytmp2);
            cml_free(dtmp);
            return -1;
        }
        int D       = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        size_t rows = node->inputs[1]->numel / (size_t)D;
        for (size_t r = 0; r < rows; r++) {
            const float* gr = g + r * D;
            const float* yr = y + r * D;
            float* dxr      = dxo + r * D;
            float dot       = 0.0f;
            for (int j = 0; j < D; j++)
                dot += gr[j] * yr[j];
            for (int j = 0; j < D; j++)
                dxr[j] = yr[j] * (gr[j] - dot);
        }
        if (dtmp)
            cml_cast_buffer(dtmp, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gtmp);
        cml_free(ytmp2);
        cml_free(dtmp);
        break;
    }

    case UOP_LOG_SOFTMAX: {
        float *xtmp, *ytmp;
        const float* x = fused_f32_in(node->inputs[0], &xtmp);
        float* y       = fused_f32_out(out, &ytmp);
        if (!x || !y) {
            cml_free(xtmp);
            cml_free(ytmp);
            return -1;
        }
        int D       = node->inputs[0]->shape[node->inputs[0]->ndim - 1];
        size_t rows = node->inputs[0]->numel / (size_t)D;
        for (size_t r = 0; r < rows; r++) {
            const float* xr = x + r * D;
            float* yr       = y + r * D;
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
        if (ytmp)
            cml_cast_buffer(ytmp, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(xtmp);
        cml_free(ytmp);
        break;
    }

    case UOP_LOG_SOFTMAX_BWD: {
        float *gtmp, *ytmp2, *dtmp;
        const float* g = fused_f32_in(node->inputs[0], &gtmp);
        const float* y = fused_f32_in(node->inputs[1], &ytmp2);
        float* dxo     = fused_f32_out(out, &dtmp);
        if (!g || !y || !dxo) {
            cml_free(gtmp);
            cml_free(ytmp2);
            cml_free(dtmp);
            return -1;
        }
        int D       = node->inputs[1]->shape[node->inputs[1]->ndim - 1];
        size_t rows = node->inputs[1]->numel / (size_t)D;
        for (size_t r = 0; r < rows; r++) {
            const float* gr = g + r * D;
            const float* yr = y + r * D;
            float* dxr      = dxo + r * D;
            float sum       = 0.0f;
            for (int j = 0; j < D; j++)
                sum += gr[j];
            for (int j = 0; j < D; j++)
                dxr[j] = gr[j] - expf(yr[j]) * sum;
        }
        if (dtmp)
            cml_cast_buffer(dtmp, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(gtmp);
        cml_free(ytmp2);
        cml_free(dtmp);
        break;
    }

    case UOP_SDPA: {
        SDPAUOpParams* p = (SDPAUOpParams*)node->params;
        if (!p)
            return -1;
        if (node->num_inputs < 3 + (p->has_mask ? 1 : 0) + (p->has_bias ? 1 : 0))
            return -1;
        Tensor* mask_t = p->has_mask ? node->inputs[3] : NULL;
        Tensor* bias_t = p->has_bias ? node->inputs[p->has_mask ? 4 : 3] : NULL;
        float *qt, *kt, *vt, *mt = NULL, *bt = NULL, *ot;
        const float* q    = fused_f32_in(node->inputs[0], &qt);
        const float* k    = fused_f32_in(node->inputs[1], &kt);
        const float* v    = fused_f32_in(node->inputs[2], &vt);
        const float* mask = mask_t ? fused_f32_in(mask_t, &mt) : NULL;
        const float* bias = bias_t ? fused_f32_in(bias_t, &bt) : NULL;
        float* out_f      = fused_f32_out(out, &ot);
        if (!q || !k || !v || !out_f || (p->has_mask && !mask) || (p->has_bias && !bias)) {
            cml_free(qt);
            cml_free(kt);
            cml_free(vt);
            cml_free(mt);
            cml_free(bt);
            cml_free(ot);
            return -1;
        }
        int B       = node->inputs[0]->shape[0];
        int H       = node->inputs[0]->shape[1];
        int Sq      = node->inputs[0]->shape[2];
        int Dq      = node->inputs[0]->shape[3];
        int Sk      = node->inputs[1]->shape[2];
        int Dv      = node->inputs[2]->shape[3];
        float scale = p->scale;
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < H; h++) {
                const float* qbh = q + (((size_t)b * H + h) * Sq) * Dq;
                const float* kbh = k + (((size_t)b * H + h) * Sk) * Dq;
                const float* vbh = v + (((size_t)b * H + h) * Sk) * Dv;
                float* obh       = out_f + (((size_t)b * H + h) * Sq) * Dv;
                for (int sq = 0; sq < Sq; sq++) {
                    const float* qr = qbh + (size_t)sq * Dq;
                    float* orow     = obh + (size_t)sq * Dv;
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
                            s += bias[sdpa_bcast_index(bias_t, b, h, sq, sk)];
                        if (mask && mask[sdpa_bcast_index(mask_t, b, h, sq, sk)] != 0.0f)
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
            }
        }
        if (ot)
            cml_cast_buffer(out_f, DTYPE_FLOAT32, out->data, out->dtype, out->numel);
        cml_free(qt);
        cml_free(kt);
        cml_free(vt);
        cml_free(mt);
        cml_free(bt);
        cml_free(ot);
        break;
    }

    case UOP_FUSED_ELEMENTWISE: {
        const FusedElementwiseParams* fp = (const FusedElementwiseParams*)node->params;
        const float* ind[32];
        size_t innum[32];
        int ni = fused_bind(node, fp, 0, false, ind, innum);
        if (ni < 0 || !out_data)
            return -1;
        size_t total = out->numel;
        if (!fused_index_maps_valid(fp, ni, innum, total))
            return -1;
        float* tmp = (float*)cml_malloc((size_t)fp->num_steps * FE_BLK * sizeof(float));
        if (!tmp)
            return -1;
        fused_eval_range(fp, ind, innum, tmp, 0, total, out_data, false);
        cml_free(tmp);
        break;
    }

    default:
        LOG_ERROR("CPU execute: unsupported op type %d (%s)", node->type,
                  uop_type_to_string(node->type));
        return -1;
    }

    if (node->type == UOP_MATMUL && node->params && out->dtype == DTYPE_FLOAT32 && out_data &&
        cml_apply_matmul_epilogue(node, out_data, out->numel) != 0) {
        LOG_ERROR("matmul epilogue: invalid fused params");
        return -1;
    }

    tensor_storage_drop_if_detached(out);
    node->is_executed = true;
    out->is_executed  = true;

    return 0;
}

#undef UNARY_CASE

static size_t g_cpu_exec_calls       = 0;
static size_t g_total_nodes_executed = 0;

static uint64_t g_cpu_exec_last_sig           = 0;
static CMLExecutionPlan* g_cpu_exec_last_plan = NULL;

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
 * @brief Free a lowered program's step array.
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

/**
 * @brief LOWER: collect the graph's nodes into an ordered execution program.
 * @param ir CMLGraph_t decomposed graph
 * @param out CMLExecProgram* program to fill
 * @return int 0 on success, -1 on allocation failure
 */
static int cml_lower_to_program(CMLGraph_t ir, CMLExecProgram* out) {
    size_t n = 0;
    for (struct IRNode* p = ir->head; p; p = p->next)
        n++;
    out->steps     = n ? (CMLExecStep*)cml_malloc(n * sizeof(CMLExecStep)) : NULL;
    out->num_steps = 0;
    if (n && !out->steps)
        return -1;
#ifdef CML_HAS_LLVM_BACKEND
    out->jit = cml_ir_use_jit() ? cml_get_llvm_backend() : NULL;
#endif
    for (struct IRNode* p = ir->head; p; p = p->next) {
        CMLExecStep* step = &out->steps[out->num_steps++];
        step->node        = p;
        step->dispatch    = CML_DISPATCH_CPU;
#ifdef CML_HAS_LLVM_BACKEND
        step->kernel = NULL;
        if (out->jit) {
            step->dispatch = CML_DISPATCH_JIT;
            if (p->output && !(p->is_executed && p->output->is_executed) &&
                p->type == UOP_FUSED_ELEMENTWISE)
                step->kernel = cml_aot_compile_fused(p);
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
 * @brief Name a dispatch class for debug output.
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
 * @brief Print one DEBUG>=2 line for an executed step.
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
 * @brief CHECK_NAN: report the first non-finite element of a float output.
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
 * Mark `node` failed so it is not retried and its consumers fail too, logging unless quiet.
 * @param node struct IRNode*
 * @param quiet bool - the cause was already reported
 * @param first_error int* first error slot to fill
 * @return void
 */
static void exec_record_failure(struct IRNode* node, bool quiet, int* first_error) {
    node->exec_failed = true;
    node->is_executed = true;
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
                node->is_executed         = true;
                node->output->is_executed = true;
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
                node->is_executed         = true;
                node->output->is_executed = true;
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
 * Whether this graph signature missed the plan cache recently; records it otherwise, so only
 * repeating graphs get a plan.
 * @param sig uint64_t
 * @return bool
 */
static bool plan_signature_seen_before(uint64_t sig) {
    static uint64_t seen[8];
    static int next;
    for (int i = 0; i < 8; i++)
        if (seen[i] == sig)
            return true;
    seen[next] = sig;
    next       = (next + 1) & 7;
    return false;
}

static __thread int g_exec_depth = 0;

/**
 * Enter an executor scope on this thread (nested realizations then never retire nodes).
 * @return (void)
 */
void cml_ir_exec_enter(void) { g_exec_depth++; }

/**
 * Leave an executor scope entered with cml_ir_exec_enter.
 * @return (void)
 */
void cml_ir_exec_leave(void) {
    if (g_exec_depth > 0)
        g_exec_depth--;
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

    uint64_t sig           = cml_graph_compute_signature(ir);
    CMLGraphCache* cache   = sig ? cml_get_graph_cache() : NULL;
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
        struct IRNode* node = ir->head;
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
    if (cml_lower_to_program(ir, &prog) != 0)
        return -1;
    int rc = cml_run_program(&prog);
    exec_program_free(&prog);
    if (rc != 0)
        return rc;

    if (cache && (!plan || !plan->valid) && plan_signature_seen_before(sig)) {
        CMLExecutionPlan* new_plan = cml_create_execution_plan(ir);
        if (new_plan)
            cml_graph_cache_insert(cache, sig, new_plan);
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

static CMLTinyJit* g_tinyjit = NULL;

/**
 * Replay hits on the process-global TinyJit (opt-in TINYJIT_REPLAY path). Lets a
 * test confirm replay actually engaged rather than only that results are correct.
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

/**
 * Re-run every op node of an already built graph on updated input buffers, without rebuilding or
 * JIT replay.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_reexecute(CMLGraph_t ir) {
    if (!ir)
        return -1;
    cml_ir_clear_executed(ir);
    if (cml_ir_use_fusion_scheduler())
        return cml_ir_execute_fusion(ir);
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
 * Retire dead executed nodes after a top-level run, unless nested, pinned or below the retirement
 * watermark.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void retire_after_execute(CMLGraph_t ir) {
    if (!ir || g_exec_depth > 0 || g_in_jit || ir->node_count < ir->retire_watermark ||
        cml_in_eager_realize() || cml_tinyjit_active() || cml_trace_get_active() ||
        cml_viz_enabled() || ir == cml_ir_get_auto_capture_context())
        return;
    cml_ir_retire_executed(ir);
}

/**
 * Whole-graph CPU execute body: decompose, run the fusion scheduler, then TinyJit or
 * cpu_execute_ir.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int ir_execute_cpu_impl(CMLGraph_t ir) {
    if (!ir) {
        LOG_ERROR("NULL IR passed to cml_ir_execute_cpu");
        return -1;
    }

    cml_ir_decompose(ir);

    if (cml_ir_use_fusion_scheduler()) {
        cml_ir_fuse_elementwise(ir);
        cml_ir_fuse_into_consumers(ir);
    }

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
 * Resolve BACKEND= once via the dispatch parser; returns CML_BACKEND_CPU_FALLBACK when unset or
 * invalid.
 * @param out_backend (CMLBackendType*)
 * @param out_ctx (CMLDispatchContext**)
 * @return (int)
 */
static int ir_resolve_env_backend(CMLBackendType* out_backend, CMLDispatchContext** out_ctx) {
    static int resolved             = 0;
    static CMLBackendType backend   = CML_BACKEND_CPU_FALLBACK;
    static CMLDispatchContext* rctx = NULL;
    if (!resolved) {
        const char* env = getenv("BACKEND");
        if (env) {
            rctx = cml_dispatch_get_global();
            if (rctx && cml_dispatch_set_from_env(rctx) == 0)
                backend = rctx->preferred;
        }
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
 * Top-level execute: decompose, route to a BACKEND= GPU path when requested, else CPU, then
 * retire executed nodes nothing can read again.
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
        if (cml_ir_use_fusion_scheduler()) {
            for (struct IRNode* _n = ir->head; _n; _n = _n->next)
                _n->is_used = false;
            if (dce_mark_cone(target_node) != 0)
                return -1;
            return cml_ir_execute_fusion(ir);
        }
        return cpu_execute_ir(ir);
    }

    if (cml_ir_decompose_pending(ir)) {
        Tensor* target_output = target_node->output;
        cml_ir_decompose(ir);
        if (target_output && target_output->ir_node)
            target_node = target_output->ir_node;
    }

    if (dce_mark_cone(target_node) != 0)
        return -1;

    struct IRNode* node = ir->head;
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
 * Execute only the nodes needed to realize `target_node` (partial-graph materialization), then
 * retire executed nodes nothing can read again.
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
