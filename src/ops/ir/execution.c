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

#define WINO_BLOCK SIMD_PANEL

/**
 * Winograd F(2,3) input transform V = B^T * d * B of WINO_BLOCK tiles at once.
 * @param d (const float[16][WINO_BLOCK])
 * @param V (float*) - point p at V[p * step]
 * @param step (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void wino_f23_input_transform(const float d[16][WINO_BLOCK], float* V,
                                                     size_t step) {
    float t[16][WINO_BLOCK];
    for (int j = 0; j < 4; j++)
        for (int l = 0; l < WINO_BLOCK; l++) {
            t[j][l]      = d[j][l] - d[8 + j][l];
            t[4 + j][l]  = d[4 + j][l] + d[8 + j][l];
            t[8 + j][l]  = d[8 + j][l] - d[4 + j][l];
            t[12 + j][l] = d[4 + j][l] - d[12 + j][l];
        }
    for (int i = 0; i < 16; i += 4) {
        float *v0 = V + (size_t)i * step, *v1 = v0 + step, *v2 = v1 + step, *v3 = v2 + step;
        for (int l = 0; l < WINO_BLOCK; l++)
            v0[l] = t[i][l] - t[i + 2][l];
        for (int l = 0; l < WINO_BLOCK; l++)
            v1[l] = t[i + 1][l] + t[i + 2][l];
        for (int l = 0; l < WINO_BLOCK; l++)
            v2[l] = t[i + 2][l] - t[i + 1][l];
        for (int l = 0; l < WINO_BLOCK; l++)
            v3[l] = t[i + 1][l] - t[i + 3][l];
    }
}

/**
 * Apply the F(2,3) weight transform G along one axis to WINO_BLOCK lanes.
 * @param g (const float*) - 3 inputs, `from` floats apart
 * @param from (size_t)
 * @param u (float*) - 4 outputs, `to` floats apart
 * @param to (size_t)
 * @return (void)
 */
static inline void wino_f23_weight_axis(const float* restrict g, size_t from, float* restrict u,
                                        size_t to) {
    for (size_t l = 0; l < WINO_BLOCK; l++) {
        float a = g[l], b = g[from + l], c = g[2 * from + l];
        u[l]          = a;
        u[to + l]     = 0.5f * (a + b + c);
        u[2 * to + l] = 0.5f * (a - b + c);
        u[3 * to + l] = c;
    }
}

/**
 * Winograd F(2,3) weight transform U = G * g * G^T of up to WINO_BLOCK 3x3 filters at once.
 * @param w (const float*) - filters, nine floats each
 * @param n (size_t)
 * @param U (float*) - point p at U[p * step]
 * @param step (size_t)
 * @return (void)
 */
static void wino_f23_weight_transform(const float* w, size_t n, float* U, size_t step) {
    float g[9 * WINO_BLOCK] = {0}, t[12 * WINO_BLOCK], u[16 * WINO_BLOCK];
    simd_transpose_block_f32(w, 9, g, WINO_BLOCK, n, 9);
    for (size_t j = 0; j < 3; j++)
        wino_f23_weight_axis(g + j * WINO_BLOCK, 3 * WINO_BLOCK, t + j * WINO_BLOCK,
                             3 * WINO_BLOCK);
    for (size_t i = 0; i < 4; i++)
        wino_f23_weight_axis(t + i * 3 * WINO_BLOCK, WINO_BLOCK, u + i * 4 * WINO_BLOCK,
                             WINO_BLOCK);
    for (size_t p = 0; p < 16; p++)
        memcpy(U + p * step, u + p * WINO_BLOCK, n * sizeof(float));
}

/**
 * Winograd F(2,3) output transform Y = A^T * M * A of WINO_BLOCK tiles at once.
 * @param M (const float*) - point p at M[p * step]
 * @param step (size_t)
 * @param Y (float[4][WINO_BLOCK])
 * @return (void)
 */
CML_SIMD_CLONES static void wino_f23_output_transform(const float* M, size_t step,
                                                      float Y[4][WINO_BLOCK]) {
    float t[8][WINO_BLOCK];
    for (int j = 0; j < 4; j++) {
        const float *m0 = M + (size_t)j * step, *m1 = m0 + 4 * step, *m2 = m1 + 4 * step,
                    *m3 = m2 + 4 * step;
        for (int l = 0; l < WINO_BLOCK; l++) {
            t[j][l]     = m0[l] + m1[l] + m2[l];
            t[4 + j][l] = m1[l] - m2[l] - m3[l];
        }
    }
    for (int i = 0; i < 2; i++)
        for (int l = 0; l < WINO_BLOCK; l++) {
            Y[2 * i][l]     = t[4 * i][l] + t[4 * i + 1][l] + t[4 * i + 2][l];
            Y[2 * i + 1][l] = t[4 * i + 1][l] - t[4 * i + 2][l] - t[4 * i + 3][l];
        }
}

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

#define WINO_CHUNK 12
#define WINO_MIN_TILES 8
#define WINO_MIN_CHANNELS 16

typedef struct {
    const float *src, *w, *bias;
    float* dst;
    int in[3], pos[3], k[3], s[3], p[3], d[3];
    size_t batch, groups, ic, oc, in_size, positions, taps, chunk;
} ConvJob;

typedef struct {
    const ConvJob* conv;
    float *U, *V;
    size_t chunks, per_image, tiles_w, tiles, blocks, u_size, v_size;
    atomic_bool failed;
} WinoJob;

/**
 * Transform the filters of one chunk of output channels, stored as [16, WINO_CHUNK, ic].
 * @param wino (const WinoJob*)
 * @param chunk (size_t) - counted over groups
 * @param U (float*)
 * @return (void)
 */
static void wino_load_weights(const WinoJob* wino, size_t chunk, float* U) {
    const ConvJob* j = wino->conv;
    size_t c0 = chunk % wino->chunks * WINO_CHUNK, step = WINO_CHUNK * j->ic;
    for (size_t c = 0; c < WINO_CHUNK && c0 + c < j->oc; c++) {
        const float* w = j->w + (chunk / wino->chunks * j->oc + c0 + c) * j->ic * 9;
        for (size_t i = 0; i < j->ic; i += WINO_BLOCK)
            wino_f23_weight_transform(w + i * 9, j->ic - i < WINO_BLOCK ? j->ic - i : WINO_BLOCK,
                                      U + c * j->ic + i, step);
    }
}

typedef struct {
    size_t count, image[WINO_BLOCK];
    int row[WINO_BLOCK], col[WINO_BLOCK];
} WinoTiles;

/**
 * Locate the output tiles of one block.
 * @param wino (const WinoJob*)
 * @param block (size_t)
 * @return (WinoTiles)
 */
static WinoTiles wino_tiles(const WinoJob* wino, size_t block) {
    WinoTiles at;
    size_t first = block * WINO_BLOCK;
    at.count     = wino->tiles - first < WINO_BLOCK ? wino->tiles - first : WINO_BLOCK;
    for (size_t t = 0; t < at.count; t++) {
        size_t tile = (first + t) % wino->per_image;
        at.image[t] = (first + t) / wino->per_image;
        at.row[t]   = (int)(tile / wino->tiles_w) * 2;
        at.col[t]   = (int)(tile % wino->tiles_w) * 2;
    }
    return at;
}

/**
 * Transform the input of one block of tiles for every group, stored as [groups, 16, ic, lanes].
 * @param wino (const WinoJob*)
 * @param block (size_t)
 * @param V (float*)
 * @return (void)
 */
static void wino_load_tiles(const WinoJob* wino, size_t block, float* V) {
    const ConvJob* j = wino->conv;
    WinoTiles at     = wino_tiles(wino, block);
    size_t channels  = j->groups * j->ic;
    int H = j->in[1], W = j->in[2];
    for (size_t c = 0; c < channels; c++) {
        float d[16][WINO_BLOCK] = {{0}};
        for (size_t t = 0; t < at.count; t++) {
            int top = at.row[t] - j->p[1], left = at.col[t] - j->p[2];
            const float* plane = j->src + (at.image[t] * channels + c) * j->in_size;
            bool inside        = top >= 0 && left >= 0 && top + 4 <= H && left + 4 <= W;
            for (int p = 0; p < 16; p++) {
                int y = top + p / 4, x = left + p % 4;
                if (inside || (y >= 0 && y < H && x >= 0 && x < W))
                    d[p][t] = plane[(size_t)y * W + x];
            }
        }
        wino_f23_input_transform((const float (*)[WINO_BLOCK])d,
                                 V + (c / j->ic * 16 * j->ic + c % j->ic) * WINO_BLOCK,
                                 j->ic * WINO_BLOCK);
    }
}

/**
 * Multiply one block of transformed tiles by one chunk of transformed filters and write it back.
 * @param wino (const WinoJob*)
 * @param block (size_t)
 * @param chunk (size_t) - counted over groups
 * @param V (const float*) - from wino_load_tiles
 * @param U (const float*) - from wino_load_weights
 * @return (void)
 */
static void wino_multiply(const WinoJob* wino, size_t block, size_t chunk, const float* V,
                          const float* U) {
    const ConvJob* j                      = wino->conv;
    float M[16 * WINO_CHUNK * WINO_BLOCK] = {0};
    size_t group = chunk / wino->chunks, c0 = chunk % wino->chunks * WINO_CHUNK;
    size_t rows = j->oc - c0 < WINO_CHUNK ? j->oc - c0 : WINO_CHUNK;
    int out_h = j->pos[1], out_w = j->pos[2];
    WinoTiles at = wino_tiles(wino, block);
    for (size_t p = 0; p < 16; p++)
        simd_panel_gemm_f32(U + p * WINO_CHUNK * j->ic, j->ic, 1,
                            V + (group * 16 + p) * j->ic * WINO_BLOCK,
                            M + p * WINO_CHUNK * WINO_BLOCK, WINO_BLOCK, rows, j->ic, WINO_BLOCK);
    for (size_t c = 0; c < rows; c++) {
        size_t channel = group * j->oc + c0 + c;
        float bias     = j->bias ? j->bias[channel] : 0.0f;
        float y[4][WINO_BLOCK];
        wino_f23_output_transform(M + c * WINO_BLOCK, WINO_CHUNK * WINO_BLOCK, y);
        for (size_t t = 0; t < at.count; t++) {
            float* plane = j->dst + (at.image[t] * j->groups * j->oc + channel) * j->positions;
            for (int i = 0; i < 2 && at.row[t] + i < out_h; i++)
                for (int k = 0; k < 2 && at.col[t] + k < out_w; k++)
                    plane[(size_t)(at.row[t] + i) * out_w + at.col[t] + k] = y[i * 2 + k][t] + bias;
        }
    }
}

/**
 * Fill the shared transform for units [start, end): tile blocks for V, channel chunks for U.
 * @param data (void*) - WinoJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void wino_shared_task(void* data, size_t start, size_t end) {
    const WinoJob* wino = data;
    for (size_t i = start; i < end; i++)
        if (wino->V)
            wino_load_tiles(wino, i, wino->V + i * wino->v_size);
        else
            wino_load_weights(wino, i, wino->U + i * wino->u_size);
}

/**
 * Convolve units [start, end), channel chunks when V is shared and tile blocks when U is.
 * @param data (void*) - WinoJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void wino_task(void* data, size_t start, size_t end) {
    WinoJob* wino = data;
    float* local  = cml_malloc((wino->V ? wino->u_size : wino->v_size) * sizeof(float));
    if (!local) {
        atomic_store(&wino->failed, true);
        return;
    }
    for (size_t i = start; i < end; i++) {
        if (wino->V) {
            wino_load_weights(wino, i, local);
            for (size_t b = 0; b < wino->blocks; b++)
                wino_multiply(wino, b, i, wino->V + b * wino->v_size, local);
        } else {
            wino_load_tiles(wino, i, local);
            for (size_t c = 0; c < wino->conv->groups * wino->chunks; c++)
                wino_multiply(wino, i, c, local, wino->U + c * wino->u_size);
        }
    }
    cml_free(local);
}

/**
 * Winograd F(2,3) convolution that keeps the smaller operand transformed and streams the other.
 * @param j (const ConvJob*) - unit-stride 3x3 convolution
 * @return (bool) - false when it does not pay off or runs out of memory
 */
static bool conv_winograd(const ConvJob* j) {
    WinoJob wino   = {.conv    = j,
                      .chunks  = (j->oc + WINO_CHUNK - 1) / WINO_CHUNK,
                      .tiles_w = ((size_t)j->pos[2] + 1) / 2,
                      .u_size  = 16 * WINO_CHUNK * j->ic,
                      .v_size  = 16 * WINO_BLOCK * j->ic * j->groups};
    wino.per_image = ((size_t)j->pos[1] + 1) / 2 * wino.tiles_w;
    wino.tiles     = j->batch * wino.per_image;
    if (wino.tiles < WINO_MIN_TILES)
        return false;
    wino.blocks  = (wino.tiles + WINO_BLOCK - 1) / WINO_BLOCK;
    size_t units = j->groups * wino.chunks;
    size_t u_all = units * wino.u_size, v_all = wino.blocks * wino.v_size;
    bool keep_v   = v_all < u_all;
    float* shared = cml_malloc((keep_v ? v_all : u_all) * sizeof(float));
    if (!shared)
        return false;
    *(keep_v ? &wino.V : &wino.U) = shared;
    cpu_parallel(wino_shared_task, &wino, keep_v ? wino.blocks : units, keep_v ? v_all : u_all);
    cpu_parallel(wino_task, &wino, keep_v ? units : wino.blocks, u_all * wino.tiles);
    cml_free(shared);
    return !atomic_load(&wino.failed);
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

#define DEFINE_FIRST_NAN(NAME, T, BITS)                                                            \
    static inline T NAME(T x, T r) {                                                               \
        T quiet  = x + x;                                                                          \
        BITS nan = -(BITS)(x != x), quiet_bits, r_bits;                                            \
        memcpy(&quiet_bits, &quiet, sizeof(quiet));                                                \
        memcpy(&r_bits, &r, sizeof(r));                                                            \
        r_bits = (quiet_bits & nan) | (r_bits & ~nan);                                             \
        memcpy(&r, &r_bits, sizeof(r));                                                            \
        return r;                                                                                  \
    }

DEFINE_FIRST_NAN(first_nan_f32, float, uint32_t)
DEFINE_FIRST_NAN(first_nan_f64, double, uint64_t)

#undef DEFINE_FIRST_NAN

#define CML_FIRST_NAN(x, r) _Generic((x), float: first_nan_f32, double: first_nan_f64)(x, r)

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
CML_SIMD_CLONES static int cpu_binary_generic(UOpType type, const void* in1, size_t s1,
                                              const void* in2, size_t s2, void* out, size_t n,
                                              DType dt) {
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
CML_SIMD_CLONES static int cpu_unary_generic(UOpType type, const void* in, void* out, size_t n,
                                             DType dt) {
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
CML_SIMD_CLONES static void typed_reduce_task(void* data, size_t start, size_t end) {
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

typedef struct {
    const void *a, *b;
    void* c;
    size_t a_stride, b_stride, M, K, N, width;
} IntMatmulJob;

/**
 * Multiply rows [start, end) of an integer matmul, wrapping in the element width.
 * @param data (void*) - IntMatmulJob
 * @param start (size_t) - counted over the batch
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void int_matmul_task(void* data, size_t start, size_t end) {
    const IntMatmulJob* j = data;
#define INT_ROWS(U, WIDE)                                                                          \
    for (size_t r = start; r < end; r++) {                                                         \
        size_t bt = r / j->M, m = r % j->M, K = j->K, N = j->N;                                    \
        const U* a    = (const U*)j->a + bt * j->a_stride + m * K;                                 \
        const U* b    = (const U*)j->b + bt * j->b_stride;                                         \
        U* restrict c = (U*)j->c + r * N;                                                          \
        memset(c, 0, N * sizeof(U));                                                               \
        size_t k = 0;                                                                              \
        for (; k + 4 <= K; k += 4) {                                                               \
            WIDE x = a[k], y = a[k + 1], z = a[k + 2], w = a[k + 3];                               \
            const U* restrict row = b + k * N;                                                     \
            for (size_t n = 0; n < N; n++)                                                         \
                c[n] = (U)(c[n] + x * row[n] + y * row[N + n] + z * row[2 * N + n] +               \
                           w * row[3 * N + n]);                                                    \
        }                                                                                          \
        for (; k < K; k++) {                                                                       \
            WIDE x = a[k];                                                                         \
            for (size_t n = 0; n < N; n++)                                                         \
                c[n] = (U)(c[n] + x * b[k * N + n]);                                               \
        }                                                                                          \
    }
    switch (j->width) {
    case 1:
        INT_ROWS(uint8_t, uint32_t)
        break;
    case 2:
        INT_ROWS(uint16_t, uint32_t)
        break;
    case 4:
        INT_ROWS(uint32_t, uint32_t)
        break;
    default:
        INT_ROWS(uint64_t, uint64_t)
        break;
    }
#undef INT_ROWS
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
    if (cml_dtype_is_int(dt) && dt != DTYPE_BOOL) {
        IntMatmulJob job = {A, B, C, a_stride, b_stride, M, K, N, cml_dtype_size(dt)};
        size_t rows      = (size_t)batch * (size_t)M;
        if (rows && N)
            cpu_parallel(int_matmul_task, &job, rows, rows * (size_t)K * (size_t)N);
        return 0;
    }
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
    default:
        return -1;
    }
#undef CML_MATMUL_T
#undef CML_MATMUL
}

/**
 * Run direct integer conv2d with groups, stride, padding, dilation and bias.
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
#define FUSED_MAX_STEPS 256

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
            if (run == bs && step == 1)
                return p;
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
        CML_SIMD_LOOP                                                                              \
        for (int j = 0; j < bs; j++)                                                               \
            dst[j] = (expr);                                                                       \
        break;

#define FUSED_ARITH(uop, finite, nan)                                                              \
    case uop: {                                                                                    \
        int nans = (dst == pa || dst == pb) && block_has_nan(pa, pb, bs);                          \
        if (!nans) {                                                                               \
            CML_SIMD_LOOP                                                                          \
            for (int j = 0; j < bs; j++) {                                                         \
                float a = pa[j], b = pb[j];                                                        \
                nans |= __builtin_isunordered(a, b) != 0;                                          \
                dst[j] = (finite);                                                                 \
            }                                                                                      \
        }                                                                                          \
        if (nans)                                                                                  \
            for (int j = 0; j < bs; j++) {                                                         \
                float a = pa[j], b = pb[j];                                                        \
                dst[j] = a != a ? a + a : (nan);                                                   \
            }                                                                                      \
        break;                                                                                     \
    }

/**
 * Whether either operand block holds a NaN, whose payload depends on the operand order.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (int)
 * @return (bool)
 */
CML_SIMD_CLONES static bool block_has_nan(const float* a, const float* b, int n) {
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
CML_SIMD_CLONES static void fused_eval_block(UOpType t, const float* pa, const float* pb,
                                             const float* pc, float k, float* dst, int bs) {
    switch (t) {
        FUSED_ARITH(UOP_ADD, a + b, a + b)
        FUSED_ARITH(UOP_SUB, a - b, b != b ? b + b : a - b)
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
    case UOP_COS:
        simd_cos_f32(pa, dst, (size_t)bs);
        break;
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
 * dst[j] = x[j] cmp y[j] ? a[j] : b[j] over a block of `bs` floats.
 * @param cmp (UOpType) - a comparison
 * @param x (const float*)
 * @param y (const float*)
 * @param a (const float*)
 * @param b (const float*)
 * @param dst (float*)
 * @param bs (int)
 * @return (void)
 */
CML_SIMD_CLONES static void fused_select_block(UOpType cmp, const float* x, const float* y,
                                               const float* a, const float* b, float* dst, int bs) {
#define SELECT_CASE(uop, op)                                                                       \
    case uop:                                                                                      \
        CML_SIMD_LOOP                                                                              \
        for (int j = 0; j < bs; j++) {                                                             \
            float yes = a[j], no = b[j];                                                           \
            dst[j] = x[j] op y[j] ? yes : no;                                                      \
        }                                                                                          \
        break;
    switch (cmp) {
        SELECT_CASE(UOP_CMPLT, <)
        SELECT_CASE(UOP_CMPLE, <=)
        SELECT_CASE(UOP_CMPGT, >)
        SELECT_CASE(UOP_CMPGE, >=)
        SELECT_CASE(UOP_CMPEQ, ==)
    default:
        SELECT_CASE(UOP_CMPNE, !=)
    }
#undef SELECT_CASE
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
    if (!fp || fp->num_steps <= 0 || fp->num_steps > FUSED_MAX_STEPS || ne < 0 || ne > 32 ||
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

typedef struct {
    const FusedElementwiseParams* fp;
    const float* const* ind;
    const size_t* innum;
    float* tmp;
    int filled;
    bool folded[FUSED_MAX_STEPS];
} FusedRun;

/**
 * Whether a fused operand names an earlier step rather than an input or the accumulator.
 * @param fp (const FusedElementwiseParams*)
 * @param ref (int)
 * @return (bool)
 */
static inline bool fused_ref_is_step(const FusedElementwiseParams* fp, int ref) {
    return ref < 0 && ref >= -fp->num_steps;
}

/**
 * Prepare to run a fused program, folding each comparison read only by one WHERE into it.
 * @param fp (const FusedElementwiseParams*)
 * @param ind (const float* const*)
 * @param innum (const size_t*)
 * @param tmp (float*) - FE_BLK floats per step
 * @return (FusedRun)
 */
static FusedRun fused_run_start(const FusedElementwiseParams* fp, const float* const* ind,
                                const size_t* innum, float* tmp) {
    FusedRun run              = {.fp = fp, .ind = ind, .innum = innum, .tmp = tmp};
    int uses[FUSED_MAX_STEPS] = {0};
    for (int s = 0; s < fp->num_steps; s++) {
        int refs[3] = {fp->a[s], fp->b[s], fp->c[s]};
        for (int k = 0; k < 3; k++)
            if (fused_ref_is_step(fp, refs[k]))
                uses[-refs[k] - 1]++;
    }
    for (int s = 0; s < fp->num_steps; s++)
        if (fp->op[s] == UOP_WHERE && fused_ref_is_step(fp, fp->a[s])) {
            int mask         = -fp->a[s] - 1;
            run.folded[mask] = uses[mask] == 1 && is_comparison_op(fp->op[mask]);
        }
    return run;
}

/**
 * Run every fused step over one block starting at flat index i0, writing the last step to dst.
 * @param run (FusedRun*)
 * @param i0 (size_t)
 * @param bs (int)
 * @param acc (const float*)
 * @param dst (float*)
 * @return (void)
 */
static void fused_run_block(FusedRun* run, size_t i0, int bs, const float* acc, float* dst) {
    const FusedElementwiseParams* fp = run->fp;
    float splat[4][FE_BLK];
#define OPERAND(ref, slot)                                                                         \
    ((ref) == MATMUL_ACC_REF ? acc                                                                 \
                             : fused_operand_block(ref, run->ind, run->innum, run->tmp, i0, bs,    \
                                                   splat[slot], fp->in_map))
    int last = fp->num_steps - 1;
    for (int s = 0; s <= last; s++) {
        float* out = s == last ? dst : run->tmp + (size_t)s * FE_BLK;
        if (run->folded[s] || (fp->op[s] == UOP_FILL && s != last && bs <= run->filled))
            continue;
        const float *pb = OPERAND(fp->b[s], 1), *pc = OPERAND(fp->c[s], 2);
        int mask = fp->op[s] == UOP_WHERE && fused_ref_is_step(fp, fp->a[s]) ? -fp->a[s] - 1 : s;
        int from = run->folded[mask] ? mask : s;
        const float* pa = OPERAND(fp->a[from], 0);
        if (from != s)
            fused_select_block(fp->op[from], pa, OPERAND(fp->b[from], 3), pb, pc, out, bs);
        else
            fused_eval_block(fp->op[s], pa, pb, pc, fp->konst[s], out, bs);
    }
#undef OPERAND
    run->filled = bs > run->filled ? bs : run->filled;
}

/**
 * Evaluate a fused program over flat indices [start, start + n) into dst, block by block.
 * @param run (FusedRun*)
 * @param start (size_t)
 * @param n (size_t)
 * @param dst (float*)
 * @param dst_is_acc (bool)
 * @return (void)
 */
static void fused_eval_range(FusedRun* run, size_t start, size_t n, float* dst, bool dst_is_acc) {
    for (size_t j = 0; j < n; j += FE_BLK) {
        int bs = (int)((n - j) < FE_BLK ? (n - j) : (size_t)FE_BLK);
        fused_run_block(run, start + j, bs, dst_is_acc ? dst + j : NULL, dst + j);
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
    FusedRun run = fused_run_start(job->fp, job->ind, job->innum, tmp);
    fused_eval_range(&run, i0, i1 - i0, job->out + i0, job->epilogue);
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
CML_SIMD_CLONES static float max_run_f32(const float* in, size_t len) {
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
CML_SIMD_CLONES static void reduce_slab_f32(UOpType t, const float* in, size_t len, size_t w,
                                            size_t stride, float* out) {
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
    float* slab  = tmp + scratch;
    FusedRun run = fused_run_start(fp, j->ind, j->innum, tmp);
    for (size_t b = start; b < end; b++) {
        size_t o = b / j->blocks, c0 = b % j->blocks * width;
        size_t w = inner - c0 < width ? inner - c0 : width;
        if (w == inner)
            fused_eval_range(&run, o * len * inner, len * inner, slab, false);
        else
            for (size_t r = 0; r < len; r++)
                fused_eval_range(&run, (o * len + r) * inner + c0, w, slab + r * w, false);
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
    FusedRun run;
    if (tmp)
        run = fused_run_start(fp, j->pro->ind, j->pro->innum, tmp);
    for (size_t k = start; k < end; k++) {
        size_t at = j->at[k], n = j->at[k + 1] - at;
        const float* in = tmp ? tmp + scratch : j->in + at;
        if (tmp)
            fused_eval_range(&run, at, n, tmp + scratch, false);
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
CML_SIMD_CLONES static void exp_shifted(const float* in, float* out, size_t n, float top) {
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
CML_SIMD_CLONES static void softmax_lanes_task(void* data, size_t start, size_t end) {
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
CML_SIMD_CLONES static void arg_lanes(const float* in, size_t len, size_t w, size_t stride,
                                      bool largest, float* restrict best, uint32_t* restrict at) {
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
 * @param stride (size_t) - elements between rows; 1 unless lanes are adjacent
 * @param step (size_t) - elements between lanes
 * @param out (float*)
 * @return (void)
 */
CML_SIMD_CLONES static void fold_lanes(UOpType t, const float* in, size_t len, size_t w,
                                       size_t stride, size_t step, float* out) {
    enum { ROWS = 64 };
    double acc[LANE_BLOCK], aux[LANE_BLOCK] = {0};
    float tmp[ROWS * LANE_GATHER];
    bool centred = t == UOP_LOGSUMEXP || t == UOP_VAR || t == UOP_STD;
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
    for (int pass = 0; pass < 2; pass++) {
        for (size_t r = 0; r < len; r++) {
            const float* row = in + r * stride;
            if (step != 1 && w > 1) {
                size_t at = r % ROWS, rows = len - r < ROWS ? len - r : ROWS;
                if (at == 0)
                    simd_transpose_block_f32(row, step, tmp, LANE_GATHER, w, rows);
                row = tmp + at * LANE_GATHER;
            }
            switch (t) {
            case UOP_PROD:
                LANES(pass == 0, acc[c] *= v)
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
        int nan = 0;
        for (size_t c = 0; c < w; c++)
            nan |= acc[c] != acc[c];
        if (!centred && !(t == UOP_PROD && nan))
            break;
        for (size_t c = 0; c < w && pass == 0 && t != UOP_LOGSUMEXP; c++)
            acc[c] = t == UOP_PROD ? 1.0 : acc[c] / (double)len;
    }
#undef LANES
    for (size_t c = 0; c < w; c++) {
        double v = aux[c] / (double)len;
        out[c]   = (float)(!centred             ? acc[c]
                           : t == UOP_LOGSUMEXP ? (isinf(acc[c]) ? acc[c] : acc[c] + log(aux[c]))
                           : t == UOP_STD       ? sqrt(v)
                                                : v);
    }
}

/**
 * Maximum of a softmax row: a leading NaN wins and later ones are skipped.
 * @param x (const float*)
 * @param n (int)
 * @return (float)
 */
CML_SIMD_CLONES static float softmax_row_max(const float* x, int n) {
    enum { LANES = 8 };
    float m = x[0], lane[LANES];
    int j   = 0;
    for (int l = 0; l < LANES; l++)
        lane[l] = m;
    for (; j + LANES <= n; j += LANES)
        for (int l = 0; l < LANES; l++)
            lane[l] = x[j + l] > lane[l] ? x[j + l] : lane[l];
    for (int l = 0; l < LANES; l++)
        m = lane[l] > m ? lane[l] : m;
    for (; j < n; j++)
        m = x[j] > m ? x[j] : m;
    return m;
}

/**
 * LOGSUMEXP of w adjacent lanes or one run, refolding lanes that the error bound leaves unsure.
 * @param in (const float*)
 * @param len (size_t)
 * @param w (size_t) - at most LANE_BLOCK
 * @param stride (size_t) - elements between rows
 * @param out (float*)
 * @return (void)
 */
CML_SIMD_CLONES static void logsumexp_lanes(const float* in, size_t len, size_t w, size_t stride,
                                            float* out) {
    enum { RUN = 16 };
    double top[LANE_BLOCK], sum[LANE_BLOCK] = {0};
    bool run = w == 1 && stride == 1 && len >= RUN, fast = len < (size_t)1 << 24;
    if (run) {
        float most = softmax_row_max(in, fast ? (int)len : 1);
        for (int l = 0; l < RUN; l++)
            top[l] = most;
        size_t rows = len / RUN;
        fast        = fast && simd_exp_sum_f32(in, rows, RUN, RUN, top, sum) &&
               simd_exp_sum_f32(in + rows * RUN, 1, RUN, len % RUN, top, sum);
        for (int l = 1; l < RUN; l++)
            sum[0] += sum[l];
    } else {
        float most[LANE_BLOCK];
        memcpy(most, in, w * sizeof(float));
        for (size_t r = 1; fast && r < len; r++)
            for (size_t c = 0; c < w; c++)
                most[c] = in[r * stride + c] > most[c] ? in[r * stride + c] : most[c];
        for (size_t c = 0; c < w; c++)
            top[c] = most[c];
        fast = fast && simd_exp_sum_f32(in, len, stride, w, top, sum);
    }
    double slack = ((double)len + 16.0) * 0x1p-51;
    for (size_t c = 0; c < w; c++) {
        double rest = log(sum[c]), v = top[c] + rest;
        double err = slack * (1.0 + fabs(top[c]) + fabs(rest));
        out[c]     = (float)(v - err);
        if (!fast || out[c] != (float)(v + err))
            fold_lanes(UOP_LOGSUMEXP, in + c, len, 1, stride, 1, out + c);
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
            bool single = arg || j->type == UOP_LOGSUMEXP;
            w           = single ? 1 : end - lane < LANE_GATHER ? end - lane : LANE_GATHER;
            if (arg)
                j->out[lane] = (float)arg_run(in, j->len, largest);
            else if (single)
                logsumexp_lanes(in, j->len, 1, 1, j->out + lane);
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
        } else if (j->type == UOP_LOGSUMEXP) {
            logsumexp_lanes(in, j->len, w, j->inner, j->out + lane);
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
CML_SIMD_CLONES static void cum_task(void* data, size_t start, size_t end) {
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
CML_SIMD_CLONES static bool unary_block_f32(UOpType t, const ClampParams* cp, const float* in,
                                            float* out, size_t n) {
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
CML_SIMD_CLONES static void binary_kernel_f32(UOpType t, DType dt, const void* const* in, void* dst,
                                              size_t n) {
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
        BINARY_CASE(UOP_ADD, CML_FIRST_NAN(a, a + b))
        BINARY_CASE(UOP_SUB, a - b)
        BINARY_CASE(UOP_MUL, CML_FIRST_NAN(a, a * b))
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
CML_SIMD_CLONES static void compare_kernel(UOpType t, DType dt, const void* const* in, void* dst,
                                           size_t n) {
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
CML_SIMD_CLONES static void select_kernel(UOpType t, DType dt, const void* const* in, void* dst,
                                          size_t n) {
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
 * Multiply by a weight kept in GGUF blocks.
 * @param node struct IRNode* - MATMUL node
 * @param x const float* - activations
 * @param out float* - output
 * @return int - 0 done, 1 not applicable, -1 on failure
 */
static int matmul_gguf(struct IRNode* node, const float* x, float* out) {
    Tensor* a = node->inputs[0];
    Tensor* b = node->num_inputs > 1 ? node->inputs[1] : NULL;
    if (!b || !b->quant_data || node->gemm_trans || b->ndim != 2 || a->dtype != DTYPE_FLOAT32 ||
        node->output->dtype != DTYPE_FLOAT32)
        return 1;
    int (*matmul)(const float*, const void*, float*, int, int, int) =
        b->quant_type == CML_QUANT_GGUF_Q8_0   ? gguf_q8_0_matmul
        : b->quant_type == CML_QUANT_GGUF_Q4_0 ? gguf_q4_0_matmul
        : b->quant_type == CML_QUANT_GGUF_Q4_K ? gguf_q4_k_matmul
                                               : NULL;
    if (!matmul)
        return 1;
    int K = b->shape[0], N = b->shape[1];
    if (a->shape[a->ndim - 1] != K || a->numel % (size_t)K)
        return -1;
    if (matmul(x, b->quant_data, out, (int)(a->numel / (size_t)K), K, N) == 0)
        return 0;
    return b->data ? 1 : -1;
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
#define SOFTMAX_LANES_MAX 4096

/**
 * Sum of each of `rows` consecutive rows in element order, squaring distances from a mean if given.
 * @param x (const float*)
 * @param n (size_t) - row length
 * @param rows (int) - 1 or NORM_LANES
 * @param mean (const float*) - one per row, or NULL to sum the elements themselves
 * @param sum (float*)
 * @return (void)
 */
static inline void rows_sum(const float* x, size_t n, int rows, const float* mean,
                            float* restrict sum) {
    enum { BLOCK = 64 };
    float turned[BLOCK * NORM_LANES], total[NORM_LANES] = {0};
    for (size_t at = 0, m; at < n; at += m) {
        m              = n - at < BLOCK ? n - at : BLOCK;
        const float* v = x + at;
        if (rows == NORM_LANES) {
            simd_transpose_block_f32(v, n, turned, NORM_LANES, NORM_LANES, m);
            v = turned;
        }
        for (size_t j = 0; j < m; j++, v += rows)
            for (int r = 0; r < rows; r++) {
                float d = mean ? v[r] - mean[r] : v[r];
                total[r] += mean ? d * d : d;
            }
    }
    memcpy(sum, total, (size_t)rows * sizeof(float));
}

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
    float sum[NORM_LANES], var[NORM_LANES];
    rows_sum(x, (size_t)n, rows, NULL, sum);
    for (int r = 0; r < rows; r++)
        mean[r] = sum[r] / (float)n;
    rows_sum(x, (size_t)n, rows, mean, var);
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
CML_SIMD_CLONES static int norm_lane(const float* x, int n, size_t r, size_t lo, size_t hi,
                                     float eps, float* mean, float* inv) {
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

typedef struct {
    const float *g, *x, *gamma;
    float *out, *mean, *inv;
    size_t rows, cols;
    float eps;
} NormBwdJob;

/**
 * Input gradient and row statistics of layer norm rows [start, end).
 * @param data (void*) - NormBwdJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void layernorm_bwd_rows(void* data, size_t start, size_t end) {
    const NormBwdJob* j = data;
    size_t D            = j->cols;
    float means[NORM_LANES], invs[NORM_LANES];
    for (size_t r = start; r < end; r++) {
        const float *xr = j->x + r * D, *gr = j->g + r * D, *gm = j->gamma;
        float* dxr = j->out + r * D;
        int lane   = norm_lane(j->x, (int)D, r, start, end, j->eps, means, invs);
        float mean = means[lane], inv = invs[lane];
        j->mean[r] = mean;
        j->inv[r]  = inv;
        float s1 = 0.0f, s2 = 0.0f;
        for (size_t c = 0; c < D; c++) {
            float dxhat = gm ? gr[c] * gm[c] : gr[c];
            s1 += dxhat;
            s2 += dxhat * ((xr[c] - mean) * inv);
        }
        float m1 = s1 / (float)D, m2 = s2 / (float)D;
        for (size_t c = 0; c < D; c++) {
            float xh    = (xr[c] - mean) * inv;
            float dxhat = gm ? gr[c] * gm[c] : gr[c];
            dxr[c]      = inv * (dxhat - m1 - xh * m2);
        }
    }
}

/**
 * Weight and bias gradients of layer norm columns [start, end), after layernorm_bwd_rows.
 * @param data (void*) - NormBwdJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void layernorm_bwd_columns(void* data, size_t start, size_t end) {
    const NormBwdJob* j    = data;
    size_t D               = j->cols;
    float* restrict dgamma = j->out + j->rows * D, * restrict dbeta = dgamma + D;
    for (size_t c = start; c < end; c++)
        dgamma[c] = dbeta[c] = 0.0f;
    for (size_t r = 0; r < j->rows; r++) {
        const float *xr = j->x + r * D, *gr = j->g + r * D;
        float mean = j->mean[r], inv = j->inv[r];
        for (size_t c = start; c < end; c++) {
            dgamma[c] += gr[c] * ((xr[c] - mean) * inv);
            dbeta[c] += gr[c];
        }
    }
}

/**
 * Pack the input, weight and bias gradients of a layer norm node into its flat output.
 * @param node (const struct IRNode*)
 * @param in (const float* const*)
 * @param out_f (float*)
 * @return (bool) false when out of memory
 */
static bool layernorm_bwd_f32(const struct IRNode* node, const float* const* in, float* out_f) {
    const Tensor* x = node->inputs[1];
    NormBwdJob job  = {in[0], in[1], in[2], out_f, .cols = (size_t)x->shape[x->ndim - 1]};
    job.eps         = ((const LayerNormUOpParams*)node->params)->eps;
    job.rows        = x->numel / job.cols;
    job.mean        = cml_malloc((2 * job.rows + 1) * sizeof(float));
    if (!job.mean)
        return false;
    job.inv = job.mean + job.rows;
    cpu_parallel(layernorm_bwd_rows, &job, job.rows, x->numel);
    cpu_parallel(layernorm_bwd_columns, &job, job.cols, x->numel);
    cml_free(job.mean);
    return true;
}

typedef struct {
    const float *g, *x, *weight, *bias, *sums;
    const float* const* in;
    float *out, *work;
    float *shift, *scale;
    size_t rows, cols, channels, per_group;
    bool pooled;
    ChannelNormPart part;
    atomic_bool failed;
} ChannelNormJob;

/**
 * Statistics slot of row r.
 * @param j (const ChannelNormJob*)
 * @param r (size_t)
 * @return (size_t)
 */
static inline size_t channel_norm_slot(const ChannelNormJob* j, size_t r) {
    return j->pooled ? r % j->channels : r / j->per_group;
}

/**
 * Sum each run [start, end), or its squared distance from the mean once `shift` is known.
 * @param data (void*) - ChannelNormJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void channel_norm_stats_task(void* data, size_t start, size_t end) {
    ChannelNormJob* j = data;
    size_t n          = j->cols * (j->pooled ? 1 : j->per_group);
    float inv = 1.0f / (float)n, *tmp = j->shift ? cml_malloc(n * sizeof(float)) : NULL;
    if (j->shift && !tmp) {
        atomic_store(&j->failed, true);
        return;
    }
    for (size_t r = start; r < end; r++) {
        const float* x = j->x + r * n;
        if (tmp) {
            float shift = j->shift[j->pooled ? r % j->channels : r];
            for (size_t i = 0; i < n; i++) {
                float d = x[i] + shift;
                tmp[i]  = d * d;
            }
            x = tmp;
        }
        j->work[r] = simd_sum_float(x, n) * inv;
    }
    cml_free(tmp);
}

/**
 * Sum of a run and of its products with the normalized input.
 * @param g (const float*)
 * @param x (const float*)
 * @param n (size_t)
 * @param shift (float)
 * @param scale (float)
 * @param sum (float*)
 * @param dot (float*)
 * @return (void)
 */
CML_SIMD_CLONES static void channel_norm_run_sums(const float* g, const float* x, size_t n,
                                                  float shift, float scale, float* sum,
                                                  float* dot) {
    enum { LANES = 16, BLOCK = 64 * LANES };
    double total = 0.0, total_dot = 0.0;
    for (size_t at = 0; at < n; at += BLOCK) {
        float s[LANES] = {0}, d[LANES] = {0};
        size_t i = at, end = n - at < BLOCK ? n : at + BLOCK;
        for (; i + LANES <= end; i += LANES)
            for (int l = 0; l < LANES; l++) {
                s[l] += g[i + l];
                d[l] += g[i + l] * ((x[i + l] + shift) * scale);
            }
        for (int l = 0; i < end; i++, l++) {
            s[l] += g[i];
            d[l] += g[i] * ((x[i] + shift) * scale);
        }
        for (int l = 0; l < LANES; l++) {
            total += (double)s[l];
            total_dot += (double)d[l];
        }
    }
    *sum = (float)total;
    *dot = (float)total_dot;
}

/**
 * Normalize, or differentiate the normalization of, channel runs [start, end).
 * @param data (void*) - ChannelNormJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void channel_norm_task(void* data, size_t start, size_t end) {
    const ChannelNormJob* j = data;
    size_t n                = j->cols;
    for (size_t r = start; r < end; r++) {
        size_t k = channel_norm_slot(j, r), c = r % j->channels;
        const float *x = j->x + r * n, *g = j->g ? j->g + r * n : NULL;
        float* restrict y = j->out + r * n;
        float shift = j->shift[k], scale = j->scale[k];
        if (j->part == CHANNEL_NORM_SUMS) {
            channel_norm_run_sums(g, x, n, shift, scale, &j->out[r], &j->out[j->rows + r]);
        } else if (j->part == CHANNEL_NORM_DX) {
            float w = j->weight ? j->weight[c] : 1.0f, mean = j->work[2 * k];
            float dot = j->work[2 * k + 1];
            for (size_t i = 0; i < n; i++)
                y[i] = scale * (g[i] * w - mean - (x[i] + shift) * scale * dot);
        } else if (j->weight) {
            float w = j->weight[c], b = j->bias[c];
            for (size_t i = 0; i < n; i++)
                y[i] = w * ((x[i] + shift) / scale) + b;
        } else {
            for (size_t i = 0; i < n; i++)
                y[i] = (x[i] + shift) / scale;
        }
    }
}

/**
 * Mean, or variance once `shift` is set, of every group, rounded like the reductions it stands for.
 * @param j (ChannelNormJob*) - `work` holds a value per run
 * @param slots (size_t)
 * @return (void)
 */
static void channel_norm_stat(ChannelNormJob* j, size_t slots) {
    cpu_parallel(channel_norm_stats_task, j, j->pooled ? j->rows : slots, j->rows * j->cols);
    if (!j->pooled) {
        memcpy(j->out, j->work, slots * sizeof(float));
        return;
    }
    size_t batch = j->rows / j->channels;
    reduce_slab_f32(UOP_SUM, j->work, batch, slots, slots, j->out);
    for (size_t k = 0; k < slots; k++)
        j->out[k] *= 1.0f / (float)batch;
}

/**
 * Run one part of a channel normalization.
 * @param node (const struct IRNode*)
 * @param out (float*)
 * @return (int) 0, or -1 when operands are missing or memory runs out
 */
static int exec_channel_norm(const struct IRNode* node, float* out) {
    const ChannelNormUOpParams* p = node->params;
    const float* in[6]            = {NULL};
    for (int i = 0; i < node->num_inputs && i < 6; i++)
        in[i] = node->inputs[i]->data;
    int at           = p->part == CHANNEL_NORM_SUMS || p->part == CHANNEL_NORM_DX;
    const Tensor* xt = node->inputs[at];
    ChannelNormJob j = {.x = in[at], .out = out, .part = p->part, .pooled = p->groups == 0};
    j.channels       = (size_t)xt->shape[1];
    j.rows           = (size_t)xt->shape[0] * j.channels;
    j.cols           = xt->numel / j.rows;
    j.per_group      = p->groups ? j.channels / (size_t)p->groups : 1;
    size_t slots     = j.pooled ? j.channels : j.rows / j.per_group;
    j.work           = cml_malloc((j.rows + 4 * slots) * sizeof(float));
    if (!j.work)
        return -1;
    if (p->part != CHANNEL_NORM_MEAN) {
        j.shift = j.work + j.rows + 2 * slots;
        for (size_t k = 0; k < slots; k++)
            j.shift[k] = -in[at + 1][k];
    }
    if (p->part == CHANNEL_NORM_MEAN || p->part == CHANNEL_NORM_VAR) {
        channel_norm_stat(&j, slots);
    } else {
        j.scale = j.shift + slots;
        for (size_t k = 0; k < slots; k++) {
            float std  = sqrtf(in[at + 2][k] + p->eps);
            j.scale[k] = at ? 1.0f / std : std;
        }
        if (at)
            j.g = in[0];
        j.weight = p->part == CHANNEL_NORM_DX ? in[5] : in[3];
        j.bias   = in[4];
        if (p->part == CHANNEL_NORM_DX) {
            memset(j.work, 0, 2 * slots * sizeof(float));
            float count = (float)(xt->numel / slots);
            for (size_t r = 0; r < j.rows; r++) {
                float w = (j.weight ? j.weight[r % j.channels] : 1.0f) / count;
                j.work[2 * channel_norm_slot(&j, r)] += w * in[4][r];
                j.work[2 * channel_norm_slot(&j, r) + 1] += w * in[4][j.rows + r];
            }
        }
        cpu_parallel(channel_norm_task, &j, j.rows, xt->numel);
    }
    cml_free(j.work);
    return atomic_load(&j.failed) ? -1 : 0;
}

typedef struct {
    const float *g, *x, *max;
    float* out;
    size_t len, inner;
} MaxBwdJob;

/**
 * Hand each maximum's gradient to the elements that reach it, for outer slabs [start, end).
 * @param data (void*) - MaxBwdJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
CML_SIMD_CLONES static void max_reduce_bwd_task(void* data, size_t start, size_t end) {
    const MaxBwdJob* j = data;
    for (size_t o = start; o < end; o++)
        for (size_t at = 0, w; at < j->inner; at += w) {
            float hit[PROLOGUE_WIDTH] = {0}, miss[PROLOGUE_WIDTH];
            w              = j->inner - at < PROLOGUE_WIDTH ? j->inner - at : PROLOGUE_WIDTH;
            size_t lane    = o * j->inner + at;
            const float *g = j->g + lane, *max = j->max + lane;
            const float* x = j->x + o * j->len * j->inner + at;
            float* out     = j->out + o * j->len * j->inner + at;
            for (size_t r = 0; r < j->len; r++)
                for (size_t c = 0; c < w; c++)
                    hit[c] += x[r * j->inner + c] >= max[c] ? 1.0f : 0.0f;
            for (size_t c = 0; c < w; c++) {
                miss[c] = g[c] * (0.0f / hit[c]);
                hit[c]  = g[c] * (1.0f / hit[c]);
            }
            for (size_t r = 0; r < j->len; r++)
                for (size_t c = 0; c < w; c++)
                    out[r * j->inner + c] = x[r * j->inner + c] >= max[c] ? hit[c] : miss[c];
        }
}

#define SDPA_ROWS 64

typedef struct {
    size_t batch, head;
    int ld;
} HeadLayout;

typedef struct {
    const struct IRNode* node;
    const float* const* in;
    float* out;
    CMLBlasContext* blas;
    HeadLayout q, k, v, o;
    size_t heads, blocks;
    int Sq, Sk, Dq, Dv;
    atomic_bool failed;
} SdpaJob;

/**
 * Layout of [B, H, S, D] rows, or of the same rows packed as [B, S, H * D].
 * @param packed (bool)
 * @param heads (size_t)
 * @param rows (int)
 * @param width (int)
 * @return (HeadLayout)
 */
static HeadLayout head_layout(bool packed, size_t heads, int rows, int width) {
    size_t head = (size_t)width * (packed ? 1 : (size_t)rows);
    return (HeadLayout){heads * (size_t)rows * (size_t)width, head,
                        packed ? (int)heads * width : width};
}

/**
 * Turn the attention scores of query rows [first, first + rows) of one head into probabilities.
 * @param j (const SdpaJob*)
 * @param b (int)
 * @param h (int)
 * @param first (int)
 * @param rows (int)
 * @param s (float*) - rows * Sk scores
 * @return (void)
 */
static void sdpa_probs(const SdpaJob* j, int b, int h, int first, int rows, float* s) {
    const SDPAUOpParams* p = (const SDPAUOpParams*)j->node->params;
    int bias_at            = p->has_mask ? 4 : 3;
    const float* mask      = p->has_mask ? j->in[3] : NULL;
    const float* bias      = p->has_bias ? j->in[bias_at] : NULL;
    for (int r = 0; r < rows; r++, s += j->Sk) {
        for (int c = 0; bias && c < j->Sk; c++)
            s[c] += bias[sdpa_bcast_index(j->node->inputs[bias_at], b, h, first + r, c)];
        for (int c = 0; mask && c < j->Sk; c++)
            if (mask[sdpa_bcast_index(j->node->inputs[3], b, h, first + r, c)] != 0.0f)
                s[c] = -1e9f;
        float top = softmax_row_max(s, j->Sk), sum;
        exp_shifted(s, s, (size_t)j->Sk, top > -1e30f ? top : -1e30f);
        reduce_slab_f32(UOP_SUM, s, (size_t)j->Sk, 1, 1, &sum);
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int c = 0; c < j->Sk; c++)
            s[c] *= inv;
    }
}

/**
 * Attend with blocks [start, end) of up to SDPA_ROWS query rows each.
 * @param data (void*) - SdpaJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void sdpa_task(void* data, size_t start, size_t end) {
    SdpaJob* j    = data;
    float scale   = ((const SDPAUOpParams*)j->node->params)->scale;
    float* scores = cml_malloc((size_t)SDPA_ROWS * (size_t)j->Sk * sizeof(float));
    if (!scores) {
        atomic_store(&j->failed, true);
        return;
    }
    for (size_t u = start; u < end; u++) {
        size_t b = u / j->blocks / j->heads, h = u / j->blocks % j->heads;
        int first      = (int)(u % j->blocks) * SDPA_ROWS;
        int rows       = j->Sq - first < SDPA_ROWS ? j->Sq - first : SDPA_ROWS;
        const float* q = j->in[0] + b * j->q.batch + h * j->q.head + (size_t)first * j->q.ld;
        const float* k = j->in[1] + b * j->k.batch + h * j->k.head;
        const float* v = j->in[2] + b * j->v.batch + h * j->v.head;
        float* o       = j->out + b * j->o.batch + h * j->o.head + (size_t)first * j->o.ld;
        CMLGemm dots   = {q,       k,     scores, rows, j->Sk, j->Dq, j->q.ld,
                          j->k.ld, j->Sk, scale,  0.0f, false, true};
        CMLGemm mix    = {scores,  v,       o,    rows, j->Dv, j->Sk, j->Sk,
                          j->v.ld, j->o.ld, 1.0f, 0.0f, false, false};
        cml_blas_sgemm_ld(j->blas, &dots);
        sdpa_probs(j, (int)b, (int)h, first, rows, scores);
        cml_blas_sgemm_ld(j->blas, &mix);
    }
    cml_free(scores);
}

/**
 * Scaled dot-product attention, one pool task per run of query blocks.
 * @param node (const struct IRNode*)
 * @param in (const float* const*)
 * @param out_f (float*)
 * @return (bool) false when out of memory
 */
static bool sdpa_f32(const struct IRNode* node, const float* const* in, float* out_f) {
    const Tensor *q = node->inputs[0], *k = node->inputs[1], *v = node->inputs[2];
    int packed  = ((const SDPAUOpParams*)node->params)->packed_heads;
    size_t H    = (size_t)(packed ? packed : q->shape[1]);
    int rows_at = packed ? 1 : 2, last = q->ndim - 1;
    SdpaJob j = {.node = node, .in = in, .out = out_f, .blas = get_blas_context(), .heads = H};
    j.Sq      = q->shape[rows_at];
    j.Sk      = k->shape[rows_at];
    j.Dq      = q->shape[last] / (packed ? packed : 1);
    j.Dv      = v->shape[last] / (packed ? packed : 1);
    j.blocks  = ((size_t)j.Sq + SDPA_ROWS - 1) / SDPA_ROWS;
    j.q       = head_layout(packed, H, j.Sq, j.Dq);
    j.k       = head_layout(packed, H, j.Sk, j.Dq);
    j.v       = head_layout(packed, H, j.Sk, j.Dv);
    j.o       = head_layout(packed, H, j.Sq, j.Dv);

    size_t units = (size_t)q->shape[0] * H * j.blocks;
    if (cml_blas_serial_begin(j.blas)) {
        cpu_parallel(sdpa_task, &j, units, q->numel * (size_t)j.Sk);
        cml_blas_serial_end(j.blas);
    } else {
        sdpa_task(&j, 0, units);
    }
    return !atomic_load(&j.failed);
}

/**
 * Reset gate, update gate and candidate state of n GRU units whose gate blocks lie H apart.
 * @param ih (const float*)
 * @param hh (const float*)
 * @param H (size_t)
 * @param n (size_t) - at most FE_BLK
 * @param r (float*)
 * @param z (float*)
 * @param c (float*)
 * @return (void)
 */
CML_SIMD_CLONES static void gru_gates(const float* ih, const float* hh, size_t H, size_t n,
                                      float* restrict r, float* restrict z, float* restrict c) {
    simd_add_f32(ih, hh, r, n);
    simd_sigmoid_f32(r, r, n);
    simd_add_f32(ih + H, hh + H, z, n);
    simd_sigmoid_f32(z, z, n);
    for (size_t i = 0; i < n; i++)
        c[i] = ih[2 * H + i] + r[i] * hh[2 * H + i];
    simd_tanh_f32(c, c, n);
}

typedef struct {
    float i[FE_BLK], f[FE_BLK], g[FE_BLK], o[FE_BLK], c[FE_BLK], tc[FE_BLK];
} LstmGates;

/**
 * Gates, new cell state and its tanh for n LSTM units whose gate blocks lie H apart.
 * @param gates (const float*)
 * @param c_prev (const float*)
 * @param H (size_t)
 * @param n (size_t) - at most FE_BLK
 * @param s (LstmGates*)
 * @return (void)
 */
CML_SIMD_CLONES static void lstm_gates(const float* gates, const float* c_prev, size_t H, size_t n,
                                       LstmGates* s) {
    simd_sigmoid_f32(gates, s->i, n);
    simd_sigmoid_f32(gates + H, s->f, n);
    simd_tanh_f32(gates + 2 * H, s->g, n);
    simd_sigmoid_f32(gates + 3 * H, s->o, n);
    for (size_t i = 0; i < n; i++)
        s->c[i] = s->f[i] * c_prev[i] + s->i[i] * s->g[i];
    simd_tanh_f32(s->c, s->tc, n);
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
CML_SIMD_CLONES static void composite_f32(struct IRNode* node, const float* const* in, float* out_f,
                                          size_t lo, size_t hi) {
    const Tensor* out = node->output;
    switch (node->type) {
    case UOP_GRU_CELL: {
        size_t H = (size_t)out->shape[1];
        for (size_t b = lo; b < hi; b++)
            for (size_t j = 0; j < H; j += FE_BLK) {
                const float* hd = in[2] + b * H + j;
                float* ob       = out_f + b * H + j;
                float r[FE_BLK], z[FE_BLK], c[FE_BLK];
                size_t n = H - j < FE_BLK ? H - j : FE_BLK;
                gru_gates(in[0] + b * 3 * H + j, in[1] + b * 3 * H + j, H, n, r, z, c);
                for (size_t i = 0; i < n; i++)
                    ob[i] = c[i] + z[i] * (hd[i] - c[i]);
            }
        break;
    }

    case UOP_GRU_CELL_BWD: {
        size_t H = (size_t)node->inputs[0]->shape[1];
        for (size_t b = lo; b < hi; b++)
            for (size_t j = 0; j < H; j += FE_BLK) {
                const float* g  = in[0] + b * H + j;
                const float* hh = in[2] + b * 3 * H + j;
                const float* hd = in[3] + b * H + j;
                float d[7][FE_BLK];
                float r[FE_BLK], z[FE_BLK], c[FE_BLK];
                size_t n = H - j < FE_BLK ? H - j : FE_BLK;
                gru_gates(in[1] + b * 3 * H + j, hh, H, n, r, z, c);
                for (size_t i = 0; i < n; i++) {
                    float dc   = g[i] * (1.0f - z[i]);
                    float dz   = g[i] * (hd[i] - c[i]);
                    float d_ac = dc * (1.0f - c[i] * c[i]);
                    float dr   = d_ac * hh[2 * H + i];
                    float d_az = dz * z[i] * (1.0f - z[i]);
                    float d_ar = dr * r[i] * (1.0f - r[i]);
                    d[0][i]    = d_ar;
                    d[1][i]    = d_az;
                    d[2][i]    = d_ac;
                    d[3][i]    = d_ar;
                    d[4][i]    = d_az;
                    d[5][i]    = d_ac * r[i];
                    d[6][i]    = g[i] * z[i];
                }
                for (int k = 0; k < 7; k++)
                    memcpy(out_f + (b * 7 + k) * H + j, d[k], n * sizeof(float));
            }
        break;
    }

    case UOP_LSTM_CELL: {
        size_t H = (size_t)node->inputs[1]->shape[1];
        for (size_t b = lo; b < hi; b++)
            for (size_t j = 0; j < H; j += FE_BLK) {
                float* ob = out_f + b * 2 * H + j;
                LstmGates s;
                size_t n = H - j < FE_BLK ? H - j : FE_BLK;
                lstm_gates(in[0] + b * 4 * H + j, in[1] + b * H + j, H, n, &s);
                for (size_t i = 0; i < n; i++) {
                    ob[i]     = s.o[i] * s.tc[i];
                    ob[H + i] = s.c[i];
                }
            }
        break;
    }

    case UOP_LSTM_CELL_BWD: {
        size_t H = (size_t)node->inputs[2]->shape[1];
        for (size_t b = lo; b < hi; b++)
            for (size_t j = 0; j < H; j += FE_BLK) {
                const float* gh = in[0] + b * 2 * H + j;
                const float* cb = in[2] + b * H + j;
                float d[5][FE_BLK];
                LstmGates s;
                size_t n = H - j < FE_BLK ? H - j : FE_BLK;
                lstm_gates(in[1] + b * 4 * H + j, cb, H, n, &s);
                for (size_t i = 0; i < n; i++) {
                    float do_   = gh[i] * s.tc[i];
                    float dtc   = gh[i] * s.o[i];
                    float dcnew = gh[H + i] + dtc * (1.0f - s.tc[i] * s.tc[i]);
                    float df    = dcnew * cb[i];
                    float di    = dcnew * s.g[i];
                    float dg    = dcnew * s.i[i];
                    d[0][i]     = di * s.i[i] * (1.0f - s.i[i]);
                    d[1][i]     = df * s.f[i] * (1.0f - s.f[i]);
                    d[2][i]     = dg * (1.0f - s.g[i] * s.g[i]);
                    d[3][i]     = do_ * s.o[i] * (1.0f - s.o[i]);
                    d[4][i]     = dcnew * s.f[i];
                }
                for (int k = 0; k < 5; k++)
                    memcpy(out_f + (b * 5 + k) * H + j, d[k], n * sizeof(float));
            }
        break;
    }

    case UOP_RNN_CELL: {
        simd_add_f32(in[0], in[1], out_f, out->numel);
        simd_tanh_f32(out_f, out_f, out->numel);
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
        for (size_t r = lo, rows; r < hi; r += rows) {
            float* y = out_f + r * D;
            float sum[NORM_LANES];
            rows = D <= SOFTMAX_LANES_MAX && hi - r >= NORM_LANES ? NORM_LANES : 1;
            for (size_t k = 0; k < rows; k++) {
                const float* xr = x + (r + k) * D;
                exp_shifted(xr, y + k * D, (size_t)D, softmax_row_max(xr, D));
            }
            if (rows == NORM_LANES)
                rows_sum(y, (size_t)D, NORM_LANES, NULL, sum);
            else
                rows_sum(y, (size_t)D, 1, NULL, sum);
            for (size_t k = 0; k < rows; k++, y += D) {
                float inv = sum[k] > 0.0f ? 1.0f / sum[k] : 0.0f;
                for (int j = 0; j < D; j++)
                    y[j] *= inv;
            }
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
            float m         = softmax_row_max(xr, D);
            float s         = 0.0f;
            for (int j = 0; j < D; j += FE_BLK) {
                float e[FE_BLK];
                int n = D - j < FE_BLK ? D - j : FE_BLK;
                exp_shifted(xr + j, e, (size_t)n, m);
                for (int i = 0; i < n; i++)
                    s += e[i];
            }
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
            for (int j = 0; j < D; j += FE_BLK) {
                float e[FE_BLK];
                int n = D - j < FE_BLK ? D - j : FE_BLK;
                simd_libm_exp_f32(yr + j, e, (size_t)n);
                for (int i = 0; i < n; i++)
                    dxr[j + i] = gr[j + i] - (e[i] != e[i] ? e[i] : e[i] * sum);
            }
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
    case UOP_GRU_CELL:
    case UOP_GRU_CELL_BWD:
    case UOP_LSTM_CELL:
    case UOP_LSTM_CELL_BWD:
        return (size_t)x->shape[0];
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
        if (node->type == UOP_SOFTMAX && node->params) {
            size_t outer;
            ReduceJob lanes = {.type = node->type, .in = in[0], .out = out_f};
            cml_lanes_of(node->inputs[0], ((const CumsumParams*)node->params)->dim, &outer,
                         &lanes.len, &lanes.inner);
            cpu_parallel(softmax_lanes_task, &lanes, outer * lanes.inner, work);
        } else if (node->type == UOP_LAYERNORM_BWD) {
            ok = layernorm_bwd_f32(node, in, out_f);
        } else if (node->type == UOP_SDPA) {
            ok = sdpa_f32(node, in, out_f);
        } else {
            CompositeJob job = {node, in, out_f};
            cpu_parallel(composite_task, &job, composite_rows(node), work);
        }
        if (ok && otmp)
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
    int at[SIMD_PANEL][3], lo[3], hi[3];
    ptrdiff_t off[SIMD_PANEL];
    size_t cols;
    bool run;
} ConvPanel;

typedef struct {
    int at[3];
    size_t plane;
} ConvTap;

#define CONV_DEPTH 256
#define CONV_CHUNK 24

/**
 * Locate the input windows of up to SIMD_PANEL consecutive output positions.
 * @param j (const ConvJob*)
 * @param first (size_t)
 * @param pn (ConvPanel*)
 * @return (void)
 */
static void conv_panel_init(const ConvJob* j, size_t first, ConvPanel* pn) {
    pn->cols = j->positions - first < SIMD_PANEL ? j->positions - first : SIMD_PANEL;
    int pos[3];
    for (int a = 2; a >= 0; a--) {
        pos[a] = (int)(first % (size_t)j->pos[a]);
        first /= (size_t)j->pos[a];
    }
    for (size_t l = 0; l < pn->cols; l++) {
        int* at = pn->at[l];
        for (int a = 0; a < 3; a++) {
            at[a]     = pos[a] * j->s[a] - j->p[a];
            pn->lo[a] = l && pn->lo[a] < at[a] ? pn->lo[a] : at[a];
            pn->hi[a] = l && pn->hi[a] > at[a] ? pn->hi[a] : at[a];
        }
        pn->off[l] = ((ptrdiff_t)at[0] * j->in[1] + at[1]) * j->in[2] + at[2];
        for (int a = 2; a >= 0 && ++pos[a] == j->pos[a]; a--)
            pos[a] = 0;
    }
    pn->run = pn->cols == SIMD_PANEL && pn->off[SIMD_PANEL - 1] - pn->off[0] == SIMD_PANEL - 1 &&
              pn->lo[1] == pn->hi[1] && pn->lo[0] == pn->hi[0];
}

/**
 * Coordinates of flat kernel tap `tap`, counted over channels and then kernel cells.
 * @param j (const ConvJob*)
 * @param tap (size_t)
 * @return (ConvTap)
 */
static ConvTap conv_tap_at(const ConvJob* j, size_t tap) {
    ConvTap t   = {.plane = tap / j->taps * j->in_size};
    size_t rest = tap % j->taps;
    for (int a = 2; a >= 0; a--) {
        t.at[a] = (int)(rest % (size_t)j->k[a]);
        rest /= (size_t)j->k[a];
    }
    return t;
}

/**
 * Advance to the next kernel tap.
 * @param j (const ConvJob*)
 * @param t (ConvTap*)
 * @return (void)
 */
static inline void conv_tap_next(const ConvJob* j, ConvTap* t) {
    for (int a = 2; a >= 0; a--) {
        if (++t->at[a] < j->k[a])
            return;
        t->at[a] = 0;
    }
    t->plane += j->in_size;
}

/**
 * Offset of a tap from its window origin; true when every lane of the panel stays in the image.
 * @param j (const ConvJob*)
 * @param pn (const ConvPanel*)
 * @param t (const ConvTap*)
 * @param off (ptrdiff_t*)
 * @return (bool)
 */
static inline bool conv_tap_inside(const ConvJob* j, const ConvPanel* pn, const ConvTap* t,
                                   ptrdiff_t* off) {
    bool inside = true;
    *off        = 0;
    for (int a = 0; a < 3; a++) {
        int step = t->at[a] * j->d[a];
        *off     = *off * j->in[a] + step;
        inside &= pn->lo[a] + step >= 0 && pn->hi[a] + step < j->in[a];
    }
    *off += (ptrdiff_t)t->plane;
    return inside;
}

/**
 * Whether lane l of a panel reads inside the image at a tap.
 * @param j (const ConvJob*)
 * @param pn (const ConvPanel*)
 * @param t (const ConvTap*)
 * @param l (size_t)
 * @return (bool)
 */
static bool conv_lane_inside(const ConvJob* j, const ConvPanel* pn, const ConvTap* t, size_t l) {
    for (int a = 0; a < 3; a++) {
        int at = pn->at[l][a] + t->at[a] * j->d[a];
        if (at < 0 || at >= j->in[a])
            return false;
    }
    return true;
}

/**
 * Read the pixels under taps [tap, tap + n) of a panel's windows, zero outside the image.
 * @param j (const ConvJob*)
 * @param pn (const ConvPanel*)
 * @param image (const float*)
 * @param tap (size_t)
 * @param n (size_t)
 * @param buf (float*) - [n, SIMD_PANEL]
 * @return (void)
 */
#define CONV_GATHER(NAME, T)                                                                       \
    static void NAME(const ConvJob* j, const ConvPanel* pn, const T* image, size_t tap, size_t n,  \
                     T* buf) {                                                                     \
        ConvTap t = conv_tap_at(j, tap);                                                           \
        for (size_t i = 0; i < n; i++, buf += SIMD_PANEL, conv_tap_next(j, &t)) {                  \
            ptrdiff_t off;                                                                         \
            bool inside = conv_tap_inside(j, pn, &t, &off);                                        \
            if (inside && pn->run)                                                                 \
                memcpy(buf, image + (off + pn->off[0]), SIMD_PANEL * sizeof(T));                   \
            else if (inside)                                                                       \
                for (size_t l = 0; l < pn->cols; l++)                                              \
                    buf[l] = image[off + pn->off[l]];                                              \
            else                                                                                   \
                for (size_t l = 0; l < pn->cols; l++)                                              \
                    buf[l] = conv_lane_inside(j, pn, &t, l) ? image[off + pn->off[l]] : 0;         \
        }                                                                                          \
    }

CONV_GATHER(conv_gather, float)
CONV_GATHER(conv_gather_f64, double)

/**
 * Add taps [tap, tap + n) of a panel's windows into the image, the adjoint of conv_gather.
 * @param j (const ConvJob*)
 * @param pn (const ConvPanel*)
 * @param image (float*)
 * @param tap (size_t)
 * @param n (size_t)
 * @param buf (const float*) - [n, SIMD_PANEL]
 * @return (void)
 */
static void conv_scatter(const ConvJob* j, const ConvPanel* pn, float* image, size_t tap, size_t n,
                         const float* buf) {
    ConvTap t = conv_tap_at(j, tap);
    for (size_t i = 0; i < n; i++, buf += SIMD_PANEL, conv_tap_next(j, &t)) {
        ptrdiff_t off;
        bool inside = conv_tap_inside(j, pn, &t, &off);
        if (inside && pn->run) {
            float* row = image + (off + pn->off[0]);
            for (int l = 0; l < SIMD_PANEL; l++)
                row[l] += buf[l];
        } else {
            for (size_t l = 0; l < pn->cols; l++)
                if (inside || conv_lane_inside(j, pn, &t, l))
                    image[off + pn->off[l]] += buf[l];
        }
    }
}

/**
 * Convolve units [start, end), each one panel of output positions for one chunk of channels.
 * @param data (void*) - ConvJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
#define CONV_TASK(NAME, T, GATHER, GEMM)                                                           \
    static void NAME(void* data, size_t start, size_t end) {                                       \
        const ConvJob* j                            = data;                                        \
        _Alignas(64) T buf[CONV_DEPTH * SIMD_PANEL] = {0};                                         \
        const T *src = (const void*)j->src, *w = (const void*)j->w, *bias = (const void*)j->bias;  \
        size_t panels = (j->positions + SIMD_PANEL - 1) / SIMD_PANEL, depth = j->ic * j->taps;     \
        size_t chunks = (j->oc + j->chunk - 1) / j->chunk;                                         \
        for (size_t u = start, step; u < end; u += step) {                                         \
            size_t chunk = u % chunks, first = u / chunks % panels * SIMD_PANEL;                   \
            size_t image = u / chunks / panels, row = chunk * j->chunk;                            \
            step           = end - u < chunks - chunk ? end - u : chunks - chunk;                  \
            size_t limit   = row + step * j->chunk < j->oc ? row + step * j->chunk : j->oc;        \
            size_t channel = image % j->groups * j->oc + row;                                      \
            T* out         = (T*)(void*)j->dst + (image * j->oc + row) * j->positions + first;     \
            ConvPanel pn;                                                                          \
            conv_panel_init(j, first, &pn);                                                        \
            for (size_t r = 0; r < limit - row; r++)                                               \
                for (size_t l = 0; l < pn.cols; l++)                                               \
                    out[r * j->positions + l] = bias ? bias[channel + r] : 0;                      \
            for (size_t k = 0; k < depth; k += CONV_DEPTH) {                                       \
                size_t n = depth - k < CONV_DEPTH ? depth - k : CONV_DEPTH;                        \
                GATHER(j, &pn, src + image * j->ic * j->in_size, k, n, buf);                       \
                GEMM(w + channel * depth + k, depth, buf, out, j->positions, limit - row, n,       \
                     pn.cols);                                                                     \
            }                                                                                      \
        }                                                                                          \
    }

/**
 * simd_panel_gemm_f32 with unit column stride, matching the f64 kernel's signature.
 * @param a (const float*)
 * @param rs (size_t)
 * @param b (const float*)
 * @param c (float*)
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @param cols (size_t)
 * @return (void)
 */
static inline void conv_gemm_f32(const float* a, size_t rs, const float* b, float* c, size_t ldc,
                                 size_t rows, size_t depth, size_t cols) {
    simd_panel_gemm_f32(a, rs, 1, b, c, ldc, rows, depth, cols);
}

CONV_TASK(conv_task, float, conv_gather, conv_gemm_f32)
CONV_TASK(conv_task_f64, double, conv_gather_f64, simd_panel_gemm_f64)

/**
 * Run the adjoint of conv_task for units [start, end), each one chunk of image channels.
 * @param data (void*) - ConvJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void conv_transpose_task(void* data, size_t start, size_t end) {
    const ConvJob* j                                = data;
    _Alignas(64) float buf[CONV_DEPTH * SIMD_PANEL] = {0};
    size_t chunks = (j->ic + j->chunk - 1) / j->chunk, depth = j->ic * j->taps;
    for (size_t u = start; u < end; u++) {
        size_t image = u / chunks, group = image % j->groups, c0 = u % chunks * j->chunk;
        size_t c1      = c0 + j->chunk < j->ic ? c0 + j->chunk : j->ic;
        float* out     = j->dst + image * j->ic * j->in_size;
        const float* w = j->w + group * j->oc * depth;
        for (size_t c = c0; c < c1; c++)
            for (size_t i = 0; i < j->in_size; i++)
                out[c * j->in_size + i] = j->bias ? j->bias[group * j->ic + c] : 0.0f;
        for (size_t first = 0; first < j->positions; first += SIMD_PANEL) {
            ConvPanel pn;
            conv_panel_init(j, first, &pn);
            for (size_t k = 0; k < j->oc; k += CONV_DEPTH) {
                size_t n = j->oc - k < CONV_DEPTH ? j->oc - k : CONV_DEPTH;
                for (size_t i = 0; i < n; i++)
                    memcpy(buf + i * SIMD_PANEL,
                           j->src + (image * j->oc + k + i) * j->positions + first,
                           pn.cols * sizeof(float));
                for (size_t t = c0 * j->taps, m; t < c1 * j->taps; t += m) {
                    float acc[CONV_CHUNK * SIMD_PANEL] = {0};
                    m = c1 * j->taps - t < CONV_CHUNK ? c1 * j->taps - t : CONV_CHUNK;
                    simd_panel_gemm_f32(w + k * depth + t, 1, depth, buf, acc, SIMD_PANEL, m, n,
                                        SIMD_PANEL);
                    conv_scatter(j, &pn, out, t, m, acc);
                }
            }
        }
    }
}

#define CONV_PARTS 16
#define CONV_PART_FLOATS ((size_t)1 << 22)
#define CONV_CHUNK_PANELS 4

typedef struct {
    ConvJob taps;
    const ConvJob* conv;
    float* acc;
    size_t rows, oc_panels, tap_panels, parts;
} ConvWideJob;

/**
 * Accumulate units [start, end) of a wide convolution over their share of the kernel taps.
 * @param data (void*) - ConvWideJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void conv_wide_task(void* data, size_t start, size_t end) {
    const ConvWideJob* wide = data;
    const ConvJob* j        = wide->conv;
    size_t chunks           = (wide->oc_panels + CONV_CHUNK_PANELS - 1) / CONV_CHUNK_PANELS;
    size_t cells            = wide->rows * SIMD_PANEL;
    _Alignas(64) float buf[CONV_DEPTH * SIMD_PANEL] = {0};
    for (size_t u = start; u < end; u++) {
        size_t part = u % wide->parts, group = u / wide->parts / chunks;
        size_t q0 = u / wide->parts % chunks * CONV_CHUNK_PANELS;
        size_t q1 =
            q0 + CONV_CHUNK_PANELS < wide->oc_panels ? q0 + CONV_CHUNK_PANELS : wide->oc_panels;
        float* acc =
            wide->acc + (group * wide->oc_panels * wide->parts + q0 * wide->parts + part) * cells;
        for (size_t q = q0; q < q1; q++)
            memset(acc + (q - q0) * wide->parts * cells, 0, cells * sizeof(float));
        for (size_t t = wide->tap_panels * part / wide->parts;
             t < wide->tap_panels * (part + 1) / wide->parts; t++) {
            size_t per_plane = wide->tap_panels / j->ic, plane = t / per_plane;
            size_t first = t % per_plane * SIMD_PANEL;
            _Alignas(64) float w[CONV_CHUNK_PANELS][SIMD_PANEL][SIMD_PANEL] = {{{0}}};
            ConvPanel pn;
            conv_panel_init(&wide->taps, first, &pn);
            for (size_t o = q0 * SIMD_PANEL; o < q1 * SIMD_PANEL && o < j->oc; o++) {
                const float* row = j->w + ((group * j->oc + o) * j->ic + plane) * j->taps + first;
                for (size_t l = 0; l < pn.cols; l++)
                    w[o / SIMD_PANEL - q0][l][o % SIMD_PANEL] = row[l];
            }
            for (size_t r = 0; r < wide->rows; r += CONV_DEPTH) {
                size_t n = wide->rows - r < CONV_DEPTH ? wide->rows - r : CONV_DEPTH;
                conv_gather(&wide->taps, &pn, j->src + (group * j->ic + plane) * j->in_size, r, n,
                            buf);
                for (size_t q = q0; q < q1; q++)
                    simd_panel_gemm_f32(buf, SIMD_PANEL, 1, w[q - q0][0],
                                        acc + (q - q0) * wide->parts * cells + r * SIMD_PANEL,
                                        SIMD_PANEL, n, pn.cols, SIMD_PANEL);
            }
        }
    }
}

/**
 * Sum the parts of output channel panels [start, end) and write them out.
 * @param data (void*) - ConvWideJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void conv_wide_reduce_task(void* data, size_t start, size_t end) {
    const ConvWideJob* wide = data;
    const ConvJob* j        = wide->conv;
    size_t cells            = wide->rows * SIMD_PANEL;
    for (size_t q = start; q < end; q++) {
        float* acc = wide->acc + q * wide->parts * cells;
        for (size_t part = 1; part < wide->parts; part++)
            for (size_t i = 0; i < cells; i++)
                acc[i] += acc[part * cells + i];
        size_t o0 = q % wide->oc_panels * SIMD_PANEL;
        for (size_t o = o0; o < o0 + SIMD_PANEL && o < j->oc; o++) {
            size_t channel = q / wide->oc_panels * j->oc + o;
            float bias     = j->bias ? j->bias[channel] : 0.0f;
            for (size_t r = 0; r < wide->rows; r++)
                j->dst[(r / j->positions * j->groups * j->oc + channel) * j->positions +
                       r % j->positions] = acc[r * SIMD_PANEL + o - o0] + bias;
        }
    }
}

/**
 * Convolve with a kernel larger than the output, as a weight gradient is, tap panel by tap panel.
 * @param j (const ConvJob*)
 * @return (bool) - false if out of memory
 */
static bool conv_wide(const ConvJob* j) {
    ConvWideJob wide = {.taps       = *j,
                        .conv       = j,
                        .rows       = j->batch * j->positions,
                        .oc_panels  = (j->oc + SIMD_PANEL - 1) / SIMD_PANEL,
                        .tap_panels = j->ic * ((j->taps + SIMD_PANEL - 1) / SIMD_PANEL)};
    for (int a = 0; a < 3; a++) {
        wide.taps.pos[a] = j->k[a], wide.taps.k[a] = j->pos[a];
        wide.taps.s[a] = j->d[a], wide.taps.d[a] = j->s[a];
    }
    wide.taps.positions = j->taps;
    wide.taps.taps      = j->positions;
    wide.taps.in_size   = j->groups * j->ic * j->in_size;
    size_t panels = j->groups * wide.oc_panels, cells = panels * wide.rows * SIMD_PANEL;
    wide.parts =
        wide.tap_panels / CONV_PARTS < CONV_PARTS ? wide.tap_panels / CONV_PARTS : CONV_PARTS;
    if (wide.parts > CONV_PART_FLOATS / cells)
        wide.parts = CONV_PART_FLOATS / cells;
    if (wide.parts < 1)
        wide.parts = 1;
    wide.acc = cml_malloc(wide.parts * cells * sizeof(float));
    if (!wide.acc)
        return false;
    size_t chunks = (wide.oc_panels + CONV_CHUNK_PANELS - 1) / CONV_CHUNK_PANELS;
    cpu_parallel(conv_wide_task, &wide, j->groups * chunks * wide.parts,
                 wide.rows * panels * wide.tap_panels * SIMD_PANEL * SIMD_PANEL);
    cpu_parallel(conv_wide_reduce_task, &wide, panels, wide.parts * cells);
    cml_free(wide.acc);
    return true;
}

#define WGRAD_TILE 4
#define WGRAD_POINTS 36
#define WGRAD_SETUP 12
#define WGRAD_FLOATS ((size_t)1 << 21)

typedef struct {
    const ConvJob* conv;
    float *x, *g, *u;
    size_t group, planes, panels, tiles_w, row, rows, tiles;
} WinoGradJob;

/**
 * Apply the F(4,3) input transform B^T along one axis to n lanes.
 * @param d (const float* const*) - 6 inputs
 * @param v (float* const*) - 6 outputs
 * @param n (size_t)
 * @return (void)
 */
static void wgrad_input_axis(const float* const* d, float* const* v, size_t n) {
    CML_SIMD_LOOP
    for (size_t l = 0; l < n; l++) {
        float d0 = d[0][l], d1 = d[1][l], d2 = d[2][l], d3 = d[3][l], d4 = d[4][l], d5 = d[5][l];
        float a = d4 - 4.0f * d2, b = d3 - 4.0f * d1, c = d4 - d2, e = 2.0f * (d3 - d1);
        v[0][l] = 4.0f * (d0 - d2) + c;
        v[1][l] = a + b;
        v[2][l] = a - b;
        v[3][l] = c + e;
        v[4][l] = c - e;
        v[5][l] = 4.0f * (d1 - d3) + (d5 - d3);
    }
}

/**
 * Apply A, the adjoint of the F(4,3) output transform, along one axis to SIMD_PANEL lanes.
 * @param d (const float*) - 4 inputs, `from` floats apart
 * @param from (size_t)
 * @param v (float*) - 6 outputs, `to` floats apart
 * @param to (size_t)
 * @return (void)
 */
static inline void wgrad_output_axis(const float* restrict d, size_t from, float* restrict v,
                                     size_t to) {
    for (size_t l = 0; l < SIMD_PANEL; l++) {
        float d0 = d[l], d1 = d[from + l], d2 = d[2 * from + l], d3 = d[3 * from + l];
        float a = d0 + d2, b = d1 + d3, c = d0 + 4.0f * d2, e = 2.0f * d1 + 8.0f * d3;
        v[l]          = d0;
        v[to + l]     = a + b;
        v[2 * to + l] = a - b;
        v[3 * to + l] = c + e;
        v[4 * to + l] = c - e;
        v[5 * to + l] = d3;
    }
}

/**
 * Apply G^T, the adjoint of the F(4,3) weight transform, along one axis to SIMD_PANEL lanes.
 * @param d (const float*) - 6 inputs, `from` floats apart
 * @param from (size_t)
 * @param v (float*) - 3 outputs, `to` floats apart
 * @param to (size_t)
 * @return (void)
 */
static inline void wgrad_weight_axis(const float* restrict d, size_t from, float* restrict v,
                                     size_t to) {
    for (size_t l = 0; l < SIMD_PANEL; l++) {
        float a = d[from + l] + d[2 * from + l], b = d[2 * from + l] - d[from + l];
        float c = d[3 * from + l] + d[4 * from + l], e = d[3 * from + l] - d[4 * from + l];
        v[l]          = 0.25f * d[l] + (0.25f * c - a) * (1.0f / 6.0f);
        v[to + l]     = (b + 0.5f * e) * (1.0f / 6.0f);
        v[2 * to + l] = (c - a) * (1.0f / 6.0f) + d[5 * from + l];
    }
}

/**
 * Transform one row of 6x6 input patches of plane c into the points of tiles [at, at + tiles_w).
 * @param w (const WinoGradJob*)
 * @param c (size_t)
 * @param row (size_t) - tile row, counted over the images
 * @param at (size_t)
 * @param tmp (float*) - scratch of 16 * (4 * tiles_w + 4) floats
 * @return (void)
 */
static void wgrad_input_row(const WinoGradJob* w, size_t c, size_t row, size_t at, float* tmp) {
    const ConvJob* j = w->conv;
    size_t tiles_h = w->rows / j->ic, n = w->tiles_w, width = WGRAD_TILE * (n + 1);
    const float* plane = j->src + ((c * j->groups + w->group) * j->ic + row / tiles_h) * j->in_size;
    int H = j->in[1], W = j->in[2], left = j->p[2];
    int top      = (int)(row % tiles_h) * WGRAD_TILE - j->p[1];
    int x1       = W + left < (int)width ? W + left : (int)width;
    float *lines = tmp, *mixed = tmp + 6 * width, *split = tmp + 12 * width;
    const float* in[6];
    float* out[6];
    memset(lines, 0, 6 * width * sizeof(float));
    for (int i = 0; i < 6; i++) {
        if (top + i >= 0 && top + i < H && x1 > left)
            memcpy(lines + (size_t)i * width + left, plane + (size_t)(top + i) * W,
                   (size_t)(x1 - left) * sizeof(float));
        in[i]  = lines + (size_t)i * width;
        out[i] = mixed + (size_t)i * width;
    }
    wgrad_input_axis(in, out, width);
    for (size_t i = 0; i < 6; i++) {
        const float* m = mixed + i * width;
        for (size_t t = 0; t <= n; t++)
            for (size_t k = 0; k < WGRAD_TILE; k++)
                split[k * (n + 1) + t] = m[t * WGRAD_TILE + k];
        for (size_t k = 0; k < 6; k++) {
            in[k]  = split + k % WGRAD_TILE * (n + 1) + k / WGRAD_TILE;
            out[k] = w->x + ((i * 6 + k) * w->planes + c) * w->tiles + at;
        }
        wgrad_input_axis(in, out, n);
    }
}

/**
 * Transform one row of 4x4 output-gradient tiles of channel panel q into tiles [at, at + tiles_w).
 * @param w (const WinoGradJob*)
 * @param q (size_t)
 * @param row (size_t) - tile row, counted over the images
 * @param at (size_t)
 * @return (void)
 */
static void wgrad_output_row(const WinoGradJob* w, size_t q, size_t row, size_t at) {
    const ConvJob* j = w->conv;
    size_t tiles_h = w->rows / j->ic, OW = (size_t)j->k[2], first = q * SIMD_PANEL;
    size_t top = row % tiles_h * WGRAD_TILE, step = w->panels * w->tiles * SIMD_PANEL;
    size_t lanes = j->oc - first < SIMD_PANEL ? j->oc - first : SIMD_PANEL;
    size_t high  = (size_t)j->k[1] - top < WGRAD_TILE ? (size_t)j->k[1] - top : WGRAD_TILE;
    const float* plane =
        j->w + ((w->group * j->oc + first) * j->ic + row / tiles_h) * j->taps + top * OW;
    for (size_t t = 0; t < w->tiles_w; t++) {
        float d[WGRAD_TILE * WGRAD_TILE][SIMD_PANEL] = {{0}}, v[24][SIMD_PANEL];
        size_t col                                   = t * WGRAD_TILE;
        size_t wide = OW - col < WGRAD_TILE ? OW - col : WGRAD_TILE;
        for (size_t l = 0; l < lanes; l++)
            for (size_t i = 0; i < high; i++)
                for (size_t k = 0; k < wide; k++)
                    d[i * WGRAD_TILE + k][l] = plane[l * j->ic * j->taps + i * OW + col + k];
        for (size_t k = 0; k < WGRAD_TILE; k++)
            wgrad_output_axis(d[k], (size_t)WGRAD_TILE * SIMD_PANEL, v[k],
                              (size_t)WGRAD_TILE * SIMD_PANEL);
        float* out = w->g + (q * w->tiles + at + t) * SIMD_PANEL;
        for (size_t i = 0; i < 6; i++)
            wgrad_output_axis(v[i * WGRAD_TILE], SIMD_PANEL, out + i * 6 * step, step);
    }
}

/**
 * Transform channel panels [start, end) of the current block, inputs first, then gradients.
 * @param data (void*) - WinoGradJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void wgrad_transform_task(void* data, size_t start, size_t end) {
    const WinoGradJob* w = data;
    size_t inputs = (w->planes + SIMD_PANEL - 1) / SIMD_PANEL, rows = w->tiles / w->tiles_w;
    float* tmp = NULL;
    if (start < inputs)
        tmp = cml_malloc(16 * WGRAD_TILE * (w->tiles_w + 1) * sizeof(float));
    for (size_t u = start; u < end; u++)
        for (size_t r = 0; r < rows; r++) {
            if (u >= inputs) {
                wgrad_output_row(w, u - inputs, w->row + r, r * w->tiles_w);
                continue;
            }
            for (size_t c = u * SIMD_PANEL; c < (u + 1) * SIMD_PANEL && c < w->planes; c++)
                wgrad_input_row(w, c, w->row + r, r * w->tiles_w, tmp);
        }
    cml_free(tmp);
}

/**
 * Add the current block to points and channel panels [start, end) of the transformed gradient.
 * @param data (void*) - WinoGradJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void wgrad_multiply_task(void* data, size_t start, size_t end) {
    const WinoGradJob* w = data;
    for (size_t u = start; u < end; u++) {
        const float* x = w->x + u / w->panels * w->planes * w->tiles;
        for (size_t k = 0; k < w->tiles; k += CONV_DEPTH)
            simd_panel_gemm_f32(x + k, w->tiles, 1, w->g + (u * w->tiles + k) * SIMD_PANEL,
                                w->u + u * w->planes * SIMD_PANEL, SIMD_PANEL, w->planes,
                                w->tiles - k < CONV_DEPTH ? w->tiles - k : CONV_DEPTH, SIMD_PANEL);
    }
}

/**
 * Turn the accumulated points of input planes [start, end) back into 3x3 weight gradients.
 * @param data (void*) - WinoGradJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void wgrad_finish_task(void* data, size_t start, size_t end) {
    const WinoGradJob* w = data;
    const ConvJob* j     = w->conv;
    size_t step          = w->panels * w->planes * SIMD_PANEL;
    for (size_t c = start; c < end; c++)
        for (size_t o = 0; o < j->oc; o += SIMD_PANEL) {
            const float* u = w->u + (o * w->planes + c * SIMD_PANEL);
            float v[18][SIMD_PANEL], y[9][SIMD_PANEL];
            for (size_t k = 0; k < 6; k++)
                wgrad_weight_axis(u + k * step, 6 * step, v[k], (size_t)6 * SIMD_PANEL);
            for (size_t i = 0; i < 3; i++)
                wgrad_weight_axis(v[i * 6], SIMD_PANEL, y[i * 3], SIMD_PANEL);
            float* out = j->dst + ((c * j->groups + w->group) * j->oc + o) * 9;
            simd_transpose_block_f32(y[0], SIMD_PANEL, out, 9, 9,
                                     j->oc - o < SIMD_PANEL ? j->oc - o : SIMD_PANEL);
        }
}

/**
 * Whether a convolution is 2-D with unit stride and dilation and `cells` are 3x3.
 * @param j (const ConvJob*)
 * @param cells (const int*) - kernel or output sizes of j
 * @return (bool)
 */
static bool conv_unit_3x3(const ConvJob* j, const int* cells) {
    return j->k[0] == 1 && j->in[0] == 1 && j->p[0] == 0 && cells[1] == 3 && cells[2] == 3 &&
           j->s[1] == 1 && j->s[2] == 1 && j->d[1] == 1 && j->d[2] == 1;
}

/**
 * Weight gradient of a unit-stride 3x3 convolution through the adjoint of Winograd F(4,3).
 * @param j (const ConvJob*) - inputs convolved by output gradients, one 3x3 output per pair
 * @return (bool) - false if the shape does not suit it or out of memory
 */
static bool conv_wgrad_winograd(const ConvJob* j) {
    if (j->bias || !conv_unit_3x3(j, j->pos) || j->p[1] < 0 || j->p[2] < 0 || j->batch < 8 ||
        j->oc < 8)
        return false;
    WinoGradJob w  = {.conv    = j,
                      .planes  = j->batch,
                      .panels  = (j->oc + SIMD_PANEL - 1) / SIMD_PANEL,
                      .tiles_w = ((size_t)j->k[2] + WGRAD_TILE - 1) / WGRAD_TILE,
                      .rows    = j->ic * (((size_t)j->k[1] + WGRAD_TILE - 1) / WGRAD_TILE)};
    size_t cells   = WGRAD_POINTS * w.panels * w.planes * SIMD_PANEL;
    size_t per_row = WGRAD_POINTS * w.tiles_w * (w.planes + w.panels * SIMD_PANEL);
    if (WGRAD_POINTS * (w.rows * w.tiles_w + WGRAD_SETUP) * 4 > j->ic * j->taps * 9 * 3)
        return false;
    size_t block = WGRAD_FLOATS / per_row;
    block        = block < 1 ? 1 : block < w.rows ? block : w.rows;
    float* mem   = cml_malloc((cells + block * per_row) * sizeof(float));
    if (!mem)
        return false;
    w.u = mem;
    w.x = mem + cells;
    for (; w.group < j->groups; w.group++) {
        memset(w.u, 0, cells * sizeof(float));
        for (w.row = 0; w.row < w.rows; w.row += block) {
            w.tiles      = (w.rows - w.row < block ? w.rows - w.row : block) * w.tiles_w;
            w.g          = w.x + WGRAD_POINTS * w.planes * w.tiles;
            size_t units = (w.planes + SIMD_PANEL - 1) / SIMD_PANEL + w.panels;
            cpu_parallel(wgrad_transform_task, &w, units,
                         WGRAD_POINTS * units * SIMD_PANEL * w.tiles);
            cpu_parallel(wgrad_multiply_task, &w, WGRAD_POINTS * w.panels, cells * w.tiles);
        }
        cpu_parallel(wgrad_finish_task, &w, w.planes, cells);
    }
    cml_free(mem);
    return true;
}

/**
 * Convolve output rows [start, end) of single-channel groups.
 * @param data (void*) - ConvJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void conv_depthwise_task(void* data, size_t start, size_t end) {
    const ConvJob* j = data;
    int width = j->in[2], n = j->pos[2], reach = j->d[2] * (j->k[2] - 1), pad = j->p[2];
    int step = j->s[2], last = width - 1 - reach + pad;
    int lo = (pad + step - 1) / step, hi = last < 0 ? 0 : last / step + 1;
    lo = lo < n ? lo : n;
    hi = hi < n ? hi : n;
    hi = hi > lo ? hi : lo;
    for (size_t u = start; u < end; u++) {
        int oh             = (int)(u % (size_t)j->pos[1]),
            od             = (int)(u / (size_t)j->pos[1] % (size_t)j->pos[0]);
        size_t plane       = u / ((size_t)j->pos[1] * j->pos[0]);
        size_t channel     = plane % (j->groups * j->oc);
        const float* w     = j->w + channel * j->taps;
        const float* image = j->src + plane / j->oc * j->in_size;
        float* out         = j->dst + u * (size_t)n;
        for (int i = 0; i < n; i++)
            out[i] = j->bias ? j->bias[channel] : 0.0f;
        for (int t = 0; t < j->k[0] * j->k[1]; t++, w += j->k[2]) {
            int z = od * j->s[0] + t / j->k[1] * j->d[0] - j->p[0];
            int y = oh * j->s[1] + t % j->k[1] * j->d[1] - j->p[1];
            if (z < 0 || z >= j->in[0] || y < 0 || y >= j->in[1])
                continue;
            const float* row = image + ((size_t)z * j->in[1] + y) * width;
            if (step == 1 && hi > lo)
                simd_fir_f32(row + (lo - pad), w, (size_t)j->k[2], (size_t)j->d[2], out + lo,
                             (size_t)(hi - lo));
            for (int i = lo; step > 1 && i < hi; i++) {
                const float* x = row + (i * step - pad);
                for (int k = 0; k < j->k[2]; k++)
                    out[i] += w[k] * x[k * j->d[2]];
            }
            for (int i = 0; i < n; i = i + 1 == lo ? hi : i + 1)
                for (int k = 0; k < j->k[2] && (i < lo || i >= hi); k++) {
                    int x = i * step + k * j->d[2] - pad;
                    if (x >= 0 && x < width)
                        out[i] += w[k] * row[x];
                }
        }
    }
}

/**
 * Rewrite a unit-stride transposed convolution as a plain one with flipped, transposed kernels.
 * @param j (const ConvJob*)
 * @param plain (ConvJob*)
 * @return (float*) - the flipped kernels, NULL if no plain convolution matches or out of memory
 */
static float* conv_flip(const ConvJob* j, ConvJob* plain) {
    *plain           = *j;
    plain->ic        = j->oc;
    plain->oc        = j->ic;
    plain->in_size   = j->positions;
    plain->positions = j->in_size;
    for (int a = 0; a < 3; a++) {
        int reach     = j->d[a] * (j->k[a] - 1);
        plain->in[a]  = j->pos[a];
        plain->pos[a] = j->in[a];
        plain->p[a]   = reach - j->p[a];
        if (j->s[a] != 1 || plain->p[a] < 0 || j->in[a] != j->pos[a] + reach - 2 * j->p[a])
            return NULL;
    }
    size_t pairs   = j->ic * j->oc;
    float* flipped = cml_malloc(j->groups * pairs * j->taps * sizeof(float));
    for (size_t f = 0; flipped && f < j->groups * pairs; f++) {
        size_t to = (f / pairs * j->ic + f % j->ic) * j->oc + f / j->ic % j->oc;
        for (size_t t = 0; t < j->taps; t++)
            flipped[(to + 1) * j->taps - 1 - t] = j->w[f * j->taps + t];
    }
    plain->w = flipped;
    return flipped;
}

/**
 * Run a plain convolution with the kernel that suits its shape.
 * @param j (ConvJob*)
 * @param winograd (bool) - whether the Winograd kernel is allowed
 * @return (void)
 */
static void conv_run(ConvJob* j, bool winograd) {
    size_t work = j->batch * j->groups * j->positions * j->taps * j->ic * j->oc;
    if (winograd && j->ic >= WINO_MIN_CHANNELS && conv_unit_3x3(j, j->k) && conv_winograd(j))
        return;
    if (j->taps > j->positions && cml_flag_was_set(CML_FLAG_WINO) && cml_flag(CML_FLAG_WINO) > 0 &&
        conv_wgrad_winograd(j))
        return;
    if (j->taps > j->positions && conv_wide(j))
        return;
    if (j->ic == 1 && j->groups > 1) {
        cpu_parallel(conv_depthwise_task, j,
                     j->batch * j->groups * j->oc * (size_t)j->pos[0] * (size_t)j->pos[1], work);
        return;
    }
    j->chunk = CONV_CHUNK;
    cpu_parallel(conv_task, j,
                 j->batch * j->groups * ((j->oc + CONV_CHUNK - 1) / CONV_CHUNK) *
                     ((j->positions + SIMD_PANEL - 1) / SIMD_PANEL),
                 work);
}

/**
 * Float32 convolution or transposed convolution over 2 or 3 spatial axes, or a plain f64 one.
 * @param node (struct IRNode*)
 * @param out_data (float*) - holds doubles when the output is f64
 * @return (int) - 0, or -1 on missing operands or parameters
 */
static int cpu_conv_f32(struct IRNode* node, float* out_data) {
    const Tensor *x = node->inputs[0], *w = node->inputs[1], *out = node->output;
    const Tensor* bias = node->num_inputs >= 3 ? node->inputs[2] : NULL;
    int nsp            = x->ndim - 2;
    if (!x->data || !w->data || nsp < 2 || nsp > 3 || w->ndim != x->ndim)
        return -1;
    bool transposed = false, winograd = false;
    const int *stride = NULL, *padding = NULL, *dilation = NULL;
    int groups = 1;
    if (node->type == UOP_CONV2D && node->params) {
        const Conv2DParams* p = node->params;
        stride = p->stride, padding = p->padding, dilation = p->dilation, groups = p->groups;
        winograd = p->use_winograd;
    } else if (node->type == UOP_CONV3D && node->params) {
        const Conv3DParams* p = node->params;
        stride = p->stride, padding = p->padding, dilation = p->dilation;
    } else if (node->type == UOP_CONV_TRANSPOSE2D && node->params) {
        const ConvTranspose2DParams* p = node->params;
        stride = p->stride, padding = p->padding, dilation = p->dilation, groups = p->groups;
        transposed = true;
        winograd   = winograd_beneficial(x->shape[1], out->shape[1], x->shape[2], x->shape[3]);
    } else if (node->type == UOP_CONV_TRANSPOSE3D && node->params) {
        const ConvTranspose3DParams* p = node->params;
        stride = p->stride, padding = p->padding, dilation = p->dilation;
        transposed = true;
    } else if (node->type != UOP_CONV2D) {
        return -1;
    }

    const Tensor *image = transposed ? out : x, *windows = transposed ? x : out;
    ConvJob job = {.src       = x->data,
                   .w         = w->data,
                   .bias      = bias ? bias->data : NULL,
                   .dst       = out_data,
                   .batch     = (size_t)x->shape[0],
                   .groups    = groups > 1 ? (size_t)groups : 1,
                   .ic        = (size_t)w->shape[1],
                   .in_size   = 1,
                   .positions = 1,
                   .taps      = 1};
    job.oc      = (size_t)w->shape[0] / job.groups;
    for (int a = 0; a < 3; a++) {
        int i     = a - (3 - nsp);
        job.in[a] = i < 0 ? 1 : image->shape[2 + i];
        job.k[a] = i < 0 ? 1 : w->shape[2 + i], job.pos[a] = i < 0 ? 1 : windows->shape[2 + i];
        job.s[a] = i < 0 || !stride ? 1 : stride[i], job.p[a] = i < 0 || !padding ? 0 : padding[i];
        job.d[a] = i < 0 || !dilation ? 1 : dilation[i];
        job.in_size *= (size_t)job.in[a];
        job.positions *= (size_t)job.pos[a];
        job.taps *= (size_t)job.k[a];
    }
    if (cml_flag_was_set(CML_FLAG_WINO))
        winograd = cml_flag(CML_FLAG_WINO) > 0;
    if (out->numel == 0)
        return 0;
    if (out->dtype == DTYPE_FLOAT64) {
        job.chunk = CONV_CHUNK;
        cpu_parallel(conv_task_f64, &job,
                     job.batch * job.groups * ((job.oc + CONV_CHUNK - 1) / CONV_CHUNK) *
                         ((job.positions + SIMD_PANEL - 1) / SIMD_PANEL),
                     job.batch * job.groups * job.positions * job.taps * job.ic * job.oc);
        return 0;
    }
    if (!transposed) {
        conv_run(&job, winograd);
        return 0;
    }
    bool flips = (winograd && job.oc >= WINO_MIN_CHANNELS && conv_unit_3x3(&job, job.k)) ||
                 (job.oc == 1 && job.groups > 1);
    ConvJob plain;
    float* flipped = flips ? conv_flip(&job, &plain) : NULL;
    if (flipped) {
        conv_run(&plain, winograd);
        cml_free(flipped);
        return 0;
    }
    job.chunk = job.taps < CONV_CHUNK ? CONV_CHUNK / job.taps : 1;
    cpu_parallel(conv_transpose_task, &job,
                 job.batch * job.groups * ((job.ic + job.chunk - 1) / job.chunk),
                 job.batch * job.groups * job.positions * job.taps * job.ic * job.oc);
    return 0;
}

/**
 * Float convolution of a non-f32 node: f64 runs directly, f16 and bf16 through f32.
 * @param node (struct IRNode*)
 * @return (int) - 0, or -1 on an unsupported dtype, mismatched operands or out of memory
 */
static int cpu_conv_float(struct IRNode* node) {
    Tensor* out = node->output;
    DType dt    = out->dtype;
    int n       = node->num_inputs >= 3 && node->inputs[2] ? 3 : 2;
    if (dt == DTYPE_FLOAT64) {
        for (int i = 0; i < n; i++)
            if (node->inputs[i]->dtype != dt)
                return -1;
        return cpu_conv_f32(node, out->data);
    }
    if (!is_half_dtype(dt))
        return -1;
    Tensor wide[3];
    Tensor* in[3] = {NULL};
    void* tmp[4]  = {NULL};
    float* obuf   = result_as(out, DTYPE_FLOAT32, &tmp[3]);
    bool ok       = obuf != NULL;
    for (int i = 0; ok && i < n; i++) {
        ok = node->inputs[i]->dtype == dt;
        if (!ok)
            break;
        wide[i]       = *node->inputs[i];
        wide[i].data  = operand_as(node->inputs[i], DTYPE_FLOAT32, &tmp[i]);
        wide[i].dtype = DTYPE_FLOAT32;
        in[i]         = &wide[i];
        ok            = wide[i].data != NULL;
    }
    struct IRNode shallow = *node;
    shallow.inputs        = in;
    shallow.num_inputs    = n;
    ok                    = ok && cpu_conv_f32(&shallow, obuf) == 0 &&
         cml_cast_buffer(obuf, DTYPE_FLOAT32, out->data, dt, out->numel) == 0;
    for (int i = 0; i < 4; i++)
        cml_free(tmp[i]);
    return ok ? 0 : -1;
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

    case UOP_CHANNEL_NORM:
        if (exec_channel_norm(node, out_data) != 0)
            return -1;
        break;

    case UOP_MAX_REDUCE_BWD: {
        const MaxReduceBwdParams* p = (const MaxReduceBwdParams*)node->params;
        MaxBwdJob job = {in1_data, in2_data, node->inputs[2]->data, out_data, p->len, p->inner};
        cpu_parallel(max_reduce_bwd_task, &job, out->numel / (p->len * p->inner), out->numel);
        break;
    }

    case UOP_MATMUL: {
        int qrc = in1_data ? matmul_gguf(node, in1_data, out_data) : 1;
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
            if (out->dtype == DTYPE_FLOAT64 && dctx && dctx->initialized &&
                tensor_is_contiguous(a) && tensor_is_contiguous(b) && tensor_is_contiguous(out)) {
                int ok = 1;
                for (int bt = 0; ok && bt < batch; bt++) {
                    const double* ap = (const double*)a->data + (size_t)bt * a_stride;
                    const double* bp = (const double*)b->data + (size_t)bt * b_stride;
                    double* cp       = (double*)out->data + (size_t)bt * (size_t)M * (size_t)N;
                    ok               = cml_blas_dgemm(dctx, ap, bp, cp, M, N, K, 1.0, 0.0) == 0;
                }
                if (ok)
                    return mark_executed(node);
            }
            if ((out->dtype == DTYPE_FLOAT16 || out->dtype == DTYPE_BFLOAT16) && dctx &&
                dctx->initialized && tensor_is_contiguous(a) && tensor_is_contiguous(b) &&
                tensor_is_contiguous(out)) {
                float* af = (float*)cml_malloc(a->numel * sizeof(float));
                float* bf = (float*)cml_malloc(b->numel * sizeof(float));
                float* cf = (float*)cml_malloc(out->numel * sizeof(float));
                int ok    = af && bf && cf &&
                         cml_cast_buffer(a->data, a->dtype, af, DTYPE_FLOAT32, a->numel) == 0 &&
                         cml_cast_buffer(b->data, b->dtype, bf, DTYPE_FLOAT32, b->numel) == 0;
                for (int bt = 0; ok && bt < batch; bt++) {
                    const float* ap = af + (size_t)bt * a_stride;
                    const float* bp = bf + (size_t)bt * b_stride;
                    float* cp       = cf + (size_t)bt * (size_t)M * (size_t)N;
                    ok              = cml_blas_sgemm(dctx, ap, bp, cp, M, N, K, 1.0f, 0.0f) == 0;
                }
                if (ok)
                    ok = cml_cast_buffer(cf, DTYPE_FLOAT32, out->data, out->dtype, out->numel) == 0;
                cml_free(af);
                cml_free(bf);
                cml_free(cf);
                if (ok)
                    return mark_executed(node);
            }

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
        if (b->quant_type == CML_QUANT_AFFINE_INT8 && b->data) {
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

        if (out->dtype != DTYPE_FLOAT32) {
            Tensor* bias_t = (node->num_inputs >= 3) ? node->inputs[2] : NULL;
            DType cdt      = (out->dtype == DTYPE_FLOAT64 || input_t->dtype == DTYPE_FLOAT64 ||
                         weight_t->dtype == DTYPE_FLOAT64)
                                 ? DTYPE_FLOAT64
                                 : DTYPE_FLOAT32;
            void* xt       = NULL;
            void* wt       = NULL;
            void* yt       = NULL;
            const void* xd = operand_as(input_t, cdt, &xt);
            const void* wd = operand_as(weight_t, cdt, &wt);
            int ok         = xd && wd;
            if (ok && cdt == DTYPE_FLOAT64) {
                double* yd            = (out->dtype == DTYPE_FLOAT64)
                                            ? (double*)out->data
                                            : (double*)cml_malloc(out->numel * sizeof(double));
                yt                    = (out->dtype == DTYPE_FLOAT64) ? NULL : yd;
                ok                    = yd != NULL;
                CMLBlasContext* dblas = get_blas_context();
                if (ok && dblas && dblas->initialized)
                    ok = cml_blas_dgemm_ex(dblas, (const double*)xd, (const double*)wd, yd,
                                           (int)total_rows, N, K, 1.0, 0.0, false, true) == 0;
                else if (ok) {
                    const double* x = (const double*)xd;
                    const double* w = (const double*)wd;
                    for (size_t m = 0; m < total_rows; m++)
                        for (int n = 0; n < N; n++) {
                            double sum = 0.0;
                            for (int k = 0; k < K; k++)
                                sum += x[m * (size_t)K + (size_t)k] *
                                       w[(size_t)n * (size_t)K + (size_t)k];
                            yd[m * (size_t)N + (size_t)n] = sum;
                        }
                }
                if (ok && bias_t && bias_t->data) {
                    void* bt         = NULL;
                    const double* bd = (const double*)operand_as(bias_t, DTYPE_FLOAT64, &bt);
                    ok               = bd != NULL;
                    if (ok)
                        for (size_t m = 0; m < total_rows; m++)
                            for (int n = 0; n < N; n++)
                                yd[m * (size_t)N + (size_t)n] += bd[n];
                    cml_free(bt);
                }
                if (ok && out->dtype != DTYPE_FLOAT64)
                    ok = cml_cast_buffer(yd, DTYPE_FLOAT64, out->data, out->dtype, out->numel) == 0;
            } else if (ok) {
                float* yf             = (float*)cml_malloc(out->numel * sizeof(float));
                yt                    = yf;
                ok                    = yf != NULL;
                CMLBlasContext* hblas = get_blas_context();
                if (ok && hblas && hblas->initialized)
                    ok = cml_blas_sgemm_ex(hblas, (const float*)xd, (const float*)wd, yf,
                                           (int)total_rows, N, K, 1.0f, 0.0f, false, true) == 0;
                else if (ok) {
                    const float* x = (const float*)xd;
                    const float* w = (const float*)wd;
                    for (size_t m = 0; m < total_rows; m++)
                        for (int n = 0; n < N; n++) {
                            float sum = 0.0f;
                            for (int k = 0; k < K; k++)
                                sum += x[m * (size_t)K + (size_t)k] *
                                       w[(size_t)n * (size_t)K + (size_t)k];
                            yf[m * (size_t)N + (size_t)n] = sum;
                        }
                }
                if (ok && bias_t && bias_t->data) {
                    void* bt        = NULL;
                    const float* bd = (const float*)operand_as(bias_t, DTYPE_FLOAT32, &bt);
                    ok              = bd != NULL;
                    if (ok)
                        for (size_t m = 0; m < total_rows; m++)
                            for (int n = 0; n < N; n++)
                                yf[m * (size_t)N + (size_t)n] += bd[n];
                    cml_free(bt);
                }
                if (ok)
                    ok = cml_cast_buffer(yf, DTYPE_FLOAT32, out->data, out->dtype, out->numel) == 0;
            }
            cml_free(xt);
            cml_free(wt);
            cml_free(yt);
            if (!ok)
                return -1;
            break;
        }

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
            int rc = cml_dtype_is_int(out->dtype) ? cpu_conv2d_generic(node, out->dtype)
                                                  : cpu_conv_float(node);
            if (rc == 0)
                return mark_executed(node);
            return -1;
        }

        if (cpu_conv_f32(node, out_data) != 0)
            return -1;
        break;
    }

    case UOP_CONV3D:
    case UOP_CONV_TRANSPOSE2D:
    case UOP_CONV_TRANSPOSE3D:
        if (!in1_data || !in2_data || cpu_conv_f32(node, out_data) != 0)
            return -1;
        break;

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
    CMLExecutionPlan* plan;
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

#define RESHAPE_SCAN_MIN 4096

/**
 * Whether `node` is the only node of the graph that reads its first input.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
static bool only_reader(const struct IRNode* node) {
    const Tensor* in = node->inputs[0];
    for (const struct IRNode* n = in->ir_node->next; n; n = n->next)
        for (int k = 0; n != node && n->inputs && k < n->num_inputs; k++)
            if (n->inputs[k] == in)
                return false;
    return true;
}

/**
 * Give a reshape its input's buffer instead of a copy when nothing else holds that input.
 * @param node (struct IRNode*)
 * @param plan (CMLExecutionPlan*) - plan the program runs with, or NULL
 * @return (bool) - false when the reshape still has to run
 */
static bool reshape_takes_input(struct IRNode* node, CMLExecutionPlan* plan) {
    Tensor *out = node->output,
           *in  = node->num_inputs == 1 && node->inputs ? node->inputs[0] : NULL;
    if ((node->type != UOP_RESHAPE && node->type != UOP_FLATTEN && node->type != UOP_UNFLATTEN) ||
        node->requires_grad || !in || !in->data || !in->ir_node || !in->ir_node->is_executed ||
        in->external_refs > 0 || in->ref_count > 1 + in->lent_refs + in->graph_internal ||
        !in->is_contiguous || in->storage_offset != 0 || in->numel != out->numel ||
        in->dtype != out->dtype || in->device != out->device || out->storage ||
        (out->data && out->owns_data))
        return false;
    if (in->owns_data) {
        tensor_storage_share(out, in);
        if (!out->storage)
            return false;
        out->data      = in->data;
        out->owns_data = false;
    } else {
        if (in->storage || out->numel < RESHAPE_SCAN_MIN || !only_reader(node) ||
            !cml_plan_hand_over(plan, in, out))
            return false;
        if (in->ir_context)
            cml_intern_remove(in->ir_context->intern_table, in->ir_node);
    }
    mark_executed(node);
    return true;
}

/**
 * Whether CPU executes go through TinyJit: TINYJIT=1, or the TINYJIT_REPLAY opt-in.
 * @return (int)
 */
static int cml_tinyjit_active(void) {
    return cml_flag_enabled(CML_FLAG_TINYJIT) || cml_flag_enabled(CML_FLAG_TINYJIT_REPLAY);
}

/**
 * Let a movement op that keeps one contiguous run of its input read it in place, copy-on-write.
 * @param node (struct IRNode*)
 * @return (bool) - false when the node still has to run
 */
static bool view_shares_input(struct IRNode* node) {
    Tensor *out = node->output,
           *in  = node->num_inputs == 1 && node->inputs ? node->inputs[0] : NULL;
    if (!in || !in->write_tracked || !cml_ir_is_view_op(node->type) || cml_tinyjit_active() ||
        (node->type == UOP_RESHAPE && out->storage))
        return false;
    int64_t start = cml_rangeify_run_start(node);
    if (start < 0 || !tensor_snapshot(out, in, (size_t)start))
        return false;
    mark_executed(node);
    return true;
}

/**
 * Count an executed node, and the bytes its graph produced since the last early retirement.
 * @param ir (CMLGraph_t)
 * @param node (const struct IRNode*)
 * @return (void)
 */
static void exec_count_node(CMLGraph_t ir, const struct IRNode* node) {
    g_total_nodes_executed++;
    ir->retire_bytes += node->output->numel * cml_dtype_size(node->output->dtype);
}

/**
 * Run lowered steps, reporting the first failing step.
 * @param ir CMLGraph_t
 * @param prog const CMLExecProgram*
 * @return int
 */
static int cml_run_program(CMLGraph_t ir, const CMLExecProgram* prog) {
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

        if (view_shares_input(node) || reshape_takes_input(node, prog->plan)) {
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
        exec_count_node(ir, node);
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

    CMLExecProgram prog = {.plan = plan && plan->valid ? plan : NULL};
    if (cml_lower_to_program(start, &prog) != 0)
        return -1;
    int rc = cml_run_program(ir, &prog);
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

#define RETIRE_MIN_BYTES ((size_t)32 << 20)

/**
 * Retire dead executed nodes around a top-level run when enough piled up and the graph is free.
 * @param ir (CMLGraph_t)
 * @param due (bool) - whether the caller's limit is reached
 * @return (void)
 */
static void retire_if(CMLGraph_t ir, bool due) {
    if (!due || g_exec_depth > 0 || g_in_jit || cml_in_eager_realize() || cml_tinyjit_active() ||
        cml_viz_enabled() || ir == cml_ir_get_auto_capture_context())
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
 * Whether graphs run on the CPU executor, so CPU-only composite ops may be built.
 * @return (bool)
 */
bool cml_ir_targets_cpu(void) {
    CMLBackendType backend;
    CMLDispatchContext* ctx;
    return !ir_resolve_env_backend(&backend, &ctx);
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
        retire_if(ir, ir->node_count >= ir->retire_watermark);
    return rc;
}

/**
 * List the unexecuted nodes `target` needs, producers first; caller frees, NULL if out of memory.
 * @param target (struct IRNode*)
 * @param count (size_t*)
 * @return (struct IRNode**)
 */
static struct IRNode** pending_cone(struct IRNode* target, size_t* count) {
    typedef struct {
        struct IRNode* node;
        int next;
    } Frame;
    size_t cap = 64, top = 0, n = 0;
    Frame* stack          = cml_malloc(cap * sizeof(*stack));
    struct IRNode** order = cml_malloc(cap * sizeof(*order));
    bool ok               = stack && order;
    if (ok) {
        target->is_used = true;
        stack[top++]    = (Frame){target, 0};
    }
    while (ok && top > 0) {
        Frame* f            = &stack[top - 1];
        struct IRNode* node = f->node;
        if (!node->inputs || f->next >= node->num_inputs) {
            order[n++] = node;
            top--;
            continue;
        }
        Tensor* in         = node->inputs[f->next++];
        struct IRNode* src = in ? in->ir_node : NULL;
        if (!src || src->is_used || (src->is_executed && in->is_executed))
            continue;
        if (top + n + 1 > cap) {
            Frame* s2          = cml_realloc(stack, 2 * cap * sizeof(*stack));
            stack              = s2 ? s2 : stack;
            struct IRNode** o2 = s2 ? cml_realloc(order, 2 * cap * sizeof(*order)) : NULL;
            order              = o2 ? o2 : order;
            ok                 = s2 && o2;
            cap *= 2;
            if (!ok)
                break;
        }
        src->is_used = true;
        stack[top++] = (Frame){src, 0};
    }
    for (size_t i = 0; i < n; i++)
        order[i]->is_used = false;
    while (top > 0)
        stack[--top].node->is_used = false;
    cml_free(stack);
    if (!ok) {
        cml_free(order);
        return NULL;
    }
    *count = n;
    return order;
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

    size_t count         = 0;
    struct IRNode** cone = pending_cone(target_node, &count);
    if (!cone)
        return -1;

    int first_error     = 0;
    const int debug     = cml_flag(CML_FLAG_DEBUG);
    const int check_nan = cml_flag_enabled(CML_FLAG_CHECK_NAN);
    size_t step         = 0;
    for (size_t i = 0; i < count; i++) {
        struct IRNode* node = cone[i];
        if (!node->is_executed && node->output) {
            const double t0 = debug >= 2 ? cml_monotonic_ms() : 0.0;
            bool upstream   = exec_inputs_failed(node);
            int rc          = upstream ? -1 : view_shares_input(node) ? 0 : cpu_execute_node(node);
            bool nonfinite  = rc == 0 && check_nan && exec_output_nonfinite(node, &first_error);
            if (debug >= 2)
                exec_debug_step(step, node, CML_DISPATCH_CPU, cml_monotonic_ms() - t0,
                                nonfinite ? -1 : rc);
            step++;
            if (rc != 0 || nonfinite)
                exec_record_failure(node, upstream || nonfinite, &first_error);
            exec_count_node(ir, node);
        }
    }
    cml_free(cone);

    return first_error;
}

/**
 * Execute only the nodes `target_node` needs, then retire executed nodes no longer needed.
 * @param ir (CMLGraph_t)
 * @param target_node (struct IRNode*)
 * @return (int)
 */
int cml_ir_execute_up_to(CMLGraph_t ir, struct IRNode* target_node) {
    if (ir && ir->retire_bytes >= RETIRE_MIN_BYTES) {
        ir->retire_bytes = 0;
        retire_if(ir, true);
    }
    cml_ir_exec_enter();
    int rc = ir_execute_up_to_impl(ir, target_node);
    cml_ir_exec_leave();
    if (rc == 0)
        retire_if(ir, ir->node_count >= ir->retire_watermark);
    return rc;
}
