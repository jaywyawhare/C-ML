# C-ML Optimization Guide

The optimization techniques C-ML implements, how they work, and how to enable them.


## Table of Contents

1. [Overview](#overview)
1. [SIMD Vectorization](#1-simd-vectorization)
1. [Memory Optimizations](#2-memory-optimizations)
1. [Parallelization](#3-parallelization)
1. [BLAS Integration](#4-blas-integration)
1. [IR Graph Optimizations](#5-ir-graph-optimizations)
1. [Operation Fusion](#6-operation-fusion)
1. [LLVM JIT Backend](#7-llvm-jit-backend)
1. [Caching](#8-caching)
1. [GPU Backends](#9-gpu-backends)
1. [Compiler Optimizations](#10-compiler-optimizations)
1. [Profiling](#11-profiling)
1. [Best Practices](#best-practices)


## Overview

C-ML employs a multi-level optimization strategy that operates at different stages of the computation pipeline:

```
User Code
     |
     v
IR Optimizations       DCE, operator fusion (11+ patterns), cache locality reordering
     |
     v
LLVM JIT (optional)    IR -> LLVM IR, optimization passes, native codegen, kernel cache
     |
     v
Runtime                SIMD (SSE/AVX/AVX-512/NEON), threading, BLAS, kernel cache, memory pools
     |
     v
Hardware (CPU/GPU)
```


## 1. SIMD Vectorization

**Files:** `include/ops/simd_math.h`, `src/ops/simd_math.c`

SIMD (Single Instruction, Multiple Data) allows processing multiple data elements with a single instruction, providing significant speedup for element-wise operations.

### 1.1 Runtime Detection

C-ML detects SIMD capabilities at runtime using CPUID (x86) or compile-time detection (ARM):

```c
typedef struct {
    bool has_sse;      // SSE/SSE2 (128-bit, 4 floats)
    bool has_sse4;     // SSE4.1/4.2
    bool has_avx;      // AVX (256-bit, 8 floats)
    bool has_avx2;     // AVX2 + FMA
    bool has_avx512;   // AVX-512F (512-bit, 16 floats)
    bool has_neon;     // ARM NEON (128-bit, 4 floats)
    bool has_sleef;    // SLEEF library available
} CMLSimdCaps;

const CMLSimdCaps* caps = cml_get_simd_caps();
```

### 1.2 Detection Implementation (x86)

```c
static CMLSimdCaps cml_detect_simd_caps(void) {
    CMLSimdCaps caps = {0};
    int info[4];
    cpuid(info, 0);
    int max_leaf = info[0];

    if (max_leaf >= 1) {
        cpuid(info, 1);
        caps.has_sse = (info[3] & (1 << 25)) != 0;   // SSE
        caps.has_sse4 = (info[2] & (1 << 19)) != 0;  // SSE4.1

        // Check OS support for AVX via XSAVE
        bool os_uses_xsave = (info[2] & (1 << 27)) != 0;
        bool cpu_has_avx = (info[2] & (1 << 28)) != 0;

        if (os_uses_xsave && cpu_has_avx) {
            unsigned long long xcr0 = xgetbv(0);
            bool os_saves_ymm = (xcr0 & 6) == 6;

            if (os_saves_ymm) {
                caps.has_avx = true;
                if (max_leaf >= 7) {
                    cpuid_count(info, 7, 0);
                    caps.has_avx2 = (info[1] & (1 << 5)) != 0;
                    caps.has_avx512 = (info[1] & (1 << 16)) != 0;
                }
            }
        }
    }
    return caps;
}
```

### 1.3 Vectorized Operations

| Category    | Operations                                                                                   |
| ----------- | -------------------------------------------------------------------------------------------- |
| **Unary**   | `exp`, `log`, `sqrt`, `rsqrt`, `recip`, `abs`, `sin`, `cos`, `tan`, `tanh`, `sigmoid`, `neg` |
| **Binary**  | `add`, `sub`, `mul`, `div`, `pow`, `min`, `max`, `cmplt`, `cmpgt`                            |
| **Ternary** | `where` (conditional select)                                                                 |
| **Matrix**  | `transpose` (cache-blocked)                                                                  |

### 1.4 AVX-512 Example: Exponential

```c
static inline __m512 exp_poly_avx512(__m512 x) {
    // Clamp to prevent overflow
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.0f)),
                      _mm512_set1_ps(-88.0f));

    // Range reduction: x = k*ln(2) + r
    __m512 k = _mm512_roundscale_ps(
        _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT
    );
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.6931471805599453f), x);

    // 6th-order polynomial approximation for exp(r)
    __m512 result = _mm512_fmadd_ps(_mm512_set1_ps(0.001388889f), r,
                                     _mm512_set1_ps(0.008333333f));
    result = _mm512_fmadd_ps(result, r, _mm512_set1_ps(0.041666667f));
    result = _mm512_fmadd_ps(result, r, _mm512_set1_ps(0.166666667f));
    result = _mm512_fmadd_ps(result, r, _mm512_set1_ps(0.5f));
    result = _mm512_fmadd_ps(result, r, _mm512_set1_ps(1.0f));
    result = _mm512_fmadd_ps(result, r, _mm512_set1_ps(1.0f));

    // Scale by 2^k using integer manipulation
    __m512i ki = _mm512_cvtps_epi32(k);
    ki = _mm512_add_epi32(ki, _mm512_set1_epi32(127));
    ki = _mm512_slli_epi32(ki, 23);
    __m512 scale = _mm512_castsi512_ps(ki);

    return _mm512_mul_ps(result, scale);
}
```

### 1.5 SLEEF Integration

SLEEF (SIMD Library for Evaluating Elementary Functions) provides high-accuracy vectorized math. C-ML dynamically loads SLEEF at runtime:

```c
static int try_load_sleef(void) {
    const char* sleef_paths[] = {
        "libsleef.so", "libsleef.so.3",
        "/usr/lib/libsleef.so", "/usr/local/lib/libsleef.so",
        NULL
    };

    for (int i = 0; sleef_paths[i]; i++) {
        g_sleef_handle = dlopen(sleef_paths[i], RTLD_LAZY);
        if (g_sleef_handle) {
            sleef_expf8 = dlsym(g_sleef_handle, "Sleef_expf8_u10");
            sleef_logf8 = dlsym(g_sleef_handle, "Sleef_logf8_u10");
            // ... more functions
            return 1;
        }
    }
    return 0;
}
```

### 1.6 Parallel SIMD Operations

For large arrays (>10,000 elements), operations run in parallel:

```c
void simd_set_parallel_threshold(size_t threshold);

void simd_add_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_mul_f32_parallel(const float* a, const float* b, float* out, size_t n);
void simd_exp_f32_parallel(const float* in, float* out, size_t n);
float simd_sum_f32_parallel(const float* data, size_t n);  // Parallel reduction
```


## 2. Memory Optimizations

Allocation goes through `cml_malloc`/`cml_free` (`src/alloc/cml_allocator.c`): size-class bins with
per-thread caches that are flushed back to the central bins when a thread exits. Large blocks use the TLSF
allocator (`src/alloc/tlsf_alloc.c`) for O(1) allocation and free. Execution buffers are recycled through
the executor's buffer cache, and cached execution plans lend their buffers to graph outputs positionally.

## 3. Parallelization

**Files:** `include/backend/threadpool.h`, `src/backend/threadpool.c`

### 3.1 Thread Pool

C-ML uses a global thread pool for parallel operations:

```c
typedef struct ThreadPool {
    Worker* workers;
    size_t num_threads;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    TaskNode* task_queue_head;
    bool shutdown;
} ThreadPool;

ThreadPool* pool = threadpool_create(0);  // 0 = auto-detect CPU count
ThreadPool* global = threadpool_get_global();
```

### 3.2 Parallel For

```c
typedef void (*TaskFunc)(void* data, size_t start, size_t end);

void threadpool_parallel_for(ThreadPool* pool, TaskFunc func, void* data, size_t n) {
    if (pool->num_threads == 1 || n < 1000) {
        // Sequential for small tasks
        func(data, 0, n);
        return;
    }

    // Distribute work: each thread gets n/num_threads elements
    for (size_t i = 0; i < pool->num_threads; i++) {
        size_t chunk_size = n / pool->num_threads;
        size_t start = i * chunk_size;
        size_t end = (i == pool->num_threads - 1) ? n : start + chunk_size;
        // Submit chunk to worker
    }

    // Wait for all workers
    threadpool_wait(pool);
}
```

### 3.3 Worker Thread Implementation

```c
static void* worker_thread(void* arg) {
    Worker* worker = (Worker*)arg;
    ThreadPool* pool = worker->pool;

    while (1) {
        pthread_mutex_lock(&pool->mutex);

        // Wait for tasks
        while (!pool->shutdown && pool->task_queue_head == NULL) {
            pthread_cond_wait(&pool->task_cond, &pool->mutex);
        }

        if (pool->shutdown) break;

        TaskNode* task_node = pool->task_queue_head;
        pthread_mutex_unlock(&pool->mutex);

        // Execute assigned chunk
        size_t chunk_size = task.total_size / pool->num_threads;
        size_t start = worker->id * chunk_size;
        size_t end = (worker->id == pool->num_threads - 1)
                    ? task.total_size : start + chunk_size;

        task.func(task.data, start, end);

        // Signal completion
        pthread_cond_broadcast(&pool->cond);
    }
    return NULL;
}
```


## 4. BLAS Integration

**Files:** `include/backend/blas.h`, `src/backend/blas.c`

BLAS (Basic Linear Algebra Subprograms) provides highly optimized matrix operations.

### 4.1 Dynamic Library Loading

C-ML dynamically loads BLAS at runtime, trying multiple libraries in order of performance:

```c
static const char* blas_library_paths[] = {
#ifdef __linux__
    "libmkl_rt.so",       // Intel MKL (fastest)
    "libopenblas.so.0",   // OpenBLAS
    "libopenblas.so",
    "libatlas.so",        // ATLAS
    "libcblas.so.3",      // Reference CBLAS
#elif defined(__APPLE__)
    "/System/Library/Frameworks/Accelerate.framework/Accelerate",
    "libopenblas.dylib",
#endif
    NULL
};

// Environment variable override
const char* env_blas = getenv("BLAS_LIB");
```

### 4.2 BLAS Operations

```c
// GEMM: C = alpha * A @ B + beta * C
int cml_blas_sgemm(CMLBlasContext* ctx,
                   const float* A, const float* B, float* C,
                   int M, int N, int K,
                   float alpha, float beta);

// GEMV: y = alpha * A @ x + beta * y
int cml_blas_sgemv(CMLBlasContext* ctx,
                   const float* A, const float* x, float* y,
                   int M, int N, float alpha, float beta);

// AXPY: y = alpha * x + y
int cml_blas_saxpy(CMLBlasContext* ctx,
                   const float* x, float* y, int n, float alpha);

// DOT: result = x · y
float cml_blas_sdot(CMLBlasContext* ctx, const float* x, const float* y, int n);

// NRM2: result = ||x||₂
float cml_blas_snrm2(CMLBlasContext* ctx, const float* x, int n);
```

### 4.3 SGEMM Implementation

```c
int cml_blas_sgemm(CMLBlasContext* ctx,
                   const float* A, const float* B, float* C,
                   int M, int N, int K,
                   float alpha, float beta) {
    if (ctx->cblas_sgemm) {
        // CBLAS interface (row-major)
        ctx->cblas_sgemm(
            CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, CML_BLAS_NO_TRANS,
            M, N, K,
            alpha, A, K,    // A is M x K
            B, N,           // B is K x N
            beta, C, N      // C is M x N
        );
        return 0;
    } else if (ctx->sgemm_) {
        // Fortran BLAS (column-major) - compute C^T = B^T @ A^T
        char transA = 'N', transB = 'N';
        ctx->sgemm_(&transA, &transB, &N, &M, &K,
                    &alpha, B, &N, A, &K, &beta, C, &N);
        return 0;
    }
    return -1;
}
```

### 4.4 Fallback: Blocked Matrix Multiplication

When BLAS is unavailable, C-ML uses cache-blocked multiplication:

```c
// Cache-blocked matmul (32x32 blocks)
const int BLOCK = 32;
for (int i0 = 0; i0 < M; i0 += BLOCK) {
    for (int j0 = 0; j0 < N; j0 += BLOCK) {
        for (int k0 = 0; k0 < K; k0 += BLOCK) {
            int i_end = min(i0 + BLOCK, M);
            int j_end = min(j0 + BLOCK, N);
            int k_end = min(k0 + BLOCK, K);

            for (int i = i0; i < i_end; i++) {
                for (int k = k0; k < k_end; k++) {
                    float a_ik = A[i * K + k];
                    for (int j = j0; j < j_end; j++) {
                        C[i * N + j] += a_ik * B[k * N + j];
                    }
                }
            }
        }
    }
}
```


## 5. IR Graph Optimizations

**Files:** `include/ops/ir/optimization.h`, `src/ops/ir/optimization.c`, `src/ops/ir/execution.c`

### 5.1 Optimization Pipeline

Every CPU execute prepares the graph with `cml_ir_prepare_cpu()`: decomposition of composite ops
into primitives, elementwise fusion (`cml_ir_fuse_elementwise`) and consumer folding
(`cml_ir_fuse_into_consumers`). `cml_ir_optimize()` applies that same preparation ahead of time,
after removing dead nodes, so the graph it leaves is exactly what execution runs:

```c
int cml_ir_optimize(CMLGraph_t ir) {
    mark_reachable_nodes(ir);   // roots: the tail and externally referenced outputs
    remove_dead_nodes(ir);
    cml_ir_prepare_cpu(ir);     // decompose + fuse, as the executor does
    return 0;
}
```

With `VIZ=1` the preparation also records the kernel analysis before and after it, which the
visualizer writes to `kernels.json`.

### 5.2 Dead Code Elimination (DCE)

A worklist walk from the tail and every output with external references marks the live cone;
unmarked nodes are unlinked and destroyed.

## 6. Operation Fusion

**Files:** `src/ops/ir/fuse_elementwise.c`

Maximal single-use elementwise trees collapse into one `UOP_FUSED_ELEMENTWISE` node whose
params hold a step program (`op`, operand refs `a`/`b`/`c`, constants `konst`); intermediates
live in registers. Movement inputs (reshape, permute, expand, shrink, flip) over a contiguous
base are read through per-input index maps instead of being materialized. Elementwise producers
also fold into single-axis reductions (prologues) and into matmuls (epilogues). With the LLVM
backend each fused node is compiled to a native kernel, cached by everything the code generator
reads.

## 7. LLVM JIT Backend

**Files:** `include/ops/ir/llvm/`, `src/ops/ir/llvm/`

The LLVM JIT backend compiles IR graphs to native machine code at runtime using LLVM's ORC JIT engine, providing significant performance improvements over the CPU interpreter for repeated computations.

### 7.1 Compilation Pipeline

```
IR Graph -> LLVM IR Generation -> Optimization Passes -> Native Code -> Execution
```

### 7.2 Kernel Caching

Compiled kernels are cached with LRU eviction (256 entry limit) to avoid recompilation:

```c
void cml_kernel_cache_clear(void);
void cml_kernel_cache_stats(size_t* hits, size_t* misses, size_t* count, size_t* memory);
double cml_kernel_cache_hit_rate(void);
void cml_kernel_cache_print_stats(void);
```

### 7.3 Two-Level Optimization Pipeline

```c
// Step 1: C-ML IR-level optimization (pattern matching)
cml_ir_optimize(ir);  // DCE, fusion, reordering

// Step 2: LLVM-level optimization (machine code generation)
// Happens automatically during execution
```


## 8. Caching

### 8.1 Graph Cache

**Files:** `include/ops/ir/graph_cache.h`, `src/ops/ir/graph_cache.c`

Caches execution plans for repeated graph executions:

```c
typedef struct CMLExecutionPlan {
    struct IRNode** nodes;    // Topologically sorted nodes
    float** buffers;          // Pre-allocated output buffers
    size_t* buffer_sizes;
    size_t num_nodes;
    uint64_t signature;       // Graph hash
    bool valid;
} CMLExecutionPlan;

typedef struct CMLGraphCache {
    CMLGraphCacheEntry** buckets;
    size_t num_buckets;
    size_t max_entries;
    size_t bytes;  // live plan bytes, bounded by PLAN_CACHE_MB
    size_t count;
    uint64_t timestamp;
    size_t hits;
    size_t misses;
} CMLGraphCache;
```

#### Graph Signature Hashing

The plan cache is keyed by `cml_ir_graph_hash` (`src/ops/ir/intern.c`), one structural FNV-1a
hash shared with TinyJit and the kernel cache. Per node it folds in the op type, input count,
output dtype and shape, serialized params, the id distance to each producer, and the dtype and
shape of every leaf input. A cached plan only lends output buffers, and each buffer is size-checked
against the live node before reuse, so a hash collision can never change results.

#### LRU Eviction

```c
static void evict_lru_entry(CMLGraphCache* cache) {
    uint64_t oldest_time = UINT64_MAX;
    CMLGraphCacheEntry* oldest_entry = NULL;

    // Find LRU entry across all buckets
    for (size_t b = 0; b < cache->num_buckets; b++) {
        CMLGraphCacheEntry* entry = cache->buckets[b];
        while (entry) {
            if (entry->last_used < oldest_time) {
                oldest_time = entry->last_used;
                oldest_entry = entry;
            }
            entry = entry->next;
        }
    }

    // Remove and free
    if (oldest_entry) {
        // ... remove from bucket linked list
        cml_free_execution_plan(oldest_entry->plan);
        free(oldest_entry);
        cache->count--;
    }
}
```

### 8.2 Kernel Cache

**Files:** `include/ops/ir/kernel_cache.h`, `src/ops/ir/kernel_cache.c`

Caches compiled JIT kernels:

```c
typedef struct CMLKernelEntry {
    uint64_t hash;
    CMLKernelBackend backend;
    void* compiled;           // Compiled kernel
    size_t memory_size;
    uint64_t last_used;
    int num_ops;
    int num_inputs;
    int num_outputs;
    struct CMLKernelEntry* next;
} CMLKernelEntry;

typedef struct CMLKernelCache {
    CMLKernelEntry** buckets;
    size_t num_buckets;
    size_t max_entries;
    size_t bytes;  // live plan bytes, bounded by PLAN_CACHE_MB
    size_t max_memory;
    size_t count;
    size_t total_memory;
    size_t hits;
    size_t misses;
    size_t evictions;
    pthread_mutex_t lock;     // Thread-safe
} CMLKernelCache;
```

#### Kernel Hash Computation

```c
uint64_t cml_kernel_cache_compute_hash(CMLGraph_t ir, Tensor** inputs,
                                        int num_inputs, CMLKernelBackend backend) {
    uint64_t hash = fnv1a_hash_init();

    // Hash backend type
    hash = fnv1a_hash_int(hash, (int)backend);

    // Hash number of inputs
    hash = fnv1a_hash_int(hash, num_inputs);

    // Hash input shapes and dtypes
    for (int i = 0; i < num_inputs; i++) {
        if (inputs && inputs[i]) {
            Tensor* t = inputs[i];
            hash = fnv1a_hash_int(hash, t->ndim);
            for (int d = 0; d < t->ndim; d++) {
                hash = fnv1a_hash_int(hash, t->shape[d]);
            }
            hash = fnv1a_hash_int(hash, (int)t->dtype);
        }
    }

    // Hash IR structure
    if (ir) {
        hash = fnv1a_hash_size(hash, ir->node_count);
        struct IRNode* node = ir->head;
        while (node) {
            hash = fnv1a_hash_int(hash, (int)node->type);
            // ... hash output shapes
            node = node->next;
        }
    }
    return hash;
}
```

#### Thread-Safe Operations

```c
CMLKernelEntry* cml_kernel_cache_lookup(CMLKernelCache* cache, uint64_t hash) {
    pthread_mutex_lock(&cache->lock);

    size_t bucket_idx = hash % cache->num_buckets;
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
```


## 9. GPU Backends

C-ML supports multiple GPU backends through a unified dispatch system.

### 9.1 Backend Dispatch

```c
typedef enum {
    CML_KERNEL_BACKEND_CPU_FALLBACK = 0,
    CML_KERNEL_BACKEND_CPU_LLVM,
    CML_KERNEL_BACKEND_CUDA,
    CML_KERNEL_BACKEND_ROCM,
    CML_KERNEL_BACKEND_METAL,
    CML_KERNEL_BACKEND_VULKAN,
    CML_KERNEL_BACKEND_COUNT
} CMLKernelBackend;
```

### 9.2 CUDA Backend

**Files:** `include/ops/ir/gpu/`, `src/ops/ir/gpu/`

- PTX code compilation via `cuModuleLoadData`
- Kernel execution via `cuLaunchKernel`
- Device memory: `cuMemAlloc`, `cuMemFree`
- Memory transfers: H2D, D2H, D2D
- NVRTC runtime compilation support
- Stream management for async operations

### 9.3 ROCm/HIP Backend

- HIP module loading and kernel functions
- Multi-device support
- Stream synchronization

### 9.4 Metal Backend (macOS)

- Metal framework integration (Objective-C)
- Metal Shading Language (MSL) kernels

### 9.5 Vulkan Backend

- Cross-platform GPU support
- SPIR-V code generation


## 10. Compiler Optimizations

### 10.1 Makefile Flags

```makefile
# Base flags
BASE_CFLAGS = -Wall -Wextra -Wpedantic -fPIC -std=c11

# SIMD flags (auto-detected)
SIMD_FLAGS = -msse -msse2 -mfpmath=sse
ifeq ($(AVX_SUPPORT),yes)
    SIMD_FLAGS += -mavx
endif
ifeq ($(AVX2_SUPPORT),yes)
    SIMD_FLAGS += -mavx2 -mfma
endif
ifeq ($(AVX512_SUPPORT),yes)
    SIMD_FLAGS += -mavx512f
endif

# Build configurations
# Default: -O2 -g
CFLAGS = -O2 -g $(BASE_CFLAGS)
```

### 10.2 Build Targets

```makefile
# Debug build (sanitizers enabled)
debug: CFLAGS = -O0 -g3 -fsanitize=address,undefined $(BASE_CFLAGS)

# Release build (maximum optimization)
release: CFLAGS = -O3 -DNDEBUG $(BASE_CFLAGS)

# Fast build (CPU-specific optimizations)
fast: CFLAGS = -O3 -DNDEBUG -march=native -mtune=native \
               -ffast-math -funroll-loops $(BASE_CFLAGS)

# Static analysis
analyze: CFLAGS += -fanalyzer
```

### 10.3 Optimization Flag Descriptions

| Flag             | Description                        |
| ---------------- | ---------------------------------- |
| `-O2`            | Standard optimization (default)    |
| `-O3`            | Aggressive optimization            |
| `-march=native`  | Optimize for current CPU           |
| `-mtune=native`  | Tune for current CPU               |
| `-ffast-math`    | Fast floating-point (less precise) |
| `-funroll-loops` | Unroll loops                       |
| `-mavx2 -mfma`   | Enable AVX2 + FMA instructions     |
| `-mavx512f`      | Enable AVX-512 instructions        |


## 11. Profiling

**Files:** `include/backend/profiling.h`, `src/backend/profiling.c`

### 11.1 Timer API

```c
typedef struct Timer {
    struct timespec start;
    struct timespec end;
} Timer;

void timer_start(Timer* timer);
void timer_stop(Timer* timer);
double timer_elapsed_ms(Timer* timer);
double timer_elapsed_us(Timer* timer);
```

### 11.2 Cache Statistics

```c
// Graph cache stats
void cml_graph_cache_print_stats(CMLGraphCache* cache);
// Output:
//   Entries: 15 / 32
//   Hits: 1247
//   Misses: 23
//   Hit rate: 98.2%

// Kernel cache stats
void cml_kernel_cache_print_stats(CMLKernelCache* cache);
double cml_kernel_cache_hit_rate(CMLKernelCache* cache);

// BLAS library in use
const char* cml_blas_get_library_name(CMLBlasContext* ctx);

// SIMD capabilities
void cml_print_simd_caps(void);
```


## Best Practices

### Memory Management

1. **Use tensor pools for fixed-shape tensors** (training batches)
1. **Enable graph allocator** for computation graphs
1. **Call cleanup functions** after training epochs

### Performance Tuning

1. **Check SIMD support**: `cml_print_simd_caps()`
1. **Verify BLAS loading**: `cml_blas_get_library_name(cml_blas_get_context())`
1. **Monitor cache hit rates**: `cml_kernel_cache_hit_rate()`
1. **Keep `CML_NATIVE_OPTIMIZATIONS=ON`** (the default) for `-march=native` builds

### Training

1. **Reuse computation graphs** when possible to benefit from caching

1. **Batch operations** to amortize kernel launch overhead

### Debugging Performance

```c
cml_print_simd_caps();
printf("BLAS: %s\n", cml_blas_get_library_name(cml_blas_get_context()));
cml_graph_cache_print_stats(NULL);
cml_kernel_cache_print_stats(NULL);
```


## Known Limitations

### LLVM JIT Memory Growth

When using LLVM JIT execution, memory can grow over time because LLVM's internal memory pools don't always release memory back to the OS.

**Workarounds:**

- Call `cml_reset_ir_context()` after each batch to limit IR node growth per epoch
- Use larger batch sizes to reduce total JIT compilations
- The kernel cache (LRU, 256 entries) automatically limits compiled kernel accumulation


## Summary Table

| Optimization     | Location          | Speedup Factor | Memory Impact         |
| ---------------- | ----------------- | -------------- | --------------------- |
| AVX-512 SIMD     | `simd_math.c`     | 8-16x          | None                  |
| AVX2 SIMD        | `simd_math.c`     | 4-8x           | None                  |
| BLAS GEMM        | `blas.c`          | 10-100x        | None                  |
| Operation Fusion | `optimization.c`  | 1.5-5x         | Reduced               |
| Graph Caching    | `graph_cache.c`   | 2-10x          | Increased             |
| Kernel Caching   | `kernel_cache.c`  | 2-5x           | Increased             |
| Thread Pool      | `threadpool.c`    | Nx (N = cores) | Minimal               |


## References

- [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/)
- [SLEEF Library](https://sleef.org/)
- [OpenBLAS](https://www.openblas.net/)
- [LLVM Documentation](https://llvm.org/docs/)
