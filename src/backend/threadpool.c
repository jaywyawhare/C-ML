#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "backend/threadpool.h"
#include "backend/fp_mode.h"
#include "core/logging.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include <stdatomic.h>
#include <stdint.h>
#include "alloc/cml_allocator.h"

#define CHUNKS_PER_THREAD 4
#define CHUNK_LANES 8

#define CLAIM_MAKE(gen, idx) (((uint64_t)(uint32_t)(gen) << 32) | (uint32_t)(idx))
#define CLAIM_GEN(c) ((uint32_t)((c) >> 32))
#define CLAIM_IDX(c) ((uint32_t)((c) & 0xffffffffu))

struct ThreadPool {
    pthread_t* threads;
    size_t num_threads;
    pthread_mutex_t mutex;
    pthread_mutex_t submit_lock;
    pthread_cond_t work_ready;
    pthread_cond_t work_done;

    TaskFunc func;
    void* data;
    size_t total;
    size_t chunk;
    size_t num_chunks;
    _Atomic uint64_t claim;
    _Atomic uint64_t done;
    uint64_t generation;
    uint64_t fp_mode;
    bool shutdown;
};

static pthread_mutex_t g_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static ThreadPool* g_global_pool   = NULL;

/**
 * Acquire the global-pool lock.
 * @return (void)
 */
static inline void pool_lock(void) { pthread_mutex_lock(&g_pool_lock); }
/**
 * Release the global-pool lock.
 * @return (void)
 */
static inline void pool_unlock(void) { pthread_mutex_unlock(&g_pool_lock); }

typedef struct {
    TaskFunc func;
    void* data;
    size_t total;
    size_t chunk;
    size_t num_chunks;
    uint32_t gen;
    uint64_t fp_mode;
} Batch;

/**
 * Snapshot the live batch. Caller must hold pool->mutex.
 * @param pool (const ThreadPool*)
 * @return (Batch)
 */
static Batch batch_snapshot(const ThreadPool* pool) {
    Batch b;
    b.func       = pool->func;
    b.data       = pool->data;
    b.total      = pool->total;
    b.chunk      = pool->chunk;
    b.num_chunks = pool->num_chunks;
    b.gen        = (uint32_t)pool->generation;
    b.fp_mode    = pool->fp_mode;
    return b;
}

/**
 * Run one chunk of batch b and record its completion tagged with the batch generation.
 * @param pool (ThreadPool*)
 * @param b (const Batch*)
 * @param c (size_t)
 * @return (void)
 */
static void run_chunk(ThreadPool* pool, const Batch* b, size_t c) {
    size_t start = c * b->chunk;
    size_t end   = start + b->chunk;
    if (end > b->total)
        end = b->total;
    uint64_t old = cml_fp_mode_get();
    if (old != b->fp_mode)
        cml_fp_mode_set(b->fp_mode);
    if (start < end)
        b->func(b->data, start, end);
    if (old != b->fp_mode)
        cml_fp_mode_set(old);

    for (;;) {
        uint64_t cur = atomic_load(&pool->done);
        if (CLAIM_GEN(cur) != b->gen)
            return;
        if (atomic_compare_exchange_weak(&pool->done, &cur, CLAIM_MAKE(b->gen, CLAIM_IDX(cur) + 1)))
            break;
    }
    if (CLAIM_IDX(atomic_load(&pool->done)) == b->num_chunks) {
        pthread_mutex_lock(&pool->mutex);
        pthread_cond_signal(&pool->work_done);
        pthread_mutex_unlock(&pool->mutex);
    }
}

/**
 * Claim and run chunks of batch b until it is exhausted or the pool moves to a newer batch.
 * @param pool (ThreadPool*)
 * @param b (const Batch*)
 * @return (void)
 */
static void drain_chunks(ThreadPool* pool, const Batch* b) {
    uint64_t cur = atomic_load(&pool->claim);
    for (;;) {
        if (CLAIM_GEN(cur) != b->gen)
            return;
        uint32_t idx = CLAIM_IDX(cur);
        if (idx >= (uint32_t)b->num_chunks)
            return;
        if (atomic_compare_exchange_weak(&pool->claim, &cur, CLAIM_MAKE(b->gen, idx + 1))) {
            run_chunk(pool, b, idx);
            cur = atomic_load(&pool->claim);
        }
    }
}

/**
 * Worker thread body: wait for each new batch and run its chunks until shutdown.
 * @param arg (void*)
 * @return (void*)
 */
static void* worker_thread(void* arg) {
    ThreadPool* pool  = (ThreadPool*)arg;
    uint64_t last_gen = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mutex);
        while (!pool->shutdown && pool->generation == last_gen)
            pthread_cond_wait(&pool->work_ready, &pool->mutex);
        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mutex);
            break;
        }
        last_gen = pool->generation;
        Batch b  = batch_snapshot(pool);
        pthread_mutex_unlock(&pool->mutex);

        drain_chunks(pool, &b);
    }
    return NULL;
}

/**
 * Create a thread pool; the submitting thread also works, so one fewer OS thread is started.
 * @param num_threads (size_t) - 0 for one per online CPU
 * @return (ThreadPool*)
 */
ThreadPool* threadpool_create(size_t num_threads) {
    if (num_threads == 0) {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        num_threads = si.dwNumberOfProcessors > 0 ? (size_t)si.dwNumberOfProcessors : 1;
#else
        long n      = sysconf(_SC_NPROCESSORS_ONLN);
        num_threads = (n > 0) ? (size_t)n : 1;
#endif
    }

    ThreadPool* pool = cml_calloc(1, sizeof(ThreadPool));
    if (!pool) {
        LOG_ERROR("Failed to allocate thread pool");
        return NULL;
    }
    pool->num_threads = num_threads;
    pool->generation  = 0;
    pool->shutdown    = false;
    atomic_store(&pool->claim, CLAIM_MAKE(0, 0));
    atomic_store(&pool->done, CLAIM_MAKE(0, 0));
    pthread_mutex_init(&pool->mutex, NULL);
    pthread_mutex_init(&pool->submit_lock, NULL);
    pthread_cond_init(&pool->work_ready, NULL);
    pthread_cond_init(&pool->work_done, NULL);

    size_t spawn  = num_threads > 0 ? num_threads - 1 : 0;
    pool->threads = spawn ? cml_calloc(spawn, sizeof(pthread_t)) : NULL;
    if (spawn && !pool->threads) {
        pthread_mutex_destroy(&pool->mutex);
        pthread_mutex_destroy(&pool->submit_lock);
        pthread_cond_destroy(&pool->work_ready);
        pthread_cond_destroy(&pool->work_done);
        cml_free(pool);
        return NULL;
    }
    for (size_t i = 0; i < spawn; i++) {
        if (pthread_create(&pool->threads[i], NULL, worker_thread, pool) != 0) {
            pool->num_threads = i + 1;
            break;
        }
    }
    LOG_DEBUG("Created thread pool with %zu workers", pool->num_threads);
    return pool;
}

/**
 * Signal shutdown, join all worker threads, and free the pool.
 * @param pool (ThreadPool*)
 * @return (void)
 */
void threadpool_destroy(ThreadPool* pool) {
    if (!pool)
        return;

    pthread_mutex_lock(&pool->mutex);
    pool->shutdown = true;
    pool->generation++;
    pthread_cond_broadcast(&pool->work_ready);
    pthread_mutex_unlock(&pool->mutex);

    size_t spawn = pool->num_threads > 0 ? pool->num_threads - 1 : 0;
    for (size_t i = 0; i < spawn && pool->threads; i++)
        pthread_join(pool->threads[i], NULL);

    pthread_mutex_destroy(&pool->mutex);
    pthread_mutex_destroy(&pool->submit_lock);
    pthread_cond_destroy(&pool->work_ready);
    pthread_cond_destroy(&pool->work_done);
    cml_free(pool->threads);
    cml_free(pool);
}

/**
 * Items per chunk, in whole groups of CHUNK_LANES when there is one for every thread.
 * @param n (size_t)
 * @param threads (size_t)
 * @return (size_t)
 */
static size_t pool_chunk_size(size_t n, size_t threads) {
    size_t chunk = (n + threads * CHUNKS_PER_THREAD - 1) / (threads * CHUNKS_PER_THREAD);
    if (n >= threads * CHUNK_LANES)
        chunk = (chunk + CHUNK_LANES - 1) / CHUNK_LANES * CHUNK_LANES;
    return chunk;
}

/**
 * Run func over [0, n) in chunks the workers claim as they go; runs inline if the pool is busy.
 * @param pool (ThreadPool*)
 * @param func (TaskFunc)
 * @param data (void*)
 * @param n (size_t)
 * @return (void)
 */
void threadpool_parallel_for(ThreadPool* pool, TaskFunc func, void* data, size_t n) {
    if (!pool)
        pool = threadpool_get_global();
    if (n == 0 || !func)
        return;
    if (!pool || pool->num_threads <= 1) {
        func(data, 0, n);
        return;
    }
    if (pthread_mutex_trylock(&pool->submit_lock) != 0) {
        func(data, 0, n);
        return;
    }

    pthread_mutex_lock(&pool->mutex);
    pool->func       = func;
    pool->data       = data;
    pool->total      = n;
    pool->chunk      = pool_chunk_size(n, pool->num_threads);
    pool->num_chunks = (n + pool->chunk - 1) / pool->chunk;
    pool->fp_mode    = cml_fp_mode_get();
    pool->generation++;
    atomic_store(&pool->done, CLAIM_MAKE((uint32_t)pool->generation, 0));
    atomic_store(&pool->claim, CLAIM_MAKE(pool->generation, 0));
    Batch b = batch_snapshot(pool);
    pthread_cond_broadcast(&pool->work_ready);
    pthread_mutex_unlock(&pool->mutex);

    drain_chunks(pool, &b);

    pthread_mutex_lock(&pool->mutex);
    while (CLAIM_GEN(atomic_load(&pool->done)) != (uint32_t)pool->generation ||
           CLAIM_IDX(atomic_load(&pool->done)) < pool->num_chunks)
        pthread_cond_wait(&pool->work_done, &pool->mutex);
    pthread_mutex_unlock(&pool->mutex);
    pthread_mutex_unlock(&pool->submit_lock);
}

#define COPY_PARALLEL_MIN_BYTES ((size_t)1 << 20)

typedef struct {
    char* dst;
    const char* src;
} CopyJob;

/**
 * Copy bytes [start, end).
 * @param data (void*) - CopyJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void copy_task(void* data, size_t start, size_t end) {
    const CopyJob* job = data;
    memcpy(job->dst + start, job->src + start, end - start);
}

/**
 * memcpy that splits large copies, and the page faults of a fresh destination, over the pool.
 * @param dst (void*)
 * @param src (const void*)
 * @param n (size_t)
 * @return (void)
 */
void threadpool_memcpy(void* dst, const void* src, size_t n) {
    CopyJob job = {dst, src};
    if (n >= COPY_PARALLEL_MIN_BYTES)
        threadpool_parallel_for(NULL, copy_task, &job, n);
    else
        copy_task(&job, 0, n);
}

/**
 * No-op: submit already runs synchronously, so there is nothing to wait on.
 * @param pool (ThreadPool*)
 * @return (void)
 */
void threadpool_wait(ThreadPool* pool) { (void)pool; }

/**
 * Number of workers (including the submitter) in the pool.
 * @param pool (ThreadPool*)
 * @return (size_t)
 */
size_t threadpool_get_num_threads(ThreadPool* pool) { return pool ? pool->num_threads : 0; }

/**
 * Return the process-wide pool, creating it on first use.
 * @return (ThreadPool*)
 */
ThreadPool* threadpool_get_global(void) {
    pool_lock();
    if (!g_global_pool)
        g_global_pool = threadpool_create(0);
    ThreadPool* result = g_global_pool;
    pool_unlock();
    return result;
}

/**
 * Install a pool as the global one, destroying any previous global pool.
 * @param pool (ThreadPool*)
 * @return (void)
 */
void threadpool_set_global(ThreadPool* pool) {
    pool_lock();
    if (g_global_pool && g_global_pool != pool)
        threadpool_destroy(g_global_pool);
    g_global_pool = pool;
    pool_unlock();
}
