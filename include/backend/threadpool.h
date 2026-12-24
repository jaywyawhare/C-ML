#ifndef CML_CORE_THREADPOOL_H
#define CML_CORE_THREADPOOL_H

#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ThreadPool ThreadPool;

typedef void (*TaskFunc)(void* data, size_t start, size_t end);

typedef struct {
    TaskFunc func;
    void* data;
    size_t total_size;
} Task;

/**
 *
 * @param num_threads (size_t)
 * @return (ThreadPool*)
 */
ThreadPool* threadpool_create(size_t num_threads);
void threadpool_destroy(ThreadPool* pool);
void threadpool_wait(ThreadPool* pool);
size_t threadpool_get_num_threads(ThreadPool* pool);
ThreadPool* threadpool_get_global(void);
void threadpool_set_global(ThreadPool* pool);

/**
 *
 * @param pool (ThreadPool*)
 * @param func (TaskFunc)
 * @param data (void*)
 * @param n (size_t)
 * @return (void)
 */
void threadpool_parallel_for(ThreadPool* pool, TaskFunc func, void* data, size_t n);
void threadpool_memcpy(void* dst, const void* src, size_t n);

#define CML_CPU_PARALLEL_MIN 65536

/**
 * Run task over [0, n), on the thread pool when the total work is worth waking it.
 * @param task (TaskFunc)
 * @param data (void*)
 * @param n (size_t)
 * @param work (size_t) - rough element count of the whole range
 * @return (void)
 */
static inline void cpu_parallel(TaskFunc task, void* data, size_t n, size_t work) {
    if (n > 1 && work >= CML_CPU_PARALLEL_MIN)
        threadpool_parallel_for(NULL, task, data, n);
    else
        task(data, 0, n);
}

#ifdef __cplusplus
}
#endif

#endif
