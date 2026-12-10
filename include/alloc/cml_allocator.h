#ifndef CML_ALLOCATOR_H
#define CML_ALLOCATOR_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Core replacements
 * @param size (size_t)
 * @return (void*)
 */
void* cml_malloc(size_t size);
void* cml_calloc(size_t nmemb, size_t size);
void* cml_realloc(void* ptr, size_t new_size);
void cml_free(void* ptr);

/**
 * String helper
 * @param s (const char*)
 * @return (char*)
 */
char* cml_strdup(const char* s);

/**
 * Aligned allocation (power-of-two alignment >= 16); free only with cml_aligned_free.
 * @param size (size_t)
 * @param alignment (size_t)
 * @return (void*)
 */
void* cml_aligned_alloc(size_t size, size_t alignment);
void cml_aligned_free(void* ptr);

/**
 * Stats (approximate, racy)
 * @param bytes_allocated (size_t*)
 * @param peak_bytes (size_t*)
 * @param alloc_count (size_t*)
 * @return (void)
 */
void cml_allocator_get_stats(size_t* bytes_allocated, size_t* peak_bytes, size_t* alloc_count);

/**
 * Optional: flush this thread's caches back to central (call before thread exit if desired)
 * @return (void)
 */
void cml_allocator_flush_thread_cache(void);

/**
 * Make allocation n+1 return NULL for OOM testing; cml_malloc_fault_reset disables it.
 * @param n (int)
 * @return (void)
 */
void cml_malloc_fault_after(int n);
void cml_malloc_fault_reset(void);
long cml_malloc_alloc_index(void);

#ifdef __cplusplus
}
#endif

#endif
