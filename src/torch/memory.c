#include "torch/memory.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#define aligned_alloc(align, size) _aligned_malloc((size), (align))
#define TORCH_ALIGNED_FREE(p) _aligned_free(p)
#else
#define TORCH_ALIGNED_FREE(p) free(p)
#endif

#define TORCH_MEMORY_ALIGN 64

/**
 * Round n up to the next multiple of align (a power of two).
 * @param n (size_t)
 * @param align (size_t)
 * @return (size_t)
 */
static size_t align_up(size_t n, size_t align) { return (n + align - 1) & ~(align - 1); }

/**
 * Default arena options: 64-byte alignment with peak tracking enabled.
 * @return (TorchMemoryOptions)
 */
TorchMemoryOptions torch_memory_default_options(void) {
    TorchMemoryOptions opts = {.alignment = TORCH_MEMORY_ALIGN, .track_peak = true};
    return opts;
}

/**
 * Allocate an owned, aligned arena of `size` bytes; returns NULL on bad size or allocation failure.
 * @param size (size_t)
 * @return (TorchMemoryManager*)
 */
TorchMemoryManager* torch_memory_create(size_t size) {
    if (size == 0 || size > SIZE_MAX - (TORCH_MEMORY_ALIGN - 1))
        return NULL;

    TorchMemoryManager* mgr = calloc(1, sizeof(TorchMemoryManager));
    if (!mgr)
        return NULL;

    size_t aligned_size = align_up(size, TORCH_MEMORY_ALIGN);
    mgr->arena_buffer   = aligned_alloc(TORCH_MEMORY_ALIGN, aligned_size);
    if (!mgr->arena_buffer) {
        free(mgr);
        return NULL;
    }

    mgr->arena_size  = aligned_size;
    mgr->bump_ptr    = (uint8_t*)mgr->arena_buffer;
    mgr->owns_buffer = true;
    return mgr;
}

/**
 * Wrap a caller-supplied buffer as an arena (not freed on destroy); NULL on failure.
 * @param buffer (void*)
 * @param size (size_t)
 * @return (TorchMemoryManager*)
 */
TorchMemoryManager* torch_memory_from_buffer(void* buffer, size_t size) {
    if (!buffer || size == 0)
        return NULL;

    TorchMemoryManager* mgr = calloc(1, sizeof(TorchMemoryManager));
    if (!mgr)
        return NULL;

    mgr->arena_buffer = buffer;
    mgr->arena_size   = size;
    mgr->bump_ptr     = (uint8_t*)buffer;
    mgr->owns_buffer  = false;
    return mgr;
}

/**
 * Destroy a memory manager and its owned buffer.
 * @param mgr (TorchMemoryManager*)
 * @return (void)
 */
void torch_memory_free(TorchMemoryManager* mgr) {
    if (!mgr)
        return;
    if (mgr->owns_buffer && mgr->arena_buffer)
        TORCH_ALIGNED_FREE(mgr->arena_buffer);
    free(mgr);
}

/**
 * Bump-allocate aligned bytes from the arena; NULL if exhausted. Updates peak usage.
 * @param mgr (TorchMemoryManager*)
 * @param size (size_t)
 * @return (void*)
 */
void* torch_memory_alloc(TorchMemoryManager* mgr, size_t size) {
    if (!mgr || size == 0)
        return NULL;

    if (mgr->used_bytes > mgr->arena_size || size > mgr->arena_size - mgr->used_bytes)
        return NULL;
    size_t aligned = align_up(size, TORCH_MEMORY_ALIGN);
    if (aligned > mgr->arena_size - mgr->used_bytes)
        aligned = mgr->arena_size - mgr->used_bytes;

    void* ptr = mgr->bump_ptr;
    mgr->bump_ptr += aligned;
    mgr->used_bytes += aligned;
    if (mgr->used_bytes > mgr->peak_bytes)
        mgr->peak_bytes = mgr->used_bytes;
    return ptr;
}

/**
 * Bytes currently allocated from the arena.
 * @param mgr (const TorchMemoryManager*)
 * @return (size_t)
 */
size_t torch_memory_used(const TorchMemoryManager* mgr) { return mgr ? mgr->used_bytes : 0; }

/**
 * High-water mark of arena usage since creation.
 * @param mgr (const TorchMemoryManager*)
 * @return (size_t)
 */
size_t torch_memory_peak(const TorchMemoryManager* mgr) { return mgr ? mgr->peak_bytes : 0; }

/**
 * Bytes still available before the arena is exhausted.
 * @param mgr (const TorchMemoryManager*)
 * @return (size_t)
 */
size_t torch_memory_remaining(const TorchMemoryManager* mgr) {
    if (!mgr)
        return 0;
    return mgr->arena_size > mgr->used_bytes ? mgr->arena_size - mgr->used_bytes : 0;
}

/**
 * Rewind the bump pointer to reuse the arena; invalidates prior allocations, keeps peak.
 * @param mgr (TorchMemoryManager*)
 * @return (void)
 */
void torch_memory_reset(TorchMemoryManager* mgr) {
    if (!mgr)
        return;
    mgr->bump_ptr   = (uint8_t*)mgr->arena_buffer;
    mgr->used_bytes = 0;
}
