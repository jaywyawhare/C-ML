#ifndef CML_TORCH_MEMORY_H
#define CML_TORCH_MEMORY_H

#include "core/export.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TorchMemoryManager {
    void* arena_buffer;
    size_t arena_size;
    size_t used_bytes;
    size_t peak_bytes;
    bool owns_buffer;
    uint8_t* bump_ptr;
} TorchMemoryManager;

typedef struct TorchMemoryOptions {
    size_t alignment;
    bool track_peak;
} TorchMemoryOptions;

CML_API TorchMemoryOptions torch_memory_default_options(void);

/**
 * Allocate an owned arena of `size` bytes.
 * @param size (size_t)
 * @return (TorchMemoryManager*)
 */
CML_API TorchMemoryManager* torch_memory_create(size_t size);

/**
 * Wrap a caller-supplied buffer (not freed on destroy).
 * @param buffer (void*)
 * @param size (size_t)
 * @return (TorchMemoryManager*)
 */
CML_API TorchMemoryManager* torch_memory_from_buffer(void* buffer, size_t size);

CML_API void torch_memory_free(TorchMemoryManager* mgr);

/**
 * Bump-allocate size bytes from the arena; NULL if exhausted. Does not grow the arena.
 * @param mgr (TorchMemoryManager*)
 * @param size (size_t)
 * @return (void*)
 */
CML_API void* torch_memory_alloc(TorchMemoryManager* mgr, size_t size);

CML_API size_t torch_memory_used(const TorchMemoryManager* mgr);
CML_API size_t torch_memory_peak(const TorchMemoryManager* mgr);
CML_API size_t torch_memory_remaining(const TorchMemoryManager* mgr);

/**
 * Rewind the arena, invalidating all prior allocations; peak_bytes is preserved.
 * @param mgr (TorchMemoryManager*)
 * @return (void)
 */
CML_API void torch_memory_reset(TorchMemoryManager* mgr);

#ifdef __cplusplus
}
#endif

#endif
