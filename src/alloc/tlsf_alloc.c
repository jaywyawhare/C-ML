#include "alloc/tlsf_alloc.h"

#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Find-last-set: index of the most significant set bit (floor(log2 x)), or -1 if x is 0.
 * @param x (size_t)
 * @return (int)
 */
static inline int tlsf_fls(size_t x) {
    if (x == 0)
        return -1;
    return 63 - __builtin_clzll((unsigned long long)x);
}

/**
 * Find-first-set: index of the least significant set bit, or -1 if x is 0.
 * @param x (uint32_t)
 * @return (int)
 */
static inline int tlsf_ffs(uint32_t x) {
    if (x == 0)
        return -1;
    return __builtin_ctz(x);
}

#define BLOCK_HEADER_SIZE ((size_t)offsetof(TLSFBlock, next_free))
#define MIN_USER_SIZE (sizeof(void*) * 2)
#define MIN_BLOCK_TOTAL (BLOCK_HEADER_SIZE + MIN_USER_SIZE)

#define FLAG_FREE ((size_t)1)
#define FLAG_PREVFREE ((size_t)2)
#define FLAG_MASK (FLAG_FREE | FLAG_PREVFREE)

/**
 * Block payload size with the two flag bits masked off.
 * @param b (const TLSFBlock*)
 * @return (size_t)
 */
static inline size_t block_get_size(const TLSFBlock* b) { return b->size & ~FLAG_MASK; }

/**
 * Set the block's payload size while preserving its flag bits.
 * @param b (TLSFBlock*)
 * @param sz (size_t)
 * @return (void)
 */
static inline void block_set_size(TLSFBlock* b, size_t sz) { b->size = sz | (b->size & FLAG_MASK); }

/**
 * True if this block is marked free.
 * @param b (const TLSFBlock*)
 * @return (bool)
 */
static inline bool block_is_free(const TLSFBlock* b) { return (b->size & FLAG_FREE) != 0; }

/**
 * Set this block's free flag.
 * @param b (TLSFBlock*)
 * @return (void)
 */
static inline void block_mark_free(TLSFBlock* b) { b->size |= FLAG_FREE; }

/**
 * Clear this block's free flag (mark it allocated).
 * @param b (TLSFBlock*)
 * @return (void)
 */
static inline void block_mark_used(TLSFBlock* b) { b->size &= ~FLAG_FREE; }

/**
 * True if the physically-previous block is free (used to drive coalescing).
 * @param b (const TLSFBlock*)
 * @return (bool)
 */
static inline bool block_prev_is_free(const TLSFBlock* b) { return (b->size & FLAG_PREVFREE) != 0; }

/**
 * Record that the physically-previous block is free.
 * @param b (TLSFBlock*)
 * @return (void)
 */
static inline void block_set_prev_free(TLSFBlock* b) { b->size |= FLAG_PREVFREE; }

/**
 * Record that the physically-previous block is allocated.
 * @param b (TLSFBlock*)
 * @return (void)
 */
static inline void block_set_prev_used(TLSFBlock* b) { b->size &= ~FLAG_PREVFREE; }

/**
 * User data pointer for a block (just past its header).
 * @param b (TLSFBlock*)
 * @return (void*)
 */
static inline void* block_to_user(TLSFBlock* b) { return (char*)b + BLOCK_HEADER_SIZE; }

/**
 * Recover the block header from a user pointer handed out by this allocator.
 * @param ptr (void*)
 * @return (TLSFBlock*)
 */
static inline TLSFBlock* user_to_block(void* ptr) {
    return (TLSFBlock*)((char*)ptr - BLOCK_HEADER_SIZE);
}

/**
 * The physically adjacent next block (header + payload bytes after `b`); may be the sentinel.
 * @param b (TLSFBlock*)
 * @return (TLSFBlock*)
 */
static inline TLSFBlock* block_next_phys(TLSFBlock* b) {
    return (TLSFBlock*)((char*)b + BLOCK_HEADER_SIZE + block_get_size(b));
}

/**
 * True if `b` lies within the allocator's managed pool (used to stop physical-chain walks).
 * @param a (const CMLTLSFAllocator*)
 * @param b (const TLSFBlock*)
 * @return (bool)
 */
static inline bool block_in_pool(const CMLTLSFAllocator* a, const TLSFBlock* b) {
    return (const char*)b >= (const char*)a->pool &&
           (const char*)b < (const char*)a->pool + a->pool_size;
}

/**
 * Round `x` up to the next multiple of power-of-two `a`.
 * @param x (size_t)
 * @param a (size_t)
 * @return (size_t)
 */
static inline size_t align_up(size_t x, size_t a) { return (x + a - 1) & ~(a - 1); }

/**
 * Map a size to its two-level index: first level fl = floor(log2 size), second level sl the
 * subdivision within that power-of-two range. Used to place a block in blocks[fl][sl].
 * @param size (size_t)
 * @param fl (int*)
 * @param sl (int*)
 * @return (void)
 */
static void mapping_insert(size_t size, int* fl, int* sl) {
    int f;
    if (size < (size_t)(1 << (TLSF_FL_INDEX_SHIFT + 1))) {
        f = TLSF_FL_INDEX_SHIFT;
    } else {
        f = tlsf_fls(size);
    }
    int s = (int)((size >> (f > 4 ? f - 4 : 0)) & (TLSF_SL_INDEX_COUNT - 1));

    if (f >= TLSF_FL_INDEX_COUNT)
        f = TLSF_FL_INDEX_COUNT - 1;
    if (s >= TLSF_SL_INDEX_COUNT)
        s = TLSF_SL_INDEX_COUNT - 1;

    *fl = f;
    *sl = s;
}

/**
 * Like mapping_insert but rounds the request up first, so the chosen (fl, sl) bucket is
 * guaranteed to hold blocks large enough to satisfy an allocation of `size`.
 * @param size (size_t)
 * @param fl (int*)
 * @param sl (int*)
 * @return (void)
 */
static void mapping_search(size_t size, int* fl, int* sl) {
    if (size >= (size_t)(1 << (TLSF_FL_INDEX_SHIFT + 1))) {
        int f        = tlsf_fls(size);
        size_t round = ((size_t)1 << (f > 4 ? f - 4 : 0)) - 1;
        size += round;
    }
    mapping_insert(size, fl, sl);
}

/**
 * Push a free block onto the head of its (fl, sl) free list, set the matching bitmap bits, and
 * mark the block free.
 * @param a (CMLTLSFAllocator*)
 * @param block (TLSFBlock*)
 * @return (void)
 */
static void freelist_insert(CMLTLSFAllocator* a, TLSFBlock* block) {
    int fl, sl;
    mapping_insert(block_get_size(block), &fl, &sl);

    TLSFBlock* head  = a->blocks[fl][sl];
    block->next_free = head;
    block->prev_free = NULL;
    if (head)
        head->prev_free = block;
    a->blocks[fl][sl] = block;

    a->fl_bitmap |= (1U << fl);
    a->sl_bitmap[fl] |= (1U << sl);

    block_mark_free(block);
}

/**
 * Unlink a block from its (fl, sl) free list, clearing the bitmap bits when the list empties.
 * @param a (CMLTLSFAllocator*)
 * @param block (TLSFBlock*)
 * @return (void)
 */
static void freelist_remove(CMLTLSFAllocator* a, TLSFBlock* block) {
    int fl, sl;
    mapping_insert(block_get_size(block), &fl, &sl);

    if (block->prev_free) {
        block->prev_free->next_free = block->next_free;
    } else {
        a->blocks[fl][sl] = block->next_free;
    }
    if (block->next_free) {
        block->next_free->prev_free = block->prev_free;
    }

    if (a->blocks[fl][sl] == NULL) {
        a->sl_bitmap[fl] &= ~(1U << sl);
        if (a->sl_bitmap[fl] == 0) {
            a->fl_bitmap &= ~(1U << fl);
        }
    }

    block->next_free = NULL;
    block->prev_free = NULL;
}

/**
 * Split `block` down to `wanted` bytes when the remainder can hold a minimum block, returning
 * the new remainder block (not yet inserted into a free list), or NULL if it does not fit.
 * @param a (CMLTLSFAllocator*)
 * @param block (TLSFBlock*)
 * @param wanted (size_t)
 * @return (TLSFBlock*)
 */
static TLSFBlock* try_split(CMLTLSFAllocator* a, TLSFBlock* block, size_t wanted) {
    size_t cur = block_get_size(block);
    if (cur < wanted + MIN_BLOCK_TOTAL) {
        return NULL;
    }

    size_t remain_user = cur - wanted - BLOCK_HEADER_SIZE;

    block_set_size(block, wanted);

    TLSFBlock* rest = block_next_phys(block);
    rest->prev_phys = block;
    rest->size      = 0;
    block_set_size(rest, remain_user);
    rest->next_free = NULL;
    rest->prev_free = NULL;

    TLSFBlock* after = block_next_phys(rest);
    if (block_in_pool(a, after)) {
        after->prev_phys = rest;
    }

    a->num_splits++;
    return rest;
}

/**
 * Coalesce `block` with its physically-previous block if that one is free, returning the merged
 * block (the previous one) or `block` unchanged when no merge happens.
 * @param a (CMLTLSFAllocator*)
 * @param block (TLSFBlock*)
 * @return (TLSFBlock*)
 */
static TLSFBlock* merge_prev(CMLTLSFAllocator* a, TLSFBlock* block) {
    if (!block_prev_is_free(block))
        return block;
    TLSFBlock* prev = block->prev_phys;
    if (!prev || !block_is_free(prev))
        return block;

    freelist_remove(a, prev);

    size_t new_size = block_get_size(prev) + BLOCK_HEADER_SIZE + block_get_size(block);
    block_set_size(prev, new_size);

    TLSFBlock* after = block_next_phys(prev);
    if (block_in_pool(a, after)) {
        after->prev_phys = prev;
    }

    a->num_merges++;
    return prev;
}

/**
 * Coalesce `block` with its physically-next block if that one is free; returns `block` (now
 * possibly larger).
 * @param a (CMLTLSFAllocator*)
 * @param block (TLSFBlock*)
 * @return (TLSFBlock*)
 */
static TLSFBlock* merge_next(CMLTLSFAllocator* a, TLSFBlock* block) {
    TLSFBlock* next = block_next_phys(block);
    if (!block_in_pool(a, next))
        return block;
    if (!block_is_free(next))
        return block;

    freelist_remove(a, next);

    size_t new_size = block_get_size(block) + BLOCK_HEADER_SIZE + block_get_size(next);
    block_set_size(block, new_size);

    TLSFBlock* after = block_next_phys(block);
    if (block_in_pool(a, after)) {
        after->prev_phys = block;
    }

    a->num_merges++;
    return block;
}

/**
 * Locate a free block of at least `size` bytes using the two-level bitmaps to jump to the first
 * non-empty bucket at or above the needed class in O(1); returns NULL if none exists.
 * @param a (CMLTLSFAllocator*)
 * @param size (size_t)
 * @return (TLSFBlock*)
 */
static TLSFBlock* find_suitable(CMLTLSFAllocator* a, size_t size) {
    int fl, sl;
    mapping_search(size, &fl, &sl);

    uint32_t sl_map = a->sl_bitmap[fl] & (~0U << sl);
    if (sl_map == 0) {
        uint32_t fl_map = fl + 1 < TLSF_FL_INDEX_COUNT ? a->fl_bitmap & (~0U << (fl + 1)) : 0;
        if (fl_map == 0)
            return NULL;
        fl     = tlsf_ffs(fl_map);
        sl_map = a->sl_bitmap[fl];
        if (sl_map == 0)
            return NULL;
    }
    sl = tlsf_ffs(sl_map);

    TLSFBlock* block = a->blocks[fl][sl];
    while (block && block_get_size(block) < size) {
        block = block->next_free;
    }
    return block;
}

/**
 * Lay out a fresh pool as one free block plus an end sentinel; returns -1 if the pool is too small.
 * @param a (CMLTLSFAllocator*)
 * @return (int)
 */
static int init_pool(CMLTLSFAllocator* a) {
    a->pool_size &= ~(size_t)(TLSF_ALIGN - 1);
    if (a->pool_size < MIN_BLOCK_TOTAL + BLOCK_HEADER_SIZE) {
        return -1;
    }

    memset(a->pool, 0, a->pool_size);

    a->fl_bitmap = 0;
    for (int i = 0; i < TLSF_FL_INDEX_COUNT; i++) {
        a->sl_bitmap[i] = 0;
        for (int j = 0; j < TLSF_SL_INDEX_COUNT; j++) {
            a->blocks[i][j] = NULL;
        }
    }

    size_t user_size = a->pool_size - BLOCK_HEADER_SIZE - BLOCK_HEADER_SIZE;

    TLSFBlock* first = (TLSFBlock*)a->pool;
    first->prev_phys = NULL;
    first->size      = 0;
    block_set_size(first, user_size);
    first->next_free = NULL;
    first->prev_free = NULL;

    TLSFBlock* sentinel = block_next_phys(first);
    sentinel->prev_phys = first;
    sentinel->size      = 0;

    freelist_insert(a, first);

    block_set_prev_free(sentinel);

    return 0;
}

/**
 * Create a TLSF allocator owning a freshly allocated `pool_size`-byte pool. Returns NULL if the
 * size is too small or on OOM. Destroy with cml_tlsf_destroy.
 * @param pool_size (size_t)
 * @return (CMLTLSFAllocator*)
 */
CMLTLSFAllocator* cml_tlsf_create(size_t pool_size) {
    if (pool_size < MIN_BLOCK_TOTAL + BLOCK_HEADER_SIZE) {
        return NULL;
    }

    CMLTLSFAllocator* a = (CMLTLSFAllocator*)cml_calloc(1, sizeof(CMLTLSFAllocator));
    if (!a)
        return NULL;

    a->pool = cml_malloc(pool_size);
    if (!a->pool) {
        cml_free(a);
        return NULL;
    }
    a->pool_size = pool_size;
    a->owns_pool = true;

    if (init_pool(a) != 0) {
        cml_free(a->pool);
        cml_free(a);
        return NULL;
    }

    return a;
}

/**
 * Create a TLSF allocator over a caller-supplied `pool` buffer (not owned, not freed on
 * destroy). Returns NULL on bad args or OOM for the metadata.
 * @param pool (void*)
 * @param pool_size (size_t)
 * @return (CMLTLSFAllocator*)
 */
CMLTLSFAllocator* cml_tlsf_create_with_pool(void* pool, size_t pool_size) {
    if (!pool || pool_size < MIN_BLOCK_TOTAL + BLOCK_HEADER_SIZE) {
        return NULL;
    }

    CMLTLSFAllocator* a = (CMLTLSFAllocator*)cml_calloc(1, sizeof(CMLTLSFAllocator));
    if (!a)
        return NULL;

    uintptr_t base    = (uintptr_t)pool;
    uintptr_t aligned = align_up(base, TLSF_ALIGN);
    if (aligned - base >= pool_size) {
        cml_free(a);
        return NULL;
    }
    a->pool      = (void*)aligned;
    a->pool_size = pool_size - (size_t)(aligned - base);
    a->owns_pool = false;

    if (init_pool(a) != 0) {
        cml_free(a);
        return NULL;
    }

    return a;
}

/**
 * Destroy a TLSF allocator, freeing the pool only if it was created with cml_tlsf_create.
 * NULL-safe.
 * @param a (CMLTLSFAllocator*)
 * @return (void)
 */
void cml_tlsf_destroy(CMLTLSFAllocator* a) {
    if (!a)
        return;
    if (a->owns_pool) {
        cml_free(a->pool);
    }
    cml_free(a);
}

/**
 * Allocate at least size bytes in O(1); NULL if size is 0 or the pool is exhausted. Not
 * thread-safe.
 * @param a (CMLTLSFAllocator*)
 * @param size (size_t)
 * @return (void*)
 */
void* cml_tlsf_alloc(CMLTLSFAllocator* a, size_t size) {
    if (!a || size == 0 || size > a->pool_size)
        return NULL;

    size = align_up(size, TLSF_ALIGN);
    if (size < MIN_USER_SIZE)
        size = MIN_USER_SIZE;

    TLSFBlock* block = find_suitable(a, size);
    if (!block)
        return NULL;

    freelist_remove(a, block);

    TLSFBlock* rest = try_split(a, block, size);
    if (rest) {
        block_set_prev_used(rest);
        freelist_insert(a, rest);
        TLSFBlock* after_rest = block_next_phys(rest);
        if (block_in_pool(a, after_rest)) {
            block_set_prev_free(after_rest);
        }
    }

    block_mark_used(block);

    TLSFBlock* next = block_next_phys(block);
    if (block_in_pool(a, next)) {
        block_set_prev_used(next);
    }

    size_t alloc_sz = block_get_size(block);
    a->used_bytes += alloc_sz;
    if (a->used_bytes > a->peak_bytes)
        a->peak_bytes = a->used_bytes;
    a->num_allocs++;

    return block_to_user(block);
}

/**
 * Allocate size bytes aligned to alignment; NULL on failure. Not thread-safe.
 * @param a (CMLTLSFAllocator*)
 * @param size (size_t)
 * @param alignment (size_t)
 * @return (void*)
 */
void* cml_tlsf_alloc_aligned(CMLTLSFAllocator* a, size_t size, size_t alignment) {
    if (!a || size == 0 || size > a->pool_size || alignment > a->pool_size)
        return NULL;

    if (alignment < TLSF_ALIGN)
        alignment = TLSF_ALIGN;
    if ((alignment & (alignment - 1)) != 0) {
        alignment--;
        alignment |= alignment >> 1;
        alignment |= alignment >> 2;
        alignment |= alignment >> 4;
        alignment |= alignment >> 8;
        alignment |= alignment >> 16;
#if SIZE_MAX > 0xFFFFFFFFu
        alignment |= alignment >> 32;
#endif
        alignment++;
    }

    size = align_up(size, TLSF_ALIGN);
    if (size < MIN_USER_SIZE)
        size = MIN_USER_SIZE;

    size_t padded = size + alignment + MIN_BLOCK_TOTAL;
    padded        = align_up(padded, TLSF_ALIGN);

    TLSFBlock* block = find_suitable(a, padded);
    if (!block)
        return NULL;

    freelist_remove(a, block);

    void* user_ptr      = block_to_user(block);
    uintptr_t user_addr = (uintptr_t)user_ptr;

    if ((user_addr & (alignment - 1)) != 0) {
        uintptr_t base         = (uintptr_t)block;
        uintptr_t aligned_user = align_up(user_addr, alignment);

        while (aligned_user - base < MIN_BLOCK_TOTAL + BLOCK_HEADER_SIZE) {
            aligned_user += alignment;
        }

        TLSFBlock* aligned_block = (TLSFBlock*)(aligned_user - BLOCK_HEADER_SIZE);

        size_t gap_bytes         = (uintptr_t)aligned_block - (uintptr_t)block;
        size_t gap_user          = gap_bytes - BLOCK_HEADER_SIZE;
        size_t orig_size         = block_get_size(block);
        size_t aligned_user_size = orig_size - gap_bytes;

        block_set_size(block, gap_user);

        aligned_block->prev_phys = block;
        aligned_block->size      = 0;
        block_set_size(aligned_block, aligned_user_size);
        aligned_block->next_free = NULL;
        aligned_block->prev_free = NULL;

        TLSFBlock* after_aligned = block_next_phys(aligned_block);
        if (block_in_pool(a, after_aligned))
            after_aligned->prev_phys = aligned_block;

        freelist_insert(a, block);
        block_set_prev_free(aligned_block);

        block = aligned_block;
    }

    TLSFBlock* rest = try_split(a, block, size);
    if (rest) {
        block_set_prev_used(rest);
        freelist_insert(a, rest);
        TLSFBlock* after_rest = block_next_phys(rest);
        if (block_in_pool(a, after_rest)) {
            block_set_prev_free(after_rest);
        }
    }

    block_mark_used(block);
    TLSFBlock* next = block_next_phys(block);
    if (block_in_pool(a, next)) {
        block_set_prev_used(next);
    }

    size_t alloc_sz = block_get_size(block);
    a->used_bytes += alloc_sz;
    if (a->used_bytes > a->peak_bytes)
        a->peak_bytes = a->used_bytes;
    a->num_allocs++;

    return block_to_user(block);
}

/**
 * Free a TLSF allocation, coalescing with free neighbors and returning it to the free lists.
 * NULL ptr is ignored and an already-free block is detected and skipped (double-free guard).
 * @param a (CMLTLSFAllocator*)
 * @param ptr (void*)
 * @return (void)
 */
void cml_tlsf_free(CMLTLSFAllocator* a, void* ptr) {
    if (!a || !ptr)
        return;

    TLSFBlock* block = user_to_block(ptr);
    if (block_is_free(block))
        return;

    size_t freed = block_get_size(block);

    block_mark_free(block);

    TLSFBlock* next = block_next_phys(block);
    if (block_in_pool(a, next)) {
        block_set_prev_free(next);
    }

    block = merge_next(a, block);
    block = merge_prev(a, block);

    freelist_insert(a, block);

    next = block_next_phys(block);
    if (block_in_pool(a, next)) {
        block_set_prev_free(next);
    }

    a->used_bytes -= freed;
    a->num_frees++;
}

/**
 * Resize an allocation in place when possible, else allocate-copy-free; NULL on failure.
 * @param a (CMLTLSFAllocator*)
 * @param ptr (void*)
 * @param new_size (size_t)
 * @return (void*)
 */
void* cml_tlsf_realloc(CMLTLSFAllocator* a, void* ptr, size_t new_size) {
    if (!a)
        return NULL;
    if (!ptr)
        return cml_tlsf_alloc(a, new_size);
    if (new_size == 0) {
        cml_tlsf_free(a, ptr);
        return NULL;
    }

    if (new_size > a->pool_size)
        return NULL;

    TLSFBlock* block = user_to_block(ptr);
    size_t old_size  = block_get_size(block);

    new_size = align_up(new_size, TLSF_ALIGN);
    if (new_size < MIN_USER_SIZE)
        new_size = MIN_USER_SIZE;

    if (old_size >= new_size) {
        TLSFBlock* rest = try_split(a, block, new_size);
        if (rest) {
            block_set_prev_used(rest);
            rest = merge_next(a, rest);
            freelist_insert(a, rest);
            TLSFBlock* after = block_next_phys(rest);
            if (block_in_pool(a, after)) {
                block_set_prev_free(after);
            }
            a->used_bytes -= (old_size - block_get_size(block));
        }
        return ptr;
    }

    TLSFBlock* next = block_next_phys(block);
    if (block_in_pool(a, next) && block_is_free(next)) {
        size_t combined = old_size + BLOCK_HEADER_SIZE + block_get_size(next);
        if (combined >= new_size) {
            freelist_remove(a, next);
            block_set_size(block, combined);

            TLSFBlock* after = block_next_phys(block);
            if (block_in_pool(a, after)) {
                after->prev_phys = block;
                block_set_prev_used(after);
            }

            TLSFBlock* rest = try_split(a, block, new_size);
            if (rest) {
                block_set_prev_used(rest);
                freelist_insert(a, rest);
                TLSFBlock* after_rest = block_next_phys(rest);
                if (block_in_pool(a, after_rest)) {
                    block_set_prev_free(after_rest);
                }
            }

            a->used_bytes += (block_get_size(block) - old_size);
            if (a->used_bytes > a->peak_bytes)
                a->peak_bytes = a->used_bytes;
            return ptr;
        }
    }

    void* new_ptr = cml_tlsf_alloc(a, new_size);
    if (!new_ptr)
        return NULL;
    memcpy(new_ptr, ptr, old_size < new_size ? old_size : new_size);
    cml_tlsf_free(a, ptr);
    return new_ptr;
}

/**
 * Usable byte size of an allocation (may exceed the requested size due to rounding/splitting);
 * 0 for NULL args.
 * @param a (CMLTLSFAllocator*)
 * @param ptr (void*)
 * @return (size_t)
 */
size_t cml_tlsf_alloc_size(CMLTLSFAllocator* a, void* ptr) {
    if (!a || !ptr)
        return 0;
    TLSFBlock* block = user_to_block(ptr);
    return block_get_size(block);
}

/**
 * Copy the allocator's running counters (currently used bytes, peak bytes, alloc/free counts)
 * into any non-NULL out params. No-op if `a` is NULL.
 * @param a (const CMLTLSFAllocator*)
 * @param used (size_t*)
 * @param peak (size_t*)
 * @param num_allocs (size_t*)
 * @param num_frees (size_t*)
 * @return (void)
 */
void cml_tlsf_stats(const CMLTLSFAllocator* a, size_t* used, size_t* peak, size_t* num_allocs,
                    size_t* num_frees) {
    if (!a)
        return;
    if (used)
        *used = a->used_bytes;
    if (peak)
        *peak = a->peak_bytes;
    if (num_allocs)
        *num_allocs = a->num_allocs;
    if (num_frees)
        *num_frees = a->num_frees;
}

/**
 * Integrity check: walk the physical block chain verifying prev_phys links and prev-free flags,
 * then verify the two-level bitmaps agree with the free lists. Returns true if consistent.
 * @param a (const CMLTLSFAllocator*)
 * @return (bool)
 */
bool cml_tlsf_check(const CMLTLSFAllocator* a) {
    if (!a || !a->pool)
        return false;

    TLSFBlock* block = (TLSFBlock*)a->pool;
    TLSFBlock* prev  = NULL;

    while (block_in_pool(a, block)) {
        if (block->prev_phys != prev)
            return false;

        size_t bsz = block_get_size(block);

        if (bsz == 0 && block != (TLSFBlock*)a->pool) {
            break;
        }

        if (prev) {
            if (block_is_free(prev) != block_prev_is_free(block)) {
                return false;
            }
        }

        prev  = block;
        block = block_next_phys(block);
    }

    for (int fl = 0; fl < TLSF_FL_INDEX_COUNT; fl++) {
        bool fl_set = (a->fl_bitmap & (1U << fl)) != 0;

        if (!fl_set) {
            if (a->sl_bitmap[fl] != 0)
                return false;
            continue;
        }
        if (a->sl_bitmap[fl] == 0)
            return false;

        for (int sl = 0; sl < TLSF_SL_INDEX_COUNT; sl++) {
            bool sl_set = (a->sl_bitmap[fl] & (1U << sl)) != 0;
            if (sl_set && !a->blocks[fl][sl])
                return false;
            if (!sl_set && a->blocks[fl][sl])
                return false;
        }
    }

    return true;
}
