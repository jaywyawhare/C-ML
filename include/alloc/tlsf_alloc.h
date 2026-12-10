#ifndef CML_TLSF_ALLOC_H
#define CML_TLSF_ALLOC_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/** TLSF configuration */
#define TLSF_FL_INDEX_COUNT 32
#define TLSF_SL_INDEX_COUNT 16
#define TLSF_FL_INDEX_SHIFT 4
#define TLSF_MIN_BLOCK_SIZE 16
#define TLSF_ALIGN 16

/** Block header */
typedef struct TLSFBlock {
    struct TLSFBlock* prev_phys;
    size_t size;
    struct TLSFBlock* next_free;
    struct TLSFBlock* prev_free;
} TLSFBlock;

/** TLSF allocator */
typedef struct CMLTLSFAllocator {
    uint32_t fl_bitmap;
    uint32_t sl_bitmap[TLSF_FL_INDEX_COUNT];
    TLSFBlock* blocks[TLSF_FL_INDEX_COUNT][TLSF_SL_INDEX_COUNT];

    void* pool;
    size_t pool_size;
    bool owns_pool;

    size_t used_bytes;
    size_t peak_bytes;
    size_t num_allocs;
    size_t num_frees;
    size_t num_splits;
    size_t num_merges;
} CMLTLSFAllocator;

CMLTLSFAllocator* cml_tlsf_create(size_t pool_size);

CMLTLSFAllocator* cml_tlsf_create_with_pool(void* pool, size_t pool_size);

void cml_tlsf_destroy(CMLTLSFAllocator* alloc);

void* cml_tlsf_alloc(CMLTLSFAllocator* alloc, size_t size);

void* cml_tlsf_alloc_aligned(CMLTLSFAllocator* alloc, size_t size, size_t alignment);

void cml_tlsf_free(CMLTLSFAllocator* alloc, void* ptr);

void* cml_tlsf_realloc(CMLTLSFAllocator* alloc, void* ptr, size_t new_size);

size_t cml_tlsf_alloc_size(CMLTLSFAllocator* alloc, void* ptr);

void cml_tlsf_stats(const CMLTLSFAllocator* alloc, size_t* used, size_t* peak, size_t* num_allocs,
                    size_t* num_frees);

bool cml_tlsf_check(const CMLTLSFAllocator* alloc);

#ifdef __cplusplus
}
#endif

#endif
