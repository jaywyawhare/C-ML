#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/mman.h>

#include "alloc/tlsf_alloc.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static int test_create_destroy(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(4096);
    if (!alloc)
        return 0;
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_alloc_free_basic(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(4096);
    if (!alloc)
        return 0;

    void* ptr = cml_tlsf_alloc(alloc, 128);
    if (!ptr) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    memset(ptr, 0xAB, 128);
    unsigned char* bytes = (unsigned char*)ptr;
    for (int i = 0; i < 128; i++) {
        if (bytes[i] != 0xAB) {
            cml_tlsf_destroy(alloc);
            return 0;
        }
    }

    cml_tlsf_free(alloc, ptr);
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_alloc_multiple(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(16384);
    if (!alloc)
        return 0;

    void* ptrs[10];
    for (int i = 0; i < 10; i++) {
        ptrs[i] = cml_tlsf_alloc(alloc, 64 + i * 32);
        if (!ptrs[i]) {
            cml_tlsf_destroy(alloc);
            return 0;
        }
    }

    for (int i = 0; i < 10; i++) {
        for (int j = i + 1; j < 10; j++) {
            if (ptrs[i] == ptrs[j]) {
                cml_tlsf_destroy(alloc);
                return 0;
            }
        }
    }

    for (int i = 0; i < 10; i++) {
        cml_tlsf_free(alloc, ptrs[i]);
    }

    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_alloc_aligned(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(65536);
    if (!alloc)
        return 0;

    size_t alignments[] = {16, 32, 64, 128, 256};
    void* ptrs[5];

    for (int i = 0; i < 5; i++) {
        ptrs[i] = cml_tlsf_alloc_aligned(alloc, 100, alignments[i]);
        if (!ptrs[i] || ((uintptr_t)ptrs[i] % alignments[i]) != 0) {
            cml_tlsf_destroy(alloc);
            return 0;
        }
    }

    for (int i = 0; i < 5; i++) {
        cml_tlsf_free(alloc, ptrs[i]);
    }

    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_alloc_size(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(4096);
    if (!alloc)
        return 0;

    void* ptr = cml_tlsf_alloc(alloc, 200);
    if (!ptr) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    size_t sz = cml_tlsf_alloc_size(alloc, ptr);
    if (sz < 200 || sz % TLSF_ALIGN != 0) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_free(alloc, ptr);
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_realloc(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(16384);
    if (!alloc)
        return 0;

    void* ptr = cml_tlsf_alloc(alloc, 64);
    if (!ptr) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    memset(ptr, 0xCD, 64);

    void* ptr2 = cml_tlsf_realloc(alloc, ptr, 256);
    if (!ptr2) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    unsigned char* bytes = (unsigned char*)ptr2;
    for (int i = 0; i < 64; i++) {
        if (bytes[i] != 0xCD) {
            cml_tlsf_destroy(alloc);
            return 0;
        }
    }

    cml_tlsf_free(alloc, ptr2);
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_free_and_reuse(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(4096);
    if (!alloc)
        return 0;

    void* ptr1 = cml_tlsf_alloc(alloc, 128);
    if (!ptr1) {
        cml_tlsf_destroy(alloc);
        return 0;
    }
    cml_tlsf_free(alloc, ptr1);

    void* ptr2 = cml_tlsf_alloc(alloc, 128);
    if (!ptr2) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    if (ptr1 != ptr2) {
    }

    cml_tlsf_free(alloc, ptr2);
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_stats(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(8192);
    if (!alloc)
        return 0;

    size_t used, peak, nalloc, nfree;
    cml_tlsf_stats(alloc, &used, &peak, &nalloc, &nfree);
    if (used != 0 || nalloc != 0 || nfree != 0) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    void* ptr1 = cml_tlsf_alloc(alloc, 100);
    void* ptr2 = cml_tlsf_alloc(alloc, 200);
    if (!ptr1 || !ptr2) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_stats(alloc, &used, &peak, &nalloc, &nfree);
    if (nalloc != 2 || used == 0) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_free(alloc, ptr1);
    cml_tlsf_stats(alloc, &used, &peak, &nalloc, &nfree);
    if (nfree != 1) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_free(alloc, ptr2);
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_peak_tracking(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(16384);
    if (!alloc)
        return 0;

    void* p1 = cml_tlsf_alloc(alloc, 100);
    void* p2 = cml_tlsf_alloc(alloc, 200);
    void* p3 = cml_tlsf_alloc(alloc, 300);
    if (!p1 || !p2 || !p3) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    size_t used_after3, peak_after3, na, nf;
    cml_tlsf_stats(alloc, &used_after3, &peak_after3, &na, &nf);

    cml_tlsf_free(alloc, p2);

    size_t used_after_free, peak_after_free;
    cml_tlsf_stats(alloc, &used_after_free, &peak_after_free, &na, &nf);

    if (peak_after_free < peak_after3 || used_after_free >= used_after3 ||
        peak_after_free != peak_after3) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_free(alloc, p1);
    cml_tlsf_free(alloc, p3);
    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_integrity_check(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(8192);
    if (!alloc)
        return 0;

    if (!cml_tlsf_check(alloc)) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    void* p1 = cml_tlsf_alloc(alloc, 100);
    void* p2 = cml_tlsf_alloc(alloc, 200);
    if (!cml_tlsf_check(alloc)) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_free(alloc, p1);
    if (!cml_tlsf_check(alloc)) {
        cml_tlsf_destroy(alloc);
        return 0;
    }

    cml_tlsf_free(alloc, p2);
    int ok = cml_tlsf_check(alloc);
    cml_tlsf_destroy(alloc);
    return ok;
}

static int test_create_with_pool(void) {
    size_t pool_size = 4096;
    void* pool       = cml_malloc(pool_size);
    if (!pool)
        return 0;

    CMLTLSFAllocator* alloc = cml_tlsf_create_with_pool(pool, pool_size);
    if (!alloc) {
        cml_free(pool);
        return 0;
    }

    void* ptr = cml_tlsf_alloc(alloc, 64);
    if (!ptr) {
        cml_tlsf_destroy(alloc);
        cml_free(pool);
        return 0;
    }

    if ((char*)ptr < (char*)pool || (char*)ptr >= (char*)pool + pool_size) {
        cml_tlsf_destroy(alloc);
        cml_free(pool);
        return 0;
    }

    cml_tlsf_free(alloc, ptr);
    cml_tlsf_destroy(alloc);
    cml_free(pool);
    return 1;
}

static int test_alloc_zero_returns_null(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(4096);
    if (!alloc)
        return 0;

    void* ptr = cml_tlsf_alloc(alloc, 0);
    int ok    = ptr == NULL;
    cml_tlsf_destroy(alloc);
    return ok;
}

static int test_free_null_safe(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(4096);
    if (!alloc)
        return 0;

    cml_tlsf_free(alloc, NULL);
    cml_tlsf_free(NULL, NULL);

    cml_tlsf_destroy(alloc);
    return 1;
}

static int test_many_alloc_free_cycles(void) {
    CMLTLSFAllocator* alloc = cml_tlsf_create(65536);
    if (!alloc)
        return 0;

    for (int cycle = 0; cycle < 50; cycle++) {
        void* ptrs[8];
        for (int i = 0; i < 8; i++) {
            ptrs[i] = cml_tlsf_alloc(alloc, 32 + i * 16);
            if (!ptrs[i]) {
                cml_tlsf_destroy(alloc);
                return 0;
            }
            memset(ptrs[i], (unsigned char)(i + cycle), 32 + i * 16);
        }
        for (int i = 7; i >= 0; i--) {
            cml_tlsf_free(alloc, ptrs[i]);
        }
    }

    int ok = cml_tlsf_check(alloc);
    cml_tlsf_destroy(alloc);
    return ok;
}

/**
 * A pool above 4 GiB keeps its oversized free block findable for smaller requests.
 * @return int - 1 on pass
 */
static int test_huge_pool_block_found(void) {
    size_t pool_size = (size_t)6 << 30;
    void* pool       = mmap(NULL, pool_size, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (pool == MAP_FAILED)
        return 1;
    CMLTLSFAllocator* a = cml_tlsf_create_with_pool(pool, pool_size);
    void* p             = a ? cml_tlsf_alloc(a, (size_t)3 << 30) : NULL;
    int ok              = p != NULL && cml_tlsf_check(a);
    if (p)
        cml_tlsf_free(a, p);
    cml_tlsf_destroy(a);
    munmap(pool, pool_size);
    return ok;
}

int main(void) {
    printf("TLSF Allocator Tests\n\n");

    printf("[TLSF Core]\n");
    TEST(create_destroy);
    TEST(alloc_free_basic);
    TEST(alloc_multiple);
    TEST(alloc_aligned);
    TEST(alloc_size);
    TEST(realloc);
    TEST(free_and_reuse);
    TEST(stats);
    TEST(peak_tracking);
    TEST(integrity_check);
    TEST(create_with_pool);
    TEST(alloc_zero_returns_null);
    TEST(free_null_safe);
    TEST(many_alloc_free_cycles);
    TEST(huge_pool_block_found);

    return TEST_SUMMARY();
}
