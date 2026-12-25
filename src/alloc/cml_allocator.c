#include "alloc/cml_allocator.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>

#ifdef _WIN32
#include <malloc.h>
/**
 * System backing malloc (Windows); 16-byte aligned so it pairs with system_free.
 * @param sz (size_t)
 * @return (void*)
 */
static inline void* system_malloc(size_t sz) { return _aligned_malloc(sz ? sz : 1, 16); }
/**
 * Release memory from any system_* allocation (Windows requires _aligned_free).
 * @param p (void*)
 * @return (void)
 */
static inline void system_free(void* p) { _aligned_free(p); }
/**
 * Aligned system allocation (Windows); returns 0 or ENOMEM(12) like posix_memalign.
 * @param memptr (void**)
 * @param alignment (size_t)
 * @param size (size_t)
 * @return (int)
 */
static inline int system_posix_memalign(void** memptr, size_t alignment, size_t size) {
    void* q = _aligned_malloc(size ? size : 1, alignment);
    *memptr = q;
    return q ? 0 : 12;
}
#else
/**
 * System backing malloc for slab/large acquisition; never routes through cml_*.
 * @param sz (size_t)
 * @return (void*)
 */
static inline void* system_malloc(size_t sz) { return malloc(sz); }
/**
 * Release memory obtained from the system_* backing allocator.
 * @param p (void*)
 * @return (void)
 */
static inline void system_free(void* p) { free(p); }
/**
 * Aligned system allocation; thin wrapper over posix_memalign.
 * @param memptr (void**)
 * @param alignment (size_t)
 * @param size (size_t)
 * @return (int)
 */
static inline int system_posix_memalign(void** memptr, size_t alignment, size_t size) {
    return posix_memalign(memptr, alignment, size);
}
#endif

#define CML_SLAB_SIZE (256 * 1024)
#define CML_MAX_LOCAL_CACHE 64
#define CML_MAX_LOCAL_CACHE_SMALL 512
#define CML_LARGE_THRESHOLD (128 * 1024)
#define CML_MIN_ALIGN 16
#define CML_HEADER_SIZE 16

_Static_assert(CML_HEADER_SIZE >= 16 && (CML_HEADER_SIZE % 16) == 0,
               "header must preserve alignment");

typedef struct {
    size_t size;
    uint16_t class_idx;
    uint16_t magic;
    uint32_t slack;
} AllocHeader;

_Static_assert(sizeof(AllocHeader) <= CML_HEADER_SIZE, "AllocHeader must fit in CML_HEADER_SIZE");

#define ALLOC_MAGIC 0xC4A1

/**
 * Recover the AllocHeader sitting CML_HEADER_SIZE bytes before a user pointer; NULL-safe.
 * @param user (void*)
 * @return (AllocHeader*)
 */
static inline AllocHeader* header_from_user(void* user) {
    if (!user)
        return NULL;
    return (AllocHeader*)((char*)user - CML_HEADER_SIZE);
}

/**
 * User payload pointer for a header: the bytes immediately past the fixed-size header.
 * @param h (AllocHeader*)
 * @return (void*)
 */
static inline void* user_from_header(AllocHeader* h) { return (char*)h + CML_HEADER_SIZE; }

static _Atomic size_t g_total_allocated_bytes = 0;
static _Atomic size_t g_peak_allocated_bytes  = 0;
static _Atomic size_t g_alloc_count           = 0;

static _Atomic bool g_fault_tracking  = false;
static _Atomic long g_fault_countdown = -1;
static _Atomic long g_alloc_index     = 0;

#if defined(CML_ALLOC_PASSTHROUGH) && CML_ALLOC_PASSTHROUGH
#define STATS_FLUSH_BYTES ((int64_t)0)
#else
#define STATS_FLUSH_BYTES ((int64_t)64 * 1024)
#endif

static __thread struct {
    int64_t live;
    int64_t peak;
    size_t allocs;
} tl_stats;

/**
 * Consume one fault-injection tick; true when this allocation must fail.
 * @return (bool)
 */
static bool fault_tick(void) {
    long cd = atomic_load_explicit(&g_fault_countdown, memory_order_relaxed);
    if (cd >= 0) {
        long prev = atomic_fetch_sub_explicit(&g_fault_countdown, 1, memory_order_relaxed);
        if (prev == 0) {
            atomic_store_explicit(&g_fault_countdown, -1, memory_order_relaxed);
            return true;
        }
    }
    atomic_fetch_add_explicit(&g_alloc_index, 1, memory_order_relaxed);
    return false;
}

/**
 * Whether fault injection fails this allocation.
 * @return (bool)
 */
static inline bool fault_hit(void) {
    return __builtin_expect(atomic_load_explicit(&g_fault_tracking, memory_order_relaxed), 0) &&
           fault_tick();
}

/**
 * Add this thread's pending allocation counts to the global totals.
 * @return (void)
 */
static void stats_flush(void) {
    size_t before = atomic_fetch_add_explicit(&g_total_allocated_bytes, (size_t)tl_stats.live,
                                              memory_order_relaxed);
    size_t top    = before + (size_t)tl_stats.peak;
    size_t peak   = atomic_load_explicit(&g_peak_allocated_bytes, memory_order_relaxed);
    while ((int64_t)(top - peak) > 0 &&
           !atomic_compare_exchange_weak_explicit(&g_peak_allocated_bytes, &peak, top,
                                                  memory_order_relaxed, memory_order_relaxed))
        ;
    atomic_fetch_add_explicit(&g_alloc_count, tl_stats.allocs, memory_order_relaxed);
    tl_stats.live   = 0;
    tl_stats.peak   = 0;
    tl_stats.allocs = 0;
}

/**
 * Account a new `size`-byte allocation on this thread, raising the peak.
 * @param size (size_t)
 * @return (void)
 */
static inline void stats_on_alloc(size_t size) {
    tl_stats.allocs++;
    tl_stats.live += (int64_t)size;
    if (tl_stats.live > tl_stats.peak)
        tl_stats.peak = tl_stats.live;
    if (tl_stats.live >= STATS_FLUSH_BYTES)
        stats_flush();
}

/**
 * Account `size` bytes leaving this thread's live total.
 * @param size (size_t)
 * @return (void)
 */
static inline void stats_on_free(size_t size) {
    tl_stats.live -= (int64_t)size;
    if (tl_stats.live <= -STATS_FLUSH_BYTES)
        stats_flush();
}

/**
 * CML_ALLOC_PASSTHROUGH routes every allocation to the system allocator so ASAN sees each block.
 */
#if defined(CML_ALLOC_PASSTHROUGH) && CML_ALLOC_PASSTHROUGH
#ifdef __APPLE__
#include <malloc/malloc.h>
#define pt_block_size malloc_size
#else
#include <malloc.h>
#define pt_block_size malloc_usable_size
#endif

/**
 * Count a new libc block in the allocation stats and return it unchanged; NULL is passed through.
 * @param p (void*)
 * @return (void*)
 */
static void* pt_track(void* p) {
    if (p)
        stats_on_alloc(pt_block_size(p));
    return p;
}
/**
 * Passthrough cml_malloc: straight to libc malloc (0 becomes 1) so ASAN sees each block.
 * @param size (size_t)
 * @return (void*)
 */
void* cml_malloc(size_t size) {
    if (fault_hit())
        return NULL;
    return pt_track(malloc(size ? size : 1));
}
/**
 * Passthrough cml_calloc: zeroing libc calloc, honoring the fault-injection hook.
 * @param n (size_t)
 * @param sz (size_t)
 * @return (void*)
 */
void* cml_calloc(size_t n, size_t sz) {
    if (fault_hit())
        return NULL;
    return pt_track(calloc(n ? n : 1, sz ? sz : 1));
}
/**
 * Passthrough cml_realloc over libc realloc, honoring the fault-injection hook.
 * @param p (void*)
 * @param n (size_t)
 * @return (void*)
 */
void* cml_realloc(void* p, size_t n) {
    if (fault_hit())
        return NULL;
    size_t old = p ? pt_block_size(p) : 0;
    void* q    = realloc(p, n ? n : 1);
    if (q)
        stats_on_free(old);
    return pt_track(q);
}
/**
 * Passthrough cml_free: plain libc free.
 * @param p (void*)
 * @return (void)
 */
void cml_free(void* p) {
    if (p)
        stats_on_free(pt_block_size(p));
    free(p);
}
/**
 * Passthrough cml_strdup over libc strdup; NULL-safe and fault-injectable.
 * @param s (const char*)
 * @return (char*)
 */
char* cml_strdup(const char* s) {
    if (!s)
        return NULL;
    if (fault_hit())
        return NULL;
    return pt_track(strdup(s));
}
/**
 * Passthrough aligned allocation via posix_memalign; release with cml_aligned_free.
 * @param size (size_t)
 * @param al (size_t)
 * @return (void*)
 */
void* cml_aligned_alloc(size_t size, size_t al) {
    void* p = NULL;
    if (al < sizeof(void*))
        al = sizeof(void*);
    if (posix_memalign(&p, al, size ? size : 1) != 0)
        return NULL;
    return pt_track(p);
}
/**
 * Passthrough free for cml_aligned_alloc memory.
 * @param p (void*)
 * @return (void)
 */
void cml_aligned_free(void* p) { cml_free(p); }
/**
 * Passthrough has no thread cache, so there is nothing to flush.
 * @return (void)
 */
void cml_allocator_flush_thread_cache(void) {}
#else

static const size_t SIZE_CLASSES[] = {
    16,    32,    48,    64,    80,    96,    112,   128,   144,   160,   176,
    192,   208,   224,   240,   256,   288,   320,   352,   384,   416,   448,
    480,   512,   576,   640,   704,   768,   832,   896,   1024,  1152,  1280,
    1408,  1536,  1792,  2048,  2304,  2560,  3072,  3584,  4096,  4608,  5120,
    5632,  6144,  6656,  7168,  7680,  8192,  9216,  10240, 11264, 12288, 14336,
    16384, 18432, 20480, 22528, 24576, 28672, 32768, 40960, 49152, 65536, 98304};
#define NUM_SIZE_CLASSES (sizeof(SIZE_CLASSES) / sizeof(SIZE_CLASSES[0]))
#define CML_FINE_CLASSES 16
#define CML_SMALL_CLASSES 24

/**
 * Return the index of the smallest size class that holds size bytes, or -1 if none is big enough.
 * @param size (size_t)
 * @return (int)
 */
static inline int size_to_class(size_t size) {
    if (size <= SIZE_CLASSES[CML_FINE_CLASSES - 1])
        return size ? (int)((size - 1) / SIZE_CLASSES[0]) : 0;
    for (size_t i = CML_FINE_CLASSES; i < NUM_SIZE_CLASSES; ++i) {
        if (size <= SIZE_CLASSES[i])
            return i;
    }
    return -1;
}

/**
 * Byte size held by a size class, or 0 if the index is out of range.
 * @param cls (int)
 * @return (size_t)
 */
static inline size_t class_to_size(int cls) {
    if (cls < 0 || (size_t)cls >= NUM_SIZE_CLASSES)
        return 0;
    return SIZE_CLASSES[cls];
}

typedef struct FreeNode {
    struct FreeNode* next;
} FreeNode;

typedef struct Slab {
    void* system_base;
    uint32_t class_idx;
    uint32_t num_blocks;
    uint32_t used_blocks;
    uint32_t _pad[3];
    char data[];
} Slab;

_Static_assert(offsetof(Slab, data) % 16 == 0, "slab payload must start 16-byte aligned");

typedef struct {
    pthread_mutex_t lock;
    FreeNode* head;
    size_t total_slabs;
} CentralBin;

typedef struct {
    FreeNode* heads[NUM_SIZE_CLASSES];
    uint16_t counts[NUM_SIZE_CLASSES];
    bool initialized;
} ThreadCache;

static CentralBin g_central[NUM_SIZE_CLASSES];
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;

static __thread ThreadCache tl_cache = {0};

static void init_once(void);
static void flush_local_to_central(int cls, int keep);

static pthread_key_t g_tl_flush_key;

/**
 * Thread-exit destructor: return the exiting thread's cached blocks to the central bins.
 * @param unused void*
 * @return (void)
 */
static void tl_cache_thread_exit(void* unused) {
    (void)unused;
    cml_allocator_flush_thread_cache();
    stats_flush();
}

/**
 * Initialize every central bin's mutex and empty its freelist; run once at startup.
 * @return (void)
 */
static void init_central_bins(void) {
    pthread_key_create(&g_tl_flush_key, tl_cache_thread_exit);
    for (size_t i = 0; i < NUM_SIZE_CLASSES; ++i) {
        pthread_mutex_init(&g_central[i].lock, NULL);
        g_central[i].head        = NULL;
        g_central[i].total_slabs = 0;
    }
}

/**
 * Idempotent one-time init of the central bins, serialized by pthread_once.
 * @return (void)
 */
static void init_once(void) { pthread_once(&g_init_once, init_central_bins); }

/**
 * Ensure the global bins and this thread's TLS cache are initialized before use.
 * @return (void)
 */
static inline void ensure_init(void) {
    if (!tl_cache.initialized) {
        init_once();
        memset(&tl_cache, 0, sizeof(tl_cache));
        tl_cache.initialized = true;
        pthread_setspecific(g_tl_flush_key, &tl_cache);
    }
}

/**
 * Carve a new slab for class @p cls onto its central freelist; NULL on OOM.
 * @param cls (int)
 * @return (Slab*)
 */
static Slab* carve_new_slab(int cls) {
    size_t bin_size = class_to_size(cls);
    if (bin_size == 0)
        return NULL;

    size_t usable     = CML_SLAB_SIZE - sizeof(Slab);
    size_t num_blocks = usable / (CML_HEADER_SIZE + bin_size);
    if (num_blocks < 1) {
        num_blocks = 1;
    }

    size_t alloc_sz = sizeof(Slab) + num_blocks * (CML_HEADER_SIZE + bin_size);
    void* raw       = system_malloc(alloc_sz + 64);
    if (!raw)
        return NULL;

    uintptr_t base         = (uintptr_t)raw;
    uintptr_t aligned_base = (base + 63) & ~(uintptr_t)63;
    Slab* slab             = (Slab*)aligned_base;

    slab->system_base = raw;
    slab->class_idx   = (uint32_t)cls;
    slab->num_blocks  = (uint32_t)num_blocks;
    slab->used_blocks = 0;

    char* p         = (char*)slab->data;
    FreeNode* first = NULL;
    FreeNode* prev  = NULL;

    for (uint32_t i = 0; i < num_blocks; ++i) {
        AllocHeader* hdr = (AllocHeader*)p;
        hdr->size        = 0;
        hdr->class_idx   = (uint16_t)cls;
        hdr->magic       = ALLOC_MAGIC;

        FreeNode* node = (FreeNode*)(p + CML_HEADER_SIZE);
        node->next     = NULL;

        if (!first)
            first = node;
        if (prev)
            prev->next = node;
        prev = node;

        p += CML_HEADER_SIZE + bin_size;
    }

    if (first) {
        pthread_mutex_lock(&g_central[cls].lock);
        prev->next          = g_central[cls].head;
        g_central[cls].head = first;
        g_central[cls].total_slabs++;
        pthread_mutex_unlock(&g_central[cls].lock);
    }

    return slab;
}

/**
 * Move up to 32 free blocks of a size class from the central freelist into this thread's cache.
 * @param cls (int)
 * @return (void)
 */
static void refill_from_central(int cls) {
    const int want   = 32;
    FreeNode* stolen = NULL;
    int got          = 0;

    pthread_mutex_lock(&g_central[cls].lock);
    FreeNode* cur  = g_central[cls].head;
    FreeNode* prev = NULL;
    while (cur && got < want) {
        FreeNode* next = cur->next;
        if (prev)
            prev->next = next;
        else
            g_central[cls].head = next;
        cur->next = stolen;
        stolen    = cur;
        cur       = next;
        ++got;
    }
    pthread_mutex_unlock(&g_central[cls].lock);

    if (got > 0) {
        tl_cache.heads[cls]  = stolen;
        tl_cache.counts[cls] = (uint16_t)got;
    }
}

/**
 * Return this thread's cached blocks beyond keep to the central freelist of the size class.
 * @param cls (int)
 * @param keep (int)
 * @return (void)
 */
static void flush_local_to_central(int cls, int keep) {
    FreeNode* list = tl_cache.heads[cls];
    uint16_t cnt   = tl_cache.counts[cls];
    if (!list || cnt <= (uint16_t)keep)
        return;

    if (keep <= 0) {
        tl_cache.heads[cls]  = NULL;
        tl_cache.counts[cls] = 0;
        FreeNode* f          = list;
        while (f->next)
            f = f->next;
        pthread_mutex_lock(&g_central[cls].lock);
        f->next             = g_central[cls].head;
        g_central[cls].head = list;
        pthread_mutex_unlock(&g_central[cls].lock);
        return;
    }

    FreeNode* keep_head = list;
    FreeNode* tail      = list;
    int keep_cnt        = 0;
    while (keep_cnt < keep && tail) {
        ++keep_cnt;
        if (keep_cnt < keep)
            tail = tail->next;
    }
    if (!tail) {
        return;
    }
    FreeNode* flush_head = tail->next;
    tail->next           = NULL;
    tl_cache.heads[cls]  = keep_head;
    tl_cache.counts[cls] = (uint16_t)keep_cnt;

    if (flush_head) {
        pthread_mutex_lock(&g_central[cls].lock);
        FreeNode* f = flush_head;
        while (f->next)
            f = f->next;
        f->next             = g_central[cls].head;
        g_central[cls].head = flush_head;
        pthread_mutex_unlock(&g_central[cls].lock);
    }
}

/**
 * Stamp a raw block's header, count the allocation and return the user pointer.
 * @param raw (void*)
 * @param size (size_t)
 * @param class_idx (int)
 * @return (void*)
 */
static void* stamp_block(void* raw, size_t size, int class_idx) {
    AllocHeader* hdr = (AllocHeader*)raw;
    hdr->size        = size;
    hdr->class_idx   = (uint16_t)class_idx;
    hdr->magic       = ALLOC_MAGIC;
    stats_on_alloc(size);
    return user_from_header(hdr);
}

/**
 * Allocate one block of a size class from the thread cache, central list, new slab or system.
 * @param cls (int)
 * @param user_size (size_t)
 * @return (void*)
 */
static void* alloc_from_class(int cls, size_t user_size) {
    ensure_init();

    if (!tl_cache.heads[cls] && tl_cache.counts[cls] == 0)
        refill_from_central(cls);
    if (!tl_cache.heads[cls]) {
        (void)carve_new_slab(cls);
        refill_from_central(cls);
    }

    FreeNode* node = tl_cache.heads[cls];
    if (!node) {
        void* raw = system_malloc(CML_HEADER_SIZE + class_to_size(cls));
        return raw ? stamp_block(raw, user_size, cls) : NULL;
    }

    tl_cache.heads[cls] = node->next;
    tl_cache.counts[cls]--;
    return stamp_block((char*)node - CML_HEADER_SIZE, user_size, cls);
}

#define CML_LARGE_CACHE_MAX 64
#define CML_LARGE_CACHE_BUDGET ((size_t)256 * 1024 * 1024)

typedef struct {
    void* raw;
    size_t total;
} LargeCacheEntry;

static LargeCacheEntry g_large_cache[CML_LARGE_CACHE_MAX];
static int g_large_cache_count            = 0;
static size_t g_large_cache_bytes         = 0;
static pthread_mutex_t g_large_cache_lock = PTHREAD_MUTEX_INITIALIZER;

/**
 * Take the tightest cached large block of need to 2*need bytes; NULL if none fits.
 * @param need (size_t)
 * @param total_out (size_t*) - receives the block's real size
 * @return (void*)
 */
static void* large_cache_take(size_t need, size_t* total_out) {
    void* found = NULL;
    pthread_mutex_lock(&g_large_cache_lock);
    int best = -1;
    for (int i = 0; i < g_large_cache_count; i++) {
        size_t t = g_large_cache[i].total;
        if (t >= need && t - need <= UINT32_MAX && t / 2 <= need &&
            (best < 0 || t < g_large_cache[best].total))
            best = i;
    }
    if (best >= 0) {
        found      = g_large_cache[best].raw;
        *total_out = g_large_cache[best].total;
        g_large_cache_bytes -= g_large_cache[best].total;
        g_large_cache[best] = g_large_cache[--g_large_cache_count];
    }
    pthread_mutex_unlock(&g_large_cache_lock);
    return found;
}

/**
 * Cache a freed large block for reuse; false when the cache is full and the caller must free it.
 * @param raw (void*)
 * @param total (size_t)
 * @return (bool)
 */
static bool large_cache_put(void* raw, size_t total) {
    bool kept = false;
    pthread_mutex_lock(&g_large_cache_lock);
    if (g_large_cache_count < CML_LARGE_CACHE_MAX &&
        g_large_cache_bytes + total <= CML_LARGE_CACHE_BUDGET) {
        g_large_cache[g_large_cache_count].raw   = raw;
        g_large_cache[g_large_cache_count].total = total;
        g_large_cache_count++;
        g_large_cache_bytes += total;
        kept = true;
    }
    pthread_mutex_unlock(&g_large_cache_lock);
    return kept;
}

/**
 * Allocate a large block, 64-byte aligned when possible, from the large cache or the system.
 * @param size (size_t)
 * @return (void*)
 */
static void* alloc_large(size_t size) {
    ensure_init();
    if (size > SIZE_MAX - CML_HEADER_SIZE)
        return NULL;
    size_t total    = CML_HEADER_SIZE + size;
    size_t capacity = total;
    void* raw       = large_cache_take(total, &capacity);
    if (!raw && system_posix_memalign(&raw, 64, total) != 0) {
        raw = system_malloc(total);
        if (!raw)
            return NULL;
    }
    ((AllocHeader*)raw)->slack = (uint32_t)(capacity - total);
    return stamp_block(raw, size, 0xffff);
}

/**
 * Allocate @p size bytes via a size class or the large path; NULL on failure.
 * @param size (size_t)
 * @return (void*)
 */
void* cml_malloc(size_t size) {
    if (size == 0)
        size = 1;

    if (fault_hit())
        return NULL;

    if (size >= CML_LARGE_THRESHOLD) {
        return alloc_large(size);
    }

    int cls = size_to_class(size);
    if (cls < 0) {
        return alloc_large(size);
    }
    return alloc_from_class(cls, size);
}

/**
 * Zero-initialized allocation; returns NULL if nmemb*size overflows size_t.
 * @param nmemb (size_t)
 * @param size (size_t)
 * @return (void*)
 */
void* cml_calloc(size_t nmemb, size_t size) {
    size_t bytes;
    if (__builtin_mul_overflow(nmemb, size, &bytes))
        return NULL;
    void* p = cml_malloc(bytes);
    if (p) {
        memset(p, 0, bytes);
    }
    return p;
}

/**
 * Resize a block in place or by copy; NULL ptr allocates, size 0 frees, original kept on failure.
 * @param ptr (void*)
 * @param new_size (size_t)
 * @return (void*)
 */
void* cml_realloc(void* ptr, size_t new_size) {
    if (!ptr)
        return cml_malloc(new_size);
    if (new_size == 0) {
        cml_free(ptr);
        return NULL;
    }

    AllocHeader* hdr = header_from_user(ptr);
    if (!hdr || hdr->magic != ALLOC_MAGIC) {
        return NULL;
    }

    size_t old_size = hdr->size;
    if (new_size <= old_size) {
        hdr->size = new_size;
        stats_on_free(old_size - new_size);
        return ptr;
    }

    void* newp = cml_malloc(new_size);
    if (!newp)
        return NULL;
    memcpy(newp, ptr, old_size < new_size ? old_size : new_size);
    cml_free(ptr);
    return newp;
}

/**
 * Return a small block to this thread's cache, flushing half to central when the cache is full.
 * @param cls (int)
 * @param user_ptr (void*)
 * @param user_size (size_t)
 * @return (void)
 */
static void free_to_class(int cls, void* user_ptr, size_t user_size) {
    (void)user_size;
    ensure_init();

    AllocHeader* hdr = header_from_user(user_ptr);
    if (!hdr || hdr->magic != ALLOC_MAGIC)
        return;

    hdr->magic = 0xdead;

    FreeNode* node      = (FreeNode*)user_ptr;
    node->next          = tl_cache.heads[cls];
    tl_cache.heads[cls] = node;
    tl_cache.counts[cls]++;

    stats_on_free(user_size);

    int max = cls < CML_SMALL_CLASSES ? CML_MAX_LOCAL_CACHE_SMALL : CML_MAX_LOCAL_CACHE;
    if (tl_cache.counts[cls] > max)
        flush_local_to_central(cls, max / 2);
}

/**
 * Put a large block in the reuse cache or free it to the system; ignores a corrupt header.
 * @param ptr (void*)
 * @return (void)
 */
static void free_large(void* ptr) {
    AllocHeader* hdr = header_from_user(ptr);
    if (!hdr || hdr->magic != ALLOC_MAGIC)
        return;
    size_t sz  = hdr->size;
    hdr->magic = 0xdead;

    stats_on_free(sz);

    if (!large_cache_put(hdr, CML_HEADER_SIZE + sz + hdr->slack))
        system_free(hdr);
}

/**
 * Free a cml_malloc family allocation; NULL and pointers without a valid header are ignored.
 * @param ptr (void*)
 * @return (void)
 */
void cml_free(void* ptr) {
    if (!ptr)
        return;

    AllocHeader* hdr = header_from_user(ptr);
    if (!hdr || hdr->magic != ALLOC_MAGIC) {
        return;
    }

    int cls   = hdr->class_idx;
    size_t sz = hdr->size;

    if (cls == 0xffff || sz >= CML_LARGE_THRESHOLD) {
        free_large(ptr);
        return;
    }

    free_to_class(cls, ptr, sz);
}

/**
 * Duplicate a C string into a cml_malloc'd buffer the caller must cml_free; NULL in, NULL out.
 * @param s (const char*)
 * @return (char*)
 */
char* cml_strdup(const char* s) {
    if (!s)
        return NULL;
    size_t len = strlen(s) + 1;
    char* p    = (char*)cml_malloc(len);
    if (p)
        memcpy(p, s, len);
    return p;
}

/**
 * Allocate @p size bytes at a power-of-two alignment; release with cml_aligned_free.
 * @param size (size_t)
 * @param alignment (size_t)
 * @return (void*)
 */
void* cml_aligned_alloc(size_t size, size_t alignment) {
    if (alignment < CML_MIN_ALIGN)
        alignment = CML_MIN_ALIGN;
    if (alignment > ((size_t)1 << (sizeof(size_t) * 8 - 2)))
        return NULL;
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

    size_t header_and_pad = CML_HEADER_SIZE + alignment - 1;
    if (size > SIZE_MAX - header_and_pad)
        return NULL;
    void* raw = cml_malloc(size + header_and_pad);
    if (!raw)
        return NULL;

    uintptr_t addr    = (uintptr_t)raw + CML_HEADER_SIZE;
    uintptr_t aligned = (addr + alignment - 1) & ~(alignment - 1);

    ptrdiff_t delta                                     = (ptrdiff_t)(aligned - (uintptr_t)raw);
    *((ptrdiff_t*)((char*)aligned - sizeof(ptrdiff_t))) = delta;

    return (void*)aligned;
}

/**
 * Free memory from cml_aligned_alloc by recovering the real block via the stored offset.
 * @param ptr (void*)
 * @return (void)
 */
void cml_aligned_free(void* ptr) {
    if (!ptr)
        return;
    ptrdiff_t delta = *((ptrdiff_t*)((char*)ptr - sizeof(ptrdiff_t)));
    void* real_user = (char*)ptr - delta;
    cml_free(real_user);
}

/**
 * Return all blocks cached by the calling thread to the central lists; call before thread exit.
 * @return (void)
 */
void cml_allocator_flush_thread_cache(void) {
    if (!tl_cache.initialized)
        return;
    for (size_t c = 0; c < NUM_SIZE_CLASSES; ++c) {
        if (tl_cache.counts[c] > 0) {
            flush_local_to_central(c, 0);
        }
    }
}

#endif

/**
 * Snapshot the best-effort allocator counters into any non-NULL out params (racy, not exact).
 * @param bytes_allocated (size_t*)
 * @param peak_bytes (size_t*)
 * @param alloc_count (size_t*)
 * @return (void)
 */
void cml_allocator_get_stats(size_t* bytes_allocated, size_t* peak_bytes, size_t* alloc_count) {
    stats_flush();
    if (bytes_allocated)
        *bytes_allocated = atomic_load_explicit(&g_total_allocated_bytes, memory_order_relaxed);
    if (peak_bytes)
        *peak_bytes = atomic_load_explicit(&g_peak_allocated_bytes, memory_order_relaxed);
    if (alloc_count)
        *alloc_count = atomic_load_explicit(&g_alloc_count, memory_order_relaxed);
}

/**
 * Arm fault injection: the nth subsequent cml_malloc returns NULL, then it disarms itself.
 * @param n (int)
 * @return (void)
 */
void cml_malloc_fault_after(int n) {
    atomic_store_explicit(&g_fault_countdown, (long)n, memory_order_relaxed);
    atomic_store_explicit(&g_alloc_index, 0, memory_order_relaxed);
    atomic_store_explicit(&g_fault_tracking, true, memory_order_relaxed);
}

/**
 * Disarm allocation fault injection so every allocation succeeds again.
 * @return (void)
 */
void cml_malloc_fault_reset(void) {
    atomic_store_explicit(&g_fault_countdown, -1L, memory_order_relaxed);
    atomic_store_explicit(&g_fault_tracking, true, memory_order_relaxed);
}

/**
 * Allocations counted since fault injection was last armed, or first reset.
 * @return (long)
 */
long cml_malloc_alloc_index(void) {
    return atomic_load_explicit(&g_alloc_index, memory_order_relaxed);
}
