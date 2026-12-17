#ifndef CML_PTX_MODULE_CACHE_H
#define CML_PTX_MODULE_CACHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* (*CMLPTXCompileFn)(void* ctx, const char* ptx, const char* kernel_name);
typedef void (*CMLPTXReleaseFn)(void* ctx, void* kernel);

typedef struct CMLPTXCacheEntry {
    uint64_t hash;
    int device;
    char* ptx;
    char* kernel_name;
    void* kernel;
    uint64_t last_used;
} CMLPTXCacheEntry;

typedef struct CMLPTXModuleCache {
    CMLPTXCompileFn compile;
    CMLPTXReleaseFn release;
    void* ctx;
    CMLPTXCacheEntry* entries;
    size_t count;
    size_t capacity;
    size_t max_entries;
    uint64_t tick;
    size_t hits;
    size_t compiles;
} CMLPTXModuleCache;

void cml_ptx_cache_init(CMLPTXModuleCache* cache, CMLPTXCompileFn compile, CMLPTXReleaseFn release,
                        void* ctx, size_t max_entries);
void* cml_ptx_cache_get(CMLPTXModuleCache* cache, int device, const char* ptx,
                        const char* kernel_name);
void cml_ptx_cache_clear(CMLPTXModuleCache* cache);

#ifdef __cplusplus
}
#endif

#endif
