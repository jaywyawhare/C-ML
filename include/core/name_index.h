#ifndef CML_CORE_NAME_INDEX_H
#define CML_CORE_NAME_INDEX_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef const char* (*CMLNameAt)(const void* owner, int i);

typedef struct CMLNameIndex {
    int* slots;
    int capacity;
    int count;
} CMLNameIndex;

int cml_name_index_find(const CMLNameIndex* index, CMLNameAt name_at, const void* owner, int count,
                        const char* name);

void cml_name_index_sync(CMLNameIndex* index, CMLNameAt name_at, const void* owner, int count);

void cml_name_index_reset(CMLNameIndex* index);

typedef struct CMLPtrSlot {
    const void* key;
    int value;
} CMLPtrSlot;

typedef struct CMLPtrIndex {
    CMLPtrSlot* slots;
    size_t capacity;
    size_t count;
} CMLPtrIndex;

int* cml_ptr_index_find(const CMLPtrIndex* index, const void* key);

bool cml_ptr_index_add(CMLPtrIndex* index, const void* key, int value);

void cml_ptr_index_reset(CMLPtrIndex* index);

#ifdef __cplusplus
}
#endif

#endif
