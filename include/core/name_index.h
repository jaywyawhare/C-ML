#ifndef CML_CORE_NAME_INDEX_H
#define CML_CORE_NAME_INDEX_H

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

#ifdef __cplusplus
}
#endif

#endif
