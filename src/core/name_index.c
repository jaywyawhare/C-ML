#include "core/name_index.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/internal.h"
#include <string.h>

#define NAME_INDEX_MIN 16

/**
 * Slot holding the first entry called name, or the empty slot where it would go.
 * @param index (const CMLNameIndex*)
 * @param name_at (CMLNameAt)
 * @param owner (const void*)
 * @param name (const char*)
 * @return (int*)
 */
static int* name_slot(const CMLNameIndex* index, CMLNameAt name_at, const void* owner,
                      const char* name) {
    unsigned mask = (unsigned)index->capacity - 1;
    unsigned s    = (unsigned)cml_fnv1a_bytes(CML_FNV_OFFSET_BASIS, name, strlen(name)) & mask;
    while (index->slots[s] && strcmp(name_at(owner, index->slots[s] - 1), name) != 0)
        s = (s + 1) & mask;
    return &index->slots[s];
}

/**
 * First of count entries called name, or -1; scans the names when the index is not in sync.
 * @param index (const CMLNameIndex*)
 * @param name_at (CMLNameAt) - returns the name of entry i, NULL for an unnamed one
 * @param owner (const void*) - passed to name_at
 * @param count (int)
 * @param name (const char*)
 * @return (int)
 */
int cml_name_index_find(const CMLNameIndex* index, CMLNameAt name_at, const void* owner, int count,
                        const char* name) {
    if (index->slots && index->count == count)
        return *name_slot(index, name_at, owner, name) - 1;
    for (int i = 0; i < count; i++) {
        const char* at = name_at(owner, i);
        if (at && strcmp(at, name) == 0)
            return i;
    }
    return -1;
}

/**
 * Index entries appended since the last sync; short lists and failed allocations stay unindexed.
 * @param index (CMLNameIndex*)
 * @param name_at (CMLNameAt)
 * @param owner (const void*)
 * @param count (int)
 * @return (void)
 */
void cml_name_index_sync(CMLNameIndex* index, CMLNameAt name_at, const void* owner, int count) {
    if (count < index->count)
        cml_name_index_reset(index);
    if (count < NAME_INDEX_MIN || count == index->count)
        return;
    if (count > index->capacity / 2) {
        size_t capacity = NAME_INDEX_MIN * 4;
        while (capacity < (size_t)count * 4)
            capacity *= 2;
        cml_name_index_reset(index);
        if (capacity <= (size_t)1 << 30)
            index->slots = cml_calloc(capacity, sizeof(int));
        if (!index->slots)
            return;
        index->capacity = (int)capacity;
    }
    for (int i = index->count; i < count; i++) {
        const char* at = name_at(owner, i);
        int* slot      = at ? name_slot(index, name_at, owner, at) : NULL;
        if (slot && !*slot)
            *slot = i + 1;
    }
    index->count = count;
}

/**
 * Forget every indexed name; needed after entries are removed or renamed.
 * @param index (CMLNameIndex*)
 * @return (void)
 */
void cml_name_index_reset(CMLNameIndex* index) {
    cml_free(index->slots);
    *index = (CMLNameIndex){0};
}
