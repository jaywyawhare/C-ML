#include "core/name_index.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/internal.h"
#include <stdint.h>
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

/**
 * Slot holding key, or the empty slot where it would go (capacity is a power of two).
 * @param slots (CMLPtrSlot*)
 * @param capacity (size_t)
 * @param key (const void*)
 * @return (CMLPtrSlot*)
 */
static CMLPtrSlot* ptr_slot(CMLPtrSlot* slots, size_t capacity, const void* key) {
    uint64_t h = (uint64_t)(uintptr_t)key * 0x9E3779B97F4A7C15ULL;
    size_t s   = (size_t)(h >> 32) & (capacity - 1);
    while (slots[s].key && slots[s].key != key)
        s = (s + 1) & (capacity - 1);
    return &slots[s];
}

/**
 * Value stored for key, or NULL if the key was never added.
 * @param index (const CMLPtrIndex*)
 * @param key (const void*)
 * @return (int*)
 */
int* cml_ptr_index_find(const CMLPtrIndex* index, const void* key) {
    if (!key || !index->capacity)
        return NULL;
    CMLPtrSlot* slot = ptr_slot(index->slots, index->capacity, key);
    return slot->key ? &slot->value : NULL;
}

/**
 * Add key with value unless it is NULL or already present; false when out of memory.
 * @param index (CMLPtrIndex*)
 * @param key (const void*)
 * @param value (int)
 * @return (bool)
 */
bool cml_ptr_index_add(CMLPtrIndex* index, const void* key, int value) {
    if (!key)
        return true;
    if ((index->count + 1) * 2 > index->capacity) {
        size_t capacity   = index->capacity ? index->capacity * 2 : 64;
        CMLPtrSlot* grown = cml_calloc(capacity, sizeof(CMLPtrSlot));
        if (!grown)
            return false;
        for (size_t i = 0; i < index->capacity; i++)
            if (index->slots[i].key)
                *ptr_slot(grown, capacity, index->slots[i].key) = index->slots[i];
        cml_free(index->slots);
        index->slots    = grown;
        index->capacity = capacity;
    }
    CMLPtrSlot* slot = ptr_slot(index->slots, index->capacity, key);
    if (!slot->key) {
        *slot = (CMLPtrSlot){key, value};
        index->count++;
    }
    return true;
}

/**
 * Forget every key and release the table.
 * @param index (CMLPtrIndex*)
 * @return (void)
 */
void cml_ptr_index_reset(CMLPtrIndex* index) {
    cml_free(index->slots);
    *index = (CMLPtrIndex){0};
}
