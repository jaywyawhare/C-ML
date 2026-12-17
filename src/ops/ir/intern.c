#include "ops/ir/intern.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include <stdlib.h>
#include <string.h>

#define INTERN_INITIAL_CAPACITY 64
#define INTERN_LOAD_FACTOR_NUM 3
#define INTERN_LOAD_FACTOR_DEN 4

#define FNV_OFFSET_BASIS CML_FNV_OFFSET_BASIS

/**
 * Fold @p len bytes into an FNV-1a hash.
 * @param h (uint64_t)
 * @param data (const void*)
 * @param len (size_t)
 * @return (uint64_t)
 */
uint64_t cml_fnv1a_bytes(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= CML_FNV_PRIME;
    }
    return h;
}

/**
 * Structural graph hash shared by every graph-keyed cache: each node's op, arity, output dtype and
 * shape, serialized params where the op has them, and its wiring (distance to each producer node,
 * or the leaf's dtype and shape).
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_hash(CMLGraph_t ir) {
    if (!ir || !ir->head)
        return 0;

    uint64_t hash = CML_FNV_OFFSET_BASIS;
    unsigned char pbuf[512];
    for (struct IRNode* node = ir->head; node; node = node->next) {
        int head[3] = {(int)node->type, node->num_inputs, (int)node->output_dtype};
        hash        = cml_fnv1a_bytes(hash, head, sizeof(head));
        if (node->output_shape && node->output_ndim > 0)
            hash =
                cml_fnv1a_bytes(hash, node->output_shape, sizeof(int) * (size_t)node->output_ndim);
        size_t plen = cml_node_params_serialize(node->type, node->params, pbuf, sizeof(pbuf));
        if (plen)
            hash = cml_fnv1a_bytes(hash, pbuf, plen);
        for (int i = 0; i < node->num_inputs; i++) {
            struct IRNode* src = node->input_nodes ? node->input_nodes[i] : NULL;
            Tensor* in         = node->inputs ? node->inputs[i] : NULL;
            uint64_t dist      = src ? node->id - src->id : 0;
            hash               = cml_fnv1a_bytes(hash, &dist, sizeof(dist));
            if (!src && in) {
                int leaf[2] = {(int)in->dtype, in->ndim};
                hash        = cml_fnv1a_bytes(hash, leaf, sizeof(leaf));
                hash        = cml_fnv1a_bytes(hash, in->shape, sizeof(int) * (size_t)in->ndim);
            }
        }
    }
    return hash;
}

/**
 * Collect up to @p max node output data pointers into @p ptrs; returns the count.
 * @param ir (CMLGraph_t)
 * @param ptrs (void**)
 * @param max (int)
 * @return (int)
 */
int cml_ir_output_slots(CMLGraph_t ir, void** ptrs, int max) {
    int n = 0;
    for (struct IRNode* node = ir ? ir->head : NULL; node && n < max; node = node->next)
        ptrs[n++] = (node->output && node->output->data) ? node->output->data : NULL;
    return n;
}

/**
 * Fold a uint64 into an FNV-1a hash.
 * @param h (uint64_t)
 * @param v (uint64_t)
 * @return (uint64_t)
 */
static uint64_t fnv1a_u64(uint64_t h, uint64_t v) { return cml_fnv1a_bytes(h, &v, sizeof(v)); }

/**
 * Fold an int into an FNV-1a hash.
 * @param h (uint64_t)
 * @param v (int)
 * @return (uint64_t)
 */
static uint64_t fnv1a_i32(uint64_t h, int v) { return cml_fnv1a_bytes(h, &v, sizeof(v)); }

/**
 * Hash a node's op/dtype/input hashes (+optional arg bytes) for hash-consing.
 * @param op_type (int)
 * @param dtype (int)
 * @param inputs (struct IRNode**)
 * @param num_inputs (int)
 * @param arg_bytes (const void*)
 * @param arg_len (size_t)
 * @return (uint64_t)
 */
uint64_t cml_intern_hash_node(int op_type, int dtype, struct IRNode** inputs, int num_inputs,
                              const void* arg_bytes, size_t arg_len) {
    uint64_t h = FNV_OFFSET_BASIS;
    h          = fnv1a_i32(h, op_type);
    h          = fnv1a_i32(h, dtype);
    h          = fnv1a_i32(h, num_inputs);
    for (int i = 0; i < num_inputs; i++) {
        uint64_t input_hash = inputs[i] ? inputs[i]->hash : 0;
        h                   = fnv1a_u64(h, input_hash);
    }
    if (arg_bytes && arg_len > 0)
        h = cml_fnv1a_bytes(h, arg_bytes, arg_len);
    return h;
}

#include "tensor/tensor.h"
#include "alloc/cml_allocator.h"

/**
 * Serialize a parameterized op's meaningful params into out for interning;
 * returns bytes written, or 0 if the op is not covered (caller then skips CSE).
 * @param op_type int - UOpType
 * @param params const void*
 * @param out unsigned char*
 * @param cap size_t
 * @return size_t - bytes written, 0 if not coverable
 */
size_t cml_node_params_serialize(int op_type, const void* params, unsigned char* out, size_t cap) {
    if (!params || !out)
        return 0;
    size_t n = 0;
#define CAS_PUT(ptr, len)                                                                          \
    do {                                                                                           \
        if (n + (size_t)(len) > cap)                                                               \
            return 0;                                                                              \
        memcpy(out + n, (ptr), (size_t)(len));                                                     \
        n += (size_t)(len);                                                                        \
    } while (0)
    switch (op_type) {
    case UOP_RESHAPE:
    case UOP_EXPAND: {
        const ShapeParams* p = (const ShapeParams*)params;
        int nd               = p->new_ndim;
        CAS_PUT(&nd, sizeof(int));
        if (nd <= 0 || nd > 64)
            return 0;
        if (!p->new_shape)
            return 0;
        CAS_PUT(p->new_shape, sizeof(int) * (size_t)nd);
        return n;
    }
    case UOP_PERMUTE: {
        const PermuteParams* p = (const PermuteParams*)params;
        int nd                 = p->num_dims;
        CAS_PUT(&nd, sizeof(int));
        if (nd <= 0 || nd > 64 || !p->perm)
            return 0;
        CAS_PUT(p->perm, sizeof(int) * (size_t)nd);
        return n;
    }
    case UOP_FLIP: {
        const FlipParams* p = (const FlipParams*)params;
        CAS_PUT(&p->dim, sizeof(int));
        return n;
    }
    case UOP_SHRINK: {
        const ShrinkParams* p = (const ShrinkParams*)params;
        int nd                = p->num_dims;
        CAS_PUT(&nd, sizeof(int));
        if (nd <= 0 || nd > 64 || !p->starts || !p->ends)
            return 0;
        CAS_PUT(p->starts, sizeof(int) * (size_t)nd);
        CAS_PUT(p->ends, sizeof(int) * (size_t)nd);
        return n;
    }
    case UOP_SUM:
    case UOP_MEAN:
    case UOP_MAX_REDUCE:
    case UOP_MIN_REDUCE:
    case UOP_PROD: {
        const ReduceParams* p = (const ReduceParams*)params;
        unsigned char kd      = p->keepdim ? 1 : 0;
        int nd                = p->num_dims;
        CAS_PUT(&kd, 1);
        CAS_PUT(&nd, sizeof(int));
        if (p->dims && nd > 0 && nd <= 64)
            CAS_PUT(p->dims, sizeof(int) * (size_t)nd);
        else if (nd > 0)
            return 0;
        return n;
    }
    default:
        return 0;
    }
#undef CAS_PUT
}

/**
 * Like cml_intern_hash_node but distinguishes leaf tensors by pointer identity.
 * @param op_type (int)
 * @param dtype (int)
 * @param inputs (struct IRNode**)
 * @param raw_inputs (Tensor**)
 * @param num_inputs (int)
 * @param arg_bytes (const void*)
 * @param arg_len (size_t)
 * @return (uint64_t)
 */
uint64_t cml_intern_hash_node_ex(int op_type, int dtype, struct IRNode** inputs,
                                 Tensor** raw_inputs, int num_inputs, const void* arg_bytes,
                                 size_t arg_len) {
    uint64_t h = FNV_OFFSET_BASIS;
    h          = fnv1a_i32(h, op_type);
    h          = fnv1a_i32(h, dtype);
    h          = fnv1a_i32(h, num_inputs);
    for (int i = 0; i < num_inputs; i++) {
        if (inputs[i]) {
            h = fnv1a_u64(h, inputs[i]->hash);
        } else if (raw_inputs && raw_inputs[i]) {
            h = fnv1a_u64(h, (uint64_t)(uintptr_t)raw_inputs[i]);
        } else {
            h = fnv1a_u64(h, 0);
        }
    }
    if (arg_bytes && arg_len > 0)
        h = cml_fnv1a_bytes(h, arg_bytes, arg_len);
    return h;
}

/**
 * Structural equality of an interned node against a candidate key.
 * @param node (struct IRNode*)
 * @param hash (uint64_t)
 * @param op_type (int)
 * @param dtype (int)
 * @param inputs (struct IRNode**)
 * @param num_inputs (int)
 * @param arg_bytes (const void*)
 * @param arg_len (size_t)
 * @return (int)
 */
static int entries_match(struct IRNode* node, uint64_t hash, int op_type, int dtype,
                         struct IRNode** inputs, int num_inputs, const void* arg_bytes,
                         size_t arg_len) {
    if (node->hash != hash)
        return 0;
    if ((int)node->type != op_type)
        return 0;
    if (node->num_inputs != num_inputs)
        return 0;

    for (int i = 0; i < num_inputs; i++) {
        struct IRNode* a = (node->inputs && node->inputs[i]) ? node->inputs[i]->ir_node : NULL;
        struct IRNode* b = inputs ? inputs[i] : NULL;
        if (a != b)
            return 0;
    }

    if (arg_len > 0 && arg_bytes) {
        unsigned char tmp[512];
        size_t tn = cml_node_params_serialize(op_type, node->params, tmp, sizeof(tmp));
        if (tn != arg_len || memcmp(tmp, arg_bytes, arg_len) != 0)
            return 0;
    }

    (void)dtype;
    return 1;
}

/**
 * entries_match variant that also compares leaf tensor identity.
 * @param node (struct IRNode*)
 * @param hash (uint64_t)
 * @param op_type (int)
 * @param dtype (int)
 * @param inputs (struct IRNode**)
 * @param raw_inputs (Tensor**)
 * @param num_inputs (int)
 * @param arg_bytes (const void*)
 * @param arg_len (size_t)
 * @return (int)
 */
static int entries_match_ex(struct IRNode* node, uint64_t hash, int op_type, int dtype,
                            struct IRNode** inputs, Tensor** raw_inputs, int num_inputs,
                            const void* arg_bytes, size_t arg_len) {
    if (node->hash != hash)
        return 0;
    if ((int)node->type != op_type)
        return 0;
    if (node->num_inputs != num_inputs)
        return 0;

    for (int i = 0; i < num_inputs; i++) {
        struct IRNode* a = (node->inputs && node->inputs[i]) ? node->inputs[i]->ir_node : NULL;
        struct IRNode* b = inputs ? inputs[i] : NULL;
        if (a != b)
            return 0;
        if (!a && !b) {
            Tensor* ta = (node->inputs && node->inputs[i]) ? node->inputs[i] : NULL;
            Tensor* tb = (raw_inputs) ? raw_inputs[i] : NULL;
            if (ta != tb)
                return 0;
        }
    }

    if (arg_len > 0 && arg_bytes) {
        unsigned char tmp[512];
        size_t tn = cml_node_params_serialize(op_type, node->params, tmp, sizeof(tmp));
        if (tn != arg_len || memcmp(tmp, arg_bytes, arg_len) != 0)
            return 0;
    }

    (void)dtype;
    return 1;
}

/**
 * Allocate an empty open-addressed interning table.
 * @return (CMLInternTable*)
 */
CMLInternTable* cml_intern_table_create(void) {
    CMLInternTable* table = cml_calloc(1, sizeof(CMLInternTable));
    if (!table)
        return NULL;

    table->capacity = INTERN_INITIAL_CAPACITY;
    table->entries  = cml_calloc(table->capacity, sizeof(CMLInternEntry));
    if (!table->entries) {
        cml_free(table);
        return NULL;
    }
    table->count = 0;
    return table;
}

/**
 * Free an interning table (the nodes it references are owned elsewhere).
 * @param table (CMLInternTable*)
 * @return (void)
 */
void cml_intern_table_free(CMLInternTable* table) {
    if (!table)
        return;
    cml_free(table->entries);
    cml_free(table);
}

/**
 * Initial probe slot for @p hash (capacity is a power of two).
 * @param hash (uint64_t)
 * @param capacity (size_t)
 * @return (size_t)
 */
static size_t probe_index(uint64_t hash, size_t capacity) {
    return (size_t)(hash & (uint64_t)(capacity - 1));
}

/**
 * Double the table capacity and rehash existing entries.
 * @param table (CMLInternTable*)
 * @return (int)
 */
static int intern_resize(CMLInternTable* table) {
    size_t new_cap              = table->capacity * 2;
    CMLInternEntry* new_entries = cml_calloc(new_cap, sizeof(CMLInternEntry));
    if (!new_entries)
        return -1;

    for (size_t i = 0; i < table->capacity; i++) {
        if (!table->entries[i].node)
            continue;
        size_t idx = probe_index(table->entries[i].hash, new_cap);
        while (new_entries[idx].node)
            idx = (idx + 1) & (new_cap - 1);
        new_entries[idx] = table->entries[i];
    }

    cml_free(table->entries);
    table->entries  = new_entries;
    table->capacity = new_cap;
    return 0;
}

/** Find an interned node matching the key by linear probing, or NULL. */
struct IRNode* cml_intern_lookup(CMLInternTable* table, uint64_t hash, int op_type, int dtype,
                                 struct IRNode** inputs, int num_inputs, const void* arg_bytes,
                                 size_t arg_len) {
    if (!table || table->count == 0)
        return NULL;

    size_t idx = probe_index(hash, table->capacity);
    for (size_t probes = 0; probes < table->capacity; probes++) {
        CMLInternEntry* e = &table->entries[idx];
        if (!e->node)
            return NULL;
        if (e->hash == hash &&
            entries_match(e->node, hash, op_type, dtype, inputs, num_inputs, arg_bytes, arg_len))
            return e->node;
        idx = (idx + 1) & (table->capacity - 1);
    }
    return NULL;
}

/** Find an interned node matching the key including leaf identity, or NULL. */
struct IRNode* cml_intern_lookup_ex(CMLInternTable* table, uint64_t hash, int op_type, int dtype,
                                    struct IRNode** inputs, Tensor** raw_inputs, int num_inputs,
                                    const void* arg_bytes, size_t arg_len) {
    if (!table || table->count == 0)
        return NULL;

    size_t idx = probe_index(hash, table->capacity);
    for (size_t probes = 0; probes < table->capacity; probes++) {
        CMLInternEntry* e = &table->entries[idx];
        if (!e->node)
            return NULL;
        if (e->hash == hash && entries_match_ex(e->node, hash, op_type, dtype, inputs, raw_inputs,
                                                num_inputs, arg_bytes, arg_len))
            return e->node;
        idx = (idx + 1) & (table->capacity - 1);
    }
    return NULL;
}

/**
 * Insert @p node, resizing when the load factor is exceeded.
 * @param table (CMLInternTable*)
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_intern_insert(CMLInternTable* table, struct IRNode* node) {
    if (!table || !node)
        return -1;

    if (table->count * INTERN_LOAD_FACTOR_DEN >= table->capacity * INTERN_LOAD_FACTOR_NUM) {
        if (intern_resize(table) != 0)
            return -1;
    }

    uint64_t hash = node->hash;
    size_t idx    = probe_index(hash, table->capacity);
    while (table->entries[idx].node)
        idx = (idx + 1) & (table->capacity - 1);

    table->entries[idx].node = node;
    table->entries[idx].hash = hash;
    table->count++;
    return 0;
}

/**
 * Remove @p node, back-shifting displaced entries to keep probe chains intact.
 * @param table (CMLInternTable*)
 * @param node (struct IRNode*)
 * @return (void)
 */
void cml_intern_remove(CMLInternTable* table, struct IRNode* node) {
    if (!table || !node || table->count == 0)
        return;

    uint64_t hash = node->hash;
    size_t idx    = probe_index(hash, table->capacity);

    for (size_t probes = 0; probes < table->capacity; probes++) {
        CMLInternEntry* e = &table->entries[idx];
        if (!e->node)
            return;
        if (e->node == node) {
            e->node = NULL;
            e->hash = 0;
            table->count--;

            size_t next = (idx + 1) & (table->capacity - 1);
            while (table->entries[next].node) {
                CMLInternEntry displaced  = table->entries[next];
                table->entries[next].node = NULL;
                table->entries[next].hash = 0;
                table->count--;

                size_t target = probe_index(displaced.hash, table->capacity);
                while (table->entries[target].node)
                    target = (target + 1) & (table->capacity - 1);
                table->entries[target] = displaced;
                table->count++;

                next = (next + 1) & (table->capacity - 1);
            }
            return;
        }
        idx = (idx + 1) & (table->capacity - 1);
    }
}
