#include "core/cml_flags.h"
#include "ops/ir/tiny_jit.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "tensor/tensor.h"
#include "core/logging.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Derive a shape signature from the graph head's output shape for cache keying.
 * @param ir (CMLGraph_t)
 * @param sig (int*)
 * @param sig_len (int*)
 * @param max_len (int)
 * @return (void)
 */
static void compute_shape_sig(CMLGraph_t ir, int* sig, int* sig_len, int max_len) {
    *sig_len            = 0;
    struct IRNode* node = ir->head;
    if (node && node->output_shape && node->output_ndim > 0) {
        int n = node->output_ndim;
        if (n > max_len)
            n = max_len;
        memcpy(sig, node->output_shape, sizeof(int) * (size_t)n);
        *sig_len = n;
    }
}

/**
 * True if a cache entry's stored shape signature matches the given one.
 * @param entry (const CMLJitEntry*)
 * @param sig (const int*)
 * @param sig_len (int)
 * @return (bool)
 */
static bool shape_matches(const CMLJitEntry* entry, const int* sig, int sig_len) {
    if (entry->shape_len != sig_len)
        return false;
    return memcmp(entry->shape_sig, sig, sizeof(int) * (size_t)sig_len) == 0;
}

/**
 * Allocate an empty JIT trace cache.
 * @return (CMLTinyJit*)
 */
CMLTinyJit* cml_tinyjit_create(void) {
    CMLTinyJit* jit = (CMLTinyJit*)cml_calloc(1, sizeof(CMLTinyJit));
    return jit;
}

/**
 * Free the JIT and every cached trace it holds.
 * @param jit (CMLTinyJit*)
 * @return (void)
 */
void cml_tinyjit_free(CMLTinyJit* jit) {
    if (!jit)
        return;
    cml_free(jit);
}

/**
 * Execute the live graph's op nodes by a plain head->next walk of the per-node CPU kernels; leaves
 * that already hold data keep it, since the user may have updated it.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int cml_tinyjit_plain_walk(CMLGraph_t ir) {
    for (struct IRNode* node = ir->head; node; node = node->next) {
        if (!node->output || (node->num_inputs <= 0 && node->output->data))
            continue;
        if (cpu_execute_node(node) != 0)
            return -1;
    }
    return 0;
}

/**
 * Recompute the graph into scratch buffers and check the results are bit-identical to the live
 * outputs.
 * @param ir (CMLGraph_t)
 * @return (bool)
 */
static bool cml_tinyjit_verify(CMLGraph_t ir) {
    int n = 0;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next)
        n++;
    if (n == 0)
        return false;

    typedef struct {
        Tensor* out;
        void* real;
        struct CMLTensorStorage* storage;
        bool owns;
        bool cache;
        size_t bytes;
    } Saved;
    Saved* sv = (Saved*)cml_calloc((size_t)n, sizeof(Saved));
    if (!sv)
        return false;

    bool fatal = false;
    int idx    = 0;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next, idx++) {
        Tensor* o   = nd->output;
        sv[idx].out = o;
        if (!o || !o->data || o->numel == 0 || nd->num_inputs <= 0)
            continue;
        size_t bytes  = o->numel * cml_dtype_size(o->dtype);
        void* scratch = cml_buffer_cache_alloc(bytes);
        if (!scratch) {
            fatal = true;
            break;
        }
        sv[idx].real         = o->data;
        sv[idx].owns         = o->owns_data;
        sv[idx].cache        = o->from_buffer_cache;
        sv[idx].bytes        = bytes;
        sv[idx].storage      = o->storage;
        o->storage           = NULL;
        o->data              = scratch;
        o->owns_data         = true;
        o->from_buffer_cache = true;
    }

    bool verified = false;
    if (!fatal && cml_tinyjit_plain_walk(ir) == 0) {
        verified = true;
        idx      = 0;
        for (struct IRNode* nd = ir->head; nd; nd = nd->next, idx++) {
            if (!sv[idx].real)
                continue;
            Tensor* o = sv[idx].out;
            if (!o->data || memcmp(o->data, sv[idx].real, sv[idx].bytes) != 0) {
                verified = false;
                break;
            }
        }
    }

    idx = 0;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next, idx++) {
        if (!sv[idx].real)
            continue;
        Tensor* o = sv[idx].out;
        if (o->data != sv[idx].real)
            tensor_release_data(o);
        o->storage           = sv[idx].storage;
        o->data              = sv[idx].real;
        o->owns_data         = sv[idx].owns;
        o->from_buffer_cache = sv[idx].cache;
    }
    cml_free(sv);
    return verified;
}

/**
 * Linear-probe the cache for an entry matching both graph hash and shape.
 * @param jit (CMLTinyJit*)
 * @param hash (uint64_t)
 * @param sig (const int*)
 * @param sig_len (int)
 * @return (CMLJitEntry*)
 */
static CMLJitEntry* cml_tinyjit_find(CMLTinyJit* jit, uint64_t hash, const int* sig, int sig_len) {
    uint64_t idx = hash % CML_JIT_CACHE_SIZE;
    for (int probe = 0; probe < CML_JIT_CACHE_SIZE; probe++) {
        CMLJitEntry* e = &jit->entries[(idx + (uint64_t)probe) % CML_JIT_CACHE_SIZE];
        if (!e->occupied)
            return NULL;
        if (e->graph_hash == hash && shape_matches(e, sig, sig_len))
            return e;
    }
    return NULL;
}

/**
 * Claim the first free slot for (hash, shape), returning the new entry or NULL if full.
 * @param jit (CMLTinyJit*)
 * @param hash (uint64_t)
 * @param sig (const int*)
 * @param sig_len (int)
 * @return (CMLJitEntry*)
 */
static CMLJitEntry* cml_tinyjit_insert(CMLTinyJit* jit, uint64_t hash, const int* sig,
                                       int sig_len) {
    if (jit->count >= CML_JIT_CACHE_SIZE)
        return NULL;
    uint64_t idx = hash % CML_JIT_CACHE_SIZE;
    for (int probe = 0; probe < CML_JIT_CACHE_SIZE; probe++) {
        CMLJitEntry* e = &jit->entries[(idx + (uint64_t)probe) % CML_JIT_CACHE_SIZE];
        if (!e->occupied) {
            e->graph_hash   = hash;
            e->shape_len    = sig_len;
            e->replay_state = 0;
            memcpy(e->shape_sig, sig, sizeof(int) * (size_t)sig_len);
            e->occupied = true;
            jit->count++;
            return e;
        }
    }
    return NULL;
}

/**
 * Execute a graph through the JIT: pin it and reset executed flags so every call recomputes from
 * current inputs, then replay a shape verified bit-exact by a plain node walk, otherwise execute
 * normally and verify the shape for later replay. Entries are never removed, so linear probing
 * needs no tombstones.
 * @param jit (CMLTinyJit*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_tinyjit_execute(CMLTinyJit* jit, CMLGraph_t ir) {
    if (!jit || !ir)
        return -1;
    cml_ir_clear_executed(ir);
    uint64_t hash = cml_ir_graph_hash(ir);
    int sig[32];
    int sig_len = 0;
    compute_shape_sig(ir, sig, &sig_len, 32);
    CMLJitEntry* e = cml_tinyjit_find(jit, hash, sig, sig_len);
    if (e && e->replay_state == 1) {
        if (cml_tinyjit_plain_walk(ir) == 0) {
            jit->hits++;
            return 0;
        }
        e->replay_state = 2;
        jit->invalidations++;
    }
    int rc = cml_ir_execute(ir);
    if (rc != 0)
        return rc;
    jit->misses++;
    uint64_t run_hash = cml_ir_graph_hash(ir);
    if (run_hash != hash) {
        hash = run_hash;
        compute_shape_sig(ir, sig, &sig_len, 32);
        e = cml_tinyjit_find(jit, hash, sig, sig_len);
    }
    if (!e)
        e = cml_tinyjit_insert(jit, hash, sig, sig_len);
    if (e && e->replay_state == 0)
        e->replay_state = cml_tinyjit_verify(ir) ? 1 : 2;
    return 0;
}

/**
 * Report cumulative hit/miss/invalidation counts (any out pointer may be NULL).
 * @param jit (const CMLTinyJit*)
 * @param hits (size_t*)
 * @param misses (size_t*)
 * @param invalidations (size_t*)
 * @return (void)
 */
void cml_tinyjit_stats(const CMLTinyJit* jit, size_t* hits, size_t* misses, size_t* invalidations) {
    if (!jit)
        return;
    if (hits)
        *hits = jit->hits;
    if (misses)
        *misses = jit->misses;
    if (invalidations)
        *invalidations = jit->invalidations;
}
