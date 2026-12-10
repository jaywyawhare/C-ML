#include "core/cml_flags.h"
#include "ops/ir/tiny_jit.h"
#include "ops/ir/internal.h"
#include "ops/ir/trace.h"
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
    for (int i = 0; i < CML_JIT_CACHE_SIZE; i++) {
        if (jit->entries[i].occupied && jit->entries[i].trace) {
            cml_trace_free(jit->entries[i].trace);
        }
    }
    cml_free(jit);
}

static int cml_tinyjit_replay_enabled(void) { return cml_flag_enabled(CML_FLAG_TINYJIT_REPLAY); }

/**
 * Execute the live graph by a plain head->next walk of the per-node CPU kernels.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int cml_tinyjit_plain_walk(CMLGraph_t ir) {
    for (struct IRNode* node = ir->head; node; node = node->next) {
        if (!node->output)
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
        if (!o || !o->data || o->numel == 0)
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
        if (o->data && o->data != sv[idx].real) {
            if (o->from_buffer_cache)
                cml_buffer_cache_free(o->data, sv[idx].bytes);
            else if (o->owns_data)
                cml_free(o->data);
        }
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
            e->graph_hash      = hash;
            e->trace           = NULL;
            e->records_nothing = false;
            e->shape_len       = sig_len;
            e->replay_state    = 0;
            memcpy(e->shape_sig, sig, sizeof(int) * (size_t)sig_len);
            e->occupied = true;
            jit->count++;
            return e;
        }
    }
    return NULL;
}

/**
 * CPU replay path: replay a verified shape via plain walk, otherwise execute
 * normally and mark the entry replayable only after a bit-exact self-check.
 * @param jit (CMLTinyJit*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int cml_tinyjit_cpu_replay(CMLTinyJit* jit, CMLGraph_t ir) {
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
    }

    int rc = cml_ir_execute(ir);
    if (rc != 0)
        return rc;
    jit->misses++;

    if (!e)
        e = cml_tinyjit_insert(jit, hash, sig, sig_len);
    if (e && e->replay_state == 0)
        e->replay_state = cml_tinyjit_verify(ir) ? 1 : 2;
    return 0;
}

/**
 * Execute a graph through the JIT, replaying a cached trace on a hit or recording one on a miss.
 * @param jit (CMLTinyJit*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_tinyjit_execute(CMLTinyJit* jit, CMLGraph_t ir) {
    if (!jit || !ir)
        return -1;

    if (cml_tinyjit_replay_enabled())
        return cml_tinyjit_cpu_replay(jit, ir);

    uint64_t hash = cml_ir_graph_hash(ir);
    int sig[32];
    int sig_len = 0;
    compute_shape_sig(ir, sig, &sig_len, 32);

    uint64_t idx = hash % CML_JIT_CACHE_SIZE;
    for (int probe = 0; probe < CML_JIT_CACHE_SIZE; probe++) {
        uint64_t slot      = (idx + (uint64_t)probe) % CML_JIT_CACHE_SIZE;
        CMLJitEntry* entry = &jit->entries[slot];

        if (!entry->occupied)
            break;

        if (entry->graph_hash == hash) {
            if (!shape_matches(entry, sig, sig_len)) {
                LOG_DEBUG("TinyJit: shape mismatch for hash 0x%016llx, re-recording",
                          (unsigned long long)hash);
                cml_trace_free(entry->trace);
                entry->trace    = NULL;
                entry->occupied = false;
                jit->count--;
                jit->invalidations++;
                break;
            }

            if (entry->records_nothing)
                return cml_ir_execute(ir);

            if (entry->trace && entry->trace->is_complete && entry->trace->num_entries > 0) {
                void* tensor_ptrs[CML_TRACE_MAX_ENTRIES];
                int n = cml_ir_output_slots(ir, tensor_ptrs, CML_TRACE_MAX_ENTRIES);

                int rc = cml_trace_replay(entry->trace, tensor_ptrs, n);
                if (rc == 0) {
                    jit->hits++;
                    return 0;
                }
            }
            break;
        }
    }

    jit->misses++;

    CMLTrace* trace = cml_trace_create();
    if (!trace)
        return -2;

    cml_trace_begin(trace, hash);
    cml_trace_set_active(trace);

    int rc = cml_ir_execute(ir);

    cml_trace_set_active(NULL);

    if (rc != 0) {
        cml_trace_free(trace);
        return rc;
    }

    cml_trace_end(trace);

    trace->num_slots = cml_ir_output_slots(ir, trace->tensor_slots, CML_TRACE_MAX_ENTRIES);

    if (trace->num_entries == 0 || !trace->is_complete) {
        bool empty = (trace->num_entries == 0);
        cml_trace_free(trace);
        if (empty && jit->count < CML_JIT_CACHE_SIZE) {
            idx = hash % CML_JIT_CACHE_SIZE;
            for (int probe = 0; probe < CML_JIT_CACHE_SIZE; probe++) {
                uint64_t slot      = (idx + (uint64_t)probe) % CML_JIT_CACHE_SIZE;
                CMLJitEntry* entry = &jit->entries[slot];
                if (!entry->occupied) {
                    entry->graph_hash      = hash;
                    entry->trace           = NULL;
                    entry->records_nothing = true;
                    memcpy(entry->shape_sig, sig, sizeof(int) * (size_t)sig_len);
                    entry->shape_len = sig_len;
                    entry->occupied  = true;
                    jit->count++;
                    break;
                }
            }
        }
        return rc;
    }

    if (jit->count < CML_JIT_CACHE_SIZE) {
        idx = hash % CML_JIT_CACHE_SIZE;
        for (int probe = 0; probe < CML_JIT_CACHE_SIZE; probe++) {
            uint64_t slot      = (idx + (uint64_t)probe) % CML_JIT_CACHE_SIZE;
            CMLJitEntry* entry = &jit->entries[slot];

            if (!entry->occupied) {
                entry->graph_hash      = hash;
                entry->trace           = trace;
                entry->records_nothing = false;
                memcpy(entry->shape_sig, sig, sizeof(int) * (size_t)sig_len);
                entry->shape_len = sig_len;
                entry->occupied  = true;
                jit->count++;
                LOG_DEBUG("TinyJit: cached trace for hash 0x%016llx", (unsigned long long)hash);
                return 0;
            }
        }
    }

    cml_trace_free(trace);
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
