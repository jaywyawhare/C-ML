#ifndef CML_OPS_IR_TINY_JIT_H
#define CML_OPS_IR_TINY_JIT_H

#include "ops/ir/ir.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_JIT_CACHE_SIZE 64

typedef struct {
    uint64_t graph_hash;

    int shape_sig[32];
    int shape_len;

    bool occupied;

    signed char replay_state;
} CMLJitEntry;

typedef struct {
    CMLJitEntry entries[CML_JIT_CACHE_SIZE];
    int count;

    size_t hits;
    size_t misses;
    size_t invalidations;
} CMLTinyJit;

CMLTinyJit* cml_tinyjit_create(void);
void cml_tinyjit_free(CMLTinyJit* jit);

/**
 * Execute a graph, replaying it by a plain node walk once its shape has been verified bit-exact.
 * @param jit (CMLTinyJit*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_tinyjit_execute(CMLTinyJit* jit, CMLGraph_t ir);

void cml_tinyjit_stats(const CMLTinyJit* jit, size_t* hits, size_t* misses, size_t* invalidations);

#ifdef __cplusplus
}
#endif

#endif
