/*
 * Schedule-level memory planner.
 * Performs liveness analysis on scheduled buffers and assigns them to
 * physical memory slots via greedy graph coloring, minimizing peak usage.
 */

#include "ops/ir/memory_planner.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

typedef struct {
    int index;
    size_t size;
} BufferEntry;

/* Byte alignment for each buffer slot's base offset. 256 covers 128-bit vector
 * loads on every backend and keeps unrelated slots off a shared cache line. */
#define CML_MEM_SLOT_ALIGN 256

/**
 * Round `v` up to the next multiple of `a` (a must be non-zero).
 * @param v (size_t)
 * @param a (size_t)
 * @return (size_t)
 */
static size_t mem_align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

/**
 * Order buffers by decreasing size (index tie-break) for greedy coloring.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int cmp_by_size_desc(const void* a, const void* b) {
    const BufferEntry* ea = (const BufferEntry*)a;
    const BufferEntry* eb = (const BufferEntry*)b;
    if (eb->size > ea->size)
        return 1;
    if (eb->size < ea->size)
        return -1;
    return ea->index - eb->index;
}

/**
 * True if two [first_use, last_use] lifetimes intersect (so the buffers cannot share a slot).
 * @param a_first (int)
 * @param a_last (int)
 * @param b_first (int)
 * @param b_last (int)
 * @return (int)
 */
static int lifetimes_overlap(int a_first, int a_last, int b_first, int b_last) {
    return !(a_last < b_first || b_last < a_first);
}

/**
 * Plan buffer placement: greedily color buffers (largest first) into reusable slots whose
 * lifetimes don't overlap, assign contiguous offsets, and compute total/peak/saved memory.
 * @param num_buffers (int)
 * @param sizes (size_t*)
 * @param first_use (int*)
 * @param last_use (int*)
 * @return (CMLMemoryPlan*)
 */
CMLMemoryPlan* cml_memory_plan_create(int num_buffers, size_t* sizes, int* first_use,
                                      int* last_use) {
    if (num_buffers <= 0 || !sizes || !first_use || !last_use)
        return NULL;

    CMLMemoryPlan* plan = cml_calloc(1, sizeof(CMLMemoryPlan));
    if (!plan)
        return NULL;

    plan->num_buffers      = num_buffers;
    plan->buffer_sizes     = cml_malloc((size_t)num_buffers * sizeof(size_t));
    plan->buffer_offsets   = cml_calloc((size_t)num_buffers, sizeof(size_t));
    plan->buffer_reuse_map = cml_malloc((size_t)num_buffers * sizeof(int));
    plan->buffer_first_use = cml_malloc((size_t)num_buffers * sizeof(int));
    plan->buffer_last_use  = cml_malloc((size_t)num_buffers * sizeof(int));

    if (!plan->buffer_sizes || !plan->buffer_offsets || !plan->buffer_reuse_map ||
        !plan->buffer_first_use || !plan->buffer_last_use) {
        cml_memory_plan_free(plan);
        return NULL;
    }

    memcpy(plan->buffer_sizes, sizes, (size_t)num_buffers * sizeof(size_t));
    memcpy(plan->buffer_first_use, first_use, (size_t)num_buffers * sizeof(int));
    memcpy(plan->buffer_last_use, last_use, (size_t)num_buffers * sizeof(int));

    for (int i = 0; i < num_buffers; i++)
        plan->buffer_reuse_map[i] = -1;

    size_t naive_total = 0;
    for (int i = 0; i < num_buffers; i++)
        naive_total += sizes[i];

    /* Sort buffers by decreasing size for greedy coloring */
    BufferEntry* sorted = cml_malloc((size_t)num_buffers * sizeof(BufferEntry));
    if (!sorted) {
        cml_memory_plan_free(plan);
        return NULL;
    }
    for (int i = 0; i < num_buffers; i++) {
        sorted[i].index = i;
        sorted[i].size  = sizes[i];
    }
    qsort(sorted, (size_t)num_buffers, sizeof(BufferEntry), cmp_by_size_desc);

    /*
     * Slots: each slot has a size (the largest buffer assigned to it) and
     * a list of assigned buffer indices for conflict checking.
     *
     * We cap at num_buffers slots (worst case: no reuse).
     */
    int num_slots      = 0;
    size_t* slot_sizes = cml_calloc((size_t)num_buffers, sizeof(size_t));
    int* slot_owner    = cml_malloc((size_t)num_buffers * sizeof(int));
    /* For each slot, track the merged lifetime [earliest first_use, latest last_use] */
    int* slot_first = cml_malloc((size_t)num_buffers * sizeof(int));
    int* slot_last  = cml_malloc((size_t)num_buffers * sizeof(int));
    /* Per-buffer slot assignment */
    int* buf_slot = cml_malloc((size_t)num_buffers * sizeof(int));

    if (!slot_sizes || !slot_owner || !slot_first || !slot_last || !buf_slot) {
        cml_free(sorted);
        cml_free(slot_sizes);
        cml_free(slot_owner);
        cml_free(slot_first);
        cml_free(slot_last);
        cml_free(buf_slot);
        cml_memory_plan_free(plan);
        return NULL;
    }

    /*
     * Track per-slot buffer lists so we can check conflicts against all
     * buffers in a slot, not just the merged interval. Merged intervals
     * are overly conservative when a slot hosts multiple non-overlapping
     * buffers with a gap between them.
     */
    int** slot_bufs  = cml_calloc((size_t)num_buffers, sizeof(int*));
    int* slot_nbuf   = cml_calloc((size_t)num_buffers, sizeof(int));
    int* slot_bufcap = cml_calloc((size_t)num_buffers, sizeof(int));

    if (!slot_bufs || !slot_nbuf || !slot_bufcap) {
        cml_free(sorted);
        cml_free(slot_sizes);
        cml_free(slot_owner);
        cml_free(slot_first);
        cml_free(slot_last);
        cml_free(buf_slot);
        cml_free(slot_bufs);
        cml_free(slot_nbuf);
        cml_free(slot_bufcap);
        cml_memory_plan_free(plan);
        return NULL;
    }

    for (int si = 0; si < num_buffers; si++) {
        int idx   = sorted[si].index;
        size_t sz = sizes[idx];
        int fu    = first_use[idx];
        int lu    = last_use[idx];

        int best_slot     = -1;
        size_t best_waste = (size_t)-1;

        for (int s = 0; s < num_slots; s++) {
            if (slot_sizes[s] < sz)
                continue;

            /* Check conflict against every buffer already in this slot */
            int conflict = 0;
            for (int bi = 0; bi < slot_nbuf[s]; bi++) {
                int other = slot_bufs[s][bi];
                if (lifetimes_overlap(fu, lu, first_use[other], last_use[other])) {
                    conflict = 1;
                    break;
                }
            }
            if (conflict)
                continue;

            size_t waste = slot_sizes[s] - sz;
            if (waste < best_waste) {
                best_waste = waste;
                best_slot  = s;
            }
        }

        if (best_slot >= 0) {
            buf_slot[idx]               = best_slot;
            plan->buffer_reuse_map[idx] = slot_owner[best_slot];

            /* Extend merged interval */
            if (fu < slot_first[best_slot])
                slot_first[best_slot] = fu;
            if (lu > slot_last[best_slot])
                slot_last[best_slot] = lu;

            /* Append to slot's buffer list */
            if (slot_nbuf[best_slot] >= slot_bufcap[best_slot]) {
                int nc   = slot_bufcap[best_slot] ? slot_bufcap[best_slot] * 2 : 4;
                int* tmp = cml_realloc(slot_bufs[best_slot], (size_t)nc * sizeof(int));
                if (tmp) {
                    slot_bufs[best_slot]   = tmp;
                    slot_bufcap[best_slot] = nc;
                }
            }
            slot_bufs[best_slot][slot_nbuf[best_slot]++] = idx;
        } else {
            int s         = num_slots++;
            slot_sizes[s] = sz;
            slot_owner[s] = idx;
            slot_first[s] = fu;
            slot_last[s]  = lu;
            buf_slot[idx] = s;

            slot_bufcap[s] = 4;
            slot_bufs[s]   = cml_malloc(4 * sizeof(int));
            slot_nbuf[s]   = 1;
            if (slot_bufs[s])
                slot_bufs[s][0] = idx;
        }
    }

    /* Compute offsets: pack slots contiguously, each slot start aligned so a
     * buffer's base is suitable for 128-bit/vector loads and two slots never
     * share a cache line (false sharing across unrelated buffers). */
    size_t offset = 0;
    for (int s = 0; s < num_slots; s++) {
        offset = mem_align_up(offset, CML_MEM_SLOT_ALIGN);
        for (int i = 0; i < num_buffers; i++) {
            if (buf_slot[i] == s)
                plan->buffer_offsets[i] = offset;
        }
        offset += slot_sizes[s];
    }

    plan->total_memory = offset;
    plan->saved_memory = (naive_total > offset) ? naive_total - offset : 0;

    /* Peak memory: max sum of alive buffer sizes at any schedule step */
    int min_step = first_use[0], max_step = last_use[0];
    for (int i = 1; i < num_buffers; i++) {
        if (first_use[i] < min_step)
            min_step = first_use[i];
        if (last_use[i] > max_step)
            max_step = last_use[i];
    }

    size_t peak = 0;
    for (int step = min_step; step <= max_step; step++) {
        size_t alive = 0;
        for (int i = 0; i < num_buffers; i++) {
            if (first_use[i] <= step && step <= last_use[i])
                alive += sizes[i];
        }
        if (alive > peak)
            peak = alive;
    }
    plan->peak_memory = peak;

    for (int s = 0; s < num_slots; s++)
        cml_free(slot_bufs[s]);
    cml_free(slot_bufs);
    cml_free(slot_nbuf);
    cml_free(slot_bufcap);
    cml_free(sorted);
    cml_free(slot_sizes);
    cml_free(slot_owner);
    cml_free(slot_first);
    cml_free(slot_last);
    cml_free(buf_slot);

    return plan;
}

/**
 * Free a memory plan and its per-buffer arrays.
 * @param plan (CMLMemoryPlan*)
 * @return (void)
 */
void cml_memory_plan_free(CMLMemoryPlan* plan) {
    if (!plan)
        return;
    cml_free(plan->buffer_sizes);
    cml_free(plan->buffer_offsets);
    cml_free(plan->buffer_reuse_map);
    cml_free(plan->buffer_first_use);
    cml_free(plan->buffer_last_use);
    cml_free(plan);
}

/**
 * Print the plan's totals and per-buffer sizes/offsets/lifetimes/reuse to stdout.
 * @param plan (const CMLMemoryPlan*)
 * @return (void)
 */
void cml_memory_plan_print(const CMLMemoryPlan* plan) {
    if (!plan) {
        printf("MemoryPlan: (null)\n");
        return;
    }

    printf("CML Memory Plan\n");
    printf("  Buffers:      %d\n", plan->num_buffers);
    printf("  Total alloc:  %zu bytes\n", plan->total_memory);
    printf("  Peak live:    %zu bytes\n", plan->peak_memory);
    printf("  Saved:        %zu bytes\n", plan->saved_memory);
    printf("\n");

    for (int i = 0; i < plan->num_buffers; i++) {
        printf("  buf[%d]: size=%-8zu  offset=%-8zu  life=[%d,%d]", i, plan->buffer_sizes[i],
               plan->buffer_offsets[i], plan->buffer_first_use[i], plan->buffer_last_use[i]);
        if (plan->buffer_reuse_map[i] >= 0)
            printf("  reuses=%d", plan->buffer_reuse_map[i]);
        printf("\n");
    }
    printf("\n");
}

/**
 * Serialize the plan as the viz memory graph: a rectangle per buffer plus a
 * per-timestep live-bytes curve whose maximum equals peak_memory. The caller
 * frees the returned JSON.
 * @param plan (const CMLMemoryPlan*)
 * @return (char*)
 */
char* cml_memory_plan_export_json(const CMLMemoryPlan* plan) {
    if (!plan)
        return NULL;

    int last_t = 0;
    for (int i = 0; i < plan->num_buffers; i++)
        if (plan->buffer_last_use[i] > last_t)
            last_t = plan->buffer_last_use[i];
    int nsteps = last_t + 1;

    /* Per-timestep live bytes, counting each physical slot once (a reused buffer
     * shares its owner's slot), so the curve's peak matches peak_memory. */
    size_t* live = (size_t*)cml_calloc((size_t)nsteps, sizeof(size_t));
    if (!live)
        return NULL;
    for (int t = 0; t < nsteps; t++) {
        for (int i = 0; i < plan->num_buffers; i++) {
            if (plan->buffer_reuse_map[i] >= 0)
                continue; /* counted under its slot owner */
            size_t end    = plan->buffer_offsets[i] + plan->buffer_sizes[i];
            int live_here = 0;
            for (int j = 0; j < plan->num_buffers; j++) {
                int owner = plan->buffer_reuse_map[j] >= 0 ? plan->buffer_reuse_map[j] : j;
                if (owner == i && plan->buffer_first_use[j] <= t && t <= plan->buffer_last_use[j]) {
                    live_here = 1;
                    break;
                }
            }
            if (live_here && end > live[t])
                live[t] = end;
        }
    }

    size_t cap = 256 + (size_t)plan->num_buffers * 160 + (size_t)nsteps * 24;
    char* out  = (char*)cml_malloc(cap);
    if (!out) {
        cml_free(live);
        return NULL;
    }
    int o = snprintf(out, cap,
                     "{\"peak_memory\":%zu,\"total_memory\":%zu,\"saved_memory\":%zu,\"buffers\":[",
                     plan->peak_memory, plan->total_memory, plan->saved_memory);
    for (int i = 0; i < plan->num_buffers; i++)
        o += snprintf(out + o, cap - (size_t)o,
                      "%s{\"id\":%d,\"size\":%zu,\"offset\":%zu,\"first_use\":%d,\"last_use\":%d,"
                      "\"reuses\":%d}",
                      i ? "," : "", i, plan->buffer_sizes[i], plan->buffer_offsets[i],
                      plan->buffer_first_use[i], plan->buffer_last_use[i],
                      plan->buffer_reuse_map[i]);
    o += snprintf(out + o, cap - (size_t)o, "],\"live_bytes\":[");
    for (int t = 0; t < nsteps; t++)
        o += snprintf(out + o, cap - (size_t)o, "%s%zu", t ? "," : "", live[t]);
    snprintf(out + o, cap - (size_t)o, "]}");
    cml_free(live);
    return out;
}
