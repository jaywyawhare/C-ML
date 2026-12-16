/**
 * Reference interpreter for the kernel IR: the meaning every back end is tested against.
 */
#ifndef CML_TEST_KIR_INTERP_H
#define CML_TEST_KIR_INTERP_H

#include "ops/ir/kernel_ir.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float* data;
    size_t numel;
} KirBuffer;

typedef union {
    uint32_t u;
    float f;
    bool b;
} KirValue;

typedef struct {
    KirValue v[CML_KIR_MAX_INSTS];
    int pc;
} KirThread;

typedef struct {
    const CMLKernelIR* k;
    const KirBuffer* bufs;
    const uint32_t* params;
    int close[CML_KIR_MAX_INSTS]; /* the matching bracket of each loop and if */
    float* shared;
    int* writer; /* thread that wrote each group memory element since the last barrier, or -1 */
    int* reader; /* likewise for reads, or -2 for several threads */
} KirGroup;

/**
 * Run one thread to its next barrier or the end; NULL on success, else the reason it stopped.
 * @param g (KirGroup*)
 * @param th (KirThread*)
 * @param id (int)
 * @param gid (const uint32_t[2])
 * @param lid (const uint32_t[2])
 * @return (const char*)
 */
static const char* kir_run_thread(KirGroup* g, KirThread* th, int id, const uint32_t gid[2],
                                  const uint32_t lid[2]) {
    const CMLKernelIR* k = g->k;
    const int* close     = g->close;
    KirValue* v          = th->v;
    for (int i = th->pc; i < k->num_insts; i++) {
        const CMLKirInst* in = &k->insts[i];
        KirValue a = v[in->src[0]], b = v[in->src[1]], c = v[in->src[2]];
        switch (in->op) {
        case CML_KIR_CONST_U32:
            v[i].u = in->imm.u;
            break;
        case CML_KIR_CONST_F32:
            v[i].f = in->imm.f;
            break;
        case CML_KIR_PARAM:
            v[i].u = g->params[in->imm.u];
            break;
        case CML_KIR_GLOBAL_ID:
            v[i].u = gid[in->imm.u];
            break;
        case CML_KIR_LOCAL_ID:
            v[i].u = lid[in->imm.u];
            break;
        case CML_KIR_BARRIER:
            th->pc = i + 1;
            return NULL;
        case CML_KIR_SHARED_LOAD:
            if (a.u >= (uint32_t)k->shared_size)
                return "group memory load out of range";
            if (g->writer[a.u] >= 0 && g->writer[a.u] != id)
                return "data race: read of another thread's write with no barrier between";
            g->reader[a.u] = g->reader[a.u] == -1 || g->reader[a.u] == id ? id : -2;
            v[i].f         = g->shared[a.u];
            break;
        case CML_KIR_SHARED_STORE:
            if (a.u >= (uint32_t)k->shared_size)
                return "group memory store out of range";
            if ((g->writer[a.u] >= 0 && g->writer[a.u] != id) ||
                (g->reader[a.u] != -1 && g->reader[a.u] != id))
                return "data race: write to an element another thread used with no barrier between";
            g->writer[a.u] = id;
            g->shared[a.u] = b.f;
            break;
        case CML_KIR_UADD:
            v[i].u = a.u + b.u;
            break;
        case CML_KIR_UMUL:
            v[i].u = a.u * b.u;
            break;
        case CML_KIR_ULT:
            v[i].b = a.u < b.u;
            break;
        case CML_KIR_FADD:
            v[i].f = a.f + b.f;
            break;
        case CML_KIR_FSUB:
            v[i].f = a.f - b.f;
            break;
        case CML_KIR_FMUL:
            v[i].f = a.f * b.f;
            break;
        case CML_KIR_FDIV:
            v[i].f = a.f / b.f;
            break;
        case CML_KIR_FMA:
            v[i].f = fmaf(a.f, b.f, c.f);
            break;
        case CML_KIR_FMOD:
            v[i].f = fmodf(a.f, b.f);
            break;
        case CML_KIR_FLOORDIV:
            v[i].f = floorf(a.f / b.f);
            break;
        case CML_KIR_POW:
            v[i].f = powf(a.f, b.f);
            break;
        case CML_KIR_FLT:
            v[i].b = a.f < b.f;
            break;
        case CML_KIR_FLE:
            v[i].b = a.f <= b.f;
            break;
        case CML_KIR_FGT:
            v[i].b = a.f > b.f;
            break;
        case CML_KIR_FGE:
            v[i].b = a.f >= b.f;
            break;
        case CML_KIR_FEQ:
            v[i].b = a.f == b.f;
            break;
        case CML_KIR_FNE:
            v[i].b = a.f != b.f;
            break;
        case CML_KIR_OR:
            v[i].b = a.b || b.b;
            break;
        case CML_KIR_SELECT:
            v[i].f = a.b ? b.f : c.f;
            break;
        case CML_KIR_LOAD:
            if (a.u >= g->bufs[in->imm.u].numel)
                return "load out of range";
            v[i].f = g->bufs[in->imm.u].data[a.u];
            break;
        case CML_KIR_STORE:
            if (a.u >= g->bufs[in->imm.u].numel)
                return "store out of range";
            g->bufs[in->imm.u].data[a.u] = b.f;
            break;
        case CML_KIR_VAR:
            v[i].f = a.f;
            break;
        case CML_KIR_SET:
            v[in->src[0]].f = b.f;
            break;
        case CML_KIR_LOOP:
            v[i].u = 0;
            if (a.u == 0)
                i = close[i];
            break;
        case CML_KIR_ENDLOOP: {
            int head = close[i];
            if (++v[head].u < v[k->insts[head].src[0]].u)
                i = head;
            break;
        }
        case CML_KIR_IF:
            if (!a.b)
                i = close[i];
            break;
        case CML_KIR_ENDIF:
            break;
        default:
            return "unknown op";
        }
    }
    th->pc = k->num_insts;
    return NULL;
}

/**
 * Verify a kernel and run it over a grid of groups; NULL on success, else the reason it failed.
 * Threads of a group run one after another between barriers, and unsynchronised use of group
 * memory by two threads is an error.
 * @param k (const CMLKernelIR*)
 * @param bufs (const KirBuffer*)
 * @param params (const uint32_t*)
 * @param grid (const uint32_t[2])
 * @param block (const uint32_t[2])
 * @return (const char*)
 */
static const char* kir_run(const CMLKernelIR* k, const KirBuffer* bufs, const uint32_t* params,
                           const uint32_t grid[2], const uint32_t block[2]) {
    const char* err = cml_kir_verify(k);
    if (err)
        return err;
    KirGroup g = {.k = k, .bufs = bufs, .params = params};
    int open[CML_KIR_MAX_INSTS], depth = 0;
    for (int i = 0; i < k->num_insts; i++) {
        CMLKirOp op = k->insts[i].op;
        if (op == CML_KIR_LOOP || op == CML_KIR_IF)
            open[depth++] = i;
        if (op == CML_KIR_ENDLOOP || op == CML_KIR_ENDIF) {
            g.close[i]           = open[--depth];
            g.close[open[depth]] = i;
        }
    }

    int threads   = (int)(block[0] * block[1]);
    size_t cells  = (size_t)k->shared_size + 1;
    KirThread* th = (KirThread*)malloc((size_t)threads * sizeof(*th));
    g.shared      = (float*)malloc(cells * sizeof(float));
    g.writer      = (int*)malloc(cells * sizeof(int));
    g.reader      = (int*)malloc(cells * sizeof(int));
    if (!th || !g.shared || !g.writer || !g.reader)
        err = "out of memory";
    for (uint32_t group = 0; group < grid[0] * grid[1] && !err; group++) {
        memset(th, 0, (size_t)threads * sizeof(*th));
        for (size_t c = 0; c < cells; c++)
            g.shared[c] = NAN;
        while (!err && th[0].pc < k->num_insts) {
            memset(g.writer, 0xff, cells * sizeof(int));
            memset(g.reader, 0xff, cells * sizeof(int));
            for (int t = 0; t < threads && !err; t++) {
                uint32_t lid[2] = {(uint32_t)t % block[0], (uint32_t)t / block[0]};
                uint32_t gid[2] = {group % grid[0] * block[0] + lid[0],
                                   group / grid[0] * block[1] + lid[1]};
                err             = kir_run_thread(&g, &th[t], t, gid, lid);
                if (!err && th[t].pc != th[0].pc)
                    err = "threads of a group stopped at different barriers";
            }
        }
    }
    free(th);
    free(g.shared);
    free(g.writer);
    free(g.reader);
    return err;
}

#endif
