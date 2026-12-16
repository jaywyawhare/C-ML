/**
 * Reference interpreter for the kernel IR: the meaning every back end is tested against.
 */
#ifndef CML_TEST_KIR_INTERP_H
#define CML_TEST_KIR_INTERP_H

#include "ops/ir/kernel_ir.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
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

/**
 * Run one thread; NULL on success, else the reason it stopped.
 * @param k (const CMLKernelIR*)
 * @param bufs (const KirBuffer*)
 * @param params (const uint32_t*)
 * @param gid (const uint32_t[2])
 * @param close (const int*)
 * @return (const char*)
 */
static const char* kir_run_thread(const CMLKernelIR* k, const KirBuffer* bufs,
                                  const uint32_t* params, const uint32_t gid[2], const int* close) {
    KirValue v[CML_KIR_MAX_INSTS];
    memset(v, 0, sizeof(v));
    for (int i = 0; i < k->num_insts; i++) {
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
            v[i].u = params[in->imm.u];
            break;
        case CML_KIR_GLOBAL_ID:
            v[i].u = gid[in->imm.u];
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
            if (a.u >= bufs[in->imm.u].numel)
                return "load out of range";
            v[i].f = bufs[in->imm.u].data[a.u];
            break;
        case CML_KIR_STORE:
            if (a.u >= bufs[in->imm.u].numel)
                return "store out of range";
            bufs[in->imm.u].data[a.u] = b.f;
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
    return NULL;
}

/**
 * Verify a kernel and run every thread of a grid; NULL on success, else the reason it failed.
 * @param k (const CMLKernelIR*)
 * @param bufs (const KirBuffer*)
 * @param params (const uint32_t*)
 * @param threads_x (uint32_t)
 * @param threads_y (uint32_t)
 * @return (const char*)
 */
static const char* kir_run(const CMLKernelIR* k, const KirBuffer* bufs, const uint32_t* params,
                           uint32_t threads_x, uint32_t threads_y) {
    const char* err = cml_kir_verify(k);
    int close[CML_KIR_MAX_INSTS], open[CML_KIR_MAX_INSTS], depth = 0;
    for (int i = 0; i < k->num_insts && !err; i++) {
        CMLKirOp op = k->insts[i].op;
        if (op == CML_KIR_LOOP || op == CML_KIR_IF)
            open[depth++] = i;
        if (op == CML_KIR_ENDLOOP || op == CML_KIR_ENDIF) {
            close[i]           = open[--depth];
            close[open[depth]] = i;
        }
    }
    for (uint32_t y = 0; y < threads_y; y++)
        for (uint32_t x = 0; x < threads_x && !err; x++)
            err = kir_run_thread(k, bufs, params, (const uint32_t[2]){x, y}, close);
    return err;
}

#endif
