/**
 * Structured kernel IR: one description of a GPU kernel that each back end prints.
 *
 * A kernel is a flat instruction array in SSA form. Loops and ifs are matched bracket pairs, so
 * no back end has to recover control flow. Memory is addressed by buffer and element index. Every
 * op has one meaning, given below, and a back end that cannot honour it must fail.
 */
#ifndef CML_OPS_IR_KERNEL_IR_H
#define CML_OPS_IR_KERNEL_IR_H

#include "ops/uops.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_KIR_MAX_INSTS 128
#define CML_KIR_MAX_ARGS 8
#define CML_KIR_MATMUL_TILE 16 /* the matmul kernel runs in groups of this many squared threads */
#define CML_KIR_REDUCE_FOLD 16 /* inputs one thread of a reduction pass folds */

typedef enum {
    CML_KIR_NONE,
    CML_KIR_U32,
    CML_KIR_F32,
    CML_KIR_BOOL,
} CMLKirType;

typedef enum {
    CML_KIR_CONST_U32, /* imm.u */
    CML_KIR_CONST_F32, /* imm.f */
    CML_KIR_PARAM,     /* scalar parameter number imm.u */
    CML_KIR_GLOBAL_ID, /* thread position in the whole grid on axis imm.u (0 or 1) */
    CML_KIR_LOCAL_ID,  /* thread position within its group on axis imm.u (0 or 1) */
    CML_KIR_UADD,
    CML_KIR_UMUL,
    CML_KIR_ULT,
    CML_KIR_FADD,
    CML_KIR_FSUB,
    CML_KIR_FMUL,
    CML_KIR_FDIV,
    CML_KIR_FMA,      /* s0 * s1 + s2, rounded once */
    CML_KIR_FMOD,     /* C fmod with a finite divisor */
    CML_KIR_FLOORDIV, /* floor(s0 / s1) */
    CML_KIR_POW, /* C pow, except that a base of -1 or -inf may give NaN for exponents C defines */
    CML_KIR_FLT, /* every comparison with NaN is false, except FNE, which is true */
    CML_KIR_FLE,
    CML_KIR_FGT,
    CML_KIR_FGE,
    CML_KIR_FEQ,
    CML_KIR_FNE,
    CML_KIR_OR,
    CML_KIR_SELECT,       /* s0 ? s1 : s2 */
    CML_KIR_LOAD,         /* buffer imm.u at element s0 */
    CML_KIR_STORE,        /* buffer imm.u at element s0 = s1 */
    CML_KIR_SHARED_LOAD,  /* group memory at element s0 */
    CML_KIR_SHARED_STORE, /* group memory at element s0 = s1 */
    CML_KIR_BARRIER,      /* waits for the whole group; its group memory writes are then visible */
    CML_KIR_VAR,          /* mutable f32 initialised to s0 */
    CML_KIR_SET,          /* variable s0 = s1 */
    CML_KIR_LOOP,         /* counter from 0 while less than s0 */
    CML_KIR_ENDLOOP,      /* closes the innermost LOOP */
    CML_KIR_IF,
    CML_KIR_ENDIF,
    CML_KIR_OP_COUNT,
} CMLKirOp;

typedef struct {
    CMLKirOp op;
    CMLKirType type;
    int src[3];
    union {
        uint32_t u;
        float f;
    } imm;
} CMLKirInst;

typedef struct {
    CMLKirInst insts[CML_KIR_MAX_INSTS];
    int num_insts;
    const char* buffers[CML_KIR_MAX_ARGS];
    int num_buffers;
    const char* params[CML_KIR_MAX_ARGS];
    int num_params;
    int shared_size; /* f32 elements of memory each thread group shares */
    bool overflow;
} CMLKernelIR;

bool cml_kir_build_binary(CMLKernelIR* k, UOpType op);
void cml_kir_build_where(CMLKernelIR* k);
void cml_kir_build_fill(CMLKernelIR* k, float value);
void cml_kir_build_matmul(CMLKernelIR* k);
bool cml_kir_build_reduce(CMLKernelIR* k, UOpType op);

int cml_kir_num_srcs(CMLKirOp op);
const char* cml_kir_verify(const CMLKernelIR* k);

int cml_kir_print_ptx(const CMLKernelIR* k, const char* name, char* buf, size_t cap);
int cml_kir_print_msl(const CMLKernelIR* k, const char* name, char* buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
