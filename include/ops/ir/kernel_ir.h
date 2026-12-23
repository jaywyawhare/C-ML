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
#define CML_KIR_MATMUL_TILE 16
#define CML_KIR_REDUCE_FOLD 16

typedef enum {
    CML_KIR_NONE,
    CML_KIR_U32,
    CML_KIR_F32,
    CML_KIR_BOOL,
} CMLKirType;

typedef enum {
    CML_KIR_CONST_U32,
    CML_KIR_CONST_F32,
    CML_KIR_PARAM,
    CML_KIR_GLOBAL_ID,
    CML_KIR_LOCAL_ID,
    CML_KIR_UADD,
    CML_KIR_UMUL,
    CML_KIR_ULT,
    CML_KIR_FADD,
    CML_KIR_FSUB,
    CML_KIR_FMUL,
    CML_KIR_FDIV,
    CML_KIR_FMA,
    CML_KIR_FMOD,
    CML_KIR_FLOORDIV,
    CML_KIR_POW,
    CML_KIR_FLT,
    CML_KIR_FLE,
    CML_KIR_FGT,
    CML_KIR_FGE,
    CML_KIR_FEQ,
    CML_KIR_FNE,
    CML_KIR_OR,
    CML_KIR_SELECT,
    CML_KIR_LOAD,
    CML_KIR_STORE,
    CML_KIR_SHARED_LOAD,
    CML_KIR_SHARED_STORE,
    CML_KIR_BARRIER,
    CML_KIR_VAR,
    CML_KIR_SET,
    CML_KIR_LOOP,
    CML_KIR_ENDLOOP,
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
    int shared_size;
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
