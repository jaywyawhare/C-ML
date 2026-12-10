#ifndef CML_OPS_IR_LINEARIZE_H
#define CML_OPS_IR_LINEARIZE_H

#include "ops/ir/schedule.h"
#include "ops/ir/ir.h"
#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_VIRTUAL_REGS 64

typedef enum {
    LINOP_LOAD,
    LINOP_COMPUTE,
    LINOP_STORE,
    LINOP_LOOP,
    LINOP_ENDLOOP,
    LINOP_BARRIER,
    LINOP_LOCAL_ALLOC,
    LINOP_LOCAL_LOAD,
    LINOP_LOCAL_STORE,
} LinearOpKind;

typedef struct {
    LinearOpKind kind;
    UOpType uop;
    int dest_reg;
    int src_regs[8];
    int num_srcs;
    Tensor* tensor;
    bool is_eliminated;

    int loop_axis;
    int loop_extent;
    int loop_stride;
    int vec_width;
    size_t local_size;
} LinearOp;

typedef struct LinearProgram {
    LinearOp* ops;
    int num_ops;
    int capacity;
    int next_vreg;

    int* loop_axes;
    int num_axes;
    int axes_capacity;

    bool has_local_memory;
    size_t local_mem_used;
    int group_dims[3];
} LinearProgram;

LinearProgram* linear_program_create(void);
void linear_program_free(LinearProgram* prog);
int linear_program_emit(LinearProgram* prog, LinearOp op);
int alloc_vreg(LinearProgram* prog);
const char* linop_name(LinearOpKind k);
void linear_program_print(const LinearProgram* prog);

LinearProgram* linearize_group(const CMLFusionGroup* g);
void cml_linearize_group_print(const CMLFusionGroup* g);
int cml_linearize_group_count(const CMLFusionGroup* g);

#ifdef __cplusplus
}
#endif

#endif
