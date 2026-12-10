#include "ops/ir/linearize.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

/**
 * True if the group marked this node's buffer as eliminated (fused away, no STORE).
 * @param g (const CMLFusionGroup*)
 * @param node_idx (int)
 * @return (bool)
 */
static bool is_eliminated(const CMLFusionGroup* g, int node_idx) {
    if (!g)
        return false;
    for (int i = 0; i < g->num_eliminated; i++) {
        if (g->eliminated_buffers[i] == node_idx)
            return true;
    }
    return false;
}

/**
 * Allocate an empty linear program with default op/axis capacity and 1x1x1 dims.
 * @return (LinearProgram*)
 */
LinearProgram* linear_program_create(void) {
    LinearProgram* prog = cml_calloc(1, sizeof(LinearProgram));
    if (!prog)
        return NULL;
    prog->capacity = 32;
    prog->ops      = cml_calloc((size_t)prog->capacity, sizeof(LinearOp));
    if (!prog->ops) {
        cml_free(prog);
        return NULL;
    }
    prog->next_vreg     = 0;
    prog->axes_capacity = 8;
    prog->loop_axes     = cml_calloc((size_t)prog->axes_capacity, sizeof(int));
    if (!prog->loop_axes) {
        cml_free(prog->ops);
        cml_free(prog);
        return NULL;
    }
    prog->group_dims[0] = 1;
    prog->group_dims[1] = 1;
    prog->group_dims[2] = 1;
    return prog;
}

/**
 * Free a linear program and its op and loop-axis arrays.
 * @param prog (LinearProgram*)
 * @return (void)
 */
void linear_program_free(LinearProgram* prog) {
    if (!prog)
        return;
    cml_free(prog->loop_axes);
    cml_free(prog->ops);
    cml_free(prog);
}

/**
 * Append an op to the program, growing the op array as needed.
 * @param prog (LinearProgram*)
 * @param op (LinearOp)
 * @return (int)
 */
int linear_program_emit(LinearProgram* prog, LinearOp op) {
    if (!prog)
        return -1;
    if (prog->num_ops >= prog->capacity) {
        int nc        = prog->capacity * 2;
        LinearOp* tmp = cml_realloc(prog->ops, (size_t)nc * sizeof(LinearOp));
        if (!tmp)
            return -1;
        prog->ops      = tmp;
        prog->capacity = nc;
    }
    prog->ops[prog->num_ops++] = op;
    return 0;
}

/**
 * Hand out the next virtual register id, or -1 if the register file is exhausted.
 * @param prog (LinearProgram*)
 * @return (int)
 */
int alloc_vreg(LinearProgram* prog) {
    if (!prog)
        return -1;
    if (prog->next_vreg >= MAX_VIRTUAL_REGS) {
        LOG_WARNING("Virtual register file exhausted (%d regs)", MAX_VIRTUAL_REGS);
        return -1;
    }
    return prog->next_vreg++;
}

/**
 * Lower a fusion group to a linear LOAD/COMPUTE/STORE program.
 * @param g (const CMLFusionGroup*)
 * @return (LinearProgram*)
 */
LinearProgram* linearize_group(const CMLFusionGroup* g) {
    if (!g || g->num_nodes == 0)
        return NULL;

    LinearProgram* prog = linear_program_create();
    if (!prog)
        return NULL;

    int* node_vreg = cml_calloc((size_t)g->num_nodes, sizeof(int));
    if (!node_vreg) {
        linear_program_free(prog);
        return NULL;
    }
    for (int i = 0; i < g->num_nodes; i++)
        node_vreg[i] = -1;

    Tensor* loaded_tensors[MAX_VIRTUAL_REGS];
    int loaded_vregs[MAX_VIRTUAL_REGS];
    int num_loaded = 0;
    bool failed    = false;

    for (int i = 0; i < g->num_nodes && !failed; i++) {
        struct IRNode* node = g->nodes[i];
        if (!node)
            continue;

        LinearOp compute_op;
        memset(&compute_op, 0, sizeof(compute_op));
        compute_op.kind     = LINOP_COMPUTE;
        compute_op.uop      = node->type;
        compute_op.num_srcs = 0;

        for (int j = 0; j < node->num_inputs && j < 8; j++) {
            Tensor* inp = (node->inputs) ? node->inputs[j] : NULL;
            if (!inp)
                continue;

            int src_reg = -1;

            for (int k = 0; k < i; k++) {
                if (g->nodes[k] && g->nodes[k]->output == inp) {
                    src_reg = node_vreg[k];
                    break;
                }
            }

            if (src_reg < 0) {
                for (int k = 0; k < num_loaded; k++) {
                    if (loaded_tensors[k] == inp) {
                        src_reg = loaded_vregs[k];
                        break;
                    }
                }
            }

            if (src_reg < 0) {
                src_reg = alloc_vreg(prog);
                if (src_reg < 0) {
                    failed = true;
                    break;
                }

                LinearOp load_op;
                memset(&load_op, 0, sizeof(load_op));
                load_op.kind     = LINOP_LOAD;
                load_op.dest_reg = src_reg;
                load_op.tensor   = inp;
                if (linear_program_emit(prog, load_op) != 0) {
                    failed = true;
                    break;
                }

                if (num_loaded < MAX_VIRTUAL_REGS) {
                    loaded_tensors[num_loaded] = inp;
                    loaded_vregs[num_loaded]   = src_reg;
                    num_loaded++;
                }
            }

            compute_op.src_regs[compute_op.num_srcs++] = src_reg;
        }

        if (failed)
            break;
        int dest = alloc_vreg(prog);
        if (dest < 0) {
            failed = true;
            break;
        }
        compute_op.dest_reg      = dest;
        compute_op.is_eliminated = is_eliminated(g, i);
        node_vreg[i]             = dest;

        if (linear_program_emit(prog, compute_op) != 0) {
            failed = true;
            break;
        }

        if (!compute_op.is_eliminated) {
            LinearOp store_op;
            memset(&store_op, 0, sizeof(store_op));
            store_op.kind     = LINOP_STORE;
            store_op.dest_reg = dest;
            store_op.tensor   = node->output;
            if (linear_program_emit(prog, store_op) != 0)
                failed = true;
        }
    }

    cml_free(node_vreg);
    if (failed) {
        linear_program_free(prog);
        return NULL;
    }
    return prog;
}

/**
 * Short mnemonic for a linear op kind, used when printing programs.
 * @param k (LinearOpKind)
 * @return (const char*)
 */
const char* linop_name(LinearOpKind k) {
    switch (k) {
    case LINOP_LOAD:
        return "LOAD";
    case LINOP_COMPUTE:
        return "COMPUTE";
    case LINOP_STORE:
        return "STORE";
    case LINOP_LOOP:
        return "LOOP";
    case LINOP_ENDLOOP:
        return "ENDLOOP";
    case LINOP_BARRIER:
        return "BARRIER";
    case LINOP_LOCAL_ALLOC:
        return "LOCAL_ALLOC";
    case LINOP_LOCAL_LOAD:
        return "LOCAL_LOAD";
    case LINOP_LOCAL_STORE:
        return "LOCAL_STORE";
    default:
        return "???";
    }
}

/**
 * Pretty-print each op with its destination register, sources, and loop info.
 * @param prog (const LinearProgram*)
 * @return (void)
 */
void linear_program_print(const LinearProgram* prog) {
    if (!prog) {
        printf("LinearProgram: (null)\n");
        return;
    }

    printf("Linear Program (%d ops, %d vregs)\n", prog->num_ops, prog->next_vreg);
    for (int i = 0; i < prog->num_ops; i++) {
        const LinearOp* op = &prog->ops[i];
        printf("  [%d] %-12s  dest=v%d", i, linop_name(op->kind), op->dest_reg);
        if (op->kind == LINOP_COMPUTE) {
            printf("  uop=%s  srcs=[", uop_type_to_string(op->uop));
            for (int j = 0; j < op->num_srcs; j++) {
                if (j > 0)
                    printf(", ");
                printf("v%d", op->src_regs[j]);
            }
            printf("]");
            if (op->is_eliminated)
                printf("  [ELIM]");
            if (op->vec_width > 1)
                printf("  [VEC%d]", op->vec_width);
        }
        if (op->kind == LINOP_LOOP)
            printf("  axis=%d extent=%d stride=%d", op->loop_axis, op->loop_extent,
                   op->loop_stride);
        printf("\n");
    }
}

/**
 * Linearize a group and print the resulting program (debug helper).
 * @param g (const CMLFusionGroup*)
 * @return (void)
 */
void cml_linearize_group_print(const CMLFusionGroup* g) {
    if (!g)
        return;
    LinearProgram* prog = linearize_group(g);
    if (prog) {
        linear_program_print(prog);
        linear_program_free(prog);
    }
}

/**
 * Linearize a group and return its op count, or -1 on failure.
 * @param g (const CMLFusionGroup*)
 * @return (int)
 */
int cml_linearize_group_count(const CMLFusionGroup* g) {
    if (!g)
        return -1;
    LinearProgram* prog = linearize_group(g);
    if (!prog)
        return -1;
    int count = prog->num_ops;
    linear_program_free(prog);
    return count;
}
