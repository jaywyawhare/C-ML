# Linearization

Linearization converts a `CMLFusionGroup` (a set of fused IR operations) into a flat instruction sequence with virtual register allocation. The resulting `LinearProgram` is what the kernel optimization passes (`opt_transforms.h`, `heuristic_opt.h`, `late_passes.h`) and the spec checker (`spec.c`) operate on.

Executable fused kernels are not generated from this structure: the real pipeline renders them through the C-style renderer (`src/ops/ir/gpu/cstyle.c`) and the fused AOT path (`src/ops/ir/aot.c`). See [Compiler Pipeline](compiler_pipeline.md).


## Table of Contents

1. [Overview](#overview)
1. [Pipeline](#pipeline)
1. [Linearization](#linearization-1)
1. [API Reference](#api-reference)
1. [Buffer Elimination](#buffer-elimination)


## Overview

After the IR graph scheduler groups operations into `CMLFusionGroup`s, the linearization step converts each group's dependency graph into a sequential instruction stream, assigns virtual registers, and identifies intermediate buffers that can stay in registers instead of being written to memory.

**Files:** `src/ops/ir/linearize.c`, `include/ops/ir/linearize.h`


## Pipeline

```
IR Graph
     |
     v
Fusion Schedule  (cml_fusion_schedule_create)
  topological walk, group ops by fusibility, detect buffer elimination
     |
     v  CMLFusionGroup[]
Linearization  (linearize_group)
  map node outputs to virtual registers (v0-v63)
  emit LOAD / COMPUTE / STORE instructions
  mark eliminated intermediates
     |
     v  LinearProgram
Optimization passes  (cml_opt_apply, cml_heuristic_optimize, cml_late_lower)
  add LOOP / ENDLOOP, local memory and barrier ops
```


## Linearization

The linearization pass walks a fusion group's nodes in topological order and emits three kinds of instructions:

| Instruction | Purpose |
|-------------|---------|
| `LINOP_LOAD` | Load a tensor from memory into a virtual register |
| `LINOP_COMPUTE` | Apply an operation (ADD, MUL, etc.) with source vregs, write to dest vreg |
| `LINOP_STORE` | Write a virtual register back to memory |

The optimization passes add `LINOP_LOOP`, `LINOP_ENDLOOP`, `LINOP_BARRIER`, `LINOP_LOCAL_ALLOC`, `LINOP_LOCAL_LOAD` and `LINOP_LOCAL_STORE`.

### Example

Given a fusion group: `a * b + c` where the multiply result is eliminated:

```
Input: FusionGroup [LOAD(a), LOAD(b), MUL, LOAD(c), ADD]

Output LinearProgram:
  [0] LOAD    v0 ← tensor(a)
  [1] LOAD    v1 ← tensor(b)
  [2] COMPUTE v2 ← MUL(v0, v1)    [ELIMINATED - stays in register]
  [3] LOAD    v3 ← tensor(c)
  [4] COMPUTE v4 ← ADD(v2, v3)
  [5] STORE   tensor(out) ← v4
```

The key optimization: `v2` (the MUL result) is never written to memory because all its consumers are within the same fusion group. It stays in a register, saving memory bandwidth.

### Data Structures

```c
typedef struct {
    LinearOpKind kind;          /* LINOP_LOAD, LINOP_COMPUTE, LINOP_STORE, LINOP_LOOP, ... */
    UOpType uop;                /* Operation type (ADD, MUL, etc.) */
    int dest_reg;               /* Destination virtual register */
    int src_regs[8];            /* Source virtual registers */
    int num_srcs;
    Tensor* tensor;             /* Associated tensor (for LOAD/STORE) */
    bool is_eliminated;         /* True if intermediate stays in register */
    int loop_axis, loop_extent, loop_stride;
    int vec_width;
    size_t local_size;
} LinearOp;

typedef struct LinearProgram {
    LinearOp* ops;              /* Array of linear operations */
    int num_ops;
    int capacity;
    int next_vreg;              /* Next free virtual register */
    int* loop_axes;
    int num_axes;
    int axes_capacity;
    bool has_local_memory;
    size_t local_mem_used;
    int group_dims[3];
} LinearProgram;
```


## API Reference

| Function | Description |
|----------|-------------|
| `linearize_group(group)` | Convert a fusion group to a linear program |
| `linear_program_create()` | Allocate an empty linear program |
| `linear_program_free(prog)` | Free a linear program |
| `linear_program_emit(prog, op)` | Append an op |
| `alloc_vreg(prog)` | Allocate a fresh virtual register |
| `linear_program_print(prog)` | Print a linear program for debugging |
| `cml_linearize_group_print(group)` | Linearize a group and print the result |
| `cml_linearize_group_count(group)` | Linearize a group and return its op count |


## Buffer Elimination

Buffer elimination is the primary optimization in this pipeline. During scheduling, if an intermediate tensor's **all consumers** are within the same fusion group, that buffer is marked as eliminated:

```
Without elimination:            With elimination:
  LOAD a                          LOAD a
  LOAD b                          LOAD b
  MUL tmp = a * b                 MUL v2 = a * b  (register)
  STORE tmp → memory              LOAD c
  LOAD tmp                        ADD out = v2 + c
  LOAD c                          STORE out
  ADD out = tmp + c
  STORE out

  Memory ops: 8                   Memory ops: 4
```

This reduces memory bandwidth by keeping intermediate values in registers, which is critical for GPU performance where memory access is often the bottleneck.
