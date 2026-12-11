#ifndef CML_OPS_IR_EXECUTION_H
#define CML_OPS_IR_EXECUTION_H

#include "ops/ir/ir.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int cml_ir_execute(CMLGraph_t ir);

/**
 * Mark the start of a nestable eager-op realization, which disables single-use folding in lazy
 * realization.
 * @return (void)
 */
void cml_begin_eager_realize(void);
void cml_end_eager_realize(void);

/**
 * True while an internal eager-op realization (see cml_begin_eager_realize) is
 * on the stack.
 * @return (int)
 */
int cml_in_eager_realize(void);

/**
 * Replay-hit count on the global TinyJit (TINYJIT_REPLAY path); for tests.
 * @return (size_t)
 */
size_t cml_ir_tinyjit_replay_hits(void);
int cml_ir_execute_cpu(CMLGraph_t ir);

/**
 * Simple scalar interpreter used as a fallback when other backends
 * are not available or fail.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cpu_execute_ir(CMLGraph_t ir);

/**
 * Clear cpu_execute_ir fast-path state; call when the IR graph is reset.
 * @return (void)
 */
void cml_cpu_execute_cache_reset(void);

/**
 * Executes up to and including the target node (for lazy evaluation).
 * @param ir (CMLGraph_t)
 * @param target_node (struct IRNode*)
 * @return (int)
 */
int cml_ir_execute_up_to(CMLGraph_t ir, struct IRNode* target_node);

void cml_print_exec_stats(void);
void cml_reset_exec_stats(void);

/**
 * Uses cached buffers when available, otherwise allocates new memory.
 * Buffers are allocated in power-of-2 size buckets for efficient reuse.
 * @param size (size_t)
 * @return (void*)
 */
void* cml_buffer_cache_alloc(size_t size);

/**
 * Returns buffer to cache for future reuse. If cache is full, frees memory.
 * @param ptr (void*)
 * @param size (size_t)
 * @return (void)
 */
void cml_buffer_cache_free(void* ptr, size_t size);

void cml_print_buffer_cache_stats(void);
void cml_cleanup_buffer_cache(void);
/**
 * Destroys the underlying TLSF execution pool.  Must be called only after
 * all tensors with buffer-cache-allocated data have been freed.
 * @return (void)
 */
void cml_exec_pool_shutdown(void);

/**
 * On first call: records kernel launch sequence.
 * On subsequent calls with same graph structure: replays without re-scheduling.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_execute_traced(CMLGraph_t ir);

/**
 * Fused CPU scheduler entrypoint.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_execute_fusion(CMLGraph_t ir);

/**
 * Whether operator fusion should run: off under NOOPT=1, DISABLE_FUSION=1 or FUSION_SCHEDULER=0.
 * @return (int)
 */
int cml_ir_fusion_enabled(void);

/**
 * Collapse single-use elementwise chains into UOP_FUSED_ELEMENTWISE nodes in place; returns chains
 * fused.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_fuse_elementwise(CMLGraph_t ir);

/**
 * Report whether a fused f32 elementwise step can run this op.
 * @param t UOpType
 * @return int
 */
int cml_fuse_elementwise_supported(UOpType t);

/**
 * Allow fusing requires_grad chains; only safe when the full forward+backward graph is present.
 * @param on (int)
 * @return (void)
 */
void cml_ir_fuse_set_allow_grad(int on);

/**
 * Fold single-use producers into their consumers: 2-D transposes and bias/activation epilogues
 * into matmuls, elementwise prologues into single-axis reductions. Returns #folds.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_fuse_matmul_epilogue(CMLGraph_t ir);

/**
 * Mark every op node as not executed so the next cml_ir_execute re-runs it; leaf buffers are kept.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_clear_executed(CMLGraph_t ir);

/**
 * Re-run an already-built static graph after its input buffers changed, bypassing TinyJit replay.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_reexecute(CMLGraph_t ir);

#ifdef __cplusplus
}
#endif

#endif
