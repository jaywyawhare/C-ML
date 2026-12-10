#include "ops/ir/ir.h"
#include "ops/ir/context.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/graph_cache.h"
#include "core/logging.h"
#include "autograd/autograd.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>

static _Atomic(CMLGraph_t) g_auto_capture_ir = NULL;

static _Thread_local CMLGraph_t tls_ir_context = NULL;

/**
 * Route subsequent tensor ops into @p ir for auto-capture.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_enable_auto_capture(CMLGraph_t ir) {
    if (!ir) {
        LOG_ERROR("Cannot enable auto-capture with NULL IR");
        return -1;
    }

    atomic_store(&g_auto_capture_ir, ir);
    return 0;
}

/**
 * Stop auto-capturing tensor ops.
 * @return (void)
 */
void cml_ir_disable_auto_capture(void) { atomic_store(&g_auto_capture_ir, NULL); }

/**
 * Currently active auto-capture graph, or NULL.
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_get_auto_capture_context(void) { return atomic_load(&g_auto_capture_ir); }

/**
 * Map a tensor-level OpType to its uop equivalent, or UOP_COUNT when none exists.
 * @param op_type (OpType)
 * @param num_inputs (int)
 * @return (UOpType)
 */
UOpType cml_ir_optype_to_uoptype(OpType op_type, int num_inputs) {
    switch (op_type) {
    case OP_NONE:
    case OP_RELU:
    case OP_SOFTMAX:
    case OP_LOG_SOFTMAX:
    case OP_LEAKY_RELU:
    case OP_SWISH:
    case OP_GELU:
    case OP_MIN:
    case OP_TRANSPOSE:
    case OP_VIEW:
    case OP_SQUEEZE:
    case OP_UNSQUEEZE:
    case OP_MSE_LOSS:
    case OP_MAE_LOSS:
    case OP_BCE_LOSS:
    case OP_CROSS_ENTROPY_LOSS:
    case OP_HUBER_LOSS:
    case OP_KL_DIV_LOSS:
    case OP_CLONE:
    case OP_DETACH:
    case OP_CUSTOM:
        return UOP_COUNT;
    case OP_TANH:
        return UOP_TANH;
    case OP_SIGMOID:
        return UOP_SIGMOID;
    case OP_ELU:
        return UOP_ELU;
    case OP_SELU:
        return UOP_SELU;
    case OP_MISH:
        return UOP_MISH;
    case OP_HARD_SWISH:
        return UOP_HARDSWISH;
    case OP_POW:
        return UOP_POW;
    case OP_SIN:
        return UOP_SIN;
    case OP_COS:
        return UOP_COS;
    case OP_TAN:
        return UOP_TAN;
    case OP_ADD:
        return UOP_ADD;
    case OP_SUB:
        return UOP_SUB;
    case OP_MUL:
        return UOP_MUL;
    case OP_DIV:
        return UOP_DIV;
    case OP_MATMUL:
        return UOP_MATMUL;

    case OP_NEG:
        return UOP_NEG;
    case OP_EXP:
        return UOP_EXP;
    case OP_LOG:
        return UOP_LOG;
    case OP_SQRT:
        return UOP_SQRT;

    case OP_SUM:
        return UOP_SUM;
    case OP_MEAN:
        return UOP_MEAN;
    case OP_MAX:
        return (num_inputs >= 2) ? UOP_MAX : UOP_MAX_REDUCE;

    case OP_RESHAPE:
        return UOP_RESHAPE;
    case OP_PERMUTE:
        return UOP_PERMUTE;

    default:
        return UOP_COUNT;
    }
}

/**
 * Record a tensor op into the active auto-capture graph, if any; no-op otherwise.
 * @param op_type (OpType)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param params (void*)
 * @return (int)
 */
int cml_ir_auto_capture_tensor_op(OpType op_type, Tensor** inputs, int num_inputs, void* params) {
    CMLGraph_t ir = cml_ir_get_auto_capture_context();
    if (!ir)
        return 0;

    UOpType uop_type = cml_ir_optype_to_uoptype(op_type, num_inputs);
    if (uop_type == UOP_COUNT)
        return 0;

    int result = cml_ir_add_uop(ir, uop_type, inputs, num_inputs, params);
    if (result != 0) {
        LOG_WARNING("Failed to auto-capture operation %d", op_type);
    }

    return result;
}

/**
 * Active auto-capture graph, else the lazily-created thread-local IR context.
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_get_or_create_context(void) {
    CMLGraph_t auto_capture_ir = cml_ir_get_auto_capture_context();
    if (auto_capture_ir)
        return auto_capture_ir;

    if (!tls_ir_context) {
        tls_ir_context = cml_ir_new(IR_TARGET_C);
        if (!tls_ir_context) {
            LOG_ERROR("Failed to create thread-local IR context");
            return NULL;
        }
    }
    return tls_ir_context;
}

/**
 * Set the thread-local IR context.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_set_global_context(CMLGraph_t ir) { tls_ir_context = ir; }

/**
 * Clear the thread-local context (and auto-capture) only if it is @p ir.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_clear_global_if_current(CMLGraph_t ir) {
    if (!ir || tls_ir_context != ir)
        return;
    if (atomic_load(&g_auto_capture_ir) == ir)
        cml_ir_disable_auto_capture();
    tls_ir_context = NULL;
}

/**
 * Drop @p t from per-context bookkeeping as it is freed: the grad-publish logs of the
 * thread-local, auto-capture and grad-owning contexts (the double-backward sweep skips the
 * NULLed slots), and the detached-output list of the context that adopted it.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_forget_tensor(Tensor* t) {
    CMLGraph_t ctxs[3] = {tls_ir_context, atomic_load(&g_auto_capture_ir),
                          t->grad ? t->grad->ir_context : NULL};
    for (int c = 0; c < 3; c++) {
        CMLGraph_t ir = ctxs[c];
        if (!ir)
            continue;
        for (int i = 0; i < ir->grad_publish_count; i++)
            if (ir->grad_publish_log[i] == t)
                ir->grad_publish_log[i] = NULL;
    }

    cml_ir_disown_detached(t);
}

/**
 * Remove @p t from the adopted-output list of the graph that owns it (a fused-away or retired
 * output: no node, but still an ir_context), so that graph's teardown no longer frees it.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_disown_detached(Tensor* t) {
    CMLGraph_t owner = t && !t->ir_node ? t->ir_context : NULL;
    if (owner)
        for (int i = 0; i < owner->detached_count; i++)
            if (owner->detached_outputs[i] == t)
                owner->detached_outputs[i] = NULL;
}

/**
 * Reset the thread-local IR context, tearing down dependent caches in order
 * (plans hold Tensor* for buffer detach, so they go before the IR tensors).
 * @return (void)
 */
void cml_ir_reset_global_context(void) {
    /* Tear down execution cache before IR tensors: plans hold Tensor* for buffer detach. */
    cml_graph_cache_reset_global();
    cml_cpu_execute_cache_reset();
    if (tls_ir_context) {
        if (atomic_load(&g_auto_capture_ir) == tls_ir_context) {
            cml_ir_disable_auto_capture();
        }
        cml_ir_free(tls_ir_context);
        tls_ir_context = NULL;
    }
    cml_cleanup_buffer_cache();
}

/**
 * Free the thread-local IR graph but keep execution/buffer caches warm.
 * @return (void)
 */
void cml_ir_reset_graph_only(void) {
    if (tls_ir_context) {
        if (atomic_load(&g_auto_capture_ir) == tls_ir_context) {
            cml_ir_disable_auto_capture();
        }
        cml_ir_free(tls_ir_context);
        tls_ir_context = NULL;
    }
    /* Intentionally does NOT call cml_graph_cache_reset_global(),
     * cml_cpu_execute_cache_reset(), or cml_cleanup_buffer_cache().
     * Those caches stay warm so the next forward pass hits them. */
}

/**
 * Force execution of every tracked tensor's lazy gradient.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_ensure_gradients_executed(CMLGraph_t ir) {
    if (!ir || !ir->tensor_refs)
        return;

    for (int i = 0; i < ir->tensor_refs_count; i++) {
        Tensor* t = ir->tensor_refs[i];
        if (t && t->grad) {
            tensor_ensure_executed(t->grad);
        }
    }
}
