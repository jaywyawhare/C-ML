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
 * Remove @p t from per-context grad-publish logs and detached-output lists as it is freed.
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
 * Pin @p ir against retirement of executed nodes (or unpin it). Every feature that re-runs an
 * existing graph sets this before the graph first executes.
 * @param ir (CMLGraph_t)
 * @param retain (bool)
 * @return (void)
 */
void cml_ir_set_retain_executed(CMLGraph_t ir, bool retain) {
    if (ir)
        ir->retain_executed = retain;
}

/**
 * Reset the thread-local IR context, tearing down dependent caches in order
 * (plans hold Tensor* for buffer detach, so they go before the IR tensors).
 * @return (void)
 */
void cml_ir_reset_global_context(void) {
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
