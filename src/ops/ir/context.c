#include "ops/ir/ir.h"
#include "ops/ir/context.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/graph_cache.h"
#include "core/logging.h"
#include "autograd/autograd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local CMLGraph_t g_auto_capture_ir = NULL;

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

    g_auto_capture_ir = ir;
    return 0;
}

/**
 * Stop auto-capturing tensor ops.
 * @return (void)
 */
void cml_ir_disable_auto_capture(void) { g_auto_capture_ir = NULL; }

/**
 * Currently active auto-capture graph, or NULL.
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_get_auto_capture_context(void) { return g_auto_capture_ir; }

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
    if (!ir)
        return;
    if (g_auto_capture_ir == ir)
        g_auto_capture_ir = NULL;
    if (tls_ir_context == ir)
        tls_ir_context = NULL;
}

/**
 * Home bucket of a tensor pointer in a power-of-two grad-log index.
 * @param t (const Tensor*)
 * @param cap (int)
 * @return (int)
 */
static int grad_log_hash(const Tensor* t, int cap) {
    uintptr_t h = (uintptr_t)t;
    h ^= h >> 17;
    h *= (uintptr_t)0x9E3779B97F4A7C15ULL;
    return (int)(h >> 7) & (cap - 1);
}

/**
 * Index bucket holding @p t's log slot, or -1 when @p t is not indexed.
 * @param ir (CMLGraph_t)
 * @param t (const Tensor*)
 * @return (int)
 */
static int grad_log_bucket(CMLGraph_t ir, const Tensor* t) {
    int cap = ir->grad_publish_index_cap;
    for (int h = grad_log_hash(t, cap);; h = (h + 1) & (cap - 1)) {
        int e = ir->grad_publish_index[h];
        if (e == 0)
            return -1;
        if (e > 0 && ir->grad_publish_log[e - 1] == t)
            return h;
    }
}

/**
 * Index @p slot of the log under its tensor; the table always has a free bucket.
 * @param ir (CMLGraph_t)
 * @param slot (int)
 * @return (void)
 */
static void grad_log_index_put(CMLGraph_t ir, int slot) {
    int cap = ir->grad_publish_index_cap;
    int h   = grad_log_hash(ir->grad_publish_log[slot], cap);
    while (ir->grad_publish_index[h] > 0)
        h = (h + 1) & (cap - 1);
    ir->grad_publish_index[h] = slot + 1;
}

/**
 * Compact the gradient log and rebuild its pointer index, dropping the index if out of memory.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void grad_log_reindex(CMLGraph_t ir) {
    int w = 0;
    for (int i = 0; i < ir->grad_publish_count; i++)
        if (ir->grad_publish_log[i])
            ir->grad_publish_log[w++] = ir->grad_publish_log[i];
    ir->grad_publish_count = w;
    int cap                = 16;
    while (cap < 2 * ir->grad_publish_cap)
        cap <<= 1;
    if (cap != ir->grad_publish_index_cap) {
        cml_free(ir->grad_publish_index);
        ir->grad_publish_index     = cml_malloc((size_t)cap * sizeof(int));
        ir->grad_publish_index_cap = ir->grad_publish_index ? cap : 0;
    }
    if (!ir->grad_publish_index)
        return;
    memset(ir->grad_publish_index, 0, (size_t)cap * sizeof(int));
    for (int i = 0; i < w; i++)
        grad_log_index_put(ir, i);
}

/**
 * Slot of @p t in @p ir's grad-publish log, or -1.
 * @param ir (CMLGraph_t)
 * @param t (const Tensor*)
 * @return (int)
 */
static int grad_log_find(CMLGraph_t ir, const Tensor* t) {
    if (ir->grad_publish_index) {
        int h = grad_log_bucket(ir, t);
        return h < 0 ? -1 : ir->grad_publish_index[h] - 1;
    }
    for (int i = 0; i < ir->grad_publish_count; i++)
        if (ir->grad_publish_log[i] == t)
            return i;
    return -1;
}

/**
 * Record that `t` received a gradient, once per tensor in first-publish order; -1 on OOM.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (int)
 */
int cml_ir_grad_log_append(CMLGraph_t ir, Tensor* t) {
    if (!ir || !t)
        return -1;
    if (grad_log_find(ir, t) >= 0)
        return 0;
    if (ir->grad_publish_count == ir->grad_publish_cap)
        grad_log_reindex(ir);
    if (ir->grad_publish_count == ir->grad_publish_cap) {
        int ncap      = ir->grad_publish_cap ? ir->grad_publish_cap * 2 : 16;
        Tensor** grow = cml_realloc(ir->grad_publish_log, (size_t)ncap * sizeof(Tensor*));
        if (!grow)
            return -1;
        ir->grad_publish_log = grow;
        ir->grad_publish_cap = ncap;
        grad_log_reindex(ir);
    }
    int slot                   = ir->grad_publish_count++;
    ir->grad_publish_log[slot] = t;
    if (ir->grad_publish_index)
        grad_log_index_put(ir, slot);
    return 0;
}

void cml_ir_grad_log_prune(CMLGraph_t ir);
/**
 * Drop log entries whose tensor no longer holds a gradient.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_grad_log_prune(CMLGraph_t ir) {
    int dropped = 0;
    for (int i = 0; i < ir->grad_publish_count; i++)
        if (ir->grad_publish_log[i] && !ir->grad_publish_log[i]->grad) {
            ir->grad_publish_log[i] = NULL;
            dropped++;
        }
    if (dropped)
        grad_log_reindex(ir);
}

/**
 * Free @p ir's grad-publish log and its index.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_grad_log_free(CMLGraph_t ir) {
    cml_free(ir->grad_publish_log);
    cml_free(ir->grad_publish_index);
    ir->grad_publish_log       = NULL;
    ir->grad_publish_index     = NULL;
    ir->grad_publish_count     = 0;
    ir->grad_publish_cap       = 0;
    ir->grad_publish_index_cap = 0;
}

/**
 * Remove @p t from per-context grad-publish logs and detached-output lists as it is freed.
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_forget_tensor(Tensor* t) {
    CMLGraph_t ctxs[3] = {tls_ir_context, g_auto_capture_ir, t->grad ? t->grad->ir_context : NULL};
    for (int c = 0; c < 3; c++) {
        CMLGraph_t ir = ctxs[c];
        if (!ir || ir->grad_publish_count == 0)
            continue;
        if (ir->grad_publish_index) {
            int h = grad_log_bucket(ir, t);
            if (h >= 0) {
                ir->grad_publish_log[ir->grad_publish_index[h] - 1] = NULL;
                ir->grad_publish_index[h]                           = -1;
            }
        } else {
            for (int i = 0; i < ir->grad_publish_count; i++)
                if (ir->grad_publish_log[i] == t)
                    ir->grad_publish_log[i] = NULL;
        }
    }

    cml_ir_disown_detached(t);
}

/**
 * Keep executed nodes in the graph so it can run again, or allow retiring them.
 * @param ir (CMLGraph_t)
 * @param retain (bool)
 * @return (void)
 */
void cml_ir_set_retain_executed(CMLGraph_t ir, bool retain) {
    if (ir)
        ir->retain_executed = retain;
}

/**
 * Free this thread's IR context together with the caches that depend on it.
 * @return (void)
 */
void cml_ir_reset_global_context(void) {
    cml_graph_cache_reset_global();
    cml_cpu_execute_cache_reset();
    if (tls_ir_context) {
        if (g_auto_capture_ir == tls_ir_context) {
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
        if (g_auto_capture_ir == tls_ir_context) {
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
