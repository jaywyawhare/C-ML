#include "autograd/custom_function.h"
#include "autograd/autograd.h"
#include "ops/ir/autodiff.h"
#include "ops/ir/execution.h"
#include "ops/ir/internal.h"
#include "tensor/realize.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

struct CMLAutogradContext {
    Tensor** saved;
    int n_saved;
    void* data;
};

typedef struct CustomNode {
    Tensor* output;
    Tensor** inputs;
    int n_inputs;
    CMLCustomForward fwd;
    CMLCustomBackward bwd;
    void* user_data;
    CMLAutogradContext* ctx;
    bool consumed;
    struct CustomNode* next;
} CustomNode;

static CustomNode* g_nodes_head      = NULL;
static CustomNode* g_nodes_tail      = NULL;
static pthread_mutex_t g_nodes_lock  = PTHREAD_MUTEX_INITIALIZER;
static bool g_warned_double_backward = false;

/**
 * Take a reference on t that also survives graph teardown (detached instead of freed).
 * @param t (Tensor*)
 * @return (void)
 */
static void hold(Tensor* t) {
    if (!t)
        return;
    t->ref_count++;
    tensor_pin(t);
}

/**
 * Drop the saved tensors and their array, leaving the context empty.
 * @param ctx (CMLAutogradContext*)
 * @return (void)
 */
static void ctx_drop_saved(CMLAutogradContext* ctx) {
    for (int i = 0; i < ctx->n_saved; i++)
        tensor_release(ctx->saved[i]);
    cml_free(ctx->saved);
    ctx->saved   = NULL;
    ctx->n_saved = 0;
}

/**
 * Release a context's saved tensors and free the context.
 * @param ctx (CMLAutogradContext*)
 * @return (void)
 */
static void ctx_free(CMLAutogradContext* ctx) {
    if (!ctx)
        return;
    ctx_drop_saved(ctx);
    cml_free(ctx);
}

void cml_autograd_ctx_save(CMLAutogradContext* ctx, Tensor** tensors, int n) {
    if (!ctx)
        return;
    ctx_drop_saved(ctx);
    if (!tensors || n <= 0)
        return;
    ctx->saved = cml_malloc((size_t)n * sizeof(Tensor*));
    if (!ctx->saved) {
        LOG_ERROR("cml_autograd_ctx_save: allocation failed");
        return;
    }
    for (int i = 0; i < n; i++) {
        ctx->saved[i] = tensors[i];
        hold(tensors[i]);
    }
    ctx->n_saved = n;
}

Tensor** cml_autograd_ctx_saved(CMLAutogradContext* ctx, int* out_n) {
    if (out_n)
        *out_n = ctx ? ctx->n_saved : 0;
    return ctx ? ctx->saved : NULL;
}

void cml_autograd_ctx_set_data(CMLAutogradContext* ctx, void* p) {
    if (ctx)
        ctx->data = p;
}

void* cml_autograd_ctx_get_data(CMLAutogradContext* ctx) { return ctx ? ctx->data : NULL; }

/**
 * Free a node, dropping the references it holds on its output and inputs.
 * @param node (CustomNode*)
 * @return (void)
 */
static void node_free(CustomNode* node) {
    ctx_free(node->ctx);
    for (int i = 0; i < node->n_inputs; i++)
        tensor_release(node->inputs[i]);
    cml_free(node->inputs);
    tensor_release(node->output);
    cml_free(node);
}

Tensor* cml_autograd_function_apply(CMLCustomForward fwd, CMLCustomBackward bwd, Tensor** inputs,
                                    int n_inputs, void* user_data) {
    if (!fwd || n_inputs < 0 || (n_inputs > 0 && !inputs)) {
        LOG_ERROR("cml_autograd_function_apply: invalid arguments");
        return NULL;
    }

    for (int i = 0; i < n_inputs; i++)
        if (inputs[i] && tensor_ensure_executed(inputs[i]) != 0)
            return NULL;

    CMLAutogradContext* ctx = cml_calloc(1, sizeof(CMLAutogradContext));
    if (!ctx) {
        LOG_ERROR("cml_autograd_function_apply: context allocation failed");
        return NULL;
    }

    Tensor* out = fwd(ctx, inputs, n_inputs, user_data);
    if (!out) {
        ctx_free(ctx);
        return NULL;
    }

    bool any_requires = false;
    for (int i = 0; i < n_inputs; i++)
        if (inputs[i] && inputs[i]->requires_grad)
            any_requires = true;

    if (!any_requires || !autograd_is_grad_enabled() || !bwd) {
        ctx_free(ctx);
        return out;
    }

    if (tensor_realize(out) != 0) {
        ctx_free(ctx);
        return out;
    }
    out->requires_grad = true;

    CustomNode* node = cml_calloc(1, sizeof(CustomNode));
    Tensor** in_copy = n_inputs > 0 ? cml_malloc((size_t)n_inputs * sizeof(Tensor*)) : NULL;
    if (!node || (n_inputs > 0 && !in_copy)) {
        LOG_ERROR("cml_autograd_function_apply: node allocation failed");
        if (node)
            cml_free(node);
        if (in_copy)
            cml_free(in_copy);
        ctx_free(ctx);
        return out;
    }
    for (int i = 0; i < n_inputs; i++) {
        in_copy[i] = inputs[i];
        hold(in_copy[i]);
    }
    hold(out);

    node->output    = out;
    node->inputs    = in_copy;
    node->n_inputs  = n_inputs;
    node->fwd       = fwd;
    node->bwd       = bwd;
    node->user_data = user_data;
    node->ctx       = ctx;
    node->consumed  = false;
    node->next      = NULL;

    pthread_mutex_lock(&g_nodes_lock);
    if (g_nodes_tail)
        g_nodes_tail->next = node;
    else
        g_nodes_head = node;
    g_nodes_tail = node;
    pthread_mutex_unlock(&g_nodes_lock);

    return out;
}

/**
 * Run one node's backward, route each input gradient upstream, then free those gradients.
 * @param node (CustomNode*)
 * @return (void)
 */
static void run_node_backward(CustomNode* node) {
    Tensor* go = node->output->grad;
    if (!go || tensor_ensure_executed(go) != 0)
        return;

    Tensor** grad_inputs =
        node->n_inputs > 0 ? cml_calloc((size_t)node->n_inputs, sizeof(Tensor*)) : NULL;
    if (node->n_inputs > 0 && !grad_inputs) {
        LOG_ERROR("custom backward: grad_inputs allocation failed");
        return;
    }

    node->bwd(node->ctx, go, grad_inputs, node->n_inputs, node->user_data);

    for (int j = 0; j < node->n_inputs; j++) {
        Tensor* in = node->inputs[j];
        Tensor* g  = grad_inputs[j];
        if (!in || !g || !in->requires_grad || tensor_ensure_executed(g) != 0)
            continue;
        if (in->ir_node && in->ir_context && !tensor_is_leaf(in)) {
            if (cml_ir_grad(in->ir_context, in->ir_node, g, false) == 0)
                cml_ir_execute(in->ir_context);
        } else {
            tensor_accumulate_grad(in, g);
        }
    }

    for (int j = 0; j < node->n_inputs; j++) {
        Tensor* g = grad_inputs[j];
        bool seen = !g || g == go;
        for (int k = 0; k < j && !seen; k++)
            seen = grad_inputs[k] == g;
        if (!seen)
            tensor_free(g);
    }
    cml_free(grad_inputs);

    if (!node->output->retains_grad) {
        node->output->grad = NULL;
        tensor_release(go);
    }
}

void cml_autograd_custom_backward_sweep(bool retain_graph, bool create_graph) {
    pthread_mutex_lock(&g_nodes_lock);
    if (!g_nodes_head) {
        pthread_mutex_unlock(&g_nodes_lock);
        return;
    }

    if (create_graph && !g_warned_double_backward) {
        LOG_WARNING("custom autograd function: create_graph (double-backward) is not "
                    "supported across a custom op; its backward runs first-order only");
        g_warned_double_backward = true;
    }

    CustomNode* head = g_nodes_head;
    g_nodes_head     = NULL;
    g_nodes_tail     = NULL;
    pthread_mutex_unlock(&g_nodes_lock);

    int count = 0;
    for (CustomNode* p = head; p; p = p->next)
        count++;
    CustomNode** arr = cml_malloc((size_t)count * sizeof(CustomNode*));
    if (!arr) {
        LOG_ERROR("custom backward sweep: allocation failed");
    } else {
        int idx = 0;
        for (CustomNode* p = head; p; p = p->next)
            arr[idx++] = p;

        for (int i = count - 1; i >= 0; i--) {
            CustomNode* node = arr[i];
            if (node->consumed || !node->output->grad)
                continue;
            run_node_backward(node);
            node->consumed = true;
        }
        cml_free(arr);
    }

    CustomNode* keep_head = NULL;
    CustomNode* keep_tail = NULL;
    CustomNode* cur       = head;
    while (cur) {
        CustomNode* next = cur->next;
        if ((cur->consumed && !retain_graph) || cur->output->ref_count <= 1) {
            node_free(cur);
        } else {
            cur->consumed = false;
            cur->next     = NULL;
            if (keep_tail)
                keep_tail->next = cur;
            else
                keep_head = cur;
            keep_tail = cur;
        }
        cur = next;
    }

    pthread_mutex_lock(&g_nodes_lock);
    if (keep_head) {
        keep_tail->next = g_nodes_head;
        if (!g_nodes_tail)
            g_nodes_tail = keep_tail;
        g_nodes_head = keep_head;
    }
    pthread_mutex_unlock(&g_nodes_lock);
}

void cml_autograd_custom_reset(void) {
    pthread_mutex_lock(&g_nodes_lock);
    CustomNode* cur = g_nodes_head;
    while (cur) {
        CustomNode* next = cur->next;
        node_free(cur);
        cur = next;
    }
    g_nodes_head = NULL;
    g_nodes_tail = NULL;
    pthread_mutex_unlock(&g_nodes_lock);
}
