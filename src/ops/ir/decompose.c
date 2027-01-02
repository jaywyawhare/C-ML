#include <pthread.h>
#include "ops/ir/decompose.h"
#include "ops/ir/pattern_matcher.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "autograd/autograd.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"

static _Thread_local int g_decompose_counter = 0;

static _Thread_local const struct IRNode* g_lowering_src = NULL;
static _Thread_local struct IRNode* g_lowering_prev      = NULL;
static _Thread_local struct IRNode* g_last_chain_tail    = NULL;

static _Thread_local struct IRNode** g_pending = NULL;
static _Thread_local int g_pending_n           = 0;
static _Thread_local int g_pending_cap         = 0;

typedef struct {
    struct IRNode* node;
    struct IRNode* to;
} RetiredNode;

static _Thread_local RetiredNode* g_retired = NULL;
static _Thread_local int g_retired_n        = 0;
static _Thread_local int g_retired_cap      = 0;

/**
 * Create an unlinked IR node of a primitive op with an output tensor of the given shape.
 */
static struct IRNode* create_primitive_node(CMLGraph_t ir, UOpType type, Tensor** inputs,
                                            int num_inputs, void* params, int* out_shape,
                                            int out_ndim) {
    struct IRNode* node = cml_calloc(1, sizeof(struct IRNode));
    if (!node)
        return NULL;

    node->type       = type;
    node->num_inputs = num_inputs;
    node->params     = params;

    if (num_inputs > 0 && inputs) {
        node->input_nodes = cml_malloc((size_t)num_inputs * sizeof(struct IRNode*));
        node->inputs      = cml_malloc((size_t)num_inputs * sizeof(Tensor*));
        if (!node->input_nodes || !node->inputs) {
            cml_free(node->input_nodes);
            cml_free(node->inputs);
            cml_free(node);
            return NULL;
        }
        for (int i = 0; i < num_inputs; i++) {
            node->inputs[i]      = inputs[i];
            node->input_nodes[i] = (inputs[i] && inputs[i]->ir_node && inputs[i]->ir_context == ir)
                                       ? (struct IRNode*)inputs[i]->ir_node
                                       : NULL;
        }
    } else {
        node->input_nodes = NULL;
        node->inputs      = NULL;
    }

    for (int i = 0; i < num_inputs && inputs; i++) {
        struct IRNode* in =
            (inputs[i] && inputs[i]->ir_node) ? (struct IRNode*)inputs[i]->ir_node : NULL;
        if (!in)
            continue;
        if (!node->build_stack && in->build_stack)
            node->build_stack = cml_strdup(in->build_stack);
        if (!node->scope && in->scope)
            node->scope = cml_strdup(in->scope);
    }
    if (g_lowering_src) {
        if (!node->build_stack && g_lowering_src->build_stack)
            node->build_stack = cml_strdup(g_lowering_src->build_stack);
        if (!node->scope && g_lowering_src->scope)
            node->scope = cml_strdup(g_lowering_src->scope);
    }

    g_decompose_counter++;
    node->id   = cml_ir_next_node_id(ir);
    node->next = NULL;

    if (out_shape && out_ndim > 0) {
        node->output_shape = tensor_shape_copy(out_shape, out_ndim);
        node->output_ndim  = out_ndim;
    }

    node->requires_grad = false;
    node->grad_released = g_lowering_src && g_lowering_src->grad_released;
    node->grad_inert    = g_lowering_src && g_lowering_src->grad_inert;
    memset(node->needs_input_grad, 0, sizeof(node->needs_input_grad));
    bool src_grad = !g_lowering_src || g_lowering_src->requires_grad;
    for (int i = 0; src_grad && i < num_inputs && i < 8; i++) {
        if (inputs && inputs[i] && inputs[i]->requires_grad) {
            node->requires_grad       = true;
            node->needs_input_grad[i] = true;
        }
    }

    Tensor* out_tensor = tensor_struct_new();
    if (!out_tensor) {
        cml_free(node->input_nodes);
        cml_free(node->inputs);
        cml_free(node->output_shape);
        cml_free(node);
        return NULL;
    }

    out_tensor->ir_node        = node;
    out_tensor->ir_context     = ir;
    out_tensor->graph_internal = true;
    out_tensor->lent_refs      = 0;
    node->output               = out_tensor;

    if (out_shape && out_ndim > 0) {
        out_tensor->shape = tensor_shape_copy(out_shape, out_ndim);
        out_tensor->ndim  = out_ndim;
        out_tensor->numel = tensor_numel(out_shape, out_ndim);
    }

    if (num_inputs > 0 && inputs && inputs[0]) {
        out_tensor->device = inputs[0]->device;
        out_tensor->dtype  = inputs[0]->dtype;
        bool is_cmp        = type == UOP_CMPLT || type == UOP_CMPGT || type == UOP_CMPLE ||
                      type == UOP_CMPGE || type == UOP_CMPEQ || type == UOP_CMPNE;
        int first = (type == UOP_WHERE && num_inputs == 3) ? 1 : 0;
        if (!is_cmp && inputs[first]) {
            out_tensor->dtype = inputs[first]->dtype;
            for (int i = first + 1; i < num_inputs; i++)
                if (inputs[i])
                    out_tensor->dtype = cml_promote_dtype(out_tensor->dtype, inputs[i]->dtype);
        }
    } else {
        out_tensor->dtype  = DTYPE_FLOAT32;
        out_tensor->device = DEVICE_CPU;
    }

    out_tensor->is_executed   = false;
    out_tensor->data          = NULL;
    out_tensor->owns_data     = true;
    out_tensor->requires_grad = node->requires_grad;
    out_tensor->grad          = NULL;
    out_tensor->ref_count     = 1;
    out_tensor->base          = NULL;

    if (out_ndim > 0 && out_tensor->shape) {
        out_tensor->strides = cml_malloc((size_t)out_ndim * sizeof(size_t));
        if (out_tensor->strides) {
            size_t stride = 1;
            for (int i = out_ndim - 1; i >= 0; i--) {
                out_tensor->strides[i] = stride;
                stride *= (size_t)out_tensor->shape[i];
            }
        }
    }
    out_tensor->storage_offset = 0;
    out_tensor->is_contiguous  = true;
    out_tensor->buffer_handle  = NULL;
    out_tensor->user_data      = NULL;

    if (g_pending_n == g_pending_cap) {
        int ncap             = g_pending_cap ? g_pending_cap * 2 : 64;
        struct IRNode** grow = cml_realloc(g_pending, (size_t)ncap * sizeof(struct IRNode*));
        if (grow) {
            g_pending     = grow;
            g_pending_cap = ncap;
        }
    }
    if (g_pending_n < g_pending_cap)
        g_pending[g_pending_n++] = node;

    return node;
}

/**
 * Free every node the current (failed) lowering created but never linked into the graph.
 * @param ir CMLGraph_t graph the lowering ran on
 * @return void
 */
static void pending_discard(CMLGraph_t ir) {
    for (int i = 0; i < g_pending_n; i++) {
        struct IRNode* n = g_pending[i];
        Tensor* o        = n->output;
        n->output        = NULL;
        if (o) {
            cml_free(o->shape);
            cml_free(o->strides);
            cml_free(o);
        }
        cml_ir_destroy_node(ir, n);
    }
    g_pending_n = 0;
}

/**
 * Create a FILL node for a constant scalar broadcast to the given shape.
 * @param ir CMLGraph_t - graph
 * @param shape int* - output shape, NULL for a scalar
 * @param ndim int - rank
 * @param value float - fill value
 * @param dtype DType - output dtype
 * @return struct IRNode* - NULL on failure
 */
static struct IRNode* insert_fill_node(CMLGraph_t ir, int* shape, int ndim, float value,
                                       DType dtype) {
    FillParams* params = cml_malloc(sizeof(FillParams));
    if (!params)
        return NULL;
    params->value  = value;
    params->ndim   = ndim;
    params->dtype  = dtype;
    params->device = DEVICE_CPU;
    params->shape  = cml_malloc((size_t)ndim * sizeof(int));
    if (!params->shape) {
        cml_free(params);
        return NULL;
    }
    if (ndim > 0)
        memcpy(params->shape, shape, (size_t)ndim * sizeof(int));

    struct IRNode* node = create_primitive_node(ir, UOP_FILL, NULL, 0, params, shape, ndim);
    if (node && node->output) {
        node->output->dtype = dtype;
        params->device      = node->output->device;
    }
    return node;
}

/**
 * Queue an unlinked node for freeing; its remaining edges move to `to` when the scan flushes.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param to (struct IRNode*)
 * @return (void)
 */
static void retire_node(CMLGraph_t ir, struct IRNode* node, struct IRNode* to) {
    if (g_retired_n == g_retired_cap) {
        int ncap          = g_retired_cap ? g_retired_cap * 2 : 64;
        RetiredNode* grow = cml_realloc(g_retired, (size_t)ncap * sizeof(RetiredNode));
        if (!grow) {
            cml_ir_replace_refs(ir, node, to);
            for (int k = 0; k < g_retired_n; k++)
                if (g_retired[k].to == node)
                    g_retired[k].to = to;
            cml_ir_destroy_node(ir, node);
            return;
        }
        g_retired     = grow;
        g_retired_cap = ncap;
    }
    node->scratch_idx           = g_retired_n;
    g_retired[g_retired_n].node = node;
    g_retired[g_retired_n].to   = to;
    g_retired_n++;
}

/**
 * Move every edge on a retired node to its replacement, then free the retired nodes.
 * @param ir (CMLGraph_t)
 * @param before (struct IRNode*) - node preceding every retired one, NULL for the head
 * @return (void)
 */
static void retired_flush(CMLGraph_t ir, struct IRNode* before) {
    if (!g_retired_n)
        return;
    for (struct IRNode* n = before ? before->next : ir->head; n; n = n->next) {
        for (int i = 0; n->input_nodes && i < n->num_inputs; i++) {
            struct IRNode* p = n->input_nodes[i];
            while (p && p->scratch_idx >= 0 && p->scratch_idx < g_retired_n &&
                   g_retired[p->scratch_idx].node == p)
                p = g_retired[p->scratch_idx].to;
            n->input_nodes[i] = p;
        }
    }
    for (int k = 0; k < g_retired_n; k++)
        cml_ir_destroy_node(ir, g_retired[k].node);
    g_retired_n = 0;
}

/**
 * Replace a node with a primitive chain whose tail output takes over the original output.
 * @param ir (CMLGraph_t)
 * @param original (struct IRNode*)
 * @param chain_head (struct IRNode*)
 * @param chain_tail (struct IRNode*)
 * @return (void)
 */
static void replace_node_with_chain(CMLGraph_t ir, struct IRNode* original,
                                    struct IRNode* chain_head, struct IRNode* chain_tail) {
    if (!ir || !original || !chain_head || !chain_tail)
        return;

    Tensor* orig_output  = original->output;
    Tensor* chain_output = chain_tail->output;
    if (!orig_output || original->is_executed)
        cml_ir_unsettle(ir);

    if (orig_output && chain_output) {
        orig_output->ir_node = chain_tail;

        if (chain_output->shape)
            cml_free(chain_output->shape);
        if (chain_output->strides)
            cml_free(chain_output->strides);
        cml_free(chain_output);

        chain_tail->output = orig_output;
        chain_tail->id     = original->id;
    }

    struct IRNode* prev = NULL;
    if (g_lowering_src == original &&
        (g_lowering_prev ? g_lowering_prev->next == original : ir->head == original)) {
        prev = g_lowering_prev;
    } else {
        for (struct IRNode* cur = ir->head; cur && cur != original; cur = cur->next)
            prev = cur;
    }
    if (g_lowering_src == original)
        g_last_chain_tail = chain_tail;

    int chain_len = 0;
    for (struct IRNode* n = chain_head; n; n = n->next) {
        chain_len++;
        if (n == chain_tail)
            break;
    }

    chain_tail->next = original->next;

    if (prev) {
        prev->next = chain_head;
    } else {
        ir->head = chain_head;
    }

    if (ir->tail == original) {
        ir->tail = chain_tail;
    }

    ir->node_count += (chain_len - 1);

    original->output = NULL;
    cml_ir_hand_off_edge_refs(original, chain_head, chain_tail);
    retire_node(ir, original, (orig_output && chain_output) ? chain_tail : NULL);
    g_pending_n = 0;
}

typedef struct {
    CMLGraph_t ir;
    struct IRNode* head;
    struct IRNode* tail;
    int* shape;
    int ndim;
    bool failed;
} Chain;

/**
 * Start an empty chain whose nodes default to the shape of @p t.
 * @param ir (CMLGraph_t)
 * @param t (const Tensor*)
 * @return (Chain)
 */
static Chain chain_like(CMLGraph_t ir, const Tensor* t) {
    return (Chain){.ir = ir, .shape = t->shape, .ndim = t->ndim};
}

/**
 * Start an empty chain whose nodes default to the output shape of @p node.
 * @param ir (CMLGraph_t)
 * @param node (const struct IRNode*)
 * @return (Chain)
 */
static Chain chain_for(CMLGraph_t ir, const struct IRNode* node) {
    if (node->output)
        return chain_like(ir, node->output);
    return (Chain){.ir = ir, .shape = node->output_shape, .ndim = node->output_ndim};
}

/**
 * Append a node to the chain; a NULL node marks the chain failed, and nothing is added after that.
 * @param c (Chain*)
 * @param node (struct IRNode*)
 * @return (Tensor*)
 */
static Tensor* chain_push(Chain* c, struct IRNode* node) {
    if (!node) {
        c->failed = true;
        return NULL;
    }
    if (c->tail)
        c->tail->next = node;
    else
        c->head = node;
    c->tail = node;
    return node->output;
}

/**
 * Append a primitive op with an explicit output shape.
 * @param c (Chain*)
 * @param type (UOpType)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param params (void*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* chain_emit(Chain* c, UOpType type, Tensor** inputs, int num_inputs, void* params,
                          const int* shape, int ndim) {
    if (c->failed)
        return NULL;
    return chain_push(
        c, create_primitive_node(c->ir, type, inputs, num_inputs, params, (int*)shape, ndim));
}

/**
 * Append a unary op of the chain's shape.
 * @param c (Chain*)
 * @param type (UOpType)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_unary(Chain* c, UOpType type, Tensor* x) {
    return chain_emit(c, type, &x, 1, NULL, c->shape, c->ndim);
}

/**
 * Append a binary op of the chain's shape.
 * @param c (Chain*)
 * @param type (UOpType)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_binary(Chain* c, UOpType type, Tensor* a, Tensor* b) {
    Tensor* in[] = {a, b};
    return chain_emit(c, type, in, 2, NULL, c->shape, c->ndim);
}

/**
 * Append where(cond, a, b) of the chain's shape.
 * @param c (Chain*)
 * @param cond (Tensor*)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_where(Chain* c, Tensor* cond, Tensor* a, Tensor* b) {
    Tensor* in[] = {cond, a, b};
    return chain_emit(c, UOP_WHERE, in, 3, NULL, c->shape, c->ndim);
}

/**
 * Append a constant of the chain's shape.
 * @param c (Chain*)
 * @param value (float)
 * @param dtype (DType)
 * @return (Tensor*)
 */
static Tensor* chain_fill_dt(Chain* c, float value, DType dtype) {
    if (c->failed)
        return NULL;
    return chain_push(c, insert_fill_node(c->ir, c->shape, c->ndim, value, dtype));
}

/** chain_fill_dt convenience wrapper defaulting to float32. */
static Tensor* chain_fill(Chain* c, float value) { return chain_fill_dt(c, value, DTYPE_FLOAT32); }

/**
 * Replace @p node with the finished chain.
 * @param c (const Chain*)
 * @param node (struct IRNode*)
 * @return (int) 0, or -1 if any node of the chain could not be built
 */
static int chain_commit(const Chain* c, struct IRNode* node) {
    if (c->failed)
        return -1;
    replace_node_with_chain(c->ir, node, c->head, c->tail);
    return 0;
}

/**
 * Dtype for the -1 a negation multiplies by: the operand's own when it can hold -1 exactly.
 * @param d DType operand dtype
 * @return DType
 */
static DType neg_fill_dtype(DType d) {
    bool ok = cml_dtype_is_float(d) || d == DTYPE_INT8 || d == DTYPE_INT16 || d == DTYPE_INT32 ||
              d == DTYPE_INT64;
    return ok ? d : DTYPE_FLOAT32;
}

/**
 * Append notnan(x) = (x < inf) | (-inf < x), 1 where x is not NaN.
 * @param c (Chain*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_notnan(Chain* c, Tensor* x) {
    int *shape = c->shape, ndim = c->ndim;
    c->shape      = x->shape;
    c->ndim       = x->ndim;
    Tensor* inf   = chain_fill(c, INFINITY);
    Tensor* ninf  = chain_fill(c, -INFINITY);
    Tensor* below = chain_binary(c, UOP_CMPLT, x, inf);
    Tensor* above = chain_binary(c, UOP_CMPLT, ninf, x);
    Tensor* mask  = chain_binary(c, UOP_MAX, below, above);
    c->shape      = shape;
    c->ndim       = ndim;
    return mask;
}

/**
 * Zero @p res wherever a floating operand is NaN (an unordered compare is false).
 * @param c (Chain*)
 * @param res (Tensor*)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_ordered(Chain* c, Tensor* res, Tensor* a, Tensor* b) {
    Tensor* ops[2] = {a, b};
    for (int i = 0; i < 2; i++)
        if (cml_dtype_is_float(ops[i]->dtype))
            res = chain_binary(c, UOP_MUL, res, chain_notnan(c, ops[i]));
    return res;
}

/**
 * Append |x| = where(x < 0, -x, x) + 0, the +0 turning abs(-0) into +0.
 * @param c (Chain*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_abs(Chain* c, Tensor* x) {
    Tensor* zero = chain_fill_dt(c, 0.0f, x->dtype);
    Tensor* lt   = chain_binary(c, UOP_CMPLT, x, zero);
    Tensor* neg  = chain_unary(c, UOP_NEG, x);
    Tensor* w    = chain_where(c, lt, neg, x);
    return chain_binary(c, UOP_ADD, w, zero);
}

/**
 * SIGMOID: recip(1 + exp(-x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sigmoid(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x   = node->inputs[0];
    Chain c     = chain_like(ir, x);
    Tensor* neg = chain_unary(&c, UOP_NEG, x);
    Tensor* ex  = chain_unary(&c, UOP_EXP, neg);
    Tensor* one = chain_fill(&c, 1.0f);
    Tensor* sum = chain_binary(&c, UOP_ADD, one, ex);
    chain_unary(&c, UOP_RECIP, sum);
    return chain_commit(&c, node);
}

/**
 * ABS: where(x < 0, -x, x) + 0 (abs(-0) = +0)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_abs(CMLGraph_t ir, struct IRNode* node) {
    Chain c = chain_like(ir, node->inputs[0]);
    chain_abs(&c, node->inputs[0]);
    return chain_commit(&c, node);
}

/**
 * RELU: max(0, x); a tie takes the constant, so the gradient at 0 is 0.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_relu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Chain c      = chain_like(ir, x);
    Tensor* zero = node->requires_grad
                       ? chain_push(&c, insert_fill_node(ir, (int[]){1}, 1, 0.0f, DTYPE_FLOAT32))
                       : chain_fill(&c, 0.0f);
    chain_binary(&c, UOP_MAX, zero, x);
    return chain_commit(&c, node);
}

/**
 * Lower SILU to x * sigmoid(x).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_silu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x   = node->inputs[0];
    Chain c     = chain_like(ir, x);
    Tensor* sig = chain_unary(&c, UOP_SIGMOID, x);
    chain_binary(&c, UOP_MUL, x, sig);
    return chain_commit(&c, node);
}

/**
 * Lower GELU to its approximation x * sigmoid(1.702 * x).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_gelu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x      = node->inputs[0];
    Chain c        = chain_like(ir, x);
    Tensor* k      = chain_fill(&c, 1.702f);
    Tensor* scaled = chain_binary(&c, UOP_MUL, x, k);
    Tensor* sig    = chain_unary(&c, UOP_SIGMOID, scaled);
    chain_binary(&c, UOP_MUL, x, sig);
    return chain_commit(&c, node);
}

/**
 * RELU6: min(max(x, 0), 6) = where(6 < max(x,0), 6, max(x,0))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_relu6(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Chain c      = chain_like(ir, x);
    Tensor* zero = chain_fill(&c, 0.0f);
    Tensor* relu = chain_binary(&c, UOP_MAX, zero, x);
    Tensor* six  = chain_fill(&c, 6.0f);
    Tensor* cond = chain_binary(&c, UOP_CMPLT, six, relu);
    chain_where(&c, cond, six, relu);
    return chain_commit(&c, node);
}

/**
 * HARDSWISH: x * clamp(x+3, 0, 6) / 6
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_hardswish(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x     = node->inputs[0];
    Chain c       = chain_like(ir, x);
    Tensor* three = chain_fill(&c, 3.0f);
    Tensor* xp3   = chain_binary(&c, UOP_ADD, x, three);
    Tensor* zero  = chain_fill(&c, 0.0f);
    Tensor* relu  = chain_binary(&c, UOP_MAX, zero, xp3);
    Tensor* six   = chain_fill(&c, 6.0f);
    Tensor* cond  = chain_binary(&c, UOP_CMPLT, relu, six);
    Tensor* clamp = chain_where(&c, cond, relu, six);
    Tensor* sixth = chain_fill(&c, 1.0f / 6.0f);
    Tensor* prod  = chain_binary(&c, UOP_MUL, x, clamp);
    chain_binary(&c, UOP_MUL, prod, sixth);
    return chain_commit(&c, node);
}

/**
 * SQUARE: x * x
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_square(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x = node->inputs[0];
    Chain c   = chain_like(ir, x);
    chain_binary(&c, UOP_MUL, x, x);
    return chain_commit(&c, node);
}

/**
 * RSQRT: recip(sqrt(x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_rsqrt(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Chain c      = chain_like(ir, x);
    Tensor* root = chain_unary(&c, UOP_SQRT, x);
    chain_unary(&c, UOP_RECIP, root);
    return chain_commit(&c, node);
}

/**
 * Append cos(x) = sin(x + pi/2).
 * @param c (Chain*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_cos(Chain* c, Tensor* x) {
    Tensor* half_pi = chain_fill(c, (float)(M_PI / 2.0));
    Tensor* shifted = chain_binary(c, UOP_ADD, x, half_pi);
    return chain_unary(c, UOP_SIN, shifted);
}

/**
 * COS: sin(x + pi/2)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cos(CMLGraph_t ir, struct IRNode* node) {
    Chain c = chain_like(ir, node->inputs[0]);
    chain_cos(&c, node->inputs[0]);
    return chain_commit(&c, node);
}

/**
 * TAN: sin(x) / sin(x + pi/2)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_tan(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x   = node->inputs[0];
    Chain c     = chain_like(ir, x);
    Tensor* sin = chain_unary(&c, UOP_SIN, x);
    Tensor* cos = chain_cos(&c, x);
    chain_binary(&c, UOP_DIV, sin, cos);
    return chain_commit(&c, node);
}

/**
 * Lower a logarithm of another base to log(x) * scale.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param scale (float)
 * @return (int)
 */
static int decompose_scaled_log(CMLGraph_t ir, struct IRNode* node, float scale) {
    Tensor* x  = node->inputs[0];
    Chain c    = chain_like(ir, x);
    Tensor* ln = chain_unary(&c, UOP_LOG, x);
    Tensor* k  = chain_fill(&c, scale);
    chain_binary(&c, UOP_MUL, ln, k);
    return chain_commit(&c, node);
}

/**
 * LOG2: log(x) / log(2)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_log2(CMLGraph_t ir, struct IRNode* node) {
    return decompose_scaled_log(ir, node, (float)(1.0 / log(2.0)));
}

/**
 * LOG10: log(x) * (1/log(10))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_log10(CMLGraph_t ir, struct IRNode* node) {
    return decompose_scaled_log(ir, node, (float)(1.0 / log(10.0)));
}

/**
 * EXP2: exp(x * log(2))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_exp2(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x      = node->inputs[0];
    Chain c        = chain_like(ir, x);
    Tensor* ln2    = chain_fill(&c, (float)log(2.0));
    Tensor* scaled = chain_binary(&c, UOP_MUL, x, ln2);
    chain_unary(&c, UOP_EXP, scaled);
    return chain_commit(&c, node);
}

/**
 * SIGN: where(x > 0, 1, where(x < 0, -1, 0))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sign(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x         = node->inputs[0];
    Chain c           = chain_like(ir, x);
    Tensor* zero      = chain_fill(&c, 0.0f);
    Tensor* is_neg    = chain_binary(&c, UOP_CMPLT, x, zero);
    Tensor* is_pos    = chain_binary(&c, UOP_CMPLT, zero, x);
    Tensor* minus_one = chain_fill(&c, -1.0f);
    Tensor* x_zero    = chain_binary(&c, UOP_MUL, x, zero);
    Tensor* inner     = chain_where(&c, is_neg, minus_one, x_zero);
    Tensor* one       = chain_fill(&c, 1.0f);
    chain_where(&c, is_pos, one, inner);
    return chain_commit(&c, node);
}

/**
 * Append a == b as where(a < b, 0, where(b < a, 0, 1)), 0 where an operand is NaN.
 * @param c (Chain*)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_cmpeq(Chain* c, Tensor* a, Tensor* b) {
    Tensor* lt_ab = chain_binary(c, UOP_CMPLT, a, b);
    Tensor* lt_ba = chain_binary(c, UOP_CMPLT, b, a);
    Tensor* zero  = chain_fill(c, 0.0f);
    Tensor* one   = chain_fill(c, 1.0f);
    Tensor* inner = chain_where(c, lt_ba, zero, one);
    Tensor* zero2 = chain_fill(c, 0.0f);
    Tensor* eq    = chain_where(c, lt_ab, zero2, inner);
    return chain_ordered(c, eq, a, b);
}

/**
 * CMPEQ: build an equality test from primitive comparisons via chain_cmpeq.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpeq(CMLGraph_t ir, struct IRNode* node) {
    Chain c = chain_for(ir, node);
    chain_cmpeq(&c, node->inputs[0], node->inputs[1]);
    return chain_commit(&c, node);
}

/**
 * CMPNE: 1 - cmpeq(a, b)  => decompose to primitives directly
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpne(CMLGraph_t ir, struct IRNode* node) {
    Chain c     = chain_for(ir, node);
    Tensor* eq  = chain_cmpeq(&c, node->inputs[0], node->inputs[1]);
    Tensor* one = chain_fill(&c, 1.0f);
    chain_binary(&c, UOP_SUB, one, eq);
    return chain_commit(&c, node);
}

/**
 * Lower a comparison to (1 - cmplt(lhs, rhs)) masked to 0 where an operand is NaN.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param lhs (Tensor*)
 * @param rhs (Tensor*)
 * @return (int)
 */
static int decompose_not_less(CMLGraph_t ir, struct IRNode* node, Tensor* lhs, Tensor* rhs) {
    Chain c        = chain_for(ir, node);
    Tensor* lt     = chain_binary(&c, UOP_CMPLT, lhs, rhs);
    Tensor* one    = chain_fill(&c, 1.0f);
    Tensor* not_lt = chain_binary(&c, UOP_SUB, one, lt);
    chain_ordered(&c, not_lt, node->inputs[0], node->inputs[1]);
    return chain_commit(&c, node);
}

/**
 * CMPLE: (1 - cmplt(b, a)) masked to 0 where an operand is NaN
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmple(CMLGraph_t ir, struct IRNode* node) {
    return decompose_not_less(ir, node, node->inputs[1], node->inputs[0]);
}

/**
 * CMPGE: (1 - cmplt(a, b)) masked to 0 where an operand is NaN
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpge(CMLGraph_t ir, struct IRNode* node) {
    return decompose_not_less(ir, node, node->inputs[0], node->inputs[1]);
}

/**
 * CMPGT: cmplt(b, a)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpgt(CMLGraph_t ir, struct IRNode* node) {
    Chain c = chain_for(ir, node);
    chain_binary(&c, UOP_CMPLT, node->inputs[1], node->inputs[0]);
    return chain_commit(&c, node);
}

/**
 * MINIMUM: -max(-a, -b) for floats (NaN-propagating), where(a < b, a, b) for integers
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_minimum(CMLGraph_t ir, struct IRNode* node) {
    Tensor *a = node->inputs[0], *b = node->inputs[1];
    Chain c = chain_for(ir, node);
    if (cml_dtype_is_float(a->dtype) || cml_dtype_is_float(b->dtype)) {
        Tensor* na  = chain_emit(&c, UOP_NEG, &a, 1, NULL, a->shape, a->ndim);
        Tensor* nb  = chain_emit(&c, UOP_NEG, &b, 1, NULL, b->shape, b->ndim);
        Tensor* max = chain_binary(&c, UOP_MAX, na, nb);
        chain_unary(&c, UOP_NEG, max);
    } else {
        Tensor* lt = chain_binary(&c, UOP_CMPLT, a, b);
        chain_where(&c, lt, a, b);
    }
    return chain_commit(&c, node);
}

/**
 * LOGADDEXP: max(a,b) + log(1 + exp(-|a-b|))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logaddexp(CMLGraph_t ir, struct IRNode* node) {
    Tensor *a = node->inputs[0], *b = node->inputs[1];
    Chain c          = chain_for(ir, node);
    Tensor* max      = chain_binary(&c, UOP_MAX, a, b);
    Tensor* diff     = chain_binary(&c, UOP_SUB, a, b);
    Tensor* zero     = chain_fill(&c, 0.0f);
    Tensor* is_neg   = chain_binary(&c, UOP_CMPLT, diff, zero);
    Tensor* neg_diff = chain_unary(&c, UOP_NEG, diff);
    Tensor* abs_diff = chain_where(&c, is_neg, neg_diff, diff);
    Tensor* neg_abs  = chain_unary(&c, UOP_NEG, abs_diff);
    Tensor* ex       = chain_unary(&c, UOP_EXP, neg_abs);
    Tensor* one      = chain_fill(&c, 1.0f);
    Tensor* sum      = chain_binary(&c, UOP_ADD, one, ex);
    Tensor* ln       = chain_unary(&c, UOP_LOG, sum);
    chain_binary(&c, UOP_ADD, max, ln);
    return chain_commit(&c, node);
}

/**
 * MOD (fmod semantics, see UOP_MOD): a - trunc(a/b) * b
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_mod(CMLGraph_t ir, struct IRNode* node) {
    Tensor *a = node->inputs[0], *b = node->inputs[1];
    Chain c           = chain_for(ir, node);
    Tensor* q         = chain_binary(&c, UOP_DIV, a, b);
    Tensor* zero      = chain_fill(&c, 0.0f);
    Tensor* neg_q     = chain_unary(&c, UOP_NEG, q);
    Tensor* floor_q   = chain_unary(&c, UOP_FLOOR, q);
    Tensor* floor_neg = chain_unary(&c, UOP_FLOOR, neg_q);
    Tensor* is_neg    = chain_binary(&c, UOP_CMPLT, q, zero);
    Tensor* ceil_q    = chain_unary(&c, UOP_NEG, floor_neg);
    Tensor* trunc_q   = chain_where(&c, is_neg, ceil_q, floor_q);
    Tensor* prod      = chain_binary(&c, UOP_MUL, trunc_q, b);
    chain_binary(&c, UOP_SUB, a, prod);
    return chain_commit(&c, node);
}

/**
 * IDIV: floor(a / b)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_idiv(CMLGraph_t ir, struct IRNode* node) {
    Chain c   = chain_for(ir, node);
    Tensor* q = chain_binary(&c, UOP_DIV, node->inputs[0], node->inputs[1]);
    chain_unary(&c, UOP_FLOOR, q);
    return chain_commit(&c, node);
}

/**
 * COPYSIGN: where(signbit(b), -|a|, |a|), signbit(b) = (b < 0) | (1/b < 0) so -0 counts
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_copysign(CMLGraph_t ir, struct IRNode* node) {
    Tensor *a = node->inputs[0], *b = node->inputs[1];
    Chain c           = chain_like(ir, a);
    Tensor* abs_a     = chain_abs(&c, a);
    Tensor* neg_abs   = chain_unary(&c, UOP_NEG, abs_a);
    c.shape           = b->shape;
    c.ndim            = b->ndim;
    Tensor* zero      = chain_fill(&c, 0.0f);
    Tensor* rb        = chain_unary(&c, UOP_RECIP, b);
    Tensor* lt_b      = chain_binary(&c, UOP_CMPLT, b, zero);
    Tensor* lt_rb     = chain_binary(&c, UOP_CMPLT, rb, zero);
    Tensor* signbit_b = chain_binary(&c, UOP_MAX, lt_b, lt_rb);
    c.shape           = node->output ? node->output->shape : node->output_shape;
    c.ndim            = node->output ? node->output->ndim : node->output_ndim;
    chain_where(&c, signbit_b, neg_abs, abs_a);
    return chain_commit(&c, node);
}

/**
 * malloc a ReduceParams copy from src with a chosen keepdim (node takes ownership)
 * @param src (const ReduceParams*)
 * @param keepdim (bool)
 * @return (ReduceParams*)
 */
static ReduceParams* dup_reduce_params(const ReduceParams* src, bool keepdim) {
    ReduceParams* p = cml_malloc(sizeof(ReduceParams));
    if (!p)
        return NULL;
    p->keepdim = keepdim;
    if (src && src->dims && src->num_dims > 0) {
        p->num_dims = src->num_dims;
        p->dims     = cml_malloc((size_t)src->num_dims * sizeof(int));
        if (!p->dims) {
            cml_free(p);
            return NULL;
        }
        memcpy(p->dims, src->dims, (size_t)src->num_dims * sizeof(int));
    } else {
        p->dims     = NULL;
        p->num_dims = 0;
    }
    return p;
}

/**
 * Append a reduction over the axes of @p axes.
 * @param c (Chain*)
 * @param type (UOpType)
 * @param x (Tensor*)
 * @param axes (const ReduceParams*)
 * @param keepdim (bool)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* chain_reduce(Chain* c, UOpType type, Tensor* x, const ReduceParams* axes,
                            bool keepdim, const int* shape, int ndim) {
    ReduceParams* p = c->failed ? NULL : dup_reduce_params(axes, keepdim);
    if (!p)
        return chain_push(c, NULL);
    Tensor* out = chain_emit(c, type, &x, 1, p, shape, ndim);
    if (!out) {
        cml_free(p->dims);
        cml_free(p);
    }
    return out;
}

/**
 * Count the elements each output of a reduction covers.
 * @param x (const Tensor*)
 * @param rp (const ReduceParams*)
 * @param keep_shape (int*) if set, holds x's shape and gets 1 on every reduced axis
 * @return (float)
 */
static float reduced_count(const Tensor* x, const ReduceParams* rp, int* keep_shape) {
    if (!rp || !rp->dims || rp->num_dims <= 0) {
        for (int i = 0; keep_shape && i < x->ndim; i++)
            keep_shape[i] = 1;
        return (float)x->numel;
    }
    float n = 1.0f;
    for (int i = 0; i < rp->num_dims; i++) {
        int d = rp->dims[i];
        if (d < 0)
            d += x->ndim;
        if (d >= 0 && d < x->ndim) {
            n *= (float)x->shape[d];
            if (keep_shape)
                keep_shape[d] = 1;
        }
    }
    return n;
}

/**
 * MEAN: sum(x) / n
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_mean(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x              = node->inputs[0];
    const ReduceParams* rp = (const ReduceParams*)node->params;
    Chain c                = chain_for(ir, node);
    if (!c.shape)
        return -1;
    Tensor* sum   = chain_reduce(&c, UOP_SUM, x, rp, rp && rp->keepdim, c.shape, c.ndim);
    Tensor* inv_n = chain_fill_dt(&c, 1.0f / reduced_count(x, rp, NULL), x->dtype);
    chain_binary(&c, UOP_MUL, sum, inv_n);
    return chain_commit(&c, node);
}

/**
 * MIN_REDUCE: neg(max_reduce(neg(x)))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_min_reduce(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x              = node->inputs[0];
    const ReduceParams* rp = (const ReduceParams*)node->params;
    Chain c                = chain_for(ir, node);
    if (!c.shape)
        return -1;
    Tensor* neg = chain_emit(&c, UOP_NEG, &x, 1, NULL, x->shape, x->ndim);
    Tensor* max = chain_reduce(&c, UOP_MAX_REDUCE, neg, rp, rp && rp->keepdim, c.shape, c.ndim);
    chain_unary(&c, UOP_NEG, max);
    return chain_commit(&c, node);
}

/**
 * LOGICAL_NOT: where(x, 0, 1) (nonzero, NaN included, is true)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logical_not(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Chain c      = chain_like(ir, x);
    Tensor* zero = chain_fill(&c, 0.0f);
    Tensor* one  = chain_fill(&c, 1.0f);
    chain_where(&c, x, zero, one);
    return chain_commit(&c, node);
}

/**
 * Lower LOGICAL_AND to where(a, b ? 1 : 0, 0) and LOGICAL_OR to where(a, 1, b ? 1 : 0).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logical_binary(CMLGraph_t ir, struct IRNode* node) {
    bool is_or      = node->type == UOP_LOGICAL_OR;
    Chain c         = chain_for(ir, node);
    Tensor* one     = chain_fill(&c, 1.0f);
    Tensor* zero    = chain_fill(&c, 0.0f);
    Tensor* inner   = chain_where(&c, node->inputs[1], one, zero);
    Tensor* decided = chain_fill(&c, is_or ? 1.0f : 0.0f);
    chain_where(&c, node->inputs[0], is_or ? decided : inner, is_or ? inner : decided);
    return chain_commit(&c, node);
}

/**
 * Lower CLAMP to where(x < min, min, where(max < x, max, x)).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_clamp(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x           = node->inputs[0];
    ClampParams* params = (ClampParams*)node->params;
    Chain c             = chain_like(ir, x);
    Tensor* max         = chain_fill(&c, params ? params->max_val : INFINITY);
    Tensor* gt_max      = chain_binary(&c, UOP_CMPLT, max, x);
    Tensor* inner       = chain_where(&c, gt_max, max, x);
    Tensor* min         = chain_fill(&c, params ? params->min_val : -INFINITY);
    Tensor* lt_min      = chain_binary(&c, UOP_CMPLT, x, min);
    chain_where(&c, lt_min, min, inner);
    return chain_commit(&c, node);
}

/**
 * Lower a hyperbolic function to (exp(x) op exp(-x)) / 2.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param op (UOpType)
 * @return (int)
 */
static int decompose_hyperbolic(CMLGraph_t ir, struct IRNode* node, UOpType op) {
    Tensor* x        = node->inputs[0];
    Chain c          = chain_like(ir, x);
    Tensor* exp_x    = chain_unary(&c, UOP_EXP, x);
    Tensor* neg_x    = chain_unary(&c, UOP_NEG, x);
    Tensor* exp_neg  = chain_unary(&c, UOP_EXP, neg_x);
    Tensor* combined = chain_binary(&c, op, exp_x, exp_neg);
    Tensor* half     = chain_fill(&c, 0.5f);
    chain_binary(&c, UOP_MUL, combined, half);
    return chain_commit(&c, node);
}

/**
 * SINH: (exp(x) - exp(-x)) / 2
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sinh(CMLGraph_t ir, struct IRNode* node) {
    return decompose_hyperbolic(ir, node, UOP_SUB);
}

/**
 * COSH: (exp(x) + exp(-x)) / 2
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cosh(CMLGraph_t ir, struct IRNode* node) {
    return decompose_hyperbolic(ir, node, UOP_ADD);
}

/**
 * ATANH: 0.5 * log((1+x)/(1-x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_atanh(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x     = node->inputs[0];
    Chain c       = chain_like(ir, x);
    Tensor* one   = chain_fill(&c, 1.0f);
    Tensor* sum   = chain_binary(&c, UOP_ADD, one, x);
    Tensor* one2  = chain_fill(&c, 1.0f);
    Tensor* diff  = chain_binary(&c, UOP_SUB, one2, x);
    Tensor* ratio = chain_binary(&c, UOP_DIV, sum, diff);
    Tensor* ln    = chain_unary(&c, UOP_LOG, ratio);
    Tensor* half  = chain_fill(&c, 0.5f);
    chain_binary(&c, UOP_MUL, half, ln);
    return chain_commit(&c, node);
}

/**
 * Append a RESHAPE or EXPAND of @p x to a new shape.
 * @param c (Chain*)
 * @param type (UOpType)
 * @param x (Tensor*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* chain_to_shape(Chain* c, UOpType type, Tensor* x, const int* shape, int ndim) {
    ShapeParams* p = c->failed ? NULL : cml_malloc(sizeof(ShapeParams));
    if (!p)
        return chain_push(c, NULL);
    p->new_ndim  = ndim;
    p->new_shape = cml_malloc((size_t)ndim * sizeof(int));
    if (p->new_shape)
        memcpy(p->new_shape, shape, (size_t)ndim * sizeof(int));
    else
        c->failed = true;
    Tensor* out = chain_emit(c, type, &x, 1, p, shape, ndim);
    if (!out) {
        cml_free(p->new_shape);
        cml_free(p);
    }
    return out;
}

/**
 * Append the biased variance mean((x - mean(x))^2) of a chain shaped like the node's output.
 * @param c (Chain*)
 * @param node (struct IRNode*)
 * @return (Tensor*)
 */
static Tensor* chain_variance(Chain* c, struct IRNode* node) {
    Tensor* x = node->inputs[0];
    int xnd   = x->ndim;
    if (xnd < 1 || xnd > 15 || !c->shape)
        return chain_push(c, NULL);
    const ReduceParams* rp = (const ReduceParams*)node->params;
    int keep_shape[16];
    memcpy(keep_shape, x->shape, (size_t)xnd * sizeof(int));
    float n     = reduced_count(x, rp, keep_shape);
    float inv_n = (n > 0) ? 1.0f / n : 0.0f;

    int *out_shape = c->shape, out_ndim = c->ndim;
    c->shape      = keep_shape;
    c->ndim       = xnd;
    Tensor* sum   = chain_reduce(c, UOP_SUM, x, rp, true, keep_shape, xnd);
    Tensor* scale = chain_fill(c, inv_n);
    Tensor* mean  = chain_binary(c, UOP_MUL, sum, scale);

    c->shape       = x->shape;
    Tensor* mean_x = chain_to_shape(c, UOP_EXPAND, mean, x->shape, xnd);
    Tensor* diff   = chain_binary(c, UOP_SUB, x, mean_x);
    Tensor* sq     = chain_binary(c, UOP_MUL, diff, diff);

    c->shape       = out_shape;
    c->ndim        = out_ndim;
    Tensor* sum_sq = chain_reduce(c, UOP_SUM, sq, rp, rp && rp->keepdim, out_shape, out_ndim);
    Tensor* scale2 = chain_fill(c, inv_n);
    return chain_binary(c, UOP_MUL, sum_sq, scale2);
}

/**
 * VAR: mean((x - mean(x))^2)  [biased, matches the executor]
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_var(CMLGraph_t ir, struct IRNode* node) {
    Chain c = chain_for(ir, node);
    chain_variance(&c, node);
    return chain_commit(&c, node);
}

/**
 * STD: sqrt(var)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_std(CMLGraph_t ir, struct IRNode* node) {
    Chain c     = chain_for(ir, node);
    Tensor* var = chain_variance(&c, node);
    chain_unary(&c, UOP_SQRT, var);
    return chain_commit(&c, node);
}

/**
 * Append where(pos, x, alpha * (exp(arg) - 1)), the body ELU, SELU and CELU share.
 * @param c (Chain*)
 * @param x (Tensor*)
 * @param pos (Tensor*)
 * @param arg (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
static Tensor* chain_elu_body(Chain* c, Tensor* x, Tensor* pos, Tensor* arg, float alpha) {
    Tensor* ex  = chain_unary(c, UOP_EXP, arg);
    Tensor* one = chain_fill(c, 1.0f);
    Tensor* em1 = chain_binary(c, UOP_SUB, ex, one);
    Tensor* k   = chain_fill(c, alpha);
    Tensor* neg = chain_binary(c, UOP_MUL, em1, k);
    return chain_where(c, pos, x, neg);
}

/**
 * Lower ELU to scale * where(0 < x, x, alpha * (exp(min(x, 0)) - 1)).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param alpha (float)
 * @param scale (float)
 * @return (int)
 */
static int decompose_elu_impl(CMLGraph_t ir, struct IRNode* node, float alpha, float scale) {
    Tensor* x     = node->inputs[0];
    Chain c       = chain_like(ir, x);
    Tensor* zero  = chain_fill(&c, 0.0f);
    Tensor* pos   = chain_binary(&c, UOP_CMPLT, zero, x);
    Tensor* neg_x = chain_binary(&c, UOP_MINIMUM, x, zero);
    Tensor* elu   = chain_elu_body(&c, x, pos, neg_x, alpha);
    if (scale != 1.0f) {
        Tensor* k = chain_fill(&c, scale);
        chain_binary(&c, UOP_MUL, elu, k);
    }
    return chain_commit(&c, node);
}

/**
 * ELU: unscaled elu via decompose_elu_impl (alpha from params, scale 1).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_elu(CMLGraph_t ir, struct IRNode* node) {
    ClampParams* cp = (ClampParams*)node->params;
    float alpha     = cp ? cp->min_val : 1.0f;
    return decompose_elu_impl(ir, node, alpha, 1.0f);
}

/**
 * SELU: scale * elu(x, alpha) with the standard SELU constants.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_selu(CMLGraph_t ir, struct IRNode* node) {
    return decompose_elu_impl(ir, node, 1.6732632423543772f, 1.0507009873554805f);
}

/**
 * CELU: where(0<x, x, alpha*(exp(x/alpha)-1)).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_celu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x       = node->inputs[0];
    ClampParams* cp = (ClampParams*)node->params;
    float alpha     = cp ? cp->min_val : 1.0f;
    if (alpha == 0.0f)
        return 0;
    Chain c        = chain_like(ir, x);
    Tensor* zero   = chain_fill(&c, 0.0f);
    Tensor* pos    = chain_binary(&c, UOP_CMPLT, zero, x);
    Tensor* inv    = chain_fill(&c, 1.0f / alpha);
    Tensor* scaled = chain_binary(&c, UOP_MUL, x, inv);
    chain_elu_body(&c, x, pos, scaled, alpha);
    return chain_commit(&c, node);
}

/**
 * SOFTSIGN: x / (1 + |x|);  |x| = max(x, -x).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_softsign(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x     = node->inputs[0];
    Chain c       = chain_like(ir, x);
    Tensor* neg   = chain_unary(&c, UOP_NEG, x);
    Tensor* abs_x = chain_binary(&c, UOP_MAX, x, neg);
    Tensor* one   = chain_fill(&c, 1.0f);
    Tensor* denom = chain_binary(&c, UOP_ADD, one, abs_x);
    chain_binary(&c, UOP_DIV, x, denom);
    return chain_commit(&c, node);
}

/**
 * NEG: x * (-1).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_neg(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x         = node->inputs[0];
    Chain c           = chain_like(ir, x);
    Tensor* minus_one = chain_fill_dt(&c, -1.0f, neg_fill_dtype(x->dtype));
    chain_binary(&c, UOP_MUL, x, minus_one);
    return chain_commit(&c, node);
}

/**
 * SUB: a + (b * -1). Same broadcast semantics as the SUB kernel (ADD/MUL share it).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sub(CMLGraph_t ir, struct IRNode* node) {
    if (node->num_inputs < 2)
        return 0;
    Tensor *a = node->inputs[0], *b = node->inputs[1];
    int* os = node->output ? node->output->shape : node->output_shape;
    int on  = node->output ? node->output->ndim : node->output_ndim;
    if (!os)
        return -1;
    Chain c           = chain_like(ir, b);
    Tensor* minus_one = chain_fill_dt(&c, -1.0f, neg_fill_dtype(b->dtype));
    Tensor* neg_b     = chain_binary(&c, UOP_MUL, b, minus_one);
    chain_emit(&c, UOP_ADD, (Tensor*[]){a, neg_b}, 2, NULL, os, on);
    return chain_commit(&c, node);
}

/**
 * FLATTEN: a reshape to the node's (already-computed) output shape.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_flatten(CMLGraph_t ir, struct IRNode* node) {
    Chain c = chain_for(ir, node);
    if (!c.shape || c.ndim <= 0)
        return -1;
    chain_to_shape(&c, UOP_RESHAPE, node->inputs[0], c.shape, c.ndim);
    return chain_commit(&c, node);
}

/**
 * Append an UNFOLD of the last axis into [..., num_windows, ks].
 * @param c (Chain*)
 * @param in (Tensor*)
 * @param ks (int)
 * @param stride (int)
 * @return (Tensor*)
 */
static Tensor* chain_unfold_last(Chain* c, Tensor* in, int ks, int stride) {
    UnfoldParams* up = c->failed ? NULL : cml_malloc(sizeof(UnfoldParams));
    if (!up)
        return chain_push(c, NULL);
    up->kernel_size = ks;
    up->stride      = stride;
    int nd          = in->ndim, out_shape[16];
    for (int i = 0; i < nd - 1; i++)
        out_shape[i] = in->shape[i];
    out_shape[nd - 1] = (in->shape[nd - 1] - ks) / stride + 1;
    out_shape[nd]     = ks;
    Tensor* out       = chain_emit(c, UOP_UNFOLD, &in, 1, up, out_shape, nd + 1);
    if (!out)
        cml_free(up);
    return out;
}

/**
 * Append a FOLD (col2im, adjoint of unfold): [..., nw, ks] -> [..., out_len] scatter-add.
 * @param c (Chain*)
 * @param in (Tensor*)
 * @param ks (int)
 * @param stride (int)
 * @param out_len (int)
 * @return (Tensor*)
 */
static Tensor* chain_fold_last(Chain* c, Tensor* in, int ks, int stride, int out_len) {
    FoldParams* fp = c->failed ? NULL : cml_malloc(sizeof(FoldParams));
    if (!fp)
        return chain_push(c, NULL);
    fp->kernel_size = ks;
    fp->stride      = stride;
    fp->output_len  = out_len;
    int nd          = in->ndim, out_shape[16];
    for (int i = 0; i < nd - 2; i++)
        out_shape[i] = in->shape[i];
    out_shape[nd - 2] = out_len;
    Tensor* out       = chain_emit(c, UOP_FOLD, &in, 1, fp, out_shape, nd - 1);
    if (!out)
        cml_free(fp);
    return out;
}

/**
 * Append a PERMUTE of @p in; out_shape[i] = in->shape[perm[i]].
 * @param c (Chain*)
 * @param in (Tensor*)
 * @param perm (const int*)
 * @return (Tensor*)
 */
static Tensor* chain_permute(Chain* c, Tensor* in, const int* perm) {
    PermuteParams* pp = c->failed ? NULL : cml_malloc(sizeof(PermuteParams));
    if (!pp)
        return chain_push(c, NULL);
    int nd = in->ndim, out_shape[16];
    for (int i = 0; i < nd; i++)
        out_shape[i] = in->shape[perm[i]];
    pp->num_dims = nd;
    pp->perm     = cml_malloc((size_t)nd * sizeof(int));
    if (pp->perm)
        memcpy(pp->perm, perm, (size_t)nd * sizeof(int));
    else
        c->failed = true;
    Tensor* out = chain_emit(c, UOP_PERMUTE, &in, 1, pp, out_shape, nd);
    if (!out) {
        cml_free(pp->perm);
        cml_free(pp);
    }
    return out;
}

/**
 * Append a constant PAD by (before, after) pairs per axis.
 * @param c (Chain*)
 * @param in (Tensor*)
 * @param widths (const int*)
 * @param value (float)
 * @return (Tensor*)
 */
static Tensor* chain_pad(Chain* c, Tensor* in, const int* widths, float value) {
    PadParams* pd = c->failed ? NULL : cml_malloc(sizeof(PadParams));
    if (!pd)
        return chain_push(c, NULL);
    int nd = in->ndim, out_shape[16];
    for (int i = 0; i < nd; i++)
        out_shape[i] = in->shape[i] + widths[2 * i] + widths[2 * i + 1];
    pd->num_dims   = nd;
    pd->mode       = PAD_CONSTANT;
    pd->value      = value;
    pd->pad_widths = cml_malloc(2 * (size_t)nd * sizeof(int));
    if (pd->pad_widths)
        memcpy(pd->pad_widths, widths, 2 * (size_t)nd * sizeof(int));
    else
        c->failed = true;
    Tensor* out = chain_emit(c, UOP_PAD, &in, 1, pd, out_shape, nd);
    if (!out) {
        cml_free(pd->pad_widths);
        cml_free(pd);
    }
    return out;
}

/**
 * Append a SHRINK that removes pad[i] elements from both ends of spatial axis 2 + i.
 * @param c (Chain*)
 * @param in (Tensor*)
 * @param pad (const int*)
 * @return (Tensor*)
 */
static Tensor* chain_crop(Chain* c, Tensor* in, const int* pad) {
    ShrinkParams* sp = c->failed ? NULL : cml_malloc(sizeof(ShrinkParams));
    if (!sp)
        return chain_push(c, NULL);
    int nd       = in->ndim, out_shape[16];
    sp->num_dims = nd;
    sp->starts   = cml_malloc((size_t)nd * sizeof(int));
    sp->ends     = cml_malloc((size_t)nd * sizeof(int));
    if (!sp->starts || !sp->ends)
        c->failed = true;
    for (int i = 0; !c->failed && i < nd; i++) {
        int cut       = i < 2 ? 0 : pad[i - 2];
        sp->starts[i] = cut;
        sp->ends[i]   = in->shape[i] - cut;
        out_shape[i]  = in->shape[i] - 2 * cut;
    }
    Tensor* out = chain_emit(c, UOP_SHRINK, &in, 1, sp, out_shape, nd);
    if (!out) {
        cml_free(sp->starts);
        cml_free(sp->ends);
        cml_free(sp);
    }
    return out;
}

/**
 * Append y + bias, one bias value per channel; returns @p y when no usable bias is given.
 * @param c (Chain*)
 * @param y (Tensor*)
 * @param bias (Tensor*)
 * @return (Tensor*)
 */
static Tensor* chain_add_bias(Chain* c, Tensor* y, Tensor* bias) {
    if (c->failed || !bias || bias->ndim != 1 || bias->shape[0] != y->shape[1])
        return y;
    int per_channel[5] = {1, y->shape[1], 1, 1, 1};
    Tensor* br         = chain_to_shape(c, UOP_RESHAPE, bias, per_channel, y->ndim);
    Tensor* be         = chain_to_shape(c, UOP_EXPAND, br, y->shape, y->ndim);
    return chain_emit(c, UOP_ADD, (Tensor*[]){y, be}, 2, NULL, y->shape, y->ndim);
}

/**
 * Append a reduction of one axis, without keeping it.
 * @param c (Chain*)
 * @param type (UOpType)
 * @param in (Tensor*)
 * @param axis (int)
 * @return (Tensor*)
 */
static Tensor* chain_reduce_axis(Chain* c, UOpType type, Tensor* in, int axis) {
    if (c->failed)
        return NULL;
    int shape[CML_MAX_NDIM], n = 0;
    for (int i = 0; i < in->ndim; i++)
        if (i != axis)
            shape[n++] = in->shape[i];
    ReduceParams rp = {&axis, 1, false};
    return chain_reduce(c, type, in, &rp, false, shape, n);
}

/**
 * Decompose POOL2D into unfold, permute and reduce primitives; returns -1 for unsupported cases.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_pool2d(CMLGraph_t ir, struct IRNode* node) {
    bool is_max = node->type == UOP_MAXPOOL2D;
    Tensor* x   = node->inputs[0];
    if (!x || x->ndim != 4)
        return 0;
    Pool2DParams* p = (Pool2DParams*)node->params;
    if (!p)
        return 0;
    int kh = p->kernel_size[0], kw = p->kernel_size[1];
    int sh = p->stride[0] > 0 ? p->stride[0] : kh;
    int sw = p->stride[1] > 0 ? p->stride[1] : kw;
    int ph = p->padding[0], pw = p->padding[1];
    int dh = p->dilation[0] > 0 ? p->dilation[0] : 1;
    int dw = p->dilation[1] > 0 ? p->dilation[1] : 1;

    if (dh != 1 || dw != 1 || p->ceil_mode)
        return 0;
    if (!is_max && (ph > 0 || pw > 0) && !p->count_include_pad)
        return 0;

    Chain c     = chain_for(ir, node);
    Tensor* cur = x;
    if (ph > 0 || pw > 0)
        cur = chain_pad(&c, cur, (int[]){0, 0, 0, 0, ph, ph, pw, pw}, is_max ? -INFINITY : 0.0f);

    UOpType rtype = is_max ? UOP_MAX_REDUCE : UOP_SUM;
    int n = x->shape[0], ch = x->shape[1], h = x->shape[2] + 2 * ph, w = x->shape[3] + 2 * pw;
    if (kh == sh && kw == sw && h % kh == 0 && w % kw == 0) {
        cur = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){n, ch, h / kh, kh, w}, 5);
        cur = chain_reduce_axis(&c, rtype, cur, 3);
        cur = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){n, ch, h / kh, w / kw, kw}, 5);
        cur = chain_reduce_axis(&c, rtype, cur, 4);
    } else if (sw > kw) {
        cur = chain_unfold_last(&c, cur, kw, sw);
        cur = chain_permute(&c, cur, (int[]){0, 1, 3, 4, 2});
        cur = chain_unfold_last(&c, cur, kh, sh);
        cur = chain_reduce_axis(&c, rtype, cur, 5);
        cur = chain_permute(&c, cur, (int[]){0, 1, 2, 4, 3});
        cur = chain_reduce_axis(&c, rtype, cur, 4);
        cur = chain_permute(&c, cur, (int[]){0, 1, 3, 2});
    } else {
        int used = (w - kw) / sw * sw + kw;
        if (used < w) {
            cur = chain_unfold_last(&c, cur, used, used);
            cur = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){n, ch, h, used}, 4);
        }
        cur = chain_permute(&c, cur, (int[]){0, 1, 3, 2});
        cur = chain_unfold_last(&c, cur, kh, sh);
        cur = chain_reduce_axis(&c, rtype, cur, 4);
        cur = chain_permute(&c, cur, (int[]){0, 1, 3, 2});
        cur = chain_unfold_last(&c, cur, kw, sw);
        cur = chain_reduce_axis(&c, rtype, cur, 4);
    }

    if (!is_max && !c.failed) {
        c.shape     = (int[]){1};
        c.ndim      = 1;
        Tensor* inv = chain_fill(&c, (kh * kw > 0) ? 1.0f / (float)(kh * kw) : 0.0f);
        c.shape     = cur->shape;
        c.ndim      = cur->ndim;
        chain_binary(&c, UOP_MUL, cur, inv);
    }
    return chain_commit(&c, node);
}

/**
 * Decompose CONV3D into im2col plus matmul; returns -1 unless dilation=1.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_conv3d(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Tensor* w    = node->inputs[1];
    Tensor* bias = (node->num_inputs >= 3) ? node->inputs[2] : NULL;
    if (!x || x->ndim != 5 || !w || w->ndim != 5)
        return 0;
    Conv3DParams* p = (Conv3DParams*)node->params;
    if (!p)
        return 0;
    int Cout = w->shape[0], Cin = w->shape[1], kd = w->shape[2], kh = w->shape[3], kw = w->shape[4];
    int sd = p->stride[0] > 0 ? p->stride[0] : 1;
    int sh = p->stride[1] > 0 ? p->stride[1] : 1;
    int sw = p->stride[2] > 0 ? p->stride[2] : 1;
    int pd = p->padding[0], ph = p->padding[1], pw = p->padding[2];
    if (p->dilation[0] != 1 || p->dilation[1] != 1 || p->dilation[2] != 1)
        return 0;
    if (x->shape[1] != Cin)
        return 0;

    int N  = x->shape[0];
    int Dp = x->shape[2], Hp = x->shape[3], Wp = x->shape[4];
    Chain c     = chain_for(ir, node);
    Tensor* cur = x;

    if (pd > 0 || ph > 0 || pw > 0) {
        cur = chain_pad(&c, cur, (int[]){0, 0, 0, 0, pd, pd, ph, ph, pw, pw}, 0.0f);
        Dp += 2 * pd;
        Hp += 2 * ph;
        Wp += 2 * pw;
    }

    int OD = (Dp - kd) / sd + 1, OH = (Hp - kh) / sh + 1, OW = (Wp - kw) / sw + 1;
    int K = Cin * kd * kh * kw, M = OD * OH * OW;

    cur        = chain_unfold_last(&c, cur, kw, sw);
    cur        = chain_permute(&c, cur, (int[]){0, 1, 2, 4, 5, 3});
    cur        = chain_unfold_last(&c, cur, kh, sh);
    cur        = chain_permute(&c, cur, (int[]){0, 1, 3, 4, 5, 6, 2});
    cur        = chain_unfold_last(&c, cur, kd, sd);
    cur        = chain_permute(&c, cur, (int[]){0, 6, 4, 2, 1, 7, 5, 3});
    Tensor* im = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){N * M, K}, 2);

    Tensor* wt = chain_to_shape(&c, UOP_RESHAPE, w, (int[]){Cout, K}, 2);
    wt         = chain_permute(&c, wt, (int[]){1, 0});

    cur = chain_emit(&c, UOP_MATMUL, (Tensor*[]){im, wt}, 2, NULL, (int[]){N * M, Cout}, 2);
    cur = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){N, OD, OH, OW, Cout}, 5);
    cur = chain_permute(&c, cur, (int[]){0, 4, 1, 2, 3});
    chain_add_bias(&c, cur, bias);
    return chain_commit(&c, node);
}

/**
 * Lower CONV_TRANSPOSE2D to matmul plus fold, leaving dilation or output_padding cases alone.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_conv_transpose2d(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Tensor* w    = node->inputs[1];
    Tensor* bias = (node->num_inputs >= 3) ? node->inputs[2] : NULL;
    if (!x || x->ndim != 4 || !w || w->ndim != 4)
        return 0;
    ConvTranspose2DParams* p = (ConvTranspose2DParams*)node->params;
    if (!p)
        return 0;
    int N = x->shape[0], Cin = x->shape[1], H = x->shape[2], W = x->shape[3];
    int Cout = w->shape[1], kh = w->shape[2], kw = w->shape[3];
    int sh = p->stride[0], sw = p->stride[1];
    int ph = p->padding[0], pw = p->padding[1];
    if (p->dilation[0] != 1 || p->dilation[1] != 1)
        return 0;
    if (p->output_padding[0] != 0 || p->output_padding[1] != 0)
        return 0;
    if (x->shape[1] != w->shape[0])
        return 0;

    int OHf = (H - 1) * sh + kh, OWf = (W - 1) * sw + kw;
    if (OHf - 2 * ph <= 0 || OWf - 2 * pw <= 0)
        return 0;

    int rows = N * H * W, cols = Cout * kh * kw;
    Chain c    = chain_for(ir, node);
    Tensor* xr = chain_permute(&c, x, (int[]){0, 2, 3, 1});
    xr         = chain_to_shape(&c, UOP_RESHAPE, xr, (int[]){rows, Cin}, 2);
    Tensor* wr = chain_to_shape(&c, UOP_RESHAPE, w, (int[]){Cin, cols}, 2);

    Tensor* cur = chain_emit(&c, UOP_MATMUL, (Tensor*[]){xr, wr}, 2, NULL, (int[]){rows, cols}, 2);
    cur         = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){N, H, W, Cout, kh, kw}, 6);
    cur         = chain_permute(&c, cur, (int[]){0, 1, 3, 4, 2, 5});
    cur         = chain_fold_last(&c, cur, kw, sw, OWf);
    cur         = chain_permute(&c, cur, (int[]){0, 2, 4, 1, 3});
    cur         = chain_fold_last(&c, cur, kh, sh, OHf);
    cur         = chain_permute(&c, cur, (int[]){0, 1, 3, 2});
    if (ph > 0 || pw > 0)
        cur = chain_crop(&c, cur, p->padding);
    chain_add_bias(&c, cur, bias);
    return chain_commit(&c, node);
}

/**
 * CONV_TRANSPOSE3D → matmul → three separable FOLDs (W,H,D) → shrink → (+bias).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_conv_transpose3d(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x    = node->inputs[0];
    Tensor* w    = node->inputs[1];
    Tensor* bias = (node->num_inputs >= 3) ? node->inputs[2] : NULL;
    if (!x || x->ndim != 5 || !w || w->ndim != 5)
        return 0;
    ConvTranspose3DParams* p = (ConvTranspose3DParams*)node->params;
    if (!p)
        return 0;
    int N = x->shape[0], Cin = x->shape[1], D = x->shape[2], H = x->shape[3], W = x->shape[4];
    int Cout = w->shape[1], kd = w->shape[2], kh = w->shape[3], kw = w->shape[4];
    int sd = p->stride[0], sh = p->stride[1], sw = p->stride[2];
    int pd = p->padding[0], ph = p->padding[1], pw = p->padding[2];
    if (p->dilation[0] != 1 || p->dilation[1] != 1 || p->dilation[2] != 1)
        return 0;
    if (p->output_padding[0] || p->output_padding[1] || p->output_padding[2])
        return 0;
    if (x->shape[1] != w->shape[0])
        return 0;

    int ODf = (D - 1) * sd + kd, OHf = (H - 1) * sh + kh, OWf = (W - 1) * sw + kw;
    if (ODf - 2 * pd <= 0 || OHf - 2 * ph <= 0 || OWf - 2 * pw <= 0)
        return 0;

    int rows = N * D * H * W, cols = Cout * kd * kh * kw;
    Chain c    = chain_for(ir, node);
    Tensor* xr = chain_permute(&c, x, (int[]){0, 2, 3, 4, 1});
    xr         = chain_to_shape(&c, UOP_RESHAPE, xr, (int[]){rows, Cin}, 2);
    Tensor* wr = chain_to_shape(&c, UOP_RESHAPE, w, (int[]){Cin, cols}, 2);

    Tensor* cur = chain_emit(&c, UOP_MATMUL, (Tensor*[]){xr, wr}, 2, NULL, (int[]){rows, cols}, 2);
    cur         = chain_to_shape(&c, UOP_RESHAPE, cur, (int[]){N, D, H, W, Cout, kd, kh, kw}, 8);
    cur         = chain_permute(&c, cur, (int[]){0, 1, 2, 4, 5, 6, 3, 7});
    cur         = chain_fold_last(&c, cur, kw, sw, OWf);
    cur         = chain_permute(&c, cur, (int[]){0, 1, 3, 4, 6, 2, 5});
    cur         = chain_fold_last(&c, cur, kh, sh, OHf);
    cur         = chain_permute(&c, cur, (int[]){0, 2, 4, 5, 1, 3});
    cur         = chain_fold_last(&c, cur, kd, sd, ODf);
    cur         = chain_permute(&c, cur, (int[]){0, 1, 4, 3, 2});
    if (pd > 0 || ph > 0 || pw > 0)
        cur = chain_crop(&c, cur, p->padding);
    chain_add_bias(&c, cur, bias);
    return chain_commit(&c, node);
}

typedef int (*CMLDecomposeFn)(CMLGraph_t ir, struct IRNode* node);
typedef bool (*CMLLowerGuardFn)(const struct IRNode* node);

typedef struct {
    CMLPatternNode* pattern;
    CMLDecomposeFn fn;
    CMLLowerGuardFn guard;
} CMLLowerRule;

static CMLLowerRule g_lower_rules[UOP_COUNT];
static int g_lower_rule_count = 0;
static int g_lower_by_op[UOP_COUNT];
static pthread_once_t g_lower_pm_once = PTHREAD_ONCE_INIT;

/**
 * Allow lowering only when the node needs no gradient.
 * @param node const struct IRNode* candidate node
 * @return bool true if the node may be lowered (no gradient needed)
 */
static bool lower_guard_no_grad(const struct IRNode* node) { return !node->requires_grad; }

/**
 * Keep bool comparisons whole: only the CPU runs them, and it has a direct kernel.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
static bool lower_guard_not_bool(const struct IRNode* node) {
    return !node->output || node->output->dtype != DTYPE_BOOL;
}

/**
 * Keep subtractions within one signed integer dtype whole; multiplying by -1 only adds passes.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
static bool lower_guard_not_int(const struct IRNode* node) {
    DType d = node->num_inputs == 2 ? node->inputs[0]->dtype : DTYPE_FLOAT32;
    return cml_dtype_is_float(neg_fill_dtype(d)) || node->inputs[1]->dtype != d || !node->output ||
           node->output->dtype != d;
}

/**
 * DIV/IDIV/MOD lower through float reciprocals and floors, so only float results may lower.
 * @param node const struct IRNode* candidate node
 * @return bool true if the node's result dtype is floating point
 */
static bool lower_guard_float(const struct IRNode* node) {
    if (node->output)
        return cml_dtype_is_float(node->output->dtype);
    for (int i = 0; i < node->num_inputs && node->inputs; i++)
        if (node->inputs[i] && !cml_dtype_is_float(node->inputs[i]->dtype))
            return false;
    return true;
}

/**
 * Allow a rule only on f32/f16/bf16 outputs, whose float32 constants are exact enough.
 * @param node const struct IRNode*
 * @return bool
 */
static bool lower_guard_f32_class(const struct IRNode* node) {
    DType d = node->output ? node->output->dtype
                           : (node->num_inputs > 0 && node->inputs && node->inputs[0]
                                  ? node->inputs[0]->dtype
                                  : DTYPE_FLOAT32);
    return d == DTYPE_FLOAT32 || d == DTYPE_FLOAT16 || d == DTYPE_BFLOAT16;
}

/**
 * lower_guard_f32_class for a reduction that is NaN, not 0, over no elements.
 * @param node const struct IRNode*
 * @return bool
 */
static bool lower_guard_f32_nonempty(const struct IRNode* node) {
    return lower_guard_f32_class(node) && node->inputs && node->inputs[0] &&
           node->inputs[0]->numel > 0;
}

/**
 * STD keeps its own gradient rule: sqrt(var) would give NaN where the spread is 0.
 * @param node const struct IRNode*
 * @return bool
 */
static bool lower_guard_std(const struct IRNode* node) {
    return lower_guard_f32_nonempty(node) && lower_guard_no_grad(node);
}

/**
 * Allow a rule only on float nodes that need no gradient.
 * @param node const struct IRNode*
 * @return bool
 */
static bool lower_guard_float_no_grad(const struct IRNode* node) {
    return lower_guard_no_grad(node) && lower_guard_float(node);
}

/**
 * Lower convolutions only where the float32 kernels do not apply.
 * @param node const struct IRNode*
 * @return bool
 */
static bool lower_guard_conv(const struct IRNode* node) {
    return !cml_conv_has_f32_kernel(node->inputs[0], node->inputs[1]);
}

/**
 * Register one lowering rewrite rule (op pattern -> decompose emitter).
 * @param op UOpType composite op the rule matches
 * @param fn CMLDecomposeFn emitter that lowers the op to primitive IR
 * @return void
 */
static void lower_rule_register(UOpType op, CMLDecomposeFn fn) {
    g_lower_by_op[op]                         = g_lower_rule_count;
    g_lower_rules[g_lower_rule_count].pattern = cml_pattern_op_any(op);
    g_lower_rules[g_lower_rule_count].fn      = fn;
    g_lower_rules[g_lower_rule_count].guard   = NULL;
    g_lower_rule_count++;
}

/**
 * Build pm_lower once: the registry of op-pattern -> decompose rules.
 * @return void
 */
static void lower_pm_build_once(void) {
    for (int i = 0; i < UOP_COUNT; i++)
        g_lower_by_op[i] = -1;
    lower_rule_register(UOP_NEG, decompose_neg);
    lower_rule_register(UOP_SUB, decompose_sub);
    lower_rule_register(UOP_FLATTEN, decompose_flatten);
    lower_rule_register(UOP_RELU, decompose_relu);
    lower_rule_register(UOP_RELU6, decompose_relu6);
    lower_rule_register(UOP_SILU, decompose_silu);
    lower_rule_register(UOP_GELU, decompose_gelu);
    lower_rule_register(UOP_HARDSWISH, decompose_hardswish);
    lower_rule_register(UOP_SIGMOID, decompose_sigmoid);
    lower_rule_register(UOP_SQUARE, decompose_square);
    lower_rule_register(UOP_RSQRT, decompose_rsqrt);
    lower_rule_register(UOP_ABS, decompose_abs);
    lower_rule_register(UOP_CMPEQ, decompose_cmpeq);
    lower_rule_register(UOP_CMPNE, decompose_cmpne);
    lower_rule_register(UOP_CMPLE, decompose_cmple);
    lower_rule_register(UOP_CMPGT, decompose_cmpgt);
    lower_rule_register(UOP_CMPGE, decompose_cmpge);
    lower_rule_register(UOP_MINIMUM, decompose_minimum);
    lower_rule_register(UOP_COS, decompose_cos);
    lower_rule_register(UOP_TAN, decompose_tan);
    lower_rule_register(UOP_LOG2, decompose_log2);
    lower_rule_register(UOP_EXP2, decompose_exp2);
    lower_rule_register(UOP_LOG10, decompose_log10);
    lower_rule_register(UOP_LOGADDEXP, decompose_logaddexp);
    lower_rule_register(UOP_MOD, decompose_mod);
    lower_rule_register(UOP_IDIV, decompose_idiv);
    lower_rule_register(UOP_COPYSIGN, decompose_copysign);
    lower_rule_register(UOP_SIGN, decompose_sign);
    lower_rule_register(UOP_SINH, decompose_sinh);
    lower_rule_register(UOP_COSH, decompose_cosh);
    lower_rule_register(UOP_ATANH, decompose_atanh);
    lower_rule_register(UOP_MAXPOOL2D, decompose_pool2d);
    lower_rule_register(UOP_AVGPOOL2D, decompose_pool2d);
    lower_rule_register(UOP_CONV3D, decompose_conv3d);
    lower_rule_register(UOP_CONV_TRANSPOSE2D, decompose_conv_transpose2d);
    lower_rule_register(UOP_CONV_TRANSPOSE3D, decompose_conv_transpose3d);
    lower_rule_register(UOP_MEAN, decompose_mean);
    lower_rule_register(UOP_VAR, decompose_var);
    lower_rule_register(UOP_STD, decompose_std);
    lower_rule_register(UOP_MIN_REDUCE, decompose_min_reduce);
    lower_rule_register(UOP_LOGICAL_NOT, decompose_logical_not);
    lower_rule_register(UOP_LOGICAL_AND, decompose_logical_binary);
    lower_rule_register(UOP_LOGICAL_OR, decompose_logical_binary);
    lower_rule_register(UOP_CLAMP, decompose_clamp);
    lower_rule_register(UOP_ELU, decompose_elu);
    lower_rule_register(UOP_SELU, decompose_selu);
    lower_rule_register(UOP_CELU, decompose_celu);
    lower_rule_register(UOP_SOFTSIGN, decompose_softsign);
    static const UOpType compares[] = {UOP_CMPEQ, UOP_CMPNE, UOP_CMPLE, UOP_CMPGT, UOP_CMPGE};
    for (size_t i = 0; i < sizeof(compares) / sizeof(compares[0]); i++)
        g_lower_rules[g_lower_by_op[compares[i]]].guard = lower_guard_not_bool;
    g_lower_rules[g_lower_by_op[UOP_SUB]].guard              = lower_guard_not_int;
    g_lower_rules[g_lower_by_op[UOP_SIGN]].guard             = lower_guard_no_grad;
    g_lower_rules[g_lower_by_op[UOP_ABS]].guard              = lower_guard_no_grad;
    g_lower_rules[g_lower_by_op[UOP_SIGMOID]].guard          = lower_guard_float_no_grad;
    g_lower_rules[g_lower_by_op[UOP_AVGPOOL2D]].guard        = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_MEAN]].guard             = lower_guard_f32_class;
    g_lower_rules[g_lower_by_op[UOP_VAR]].guard              = lower_guard_f32_nonempty;
    g_lower_rules[g_lower_by_op[UOP_STD]].guard              = lower_guard_std;
    g_lower_rules[g_lower_by_op[UOP_IDIV]].guard             = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_MOD]].guard              = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_MIN_REDUCE]].guard       = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_CONV3D]].guard           = lower_guard_conv;
    g_lower_rules[g_lower_by_op[UOP_CONV_TRANSPOSE2D]].guard = lower_guard_conv;
    g_lower_rules[g_lower_by_op[UOP_CONV_TRANSPOSE3D]].guard = lower_guard_conv;
}

/**
 * Build the lowering rule table exactly once across threads.
 * @return void
 */
static void lower_pm_build(void) { pthread_once(&g_lower_pm_once, lower_pm_build_once); }

/**
 * Find the decompose emitter whose lowering rule matches @p node, or NULL.
 * @param ir CMLGraph_t graph the node lives in
 * @param node struct IRNode* node to lower
 * @return CMLDecomposeFn matched emitter, or NULL when no rule applies
 */
static CMLDecomposeFn lower_pm_match(CMLGraph_t ir, struct IRNode* node) {
    if ((int)node->type < 0 || (int)node->type >= UOP_COUNT)
        return NULL;
    int ri = g_lower_by_op[node->type];
    if (ri < 0)
        return NULL;
    const CMLLowerRule* rule = &g_lower_rules[ri];
    CMLMatchResult mr        = {0};
    if (cml_pattern_match(ir, rule->pattern, node, &mr) && (!rule->guard || rule->guard(node)))
        return rule->fn;
    return NULL;
}

/**
 * Append the per-channel or per-group mean of a view as a [K] tensor.
 * @param c (Chain*)
 * @param v (Tensor*) - [N, C, S] pooled over the batch, or [K, L]
 * @return (Tensor*)
 */
static Tensor* chain_stat_mean(Chain* c, Tensor* v) {
    int last  = v ? v->ndim - 1 : 0;
    Tensor* m = chain_reduce_axis(c, UOP_MEAN, v, last);
    return last == 2 ? chain_reduce_axis(c, UOP_MEAN, m, 0) : m;
}

/**
 * Rewrite the forward part of a CHANNEL_NORM node with primitive ops.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int expand_channel_norm(CMLGraph_t ir, struct IRNode* node) {
    const ChannelNormUOpParams* p = node->params;
    if (p->part == CHANNEL_NORM_SUMS || p->part == CHANNEL_NORM_DX)
        return 0;
    Tensor* x    = node->inputs[0];
    int channels = x->shape[1], groups = p->groups;
    int slots   = groups ? x->shape[0] * groups : channels;
    int run     = (int)(x->numel / (size_t)(groups ? slots : x->shape[0] * channels));
    int wide[3] = {groups ? slots : x->shape[0], groups ? run : channels, run};
    int stat[3] = {groups ? slots : 1, groups ? 1 : channels, 1};
    int ndim    = groups ? 2 : 3;
    Chain c     = {.ir = ir, .shape = wide, .ndim = ndim};
    Tensor* v   = chain_to_shape(&c, UOP_RESHAPE, x, wide, ndim);
    if (p->part != CHANNEL_NORM_APPLY) {
        node->requires_grad = node->output->requires_grad = x->requires_grad;
        if (p->part == CHANNEL_NORM_VAR) {
            Tensor* d = chain_binary(&c, UOP_SUB, v,
                                     chain_to_shape(&c, UOP_RESHAPE, node->inputs[1], stat, ndim));
            v         = chain_binary(&c, UOP_MUL, d, d);
        }
        chain_stat_mean(&c, v);
        return chain_commit(&c, node);
    }
    Tensor* mean = chain_to_shape(&c, UOP_RESHAPE, node->inputs[1], stat, ndim);
    Tensor* var  = chain_to_shape(&c, UOP_RESHAPE, node->inputs[2], stat, ndim);
    Tensor* eps  = chain_push(&c, insert_fill_node(ir, (int[]){1}, 1, p->eps, DTYPE_FLOAT32));
    Tensor* std  = chain_emit(&c, UOP_ADD, (Tensor*[]){var, eps}, 2, NULL, stat, ndim);
    std          = chain_emit(&c, UOP_SQRT, &std, 1, NULL, stat, ndim);
    Tensor* y    = chain_binary(&c, UOP_DIV, chain_binary(&c, UOP_SUB, v, mean), std);
    y            = chain_to_shape(&c, UOP_RESHAPE, y, x->shape, x->ndim);
    if (node->num_inputs > 3) {
        int affine[CML_MAX_NDIM] = {1, channels};
        for (int i = 2; i < x->ndim; i++)
            affine[i] = 1;
        c.shape       = x->shape;
        c.ndim        = x->ndim;
        Tensor* gamma = chain_to_shape(&c, UOP_RESHAPE, node->inputs[3], affine, x->ndim);
        Tensor* beta  = chain_to_shape(&c, UOP_RESHAPE, node->inputs[4], affine, x->ndim);
        chain_binary(&c, UOP_ADD, chain_binary(&c, UOP_MUL, gamma, y), beta);
    }
    return chain_commit(&c, node);
}

/**
 * Run one lowering on a node, dropping what it built when it fails.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param prev (struct IRNode**) - the node before it; advanced past the node or its replacement
 * @param fn (CMLDecomposeFn) - NULL leaves the node alone
 * @return (bool) - true when the node was replaced
 */
static bool lower_node(CMLGraph_t ir, struct IRNode* node, struct IRNode** prev,
                       CMLDecomposeFn fn) {
    g_lowering_src     = node;
    g_lowering_prev    = *prev;
    g_last_chain_tail  = NULL;
    g_pending_n        = 0;
    int counter_before = g_decompose_counter;
    bool failed        = false;
    if (fn) {
        bool grad_mode = autograd_is_grad_enabled();
        if (!node->requires_grad)
            autograd_set_grad_mode(false);
        failed = fn(ir, node) != 0;
        autograd_set_grad_mode(grad_mode);
        if (failed) {
            LOG_WARNING("Failed to decompose op type %d", node->type);
            pending_discard(ir);
        }
    }
    *prev             = g_last_chain_tail ? g_last_chain_tail : node;
    g_pending_n       = 0;
    g_lowering_src    = NULL;
    g_lowering_prev   = NULL;
    g_last_chain_tail = NULL;
    return !failed && g_decompose_counter != counter_before;
}

/**
 * Rewrite CPU-only normalization nodes with primitive ops, for code that writes graphs out.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_expand_channel_norms(CMLGraph_t ir) {
    struct IRNode *prev = NULL, *next;
    for (struct IRNode* node = ir->head; node; node = next) {
        next = node->next;
        lower_node(ir, node, &prev, node->type == UOP_CHANNEL_NORM ? expand_channel_norm : NULL);
    }
    retired_flush(ir, NULL);
}

/**
 * Lower composite ops after `before` to a fixpoint, since some rules emit further composites.
 * @param ir (CMLGraph_t)
 * @param before (struct IRNode*) - node preceding the first one to lower, NULL for the head
 * @return (int)
 */
static int decompose_scan(CMLGraph_t ir, struct IRNode* before) {
    LOG_DEBUG("Running IR decomposition pass");
    lower_pm_build();

    const int MAX_PASSES = 24;
    for (int pass = 0; pass < MAX_PASSES; pass++) {
        int lowered         = 0;
        struct IRNode* node = before ? before->next : ir->head;
        struct IRNode* prev = before;

        while (node) {
            struct IRNode* next = node->next;
            CMLDecomposeFn dfn  = cml_ir_node_host_fused(node) ? NULL : lower_pm_match(ir, node);
            lowered += lower_node(ir, node, &prev, dfn);
            node = next;
        }

        if (lowered == 0)
            break;
    }

    retired_flush(ir, before);
    ir->is_decomposed       = true;
    ir->decomposed_frontier = ir->tail;
    LOG_DEBUG("IR decomposition pass complete");
    return 0;
}

/**
 * Decompose the whole graph to primitives (no-op if already decomposed).
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_decompose(CMLGraph_t ir) {
    if (!ir)
        return -1;
    if (!ir->is_decomposed)
        return ir->head ? decompose_scan(ir, NULL) : 0;
    if (cml_ir_decompose_pending(ir))
        return decompose_scan(ir, ir->decomposed_frontier);
    return 0;
}

/**
 * Whether nodes appended since the last lowering pass still await lowering.
 * @param ir (CMLGraph_t)
 * @return (bool)
 */
bool cml_ir_decompose_pending(CMLGraph_t ir) {
    if (!ir || !ir->head)
        return false;
    if (!ir->is_decomposed)
        return true;
    return ir->decomposed_frontier && ir->decomposed_frontier != ir->tail;
}

/**
 * Decompose only the subgraph starting at `start` (used for incremental lowering).
 * @param ir (CMLGraph_t)
 * @param start (struct IRNode*)
 * @return (int)
 */
int cml_ir_decompose_from(CMLGraph_t ir, struct IRNode* start) {
    if (!ir)
        return -1;
    if (!start)
        return 0;
    struct IRNode* before = NULL;
    for (struct IRNode* n = ir->head; n && n != start; n = n->next)
        before = n;
    return decompose_scan(ir, before);
}
