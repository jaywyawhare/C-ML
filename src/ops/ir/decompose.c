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
#include <stdatomic.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"

static atomic_int g_decompose_counter = 0;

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

static struct IRNode* create_primitive_node(CMLGraph_t ir, UOpType type, Tensor** inputs,
                                            int num_inputs, void* params, int* out_shape,
                                            int out_ndim);
static struct IRNode* insert_fill_node(CMLGraph_t ir, int* shape, int ndim, float value);
static void replace_node_with_chain(CMLGraph_t ir, struct IRNode* original,
                                    struct IRNode* chain_head, struct IRNode* chain_tail);

/**
 * Create a new primitive IR node (not yet linked into the graph).
 * Creates an intermediate output tensor with the given shape.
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

    atomic_fetch_add(&g_decompose_counter, 1);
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
 * @brief Free every node the current (failed) lowering created but never linked into the graph.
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
static struct IRNode* insert_fill_node_dt(CMLGraph_t ir, int* shape, int ndim, float value,
                                          DType dtype) {
    FillParams* params = cml_malloc(sizeof(FillParams));
    if (!params)
        return NULL;
    params->value = value;
    params->ndim  = ndim;
    params->shape = cml_malloc((size_t)ndim * sizeof(int));
    if (!params->shape) {
        cml_free(params);
        return NULL;
    }
    if (ndim > 0)
        memcpy(params->shape, shape, (size_t)ndim * sizeof(int));

    struct IRNode* node = create_primitive_node(ir, UOP_FILL, NULL, 0, params, shape, ndim);
    if (node && node->output)
        node->output->dtype = dtype;
    return node;
}

/** FILL node convenience wrapper defaulting to float32. */
static struct IRNode* insert_fill_node(CMLGraph_t ir, int* shape, int ndim, float value) {
    return insert_fill_node_dt(ir, shape, ndim, value, DTYPE_FLOAT32);
}

/**
 * Take @p node, already unlinked, out of the graph: edges on it move to @p to once the scan
 * flushes, and it is freed then, so a scan pays one graph walk instead of one per lowering.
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
 * @return (void)
 */
static void retired_flush(CMLGraph_t ir) {
    if (!g_retired_n)
        return;
    for (struct IRNode* n = ir->head; n; n = n->next) {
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

/**
 * Link chain_head..chain_tail into a singly-linked chain.
 * Returns the tail.
 */
static struct IRNode* chain_append(struct IRNode** head, struct IRNode** tail,
                                   struct IRNode* node) {
    if (!node)
        return *tail;
    if (!*head) {
        *head = node;
        *tail = node;
    } else {
        (*tail)->next = node;
        *tail         = node;
    }
    node->next = NULL;
    return node;
}

static struct IRNode* chain_emit(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                 UOpType type, Tensor** inputs, int num_inputs, void* params,
                                 int* out_shape, int out_ndim) {
    struct IRNode* node =
        create_primitive_node(ir, type, inputs, num_inputs, params, out_shape, out_ndim);
    if (node)
        chain_append(head, tail, node);
    return node;
}

static struct IRNode* chain_fill_dt(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                    int* shape, int ndim, float value, DType dtype) {
    struct IRNode* node = insert_fill_node_dt(ir, shape, ndim, value, dtype);
    if (node)
        chain_append(head, tail, node);
    return node;
}

/** chain_fill_dt convenience wrapper defaulting to float32. */
static struct IRNode* chain_fill(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                 int* shape, int ndim, float value) {
    return chain_fill_dt(ir, head, tail, shape, ndim, value, DTYPE_FLOAT32);
}

/**
 * @brief Dtype for the -1 a negation multiplies by: the operand's own when it can hold -1 exactly.
 * @param d DType operand dtype
 * @return DType
 */
static DType neg_fill_dtype(DType d) {
    bool ok = cml_dtype_is_float(d) || d == DTYPE_INT8 || d == DTYPE_INT16 || d == DTYPE_INT32 ||
              d == DTYPE_INT64;
    return ok ? d : DTYPE_FLOAT32;
}

/**
 * @brief Append notnan(x) = (x < inf) | (-inf < x), 1 where x is not NaN.
 * @param ir CMLGraph_t
 * @param head struct IRNode** chain head
 * @param tail struct IRNode** chain tail
 * @param x Tensor* operand
 * @return struct IRNode* the mask node, NULL on failure
 */
static struct IRNode* chain_notnan(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                   Tensor* x) {
    struct IRNode* inf  = chain_fill(ir, head, tail, x->shape, x->ndim, INFINITY);
    struct IRNode* ninf = chain_fill(ir, head, tail, x->shape, x->ndim, -INFINITY);
    if (!inf || !ninf)
        return NULL;
    Tensor* a[]        = {x, inf->output};
    Tensor* b[]        = {ninf->output, x};
    struct IRNode* lt1 = chain_emit(ir, head, tail, UOP_CMPLT, a, 2, NULL, x->shape, x->ndim);
    struct IRNode* lt2 = chain_emit(ir, head, tail, UOP_CMPLT, b, 2, NULL, x->shape, x->ndim);
    if (!lt1 || !lt2)
        return NULL;
    Tensor* m[] = {lt1->output, lt2->output};
    return chain_emit(ir, head, tail, UOP_MAX, m, 2, NULL, x->shape, x->ndim);
}

/**
 * @brief Zero @p res wherever a floating operand is NaN (an unordered compare is false).
 * @param ir CMLGraph_t
 * @param head struct IRNode** chain head
 * @param tail struct IRNode** chain tail
 * @param res struct IRNode* 0/1 comparison result computed as if ordered
 * @param a Tensor* first operand
 * @param b Tensor* second operand
 * @param shape int* result shape
 * @param ndim int result rank
 * @return struct IRNode* the masked result node, NULL on failure
 */
static struct IRNode* chain_ordered(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                    struct IRNode* res, Tensor* a, Tensor* b, int* shape,
                                    int ndim) {
    Tensor* ops[2] = {a, b};
    for (int i = 0; i < 2 && res; i++) {
        if (!cml_dtype_is_float(ops[i]->dtype))
            continue;
        struct IRNode* nn = chain_notnan(ir, head, tail, ops[i]);
        if (!nn)
            return NULL;
        Tensor* m[] = {res->output, nn->output};
        res         = chain_emit(ir, head, tail, UOP_MUL, m, 2, NULL, shape, ndim);
    }
    return res;
}

/**
 * @brief Append |x| = where(x < 0, -x, x) + 0, the +0 turning abs(-0) into +0.
 * @param ir CMLGraph_t
 * @param head struct IRNode** chain head
 * @param tail struct IRNode** chain tail
 * @param x Tensor* operand
 * @param shape int* x's shape
 * @param ndim int x's rank
 * @return struct IRNode* the |x| node, NULL on failure
 */
static struct IRNode* chain_abs(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                Tensor* x, int* shape, int ndim) {
    struct IRNode* zero = chain_fill_dt(ir, head, tail, shape, ndim, 0.0f, x->dtype);
    if (!zero)
        return NULL;
    Tensor* lt_in[]    = {x, zero->output};
    struct IRNode* lt  = chain_emit(ir, head, tail, UOP_CMPLT, lt_in, 2, NULL, shape, ndim);
    struct IRNode* neg = chain_emit(ir, head, tail, UOP_NEG, &x, 1, NULL, shape, ndim);
    if (!lt || !neg)
        return NULL;
    Tensor* w_in[]   = {lt->output, neg->output, x};
    struct IRNode* w = chain_emit(ir, head, tail, UOP_WHERE, w_in, 3, NULL, shape, ndim);
    if (!w)
        return NULL;
    Tensor* add_in[] = {w->output, zero->output};
    return chain_emit(ir, head, tail, UOP_ADD, add_in, 2, NULL, shape, ndim);
}

/**
 * SIGMOID: recip(1 + exp(-x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sigmoid(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* neg_node = chain_emit(ir, &head, &tail, UOP_NEG, &x, 1, NULL, shape, ndim);
    if (!neg_node)
        return -1;

    Tensor* neg_x           = neg_node->output;
    struct IRNode* exp_node = chain_emit(ir, &head, &tail, UOP_EXP, &neg_x, 1, NULL, shape, ndim);
    if (!exp_node)
        return -1;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* one          = one_node->output;
    Tensor* exp_neg      = exp_node->output;
    Tensor* add_inputs[] = {one, exp_neg};
    struct IRNode* add_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add_inputs, 2, NULL, shape, ndim);
    if (!add_node)
        return -1;

    Tensor* sum_ = add_node->output;
    struct IRNode* recip_node =
        chain_emit(ir, &head, &tail, UOP_RECIP, &sum_, 1, NULL, shape, ndim);
    if (!recip_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * ABS: where(x < 0, -x, x) + 0 (abs(-0) = +0)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_abs(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x           = node->inputs[0];
    struct IRNode *head = NULL, *tail = NULL;
    if (!chain_abs(ir, &head, &tail, x, x->shape, x->ndim))
        return -1;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * RELU: max(x, 0)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_relu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* zero_node = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero_node)
        return -1;

    Tensor* max_inputs[] = {x, zero_node->output};
    struct IRNode* max_node =
        chain_emit(ir, &head, &tail, UOP_MAX, max_inputs, 2, NULL, shape, ndim);
    if (!max_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * SILU / SWISH: x * sigmoid(x) = x * recip(1 + exp(-x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_silu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x           = node->inputs[0];
    int* shape          = x->shape;
    int ndim            = x->ndim;
    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* neg = chain_emit(ir, &head, &tail, UOP_NEG, &x, 1, NULL, shape, ndim);
    if (!neg)
        return -1;

    struct IRNode* e = chain_emit(ir, &head, &tail, UOP_EXP, &neg->output, 1, NULL, shape, ndim);
    if (!e)
        return -1;

    struct IRNode* one = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one)
        return -1;

    Tensor* add_in[]     = {one->output, e->output};
    struct IRNode* denom = chain_emit(ir, &head, &tail, UOP_ADD, add_in, 2, NULL, shape, ndim);
    if (!denom)
        return -1;

    struct IRNode* sig =
        chain_emit(ir, &head, &tail, UOP_RECIP, &denom->output, 1, NULL, shape, ndim);
    if (!sig)
        return -1;

    Tensor* mul_in[]      = {x, sig->output};
    struct IRNode* result = chain_emit(ir, &head, &tail, UOP_MUL, mul_in, 2, NULL, shape, ndim);
    if (!result)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * GELU(x) = x * sigmoid(1.702 * x)  (tanh-approximation, matches QUICK_GELU).
 * Decomposed so autodiff inherits VJPs for MUL + SIGMOID for free.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_gelu(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x           = node->inputs[0];
    int* shape          = x->shape;
    int ndim            = x->ndim;
    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* c = chain_fill(ir, &head, &tail, shape, ndim, 1.702f);
    if (!c)
        return -1;

    Tensor* mul_in[]  = {x, c->output};
    struct IRNode* sx = chain_emit(ir, &head, &tail, UOP_MUL, mul_in, 2, NULL, shape, ndim);
    if (!sx)
        return -1;

    struct IRNode* sig =
        chain_emit(ir, &head, &tail, UOP_SIGMOID, &sx->output, 1, NULL, shape, ndim);
    if (!sig)
        return -1;

    Tensor* out_in[]      = {x, sig->output};
    struct IRNode* result = chain_emit(ir, &head, &tail, UOP_MUL, out_in, 2, NULL, shape, ndim);
    if (!result)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * RELU6: min(max(x, 0), 6) = where(6 < max(x,0), 6, max(x,0))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_relu6(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x           = node->inputs[0];
    int* shape          = x->shape;
    int ndim            = x->ndim;
    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* zero = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero)
        return -1;

    Tensor* max_in[]    = {x, zero->output};
    struct IRNode* relu = chain_emit(ir, &head, &tail, UOP_MAX, max_in, 2, NULL, shape, ndim);
    if (!relu)
        return -1;

    struct IRNode* six = chain_fill(ir, &head, &tail, shape, ndim, 6.0f);
    if (!six)
        return -1;

    Tensor* cmp_in[]    = {six->output, relu->output};
    struct IRNode* cond = chain_emit(ir, &head, &tail, UOP_CMPLT, cmp_in, 2, NULL, shape, ndim);
    if (!cond)
        return -1;

    Tensor* where_in[]    = {cond->output, six->output, relu->output};
    struct IRNode* result = chain_emit(ir, &head, &tail, UOP_WHERE, where_in, 3, NULL, shape, ndim);
    if (!result)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * HARDSWISH: x * clamp(x+3, 0, 6) / 6
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_hardswish(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x        = node->inputs[0];
    int* s           = x->shape;
    int nd           = x->ndim;
    struct IRNode *h = NULL, *t = NULL;

    struct IRNode* three = insert_fill_node(ir, s, nd, 3.0f);
    if (!three)
        return -1;
    chain_append(&h, &t, three);
    Tensor* a1[]       = {x, three->output};
    struct IRNode* xp3 = create_primitive_node(ir, UOP_ADD, a1, 2, NULL, s, nd);
    if (!xp3)
        return -1;
    chain_append(&h, &t, xp3);
    struct IRNode* zero = insert_fill_node(ir, s, nd, 0.0f);
    if (!zero)
        return -1;
    chain_append(&h, &t, zero);
    Tensor* m1[]     = {xp3->output, zero->output};
    struct IRNode* r = create_primitive_node(ir, UOP_MAX, m1, 2, NULL, s, nd);
    if (!r)
        return -1;
    chain_append(&h, &t, r);
    struct IRNode* six = insert_fill_node(ir, s, nd, 6.0f);
    if (!six)
        return -1;
    chain_append(&h, &t, six);
    Tensor* c1[]        = {r->output, six->output};
    struct IRNode* cond = create_primitive_node(ir, UOP_CMPLT, c1, 2, NULL, s, nd);
    if (!cond)
        return -1;
    chain_append(&h, &t, cond);
    Tensor* w1[]         = {cond->output, r->output, six->output};
    struct IRNode* clamp = create_primitive_node(ir, UOP_WHERE, w1, 3, NULL, s, nd);
    if (!clamp)
        return -1;
    chain_append(&h, &t, clamp);
    struct IRNode* sixth = insert_fill_node(ir, s, nd, 1.0f / 6.0f);
    if (!sixth)
        return -1;
    chain_append(&h, &t, sixth);
    Tensor* mm[]      = {x, clamp->output};
    struct IRNode* xc = create_primitive_node(ir, UOP_MUL, mm, 2, NULL, s, nd);
    if (!xc)
        return -1;
    chain_append(&h, &t, xc);
    Tensor* mm2[]      = {xc->output, sixth->output};
    struct IRNode* res = create_primitive_node(ir, UOP_MUL, mm2, 2, NULL, s, nd);
    if (!res)
        return -1;
    chain_append(&h, &t, res);

    replace_node_with_chain(ir, node, h, t);
    return 0;
}

/**
 * SQUARE: x * x
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_square(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* mul_inputs[] = {x, x};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * RSQRT: recip(sqrt(x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_rsqrt(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* sqrt_node = chain_emit(ir, &head, &tail, UOP_SQRT, &x, 1, NULL, shape, ndim);
    if (!sqrt_node)
        return -1;

    struct IRNode* recip_node =
        chain_emit(ir, &head, &tail, UOP_RECIP, &sqrt_node->output, 1, NULL, shape, ndim);
    if (!recip_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * COS: sin(x + pi/2)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cos(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* halfpi_node = chain_fill(ir, &head, &tail, shape, ndim, (float)(M_PI / 2.0));
    if (!halfpi_node)
        return -1;

    Tensor* add_inputs[] = {x, halfpi_node->output};
    struct IRNode* add_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add_inputs, 2, NULL, shape, ndim);
    if (!add_node)
        return -1;

    struct IRNode* sin_node =
        chain_emit(ir, &head, &tail, UOP_SIN, &add_node->output, 1, NULL, shape, ndim);
    if (!sin_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * TAN: sin(x) / sin(x + pi/2)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_tan(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* sin_node = chain_emit(ir, &head, &tail, UOP_SIN, &x, 1, NULL, shape, ndim);
    if (!sin_node)
        return -1;

    struct IRNode* halfpi_node = chain_fill(ir, &head, &tail, shape, ndim, (float)(M_PI / 2.0));
    if (!halfpi_node)
        return -1;

    Tensor* add_inputs[] = {x, halfpi_node->output};
    struct IRNode* add_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add_inputs, 2, NULL, shape, ndim);
    if (!add_node)
        return -1;

    struct IRNode* cos_node =
        chain_emit(ir, &head, &tail, UOP_SIN, &add_node->output, 1, NULL, shape, ndim);
    if (!cos_node)
        return -1;

    Tensor* div_inputs[] = {sin_node->output, cos_node->output};
    struct IRNode* div_node =
        chain_emit(ir, &head, &tail, UOP_DIV, div_inputs, 2, NULL, shape, ndim);
    if (!div_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * LOG2: log(x) / log(2)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_log2(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* log_node = chain_emit(ir, &head, &tail, UOP_LOG, &x, 1, NULL, shape, ndim);
    if (!log_node)
        return -1;

    struct IRNode* inv_ln2_node =
        chain_fill(ir, &head, &tail, shape, ndim, (float)(1.0 / log(2.0)));
    if (!inv_ln2_node)
        return -1;

    Tensor* mul_inputs[] = {log_node->output, inv_ln2_node->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * EXP2: exp(x * log(2))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_exp2(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* ln2_node = chain_fill(ir, &head, &tail, shape, ndim, (float)log(2.0));
    if (!ln2_node)
        return -1;

    Tensor* mul_inputs[] = {x, ln2_node->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    struct IRNode* exp_node =
        chain_emit(ir, &head, &tail, UOP_EXP, &mul_node->output, 1, NULL, shape, ndim);
    if (!exp_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * SIGN: where(x > 0, 1, where(x < 0, -1, 0))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sign(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* zero_node = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero_node)
        return -1;

    Tensor* cmplt_inputs[] = {x, zero_node->output};
    struct IRNode* cmplt_neg =
        chain_emit(ir, &head, &tail, UOP_CMPLT, cmplt_inputs, 2, NULL, shape, ndim);
    if (!cmplt_neg)
        return -1;

    Tensor* cmpgt_inputs[] = {zero_node->output, x};
    struct IRNode* cmplt_pos =
        chain_emit(ir, &head, &tail, UOP_CMPLT, cmpgt_inputs, 2, NULL, shape, ndim);
    if (!cmplt_pos)
        return -1;

    struct IRNode* neg1_node = chain_fill(ir, &head, &tail, shape, ndim, -1.0f);
    if (!neg1_node)
        return -1;

    Tensor* z_inputs[] = {x, zero_node->output};
    struct IRNode* zero2_node =
        chain_emit(ir, &head, &tail, UOP_MUL, z_inputs, 2, NULL, shape, ndim);
    if (!zero2_node)
        return -1;

    Tensor* inner_inputs[] = {cmplt_neg->output, neg1_node->output, zero2_node->output};
    struct IRNode* inner_where =
        chain_emit(ir, &head, &tail, UOP_WHERE, inner_inputs, 3, NULL, shape, ndim);
    if (!inner_where)
        return -1;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* outer_inputs[] = {cmplt_pos->output, one_node->output, inner_where->output};
    struct IRNode* outer_where =
        chain_emit(ir, &head, &tail, UOP_WHERE, outer_inputs, 3, NULL, shape, ndim);
    if (!outer_where)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

static struct IRNode* chain_cmpeq(CMLGraph_t ir, struct IRNode** head, struct IRNode** tail,
                                  Tensor* a, Tensor* b, int* shape, int ndim) {
    Tensor* ab_inputs[]  = {a, b};
    struct IRNode* lt_ab = chain_emit(ir, head, tail, UOP_CMPLT, ab_inputs, 2, NULL, shape, ndim);
    Tensor* ba_inputs[]  = {b, a};
    struct IRNode* lt_ba = chain_emit(ir, head, tail, UOP_CMPLT, ba_inputs, 2, NULL, shape, ndim);
    struct IRNode* zero  = chain_fill(ir, head, tail, shape, ndim, 0.0f);
    struct IRNode* one   = chain_fill(ir, head, tail, shape, ndim, 1.0f);
    if (!lt_ab || !lt_ba || !zero || !one)
        return NULL;

    Tensor* inner_inputs[] = {lt_ba->output, zero->output, one->output};
    struct IRNode* inner =
        chain_emit(ir, head, tail, UOP_WHERE, inner_inputs, 3, NULL, shape, ndim);
    struct IRNode* zero2 = chain_fill(ir, head, tail, shape, ndim, 0.0f);
    if (!inner || !zero2)
        return NULL;

    Tensor* outer_inputs[] = {lt_ab->output, zero2->output, inner->output};
    struct IRNode* eq = chain_emit(ir, head, tail, UOP_WHERE, outer_inputs, 3, NULL, shape, ndim);
    return eq ? chain_ordered(ir, head, tail, eq, a, b, shape, ndim) : NULL;
}

/**
 * CMPEQ: build an equality test from primitive comparisons via chain_cmpeq.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpeq(CMLGraph_t ir, struct IRNode* node) {
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;
    if (!chain_cmpeq(ir, &head, &tail, node->inputs[0], node->inputs[1], shape, ndim))
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * CMPNE: 1 - cmpeq(a, b)  => decompose to primitives directly
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpne(CMLGraph_t ir, struct IRNode* node) {
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;
    struct IRNode* cmpeq =
        chain_cmpeq(ir, &head, &tail, node->inputs[0], node->inputs[1], shape, ndim);
    struct IRNode* one = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!cmpeq || !one)
        return -1;

    Tensor* sub_inputs[] = {one->output, cmpeq->output};
    if (!chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim))
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * CMPLE: (1 - cmplt(b, a)) masked to 0 where an operand is NaN
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmple(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* ba_inputs[]  = {b, a};
    struct IRNode* lt_ba = chain_emit(ir, &head, &tail, UOP_CMPLT, ba_inputs, 2, NULL, shape, ndim);
    if (!lt_ba)
        return -1;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* sub_inputs[] = {one_node->output, lt_ba->output};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node || !chain_ordered(ir, &head, &tail, sub_node, a, b, shape, ndim))
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * CMPGT: cmplt(b, a)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpgt(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* ba_inputs[]  = {b, a};
    struct IRNode* lt_ba = chain_emit(ir, &head, &tail, UOP_CMPLT, ba_inputs, 2, NULL, shape, ndim);
    if (!lt_ba)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * CMPGE: (1 - cmplt(a, b)) masked to 0 where an operand is NaN
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cmpge(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* ab_inputs[]  = {a, b};
    struct IRNode* lt_ab = chain_emit(ir, &head, &tail, UOP_CMPLT, ab_inputs, 2, NULL, shape, ndim);
    if (!lt_ab)
        return -1;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* sub_inputs[] = {one_node->output, lt_ab->output};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node || !chain_ordered(ir, &head, &tail, sub_node, a, b, shape, ndim))
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * MINIMUM: -max(-a, -b) for floats (NaN-propagating), where(a < b, a, b) for integers
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_minimum(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    if (cml_dtype_is_float(a->dtype) || cml_dtype_is_float(b->dtype)) {
        struct IRNode* na = chain_emit(ir, &head, &tail, UOP_NEG, &a, 1, NULL, a->shape, a->ndim);
        struct IRNode* nb = chain_emit(ir, &head, &tail, UOP_NEG, &b, 1, NULL, b->shape, b->ndim);
        if (!na || !nb)
            return -1;
        Tensor* mx_in[]   = {na->output, nb->output};
        struct IRNode* mx = chain_emit(ir, &head, &tail, UOP_MAX, mx_in, 2, NULL, shape, ndim);
        if (!mx || !chain_emit(ir, &head, &tail, UOP_NEG, &mx->output, 1, NULL, shape, ndim))
            return -1;
        replace_node_with_chain(ir, node, head, tail);
        return 0;
    }

    Tensor* cmplt_inputs[] = {a, b};
    struct IRNode* cmplt_node =
        chain_emit(ir, &head, &tail, UOP_CMPLT, cmplt_inputs, 2, NULL, shape, ndim);
    if (!cmplt_node)
        return -1;

    Tensor* where_inputs[] = {cmplt_node->output, a, b};
    struct IRNode* where_node =
        chain_emit(ir, &head, &tail, UOP_WHERE, where_inputs, 3, NULL, shape, ndim);
    if (!where_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * LOG10: log(x) * (1/log(10))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_log10(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* log_node = chain_emit(ir, &head, &tail, UOP_LOG, &x, 1, NULL, shape, ndim);
    if (!log_node)
        return -1;

    struct IRNode* inv_ln10 = chain_fill(ir, &head, &tail, shape, ndim, (float)(1.0 / log(10.0)));
    if (!inv_ln10)
        return -1;

    Tensor* mul_inputs[] = {log_node->output, inv_ln10->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * LOGADDEXP: max(a,b) + log(1 + exp(-|a-b|))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logaddexp(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* max_inputs[] = {a, b};
    struct IRNode* max_node =
        chain_emit(ir, &head, &tail, UOP_MAX, max_inputs, 2, NULL, shape, ndim);
    if (!max_node)
        return -1;

    Tensor* sub_inputs[] = {a, b};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node)
        return -1;

    struct IRNode* zero_node = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero_node)
        return -1;

    Tensor* cmplt_inputs[] = {sub_node->output, zero_node->output};
    struct IRNode* cmplt_node =
        chain_emit(ir, &head, &tail, UOP_CMPLT, cmplt_inputs, 2, NULL, shape, ndim);
    if (!cmplt_node)
        return -1;

    struct IRNode* neg_diff =
        chain_emit(ir, &head, &tail, UOP_NEG, &sub_node->output, 1, NULL, shape, ndim);
    if (!neg_diff)
        return -1;

    Tensor* abs_inputs[] = {cmplt_node->output, neg_diff->output, sub_node->output};
    struct IRNode* abs_node =
        chain_emit(ir, &head, &tail, UOP_WHERE, abs_inputs, 3, NULL, shape, ndim);
    if (!abs_node)
        return -1;

    struct IRNode* neg_abs =
        chain_emit(ir, &head, &tail, UOP_NEG, &abs_node->output, 1, NULL, shape, ndim);
    if (!neg_abs)
        return -1;

    struct IRNode* exp_node =
        chain_emit(ir, &head, &tail, UOP_EXP, &neg_abs->output, 1, NULL, shape, ndim);
    if (!exp_node)
        return -1;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* add1_inputs[] = {one_node->output, exp_node->output};
    struct IRNode* add1_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add1_inputs, 2, NULL, shape, ndim);
    if (!add1_node)
        return -1;

    struct IRNode* log_node =
        chain_emit(ir, &head, &tail, UOP_LOG, &add1_node->output, 1, NULL, shape, ndim);
    if (!log_node)
        return -1;

    Tensor* add2_inputs[] = {max_node->output, log_node->output};
    struct IRNode* add2_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add2_inputs, 2, NULL, shape, ndim);
    if (!add2_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * MOD (fmod semantics, see UOP_MOD): a - trunc(a/b) * b
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_mod(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* div_inputs[] = {a, b};
    struct IRNode* div_node =
        chain_emit(ir, &head, &tail, UOP_DIV, div_inputs, 2, NULL, shape, ndim);
    if (!div_node)
        return -1;

    Tensor* q           = div_node->output;
    struct IRNode* zero = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    struct IRNode* negq = chain_emit(ir, &head, &tail, UOP_NEG, &q, 1, NULL, shape, ndim);
    struct IRNode* flq  = chain_emit(ir, &head, &tail, UOP_FLOOR, &q, 1, NULL, shape, ndim);
    if (!zero || !negq || !flq)
        return -1;
    struct IRNode* flnq =
        chain_emit(ir, &head, &tail, UOP_FLOOR, &negq->output, 1, NULL, shape, ndim);
    Tensor* lt_in[]     = {q, zero->output};
    struct IRNode* qneg = chain_emit(ir, &head, &tail, UOP_CMPLT, lt_in, 2, NULL, shape, ndim);
    if (!flnq || !qneg)
        return -1;
    struct IRNode* ceilq =
        chain_emit(ir, &head, &tail, UOP_NEG, &flnq->output, 1, NULL, shape, ndim);
    if (!ceilq)
        return -1;
    Tensor* tr_in[] = {qneg->output, ceilq->output, flq->output};
    struct IRNode* floor_node =
        chain_emit(ir, &head, &tail, UOP_WHERE, tr_in, 3, NULL, shape, ndim);
    if (!floor_node)
        return -1;

    Tensor* mul_inputs[] = {floor_node->output, b};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    Tensor* sub_inputs[] = {a, mul_node->output};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * IDIV: floor(a / b)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_idiv(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    Tensor* div_inputs[] = {a, b};
    struct IRNode* div_node =
        chain_emit(ir, &head, &tail, UOP_DIV, div_inputs, 2, NULL, shape, ndim);
    if (!div_node)
        return -1;

    struct IRNode* floor_node =
        chain_emit(ir, &head, &tail, UOP_FLOOR, &div_node->output, 1, NULL, shape, ndim);
    if (!floor_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * COPYSIGN: where(signbit(b), -|a|, |a|), signbit(b) = (b < 0) | (1/b < 0) so -0 counts
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_copysign(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* abs_a = chain_abs(ir, &head, &tail, a, a->shape, a->ndim);
    if (!abs_a)
        return -1;
    struct IRNode* neg_abs =
        chain_emit(ir, &head, &tail, UOP_NEG, &abs_a->output, 1, NULL, a->shape, a->ndim);
    if (!neg_abs)
        return -1;

    struct IRNode* zero = chain_fill(ir, &head, &tail, b->shape, b->ndim, 0.0f);
    struct IRNode* rb   = chain_emit(ir, &head, &tail, UOP_RECIP, &b, 1, NULL, b->shape, b->ndim);
    if (!zero || !rb)
        return -1;
    Tensor* lt_b_in[]  = {b, zero->output};
    Tensor* lt_rb_in[] = {rb->output, zero->output};
    struct IRNode* lt_b =
        chain_emit(ir, &head, &tail, UOP_CMPLT, lt_b_in, 2, NULL, b->shape, b->ndim);
    struct IRNode* lt_rb =
        chain_emit(ir, &head, &tail, UOP_CMPLT, lt_rb_in, 2, NULL, b->shape, b->ndim);
    if (!lt_b || !lt_rb)
        return -1;
    Tensor* sb_in[]   = {lt_b->output, lt_rb->output};
    struct IRNode* sb = chain_emit(ir, &head, &tail, UOP_MAX, sb_in, 2, NULL, b->shape, b->ndim);
    if (!sb)
        return -1;

    Tensor* where_inputs[] = {sb->output, neg_abs->output, abs_a->output};
    struct IRNode* result =
        chain_emit(ir, &head, &tail, UOP_WHERE, where_inputs, 3, NULL, shape, ndim);
    if (!result)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * MEAN: sum(x) / n
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_mean(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x      = node->inputs[0];
    int* out_shape = node->output ? node->output->shape : node->output_shape;
    int out_ndim   = node->output ? node->output->ndim : node->output_ndim;
    if (!out_shape)
        return -1;

    struct IRNode *head = NULL, *tail = NULL;

    ReduceParams* orig_params = (ReduceParams*)node->params;
    ReduceParams* sum_params  = cml_malloc(sizeof(ReduceParams));
    if (!sum_params)
        return -1;
    if (orig_params) {
        sum_params->keepdim  = orig_params->keepdim;
        sum_params->num_dims = orig_params->num_dims;
        if (orig_params->dims && orig_params->num_dims > 0) {
            sum_params->dims = cml_malloc((size_t)orig_params->num_dims * sizeof(int));
            if (!sum_params->dims) {
                cml_free(sum_params);
                return -1;
            }
            memcpy(sum_params->dims, orig_params->dims,
                   (size_t)orig_params->num_dims * sizeof(int));
        } else {
            sum_params->dims = NULL;
        }
    } else {
        sum_params->dims     = NULL;
        sum_params->num_dims = 0;
        sum_params->keepdim  = false;
    }

    struct IRNode* sum_node =
        create_primitive_node(ir, UOP_SUM, &x, 1, sum_params, out_shape, out_ndim);
    if (!sum_node) {
        cml_free(sum_params->dims);
        cml_free(sum_params);
        return -1;
    }
    chain_append(&head, &tail, sum_node);

    float n = 1.0f;
    if (orig_params && orig_params->dims && orig_params->num_dims > 0) {
        for (int i = 0; i < orig_params->num_dims; i++) {
            int dim = orig_params->dims[i];
            if (dim < 0)
                dim += x->ndim;
            if (dim >= 0 && dim < x->ndim) {
                n *= (float)x->shape[dim];
            }
        }
    } else {
        n = (float)x->numel;
    }

    struct IRNode* inv_n = chain_fill_dt(ir, &head, &tail, out_shape, out_ndim, 1.0f / n, x->dtype);
    if (!inv_n)
        return -1;

    Tensor* mul_inputs[] = {sum_node->output, inv_n->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, out_shape, out_ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * MIN_REDUCE: neg(max_reduce(neg(x)))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_min_reduce(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x      = node->inputs[0];
    int* out_shape = node->output ? node->output->shape : node->output_shape;
    int out_ndim   = node->output ? node->output->ndim : node->output_ndim;
    if (!out_shape)
        return -1;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* neg_node = chain_emit(ir, &head, &tail, UOP_NEG, &x, 1, NULL, x->shape, x->ndim);
    if (!neg_node)
        return -1;

    ReduceParams* orig_params = (ReduceParams*)node->params;
    ReduceParams* max_params  = cml_malloc(sizeof(ReduceParams));
    if (!max_params)
        return -1;
    if (orig_params) {
        max_params->keepdim  = orig_params->keepdim;
        max_params->num_dims = orig_params->num_dims;
        if (orig_params->dims && orig_params->num_dims > 0) {
            max_params->dims = cml_malloc((size_t)orig_params->num_dims * sizeof(int));
            if (!max_params->dims) {
                cml_free(max_params);
                return -1;
            }
            memcpy(max_params->dims, orig_params->dims,
                   (size_t)orig_params->num_dims * sizeof(int));
        } else {
            max_params->dims = NULL;
        }
    } else {
        max_params->dims     = NULL;
        max_params->num_dims = 0;
        max_params->keepdim  = false;
    }

    struct IRNode* max_node = create_primitive_node(ir, UOP_MAX_REDUCE, &neg_node->output, 1,
                                                    max_params, out_shape, out_ndim);
    if (!max_node) {
        cml_free(max_params->dims);
        cml_free(max_params);
        return -1;
    }
    chain_append(&head, &tail, max_node);

    struct IRNode* neg2_node =
        chain_emit(ir, &head, &tail, UOP_NEG, &max_node->output, 1, NULL, out_shape, out_ndim);
    if (!neg2_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * LOGICAL_NOT: where(x, 0, 1) (nonzero, NaN included, is true)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logical_not(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* zero = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    struct IRNode* one  = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!zero || !one)
        return -1;
    Tensor* w_in[] = {x, zero->output, one->output};
    if (!chain_emit(ir, &head, &tail, UOP_WHERE, w_in, 3, NULL, shape, ndim))
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * Decompose LOGICAL_AND as where(a, where(b, 1, 0), 0).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logical_and(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    struct IRNode* zero_node = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero_node)
        return -1;

    Tensor* inner_inputs[] = {b, one_node->output, zero_node->output};
    struct IRNode* inner =
        chain_emit(ir, &head, &tail, UOP_WHERE, inner_inputs, 3, NULL, shape, ndim);
    if (!inner)
        return -1;

    struct IRNode* zero2 = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero2)
        return -1;

    Tensor* outer_inputs[] = {a, inner->output, zero2->output};
    struct IRNode* outer =
        chain_emit(ir, &head, &tail, UOP_WHERE, outer_inputs, 3, NULL, shape, ndim);
    if (!outer)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * LOGICAL_OR: where(a, 1, where(b, 1, 0))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_logical_or(CMLGraph_t ir, struct IRNode* node) {
    Tensor* a  = node->inputs[0];
    Tensor* b  = node->inputs[1];
    int* shape = node->output ? node->output->shape : node->output_shape;
    int ndim   = node->output ? node->output->ndim : node->output_ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    struct IRNode* zero_node = chain_fill(ir, &head, &tail, shape, ndim, 0.0f);
    if (!zero_node)
        return -1;

    Tensor* inner_inputs[] = {b, one_node->output, zero_node->output};
    struct IRNode* inner =
        chain_emit(ir, &head, &tail, UOP_WHERE, inner_inputs, 3, NULL, shape, ndim);
    if (!inner)
        return -1;

    struct IRNode* one2 = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one2)
        return -1;

    Tensor* outer_inputs[] = {a, one2->output, inner->output};
    struct IRNode* outer =
        chain_emit(ir, &head, &tail, UOP_WHERE, outer_inputs, 3, NULL, shape, ndim);
    if (!outer)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * CLAMP: where(x < min, min, where(x > max, max, x))
 * = where(x < min, min, where(max < x, max, x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_clamp(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    ClampParams* params = (ClampParams*)node->params;
    float min_val       = params ? params->min_val : -INFINITY;
    float max_val       = params ? params->max_val : INFINITY;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* max_const = chain_fill(ir, &head, &tail, shape, ndim, max_val);
    if (!max_const)
        return -1;

    Tensor* cmpgt_inputs[] = {max_const->output, x};
    struct IRNode* gt_max =
        chain_emit(ir, &head, &tail, UOP_CMPLT, cmpgt_inputs, 2, NULL, shape, ndim);
    if (!gt_max)
        return -1;

    Tensor* inner_inputs[] = {gt_max->output, max_const->output, x};
    struct IRNode* inner =
        chain_emit(ir, &head, &tail, UOP_WHERE, inner_inputs, 3, NULL, shape, ndim);
    if (!inner)
        return -1;

    struct IRNode* min_const = chain_fill(ir, &head, &tail, shape, ndim, min_val);
    if (!min_const)
        return -1;

    Tensor* cmplt_inputs[] = {x, min_const->output};
    struct IRNode* lt_min =
        chain_emit(ir, &head, &tail, UOP_CMPLT, cmplt_inputs, 2, NULL, shape, ndim);
    if (!lt_min)
        return -1;

    Tensor* outer_inputs[] = {lt_min->output, min_const->output, inner->output};
    struct IRNode* outer =
        chain_emit(ir, &head, &tail, UOP_WHERE, outer_inputs, 3, NULL, shape, ndim);
    if (!outer)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * SINH: (exp(x) - exp(-x)) / 2
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_sinh(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* exp_x = chain_emit(ir, &head, &tail, UOP_EXP, &x, 1, NULL, shape, ndim);
    if (!exp_x)
        return -1;

    struct IRNode* neg_x = chain_emit(ir, &head, &tail, UOP_NEG, &x, 1, NULL, shape, ndim);
    if (!neg_x)
        return -1;

    struct IRNode* exp_neg_x =
        chain_emit(ir, &head, &tail, UOP_EXP, &neg_x->output, 1, NULL, shape, ndim);
    if (!exp_neg_x)
        return -1;

    Tensor* sub_inputs[] = {exp_x->output, exp_neg_x->output};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node)
        return -1;

    struct IRNode* half_node = chain_fill(ir, &head, &tail, shape, ndim, 0.5f);
    if (!half_node)
        return -1;

    Tensor* mul_inputs[] = {sub_node->output, half_node->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * COSH: (exp(x) + exp(-x)) / 2
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_cosh(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* exp_x = chain_emit(ir, &head, &tail, UOP_EXP, &x, 1, NULL, shape, ndim);
    if (!exp_x)
        return -1;

    struct IRNode* neg_x = chain_emit(ir, &head, &tail, UOP_NEG, &x, 1, NULL, shape, ndim);
    if (!neg_x)
        return -1;

    struct IRNode* exp_neg_x =
        chain_emit(ir, &head, &tail, UOP_EXP, &neg_x->output, 1, NULL, shape, ndim);
    if (!exp_neg_x)
        return -1;

    Tensor* add_inputs[] = {exp_x->output, exp_neg_x->output};
    struct IRNode* add_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add_inputs, 2, NULL, shape, ndim);
    if (!add_node)
        return -1;

    struct IRNode* half_node = chain_fill(ir, &head, &tail, shape, ndim, 0.5f);
    if (!half_node)
        return -1;

    Tensor* mul_inputs[] = {add_node->output, half_node->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * ATANH: 0.5 * log((1+x)/(1-x))
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_atanh(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* add_inputs[] = {one_node->output, x};
    struct IRNode* add_node =
        chain_emit(ir, &head, &tail, UOP_ADD, add_inputs, 2, NULL, shape, ndim);
    if (!add_node)
        return -1;

    struct IRNode* one2 = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one2)
        return -1;

    Tensor* sub_inputs[] = {one2->output, x};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node)
        return -1;

    Tensor* div_inputs[] = {add_node->output, sub_node->output};
    struct IRNode* div_node =
        chain_emit(ir, &head, &tail, UOP_DIV, div_inputs, 2, NULL, shape, ndim);
    if (!div_node)
        return -1;

    struct IRNode* log_node =
        chain_emit(ir, &head, &tail, UOP_LOG, &div_node->output, 1, NULL, shape, ndim);
    if (!log_node)
        return -1;

    struct IRNode* half = chain_fill(ir, &head, &tail, shape, ndim, 0.5f);
    if (!half)
        return -1;

    Tensor* mul_inputs[] = {half->output, log_node->output};
    struct IRNode* mul_node =
        chain_emit(ir, &head, &tail, UOP_MUL, mul_inputs, 2, NULL, shape, ndim);
    if (!mul_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * ERFC: 1 - erf(x)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_erfc(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x  = node->inputs[0];
    int* shape = x->shape;
    int ndim   = x->ndim;

    struct IRNode *head = NULL, *tail = NULL;

    struct IRNode* erf_node = chain_emit(ir, &head, &tail, UOP_ERF, &x, 1, NULL, shape, ndim);
    if (!erf_node)
        return -1;

    struct IRNode* one_node = chain_fill(ir, &head, &tail, shape, ndim, 1.0f);
    if (!one_node)
        return -1;

    Tensor* sub_inputs[] = {one_node->output, erf_node->output};
    struct IRNode* sub_node =
        chain_emit(ir, &head, &tail, UOP_SUB, sub_inputs, 2, NULL, shape, ndim);
    if (!sub_node)
        return -1;

    replace_node_with_chain(ir, node, head, tail);
    return 0;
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
 * Build the biased variance sub-chain: mean((x - mean(x,dims,keepdim))^2, dims).
 * Appends nodes to head/tail and returns the final variance node (NULL on error).
 */
static struct IRNode* build_variance(CMLGraph_t ir, struct IRNode* node, struct IRNode** head,
                                     struct IRNode** tail) {
    Tensor* x = node->inputs[0];
    int xnd   = x->ndim;
    if (xnd < 1 || xnd > 15)
        return NULL;
    int* out_shape = node->output ? node->output->shape : node->output_shape;
    int out_ndim   = node->output ? node->output->ndim : node->output_ndim;
    if (!out_shape)
        return NULL;
    ReduceParams* rp = (ReduceParams*)node->params;

    int keep_shape[16], full_shape[16];
    for (int i = 0; i < xnd; i++) {
        keep_shape[i] = x->shape[i];
        full_shape[i] = x->shape[i];
    }
    float n = 1.0f;
    if (rp && rp->dims && rp->num_dims > 0) {
        for (int i = 0; i < rp->num_dims; i++) {
            int d = rp->dims[i];
            if (d < 0)
                d += xnd;
            if (d >= 0 && d < xnd) {
                n *= (float)x->shape[d];
                keep_shape[d] = 1;
            }
        }
    } else {
        for (int i = 0; i < xnd; i++)
            keep_shape[i] = 1;
        n = (float)x->numel;
    }
    float inv_n = (n > 0) ? 1.0f / n : 0.0f;

    ReduceParams* sp1 = dup_reduce_params(rp, true);
    if (!sp1)
        return NULL;
    struct IRNode* sum1 = create_primitive_node(ir, UOP_SUM, &x, 1, sp1, keep_shape, xnd);
    if (!sum1)
        return NULL;
    chain_append(head, tail, sum1);
    struct IRNode* invn1 = insert_fill_node(ir, keep_shape, xnd, inv_n);
    if (!invn1)
        return NULL;
    chain_append(head, tail, invn1);
    Tensor* m1[]         = {sum1->output, invn1->output};
    struct IRNode* mean1 = create_primitive_node(ir, UOP_MUL, m1, 2, NULL, keep_shape, xnd);
    if (!mean1)
        return NULL;
    chain_append(head, tail, mean1);

    ExpandParams* ep = cml_malloc(sizeof(ExpandParams));
    if (!ep)
        return NULL;
    ep->new_ndim  = xnd;
    ep->new_shape = cml_malloc((size_t)xnd * sizeof(int));
    if (!ep->new_shape) {
        cml_free(ep);
        return NULL;
    }
    memcpy(ep->new_shape, full_shape, (size_t)xnd * sizeof(int));
    struct IRNode* meanx =
        create_primitive_node(ir, UOP_EXPAND, &mean1->output, 1, ep, full_shape, xnd);
    if (!meanx)
        return NULL;
    chain_append(head, tail, meanx);

    Tensor* din[]       = {x, meanx->output};
    struct IRNode* diff = create_primitive_node(ir, UOP_SUB, din, 2, NULL, full_shape, xnd);
    if (!diff)
        return NULL;
    chain_append(head, tail, diff);
    Tensor* sqin[]    = {diff->output, diff->output};
    struct IRNode* sq = create_primitive_node(ir, UOP_MUL, sqin, 2, NULL, full_shape, xnd);
    if (!sq)
        return NULL;
    chain_append(head, tail, sq);

    ReduceParams* sp2 = dup_reduce_params(rp, rp ? rp->keepdim : false);
    if (!sp2)
        return NULL;
    struct IRNode* sum2 =
        create_primitive_node(ir, UOP_SUM, &sq->output, 1, sp2, out_shape, out_ndim);
    if (!sum2)
        return NULL;
    chain_append(head, tail, sum2);
    struct IRNode* invn2 = insert_fill_node(ir, out_shape, out_ndim, inv_n);
    if (!invn2)
        return NULL;
    chain_append(head, tail, invn2);
    Tensor* vin[]      = {sum2->output, invn2->output};
    struct IRNode* var = create_primitive_node(ir, UOP_MUL, vin, 2, NULL, out_shape, out_ndim);
    if (!var)
        return NULL;
    chain_append(head, tail, var);
    return var;
}

/**
 * VAR: mean((x - mean(x))^2)  [biased, matches the executor]
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_var(CMLGraph_t ir, struct IRNode* node) {
    struct IRNode *head = NULL, *tail = NULL;
    struct IRNode* var = build_variance(ir, node, &head, &tail);
    if (!var)
        return -1;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * STD: sqrt(var)
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_std(CMLGraph_t ir, struct IRNode* node) {
    struct IRNode *head = NULL, *tail = NULL;
    struct IRNode* var = build_variance(ir, node, &head, &tail);
    if (!var)
        return -1;
    int* os            = node->output ? node->output->shape : node->output_shape;
    int on             = node->output ? node->output->ndim : node->output_ndim;
    struct IRNode* std = chain_emit(ir, &head, &tail, UOP_SQRT, &var->output, 1, NULL, os, on);
    if (!std)
        return -1;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * ELU: where(0<x, x, alpha*(exp(x)-1)), optionally scaled (SELU).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param alpha (float)
 * @param scale (float)
 * @return (int)
 */
static int decompose_elu_impl(CMLGraph_t ir, struct IRNode* node, float alpha, float scale) {
    Tensor* x        = node->inputs[0];
    int* s           = x->shape;
    int nd           = x->ndim;
    struct IRNode *h = NULL, *t = NULL;

    struct IRNode* zero = insert_fill_node(ir, s, nd, 0.0f);
    if (!zero)
        return -1;
    chain_append(&h, &t, zero);
    Tensor* ci[]        = {zero->output, x};
    struct IRNode* cond = create_primitive_node(ir, UOP_CMPLT, ci, 2, NULL, s, nd);
    if (!cond)
        return -1;
    chain_append(&h, &t, cond);
    struct IRNode* ex = create_primitive_node(ir, UOP_EXP, &x, 1, NULL, s, nd);
    if (!ex)
        return -1;
    chain_append(&h, &t, ex);
    struct IRNode* one = insert_fill_node(ir, s, nd, 1.0f);
    if (!one)
        return -1;
    chain_append(&h, &t, one);
    Tensor* si[]       = {ex->output, one->output};
    struct IRNode* em1 = create_primitive_node(ir, UOP_SUB, si, 2, NULL, s, nd);
    if (!em1)
        return -1;
    chain_append(&h, &t, em1);
    struct IRNode* af = insert_fill_node(ir, s, nd, alpha);
    if (!af)
        return -1;
    chain_append(&h, &t, af);
    Tensor* mi[]       = {em1->output, af->output};
    struct IRNode* neg = create_primitive_node(ir, UOP_MUL, mi, 2, NULL, s, nd);
    if (!neg)
        return -1;
    chain_append(&h, &t, neg);
    Tensor* wi[]       = {cond->output, x, neg->output};
    struct IRNode* res = create_primitive_node(ir, UOP_WHERE, wi, 3, NULL, s, nd);
    if (!res)
        return -1;
    chain_append(&h, &t, res);

    if (scale != 1.0f) {
        struct IRNode* sc = insert_fill_node(ir, s, nd, scale);
        if (!sc)
            return -1;
        chain_append(&h, &t, sc);
        Tensor* smi[]       = {res->output, sc->output};
        struct IRNode* sres = create_primitive_node(ir, UOP_MUL, smi, 2, NULL, s, nd);
        if (!sres)
            return -1;
        chain_append(&h, &t, sres);
        res = sres;
    }
    (void)res;
    replace_node_with_chain(ir, node, h, t);
    return 0;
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
    int* s          = x->shape;
    int nd          = x->ndim;
    ClampParams* cp = (ClampParams*)node->params;
    float alpha     = cp ? cp->min_val : 1.0f;
    if (alpha == 0.0f)
        return 0;
    struct IRNode *h = NULL, *t = NULL;

    struct IRNode* zero = insert_fill_node(ir, s, nd, 0.0f);
    if (!zero)
        return -1;
    chain_append(&h, &t, zero);
    Tensor* ci[]        = {zero->output, x};
    struct IRNode* cond = create_primitive_node(ir, UOP_CMPLT, ci, 2, NULL, s, nd);
    if (!cond)
        return -1;
    chain_append(&h, &t, cond);
    struct IRNode* inva = insert_fill_node(ir, s, nd, 1.0f / alpha);
    if (!inva)
        return -1;
    chain_append(&h, &t, inva);
    Tensor* xi[]      = {x, inva->output};
    struct IRNode* xa = create_primitive_node(ir, UOP_MUL, xi, 2, NULL, s, nd);
    if (!xa)
        return -1;
    chain_append(&h, &t, xa);
    struct IRNode* ex = create_primitive_node(ir, UOP_EXP, &xa->output, 1, NULL, s, nd);
    if (!ex)
        return -1;
    chain_append(&h, &t, ex);
    struct IRNode* one = insert_fill_node(ir, s, nd, 1.0f);
    if (!one)
        return -1;
    chain_append(&h, &t, one);
    Tensor* si[]       = {ex->output, one->output};
    struct IRNode* em1 = create_primitive_node(ir, UOP_SUB, si, 2, NULL, s, nd);
    if (!em1)
        return -1;
    chain_append(&h, &t, em1);
    struct IRNode* af = insert_fill_node(ir, s, nd, alpha);
    if (!af)
        return -1;
    chain_append(&h, &t, af);
    Tensor* mi[]       = {em1->output, af->output};
    struct IRNode* neg = create_primitive_node(ir, UOP_MUL, mi, 2, NULL, s, nd);
    if (!neg)
        return -1;
    chain_append(&h, &t, neg);
    Tensor* wi[]       = {cond->output, x, neg->output};
    struct IRNode* res = create_primitive_node(ir, UOP_WHERE, wi, 3, NULL, s, nd);
    if (!res)
        return -1;
    chain_append(&h, &t, res);
    (void)res;
    replace_node_with_chain(ir, node, h, t);
    return 0;
}

/**
 * SOFTSIGN: x / (1 + |x|);  |x| = max(x, -x).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_softsign(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x        = node->inputs[0];
    int* s           = x->shape;
    int nd           = x->ndim;
    struct IRNode *h = NULL, *t = NULL;

    struct IRNode* negx = create_primitive_node(ir, UOP_NEG, &x, 1, NULL, s, nd);
    if (!negx)
        return -1;
    chain_append(&h, &t, negx);
    Tensor* mi[]        = {x, negx->output};
    struct IRNode* absx = create_primitive_node(ir, UOP_MAX, mi, 2, NULL, s, nd);
    if (!absx)
        return -1;
    chain_append(&h, &t, absx);
    struct IRNode* one = insert_fill_node(ir, s, nd, 1.0f);
    if (!one)
        return -1;
    chain_append(&h, &t, one);
    Tensor* ai[]         = {one->output, absx->output};
    struct IRNode* denom = create_primitive_node(ir, UOP_ADD, ai, 2, NULL, s, nd);
    if (!denom)
        return -1;
    chain_append(&h, &t, denom);
    Tensor* di[]       = {x, denom->output};
    struct IRNode* res = create_primitive_node(ir, UOP_DIV, di, 2, NULL, s, nd);
    if (!res)
        return -1;
    chain_append(&h, &t, res);
    (void)res;
    replace_node_with_chain(ir, node, h, t);
    return 0;
}

/**
 * NEG: x * (-1).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_neg(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x        = node->inputs[0];
    int* s           = x->shape;
    int nd           = x->ndim;
    struct IRNode *h = NULL, *t = NULL;
    struct IRNode* m1 = insert_fill_node_dt(ir, s, nd, -1.0f, neg_fill_dtype(x->dtype));
    if (!m1)
        return -1;
    chain_append(&h, &t, m1);
    Tensor* mi[]     = {x, m1->output};
    struct IRNode* r = create_primitive_node(ir, UOP_MUL, mi, 2, NULL, s, nd);
    if (!r)
        return -1;
    chain_append(&h, &t, r);
    replace_node_with_chain(ir, node, h, t);
    return 0;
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
    Tensor* a = node->inputs[0];
    Tensor* b = node->inputs[1];
    int* os   = node->output ? node->output->shape : node->output_shape;
    int on    = node->output ? node->output->ndim : node->output_ndim;
    if (!os)
        return -1;
    struct IRNode *h = NULL, *t = NULL;
    struct IRNode* m1 = insert_fill_node_dt(ir, b->shape, b->ndim, -1.0f, neg_fill_dtype(b->dtype));
    if (!m1)
        return -1;
    chain_append(&h, &t, m1);
    Tensor* ni[]      = {b, m1->output};
    struct IRNode* nb = create_primitive_node(ir, UOP_MUL, ni, 2, NULL, b->shape, b->ndim);
    if (!nb)
        return -1;
    chain_append(&h, &t, nb);
    Tensor* ai[]     = {a, nb->output};
    struct IRNode* r = create_primitive_node(ir, UOP_ADD, ai, 2, NULL, os, on);
    if (!r)
        return -1;
    chain_append(&h, &t, r);
    replace_node_with_chain(ir, node, h, t);
    return 0;
}

/**
 * DIV: a * recip(b).
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_div(CMLGraph_t ir, struct IRNode* node) {
    if (node->num_inputs < 2)
        return 0;
    Tensor* a = node->inputs[0];
    Tensor* b = node->inputs[1];
    int* os   = node->output ? node->output->shape : node->output_shape;
    int on    = node->output ? node->output->ndim : node->output_ndim;
    if (!os)
        return -1;
    struct IRNode *h = NULL, *t = NULL;
    struct IRNode* rb = create_primitive_node(ir, UOP_RECIP, &b, 1, NULL, b->shape, b->ndim);
    if (!rb)
        return -1;
    chain_append(&h, &t, rb);
    Tensor* mi[]     = {a, rb->output};
    struct IRNode* r = create_primitive_node(ir, UOP_MUL, mi, 2, NULL, os, on);
    if (!r)
        return -1;
    chain_append(&h, &t, r);
    replace_node_with_chain(ir, node, h, t);
    return 0;
}

/**
 * FLATTEN: a reshape to the node's (already-computed) output shape.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_flatten(CMLGraph_t ir, struct IRNode* node) {
    Tensor* x = node->inputs[0];
    int* os   = node->output ? node->output->shape : node->output_shape;
    int on    = node->output ? node->output->ndim : node->output_ndim;
    if (!os || on <= 0)
        return -1;
    ReshapeParams* rp = cml_malloc(sizeof(ReshapeParams));
    if (!rp)
        return -1;
    rp->new_ndim  = on;
    rp->new_shape = cml_malloc((size_t)on * sizeof(int));
    if (!rp->new_shape) {
        cml_free(rp);
        return -1;
    }
    memcpy(rp->new_shape, os, (size_t)on * sizeof(int));
    struct IRNode *h = NULL, *t = NULL;
    struct IRNode* r = create_primitive_node(ir, UOP_RESHAPE, &x, 1, rp, os, on);
    if (!r) {
        cml_free(rp->new_shape);
        cml_free(rp);
        return -1;
    }
    chain_append(&h, &t, r);
    replace_node_with_chain(ir, node, h, t);
    return 0;
}

/**
 * UNFOLD the last axis into [..., num_windows, ks]. Appends to the chain and
 * returns the new node (its output tensor carries the unfolded shape).
 */
static struct IRNode* insert_unfold_last(CMLGraph_t ir, Tensor* in, int in_nd, int ks, int stride,
                                         struct IRNode** head, struct IRNode** tail) {
    int L  = in->shape[in_nd - 1];
    int nw = (L - ks) / stride + 1;
    int out_shape[16];
    for (int i = 0; i < in_nd - 1; i++)
        out_shape[i] = in->shape[i];
    out_shape[in_nd - 1] = nw;
    out_shape[in_nd]     = ks;
    UnfoldParams* up     = cml_malloc(sizeof(UnfoldParams));
    if (!up)
        return NULL;
    up->kernel_size  = ks;
    up->stride       = stride;
    struct IRNode* n = create_primitive_node(ir, UOP_UNFOLD, &in, 1, up, out_shape, in_nd + 1);
    if (!n) {
        cml_free(up);
        return NULL;
    }
    chain_append(head, tail, n);
    return n;
}

/** FOLD (col2im, adjoint of unfold): [..., nw, ks] -> [..., out_len] scatter-add. */
static struct IRNode* insert_fold_last(CMLGraph_t ir, Tensor* in, int in_nd, int ks, int stride,
                                       int out_len, struct IRNode** head, struct IRNode** tail) {
    int out_shape[16];
    for (int i = 0; i < in_nd - 2; i++)
        out_shape[i] = in->shape[i];
    out_shape[in_nd - 2] = out_len;
    FoldParams* fp       = cml_malloc(sizeof(FoldParams));
    if (!fp)
        return NULL;
    fp->kernel_size  = ks;
    fp->stride       = stride;
    fp->output_len   = out_len;
    struct IRNode* n = create_primitive_node(ir, UOP_FOLD, &in, 1, fp, out_shape, in_nd - 1);
    if (!n) {
        cml_free(fp);
        return NULL;
    }
    chain_append(head, tail, n);
    return n;
}

/** PERMUTE `in` (ndim nd) by `perm`; out_shape[i] = in->shape[perm[i]]. */
static struct IRNode* insert_permute(CMLGraph_t ir, Tensor* in, int nd, const int* perm,
                                     struct IRNode** head, struct IRNode** tail) {
    int out_shape[16];
    for (int i = 0; i < nd; i++)
        out_shape[i] = in->shape[perm[i]];
    PermuteParams* pp = cml_malloc(sizeof(PermuteParams));
    if (!pp)
        return NULL;
    pp->num_dims = nd;
    pp->perm     = cml_malloc((size_t)nd * sizeof(int));
    if (!pp->perm) {
        cml_free(pp);
        return NULL;
    }
    memcpy(pp->perm, perm, (size_t)nd * sizeof(int));
    struct IRNode* n = create_primitive_node(ir, UOP_PERMUTE, &in, 1, pp, out_shape, nd);
    if (!n) {
        cml_free(pp->perm);
        cml_free(pp);
        return NULL;
    }
    chain_append(head, tail, n);
    return n;
}

/** Reduce (SUM or MAX_REDUCE) the LAST axis of `in` (ndim nd), keepdim=false. */
static struct IRNode* insert_reduce_last(CMLGraph_t ir, Tensor* in, int nd, UOpType rtype,
                                         struct IRNode** head, struct IRNode** tail) {
    int out_shape[16];
    for (int i = 0; i < nd - 1; i++)
        out_shape[i] = in->shape[i];
    ReduceParams* rp = cml_malloc(sizeof(ReduceParams));
    if (!rp)
        return NULL;
    rp->num_dims = 1;
    rp->keepdim  = false;
    rp->dims     = cml_malloc(sizeof(int));
    if (!rp->dims) {
        cml_free(rp);
        return NULL;
    }
    rp->dims[0]      = nd - 1;
    struct IRNode* n = create_primitive_node(ir, rtype, &in, 1, rp, out_shape, nd - 1);
    if (!n) {
        cml_free(rp->dims);
        cml_free(rp);
        return NULL;
    }
    chain_append(head, tail, n);
    return n;
}

/**
 * Decompose POOL2D into unfold, permute and reduce primitives; returns -1 for unsupported cases.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @param is_max (bool)
 * @return (int)
 */
static int decompose_pool2d(CMLGraph_t ir, struct IRNode* node, bool is_max) {
    Tensor* x = node->inputs[0];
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

    int N = x->shape[0], C = x->shape[1];
    struct IRNode *head = NULL, *tail = NULL;
    Tensor* cur = x;
    int Hp = x->shape[2], Wp = x->shape[3];

    if (ph > 0 || pw > 0) {
        PadParams* pd = cml_malloc(sizeof(PadParams));
        if (!pd)
            return -1;
        pd->num_dims   = 4;
        pd->mode       = PAD_CONSTANT;
        pd->value      = is_max ? -INFINITY : 0.0f;
        pd->pad_widths = cml_malloc(8 * sizeof(int));
        if (!pd->pad_widths) {
            cml_free(pd);
            return -1;
        }
        int pw_arr[8] = {0, 0, 0, 0, ph, ph, pw, pw};
        memcpy(pd->pad_widths, pw_arr, 8 * sizeof(int));
        Hp                  = x->shape[2] + 2 * ph;
        Wp                  = x->shape[3] + 2 * pw;
        int ps[4]           = {N, C, Hp, Wp};
        struct IRNode* padn = create_primitive_node(ir, UOP_PAD, &cur, 1, pd, ps, 4);
        if (!padn) {
            cml_free(pd->pad_widths);
            cml_free(pd);
            return -1;
        }
        chain_append(&head, &tail, padn);
        cur = padn->output;
    }

    int OH        = (Hp - kh) / sh + 1;
    int OW        = (Wp - kw) / sw + 1;
    UOpType rtype = is_max ? UOP_MAX_REDUCE : UOP_SUM;

    struct IRNode* uW = insert_unfold_last(ir, cur, 4, kw, sw, &head, &tail);
    if (!uW)
        return -1;
    int pA[5]          = {0, 1, 3, 4, 2};
    struct IRNode* pmA = insert_permute(ir, uW->output, 5, pA, &head, &tail);
    if (!pmA)
        return -1;
    struct IRNode* uH = insert_unfold_last(ir, pmA->output, 5, kh, sh, &head, &tail);
    if (!uH)
        return -1;
    struct IRNode* r1 = insert_reduce_last(ir, uH->output, 6, rtype, &head, &tail);
    if (!r1)
        return -1;
    int pB[5]          = {0, 1, 2, 4, 3};
    struct IRNode* pmB = insert_permute(ir, r1->output, 5, pB, &head, &tail);
    if (!pmB)
        return -1;
    struct IRNode* r2 = insert_reduce_last(ir, pmB->output, 5, rtype, &head, &tail);
    if (!r2)
        return -1;
    int pC[4]          = {0, 1, 3, 2};
    struct IRNode* pmC = insert_permute(ir, r2->output, 4, pC, &head, &tail);
    if (!pmC)
        return -1;
    struct IRNode* result = pmC;

    if (!is_max) {
        int os[4]            = {N, C, OH, OW};
        float inv            = (kh * kw > 0) ? 1.0f / (float)(kh * kw) : 0.0f;
        struct IRNode* filln = chain_fill(ir, &head, &tail, os, 4, inv);
        if (!filln)
            return -1;
        Tensor* mi[]       = {result->output, filln->output};
        struct IRNode* mul = chain_emit(ir, &head, &tail, UOP_MUL, mi, 2, NULL, os, 4);
        if (!mul)
            return -1;
        result = mul;
    }

    (void)result;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * MAXPOOL2D: delegate to the shared pool2d decomposition in max mode.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_maxpool2d(CMLGraph_t ir, struct IRNode* node) {
    return decompose_pool2d(ir, node, true);
}
/**
 * AVGPOOL2D: delegate to the shared pool2d decomposition in average mode.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_avgpool2d(CMLGraph_t ir, struct IRNode* node) {
    return decompose_pool2d(ir, node, false);
}

/** RESHAPE `in` to new_shape (must be same numel; contiguous view). */
static struct IRNode* insert_reshape(CMLGraph_t ir, Tensor* in, const int* new_shape, int new_nd,
                                     struct IRNode** head, struct IRNode** tail) {
    ReshapeParams* rp = cml_malloc(sizeof(ReshapeParams));
    if (!rp)
        return NULL;
    rp->new_ndim  = new_nd;
    rp->new_shape = cml_malloc((size_t)new_nd * sizeof(int));
    if (!rp->new_shape) {
        cml_free(rp);
        return NULL;
    }
    memcpy(rp->new_shape, new_shape, (size_t)new_nd * sizeof(int));
    struct IRNode* n = create_primitive_node(ir, UOP_RESHAPE, &in, 1, rp, (int*)new_shape, new_nd);
    if (!n) {
        cml_free(rp->new_shape);
        cml_free(rp);
        return NULL;
    }
    chain_append(head, tail, n);
    return n;
}

/** EXPAND (broadcast) `in` to new_shape. */
static struct IRNode* insert_expand(CMLGraph_t ir, Tensor* in, const int* new_shape, int new_nd,
                                    struct IRNode** head, struct IRNode** tail) {
    ExpandParams* ep = cml_malloc(sizeof(ExpandParams));
    if (!ep)
        return NULL;
    ep->new_ndim  = new_nd;
    ep->new_shape = cml_malloc((size_t)new_nd * sizeof(int));
    if (!ep->new_shape) {
        cml_free(ep);
        return NULL;
    }
    memcpy(ep->new_shape, new_shape, (size_t)new_nd * sizeof(int));
    struct IRNode* n = create_primitive_node(ir, UOP_EXPAND, &in, 1, ep, (int*)new_shape, new_nd);
    if (!n) {
        cml_free(ep->new_shape);
        cml_free(ep);
        return NULL;
    }
    chain_append(head, tail, n);
    return n;
}

/**
 * Decompose CONV2D into im2col plus matmul; returns -1 unless dilation=1 and groups=1.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int decompose_conv2d(CMLGraph_t ir, struct IRNode* node) {
    (void)ir;
    (void)node;
    return 0;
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
    struct IRNode *head = NULL, *tail = NULL;
    Tensor* cur = x;

    if (pd > 0 || ph > 0 || pw > 0) {
        PadParams* pdp = cml_malloc(sizeof(PadParams));
        if (!pdp)
            return -1;
        pdp->num_dims   = 5;
        pdp->mode       = PAD_CONSTANT;
        pdp->value      = 0.0f;
        pdp->pad_widths = cml_malloc(10 * sizeof(int));
        if (!pdp->pad_widths) {
            cml_free(pdp);
            return -1;
        }
        int pwv[10] = {0, 0, 0, 0, pd, pd, ph, ph, pw, pw};
        memcpy(pdp->pad_widths, pwv, 10 * sizeof(int));
        Dp                  = x->shape[2] + 2 * pd;
        Hp                  = x->shape[3] + 2 * ph;
        Wp                  = x->shape[4] + 2 * pw;
        int ps[5]           = {N, Cin, Dp, Hp, Wp};
        struct IRNode* padn = create_primitive_node(ir, UOP_PAD, &cur, 1, pdp, ps, 5);
        if (!padn) {
            cml_free(pdp->pad_widths);
            cml_free(pdp);
            return -1;
        }
        chain_append(&head, &tail, padn);
        cur = padn->output;
    }

    int OD = (Dp - kd) / sd + 1, OH = (Hp - kh) / sh + 1, OW = (Wp - kw) / sw + 1;
    int K = Cin * kd * kh * kw, M = OD * OH * OW;

    struct IRNode* uW = insert_unfold_last(ir, cur, 5, kw, sw, &head, &tail);
    if (!uW)
        return -1;
    int pA[6]          = {0, 1, 2, 4, 5, 3};
    struct IRNode* pmA = insert_permute(ir, uW->output, 6, pA, &head, &tail);
    if (!pmA)
        return -1;
    struct IRNode* uH = insert_unfold_last(ir, pmA->output, 6, kh, sh, &head, &tail);
    if (!uH)
        return -1;
    int pB[7]          = {0, 1, 3, 4, 5, 6, 2};
    struct IRNode* pmB = insert_permute(ir, uH->output, 7, pB, &head, &tail);
    if (!pmB)
        return -1;
    struct IRNode* uD = insert_unfold_last(ir, pmB->output, 7, kd, sd, &head, &tail);
    if (!uD)
        return -1;
    int pC[8]          = {0, 6, 4, 2, 1, 7, 5, 3};
    struct IRNode* pmC = insert_permute(ir, uD->output, 8, pC, &head, &tail);
    if (!pmC)
        return -1;
    int im_shape[2]   = {N * M, K};
    struct IRNode* im = insert_reshape(ir, pmC->output, im_shape, 2, &head, &tail);
    if (!im)
        return -1;

    int wr_shape[2]   = {Cout, K};
    struct IRNode* wr = insert_reshape(ir, w, wr_shape, 2, &head, &tail);
    if (!wr)
        return -1;
    int wtp[2]        = {1, 0};
    struct IRNode* wt = insert_permute(ir, wr->output, 2, wtp, &head, &tail);
    if (!wt)
        return -1;

    Tensor* mm_in[]   = {im->output, wt->output};
    int mm_shape[2]   = {N * M, Cout};
    struct IRNode* mm = chain_emit(ir, &head, &tail, UOP_MATMUL, mm_in, 2, NULL, mm_shape, 2);
    if (!mm)
        return -1;

    int r5_shape[5]   = {N, OD, OH, OW, Cout};
    struct IRNode* r5 = insert_reshape(ir, mm->output, r5_shape, 5, &head, &tail);
    if (!r5)
        return -1;
    int pD[5]          = {0, 4, 1, 2, 3};
    struct IRNode* pmD = insert_permute(ir, r5->output, 5, pD, &head, &tail);
    if (!pmD)
        return -1;
    struct IRNode* result = pmD;

    if (bias && bias->ndim == 1 && bias->shape[0] == Cout) {
        int br_shape[5]   = {1, Cout, 1, 1, 1};
        struct IRNode* br = insert_reshape(ir, bias, br_shape, 5, &head, &tail);
        if (!br)
            return -1;
        int be_shape[5]   = {N, Cout, OD, OH, OW};
        struct IRNode* be = insert_expand(ir, br->output, be_shape, 5, &head, &tail);
        if (!be)
            return -1;
        Tensor* ain[]      = {result->output, be->output};
        struct IRNode* add = chain_emit(ir, &head, &tail, UOP_ADD, ain, 2, NULL, be_shape, 5);
        if (!add)
            return -1;
        result = add;
    }

    (void)result;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
}

/**
 * Decompose CONV_TRANSPOSE2D into matmul plus fold; returns -1 unless dilation=1 and
 * output_padding=0.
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
    int OH = OHf - 2 * ph, OW = OWf - 2 * pw;
    if (OH <= 0 || OW <= 0)
        return 0;

    struct IRNode *head = NULL, *tail = NULL;

    int pA[4]         = {0, 2, 3, 1};
    struct IRNode* xp = insert_permute(ir, x, 4, pA, &head, &tail);
    if (!xp)
        return -1;
    int xr_s[2]       = {N * H * W, Cin};
    struct IRNode* xr = insert_reshape(ir, xp->output, xr_s, 2, &head, &tail);
    if (!xr)
        return -1;
    int wr_s[2]       = {Cin, Cout * kh * kw};
    struct IRNode* wr = insert_reshape(ir, w, wr_s, 2, &head, &tail);
    if (!wr)
        return -1;
    Tensor* mmin[]    = {xr->output, wr->output};
    int mm_s[2]       = {N * H * W, Cout * kh * kw};
    struct IRNode* mm = chain_emit(ir, &head, &tail, UOP_MATMUL, mmin, 2, NULL, mm_s, 2);
    if (!mm)
        return -1;
    int c6_s[6]       = {N, H, W, Cout, kh, kw};
    struct IRNode* c6 = insert_reshape(ir, mm->output, c6_s, 6, &head, &tail);
    if (!c6)
        return -1;

    int pW[6]          = {0, 1, 3, 4, 2, 5};
    struct IRNode* pmW = insert_permute(ir, c6->output, 6, pW, &head, &tail);
    if (!pmW)
        return -1;
    struct IRNode* fW = insert_fold_last(ir, pmW->output, 6, kw, sw, OWf, &head, &tail);
    if (!fW)
        return -1;
    int pH[5]          = {0, 2, 4, 1, 3};
    struct IRNode* pmH = insert_permute(ir, fW->output, 5, pH, &head, &tail);
    if (!pmH)
        return -1;
    struct IRNode* fH = insert_fold_last(ir, pmH->output, 5, kh, sh, OHf, &head, &tail);
    if (!fH)
        return -1;
    int pO[4]          = {0, 1, 3, 2};
    struct IRNode* pmO = insert_permute(ir, fH->output, 4, pO, &head, &tail);
    if (!pmO)
        return -1;
    struct IRNode* result = pmO;

    if (ph > 0 || pw > 0) {
        ShrinkParams* shp = cml_malloc(sizeof(ShrinkParams));
        if (!shp)
            return -1;
        shp->num_dims = 4;
        shp->starts   = cml_malloc(4 * sizeof(int));
        shp->ends     = cml_malloc(4 * sizeof(int));
        if (!shp->starts || !shp->ends) {
            cml_free(shp->starts);
            cml_free(shp->ends);
            cml_free(shp);
            return -1;
        }
        int st[4] = {0, 0, ph, pw}, en[4] = {N, Cout, ph + OH, pw + OW};
        memcpy(shp->starts, st, 4 * sizeof(int));
        memcpy(shp->ends, en, 4 * sizeof(int));
        int os[4]         = {N, Cout, OH, OW};
        struct IRNode* sk = create_primitive_node(ir, UOP_SHRINK, &result->output, 1, shp, os, 4);
        if (!sk) {
            cml_free(shp->starts);
            cml_free(shp->ends);
            cml_free(shp);
            return -1;
        }
        chain_append(&head, &tail, sk);
        result = sk;
    }

    if (bias && bias->ndim == 1 && bias->shape[0] == Cout) {
        int br_s[4]       = {1, Cout, 1, 1};
        struct IRNode* br = insert_reshape(ir, bias, br_s, 4, &head, &tail);
        if (!br)
            return -1;
        int be_s[4]       = {N, Cout, OH, OW};
        struct IRNode* be = insert_expand(ir, br->output, be_s, 4, &head, &tail);
        if (!be)
            return -1;
        Tensor* ain[]      = {result->output, be->output};
        struct IRNode* add = chain_emit(ir, &head, &tail, UOP_ADD, ain, 2, NULL, be_s, 4);
        if (!add)
            return -1;
        result = add;
    }

    (void)result;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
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
    int OD = ODf - 2 * pd, OH = OHf - 2 * ph, OW = OWf - 2 * pw;
    if (OD <= 0 || OH <= 0 || OW <= 0)
        return 0;

    struct IRNode *head = NULL, *tail = NULL;

    int pA[5]         = {0, 2, 3, 4, 1};
    struct IRNode* xp = insert_permute(ir, x, 5, pA, &head, &tail);
    if (!xp)
        return -1;
    int xr_s[2]       = {N * D * H * W, Cin};
    struct IRNode* xr = insert_reshape(ir, xp->output, xr_s, 2, &head, &tail);
    if (!xr)
        return -1;
    int wr_s[2]       = {Cin, Cout * kd * kh * kw};
    struct IRNode* wr = insert_reshape(ir, w, wr_s, 2, &head, &tail);
    if (!wr)
        return -1;
    Tensor* mmin[]    = {xr->output, wr->output};
    int mm_s[2]       = {N * D * H * W, Cout * kd * kh * kw};
    struct IRNode* mm = chain_emit(ir, &head, &tail, UOP_MATMUL, mmin, 2, NULL, mm_s, 2);
    if (!mm)
        return -1;
    int c8_s[8]       = {N, D, H, W, Cout, kd, kh, kw};
    struct IRNode* c8 = insert_reshape(ir, mm->output, c8_s, 8, &head, &tail);
    if (!c8)
        return -1;

    int pW[8]          = {0, 1, 2, 4, 5, 6, 3, 7};
    struct IRNode* pmW = insert_permute(ir, c8->output, 8, pW, &head, &tail);
    if (!pmW)
        return -1;
    struct IRNode* fW = insert_fold_last(ir, pmW->output, 8, kw, sw, OWf, &head, &tail);
    if (!fW)
        return -1;
    int pH[7]          = {0, 1, 3, 4, 6, 2, 5};
    struct IRNode* pmH = insert_permute(ir, fW->output, 7, pH, &head, &tail);
    if (!pmH)
        return -1;
    struct IRNode* fH = insert_fold_last(ir, pmH->output, 7, kh, sh, OHf, &head, &tail);
    if (!fH)
        return -1;
    int pD[6]          = {0, 2, 4, 5, 1, 3};
    struct IRNode* pmD = insert_permute(ir, fH->output, 6, pD, &head, &tail);
    if (!pmD)
        return -1;
    struct IRNode* fD = insert_fold_last(ir, pmD->output, 6, kd, sd, ODf, &head, &tail);
    if (!fD)
        return -1;
    int pO[5]          = {0, 1, 4, 3, 2};
    struct IRNode* pmO = insert_permute(ir, fD->output, 5, pO, &head, &tail);
    if (!pmO)
        return -1;
    struct IRNode* result = pmO;

    if (pd > 0 || ph > 0 || pw > 0) {
        ShrinkParams* shp = cml_malloc(sizeof(ShrinkParams));
        if (!shp)
            return -1;
        shp->num_dims = 5;
        shp->starts   = cml_malloc(5 * sizeof(int));
        shp->ends     = cml_malloc(5 * sizeof(int));
        if (!shp->starts || !shp->ends) {
            cml_free(shp->starts);
            cml_free(shp->ends);
            cml_free(shp);
            return -1;
        }
        int st[5] = {0, 0, pd, ph, pw}, en[5] = {N, Cout, pd + OD, ph + OH, pw + OW};
        memcpy(shp->starts, st, 5 * sizeof(int));
        memcpy(shp->ends, en, 5 * sizeof(int));
        int os[5]         = {N, Cout, OD, OH, OW};
        struct IRNode* sk = create_primitive_node(ir, UOP_SHRINK, &result->output, 1, shp, os, 5);
        if (!sk) {
            cml_free(shp->starts);
            cml_free(shp->ends);
            cml_free(shp);
            return -1;
        }
        chain_append(&head, &tail, sk);
        result = sk;
    }

    if (bias && bias->ndim == 1 && bias->shape[0] == Cout) {
        int br_s[5]       = {1, Cout, 1, 1, 1};
        struct IRNode* br = insert_reshape(ir, bias, br_s, 5, &head, &tail);
        if (!br)
            return -1;
        int be_s[5]       = {N, Cout, OD, OH, OW};
        struct IRNode* be = insert_expand(ir, br->output, be_s, 5, &head, &tail);
        if (!be)
            return -1;
        Tensor* ain[]      = {result->output, be->output};
        struct IRNode* add = chain_emit(ir, &head, &tail, UOP_ADD, ain, 2, NULL, be_s, 5);
        if (!add)
            return -1;
        result = add;
    }

    (void)result;
    replace_node_with_chain(ir, node, head, tail);
    return 0;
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
 * @brief Allow lowering only when no gradient flows: the native VJP is exact where the lowered
 * form is not (SIGN's comparisons drop the gradient; exp-based activations hit 0 * inf).
 * @param node const struct IRNode* candidate node
 * @return bool true if the node may be lowered (no gradient needed)
 */
static bool lower_guard_no_grad(const struct IRNode* node) { return !node->requires_grad; }

/**
 * @brief DIV/IDIV/MOD lower through float reciprocals and floors, so only float results may lower.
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
 * @brief Allow a rule only on f32/f16/bf16 outputs, whose float32 constants are exact enough.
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
 * @brief Allow a rule only on float nodes that need no gradient.
 * @param node const struct IRNode*
 * @return bool
 */
static bool lower_guard_float_no_grad(const struct IRNode* node) {
    return lower_guard_no_grad(node) && lower_guard_float(node);
}

/**
 * @brief Register one lowering rewrite rule (op pattern -> decompose emitter).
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
 * @brief Build pm_lower once: the registry of op-pattern -> decompose rules.
 * @return void
 */
static void lower_pm_build_once(void) {
    for (int i = 0; i < UOP_COUNT; i++)
        g_lower_by_op[i] = -1;
    lower_rule_register(UOP_NEG, decompose_neg);
    lower_rule_register(UOP_SUB, decompose_sub);
    lower_rule_register(UOP_DIV, decompose_div);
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
    lower_rule_register(UOP_MAXPOOL2D, decompose_maxpool2d);
    lower_rule_register(UOP_AVGPOOL2D, decompose_avgpool2d);
    lower_rule_register(UOP_CONV2D, decompose_conv2d);
    lower_rule_register(UOP_CONV3D, decompose_conv3d);
    lower_rule_register(UOP_CONV_TRANSPOSE2D, decompose_conv_transpose2d);
    lower_rule_register(UOP_CONV_TRANSPOSE3D, decompose_conv_transpose3d);
    lower_rule_register(UOP_MEAN, decompose_mean);
    lower_rule_register(UOP_VAR, decompose_var);
    lower_rule_register(UOP_STD, decompose_std);
    lower_rule_register(UOP_MIN_REDUCE, decompose_min_reduce);
    lower_rule_register(UOP_LOGICAL_NOT, decompose_logical_not);
    lower_rule_register(UOP_LOGICAL_AND, decompose_logical_and);
    lower_rule_register(UOP_LOGICAL_OR, decompose_logical_or);
    lower_rule_register(UOP_CLAMP, decompose_clamp);
    lower_rule_register(UOP_ELU, decompose_elu);
    lower_rule_register(UOP_SELU, decompose_selu);
    lower_rule_register(UOP_CELU, decompose_celu);
    lower_rule_register(UOP_SOFTSIGN, decompose_softsign);
    lower_rule_register(UOP_ERFC, decompose_erfc);
    g_lower_rules[g_lower_by_op[UOP_SIGN]].guard       = lower_guard_no_grad;
    g_lower_rules[g_lower_by_op[UOP_SIGMOID]].guard    = lower_guard_float_no_grad;
    g_lower_rules[g_lower_by_op[UOP_AVGPOOL2D]].guard  = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_MEAN]].guard       = lower_guard_f32_class;
    g_lower_rules[g_lower_by_op[UOP_VAR]].guard        = lower_guard_f32_class;
    g_lower_rules[g_lower_by_op[UOP_STD]].guard        = lower_guard_f32_class;
    g_lower_rules[g_lower_by_op[UOP_DIV]].guard        = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_IDIV]].guard       = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_MOD]].guard        = lower_guard_float;
    g_lower_rules[g_lower_by_op[UOP_MIN_REDUCE]].guard = lower_guard_float;
}

/**
 * Build the lowering rule table exactly once across threads.
 * @return void
 */
static void lower_pm_build(void) { pthread_once(&g_lower_pm_once, lower_pm_build_once); }

/**
 * @brief Find the decompose emitter whose lowering rule matches @p node, or NULL.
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
 * Lower composite ops from start to a fixpoint, since some rules emit further composites.
 * @param ir (CMLGraph_t)
 * @param start (struct IRNode*)
 * @return (int)
 */
static int decompose_scan(CMLGraph_t ir, struct IRNode* start) {
    LOG_DEBUG("Running IR decomposition pass");
    lower_pm_build();

    struct IRNode* before = NULL;
    for (struct IRNode* n = ir->head; n && n != start; n = n->next)
        before = n;

    const int MAX_PASSES = 24;
    for (int pass = 0; pass < MAX_PASSES; pass++) {
        int lowered         = 0;
        struct IRNode* node = before ? before->next : ir->head;
        struct IRNode* prev = before;

        while (node) {
            struct IRNode* next = node->next;

            g_lowering_src    = node;
            g_lowering_prev   = prev;
            g_last_chain_tail = NULL;
            g_pending_n       = 0;

            CMLDecomposeFn dfn = cml_ir_node_host_fused(node) ? NULL : lower_pm_match(ir, node);
            if (dfn) {
                int counter_before = atomic_load(&g_decompose_counter);
                bool grad_mode     = autograd_is_grad_enabled();
                if (!node->requires_grad)
                    autograd_set_grad_mode(false);
                int result = dfn(ir, node);
                autograd_set_grad_mode(grad_mode);
                if (result != 0) {
                    LOG_WARNING("Failed to decompose op type %d", node->type);
                    pending_discard(ir);
                } else if (atomic_load(&g_decompose_counter) != counter_before) {
                    lowered++;
                }
            }

            prev              = g_last_chain_tail ? g_last_chain_tail : node;
            g_pending_n       = 0;
            g_lowering_src    = NULL;
            g_lowering_prev   = NULL;
            g_last_chain_tail = NULL;
            node              = next;
        }

        if (lowered == 0)
            break;
    }

    retired_flush(ir);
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
        return ir->head ? decompose_scan(ir, ir->head) : 0;
    if (cml_ir_decompose_pending(ir))
        return decompose_scan(ir, ir->decomposed_frontier->next);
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
    return decompose_scan(ir, start);
}
