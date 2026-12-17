#ifndef _WIN32
#include <execinfo.h>
#include <pthread.h>
#endif
#include "ops/ir/flamegraph.h"

/**
 * Defined below, next to the interning table it uses.
 * @return (char*)
 */
static char* cml_capture_build_stack(void);
static int cml_stack_is_internal(const char* folded);
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "core/cml_flags.h"
#include "ops/ir/context.h"
#include "ops/uops.h"
#include "autograd/autograd.h"
#include "autograd/custom_function.h"
#include "core/logging.h"
#include "tensor/tensor.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdatomic.h>
#include <math.h>
#include "alloc/cml_allocator.h"

#define CML_UOP_NAME_ENTRY(e, name, kind, arity) name,
#define CML_UOP_KIND_ENTRY(e, name, kind, arity) CML_UOP_KIND_##kind,
#define CML_UOP_ARITY_ENTRY(e, name, kind, arity) arity,
#define CML_IR_RETIRE_MIN_NODES 64
#define CML_IR_GROWTH_WARN (1 << 16)

enum { RETIRE_SEEN = 1, RETIRE_GRAD = 2, RETIRE_DROP = 4, RETIRE_TAINT = 8 };
static const char* const g_uop_names[UOP_COUNT]   = {CML_UOP_LIST(CML_UOP_NAME_ENTRY)};
static const unsigned char g_uop_kinds[UOP_COUNT] = {CML_UOP_LIST(CML_UOP_KIND_ENTRY)};
static const signed char g_uop_arities[UOP_COUNT] = {CML_UOP_LIST(CML_UOP_ARITY_ENTRY)};
#undef CML_UOP_NAME_ENTRY
#undef CML_UOP_KIND_ENTRY
#undef CML_UOP_ARITY_ENTRY

/**
 * Human-readable name for a UOp type; used in profiles, graph export and logs.
 * @param type (UOpType)
 * @return (const char*)
 */
const char* uop_type_to_string(UOpType type) {
    if ((unsigned)type < UOP_COUNT)
        return g_uop_names[type];
    return type == UOP_COUNT ? "COUNT" : "UNKNOWN";
}

/**
 * Intrinsic class of a UOp type from CML_UOP_LIST.
 * @param type (UOpType)
 * @return (CMLUOpKind)
 */
CMLUOpKind uop_kind(UOpType type) {
    return (unsigned)type < UOP_COUNT ? (CMLUOpKind)g_uop_kinds[type] : CML_UOP_KIND_OTHER;
}

/**
 * Fixed tensor input count of a UOp type, or -1 when it varies or the type is out of range.
 * @param type (UOpType)
 * @return (int)
 */
int uop_arity(UOpType type) { return (unsigned)type < UOP_COUNT ? g_uop_arities[type] : -1; }

/**
 * Allocate a zeroed IR graph for @p target; the pool allocator recycles blocks uncleared.
 * @param target (IRTarget)
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_new(IRTarget target) {
    CMLGraph_t ir = cml_malloc(sizeof(struct CMLGraph));
    if (!ir)
        return NULL;
    memset(ir, 0, sizeof(*ir));
    ir->target           = target;
    ir->retire_watermark = CML_IR_RETIRE_MIN_NODES;
    ir->intern_table     = cml_intern_table_create();

    return ir;
}

/**
 * Free a fused elementwise step program and its index maps.
 * @param p (FusedElementwiseParams*)
 * @return (void)
 */
static void fused_params_free(FusedElementwiseParams* p) {
    if (!p)
        return;
    cml_free(p->op);
    cml_free(p->a);
    cml_free(p->b);
    cml_free(p->c);
    cml_free(p->konst);
    if (p->in_index) {
        for (int i = 0; i < p->num_in; i++)
            cml_free(p->in_index[i]);
        cml_free(p->in_index);
    }
    cml_free(p);
}

/**
 * Free the op-specific params struct owned by @p node, dispatching on node type.
 * @param node (struct IRNode*)
 * @return (void)
 */
static void cml_ir_free_node_params(struct IRNode* node) {
    if (!node || !node->params)
        return;

    switch (node->type) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
    case UOP_MAX:
    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_RECIP:
    case UOP_ABS:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_POW:
    case UOP_WHERE:
    case UOP_CMPLT:
    case UOP_SIGN:
    case UOP_FLOOR:
    case UOP_CEIL:
    case UOP_ROUND:
    case UOP_LOG2:
    case UOP_EXP2:
    case UOP_ASIN:
    case UOP_ACOS:
    case UOP_ATAN:
    case UOP_SQUARE:
    case UOP_RSQRT:
    case UOP_ERF:
    case UOP_COUNT:
        break;
    case UOP_ELU:
    case UOP_CLAMP: {
        ClampParams* p = (ClampParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_CUMSUM: {
        CumsumParams* p = (CumsumParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_TRIU:
    case UOP_TRIL: {
        TriParams* p = (TriParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_PAD: {
        PadParams* p = (PadParams*)node->params;
        if (p) {
            if (p->pad_widths)
                cml_free(p->pad_widths);
            cml_free(p);
        }
        break;
    }
    case UOP_FILL: {
        FillParams* p = (FillParams*)node->params;
        if (p) {
            if (p->shape)
                cml_free(p->shape);
            cml_free(p);
        }
        break;
    }
    case UOP_GATHER: {
        GatherParams* p = (GatherParams*)node->params;
        if (p) {
            cml_free(p);
        }
        break;
    }
    case UOP_RESHAPE: {
        ReshapeParams* p = (ReshapeParams*)node->params;
        if (p) {
            if (p->new_shape)
                cml_free(p->new_shape);
            cml_free(p);
        }
        break;
    }
    case UOP_PERMUTE: {
        PermuteParams* p = (PermuteParams*)node->params;
        if (p) {
            if (p->perm)
                cml_free(p->perm);
            cml_free(p);
        }
        break;
    }
    case UOP_EXPAND: {
        ExpandParams* p = (ExpandParams*)node->params;
        if (p) {
            if (p->new_shape)
                cml_free(p->new_shape);
            cml_free(p);
        }
        break;
    }
    case UOP_STRIDE: {
        StrideParams* p = (StrideParams*)node->params;
        if (p) {
            if (p->new_strides)
                cml_free(p->new_strides);
            cml_free(p);
        }
        break;
    }
    case UOP_SLICE: {
        SliceParams* p = (SliceParams*)node->params;
        if (p) {
            if (p->start)
                cml_free(p->start);
            if (p->end)
                cml_free(p->end);
            if (p->step)
                cml_free(p->step);
            cml_free(p);
        }
        break;
    }
    case UOP_CONV2D: {
        Conv2DParams* p = (Conv2DParams*)node->params;
        if (p) {
            if (p->kernel_size)
                cml_free(p->kernel_size);
            if (p->stride)
                cml_free(p->stride);
            if (p->padding)
                cml_free(p->padding);
            if (p->dilation)
                cml_free(p->dilation);
            cml_free(p);
        }
        break;
    }
    case UOP_SORT:
    case UOP_ARGSORT: {
        SortParams* p = (SortParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_TOPK: {
        TopkParams* p = (TopkParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_CUMPROD:
    case UOP_CUMMAX:
    case UOP_CUMMIN: {
        CumsumParams* p = (CumsumParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_MASKED_FILL: {
        MaskedFillParams* p = (MaskedFillParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_PROD:
    case UOP_ARGMAX:
    case UOP_ARGMIN:
    case UOP_SUM:
    case UOP_MAX_REDUCE:
    case UOP_MEAN:
    case UOP_MIN_REDUCE:
    case UOP_VAR:
    case UOP_STD:
    case UOP_ANY:
    case UOP_ALL:
    case UOP_LOGSUMEXP: {
        ReduceParams* p = (ReduceParams*)node->params;
        if (p) {
            cml_free(p->dims);
            cml_free(p);
        }
        break;
    }
    case UOP_CAT: {
        CatParams* p = (CatParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_STACK: {
        StackParams* p = (StackParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_SCATTER: {
        ScatterParams* p = (ScatterParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_ROLL: {
        RollParams* p = (RollParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_FLATTEN: {
        FlattenParams* p = (FlattenParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_UNFLATTEN: {
        UnflattenParams* p = (UnflattenParams*)node->params;
        if (p) {
            if (p->sizes)
                cml_free(p->sizes);
            cml_free(p);
        }
        break;
    }
    case UOP_DIAGONAL:
    case UOP_DIAG: {
        DiagParams* p = (DiagParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_ALLOC: {
        AllocParams* p = (AllocParams*)node->params;
        if (p) {
            if (p->shape)
                cml_free(p->shape);
            cml_free(p);
        }
        break;
    }
    case UOP_ONE_HOT: {
        OneHotParams* p = (OneHotParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_TILE: {
        TileParams* p = (TileParams*)node->params;
        if (p) {
            if (p->repeats)
                cml_free(p->repeats);
            cml_free(p);
        }
        break;
    }
    case UOP_REPEAT_INTERLEAVE: {
        RepeatInterleaveParams* p = (RepeatInterleaveParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_SHRINK: {
        ShrinkParams* p = (ShrinkParams*)node->params;
        if (p) {
            if (p->starts)
                cml_free(p->starts);
            if (p->ends)
                cml_free(p->ends);
            cml_free(p);
        }
        break;
    }
    case UOP_UNFOLD: {
        UnfoldParams* p = (UnfoldParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_FOLD: {
        FoldParams* p = (FoldParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_IM2COL: {
        Im2colParams* p = (Im2colParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_COL2IM: {
        Col2imParams* p = (Col2imParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_SCATTER_ADD: {
        ScatterAddParams* p = (ScatterAddParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_SPMM: {
        SpMMParams* p = (SpMMParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_FUSED_ELEMENTWISE:
    case UOP_MATMUL:
        fused_params_free((FusedElementwiseParams*)node->params);
        break;
    case UOP_MAXPOOL2D:
    case UOP_AVGPOOL2D: {
        Pool2DParams* p = (Pool2DParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_CONV3D: {
        Conv3DParams* p = (Conv3DParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_CONV_TRANSPOSE2D: {
        ConvTranspose2DParams* p = (ConvTranspose2DParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_CONV_TRANSPOSE3D: {
        ConvTranspose3DParams* p = (ConvTranspose3DParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_LOGCUMSUMEXP: {
        CumsumParams* p = (CumsumParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_CELU: {
        ClampParams* p = (ClampParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_ERFC:
    case UOP_LERP:
    case UOP_TRACE:
    case UOP_RELU6:
    case UOP_HARD_SIGMOID:
    case UOP_HARD_TANH:
    case UOP_QUICK_GELU:
    case UOP_SOFTPLUS:
    case UOP_SOFTSIGN:
    case UOP_LOGSIGMOID:
    case UOP_LOG10:
    case UOP_SINH:
    case UOP_COSH:
    case UOP_ASINH:
    case UOP_ACOSH:
    case UOP_ATANH:
    case UOP_TRUNC:
    case UOP_ISINF:
    case UOP_ISNAN:
    case UOP_ISFINITE:
    case UOP_LOGICAL_NOT:
    case UOP_IDIV:
    case UOP_MOD:
    case UOP_MINIMUM:
    case UOP_COPYSIGN:
    case UOP_LOGADDEXP:
    case UOP_LSHIFT:
    case UOP_RSHIFT:
    case UOP_LOGICAL_AND:
    case UOP_LOGICAL_OR:
    case UOP_CMPEQ:
    case UOP_CMPNE:
    case UOP_CMPLE:
    case UOP_CMPGT:
    case UOP_CMPGE:
    case UOP_BITWISE_AND:
    case UOP_BITWISE_OR:
    case UOP_BITWISE_XOR:
    case UOP_BITWISE_NOT:
    case UOP_NONZERO:
    case UOP_TANH:
    case UOP_SIGMOID:
        break;
    case UOP_CONST: {
        ConstParams* p = (ConstParams*)node->params;
        if (p) {
            if (p->data)
                cml_free(p->data);
            if (p->shape)
                cml_free(p->shape);
            cml_free(p);
        }
        break;
    }
    case UOP_RAND_UNIFORM:
    case UOP_RAND_NORMAL: {
        RandParams* p = (RandParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_ARANGE_OP: {
        ArangeParams* p = (ArangeParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_EYE_OP: {
        EyeParams* p = (EyeParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_RAND_INT: {
        RandIntParams* p = (RandIntParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_SGD_STEP: {
        SgdStepParams* p = (SgdStepParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_ADAM_STEP: {
        AdamStepParams* p = (AdamStepParams*)node->params;
        if (p)
            cml_free(p);
        break;
    }
    case UOP_FLIP:
    case UOP_LAYERNORM:
    case UOP_LAYERNORM_BWD:
    case UOP_RMSNORM:
    case UOP_RMSNORM_BWD:
    case UOP_SDPA:
        cml_free(node->params);
        break;
    default:
        break;
    }
    node->params = NULL;
}

/**
 * Release everything a node owns without freeing the node or touching ref_count.
 * @param node (struct IRNode*)
 * @return (void)
 */
static void cml_ir_release_node_storage(struct IRNode* node) {
    if (!node)
        return;

    cml_free(node->input_nodes);
    node->input_nodes = NULL;
    cml_free(node->edge_refs_ext);
    node->edge_refs_ext = NULL;
    if (node->scope) {
        cml_free(node->scope);
        node->scope = NULL;
    }
    if (node->build_stack) {
        cml_free(node->build_stack);
        node->build_stack = NULL;
    }

    if (node->users) {
        cml_free(node->users);
        node->users = NULL;
    }

    if (node->inputs) {
        cml_free(node->inputs);
        node->inputs = NULL;
    }

    if (node->input_shapes) {
        for (int i = 0; i < node->num_inputs; i++)
            cml_free(node->input_shapes[i]);
        cml_free(node->input_shapes);
        node->input_shapes = NULL;
    }
    if (node->input_ndims) {
        cml_free(node->input_ndims);
        node->input_ndims = NULL;
    }
    if (node->output_shape) {
        cml_free(node->output_shape);
        node->output_shape = NULL;
    }

    if (node->broadcast) {
        if (node->broadcast->broadcast_dims) {
            cml_free(node->broadcast->broadcast_dims);
        }
        if (node->broadcast->broadcast_strides) {
            cml_free(node->broadcast->broadcast_strides);
        }
        cml_free(node->broadcast);
        node->broadcast = NULL;
    }

    if (node->saved_for_backward) {
        cml_free(node->saved_for_backward);
        node->saved_for_backward = NULL;
    }

    if (node->fused_kernel && node->fused_kernel->ops && node->fused_kernel->ops[0] == node) {
        free_fused_kernel(node->fused_kernel);
    }

    fused_params_free(node->prologue);
    node->prologue = NULL;
    cml_ir_free_node_params(node);
}

/**
 * Drop one reference to @p node, releasing its storage and the node when it hits zero.
 * @param node (struct IRNode*)
 * @return (void)
 */
static void free_ir_node(struct IRNode* node) {
    if (!node)
        return;

    if (--node->ref_count > 0)
        return;

    cml_ir_release_node_storage(node);

    cml_free(node);
}

/**
 * Free an unlinked node, clearing CSE, last-result, frontier and output-tensor references to it.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (void)
 */
void cml_ir_destroy_node(CMLGraph_t ir, struct IRNode* node) {
    if (!node)
        return;
    if (node->output && node->output->ir_node == node) {
        node->output->ir_node    = NULL;
        node->output->ir_context = NULL;
    }
    if (ir) {
        cml_intern_remove(ir->intern_table, node);
        if (ir->last_result == node)
            ir->last_result = NULL;
        if (ir->decomposed_frontier == node)
            ir->decomposed_frontier = ir->tail;
    }
    cml_ir_release_node_storage(node);
    cml_free(node);
}

typedef struct {
    Tensor** p;
    int n, cap;
} FreedSet;

/**
 * Append @p t to the freed-tensor set, growing the backing array on demand.
 * @param fs (FreedSet*)
 * @param t (Tensor*)
 * @return (void)
 */
static void freed_set_add(FreedSet* fs, Tensor* t) {
    if (!t || !fs->p)
        return;
    if (fs->n == fs->cap) {
        int cap     = fs->cap ? fs->cap * 2 : 64;
        Tensor** np = cml_realloc(fs->p, (size_t)cap * sizeof(Tensor*));
        if (!np) {
            cml_free(fs->p);
            fs->p   = NULL;
            fs->n   = 0;
            fs->cap = 0;
            return;
        }
        fs->p   = np;
        fs->cap = cap;
    }
    fs->p[fs->n++] = t;
}

/**
 * qsort comparator ordering tensors by pointer address.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int freed_set_cmp(const void* a, const void* b) {
    Tensor* x = *(Tensor* const*)a;
    Tensor* y = *(Tensor* const*)b;
    return (x > y) - (x < y);
}

/**
 * Binary-search the (sorted) freed set for @p t.
 * @param fs (const FreedSet*)
 * @param t (Tensor*)
 * @return (bool)
 */
static bool freed_set_contains(const FreedSet* fs, Tensor* t) {
    if (!fs->p || fs->n == 0)
        return false;
    int lo = 0, hi = fs->n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (fs->p[mid] == t)
            return true;
        if (fs->p[mid] < t)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return false;
}

/**
 * Release a graph-owned output on teardown, detaching pinned tensors with ref_count set to the pin
 * count.
 * @param freed (FreedSet*)
 * @param out (Tensor*)
 * @return (void)
 */
static void release_graph_output(FreedSet* freed, Tensor* out) {
    freed_set_add(freed, out);
    if (out->external_refs > 0) {
        out->ref_count = out->external_refs;
        tensor_detach_keep(out);
    } else {
        out->ref_count = 1;
        tensor_free(out);
    }
}

/**
 * Whether node @p n holds a reference on its input @p i (bits past 64 live in edge_refs_ext).
 * @param n (const struct IRNode*)
 * @param i (int)
 * @return (bool)
 */
static bool cml_edge_ref_has(const struct IRNode* n, int i) {
    if (i < 64)
        return (n->edge_refs >> i) & 1;
    int k = i - 64;
    return n->edge_refs_ext && ((n->edge_refs_ext[k / 64] >> (k % 64)) & 1);
}

/**
 * Record that node @p n holds a reference on input @p i; false only when the extension bitset
 * cannot be allocated.
 * @param n (struct IRNode*)
 * @param i (int)
 * @return (bool)
 */
static bool cml_edge_ref_set(struct IRNode* n, int i) {
    if (i < 64) {
        n->edge_refs |= 1ull << i;
        return true;
    }
    if (!n->edge_refs_ext) {
        n->edge_refs_ext = cml_calloc((size_t)(n->num_inputs - 64 + 63) / 64, sizeof(uint64_t));
        if (!n->edge_refs_ext)
            return false;
    }
    int k = i - 64;
    n->edge_refs_ext[k / 64] |= 1ull << (k % 64);
    return true;
}

/**
 * Drop node @p n's record of a reference on input @p i.
 * @param n (struct IRNode*)
 * @param i (int)
 * @return (void)
 */
static void cml_edge_ref_clear(struct IRNode* n, int i) {
    if (i < 64) {
        n->edge_refs &= ~(1ull << i);
        return;
    }
    int k = i - 64;
    if (n->edge_refs_ext)
        n->edge_refs_ext[k / 64] &= ~(1ull << (k % 64));
}

/**
 * Whether node @p n holds a reference on any input.
 * @param n (const struct IRNode*)
 * @return (bool)
 */
static bool cml_edge_refs_any(const struct IRNode* n) {
    if (n->edge_refs)
        return true;
    for (int w = 0; n->edge_refs_ext && w < (n->num_inputs - 64 + 63) / 64; w++)
        if (n->edge_refs_ext[w])
            return true;
    return false;
}

/**
 * Move the input refs held by @p from onto the first replacement node that reads the same tensor,
 * or drop them.
 * @param from (struct IRNode*)
 * @param first (struct IRNode*)
 * @param last (struct IRNode*)
 * @return (void)
 */
void cml_ir_hand_off_edge_refs(struct IRNode* from, struct IRNode* first, struct IRNode* last) {
    for (int i = 0; from && cml_edge_refs_any(from) && i < from->num_inputs; i++) {
        if (!cml_edge_ref_has(from, i))
            continue;
        cml_edge_ref_clear(from, i);
        Tensor* t  = from->inputs[i];
        bool moved = false;
        for (struct IRNode* n = first; n && !moved; n = n == last ? NULL : n->next)
            for (int j = 0; n->inputs && j < n->num_inputs && !moved; j++)
                if (n->inputs[j] == t && !cml_edge_ref_has(n, j))
                    moved = cml_edge_ref_set(n, j);
        if (!moved)
            tensor_free(t);
    }
}

/**
 * Bytes of a tensor list with @p cap entries followed by its position index of 2 * cap int slots.
 * @param cap (int)
 * @return (size_t)
 */
static size_t ref_list_bytes(int cap) { return (size_t)cap * (sizeof(Tensor*) + 2 * sizeof(int)); }

/**
 * Position index trailing a tensor list of capacity @p cap: each slot is a list position + 1, or 0.
 * @param list (Tensor**)
 * @param cap (int)
 * @return (int*)
 */
static int* ref_list_index(Tensor** list, int cap) { return (int*)(list + cap); }

/**
 * Home slot of @p t in a position index of @p nslots slots (a power of two).
 * @param t (const Tensor*)
 * @param nslots (int)
 * @return (int)
 */
static int ref_list_home(const Tensor* t, int nslots) {
    uint64_t h = (uint64_t)(uintptr_t)t * 0x9E3779B97F4A7C15ULL;
    return (int)(h >> 32) & (nslots - 1);
}

/**
 * Record list position @p pos in the position index of @p list.
 * @param list (Tensor**)
 * @param cap (int)
 * @param pos (int)
 * @return (void)
 */
static void ref_list_index_put(Tensor** list, int cap, int pos) {
    int* slots = ref_list_index(list, cap);
    int mask   = 2 * cap - 1;
    int h      = ref_list_home(list[pos], 2 * cap);
    while (slots[h])
        h = (h + 1) & mask;
    slots[h] = pos + 1;
}

/**
 * Rebuild the position index of @p list over its first @p count entries, skipping NULL ones.
 * @param list (Tensor**)
 * @param count (int)
 * @param cap (int)
 * @return (void)
 */
static void ref_list_reindex(Tensor** list, int count, int cap) {
    if (!list || cap <= 0)
        return;
    memset(ref_list_index(list, cap), 0, (size_t)cap * 2 * sizeof(int));
    for (int i = 0; i < count; i++)
        if (list[i])
            ref_list_index_put(list, cap, i);
}

/**
 * Whether @p t is in @p list in expected O(1); with @p clear, NULL every entry holding it.
 * @param list (Tensor**)
 * @param cap (int)
 * @param t (const Tensor*)
 * @param clear (bool)
 * @return (bool)
 */
static bool ref_list_find(Tensor** list, int cap, const Tensor* t, bool clear) {
    if (!list || cap <= 0)
        return false;
    int* slots = ref_list_index(list, cap);
    int mask   = 2 * cap - 1;
    bool found = false;
    for (int h = ref_list_home(t, 2 * cap); slots[h]; h = (h + 1) & mask) {
        if (list[slots[h] - 1] != t)
            continue;
        if (!clear)
            return true;
        list[slots[h] - 1] = NULL;
        found              = true;
    }
    return found;
}

/**
 * Grow an indexed tensor list holding @p count entries to at least @p need, rebuilding its index;
 * false on OOM.
 * @param list (Tensor***)
 * @param count (int)
 * @param cap (int*)
 * @param need (int)
 * @return (bool)
 */
static bool ref_list_reserve(Tensor*** list, int count, int* cap, int need) {
    if (need <= *cap)
        return true;
    int ncap = *cap ? *cap * 2 : 16;
    while (ncap < need)
        ncap *= 2;
    Tensor** grown = cml_realloc(*list, ref_list_bytes(ncap));
    if (!grown)
        return false;
    *list = grown;
    *cap  = ncap;
    ref_list_reindex(grown, count, ncap);
    return true;
}

/**
 * Hand the output of a node the fuser folded away to @p ir, which then frees it at teardown
 * like any node output. On OOM the tensor is simply left unowned.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_adopt_detached(CMLGraph_t ir, Tensor* t) {
    if (!ref_list_reserve(&ir->detached_outputs, ir->detached_count, &ir->detached_cap,
                          ir->detached_count + 1))
        return;
    ir->detached_outputs[ir->detached_count] = t;
    ref_list_index_put(ir->detached_outputs, ir->detached_cap, ir->detached_count++);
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
        ref_list_find(owner->detached_outputs, owner->detached_cap, t, true);
}

/**
 * Whether @p node is on a live gradient path that autodiff may still expand.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
static bool retire_taints_grad(const struct IRNode* node) {
    if (node->grad_inert)
        return false;
    if (node->requires_grad && !node->grad_released)
        return true;
    if (node->requires_grad || (node->output && node->output->requires_grad))
        return false;
    for (int i = 0; i < node->num_inputs; i++) {
        const struct IRNode* p = cml_ir_producer(node, i);
        if (p && (!(p->scratch_idx & RETIRE_SEEN) || (p->scratch_idx & RETIRE_TAINT)))
            return true;
    }
    return false;
}

/**
 * Whether @p node must stay: it is on a live gradient path, or it creates a leaf whose grad a
 * later backward will still accumulate.
 * @param node (const struct IRNode*)
 * @param taint (bool)
 * @return (bool)
 */
static bool retire_keeps_for_grad(const struct IRNode* node, bool taint) {
    if (taint)
        return true;
    return !node->requires_grad && node->output && node->output->requires_grad;
}

/**
 * Whether @p node could be retired right now: executed with its output materialized (or gone),
 * off every grad path, and not shared with a fused kernel or a forward/backward pairing.
 * @param ir (CMLGraph_t)
 * @param node (const struct IRNode*)
 * @return (bool)
 */
static bool retire_candidate(CMLGraph_t ir, const struct IRNode* node) {
    const Tensor* out = node->output;
    if (!node->is_executed || (node->scratch_idx & RETIRE_GRAD) || node->fused_kernel ||
        node->forward_node || node->backward_node)
        return false;
    if (!out)
        return true;
    return out->ir_node == node && (!out->ir_context || out->ir_context == ir) &&
           out->is_executed && (out->data || out->numel == 0);
}

/**
 * Mark @p root and its grad-requiring ancestors released after a non-retaining backward and drop
 * non-leaf grads.
 * @param root (struct IRNode*)
 * @return (void)
 */
void cml_ir_release_grad_graph(struct IRNode* root) {
    if (!root || root->grad_released || !root->requires_grad)
        return;
    int cap = 64, top = 0;
    struct IRNode** stack = cml_malloc((size_t)cap * sizeof(struct IRNode*));
    if (!stack)
        return;
    root->grad_released = true;
    stack[top++]        = root;
    while (top > 0) {
        struct IRNode* n = stack[--top];
        for (int i = 0; i < n->num_inputs; i++) {
            struct IRNode* p = cml_ir_producer(n, i);
            if (!p || p->grad_released || !p->requires_grad)
                continue;
            if (top == cap) {
                struct IRNode** grown = cml_realloc(stack, (size_t)cap * 2 * sizeof(*stack));
                if (!grown)
                    break;
                stack = grown;
                cap *= 2;
            }
            p->grad_released = true;
            stack[top++]     = p;
            Tensor* out      = p->output;
            if (out && out->grad && !out->retains_grad && !tensor_is_leaf(out)) {
                tensor_release(out->grad);
                out->grad = NULL;
            }
        }
    }
    cml_free(stack);
}

/**
 * Drop the slots tensor_free emptied from @p ir's adopted-output list.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void compact_detached(CMLGraph_t ir) {
    int w = 0;
    for (int i = 0; i < ir->detached_count; i++)
        if (ir->detached_outputs[i])
            ir->detached_outputs[w++] = ir->detached_outputs[i];
    ir->detached_count = w;
    ref_list_reindex(ir->detached_outputs, w, ir->detached_cap);
}

/**
 * Order tensors by address for bsearch.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int tensor_ptr_cmp(const void* a, const void* b) {
    uintptr_t x = (uintptr_t)*(Tensor* const*)a, y = (uintptr_t)*(Tensor* const*)b;
    return x < y ? -1 : x > y;
}

/**
 * Drop the graph's reference on every external input and graph-internal adopted output no
 * surviving node still reads; a tensor is freed only if nothing else holds it.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void prune_unread(CMLGraph_t ir) {
    int cap = 0;
    for (struct IRNode* n = ir->head; n; n = n->next)
        cap += n->num_inputs;
    Tensor** live = cap ? cml_malloc((size_t)cap * sizeof(Tensor*)) : NULL;
    if (cap && !live)
        return;
    int nl = 0;
    for (struct IRNode* n = ir->head; n; n = n->next)
        for (int i = 0; n->inputs && i < n->num_inputs; i++)
            if (n->inputs[i] && !(n->input_nodes && n->input_nodes[i]))
                live[nl++] = n->inputs[i];
    if (nl > 1)
        qsort(live, (size_t)nl, sizeof(Tensor*), tensor_ptr_cmp);
    int w = 0;
    for (int i = 0; i < ir->tensor_count; i++) {
        Tensor* t = ir->tensor_refs[i];
        if (!t)
            continue;
        if (nl && bsearch(&t, live, (size_t)nl, sizeof(Tensor*), tensor_ptr_cmp)) {
            ir->tensor_refs[w++] = t;
            continue;
        }
        tensor_free(t);
    }
    ir->tensor_count      = w;
    ir->tensor_refs_count = w;
    ref_list_reindex(ir->tensor_refs, w, ir->tensor_capacity);
    for (int i = 0; i < ir->detached_count; i++) {
        Tensor* t = ir->detached_outputs[i];
        if (!t || !t->graph_internal ||
            (nl && bsearch(&t, live, (size_t)nl, sizeof(Tensor*), tensor_ptr_cmp)))
            continue;
        ir->detached_outputs[i] = NULL;
        if (t->ref_count > 1 || t->external_refs > 0)
            t->ir_context = NULL;
        tensor_free(t);
    }
    compact_detached(ir);
    cml_free(live);
}

typedef struct {
    Tensor* t;
    struct IRNode* node;
    int idx;
} EdgeSlot;

/**
 * Order edge slots by tensor address for bsearch.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int edge_slot_cmp(const void* a, const void* b) {
    uintptr_t x = (uintptr_t)((const EdgeSlot*)a)->t, y = (uintptr_t)((const EdgeSlot*)b)->t;
    return x < y ? -1 : x > y;
}

/**
 * Hand input refs of RETIRE_DROP nodes to surviving readers or drop them; keeps them on OOM.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void retire_release_edges(CMLGraph_t ir) {
    int cap = 0;
    for (struct IRNode* n = ir->head; n; n = n->next)
        if (!(n->scratch_idx & RETIRE_DROP))
            cap += n->num_inputs;
    EdgeSlot* slots = cap ? cml_malloc((size_t)cap * sizeof(EdgeSlot)) : NULL;
    if (cap && !slots)
        return;
    int ns = 0;
    for (struct IRNode* n = ir->head; n; n = n->next)
        for (int i = 0; !(n->scratch_idx & RETIRE_DROP) && n->inputs && i < n->num_inputs; i++)
            if (n->inputs[i] && !cml_edge_ref_has(n, i))
                slots[ns++] = (EdgeSlot){n->inputs[i], n, i};
    if (ns > 1)
        qsort(slots, (size_t)ns, sizeof(EdgeSlot), edge_slot_cmp);
    for (struct IRNode* n = ir->head; n; n = n->next) {
        for (int i = 0; (n->scratch_idx & RETIRE_DROP) && i < n->num_inputs; i++) {
            if (!cml_edge_ref_has(n, i))
                continue;
            cml_edge_ref_clear(n, i);
            EdgeSlot key = {n->inputs[i], NULL, 0};
            EdgeSlot* hit =
                ns ? bsearch(&key, slots, (size_t)ns, sizeof(EdgeSlot), edge_slot_cmp) : NULL;
            while (hit && hit > slots && hit[-1].t == key.t)
                hit--;
            bool moved = false;
            for (; hit && hit < slots + ns && hit->t == key.t && !moved; hit++)
                if (!cml_edge_ref_has(hit->node, hit->idx))
                    moved = cml_edge_ref_set(hit->node, hit->idx);
            if (!moved)
                tensor_free(key.t);
        }
    }
    cml_free(slots);
}

/**
 * Retire executed nodes that no later work can read, adopting their outputs into the graph.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_retire_executed(CMLGraph_t ir) {
    if (!ir || ir->retain_executed || ir->is_view || ir->backward_head)
        return 0;

    for (struct IRNode* n = ir->head; n; n = n->next)
        n->scratch_idx = 0;

    struct IRNode* survivor = NULL;
    int dropped             = 0;
    for (struct IRNode* n = ir->head; n; n = n->next) {
        bool taint     = retire_taints_grad(n);
        n->scratch_idx = RETIRE_SEEN | (taint ? RETIRE_TAINT : 0) |
                         (retire_keeps_for_grad(n, taint) ? RETIRE_GRAD : 0);
        bool was_ready  = n->retire_ready;
        n->retire_ready = retire_candidate(ir, n);
        bool drop       = was_ready && n->retire_ready;
        if (drop && n == ir->decomposed_frontier) {
            if (survivor)
                ir->decomposed_frontier = survivor;
            else
                drop = false;
        }
        if (drop) {
            n->scratch_idx |= RETIRE_DROP;
            dropped++;
        } else {
            survivor = n;
        }
    }

    if (dropped) {
        retire_release_edges(ir);
        for (struct IRNode* n = ir->head; n; n = n->next) {
            if (n->scratch_idx & RETIRE_DROP)
                continue;
            for (int i = 0; n->input_nodes && i < n->num_inputs; i++)
                if (n->input_nodes[i] && (n->input_nodes[i]->scratch_idx & RETIRE_DROP))
                    n->input_nodes[i] = NULL;
        }

        struct IRNode** link = &ir->head;
        struct IRNode* next  = NULL;
        int count            = 0;
        ir->tail             = NULL;
        for (struct IRNode* n = ir->head; n; n = next) {
            next = n->next;
            if (!(n->scratch_idx & RETIRE_DROP)) {
                *link    = n;
                link     = &n->next;
                ir->tail = n;
                count++;
                continue;
            }
            Tensor* out = n->output;
            if (out) {
                out->grad_released = n->grad_released;
                out->ir_node       = NULL;
                out->ir_context    = ir;
                cml_ir_adopt_detached(ir, out);
                n->output = NULL;
            }
            cml_ir_destroy_node(ir, n);
        }
        *link          = NULL;
        ir->node_count = count;
        prune_unread(ir);
    }

    if (!ir->growth_warned && ir->node_count + ir->detached_count > CML_IR_GROWTH_WARN) {
        ir->growth_warned = true;
        fprintf(stderr,
                "WARNING: IR graph holds %d nodes and %d unfreed results after execution; "
                "tensor_free op results you no longer need or call cml_reset_ir_graph_only()\n",
                ir->node_count, ir->detached_count);
    }

    ir->retire_watermark =
        ir->node_count + (ir->node_count / 2 > CML_IR_RETIRE_MIN_NODES ? ir->node_count / 2
                                                                       : CML_IR_RETIRE_MIN_NODES);
    return dropped;
}

/**
 * Copy the node list of @p ir for in-place rewrite passes, borrowing output tensors read-only.
 * @param ir (CMLGraph_t)
 * @return (CMLGraph_t)
 */
CMLGraph_t cml_ir_view(CMLGraph_t ir) {
    CMLGraph_t view = ir ? cml_ir_new(ir->target) : NULL;
    if (!view)
        return NULL;
    view->is_view  = true;
    view->node_seq = ir->node_seq;

    int count = 0;
    for (struct IRNode* src = ir->head; src; src = src->next)
        src->scratch_idx = count++;
    struct IRNode** srcs = cml_malloc((size_t)(count ? 2 * count : 1) * sizeof(struct IRNode*));
    if (!srcs) {
        cml_ir_free(view);
        return NULL;
    }
    struct IRNode** copies = srcs + count;

    int k = 0;
    for (struct IRNode* src = ir->head; src; src = src->next, k++) {
        struct IRNode* n = cml_calloc(1, sizeof(struct IRNode));
        if (!n) {
            cml_free(srcs);
            cml_ir_free(view);
            return NULL;
        }
        srcs[k]   = src;
        copies[k] = n;
        if (view->tail)
            view->tail->next = n;
        else
            view->head = n;
        view->tail = n;
        view->node_count++;

        n->type          = src->type;
        n->id            = src->id;
        n->num_inputs    = src->num_inputs;
        n->ref_count     = 1;
        n->chain_id      = -1;
        n->output        = src->output;
        n->output_dtype  = src->output_dtype;
        n->output_device = src->output_device;
        n->requires_grad = src->requires_grad;
        n->is_executed   = src->is_executed;
        memcpy(n->needs_input_grad, src->needs_input_grad, sizeof(n->needs_input_grad));
        n->scope = cml_strdup(src->scope);
        if (src->output_shape) {
            n->output_shape = tensor_shape_copy(src->output_shape, src->output_ndim);
            n->output_ndim  = src->output_ndim;
        }
        if (src->type == UOP_FILL && src->params) {
            FillParams* fp = cml_malloc(sizeof(FillParams));
            if (fp) {
                *fp       = *(const FillParams*)src->params;
                fp->shape = fp->shape ? tensor_shape_copy(fp->shape, fp->ndim) : NULL;
                n->params = fp;
            }
        }
    }

    for (k = 0; k < count; k++) {
        struct IRNode* src = srcs[k];
        struct IRNode* n   = copies[k];
        if (src->num_inputs <= 0 || !src->input_nodes)
            continue;
        n->input_nodes = cml_calloc((size_t)src->num_inputs, sizeof(struct IRNode*));
        for (int i = 0; n->input_nodes && i < src->num_inputs; i++) {
            struct IRNode* p = src->input_nodes[i];
            if (p && p->scratch_idx >= 0 && p->scratch_idx < count && srcs[p->scratch_idx] == p)
                n->input_nodes[i] = copies[p->scratch_idx];
        }
    }
    cml_free(srcs);
    return view;
}

/**
 * Free an IR graph and everything it owns, freeing shared tensors only once.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_free(CMLGraph_t ir) {
    if (!ir)
        return;

    cml_ir_clear_global_if_current(ir);
    cml_autograd_custom_graph_free(ir);

    FreedSet freed = {0};
    freed.cap      = 64;
    freed.p        = cml_malloc((size_t)freed.cap * sizeof(Tensor*));

    struct IRNode* node = ir->head;
    int node_idx        = 0;
    while (node) {
        if (node->num_inputs < 0) {
            fprintf(stderr, "WARNING: cml_ir_free phase 1: corrupt node %d, num_inputs=%d\n",
                    node_idx, node->num_inputs);
            break;
        }
        if (node->output && !ir->is_view)
            release_graph_output(&freed, node->output);
        node->output = NULL;
        node         = node->next;
        node_idx++;
    }

    node     = ir->backward_head;
    node_idx = 0;
    while (node) {
        if (node->num_inputs < 0) {
            fprintf(stderr, "WARNING: cml_ir_free phase 1b: corrupt backward node %d\n", node_idx);
            break;
        }
        if (node->output) {
            release_graph_output(&freed, node->output);
            node->output = NULL;
        }
        node = node->next;
        node_idx++;
    }

    for (int i = 0; i < ir->detached_count; i++)
        if (ir->detached_outputs[i])
            release_graph_output(&freed, ir->detached_outputs[i]);
    cml_free(ir->detached_outputs);
    ir->detached_outputs = NULL;
    ir->detached_count   = 0;
    ir->detached_cap     = 0;

    if (ir->tensor_refs) {
        if (freed.p && freed.n > 1)
            qsort(freed.p, (size_t)freed.n, sizeof(Tensor*), freed_set_cmp);
        for (int i = 0; i < ir->tensor_refs_count; i++) {
            if (ir->tensor_refs[i]) {
                Tensor* tr = ir->tensor_refs[i];
                if (!freed.p || freed_set_contains(&freed, tr)) {
                    ir->tensor_refs[i] = NULL;
                    continue;
                }
                if (tr->ir_context == ir)
                    tr->ir_context = NULL;
                tensor_free(tr);
                ir->tensor_refs[i] = NULL;
            }
        }
        cml_free(ir->tensor_refs);
        ir->tensor_refs       = NULL;
        ir->tensor_refs_count = 0;
    }

    cml_free(freed.p);

    cml_intern_table_free(ir->intern_table);
    ir->intern_table = NULL;

    struct IRNode* lists[] = {ir->head, ir->backward_head};
    for (int l = 0; l < 2; l++)
        for (node = lists[l]; node; node = node->next)
            if (node->fused_kernel && node->fused_kernel->ops && node->fused_kernel->ops[0] == node)
                free_fused_kernel(node->fused_kernel);

    node     = ir->head;
    node_idx = 0;
    while (node) {
        struct IRNode* next = node->next;
        if (node->num_inputs < 0) {
            fprintf(stderr, "WARNING: cml_ir_free phase 2: corrupt node %d, stopping\n", node_idx);
            break;
        }
        node->ref_count = 1;
        free_ir_node(node);
        node = next;
        node_idx++;
    }
    ir->head       = NULL;
    ir->tail       = NULL;
    ir->node_count = 0;

    node     = ir->backward_head;
    node_idx = 0;
    while (node) {
        struct IRNode* next = node->next;
        if (node->num_inputs < 0) {
            fprintf(stderr, "WARNING: cml_ir_free phase 2b: corrupt backward node %d, stopping\n",
                    node_idx);
            break;
        }
        node->ref_count = 1;
        free_ir_node(node);
        node = next;
        node_idx++;
    }
    ir->backward_head = NULL;

    ir->tensor_count = 0;

    if (ir->grad_publish_log) {
        cml_free(ir->grad_publish_log);
        ir->grad_publish_log   = NULL;
        ir->grad_publish_count = 0;
        ir->grad_publish_cap   = 0;
    }

    if (ir->execution_results) {
        cml_free(ir->execution_results);
        ir->execution_results       = NULL;
        ir->execution_results_count = 0;
    }

    cml_free(ir);
}

/**
 * Whether reusing interned @p existing keeps grad flags consistent with the current grad mode and
 * inputs.
 * @param existing (const struct IRNode*)
 * @param inputs (Tensor**)
 * @param n (int)
 * @return (bool)
 */
static bool intern_grad_matches(const struct IRNode* existing, Tensor** inputs, int n) {
    bool any = false;
    for (int i = 0; i < n; i++)
        any |= inputs[i] && inputs[i]->requires_grad;
    if (existing->requires_grad != (any && autograd_is_grad_enabled()))
        return false;
    for (int i = 0; existing->requires_grad && i < n; i++)
        if ((inputs[i] && inputs[i]->requires_grad) != existing->needs_input_grad[i])
            return false;
    return true;
}

/**
 * Append a uop node to @p ir (or reuse an interned equivalent), linking each input to its
 * producer in @p ir and taking input refcounts. ADD/MUL operands are stored in tensor-uid order in
 * node->inputs; @p inputs itself is never reordered. Returns 0 on success, -1 on failure.
 * @param ir (CMLGraph_t)
 * @param type (UOpType)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param params (void*)
 * @return (int)
 */
int cml_ir_add_uop(CMLGraph_t ir, UOpType type, Tensor** inputs, int num_inputs, void* params) {
    if (!ir || (num_inputs > 0 && !inputs) || num_inputs < 0) {
        LOG_ERROR("Invalid parameters for cml_ir_add_uop");
        return -1;
    }

    Tensor* canon[2];
    if ((type == UOP_ADD || type == UOP_MUL) && num_inputs == 2 && inputs[0] && inputs[1] &&
        cml_tensor_uid(inputs[1]) < cml_tensor_uid(inputs[0])) {
        canon[0] = inputs[1];
        canon[1] = inputs[0];
        inputs   = canon;
    }

    struct IRNode* input_nodes[8];
    int key_count = num_inputs < 8 ? num_inputs : 8;
    for (int i = 0; i < key_count; i++)
        input_nodes[i] = (inputs[i] && inputs[i]->ir_node) ? inputs[i]->ir_node : NULL;
    int dtype = (num_inputs > 0 && inputs[0]) ? (int)inputs[0]->dtype : 0;
    unsigned char pbuf[512];
    size_t plen = params ? cml_node_params_serialize((int)type, params, pbuf, sizeof(pbuf)) : 0;
    const void* pkey = plen ? pbuf : NULL;
    uint64_t hash =
        cml_intern_hash_node((int)type, dtype, input_nodes, inputs, key_count, pkey, plen);

    if (ir->intern_table && num_inputs > 0 && (params == NULL || plen > 0)) {
        struct IRNode* existing = cml_intern_lookup(ir->intern_table, hash, (int)type, dtype,
                                                    input_nodes, inputs, key_count, pkey, plen);
        if (existing && existing->output && !existing->is_executed &&
            intern_grad_matches(existing, inputs, key_count)) {
            existing->ref_count++;
            ir->last_result = existing;
            if (params) {
                struct IRNode tmp = {0};
                tmp.type          = type;
                tmp.params        = params;
                cml_ir_free_node_params(&tmp);
            }
            return 0;
        }
    }

    struct IRNode* node = cml_calloc(1, sizeof(struct IRNode));
    if (!node)
        return -1;

    node->type       = type;
    node->num_inputs = num_inputs;

    if (num_inputs > 0) {
        node->input_nodes = cml_calloc((size_t)num_inputs, sizeof(struct IRNode*));
        node->inputs      = cml_malloc((size_t)num_inputs * sizeof(Tensor*));
        if (!node->input_nodes || !node->inputs) {
            cml_free(node->input_nodes);
            cml_free(node->inputs);
            cml_free(node);
            return -1;
        }
        memcpy(node->inputs, inputs, (size_t)num_inputs * sizeof(Tensor*));
    }

    if (!ref_list_reserve(&ir->tensor_refs, ir->tensor_count, &ir->tensor_capacity,
                          ir->tensor_count + num_inputs)) {
        cml_free(node->input_nodes);
        cml_free(node->inputs);
        cml_free(node);
        return -1;
    }
    ir->tensor_refs_capacity = ir->tensor_capacity;

    for (int i = 0; i < num_inputs; i++) {
        Tensor* t = inputs[i];
        if (!t)
            continue;
        if (t->ir_node && t->ir_context == ir) {
            node->input_nodes[i] = t->ir_node;
            if (cml_edge_ref_set(node, i))
                t->ref_count++;
            continue;
        }
        if (!ref_list_find(ir->tensor_refs, ir->tensor_capacity, t, false)) {
            ir->tensor_refs[ir->tensor_count] = t;
            ref_list_index_put(ir->tensor_refs, ir->tensor_capacity, ir->tensor_count++);
            ir->tensor_refs_count = ir->tensor_count;
            t->ref_count++;
        }
    }

    node->id     = cml_ir_next_node_id(ir);
    node->params = params;
    node->next   = NULL;
    node->output = NULL;

    node->input_shapes = NULL;
    node->input_ndims  = NULL;
    node->output_shape = NULL;
    node->output_ndim  = 0;
    node->broadcast    = NULL;

    node->requires_grad = false;
    memset(node->needs_input_grad, 0, sizeof(node->needs_input_grad));

    for (int i = 0; i < num_inputs; i++) {
        if (inputs[i] && inputs[i]->requires_grad) {
            node->requires_grad = true;
            if (i < (int)(sizeof(node->needs_input_grad) / sizeof(node->needs_input_grad[0])))
                node->needs_input_grad[i] = true;
        }
    }

    node->backward_node      = NULL;
    node->forward_node       = NULL;
    node->saved_for_backward = NULL;

    node->is_executed      = false;
    node->exec_failed      = false;
    node->execution_result = NULL;

    node->is_used        = false;
    node->is_fused       = false;
    node->fusion_type    = FUSION_NONE;
    node->fused_kernel   = NULL;
    node->use_count      = 0;
    node->users          = NULL;
    node->users_capacity = 0;
    node->chain_id       = -1;

    node->ref_count = 1;
    node->scope     = NULL;
    {
        const char* sc = cml_ir_scope_current();
        if (sc)
            node->scope = cml_strdup(sc);
    }
    if (cml_flame_enabled()) {
        node->build_stack = cml_capture_build_stack();
        if (cml_stack_is_internal(node->build_stack)) {
            const char* inherited = NULL;
            for (int i = 0; i < num_inputs && !inherited; i++) {
                struct IRNode* in =
                    (inputs[i] && inputs[i]->ir_node) ? (struct IRNode*)inputs[i]->ir_node : NULL;
                if (in && in->build_stack)
                    inherited = in->build_stack;
            }
            if (inherited) {
                cml_free(node->build_stack);
                node->build_stack = cml_strdup(inherited);
            }
        }
    } else {
        node->build_stack = NULL;
    }
    node->hash = hash;

    if (ir->intern_table)
        cml_intern_insert(ir->intern_table, node);

    if (!ir->head) {
        ir->head = node;
        ir->tail = node;
    } else {
        ir->tail->next = node;
        ir->tail       = node;
    }

    ir->node_count++;
    ir->last_result = node;

    ir->is_executed = false;

    return 0;
}

/** Node of interest at the graph's end: the most recent result, else the tail. */
struct IRNode* cml_ir_get_tail(CMLGraph_t ir) {
    if (!ir)
        return NULL;
    return ir->last_result ? ir->last_result : ir->tail;
}

/**
 * Legacy codegen entry point, now removed; always logs an error and returns NULL.
 * @param ir (CMLGraph_t)
 * @param output_file (const char*)
 * @return (char*)
 */
char* cml_ir_compile(CMLGraph_t ir, const char* output_file) {
    if (!ir)
        return NULL;

    LOG_ERROR("Legacy codegen has been removed. Please use the LLVM backend.");
    (void)output_file;
    return NULL;
}

/**
 * Render the graph as a human-readable listing of numbered ops. Caller frees.
 * @param ir (CMLGraph_t)
 * @return (char*)
 */
char* cml_ir_to_string(CMLGraph_t ir) {
    if (!ir)
        return NULL;

    size_t buffer_size = 2048;
    char* str          = cml_malloc(buffer_size);
    if (!str)
        return NULL;

    size_t offset = 0;
#define IR_STR_APPEND(...)                                                                         \
    do {                                                                                           \
        if (offset < buffer_size) {                                                                \
            int _r = snprintf(str + offset, buffer_size - offset, __VA_ARGS__);                    \
            if (_r > 0)                                                                            \
                offset += (size_t)_r;                                                              \
            if (offset >= buffer_size)                                                             \
                offset = buffer_size - 1;                                                          \
        }                                                                                          \
    } while (0)
    IR_STR_APPEND("IR (target: %d, nodes: %d):\n", ir->target, ir->node_count);

    struct IRNode* node = ir->head;
    size_t idx          = 0;
    while (node && offset < buffer_size - 100) {
        char label[32];
        IR_STR_APPEND("  %zu: %s(", idx++, uop_type_to_string(node->type));
        for (int i = 0; i < node->num_inputs; i++)
            IR_STR_APPEND("%s%s", i > 0 ? ", " : "",
                          cml_ir_input_label(node, i, label, sizeof(label)));
        IR_STR_APPEND(") -> %s\n", cml_ir_node_label(node, label, sizeof(label)));
        node = node->next;
    }
#undef IR_STR_APPEND

    return str;
}

#define IR_TENSOR_MAX_NDIM 16

/**
 * Resolve a tensor's effective shape, preferring its IR node's output shape.
 * @param t (const Tensor*)
 * @param out_shape (const int**)
 * @param out_ndim (int*)
 * @return (bool)
 */
static bool ir_tensor_resolve_shape(const Tensor* t, const int** out_shape, int* out_ndim) {
    if (!t || !out_shape || !out_ndim)
        return false;

    if (t->ir_node && t->ir_node->output_shape && t->ir_node->output_ndim > 0 &&
        t->ir_node->output_ndim <= IR_TENSOR_MAX_NDIM) {
        *out_shape = t->ir_node->output_shape;
        *out_ndim  = t->ir_node->output_ndim;
        return true;
    }

    if (t->shape && t->ndim > 0 && t->ndim <= IR_TENSOR_MAX_NDIM) {
        *out_shape = t->shape;
        *out_ndim  = t->ndim;
        return true;
    }

    return false;
}

/**
 * Hand @p shape to @p node, freeing any shape it already owns: an interned node comes back
 * from cml_ir_add_uop already shaped, and its builder sets the shape again.
 * @param node (struct IRNode*)
 * @param shape (int*)
 * @param ndim (int)
 * @return (void)
 */
void cml_ir_set_output_shape(struct IRNode* node, int* shape, int ndim) {
    cml_free(node->output_shape);
    node->output_shape = shape;
    node->output_ndim  = ndim;
}

/**
 * Format a shape as "[d0, d1, ...]" into buf, truncating to size.
 * @param shape (const int*)
 * @param ndim (int)
 * @param buf (char*)
 * @param size (size_t)
 * @return (const char*)
 */
const char* cml_shape_format(const int* shape, int ndim, char* buf, size_t size) {
    if (!buf || size == 0)
        return "";
    size_t pos = (size_t)snprintf(buf, size, "[");
    for (int i = 0; shape && i < ndim && pos < size; i++)
        pos += (size_t)snprintf(buf + pos, size - pos, i ? ", %d" : "%d", shape[i]);
    if (pos < size)
        snprintf(buf + pos, size - pos, "]");
    return buf;
}

/**
 * Free the per-input shape copies gathered by cml_ir_compute_broadcast_shape.
 * @param shapes (int**)
 * @param ndims (int*)
 * @param count (int)
 * @return (void)
 */
static void ir_free_input_shapes(int** shapes, int* ndims, int count) {
    for (int j = 0; shapes && j < count; j++)
        cml_free(shapes[j]);
    cml_free(shapes);
    cml_free(ndims);
}

/**
 * Replace a node's input list, freeing the old inputs, producers and recorded input shapes.
 * @param node (struct IRNode*)
 * @param inputs (Tensor**)
 * @param input_nodes (struct IRNode**)
 * @param n (int)
 * @return (void)
 */
void cml_ir_set_inputs(struct IRNode* node, Tensor** inputs, struct IRNode** input_nodes, int n) {
    ir_free_input_shapes(node->input_shapes, node->input_ndims, node->num_inputs);
    node->input_shapes = NULL;
    node->input_ndims  = NULL;
    cml_free(node->inputs);
    cml_free(node->input_nodes);
    node->inputs      = inputs;
    node->input_nodes = input_nodes;
    node->num_inputs  = n;
}

/**
 * Compute and store the broadcasted output shape for a multi-input node;
 * logs the operand shapes and failing dim and returns -1 on mismatch or allocation failure.
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_ir_compute_broadcast_shape(struct IRNode* node) {
    if (!node || node->num_inputs < 2) {
        LOG_ERROR("Broadcast needs a node with at least two inputs");
        return -1;
    }

    if (node->input_shapes) {
        for (int i = 0; i < node->num_inputs; i++)
            cml_free(node->input_shapes[i]);
        cml_free(node->input_shapes);
        node->input_shapes = NULL;
    }
    cml_free(node->input_ndims);
    node->input_ndims = NULL;

    const char* op = uop_type_to_string(node->type);

    int** input_shapes = cml_calloc((size_t)node->num_inputs, sizeof(int*));
    int* input_ndims   = cml_malloc((size_t)node->num_inputs * sizeof(int));
    if (!input_shapes || !input_ndims) {
        LOG_ERROR("%s: out of memory computing broadcast shape", op);
        ir_free_input_shapes(input_shapes, input_ndims, 0);
        return -1;
    }

    for (int i = 0; i < node->num_inputs; i++) {
        const int* src = NULL;
        if (!node->inputs[i] || !ir_tensor_resolve_shape(node->inputs[i], &src, &input_ndims[i])) {
            LOG_ERROR("%s: cannot resolve the shape of input %d for broadcasting", op, i);
            ir_free_input_shapes(input_shapes, input_ndims, i);
            return -1;
        }
        input_shapes[i] = tensor_shape_copy((int*)src, input_ndims[i]);
        if (!input_shapes[i]) {
            LOG_ERROR("%s: out of memory computing broadcast shape", op);
            ir_free_input_shapes(input_shapes, input_ndims, i);
            return -1;
        }
    }

    int max_ndim = 0;
    for (int i = 0; i < node->num_inputs; i++) {
        if (input_ndims[i] > max_ndim)
            max_ndim = input_ndims[i];
    }

    int* output_shape = cml_malloc((size_t)max_ndim * sizeof(int));
    if (!output_shape) {
        LOG_ERROR("%s: out of memory computing broadcast shape", op);
        ir_free_input_shapes(input_shapes, input_ndims, node->num_inputs);
        return -1;
    }

    for (int d = 0; d < max_ndim; d++) {
        int max_dim = 1;
        int max_src = -1;
        for (int i = 0; i < node->num_inputs; i++) {
            int dim_idx = input_ndims[i] - max_ndim + d;
            if (dim_idx < 0)
                continue;
            int dim = input_shapes[i][dim_idx];
            if (dim == 1)
                continue;
            if (max_src >= 0 && dim != max_dim) {
                char sa[128], sb[128];
                LOG_ERROR(
                    "%s: shapes %s and %s are not broadcastable (dim %d: %d vs %d)", op,
                    cml_shape_format(input_shapes[max_src], input_ndims[max_src], sa, sizeof(sa)),
                    cml_shape_format(input_shapes[i], input_ndims[i], sb, sizeof(sb)), d - max_ndim,
                    max_dim, dim);
                cml_free(output_shape);
                ir_free_input_shapes(input_shapes, input_ndims, node->num_inputs);
                return -1;
            }
            max_dim = dim;
            max_src = i;
        }
        output_shape[d] = max_dim;
    }

    cml_ir_set_output_shape(node, output_shape, max_ndim);
    node->input_shapes = input_shapes;
    node->input_ndims  = input_ndims;

    return 0;
}

/**
 * Producer of @p node's input @p i, or NULL when that input comes from outside the graph.
 * @param node (const struct IRNode*)
 * @param i (int)
 * @return (struct IRNode*)
 */
struct IRNode* cml_ir_producer(const struct IRNode* node, int i) {
    if (!node || !node->input_nodes || i < 0 || i >= node->num_inputs)
        return NULL;
    return node->input_nodes[i];
}

/**
 * True when input @p i of @p a and input @p j of @p b read the same value: the same producer, or
 * the same tensor from outside the graph.
 * @param a (const struct IRNode*)
 * @param i (int)
 * @param b (const struct IRNode*)
 * @param j (int)
 * @return (bool)
 */
bool cml_ir_same_input(const struct IRNode* a, int i, const struct IRNode* b, int j) {
    struct IRNode* pa = cml_ir_producer(a, i);
    struct IRNode* pb = cml_ir_producer(b, j);
    if (pa || pb)
        return pa == pb;
    Tensor* ta = (a && a->inputs && i >= 0 && i < a->num_inputs) ? a->inputs[i] : NULL;
    Tensor* tb = (b && b->inputs && j >= 0 && j < b->num_inputs) ? b->inputs[j] : NULL;
    return ta && ta == tb;
}

/**
 * Next unused node id of @p ir.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_next_node_id(CMLGraph_t ir) { return ir ? ++ir->node_seq : 0; }

/**
 * Format @p node's display name ("t<id>") into @p buf.
 * @param node (const struct IRNode*)
 * @param buf (char*)
 * @param size (size_t)
 * @return (const char*)
 */
const char* cml_ir_node_label(const struct IRNode* node, char* buf, size_t size) {
    snprintf(buf, size, "t%llu", node ? (unsigned long long)node->id : 0ULL);
    return buf;
}

/**
 * Format the display name of @p node's input @p i into @p buf: its producer's name, "in<uid>" for
 * a tensor from outside the graph, or "null".
 * @param node (const struct IRNode*)
 * @param i (int)
 * @param buf (char*)
 * @param size (size_t)
 * @return (const char*)
 */
const char* cml_ir_input_label(const struct IRNode* node, int i, char* buf, size_t size) {
    struct IRNode* producer = cml_ir_producer(node, i);
    if (producer)
        return cml_ir_node_label(producer, buf, size);
    Tensor* t = (node && node->inputs && i >= 0 && i < node->num_inputs) ? node->inputs[i] : NULL;
    if (t)
        snprintf(buf, size, "in%llu", (unsigned long long)cml_tensor_uid(t));
    else
        snprintf(buf, size, "null");
    return buf;
}

/**
 * Remove @p node from the graph's linked list without freeing it.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (void)
 */
void cml_ir_unlink_node(CMLGraph_t ir, struct IRNode* node) {
    if (!ir || !node)
        return;

    if (ir->head == node) {
        ir->head = node->next;
        if (ir->tail == node)
            ir->tail = NULL;
        ir->node_count--;
        return;
    }

    struct IRNode* prev = ir->head;
    while (prev && prev->next != node)
        prev = prev->next;
    if (prev) {
        prev->next = node->next;
        if (ir->tail == node)
            ir->tail = prev;
        ir->node_count--;
    }
}

/**
 * Repoint every input edge on @p old_node at @p new_node (NULL drops the edges).
 * @param ir (CMLGraph_t)
 * @param old_node (const struct IRNode*)
 * @param new_node (struct IRNode*)
 * @return (void)
 */
void cml_ir_replace_refs(CMLGraph_t ir, const struct IRNode* old_node, struct IRNode* new_node) {
    if (!ir || !old_node)
        return;
    for (struct IRNode* n = ir->head; n; n = n->next)
        for (int i = 0; n->input_nodes && i < n->num_inputs; i++)
            if (n->input_nodes[i] == old_node)
                n->input_nodes[i] = new_node;
}

/**
 * Splice @p new_node into the list just ahead of @p before (appends if @p before is NULL).
 * @param ir (CMLGraph_t)
 * @param new_node (struct IRNode*)
 * @param before (struct IRNode*)
 * @return (void)
 */
void cml_ir_insert_before(CMLGraph_t ir, struct IRNode* new_node, struct IRNode* before) {
    if (!ir || !new_node)
        return;
    new_node->next = NULL;

    if (!before || !ir->head) {
        if (ir->tail)
            ir->tail->next = new_node;
        else
            ir->head = new_node;
        ir->tail = new_node;
        ir->node_count++;
        return;
    }

    if (ir->head == before) {
        new_node->next = before;
        ir->head       = new_node;
        ir->node_count++;
        return;
    }

    struct IRNode* prev = ir->head;
    while (prev && prev->next != before)
        prev = prev->next;

    if (prev) {
        new_node->next = before;
        prev->next     = new_node;
    } else {
        ir->tail->next = new_node;
        ir->tail       = new_node;
    }
    ir->node_count++;
}

#define IR_SCOPE_MAX_DEPTH 32
#define IR_SCOPE_MAX_LEN 256

static _Thread_local char g_scope_path[IR_SCOPE_MAX_LEN];
static _Thread_local int g_scope_ends[IR_SCOPE_MAX_DEPTH];
static _Thread_local int g_scope_depth = 0;

#define CML_BT_MAX 40
#define CML_BT_SKIP 2

typedef struct {
    void* addrs[CML_BT_MAX];
    int n;
    char* folded;
} BtEntry;
static BtEntry g_bt[64];
static int g_bt_n = 0;
#ifndef _WIN32
static pthread_mutex_t g_bt_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

/**
 * Extract the function name from a backtrace_symbols frame, or empty when it has no symbol.
 * @param raw (const char*)
 * @param out (char*)
 * @param cap (size_t)
 * @return (void)
 */
static void bt_symbol(const char* raw, char* out, size_t cap) {
    out[0]           = '\0';
    const char* open = strchr(raw, '(');
    const char* plus = open ? strchr(open, '+') : NULL;
    const char* end  = plus ? plus : (open ? strchr(open, ')') : NULL);
    if (!open || !end || end <= open + 1)
        return;
    size_t n = (size_t)(end - open - 1);
    if (n >= cap)
        n = cap - 1;
    memcpy(out, open + 1, n);
    out[n] = '\0';
}

/**
 * Frames that are pure plumbing: they appear in every stack and say nothing
 * about which part of the model is being built.
 * @param fn (const char*)
 * @return (int)
 */
static int bt_is_noise(const char* fn) {
    static const char* skip[] = {
        "cml_ir_add_uop",     "cml_ir_create_node",     "ir_node_create",
        "uop_binary_ex",      "uop_unary_noparam",      "uop_reduce_ex",
        "finish_source_node", "attach_movement_op",     "_start",
        "__libc_start_main",  "__libc_start_call_main", NULL,
    };
    for (int i = 0; skip[i]; i++)
        if (strcmp(fn, skip[i]) == 0)
            return 1;
    return 0;
}

/**
 * True when a stack is rooted in the compiler rather than in model code.
 * @param folded (const char*)
 * @return (int)
 */
static int cml_stack_is_internal(const char* folded) {
    if (!folded || !*folded)
        return 1;
    static const char* passes[] = {
        "cml_ir_decompose", "cml_ir_fuse_elementwise", "cml_ir_fuse_into_consumers",
        "cml_ir_optimize",  "cml_ir_execute",          "cpu_execute_ir",
        "cml_ir_reexecute", "cml_ir_execute_up_to",    NULL,
    };
    for (int i = 0; passes[i]; i++)
        if (strstr(folded, passes[i]))
            return 1;
    return 0;
}

/**
 * Capture and fold the current build-time call stack, interning identical
 * stacks so each distinct call path is symbolized only once.
 * @return (char*)
 */
static char* cml_capture_build_stack(void) {
#ifdef _WIN32
    return NULL;
#else
    void* addrs[CML_BT_MAX];
    int n = backtrace(addrs, CML_BT_MAX);
    if (n <= CML_BT_SKIP)
        return NULL;

    pthread_mutex_lock(&g_bt_lock);
    for (int i = 0; i < g_bt_n; i++) {
        if (g_bt[i].n == n && memcmp(g_bt[i].addrs, addrs, (size_t)n * sizeof(void*)) == 0) {
            char* hit = g_bt[i].folded ? cml_strdup(g_bt[i].folded) : NULL;
            pthread_mutex_unlock(&g_bt_lock);
            return hit;
        }
    }
    pthread_mutex_unlock(&g_bt_lock);

    char** syms = backtrace_symbols(addrs, n);
    if (!syms)
        return NULL;

    char buf[2048];
    size_t len = 0;
    for (int i = n - 1; i >= CML_BT_SKIP; i--) {
        char fn[192];
        bt_symbol(syms[i], fn, sizeof(fn));
        if (!fn[0] || bt_is_noise(fn))
            continue;
        size_t need = strlen(fn) + (len ? 1 : 0);
        if (len + need >= sizeof(buf))
            break;
        if (len)
            buf[len++] = ';';
        memcpy(buf + len, fn, strlen(fn));
        len += strlen(fn);
    }
    buf[len] = '\0';
    free(syms);
    if (!len)
        return NULL;

    pthread_mutex_lock(&g_bt_lock);
    if (g_bt_n < (int)(sizeof(g_bt) / sizeof(g_bt[0]))) {
        BtEntry* e = &g_bt[g_bt_n];
        memcpy(e->addrs, addrs, (size_t)n * sizeof(void*));
        e->n      = n;
        e->folded = cml_strdup(buf);
        g_bt_n++;
    }
    pthread_mutex_unlock(&g_bt_lock);
    return cml_strdup(buf);
#endif
}

/**
 * Push @p name onto the thread-local module scope path (for graph grouping). Every push counts
 * toward the depth, even one too deep or too long to name, so each pop undoes exactly one.
 * @param name (const char*)
 * @return (void)
 */
void cml_ir_scope_push(const char* name) {
    if (!cml_viz_enabled())
        return;
    if (g_scope_depth < IR_SCOPE_MAX_DEPTH) {
        int len = (int)strlen(g_scope_path);
        int add = name && *name ? (int)strlen(name) + (len > 0) : 0;
        if (add && len + add < IR_SCOPE_MAX_LEN) {
            if (len > 0)
                g_scope_path[len++] = '/';
            strcpy(g_scope_path + len, name);
        }
        g_scope_ends[g_scope_depth] = (int)strlen(g_scope_path);
    }
    g_scope_depth++;
}

/**
 * Pop the innermost module scope, truncating the path back to its parent.
 * @return (void)
 */
void cml_ir_scope_pop(void) {
    if (!cml_viz_enabled() || g_scope_depth <= 0)
        return;
    if (--g_scope_depth < IR_SCOPE_MAX_DEPTH)
        g_scope_path[g_scope_depth > 0 ? g_scope_ends[g_scope_depth - 1] : 0] = '\0';
}

/**
 * Current module scope path, or NULL when scoping is disabled or empty.
 * @return (const char*)
 */
const char* cml_ir_scope_current(void) {
    return (cml_viz_enabled() && g_scope_path[0]) ? g_scope_path : NULL;
}
