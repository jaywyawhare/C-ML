#include "ops/ir/intern.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include <stdlib.h>
#include <string.h>

#define INTERN_INITIAL_CAPACITY 64
#define INTERN_LOAD_FACTOR_NUM 3
#define INTERN_LOAD_FACTOR_DEN 4

#define FNV_OFFSET_BASIS CML_FNV_OFFSET_BASIS

/**
 * Fold @p len bytes into an FNV-1a hash.
 * @param h (uint64_t)
 * @param data (const void*)
 * @param len (size_t)
 * @return (uint64_t)
 */
uint64_t cml_fnv1a_bytes(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= CML_FNV_PRIME;
    }
    return h;
}

/**
 * Structural graph hash keying caches that reuse only shape-dependent state (execution-plan
 * buffers, TinyJit replay of the live nodes): each node's op, arity, output dtype and shape,
 * movement and reduce params, and its wiring (distance to each producer node, or the leaf's dtype
 * and shape). Scalar params are left out; cml_ir_graph_code_hash covers everything.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_hash(CMLGraph_t ir) {
    if (!ir || !ir->head)
        return 0;

    uint64_t hash = CML_FNV_OFFSET_BASIS;
    unsigned char pbuf[512];
    for (struct IRNode* node = ir->head; node; node = node->next) {
        int head[3] = {(int)node->type, node->num_inputs, (int)node->output_dtype};
        hash        = cml_fnv1a_bytes(hash, head, sizeof(head));
        if (node->output_shape && node->output_ndim > 0)
            hash =
                cml_fnv1a_bytes(hash, node->output_shape, sizeof(int) * (size_t)node->output_ndim);
        size_t plen = cml_node_params_serialize(node->type, node->params, pbuf, sizeof(pbuf));
        if (plen)
            hash = cml_fnv1a_bytes(hash, pbuf, plen);
        for (int i = 0; i < node->num_inputs; i++) {
            struct IRNode* src = node->input_nodes ? node->input_nodes[i] : NULL;
            Tensor* in         = node->inputs ? node->inputs[i] : NULL;
            uint64_t dist      = src ? node->id - src->id : 0;
            hash               = cml_fnv1a_bytes(hash, &dist, sizeof(dist));
            if (!src && in) {
                int leaf[2] = {(int)in->dtype, in->ndim};
                hash        = cml_fnv1a_bytes(hash, leaf, sizeof(leaf));
                hash        = cml_fnv1a_bytes(hash, in->shape, sizeof(int) * (size_t)in->ndim);
            }
        }
    }
    return hash;
}

#define CODE_FOLD(v) (h = cml_fnv1a_bytes(h, &(v), sizeof(v)))
#define CODE_FOLD_ARR(ptr, n)                                                                      \
    do {                                                                                           \
        int present_ = (ptr) != NULL && (n) > 0;                                                   \
        CODE_FOLD(present_);                                                                       \
        if (present_)                                                                              \
            h = cml_fnv1a_bytes(h, (ptr), sizeof(*(ptr)) * (size_t)(n));                           \
    } while (0)

/**
 * Fold a fused elementwise program (steps, operand refs, constants, index maps) into @p h.
 * @param h (uint64_t)
 * @param p (const FusedElementwiseParams*)
 * @param numel (size_t) - elements each index map covers
 * @return (uint64_t)
 */
static uint64_t fused_code_hash(uint64_t h, const FusedElementwiseParams* p, size_t numel) {
    int present = p != NULL;
    CODE_FOLD(present);
    if (!p)
        return h;
    CODE_FOLD(p->num_steps);
    CODE_FOLD_ARR(p->op, p->num_steps);
    CODE_FOLD_ARR(p->a, p->num_steps);
    CODE_FOLD_ARR(p->b, p->num_steps);
    CODE_FOLD_ARR(p->c, p->num_steps);
    CODE_FOLD_ARR(p->konst, p->num_steps);
    CODE_FOLD(p->num_in);
    for (int k = 0; p->in_index && k < p->num_in; k++)
        CODE_FOLD_ARR(p->in_index[k], numel);
    return h;
}

/**
 * Fold every field of a node's params that execution or code generation reads into @p h; an
 * unknown params struct folds its address, so such nodes never share a key.
 * @param h (uint64_t)
 * @param node (const struct IRNode*)
 * @return (uint64_t)
 */
static uint64_t node_code_hash(uint64_t h, const struct IRNode* node) {
    size_t numel = node->output ? node->output->numel : 0;
    h            = fused_code_hash(h, node->prologue, numel * node->prologue_len);
    CODE_FOLD(node->prologue_len);
    CODE_FOLD(node->prologue_inner);
    CODE_FOLD(node->gemm_trans);
    const void* params = node->params;
    if (!params)
        return h;
    switch (node->type) {
    case UOP_ELU:
    case UOP_CLAMP:
    case UOP_CELU: {
        const ClampParams* p = params;
        CODE_FOLD(p->min_val);
        CODE_FOLD(p->max_val);
        break;
    }
    case UOP_CUMSUM:
    case UOP_CUMPROD:
    case UOP_CUMMAX:
    case UOP_CUMMIN:
    case UOP_LOGCUMSUMEXP:
        CODE_FOLD(((const CumsumParams*)params)->dim);
        break;
    case UOP_TRIU:
    case UOP_TRIL:
        CODE_FOLD(((const TriParams*)params)->diagonal);
        break;
    case UOP_PAD: {
        const PadParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->pad_widths, 2 * p->num_dims);
        CODE_FOLD(p->value);
        CODE_FOLD(p->mode);
        break;
    }
    case UOP_FILL: {
        const FillParams* p = params;
        CODE_FOLD(p->value);
        CODE_FOLD(p->ndim);
        CODE_FOLD_ARR(p->shape, p->ndim);
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        break;
    }
    case UOP_GATHER:
        CODE_FOLD(((const GatherParams*)params)->dim);
        break;
    case UOP_RESHAPE:
    case UOP_EXPAND: {
        const ShapeParams* p = params;
        CODE_FOLD(p->new_ndim);
        CODE_FOLD_ARR(p->new_shape, p->new_ndim);
        break;
    }
    case UOP_PERMUTE: {
        const PermuteParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->perm, p->num_dims);
        break;
    }
    case UOP_STRIDE: {
        const StrideParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->new_strides, p->num_dims);
        break;
    }
    case UOP_SLICE: {
        const SliceParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->start, p->num_dims);
        CODE_FOLD_ARR(p->end, p->num_dims);
        CODE_FOLD_ARR(p->step, p->num_dims);
        break;
    }
    case UOP_CONV2D: {
        const Conv2DParams* p = params;
        CODE_FOLD_ARR(p->kernel_size, 2);
        CODE_FOLD_ARR(p->stride, 2);
        CODE_FOLD_ARR(p->padding, 2);
        CODE_FOLD_ARR(p->dilation, 2);
        CODE_FOLD(p->groups);
        CODE_FOLD(p->bias);
        CODE_FOLD(p->use_winograd);
        break;
    }
    case UOP_SORT:
    case UOP_ARGSORT: {
        const SortParams* p = params;
        CODE_FOLD(p->dim);
        CODE_FOLD(p->descending);
        break;
    }
    case UOP_TOPK: {
        const TopkParams* p = params;
        CODE_FOLD(p->k);
        CODE_FOLD(p->dim);
        CODE_FOLD(p->largest);
        break;
    }
    case UOP_MASKED_FILL:
        CODE_FOLD(((const MaskedFillParams*)params)->value);
        break;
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
        const ReduceParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->dims, p->num_dims);
        CODE_FOLD(p->keepdim);
        break;
    }
    case UOP_CAT:
    case UOP_STACK: {
        const CatParams* p = params;
        CODE_FOLD(p->dim);
        CODE_FOLD(p->num_tensors);
        break;
    }
    case UOP_SCATTER:
        CODE_FOLD(((const ScatterParams*)params)->dim);
        break;
    case UOP_ROLL: {
        const RollParams* p = params;
        CODE_FOLD(p->shift);
        CODE_FOLD(p->dim);
        break;
    }
    case UOP_FLATTEN: {
        const FlattenParams* p = params;
        CODE_FOLD(p->start_dim);
        CODE_FOLD(p->end_dim);
        break;
    }
    case UOP_UNFLATTEN: {
        const UnflattenParams* p = params;
        CODE_FOLD(p->dim);
        CODE_FOLD(p->num_sizes);
        CODE_FOLD_ARR(p->sizes, p->num_sizes);
        break;
    }
    case UOP_DIAGONAL:
    case UOP_DIAG: {
        const DiagParams* p = params;
        CODE_FOLD(p->offset);
        CODE_FOLD(p->dim1);
        CODE_FOLD(p->dim2);
        break;
    }
    case UOP_ALLOC: {
        const AllocParams* p = params;
        CODE_FOLD(p->ndim);
        CODE_FOLD_ARR(p->shape, p->ndim);
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        break;
    }
    case UOP_ONE_HOT:
        CODE_FOLD(((const OneHotParams*)params)->num_classes);
        break;
    case UOP_TILE: {
        const TileParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->repeats, p->num_dims);
        break;
    }
    case UOP_REPEAT_INTERLEAVE: {
        const RepeatInterleaveParams* p = params;
        CODE_FOLD(p->repeats);
        CODE_FOLD(p->dim);
        break;
    }
    case UOP_SHRINK: {
        const ShrinkParams* p = params;
        CODE_FOLD(p->num_dims);
        CODE_FOLD_ARR(p->starts, p->num_dims);
        CODE_FOLD_ARR(p->ends, p->num_dims);
        break;
    }
    case UOP_UNFOLD: {
        const UnfoldParams* p = params;
        CODE_FOLD(p->kernel_size);
        CODE_FOLD(p->stride);
        break;
    }
    case UOP_FOLD: {
        const FoldParams* p = params;
        CODE_FOLD(p->kernel_size);
        CODE_FOLD(p->stride);
        CODE_FOLD(p->output_len);
        break;
    }
    case UOP_IM2COL: {
        const Im2colParams* p = params;
        int v[8]              = {p->kh, p->kw, p->sh, p->sw, p->ph, p->pw, p->dh, p->dw};
        CODE_FOLD(v);
        break;
    }
    case UOP_COL2IM: {
        const Col2imParams* p = params;
        int v[11] = {p->kh, p->kw, p->sh, p->sw, p->ph, p->pw, p->dh, p->dw, p->C, p->H, p->W};
        CODE_FOLD(v);
        break;
    }
    case UOP_SCATTER_ADD: {
        const ScatterAddParams* p = params;
        CODE_FOLD(p->dim);
        CODE_FOLD(p->dim_size);
        break;
    }
    case UOP_SPMM: {
        const SpMMParams* p = params;
        CODE_FOLD(p->M);
        CODE_FOLD(p->K);
        break;
    }
    case UOP_FUSED_ELEMENTWISE:
    case UOP_MATMUL:
        h = fused_code_hash(h, params, numel);
        break;
    case UOP_MAXPOOL2D:
    case UOP_AVGPOOL2D: {
        const Pool2DParams* p = params;
        CODE_FOLD(p->kernel_size);
        CODE_FOLD(p->stride);
        CODE_FOLD(p->padding);
        CODE_FOLD(p->dilation);
        CODE_FOLD(p->ceil_mode);
        CODE_FOLD(p->count_include_pad);
        break;
    }
    case UOP_CONV3D: {
        const Conv3DParams* p = params;
        CODE_FOLD(p->kernel_size);
        CODE_FOLD(p->stride);
        CODE_FOLD(p->padding);
        CODE_FOLD(p->dilation);
        CODE_FOLD(p->use_bias);
        break;
    }
    case UOP_CONV_TRANSPOSE2D: {
        const ConvTranspose2DParams* p = params;
        CODE_FOLD(p->kernel_size);
        CODE_FOLD(p->stride);
        CODE_FOLD(p->padding);
        CODE_FOLD(p->output_padding);
        CODE_FOLD(p->dilation);
        CODE_FOLD(p->use_bias);
        break;
    }
    case UOP_CONV_TRANSPOSE3D: {
        const ConvTranspose3DParams* p = params;
        CODE_FOLD(p->kernel_size);
        CODE_FOLD(p->stride);
        CODE_FOLD(p->padding);
        CODE_FOLD(p->output_padding);
        CODE_FOLD(p->dilation);
        CODE_FOLD(p->use_bias);
        break;
    }
    case UOP_CONST: {
        const ConstParams* p = params;
        CODE_FOLD(p->data_size);
        CODE_FOLD_ARR((const unsigned char*)p->data, p->data_size);
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        CODE_FOLD(p->ndim);
        CODE_FOLD_ARR(p->shape, p->ndim);
        break;
    }
    case UOP_RAND_UNIFORM:
    case UOP_RAND_NORMAL: {
        const RandParams* p = params;
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        CODE_FOLD(p->rng.key);
        CODE_FOLD(p->rng.counter);
        break;
    }
    case UOP_ARANGE_OP: {
        const ArangeParams* p = params;
        CODE_FOLD(p->start);
        CODE_FOLD(p->end);
        CODE_FOLD(p->step);
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        break;
    }
    case UOP_EYE_OP: {
        const EyeParams* p = params;
        CODE_FOLD(p->n);
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        break;
    }
    case UOP_RAND_INT: {
        const RandIntParams* p = params;
        CODE_FOLD(p->low);
        CODE_FOLD(p->high);
        CODE_FOLD(p->dtype);
        CODE_FOLD(p->device);
        CODE_FOLD(p->rng.key);
        CODE_FOLD(p->rng.counter);
        break;
    }
    case UOP_SGD_STEP: {
        const SgdStepParams* p = params;
        float v[4]             = {p->lr, p->momentum, p->weight_decay, p->dampening};
        CODE_FOLD(v);
        CODE_FOLD(p->nesterov);
        break;
    }
    case UOP_ADAM_STEP: {
        const AdamStepParams* p = params;
        float v[5]              = {p->lr, p->beta1, p->beta2, p->eps, p->weight_decay};
        CODE_FOLD(v);
        CODE_FOLD(p->step);
        CODE_FOLD(p->amsgrad);
        break;
    }
    case UOP_FLIP:
        CODE_FOLD(((const FlipParams*)params)->dim);
        break;
    case UOP_CAST:
        CODE_FOLD(((const CastParams*)params)->dtype);
        break;
    case UOP_LAYERNORM:
    case UOP_LAYERNORM_BWD:
    case UOP_RMSNORM:
    case UOP_RMSNORM_BWD:
        CODE_FOLD(((const LayerNormUOpParams*)params)->eps);
        break;
    case UOP_SDPA: {
        const SDPAUOpParams* p = params;
        CODE_FOLD(p->scale);
        CODE_FOLD(p->has_mask);
        CODE_FOLD(p->has_bias);
        break;
    }
    case UOP_WHERE:
        break;
    default:
        CODE_FOLD(params);
        break;
    }
    return h;
}

/**
 * Complete graph hash for caches that reuse compiled code: the structural hash plus every node's
 * params, folded prologue and gemm layout, and each leaf input's strides and storage offset.
 * Graphs with equal code hashes generate identical code.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_code_hash(CMLGraph_t ir) {
    uint64_t h = cml_ir_graph_hash(ir);
    if (!h)
        return 0;
    for (struct IRNode* node = ir->head; node; node = node->next) {
        h = node_code_hash(h, node);
        for (int i = 0; node->inputs && i < node->num_inputs; i++) {
            Tensor* in = node->inputs[i];
            if (!in || (node->input_nodes && node->input_nodes[i]))
                continue;
            CODE_FOLD(in->is_contiguous);
            CODE_FOLD(in->storage_offset);
            CODE_FOLD_ARR(in->strides, in->ndim);
        }
    }
    return h;
}

#undef CODE_FOLD
#undef CODE_FOLD_ARR

/**
 * Fold a uint64 into an FNV-1a hash.
 * @param h (uint64_t)
 * @param v (uint64_t)
 * @return (uint64_t)
 */
static uint64_t fnv1a_u64(uint64_t h, uint64_t v) { return cml_fnv1a_bytes(h, &v, sizeof(v)); }

/**
 * Fold an int into an FNV-1a hash.
 * @param h (uint64_t)
 * @param v (int)
 * @return (uint64_t)
 */
static uint64_t fnv1a_i32(uint64_t h, int v) { return cml_fnv1a_bytes(h, &v, sizeof(v)); }

#include "tensor/tensor.h"
#include "alloc/cml_allocator.h"

/**
 * Serialize a parameterized op's meaningful params into out for interning;
 * returns bytes written, or 0 if the op is not covered (caller then skips CSE).
 * @param op_type int - UOpType
 * @param params const void*
 * @param out unsigned char*
 * @param cap size_t
 * @return size_t - bytes written, 0 if not coverable
 */
size_t cml_node_params_serialize(int op_type, const void* params, unsigned char* out, size_t cap) {
    if (!params || !out)
        return 0;
    size_t n = 0;
#define CAS_PUT(ptr, len)                                                                          \
    do {                                                                                           \
        if (n + (size_t)(len) > cap)                                                               \
            return 0;                                                                              \
        memcpy(out + n, (ptr), (size_t)(len));                                                     \
        n += (size_t)(len);                                                                        \
    } while (0)
    switch (op_type) {
    case UOP_RESHAPE:
    case UOP_EXPAND: {
        const ShapeParams* p = (const ShapeParams*)params;
        int nd               = p->new_ndim;
        CAS_PUT(&nd, sizeof(int));
        if (nd <= 0 || nd > 64)
            return 0;
        if (!p->new_shape)
            return 0;
        CAS_PUT(p->new_shape, sizeof(int) * (size_t)nd);
        return n;
    }
    case UOP_PERMUTE: {
        const PermuteParams* p = (const PermuteParams*)params;
        int nd                 = p->num_dims;
        CAS_PUT(&nd, sizeof(int));
        if (nd <= 0 || nd > 64 || !p->perm)
            return 0;
        CAS_PUT(p->perm, sizeof(int) * (size_t)nd);
        return n;
    }
    case UOP_FLIP: {
        const FlipParams* p = (const FlipParams*)params;
        CAS_PUT(&p->dim, sizeof(int));
        return n;
    }
    case UOP_CAST: {
        const CastParams* p = (const CastParams*)params;
        CAS_PUT(&p->dtype, sizeof(p->dtype));
        return n;
    }
    case UOP_SHRINK: {
        const ShrinkParams* p = (const ShrinkParams*)params;
        int nd                = p->num_dims;
        CAS_PUT(&nd, sizeof(int));
        if (nd <= 0 || nd > 64 || !p->starts || !p->ends)
            return 0;
        CAS_PUT(p->starts, sizeof(int) * (size_t)nd);
        CAS_PUT(p->ends, sizeof(int) * (size_t)nd);
        return n;
    }
    case UOP_SUM:
    case UOP_MEAN:
    case UOP_MAX_REDUCE:
    case UOP_MIN_REDUCE:
    case UOP_PROD: {
        const ReduceParams* p = (const ReduceParams*)params;
        unsigned char kd      = p->keepdim ? 1 : 0;
        int nd                = p->num_dims;
        CAS_PUT(&kd, 1);
        CAS_PUT(&nd, sizeof(int));
        if (p->dims && nd > 0 && nd <= 64)
            CAS_PUT(p->dims, sizeof(int) * (size_t)nd);
        else if (nd > 0)
            return 0;
        return n;
    }
    default:
        return 0;
    }
#undef CAS_PUT
}

/**
 * Hash a node's op, dtype, input node hashes (leaf inputs by tensor identity) and optional arg
 * bytes for hash-consing.
 * @param op_type (int)
 * @param dtype (int)
 * @param inputs (struct IRNode**)
 * @param raw_inputs (Tensor**)
 * @param num_inputs (int)
 * @param arg_bytes (const void*)
 * @param arg_len (size_t)
 * @return (uint64_t)
 */
uint64_t cml_intern_hash_node(int op_type, int dtype, struct IRNode** inputs, Tensor** raw_inputs,
                              int num_inputs, const void* arg_bytes, size_t arg_len) {
    uint64_t h = FNV_OFFSET_BASIS;
    h          = fnv1a_i32(h, op_type);
    h          = fnv1a_i32(h, dtype);
    h          = fnv1a_i32(h, num_inputs);
    for (int i = 0; i < num_inputs; i++) {
        if (inputs[i]) {
            h = fnv1a_u64(h, inputs[i]->hash);
        } else if (raw_inputs && raw_inputs[i]) {
            h = fnv1a_u64(h, (uint64_t)(uintptr_t)raw_inputs[i]);
        } else {
            h = fnv1a_u64(h, 0);
        }
    }
    if (arg_bytes && arg_len > 0)
        h = cml_fnv1a_bytes(h, arg_bytes, arg_len);
    return h;
}

/**
 * Structural equality of an interned node against a candidate key, comparing leaf tensors by
 * identity.
 * @param node (struct IRNode*)
 * @param hash (uint64_t)
 * @param op_type (int)
 * @param dtype (int)
 * @param inputs (struct IRNode**)
 * @param raw_inputs (Tensor**)
 * @param num_inputs (int)
 * @param arg_bytes (const void*)
 * @param arg_len (size_t)
 * @return (int)
 */
static int entries_match(struct IRNode* node, uint64_t hash, int op_type, int dtype,
                         struct IRNode** inputs, Tensor** raw_inputs, int num_inputs,
                         const void* arg_bytes, size_t arg_len) {
    if (node->hash != hash)
        return 0;
    if ((int)node->type != op_type)
        return 0;
    if (node->num_inputs != num_inputs)
        return 0;

    for (int i = 0; i < num_inputs; i++) {
        struct IRNode* a = (node->inputs && node->inputs[i]) ? node->inputs[i]->ir_node : NULL;
        struct IRNode* b = inputs ? inputs[i] : NULL;
        if (a != b)
            return 0;
        if (!a && !b) {
            Tensor* ta = (node->inputs && node->inputs[i]) ? node->inputs[i] : NULL;
            Tensor* tb = (raw_inputs) ? raw_inputs[i] : NULL;
            if (ta != tb)
                return 0;
        }
    }

    if (arg_len > 0 && arg_bytes) {
        unsigned char tmp[512];
        size_t tn = cml_node_params_serialize(op_type, node->params, tmp, sizeof(tmp));
        if (tn != arg_len || memcmp(tmp, arg_bytes, arg_len) != 0)
            return 0;
    }

    (void)dtype;
    return 1;
}

/**
 * Allocate an empty open-addressed interning table.
 * @return (CMLInternTable*)
 */
CMLInternTable* cml_intern_table_create(void) {
    CMLInternTable* table = cml_calloc(1, sizeof(CMLInternTable));
    if (!table)
        return NULL;

    table->capacity = INTERN_INITIAL_CAPACITY;
    table->entries  = cml_calloc(table->capacity, sizeof(CMLInternEntry));
    if (!table->entries) {
        cml_free(table);
        return NULL;
    }
    table->count = 0;
    return table;
}

/**
 * Free an interning table (the nodes it references are owned elsewhere).
 * @param table (CMLInternTable*)
 * @return (void)
 */
void cml_intern_table_free(CMLInternTable* table) {
    if (!table)
        return;
    cml_free(table->entries);
    cml_free(table);
}

/**
 * Initial probe slot for @p hash (capacity is a power of two).
 * @param hash (uint64_t)
 * @param capacity (size_t)
 * @return (size_t)
 */
static size_t probe_index(uint64_t hash, size_t capacity) {
    return (size_t)(hash & (uint64_t)(capacity - 1));
}

/**
 * Double the table capacity and rehash existing entries.
 * @param table (CMLInternTable*)
 * @return (int)
 */
static int intern_resize(CMLInternTable* table) {
    size_t new_cap              = table->capacity * 2;
    CMLInternEntry* new_entries = cml_calloc(new_cap, sizeof(CMLInternEntry));
    if (!new_entries)
        return -1;

    for (size_t i = 0; i < table->capacity; i++) {
        if (!table->entries[i].node)
            continue;
        size_t idx = probe_index(table->entries[i].hash, new_cap);
        while (new_entries[idx].node)
            idx = (idx + 1) & (new_cap - 1);
        new_entries[idx] = table->entries[i];
    }

    cml_free(table->entries);
    table->entries  = new_entries;
    table->capacity = new_cap;
    return 0;
}

/** Find an interned node matching the key (leaf inputs by tensor identity), or NULL. */
struct IRNode* cml_intern_lookup(CMLInternTable* table, uint64_t hash, int op_type, int dtype,
                                 struct IRNode** inputs, Tensor** raw_inputs, int num_inputs,
                                 const void* arg_bytes, size_t arg_len) {
    if (!table || table->count == 0)
        return NULL;

    size_t idx = probe_index(hash, table->capacity);
    for (size_t probes = 0; probes < table->capacity; probes++) {
        CMLInternEntry* e = &table->entries[idx];
        if (!e->node)
            return NULL;
        if (e->hash == hash && entries_match(e->node, hash, op_type, dtype, inputs, raw_inputs,
                                             num_inputs, arg_bytes, arg_len))
            return e->node;
        idx = (idx + 1) & (table->capacity - 1);
    }
    return NULL;
}

/**
 * Insert @p node, resizing when the load factor is exceeded.
 * @param table (CMLInternTable*)
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_intern_insert(CMLInternTable* table, struct IRNode* node) {
    if (!table || !node)
        return -1;

    if (table->count * INTERN_LOAD_FACTOR_DEN >= table->capacity * INTERN_LOAD_FACTOR_NUM) {
        if (intern_resize(table) != 0)
            return -1;
    }

    uint64_t hash = node->hash;
    size_t idx    = probe_index(hash, table->capacity);
    while (table->entries[idx].node)
        idx = (idx + 1) & (table->capacity - 1);

    table->entries[idx].node = node;
    table->entries[idx].hash = hash;
    table->count++;
    return 0;
}

/**
 * Remove @p node, back-shifting displaced entries to keep probe chains intact.
 * @param table (CMLInternTable*)
 * @param node (struct IRNode*)
 * @return (void)
 */
void cml_intern_remove(CMLInternTable* table, struct IRNode* node) {
    if (!table || !node || table->count == 0)
        return;

    uint64_t hash = node->hash;
    size_t idx    = probe_index(hash, table->capacity);

    for (size_t probes = 0; probes < table->capacity; probes++) {
        CMLInternEntry* e = &table->entries[idx];
        if (!e->node)
            return;
        if (e->node == node) {
            e->node = NULL;
            e->hash = 0;
            table->count--;

            size_t next = (idx + 1) & (table->capacity - 1);
            while (table->entries[next].node) {
                CMLInternEntry displaced  = table->entries[next];
                table->entries[next].node = NULL;
                table->entries[next].hash = 0;
                table->count--;

                size_t target = probe_index(displaced.hash, table->capacity);
                while (table->entries[target].node)
                    target = (target + 1) & (table->capacity - 1);
                table->entries[target] = displaced;
                table->count++;

                next = (next + 1) & (table->capacity - 1);
            }
            return;
        }
        idx = (idx + 1) & (table->capacity - 1);
    }
}
