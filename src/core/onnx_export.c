#include "core/onnx.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "core/name_index.h"
#include "core/serialization.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} PBBuf;

/**
 * Initialize an empty, unallocated growable protobuf output buffer.
 * @param b (PBBuf*)
 * @return (void)
 */
static void pb_init(PBBuf* b) {
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

/**
 * Release a buffer's storage and reset it to the empty state.
 * @param b (PBBuf*)
 * @return (void)
 */
static void pb_free(PBBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

/**
 * Ensure room for @p extra more bytes, doubling capacity as needed.
 * @param b (PBBuf*)
 * @param extra (size_t)
 * @return (bool)
 */
static bool pb_reserve(PBBuf* b, size_t extra) {
    if (b->len + extra <= b->cap)
        return true;
    size_t ncap = b->cap ? b->cap : 256;
    while (ncap < b->len + extra)
        ncap *= 2;
    uint8_t* nd = (uint8_t*)realloc(b->data, ncap);
    if (!nd)
        return false;
    b->data = nd;
    b->cap  = ncap;
    return true;
}

/**
 * Append @p n raw bytes to the buffer.
 * @param b (PBBuf*)
 * @param p (const void*)
 * @param n (size_t)
 * @return (bool)
 */
static bool pb_put(PBBuf* b, const void* p, size_t n) {
    if (!pb_reserve(b, n))
        return false;
    if (n && p)
        memcpy(b->data + b->len, p, n);
    b->len += n;
    return true;
}

/**
 * Append @p v as a base-128 varint.
 * @param b (PBBuf*)
 * @param v (uint64_t)
 * @return (bool)
 */
static bool pb_varint(PBBuf* b, uint64_t v) {
    uint8_t tmp[10];
    int n = 0;
    do {
        uint8_t byte = (uint8_t)(v & 0x7F);
        v >>= 7;
        if (v)
            byte |= 0x80;
        tmp[n++] = byte;
    } while (v);
    return pb_put(b, tmp, (size_t)n);
}

/**
 * Append a field key: the field number shifted with its wire type.
 * @param b (PBBuf*)
 * @param field (int)
 * @param wt (int)
 * @return (bool)
 */
static bool pb_tag(PBBuf* b, int field, int wt) {
    return pb_varint(b, ((uint64_t)field << 3) | (uint64_t)wt);
}

#define PB_WT_VARINT 0
#define PB_WT_LEN 2
#define PB_WT_FIXED32 5

/**
 * Write a varint-typed field (tag + value).
 * @param b (PBBuf*)
 * @param field (int)
 * @param v (uint64_t)
 * @return (bool)
 */
static bool pb_field_varint(PBBuf* b, int field, uint64_t v) {
    return pb_tag(b, field, PB_WT_VARINT) && pb_varint(b, v);
}

/**
 * Write a float field as a fixed32 (tag + 4 little-endian bytes).
 * @param b (PBBuf*)
 * @param field (int)
 * @param f (float)
 * @return (bool)
 */
static bool pb_field_float(PBBuf* b, int field, float f) {
    return pb_tag(b, field, PB_WT_FIXED32) && pb_put(b, &f, 4);
}

/**
 * Write a length-delimited field: tag, byte count, then @p n bytes of payload.
 * @param b (PBBuf*)
 * @param field (int)
 * @param p (const void*)
 * @param n (size_t)
 * @return (bool)
 */
static bool pb_field_len(PBBuf* b, int field, const void* p, size_t n) {
    return pb_tag(b, field, PB_WT_LEN) && pb_varint(b, n) && pb_put(b, p, n);
}

/**
 * Write a sub-message field by embedding another buffer as its payload.
 * @param b (PBBuf*)
 * @param field (int)
 * @param child (const PBBuf*)
 * @return (bool)
 */
static bool pb_field_buf(PBBuf* b, int field, const PBBuf* child) {
    return pb_field_len(b, field, child->data, child->len);
}

/**
 * Write a C string as a length-delimited field (no NUL stored).
 * @param b (PBBuf*)
 * @param field (int)
 * @param s (const char*)
 * @return (bool)
 */
static bool pb_field_str(PBBuf* b, int field, const char* s) {
    return pb_field_len(b, field, s, strlen(s));
}

/**
 * Write @p n int64 values as one packed-repeated varint field.
 * @param b (PBBuf*)
 * @param field (int)
 * @param v (const int64_t*)
 * @param n (int)
 * @return (bool)
 */
static bool pb_field_packed_int64(PBBuf* b, int field, const int64_t* v, int n) {
    PBBuf payload;
    pb_init(&payload);
    bool ok = true;
    for (int i = 0; i < n; i++)
        ok = ok && pb_varint(&payload, (uint64_t)v[i]);
    if (ok)
        ok = pb_field_buf(b, field, &payload);
    pb_free(&payload);
    return ok;
}

#define OATTR_FLOAT 1
#define OATTR_INT 2
#define OATTR_INTS 7

typedef struct {
    Tensor* t;
    char* name;
} TensorName;

typedef struct {
    PBBuf nodes;
    PBBuf initializers;
    PBBuf vi_inputs;
    PBBuf vi_outputs;

    TensorName* names;
    int num_names;
    int cap_names;
    CMLNameIndex name_index;
    CMLPtrIndex tensor_names;

    Tensor** user_inputs;
    int num_user_inputs;
    CMLPtrIndex input_index;

    int num_nodes_emitted;
    int num_initializers;
    char err[192];
} ExportCtx;

static const char* ctx_error(ExportCtx* c, const char* fmt, ...)
    __attribute__((format(printf, 2, 3)));

/**
 * Record a printf-style error message in the context and return it for logging.
 * @param c (ExportCtx*)
 * @param fmt (const char*)
 * @param ... variadic arguments
 * @return (const char*)
 */
static const char* ctx_error(ExportCtx* c, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof(c->err), fmt, ap);
    va_end(ap);
    return c->err;
}

/**
 * Name of entry @p i of the export name table.
 * @param owner (const void*)
 * @param i (int)
 * @return (const char*)
 */
static const char* export_name_at(const void* owner, int i) {
    return ((const ExportCtx*)owner)->names[i].name;
}

/**
 * True if @p name is already registered in the export name table.
 * @param c (const ExportCtx*)
 * @param name (const char*)
 * @return (bool)
 */
static bool name_taken(const ExportCtx* c, const char* name) {
    return cml_name_index_find(&c->name_index, export_name_at, c, c->num_names, name) >= 0;
}

/**
 * Return the name registered for a tensor, or register name+suffix, made unique; NULL on OOM.
 * @param c (ExportCtx*)
 * @param t (Tensor*) - NULL always registers a new name
 * @param name (const char*)
 * @param suffix (const char*) - may be NULL
 * @return (const char*)
 */
static const char* intern_name(ExportCtx* c, Tensor* t, const char* name, const char* suffix) {
    int* found = cml_ptr_index_find(&c->tensor_names, t);
    if (found)
        return c->names[*found].name;
    if (c->num_names == c->cap_names) {
        int nc         = c->cap_names ? c->cap_names * 2 : 32;
        TensorName* nn = (TensorName*)realloc(c->names, (size_t)nc * sizeof(TensorName));
        if (!nn) {
            ctx_error(c, "out of memory");
            return NULL;
        }
        c->names     = nn;
        c->cap_names = nc;
    }
    const char* base = name ? name : "";
    const char* sfx  = suffix ? suffix : "";
    size_t cap       = strlen(base) + strlen(sfx) + 24;
    char* copy       = (char*)malloc(cap);
    if (!copy) {
        ctx_error(c, "out of memory");
        return NULL;
    }
    snprintf(copy, cap, "%s%s", base, sfx);
    for (int k = c->num_names; copy[0] && name_taken(c, copy); k++)
        snprintf(copy, cap, "%s%s_%d", base, sfx, k);
    if (!cml_ptr_index_add(&c->tensor_names, t, c->num_names)) {
        free(copy);
        ctx_error(c, "out of memory");
        return NULL;
    }
    TensorName* e = &c->names[c->num_names++];
    e->t          = t;
    e->name       = copy;
    cml_name_index_sync(&c->name_index, export_name_at, c, c->num_names);
    return e->name;
}

/**
 * Return the interned export name for tensor @p t, or NULL if not registered.
 * @param c (ExportCtx*)
 * @param t (Tensor*)
 * @return (const char*)
 */
static const char* lookup_name(ExportCtx* c, Tensor* t) {
    int* found = cml_ptr_index_find(&c->tensor_names, t);
    return found ? c->names[*found].name : NULL;
}

/**
 * Emit one TensorProto (initializer) for an eager tensor.
 * @param c (ExportCtx*)
 * @param t (Tensor*)
 * @param name (const char*)
 * @return (bool)
 */
static bool emit_initializer(ExportCtx* c, Tensor* t, const char* name) {
    if (!t->data && t->numel > 0) {
        tensor_ensure_executed(t);
        if (!t->data) {
            ctx_error(c, "tensor '%s' has no data", name);
            return false;
        }
    }
    int et = cml_onnx_elem_type(t->dtype);
    if (!et) {
        ctx_error(c, "unsupported dtype %d for initializer", (int)t->dtype);
        return false;
    }
    if (t->ndim > 8 || !device_is_host(t->device)) {
        ctx_error(c, "initializer '%s' must be a host tensor of rank <= 8", name);
        return false;
    }
    Tensor* src = tensor_dense(t);
    if (!src) {
        ctx_error(c, "cannot materialize initializer '%s'", name);
        return false;
    }
    PBBuf tp;
    pb_init(&tp);
    bool ok = true;
    if (t->ndim > 0) {
        int64_t dims[8];
        for (int i = 0; i < t->ndim; i++)
            dims[i] = t->shape[i];
        ok = pb_field_packed_int64(&tp, 1, dims, t->ndim);
    }
    ok = ok && pb_field_varint(&tp, 2, (uint64_t)et);
    ok = ok && pb_field_str(&tp, 8, name);
    ok = ok && pb_field_len(&tp, 9, src->data, t->numel * cml_dtype_size(t->dtype));
    ok = ok && pb_field_buf(&c->initializers, 5, &tp);
    pb_free(&tp);
    if (src != t)
        tensor_free(src);
    if (ok)
        c->num_initializers++;
    else
        ctx_error(c, "failed to serialize initializer '%s'", name);
    return ok;
}

/**
 * Name for an eager leaf tensor: graph input if user-listed, else initializer.
 * @param c (ExportCtx*)
 * @param t (Tensor*)
 * @return (const char*)
 */
static const char* leaf_name(ExportCtx* c, Tensor* t) {
    const char* existing = lookup_name(c, t);
    if (existing)
        return existing;

    char buf[64];
    int* input = cml_ptr_index_find(&c->input_index, t);
    if (input) {
        snprintf(buf, sizeof(buf), "input_%d", *input);
        return intern_name(c, t, buf, NULL);
    }
    snprintf(buf, sizeof(buf), "init_%d", c->num_initializers);
    const char* nm = intern_name(c, t, buf, NULL);
    if (!nm) {
        ctx_error(c, "out of memory");
        return NULL;
    }
    if (!emit_initializer(c, t, nm))
        return NULL;
    return nm;
}

/**
 * ValueInfoProto{name=1, type=2 TypeProto{tensor_type=1{elem_type=1, shape=2}}}
 * @param dst (PBBuf*)
 * @param field (int)
 * @param t (Tensor*)
 * @param name (const char*)
 * @return (bool)
 */
static bool emit_value_info(PBBuf* dst, int field, Tensor* t, const char* name) {
    int et = cml_onnx_elem_type(t->dtype);
    if (!et)
        return false;
    PBBuf shape, tt, vi;
    pb_init(&shape);
    pb_init(&tt);
    pb_init(&vi);
    bool ok = true;
    for (int i = 0; i < t->ndim; i++) {
        PBBuf dim;
        pb_init(&dim);
        ok = ok && pb_field_varint(&dim, 1, (uint64_t)t->shape[i]);
        ok = ok && pb_field_buf(&shape, 1, &dim);
        pb_free(&dim);
    }
    ok = ok && pb_field_varint(&tt, 1, (uint64_t)et);
    ok = ok && pb_field_buf(&tt, 2, &shape);
    ok = ok && pb_field_str(&vi, 1, name);
    ok = ok && pb_field_buf(&vi, 2, &tt);
    ok = ok && pb_field_buf(dst, field, &vi);
    pb_free(&shape);
    pb_free(&tt);
    pb_free(&vi);
    return ok;
}

#define ATTR_MAX 16

typedef struct {
    PBBuf msgs[ATTR_MAX];
    int n;
} AttrList;

/**
 * Move a built AttributeProto buffer into the list; frees it if the list is full.
 * @param l (AttrList*)
 * @param msg (PBBuf*)
 * @return (bool)
 */
static bool attr_push(AttrList* l, PBBuf* msg) {
    if (l->n >= ATTR_MAX) {
        pb_free(msg);
        return false;
    }
    l->msgs[l->n++] = *msg;
    pb_init(msg);
    return true;
}

/**
 * Append an INT AttributeProto (name + i value) to the list.
 * @param l (AttrList*)
 * @param name (const char*)
 * @param v (int64_t)
 * @return (bool)
 */
static bool attr_int(AttrList* l, const char* name, int64_t v) {
    PBBuf a;
    pb_init(&a);
    bool ok = pb_field_str(&a, 1, name) && pb_field_varint(&a, 20, OATTR_INT) &&
              pb_field_varint(&a, 3, (uint64_t)v);
    return ok && attr_push(l, &a);
}

/**
 * Append a FLOAT AttributeProto (name + f value) to the list.
 * @param l (AttrList*)
 * @param name (const char*)
 * @param v (float)
 * @return (bool)
 */
static bool attr_float_attr(AttrList* l, const char* name, float v) {
    PBBuf a;
    pb_init(&a);
    bool ok = pb_field_str(&a, 1, name) && pb_field_varint(&a, 20, OATTR_FLOAT) &&
              pb_field_float(&a, 2, v);
    return ok && attr_push(l, &a);
}

/**
 * Append an INTS AttributeProto (name + packed int64 list) to the list.
 * @param l (AttrList*)
 * @param name (const char*)
 * @param v (const int64_t*)
 * @param count (int)
 * @return (bool)
 */
static bool attr_ints(AttrList* l, const char* name, const int64_t* v, int count) {
    PBBuf a;
    pb_init(&a);
    bool ok = pb_field_str(&a, 1, name) && pb_field_varint(&a, 20, OATTR_INTS) &&
              pb_field_packed_int64(&a, 8, v, count);
    return ok && attr_push(l, &a);
}

/**
 * Serialize one NodeProto (inputs, single output, generated name, op_type, attrs).
 * @param c (ExportCtx*)
 * @param op_type (const char*)
 * @param ins (const char* const*)
 * @param nin (int)
 * @param out_name (const char*)
 * @param attrs (AttrList*)
 * @return (bool)
 */
static bool emit_node_full(ExportCtx* c, const char* op_type, const char* const* ins, int nin,
                           const char* out_name, AttrList* attrs) {
    PBBuf nd;
    pb_init(&nd);
    bool ok = true;
    for (int i = 0; i < nin; i++)
        ok = ok && pb_field_str(&nd, 1, ins[i]);
    ok = ok && pb_field_str(&nd, 2, out_name);
    char name[80];
    snprintf(name, sizeof(name), "%s_%d", op_type, c->num_nodes_emitted);
    ok = ok && pb_field_str(&nd, 3, name);
    ok = ok && pb_field_str(&nd, 4, op_type);
    if (attrs)
        for (int i = 0; i < attrs->n; i++)
            ok = ok && pb_field_buf(&nd, 5, &attrs->msgs[i]);
    ok = ok && pb_field_buf(&c->nodes, 1, &nd);
    pb_free(&nd);
    if (attrs)
        for (int i = 0; i < attrs->n; i++)
            pb_free(&attrs->msgs[i]);
    if (ok)
        c->num_nodes_emitted++;
    return ok;
}

/**
 * Normalize a possibly-negative axis into [0, rank), clamping out-of-range values.
 * @param axis (int)
 * @param rank (int)
 * @return (int)
 */
static int norm_axis(int axis, int rank) {
    if (axis < 0)
        axis += rank;
    if (axis < 0)
        return 0;
    if (rank > 0 && axis >= rank)
        return rank - 1;
    return axis;
}

/**
 * Map an IR UOp type to its ONNX op name; NULL for ops with no direct equivalent.
 * @param n (struct IRNode*)
 * @return (const char*)
 */
static const char* map_uop(struct IRNode* n) {
    switch (n->type) {
    case UOP_ADD:
        return "Add";
    case UOP_SUB:
        return "Sub";
    case UOP_MUL:
        return "Mul";
    case UOP_DIV:
        return "Div";
    case UOP_MAX:
        return "Max";
    case UOP_MINIMUM:
        return "Min";
    case UOP_POW:
        return "Pow";

    case UOP_CMPLT:
        return "Less";
    case UOP_CMPGT:
        return "Greater";
    case UOP_CMPEQ:
        return "Equal";
    case UOP_CMPLE:
        return "LessOrEqual";
    case UOP_CMPGE:
        return "GreaterOrEqual";

    case UOP_NEG:
        return "Neg";
    case UOP_EXP:
        return "Exp";
    case UOP_LOG:
        return "Log";
    case UOP_SQRT:
        return "Sqrt";
    case UOP_ABS:
        return "Abs";
    case UOP_SIN:
        return "Sin";
    case UOP_COS:
        return "Cos";
    case UOP_SOFTMAX:
        return "Softmax";
    case UOP_TANH:
        return "Tanh";
    case UOP_SIGMOID:
        return "Sigmoid";
    case UOP_SIGN:
        return "Sign";
    case UOP_FLOOR:
        return "Floor";
    case UOP_CEIL:
        return "Ceil";
    case UOP_ROUND:
        return "Round";
    case UOP_ERF:
        return "Erf";

    case UOP_RELU:
        return "Relu";
    case UOP_SOFTPLUS:
        return "Softplus";
    case UOP_HARD_SIGMOID:
        return "HardSigmoid";
    case UOP_HARD_TANH:
        return "HardTanh";

    case UOP_MATMUL:
        return "MatMul";
    case UOP_RESHAPE:
        return "Reshape";
    case UOP_PERMUTE:
        return "Transpose";
    case UOP_EXPAND:
        return "Expand";
    case UOP_SLICE:
        return "Slice";
    case UOP_FLATTEN:
        return "Flatten";
    case UOP_CAT:
        return "Concat";
    case UOP_GATHER:
        return "Gather";
    case UOP_WHERE:
        return "Where";
    case UOP_CLAMP:
        return "Clip";

    case UOP_CONV2D:
        return "Conv";
    case UOP_MAXPOOL2D:
        return "MaxPool";
    case UOP_AVGPOOL2D:
        return "AveragePool";
    case UOP_CONV_TRANSPOSE2D:
        return "ConvTranspose";

    case UOP_SUM:
        return "ReduceSum";
    case UOP_MEAN:
        return "ReduceMean";
    case UOP_MAX_REDUCE:
        return "ReduceMax";
    case UOP_MIN_REDUCE:
        return "ReduceMin";
    case UOP_PROD:
        return "ReduceProd";

    default:
        return NULL;
    }
}

/**
 * Rank of node input i; 0 if unknown.
 * @param n (struct IRNode*)
 * @param i (int)
 * @return (int)
 */
static int input_rank(struct IRNode* n, int i) {
    if (i < 0 || i >= n->num_inputs)
        return 0;
    return (n->inputs && n->inputs[i]) ? n->inputs[i]->ndim : 0;
}
/**
 * Append a 2-D window op's kernel_shape, strides, dilations and symmetric pads; false on failure.
 * @param attrs (AttrList*)
 * @param kernel (const int*)
 * @param stride (const int*)
 * @param dilation (const int*) - NULL omits the attribute
 * @param padding (const int*)
 * @return (bool)
 */
static bool attr_window2d(AttrList* attrs, const int* kernel, const int* stride,
                          const int* dilation, const int* padding) {
    return attr_ints(attrs, "kernel_shape", (int64_t[]){kernel[0], kernel[1]}, 2) &&
           attr_ints(attrs, "strides", (int64_t[]){stride[0], stride[1]}, 2) &&
           (!dilation || attr_ints(attrs, "dilations", (int64_t[]){dilation[0], dilation[1]}, 2)) &&
           attr_ints(attrs, "pads", (int64_t[]){padding[0], padding[1], padding[0], padding[1]}, 4);
}

/**
 * Attributes for ops carrying parameters. Returns false on error.
 * @param c (ExportCtx*)
 * @param n (struct IRNode*)
 * @param attrs (AttrList*)
 * @return (bool)
 */
static bool build_attrs(ExportCtx* c, struct IRNode* n, AttrList* attrs) {
    switch (n->type) {
    case UOP_PERMUTE: {
        PermuteParams* p = (PermuteParams*)n->params;
        if (!p || !p->perm) {
            ctx_error(c, "Permute missing params");
            return false;
        }
        int64_t perm[8];
        if (p->num_dims < 0 || p->num_dims > 8) {
            ctx_error(c, "Permute rank %d exceeds 8", p->num_dims);
            return false;
        }
        for (int i = 0; i < p->num_dims; i++)
            perm[i] = p->perm[i];
        return attr_ints(attrs, "perm", perm, p->num_dims);
    }
    case UOP_CLAMP: {
        ClampParams* p = (ClampParams*)n->params;
        return attr_float_attr(attrs, "min", p ? p->min_val : -3.4e38f) &&
               attr_float_attr(attrs, "max", p ? p->max_val : 3.4e38f);
    }
    case UOP_FLATTEN: {
        FlattenParams* p = (FlattenParams*)n->params;
        int axis         = p ? p->start_dim : 1;
        int in_rank      = input_rank(n, 0);
        return attr_int(attrs, "axis", norm_axis(axis, in_rank > 0 ? in_rank : n->output_ndim + 1));
    }
    case UOP_CAT: {
        CatParams* p = (CatParams*)n->params;
        return attr_int(attrs, "axis", norm_axis(p ? p->dim : 0, n->output_ndim));
    }
    case UOP_GATHER: {
        GatherParams* p = (GatherParams*)n->params;
        int rank        = input_rank(n, 0);
        return attr_int(attrs, "axis", norm_axis(p ? p->dim : 0, rank));
    }
    case UOP_SUM:
    case UOP_MEAN:
    case UOP_MAX_REDUCE:
    case UOP_MIN_REDUCE:
    case UOP_PROD: {
        ReduceParams* p = (ReduceParams*)n->params;
        bool ok         = attr_int(attrs, "keepdims", (p && p->keepdim) ? 1 : 0);
        if (p && p->dims && p->num_dims > 0) {
            int64_t axes[8];
            int rank = input_rank(n, 0);
            if (p->num_dims > 8) {
                ctx_error(c, "reduction over %d axes exceeds 8", p->num_dims);
                return false;
            }
            for (int i = 0; i < p->num_dims; i++)
                axes[i] = norm_axis(p->dims[i], rank);
            ok = attr_ints(attrs, "axes", axes, p->num_dims) && ok;
        }
        return ok;
    }
    case UOP_CONV2D: {
        Conv2DParams* p = (Conv2DParams*)n->params;
        if (!p) {
            ctx_error(c, "Conv2D missing params");
            return false;
        }
        return attr_window2d(attrs, p->kernel_size, p->stride, p->dilation, p->padding) &&
               attr_int(attrs, "group", p->groups);
    }
    case UOP_CONV_TRANSPOSE2D: {
        ConvTranspose2DParams* p = (ConvTranspose2DParams*)n->params;
        if (!p) {
            ctx_error(c, "ConvTranspose2D missing params");
            return false;
        }
        return attr_window2d(attrs, p->kernel_size, p->stride, p->dilation, p->padding) &&
               attr_ints(attrs, "output_padding",
                         (int64_t[]){p->output_padding[0], p->output_padding[1]}, 2);
    }
    case UOP_MAXPOOL2D:
    case UOP_AVGPOOL2D: {
        Pool2DParams* p = (Pool2DParams*)n->params;
        if (!p) {
            ctx_error(c, "pool op missing params");
            return false;
        }
        bool ok = attr_window2d(attrs, p->kernel_size, p->stride, NULL, p->padding);
        if (n->type == UOP_MAXPOOL2D)
            ok = attr_int(attrs, "ceil_mode", p->ceil_mode ? 1 : 0) && ok;
        else
            ok = attr_int(attrs, "count_include_pad", p->count_include_pad ? 1 : 0) && ok;
        return ok;
    }
    default:
        return true;
    }
}

/**
 * Shared scalar-1 f32 initializer for synthesized Div operands (RECIP).
 * @param c (ExportCtx*)
 * @return (const char*)
 */
static const char* ensure_one_scalar(ExportCtx* c) {
    if (name_taken(c, "cml_one_f32"))
        return "cml_one_f32";

    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    int s[1]         = {1};
    float v          = 1.0f;
    Tensor* one      = tensor_from_data(&v, s, 1, &cfg);
    if (!one || !one->data) {
        ctx_error(c, "failed to create scalar-1 constant");
        return NULL;
    }
    if (!emit_initializer(c, one, "cml_one_f32"))
        return NULL;
    return intern_name(c, one, "cml_one_f32", NULL);
}

/**
 * Int64 shape-vector initializer (Reshape/Expand second operand).
 * @param c (ExportCtx*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param name (const char*)
 * @return (const char*)
 */
static const char* emit_shape_initializer(ExportCtx* c, const int* shape, int ndim,
                                          const char* name) {
    int64_t sv[8];
    if (ndim > 8) {
        ctx_error(c, "shape initializer rank exceeds 8");
        return NULL;
    }
    for (int i = 0; i < ndim; i++)
        sv[i] = shape[i];
    int64_t dims[1] = {ndim};
    PBBuf tp;
    pb_init(&tp);
    bool ok = pb_field_packed_int64(&tp, 1, dims, 1) &&
              pb_field_varint(&tp, 2, cml_onnx_elem_type(DTYPE_INT64)) &&
              pb_field_str(&tp, 8, name) &&
              pb_field_len(&tp, 9, sv, (size_t)ndim * sizeof(int64_t)) &&
              pb_field_buf(&c->initializers, 5, &tp);
    pb_free(&tp);
    if (!ok) {
        ctx_error(c, "failed to serialize shape initializer");
        return NULL;
    }
    c->num_initializers++;
    return name;
}

/**
 * Emit a node whose ONNX operands differ from its IR inputs; return 0 or -1.
 * @param c (ExportCtx*)
 * @param n (struct IRNode*)
 * @param in_names (const char* const*)
 * @param nin (int)
 * @param out_name (const char*)
 * @return (int)
 */
static int export_special(ExportCtx* c, struct IRNode* n, const char* const* in_names, int nin,
                          const char* out_name) {
    switch (n->type) {
    case UOP_LINEAR: {
        AttrList attrs = {0};
        bool ok        = attr_int(&attrs, "alpha", 1) && attr_int(&attrs, "beta", 1) &&
                  attr_int(&attrs, "transA", 0) && attr_int(&attrs, "transB", 1);
        ok = ok && emit_node_full(c, "Gemm", in_names, nin, out_name, &attrs);
        return ok ? 0 : -1;
    }
    case UOP_RECIP: {
        const char* one = ensure_one_scalar(c);
        if (!one)
            return -1;
        const char* ins[2] = {in_names[0], one};
        return emit_node_full(c, "Div", ins, 2, out_name, NULL) ? 0 : -1;
    }
    case UOP_SQUARE: {
        const char* ins[2] = {in_names[0], in_names[0]};
        return emit_node_full(c, "Mul", ins, 2, out_name, NULL) ? 0 : -1;
    }
    case UOP_SOFTMAX: {
        int rank = input_rank(n, 0);
        if (rank < 1 || rank > CML_MAX_NDIM) {
            ctx_error(c, "Softmax input rank is unsupported");
            return -1;
        }
        int last       = rank - 1;
        int dim        = n->params ? ((CumsumParams*)n->params)->dim : last;
        AttrList axis  = {0};
        const char* in = in_names[0];
        if (!attr_int(&axis, "axis", last))
            return -1;
        if (dim == last)
            return emit_node_full(c, "Softmax", &in, 1, out_name, &axis) ? 0 : -1;
        int64_t perm[CML_MAX_NDIM];
        for (int i = 0; i < rank; i++)
            perm[i] = i == dim ? last : i == last ? dim : i;
        AttrList to = {0}, back = {0};
        const char* moved = intern_name(c, NULL, out_name, "_moved");
        const char* probs = intern_name(c, NULL, out_name, "_probs");
        bool ok           = moved && probs && attr_ints(&to, "perm", perm, rank) &&
                  attr_ints(&back, "perm", perm, rank) &&
                  emit_node_full(c, "Transpose", &in, 1, moved, &to) &&
                  emit_node_full(c, "Softmax", &moved, 1, probs, &axis) &&
                  emit_node_full(c, "Transpose", &probs, 1, out_name, &back);
        return ok ? 0 : -1;
    }
    case UOP_FLATTEN: {
        FlattenParams* p = (FlattenParams*)n->params;
        if (!p)
            return 1;
        int in_rank = input_rank(n, 0);
        int end     = p->end_dim < 0 ? p->end_dim + in_rank : p->end_dim;
        if (in_rank > 0 && end == in_rank - 1)
            return 1;
        if (n->output_ndim <= 0 || !n->output_shape) {
            ctx_error(c, "Flatten missing output shape for Reshape lowering");
            return -1;
        }
        const char* buf = intern_name(c, NULL, out_name, "_shape");
        const char* shp =
            buf ? emit_shape_initializer(c, n->output_shape, n->output_ndim, buf) : NULL;
        if (!shp)
            return -1;
        const char* ins[2] = {in_names[0], shp};
        return emit_node_full(c, "Reshape", ins, 2, out_name, NULL) ? 0 : -1;
    }
    case UOP_SLICE: {
        SliceParams* p = (SliceParams*)n->params;
        if (!p || !p->start || !p->end || p->num_dims < 1 || p->num_dims > 8) {
            ctx_error(c, "Slice missing params");
            return -1;
        }
        int axes[8], steps[8];
        for (int i = 0; i < p->num_dims; i++) {
            axes[i]  = i;
            steps[i] = p->step ? p->step[i] : 1;
        }
        const char* b0 = intern_name(c, NULL, out_name, "_starts");
        const char* b1 = intern_name(c, NULL, out_name, "_ends");
        const char* b2 = intern_name(c, NULL, out_name, "_axes");
        const char* b3 = intern_name(c, NULL, out_name, "_steps");
        if (!b0 || !b1 || !b2 || !b3 || !emit_shape_initializer(c, p->start, p->num_dims, b0) ||
            !emit_shape_initializer(c, p->end, p->num_dims, b1) ||
            !emit_shape_initializer(c, axes, p->num_dims, b2) ||
            !emit_shape_initializer(c, steps, p->num_dims, b3))
            return -1;
        const char* ins[5] = {in_names[0], b0, b1, b2, b3};
        return emit_node_full(c, "Slice", ins, 5, out_name, NULL) ? 0 : -1;
    }
    case UOP_RESHAPE:
    case UOP_EXPAND: {
        ShapeParams* p = (ShapeParams*)n->params;
        if (!p || !p->new_shape) {
            ctx_error(c, "%s missing shape params", n->type == UOP_RESHAPE ? "Reshape" : "Expand");
            return -1;
        }
        const char* buf = intern_name(c, NULL, out_name, "_shape");
        const char* shp = buf ? emit_shape_initializer(c, p->new_shape, p->new_ndim, buf) : NULL;
        if (!shp)
            return -1;
        const char* ins[2] = {in_names[0], shp};
        return emit_node_full(c, n->type == UOP_RESHAPE ? "Reshape" : "Expand", ins, 2, out_name,
                              NULL)
                   ? 0
                   : -1;
    }
    default:
        return 1;
    }
}

/**
 * Serialize an IR graph to an .onnx file (opset 12). Returns 0 on success, -1 on error.
 * @param ir_handle (struct CMLGraph*)
 * @param graph_inputs (Tensor**)
 * @param num_inputs (int)
 * @param graph_outputs (Tensor**)
 * @param num_outputs (int)
 * @param filepath (const char*)
 * @return (int)
 */
int cml_onnx_export_graph(struct CMLGraph* ir_handle, Tensor** graph_inputs, int num_inputs,
                          Tensor** graph_outputs, int num_outputs, const char* filepath) {
    if (!ir_handle || !graph_outputs || num_outputs <= 0 || !filepath ||
        (num_inputs > 0 && !graph_inputs)) {
        LOG_ERROR("onnx_export: invalid arguments");
        return -1;
    }
    CMLGraph_t ir = (CMLGraph_t)ir_handle;
    cml_ir_expand_channel_norms(ir);

    ExportCtx c;
    memset(&c, 0, sizeof(c));
    pb_init(&c.nodes);
    pb_init(&c.initializers);
    pb_init(&c.vi_inputs);
    pb_init(&c.vi_outputs);
    c.user_inputs     = graph_inputs;
    c.num_user_inputs = num_inputs;

    int rc = -1;

    for (int i = 0; i < num_inputs; i++)
        if (!cml_ptr_index_add(&c.input_index, graph_inputs[i], i)) {
            ctx_error(&c, "out of memory");
            goto done;
        }

    int idx          = 0;
    struct IRNode* n = ir->head;
    for (; n; n = n->next, idx++) {
        Tensor* out = n->output;
        if (!out)
            continue;

        if (n->num_inputs == 0) {
            if (out->data || (tensor_data_ptr(out) != NULL)) {
                char nm[40];
                snprintf(nm, sizeof(nm), "const_%d", idx);
                if (!emit_initializer(&c, out, nm))
                    goto done;
                if (!intern_name(&c, out, nm, NULL))
                    goto done;
                continue;
            }
            ctx_error(&c, "creation op %s has no materialized data to export",
                      uop_type_to_string(n->type));
            goto done;
        }

        const char* out_name = lookup_name(&c, out);
        if (!out_name) {
            char gen[48];
            if (out->ir_node)
                cml_ir_node_label(out->ir_node, gen, sizeof(gen));
            else
                snprintf(gen, sizeof(gen), "n_%d", idx);
            out_name = intern_name(&c, out, gen, NULL);
        }
        if (!out_name)
            goto done;

        const char* op_type = map_uop(n);
        if (!op_type && n->type != UOP_LINEAR && n->type != UOP_RECIP && n->type != UOP_SQUARE) {
            ctx_error(&c, "UOp %s has no ONNX mapping", uop_type_to_string(n->type));
            goto done;
        }
        if (!op_type)
            op_type = "Add";

        const char* in_names[CML_ONNX_MAX_INPUTS];
        if (n->num_inputs > CML_ONNX_MAX_INPUTS) {
            ctx_error(&c, "node %s has %d inputs (max %d)", out_name, n->num_inputs,
                      CML_ONNX_MAX_INPUTS);
            goto done;
        }
        int nin = n->num_inputs;
        for (int i = 0; i < nin; i++) {
            Tensor* t = n->inputs[i];
            if (!t) {
                ctx_error(&c, "node %s has NULL input %d", out_name, i);
                goto done;
            }
            if (t->ir_node) {
                const char* nm = lookup_name(&c, t);
                if (!nm) {
                    char gen[48];
                    nm = intern_name(&c, t, cml_ir_node_label(t->ir_node, gen, sizeof(gen)), NULL);
                    if (!nm || nm[0] == '\0') {
                        ctx_error(&c, "unnamed producer for input %d", i);
                        goto done;
                    }
                }
                in_names[i] = nm;
            } else {
                const char* nm = leaf_name(&c, t);
                if (!nm) {
                    LOG_ERROR("onnx_export: %s", c.err);
                    goto done;
                }
                in_names[i] = nm;
            }
        }

        int special = export_special(&c, n, in_names, nin, out_name);
        if (special < 0) {
            LOG_ERROR("onnx_export: %s", c.err);
            goto done;
        }
        if (special == 0)
            continue;

        AttrList attrs = {0};
        if (!build_attrs(&c, n, &attrs)) {
            LOG_ERROR("onnx_export: %s", c.err);
            goto done;
        }
        bool ok = emit_node_full(&c, op_type, in_names, nin, out_name, &attrs);
        if (!ok) {
            ctx_error(&c, "node serialization failed");
            goto done;
        }
    }

    for (int i = 0; i < num_inputs; i++) {
        Tensor* t = graph_inputs[i];
        if (!t) {
            ctx_error(&c, "NULL graph input %d", i);
            goto done;
        }
        char nm[32];
        snprintf(nm, sizeof(nm), "input_%d", i);
        const char* name = lookup_name(&c, t);
        if (!name) {
            name = intern_name(&c, t, nm, NULL);
            if (!name)
                goto done;
        }
        if (!emit_value_info(&c.vi_inputs, 11, t, name)) {
            ctx_error(&c, "value info failed for %s", name);
            goto done;
        }
    }

    for (int i = 0; i < num_outputs; i++) {
        Tensor* t = graph_outputs[i];
        if (!t) {
            ctx_error(&c, "NULL graph output %d", i);
            goto done;
        }
        char on[32];
        const char* nm = lookup_name(&c, t);
        if (!nm) {
            const char* ln = leaf_name(&c, t);
            if (!ln)
                goto done;
            snprintf(on, sizeof(on), "output_%d", i);
            if (!emit_node_full(&c, "Identity", &ln, 1, on, NULL))
                goto done;
            nm = on;
        }
        if (!emit_value_info(&c.vi_outputs, 12, t, nm)) {
            ctx_error(&c, "value info failed for output %d", i);
            goto done;
        }
    }

    {
        PBBuf graph, opset, model;
        pb_init(&graph);
        pb_init(&opset);
        pb_init(&model);

        bool ok = pb_put(&graph, c.nodes.data, c.nodes.len) &&
                  pb_field_str(&graph, 2, "cml_graph") &&
                  pb_put(&graph, c.initializers.data, c.initializers.len) &&
                  pb_put(&graph, c.vi_inputs.data, c.vi_inputs.len) &&
                  pb_put(&graph, c.vi_outputs.data, c.vi_outputs.len);

        ok = ok && pb_field_str(&opset, 1, "") && pb_field_varint(&opset, 2, 12);

        ok = ok && pb_field_varint(&model, 1, 8) && pb_field_str(&model, 2, "cml") &&
             pb_field_buf(&model, 7, &graph) && pb_field_buf(&model, 8, &opset);

        if (ok) {
            FILE* f = cml_atomic_open(filepath);
            if (!f) {
                LOG_ERROR("onnx_export: cannot open '%s' for writing", filepath);
            } else {
                bool wrote = fwrite(model.data, 1, model.len, f) == model.len;
                if (cml_atomic_commit(f, filepath, wrote) == 0) {
                    LOG_INFO("onnx_export: wrote %s (%zu bytes, %d nodes, "
                             "%d initializers)",
                             filepath, model.len, c.num_nodes_emitted, c.num_initializers);
                    rc = 0;
                } else {
                    LOG_ERROR("onnx_export: write failed for '%s'", filepath);
                }
            }
        } else {
            LOG_ERROR("onnx_export: model assembly failed");
        }

        pb_free(&graph);
        pb_free(&opset);
        pb_free(&model);
    }

done:
    pb_free(&c.nodes);
    pb_free(&c.initializers);
    pb_free(&c.vi_inputs);
    pb_free(&c.vi_outputs);
    for (int i = 0; i < c.num_names; i++)
        free(c.names[i].name);
    free(c.names);
    cml_name_index_reset(&c.name_index);
    cml_ptr_index_reset(&c.tensor_names);
    cml_ptr_index_reset(&c.input_index);
    if (rc != 0)
        LOG_ERROR("onnx_export: export failed: %s", c.err[0] ? c.err : "unknown error");
    return rc;
}
