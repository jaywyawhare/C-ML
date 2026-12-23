#include "core/onnx.h"
#include "core/logging.h"
#include "ops/uops.h"
#include "tensor/dtype_access.h"
#include "tensor/tensor.h"
#include "tensor/tensor_views.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

typedef struct {
    const char* name;
    Tensor* tensor;
} TensorMapEntry;

typedef struct {
    TensorMapEntry* entries;
    size_t cap, count;
    Tensor** owned;
    size_t n_owned, cap_owned;
} TensorMap;

/**
 * FNV-1a hash of a tensor name, used to index the open-addressed tensor map.
 * @param name (const char*)
 * @return (uint32_t)
 */
static uint32_t tensor_map_hash(const char* name) {
    uint32_t h = 2166136261u;
    for (const char* p = name; *p; p++) {
        h ^= (uint32_t)(uint8_t)*p;
        h *= 16777619u;
    }
    return h;
}

/**
 * Slot holding @p name, or the empty slot where it would go (capacity is a power of two).
 * @param entries (TensorMapEntry*)
 * @param cap (size_t)
 * @param name (const char*)
 * @return (TensorMapEntry*)
 */
static TensorMapEntry* tensor_map_slot(TensorMapEntry* entries, size_t cap, const char* name) {
    size_t i = tensor_map_hash(name) & (cap - 1);
    while (entries[i].name && strcmp(entries[i].name, name) != 0)
        i = (i + 1) & (cap - 1);
    return &entries[i];
}

/**
 * Look up a tensor by name; NULL if absent or name empty.
 * @param map (TensorMap*)
 * @param name (const char*)
 * @return (Tensor*)
 */
static Tensor* tensor_map_get(TensorMap* map, const char* name) {
    if (!name || !name[0] || !map->cap)
        return NULL;
    return tensor_map_slot(map->entries, map->cap, name)->tensor;
}

/**
 * Bind @p name (borrowed from the model, which outlives the map) to @p t, growing the table
 * to keep it at most half full; false when out of memory.
 * @param map (TensorMap*)
 * @param name (const char*)
 * @param t (Tensor*)
 * @return (bool)
 */
static bool tensor_map_set(TensorMap* map, const char* name, Tensor* t) {
    if (!name || !name[0])
        return true;
    if ((map->count + 1) * 2 > map->cap) {
        size_t cap            = map->cap ? map->cap * 2 : 64;
        TensorMapEntry* grown = (TensorMapEntry*)cml_calloc(cap, sizeof(TensorMapEntry));
        if (!grown) {
            LOG_ERROR("onnx_ops: out of memory growing the tensor map");
            return false;
        }
        for (size_t i = 0; i < map->cap; i++)
            if (map->entries[i].name)
                *tensor_map_slot(grown, cap, map->entries[i].name) = map->entries[i];
        cml_free(map->entries);
        map->entries = grown;
        map->cap     = cap;
    }
    TensorMapEntry* e = tensor_map_slot(map->entries, map->cap, name);
    if (!e->name) {
        e->name = name;
        map->count++;
    }
    e->tensor = t;
    return true;
}

/**
 * Record a tensor produced while running the graph so it can be released afterwards.
 * @param map (TensorMap*)
 * @param t (Tensor*)
 * @return (bool)
 */
static bool tensor_map_own(TensorMap* map, Tensor* t) {
    if (map->n_owned == map->cap_owned) {
        size_t cap     = map->cap_owned ? map->cap_owned * 2 : 64;
        Tensor** grown = (Tensor**)cml_realloc(map->owned, cap * sizeof(Tensor*));
        if (!grown) {
            LOG_ERROR("onnx_ops: out of memory tracking node results");
            return false;
        }
        map->owned     = grown;
        map->cap_owned = cap;
    }
    map->owned[map->n_owned++] = t;
    return true;
}

/**
 * Find a node attribute by name; NULL if the node has no such attribute.
 * @param node (const CMLONNXNode*)
 * @param name (const char*)
 * @return (const CMLONNXAttribute*)
 */
static const CMLONNXAttribute* find_attr(const CMLONNXNode* node, const char* name) {
    for (int i = 0; i < node->num_attrs; i++) {
        if (strcmp(node->attrs[i].name, name) == 0) {
            return &node->attrs[i];
        }
    }
    return NULL;
}

/**
 * Read an INT attribute, or @p def if it is missing or of another type.
 * @param node (const CMLONNXNode*)
 * @param name (const char*)
 * @param def (int64_t)
 * @return (int64_t)
 */
static int64_t attr_int(const CMLONNXNode* node, const char* name, int64_t def) {
    const CMLONNXAttribute* a = find_attr(node, name);
    if (a && a->type == CML_ONNX_ATTR_INT)
        return a->value.i;
    return def;
}

/**
 * Read a FLOAT attribute, or @p def if it is missing or of another type.
 * @param node (const CMLONNXNode*)
 * @param name (const char*)
 * @param def (float)
 * @return (float)
 */
static float attr_float(const CMLONNXNode* node, const char* name, float def) {
    const CMLONNXAttribute* a = find_attr(node, name);
    if (a && a->type == CML_ONNX_ATTR_FLOAT)
        return a->value.f;
    return def;
}

/**
 * Read an INTS attribute, setting @p count; NULL with count 0 when absent.
 * @param node (const CMLONNXNode*)
 * @param name (const char*)
 * @param count (int*)
 * @return (const int64_t*)
 */
static const int64_t* attr_ints(const CMLONNXNode* node, const char* name, int* count) {
    const CMLONNXAttribute* a = find_attr(node, name);
    if (a && a->type == CML_ONNX_ATTR_INTS) {
        if (count)
            *count = a->value.ints.count;
        return a->value.ints.data;
    }
    if (count)
        *count = 0;
    return NULL;
}

/**
 * Copy a STRING attribute into @p dst (truncated); false if missing/wrong type.
 * @param node (const CMLONNXNode*)
 * @param name (const char*)
 * @param dst (char*)
 * @param dst_size (size_t)
 * @return (bool)
 */
static bool attr_string(const CMLONNXNode* node, const char* name, char* dst, size_t dst_size) {
    const CMLONNXAttribute* a = find_attr(node, name);
    if (!a || a->type != CML_ONNX_ATTR_STRING)
        return false;
    size_t len = a->value.s.len;
    if (len >= dst_size)
        len = dst_size - 1;
    memcpy(dst, a->value.s.data, len);
    dst[len] = '\0';
    return true;
}

typedef Tensor* (*onnx_op_fn)(const CMLONNXNode* node, TensorMap* map);

/**
 * Resolve node input @p idx to its tensor; NULL for out-of-range or unnamed inputs.
 * @param node (const CMLONNXNode*)
 * @param map (TensorMap*)
 * @param idx (int)
 * @return (Tensor*)
 */
static Tensor* inp(const CMLONNXNode* node, TensorMap* map, int idx) {
    if (idx < 0 || idx >= node->num_inputs)
        return NULL;
    if (!node->inputs[idx] || node->inputs[idx][0] == '\0')
        return NULL;
    return tensor_map_get(map, node->inputs[idx]);
}

/**
 * Realized float32 payload of an optional input; NULL when absent or not float32, so a
 * narrower dtype is never read past its end through a float pointer.
 * @param t (Tensor*)
 * @param count (int*)
 * @return (const float*)
 */
static const float* tensor_floats(Tensor* t, int* count) {
    if (!t || t->dtype != DTYPE_FLOAT32)
        return NULL;
    tensor_ensure_executed(t);
    if (count)
        *count = (int)t->numel;
    return (const float*)tensor_data_ptr(t);
}

/**
 * Read element i of an integer operand using its own dtype.
 * @param t (const Tensor*)
 * @param i (int)
 * @return (long long)
 */
static long long operand_int(const Tensor* t, int i) {
    const void* p = tensor_data_ptr((Tensor*)t);
    if (!p || i < 0 || (size_t)i >= t->numel)
        return 0;
    switch (t->dtype) {
    case DTYPE_INT64:
        return (long long)((const int64_t*)p)[i];
    case DTYPE_UINT64:
        return (long long)((const uint64_t*)p)[i];
    case DTYPE_INT32:
        return (long long)((const int32_t*)p)[i];
    case DTYPE_UINT32:
        return (long long)((const uint32_t*)p)[i];
    case DTYPE_INT16:
        return (long long)((const int16_t*)p)[i];
    case DTYPE_UINT16:
        return (long long)((const uint16_t*)p)[i];
    case DTYPE_INT8:
        return (long long)((const int8_t*)p)[i];
    case DTYPE_UINT8:
    case DTYPE_BOOL:
        return (long long)((const uint8_t*)p)[i];
    case DTYPE_FLOAT64:
        return (long long)((const double*)p)[i];
    case DTYPE_FLOAT32:
        return (long long)((const float*)p)[i];
    default:
        return 0;
    }
}

/**
 * Realize an integer operand and report its length. NULL-safe: returns false and
 * leaves *count at 0 when the operand is absent.
 * @param t (Tensor*)
 * @param count (int*)
 * @return (bool)
 */
static bool operand_ints_ready(Tensor* t, int* count) {
    if (!t)
        return false;
    tensor_ensure_executed(t);
    if (!tensor_data_ptr(t))
        return false;
    if (count)
        *count = (int)t->numel;
    return true;
}

/**
 * Read element i of an operand as a double, whatever its dtype.
 * @param t (const Tensor*)
 * @param i (int)
 * @return (double)
 */
static double operand_num(const Tensor* t, int i) {
    const void* p = tensor_data_ptr((Tensor*)t);
    if (!p || i < 0 || (size_t)i >= t->numel)
        return 0.0;
    if (t->dtype == DTYPE_FLOAT32)
        return (double)((const float*)p)[i];
    if (t->dtype == DTYPE_FLOAT64)
        return ((const double*)p)[i];
    return (double)operand_int(t, i);
}

/**
 * Copy up to `max` elements of an integer operand into `out`, honouring its
 * dtype. Returns the number written, or -1 when the operand is absent.
 * @param t (Tensor*)
 * @param out (int*)
 * @param max (int)
 * @return (int)
 */
static int operand_int_list(Tensor* t, int* out, int max) {
    int n = 0;
    if (!operand_ints_ready(t, &n))
        return -1;
    if (n > max)
        n = max;
    for (int i = 0; i < n; i++)
        out[i] = (int)operand_int(t, i);
    return n;
}

/**
 * ONNX Add: elementwise sum of inputs 0 and 1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_add(const CMLONNXNode* n, TensorMap* m) {
    return uop_add(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Sub: elementwise difference of inputs 0 and 1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_sub(const CMLONNXNode* n, TensorMap* m) {
    return uop_sub(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Mul: elementwise product of inputs 0 and 1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_mul(const CMLONNXNode* n, TensorMap* m) {
    return uop_mul(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Div: elementwise quotient of inputs 0 and 1, truncated toward zero for integers.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_div(const CMLONNXNode* n, TensorMap* m) {
    Tensor *a = inp(n, m, 0), *b = inp(n, m, 1);
    Tensor* q = uop_div(a, b);
    if (!q || !cml_dtype_is_int(a->dtype) || !cml_dtype_is_int(b->dtype))
        return q;
    Tensor* rest = uop_mod(a, b);
    return rest ? uop_idiv(uop_sub(a, rest), b) : NULL;
}

/**
 * ONNX MatMul: matrix product of inputs 0 and 1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_matmul(const CMLONNXNode* n, TensorMap* m) {
    return uop_matmul(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Relu: elementwise max(x, 0).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_relu(const CMLONNXNode* n, TensorMap* m) { return uop_relu(inp(n, m, 0)); }

/**
 * ONNX Sigmoid: elementwise logistic activation.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_sigmoid(const CMLONNXNode* n, TensorMap* m) { return uop_sigmoid(inp(n, m, 0)); }

/**
 * ONNX Tanh: elementwise hyperbolic tangent.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_tanh(const CMLONNXNode* n, TensorMap* m) { return uop_tanh(inp(n, m, 0)); }

/**
 * ONNX Exp: elementwise natural exponential.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_exp(const CMLONNXNode* n, TensorMap* m) { return uop_exp(inp(n, m, 0)); }

/**
 * ONNX Log: elementwise natural logarithm.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_log(const CMLONNXNode* n, TensorMap* m) { return uop_log(inp(n, m, 0)); }

/**
 * ONNX Sqrt: elementwise square root.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_sqrt(const CMLONNXNode* n, TensorMap* m) { return uop_sqrt(inp(n, m, 0)); }

/**
 * ONNX Neg: elementwise negation.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_neg(const CMLONNXNode* n, TensorMap* m) { return uop_neg(inp(n, m, 0)); }

/**
 * ONNX Abs: elementwise absolute value.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_abs(const CMLONNXNode* n, TensorMap* m) { return uop_abs(inp(n, m, 0)); }

/**
 * ONNX Softmax over the `axis` attribute (default -1).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_softmax(const CMLONNXNode* n, TensorMap* m) {
    int axis = (int)attr_int(n, "axis", -1);
    return uop_softmax(inp(n, m, 0), axis);
}

/**
 * ONNX Reshape: reshape input 0 to the shape operand, resolving 0 (keep) and -1 (infer).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reshape(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x     = inp(n, m, 0);
    Tensor* shape = inp(n, m, 1);
    if (!x || !shape)
        return NULL;

    int new_ndim = 0;
    if (!operand_ints_ready(shape, &new_ndim) || new_ndim > 8)
        return NULL;

    int new_shape[8];
    int inferred_idx = -1;

    for (int i = 0; i < new_ndim; i++) {
        long long d = operand_int(shape, i);
        if (d < -1 || d > INT_MAX || (d == -1 && inferred_idx >= 0))
            return NULL;
        new_shape[i] = (int)d;
        if (new_shape[i] == 0) {
            new_shape[i] = (i < x->ndim) ? x->shape[i] : 1;
        } else if (new_shape[i] == -1) {
            inferred_idx = i;
        }
    }

    if (inferred_idx >= 0) {
        size_t known = 1;
        for (int i = 0; i < new_ndim; i++) {
            if (i != inferred_idx)
                known *= (size_t)new_shape[i];
        }
        if (known == 0 || x->numel % known != 0 || x->numel / known > INT_MAX)
            return NULL;
        new_shape[inferred_idx] = (int)(x->numel / known);
    }

    ReshapeParams p = {.new_shape = new_shape, .new_ndim = new_ndim};
    return uop_reshape(x, &p);
}

/**
 * ONNX Transpose: permute dims per the `perm` attribute, defaulting to full reversal.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_transpose(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int count                = 0;
    const int64_t* perm_vals = attr_ints(n, "perm", &count);

    int perm[8];
    if (perm_vals && count > 0) {
        if (count > 8)
            return NULL;
        for (int i = 0; i < count; i++)
            perm[i] = (int)perm_vals[i];
    } else {
        for (int i = 0; i < x->ndim; i++)
            perm[i] = x->ndim - 1 - i;
        count = x->ndim;
    }

    PermuteParams p = {.perm = perm, .num_dims = count};
    return uop_permute(x, &p);
}

/**
 * ONNX Concat: join all non-NULL inputs along the `axis` attribute.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_concat(const CMLONNXNode* n, TensorMap* m) {
    int axis = (int)attr_int(n, "axis", 0);
    Tensor* tensors[CML_ONNX_MAX_INPUTS];
    int num = 0;
    for (int i = 0; i < n->num_inputs && i < CML_ONNX_MAX_INPUTS; i++) {
        Tensor* t = inp(n, m, i);
        if (t)
            tensors[num++] = t;
    }
    if (num == 0)
        return NULL;
    return uop_cat(tensors, num, axis);
}

/**
 * ONNX Gemm: alpha*(A'@B') + beta*C, with optional transposes and bias.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_gemm(const CMLONNXNode* n, TensorMap* m) {
    Tensor* A = inp(n, m, 0);
    Tensor* B = inp(n, m, 1);
    Tensor* C = inp(n, m, 2);
    if (!A || !B)
        return NULL;

    float alpha = attr_float(n, "alpha", 1.0f);
    float beta  = attr_float(n, "beta", 1.0f);
    int transA  = (int)attr_int(n, "transA", 0);
    int transB  = (int)attr_int(n, "transB", 0);

    if (transA) {
        int perm[2]      = {1, 0};
        PermuteParams pp = {.perm = perm, .num_dims = 2};
        A                = uop_permute(A, &pp);
        A                = A ? tensor_contiguous(A) : NULL;
    }
    if (transB) {
        int perm[2]      = {1, 0};
        PermuteParams pp = {.perm = perm, .num_dims = 2};
        B                = uop_permute(B, &pp);
        B                = B ? tensor_contiguous(B) : NULL;
    }
    if (!A || !B) {
        if (transA)
            tensor_free(A);
        if (transB)
            tensor_free(B);
        return NULL;
    }

    Tensor* result = uop_matmul(A, B);
    if (result)
        tensor_ensure_executed(result);
    if (transA)
        tensor_free(A);
    if (transB)
        tensor_free(B);
    if (!result)
        return NULL;

    if (fabsf(alpha - 1.0f) > 1e-7f) {
        Tensor* alpha_t = tensor_full((int[]){1}, 1, NULL, alpha);
        result          = uop_mul(result, alpha_t);
    }

    if (C) {
        if (fabsf(beta - 1.0f) > 1e-7f) {
            Tensor* beta_t = tensor_full((int[]){1}, 1, NULL, beta);
            C              = uop_mul(C, beta_t);
        }
        result = uop_add(result, C);
    }

    return result;
}

/**
 * True when kernel, stride and dilation are positive and padding non-negative on both axes.
 * @param ks (const int*)
 * @param st (const int*)
 * @param dl (const int*)
 * @param pd (const int*)
 * @return (bool)
 */
static bool window_params_valid(const int* ks, const int* st, const int* dl, const int* pd) {
    for (int i = 0; i < 2; i++)
        if (ks[i] < 1 || st[i] < 1 || dl[i] < 1 || pd[i] < 0) {
            LOG_ERROR("onnx_ops: invalid kernel/stride/dilation/pad (%d,%d,%d,%d)", ks[i], st[i],
                      dl[i], pd[i]);
            return false;
        }
    return true;
}

/**
 * ONNX Conv (2-D): maps kernel_shape/strides/pads/dilations/group and auto_pad onto
 * Conv2DParams. Asymmetric or odd-split SAME padding is refused, not approximated.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_conv(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    Tensor* w = inp(n, m, 1);
    Tensor* b = inp(n, m, 2);
    if (!x || !w)
        return NULL;

    int kcount                  = 0;
    const int64_t* kernel_shape = attr_ints(n, "kernel_shape", &kcount);
    int scount                  = 0;
    const int64_t* strides_v    = attr_ints(n, "strides", &scount);
    int pcount                  = 0;
    const int64_t* pads         = attr_ints(n, "pads", &pcount);
    int dcount                  = 0;
    const int64_t* dilations    = attr_ints(n, "dilations", &dcount);
    int group                   = (int)attr_int(n, "group", 1);

    int ks[2] = {3, 3};
    int st[2] = {1, 1};
    int pd[2] = {0, 0};
    int dl[2] = {1, 1};

    if (kernel_shape && kcount >= 2) {
        ks[0] = (int)kernel_shape[0];
        ks[1] = (int)kernel_shape[1];
    } else if (w->ndim >= 4) {
        ks[0] = w->shape[2];
        ks[1] = w->shape[3];
    }
    if (strides_v && scount >= 2) {
        st[0] = (int)strides_v[0];
        st[1] = (int)strides_v[1];
    }
    if (dilations && dcount >= 2) {
        dl[0] = (int)dilations[0];
        dl[1] = (int)dilations[1];
    }
    if (!window_params_valid(ks, st, dl, pd))
        return NULL;
    char auto_pad[32] = {0};
    bool has_auto     = attr_string(n, "auto_pad", auto_pad, sizeof(auto_pad));
    if (has_auto && strcmp(auto_pad, "NOTSET") != 0) {
        if (strcmp(auto_pad, "VALID") == 0) {
            pd[0] = pd[1] = 0;
        } else if (strcmp(auto_pad, "SAME_UPPER") == 0 || strcmp(auto_pad, "SAME_LOWER") == 0) {
            if (x->ndim != 4) {
                LOG_ERROR("onnx_ops: Conv auto_pad=%s needs a 4-D input", auto_pad);
                return NULL;
            }
            for (int i = 0; i < 2; i++) {
                int in     = x->shape[2 + i];
                int eff_k  = (ks[i] - 1) * dl[i] + 1;
                int out    = (in + st[i] - 1) / st[i];
                int needed = (out - 1) * st[i] + eff_k - in;
                if (needed < 0)
                    needed = 0;
                if (needed % 2 != 0) {
                    LOG_ERROR("onnx_ops: Conv auto_pad=%s needs asymmetric padding on axis %d, "
                              "which this conv op cannot express",
                              auto_pad, i);
                    return NULL;
                }
                pd[i] = needed / 2;
            }
        } else {
            LOG_ERROR("onnx_ops: Conv auto_pad '%s' not supported by importer", auto_pad);
            return NULL;
        }
    } else if (pads && pcount >= 4) {
        if (pads[0] != pads[2] || pads[1] != pads[3]) {
            LOG_ERROR("onnx_ops: Conv asymmetric pads [%lld,%lld,%lld,%lld] cannot be expressed",
                      (long long)pads[0], (long long)pads[1], (long long)pads[2],
                      (long long)pads[3]);
            return NULL;
        }
        pd[0] = (int)pads[0];
        pd[1] = (int)pads[1];
    } else if (pads && pcount >= 2) {
        pd[0] = (int)pads[0];
        pd[1] = (int)pads[1];
    }

    if (!window_params_valid(ks, st, dl, pd))
        return NULL;

    Conv2DParams params = {
        .kernel_size = ks,
        .stride      = st,
        .padding     = pd,
        .dilation    = dl,
        .groups      = group,
        .bias        = (b != NULL),
    };

    return uop_conv2d(x, w, b, &params);
}

/**
 * ONNX BatchNormalization (inference): (x-mean)/sqrt(var+eps)*scale + bias.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_batchnorm(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x     = inp(n, m, 0);
    Tensor* scale = inp(n, m, 1);
    Tensor* bias  = inp(n, m, 2);
    Tensor* mean  = inp(n, m, 3);
    Tensor* var   = inp(n, m, 4);
    if (!x || !scale || !bias || !mean || !var)
        return NULL;

    float eps = attr_float(n, "epsilon", 1e-5f);

    Tensor* eps_t  = tensor_full((int[]){1}, 1, NULL, eps);
    Tensor* xm     = uop_sub(x, mean);
    Tensor* ve     = uop_add(var, eps_t);
    Tensor* sve    = uop_sqrt(ve);
    Tensor* norm   = uop_div(xm, sve);
    Tensor* scaled = uop_mul(norm, scale);
    return uop_add(scaled, bias);
}

/**
 * Fill Pool2DParams from a MaxPool/AveragePool node; returns false if unsupported.
 * @param n (const CMLONNXNode*)
 * @param x (const Tensor*)
 * @param p (Pool2DParams*)
 * @param who (const char*)
 * @return (bool)
 */
static bool pool_params_from_node(const CMLONNXNode* n, const Tensor* x, Pool2DParams* p,
                                  const char* who) {
    int kcount                  = 0;
    const int64_t* kernel_shape = attr_ints(n, "kernel_shape", &kcount);
    if (!kernel_shape || kcount < 2) {
        LOG_ERROR("onnx_ops: %s requires a 2-D kernel_shape", who);
        return false;
    }

    memset(p, 0, sizeof(*p));
    p->kernel_size[0] = (int)kernel_shape[0];
    p->kernel_size[1] = (int)kernel_shape[1];
    p->stride[0] = p->stride[1] = 1;
    p->dilation[0] = p->dilation[1] = 1;

    int scount = 0, dcount = 0, pcount = 0;
    const int64_t* strides   = attr_ints(n, "strides", &scount);
    const int64_t* dilations = attr_ints(n, "dilations", &dcount);
    const int64_t* pads      = attr_ints(n, "pads", &pcount);

    if (strides && scount >= 2) {
        p->stride[0] = (int)strides[0];
        p->stride[1] = (int)strides[1];
    }
    if (dilations && dcount >= 2) {
        p->dilation[0] = (int)dilations[0];
        p->dilation[1] = (int)dilations[1];
    }

    if (!window_params_valid(p->kernel_size, p->stride, p->dilation, p->padding))
        return false;
    char auto_pad[32] = {0};
    bool has_auto     = attr_string(n, "auto_pad", auto_pad, sizeof(auto_pad));
    if (has_auto && strcmp(auto_pad, "NOTSET") != 0) {
        if (strcmp(auto_pad, "VALID") == 0) {
            p->padding[0] = p->padding[1] = 0;
        } else if (strcmp(auto_pad, "SAME_UPPER") == 0 || strcmp(auto_pad, "SAME_LOWER") == 0) {
            for (int i = 0; i < 2; i++) {
                int in     = x->shape[2 + i];
                int eff_k  = (p->kernel_size[i] - 1) * p->dilation[i] + 1;
                int out    = (in + p->stride[i] - 1) / p->stride[i];
                int needed = (out - 1) * p->stride[i] + eff_k - in;
                if (needed < 0)
                    needed = 0;
                if (needed % 2 != 0) {
                    LOG_ERROR("onnx_ops: %s auto_pad=%s needs asymmetric padding on axis %d, "
                              "which this pooling op cannot express",
                              who, auto_pad, i);
                    return false;
                }
                p->padding[i] = needed / 2;
            }
        } else {
            LOG_ERROR("onnx_ops: %s auto_pad '%s' not supported by importer", who, auto_pad);
            return false;
        }
    } else if (pads && pcount >= 4) {
        if (pads[0] != pads[2] || pads[1] != pads[3]) {
            LOG_ERROR("onnx_ops: %s asymmetric pads [%lld,%lld,%lld,%lld] cannot be expressed", who,
                      (long long)pads[0], (long long)pads[1], (long long)pads[2],
                      (long long)pads[3]);
            return false;
        }
        p->padding[0] = (int)pads[0];
        p->padding[1] = (int)pads[1];
    }

    if (!window_params_valid(p->kernel_size, p->stride, p->dilation, p->padding))
        return false;
    p->ceil_mode         = attr_int(n, "ceil_mode", 0) != 0;
    p->count_include_pad = attr_int(n, "count_include_pad", 0) != 0;
    return true;
}

/**
 * Import an ONNX ConvTranspose node; asymmetric pads are refused.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_conv_transpose(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    Tensor* w = inp(n, m, 1);
    Tensor* b = inp(n, m, 2);
    if (!x || !w)
        return NULL;
    if (x->ndim != 4 || w->ndim != 4) {
        LOG_ERROR("onnx_ops: ConvTranspose expects 4-D input and weight");
        return NULL;
    }

    ConvTranspose2DParams p;
    memset(&p, 0, sizeof(p));
    p.kernel_size[0] = w->shape[2];
    p.kernel_size[1] = w->shape[3];
    p.stride[0] = p.stride[1] = 1;
    p.dilation[0] = p.dilation[1] = 1;
    p.use_bias                    = (b != NULL);

    int kc = 0, sc = 0, dc = 0, pc = 0, oc = 0;
    const int64_t* kernel_shape = attr_ints(n, "kernel_shape", &kc);
    const int64_t* strides      = attr_ints(n, "strides", &sc);
    const int64_t* dilations    = attr_ints(n, "dilations", &dc);
    const int64_t* pads         = attr_ints(n, "pads", &pc);
    const int64_t* out_pads     = attr_ints(n, "output_padding", &oc);

    if (kernel_shape && kc >= 2) {
        p.kernel_size[0] = (int)kernel_shape[0];
        p.kernel_size[1] = (int)kernel_shape[1];
    }
    if (strides && sc >= 2) {
        p.stride[0] = (int)strides[0];
        p.stride[1] = (int)strides[1];
    }
    if (dilations && dc >= 2) {
        p.dilation[0] = (int)dilations[0];
        p.dilation[1] = (int)dilations[1];
    }
    if (out_pads && oc >= 2) {
        p.output_padding[0] = (int)out_pads[0];
        p.output_padding[1] = (int)out_pads[1];
    }

    char auto_pad[32] = {0};
    if (attr_string(n, "auto_pad", auto_pad, sizeof(auto_pad)) && strcmp(auto_pad, "NOTSET") != 0 &&
        strcmp(auto_pad, "VALID") != 0) {
        LOG_ERROR("onnx_ops: ConvTranspose auto_pad '%s' not supported by importer", auto_pad);
        return NULL;
    }
    if (pads && pc >= 4) {
        if (pads[0] != pads[2] || pads[1] != pads[3]) {
            LOG_ERROR("onnx_ops: ConvTranspose asymmetric pads cannot be expressed");
            return NULL;
        }
        p.padding[0] = (int)pads[0];
        p.padding[1] = (int)pads[1];
    } else if (pads && pc >= 2) {
        p.padding[0] = (int)pads[0];
        p.padding[1] = (int)pads[1];
    }

    if (attr_int(n, "group", 1) != 1) {
        LOG_ERROR("onnx_ops: grouped ConvTranspose not supported by importer");
        return NULL;
    }
    if (!window_params_valid(p.kernel_size, p.stride, p.dilation, p.padding) ||
        p.output_padding[0] < 0 || p.output_padding[1] < 0)
        return NULL;

    return uop_conv_transpose2d(x, w, b, &p);
}

/**
 * ONNX Sin: elementwise sine.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_sin(const CMLONNXNode* n, TensorMap* m) { return uop_sin(inp(n, m, 0)); }

/**
 * ONNX Cos: elementwise cosine.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_cos(const CMLONNXNode* n, TensorMap* m) { return uop_cos(inp(n, m, 0)); }

/**
 * ONNX Less: elementwise input0 < input1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_less(const CMLONNXNode* n, TensorMap* m) {
    return uop_cmplt(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Greater: elementwise input0 > input1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_greater(const CMLONNXNode* n, TensorMap* m) {
    return uop_cmpgt(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Equal: elementwise input0 == input1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_equal(const CMLONNXNode* n, TensorMap* m) {
    return uop_cmpeq(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX LessOrEqual: elementwise input0 <= input1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_less_equal(const CMLONNXNode* n, TensorMap* m) {
    return uop_cmple(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX GreaterOrEqual: elementwise input0 >= input1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_greater_equal(const CMLONNXNode* n, TensorMap* m) {
    return uop_cmpge(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX HardSigmoid: supported only with the default alpha=0.2, beta=0.5; else error.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_hard_sigmoid(const CMLONNXNode* n, TensorMap* m) {
    float alpha = attr_float(n, "alpha", 0.2f);
    float beta  = attr_float(n, "beta", 0.5f);
    if (fabsf(alpha - 0.2f) > 1e-6f || fabsf(beta - 0.5f) > 1e-6f) {
        LOG_ERROR("onnx_ops: HardSigmoid alpha=%g beta=%g not supported (only the 0.2/0.5 "
                  "defaults)",
                  (double)alpha, (double)beta);
        return NULL;
    }
    return uop_hard_sigmoid(inp(n, m, 0));
}

/**
 * ONNX MaxPool over a 4-D NCHW input, parameters via pool_params_from_node.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_maxpool(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;
    if (x->ndim != 4) {
        LOG_ERROR("onnx_ops: MaxPool expects a 4-D NCHW input, got %d dims", x->ndim);
        return NULL;
    }

    Pool2DParams p;
    if (!pool_params_from_node(n, x, &p, "MaxPool"))
        return NULL;
    return uop_maxpool2d(x, &p);
}

/**
 * ONNX AveragePool over a 4-D NCHW input, parameters via pool_params_from_node.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_avgpool(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;
    if (x->ndim != 4) {
        LOG_ERROR("onnx_ops: AveragePool expects a 4-D NCHW input, got %d dims", x->ndim);
        return NULL;
    }

    Pool2DParams p;
    if (!pool_params_from_node(n, x, &p, "AveragePool"))
        return NULL;
    return uop_avgpool2d(x, &p);
}

/**
 * ONNX GlobalAveragePool: mean over all spatial dims, keeping them as size 1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_global_avg_pool(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int spatial = x->ndim - 2;
    if (spatial <= 0)
        return x;

    int dims[8];
    for (int i = 0; i < spatial && i < 8; i++)
        dims[i] = i + 2;

    ReduceParams rp = {
        .dims     = dims,
        .num_dims = spatial,
        .keepdim  = true,
    };
    return uop_mean(x, &rp);
}

/**
 * ONNX Flatten: collapse dims from `axis` (default 1) to the end into a 2-D tensor.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_flatten(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;
    int axis = (int)attr_int(n, "axis", 1);
    if (axis < 0)
        axis += x->ndim;
    if (axis < 0 || axis > x->ndim)
        return NULL;
    size_t outer = 1;
    for (int i = 0; i < axis; i++)
        outer *= (size_t)x->shape[i];
    if (outer > INT_MAX || (outer > 0 && x->numel / outer > INT_MAX))
        return NULL;
    int shp[2] = {(int)outer, outer > 0 ? (int)(x->numel / outer) : 0};
    if (outer == 0) {
        size_t inner = 1;
        for (int i = axis; i < x->ndim; i++)
            inner *= (size_t)x->shape[i];
        if (inner > INT_MAX)
            return NULL;
        shp[1] = (int)inner;
    }
    return uop_reshape_to(x, shp, 2);
}

/**
 * ONNX Squeeze: drop size-1 dims named by the `axes` attr/input, or all of them.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_squeeze(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int acount          = 0;
    const int64_t* axes = attr_ints(n, "axes", &acount);

    int new_shape[8];
    int new_ndim = 0;

    if (axes && acount > 0) {
        for (int i = 0; i < x->ndim && new_ndim < 8; i++) {
            bool squeeze = false;
            for (int j = 0; j < acount; j++) {
                int ax = (int)axes[j];
                if (ax < 0)
                    ax += x->ndim;
                if (ax == i && x->shape[i] == 1) {
                    squeeze = true;
                    break;
                }
            }
            if (!squeeze)
                new_shape[new_ndim++] = x->shape[i];
        }
    } else {
        Tensor* axes_tensor = inp(n, m, 1);
        if (axes_tensor) {
            int axbuf[8];
            int ac = operand_int_list(axes_tensor, axbuf, 8);
            if (ac < 0)
                ac = 0;
            for (int i = 0; i < x->ndim && new_ndim < 8; i++) {
                bool squeeze = false;
                for (int j = 0; j < ac; j++) {
                    int ax = axbuf[j];
                    if (ax < 0)
                        ax += x->ndim;
                    if (ax == i && x->shape[i] == 1) {
                        squeeze = true;
                        break;
                    }
                }
                if (!squeeze)
                    new_shape[new_ndim++] = x->shape[i];
            }
        } else {
            for (int i = 0; i < x->ndim && new_ndim < 8; i++) {
                if (x->shape[i] != 1)
                    new_shape[new_ndim++] = x->shape[i];
            }
        }
    }

    if (new_ndim == 0) {
        new_ndim     = 1;
        new_shape[0] = 1;
    }

    ReshapeParams p = {.new_shape = new_shape, .new_ndim = new_ndim};
    return uop_reshape(x, &p);
}

/**
 * ONNX Unsqueeze: insert size-1 dims at the (sorted) `axes` positions.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_unsqueeze(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int acount          = 0;
    const int64_t* axes = attr_ints(n, "axes", &acount);
    int axes_buf[8]     = {0};

    if (!axes || acount == 0) {
        Tensor* axes_tensor = inp(n, m, 1);
        if (axes_tensor) {
            acount = operand_int_list(axes_tensor, axes_buf, 8);
            if (acount < 0)
                acount = 0;
        }
    } else {
        if (acount > 8)
            return NULL;
        for (int i = 0; i < acount; i++)
            axes_buf[i] = (int)axes[i];
    }

    int out_ndim = x->ndim + acount;
    if (out_ndim > 8)
        return NULL;

    int new_shape[8];
    for (int i = 0; i < acount; i++) {
        if (axes_buf[i] < 0)
            axes_buf[i] += out_ndim;
        if (axes_buf[i] < 0 || axes_buf[i] >= out_ndim)
            return NULL;
    }

    for (int i = 1; i < acount; i++) {
        int key = axes_buf[i];
        int j   = i - 1;
        while (j >= 0 && axes_buf[j] > key) {
            axes_buf[j + 1] = axes_buf[j];
            j--;
        }
        axes_buf[j + 1] = key;
    }
    for (int i = 1; i < acount; i++)
        if (axes_buf[i] == axes_buf[i - 1])
            return NULL;

    int xi = 0;
    int ai = 0;
    for (int i = 0; i < out_ndim; i++) {
        if (ai < acount && axes_buf[ai] == i) {
            new_shape[i] = 1;
            ai++;
        } else {
            new_shape[i] = (xi < x->ndim) ? x->shape[xi++] : 1;
        }
    }

    ReshapeParams p = {.new_shape = new_shape, .new_ndim = out_ndim};
    return uop_reshape(x, &p);
}

/**
 * ONNX Clip: clamp to [min, max], taken from inputs 1/2 if present, else attributes.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_clip(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    float min_val = -3.4e38f;
    float max_val = 3.4e38f;

    Tensor* min_t = inp(n, m, 1);
    Tensor* max_t = inp(n, m, 2);

    int mcount = 0;
    if (min_t) {
        if (operand_ints_ready(min_t, &mcount) && mcount > 0)
            min_val = (float)operand_num(min_t, 0);
    } else {
        min_val = attr_float(n, "min", -3.4e38f);
    }
    if (max_t) {
        if (operand_ints_ready(max_t, &mcount) && mcount > 0)
            max_val = (float)operand_num(max_t, 0);
    } else {
        max_val = attr_float(n, "max", 3.4e38f);
    }

    return uop_clamp(x, min_val, max_val);
}

/**
 * ONNX Gather: index input 0 along `axis` (default 0) with the indices operand.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_gather(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x       = inp(n, m, 0);
    Tensor* indices = inp(n, m, 1);
    if (!x || !indices)
        return NULL;
    int axis = (int)attr_int(n, "axis", 0);
    return tensor_index_select(x, axis, indices);
}

/**
 * ONNX Pad: constant-pad using the pads operand; optional input 2 sets the fill value.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_pad(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    Tensor* pads_t       = inp(n, m, 1);
    float constant_value = attr_float(n, "value", 0.0f);

    Tensor* cv = inp(n, m, 2);
    int ccount = 0;
    if (cv && operand_ints_ready(cv, &ccount) && ccount > 0)
        constant_value = (float)operand_num(cv, 0);

    int pcount           = 0;
    const int64_t* apads = NULL;
    if (pads_t) {
        if (!operand_ints_ready(pads_t, &pcount))
            return NULL;
    } else {
        apads = attr_ints(n, "pads", &pcount);
        if (!apads)
            return x;
    }
    if (pcount != 2 * x->ndim || x->ndim > 8) {
        LOG_ERROR("onnx_ops: Pad expects %d pad values, got %d", 2 * x->ndim, pcount);
        return NULL;
    }
    int pad_ndim = x->ndim;

    int pad_widths[16];
    for (int i = 0; i < pad_ndim; i++) {
        long long b = apads ? apads[i] : operand_int(pads_t, i);
        long long e = apads ? apads[pad_ndim + i] : operand_int(pads_t, pad_ndim + i);
        if (b < INT_MIN || b > INT_MAX || e < INT_MIN || e > INT_MAX)
            return NULL;
        pad_widths[2 * i]     = (int)b;
        pad_widths[2 * i + 1] = (int)e;
    }

    char mode[16] = "constant";
    attr_string(n, "mode", mode, sizeof(mode));
    if (strcmp(mode, "reflect") == 0)
        return uop_pad_reflect(x, pad_widths, pad_ndim);
    if (strcmp(mode, "edge") == 0)
        return uop_pad_replicate(x, pad_widths, pad_ndim);
    if (strcmp(mode, "constant") != 0) {
        LOG_ERROR("onnx_ops: Pad mode '%s' not supported by importer", mode);
        return NULL;
    }
    return uop_pad(x, pad_widths, pad_ndim, constant_value);
}

/**
 * ONNX Slice: per-axis starts/ends/axes/steps operands, with negative-index wrapping.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_slice(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    Tensor* starts_t = inp(n, m, 1);
    Tensor* ends_t   = inp(n, m, 2);
    Tensor* axes_t   = inp(n, m, 3);
    Tensor* steps_t  = inp(n, m, 4);

    if (!starts_t || !ends_t)
        return x;

    if (!operand_ints_ready(starts_t, NULL) || !operand_ints_ready(ends_t, NULL))
        return x;

    int num_slices = (int)starts_t->numel;
    int start[8], end[8], step[8];

    for (int i = 0; i < x->ndim; i++) {
        start[i] = 0;
        end[i]   = x->shape[i];
        step[i]  = 1;
    }

    bool have_axes  = operand_ints_ready(axes_t, NULL);
    bool have_steps = operand_ints_ready(steps_t, NULL);

    for (int i = 0; i < num_slices; i++) {
        int axis = have_axes ? (int)operand_int(axes_t, i) : i;
        if (axis < 0)
            axis += x->ndim;
        if (axis < 0 || axis >= x->ndim)
            continue;

        long long dim = x->shape[axis];
        long long s   = operand_int(starts_t, i);
        long long e   = operand_int(ends_t, i);
        long long stv = have_steps ? operand_int(steps_t, i) : 1;
        if (stv < 1 || stv > INT_MAX) {
            LOG_ERROR("onnx_ops: Slice step %lld not supported by importer", stv);
            return NULL;
        }
        int st_val = (int)stv;

        if (s < 0)
            s += dim;
        if (e < 0)
            e += dim;
        s = s < 0 ? 0 : (s > dim ? dim : s);
        e = e < 0 ? 0 : (e > dim ? dim : e);

        start[axis] = (int)s;
        end[axis]   = (int)e;
        step[axis]  = st_val;
    }

    SliceParams sp = {
        .start    = start,
        .end      = end,
        .step     = step,
        .num_dims = x->ndim,
    };
    return uop_slice(x, &sp);
}

/**
 * ONNX Cast: convert input 0 to the dtype named by the `to` attribute.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_cast(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;
    int to = (int)attr_int(n, "to", 1);

    DType target;
    switch (to) {
    case 1:
        target = DTYPE_FLOAT32;
        break;
    case 2:
        target = DTYPE_UINT8;
        break;
    case 3:
        target = DTYPE_INT8;
        break;
    case 4:
        target = DTYPE_UINT16;
        break;
    case 5:
        target = DTYPE_INT16;
        break;
    case 9:
        target = DTYPE_BOOL;
        break;
    case 12:
        target = DTYPE_UINT32;
        break;
    case 13:
        target = DTYPE_UINT64;
        break;
    case 16:
        target = DTYPE_BFLOAT16;
        break;
    case 6:
        target = DTYPE_INT32;
        break;
    case 7:
        target = DTYPE_INT64;
        break;
    case 10:
        target = DTYPE_FLOAT16;
        break;
    case 11:
        target = DTYPE_FLOAT64;
        break;
    default:
        LOG_ERROR("onnx_ops: Cast to ONNX type %d not supported by importer", to);
        return NULL;
    }

    return tensor_cast(x, target);
}

/**
 * ONNX Identity: pass input 0 through unchanged.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_identity(const CMLONNXNode* n, TensorMap* m) { return inp(n, m, 0); }

/**
 * ONNX Dropout (inference): identity pass-through of input 0.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_dropout(const CMLONNXNode* n, TensorMap* m) { return inp(n, m, 0); }

/**
 * ONNX Shape: emit input 0's dimensions as a 1-D float tensor.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_shape(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    Tensor* out      = tensor_empty((int[]){x->ndim}, 1, &cfg);
    if (!out)
        return NULL;

    float* d = (float*)tensor_data_ptr(out);
    if (d) {
        for (int i = 0; i < x->ndim; i++)
            d[i] = (float)x->shape[i];
    }
    return out;
}

/**
 * ONNX Constant: materialize the value from whichever value* attribute is present.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_constant(const CMLONNXNode* n, TensorMap* m) {
    (void)m;

    const CMLONNXAttribute* va = find_attr(n, "value");
    if (va && va->type == CML_ONNX_ATTR_TENSOR && va->value.tensor) {
        return va->value.tensor;
    }

    const CMLONNXAttribute* vf = find_attr(n, "value_float");
    if (vf && vf->type == CML_ONNX_ATTR_FLOAT) {
        return tensor_full((int[]){1}, 1, NULL, vf->value.f);
    }

    const CMLONNXAttribute* vi = find_attr(n, "value_int");
    if (vi && vi->type == CML_ONNX_ATTR_INT) {
        return tensor_full((int[]){1}, 1, NULL, (float)vi->value.i);
    }

    const CMLONNXAttribute* vfs = find_attr(n, "value_floats");
    if (vfs && vfs->type == CML_ONNX_ATTR_FLOATS && vfs->value.floats.count > 0) {
        int shape[1] = {vfs->value.floats.count};
        return tensor_from_data(vfs->value.floats.data, shape, 1, NULL);
    }

    const CMLONNXAttribute* vis = find_attr(n, "value_ints");
    if (vis && vis->type == CML_ONNX_ATTR_INTS && vis->value.ints.count > 0) {
        int count    = vis->value.ints.count;
        float* fdata = (float*)cml_malloc(sizeof(float) * (size_t)count);
        if (!fdata)
            return NULL;
        for (int i = 0; i < count; i++)
            fdata[i] = (float)vis->value.ints.data[i];
        int shape[1] = {count};
        Tensor* t    = tensor_from_data(fdata, shape, 1, NULL);
        cml_free(fdata);
        return t;
    }

    LOG_ERROR("onnx_ops: Constant node '%s' has no recognised value attribute", n->name);
    return NULL;
}

/**
 * ONNX Where: elementwise select between inputs 1 and 2 by the condition in input 0.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_where(const CMLONNXNode* n, TensorMap* m) {
    WhereParams p = {
        .cond = inp(n, m, 0),
        .a    = inp(n, m, 1),
        .b    = inp(n, m, 2),
    };
    return uop_where(&p);
}

/**
 * ONNX Expand: broadcast input 0 to the shape operand (right-aligned, rank-lifting).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_expand(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x       = inp(n, m, 0);
    Tensor* shape_t = inp(n, m, 1);
    if (!x || !shape_t)
        return NULL;

    int count = 0;
    if (!operand_ints_ready(shape_t, &count) || count < 1 || count > 8)
        return NULL;

    int shift = count - x->ndim;
    if (shift > 0) {
        int shp[8];
        for (int i = 0; i < count; i++)
            shp[i] = (i - shift >= 0) ? x->shape[i - shift] : 1;
        x = uop_reshape_to(x, shp, count);
        if (!x)
            return NULL;
    } else if (shift < 0) {
        return NULL;
    }

    int shape[8];
    for (int i = 0; i < count; i++) {
        int d = (int)operand_int(shape_t, i);
        if (d <= 0)
            d = x->shape[i];
        shape[i] = d > 0 ? d : 1;
    }

    return uop_expand_to(x, shape, count);
}

/**
 * ONNX Tile: repeat input 0 along each axis by the per-axis counts in the repeats operand.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_tile(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x || x->ndim < 1 || x->ndim > 8)
        return NULL;

    int rcount        = 0;
    Tensor* repeats_t = inp(n, m, 1);
    if (!operand_ints_ready(repeats_t, &rcount) || rcount != x->ndim)
        return NULL;
    const float* xd = tensor_floats(x, NULL);
    if (!xd)
        return NULL;

    int out_shape[8];
    size_t x_strides[8], out_numel = 1;
    for (int i = 0; i < x->ndim; i++) {
        long long r = operand_int(repeats_t, i);
        if (r < 0 || (x->shape[i] > 0 && r > INT_MAX / x->shape[i]))
            return NULL;
        out_shape[i] = x->shape[i] * (int)r;
        out_numel *= (size_t)out_shape[i];
    }
    x_strides[x->ndim - 1] = 1;
    for (int i = x->ndim - 2; i >= 0; i--)
        x_strides[i] = x_strides[i + 1] * (size_t)x->shape[i + 1];

    float* out = (float*)cml_malloc(sizeof(float) * out_numel);
    if (!out)
        return NULL;

    int idx[8] = {0};
    for (size_t o = 0; o < out_numel; o++) {
        size_t src = 0;
        for (int i = 0; i < x->ndim; i++)
            src += (size_t)(idx[i] % x->shape[i]) * x_strides[i];
        out[o] = xd[src];

        for (int i = x->ndim - 1; i >= 0; i--) {
            if (++idx[i] < out_shape[i])
                break;
            idx[i] = 0;
        }
    }

    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    Tensor* result   = tensor_from_data(out, out_shape, x->ndim, &cfg);
    cml_free(out);
    return result;
}

/**
 * ONNX Range: generate start, start+delta, ... up to (excluding) limit.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_range(const CMLONNXNode* n, TensorMap* m) {
    int scount = 0, lcount = 0, dcount = 0;
    Tensor* start_t = inp(n, m, 0);
    Tensor* limit_t = inp(n, m, 1);
    Tensor* delta_t = inp(n, m, 2);
    if (!operand_ints_ready(start_t, &scount) || !operand_ints_ready(limit_t, &lcount) ||
        !operand_ints_ready(delta_t, &dcount) || scount == 0 || lcount == 0 || dcount == 0)
        return NULL;

    double s0 = operand_num(start_t, 0);
    double l0 = operand_num(limit_t, 0);
    double d0 = operand_num(delta_t, 0);
    if (d0 == 0.0)
        return NULL;

    double span = ceil((l0 - s0) / d0);
    if (!(span < (double)INT_MAX))
        return NULL;
    int count = span > 0.0 ? (int)span : 0;

    int shape[1]     = {count};
    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    Tensor* out      = tensor_empty(shape, 1, &cfg);
    if (!out)
        return NULL;

    float* od = (float*)tensor_data_ptr(out);
    for (int i = 0; i < count; i++)
        od[i] = (float)(s0 + d0 * (double)i);
    return out;
}

/**
 * ONNX CumSum along the axis operand, composing the exclusive/reverse variants.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_cumsum(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int exclusive = attr_int(n, "exclusive", 0);
    int reverse   = attr_int(n, "reverse", 0);

    int acount     = 0;
    Tensor* axis_t = inp(n, m, 1);
    if (!operand_ints_ready(axis_t, &acount) || acount < 1)
        return NULL;
    int axis = (int)operand_int(axis_t, 0);

    Tensor* y = reverse ? tensor_flip(x, axis) : x;
    if (!y)
        return NULL;
    Tensor* c = uop_cumsum(y, axis);
    if (c && exclusive)
        c = uop_sub(c, y);
    if (!reverse)
        return c;
    Tensor* out = c ? tensor_flip(c, axis) : NULL;
    tensor_free(y);
    return out;
}

/**
 * ONNX ScatterND: copy data, then overwrite indexed slices with updates (indices wrap).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_scatter_nd(const CMLONNXNode* n, TensorMap* m) {
    Tensor* data = inp(n, m, 0);
    Tensor* idx  = inp(n, m, 1);
    Tensor* upd  = inp(n, m, 2);
    if (!data || !idx || !upd || data->ndim > 8)
        return NULL;

    int k = idx->ndim;
    int q = (k >= 1) ? idx->shape[k - 1] : 0;
    if (q < 1 || q > data->ndim)
        return NULL;

    size_t outer = 1;
    for (int i = 0; i < k - 1; i++)
        outer *= (size_t)idx->shape[i];

    size_t slice_elems = 1;
    for (int i = q; i < data->ndim; i++)
        slice_elems *= (size_t)data->shape[i];

    int out_shape[8];
    size_t d_strides[8], numel = 1;
    for (int i = data->ndim - 1; i >= 0; i--) {
        out_shape[i] = data->shape[i];
        d_strides[i] = (i == data->ndim - 1) ? 1 : d_strides[i + 1] * (size_t)data->shape[i + 1];
        numel *= (size_t)data->shape[i];
    }

    const float* dd = tensor_floats(data, NULL);
    const float* ud = tensor_floats(upd, NULL);
    if (!dd || !ud || !operand_ints_ready(idx, NULL) || upd->numel < outer * slice_elems)
        return NULL;

    float* out = (float*)cml_malloc(sizeof(float) * numel);
    if (!out)
        return NULL;
    memcpy(out, dd, sizeof(float) * numel);

    for (size_t e = 0; e < outer; e++) {
        size_t base = 0;
        for (int t = 0; t < q; t++) {
            int ix = (int)operand_int(idx, (int)(e * (size_t)q + (size_t)t));
            if (ix < 0)
                ix += data->shape[t];
            if (ix < 0 || ix >= data->shape[t]) {
                LOG_ERROR("onnx_ops: ScatterND index out of range for dim %d", t);
                cml_free(out);
                return NULL;
            }
            base += (size_t)ix * d_strides[t];
        }
        memcpy(out + base, ud + e * slice_elems, sizeof(float) * slice_elems);
    }

    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    Tensor* result   = tensor_from_data(out, out_shape, data->ndim, &cfg);
    cml_free(out);
    return result;
}

typedef enum {
    RESIZE_COORD_HALF_PIXEL = 0,
    RESIZE_COORD_ASYMMETRIC,
    RESIZE_COORD_ALIGN_CORNERS,
    RESIZE_COORD_PYTORCH_HALF_PIXEL,
} ResizeCoordMode;

/**
 * Map output index @p o back to source index/weights for one axis, per the
 * coordinate-transformation mode and (for nearest) the rounding rule.
 * @param in_size (int)
 * @param out_size (int)
 * @param linear (bool)
 * @param coord (ResizeCoordMode)
 * @param nearest_mode (const char*)
 * @param o (int)
 * @param i0 (int*)
 * @param i1 (int*)
 * @param w0 (float*)
 * @param w1 (float*)
 * @return (void)
 */
static void resize_sample_coord(int in_size, int out_size, bool linear, ResizeCoordMode coord,
                                const char* nearest_mode, int o, int* i0, int* i1, float* w0,
                                float* w1) {
    float scale = (float)in_size / (float)out_size;
    float u;
    switch (coord) {
    case RESIZE_COORD_ASYMMETRIC:
        u = (float)o * scale;
        break;
    case RESIZE_COORD_ALIGN_CORNERS:
        u = (out_size > 1) ? (float)o * (float)(in_size - 1) / (float)(out_size - 1) : 0.0f;
        break;
    case RESIZE_COORD_PYTORCH_HALF_PIXEL:
        u = (out_size > 1) ? ((float)o + 0.5f) * scale - 0.5f : 0.0f;
        break;
    case RESIZE_COORD_HALF_PIXEL:
    default:
        u = ((float)o + 0.5f) * scale - 0.5f;
        break;
    }

    if (!linear) {
        int v;
        if (strcmp(nearest_mode, "floor") == 0)
            v = (int)floorf(u);
        else if (strcmp(nearest_mode, "ceil") == 0)
            v = (int)ceilf(u);
        else if (strcmp(nearest_mode, "round_prefer_ceil") == 0)
            v = (int)ceilf(u - 0.5f);
        else
            v = (int)floorf(u + 0.5f);
        if (v < 0)
            v = 0;
        if (v > in_size - 1)
            v = in_size - 1;
        *i0 = v;
        *i1 = v;
        *w0 = 1.0f;
        *w1 = 0.0f;
        return;
    }

    if (u < 0.0f)
        u = 0.0f;
    if (u > (float)(in_size - 1))
        u = (float)(in_size - 1);
    int lo = (int)floorf(u);
    if (lo > in_size - 1)
        lo = in_size - 1;
    *i0 = lo;
    *i1 = (lo + 1 < in_size) ? lo + 1 : lo;
    *w1 = u - (float)lo;
    *w0 = 1.0f - *w1;
}

/**
 * ONNX Resize: nearest or linear resampling driven by the scales or sizes operand.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_resize(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x || x->ndim < 1 || x->ndim > 8)
        return NULL;

    char mode[16]         = "nearest";
    char coord_mode[16]   = "half_pixel";
    char nearest_mode[24] = "round_prefer_floor";
    attr_string(n, "mode", mode, sizeof(mode));
    attr_string(n, "coordinate_transformation_mode", coord_mode, sizeof(coord_mode));
    attr_string(n, "nearest_mode", nearest_mode, sizeof(nearest_mode));

    bool linear = (strcmp(mode, "linear") == 0);
    if (!linear && strcmp(mode, "nearest") != 0) {
        LOG_ERROR("onnx_ops: Resize mode '%s' not supported by importer", mode);
        return NULL;
    }
    ResizeCoordMode coord;
    if (strcmp(coord_mode, "half_pixel") == 0)
        coord = RESIZE_COORD_HALF_PIXEL;
    else if (strcmp(coord_mode, "asymmetric") == 0)
        coord = RESIZE_COORD_ASYMMETRIC;
    else if (strcmp(coord_mode, "align_corners") == 0)
        coord = RESIZE_COORD_ALIGN_CORNERS;
    else if (strcmp(coord_mode, "pytorch_half_pixel") == 0)
        coord = RESIZE_COORD_PYTORCH_HALF_PIXEL;
    else {
        LOG_ERROR("onnx_ops: Resize coordinate mode '%s' not supported by importer", coord_mode);
        return NULL;
    }

    int zcount = 0, scount = 0;
    Tensor* sizes_t     = inp(n, m, 3);
    bool have_sizes     = operand_ints_ready(sizes_t, &zcount);
    const float* scales = tensor_floats(inp(n, m, 2), &scount);

    int out_shape[8];
    size_t out_numel = 1;
    for (int i = 0; i < x->ndim; i++) {
        long long od;
        if (have_sizes && zcount == x->ndim) {
            od = operand_int(sizes_t, i);
        } else if (scales && scount == x->ndim) {
            double v = floor((double)x->shape[i] * (double)scales[i]);
            od       = (v >= 1.0 && v < (double)INT_MAX) ? (long long)v : (v >= 1.0 ? -1 : 0);
        } else {
            LOG_ERROR("onnx_ops: Resize needs valid 'scales' or 'sizes' input");
            return NULL;
        }
        if (od > INT_MAX || od < 0 || x->shape[i] < 1 ||
            (out_numel > 0 && (size_t)(od ? od : 1) > SIZE_MAX / sizeof(float) / out_numel)) {
            LOG_ERROR("onnx_ops: Resize output dim %d is invalid", i);
            return NULL;
        }
        if (od < 1)
            od = 1;
        out_shape[i] = (int)od;
        out_numel *= (size_t)od;
    }

    const float* xd = tensor_floats(x, NULL);
    if (!xd)
        return NULL;
    float* out = (float*)cml_malloc(sizeof(float) * out_numel);
    if (!out)
        return NULL;

    size_t strides[8];
    strides[x->ndim - 1] = 1;
    for (int d = x->ndim - 2; d >= 0; d--)
        strides[d] = strides[d + 1] * (size_t)x->shape[d + 1];

    int cur[8] = {0};
    for (size_t o = 0; o < out_numel; o++) {
        int i0[8], i1[8], two[8], ntwo = 0;
        float w0[8], w1[8];
        for (int d = 0; d < x->ndim; d++) {
            resize_sample_coord(x->shape[d], out_shape[d], linear, coord, nearest_mode, cur[d],
                                &i0[d], &i1[d], &w0[d], &w1[d]);
            if (i1[d] != i0[d] && w1[d] > 0.0f)
                two[ntwo++] = d;
        }

        float val = 0.0f;
        for (int mask = 0; mask < (1 << ntwo); mask++) {
            float w    = 1.0f;
            size_t off = 0;
            for (int b = 0; b < ntwo; b++) {
                int d = two[b];
                w *= ((mask >> b) & 1) ? w1[d] : w0[d];
            }
            for (int d = 0; d < x->ndim; d++) {
                int bit = -1;
                for (int b = 0; b < ntwo; b++)
                    if (two[b] == d) {
                        bit = b;
                        break;
                    }
                bool upper = (bit >= 0) && ((mask >> bit) & 1);
                off += (size_t)(upper ? i1[d] : i0[d]) * strides[d];
            }
            val += w * xd[off];
        }
        out[o] = val;

        for (int i = x->ndim - 1; i >= 0; i--) {
            if (++cur[i] < out_shape[i])
                break;
            cur[i] = 0;
        }
    }

    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    Tensor* result   = tensor_from_data(out, out_shape, x->ndim, &cfg);
    cml_free(out);
    return result;
}

/**
 * Reduce-family axes: opset < 13 carried them in the "axes" attribute,
 * newer opsets pass them as an optional second input.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @param ndim (int)
 * @param axes (int*)
 * @return (int)
 */
static int reduce_axes(const CMLONNXNode* n, TensorMap* m, int ndim, int* axes) {
    int count      = 0;
    Tensor* axes_t = inp(n, m, 1);
    if (axes_t) {
        int acount = 0;
        if (!operand_ints_ready(axes_t, &acount))
            return -1;
        if (acount > 8)
            return -1;
        for (int i = 0; i < acount; i++)
            axes[count++] = (int)operand_int(axes_t, i);
    } else {
        int acount        = 0;
        const int64_t* av = attr_ints(n, "axes", &acount);
        if (acount > 8)
            return -1;
        for (int i = 0; av && i < acount; i++)
            axes[count++] = (int)av[i];
    }

    for (int i = 0; i < count; i++) {
        if (axes[i] < 0)
            axes[i] += ndim;
        if (axes[i] < 0 || axes[i] >= ndim)
            return -1;
    }
    return count;
}

typedef Tensor* (*reduce_fn)(Tensor*, ReduceParams*);

/**
 * Shared body for the Reduce* ops: resolve axes (empty = all), then call @p fn.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @param fn (reduce_fn)
 * @return (Tensor*)
 */
static Tensor* run_reduction(const CMLONNXNode* n, TensorMap* m, reduce_fn fn) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int axes[8];
    int count = reduce_axes(n, m, x->ndim, axes);
    if (count < 0)
        return NULL;

    if (count == 0) {
        if (attr_int(n, "noop_with_empty_axes", 0) != 0)
            return x;
        for (int i = 0; i < x->ndim; i++)
            axes[i] = i;
        count = x->ndim;
    }

    ReduceParams rp = {
        .dims     = axes,
        .num_dims = count,
        .keepdim  = attr_int(n, "keepdims", 1) != 0,
    };
    return fn(x, &rp);
}

/**
 * ONNX ReduceMin over the selected axes.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reduce_min(const CMLONNXNode* n, TensorMap* m) {
    return run_reduction(n, m, uop_min_reduce);
}

/**
 * ONNX ReduceMax over the selected axes.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reduce_max(const CMLONNXNode* n, TensorMap* m) {
    return run_reduction(n, m, uop_max_reduce);
}

/**
 * ONNX ReduceProd over the selected axes.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reduce_prod(const CMLONNXNode* n, TensorMap* m) {
    return run_reduction(n, m, uop_prod);
}

/**
 * ONNX ReduceSum over the selected axes.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reduce_sum(const CMLONNXNode* n, TensorMap* m) {
    return run_reduction(n, m, uop_sum);
}

/**
 * ONNX ReduceMean over the selected axes.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reduce_mean(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x   = inp(n, m, 0);
    Tensor* out = run_reduction(n, m, uop_mean);
    return out && out->dtype != x->dtype ? uop_cast(out, x->dtype) : out;
}

/**
 * Shared body for ArgMin/ArgMax: reduce over the single `axis` attribute via @p fn.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @param fn (reduce_fn)
 * @return (Tensor*)
 */
static Tensor* arg_reduce(const CMLONNXNode* n, TensorMap* m, reduce_fn fn) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    int axis = (int)attr_int(n, "axis", 0);
    if (axis < 0)
        axis += x->ndim;
    if (axis < 0 || axis >= x->ndim)
        return NULL;

    ReduceParams rp = {
        .dims     = &axis,
        .num_dims = 1,
        .keepdim  = attr_int(n, "keepdims", 1) != 0,
    };
    return fn(x, &rp);
}

/**
 * ONNX ArgMin: index of the minimum along `axis`.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_argmin(const CMLONNXNode* n, TensorMap* m) {
    return arg_reduce(n, m, uop_argmin);
}

/**
 * ONNX ArgMax: index of the maximum along `axis`.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_argmax(const CMLONNXNode* n, TensorMap* m) {
    return arg_reduce(n, m, uop_argmax);
}

/**
 * ONNX Erf: elementwise Gauss error function.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_erf(const CMLONNXNode* n, TensorMap* m) { return uop_erf(inp(n, m, 0)); }

/**
 * ONNX LeakyRelu with negative-slope `alpha` (default 0.01).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_leaky_relu(const CMLONNXNode* n, TensorMap* m) {
    return uop_leaky_relu(inp(n, m, 0), attr_float(n, "alpha", 0.01f));
}

/**
 * PReLU(x, slope) = max(x, 0) + slope * min(x, 0). The slope broadcasts
 * against x with its single axis on dim 1 (the channel axis).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_prelu(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x     = inp(n, m, 0);
    Tensor* slope = inp(n, m, 1);
    if (!x || !slope)
        return NULL;

    Tensor* s = slope;
    if (s->ndim != x->ndim) {
        int shp[8];
        for (int i = 0; i < x->ndim; i++)
            shp[i] = 1;
        int ax  = (x->ndim > 1) ? 1 : 0;
        shp[ax] = (int)s->numel;
        s       = uop_reshape_to(s, shp, x->ndim);
        if (!s)
            return NULL;
    }

    Tensor* zero = tensor_full(x->shape, x->ndim, NULL, 0.0f);
    if (!zero)
        return NULL;

    Tensor* pos = uop_max(x, zero);
    Tensor* neg = uop_minimum(x, zero);
    if (!pos || !neg)
        return NULL;

    Tensor* sneg = uop_mul(s, neg);
    if (!sneg)
        return NULL;
    return uop_add(pos, sneg);
}

/**
 * ONNX Softplus: elementwise log(1 + exp(x)).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_softplus(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x)
        return NULL;

    Tensor* ex = uop_exp(x);
    if (!ex)
        return NULL;
    Tensor* one = tensor_full(ex->shape, ex->ndim, NULL, 1.0f);
    if (!one)
        return NULL;
    Tensor* denom = uop_add(ex, one);
    if (!denom)
        return NULL;
    return uop_log(denom);
}

/**
 * Slice out [start, end) along @p axis, keeping every other axis whole.
 * @param x (Tensor*)
 * @param axis (int)
 * @param start (int)
 * @param end (int)
 * @return (Tensor*)
 */
static Tensor* split_piece(Tensor* x, int axis, int start, int end) {
    int startv[8], endv[8], stepv[8];
    for (int i = 0; i < x->ndim; i++) {
        startv[i] = 0;
        endv[i]   = x->shape[i];
        stepv[i]  = 1;
    }
    startv[axis] = start;
    endv[axis]   = end;

    SliceParams sp = {
        .start    = startv,
        .end      = endv,
        .step     = stepv,
        .num_dims = x->ndim,
    };
    return uop_slice(x, &sp);
}

/**
 * Import an ONNX Split node: every piece is owned by the map, outputs 1.. are bound here and
 * output 0 is returned for the caller to bind.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_split(const CMLONNXNode* n, TensorMap* m) {
    Tensor* x = inp(n, m, 0);
    if (!x || n->num_outputs < 1)
        return NULL;

    int axis = (int)attr_int(n, "axis", 0);
    if (axis < 0)
        axis += x->ndim;
    if (axis < 0 || axis >= x->ndim)
        return NULL;

    int num_out                     = n->num_outputs;
    int sizes[CML_ONNX_MAX_OUTPUTS] = {0};

    int scount            = 0;
    Tensor* splits_t      = inp(n, m, 1);
    const int64_t* asplit = attr_ints(n, "split", &scount);
    if (splits_t || asplit) {
        if (splits_t && !operand_ints_ready(splits_t, &scount))
            return NULL;
        if (scount != num_out)
            return NULL;
        long long total = 0;
        for (int i = 0; i < num_out; i++) {
            long long v = splits_t ? operand_int(splits_t, i) : asplit[i];
            if (v < 0 || v > x->shape[axis])
                return NULL;
            sizes[i] = (int)v;
            total += v;
        }
        if (total != x->shape[axis]) {
            LOG_ERROR("onnx_ops: Split sizes sum to %lld, axis has %d", total, x->shape[axis]);
            return NULL;
        }
    } else {
        int chunk     = (x->shape[axis] + num_out - 1) / num_out;
        int remaining = x->shape[axis];
        for (int i = 0; i < num_out; i++) {
            sizes[i] = (chunk < remaining) ? chunk : remaining;
            if (sizes[i] < 0)
                sizes[i] = 0;
            remaining -= sizes[i];
        }
    }

    Tensor* first = NULL;
    int start     = 0;
    for (int i = 0; i < num_out; i++) {
        int end       = start + sizes[i];
        Tensor* piece = split_piece(x, axis, start, end);
        if (!piece)
            return NULL;
        if (!tensor_map_own(m, piece)) {
            tensor_free(piece);
            return NULL;
        }
        if (i == 0)
            first = piece;
        else if (!tensor_map_set(m, n->outputs[i], piece))
            return NULL;
        start = end;
    }
    return first;
}

/**
 * ONNX Pow: elementwise input0 raised to input1.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_pow(const CMLONNXNode* n, TensorMap* m) {
    return uop_pow(inp(n, m, 0), inp(n, m, 1));
}

/**
 * ONNX Reciprocal: elementwise 1/x.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_reciprocal(const CMLONNXNode* n, TensorMap* m) { return uop_recip(inp(n, m, 0)); }

/**
 * ONNX Floor: elementwise round toward negative infinity.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_floor(const CMLONNXNode* n, TensorMap* m) { return uop_floor(inp(n, m, 0)); }

/**
 * ONNX Ceil: elementwise round toward positive infinity.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_ceil(const CMLONNXNode* n, TensorMap* m) { return uop_ceil(inp(n, m, 0)); }

/**
 * ONNX Round: elementwise round to nearest (ties to even).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_round(const CMLONNXNode* n, TensorMap* m) { return uop_round(inp(n, m, 0)); }

/**
 * ONNX Sign: elementwise sign (-1, 0, or +1).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_sign(const CMLONNXNode* n, TensorMap* m) { return uop_sign(inp(n, m, 0)); }

typedef Tensor* (*binary_fn)(Tensor*, Tensor*);

/**
 * Left-fold @p bin across all node inputs (for variadic Min/Max/Sum/Mean).
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @param bin (binary_fn)
 * @return (Tensor*)
 */
static Tensor* fold_binary(const CMLONNXNode* n, TensorMap* m, binary_fn bin) {
    Tensor* acc = inp(n, m, 0);
    if (!acc)
        return NULL;
    for (int i = 1; i < n->num_inputs; i++) {
        Tensor* t = inp(n, m, i);
        if (!t)
            continue;
        acc = bin(acc, t);
        if (!acc)
            return NULL;
    }
    return acc;
}

/**
 * ONNX Min: elementwise minimum across all inputs.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_elw_min(const CMLONNXNode* n, TensorMap* m) {
    return fold_binary(n, m, uop_minimum);
}

/**
 * ONNX Max: elementwise maximum across all inputs.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_elw_max(const CMLONNXNode* n, TensorMap* m) { return fold_binary(n, m, uop_max); }

/**
 * ONNX Sum: elementwise sum across all inputs.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_sum_all(const CMLONNXNode* n, TensorMap* m) { return fold_binary(n, m, uop_add); }

/**
 * ONNX Mean: elementwise average across all inputs.
 * @param n (const CMLONNXNode*)
 * @param m (TensorMap*)
 * @return (Tensor*)
 */
static Tensor* op_elw_mean(const CMLONNXNode* n, TensorMap* m) {
    int num = 0;
    for (int i = 0; i < n->num_inputs; i++)
        if (inp(n, m, i))
            num++;
    Tensor* acc = fold_binary(n, m, uop_add);
    if (!acc || num <= 1)
        return acc;
    return uop_div(acc, tensor_full((int[]){1}, 1, NULL, (float)num));
}

typedef struct {
    const char* name;
    onnx_op_fn fn;
} OnnxOpEntry;

static const OnnxOpEntry g_op_table[] = {
    {"Add", op_add},
    {"Sub", op_sub},
    {"Mul", op_mul},
    {"Div", op_div},
    {"MatMul", op_matmul},
    {"Relu", op_relu},
    {"Sigmoid", op_sigmoid},
    {"Tanh", op_tanh},
    {"Exp", op_exp},
    {"Log", op_log},
    {"Sqrt", op_sqrt},
    {"Neg", op_neg},
    {"Abs", op_abs},
    {"Softmax", op_softmax},
    {"Reshape", op_reshape},
    {"Transpose", op_transpose},
    {"Concat", op_concat},
    {"Gemm", op_gemm},
    {"Conv", op_conv},
    {"BatchNormalization", op_batchnorm},
    {"MaxPool", op_maxpool},
    {"AveragePool", op_avgpool},
    {"GlobalAveragePool", op_global_avg_pool},
    {"Flatten", op_flatten},
    {"Squeeze", op_squeeze},
    {"Unsqueeze", op_unsqueeze},
    {"Clip", op_clip},
    {"Gather", op_gather},
    {"Pad", op_pad},
    {"Slice", op_slice},
    {"Cast", op_cast},
    {"Identity", op_identity},
    {"Dropout", op_dropout},
    {"Shape", op_shape},
    {"Constant", op_constant},
    {"Where", op_where},
    {"Expand", op_expand},
    {"Tile", op_tile},
    {"Range", op_range},
    {"CumSum", op_cumsum},
    {"ScatterND", op_scatter_nd},
    {"Resize", op_resize},
    {"ReduceMin", op_reduce_min},
    {"ReduceMax", op_reduce_max},
    {"ReduceProd", op_reduce_prod},
    {"ReduceSum", op_reduce_sum},
    {"ReduceMean", op_reduce_mean},
    {"ArgMin", op_argmin},
    {"ArgMax", op_argmax},
    {"Erf", op_erf},
    {"LeakyRelu", op_leaky_relu},
    {"PReLU", op_prelu},
    {"Softplus", op_softplus},
    {"Split", op_split},
    {"Pow", op_pow},
    {"Reciprocal", op_reciprocal},
    {"Floor", op_floor},
    {"Ceil", op_ceil},
    {"Round", op_round},
    {"Sign", op_sign},
    {"Min", op_elw_min},
    {"Max", op_elw_max},
    {"Sum", op_sum_all},
    {"Mean", op_elw_mean},
    {"Sin", op_sin},
    {"Cos", op_cos},
    {"Less", op_less},
    {"Greater", op_greater},
    {"Equal", op_equal},
    {"LessOrEqual", op_less_equal},
    {"GreaterOrEqual", op_greater_equal},
    {"HardSigmoid", op_hard_sigmoid},
    {"ConvTranspose", op_conv_transpose},
};

#define NUM_SUPPORTED_OPS ((int)(sizeof(g_op_table) / sizeof(g_op_table[0])))

/**
 * True if @p op_type has a handler in the dispatch table.
 * @param op_type (const char*)
 * @return (bool)
 */
bool cml_onnx_op_supported(const char* op_type) {
    if (!op_type)
        return false;
    for (int i = 0; i < NUM_SUPPORTED_OPS; i++) {
        if (strcmp(g_op_table[i].name, op_type) == 0)
            return true;
    }
    return false;
}

/**
 * Look up the handler function for an op name; NULL if unsupported.
 * @param op_type (const char*)
 * @return (onnx_op_fn)
 */
static onnx_op_fn find_op_handler(const char* op_type) {
    for (int i = 0; i < NUM_SUPPORTED_OPS; i++) {
        if (strcmp(g_op_table[i].name, op_type) == 0)
            return g_op_table[i].fn;
    }
    return NULL;
}

/**
 * True if @p t belongs to the model (initializer or attribute) or the caller (graph input).
 * @param g (const CMLONNXGraph*)
 * @param t (const Tensor*)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @return (bool)
 */
static bool onnx_tensor_is_borrowed(const CMLONNXGraph* g, const Tensor* t, Tensor** inputs,
                                    int num_inputs) {
    for (int i = 0; i < num_inputs; i++)
        if (inputs[i] == t)
            return true;
    for (int i = 0; i < g->num_initializers; i++)
        if (g->initializers[i].tensor == t)
            return true;
    for (int i = 0; i < g->num_nodes; i++)
        for (int a = 0; a < g->nodes[i].num_attrs; a++)
            if (g->nodes[i].attrs[a].type == CML_ONNX_ATTR_TENSOR &&
                g->nodes[i].attrs[a].value.tensor == t)
                return true;
    return false;
}

/**
 * Free node results that are not outputs or borrowed; an output aliasing one gets its own copy.
 * @param g (const CMLONNXGraph*)
 * @param produced (Tensor**)
 * @param n (int)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param outputs (Tensor**)
 * @param num_outputs (int)
 * @return (void)
 */
static void onnx_free_intermediates(const CMLONNXGraph* g, Tensor** produced, int n,
                                    Tensor** inputs, int num_inputs, Tensor** outputs,
                                    int num_outputs) {
    for (int i = 0; i < n; i++) {
        Tensor* t = produced[i];
        if (!t || onnx_tensor_is_borrowed(g, t, inputs, num_inputs))
            continue;
        bool keep = false;
        for (int j = 0; !keep && j < i; j++)
            keep = produced[j] == t;
        const char* lo = (const char*)t->data;
        const char* hi = lo ? lo + t->numel * cml_dtype_size(t->dtype) : NULL;
        for (int o = 0; !keep && o < num_outputs; o++) {
            Tensor* out = outputs[o];
            if (out == t) {
                keep = true;
                continue;
            }
            bool aliases = lo && out && (const char*)out->data >= lo && (const char*)out->data < hi;
            bool shares  = aliases && out->storage && out->storage == t->storage;
            keep         = aliases && !shares && tensor_make_owned_contiguous(out) != 0;
        }
        if (!keep)
            tensor_free(t);
    }
}

/**
 * Give the caller one reference per output slot, retaining borrowed and repeated outputs.
 * @param g (const CMLONNXGraph*)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param outputs (Tensor**)
 * @param num_outputs (int)
 * @return (void)
 */
static void onnx_ref_outputs(const CMLONNXGraph* g, Tensor** inputs, int num_inputs,
                             Tensor** outputs, int num_outputs) {
    for (int o = 0; o < num_outputs; o++) {
        Tensor* t = outputs[o];
        if (!t)
            continue;
        bool repeated = false;
        for (int j = 0; !repeated && j < o; j++)
            repeated = outputs[j] == t;
        if (repeated || onnx_tensor_is_borrowed(g, t, inputs, num_inputs))
            t->ref_count++;
    }
}

/**
 * True if @p name is read by any node from index @p from on, or is a graph output.
 * @param g (const CMLONNXGraph*)
 * @param from (int)
 * @param name (const char*)
 * @return (bool)
 */
static bool onnx_name_consumed(const CMLONNXGraph* g, int from, const char* name) {
    for (int i = from; i < g->num_nodes; i++)
        for (int j = 0; j < g->nodes[i].num_inputs; j++)
            if (g->nodes[i].inputs[j] && strcmp(g->nodes[i].inputs[j], name) == 0)
                return true;
    for (int i = 0; i < g->num_outputs; i++)
        if (g->outputs[i].name && strcmp(g->outputs[i].name, name) == 0)
            return true;
    return false;
}

/**
 * Execute a loaded model: seed the tensor map with initializers and inputs, run each
 * node in order, then collect graph outputs. Returns 0, or a negative code on error.
 * @param model (CMLONNXModel*)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param outputs (Tensor**)
 * @param num_outputs (int)
 * @return (int)
 */
int cml_onnx_run(CMLONNXModel* model, Tensor** inputs, int num_inputs, Tensor** outputs,
                 int num_outputs) {
    if (!model || !inputs || !outputs)
        return -1;

    CMLONNXGraph* g = &model->graph;

    TensorMap mapv = {0};
    TensorMap* map = &mapv;
    int rc         = 0;

    for (int i = 0; i < g->num_initializers; i++) {
        if (g->initializers[i].tensor &&
            !tensor_map_set(map, g->initializers[i].name, g->initializers[i].tensor)) {
            rc = -1;
            goto done;
        }
    }

    int input_idx = 0;
    for (int i = 0; i < g->num_inputs && input_idx < num_inputs; i++) {
        const char* iname = g->inputs[i].name;
        if (tensor_map_get(map, iname) != NULL)
            continue;
        if (!tensor_map_set(map, iname, inputs[input_idx])) {
            rc = -1;
            goto done;
        }
        input_idx++;
    }

    for (int i = 0; i < g->num_nodes; i++) {
        CMLONNXNode* node = &g->nodes[i];

        onnx_op_fn handler = find_op_handler(node->op_type);
        if (!handler) {
            LOG_ERROR("onnx_ops: unsupported op '%s' (node '%s')", node->op_type, node->name);
            rc = -2;
            goto done;
        }

        for (int j = 0; j < node->num_inputs; j++) {
            Tensor* t = inp(node, map, j);
            if (t && t->ndim > 8) {
                LOG_ERROR("onnx_ops: node '%s' input %d has rank %d (max 8)", node->name, j,
                          t->ndim);
                rc = -3;
                goto done;
            }
        }

        Tensor* result = handler(node, map);
        if (!result) {
            LOG_ERROR("onnx_ops: op '%s' (node '%s') returned NULL", node->op_type, node->name);
            rc = -3;
            goto done;
        }
        if (!tensor_map_own(map, result) ||
            (node->num_outputs > 0 && !tensor_map_set(map, node->outputs[0], result))) {
            rc = -1;
            goto done;
        }

        for (int j = 1; j < node->num_outputs; j++) {
            const char* oname = node->outputs[j];
            if (oname && oname[0] && !tensor_map_get(map, oname) &&
                onnx_name_consumed(g, i + 1, oname)) {
                LOG_ERROR("onnx_ops: op '%s' (node '%s') does not produce output %d ('%s')",
                          node->op_type, node->name, j, oname);
                rc = -2;
                goto done;
            }
        }
    }

    int copied = 0;
    for (int i = 0; i < g->num_outputs && i < num_outputs; i++) {
        Tensor* t  = tensor_map_get(map, g->outputs[i].name);
        outputs[i] = t;
        if (t && tensor_ensure_executed(t) == 0)
            copied++;
    }
    if (copied == 0 && num_outputs > 0) {
        LOG_ERROR("onnx_ops: no graph outputs were produced");
        rc = -4;
    }

done:
    onnx_free_intermediates(g, map->owned, (int)map->n_owned, inputs, num_inputs, outputs,
                            rc == 0 ? (num_outputs < g->num_outputs ? num_outputs : g->num_outputs)
                                    : 0);
    if (rc != 0)
        for (int i = 0; i < num_outputs; i++)
            outputs[i] = NULL;
    else
        onnx_ref_outputs(g, inputs, num_inputs, outputs,
                         num_outputs < g->num_outputs ? num_outputs : g->num_outputs);
    cml_free(map->owned);
    cml_free(map->entries);
    return rc;
}

/**
 * Return the (lazily built) array of supported op names and its length.
 * @param ops_out (const char***)
 * @param count_out (int*)
 * @return (int)
 */
int cml_onnx_list_supported_ops(const char*** ops_out, int* count_out) {
    if (!ops_out || !count_out)
        return -1;

    static const char* names[NUM_SUPPORTED_OPS];
    static bool initialised = false;

    if (!initialised) {
        for (int i = 0; i < NUM_SUPPORTED_OPS; i++) {
            names[i] = g_op_table[i].name;
        }
        initialised = true;
    }

    *ops_out   = names;
    *count_out = NUM_SUPPORTED_OPS;
    return 0;
}
