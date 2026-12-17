#include "core/onnx.h"
#include "core/protobuf_mini.h"
#include "core/logging.h"
#include "core/serialization.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"

/**
 * Heap-duplicate a protobuf string field in full as a C string ("" when empty or not LEN);
 * NULL only when out of memory.
 * @param field (const PBField*)
 * @return (char*)
 */
static char* dup_pb_string(const PBField* field) {
    size_t len      = 0;
    const char* src = pb_field_string(field, &len);
    char* s         = (char*)cml_malloc(len + 1);
    if (!s)
        return NULL;
    if (src && len)
        memcpy(s, src, len);
    s[len] = '\0';
    return s;
}

/**
 * Replace the heap string at @p dst with a full copy of @p field; false when out of memory.
 * @param dst (char**)
 * @param field (const PBField*)
 * @return (bool)
 */
static bool set_pb_string(char** dst, const PBField* field) {
    char* s = dup_pb_string(field);
    if (!s)
        return false;
    cml_free(*dst);
    *dst = s;
    return true;
}

/**
 * Give an absent string field an empty heap string so callers never see NULL; false on OOM.
 * @param s (char**)
 * @return (bool)
 */
static bool ensure_str(char** s) {
    if (!*s)
        *s = (char*)cml_calloc(1, 1);
    return *s != NULL;
}

/**
 * Make room for element @p count of a growable array whose capacity is implicitly
 * max(16, next power of two >= count); new slots are zeroed. False on OOM or overflow.
 * @param arr (void**)
 * @param count (int)
 * @param elem (size_t)
 * @return (bool)
 */
static bool grow_slot(void** arr, int count, size_t elem) {
    if (count > 0 && (count < 16 || (count & (count - 1)) != 0))
        return true;
    if (count >= INT_MAX / 2)
        return false;
    size_t cap = count ? (size_t)count * 2 : 16;
    void* p    = cml_realloc(*arr, cap * elem);
    if (!p)
        return false;
    memset((char*)p + (size_t)count * elem, 0, (cap - (size_t)count) * elem);
    *arr = p;
    return true;
}

static const struct {
    int onnx;
    DType dtype;
} ONNX_DTYPES[] = {
    {1, DTYPE_FLOAT32},
    {2, DTYPE_UINT8},
    {3, DTYPE_INT8},
    {4, DTYPE_UINT16},
    {5, DTYPE_INT16},
    {6, DTYPE_INT32},
    {7, DTYPE_INT64},
    {9, DTYPE_BOOL},
    {10, DTYPE_FLOAT16},
    {11, DTYPE_FLOAT64},
    {12, DTYPE_UINT32},
    {13, DTYPE_UINT64},
    {14, DTYPE_COMPLEX64},
    {15, DTYPE_COMPLEX128},
    {16, DTYPE_BFLOAT16},
    {17, DTYPE_FLOAT8_E4M3},
    {18, DTYPE_FLOAT8_E4M3_FNUZ},
    {19, DTYPE_FLOAT8_E5M2},
    {20, DTYPE_FLOAT8_E5M2_FNUZ},
};

#define ONNX_DTYPE_COUNT (sizeof(ONNX_DTYPES) / sizeof(ONNX_DTYPES[0]))

/**
 * Map an ONNX TensorProto.DataType enum to the CML DType; false when CML has no equivalent.
 * @param onnx_dtype (int)
 * @param out (DType*)
 * @return (bool)
 */
static bool onnx_dtype_to_cml(int onnx_dtype, DType* out) {
    for (size_t i = 0; i < ONNX_DTYPE_COUNT; i++)
        if (ONNX_DTYPES[i].onnx == onnx_dtype) {
            *out = ONNX_DTYPES[i].dtype;
            return true;
        }
    return false;
}

/**
 * Free what @p attr's value union owns and zero it, so another field can claim the union.
 * @param attr (CMLONNXAttribute*)
 * @return (void)
 */
static void clear_attr_value(CMLONNXAttribute* attr) {
    if (attr->type == CML_ONNX_ATTR_STRING)
        cml_free(attr->value.s.data);
    else if (attr->type == CML_ONNX_ATTR_INTS)
        cml_free(attr->value.ints.data);
    else if (attr->type == CML_ONNX_ATTR_FLOATS)
        cml_free(attr->value.floats.data);
    else if (attr->type == CML_ONNX_ATTR_TENSOR && attr->value.tensor)
        tensor_free(attr->value.tensor);
    memset(&attr->value, 0, sizeof(attr->value));
}

/**
 * Append one TensorProto dim; false once the rank passes 8 or a dim overflows int.
 * @param dims (int*)
 * @param ndim (int*)
 * @param dim (uint64_t)
 * @return (bool)
 */
static bool append_dim(int* dims, int* ndim, uint64_t dim) {
    if (*ndim >= 8 || dim > INT_MAX)
        return false;
    dims[(*ndim)++] = (int)dim;
    return true;
}

typedef enum { PBV_NONE, PBV_FLOAT, PBV_INT, PBV_HALF_BITS } PBValueKind;

typedef struct {
    int64_t* v;
    size_t n, cap;
    PBValueKind kind;
} PBValues;

/**
 * Append one value (a double's bits for PBV_FLOAT), restarting when the kind changes.
 * @param pv (PBValues*)
 * @param kind (PBValueKind)
 * @param bits (int64_t)
 * @return (bool)
 */
static bool pbv_push(PBValues* pv, PBValueKind kind, int64_t bits) {
    if (pv->kind != kind) {
        pv->n    = 0;
        pv->kind = kind;
    }
    if (pv->n == pv->cap) {
        size_t cap     = pv->cap ? pv->cap * 2 : 16;
        int64_t* grown = (int64_t*)cml_realloc(pv->v, cap * sizeof(int64_t));
        if (!grown)
            return false;
        pv->v   = grown;
        pv->cap = cap;
    }
    pv->v[pv->n++] = bits;
    return true;
}

/**
 * Read a repeated numeric TensorProto field, packed or one element per field.
 * @param pv (PBValues*)
 * @param f (const PBField*)
 * @param kind (PBValueKind)
 * @param wire (int)
 * @return (bool)
 */
static bool pbv_read(PBValues* pv, const PBField* f, PBValueKind kind, int wire) {
    if (f->wire_type == PB_WIRE_LEN) {
        PBReader sub = pb_reader_sub(f);
        while (pb_reader_has_data(&sub)) {
            int64_t bits;
            if (wire == PB_WIRE_VARINT) {
                bits = (int64_t)pb_read_varint(&sub);
            } else {
                double d =
                    wire == PB_WIRE_FIXED32 ? (double)pb_read_float(&sub) : pb_read_double(&sub);
                memcpy(&bits, &d, sizeof(bits));
            }
            if (sub.error || !pbv_push(pv, kind, bits))
                return false;
        }
        return true;
    }
    if ((int)f->wire_type != wire)
        return true;
    int64_t bits = 0;
    if (wire == PB_WIRE_VARINT) {
        bits = (int64_t)f->value.varint;
    } else {
        double d;
        if (wire == PB_WIRE_FIXED32) {
            float fl;
            memcpy(&fl, &f->value.fixed32, sizeof(fl));
            d = fl;
        } else {
            memcpy(&d, &f->value.fixed64, sizeof(d));
        }
        memcpy(&bits, &d, sizeof(bits));
    }
    return pbv_push(pv, kind, bits);
}

/**
 * Write collected typed values into a dtype buffer of @p n elements.
 * @param pv (const PBValues*)
 * @param buf (void*)
 * @param n (size_t)
 * @param dtype (DType)
 * @return (void)
 */
static void pbv_store(const PBValues* pv, void* buf, size_t n, DType dtype) {
    for (size_t i = 0; i < n; i++) {
        int64_t bits = pv->v[i];
        if (pv->kind == PBV_FLOAT) {
            double d;
            memcpy(&d, &bits, sizeof(d));
            cml_store_f64(buf, i, dtype, d);
        } else if (pv->kind == PBV_HALF_BITS && cml_dtype_is_float(dtype) &&
                   cml_dtype_size(dtype) == 2) {
            ((uint16_t*)buf)[i] = (uint16_t)bits;
        } else if (pv->kind == PBV_HALF_BITS && cml_dtype_is_float(dtype) &&
                   cml_dtype_size(dtype) == 1) {
            ((uint8_t*)buf)[i] = (uint8_t)bits;
        } else if (cml_dtype_is_float(dtype)) {
            cml_store_f64(buf, i, dtype, (double)bits);
        } else {
            cml_store_i64(buf, i, dtype, bits);
        }
    }
}

/**
 * Parse a TensorProto into @p init; -1 when dims or payload are malformed or data is external.
 * @param rd (PBReader*)
 * @param init (CMLONNXInitializer*)
 * @return (int)
 */
static int parse_tensor_proto(PBReader* rd, CMLONNXInitializer* init) {
    memset(init, 0, sizeof(*init));

    int dims[8];
    int ndim                = 0;
    bool malformed          = false;
    bool external           = false;
    int onnx_dtype          = 1;
    const uint8_t* raw_data = NULL;
    size_t raw_len          = 0;
    PBValues vals           = {0};

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            if (f.wire_type == PB_WIRE_VARINT) {
                malformed |= !append_dim(dims, &ndim, f.value.varint);
            } else if (f.wire_type == PB_WIRE_LEN) {
                PBReader sub = pb_reader_sub(&f);
                while (pb_reader_has_data(&sub))
                    malformed |= !append_dim(dims, &ndim, pb_read_varint(&sub));
                malformed |= sub.error;
            }
            break;
        case 2:
            onnx_dtype = (int)f.value.varint;
            break;
        case 4:
            malformed |= !pbv_read(&vals, &f, PBV_FLOAT, PB_WIRE_FIXED32);
            break;
        case 5:
            malformed |= !pbv_read(&vals, &f, PBV_HALF_BITS, PB_WIRE_VARINT);
            break;
        case 7:
        case 11:
            malformed |= !pbv_read(&vals, &f, PBV_INT, PB_WIRE_VARINT);
            break;
        case 10:
            malformed |= !pbv_read(&vals, &f, PBV_FLOAT, PB_WIRE_FIXED64);
            break;
        case 8:
            malformed |= !set_pb_string(&init->name, &f);
            break;
        case 9:
            if (f.wire_type == PB_WIRE_LEN) {
                raw_data = f.value.bytes.data;
                raw_len  = f.value.bytes.length;
            }
            break;
        case 13:
            external = true;
            break;
        case 14:
            external |= f.wire_type == PB_WIRE_VARINT && f.value.varint == 1;
            break;
        }
    }

    malformed |= rd->error || !ensure_str(&init->name);
    if (external) {
        LOG_ERROR("ONNX: tensor '%s' uses external data, which is not supported",
                  init->name ? init->name : "");
        cml_free(vals.v);
        return -1;
    }
    if (ndim == 0) {
        ndim    = 1;
        dims[0] = 1;
    }

    DType dtype = DTYPE_FLOAT32;
    if (!onnx_dtype_to_cml(onnx_dtype, &dtype)) {
        LOG_ERROR("ONNX: tensor '%s' has unsupported data type %d", init->name ? init->name : "",
                  onnx_dtype);
        malformed = true;
    }
    TensorConfig cfg = {.dtype = dtype, .has_dtype = true};

    size_t numel = 0, nbytes = 0;
    malformed |= !tensor_numel_checked(dims, ndim, &numel) ||
                 !tensor_nbytes_checked(numel, dtype, &nbytes) ||
                 (raw_data && raw_len > 0 && raw_len != nbytes) ||
                 (!(raw_data && raw_len > 0) && vals.n > 0 && vals.n != numel);
    if (!malformed) {
        if (raw_data && raw_len > 0) {
            init->tensor = tensor_from_data(raw_data, dims, ndim, &cfg);
        } else if (vals.n > 0) {
            void* buf = cml_malloc(nbytes ? nbytes : 1);
            if (buf) {
                pbv_store(&vals, buf, numel, dtype);
                init->tensor = tensor_from_data(buf, dims, ndim, &cfg);
                cml_free(buf);
            }
        } else {
            init->tensor = tensor_zeros(dims, ndim, &cfg);
        }
    }
    cml_free(vals.v);
    return malformed ? -1 : 0;
}

/**
 * Parse an AttributeProto: scalar, string, tensor, floats and ints values; -1 when malformed
 * or out of memory.
 * @param rd (PBReader*)
 * @param attr (CMLONNXAttribute*)
 * @return (int)
 */
static int parse_attribute(PBReader* rd, CMLONNXAttribute* attr) {
    memset(attr, 0, sizeof(*attr));
    bool bad = false;

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            bad |= !set_pb_string(&attr->name, &f);
            break;

        case 2:
            if (f.wire_type == PB_WIRE_FIXED32) {
                clear_attr_value(attr);
                memcpy(&attr->value.f, &f.value.fixed32, sizeof(float));
                attr->type = CML_ONNX_ATTR_FLOAT;
            }
            break;

        case 3:
            if (f.wire_type == PB_WIRE_VARINT) {
                clear_attr_value(attr);
                attr->value.i = (int64_t)f.value.varint;
                attr->type    = CML_ONNX_ATTR_INT;
            }
            break;

        case 4:
            if (f.wire_type == PB_WIRE_LEN) {
                clear_attr_value(attr);
                attr->value.s.data = dup_pb_string(&f);
                attr->value.s.len  = f.value.bytes.length;
                attr->type         = CML_ONNX_ATTR_STRING;
                bad |= !attr->value.s.data;
            }
            break;

        case 5:
            if (f.wire_type == PB_WIRE_LEN) {
                clear_attr_value(attr);
                PBReader sub = pb_reader_sub(&f);
                CMLONNXInitializer t;
                if (parse_tensor_proto(&sub, &t) == 0 && t.tensor) {
                    attr->value.tensor = t.tensor;
                    attr->type         = CML_ONNX_ATTR_TENSOR;
                } else {
                    bad = true;
                    if (t.tensor)
                        tensor_free(t.tensor);
                }
                cml_free(t.name);
            }
            break;

        case 7:
            if (f.wire_type == PB_WIRE_LEN || f.wire_type == PB_WIRE_FIXED32) {
                if (attr->type != CML_ONNX_ATTR_FLOATS)
                    clear_attr_value(attr);
                PBValues vals = {0};
                bad |= !pbv_read(&vals, &f, PBV_FLOAT, PB_WIRE_FIXED32);
                int cur      = attr->value.floats.count;
                float* grown = (float*)cml_realloc(attr->value.floats.data,
                                                   sizeof(float) * (size_t)(cur + (int)vals.n + 1));
                if (grown) {
                    for (size_t k = 0; k < vals.n; k++) {
                        double d;
                        memcpy(&d, &vals.v[k], sizeof(d));
                        grown[cur + (int)k] = (float)d;
                    }
                    attr->value.floats.data  = grown;
                    attr->value.floats.count = cur + (int)vals.n;
                }
                cml_free(vals.v);
                attr->type = CML_ONNX_ATTR_FLOATS;
            }
            break;

        case 8:
            if (f.wire_type == PB_WIRE_LEN) {
                clear_attr_value(attr);
                PBReader sub     = pb_reader_sub(&f);
                PBReader counter = sub;
                int count        = 0;
                while (pb_reader_has_data(&counter)) {
                    pb_read_varint(&counter);
                    count++;
                }
                bad |= counter.error;
                attr->value.ints.data = (int64_t*)cml_malloc(sizeof(int64_t) * (size_t)count);
                if (attr->value.ints.data) {
                    for (int i = 0; i < count; i++) {
                        attr->value.ints.data[i] = (int64_t)pb_read_varint(&sub);
                    }
                    attr->value.ints.count = count;
                }
                attr->type = CML_ONNX_ATTR_INTS;
            } else if (f.wire_type == PB_WIRE_VARINT) {
                if (attr->type != CML_ONNX_ATTR_INTS)
                    clear_attr_value(attr);
                int cur      = attr->value.ints.count;
                int64_t* tmp = (int64_t*)cml_realloc(attr->value.ints.data,
                                                     sizeof(int64_t) * (size_t)(cur + 1));
                if (tmp) {
                    tmp[cur]               = (int64_t)f.value.varint;
                    attr->value.ints.data  = tmp;
                    attr->value.ints.count = cur + 1;
                }
                attr->type = CML_ONNX_ATTR_INTS;
            }
            break;
        }
    }
    bad |= rd->error || !ensure_str(&attr->name);
    return bad ? -1 : 0;
}

/**
 * Parse a NodeProto's inputs, outputs, name, op type and attributes; -1 past capacity,
 * on malformed input or out of memory.
 * @param rd (PBReader*)
 * @param node (CMLONNXNode*)
 * @return (int)
 */
static int parse_node(PBReader* rd, CMLONNXNode* node) {
    memset(node, 0, sizeof(*node));
    int rc = 0;

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            if (node->num_inputs < CML_ONNX_MAX_INPUTS) {
                node->inputs[node->num_inputs] = dup_pb_string(&f);
                if (!node->inputs[node->num_inputs++])
                    rc = -1;
            } else {
                rc = -1;
            }
            break;

        case 2:
            if (node->num_outputs < CML_ONNX_MAX_OUTPUTS) {
                node->outputs[node->num_outputs] = dup_pb_string(&f);
                if (!node->outputs[node->num_outputs++])
                    rc = -1;
            } else {
                rc = -1;
            }
            break;

        case 3:
            if (!set_pb_string(&node->name, &f))
                rc = -1;
            break;

        case 4:
            if (!set_pb_string(&node->op_type, &f))
                rc = -1;
            break;

        case 5:
            if (f.wire_type == PB_WIRE_LEN && node->num_attrs < CML_ONNX_MAX_ATTRS) {
                PBReader sub = pb_reader_sub(&f);
                if (parse_attribute(&sub, &node->attrs[node->num_attrs++]) != 0)
                    rc = -1;
            } else if (f.wire_type == PB_WIRE_LEN) {
                rc = -1;
            }
            break;
        }
    }
    if (rd->error || !ensure_str(&node->name) || !ensure_str(&node->op_type))
        rc = -1;
    return rc;
}

/**
 * ONNX TensorProto.DataType for @p dtype, or 0 when ONNX has no equivalent.
 * @param dtype (DType)
 * @return (int)
 */
int cml_onnx_elem_type(DType dtype) {
    for (size_t i = 0; i < ONNX_DTYPE_COUNT; i++)
        if (ONNX_DTYPES[i].dtype == dtype)
            return ONNX_DTYPES[i].onnx;
    return 0;
}

/**
 * Read a TensorShapeProto.Dimension's dim_value into @p dim_out (-1 when symbolic).
 * @param rd (PBReader*)
 * @param dim_out (int*)
 * @return (void)
 */
static void parse_tensor_shape_dim(PBReader* rd, int* dim_out) {
    *dim_out = -1;
    PBField f;
    while (pb_read_field(rd, &f)) {
        if (f.field_number == 1) {
            *dim_out = (int)f.value.varint;
        }
    }
}

/**
 * Collect each TensorShapeProto dimension into @p info (capped at 8 dims).
 * @param rd (PBReader*)
 * @param info (CMLONNXTensorInfo*)
 * @return (void)
 */
static void parse_tensor_shape(PBReader* rd, CMLONNXTensorInfo* info) {
    PBField f;
    while (pb_read_field(rd, &f)) {
        if (f.field_number == 1 && f.wire_type == PB_WIRE_LEN) {
            PBReader sub = pb_reader_sub(&f);
            if (info->ndim < 8) {
                parse_tensor_shape_dim(&sub, &info->shape[info->ndim]);
                info->ndim++;
            }
        }
    }
}

/**
 * Parse a TypeProto.Tensor: element dtype and nested shape into @p info.
 * @param rd (PBReader*)
 * @param info (CMLONNXTensorInfo*)
 * @return (void)
 */
static void parse_tensor_type(PBReader* rd, CMLONNXTensorInfo* info) {
    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            if (!onnx_dtype_to_cml((int)f.value.varint, &info->dtype))
                info->dtype = DTYPE_FLOAT32;
            break;
        case 2:
            if (f.wire_type == PB_WIRE_LEN) {
                PBReader sub = pb_reader_sub(&f);
                parse_tensor_shape(&sub, info);
            }
            break;
        default:
            break;
        }
    }
}

/**
 * Descend a TypeProto into its tensor_type branch (the only kind handled).
 * @param rd (PBReader*)
 * @param info (CMLONNXTensorInfo*)
 * @return (void)
 */
static void parse_type_proto(PBReader* rd, CMLONNXTensorInfo* info) {
    PBField f;
    while (pb_read_field(rd, &f)) {
        if (f.field_number == 1 && f.wire_type == PB_WIRE_LEN) {
            PBReader sub = pb_reader_sub(&f);
            parse_tensor_type(&sub, info);
        }
    }
}

/**
 * Parse a ValueInfoProto (graph input/output): name plus its tensor type/shape; -1 on OOM.
 * @param rd (PBReader*)
 * @param info (CMLONNXTensorInfo*)
 * @return (int)
 */
static int parse_value_info(PBReader* rd, CMLONNXTensorInfo* info) {
    memset(info, 0, sizeof(*info));
    info->dtype = DTYPE_FLOAT32;
    bool bad    = false;

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            bad |= !set_pb_string(&info->name, &f);
            break;
        case 2:
            if (f.wire_type == PB_WIRE_LEN) {
                PBReader sub = pb_reader_sub(&f);
                parse_type_proto(&sub, info);
            }
            break;
        default:
            break;
        }
    }
    bad |= rd->error || !ensure_str(&info->name);
    return bad ? -1 : 0;
}

/**
 * Parse a GraphProto into growable node, initializer and value-info arrays; -1 on error.
 * @param rd (PBReader*)
 * @param graph (CMLONNXGraph*)
 * @return (int)
 */
static int parse_graph(PBReader* rd, CMLONNXGraph* graph) {
    memset(graph, 0, sizeof(*graph));

    PBField f;
    while (pb_read_field(rd, &f)) {
        if (f.wire_type != PB_WIRE_LEN)
            continue;
        PBReader sub = pb_reader_sub(&f);
        switch (f.field_number) {
        case 1:
            if (!grow_slot((void**)&graph->nodes, graph->num_nodes, sizeof(CMLONNXNode)))
                return -1;
            if (parse_node(&sub, &graph->nodes[graph->num_nodes++]) != 0) {
                LOG_ERROR("onnx: node '%s' is malformed or exceeds the input/output/attribute "
                          "limits",
                          graph->nodes[graph->num_nodes - 1].name
                              ? graph->nodes[graph->num_nodes - 1].name
                              : "");
                return -1;
            }
            break;

        case 2:
            if (!set_pb_string(&graph->name, &f))
                return -1;
            break;

        case 5:
            if (!grow_slot((void**)&graph->initializers, graph->num_initializers,
                           sizeof(CMLONNXInitializer)) ||
                parse_tensor_proto(&sub, &graph->initializers[graph->num_initializers++]) != 0)
                return -1;
            break;

        case 11:
            if (!grow_slot((void**)&graph->inputs, graph->num_inputs, sizeof(CMLONNXTensorInfo)) ||
                parse_value_info(&sub, &graph->inputs[graph->num_inputs++]) != 0)
                return -1;
            break;

        case 12:
            if (!grow_slot((void**)&graph->outputs, graph->num_outputs,
                           sizeof(CMLONNXTensorInfo)) ||
                parse_value_info(&sub, &graph->outputs[graph->num_outputs++]) != 0)
                return -1;
            break;
        }
    }

    return rd->error || !ensure_str(&graph->name) ? -1 : 0;
}

/**
 * Highest opset version declared by an OperatorSetIdProto.
 * @param rd (PBReader*)
 * @return (int64_t)
 */
static int64_t parse_opset(PBReader* rd) {
    int64_t version = 0;
    PBField f;
    while (pb_read_field(rd, &f)) {
        if (f.field_number == 2) {
            version = (int64_t)f.value.varint;
        }
    }
    return version;
}

CMLONNXModel* cml_onnx_load_buffer(const uint8_t* data, size_t length) {
    if (!data || length == 0) {
        LOG_ERROR("onnx: NULL or empty buffer");
        return NULL;
    }

    CMLONNXModel* model = (CMLONNXModel*)cml_calloc(1, sizeof(CMLONNXModel));
    if (!model)
        return NULL;

    PBReader reader;
    pb_reader_init(&reader, data, length);

    int saw_model_field = 0;

    PBField f;
    while (pb_read_field(&reader, &f)) {
        switch (f.field_number) {
        case 1:
            model->ir_version = (int64_t)f.value.varint;
            saw_model_field   = 1;
            break;

        case 2:
            if (!set_pb_string(&model->producer_name, &f)) {
                cml_onnx_free(model);
                return NULL;
            }
            break;

        case 4:
            if (!set_pb_string(&model->domain, &f)) {
                cml_onnx_free(model);
                return NULL;
            }
            break;

        case 7:
            if (f.wire_type == PB_WIRE_LEN) {
                PBReader sub = pb_reader_sub(&f);
                if (parse_graph(&sub, &model->graph) != 0) {
                    LOG_ERROR("onnx: failed to parse graph");
                    cml_onnx_free(model);
                    return NULL;
                }
                saw_model_field = 1;
            }
            break;

        case 8:
            if (f.wire_type == PB_WIRE_LEN) {
                PBReader sub = pb_reader_sub(&f);
                int64_t v    = parse_opset(&sub);
                if (v > model->opset_version) {
                    model->opset_version = v;
                }
                saw_model_field = 1;
            }
            break;
        }
    }

    if (reader.error || reader.pos < reader.length || !saw_model_field ||
        !ensure_str(&model->producer_name) || !ensure_str(&model->domain) ||
        !ensure_str(&model->graph.name)) {
        LOG_ERROR("onnx: buffer is not a ModelProto (parsed %zu of %zu bytes)", reader.pos,
                  reader.length);
        cml_onnx_free(model);
        return NULL;
    }

    LOG_INFO("onnx: loaded model ir=%lld opset=%lld producer=%s nodes=%d inits=%d",
             (long long)model->ir_version, (long long)model->opset_version, model->producer_name,
             model->graph.num_nodes, model->graph.num_initializers);

    return model;
}

/**
 * Read an .onnx file fully into memory and parse it; NULL on any I/O or parse error.
 * @param filepath (const char*)
 * @return (CMLONNXModel*)
 */
CMLONNXModel* cml_onnx_load(const char* filepath) {
    if (!filepath)
        return NULL;

    size_t fsize = 0;
    uint8_t* buf = cml_read_file(filepath, SIZE_MAX, &fsize);
    if (!buf || fsize == 0) {
        LOG_ERROR("onnx: cannot read file '%s'", filepath);
        cml_free(buf);
        return NULL;
    }

    CMLONNXModel* model = cml_onnx_load_buffer(buf, fsize);
    cml_free(buf);
    return model;
}

/**
 * Free a model and everything it owns: node strings, attribute/initializer tensors.
 * @param model (CMLONNXModel*)
 * @return (void)
 */
void cml_onnx_free(CMLONNXModel* model) {
    if (!model)
        return;

    CMLONNXGraph* g = &model->graph;

    if (g->nodes) {
        for (int i = 0; i < g->num_nodes; i++) {
            CMLONNXNode* nd = &g->nodes[i];
            for (int j = 0; j < nd->num_inputs; j++) {
                cml_free(nd->inputs[j]);
            }
            for (int j = 0; j < nd->num_outputs; j++) {
                cml_free(nd->outputs[j]);
            }
            for (int j = 0; j < nd->num_attrs; j++) {
                clear_attr_value(&nd->attrs[j]);
                cml_free(nd->attrs[j].name);
            }
            cml_free(nd->name);
            cml_free(nd->op_type);
        }
        cml_free(g->nodes);
    }

    if (g->initializers) {
        for (int i = 0; i < g->num_initializers; i++) {
            if (g->initializers[i].tensor) {
                tensor_free(g->initializers[i].tensor);
            }
            cml_free(g->initializers[i].name);
        }
        cml_free(g->initializers);
    }

    for (int i = 0; g->inputs && i < g->num_inputs; i++)
        cml_free(g->inputs[i].name);
    for (int i = 0; g->outputs && i < g->num_outputs; i++)
        cml_free(g->outputs[i].name);
    cml_free(g->inputs);
    cml_free(g->outputs);
    cml_free(g->name);
    cml_free(model->producer_name);
    cml_free(model->domain);

    cml_free(model);
}
