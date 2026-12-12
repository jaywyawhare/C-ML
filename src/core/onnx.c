#include "core/onnx.h"
#include "core/protobuf_mini.h"
#include "core/logging.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"

/**
 * Copy a protobuf string field into a fixed buffer, truncating and NUL-terminating.
 * @param dst (char*)
 * @param dst_size (size_t)
 * @param field (const PBField*)
 * @return (void)
 */
static void copy_pb_string(char* dst, size_t dst_size, const PBField* field) {
    size_t len      = 0;
    const char* src = pb_field_string(field, &len);
    if (!src || len == 0) {
        dst[0] = '\0';
        return;
    }
    if (len >= dst_size)
        len = dst_size - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/**
 * Heap-duplicate a protobuf string field as a C string; NULL when empty/absent.
 * @param field (const PBField*)
 * @return (char*)
 */
static char* dup_pb_string(const PBField* field) {
    size_t len      = 0;
    const char* src = pb_field_string(field, &len);
    if (!src || len == 0)
        return NULL;

    char* s = (char*)cml_malloc(len + 1);
    if (!s)
        return NULL;
    memcpy(s, src, len);
    s[len] = '\0';
    return s;
}

static const struct {
    int onnx;
    DType dtype;
} ONNX_DTYPES[] = {
    {1, DTYPE_FLOAT32},   {2, DTYPE_UINT8},    {3, DTYPE_INT8},    {4, DTYPE_UINT16},
    {5, DTYPE_INT16},     {6, DTYPE_INT32},    {7, DTYPE_INT64},   {9, DTYPE_BOOL},
    {10, DTYPE_FLOAT16},  {11, DTYPE_FLOAT64}, {12, DTYPE_UINT32}, {13, DTYPE_UINT64},
    {16, DTYPE_BFLOAT16},
};

#define ONNX_DTYPE_COUNT (sizeof(ONNX_DTYPES) / sizeof(ONNX_DTYPES[0]))

/**
 * Map an ONNX TensorProto.DataType enum to the CML DType; defaults to FLOAT32.
 * @param onnx_dtype (int)
 * @return (DType)
 */
static DType onnx_dtype_to_cml(int onnx_dtype) {
    for (size_t i = 0; i < ONNX_DTYPE_COUNT; i++)
        if (ONNX_DTYPES[i].onnx == onnx_dtype)
            return ONNX_DTYPES[i].dtype;
    return DTYPE_FLOAT32;
}

/**
 * Free what @p attr's value union owns and zero it, so another field can claim the union.
 * @param attr (CMLONNXAttribute*)
 * @return (void)
 */
static void clear_attr_value(CMLONNXAttribute* attr) {
    if (attr->type == CML_ONNX_ATTR_INTS)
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
            if (!pbv_push(pv, kind, bits))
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
        } else if (pv->kind == PBV_HALF_BITS &&
                   (dtype == DTYPE_FLOAT16 || dtype == DTYPE_BFLOAT16)) {
            ((uint16_t*)buf)[i] = (uint16_t)bits;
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
            copy_pb_string(init->name, sizeof(init->name), &f);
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

    if (external) {
        LOG_ERROR("ONNX: tensor '%s' uses external data, which is not supported", init->name);
        cml_free(vals.v);
        return -1;
    }
    if (ndim == 0) {
        ndim    = 1;
        dims[0] = 1;
    }

    DType dtype      = onnx_dtype_to_cml(onnx_dtype);
    TensorConfig cfg = {.dtype = dtype, .has_dtype = true};

    size_t numel, nbytes;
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
 * Parse an AttributeProto: scalar, string, tensor, floats and ints values.
 * @param rd (PBReader*)
 * @param attr (CMLONNXAttribute*)
 * @return (void)
 */
static void parse_attribute(PBReader* rd, CMLONNXAttribute* attr) {
    memset(attr, 0, sizeof(*attr));

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            copy_pb_string(attr->name, sizeof(attr->name), &f);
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
                size_t slen = f.value.bytes.length;
                if (slen >= sizeof(attr->value.s.data))
                    slen = sizeof(attr->value.s.data) - 1;
                memcpy(attr->value.s.data, f.value.bytes.data, slen);
                attr->value.s.data[slen] = '\0';
                attr->value.s.len        = slen;
                attr->type               = CML_ONNX_ATTR_STRING;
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
                }
            }
            break;

        case 7:
            if (f.wire_type == PB_WIRE_LEN || f.wire_type == PB_WIRE_FIXED32) {
                if (attr->type != CML_ONNX_ATTR_FLOATS)
                    clear_attr_value(attr);
                PBValues vals = {0};
                pbv_read(&vals, &f, PBV_FLOAT, PB_WIRE_FIXED32);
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
}

/**
 * Parse a NodeProto's inputs, outputs, name, op type and attributes; -1 past capacity.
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
                node->num_inputs++;
            } else {
                rc = -1;
            }
            break;

        case 2:
            if (node->num_outputs < CML_ONNX_MAX_OUTPUTS) {
                node->outputs[node->num_outputs] = dup_pb_string(&f);
                node->num_outputs++;
            } else {
                rc = -1;
            }
            break;

        case 3:
            copy_pb_string(node->name, sizeof(node->name), &f);
            break;

        case 4:
            copy_pb_string(node->op_type, sizeof(node->op_type), &f);
            break;

        case 5:
            if (f.wire_type == PB_WIRE_LEN && node->num_attrs < CML_ONNX_MAX_ATTRS) {
                PBReader sub = pb_reader_sub(&f);
                parse_attribute(&sub, &node->attrs[node->num_attrs]);
                node->num_attrs++;
            } else if (f.wire_type == PB_WIRE_LEN) {
                rc = -1;
            }
            break;
        }
    }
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
            info->dtype = onnx_dtype_to_cml((int)f.value.varint);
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
 * Parse a ValueInfoProto (graph input/output): name plus its tensor type/shape.
 * @param rd (PBReader*)
 * @param info (CMLONNXTensorInfo*)
 * @return (void)
 */
static void parse_value_info(PBReader* rd, CMLONNXTensorInfo* info) {
    memset(info, 0, sizeof(*info));
    info->dtype = DTYPE_FLOAT32;

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            copy_pb_string(info->name, sizeof(info->name), &f);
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
}

static int parse_graph(PBReader* rd, CMLONNXGraph* graph) {
    memset(graph, 0, sizeof(*graph));

    graph->nodes  = (CMLONNXNode*)cml_calloc(CML_ONNX_MAX_NODES, sizeof(CMLONNXNode));
    graph->inputs = (CMLONNXTensorInfo*)cml_calloc(CML_ONNX_MAX_INPUTS, sizeof(CMLONNXTensorInfo));
    graph->outputs =
        (CMLONNXTensorInfo*)cml_calloc(CML_ONNX_MAX_OUTPUTS, sizeof(CMLONNXTensorInfo));
    graph->initializers =
        (CMLONNXInitializer*)cml_calloc(CML_ONNX_MAX_NODES, sizeof(CMLONNXInitializer));

    if (!graph->nodes || !graph->inputs || !graph->outputs || !graph->initializers) {
        return -1;
    }

    PBField f;
    while (pb_read_field(rd, &f)) {
        switch (f.field_number) {
        case 1:
            if (f.wire_type == PB_WIRE_LEN) {
                if (graph->num_nodes >= CML_ONNX_MAX_NODES) {
                    LOG_ERROR("onnx: graph has more than %d nodes", CML_ONNX_MAX_NODES);
                    return -1;
                }
                PBReader sub = pb_reader_sub(&f);
                int node_rc  = parse_node(&sub, &graph->nodes[graph->num_nodes]);
                graph->num_nodes++;
                if (node_rc != 0) {
                    LOG_ERROR("onnx: node '%s' exceeds the input/output/attribute limits",
                              graph->nodes[graph->num_nodes - 1].name);
                    return -1;
                }
            }
            break;

        case 2:
            copy_pb_string(graph->name, sizeof(graph->name), &f);
            break;

        case 5:
            if (f.wire_type == PB_WIRE_LEN) {
                if (graph->num_initializers >= CML_ONNX_MAX_NODES) {
                    LOG_ERROR("onnx: graph has more than %d initializers", CML_ONNX_MAX_NODES);
                    return -1;
                }
                PBReader sub = pb_reader_sub(&f);
                if (parse_tensor_proto(&sub, &graph->initializers[graph->num_initializers]) != 0)
                    return -1;
                graph->num_initializers++;
            }
            break;

        case 11:
            if (f.wire_type == PB_WIRE_LEN && graph->num_inputs < CML_ONNX_MAX_INPUTS) {
                PBReader sub = pb_reader_sub(&f);
                parse_value_info(&sub, &graph->inputs[graph->num_inputs]);
                graph->num_inputs++;
            }
            break;

        case 12:
            if (f.wire_type == PB_WIRE_LEN && graph->num_outputs < CML_ONNX_MAX_OUTPUTS) {
                PBReader sub = pb_reader_sub(&f);
                parse_value_info(&sub, &graph->outputs[graph->num_outputs]);
                graph->num_outputs++;
            }
            break;
        }
    }

    return 0;
}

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
            copy_pb_string(model->producer_name, sizeof(model->producer_name), &f);
            break;

        case 4:
            copy_pb_string(model->domain, sizeof(model->domain), &f);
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

    if (reader.pos < reader.length || !saw_model_field) {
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

    FILE* fp = fopen(filepath, "rb");
    if (!fp) {
        LOG_ERROR("onnx: cannot open file '%s'", filepath);
        return NULL;
    }

    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    if (fsize <= 0) {
        LOG_ERROR("onnx: empty or unreadable file '%s'", filepath);
        fclose(fp);
        return NULL;
    }

    uint8_t* buf = (uint8_t*)cml_malloc((size_t)fsize);
    if (!buf) {
        fclose(fp);
        return NULL;
    }

    size_t n = fread(buf, 1, (size_t)fsize, fp);
    fclose(fp);

    if ((long)n != fsize) {
        LOG_ERROR("onnx: short read on '%s'", filepath);
        cml_free(buf);
        return NULL;
    }

    CMLONNXModel* model = cml_onnx_load_buffer(buf, (size_t)fsize);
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
            for (int j = 0; j < nd->num_attrs; j++)
                clear_attr_value(&nd->attrs[j]);
        }
        cml_free(g->nodes);
    }

    if (g->initializers) {
        for (int i = 0; i < g->num_initializers; i++) {
            if (g->initializers[i].tensor) {
                tensor_free(g->initializers[i].tensor);
            }
        }
        cml_free(g->initializers);
    }

    cml_free(g->inputs);
    cml_free(g->outputs);

    cml_free(model);
}
