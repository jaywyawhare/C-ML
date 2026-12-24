#include "core/safetensors.h"
#include "core/serialization.h"
#include "core/logging.h"
#include "core/json.h"
#include "core/name_index.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

typedef struct SafeTensorInfo {
    char* name;
    char* dtype_str;
    int ndim;
    int shape[8];
    size_t data_start;
    size_t data_end;
} SafeTensorInfo;

struct SafeTensorsContext {
    FILE* file;
    char* filepath;
    bool is_write;
    bool flushed;
    int num_tensors;
    SafeTensorInfo* tensors;
    uint64_t header_size;
    int write_count;
    uint8_t* write_data;
    size_t write_data_size;
    size_t write_data_cap;
    int tensors_cap;
    CMLNameIndex index;
};

/**
 * Map an internal DType to its safetensors type string (e.g. "F32", "BF16"); NULL if none.
 * @param dtype (DType)
 * @return (const char*)
 */
static const char* dtype_to_safetensor_str(DType dtype) {
    switch (dtype) {
    case DTYPE_FLOAT32:
        return "F32";
    case DTYPE_FLOAT64:
        return "F64";
    case DTYPE_FLOAT16:
        return "F16";
    case DTYPE_BFLOAT16:
        return "BF16";
    case DTYPE_INT8:
        return "I8";
    case DTYPE_UINT8:
        return "U8";
    case DTYPE_INT16:
        return "I16";
    case DTYPE_UINT16:
        return "U16";
    case DTYPE_INT32:
        return "I32";
    case DTYPE_INT64:
        return "I64";
    case DTYPE_UINT32:
        return "U32";
    case DTYPE_UINT64:
        return "U64";
    case DTYPE_BOOL:
        return "BOOL";
    case DTYPE_FLOAT8_E4M3:
        return "F8_E4M3";
    case DTYPE_FLOAT8_E5M2:
        return "F8_E5M2";
    case DTYPE_FLOAT8_E4M3_FNUZ:
        return "F8_E4M3FNUZ";
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return "F8_E5M2FNUZ";
    default:
        return NULL;
    }
}

/**
 * Map a safetensors type string to a DType; false for a missing or unknown string.
 * @param str (const char*)
 * @param out (DType*)
 * @return (bool)
 */
static bool safetensor_str_to_dtype(const char* str, DType* out) {
    static const DType all[] = {DTYPE_FLOAT32,
                                DTYPE_FLOAT64,
                                DTYPE_FLOAT16,
                                DTYPE_BFLOAT16,
                                DTYPE_INT8,
                                DTYPE_UINT8,
                                DTYPE_INT16,
                                DTYPE_UINT16,
                                DTYPE_INT32,
                                DTYPE_INT64,
                                DTYPE_UINT32,
                                DTYPE_UINT64,
                                DTYPE_BOOL,
                                DTYPE_FLOAT8_E4M3,
                                DTYPE_FLOAT8_E5M2,
                                DTYPE_FLOAT8_E4M3_FNUZ,
                                DTYPE_FLOAT8_E5M2_FNUZ};
    for (size_t i = 0; str && i < sizeof(all) / sizeof(all[0]); i++) {
        if (strcmp(str, dtype_to_safetensor_str(all[i])) == 0) {
            *out = all[i];
            return true;
        }
    }
    return false;
}

/**
 * Name of the i-th tensor record, or NULL.
 * @param ctx (const void*) - SafeTensorsContext
 * @param i (int)
 * @return (const char*)
 */
static const char* tensor_name_at(const void* ctx, int i) {
    return ((const SafeTensorsContext*)ctx)->tensors[i].name;
}

/**
 * Index of the tensor called `name` in an opened-for-read file, or -1 if absent.
 * @param ctx (SafeTensorsContext*)
 * @param name (const char*)
 * @return (int)
 */
static int find_tensor(SafeTensorsContext* ctx, const char* name) {
    return cml_name_index_find(&ctx->index, tensor_name_at, ctx, ctx->num_tensors, name);
}

/**
 * Fill info from one header entry; false on an unknown dtype or invalid shape or offsets.
 * @param entry (const CMLJsonValue*)
 * @param name (const char*)
 * @param info (SafeTensorInfo*)
 * @return (bool)
 */
static bool parse_tensor_info(const CMLJsonValue* entry, const char* name, SafeTensorInfo* info) {
    const CMLJsonValue* shape   = cml_json_get(entry, "shape");
    const CMLJsonValue* offsets = cml_json_get(entry, "data_offsets");
    const char* dtype_str       = cml_json_string(cml_json_get(entry, "dtype"));
    DType dtype;
    int64_t start, end;
    if (!safetensor_str_to_dtype(dtype_str, &dtype)) {
        LOG_ERROR("safetensors_open_read: '%s' has unsupported dtype '%s'", name,
                  dtype_str ? dtype_str : "(none)");
        return false;
    }
    if (!shape || shape->type != CML_JSON_ARRAY || shape->count > 8 || !offsets ||
        offsets->type != CML_JSON_ARRAY || offsets->count != 2 ||
        !cml_json_int64(cml_json_at(offsets, 0), &start) ||
        !cml_json_int64(cml_json_at(offsets, 1), &end) || start < 0 || end < start)
        return false;
    for (size_t d = 0; d < shape->count; d++) {
        int64_t dim;
        if (!cml_json_int64(cml_json_at(shape, d), &dim) || dim < 0 || dim > INT_MAX)
            return false;
        info->shape[d] = (int)dim;
    }
    info->ndim       = (int)shape->count;
    info->data_start = (size_t)start;
    info->data_end   = (size_t)end;
    info->name       = cml_strdup(name);
    info->dtype_str  = cml_strdup(dtype_str);
    return info->name && info->dtype_str;
}

/**
 * Open a safetensors file and parse its header, skipping __metadata__; NULL on error.
 * @param filepath (const char*)
 * @return (SafeTensorsContext*)
 */
SafeTensorsContext* safetensors_open_read(const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        LOG_ERROR("safetensors_open_read: cannot open %s", filepath);
        return NULL;
    }

    uint64_t header_size;
    if (fread(&header_size, 8, 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    if (header_size > 100 * 1024 * 1024 || !cml_stream_has_bytes(f, header_size)) {
        LOG_ERROR("safetensors_open_read: invalid header size in %s", filepath);
        fclose(f);
        return NULL;
    }

    char* header = cml_malloc(header_size + 1);
    if (!header) {
        fclose(f);
        return NULL;
    }
    if (fread(header, 1, header_size, f) != header_size) {
        cml_free(header);
        fclose(f);
        return NULL;
    }
    header[header_size] = '\0';

    SafeTensorsContext* ctx = cml_calloc(1, sizeof(SafeTensorsContext));
    if (!ctx) {
        cml_free(header);
        fclose(f);
        return NULL;
    }
    ctx->file        = f;
    ctx->filepath    = cml_strdup(filepath);
    ctx->is_write    = false;
    ctx->header_size = header_size;

    char err[128];
    CMLJsonValue* root = cml_json_parse(header, header_size, err, sizeof(err));
    cml_free(header);
    if (!root || root->type != CML_JSON_OBJECT) {
        LOG_ERROR("safetensors_open_read: header of %s is not a JSON object (%s)", filepath,
                  root ? "wrong type" : err);
        goto malformed;
    }
    ctx->tensors = cml_calloc(root->count + 1, sizeof(SafeTensorInfo));
    if (!ctx->tensors || root->count > INT_MAX)
        goto malformed;
    for (size_t m = 0; m < root->count; m++) {
        const char* name = cml_json_key_at(root, m);
        if (strcmp(name, "__metadata__") == 0)
            continue;
        if (strlen(name) != root->key_lengths[m] || find_tensor(ctx, name) >= 0 ||
            !parse_tensor_info(&root->items[m], name, &ctx->tensors[ctx->num_tensors++]))
            goto malformed;
        cml_name_index_sync(&ctx->index, tensor_name_at, ctx, ctx->num_tensors);
    }
    cml_json_free(root);
    return ctx;

malformed:
    LOG_ERROR("safetensors_open_read: malformed header in %s", filepath);
    cml_json_free(root);
    safetensors_close(ctx);
    return NULL;
}

/**
 * Create a write context that buffers tensor data in memory until close.
 * @param filepath (const char*)
 * @return (SafeTensorsContext*)
 */
SafeTensorsContext* safetensors_open_write(const char* filepath) {
    SafeTensorsContext* ctx = cml_calloc(1, sizeof(SafeTensorsContext));
    if (!ctx)
        return NULL;
    ctx->filepath       = cml_strdup(filepath);
    ctx->is_write       = true;
    ctx->write_data_cap = 4096;
    ctx->write_data     = cml_malloc(ctx->write_data_cap);
    if (!ctx->write_data) {
        safetensors_close(ctx);
        return NULL;
    }
    return ctx;
}

/**
 * Write a write context's JSON header and buffered tensor data to disk once.
 * @param ctx (SafeTensorsContext*)
 * @return (int)
 */
static int safetensors_flush(SafeTensorsContext* ctx) {
    if (!ctx->is_write || !ctx->filepath || ctx->write_count <= 0 || ctx->flushed)
        return 0;
    ctx->flushed    = true;
    size_t json_cap = 4096;
    char* json      = cml_malloc(json_cap);
    if (!json)
        return -1;
    size_t pos  = 0;
    bool ok     = true;
    json[pos++] = '{';

    for (int i = 0; ok && i < ctx->write_count; i++) {
        SafeTensorInfo* info = &ctx->tensors[i];
        size_t need = strlen(info->name) + strlen(info->dtype_str) + 96 + (size_t)info->ndim * 12;
        while (ok && pos + need > json_cap) {
            char* grown = cml_realloc(json, json_cap * 2);
            ok          = grown != NULL;
            if (ok) {
                json = grown;
                json_cap *= 2;
            }
        }
        if (!ok)
            break;
        if (i > 0)
            json[pos++] = ',';
        pos += snprintf(json + pos, json_cap - pos, "\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                        info->name, info->dtype_str);
        for (int d = 0; d < info->ndim; d++) {
            if (d > 0)
                json[pos++] = ',';
            pos += snprintf(json + pos, json_cap - pos, "%d", info->shape[d]);
        }
        pos += snprintf(json + pos, json_cap - pos, "],\"data_offsets\":[%zu,%zu]}",
                        info->data_start, info->data_end);
    }
    json[pos++] = '}';

    int rc  = -1;
    FILE* f = ok ? cml_atomic_open(ctx->filepath) : NULL;
    if (f) {
        uint64_t header_size = pos;
        ok = fwrite(&header_size, 8, 1, f) == 1 && fwrite(json, 1, pos, f) == pos &&
             fwrite(ctx->write_data, 1, ctx->write_data_size, f) == ctx->write_data_size;
        rc = cml_atomic_commit(f, ctx->filepath, ok);
    }
    cml_free(json);
    return rc;
}

/**
 * Close the context and free it, first writing out the file if it was opened for writing.
 * @param ctx (SafeTensorsContext*)
 * @return (void)
 */
void safetensors_close(SafeTensorsContext* ctx) {
    if (!ctx)
        return;

    safetensors_flush(ctx);

    if (ctx->file)
        fclose(ctx->file);
    if (ctx->tensors) {
        int count = ctx->is_write ? ctx->write_count : ctx->num_tensors;
        for (int i = 0; i < count; i++) {
            cml_free(ctx->tensors[i].name);
            cml_free(ctx->tensors[i].dtype_str);
        }
        cml_free(ctx->tensors);
    }
    cml_name_index_reset(&ctx->index);
    cml_free(ctx->filepath);
    cml_free(ctx->write_data);
    cml_free(ctx);
}

/**
 * Number of tensors in an opened-for-read file.
 * @param ctx (SafeTensorsContext*)
 * @return (int)
 */
int safetensors_get_num_tensors(SafeTensorsContext* ctx) { return ctx ? ctx->num_tensors : 0; }

/**
 * Name of the tensor at the given index, or NULL if out of range.
 * @param ctx (SafeTensorsContext*)
 * @param index (int)
 * @return (const char*)
 */
const char* safetensors_get_tensor_name(SafeTensorsContext* ctx, int index) {
    if (!ctx || index < 0 || index >= ctx->num_tensors)
        return NULL;
    return ctx->tensors[index].name;
}

/**
 * Read a named tensor's raw bytes from the file into a new Tensor; NULL if absent.
 * @param ctx (SafeTensorsContext*)
 * @param name (const char*)
 * @return (Tensor*)
 */
Tensor* safetensors_read_tensor(SafeTensorsContext* ctx, const char* name) {
    if (!ctx || !name || ctx->is_write)
        return NULL;

    int idx = find_tensor(ctx, name);
    if (idx < 0)
        return NULL;

    SafeTensorInfo* info = &ctx->tensors[idx];
    DType dtype;
    if (!safetensor_str_to_dtype(info->dtype_str, &dtype))
        return NULL;
    size_t data_size = info->data_end - info->data_start;

    TensorConfig config = {
        .dtype = dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(info->shape, info->ndim, &config);
    if (!t)
        return NULL;
    tensor_ensure_executed(t);

    size_t nbytes = 0;
    if (!t->data || !tensor_nbytes_checked(t->numel, t->dtype, &nbytes) || data_size != nbytes ||
        info->data_end > (size_t)LONG_MAX - 8 - ctx->header_size) {
        LOG_ERROR("safetensors_read_tensor: '%s' data_offsets span %zu bytes, shape needs %zu",
                  name, data_size, nbytes);
        tensor_free(t);
        return NULL;
    }

    long data_offset = 8 + (long)ctx->header_size + (long)info->data_start;
    if (fseek(ctx->file, data_offset, SEEK_SET) != 0 ||
        fread(t->data, 1, data_size, ctx->file) != data_size) {
        tensor_free(t);
        return NULL;
    }
    return t;
}

/**
 * Append a tensor to the write buffer, recording its header metadata; -1 on error.
 * @param ctx (SafeTensorsContext*)
 * @param name (const char*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int safetensors_write_tensor(SafeTensorsContext* ctx, const char* name, Tensor* tensor) {
    if (!ctx || !name || !tensor || !ctx->is_write)
        return -1;
    if (tensor->ndim > 8)
        return -1;
    if (ctx->write_count >= ctx->tensors_cap) {
        int cap               = ctx->tensors_cap ? ctx->tensors_cap * 2 : 64;
        SafeTensorInfo* grown = cml_realloc(ctx->tensors, (size_t)cap * sizeof(SafeTensorInfo));
        if (!grown)
            return -1;
        ctx->tensors     = grown;
        ctx->tensors_cap = cap;
    }

    const char* dtype_str = dtype_to_safetensor_str(tensor->dtype);
    if (!dtype_str) {
        LOG_ERROR("safetensors_write_tensor: '%s' has dtype %d with no safetensors encoding", name,
                  (int)tensor->dtype);
        return -1;
    }

    for (const char* c = name; *c; c++) {
        if (*c == '"' || *c == '\\' || (unsigned char)*c < 0x20) {
            LOG_ERROR("safetensors_write_tensor: name '%s' needs JSON escaping", name);
            return -1;
        }
    }

    Tensor* src = tensor_dense(tensor);
    if (!src)
        return -1;
    char* name_copy  = NULL;
    char* dtype_copy = NULL;
    size_t data_size = tensor->numel * cml_dtype_size(tensor->dtype);
    if (!src->data || !device_is_host(src->device))
        goto fail;

    while (ctx->write_data_size + data_size > ctx->write_data_cap) {
        uint8_t* grown = cml_realloc(ctx->write_data, ctx->write_data_cap * 2);
        if (!grown)
            goto fail;
        ctx->write_data = grown;
        ctx->write_data_cap *= 2;
    }

    name_copy  = cml_strdup(name);
    dtype_copy = cml_strdup(dtype_str);
    if (!name_copy || !dtype_copy)
        goto fail;

    SafeTensorInfo* info = &ctx->tensors[ctx->write_count];
    info->name           = name_copy;
    info->dtype_str      = dtype_copy;
    info->ndim           = tensor->ndim;
    for (int d = 0; d < tensor->ndim; d++)
        info->shape[d] = tensor->shape[d];
    info->data_start = ctx->write_data_size;
    info->data_end   = ctx->write_data_size + data_size;

    memcpy(ctx->write_data + ctx->write_data_size, src->data, data_size);
    ctx->write_data_size += data_size;
    ctx->write_count++;
    if (src != tensor)
        tensor_free(src);
    return 0;

fail:
    cml_free(name_copy);
    cml_free(dtype_copy);
    if (src != tensor)
        tensor_free(src);
    return -1;
}

/**
 * Save a module's parameters and buffers to a safetensors file; 0 on success, -1 on error.
 * @param module (Module*)
 * @param filepath (const char*)
 * @return (int)
 */
int module_save_safetensors(Module* module, const char* filepath) {
    if (!module || !filepath)
        return -1;

    NamedParameter* named_params = NULL;
    int num_params               = 0;
    if (module_named_parameters(module, &named_params, &num_params) != 0)
        return -1;

    SafeTensorsContext* ctx = safetensors_open_write(filepath);
    if (!ctx) {
        module_named_parameters_free(named_params, num_params);
        return -1;
    }

    int rc = 0;
    for (int i = 0; i < num_params; i++) {
        if (named_params[i].parameter && named_params[i].parameter->tensor &&
            safetensors_write_tensor(ctx, named_params[i].name,
                                     named_params[i].parameter->tensor) != 0)
            rc = -1;
    }

    NamedBuffer* buffers = NULL;
    int num_buffers      = 0;
    if (module_named_buffers(module, &buffers, &num_buffers) == 0) {
        char key[320];
        for (int i = 0; i < num_buffers; i++) {
            if (!buffers[i].tensor)
                continue;
            snprintf(key, sizeof(key), "buffers.%s", buffers[i].name);
            if (safetensors_write_tensor(ctx, key, buffers[i].tensor) != 0)
                rc = -1;
        }
        module_named_buffers_free(buffers, num_buffers);
    } else {
        rc = -1;
    }

    if (rc == 0 && safetensors_flush(ctx) != 0)
        rc = -1;
    if (rc != 0)
        ctx->flushed = true;
    safetensors_close(ctx);
    module_named_parameters_free(named_params, num_params);
    return rc;
}

/**
 * Load the file tensor `key` into `target`, marking it used; -1 if it is absent or mismatched.
 * @param ctx (SafeTensorsContext*)
 * @param key (const char*)
 * @param target (Tensor*)
 * @param used (bool*)
 * @return (int)
 */
static int load_key(SafeTensorsContext* ctx, const char* key, Tensor* target, bool* used) {
    int idx = find_tensor(ctx, key);
    if (idx < 0) {
        LOG_ERROR("module_load_safetensors: missing key '%s'", key);
        return -1;
    }
    used[idx]      = true;
    Tensor* loaded = safetensors_read_tensor(ctx, key);
    if (!loaded) {
        LOG_ERROR("module_load_safetensors: cannot read key '%s'", key);
        return -1;
    }
    int rc = tensor_load_checked(target, loaded, key);
    tensor_free(loaded);
    return rc;
}

/**
 * Load parameters and any saved buffers from a safetensors file; -1 on a missing or bad parameter.
 * @param module (Module*)
 * @param filepath (const char*)
 * @return (int)
 */
int module_load_safetensors(Module* module, const char* filepath) {
    if (!module || !filepath)
        return -1;

    SafeTensorsContext* ctx = safetensors_open_read(filepath);
    if (!ctx)
        return -1;

    NamedParameter* named_params = NULL;
    int num_params               = 0;
    if (module_named_parameters(module, &named_params, &num_params) != 0) {
        safetensors_close(ctx);
        return -1;
    }

    bool* used = cml_calloc((size_t)ctx->num_tensors + 1, sizeof(bool));
    if (!used) {
        module_named_parameters_free(named_params, num_params);
        safetensors_close(ctx);
        return -1;
    }

    int rc = 0;
    for (int i = 0; i < num_params; i++) {
        if (named_params[i].parameter && named_params[i].parameter->tensor &&
            load_key(ctx, named_params[i].name, named_params[i].parameter->tensor, used) != 0)
            rc = -1;
    }

    NamedBuffer* buffers = NULL;
    int num_buffers      = 0;
    if (module_named_buffers(module, &buffers, &num_buffers) == 0) {
        char key[320];
        for (int i = 0; i < num_buffers; i++) {
            if (!buffers[i].tensor)
                continue;
            snprintf(key, sizeof(key), "buffers.%s", buffers[i].name);
            if (find_tensor(ctx, key) >= 0 && load_key(ctx, key, buffers[i].tensor, used) != 0)
                rc = -1;
        }
        module_named_buffers_free(buffers, num_buffers);
    }

    for (int i = 0; i < ctx->num_tensors; i++)
        if (!used[i])
            LOG_WARNING("module_load_safetensors: unexpected key '%s' in %s", ctx->tensors[i].name,
                        filepath);

    cml_free(used);
    safetensors_close(ctx);
    module_named_parameters_free(named_params, num_params);
    return rc;
}
