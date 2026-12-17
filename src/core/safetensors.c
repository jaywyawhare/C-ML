#include "core/safetensors.h"
#include "core/serialization.h"
#include "core/logging.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

#define MAX_TENSORS 4096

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
 * Advance past JSON whitespace and return the new position.
 * @param p (char*)
 * @return (char*)
 */
static char* skip_ws(char* p) {
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')
        p++;
    return p;
}

/**
 * Advance over a JSON string body (just past its opening quote), honoring escapes; returns
 * the closing quote, or the terminating NUL of an unterminated string.
 * @param p (char*)
 * @return (char*)
 */
static char* scan_string(char* p) {
    while (*p && *p != '"') {
        if (*p == '\\' && p[1])
            p++;
        p++;
    }
    return p;
}

/**
 * Parse a JSON string literal into a newly allocated buffer; NULL if not a string.
 * @param p (char*)
 * @param out (char**)
 * @return (char*)
 */
static char* parse_string(char* p, char** out) {
    if (*p != '"')
        return NULL;
    char* start = p + 1;
    p           = scan_string(start);
    size_t len  = p - start;
    *out        = cml_malloc(len + 1);
    if (!*out)
        return NULL;
    memcpy(*out, start, len);
    (*out)[len] = '\0';
    if (*p == '"')
        p++;
    return p;
}

/**
 * Parse a signed decimal integer and return the position past it; magnitudes beyond
 * INT64_MAX saturate so a hostile header cannot trigger signed overflow.
 * @param p (char*)
 * @param out (int64_t*)
 * @return (char*)
 */
static char* parse_int(char* p, int64_t* out) {
    *out    = 0;
    int neg = 0;
    if (*p == '-') {
        neg = 1;
        p++;
    }
    while (*p >= '0' && *p <= '9') {
        int digit = *p - '0';
        *out      = *out > (INT64_MAX - digit) / 10 ? INT64_MAX : *out * 10 + digit;
        p++;
    }
    if (neg)
        *out = -*out;
    return p;
}

/**
 * Open a safetensors file for reading: reads the 8-byte header size and parses the
 * JSON header into per-tensor name/dtype/shape/offset records (__metadata__ skipped).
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
    ctx->tensors     = cml_calloc(MAX_TENSORS, sizeof(SafeTensorInfo));
    if (!ctx->tensors) {
        cml_free(header);
        safetensors_close(ctx);
        return NULL;
    }

    char* p = header;
    p       = skip_ws(p);
    if (*p == '{')
        p++;

    while (*p && *p != '}') {
        p = skip_ws(p);
        if (*p == '}')
            break;
        if (*p == ',')
            p++;
        p = skip_ws(p);

        char* name = NULL;
        p          = parse_string(p, &name);
        if (!p || !name)
            goto malformed;

        if (strcmp(name, "__metadata__") == 0) {
            cml_free(name);
            p = skip_ws(p);
            if (*p == ':')
                p++;
            p         = skip_ws(p);
            int depth = 0;
            while (*p) {
                if (*p == '"')
                    p = scan_string(p + 1);
                else if (*p == '{')
                    depth++;
                else if (*p == '}')
                    depth--;
                if (*p)
                    p++;
                if (depth <= 0)
                    break;
            }
            continue;
        }

        p = skip_ws(p);
        if (*p == ':')
            p++;
        p = skip_ws(p);

        if (*p != '{' || ctx->num_tensors >= MAX_TENSORS) {
            cml_free(name);
            goto malformed;
        }
        p++;

        SafeTensorInfo* info = &ctx->tensors[ctx->num_tensors++];
        info->name           = name;

        while (*p && *p != '}') {
            p = skip_ws(p);
            if (*p == ',')
                p++;
            p = skip_ws(p);
            if (*p == '}')
                break;

            char* key = NULL;
            p         = parse_string(p, &key);
            if (!p)
                goto malformed;
            p = skip_ws(p);
            if (*p == ':')
                p++;
            p = skip_ws(p);

            if (strcmp(key, "dtype") == 0) {
                char* dtype_str = NULL;
                p               = parse_string(p, &dtype_str);
                if (!p) {
                    cml_free(key);
                    goto malformed;
                }
                cml_free(info->dtype_str);
                info->dtype_str = dtype_str;
            } else if (strcmp(key, "shape") == 0) {
                if (*p == '[')
                    p++;
                info->ndim = 0;
                while (*p && *p != ']') {
                    p = skip_ws(p);
                    if (*p == ',')
                        p++;
                    p = skip_ws(p);
                    if (*p == ']')
                        break;
                    int64_t dim;
                    char* digits = p;
                    p            = parse_int(p, &dim);
                    if (p == digits || dim < 0 || dim > INT_MAX || info->ndim == 8) {
                        cml_free(key);
                        goto malformed;
                    }
                    info->shape[info->ndim++] = (int)dim;
                }
                if (*p == ']')
                    p++;
            } else if (strcmp(key, "data_offsets") == 0) {
                if (*p == '[')
                    p++;
                p = skip_ws(p);
                int64_t start, end;
                p = parse_int(p, &start);
                p = skip_ws(p);
                if (*p == ',')
                    p++;
                p = skip_ws(p);
                p = parse_int(p, &end);
                p = skip_ws(p);
                if (*p == ']')
                    p++;
                if (start < 0 || end < start) {
                    cml_free(key);
                    goto malformed;
                }
                info->data_start = (size_t)start;
                info->data_end   = (size_t)end;
            }
            cml_free(key);
        }
        if (*p == '}')
            p++;
        DType dtype;
        if (!safetensor_str_to_dtype(info->dtype_str, &dtype)) {
            LOG_ERROR("safetensors_open_read: '%s' has unsupported dtype '%s'", info->name,
                      info->dtype_str ? info->dtype_str : "(none)");
            goto malformed;
        }
    }

    cml_free(header);
    return ctx;

malformed:
    LOG_ERROR("safetensors_open_read: malformed header in %s", filepath);
    cml_free(header);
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
    ctx->tensors        = cml_calloc(MAX_TENSORS, sizeof(SafeTensorInfo));
    ctx->write_data_cap = 4096;
    ctx->write_data     = cml_malloc(ctx->write_data_cap);
    if (!ctx->tensors || !ctx->write_data) {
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
 * Close the context. For write contexts, first flushes the JSON header and
 * buffered tensor data to the file. Frees all owned resources.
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
 * Index of the tensor called `name` in an opened-for-read file, or -1 if absent.
 * @param ctx (SafeTensorsContext*)
 * @param name (const char*)
 * @return (int)
 */
static int find_tensor(SafeTensorsContext* ctx, const char* name) {
    for (int i = 0; i < ctx->num_tensors; i++)
        if (ctx->tensors[i].name && strcmp(ctx->tensors[i].name, name) == 0)
            return i;
    return -1;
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
    if (ctx->write_count >= MAX_TENSORS || tensor->ndim > 8)
        return -1;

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
 * Save a module's parameters and buffers (under a "buffers." prefix) to a
 * safetensors file so running stats survive a round trip.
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
 * Load module parameters and optional buffers from a safetensors file; returns -1 on a missing or
 * mismatched key.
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
