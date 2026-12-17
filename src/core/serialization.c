#include "core/serialization.h"
#include "core/logging.h"
#include "backend/device.h"
#include "nn.h"
#include "nn/layers/linear.h"
#include "nn/layers/sequential.h"
#include "tensor/tensor.h"
#include "autograd/forward_ops.h"
#include "tensor/dtype_access.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include "alloc/cml_allocator.h"

/**
 * Build a name->parameter list for a module, using layer-aware naming for Sequential
 * ("i.Type.j") and Linear ("weight"/"bias") and "param_i" otherwise; caller frees.
 * @param module (Module*)
 * @param named_params (NamedParameter**)
 * @param num_params (int*)
 * @return (int)
 */
int module_named_parameters(Module* module, NamedParameter** named_params, int* num_params) {
    if (!module || !named_params || !num_params) {
        return -1;
    }

    Parameter** params = NULL;
    int total_params   = 0;
    if (module_collect_parameters(module, &params, &total_params, true) != 0) {
        return -1;
    }

    NamedParameter* np =
        cml_malloc((size_t)(total_params > 0 ? total_params : 1) * sizeof(NamedParameter));
    if (!np) {
        cml_free(params);
        return -1;
    }

    int idx = 0;
    char name_buf[256];

    if (strcmp(module->name, "Sequential") == 0) {
        Sequential* seq = (Sequential*)module;
        int num_modules = sequential_get_length(seq);
        for (int i = 0; i < num_modules; i++) {
            Module* child = sequential_get(seq, i);
            if (child) {
                Parameter** child_params = NULL;
                int child_num_params     = 0;
                if (module_collect_parameters(child, &child_params, &child_num_params, true) == 0) {
                    for (int j = 0; j < child_num_params && idx < total_params; j++) {
                        snprintf(name_buf, sizeof(name_buf), "%d.%s.%d", i, child->name, j);
                        np[idx].name      = cml_strdup(name_buf);
                        np[idx].parameter = child_params[j];
                        idx++;
                    }
                    cml_free(child_params);
                }
            }
        }
    } else if (strcmp(module->name, "Linear") == 0) {
        Linear* linear = (Linear*)module;
        if (linear->weight) {
            snprintf(name_buf, sizeof(name_buf), "weight");
            np[idx].name      = cml_strdup(name_buf);
            np[idx].parameter = linear->weight;
            idx++;
        }
        if (linear->bias) {
            snprintf(name_buf, sizeof(name_buf), "bias");
            np[idx].name      = cml_strdup(name_buf);
            np[idx].parameter = linear->bias;
            idx++;
        }
    } else {
        for (int i = 0; i < total_params; i++) {
            snprintf(name_buf, sizeof(name_buf), "param_%d", i);
            np[idx].name      = cml_strdup(name_buf);
            np[idx].parameter = params[i];
            idx++;
        }
    }

    cml_free(params);
    *named_params = np;
    *num_params   = idx;
    return 0;
}

/**
 * Free a named-parameter list and its copied name strings (parameters are borrowed).
 * @param named_params (NamedParameter*)
 * @param num_params (int)
 * @return (void)
 */
void module_named_parameters_free(NamedParameter* named_params, int num_params) {
    if (!named_params) {
        return;
    }

    for (int i = 0; i < num_params; i++) {
        if (named_params[i].name) {
            cml_free((void*)named_params[i].name);
        }
    }
    cml_free(named_params);
}

static Tensor* tensor_read_stream_on(FILE* file, bool saved_device);

#define MODEL_MAGIC "CMLM"
#define MODEL_VERSION 2
#define MODEL_VERSION_MIN 1

/**
 * Collect every module buffer, named "<module index>.<name>".
 * @param module (Module*)
 * @param out (NamedBuffer**)
 * @param count (int*)
 * @return (int)
 */
int module_named_buffers(Module* module, NamedBuffer** out, int* count) {
    *out   = NULL;
    *count = 0;

    int total = 0;
    for (Module* m = module; m; m = m->next) {
        module_sync(m);
        total += m->num_buffers;
    }
    if (total == 0)
        return 0;

    NamedBuffer* nb = cml_calloc((size_t)total, sizeof(NamedBuffer));
    if (!nb)
        return -1;

    char name_buf[256];
    int idx = 0, mi = 0;
    for (Module* m = module; m; m = m->next, mi++) {
        for (int i = 0; i < m->num_buffers && idx < total; i++) {
            if (!m->buffers[i])
                continue;
            const char* bn = (m->buffer_names && m->buffer_names[i]) ? m->buffer_names[i] : "buf";
            snprintf(name_buf, sizeof(name_buf), "%d.%s", mi, bn);
            nb[idx].name   = cml_strdup(name_buf);
            nb[idx].tensor = m->buffers[i];
            idx++;
        }
    }

    *out   = nb;
    *count = idx;
    return 0;
}

/**
 * Free a named-buffer list and its copied name strings (tensors are borrowed).
 * @param nb (NamedBuffer*)
 * @param count (int)
 * @return (void)
 */
void module_named_buffers_free(NamedBuffer* nb, int count) {
    if (!nb)
        return;
    for (int i = 0; i < count; i++)
        cml_free(nb[i].name);
    cml_free(nb);
}

/**
 * Write {name_len, name, tensor}; the record layout parameters already use.
 * @param file (FILE*)
 * @param name (const char*)
 * @param t (Tensor*)
 * @return (int)
 */
static int write_named_tensor(FILE* file, const char* name, Tensor* t) {
    int name_len         = name ? (int)strlen(name) : 0;
    int32_t name_len_int = (int32_t)name_len;
    if (fwrite(&name_len_int, sizeof(int32_t), 1, file) != 1)
        return -1;
    if (name_len > 0 && fwrite(name, 1, (size_t)name_len, file) != (size_t)name_len)
        return -1;
    return tensor_write_stream(t, file);
}

/**
 * Render a shape as "[d0, d1, ...]" into `buf`.
 * @param shape (const int*)
 * @param ndim (int)
 * @param buf (char*)
 * @param cap (size_t)
 * @return (const char*)
 */
static const char* format_shape(const int* shape, int ndim, char* buf, size_t cap) {
    size_t pos = (size_t)snprintf(buf, cap, "[");
    for (int d = 0; d < ndim && pos < cap; d++)
        pos += (size_t)snprintf(buf + pos, cap - pos, d ? ", %d" : "%d", shape[d]);
    if (pos < cap)
        snprintf(buf + pos, cap - pos, "]");
    return buf;
}

/**
 * Copy `src` into `dst` after checking that the shapes agree, converting element-wise when
 * the dtypes differ and crossing devices as needed; logs `key` and both shapes on mismatch.
 * @param dst (Tensor*)
 * @param src (Tensor*)
 * @param key (const char*)
 * @return (int)
 */
int tensor_load_checked(Tensor* dst, Tensor* src, const char* key) {
    if (!dst || !src)
        return -1;
    const char* what = key ? key : "tensor";
    bool same_shape  = dst->ndim == src->ndim;
    for (int d = 0; same_shape && d < dst->ndim; d++)
        same_shape = dst->shape[d] == src->shape[d];
    if (!same_shape) {
        char want[160], got[160];
        LOG_ERROR("shape mismatch for '%s': model %s, file %s", what,
                  format_shape(dst->shape, dst->ndim, want, sizeof(want)),
                  format_shape(src->shape, src->ndim, got, sizeof(got)));
        return -1;
    }
    if (dst->dtype != src->dtype &&
        (cml_dtype_is_complex(dst->dtype) || cml_dtype_is_complex(src->dtype))) {
        LOG_ERROR("cannot convert '%s' from dtype %d to %d", what, (int)src->dtype,
                  (int)dst->dtype);
        return -1;
    }
    tensor_ensure_executed(dst);
    tensor_ensure_executed(src);
    if (!dst->data || !src->data) {
        LOG_ERROR("'%s' has no materialized data", what);
        return -1;
    }

    size_t src_bytes = 0, dst_bytes = 0;
    if (!tensor_nbytes_checked(src->numel, src->dtype, &src_bytes) ||
        !tensor_nbytes_checked(dst->numel, dst->dtype, &dst_bytes))
        return -1;

    void* src_stage = NULL;
    void* dst_stage = NULL;
    const void* s   = src->data;
    void* d         = dst->data;
    if (src->device != DEVICE_CPU) {
        src_stage = cml_malloc(src_bytes);
        if (!src_stage)
            return -1;
        device_copy_from_device(src_stage, src->data, src_bytes, src->device);
        s = src_stage;
    }
    if (dst->device != DEVICE_CPU) {
        dst_stage = cml_malloc(dst_bytes);
        if (!dst_stage) {
            cml_free(src_stage);
            return -1;
        }
        d = dst_stage;
    }

    if (dst->dtype == src->dtype)
        memcpy(d, s, dst_bytes);
    else
        for (size_t i = 0; i < dst->numel; i++)
            cml_store_f64(d, i, dst->dtype, cml_load_f64(s, i, src->dtype));

    if (dst_stage)
        device_copy_to_device(dst->data, dst_stage, dst_bytes, dst->device);
    cml_free(src_stage);
    cml_free(dst_stage);
    dst->is_executed = true;
    return 0;
}

/**
 * Build the "<path>.tmp" staging path for an atomic save; caller frees.
 * @param path (const char*)
 * @return (char*)
 */
static char* atomic_tmp_path(const char* path) {
    size_t len = strlen(path) + sizeof(".tmp");
    char* tmp  = cml_malloc(len);
    if (tmp)
        snprintf(tmp, len, "%s.tmp", path);
    return tmp;
}

/**
 * Open "<path>.tmp" for binary writing as the staging file of an atomic save.
 * @param path (const char*)
 * @return (FILE*)
 */
FILE* cml_atomic_open(const char* path) {
    if (!path)
        return NULL;
    char* tmp = atomic_tmp_path(path);
    if (!tmp)
        return NULL;
    FILE* f = fopen(tmp, "wb");
    if (!f)
        LOG_ERROR("cannot open %s for writing", tmp);
    cml_free(tmp);
    return f;
}

/**
 * Finish an atomic save: when `ok`, flush, fsync, close and rename "<path>.tmp" over `path`;
 * otherwise (or on any failure) close and delete the staging file.
 * @param f (FILE*)
 * @param path (const char*)
 * @param ok (bool)
 * @return (int)
 */
int cml_atomic_commit(FILE* f, const char* path, bool ok) {
    if (!f || !path)
        return -1;
    char* tmp = atomic_tmp_path(path);
    ok        = ok && tmp && fflush(f) == 0 && !ferror(f);
#ifdef _WIN32
    ok = ok && _commit(_fileno(f)) == 0;
#else
    ok = ok && fsync(fileno(f)) == 0;
#endif
    ok = fclose(f) == 0 && ok;
#ifdef _WIN32
    if (ok)
        remove(path);
#endif
    ok = ok && rename(tmp, path) == 0;
    if (!ok) {
        LOG_ERROR("failed to write %s", path);
        if (tmp)
            remove(tmp);
    }
    cml_free(tmp);
    return ok ? 0 : -1;
}

/**
 * Write a module to a stream in the "CMLM" v2 format: magic, version, the valid
 * parameter records, then the buffer section (running stats etc.).
 * @param module (Module*)
 * @param file (FILE*)
 * @return (int)
 */
int module_save_stream(Module* module, FILE* file) {
    if (!module || !file) {
        LOG_ERROR("Invalid arguments to module_save_stream");
        return -1;
    }

    NamedParameter* named_params = NULL;
    int num_params               = 0;
    if (module_named_parameters(module, &named_params, &num_params) != 0) {
        LOG_ERROR("Failed to get named parameters");
        return -1;
    }
    if (fwrite(MODEL_MAGIC, 1, 4, file) != 4) {
        LOG_ERROR("Failed to write magic number");
        module_named_parameters_free(named_params, num_params);
        return -1;
    }
    uint8_t version = MODEL_VERSION;
    if (fwrite(&version, 1, 1, file) != 1) {
        LOG_ERROR("Failed to write version");
        module_named_parameters_free(named_params, num_params);
        return -1;
    }
    int num_valid_params = 0;
    for (int i = 0; i < num_params; i++) {
        if (named_params[i].parameter && named_params[i].parameter->tensor)
            num_valid_params++;
    }
    int32_t num_params_int = (int32_t)num_valid_params;
    if (fwrite(&num_params_int, sizeof(int32_t), 1, file) != 1) {
        LOG_ERROR("Failed to write number of parameters");
        module_named_parameters_free(named_params, num_params);
        return -1;
    }
    for (int i = 0; i < num_params; i++) {
        NamedParameter* np = &named_params[i];
        Parameter* param   = np->parameter;

        if (!param || !param->tensor) {
            LOG_WARNING("Skipping parameter %d: invalid parameter", i);
            continue;
        }
        int name_len         = np->name ? (int)strlen(np->name) : 0;
        int32_t name_len_int = (int32_t)name_len;
        if (fwrite(&name_len_int, sizeof(int32_t), 1, file) != 1) {
            LOG_ERROR("Failed to write name length for parameter %d", i);
            module_named_parameters_free(named_params, num_params);
            return -1;
        }
        if (name_len > 0) {
            size_t name_len_size = (size_t)name_len;
            if (fwrite(np->name, 1, name_len_size, file) != name_len_size) {
                LOG_ERROR("Failed to write name for parameter %d", i);
                module_named_parameters_free(named_params, num_params);
                return -1;
            }
        }
        if (tensor_write_stream(param->tensor, file) != 0) {
            LOG_ERROR("Failed to write tensor for parameter %d", i);
            module_named_parameters_free(named_params, num_params);
            return -1;
        }
    }

    module_named_parameters_free(named_params, num_params);

    NamedBuffer* buffers = NULL;
    int num_buffers      = 0;
    if (module_named_buffers(module, &buffers, &num_buffers) != 0) {
        LOG_ERROR("Failed to collect module buffers");
        return -1;
    }

    int32_t num_buffers_int = (int32_t)num_buffers;
    if (fwrite(&num_buffers_int, sizeof(int32_t), 1, file) != 1) {
        LOG_ERROR("Failed to write number of buffers");
        module_named_buffers_free(buffers, num_buffers);
        return -1;
    }
    for (int i = 0; i < num_buffers; i++) {
        if (write_named_tensor(file, buffers[i].name, buffers[i].tensor) != 0) {
            LOG_ERROR("Failed to write buffer %d", i);
            module_named_buffers_free(buffers, num_buffers);
            return -1;
        }
    }
    module_named_buffers_free(buffers, num_buffers);
    return 0;
}

/**
 * Save a module to a file via module_save_stream.
 * @param module (Module*)
 * @param filepath (const char*)
 * @return (int)
 */
int module_save(Module* module, const char* filepath) {
    if (!module || !filepath) {
        LOG_ERROR("Invalid arguments to module_save");
        return -1;
    }

    FILE* file = cml_atomic_open(filepath);
    if (!file)
        return -1;

    int result = module_save_stream(module, file);
    return cml_atomic_commit(file, filepath, result == 0) == 0 ? result : -1;
}

/**
 * Read count named tensor records into targets by name (or index when unnamed); fails on I/O
 * errors, shape mismatches, or targets left unloaded.
 * @param file (FILE*)
 * @param count (int)
 * @param targets (NamedBuffer*)
 * @param num_targets (int)
 * @param what (const char*)
 * @return (int)
 */
static int load_named_records(FILE* file, int count, NamedBuffer* targets, int num_targets,
                              const char* what) {
    bool* loaded = cml_calloc((size_t)(num_targets > 0 ? num_targets : 1), 1);
    if (!loaded)
        return -1;
    int rc = 0;
    for (int i = 0; i < count; i++) {
        int32_t name_len = 0;
        if (fread(&name_len, sizeof(int32_t), 1, file) != 1 || name_len < 0) {
            LOG_ERROR("Failed to read name length for %s %d", what, i);
            rc = -1;
            break;
        }
        char* name = NULL;
        if (name_len > 0) {
            name = cml_malloc((size_t)name_len + 1);
            if (!name || fread(name, 1, (size_t)name_len, file) != (size_t)name_len) {
                LOG_ERROR("Failed to read name for %s %d", what, i);
                cml_free(name);
                rc = -1;
                break;
            }
            name[name_len] = '\0';
        }
        Tensor* record = tensor_read_stream_on(file, false);
        if (!record) {
            LOG_ERROR("Failed to read tensor for %s %d", what, i);
            cml_free(name);
            rc = -1;
            break;
        }
        int target = -1;
        if (name) {
            for (int j = 0; j < num_targets; j++)
                if (targets[j].name && strcmp(targets[j].name, name) == 0) {
                    target = j;
                    break;
                }
        } else if (i < num_targets) {
            target = i;
        }
        if (target < 0 || !targets[target].tensor)
            LOG_WARNING("Ignoring unexpected %s record '%s'", what, name ? name : "(unnamed)");
        else if (tensor_load_checked(targets[target].tensor, record, name) != 0)
            rc = -1;
        else
            loaded[target] = true;
        cml_free(name);
        tensor_free(record);
    }
    for (int j = 0; rc == 0 && j < num_targets; j++) {
        if (targets[j].tensor && !loaded[j]) {
            LOG_ERROR("Missing %s '%s' in model file", what,
                      targets[j].name ? targets[j].name : "(unnamed)");
            rc = -1;
        }
    }
    cml_free(loaded);
    return rc;
}

/**
 * Load a module from a "CMLM" stream, staging records on the CPU and copying them onto each
 * parameter's own device; fails when a parameter (or, for v2, a buffer) has no record.
 * @param module (Module*)
 * @param file (FILE*)
 * @return (int)
 */
int module_load_stream(Module* module, FILE* file) {
    if (!module || !file) {
        LOG_ERROR("Invalid arguments to module_load_stream");
        return -1;
    }
    char magic[5] = {0};
    if (fread(magic, 1, 4, file) != 4) {
        LOG_ERROR("Failed to read magic number");
        return -1;
    }

    if (strncmp(magic, MODEL_MAGIC, 4) != 0) {
        LOG_ERROR("Invalid magic number: expected %s, got %.4s", MODEL_MAGIC, magic);
        return -1;
    }
    uint8_t version;
    if (fread(&version, 1, 1, file) != 1) {
        LOG_ERROR("Failed to read version");
        return -1;
    }

    if (version < MODEL_VERSION_MIN || version > MODEL_VERSION) {
        LOG_ERROR("Unsupported version: %d (supported %d..%d)", version, MODEL_VERSION_MIN,
                  MODEL_VERSION);
        return -1;
    }
    int32_t num_params = 0;
    if (fread(&num_params, sizeof(int32_t), 1, file) != 1 || num_params < 0) {
        LOG_ERROR("Failed to read number of parameters");
        return -1;
    }
    NamedParameter* module_params = NULL;
    int module_num_params         = 0;
    if (module_named_parameters(module, &module_params, &module_num_params) != 0) {
        LOG_ERROR("Failed to get module parameters");
        return -1;
    }
    NamedBuffer* param_targets =
        cml_calloc((size_t)(module_num_params > 0 ? module_num_params : 1), sizeof(NamedBuffer));
    int rc = param_targets ? 0 : -1;
    for (int j = 0; param_targets && j < module_num_params; j++) {
        param_targets[j].name = module_params[j].name;
        param_targets[j].tensor =
            module_params[j].parameter ? module_params[j].parameter->tensor : NULL;
    }
    if (param_targets)
        rc = load_named_records(file, num_params, param_targets, module_num_params, "parameter");
    cml_free(param_targets);
    module_named_parameters_free(module_params, module_num_params);
    if (rc != 0 || version < 2)
        return rc;

    int32_t num_buffers = 0;
    if (fread(&num_buffers, sizeof(int32_t), 1, file) != 1 || num_buffers < 0) {
        LOG_ERROR("Failed to read number of buffers");
        return -1;
    }
    NamedBuffer* module_buffers = NULL;
    int module_num_buffers      = 0;
    if (module_named_buffers(module, &module_buffers, &module_num_buffers) != 0)
        return -1;
    rc = load_named_records(file, num_buffers, module_buffers, module_num_buffers, "buffer");
    module_named_buffers_free(module_buffers, module_num_buffers);
    return rc;
}

/**
 * Load a module from a file via module_load_stream.
 * @param module (Module*)
 * @param filepath (const char*)
 * @return (int)
 */
int module_load(Module* module, const char* filepath) {
    if (!module || !filepath) {
        LOG_ERROR("Invalid arguments to module_load");
        return -1;
    }

    FILE* file = fopen(filepath, "rb");
    if (!file) {
        LOG_ERROR("Failed to open file for reading: %s", filepath);
        return -1;
    }

    int result = module_load_stream(module, file);
    fclose(file);
    return result;
}

#define TENSOR_MAGIC "CMLT"
#define TENSOR_VERSION 1

/**
 * Write a tensor in the "CMLT" format (header + raw data), making it contiguous and
 * staging device memory through a CPU buffer first.
 * @param tensor (Tensor*)
 * @param file (FILE*)
 * @return (int)
 */
int tensor_write_stream(Tensor* tensor, FILE* file) {
    if (!tensor || !file) {
        LOG_ERROR("Invalid arguments to tensor_write_stream");
        return -1;
    }
    if (fwrite(TENSOR_MAGIC, 1, 4, file) != 4) {
        LOG_ERROR("Failed to write magic number");
        return -1;
    }
    uint8_t version = TENSOR_VERSION;
    if (fwrite(&version, 1, 1, file) != 1) {
        LOG_ERROR("Failed to write version");
        return -1;
    }
    if (tensor->ndim < 0 || tensor->ndim > 32 || tensor_ensure_executed(tensor) != 0) {
        LOG_ERROR("Cannot serialize tensor with ndim %d", tensor->ndim);
        return -1;
    }
    uint8_t dtype = (uint8_t)tensor->dtype;
    if (fwrite(&dtype, 1, 1, file) != 1) {
        LOG_ERROR("Failed to write dtype");
        return -1;
    }
    uint8_t device = (uint8_t)tensor->device;
    if (fwrite(&device, 1, 1, file) != 1) {
        LOG_ERROR("Failed to write device");
        return -1;
    }
    uint8_t ndim = (uint8_t)tensor->ndim;
    if (fwrite(&ndim, 1, 1, file) != 1) {
        LOG_ERROR("Failed to write ndim");
        return -1;
    }
    if (fwrite(tensor->shape, sizeof(int), (size_t)ndim, file) != (size_t)ndim) {
        LOG_ERROR("Failed to write shape");
        return -1;
    }
    if (fwrite(&tensor->numel, sizeof(size_t), 1, file) != 1) {
        LOG_ERROR("Failed to write numel");
        return -1;
    }
    Tensor* contiguous_tensor = tensor_dense(tensor);
    if (!contiguous_tensor) {
        LOG_ERROR("Tensor has no materialized data");
        return -1;
    }
    size_t data_size = tensor->numel * cml_dtype_size(tensor->dtype);
    void* cpu_data   = NULL;
    if (tensor->device != DEVICE_CPU) {
        cpu_data = cml_malloc(data_size);
        if (!cpu_data) {
            LOG_ERROR("Failed to allocate CPU buffer");
            if (contiguous_tensor != tensor) {
                tensor_free(contiguous_tensor);
            }
            return -1;
        }

        int result =
            device_copy_from_device(cpu_data, contiguous_tensor->data, data_size, tensor->device);
        if (result != 0) {
            LOG_ERROR("Failed to copy tensor data to CPU");
            cml_free(cpu_data);
            if (contiguous_tensor != tensor) {
                tensor_free(contiguous_tensor);
            }
            return -1;
        }
    } else {
        cpu_data = contiguous_tensor->data;
    }
    if (fwrite(cpu_data, 1, data_size, file) != data_size) {
        LOG_ERROR("Failed to write tensor data");
        if (cpu_data != contiguous_tensor->data) {
            cml_free(cpu_data);
        }
        if (contiguous_tensor != tensor) {
            tensor_free(contiguous_tensor);
        }
        return -1;
    }
    if (cpu_data != contiguous_tensor->data) {
        cml_free(cpu_data);
    }
    if (contiguous_tensor != tensor) {
        tensor_free(contiguous_tensor);
    }

    return 0;
}

/**
 * Save a tensor to a file via tensor_write_stream.
 * @param tensor (Tensor*)
 * @param filepath (const char*)
 * @return (int)
 */
int tensor_write_file(Tensor* tensor, const char* filepath) {
    if (!tensor || !filepath) {
        LOG_ERROR("Invalid arguments to tensor_write_file");
        return -1;
    }

    FILE* file = cml_atomic_open(filepath);
    if (!file)
        return -1;

    int result = tensor_write_stream(tensor, file);
    return cml_atomic_commit(file, filepath, result == 0) == 0 ? result : -1;
}

/**
 * True unless the stream is seekable and holds fewer than @p need bytes past the cursor, so
 * loaders can reject header-declared sizes before allocating for them.
 * @param file (FILE*)
 * @param need (uint64_t)
 * @return (bool)
 */
bool cml_stream_has_bytes(FILE* file, uint64_t need) {
    off_t pos = ftello(file);
    if (pos < 0 || fseeko(file, 0, SEEK_END) != 0)
        return true;
    off_t end = ftello(file);
    if (fseeko(file, pos, SEEK_SET) != 0)
        return false;
    return end >= pos && (uint64_t)(end - pos) >= need;
}

/**
 * Read a whole file into a new NUL-terminated buffer (the NUL is not counted in @p out_len);
 * NULL on I/O failure, when the file exceeds @p max_len bytes, or out of memory.
 * @param path (const char*)
 * @param max_len (size_t)
 * @param out_len (size_t*)
 * @return (uint8_t*)
 */
uint8_t* cml_read_file(const char* path, size_t max_len, size_t* out_len) {
    if (out_len)
        *out_len = 0;
    FILE* f = path ? fopen(path, "rb") : NULL;
    if (!f)
        return NULL;
    off_t size = -1;
    if (fseeko(f, 0, SEEK_END) == 0)
        size = ftello(f);
    if (size < 0 || (uint64_t)size > (uint64_t)max_len || (uint64_t)size >= SIZE_MAX ||
        fseeko(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    size_t n     = (size_t)size;
    uint8_t* buf = (uint8_t*)cml_malloc(n + 1);
    if (!buf || fread(buf, 1, n, f) != n) {
        cml_free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[n] = 0;
    if (out_len)
        *out_len = n;
    return buf;
}

/**
 * Read a "CMLT" tensor onto its saved device, or onto the CPU when @p saved_device is false;
 * the payload size is checked against the stream before anything is allocated.
 * @param file (FILE*)
 * @param saved_device (bool)
 * @return (Tensor*)
 */
static Tensor* tensor_read_stream_on(FILE* file, bool saved_device) {
    if (!file) {
        LOG_ERROR("Invalid arguments to tensor_read_stream");
        return NULL;
    }
    char magic[5] = {0};
    if (fread(magic, 1, 4, file) != 4) {
        LOG_ERROR("Failed to read magic number");
        return NULL;
    }

    if (strncmp(magic, TENSOR_MAGIC, 4) != 0) {
        LOG_ERROR("Invalid magic number: expected %s, got %.4s", TENSOR_MAGIC, magic);
        return NULL;
    }
    uint8_t version;
    if (fread(&version, 1, 1, file) != 1) {
        LOG_ERROR("Failed to read version");
        return NULL;
    }

    if (version != TENSOR_VERSION) {
        LOG_ERROR("Unsupported version: %d (expected %d)", version, TENSOR_VERSION);
        return NULL;
    }
    uint8_t dtype_val;
    if (fread(&dtype_val, 1, 1, file) != 1) {
        LOG_ERROR("Failed to read dtype");
        return NULL;
    }
    DType dtype = (DType)dtype_val;
    uint8_t device_val;
    if (fread(&device_val, 1, 1, file) != 1) {
        LOG_ERROR("Failed to read device");
        return NULL;
    }
    DeviceType device = (DeviceType)device_val;
    if (cml_dtype_size(dtype) == 0 || device_val >= (uint8_t)DEVICE_AUTO) {
        LOG_ERROR("Invalid dtype %d or device %d in tensor stream", dtype_val, device_val);
        return NULL;
    }
    uint8_t ndim_val;
    if (fread(&ndim_val, 1, 1, file) != 1) {
        LOG_ERROR("Failed to read ndim");
        return NULL;
    }
    int ndim = (int)ndim_val;

    if (ndim > 32) {
        LOG_ERROR("Invalid ndim: %d", ndim);
        return NULL;
    }
    int* shape = cml_malloc((size_t)(ndim > 0 ? ndim : 1) * sizeof(int));
    if (!shape) {
        LOG_ERROR("Failed to allocate shape array");
        return NULL;
    }

    if (fread(shape, sizeof(int), (size_t)ndim, file) != (size_t)ndim) {
        LOG_ERROR("Failed to read shape");
        cml_free(shape);
        return NULL;
    }
    size_t numel, shape_numel, data_size;
    if (fread(&numel, sizeof(size_t), 1, file) != 1) {
        LOG_ERROR("Failed to read numel");
        cml_free(shape);
        return NULL;
    }
    if (!tensor_numel_checked(shape, ndim, &shape_numel) || shape_numel != numel ||
        !tensor_nbytes_checked(numel, dtype, &data_size)) {
        LOG_ERROR("Tensor stream numel %zu does not match its shape", numel);
        cml_free(shape);
        return NULL;
    }
    if (!cml_stream_has_bytes(file, data_size)) {
        LOG_ERROR("Tensor stream is truncated: header declares %zu data bytes", data_size);
        cml_free(shape);
        return NULL;
    }
    if (!saved_device)
        device = DEVICE_CPU;
    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    Tensor* tensor      = tensor_empty(shape, ndim, &config);
    cml_free(shape);

    if (!tensor) {
        LOG_ERROR("Failed to create tensor");
        return NULL;
    }
    if (data_size == 0)
        return tensor;
    void* cpu_data = cml_malloc(data_size);
    if (!cpu_data) {
        LOG_ERROR("Failed to allocate CPU buffer");
        tensor_free(tensor);
        return NULL;
    }

    if (fread(cpu_data, 1, data_size, file) != data_size) {
        LOG_ERROR("Failed to read tensor data");
        cml_free(cpu_data);
        tensor_free(tensor);
        return NULL;
    }
    if (device == DEVICE_CPU) {
        memcpy(tensor->data, cpu_data, data_size);
    } else {
        int result = device_copy_to_device(tensor->data, cpu_data, data_size, device);
        if (result != 0) {
            LOG_ERROR("Failed to copy data to device");
            cml_free(cpu_data);
            tensor_free(tensor);
            return NULL;
        }
    }

    cml_free(cpu_data);

    return tensor;
}

/**
 * Read a tensor from a "CMLT" stream, allocating it and copying data to its saved device;
 * NULL on bad magic/version, a truncated payload or I/O failure.
 * @param file (FILE*)
 * @return (Tensor*)
 */
Tensor* tensor_read_stream(FILE* file) { return tensor_read_stream_on(file, true); }

/**
 * Load a tensor from a file via tensor_read_stream.
 * @param filepath (const char*)
 * @return (Tensor*)
 */
Tensor* tensor_read_file(const char* filepath) {
    if (!filepath) {
        LOG_ERROR("Invalid arguments to tensor_read_file");
        return NULL;
    }

    FILE* file = fopen(filepath, "rb");
    if (!file) {
        LOG_ERROR("Failed to open file for reading: %s", filepath);
        return NULL;
    }

    Tensor* tensor = tensor_read_stream(file);
    fclose(file);
    return tensor;
}

#define OPTIMIZER_MAGIC "CMLO"
#define OPTIMIZER_VERSION 2

typedef enum {
    OPTIMIZER_STATE_NONE    = 0,
    OPTIMIZER_STATE_SGD     = 1,
    OPTIMIZER_STATE_ADAM    = 2,
    OPTIMIZER_STATE_RMSPROP = 3,
    OPTIMIZER_STATE_ADAGRAD = 4
} OptimizerStateType;

/**
 * State marker that `optimizer`'s per-parameter state is saved under, or NONE.
 * @param optimizer (const Optimizer*)
 * @return (uint8_t)
 */
static uint8_t optimizer_state_type(const Optimizer* optimizer) {
    if (!optimizer->name)
        return OPTIMIZER_STATE_NONE;
    if (strcmp(optimizer->name, "SGD") == 0)
        return OPTIMIZER_STATE_SGD;
    if (strcmp(optimizer->name, "Adam") == 0)
        return OPTIMIZER_STATE_ADAM;
    if (strcmp(optimizer->name, "RMSprop") == 0)
        return OPTIMIZER_STATE_RMSPROP;
    if (strcmp(optimizer->name, "Adagrad") == 0)
        return OPTIMIZER_STATE_ADAGRAD;
    return OPTIMIZER_STATE_NONE;
}

/**
 * Number of tensors that follow a state marker, or -1 for an unknown marker.
 * @param state_type (uint8_t)
 * @param amsgrad (bool)
 * @return (int)
 */
static int state_tensor_count(uint8_t state_type, bool amsgrad) {
    switch (state_type) {
    case OPTIMIZER_STATE_NONE:
        return 0;
    case OPTIMIZER_STATE_SGD:
    case OPTIMIZER_STATE_RMSPROP:
    case OPTIMIZER_STATE_ADAGRAD:
        return 1;
    case OPTIMIZER_STATE_ADAM:
        return amsgrad ? 3 : 2;
    default:
        return -1;
    }
}

/**
 * Write an optimizer's hyperparameters, step count, and per-parameter state to a CMLO stream.
 * @param optimizer (Optimizer*)
 * @param file (FILE*)
 * @return (int)
 */
int optimizer_save_stream(Optimizer* optimizer, FILE* file) {
    if (!optimizer || !file) {
        LOG_ERROR("Invalid arguments to optimizer_save_stream");
        return -1;
    }
    if (fwrite(OPTIMIZER_MAGIC, 1, 4, file) != 4) {
        LOG_ERROR("Failed to write magic number");
        return -1;
    }
    uint8_t version = OPTIMIZER_VERSION;
    if (fwrite(&version, 1, 1, file) != 1) {
        LOG_ERROR("Failed to write version");
        return -1;
    }
    int name_len         = optimizer->name ? (int)strlen(optimizer->name) : 0;
    int32_t name_len_int = (int32_t)name_len;
    if (fwrite(&name_len_int, sizeof(int32_t), 1, file) != 1) {
        LOG_ERROR("Failed to write name length");
        return -1;
    }

    if (name_len > 0) {
        if (fwrite(optimizer->name, 1, (size_t)name_len, file) != (size_t)name_len) {
            LOG_ERROR("Failed to write optimizer name");
            return -1;
        }
    }
    int32_t num_groups_int = (int32_t)optimizer->num_param_groups;
    if (fwrite(&num_groups_int, sizeof(int32_t), 1, file) != 1) {
        LOG_ERROR("Failed to write number of parameter groups");
        return -1;
    }
    uint8_t kind = optimizer_state_type(optimizer);
    int count    = state_tensor_count(kind, optimizer->amsgrad);
    for (int g = 0; g < optimizer->num_param_groups; g++) {
        ParameterGroup* group = &optimizer->param_groups[g];
        if (fwrite(&group->lr, sizeof(float), 1, file) != 1 ||
            fwrite(&group->weight_decay, sizeof(float), 1, file) != 1 ||
            fwrite(&group->momentum, sizeof(float), 1, file) != 1 ||
            fwrite(&group->beta1, sizeof(float), 1, file) != 1 ||
            fwrite(&group->beta2, sizeof(float), 1, file) != 1 ||
            fwrite(&group->epsilon, sizeof(float), 1, file) != 1) {
            LOG_ERROR("Failed to write hyperparameters for group %d", g);
            return -1;
        }
        int32_t step_count_int = (int32_t)group->step_count;
        if (fwrite(&step_count_int, sizeof(int32_t), 1, file) != 1) {
            LOG_ERROR("Failed to write step count for group %d", g);
            return -1;
        }
        int32_t num_params_int = (int32_t)group->num_parameters;
        if (fwrite(&num_params_int, sizeof(int32_t), 1, file) != 1) {
            LOG_ERROR("Failed to write number of parameters for group %d", g);
            return -1;
        }
        for (int i = 0; i < group->num_parameters; i++) {
            int32_t param_idx = (int32_t)i;
            if (fwrite(&param_idx, sizeof(int32_t), 1, file) != 1) {
                LOG_ERROR("Failed to write parameter index");
                return -1;
            }
            OptimizerParamState* st = group->state ? group->state[i] : NULL;
            bool complete           = st && kind != OPTIMIZER_STATE_NONE;
            for (int k = 0; complete && k < count; k++)
                complete = st->buf[k] != NULL;
            uint8_t state_type  = complete ? kind : (uint8_t)OPTIMIZER_STATE_NONE;
            uint8_t saved_count = (uint8_t)count;
            if (fwrite(&state_type, 1, 1, file) != 1 ||
                (complete && fwrite(&saved_count, 1, 1, file) != 1)) {
                LOG_ERROR("Failed to write state type");
                return -1;
            }
            for (int k = 0; complete && k < count; k++) {
                if (tensor_write_stream(st->buf[k], file) != 0) {
                    LOG_ERROR("Failed to write %s state for parameter %d", optimizer->name, i);
                    return -1;
                }
            }
        }
    }

    return 0;
}

/**
 * Save an optimizer to a file via optimizer_save_stream.
 * @param optimizer (Optimizer*)
 * @param filepath (const char*)
 * @return (int)
 */
int optimizer_save(Optimizer* optimizer, const char* filepath) {
    if (!optimizer || !filepath) {
        LOG_ERROR("Invalid arguments to optimizer_save");
        return -1;
    }

    FILE* file = cml_atomic_open(filepath);
    if (!file)
        return -1;

    int result = optimizer_save_stream(optimizer, file);
    return cml_atomic_commit(file, filepath, result == 0) == 0 ? result : -1;
}

/**
 * Read one optimizer-state tensor and require it to match the parameter's element count.
 * @param file (FILE*)
 * @param param (Parameter*)
 * @return (Tensor*)
 */
static Tensor* read_state_tensor(FILE* file, Parameter* param) {
    Tensor* t = tensor_read_stream(file);
    if (t && param && param->tensor && t->numel != param->tensor->numel) {
        LOG_ERROR("Optimizer state has %zu elements, parameter has %zu", t->numel,
                  param->tensor->numel);
        tensor_free(t);
        return NULL;
    }
    return t;
}

/**
 * Read and discard `count` state tensors that are not being restored.
 * @param file (FILE*)
 * @param count (int)
 * @return (int)
 */
static int skip_state_payload(FILE* file, int count) {
    if (count < 0)
        return -1;
    for (int k = 0; k < count; k++) {
        Tensor* t = tensor_read_stream(file);
        if (!t)
            return -1;
        tensor_free(t);
    }
    return 0;
}

/**
 * Read `count` state tensors for parameter `idx` of `group`; slots past `count` are cleared.
 * @param group (ParameterGroup*)
 * @param idx (int)
 * @param count (int)
 * @param name (const char*)
 * @param file (FILE*)
 * @return (int)
 */
static int read_param_state(ParameterGroup* group, int idx, int count, const char* name,
                            FILE* file) {
    if (!group->state) {
        group->state = cml_calloc((size_t)group->num_parameters, sizeof(OptimizerParamState*));
        if (!group->state) {
            LOG_ERROR("Failed to allocate %s state", name);
            return -1;
        }
    }
    OptimizerParamState* st = group->state[idx];
    if (!st) {
        st = cml_calloc(1, sizeof(OptimizerParamState));
        if (!st) {
            LOG_ERROR("Failed to allocate %s state for parameter %d", name, idx);
            return -1;
        }
        group->state[idx] = st;
    }
    Parameter* param                        = group->parameters ? group->parameters[idx] : NULL;
    Tensor* loaded[OPTIM_STATE_MAX_TENSORS] = {0};
    for (int k = 0; k < count; k++) {
        loaded[k] = read_state_tensor(file, param);
        if (!loaded[k]) {
            LOG_ERROR("Failed to read %s state for parameter %d", name, idx);
            for (int j = 0; j < k; j++)
                tensor_free(loaded[j]);
            return -1;
        }
    }
    for (int k = 0; k < OPTIM_STATE_MAX_TENSORS; k++) {
        if (st->buf[k])
            tensor_free(st->buf[k]);
        st->buf[k] = loaded[k];
    }
    return 0;
}

/**
 * Restore optimizer hyperparameters, step counts, and per-parameter state from a
 * "CMLO" stream, lazily allocating the state arrays and warning on name/count mismatches.
 * @param optimizer (Optimizer*)
 * @param file (FILE*)
 * @return (int)
 */
int optimizer_load_stream(Optimizer* optimizer, FILE* file) {
    if (!optimizer || !file) {
        LOG_ERROR("Invalid arguments to optimizer_load_stream");
        return -1;
    }
    char magic[5] = {0};
    if (fread(magic, 1, 4, file) != 4) {
        LOG_ERROR("Failed to read magic number");
        return -1;
    }

    if (strncmp(magic, OPTIMIZER_MAGIC, 4) != 0) {
        LOG_ERROR("Invalid magic number: expected %s, got %.4s", OPTIMIZER_MAGIC, magic);
        return -1;
    }
    uint8_t version;
    if (fread(&version, 1, 1, file) != 1) {
        LOG_ERROR("Failed to read version");
        return -1;
    }

    if (version != 1 && version != OPTIMIZER_VERSION) {
        LOG_ERROR("Unsupported version: %d (expected %d)", version, OPTIMIZER_VERSION);
        return -1;
    }
    int32_t name_len_int;
    if (fread(&name_len_int, sizeof(int32_t), 1, file) != 1) {
        LOG_ERROR("Failed to read name length");
        return -1;
    }
    int name_len = (int)name_len_int;
    if (name_len < 0) {
        LOG_ERROR("Invalid optimizer name length");
        return -1;
    }
    if (name_len > 0) {
        char* saved_name = cml_malloc((size_t)name_len + 1);
        if (!saved_name) {
            LOG_ERROR("Failed to allocate name buffer");
            return -1;
        }

        if (fread(saved_name, 1, (size_t)name_len, file) != (size_t)name_len) {
            LOG_ERROR("Failed to read optimizer name");
            cml_free(saved_name);
            return -1;
        }
        saved_name[name_len] = '\0';

        if (optimizer->name && strcmp(optimizer->name, saved_name) != 0) {
            LOG_WARNING("Optimizer name mismatch: saved=%s, current=%s", saved_name,
                        optimizer->name);
        }

        cml_free(saved_name);
    }
    int32_t num_groups_int;
    if (fread(&num_groups_int, sizeof(int32_t), 1, file) != 1) {
        LOG_ERROR("Failed to read number of parameter groups");
        return -1;
    }
    int num_groups = (int)num_groups_int;

    if (num_groups != optimizer->num_param_groups) {
        LOG_WARNING("Parameter group count mismatch: saved=%d, current=%d", num_groups,
                    optimizer->num_param_groups);
    }
    int groups_to_load =
        num_groups < optimizer->num_param_groups ? num_groups : optimizer->num_param_groups;
    uint8_t kind = optimizer_state_type(optimizer);
    int count    = state_tensor_count(kind, optimizer->amsgrad);
    for (int g = 0; g < groups_to_load; g++) {
        ParameterGroup* group = &optimizer->param_groups[g];
        float saved_lr, saved_weight_decay, saved_momentum, saved_beta1, saved_beta2, saved_epsilon;
        if (fread(&saved_lr, sizeof(float), 1, file) != 1 ||
            fread(&saved_weight_decay, sizeof(float), 1, file) != 1 ||
            fread(&saved_momentum, sizeof(float), 1, file) != 1 ||
            fread(&saved_beta1, sizeof(float), 1, file) != 1 ||
            fread(&saved_beta2, sizeof(float), 1, file) != 1 ||
            fread(&saved_epsilon, sizeof(float), 1, file) != 1) {
            LOG_ERROR("Failed to read hyperparameters for group %d", g);
            return -1;
        }
        group->lr           = saved_lr;
        group->weight_decay = saved_weight_decay;
        group->momentum     = saved_momentum;
        group->beta1        = saved_beta1;
        group->beta2        = saved_beta2;
        group->epsilon      = saved_epsilon;
        int32_t step_count_int;
        if (fread(&step_count_int, sizeof(int32_t), 1, file) != 1) {
            LOG_ERROR("Failed to read step count for group %d", g);
            return -1;
        }
        group->step_count = (int)step_count_int;
        int32_t num_params_int;
        if (fread(&num_params_int, sizeof(int32_t), 1, file) != 1) {
            LOG_ERROR("Failed to read number of parameters for group %d", g);
            return -1;
        }
        int num_params = (int)num_params_int;
        if (num_params < 0) {
            LOG_ERROR("Invalid parameter count for group %d", g);
            return -1;
        }

        if (num_params != group->num_parameters) {
            LOG_WARNING("Parameter count mismatch for group %d: saved=%d, current=%d", g,
                        num_params, group->num_parameters);
        }
        for (int i = 0; i < num_params; i++) {
            int32_t param_idx;
            if (fread(&param_idx, sizeof(int32_t), 1, file) != 1) {
                LOG_ERROR("Failed to read parameter index");
                return -1;
            }
            uint8_t state_type;
            uint8_t saved_count = 0;
            if (fread(&state_type, 1, 1, file) != 1) {
                LOG_ERROR("Failed to read state type");
                return -1;
            }
            int stored = state_tensor_count(state_type, optimizer->amsgrad);
            if (version >= 2 && state_type != OPTIMIZER_STATE_NONE) {
                if (fread(&saved_count, 1, 1, file) != 1 || saved_count > OPTIM_STATE_MAX_TENSORS) {
                    LOG_ERROR("Failed to read state tensor count");
                    return -1;
                }
                stored = saved_count;
            }
            bool restore = param_idx >= 0 && param_idx < group->num_parameters &&
                           state_type != OPTIMIZER_STATE_NONE && state_type == kind;
            int take = restore ? (stored < count ? stored : count) : 0;
            if (!restore && state_type != OPTIMIZER_STATE_NONE)
                LOG_WARNING("Skipping state type %d for parameter %d", state_type, param_idx);
            if (restore && read_param_state(group, param_idx, take, optimizer->name, file) != 0)
                return -1;
            if (skip_state_payload(file, stored - take) != 0)
                return -1;
        }
    }

    return 0;
}

/**
 * Load an optimizer from a file via optimizer_load_stream.
 * @param optimizer (Optimizer*)
 * @param filepath (const char*)
 * @return (int)
 */
int optimizer_load(Optimizer* optimizer, const char* filepath) {
    if (!optimizer || !filepath) {
        LOG_ERROR("Invalid arguments to optimizer_load");
        return -1;
    }

    FILE* file = fopen(filepath, "rb");
    if (!file) {
        LOG_ERROR("Failed to open file for reading: %s", filepath);
        return -1;
    }

    int result = optimizer_load_stream(optimizer, file);
    fclose(file);

    if (result == 0) {
    }

    return result;
}
