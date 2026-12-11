#include "core/tinyfs.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#endif
#include "alloc/cml_allocator.h"
#include "core/serialization.h"

/**
 * Create a sharded tensor store rooted at base_path; shard paths are precomputed.
 * @param base_path (const char*)
 * @param num_shards (int)
 * @param shard_size (size_t)
 * @return (CMLTinyFS*)
 */
CMLTinyFS* cml_tinyfs_create(const char* base_path, int num_shards, size_t shard_size) {
    if (!base_path || num_shards < 1 || num_shards > CML_TINYFS_MAX_SHARDS)
        return NULL;

    CMLTinyFS* fs = (CMLTinyFS*)cml_calloc(1, sizeof(CMLTinyFS));
    if (!fs)
        return NULL;

    strncpy(fs->base_path, base_path, sizeof(fs->base_path) - 1);
    fs->num_shards         = num_shards;
    fs->shard_size         = shard_size;
    fs->replication_factor = 1;
    fs->initialized        = true;

    for (int i = 0; i < num_shards; i++) {
        snprintf(fs->shards[i].path, sizeof(fs->shards[i].path), "%s/shard_%03d.bin", base_path, i);
        fs->shards[i].shard_id  = i;
        fs->shards[i].is_remote = false;
    }

    return fs;
}

/**
 * Free the filesystem handle (on-disk shard files are left untouched).
 * @param fs (CMLTinyFS*)
 * @return (void)
 */
void cml_tinyfs_free(CMLTinyFS* fs) { cml_free(fs); }

/**
 * Serialize a tensor (ndim, shape, dtype, raw data) to a ".tfs" file; -1 on error.
 * @param fs (CMLTinyFS*)
 * @param name (const char*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_tinyfs_store(CMLTinyFS* fs, const char* name, Tensor* tensor) {
    if (!fs || !fs->initialized || !name || !tensor)
        return -1;

    if (tensor->ndim <= 0 || tensor->ndim > 8 || !device_is_host(tensor->device))
        return -1;
    size_t data_size = 0;
    if (!tensor_nbytes_checked(tensor->numel, tensor->dtype, &data_size))
        return -1;
    Tensor* src = tensor_dense(tensor);
    if (!src || !src->data) {
        if (src && src != tensor)
            tensor_free(src);
        return -1;
    }

    unsigned hash = 0;
    for (const char* p = name; *p; p++)
        hash = hash * 31 + (unsigned)*p;
    int shard_id = (int)(hash % (unsigned)fs->num_shards);

    char path[512];
    snprintf(path, sizeof(path), "%s/%s.tfs", fs->shards[shard_id].path, name);

    char actual_path[512];
    snprintf(actual_path, sizeof(actual_path), "%s/%s.tfs", fs->base_path, name);

    FILE* f = cml_atomic_open(actual_path);
    if (!f) {
        if (src != tensor)
            tensor_free(src);
        return -1;
    }

    int dtype = (int)tensor->dtype;
    bool ok   = fwrite(&tensor->ndim, sizeof(int), 1, f) == 1 &&
              fwrite(tensor->shape, sizeof(int), (size_t)tensor->ndim, f) == (size_t)tensor->ndim &&
              fwrite(&dtype, sizeof(int), 1, f) == 1 &&
              fwrite(&data_size, sizeof(size_t), 1, f) == 1 &&
              fwrite(src->data, 1, data_size, f) == data_size;
    if (src != tensor)
        tensor_free(src);
    if (cml_atomic_commit(f, actual_path, ok) != 0)
        return -1;
    fs->shards[shard_id].size += data_size;
    return 0;
}

/**
 * Load a tensor previously stored under `name`; NULL on missing or malformed file.
 * @param fs (CMLTinyFS*)
 * @param name (const char*)
 * @return (Tensor*)
 */
Tensor* cml_tinyfs_load(CMLTinyFS* fs, const char* name) {
    if (!fs || !fs->initialized || !name)
        return NULL;

    char path[512];
    snprintf(path, sizeof(path), "%s/%s.tfs", fs->base_path, name);

    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;

    int ndim;
    if (fread(&ndim, sizeof(int), 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    if (ndim <= 0 || ndim > 8) {
        fclose(f);
        return NULL;
    }

    int shape[8];
    if (fread(shape, sizeof(int), (size_t)ndim, f) != (size_t)ndim) {
        fclose(f);
        return NULL;
    }

    int dtype;
    if (fread(&dtype, sizeof(int), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    size_t data_size;
    if (fread(&data_size, sizeof(size_t), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    size_t numel = 0, nbytes = 0;
    if (dtype < 0 || !tensor_numel_checked(shape, ndim, &numel) ||
        !tensor_nbytes_checked(numel, (DType)dtype, &nbytes) || nbytes != data_size) {
        fclose(f);
        return NULL;
    }

    TensorConfig tc = {
        .dtype = (DType)dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(shape, ndim, &tc);
    if (!t) {
        fclose(f);
        return NULL;
    }

    if (data_size > 0 && (!t->data || fread(t->data, 1, data_size, f) != data_size)) {
        fclose(f);
        tensor_free(t);
        return NULL;
    }

    fclose(f);
    return t;
}

/**
 * True if a tensor is stored under `name`.
 * @param fs (CMLTinyFS*)
 * @param name (const char*)
 * @return (bool)
 */
bool cml_tinyfs_exists(CMLTinyFS* fs, const char* name) {
    if (!fs || !name)
        return false;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.tfs", fs->base_path, name);
    FILE* f = fopen(path, "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

/**
 * Remove the stored tensor's file; returns remove()'s status.
 * @param fs (CMLTinyFS*)
 * @param name (const char*)
 * @return (int)
 */
int cml_tinyfs_delete(CMLTinyFS* fs, const char* name) {
    if (!fs || !name)
        return -1;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.tfs", fs->base_path, name);
    return remove(path);
}

/**
 * Returns the stored tensor names (the ".tfs" suffix stripped). Caller frees
 * each string and the array with cml_free. NULL with *count==0 when empty.
 * @param fs (CMLTinyFS*)
 * @param count (int*)
 * @return (char**)
 */
char** cml_tinyfs_list(CMLTinyFS* fs, int* count) {
    if (count)
        *count = 0;
    if (!fs || !fs->initialized || !count)
        return NULL;

    char** names = NULL;
    int n = 0, cap = 0;

#ifdef _WIN32
    char pattern[512];
    snprintf(pattern, sizeof(pattern), "%s\\*.tfs", fs->base_path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return NULL;
    do {
        const char* fname = fd.cFileName;
#else
    DIR* dir = opendir(fs->base_path);
    if (!dir)
        return NULL;
    struct dirent* ent;
    while ((ent = readdir(dir)) != NULL) {
        const char* fname = ent->d_name;
#endif
        size_t len = strlen(fname);
        if (len > 4 && strcmp(fname + len - 4, ".tfs") == 0) {
            if (n == cap) {
                int new_cap  = cap ? cap * 2 : 8;
                char** grown = (char**)cml_realloc(names, (size_t)new_cap * sizeof(char*));
                if (!grown)
                    goto fail;
                names = grown;
                cap   = new_cap;
            }
            char* name = (char*)cml_malloc(len - 3);
            if (!name)
                goto fail;
            memcpy(name, fname, len - 4);
            name[len - 4] = '\0';
            names[n++]    = name;
        }
#ifdef _WIN32
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    }
    closedir(dir);
#endif

    *count = n;
    return names;

fail:
#ifdef _WIN32
    FindClose(h);
#else
    closedir(dir);
#endif
    for (int i = 0; i < n; i++)
        cml_free(names[i]);
    cml_free(names);
    return NULL;
}

/**
 * Total bytes accounted across all shards.
 * @param fs (const CMLTinyFS*)
 * @return (size_t)
 */
size_t cml_tinyfs_used_bytes(const CMLTinyFS* fs) {
    if (!fs)
        return 0;
    size_t total = 0;
    for (int i = 0; i < fs->num_shards; i++)
        total += fs->shards[i].size;
    return total;
}

/**
 * Print a human-readable summary of the filesystem to stdout.
 * @param fs (const CMLTinyFS*)
 * @return (void)
 */
void cml_tinyfs_print(const CMLTinyFS* fs) {
    if (!fs) {
        printf("TinyFS: NULL\n");
        return;
    }
    printf("TinyFS\n");
    printf("Base path: %s\n", fs->base_path);
    printf("Shards: %d, Shard size: %zu bytes\n", fs->num_shards, fs->shard_size);
    printf("Replication: %d\n", fs->replication_factor);
    printf("Used: %zu bytes\n", cml_tinyfs_used_bytes(fs));
    printf("\n");
}
