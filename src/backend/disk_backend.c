#include "backend/disk_backend.h"
#include "core/serialization.h"
#include "backend/device.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>

#include "alloc/cml_allocator.h"

#ifndef _WIN32
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#define HAS_MMAP 1
#else
#define HAS_MMAP 0
#endif

/**
 * Helper: construct file path for a tensor
 * @param backend (const CMLDiskBackend*)
 * @param name (const char*)
 * @return (char*)
 */
static char* make_tensor_path(const CMLDiskBackend* backend, const char* name) {
    size_t len = strlen(backend->base_path) + strlen(name) + 16;
    char* path = (char*)cml_malloc(len);
    if (!path)
        return NULL;
    snprintf(path, len, "%s/%s.cml_tensor", backend->base_path, name);
    return path;
}

typedef struct {
    char magic[8];
    int32_t ndim;
    int32_t dtype;
    int32_t shape[8];
    uint64_t data_size;
} DiskTensorHeader;

/**
 * Validate an untrusted header: ndim, dtype, positive dims, and data_size == numel * elem_size.
 * @param hdr (const DiskTensorHeader*)
 * @return (int)
 */
static int disk_header_valid(const DiskTensorHeader* hdr) {
    if (memcmp(hdr->magic, "CMLTENS", 8) != 0 || hdr->ndim <= 0 || hdr->ndim > 8)
        return 0;
    if (hdr->dtype < 0 || hdr->dtype > (int32_t)DTYPE_COMPLEX128)
        return 0;
    uint64_t bytes = cml_dtype_size((DType)hdr->dtype);
    if (bytes == 0)
        return 0;
    for (int i = 0; i < hdr->ndim; i++) {
        if (hdr->shape[i] <= 0 || bytes > UINT64_MAX / (uint64_t)hdr->shape[i])
            return 0;
        bytes *= (uint64_t)hdr->shape[i];
    }
    return bytes == hdr->data_size && hdr->data_size <= (uint64_t)(SIZE_MAX - sizeof(*hdr));
}

#ifdef CML_HAS_IO_URING
#include <liburing.h>

#define CML_URING_DEPTH 32

typedef struct {
    struct io_uring ring;
    int pending_fds[CML_URING_DEPTH];
    size_t pending_size[CML_URING_DEPTH];
    int num_pending;
} DiskUring;
#endif

/**
 * Create a disk backend rooted at base_path; for async mode, set up the
 * io_uring ring when available, otherwise warn and fall back to sync reads.
 * @param base_path (const char*)
 * @param mode (CMLDiskIOMode)
 * @return (CMLDiskBackend*)
 */
CMLDiskBackend* cml_disk_backend_create(const char* base_path, CMLDiskIOMode mode) {
    if (!base_path)
        return NULL;

    CMLDiskBackend* b = (CMLDiskBackend*)cml_calloc(1, sizeof(CMLDiskBackend));
    if (!b)
        return NULL;

    b->base_path = cml_strdup(base_path);
    if (!b->base_path) {
        cml_free(b);
        return NULL;
    }

    b->io_mode      = mode;
    b->read_only    = false;
    b->has_io_uring = false;
    b->ring         = NULL;

    if (mode == CML_DISK_ASYNC) {
#ifdef CML_HAS_IO_URING
        DiskUring* u = (DiskUring*)cml_calloc(1, sizeof(DiskUring));
        if (u && io_uring_queue_init(CML_URING_DEPTH, &u->ring, 0) == 0) {
            b->ring         = u;
            b->has_io_uring = true;
        } else {
            cml_free(u);
            LOG_WARNING("cml_disk_backend_create: io_uring_queue_init failed; "
                        "reads run synchronously");
        }
#else
        LOG_WARNING("cml_disk_backend_create: CML_DISK_ASYNC requested but "
                    "io_uring support was not compiled in; reads run synchronously");
#endif
    }

    return b;
}

/**
 * Close any pending io_uring fds, tear down the ring, and free the backend.
 * @param backend (CMLDiskBackend*)
 * @return (void)
 */
void cml_disk_backend_free(CMLDiskBackend* backend) {
    if (!backend)
        return;
#ifdef CML_HAS_IO_URING
    if (backend->has_io_uring && backend->ring) {
        DiskUring* u = (DiskUring*)backend->ring;
        for (int i = 0; i < u->num_pending; i++)
            if (u->pending_fds[i] >= 0)
                close(u->pending_fds[i]);
        io_uring_queue_exit(&u->ring);
        cml_free(u);
    }
#endif
    cml_free(backend->base_path);
    cml_free(backend);
}

/**
 * Atomically write a host tensor (executed and densified) to "<name>.cml_tensor": header plus raw
 * dtype bytes.
 * @param backend (CMLDiskBackend*)
 * @param name (const char*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_disk_save_tensor(CMLDiskBackend* backend, const char* name, Tensor* tensor) {
    if (!backend || !name || !tensor || backend->read_only || tensor->ndim <= 0 || tensor->ndim > 8)
        return -1;

    if (!device_is_host(tensor->device))
        return -1;
    Tensor* dense = tensor_dense(tensor);
    if (!dense)
        return -1;
    char* path = make_tensor_path(backend, name);
    FILE* f    = path ? cml_atomic_open(path) : NULL;
    if (!f) {
        cml_free(path);
        if (dense != tensor)
            tensor_free(dense);
        return -1;
    }

    DiskTensorHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "CMLTENS", 8);
    hdr.ndim  = tensor->ndim;
    hdr.dtype = (int32_t)tensor->dtype;
    for (int i = 0; i < tensor->ndim && i < 8; i++)
        hdr.shape[i] = tensor->shape[i];
    size_t elem_size = cml_dtype_size(tensor->dtype);
    hdr.data_size    = tensor->numel * elem_size;

    bool ok =
        fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
        (tensor->numel == 0 || fwrite(dense->data, elem_size, tensor->numel, f) == tensor->numel);
    if (dense != tensor)
        tensor_free(dense);
    int rc = cml_atomic_commit(f, path, ok);
    cml_free(path);
    if (!ok || rc != 0)
        return -1;

    backend->bytes_written += sizeof(hdr) + hdr.data_size;
    backend->num_writes++;
    return 0;
}

/**
 * Load a tensor saved by cml_disk_save_tensor, validating the header and
 * honoring the recorded dtype.
 * @param backend (CMLDiskBackend*)
 * @param name (const char*)
 * @return (Tensor*)
 */
Tensor* cml_disk_load_tensor(CMLDiskBackend* backend, const char* name) {
    if (!backend || !name)
        return NULL;

    char* path = make_tensor_path(backend, name);
    if (!path)
        return NULL;

    FILE* f = fopen(path, "rb");
    cml_free(path);
    if (!f)
        return NULL;

    DiskTensorHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    if (!disk_header_valid(&hdr)) {
        fclose(f);
        return NULL;
    }

    DType dtype      = (DType)hdr.dtype;
    size_t elem_size = cml_dtype_size(dtype);

    int shape[8];
    for (int i = 0; i < hdr.ndim && i < 8; i++)
        shape[i] = hdr.shape[i];

    TensorConfig tc = {.dtype = dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t       = tensor_empty(shape, hdr.ndim, &tc);
    if (!t) {
        fclose(f);
        return NULL;
    }

    size_t elements = hdr.data_size / elem_size;
    if (elements != t->numel) {
        tensor_free(t);
        fclose(f);
        return NULL;
    }
    if (t->data && elements > 0) {
        size_t read = fread(t->data, elem_size, elements, f);
        if (read != elements) {
            tensor_free(t);
            fclose(f);
            return NULL;
        }
    }

    fclose(f);

    backend->bytes_read += sizeof(hdr) + hdr.data_size;
    backend->num_reads++;
    return t;
}

/**
 * Open a saved tensor as a lazily-mapped CMLDiskTensor, mmap'ing the file where
 * supported and recording metadata for a stdio fallback otherwise.
 * @param backend (CMLDiskBackend*)
 * @param name (const char*)
 * @return (CMLDiskTensor*)
 */
CMLDiskTensor* cml_disk_mmap_tensor(CMLDiskBackend* backend, const char* name) {
    if (!backend || !name)
        return NULL;

    char* path = make_tensor_path(backend, name);
    if (!path)
        return NULL;

    DiskTensorHeader hdr;
    FILE* f   = fopen(path, "rb");
    int valid = f && fread(&hdr, sizeof(hdr), 1, f) == 1 && disk_header_valid(&hdr);
    if (valid && (fseek(f, 0, SEEK_END) != 0 || ftell(f) < 0 ||
                  (uint64_t)ftell(f) < sizeof(hdr) + hdr.data_size))
        valid = 0;
    if (f)
        fclose(f);
    if (!valid) {
        cml_free(path);
        return NULL;
    }

    CMLDiskTensor* dt = (CMLDiskTensor*)cml_calloc(1, sizeof(CMLDiskTensor));
    if (!dt) {
        cml_free(path);
        return NULL;
    }
    dt->file_path   = path;
    dt->ndim        = hdr.ndim;
    dt->dtype       = (DType)hdr.dtype;
    dt->data_size   = hdr.data_size;
    dt->file_offset = sizeof(hdr);
    for (int i = 0; i < hdr.ndim && i < 8; i++)
        dt->shape[i] = hdr.shape[i];

#if HAS_MMAP
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        size_t total_size = sizeof(hdr) + hdr.data_size;
        void* addr        = mmap(NULL, total_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (addr != MAP_FAILED) {
            dt->mmap_addr = addr;
            dt->mmap_len  = total_size;
            dt->is_mapped = true;
            backend->num_mmaps++;
        }
    }
#endif

    return dt;
}

/**
 * Read a byte range from a disk tensor, from the mapping or via stdio fallback.
 * @param dt (CMLDiskTensor*)
 * @param buffer (void*)
 * @param offset (size_t)
 * @param size (size_t)
 * @return (int)
 */
int cml_disk_tensor_read(CMLDiskTensor* dt, void* buffer, size_t offset, size_t size) {
    if (!dt || !buffer)
        return -1;

    if (dt->is_mapped && dt->mmap_addr) {
        char* data_start = (char*)dt->mmap_addr + dt->file_offset;
        if (size > dt->data_size || offset > dt->data_size - size)
            return -1;
        memcpy(buffer, data_start + offset, size);
        return 0;
    }

    if (size > dt->data_size || offset > dt->data_size - size)
        return -1;
    FILE* f = fopen(dt->file_path, "rb");
    if (!f)
        return -1;
    if (fseek(f, (long)(dt->file_offset + offset), SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    size_t read_count = fread(buffer, 1, size, f);
    fclose(f);
    return read_count == size ? 0 : -1;
}

/**
 * Unmap a disk tensor's memory mapping if one is active.
 * @param dt (CMLDiskTensor*)
 * @return (void)
 */
void cml_disk_tensor_unmap(CMLDiskTensor* dt) {
    if (!dt)
        return;
#if HAS_MMAP
    if (dt->is_mapped && dt->mmap_addr) {
        munmap(dt->mmap_addr, dt->mmap_len);
        dt->mmap_addr = NULL;
        dt->is_mapped = false;
    }
#endif
}

/**
 * Unmap and free a disk tensor and its path string.
 * @param dt (CMLDiskTensor*)
 * @return (void)
 */
void cml_disk_tensor_free(CMLDiskTensor* dt) {
    if (!dt)
        return;
    cml_disk_tensor_unmap(dt);
    cml_free(dt->file_path);
    cml_free(dt);
}

/**
 * Materialize a disk tensor into an in-memory Tensor, copying its data.
 * @param dt (CMLDiskTensor*)
 * @return (Tensor*)
 */
Tensor* cml_disk_tensor_to_tensor(CMLDiskTensor* dt) {
    if (!dt)
        return NULL;

    TensorConfig dtc = {
        .dtype = dt->dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(dt->shape, dt->ndim, &dtc);
    if (!t)
        return NULL;

    if (dt->data_size != t->numel * cml_dtype_size(dt->dtype) ||
        (dt->data_size > 0 &&
         (!t->data || cml_disk_tensor_read(dt, t->data, 0, dt->data_size) != 0))) {
        tensor_free(t);
        return NULL;
    }
    return t;
}

/**
 * Queue an async read of a saved tensor's data via io_uring, or read it
 * synchronously when io_uring is unavailable.
 * @param backend (CMLDiskBackend*)
 * @param name (const char*)
 * @param buffer (void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_disk_async_read(CMLDiskBackend* backend, const char* name, void* buffer, size_t size) {
    if (!backend || !name || !buffer)
        return -1;

#ifdef CML_HAS_IO_URING
    if (backend->has_io_uring && backend->ring) {
        DiskUring* u = (DiskUring*)backend->ring;
        if (u->num_pending >= CML_URING_DEPTH && cml_disk_wait(backend) != 0)
            return -1;

        char* path = make_tensor_path(backend, name);
        if (!path)
            return -1;
        int fd = open(path, O_RDONLY);
        cml_free(path);
        if (fd < 0)
            return -1;

        struct io_uring_sqe* sqe = io_uring_get_sqe(&u->ring);
        if (!sqe) {
            io_uring_submit(&u->ring);
            sqe = io_uring_get_sqe(&u->ring);
            if (!sqe) {
                close(fd);
                return -1;
            }
        }

        int slot              = u->num_pending++;
        u->pending_fds[slot]  = fd;
        u->pending_size[slot] = size;
        io_uring_prep_read(sqe, fd, buffer, (unsigned)size,
                           (unsigned long long)sizeof(DiskTensorHeader));
        io_uring_sqe_set_data64(sqe, (unsigned long long)slot);
        io_uring_submit(&u->ring);
        return 0;
    }
#endif

    char* path = make_tensor_path(backend, name);
    if (!path)
        return -1;

    FILE* f = fopen(path, "rb");
    cml_free(path);
    if (!f)
        return -1;

    if (fseek(f, (long)sizeof(DiskTensorHeader), SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    size_t read_count = fread(buffer, 1, size, f);
    fclose(f);

    backend->bytes_read += read_count;
    backend->num_reads++;
    return read_count == size ? 0 : -1;
}

/**
 * Block until all outstanding io_uring reads complete, detecting short reads;
 * a no-op on the synchronous path.
 * @param backend (CMLDiskBackend*)
 * @return (int)
 */
int cml_disk_wait(CMLDiskBackend* backend) {
    if (!backend)
        return -1;

#ifdef CML_HAS_IO_URING
    if (backend->has_io_uring && backend->ring) {
        DiskUring* u    = (DiskUring*)backend->ring;
        int rc          = 0;
        int outstanding = u->num_pending;
        for (int done = 0; done < outstanding; done++) {
            struct io_uring_cqe* cqe = NULL;
            int r;
            while ((r = io_uring_peek_cqe(&u->ring, &cqe)) == -EAGAIN) {
                r = io_uring_submit_and_wait(&u->ring, 1);
                if (r < 0 && r != -EINTR && r != -EAGAIN && r != -EBUSY)
                    break;
            }
            if (r < 0 || !cqe) {
                rc = -1;
                break;
            }
            unsigned long long slot = io_uring_cqe_get_data64(cqe);
            int res                 = cqe->res;
            io_uring_cqe_seen(&u->ring, cqe);

            if (slot < (unsigned long long)CML_URING_DEPTH) {
                if (u->pending_fds[slot] >= 0) {
                    close(u->pending_fds[slot]);
                    u->pending_fds[slot] = -1;
                }
                if (res < 0 || (size_t)res != u->pending_size[slot])
                    rc = -1;
                else {
                    backend->bytes_read += (uint64_t)res;
                    backend->num_reads++;
                }
            }
        }
        u->num_pending = 0;
        return rc;
    }
#endif

    return 0;
}

/**
 * Report cumulative read/write byte and operation counters via out-params.
 * @param backend (const CMLDiskBackend*)
 * @param bytes_read (uint64_t*)
 * @param bytes_written (uint64_t*)
 * @param num_reads (uint64_t*)
 * @param num_writes (uint64_t*)
 * @return (void)
 */
void cml_disk_backend_stats(const CMLDiskBackend* backend, uint64_t* bytes_read,
                            uint64_t* bytes_written, uint64_t* num_reads, uint64_t* num_writes) {
    if (!backend)
        return;
    if (bytes_read)
        *bytes_read = backend->bytes_read;
    if (bytes_written)
        *bytes_written = backend->bytes_written;
    if (num_reads)
        *num_reads = backend->num_reads;
    if (num_writes)
        *num_writes = backend->num_writes;
}

/**
 * Print the disk backend's configuration and I/O statistics.
 * @param backend (const CMLDiskBackend*)
 * @return (void)
 */
void cml_disk_backend_print(const CMLDiskBackend* backend) {
    if (!backend) {
        printf("DiskBackend: NULL\n");
        return;
    }

    const char* mode_str;
    switch (backend->io_mode) {
    case CML_DISK_SYNC:
        mode_str = "sync";
        break;
    case CML_DISK_MMAP:
        mode_str = "mmap";
        break;
    case CML_DISK_ASYNC:
        mode_str = "async";
        break;
    default:
        mode_str = "unknown";
        break;
    }

    printf("Disk Backend\n");
    printf("Path: %s\n", backend->base_path);
    printf("Mode: %s\n", mode_str);
    printf("Read-only: %s\n", backend->read_only ? "yes" : "no");
    printf("io_uring: %s\n", backend->has_io_uring ? "yes" : "no");
    printf("Statistics:\n");
    printf("  Reads: %lu (%.1f MB)\n", (unsigned long)backend->num_reads,
           (double)backend->bytes_read / (1024.0 * 1024.0));
    printf("  Writes: %lu (%.1f MB)\n", (unsigned long)backend->num_writes,
           (double)backend->bytes_written / (1024.0 * 1024.0));
    printf("  Mmaps: %lu\n", (unsigned long)backend->num_mmaps);
    printf("\n");
}
