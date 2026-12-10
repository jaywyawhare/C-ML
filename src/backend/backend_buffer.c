#include "backend/backend_buffer.h"
#include "backend/device.h"
#include "core/logging.h"
#include "tensor/tensor.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include "alloc/cml_allocator.h"

struct CMLBackendBufferType {
    const char* name;
    DeviceType device;
    size_t alignment;
    size_t max_size;
    bool is_host;

    CMLBackendBuffer_t (*alloc_buffer)(struct CMLBackendBufferType* buft, size_t size);
};

struct CMLBackendBuffer {
    CMLBackendBufferType_t type;
    void* base;
    size_t size;
    CMLBufferUsage usage;
    DeviceType device;
    bool owns_memory;
};

/**
 * Allocate a host-memory backend buffer wrapping a plain cml_malloc region.
 * @param buft (struct CMLBackendBufferType*)
 * @param size (size_t)
 * @return (CMLBackendBuffer_t)
 */
static CMLBackendBuffer_t cpu_buffer_alloc(struct CMLBackendBufferType* buft, size_t size) {
    (void)buft;
    void* ptr = cml_malloc(size);
    if (!ptr) {
        LOG_ERROR("Failed to allocate CPU buffer of size %zu", size);
        return NULL;
    }

    CMLBackendBuffer_t buffer = cml_malloc(sizeof(struct CMLBackendBuffer));
    if (!buffer) {
        cml_free(ptr);
        return NULL;
    }

    buffer->type        = (CMLBackendBufferType_t)buft;
    buffer->base        = ptr;
    buffer->size        = size;
    buffer->usage       = CML_BUFFER_USAGE_ANY;
    buffer->device      = DEVICE_CPU;
    buffer->owns_memory = true;

    return buffer;
}

/**
 * Allocate a CUDA device buffer via device_alloc, falling back to CPU if unavailable.
 * @param buft (struct CMLBackendBufferType*)
 * @param size (size_t)
 * @return (CMLBackendBuffer_t)
 */
static CMLBackendBuffer_t cuda_buffer_alloc(struct CMLBackendBufferType* buft, size_t size) {
    (void)buft;

    if (!device_cuda_available()) {
        LOG_WARNING("CUDA not available, falling back to CPU");
        return cpu_buffer_alloc(buft, size);
    }

    void* ptr = device_alloc(size, DEVICE_CUDA);
    if (!ptr) {
        LOG_ERROR("Failed to allocate CUDA buffer of size %zu", size);
        return NULL;
    }

    CMLBackendBuffer_t buffer = cml_malloc(sizeof(struct CMLBackendBuffer));
    if (!buffer) {
        device_free(ptr, DEVICE_CUDA);
        return NULL;
    }

    buffer->type        = (CMLBackendBufferType_t)buft;
    buffer->base        = ptr;
    buffer->size        = size;
    buffer->usage       = CML_BUFFER_USAGE_ANY;
    buffer->device      = DEVICE_CUDA;
    buffer->owns_memory = true;

    return buffer;
}

/**
 * Allocate a Metal (unified-memory) buffer via device_alloc, falling back to CPU.
 * @param buft (struct CMLBackendBufferType*)
 * @param size (size_t)
 * @return (CMLBackendBuffer_t)
 */
static CMLBackendBuffer_t metal_buffer_alloc(struct CMLBackendBufferType* buft, size_t size) {
    (void)buft;

    if (!device_metal_available()) {
        LOG_WARNING("Metal not available, falling back to CPU");
        return cpu_buffer_alloc(buft, size);
    }

    void* ptr = device_alloc(size, DEVICE_METAL);
    if (!ptr) {
        LOG_ERROR("Failed to allocate Metal buffer of size %zu", size);
        return NULL;
    }

    CMLBackendBuffer_t buffer = cml_malloc(sizeof(struct CMLBackendBuffer));
    if (!buffer) {
        device_free(ptr, DEVICE_METAL);
        return NULL;
    }

    buffer->type        = (CMLBackendBufferType_t)buft;
    buffer->base        = ptr;
    buffer->size        = size;
    buffer->usage       = CML_BUFFER_USAGE_ANY;
    buffer->device      = DEVICE_METAL;
    buffer->owns_memory = true;

    return buffer;
}

/**
 * Allocate a ROCm device buffer via device_alloc, falling back to CPU if unavailable.
 * @param buft (struct CMLBackendBufferType*)
 * @param size (size_t)
 * @return (CMLBackendBuffer_t)
 */
static CMLBackendBuffer_t rocm_buffer_alloc(struct CMLBackendBufferType* buft, size_t size) {
    (void)buft;

    if (!device_rocm_available()) {
        LOG_WARNING("ROCm not available, falling back to CPU");
        return cpu_buffer_alloc(buft, size);
    }

    void* ptr = device_alloc(size, DEVICE_ROCM);
    if (!ptr) {
        LOG_ERROR("Failed to allocate ROCm buffer of size %zu", size);
        return NULL;
    }

    CMLBackendBuffer_t buffer = cml_malloc(sizeof(struct CMLBackendBuffer));
    if (!buffer) {
        device_free(ptr, DEVICE_ROCM);
        return NULL;
    }

    buffer->type        = (CMLBackendBufferType_t)buft;
    buffer->base        = ptr;
    buffer->size        = size;
    buffer->usage       = CML_BUFFER_USAGE_ANY;
    buffer->device      = DEVICE_ROCM;
    buffer->owns_memory = true;

    return buffer;
}

static struct CMLBackendBufferType cpu_buffer_type = {.name         = "CPU",
                                                      .device       = DEVICE_CPU,
                                                      .alignment    = 16,
                                                      .max_size     = SIZE_MAX,
                                                      .is_host      = true,
                                                      .alloc_buffer = cpu_buffer_alloc};

static struct CMLBackendBufferType cuda_buffer_type = {.name         = "CUDA",
                                                       .device       = DEVICE_CUDA,
                                                       .alignment    = 256,
                                                       .max_size     = SIZE_MAX,
                                                       .is_host      = false,
                                                       .alloc_buffer = cuda_buffer_alloc};

static struct CMLBackendBufferType metal_buffer_type = {.name         = "Metal",
                                                        .device       = DEVICE_METAL,
                                                        .alignment    = 256,
                                                        .max_size     = SIZE_MAX,
                                                        .is_host      = true,
                                                        .alloc_buffer = metal_buffer_alloc};

static struct CMLBackendBufferType rocm_buffer_type = {.name         = "ROCm",
                                                       .device       = DEVICE_ROCM,
                                                       .alignment    = 256,
                                                       .max_size     = SIZE_MAX,
                                                       .is_host      = false,
                                                       .alloc_buffer = rocm_buffer_alloc};

/**
 * Map a device type to its static buffer-type descriptor; CPU for AUTO/unknown.
 * @param device (DeviceType)
 * @return (CMLBackendBufferType_t)
 */
static CMLBackendBufferType_t get_buffer_type_for_device(DeviceType device) {
    switch (device) {
    case DEVICE_CPU:
        return (CMLBackendBufferType_t)&cpu_buffer_type;
    case DEVICE_CUDA:
        return (CMLBackendBufferType_t)&cuda_buffer_type;
    case DEVICE_METAL:
        return (CMLBackendBufferType_t)&metal_buffer_type;
    case DEVICE_ROCM:
        return (CMLBackendBufferType_t)&rocm_buffer_type;
    case DEVICE_AUTO:
        return (CMLBackendBufferType_t)&cpu_buffer_type;
    default:
        return (CMLBackendBufferType_t)&cpu_buffer_type;
    }
}

/**
 * Human-readable name of a buffer type (e.g. "CPU", "CUDA").
 * @param buft (CMLBackendBufferType_t)
 * @return (const char*)
 */
const char* cml_backend_buffer_type_name(CMLBackendBufferType_t buft) {
    if (!buft)
        return "Unknown";
    return ((struct CMLBackendBufferType*)buft)->name;
}

/**
 * Allocate a buffer of the given type by invoking its alloc_buffer callback.
 * @param buft (CMLBackendBufferType_t)
 * @param size (size_t)
 * @return (CMLBackendBuffer_t)
 */
CMLBackendBuffer_t cml_backend_buffer_type_alloc_buffer(CMLBackendBufferType_t buft, size_t size) {
    if (!buft || size == 0)
        return NULL;
    return ((struct CMLBackendBufferType*)buft)
        ->alloc_buffer((struct CMLBackendBufferType*)buft, size);
}

/**
 * Required allocation alignment for the buffer type, in bytes.
 * @param buft (CMLBackendBufferType_t)
 * @return (size_t)
 */
size_t cml_backend_buffer_type_get_alignment(CMLBackendBufferType_t buft) {
    if (!buft)
        return 1;
    return ((struct CMLBackendBufferType*)buft)->alignment;
}

/**
 * Maximum single-allocation size supported by the buffer type.
 * @param buft (CMLBackendBufferType_t)
 * @return (size_t)
 */
size_t cml_backend_buffer_type_get_max_size(CMLBackendBufferType_t buft) {
    if (!buft)
        return 0;
    return ((struct CMLBackendBufferType*)buft)->max_size;
}

/**
 * Bytes needed to store a tensor in this buffer type, rounded up to its alignment.
 * @param buft (CMLBackendBufferType_t)
 * @param tensor (const Tensor*)
 * @return (size_t)
 */
size_t cml_backend_buffer_type_get_alloc_size(CMLBackendBufferType_t buft, const Tensor* tensor) {
    if (!buft || !tensor)
        return 0;
    size_t base_size = tensor->numel * cml_dtype_size(tensor->dtype);
    size_t alignment = ((struct CMLBackendBufferType*)buft)->alignment;
    return (base_size + alignment - 1) & ~(alignment - 1);
}

/**
 * True if this buffer type is host-accessible (CPU or unified memory).
 * @param buft (CMLBackendBufferType_t)
 * @return (bool)
 */
bool cml_backend_buffer_type_is_host(CMLBackendBufferType_t buft) {
    if (!buft)
        return false;
    return ((struct CMLBackendBufferType*)buft)->is_host;
}

/**
 * Device that backs this buffer type.
 * @param buft (CMLBackendBufferType_t)
 * @return (DeviceType)
 */
DeviceType cml_backend_buffer_type_get_device(CMLBackendBufferType_t buft) {
    if (!buft)
        return DEVICE_CPU;
    return ((struct CMLBackendBufferType*)buft)->device;
}

/**
 * Name of the buffer's type, or "NULL" for a null buffer.
 * @param buffer (CMLBackendBuffer_t)
 * @return (const char*)
 */
const char* cml_backend_buffer_name(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return "NULL";
    return cml_backend_buffer_type_name(buffer->type);
}

/**
 * Release a buffer and, when it owns its memory, the underlying device allocation.
 * @param buffer (CMLBackendBuffer_t)
 * @return (void)
 */
void cml_backend_buffer_free(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return;

    if (buffer->owns_memory && buffer->base) {
        device_free(buffer->base, buffer->device);
    }

    cml_free(buffer);
}

/**
 * Base pointer of the buffer's backing memory.
 * @param buffer (CMLBackendBuffer_t)
 * @return (void*)
 */
void* cml_backend_buffer_get_base(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return NULL;
    return buffer->base;
}

/**
 * Total size of the buffer in bytes.
 * @param buffer (CMLBackendBuffer_t)
 * @return (size_t)
 */
size_t cml_backend_buffer_get_size(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return 0;
    return buffer->size;
}

/**
 * Point a tensor at this buffer's memory (non-owning) after a size check.
 * @param buffer (CMLBackendBuffer_t)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_backend_buffer_init_tensor(CMLBackendBuffer_t buffer, Tensor* tensor) {
    if (!buffer || !tensor)
        return -1;

    size_t required_size = cml_backend_buffer_type_get_alloc_size(buffer->type, tensor);
    if (required_size > buffer->size) {
        LOG_ERROR("Buffer too small for tensor: need %zu, have %zu", required_size, buffer->size);
        return -1;
    }

    tensor->data      = buffer->base;
    tensor->device    = buffer->device;
    tensor->owns_data = false;

    return 0;
}

/**
 * Alignment of the buffer, from its type descriptor.
 * @param buffer (CMLBackendBuffer_t)
 * @return (size_t)
 */
size_t cml_backend_buffer_get_alignment(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return 1;
    return cml_backend_buffer_type_get_alignment(buffer->type);
}

/**
 * Maximum allocation size for the buffer, from its type descriptor.
 * @param buffer (CMLBackendBuffer_t)
 * @return (size_t)
 */
size_t cml_backend_buffer_get_max_size(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return 0;
    return cml_backend_buffer_type_get_max_size(buffer->type);
}

/**
 * Bytes this buffer would need to hold the given tensor.
 * @param buffer (CMLBackendBuffer_t)
 * @param tensor (const Tensor*)
 * @return (size_t)
 */
size_t cml_backend_buffer_get_alloc_size(CMLBackendBuffer_t buffer, const Tensor* tensor) {
    if (!buffer)
        return 0;
    return cml_backend_buffer_type_get_alloc_size(buffer->type, tensor);
}

/**
 * Fill the entire buffer with a byte value.
 * @param buffer (CMLBackendBuffer_t)
 * @param value (uint8_t)
 * @return (void)
 */
void cml_backend_buffer_clear(CMLBackendBuffer_t buffer, uint8_t value) {
    if (!buffer || !buffer->base)
        return;
    if (!cml_backend_buffer_is_host(buffer)) {
        LOG_ERROR("cml_backend_buffer_clear: %s buffer is not host-accessible",
                  cml_backend_buffer_name(buffer));
        return;
    }
    memset(buffer->base, value, buffer->size);
}

/**
 * True if the buffer's memory is host-accessible.
 * @param buffer (CMLBackendBuffer_t)
 * @return (bool)
 */
bool cml_backend_buffer_is_host(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return false;
    return buffer->device == DEVICE_CPU || cml_backend_buffer_type_is_host(buffer->type);
}

/**
 * Record the intended usage hint for the buffer.
 * @param buffer (CMLBackendBuffer_t)
 * @param usage (CMLBufferUsage)
 * @return (void)
 */
void cml_backend_buffer_set_usage(CMLBackendBuffer_t buffer, CMLBufferUsage usage) {
    if (!buffer)
        return;
    buffer->usage = usage;
}

/**
 * Current usage hint of the buffer.
 * @param buffer (CMLBackendBuffer_t)
 * @return (CMLBufferUsage)
 */
CMLBufferUsage cml_backend_buffer_get_usage(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return CML_BUFFER_USAGE_ANY;
    return buffer->usage;
}

/**
 * Type descriptor of the buffer.
 * @param buffer (CMLBackendBuffer_t)
 * @return (CMLBackendBufferType_t)
 */
CMLBackendBufferType_t cml_backend_buffer_get_type(CMLBackendBuffer_t buffer) {
    if (!buffer)
        return NULL;
    return buffer->type;
}

/**
 * Zero the buffer's contents.
 * @param buffer (CMLBackendBuffer_t)
 * @return (void)
 */
void cml_backend_buffer_reset(CMLBackendBuffer_t buffer) {
    if (buffer) {
        cml_backend_buffer_clear(buffer, 0);
    }
}

/**
 * Copy tensor data from src to dst across their devices via device_copy.
 * @param src (Tensor*)
 * @param dst (Tensor*)
 * @return (void)
 */
void cml_backend_tensor_copy(Tensor* src, Tensor* dst) {
    if (!src || !dst)
        return;

    size_t size = src->numel * cml_dtype_size(src->dtype);
    if (size > dst->numel * cml_dtype_size(dst->dtype)) {
        LOG_ERROR("cml_backend_tensor_copy: destination smaller than source");
        return;
    }

    int result = device_copy(dst->data, src->data, size, dst->device, src->device);
    if (result != 0) {
        LOG_ERROR("Failed to copy tensor between backends");
    }
}

/**
 * Public accessor for the static buffer-type descriptor of a device.
 * @param device (DeviceType)
 * @return (CMLBackendBufferType_t)
 */
CMLBackendBufferType_t cml_backend_buffer_type_for_device(DeviceType device) {
    return get_buffer_type_for_device(device);
}
