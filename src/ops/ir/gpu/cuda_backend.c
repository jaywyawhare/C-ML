#include "ops/ir/gpu/cuda_backend.h"
#include "ops/ir/process_replay.h"
#include "tensor/tensor.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef __linux__
#include <dlfcn.h>
#define CUDA_LIB_NAME "libcuda.so.1"
#define NVRTC_LIB_NAME "libnvrtc.so"
#elif defined(__APPLE__)
#define CUDA_LIB_NAME NULL
#define NVRTC_LIB_NAME NULL
#elif defined(_WIN32)
#include <windows.h>
#include "alloc/cml_allocator.h"
#define CUDA_LIB_NAME "nvcuda.dll"
#define NVRTC_LIB_NAME "nvrtc64_*.dll"
#endif

#define CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK 1
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

#define CUDA_SUCCESS 0
#define CUDA_KERNEL_CACHE_MAX 256

#ifdef __linux__
/**
 * dlopen a shared library by name; logs and returns NULL on failure.
 * @param name (const char*)
 * @return (void*)
 */
static void* load_library(const char* name) {
    void* lib = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        LOG_DEBUG("Failed to load %s: %s", name, dlerror());
    }
    return lib;
}

/**
 * Resolve a symbol from a loaded library handle.
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* get_symbol(void* lib, const char* name) { return dlsym(lib, name); }

/**
 * dlclose a library handle if non-NULL.
 * @param lib (void*)
 * @return (void)
 */
static void unload_library(void* lib) {
    if (lib)
        dlclose(lib);
}
#elif defined(_WIN32)
/**
 * LoadLibrary a DLL by name; logs and returns NULL on failure.
 * @param name (const char*)
 * @return (void*)
 */
static void* load_library(const char* name) {
    HMODULE lib = LoadLibraryA(name);
    if (!lib) {
        LOG_DEBUG("Failed to load %s: error %d", name, GetLastError());
    }
    return lib;
}

/**
 * Resolve a symbol from a loaded DLL handle.
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* get_symbol(void* lib, const char* name) {
    return (void*)GetProcAddress((HMODULE)lib, name);
}

/**
 * FreeLibrary a DLL handle if non-NULL.
 * @param lib (void*)
 * @return (void)
 */
static void unload_library(void* lib) {
    if (lib)
        FreeLibrary((HMODULE)lib);
}
#else
/**
 * Stub loader for platforms without CUDA: always fails.
 * @param name (const char*)
 * @return (void*)
 */
static void* load_library(const char* name) {
    (void)name;
    return NULL;
}
/**
 * Stub symbol resolver for unsupported platforms.
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* get_symbol(void* lib, const char* name) {
    (void)lib;
    (void)name;
    return NULL;
}
/**
 * Stub unloader for unsupported platforms.
 * @param lib (void*)
 * @return (void)
 */
static void unload_library(void* lib) { (void)lib; }
#endif

/**
 * Probe whether the CUDA driver is present by loading it and checking for cuInit.
 * @return (bool)
 */
bool cml_cuda_available(void) {
#if defined(__APPLE__)
    return false;
#else
    if (!CUDA_LIB_NAME)
        return false;

    void* lib = load_library(CUDA_LIB_NAME);
    if (!lib)
        return false;

    void* cuInit = get_symbol(lib, "cuInit");
    unload_library(lib);

    return cuInit != NULL;
#endif
}

/**
 * Kernel-cache compile hook: load PTX through the backend's driver entry points.
 * @param ctx (void*)
 * @param ptx (const char*)
 * @param kernel_name (const char*)
 * @return (void*)
 */
static void* cuda_cache_compile(void* ctx, const char* ptx, const char* kernel_name) {
    return cml_cuda_compile_ptx((CMLCUDABackend*)ctx, ptx, kernel_name);
}

/**
 * Kernel-cache release hook: unload the kernel's module.
 * @param ctx (void*)
 * @param kernel (void*)
 * @return (void)
 */
static void cuda_cache_release(void* ctx, void* kernel) {
    cml_cuda_kernel_free((CMLCUDABackend*)ctx, (CMLCUDAKernel*)kernel);
}

/**
 * Allocate a zeroed CUDA backend context (not yet initialized) with an empty kernel cache.
 * @return (CMLCUDABackend*)
 */
CMLCUDABackend* cml_cuda_backend_create(void) {
    CMLCUDABackend* backend = cml_calloc(1, sizeof(CMLCUDABackend));
    if (!backend) {
        LOG_ERROR("Failed to allocate CUDA backend");
        return NULL;
    }
    cml_ptx_cache_init(&backend->kernel_cache, cuda_cache_compile, cuda_cache_release, backend,
                       CUDA_KERNEL_CACHE_MAX);
    return backend;
}

/**
 * Load the CUDA driver (and optional NVRTC) libraries and bind their entry points.
 * Core driver symbols are required; event/async and NVRTC symbols are best-effort.
 * @param backend (CMLCUDABackend*)
 * @return (int)
 */
static int load_cuda_functions(CMLCUDABackend* backend) {
    if (!CUDA_LIB_NAME) {
        LOG_ERROR("CUDA not supported on this platform");
        return -1;
    }

    backend->cuda_lib = load_library(CUDA_LIB_NAME);
    if (!backend->cuda_lib) {
        LOG_ERROR("Failed to load CUDA driver library");
        return -1;
    }

#define LOAD_FUNC(name)                                                                            \
    backend->name = get_symbol(backend->cuda_lib, #name);                                          \
    if (!backend->name) {                                                                          \
        LOG_ERROR("Failed to load CUDA function: %s", #name);                                      \
        return -1;                                                                                 \
    }

    LOAD_FUNC(cuInit);
    LOAD_FUNC(cuDeviceGet);
    LOAD_FUNC(cuDeviceGetCount);
    LOAD_FUNC(cuDeviceGetName);
    LOAD_FUNC(cuDeviceTotalMem);
    LOAD_FUNC(cuDeviceGetAttribute);
    LOAD_FUNC(cuCtxCreate);
    LOAD_FUNC(cuCtxDestroy);
    LOAD_FUNC(cuCtxSetCurrent);
    LOAD_FUNC(cuModuleLoadData);
    LOAD_FUNC(cuModuleUnload);
    LOAD_FUNC(cuModuleGetFunction);
    LOAD_FUNC(cuLaunchKernel);
    LOAD_FUNC(cuMemAlloc);
    LOAD_FUNC(cuMemFree);
    LOAD_FUNC(cuMemcpyHtoD);
    LOAD_FUNC(cuMemcpyDtoH);
    LOAD_FUNC(cuMemcpyDtoD);
    LOAD_FUNC(cuStreamCreate);
    LOAD_FUNC(cuStreamDestroy);
    LOAD_FUNC(cuStreamSynchronize);
    LOAD_FUNC(cuCtxSynchronize);

#define LOAD_FUNC_OPTIONAL(name) backend->name = get_symbol(backend->cuda_lib, #name);

    LOAD_FUNC_OPTIONAL(cuEventCreate);
    LOAD_FUNC_OPTIONAL(cuEventDestroy);
    LOAD_FUNC_OPTIONAL(cuEventRecord);
    LOAD_FUNC_OPTIONAL(cuEventSynchronize);
    LOAD_FUNC_OPTIONAL(cuEventQuery);
    LOAD_FUNC_OPTIONAL(cuStreamWaitEvent);
    LOAD_FUNC_OPTIONAL(cuMemcpyHtoDAsync);
    LOAD_FUNC_OPTIONAL(cuMemcpyDtoHAsync);
    LOAD_FUNC_OPTIONAL(cuEventElapsedTime);

#undef LOAD_FUNC_OPTIONAL

#undef LOAD_FUNC

    if (NVRTC_LIB_NAME) {
        backend->nvrtc_lib = load_library(NVRTC_LIB_NAME);
        if (backend->nvrtc_lib) {
            backend->nvrtcCreateProgram  = get_symbol(backend->nvrtc_lib, "nvrtcCreateProgram");
            backend->nvrtcCompileProgram = get_symbol(backend->nvrtc_lib, "nvrtcCompileProgram");
            backend->nvrtcGetPTXSize     = get_symbol(backend->nvrtc_lib, "nvrtcGetPTXSize");
            backend->nvrtcGetPTX         = get_symbol(backend->nvrtc_lib, "nvrtcGetPTX");
            backend->nvrtcDestroyProgram = get_symbol(backend->nvrtc_lib, "nvrtcDestroyProgram");
            backend->nvrtcGetProgramLog  = get_symbol(backend->nvrtc_lib, "nvrtcGetProgramLog");
            backend->nvrtcGetProgramLogSize =
                get_symbol(backend->nvrtc_lib, "nvrtcGetProgramLogSize");
        }
    }

    return 0;
}

/**
 * Load CUDA, initialize the driver, select the device, query its properties, and
 * create a context and stream.
 * @param backend (CMLCUDABackend*)
 * @param device_ordinal (int)
 * @return (int)
 */
int cml_cuda_backend_init(CMLCUDABackend* backend, int device_ordinal) {
    if (!backend)
        return -1;

    if (backend->initialized)
        return 0;

    if (load_cuda_functions(backend) != 0) {
        return -1;
    }

    CUresult err = backend->cuInit(0);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuInit failed with error %d", err);
        return -1;
    }

    int device_count = 0;
    err              = backend->cuDeviceGetCount(&device_count);
    if (err != CUDA_SUCCESS || device_count == 0) {
        LOG_ERROR("No CUDA devices found");
        return -1;
    }

    if (device_ordinal >= device_count) {
        LOG_ERROR("Invalid device ordinal %d (only %d devices)", device_ordinal, device_count);
        return -1;
    }

    err = backend->cuDeviceGet(&backend->device, device_ordinal);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuDeviceGet failed");
        return -1;
    }

    backend->cuDeviceGetName(backend->device_name, sizeof(backend->device_name), backend->device);
    backend->cuDeviceTotalMem(&backend->total_memory, backend->device);
    backend->cuDeviceGetAttribute(&backend->compute_capability_major,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, backend->device);
    backend->cuDeviceGetAttribute(&backend->compute_capability_minor,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, backend->device);
    backend->cuDeviceGetAttribute(&backend->multiprocessor_count,
                                  CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, backend->device);
    backend->cuDeviceGetAttribute(&backend->max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, backend->device);

    LOG_INFO("CUDA device %d: %s", device_ordinal, backend->device_name);
    LOG_INFO("  Compute capability: %d.%d", backend->compute_capability_major,
             backend->compute_capability_minor);
    LOG_INFO("  Total memory: %.2f GB", backend->total_memory / (1024.0 * 1024.0 * 1024.0));
    LOG_INFO("  Multiprocessors: %d", backend->multiprocessor_count);

    err = backend->cuCtxCreate(&backend->context, 0, backend->device);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuCtxCreate failed with error %d", err);
        return -1;
    }

    err = backend->cuStreamCreate(&backend->stream, 0);
    if (err != CUDA_SUCCESS) {
        LOG_WARNING("cuStreamCreate failed, using default stream");
        backend->stream = NULL;
    }

    backend->initialized = true;
    return 0;
}

/**
 * Unload every cached module, destroy the stream and context, unload the CUDA/NVRTC
 * libraries, and free the backend context.
 * @param backend (CMLCUDABackend*)
 * @return (void)
 */
void cml_cuda_backend_free(CMLCUDABackend* backend) {
    if (!backend)
        return;

    cml_ptx_cache_clear(&backend->kernel_cache);

    if (backend->initialized) {
        if (backend->stream && backend->cuStreamDestroy) {
            backend->cuStreamDestroy(backend->stream);
        }
        if (backend->context && backend->cuCtxDestroy) {
            backend->cuCtxDestroy(backend->context);
        }
    }

    if (backend->nvrtc_lib) {
        unload_library(backend->nvrtc_lib);
    }
    if (backend->cuda_lib) {
        unload_library(backend->cuda_lib);
    }

    cml_free(backend);
}

/**
 * Return the number of CUDA devices, or -1 on error.
 * @param backend (CMLCUDABackend*)
 * @return (int)
 */
int cml_cuda_get_device_count(CMLCUDABackend* backend) {
    if (!backend || !backend->cuDeviceGetCount)
        return -1;

    int count    = 0;
    CUresult err = backend->cuDeviceGetCount(&count);
    return (err == CUDA_SUCCESS) ? count : -1;
}

/**
 * Load a PTX module and look up the named kernel function, returning a kernel with
 * default launch dims (1x1x1 grid, 256-thread block).
 * @param backend (CMLCUDABackend*)
 * @param ptx_code (const char*)
 * @param kernel_name (const char*)
 * @return (CMLCUDAKernel*)
 */
CMLCUDAKernel* cml_cuda_compile_ptx(CMLCUDABackend* backend, const char* ptx_code,
                                    const char* kernel_name) {
    if (!backend || !backend->initialized || !ptx_code || !kernel_name) {
        LOG_ERROR("Invalid arguments to cml_cuda_compile_ptx");
        return NULL;
    }

    CMLCUDAKernel* kernel = cml_calloc(1, sizeof(CMLCUDAKernel));
    if (!kernel) {
        LOG_ERROR("Failed to allocate CUDA kernel");
        return NULL;
    }

    CUresult err = backend->cuModuleLoadData(&kernel->module, ptx_code);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuModuleLoadData failed with error %d", err);
        cml_free(kernel);
        return NULL;
    }

    err = backend->cuModuleGetFunction(&kernel->function, kernel->module, kernel_name);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuModuleGetFunction failed for '%s' with error %d", kernel_name, err);
        backend->cuModuleUnload(kernel->module);
        cml_free(kernel);
        return NULL;
    }

    kernel->kernel_name = cml_strdup(kernel_name);

    kernel->grid_dim[0]  = 1;
    kernel->grid_dim[1]  = 1;
    kernel->grid_dim[2]  = 1;
    kernel->block_dim[0] = 256;
    kernel->block_dim[1] = 1;
    kernel->block_dim[2] = 1;

    return kernel;
}

/**
 * Compile CUDA C source to PTX with NVRTC (targeting the device's arch), record it
 * for process replay, then load it via cml_cuda_compile_ptx.
 * @param backend (CMLCUDABackend*)
 * @param cuda_code (const char*)
 * @param kernel_name (const char*)
 * @return (CMLCUDAKernel*)
 */
CMLCUDAKernel* cml_cuda_compile_source(CMLCUDABackend* backend, const char* cuda_code,
                                       const char* kernel_name) {
    if (!backend || !backend->initialized || !cuda_code || !kernel_name) {
        return NULL;
    }

    if (!backend->nvrtcCreateProgram || !backend->nvrtcCompileProgram ||
        !backend->nvrtcGetPTXSize || !backend->nvrtcGetPTX || !backend->nvrtcDestroyProgram) {
        LOG_ERROR("NVRTC not available for runtime compilation");
        return NULL;
    }

    void* prog = NULL;
    if (backend->nvrtcCreateProgram(&prog, cuda_code, "cml_kernel.cu", 0, NULL, NULL) != 0 ||
        !prog) {
        LOG_ERROR("nvrtcCreateProgram failed");
        return NULL;
    }

    char arch_flag[64];
    if (backend->compute_capability_major >= 10) {
        snprintf(arch_flag, sizeof(arch_flag), "--gpu-architecture=sm_%d%d",
                 backend->compute_capability_major, backend->compute_capability_minor);
    } else {
        snprintf(arch_flag, sizeof(arch_flag), "--gpu-architecture=compute_%d%d",
                 backend->compute_capability_major, backend->compute_capability_minor);
    }

    const char* options[] = {arch_flag, "-default-device"};
    int result            = backend->nvrtcCompileProgram(prog, 2, options);

    if (result != 0) {
        size_t log_size = 0;
        if (backend->nvrtcGetProgramLogSize && backend->nvrtcGetProgramLog &&
            backend->nvrtcGetProgramLogSize(prog, &log_size) == 0 && log_size > 1) {
            char* log = cml_malloc(log_size);
            if (log && backend->nvrtcGetProgramLog(prog, log) == 0) {
                log[log_size - 1] = '\0';
                LOG_ERROR("NVRTC compilation failed:\n%s", log);
            }
            cml_free(log);
        } else {
            LOG_ERROR("NVRTC compilation failed with error %d", result);
        }
        backend->nvrtcDestroyProgram(&prog);
        return NULL;
    }

    size_t ptx_size = 0;
    if (backend->nvrtcGetPTXSize(prog, &ptx_size) != 0 || ptx_size == 0) {
        LOG_ERROR("nvrtcGetPTXSize failed (no PTX for %s)", arch_flag);
        backend->nvrtcDestroyProgram(&prog);
        return NULL;
    }
    char* ptx = cml_malloc(ptx_size);
    if (!ptx || backend->nvrtcGetPTX(prog, ptx) != 0) {
        LOG_ERROR("nvrtcGetPTX failed");
        cml_free(ptx);
        backend->nvrtcDestroyProgram(&prog);
        return NULL;
    }
    backend->nvrtcDestroyProgram(&prog);

    cml_process_replay_record(kernel_name, ptx, ptx_size);

    CMLCUDAKernel* kernel = cml_cuda_compile_ptx(backend, ptx, kernel_name);
    cml_free(ptx);

    return kernel;
}

/**
 * Unload the kernel's module and free the kernel handle.
 * @param backend (CMLCUDABackend*)
 * @param kernel (CMLCUDAKernel*)
 * @return (void)
 */
void cml_cuda_kernel_free(CMLCUDABackend* backend, CMLCUDAKernel* kernel) {
    if (!backend || !kernel)
        return;

    if (kernel->module && backend->cuModuleUnload) {
        backend->cuModuleUnload(kernel->module);
    }
    cml_free(kernel->kernel_name);
    cml_free(kernel);
}

/**
 * Kernel for this PTX module and entry name from the backend's cache, JIT-loading it only the
 * first time; the backend owns it (never cml_cuda_kernel_free it).
 * @param backend (CMLCUDABackend*)
 * @param ptx_code (const char*)
 * @param kernel_name (const char*)
 * @return (CMLCUDAKernel*)
 */
CMLCUDAKernel* cml_cuda_get_kernel(CMLCUDABackend* backend, const char* ptx_code,
                                   const char* kernel_name) {
    if (!backend || !backend->initialized)
        return NULL;
    return (CMLCUDAKernel*)cml_ptx_cache_get(&backend->kernel_cache, (int)backend->device, ptx_code,
                                             kernel_name);
}

/**
 * Set the kernel's grid and block dimensions for subsequent launches.
 * @param kernel (CMLCUDAKernel*)
 * @param grid_x (int)
 * @param grid_y (int)
 * @param grid_z (int)
 * @param block_x (int)
 * @param block_y (int)
 * @param block_z (int)
 * @return (void)
 */
void cml_cuda_kernel_set_launch_config(CMLCUDAKernel* kernel, int grid_x, int grid_y, int grid_z,
                                       int block_x, int block_y, int block_z) {
    if (!kernel)
        return;

    kernel->grid_dim[0]  = grid_x;
    kernel->grid_dim[1]  = grid_y;
    kernel->grid_dim[2]  = grid_z;
    kernel->block_dim[0] = block_x;
    kernel->block_dim[1] = block_y;
    kernel->block_dim[2] = block_z;
}

/**
 * Launch the kernel on the backend stream with its configured launch config; args
 * are passed through as kernel parameters.
 * @param backend (CMLCUDABackend*)
 * @param kernel (CMLCUDAKernel*)
 * @param args (void**)
 * @param num_args (int)
 * @return (int)
 */
int cml_cuda_launch_kernel(CMLCUDABackend* backend, CMLCUDAKernel* kernel, void** args,
                           int num_args) {
    if (!backend || !backend->initialized || !kernel || !kernel->function) {
        LOG_ERROR("Invalid arguments to cml_cuda_launch_kernel");
        return -1;
    }

    (void)num_args;

    CUresult err = backend->cuLaunchKernel(
        kernel->function, kernel->grid_dim[0], kernel->grid_dim[1], kernel->grid_dim[2],
        kernel->block_dim[0], kernel->block_dim[1], kernel->block_dim[2], kernel->shared_mem_size,
        backend->stream, args, NULL);

    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuLaunchKernel failed with error %d", err);
        return -1;
    }

    return 0;
}

/**
 * Block until the backend stream (or whole context) finishes outstanding work.
 * @param backend (CMLCUDABackend*)
 * @return (int)
 */
int cml_cuda_synchronize(CMLCUDABackend* backend) {
    if (!backend || !backend->initialized)
        return -1;

    CUresult err;
    if (backend->stream) {
        err = backend->cuStreamSynchronize(backend->stream);
    } else {
        err = backend->cuCtxSynchronize();
    }

    return (err == CUDA_SUCCESS) ? 0 : -1;
}

/**
 * Allocate device memory via cuMemAlloc; returns 0 on failure.
 * @param backend (CMLCUDABackend*)
 * @param size (size_t)
 * @return (CUdeviceptr)
 */
CUdeviceptr cml_cuda_malloc(CMLCUDABackend* backend, size_t size) {
    if (!backend || !backend->initialized || size == 0)
        return 0;

    CUdeviceptr ptr = 0;
    CUresult err    = backend->cuMemAlloc(&ptr, size);

    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuMemAlloc failed for %zu bytes with error %d", size, err);
        return 0;
    }

    return ptr;
}

/**
 * Free device memory previously returned by cml_cuda_malloc.
 * @param backend (CMLCUDABackend*)
 * @param ptr (CUdeviceptr)
 * @return (void)
 */
void cml_cuda_free(CMLCUDABackend* backend, CUdeviceptr ptr) {
    if (!backend || !backend->initialized || !ptr)
        return;
    backend->cuMemFree(ptr);
}

/**
 * Copy host memory to device.
 * @param backend (CMLCUDABackend*)
 * @param dst (CUdeviceptr)
 * @param src (const void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_cuda_memcpy_h2d(CMLCUDABackend* backend, CUdeviceptr dst, const void* src, size_t size) {
    if (!backend || !backend->initialized || !dst || !src || size == 0)
        return -1;

    CUresult err = backend->cuMemcpyHtoD(dst, src, size);
    return (err == CUDA_SUCCESS) ? 0 : -1;
}

/**
 * Copy device memory back to host.
 * @param backend (CMLCUDABackend*)
 * @param dst (void*)
 * @param src (CUdeviceptr)
 * @param size (size_t)
 * @return (int)
 */
int cml_cuda_memcpy_d2h(CMLCUDABackend* backend, void* dst, CUdeviceptr src, size_t size) {
    if (!backend || !backend->initialized || !dst || !src || size == 0)
        return -1;

    CUresult err = backend->cuMemcpyDtoH(dst, src, size);
    return (err == CUDA_SUCCESS) ? 0 : -1;
}

/**
 * Upload a tensor's host data to the device, lazily allocating its buffer handle.
 * @param backend (CMLCUDABackend*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_cuda_upload_tensor(CMLCUDABackend* backend, Tensor* tensor) {
    if (!backend || !backend->initialized || !tensor || !tensor->data) {
        return -1;
    }

    size_t size = tensor->numel * cml_dtype_size(tensor->dtype);

    if (!tensor->buffer_handle) {
        CUdeviceptr ptr = cml_cuda_malloc(backend, size);
        if (!ptr)
            return -1;
        tensor->buffer_handle = (void*)ptr;
    }

    return cml_cuda_memcpy_h2d(backend, (CUdeviceptr)tensor->buffer_handle, tensor->data, size);
}

/**
 * Download a tensor's device buffer into host memory, lazily allocating host data.
 * @param backend (CMLCUDABackend*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_cuda_download_tensor(CMLCUDABackend* backend, Tensor* tensor) {
    if (!backend || !backend->initialized || !tensor || !tensor->buffer_handle) {
        return -1;
    }

    size_t size = tensor->numel * cml_dtype_size(tensor->dtype);

    if (!tensor->data) {
        tensor->data = cml_malloc(size);
        if (!tensor->data)
            return -1;
        tensor->owns_data = true;
    }

    return cml_cuda_memcpy_d2h(backend, tensor->data, (CUdeviceptr)tensor->buffer_handle, size);
}
