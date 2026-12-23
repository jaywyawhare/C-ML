#include "ops/ir/gpu/webgpu_backend.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stddef.h>

#ifdef CML_HAS_WEBGPU

#if defined(__linux__)
#include <dlfcn.h>
#define WGPU_LIB_NAME "libwgpu_native.so"
#elif defined(__APPLE__)
#include <dlfcn.h>
#define WGPU_LIB_NAME "libwgpu_native.dylib"
#elif defined(_WIN32)
#include <windows.h>
#define WGPU_LIB_NAME "wgpu_native.dll"
#endif

#if defined(__linux__) || defined(__APPLE__)
/**
 * dlopen a shared library, logging on failure (POSIX); it stays mapped after dlclose, because
 * unloading wgpu-native strands its process-wide statics and every reload allocates new ones.
 * @param name (const char*)
 * @return (void*)
 */
static void* wgpu_load_library(const char* name) {
    void* lib = dlopen(name, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    if (!lib) {
        LOG_DEBUG("Failed to load %s: %s", name, dlerror());
    }
    return lib;
}

/**
 * Resolve a symbol from a loaded library (POSIX).
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* wgpu_get_symbol(void* lib, const char* name) { return dlsym(lib, name); }

/**
 * Close a loaded library (POSIX).
 * @param lib (void*)
 * @return (void)
 */
static void wgpu_unload_library(void* lib) {
    if (lib)
        dlclose(lib);
}
#elif defined(_WIN32)
/**
 * Load a DLL, logging on failure (Windows).
 * @param name (const char*)
 * @return (void*)
 */
static void* wgpu_load_library(const char* name) {
    HMODULE lib = LoadLibraryA(name);
    if (!lib) {
        LOG_DEBUG("Failed to load %s: error %lu", name, GetLastError());
    }
    return (void*)lib;
}

/**
 * Resolve a symbol from a loaded DLL (Windows).
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* wgpu_get_symbol(void* lib, const char* name) {
    return (void*)GetProcAddress((HMODULE)lib, name);
}

/**
 * Close a loaded DLL (Windows).
 * @param lib (void*)
 * @return (void)
 */
static void wgpu_unload_library(void* lib) {
    if (lib)
        FreeLibrary((HMODULE)lib);
}
#else
/**
 * Stub library loader for platforms without dynamic loading.
 * @param name (const char*)
 * @return (void*)
 */
static void* wgpu_load_library(const char* name) {
    (void)name;
    return NULL;
}
/**
 * Stub symbol resolver for platforms without dynamic loading.
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* wgpu_get_symbol(void* lib, const char* name) {
    (void)lib;
    (void)name;
    return NULL;
}
/**
 * Stub library unloader for platforms without dynamic loading.
 * @param lib (void*)
 * @return (void)
 */
static void wgpu_unload_library(void* lib) { (void)lib; }
#endif

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

typedef WGPUBool (*CMLWGPUProcDevicePoll)(WGPUDevice, WGPUBool, WGPUSubmissionIndex const*);
typedef uint32_t (*CMLWGPUProcGetVersion)(void);

#define CML_WGPU_PROCS(X)                                                                          \
    X(CreateInstance)                                                                              \
    X(InstanceRequestAdapter)                                                                      \
    X(InstanceProcessEvents)                                                                       \
    X(InstanceRelease)                                                                             \
    X(AdapterRequestDevice)                                                                        \
    X(AdapterGetInfo)                                                                              \
    X(AdapterGetLimits)                                                                            \
    X(AdapterInfoFreeMembers)                                                                      \
    X(AdapterRelease)                                                                              \
    X(DeviceGetQueue)                                                                              \
    X(DeviceRelease)                                                                               \
    X(DevicePushErrorScope)                                                                        \
    X(DevicePopErrorScope)                                                                         \
    X(DeviceCreateShaderModule)                                                                    \
    X(ShaderModuleRelease)                                                                         \
    X(DeviceCreateComputePipeline)                                                                 \
    X(ComputePipelineGetBindGroupLayout)                                                           \
    X(ComputePipelineRelease)                                                                      \
    X(BindGroupLayoutRelease)                                                                      \
    X(DeviceCreateBindGroup)                                                                       \
    X(BindGroupRelease)                                                                            \
    X(DeviceCreateBuffer)                                                                          \
    X(BufferDestroy)                                                                               \
    X(BufferRelease)                                                                               \
    X(BufferMapAsync)                                                                              \
    X(BufferGetConstMappedRange)                                                                   \
    X(BufferUnmap)                                                                                 \
    X(DeviceCreateCommandEncoder)                                                                  \
    X(CommandEncoderBeginComputePass)                                                              \
    X(CommandEncoderCopyBufferToBuffer)                                                            \
    X(CommandEncoderFinish)                                                                        \
    X(CommandEncoderRelease)                                                                       \
    X(ComputePassEncoderSetPipeline)                                                               \
    X(ComputePassEncoderSetBindGroup)                                                              \
    X(ComputePassEncoderDispatchWorkgroups)                                                        \
    X(ComputePassEncoderEnd)                                                                       \
    X(ComputePassEncoderRelease)                                                                   \
    X(CommandBufferRelease)                                                                        \
    X(QueueSubmit)                                                                                 \
    X(QueueWriteBuffer)                                                                            \
    X(QueueRelease)

struct CMLWebGPUProcs {
#define CML_WGPU_FIELD(name) WGPUProc##name name;
    CML_WGPU_PROCS(CML_WGPU_FIELD)
#undef CML_WGPU_FIELD
    CMLWGPUProcDevicePoll DevicePoll;
    CMLWGPUProcGetVersion GetVersion;
};

#define WGPU_MAX_EVENT_ROUNDS 100000

/**
 * Open wgpu-native: $CML_WGPU_LIB, then the library CMake found, then the bare soname.
 * @return (void*)
 */
static void* wgpu_open(void) {
    const char* env = getenv("CML_WGPU_LIB");
    void* lib       = (env && *env) ? wgpu_load_library(env) : NULL;
#ifdef CML_WGPU_LIB_PATH
    if (!lib)
        lib = wgpu_load_library(CML_WGPU_LIB_PATH);
#endif
#ifdef WGPU_LIB_NAME
    if (!lib)
        lib = wgpu_load_library(WGPU_LIB_NAME);
#endif
    return lib;
}

/**
 * Wrap a NUL-terminated C string as a WGPUStringView.
 * @param s (const char*)
 * @return (WGPUStringView)
 */
static WGPUStringView wgpu_sv(const char* s) {
    WGPUStringView v = {s, WGPU_STRLEN};
    return v;
}

/**
 * Printable length of a WGPUStringView (resolving WGPU_STRLEN).
 * @param v (WGPUStringView)
 * @return (int)
 */
static int wgpu_sv_len(WGPUStringView v) {
    if (!v.data)
        return 0;
    return (int)(v.length == WGPU_STRLEN ? strlen(v.data) : v.length);
}

typedef struct {
    WGPUAdapter adapter;
    bool done;
} AdapterUserData;

/**
 * Adapter request completion: keep the adapter on success, log the message otherwise.
 * @param status (WGPURequestAdapterStatus)
 * @param adapter (WGPUAdapter)
 * @param message (WGPUStringView)
 * @param userdata1 (void*)
 * @param userdata2 (void*)
 * @return (void)
 */
static void adapter_request_cb(WGPURequestAdapterStatus status, WGPUAdapter adapter,
                               WGPUStringView message, void* userdata1, void* userdata2) {
    (void)userdata2;
    AdapterUserData* ud = (AdapterUserData*)userdata1;
    ud->adapter         = status == WGPURequestAdapterStatus_Success ? adapter : NULL;
    if (!ud->adapter)
        LOG_DEBUG("WebGPU adapter request failed: %.*s", wgpu_sv_len(message), message.data);
    ud->done = true;
}

typedef struct {
    WGPUDevice device;
    bool done;
} DeviceUserData;

/**
 * Device request completion: keep the device on success, log the message otherwise.
 * @param status (WGPURequestDeviceStatus)
 * @param device (WGPUDevice)
 * @param message (WGPUStringView)
 * @param userdata1 (void*)
 * @param userdata2 (void*)
 * @return (void)
 */
static void device_request_cb(WGPURequestDeviceStatus status, WGPUDevice device,
                              WGPUStringView message, void* userdata1, void* userdata2) {
    (void)userdata2;
    DeviceUserData* ud = (DeviceUserData*)userdata1;
    ud->device         = status == WGPURequestDeviceStatus_Success ? device : NULL;
    if (!ud->device)
        LOG_ERROR("WebGPU device request failed: %.*s", wgpu_sv_len(message), message.data);
    ud->done = true;
}

typedef struct {
    bool success;
    bool done;
} MapUserData;

/**
 * Buffer map completion: record success, log the message on failure.
 * @param status (WGPUMapAsyncStatus)
 * @param message (WGPUStringView)
 * @param userdata1 (void*)
 * @param userdata2 (void*)
 * @return (void)
 */
static void buffer_map_cb(WGPUMapAsyncStatus status, WGPUStringView message, void* userdata1,
                          void* userdata2) {
    (void)userdata2;
    MapUserData* ud = (MapUserData*)userdata1;
    ud->success     = status == WGPUMapAsyncStatus_Success;
    if (!ud->success)
        LOG_ERROR("WebGPU buffer map failed: %.*s", wgpu_sv_len(message), message.data);
    ud->done = true;
}

typedef struct {
    const char* what;
    bool ok;
    bool done;
} ScopeUserData;

/**
 * Error-scope pop completion: ok only when the scope captured no error.
 * @param status (WGPUPopErrorScopeStatus)
 * @param type (WGPUErrorType)
 * @param message (WGPUStringView)
 * @param userdata1 (void*)
 * @param userdata2 (void*)
 * @return (void)
 */
static void pop_scope_cb(WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message,
                         void* userdata1, void* userdata2) {
    (void)userdata2;
    ScopeUserData* ud = (ScopeUserData*)userdata1;
    ud->ok            = status == WGPUPopErrorScopeStatus_Success && type == WGPUErrorType_NoError;
    if (!ud->ok)
        LOG_ERROR("WebGPU %s failed (error type %d): %.*s", ud->what, (int)type,
                  wgpu_sv_len(message), message.data);
    ud->done = true;
}

/**
 * Log errors no error scope captured (without this callback wgpu-native aborts the process).
 * @param device (WGPUDevice const*)
 * @param type (WGPUErrorType)
 * @param message (WGPUStringView)
 * @param userdata1 (void*)
 * @param userdata2 (void*)
 * @return (void)
 */
static void uncaptured_error_cb(WGPUDevice const* device, WGPUErrorType type,
                                WGPUStringView message, void* userdata1, void* userdata2) {
    (void)device;
    (void)userdata1;
    (void)userdata2;
    LOG_ERROR("WebGPU uncaptured error (type %d): %.*s", (int)type, wgpu_sv_len(message),
              message.data);
}

/**
 * Drive the device and instance event loops until `*done` is set or the round budget runs out.
 * @param backend (CMLWebGPUBackend*)
 * @param done (const bool*)
 * @return (bool)
 */
static bool wgpu_wait(CMLWebGPUBackend* backend, const bool* done) {
    struct CMLWebGPUProcs* p = backend->procs;
    for (int i = 0; i < WGPU_MAX_EVENT_ROUNDS && !*done; i++) {
        if (backend->device)
            p->DevicePoll((WGPUDevice)backend->device, 1, NULL);
        p->InstanceProcessEvents((WGPUInstance)backend->instance);
    }
    return *done;
}

/**
 * Open a validation error scope on the device.
 * @param backend (CMLWebGPUBackend*)
 * @return (void)
 */
static void wgpu_scope_push(CMLWebGPUBackend* backend) {
    backend->procs->DevicePushErrorScope((WGPUDevice)backend->device, WGPUErrorFilter_Validation);
}

/**
 * Close the innermost error scope and report whether the work inside it raised no error.
 * @param backend (CMLWebGPUBackend*)
 * @param what (const char*)
 * @return (bool)
 */
static bool wgpu_scope_pop(CMLWebGPUBackend* backend, const char* what) {
    ScopeUserData ud                 = {what, false, false};
    WGPUPopErrorScopeCallbackInfo ci = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    ci.mode                          = WGPUCallbackMode_AllowProcessEvents;
    ci.callback                      = pop_scope_cb;
    ci.userdata1                     = &ud;
    backend->procs->DevicePopErrorScope((WGPUDevice)backend->device, ci);
    if (!wgpu_wait(backend, &ud.done)) {
        LOG_ERROR("WebGPU %s: error scope never resolved", what);
        return false;
    }
    return ud.ok;
}

/**
 * Release the queue, device, adapter and instance (whichever exist) and mark uninitialized.
 * @param backend (CMLWebGPUBackend*)
 * @return (void)
 */
static void wgpu_teardown(CMLWebGPUBackend* backend) {
    struct CMLWebGPUProcs* p = backend->procs;
    if (backend->queue)
        p->QueueRelease((WGPUQueue)backend->queue);
    if (backend->device)
        p->DeviceRelease((WGPUDevice)backend->device);
    if (backend->adapter)
        p->AdapterRelease((WGPUAdapter)backend->adapter);
    if (backend->instance)
        p->InstanceRelease((WGPUInstance)backend->instance);
    backend->queue       = NULL;
    backend->device      = NULL;
    backend->adapter     = NULL;
    backend->instance    = NULL;
    backend->initialized = false;
}

/**
 * Probe for wgpu-native by loading the library and checking for wgpuCreateInstance.
 * @return (bool)
 */
bool cml_webgpu_available(void) {
    void* lib = wgpu_open();
    if (!lib)
        return false;
    void* sym = wgpu_get_symbol(lib, "wgpuCreateInstance");
    wgpu_unload_library(lib);
    return sym != NULL;
}

/**
 * Allocate the backend, load wgpu-native, check its release against the compiled header, and
 * resolve every entry point (failing if any is missing).
 * @return (CMLWebGPUBackend*)
 */
CMLWebGPUBackend* cml_webgpu_backend_create(void) {
    CMLWebGPUBackend* backend = (CMLWebGPUBackend*)cml_calloc(1, sizeof(CMLWebGPUBackend));
    struct CMLWebGPUProcs* p  = (struct CMLWebGPUProcs*)cml_calloc(1, sizeof(*p));
    if (!backend || !p) {
        LOG_ERROR("Failed to allocate WebGPU backend");
        cml_free(backend);
        cml_free(p);
        return NULL;
    }
    backend->procs      = p;
    backend->lib_handle = wgpu_open();
    if (!backend->lib_handle) {
        LOG_DEBUG("WebGPU: wgpu-native library not found");
        goto fail;
    }

    bool missing = false;
#define CML_WGPU_RESOLVE(name)                                                                     \
    p->name = (WGPUProc##name)wgpu_get_symbol(backend->lib_handle, "wgpu" #name);                  \
    if (!p->name) {                                                                                \
        LOG_ERROR("WebGPU: missing symbol wgpu" #name);                                            \
        missing = true;                                                                            \
    }
    CML_WGPU_PROCS(CML_WGPU_RESOLVE)
#undef CML_WGPU_RESOLVE
    p->DevicePoll = (CMLWGPUProcDevicePoll)wgpu_get_symbol(backend->lib_handle, "wgpuDevicePoll");
    p->GetVersion = (CMLWGPUProcGetVersion)wgpu_get_symbol(backend->lib_handle, "wgpuGetVersion");
    if (missing || !p->DevicePoll || !p->GetVersion) {
        LOG_ERROR("WebGPU: wgpu-native does not export the webgpu.h API this build expects");
        goto fail;
    }

#ifdef CML_WGPU_HEADER_VERSION
    uint32_t version = p->GetVersion();
    if (version != CML_WGPU_HEADER_VERSION) {
        LOG_ERROR("WebGPU: wgpu-native %u.%u.%u.%u does not match the compiled header %u.%u.%u.%u",
                  version >> 24, (version >> 16) & 0xFFu, (version >> 8) & 0xFFu, version & 0xFFu,
                  CML_WGPU_HEADER_VERSION >> 24, (CML_WGPU_HEADER_VERSION >> 16) & 0xFFu,
                  (CML_WGPU_HEADER_VERSION >> 8) & 0xFFu, CML_WGPU_HEADER_VERSION & 0xFFu);
        goto fail;
    }
#endif
    return backend;

fail:
    if (backend->lib_handle)
        wgpu_unload_library(backend->lib_handle);
    cml_free(p);
    cml_free(backend);
    return NULL;
}

/**
 * Create the instance, request a high-performance adapter and a device with the adapter's
 * limits, install the uncaptured-error handler, and acquire the default queue.
 * @param backend (CMLWebGPUBackend*)
 * @return (int)
 */
int cml_webgpu_backend_init(CMLWebGPUBackend* backend) {
    if (!backend || !backend->procs)
        return -1;
    if (backend->initialized)
        return 0;
    struct CMLWebGPUProcs* p = backend->procs;

    backend->instance = p->CreateInstance(NULL);
    if (!backend->instance) {
        LOG_ERROR("wgpuCreateInstance failed");
        return -1;
    }

    AdapterUserData adapter_ud            = {NULL, false};
    WGPURequestAdapterOptions opts        = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    opts.powerPreference                  = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo ad_cbi = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    ad_cbi.mode                           = WGPUCallbackMode_AllowProcessEvents;
    ad_cbi.callback                       = adapter_request_cb;
    ad_cbi.userdata1                      = &adapter_ud;
    p->InstanceRequestAdapter((WGPUInstance)backend->instance, &opts, ad_cbi);
    if (!wgpu_wait(backend, &adapter_ud.done) || !adapter_ud.adapter) {
        LOG_DEBUG("WebGPU: no adapter available");
        wgpu_teardown(backend);
        return -1;
    }
    backend->adapter = adapter_ud.adapter;

    WGPULimits limits = WGPU_LIMITS_INIT;
    if (p->AdapterGetLimits(adapter_ud.adapter, &limits) != WGPUStatus_Success) {
        LOG_ERROR("wgpuAdapterGetLimits failed");
        wgpu_teardown(backend);
        return -1;
    }

    DeviceUserData device_ud                   = {NULL, false};
    WGPUDeviceDescriptor ddesc                 = WGPU_DEVICE_DESCRIPTOR_INIT;
    ddesc.label                                = wgpu_sv("cml_device");
    ddesc.requiredLimits                       = &limits;
    ddesc.uncapturedErrorCallbackInfo.callback = uncaptured_error_cb;
    WGPURequestDeviceCallbackInfo dev_cbi      = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dev_cbi.mode                               = WGPUCallbackMode_AllowProcessEvents;
    dev_cbi.callback                           = device_request_cb;
    dev_cbi.userdata1                          = &device_ud;
    p->AdapterRequestDevice(adapter_ud.adapter, &ddesc, dev_cbi);
    if (!wgpu_wait(backend, &device_ud.done) || !device_ud.device) {
        wgpu_teardown(backend);
        return -1;
    }
    backend->device = device_ud.device;

    backend->queue = p->DeviceGetQueue(device_ud.device);
    if (!backend->queue) {
        LOG_ERROR("wgpuDeviceGetQueue returned NULL");
        wgpu_teardown(backend);
        return -1;
    }

    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (p->AdapterGetInfo(adapter_ud.adapter, &info) == WGPUStatus_Success) {
        snprintf(backend->device_name, sizeof(backend->device_name), "%.*s (wgpu-native)",
                 wgpu_sv_len(info.device), info.device.data ? info.device.data : "");
        p->AdapterInfoFreeMembers(info);
    } else {
        snprintf(backend->device_name, sizeof(backend->device_name), "WebGPU (wgpu-native)");
    }
    backend->initialized = true;
    LOG_INFO("WebGPU backend initialized: %s", backend->device_name);
    return 0;
}

/**
 * Release the queue, device, adapter and instance, unload the library, and free the backend.
 * @param backend (CMLWebGPUBackend*)
 * @return (void)
 */
void cml_webgpu_backend_free(CMLWebGPUBackend* backend) {
    if (!backend)
        return;
    if (backend->procs)
        wgpu_teardown(backend);
    if (backend->lib_handle)
        wgpu_unload_library(backend->lib_handle);
    cml_free(backend->procs);
    cml_free(backend);
}

/**
 * Compile WGSL into a shader module and auto-layout compute pipeline wrapped as a kernel;
 * NULL (with the validation message logged) if the WGSL or pipeline is invalid.
 * @param backend (CMLWebGPUBackend*)
 * @param wgsl_source (const char*)
 * @param entry_point (const char*)
 * @return (CMLWebGPUKernel*)
 */
CMLWebGPUKernel* cml_webgpu_compile_wgsl(CMLWebGPUBackend* backend, const char* wgsl_source,
                                         const char* entry_point) {
    if (!backend || !backend->initialized || !wgsl_source || !entry_point) {
        LOG_ERROR("Invalid arguments to cml_webgpu_compile_wgsl");
        return NULL;
    }
    struct CMLWebGPUProcs* p = backend->procs;
    WGPUDevice device        = (WGPUDevice)backend->device;

    WGPUShaderSourceWGSL src        = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code                        = wgpu_sv(wgsl_source);
    WGPUShaderModuleDescriptor sdsc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    sdsc.nextInChain                = &src.chain;
    sdsc.label                      = wgpu_sv(entry_point);

    wgpu_scope_push(backend);
    WGPUShaderModule module            = p->DeviceCreateShaderModule(device, &sdsc);
    WGPUComputePipelineDescriptor pdsc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pdsc.label                         = wgpu_sv(entry_point);
    pdsc.compute.module                = module;
    pdsc.compute.entryPoint            = wgpu_sv(entry_point);
    WGPUComputePipeline pipeline = module ? p->DeviceCreateComputePipeline(device, &pdsc) : NULL;
    bool ok                      = wgpu_scope_pop(backend, "WGSL compile");

    CMLWebGPUKernel* kernel = NULL;
    if (ok && module && pipeline)
        kernel = (CMLWebGPUKernel*)cml_calloc(1, sizeof(CMLWebGPUKernel));
    if (!kernel) {
        if (pipeline)
            p->ComputePipelineRelease(pipeline);
        if (module)
            p->ShaderModuleRelease(module);
        return NULL;
    }
    kernel->pipeline      = pipeline;
    kernel->shader_module = module;
    snprintf(kernel->name, sizeof(kernel->name), "%s", entry_point);
    return kernel;
}

/**
 * Release the kernel's bind group layout, pipeline and shader module, then free the wrapper.
 * @param backend (CMLWebGPUBackend*)
 * @param kernel (CMLWebGPUKernel*)
 * @return (void)
 */
void cml_webgpu_kernel_free(CMLWebGPUBackend* backend, CMLWebGPUKernel* kernel) {
    if (!kernel)
        return;
    if (backend && backend->procs) {
        struct CMLWebGPUProcs* p = backend->procs;
        if (kernel->bind_group_layout)
            p->BindGroupLayoutRelease((WGPUBindGroupLayout)kernel->bind_group_layout);
        if (kernel->pipeline)
            p->ComputePipelineRelease((WGPUComputePipeline)kernel->pipeline);
        if (kernel->shader_module)
            p->ShaderModuleRelease((WGPUShaderModule)kernel->shader_module);
    }
    cml_free(kernel);
}

/**
 * Bind `buffers` to group 0 (binding i = buffers[i]), encode one compute pass dispatching
 * `workgroup_count` groups, submit, and wait for completion; -1 on any validation error.
 * @param backend (CMLWebGPUBackend*)
 * @param kernel (CMLWebGPUKernel*)
 * @param workgroup_count (size_t[3])
 * @param buffers (void**)
 * @param buffer_sizes (size_t*)
 * @param num_buffers (int)
 * @return (int)
 */
int cml_webgpu_launch_kernel(CMLWebGPUBackend* backend, CMLWebGPUKernel* kernel,
                             size_t workgroup_count[3], void** buffers, size_t* buffer_sizes,
                             int num_buffers) {
    if (!backend || !backend->initialized || !kernel || !kernel->pipeline || !workgroup_count ||
        num_buffers < 0 || (num_buffers > 0 && !buffers)) {
        LOG_ERROR("Invalid arguments to cml_webgpu_launch_kernel");
        return -1;
    }
    for (int d = 0; d < 3; d++) {
        if (workgroup_count[d] > UINT32_MAX) {
            LOG_ERROR("WebGPU: workgroup count %zu exceeds u32", workgroup_count[d]);
            return -1;
        }
    }
    struct CMLWebGPUProcs* p     = backend->procs;
    WGPUDevice device            = (WGPUDevice)backend->device;
    WGPUComputePipeline pipeline = (WGPUComputePipeline)kernel->pipeline;

    wgpu_scope_push(backend);
    WGPUBindGroup bind_group = NULL;
    if (num_buffers > 0) {
        if (!kernel->bind_group_layout)
            kernel->bind_group_layout = p->ComputePipelineGetBindGroupLayout(pipeline, 0);
        WGPUBindGroupEntry* entries =
            (WGPUBindGroupEntry*)cml_calloc((size_t)num_buffers, sizeof(WGPUBindGroupEntry));
        if (entries && kernel->bind_group_layout) {
            for (int i = 0; i < num_buffers; i++) {
                WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
                e.binding            = (uint32_t)i;
                e.buffer             = (WGPUBuffer)buffers[i];
                e.size               = buffer_sizes ? (uint64_t)buffer_sizes[i] : WGPU_WHOLE_SIZE;
                entries[i]           = e;
            }
            WGPUBindGroupDescriptor bdsc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
            bdsc.label                   = wgpu_sv("cml_bind_group");
            bdsc.layout                  = (WGPUBindGroupLayout)kernel->bind_group_layout;
            bdsc.entryCount              = (size_t)num_buffers;
            bdsc.entries                 = entries;
            bind_group                   = p->DeviceCreateBindGroup(device, &bdsc);
        }
        cml_free(entries);
    }

    WGPUCommandEncoder encoder = NULL;
    WGPUCommandBuffer cmd      = NULL;
    if (num_buffers == 0 || bind_group) {
        encoder = p->DeviceCreateCommandEncoder(device, NULL);
        if (encoder) {
            WGPUComputePassEncoder pass = p->CommandEncoderBeginComputePass(encoder, NULL);
            if (pass) {
                p->ComputePassEncoderSetPipeline(pass, pipeline);
                if (bind_group)
                    p->ComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, NULL);
                p->ComputePassEncoderDispatchWorkgroups(pass, (uint32_t)workgroup_count[0],
                                                        (uint32_t)workgroup_count[1],
                                                        (uint32_t)workgroup_count[2]);
                p->ComputePassEncoderEnd(pass);
                p->ComputePassEncoderRelease(pass);
                cmd = p->CommandEncoderFinish(encoder, NULL);
            }
        }
        if (cmd)
            p->QueueSubmit((WGPUQueue)backend->queue, 1, &cmd);
    }
    bool ok = wgpu_scope_pop(backend, "kernel launch") && cmd != NULL;
    if (ok)
        p->DevicePoll(device, 1, NULL);

    if (cmd)
        p->CommandBufferRelease(cmd);
    if (encoder)
        p->CommandEncoderRelease(encoder);
    if (bind_group)
        p->BindGroupRelease(bind_group);
    return ok ? 0 : -1;
}

/**
 * Create a storage/uniform buffer (STORAGE|UNIFORM|COPY_SRC|COPY_DST) of `size` bytes, rounded
 * up to a multiple of 4; NULL if the device rejects it (e.g. over maxBufferSize).
 * @param backend (CMLWebGPUBackend*)
 * @param size (size_t)
 * @return (void*)
 */
void* cml_webgpu_alloc(CMLWebGPUBackend* backend, size_t size) {
    if (!backend || !backend->initialized || size == 0 || size > UINT64_MAX - 3)
        return NULL;
    struct CMLWebGPUProcs* p  = backend->procs;
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.label                = wgpu_sv("cml_buffer");
    desc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform | WGPUBufferUsage_CopySrc |
                 WGPUBufferUsage_CopyDst;
    desc.size = ((uint64_t)size + 3) & ~(uint64_t)3;

    wgpu_scope_push(backend);
    WGPUBuffer buffer = p->DeviceCreateBuffer((WGPUDevice)backend->device, &desc);
    if (!wgpu_scope_pop(backend, "buffer allocation") || !buffer) {
        if (buffer)
            p->BufferRelease(buffer);
        LOG_ERROR("WebGPU: failed to allocate %zu bytes", size);
        return NULL;
    }
    return buffer;
}

/**
 * Destroy a WebGPU buffer's memory and drop its handle.
 * @param backend (CMLWebGPUBackend*)
 * @param buffer (void*)
 * @return (void)
 */
void cml_webgpu_free(CMLWebGPUBackend* backend, void* buffer) {
    if (!backend || !backend->procs || !buffer)
        return;
    backend->procs->BufferDestroy((WGPUBuffer)buffer);
    backend->procs->BufferRelease((WGPUBuffer)buffer);
}

/**
 * Upload host data into a device buffer via the queue's write-buffer path (size must be a
 * multiple of 4, as WebGPU requires).
 * @param backend (CMLWebGPUBackend*)
 * @param dst_buffer (void*)
 * @param src_host (const void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_webgpu_upload(CMLWebGPUBackend* backend, void* dst_buffer, const void* src_host,
                      size_t size) {
    if (!backend || !backend->initialized || !dst_buffer || !src_host || size == 0 || size % 4)
        return -1;
    wgpu_scope_push(backend);
    backend->procs->QueueWriteBuffer((WGPUQueue)backend->queue, (WGPUBuffer)dst_buffer, 0, src_host,
                                     size);
    return wgpu_scope_pop(backend, "buffer upload") ? 0 : -1;
}

/**
 * Download device data via a MAP_READ staging buffer: copy, map, memcpy, unmap, release
 * (size must be a multiple of 4, as WebGPU requires).
 * @param backend (CMLWebGPUBackend*)
 * @param dst_host (void*)
 * @param src_buffer (void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_webgpu_download(CMLWebGPUBackend* backend, void* dst_host, void* src_buffer, size_t size) {
    if (!backend || !backend->initialized || !dst_host || !src_buffer || size == 0 || size % 4)
        return -1;
    struct CMLWebGPUProcs* p = backend->procs;
    WGPUDevice device        = (WGPUDevice)backend->device;

    WGPUBufferDescriptor sdesc = WGPU_BUFFER_DESCRIPTOR_INIT;
    sdesc.label                = wgpu_sv("cml_staging");
    sdesc.usage                = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    sdesc.size                 = (uint64_t)size;

    wgpu_scope_push(backend);
    WGPUBuffer staging     = p->DeviceCreateBuffer(device, &sdesc);
    WGPUCommandEncoder enc = staging ? p->DeviceCreateCommandEncoder(device, NULL) : NULL;
    WGPUCommandBuffer cmd  = NULL;
    if (enc) {
        p->CommandEncoderCopyBufferToBuffer(enc, (WGPUBuffer)src_buffer, 0, staging, 0,
                                            (uint64_t)size);
        cmd = p->CommandEncoderFinish(enc, NULL);
        if (cmd)
            p->QueueSubmit((WGPUQueue)backend->queue, 1, &cmd);
    }
    bool ok = wgpu_scope_pop(backend, "download copy") && cmd != NULL;

    int rc = -1;
    if (ok) {
        MapUserData map_ud           = {false, false};
        WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        ci.mode                      = WGPUCallbackMode_AllowProcessEvents;
        ci.callback                  = buffer_map_cb;
        ci.userdata1                 = &map_ud;
        p->BufferMapAsync(staging, WGPUMapMode_Read, 0, size, ci);
        if (wgpu_wait(backend, &map_ud.done) && map_ud.success) {
            const void* mapped = p->BufferGetConstMappedRange(staging, 0, size);
            if (mapped) {
                memcpy(dst_host, mapped, size);
                rc = 0;
            } else {
                LOG_ERROR("wgpuBufferGetConstMappedRange returned NULL");
            }
            p->BufferUnmap(staging);
        } else if (!map_ud.done) {
            LOG_ERROR("WebGPU: buffer map never completed");
        }
    }

    if (cmd)
        p->CommandBufferRelease(cmd);
    if (enc)
        p->CommandEncoderRelease(enc);
    if (staging) {
        p->BufferDestroy(staging);
        p->BufferRelease(staging);
    }
    return rc;
}

/**
 * Block until every submitted command buffer has finished executing.
 * @param backend (CMLWebGPUBackend*)
 * @return (int)
 */
int cml_webgpu_synchronize(CMLWebGPUBackend* backend) {
    if (!backend || !backend->initialized)
        return -1;
    return backend->procs->DevicePoll((WGPUDevice)backend->device, 1, NULL) ? 0 : -1;
}

#else

/**
 * Fallback: WebGPU is never available when the backend is not compiled in.
 * @return (bool)
 */
bool cml_webgpu_available(void) { return false; }

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @return (CMLWebGPUBackend*)
 */
CMLWebGPUBackend* cml_webgpu_backend_create(void) { return NULL; }

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @return (int)
 */
int cml_webgpu_backend_init(CMLWebGPUBackend* backend) {
    (void)backend;
    return -1;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @return (void)
 */
void cml_webgpu_backend_free(CMLWebGPUBackend* backend) { (void)backend; }

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param wgsl_source (const char*)
 * @param entry_point (const char*)
 * @return (CMLWebGPUKernel*)
 */
CMLWebGPUKernel* cml_webgpu_compile_wgsl(CMLWebGPUBackend* backend, const char* wgsl_source,
                                         const char* entry_point) {
    (void)backend;
    (void)wgsl_source;
    (void)entry_point;
    return NULL;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param kernel (CMLWebGPUKernel*)
 * @return (void)
 */
void cml_webgpu_kernel_free(CMLWebGPUBackend* backend, CMLWebGPUKernel* kernel) {
    (void)backend;
    (void)kernel;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param kernel (CMLWebGPUKernel*)
 * @param workgroup_count (size_t[3])
 * @param buffers (void**)
 * @param buffer_sizes (size_t*)
 * @param num_buffers (int)
 * @return (int)
 */
int cml_webgpu_launch_kernel(CMLWebGPUBackend* backend, CMLWebGPUKernel* kernel,
                             size_t workgroup_count[3], void** buffers, size_t* buffer_sizes,
                             int num_buffers) {
    (void)backend;
    (void)kernel;
    (void)workgroup_count;
    (void)buffers;
    (void)buffer_sizes;
    (void)num_buffers;
    return -1;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param size (size_t)
 * @return (void*)
 */
void* cml_webgpu_alloc(CMLWebGPUBackend* backend, size_t size) {
    (void)backend;
    (void)size;
    return NULL;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param buffer (void*)
 * @return (void)
 */
void cml_webgpu_free(CMLWebGPUBackend* backend, void* buffer) {
    (void)backend;
    (void)buffer;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param dst_buffer (void*)
 * @param src_host (const void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_webgpu_upload(CMLWebGPUBackend* backend, void* dst_buffer, const void* src_host,
                      size_t size) {
    (void)backend;
    (void)dst_buffer;
    (void)src_host;
    (void)size;
    return -1;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @param dst_host (void*)
 * @param src_buffer (void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_webgpu_download(CMLWebGPUBackend* backend, void* dst_host, void* src_buffer, size_t size) {
    (void)backend;
    (void)dst_host;
    (void)src_buffer;
    (void)size;
    return -1;
}

/**
 * Fallback stub when WebGPU support is not compiled in.
 * @param backend (CMLWebGPUBackend*)
 * @return (int)
 */
int cml_webgpu_synchronize(CMLWebGPUBackend* backend) {
    (void)backend;
    return -1;
}

#endif
