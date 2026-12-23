#ifndef CML_OPS_IR_GPU_WEBGPU_BACKEND_H
#define CML_OPS_IR_GPU_WEBGPU_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;
struct CMLGraph;
typedef struct CMLGraph* CMLGraph_t;

typedef struct CMLWebGPUBackend {
    void* instance;
    void* adapter;
    void* device;
    void* queue;
    void* lib_handle;
    char device_name[128];
    bool initialized;

    struct CMLWebGPUProcs* procs;
} CMLWebGPUBackend;

typedef struct CMLWebGPUKernel {
    void* pipeline;
    void* bind_group_layout;
    void* shader_module;
    char name[64];
} CMLWebGPUKernel;

bool cml_webgpu_available(void);

CMLWebGPUBackend* cml_webgpu_backend_create(void);
int cml_webgpu_backend_init(CMLWebGPUBackend* backend);
void cml_webgpu_backend_free(CMLWebGPUBackend* backend);

CMLWebGPUKernel* cml_webgpu_compile_wgsl(CMLWebGPUBackend* backend, const char* wgsl_source,
                                         const char* entry_point);
void cml_webgpu_kernel_free(CMLWebGPUBackend* backend, CMLWebGPUKernel* kernel);

int cml_webgpu_launch_kernel(CMLWebGPUBackend* backend, CMLWebGPUKernel* kernel,
                             size_t workgroup_count[3], void** buffers, size_t* buffer_sizes,
                             int num_buffers);

void* cml_webgpu_alloc(CMLWebGPUBackend* backend, size_t size);
void cml_webgpu_free(CMLWebGPUBackend* backend, void* buffer);
int cml_webgpu_upload(CMLWebGPUBackend* backend, void* dst_buffer, const void* src_host,
                      size_t size);
int cml_webgpu_download(CMLWebGPUBackend* backend, void* dst_host, void* src_buffer, size_t size);
int cml_webgpu_synchronize(CMLWebGPUBackend* backend);

char* cml_wgsl_generate(struct IRNode* node);

int cml_webgpu_execute_graph(CMLWebGPUBackend* backend, CMLGraph_t graph);

#ifdef __cplusplus
}
#endif

#endif
