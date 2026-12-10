#include "ops/ir/gpu/xmx.h"

#include <string.h>
#include <stdlib.h>

#ifdef __linux__
#include <dlfcn.h>
#endif

/**
 * Probe OpenCL for an Intel GPU advertising the subgroup matrix-multiply (XMX/DPAS)
 * extension; false when OpenCL or the extension is absent.
 * @return (bool)
 */
bool cml_xmx_available(void) {
#ifdef __linux__
    void* ocl = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!ocl)
        return false;

    typedef int (*clGetPlatformIDs_fn)(unsigned, void**, unsigned*);
    typedef int (*clGetDeviceIDs_fn)(void*, unsigned long, unsigned, void**, unsigned*);
    typedef int (*clGetDeviceInfo_fn)(void*, unsigned, size_t, void*, size_t*);

    clGetPlatformIDs_fn pGetPlatformIDs = dlsym(ocl, "clGetPlatformIDs");
    clGetDeviceIDs_fn pGetDeviceIDs     = dlsym(ocl, "clGetDeviceIDs");
    clGetDeviceInfo_fn pGetDeviceInfo   = dlsym(ocl, "clGetDeviceInfo");

    if (!pGetPlatformIDs || !pGetDeviceIDs || !pGetDeviceInfo) {
        dlclose(ocl);
        return false;
    }

    void* platforms[16]    = {0};
    unsigned num_platforms = 0;
    if (pGetPlatformIDs(16, platforms, &num_platforms) != 0 || num_platforms == 0) {
        dlclose(ocl);
        return false;
    }
    if (num_platforms > 16)
        num_platforms = 16;

    bool found = false;
    for (unsigned p = 0; p < num_platforms && !found; p++) {
        void* devices[16]    = {0};
        unsigned num_devices = 0;
        if (pGetDeviceIDs(platforms[p], 4, 16, devices, &num_devices) != 0 || num_devices == 0)
            continue;
        if (num_devices > 16)
            num_devices = 16;
        for (unsigned d = 0; d < num_devices && !found; d++) {
            size_t len = 0;
            if (pGetDeviceInfo(devices[d], 0x1060, 0, NULL, &len) != 0 || len == 0)
                continue;
            char* extensions = (char*)calloc(len + 1, 1);
            if (!extensions)
                continue;
            if (pGetDeviceInfo(devices[d], 0x1060, len, extensions, NULL) == 0)
                found = strstr(extensions, "cl_intel_subgroup_matrix_multiply_accumulate") != NULL;
            free(extensions);
        }
    }

    dlclose(ocl);
    return found;
#else
    return false;
#endif
}

/**
 * Return the default Intel XMX/DPAS tiling parameters (depth, exec size, ops/channel).
 * @return (CMLXMXConfig)
 */
CMLXMXConfig cml_xmx_get_config(void) {
    CMLXMXConfig cfg;
    cfg.dpas_depth   = 8;
    cfg.exec_size    = 16;
    cfg.ops_per_chan = 8;
    return cfg;
}
