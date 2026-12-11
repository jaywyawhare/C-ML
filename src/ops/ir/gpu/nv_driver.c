#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include "ops/ir/gpu/nv_driver.h"
#include "ops/ir/gpu/nv_qmd.h"
#include "ops/ir/internal.h"
#include "ops/ir/hcq.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#endif

#ifdef CML_NV_MOCK_GPU
#include "ops/ir/gpu/nv_mock.h"
#include "alloc/cml_allocator.h"
#define open(...) cml_nv_mock_open(__VA_ARGS__)
#define close(...) cml_nv_mock_close(__VA_ARGS__)
#define ioctl(...) cml_nv_mock_ioctl(__VA_ARGS__)
#define mmap(...) cml_nv_mock_mmap(__VA_ARGS__)
#define munmap(...) cml_nv_mock_munmap(__VA_ARGS__)
#endif

#define NV_PUSHBUF_DWORDS 4096
#define NV_ALIGN(x, a) (((x) + ((a) - 1)) & ~((uint64_t)(a) - 1))

#ifdef __linux__

static uint32_t g_nv_next_handle = 0x10000;

#define NV_IOCTL_RM_ALLOC _IOWR('F', NV_ESC_RM_ALLOC, NV_RM_ALLOC_PARAMS)
#define NV_IOCTL_RM_CONTROL _IOWR('F', NV_ESC_RM_CONTROL, NV_RM_CONTROL_PARAMS)
#define NV_IOCTL_RM_FREE _IOWR('F', NV_ESC_RM_FREE, NV_RM_FREE_PARAMS)

typedef struct {
    uint32_t hVASpace;
    uint32_t index;
    uint32_t flags;
    uint64_t vaSize;
    uint64_t vaStartInternal;
    uint64_t vaLimitInternal;
    uint32_t bigPageSize;
    uint64_t vaBase;
} NV_VASPACE_ALLOC_PARAMS;

typedef struct {
    uint32_t hObjectError;
    uint32_t hObjectBuffer;
    uint64_t gpFifoOffset;
    uint32_t gpFifoEntries;
    uint32_t flags;
    uint32_t hContextShare;
    uint32_t hVASpace;
    uint32_t hUserd;
    uint64_t userdOffset;
    uint32_t engineType;
    uint32_t subDeviceId;
    uint32_t internalFlags;
} NV_CHANNEL_ALLOC_PARAMS;

typedef struct {
    uint32_t engineType;
    uint32_t hVASpace;
} NV_CHANNEL_GROUP_ALLOC_PARAMS;

typedef struct {
    uint32_t attr;
    uint32_t attr2;
    uint32_t flags;
    uint32_t format;
    uint32_t height;
    uint32_t width;
    uint32_t size;
    uint32_t alignment;
    uint64_t offset;
    uint64_t limit;
    uint32_t hVASpace;
    uint32_t pteKind;
    uint32_t compTag;
    uint64_t address;
    uint32_t cTag;
} NV_MEMORY_ALLOC_PARAMS;

typedef struct {
    uint32_t type;
    uint32_t data;
} NV_GPU_INFO_ENTRY;

typedef struct {
    uint32_t gpuInfoListSize;
    NV_GPU_INFO_ENTRY* gpuInfoList;
} NV2080_CTRL_GPU_GET_INFO_PARAMS;

typedef struct {
    uint32_t gpuNameStringFlags;
    char gpuNameString[256];
} NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS;

typedef struct {
    uint32_t grInfoListSize;
    void* grInfoList;
} NV2080_CTRL_GR_GET_INFO_PARAMS;

#define NV2080_GPU_INFO_INDEX_GPU_FLA_CAPABILITY 48
#define NV2080_GPU_INFO_INDEX_MINOR_REVISION_EXT 38
#define NV2080_GPU_INFO_INDEX_GPU_ARCH 52

/**
 * Allocate an NVIDIA RM object of the given class under a parent, via the RM_ALLOC
 * ioctl. Returns the assigned handle in *out_handle.
 * @param fd (int)
 * @param client (uint32_t)
 * @param parent (uint32_t)
 * @param out_handle (uint32_t*)
 * @param nv_class (uint32_t)
 * @param alloc_params (void*)
 * @return (int)
 */
static int nv_rm_alloc(int fd, uint32_t client, uint32_t parent, uint32_t* out_handle,
                       uint32_t nv_class, void* alloc_params) {
    NV_RM_ALLOC_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.hRoot         = client;
    p.hObjectParent = parent;
    p.hObjectNew    = *out_handle;
    p.hClass        = nv_class;
    p.pAllocParms   = alloc_params;

    int ret = ioctl(fd, NV_IOCTL_RM_ALLOC, &p);
    if (ret < 0) {
        LOG_DEBUG("NV RM alloc class 0x%08X failed: %s", nv_class, strerror(errno));
        return -1;
    }
    if (p.status != 0) {
        LOG_DEBUG("NV RM alloc class 0x%08X returned status 0x%X", nv_class, p.status);
        return -1;
    }
    *out_handle = p.hObjectNew;
    return 0;
}

/**
 * Issue an NVIDIA RM control command against an object via the RM_CONTROL ioctl.
 * @param fd (int)
 * @param client (uint32_t)
 * @param object (uint32_t)
 * @param cmd (uint32_t)
 * @param params (void*)
 * @param params_size (uint32_t)
 * @return (int)
 */
static int nv_rm_control(int fd, uint32_t client, uint32_t object, uint32_t cmd, void* params,
                         uint32_t params_size) {
    NV_RM_CONTROL_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.hClient    = client;
    p.hObject    = object;
    p.cmd        = cmd;
    p.params     = params;
    p.paramsSize = params_size;

    int ret = ioctl(fd, NV_IOCTL_RM_CONTROL, &p);
    if (ret < 0) {
        LOG_DEBUG("NV RM control cmd 0x%08X failed: %s", cmd, strerror(errno));
        return -1;
    }
    if (p.status != 0) {
        LOG_DEBUG("NV RM control cmd 0x%08X returned status 0x%X", cmd, p.status);
        return -1;
    }
    return 0;
}

/**
 * Free an NVIDIA RM object by handle via the RM_FREE ioctl.
 * @param fd (int)
 * @param client (uint32_t)
 * @param parent (uint32_t)
 * @param handle (uint32_t)
 * @return (int)
 */
static int nv_rm_free(int fd, uint32_t client, uint32_t parent, uint32_t handle) {
    NV_RM_FREE_PARAMS p;
    memset(&p, 0, sizeof(p));
    p.hRoot         = client;
    p.hObjectParent = parent;
    p.hObjectOld    = handle;

    int ret = ioctl(fd, NV_IOCTL_RM_FREE, &p);
    if (ret < 0) {
        LOG_DEBUG("NV RM free handle 0x%X failed: %s", handle, strerror(errno));
        return -1;
    }
    return 0;
}

/**
 * Monotonic clock reading in milliseconds, used for synchronization timeouts.
 * @return (uint64_t)
 */
static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

/**
 * Bump-allocate a GPU virtual address range from the driver's VA space. Returns 0
 * if the space is exhausted.
 * @param drv (CMLNVDriver*)
 * @param size (size_t)
 * @param align (size_t)
 * @return (uint64_t)
 */
static uint64_t nv_va_alloc(CMLNVDriver* drv, size_t size, size_t align) {
    uint64_t aligned_size = NV_ALIGN(size, align > 0 ? align : 4096);
    uint64_t va           = NV_ALIGN(drv->va_current, align > 0 ? align : 4096);
    if (va + aligned_size > drv->va_end) {
        LOG_ERROR("NV driver: GPU VA space exhausted");
        return 0;
    }
    drv->va_current = va + aligned_size;
    return va;
}

/**
 * Pick the GPFIFO channel class matching the GPU architecture generation.
 * @param arch (uint32_t)
 * @return (uint32_t)
 */
static uint32_t nv_gpfifo_class_for_arch(uint32_t arch) {
    if (arch >= NV_GPU_ARCH_BLACKWELL)
        return BLACKWELL_CHANNEL_GPFIFO_A;
    if (arch >= NV_GPU_ARCH_HOPPER)
        return HOPPER_CHANNEL_GPFIFO_A;
    if (arch >= NV_GPU_ARCH_AMPERE)
        return AMPERE_CHANNEL_GPFIFO_A;
    return TURING_CHANNEL_GPFIFO_A;
}

/**
 * Pick the compute-engine object class matching the GPU architecture generation.
 * @param arch (uint32_t)
 * @return (uint32_t)
 */
static uint32_t nv_compute_class_for_arch(uint32_t arch) {
    if (arch >= NV_GPU_ARCH_BLACKWELL)
        return BLACKWELL_COMPUTE_A;
    if (arch >= NV_GPU_ARCH_HOPPER)
        return HOPPER_COMPUTE_A;
    if (arch >= NV_GPU_ARCH_AMPERE)
        return AMPERE_COMPUTE_A;
    return TURING_COMPUTE_A;
}

/**
 * Pick the DMA copy-engine object class matching the GPU architecture generation.
 * @param arch (uint32_t)
 * @return (uint32_t)
 */
static uint32_t nv_copy_class_for_arch(uint32_t arch) {
    if (arch >= NV_GPU_ARCH_BLACKWELL)
        return BLACKWELL_DMA_COPY_A;
    if (arch >= NV_GPU_ARCH_HOPPER)
        return HOPPER_DMA_COPY_A;
    if (arch >= NV_GPU_ARCH_AMPERE)
        return AMPERE_DMA_COPY_A;
    return TURING_DMA_COPY_A;
}

/**
 * Query device name and architecture via RM control, then derive compute capability,
 * defaulting to Turing/sm_75 if the queries fail.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
static int nv_query_gpu_info(CMLNVDriver* drv) {
    NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS name_params;
    memset(&name_params, 0, sizeof(name_params));

    if (nv_rm_control(drv->fd_ctl, drv->client_handle, drv->subdevice_handle,
                      NV2080_CTRL_CMD_GPU_GET_NAME_STRING, &name_params,
                      sizeof(name_params)) == 0) {
        strncpy(drv->device_name, name_params.gpuNameString, sizeof(drv->device_name) - 1);
        drv->device_name[sizeof(drv->device_name) - 1] = '\0';
    }

    NV_GPU_INFO_ENTRY info_list[4];
    memset(info_list, 0, sizeof(info_list));
    info_list[0].type = NV2080_GPU_INFO_INDEX_GPU_ARCH;

    NV2080_CTRL_GPU_GET_INFO_PARAMS info_params;
    memset(&info_params, 0, sizeof(info_params));
    info_params.gpuInfoListSize = 1;
    info_params.gpuInfoList     = info_list;

    if (nv_rm_control(drv->fd_ctl, drv->client_handle, drv->subdevice_handle,
                      NV2080_CTRL_CMD_GPU_GET_INFO, &info_params, sizeof(info_params)) == 0) {
        drv->gpu_arch = info_list[0].data;
    }

    if (drv->gpu_arch == 0) {
        drv->gpu_arch = NV_GPU_ARCH_TURING;
    }

    if (drv->compute_cap_major == 0) {
        if (drv->gpu_arch >= NV_GPU_ARCH_BLACKWELL) {
            drv->compute_cap_major = 10;
            drv->compute_cap_minor = 0;
        } else if (drv->gpu_arch >= NV_GPU_ARCH_HOPPER) {
            drv->compute_cap_major = 9;
            drv->compute_cap_minor = 0;
        } else if (drv->gpu_arch >= NV_GPU_ARCH_ADA) {
            drv->compute_cap_major = 8;
            drv->compute_cap_minor = 9;
        } else if (drv->gpu_arch >= NV_GPU_ARCH_AMPERE) {
            drv->compute_cap_major = 8;
            drv->compute_cap_minor = 0;
        } else {
            drv->compute_cap_major = 7;
            drv->compute_cap_minor = 5;
        }
    }

    return 0;
}

/**
 * Allocate a FERMI_VASPACE_A object spanning the driver's VA range; falls back to the
 * device default VA space on failure.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
static int nv_setup_vaspace(CMLNVDriver* drv) {
    NV_VASPACE_ALLOC_PARAMS va_params;
    memset(&va_params, 0, sizeof(va_params));
    va_params.index       = 0;
    va_params.flags       = 0;
    va_params.vaSize      = drv->va_end - drv->va_start;
    va_params.vaBase      = drv->va_start;
    va_params.bigPageSize = 0x20000;

    drv->vaspace_handle = g_nv_next_handle++;
    if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->device_handle, &drv->vaspace_handle,
                    FERMI_VASPACE_A, &va_params) != 0) {
        LOG_DEBUG("NV driver: VA space alloc via FERMI_VASPACE_A failed, using default");
        drv->vaspace_handle = 0;
    }

    return 0;
}

/**
 * Allocate a GPU buffer (system or video memory), assign it a GPU VA, and mmap a CPU
 * view when host-visible. Falls back to an anonymous host mapping if RM alloc fails.
 * @param drv (CMLNVDriver*)
 * @param size (size_t)
 * @param host_visible (bool)
 * @return (CMLNVBuffer*)
 */
static CMLNVBuffer* nv_alloc_gpu_buffer(CMLNVDriver* drv, size_t size, bool host_visible) {
    CMLNVBuffer* buf = (CMLNVBuffer*)cml_calloc(1, sizeof(CMLNVBuffer));
    if (!buf)
        return NULL;

    size_t aligned    = NV_ALIGN(size, 4096);
    buf->size         = aligned;
    buf->host_visible = host_visible;

    NV_MEMORY_ALLOC_PARAMS mem_params;
    memset(&mem_params, 0, sizeof(mem_params));
    mem_params.size     = (uint32_t)aligned;
    mem_params.hVASpace = drv->vaspace_handle;

    if (host_visible) {
        mem_params.attr  = 0x00010001;
        mem_params.flags = 0x00000001;
    } else {
        mem_params.attr  = 0x00020001;
        mem_params.flags = 0x00000002;
        buf->is_vram     = true;
    }

    buf->handle        = g_nv_next_handle++;
    uint32_t mem_class = host_visible ? NV01_MEMORY_SYSTEM : NV01_MEMORY_LOCAL;

    if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->device_handle, &buf->handle, mem_class,
                    &mem_params) != 0) {
        if (!host_visible) {
            mem_params.attr  = 0x00010001;
            mem_params.flags = 0x00000001;
            buf->handle      = g_nv_next_handle++;
            buf->is_vram     = false;

            if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->device_handle, &buf->handle,
                            NV01_MEMORY_SYSTEM, &mem_params) != 0) {
                goto fallback_mmap;
            }
        } else {
            goto fallback_mmap;
        }
    }

    buf->gpu_va = nv_va_alloc(drv, aligned, 4096);
    if (buf->gpu_va == 0) {
        nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle, buf->handle);
        cml_free(buf);
        return NULL;
    }

    if (host_visible || !buf->is_vram) {
        buf->cpu_addr = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, drv->fd_dev, 0);
        if (buf->cpu_addr == MAP_FAILED) {
            buf->cpu_addr =
                mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (buf->cpu_addr == MAP_FAILED) {
                buf->cpu_addr = NULL;
            }
        }
        if (buf->cpu_addr)
            memset(buf->cpu_addr, 0, aligned);
    }

    return buf;

fallback_mmap:
    buf->handle = 0;
    buf->gpu_va = nv_va_alloc(drv, aligned, 4096);
    if (buf->gpu_va == 0) {
        cml_free(buf);
        return NULL;
    }
    if (host_visible) {
        buf->cpu_addr =
            mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf->cpu_addr == MAP_FAILED) {
            buf->cpu_addr = NULL;
            cml_free(buf);
            return NULL;
        }
        memset(buf->cpu_addr, 0, aligned);
    }
    return buf;
}

/**
 * Create the GPFIFO channel: allocate GPFIFO and USERD buffers, a channel group and
 * channel, bind compute and copy engine objects, and wire up the doorbell.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
static int nv_setup_channel(CMLNVDriver* drv) {
    drv->gpfifo_buf =
        nv_alloc_gpu_buffer(drv, (size_t)NV_GPFIFO_DEFAULT_ENTRIES * NV_GPFIFO_ENTRY_BYTES, true);
    if (!drv->gpfifo_buf) {
        LOG_WARNING("NV driver: failed to allocate GPFIFO buffer");
        return -1;
    }

    drv->userd_buf = nv_alloc_gpu_buffer(drv, 4096, true);
    if (!drv->userd_buf) {
        LOG_WARNING("NV driver: failed to allocate USERD buffer");
        return -1;
    }

    NV_CHANNEL_GROUP_ALLOC_PARAMS cg_params;
    memset(&cg_params, 0, sizeof(cg_params));
    cg_params.engineType = 0x01;
    cg_params.hVASpace   = drv->vaspace_handle;

    drv->channel_group_handle = g_nv_next_handle++;
    if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->device_handle, &drv->channel_group_handle,
                    KEPLER_CHANNEL_GROUP_A, &cg_params) != 0) {
        LOG_DEBUG("NV driver: channel group alloc failed");
        drv->channel_group_handle = 0;
    }

    NV_CHANNEL_ALLOC_PARAMS ch_params;
    memset(&ch_params, 0, sizeof(ch_params));
    ch_params.gpFifoOffset  = drv->gpfifo_buf->gpu_va;
    ch_params.gpFifoEntries = NV_GPFIFO_DEFAULT_ENTRIES;
    ch_params.hVASpace      = drv->vaspace_handle;
    ch_params.hUserd        = drv->userd_buf->handle;
    ch_params.userdOffset   = 0;
    ch_params.engineType    = 0x01;

    uint32_t gpfifo_class = nv_gpfifo_class_for_arch(drv->gpu_arch);
    uint32_t parent = drv->channel_group_handle ? drv->channel_group_handle : drv->device_handle;

    drv->channel_handle = g_nv_next_handle++;
    if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, parent, &drv->channel_handle, gpfifo_class,
                    &ch_params) != 0) {
        LOG_WARNING("NV driver: channel alloc failed (class 0x%04X)", gpfifo_class);
        drv->channel_handle = 0;
    }

    drv->gpfifo.entries     = (uint64_t*)drv->gpfifo_buf->cpu_addr;
    drv->gpfifo.num_entries = NV_GPFIFO_DEFAULT_ENTRIES;
    drv->gpfifo.put_offset  = 0;
    drv->gpfifo.get_offset  = 0;
    drv->gpfifo.gpu_va      = drv->gpfifo_buf->gpu_va;
    drv->gpfifo.handle      = drv->channel_handle;

    if (drv->userd_buf->cpu_addr) {
        drv->gpfifo.doorbell = (uint8_t*)drv->userd_buf->cpu_addr + NV_USERD_GP_PUT_OFFSET;
    }

    uint32_t compute_class  = nv_compute_class_for_arch(drv->gpu_arch);
    drv->compute_obj_handle = g_nv_next_handle++;
    if (drv->channel_handle) {
        if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->channel_handle,
                        &drv->compute_obj_handle, compute_class, NULL) != 0) {
            LOG_DEBUG("NV driver: compute object alloc failed (class 0x%04X)", compute_class);
            drv->compute_obj_handle = 0;
        }
    }

    uint32_t copy_class  = nv_copy_class_for_arch(drv->gpu_arch);
    drv->copy_obj_handle = g_nv_next_handle++;
    if (drv->channel_handle) {
        if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->channel_handle, &drv->copy_obj_handle,
                        copy_class, NULL) != 0) {
            LOG_DEBUG("NV driver: copy engine object alloc failed");
            drv->copy_obj_handle = 0;
        }
    }

    return 0;
}

/**
 * Allocate the host-visible pushbuffer that method streams are built into before
 * submission through the GPFIFO.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
static int nv_setup_pushbuf(CMLNVDriver* drv) {
    drv->pushbuf.backing = nv_alloc_gpu_buffer(drv, NV_PUSHBUF_DWORDS * sizeof(uint32_t), true);
    if (!drv->pushbuf.backing || !drv->pushbuf.backing->cpu_addr) {
        LOG_WARNING("NV driver: failed to allocate pushbuffer");
        return -1;
    }

    drv->pushbuf.buf      = (uint32_t*)drv->pushbuf.backing->cpu_addr;
    drv->pushbuf.pos      = 0;
    drv->pushbuf.capacity = NV_PUSHBUF_DWORDS;
    drv->pushbuf.gpu_va   = drv->pushbuf.backing->gpu_va;

    return 0;
}

/**
 * Allocate the completion semaphore used to track GPU progress, falling back to an
 * anonymous host mapping if the GPU buffer alloc fails.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
static int nv_setup_semaphore(CMLNVDriver* drv) {
    drv->semaphore_buf = nv_alloc_gpu_buffer(drv, 4096, true);
    if (!drv->semaphore_buf || !drv->semaphore_buf->cpu_addr) {
        drv->semaphore = (volatile uint32_t*)mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (drv->semaphore == MAP_FAILED) {
            drv->semaphore = NULL;
            return -1;
        }
    } else {
        drv->semaphore = (volatile uint32_t*)drv->semaphore_buf->cpu_addr;
    }

    *drv->semaphore      = 0;
    drv->semaphore_value = 0;

    if (drv->semaphore_buf)
        drv->semaphore_gpu_va = drv->semaphore_buf->gpu_va;
    else
        drv->semaphore_gpu_va = nv_va_alloc(drv, 4096, 4096);

    return 0;
}

/**
 * Rewind the pushbuffer write position to the start.
 * @param pb (CMLNVPushbuf*)
 * @return (void)
 */
static void pushbuf_reset(CMLNVPushbuf* pb) { pb->pos = 0; }

/**
 * Append one dword to the pushbuffer (dropped if at capacity).
 * @param pb (CMLNVPushbuf*)
 * @param val (uint32_t)
 * @return (void)
 */
static void pushbuf_emit(CMLNVPushbuf* pb, uint32_t val) {
    if (pb->pos < pb->capacity)
        pb->buf[pb->pos++] = val;
}

/**
 * Emit a FIFO method header that begins an incrementing method write of `count`
 * dwords to `reg` on the given subchannel.
 * @param pb (CMLNVPushbuf*)
 * @param subchan (int)
 * @param reg (uint32_t)
 * @param count (uint32_t)
 * @return (void)
 */
static void pushbuf_emit_method(CMLNVPushbuf* pb, int subchan, uint32_t reg, uint32_t count) {
    pushbuf_emit(pb, NV_FIFO_INCR(subchan, reg, count));
}

/**
 * Append a block of raw dwords to the pushbuffer.
 * @param pb (CMLNVPushbuf*)
 * @param data (const void*)
 * @param dwords (uint32_t)
 * @return (void)
 */
static void pushbuf_emit_data(CMLNVPushbuf* pb, const void* data, uint32_t dwords) {
    const uint32_t* src = (const uint32_t*)data;
    for (uint32_t i = 0; i < dwords; i++)
        pushbuf_emit(pb, src[i]);
}

/**
 * Push a GPFIFO entry pointing at the pushbuffer range, advance PUT, and ring the
 * channel doorbell to kick off GPU execution.
 * @param drv (CMLNVDriver*)
 * @param pb_gpu_va (uint64_t)
 * @param len_dwords (uint32_t)
 * @return (void)
 */
static void nv_gpfifo_submit(CMLNVDriver* drv, uint64_t pb_gpu_va, uint32_t len_dwords) {
    if (!drv->gpfifo.entries)
        return;

    uint32_t put             = drv->gpfifo.put_offset;
    drv->gpfifo.entries[put] = NV_GPFIFO_ENTRY(pb_gpu_va, len_dwords);

    put                    = (put + 1) % drv->gpfifo.num_entries;
    drv->gpfifo.put_offset = put;

    __sync_synchronize();

    if (drv->gpfifo.doorbell) {
        volatile uint32_t* bell = (volatile uint32_t*)drv->gpfifo.doorbell;
        *bell                   = put;
        __sync_synchronize();
    }
}

/**
 * Emit methods that make the compute engine write `value` to the semaphore (with WFI)
 * once prior work completes.
 * @param pb (CMLNVPushbuf*)
 * @param sem_va (uint64_t)
 * @param value (uint32_t)
 * @return (void)
 */
static void nv_push_semaphore_release(CMLNVPushbuf* pb, uint64_t sem_va, uint32_t value) {
    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_SET_REPORT_SEMAPHORE_A, 4);
    pushbuf_emit(pb, (uint32_t)(sem_va >> 32));
    pushbuf_emit(pb, (uint32_t)(sem_va & 0xFFFFFFFF));
    pushbuf_emit(pb, value);
    pushbuf_emit(pb, NV_SEMAPHORE_RELEASE_WFI);
}

/**
 * Emit methods that stall the channel until the semaphore reaches `value` (>=).
 * @param pb (CMLNVPushbuf*)
 * @param sem_va (uint64_t)
 * @param value (uint32_t)
 * @return (void)
 */
static void nv_push_semaphore_acquire(CMLNVPushbuf* pb, uint64_t sem_va, uint32_t value) {
    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_SET_REPORT_SEMAPHORE_A, 4);
    pushbuf_emit(pb, (uint32_t)(sem_va >> 32));
    pushbuf_emit(pb, (uint32_t)(sem_va & 0xFFFFFFFF));
    pushbuf_emit(pb, value);
    pushbuf_emit(pb, NV_SEMAPHORE_ACQUIRE_GEQ);
}

/**
 * Emit a method to invalidate the shader caches before a kernel launch.
 * @param pb (CMLNVPushbuf*)
 * @return (void)
 */
static void nv_push_invalidate_caches(CMLNVPushbuf* pb) {
    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_INVALIDATE_SHADER_CACHES, 1);
    pushbuf_emit(pb, 0x12);
}

#endif

/**
 * PTX ISA version that first supports .target sm_<sm>.
 * @param sm int
 * @return const char*
 */
static const char* nv_ptx_isa_for_sm(int sm) {
    return sm >= 120   ? "8.7"
           : sm >= 100 ? "8.6"
           : sm >= 89  ? "7.8"
           : sm >= 87  ? "7.4"
           : sm >= 86  ? "7.1"
                       : "7.0";
}

/**
 * Check for a usable NVIDIA GPU by opening /dev/nvidia0 (or querying the mock).
 * @return (bool)
 */
bool cml_nv_driver_available(void) {
#ifdef CML_NV_MOCK_GPU
    return cml_nv_mock_get() != NULL;
#elif defined(__linux__)
    struct stat st;
    if (stat("/dev/nvidia0", &st) != 0)
        return false;
    int fd = open("/dev/nvidia0", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    close(fd);
    return true;
#else
    return false;
#endif
}

/**
 * Allocate an NV driver context with default fds (-1) and the initial GPU VA range.
 * @return (CMLNVDriver*)
 */
CMLNVDriver* cml_nv_driver_create(void) {
    CMLNVDriver* drv = (CMLNVDriver*)cml_calloc(1, sizeof(CMLNVDriver));
    if (!drv) {
        LOG_ERROR("NV driver: failed to allocate context");
        return NULL;
    }
    drv->fd_ctl     = -1;
    drv->fd_dev     = -1;
    drv->fd_uvm     = -1;
    drv->va_start   = 0x100000000ULL;
    drv->va_current = drv->va_start;
    drv->va_end     = 0x800000000ULL;
    return drv;
}

/**
 * Initialize the NV driver: open devices, create RM objects, VA space, channel and pushbuffer.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
int cml_nv_driver_init(CMLNVDriver* drv) {
    if (!drv)
        return -1;
    if (drv->initialized)
        return 0;

#ifndef __linux__
    LOG_ERROR("NV driver: only supported on Linux");
    return -1;
#else
    drv->fd_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (drv->fd_ctl < 0) {
        LOG_ERROR("NV driver: failed to open /dev/nvidiactl: %s", strerror(errno));
        return -1;
    }

    drv->fd_dev = open("/dev/nvidia0", O_RDWR | O_CLOEXEC);
    if (drv->fd_dev < 0) {
        LOG_ERROR("NV driver: failed to open /dev/nvidia0: %s", strerror(errno));
        close(drv->fd_ctl);
        drv->fd_ctl = -1;
        return -1;
    }

    drv->fd_uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
    if (drv->fd_uvm < 0) {
        LOG_DEBUG("NV driver: /dev/nvidia-uvm not available (non-fatal)");
        drv->fd_uvm = -1;
    }

    drv->client_handle = g_nv_next_handle++;
    if (nv_rm_alloc(drv->fd_ctl, 0, 0, &drv->client_handle, NV01_ROOT_CLIENT, NULL) != 0) {
        LOG_ERROR("NV driver: failed to create RM client");
        goto fail;
    }

    drv->device_handle = g_nv_next_handle++;
    if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->client_handle, &drv->device_handle,
                    NV01_DEVICE_0, NULL) != 0) {
        LOG_ERROR("NV driver: failed to create RM device");
        goto fail;
    }

    drv->subdevice_handle = g_nv_next_handle++;
    if (nv_rm_alloc(drv->fd_ctl, drv->client_handle, drv->device_handle, &drv->subdevice_handle,
                    NV20_SUBDEVICE_0, NULL) != 0) {
        LOG_ERROR("NV driver: failed to create RM subdevice");
        goto fail;
    }

    nv_query_gpu_info(drv);

    nv_setup_vaspace(drv);

    if (nv_setup_channel(drv) != 0)
        LOG_WARNING("NV driver: channel setup incomplete");

    if (nv_setup_pushbuf(drv) != 0)
        LOG_WARNING("NV driver: pushbuffer setup incomplete");

    if (nv_setup_semaphore(drv) != 0)
        LOG_WARNING("NV driver: semaphore setup incomplete");

    drv->initialized = true;
    LOG_INFO("NV driver: initialized (arch=0x%X, sm_%d%d, fd_ctl=%d, fd_dev=%d)", drv->gpu_arch,
             drv->compute_cap_major, drv->compute_cap_minor, drv->fd_ctl, drv->fd_dev);
    return 0;

fail:
    if (drv->fd_uvm >= 0) {
        close(drv->fd_uvm);
        drv->fd_uvm = -1;
    }
    if (drv->fd_dev >= 0) {
        close(drv->fd_dev);
        drv->fd_dev = -1;
    }
    if (drv->fd_ctl >= 0) {
        close(drv->fd_ctl);
        drv->fd_ctl = -1;
    }
    return -1;
#endif
}

/**
 * Tear down the NV driver: free buffers and RM objects in reverse order of creation,
 * close the device fds, and free the context.
 * @param drv (CMLNVDriver*)
 * @return (void)
 */
void cml_nv_driver_free(CMLNVDriver* drv) {
    if (!drv)
        return;

#ifdef __linux__
    if (drv->initialized) {
        if (drv->semaphore_buf) {
            cml_nv_buffer_free(drv, drv->semaphore_buf);
            drv->semaphore_buf = NULL;
            drv->semaphore     = NULL;
        } else if (drv->semaphore && drv->semaphore != MAP_FAILED) {
            munmap((void*)drv->semaphore, 4096);
            drv->semaphore = NULL;
        }

        if (drv->pushbuf.backing) {
            cml_nv_buffer_free(drv, drv->pushbuf.backing);
            drv->pushbuf.backing = NULL;
            drv->pushbuf.buf     = NULL;
        }

        if (drv->copy_obj_handle && drv->channel_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, drv->channel_handle, drv->copy_obj_handle);
        }
        if (drv->compute_obj_handle && drv->channel_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, drv->channel_handle,
                       drv->compute_obj_handle);
        }
        if (drv->channel_handle) {
            uint32_t parent =
                drv->channel_group_handle ? drv->channel_group_handle : drv->device_handle;
            nv_rm_free(drv->fd_ctl, drv->client_handle, parent, drv->channel_handle);
        }
        if (drv->channel_group_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle,
                       drv->channel_group_handle);
        }

        if (drv->userd_buf) {
            cml_nv_buffer_free(drv, drv->userd_buf);
            drv->userd_buf = NULL;
        }
        if (drv->gpfifo_buf) {
            cml_nv_buffer_free(drv, drv->gpfifo_buf);
            drv->gpfifo_buf = NULL;
        }

        if (drv->vaspace_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle, drv->vaspace_handle);
        }
        if (drv->subdevice_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle, drv->subdevice_handle);
        }
        if (drv->device_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, drv->client_handle, drv->device_handle);
        }
        if (drv->client_handle) {
            nv_rm_free(drv->fd_ctl, drv->client_handle, 0, drv->client_handle);
        }

        if (drv->fd_uvm >= 0)
            close(drv->fd_uvm);
        if (drv->fd_dev >= 0)
            close(drv->fd_dev);
        if (drv->fd_ctl >= 0)
            close(drv->fd_ctl);
    }
#endif

    cml_free(drv);
}

/**
 * Allocate a GPU buffer, host-visible or device-local per `host_visible`.
 * @param drv (CMLNVDriver*)
 * @param size (size_t)
 * @param host_visible (bool)
 * @return (CMLNVBuffer*)
 */
CMLNVBuffer* cml_nv_buffer_create(CMLNVDriver* drv, size_t size, bool host_visible) {
    if (!drv || !drv->initialized || size == 0)
        return NULL;

#ifdef __linux__
    return nv_alloc_gpu_buffer(drv, size, host_visible);
#else
    (void)host_visible;
    return NULL;
#endif
}

/**
 * Allocate a device-local (VRAM) GPU buffer.
 * @param drv (CMLNVDriver*)
 * @param size (size_t)
 * @return (CMLNVBuffer*)
 */
CMLNVBuffer* cml_nv_buffer_create_vram(CMLNVDriver* drv, size_t size) {
    if (!drv || !drv->initialized || size == 0)
        return NULL;

#ifdef __linux__
    return nv_alloc_gpu_buffer(drv, size, false);
#else
    return NULL;
#endif
}

/**
 * Unmap any CPU view and free the buffer's RM objects and struct.
 * @param drv (CMLNVDriver*)
 * @param buf (CMLNVBuffer*)
 * @return (void)
 */
void cml_nv_buffer_free(CMLNVDriver* drv, CMLNVBuffer* buf) {
    if (!drv || !buf)
        return;

#ifdef __linux__
    if (buf->cpu_addr && buf->cpu_addr != MAP_FAILED) {
        size_t aligned = NV_ALIGN(buf->size, 4096);
        munmap(buf->cpu_addr, aligned);
    }

    if (drv->initialized && buf->handle) {
        nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle, buf->handle);
    }
    if (drv->initialized && buf->va_handle) {
        nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle, buf->va_handle);
    }
#endif

    cml_free(buf);
}

/**
 * Copy host data into a device buffer: directly if host-mapped, else via a staging
 * buffer and a copy-engine transfer.
 * @param drv (CMLNVDriver*)
 * @param dst (CMLNVBuffer*)
 * @param src (const void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_nv_buffer_upload(CMLNVDriver* drv, CMLNVBuffer* dst, const void* src, size_t n) {
    if (!drv || !dst || !src || n == 0)
        return -1;
    if (!drv->initialized)
        return -1;
    if (n > dst->size)
        return -1;

    if (dst->cpu_addr) {
        memcpy(dst->cpu_addr, src, n);
        return 0;
    }

    CMLNVBuffer* staging = cml_nv_buffer_create(drv, n, true);
    if (!staging)
        return -1;
    if (!staging->cpu_addr) {
        cml_nv_buffer_free(drv, staging);
        return -1;
    }

    memcpy(staging->cpu_addr, src, n);

    int ret = cml_nv_buffer_copy(drv, dst, staging, n);
    if (ret == 0)
        ret = cml_nv_synchronize(drv);
    cml_nv_buffer_free(drv, staging);
    return ret;
}

/**
 * Copy a device buffer back to host: directly if host-mapped, else via a staging
 * buffer and a copy-engine transfer (after synchronizing).
 * @param drv (CMLNVDriver*)
 * @param src (CMLNVBuffer*)
 * @param dst (void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_nv_buffer_download(CMLNVDriver* drv, CMLNVBuffer* src, void* dst, size_t n) {
    if (!drv || !src || !dst || n == 0)
        return -1;
    if (!drv->initialized)
        return -1;
    if (n > src->size)
        return -1;

    if (src->cpu_addr) {
        memcpy(dst, src->cpu_addr, n);
        return 0;
    }

    if (cml_nv_synchronize(drv) != 0)
        return -1;

    CMLNVBuffer* staging = cml_nv_buffer_create(drv, n, true);
    if (!staging)
        return -1;

    int ret = cml_nv_buffer_copy(drv, staging, src, n);
    if (ret == 0)
        ret = cml_nv_synchronize(drv);
    if (ret == 0) {
        if (staging->cpu_addr)
            memcpy(dst, staging->cpu_addr, n);
        else
            ret = -1;
    }

    cml_nv_buffer_free(drv, staging);
    return ret;
}

/**
 * Copy device-to-device by emitting a copy-engine (CE) DMA in the pushbuffer and
 * submitting it with a semaphore release; falls back to memcpy if both are host-mapped.
 * @param drv (CMLNVDriver*)
 * @param dst (CMLNVBuffer*)
 * @param src (CMLNVBuffer*)
 * @param n (size_t)
 * @return (int)
 */
int cml_nv_buffer_copy(CMLNVDriver* drv, CMLNVBuffer* dst, CMLNVBuffer* src, size_t n) {
    if (!drv || !dst || !src || n == 0)
        return -1;
    if (!drv->initialized)
        return -1;
    if (n > dst->size || n > src->size || n > UINT32_MAX)
        return -1;

#ifdef __linux__
    CMLNVPushbuf* pb = &drv->pushbuf;
    if (!pb->buf || !drv->gpfifo.entries) {
        if (dst->cpu_addr && src->cpu_addr) {
            memcpy(dst->cpu_addr, src->cpu_addr, n);
            return 0;
        }
        return -1;
    }

    pushbuf_reset(pb);

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COPY, NVC0B5_OFFSET_IN_UPPER, 4);
    pushbuf_emit(pb, (uint32_t)(src->gpu_va >> 32));
    pushbuf_emit(pb, (uint32_t)(src->gpu_va & 0xFFFFFFFF));
    pushbuf_emit(pb, (uint32_t)(dst->gpu_va >> 32));
    pushbuf_emit(pb, (uint32_t)(dst->gpu_va & 0xFFFFFFFF));

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COPY, NVC0B5_PITCH_IN, 4);
    pushbuf_emit(pb, (uint32_t)n);
    pushbuf_emit(pb, (uint32_t)n);
    pushbuf_emit(pb, (uint32_t)n);
    pushbuf_emit(pb, 1);

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COPY, NVC0B5_LAUNCH_DMA, 1);
    pushbuf_emit(pb, 0x00000182);

    drv->semaphore_value++;
    nv_push_semaphore_release(pb, drv->semaphore_gpu_va, (uint32_t)drv->semaphore_value);

    nv_gpfifo_submit(drv, pb->gpu_va, pb->pos);
    return 0;
#else
    return -1;
#endif
}

/**
 * Assemble PTX to a CUBIN with external ptxas (via temp files), parse its kernel
 * metadata, and upload the code into a GPU buffer.
 * @param drv (CMLNVDriver*)
 * @param ptx_code (const char*)
 * @param kernel_name (const char*)
 * @return (CMLNVKernel*)
 */
CMLNVKernel* cml_nv_kernel_compile_ptx(CMLNVDriver* drv, const char* ptx_code,
                                       const char* kernel_name) {
    if (!ptx_code || !kernel_name)
        return NULL;

    int sm = 75;
    if (drv && drv->compute_cap_major > 0)
        sm = drv->compute_cap_major * 10 + drv->compute_cap_minor;

    CMLNVKernel* kernel = (CMLNVKernel*)cml_calloc(1, sizeof(CMLNVKernel));
    if (!kernel)
        return NULL;

    kernel->name = cml_strdup(kernel_name);
    if (!kernel->name) {
        cml_free(kernel);
        return NULL;
    }

    const char* tmp_root = getenv("TMPDIR");
    if (!tmp_root || !tmp_root[0])
        tmp_root = "/tmp";
    char tmp_dir[512];
    char ptx_path[600];
    char cubin_path[600];
    int dn = snprintf(tmp_dir, sizeof(tmp_dir), "%s/cml_nv_XXXXXX", tmp_root);
    if (dn < 0 || (size_t)dn >= sizeof(tmp_dir) || strchr(tmp_dir, '\'') || !mkdtemp(tmp_dir)) {
        LOG_ERROR("NV driver: failed to create temp dir under %s", tmp_root);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }
    snprintf(ptx_path, sizeof(ptx_path), "%s/k.ptx", tmp_dir);
    snprintf(cubin_path, sizeof(cubin_path), "%s/k.cubin", tmp_dir);

    FILE* ptx_file = fopen(ptx_path, "w");
    if (!ptx_file) {
        LOG_ERROR("NV driver: failed to write PTX temp file: %s", strerror(errno));
        rmdir(tmp_dir);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }
    int write_err = fputs(ptx_code, ptx_file) < 0;
    write_err |= fclose(ptx_file) != 0;
    if (write_err) {
        LOG_ERROR("NV driver: failed to write PTX temp file %s", ptx_path);
        unlink(ptx_path);
        rmdir(tmp_dir);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }

    char cmd[1400];
    snprintf(cmd, sizeof(cmd), "ptxas -arch=sm_%d -o '%s' '%s' 2>&1", sm, cubin_path, ptx_path);

    FILE* proc = popen(cmd, "r");
    if (!proc) {
        LOG_ERROR("NV driver: failed to run ptxas: %s", strerror(errno));
        unlink(ptx_path);
        rmdir(tmp_dir);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }

    char output[2048];
    size_t total_read = 0;
    while (total_read < sizeof(output) - 1) {
        size_t r = fread(output + total_read, 1, sizeof(output) - 1 - total_read, proc);
        if (r == 0)
            break;
        total_read += r;
    }
    output[total_read] = '\0';

    int status = pclose(proc);
    unlink(ptx_path);

    if (status != 0) {
        LOG_ERROR("NV driver: ptxas failed (status %d): %s", status, output);
        unlink(cubin_path);
        rmdir(tmp_dir);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }

    FILE* cubin_file = fopen(cubin_path, "rb");
    unlink(cubin_path);
    rmdir(tmp_dir);
    if (!cubin_file) {
        LOG_ERROR("NV driver: failed to read CUBIN file %s", cubin_path);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }

    long cubin_len = -1;
    if (fseek(cubin_file, 0, SEEK_END) == 0) {
        cubin_len = ftell(cubin_file);
        if (fseek(cubin_file, 0, SEEK_SET) != 0)
            cubin_len = -1;
    }

    if (cubin_len <= 0) {
        fclose(cubin_file);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }

    kernel->cubin_data = cml_malloc((size_t)cubin_len);
    if (!kernel->cubin_data) {
        fclose(cubin_file);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }

    kernel->cubin_size = (size_t)cubin_len;
    if (fread(kernel->cubin_data, 1, kernel->cubin_size, cubin_file) != kernel->cubin_size) {
        fclose(cubin_file);
        cml_free(kernel->cubin_data);
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }
    fclose(cubin_file);

    if (nv_parse_cubin(kernel->cubin_data, kernel->cubin_size, kernel_name, &kernel->meta) == 0) {
        kernel->num_regs   = (int)kernel->meta.num_registers;
        kernel->shared_mem = (int)kernel->meta.shared_mem_size;
        kernel->param_size = (int)kernel->meta.param_size;
        kernel->bar_count  = (int)kernel->meta.bar_count;
    } else {
        kernel->num_regs  = 16;
        kernel->bar_count = 1;
    }

    if (drv && drv->initialized) {
        size_t code_alloc     = NV_ALIGN(kernel->cubin_size, 256);
        CMLNVBuffer* code_buf = cml_nv_buffer_create(drv, code_alloc, true);
        if (code_buf && !code_buf->cpu_addr) {
            cml_nv_buffer_free(drv, code_buf);
            code_buf = NULL;
        }
        if (code_buf) {
            memcpy(code_buf->cpu_addr, kernel->cubin_data, kernel->cubin_size);

            if (kernel->meta.code_offset > 0)
                kernel->gpu_addr = code_buf->gpu_va + kernel->meta.code_offset;
            else
                kernel->gpu_addr = code_buf->gpu_va;

            kernel->handle      = code_buf->handle;
            kernel->code_buffer = code_buf;
        }
    }

    LOG_INFO("NV driver: compiled kernel '%s' -> %zu bytes CUBIN (sm_%d, regs=%d, smem=%d)",
             kernel_name, kernel->cubin_size, sm, kernel->num_regs, kernel->shared_mem);
    return kernel;
}

/**
 * Load a prebuilt CUBIN: copy it, parse kernel metadata, and upload the code into a
 * GPU buffer.
 * @param drv (CMLNVDriver*)
 * @param cubin (const void*)
 * @param size (size_t)
 * @param kernel_name (const char*)
 * @return (CMLNVKernel*)
 */
CMLNVKernel* cml_nv_kernel_load_cubin(CMLNVDriver* drv, const void* cubin, size_t size,
                                      const char* kernel_name) {
    if (!cubin || size == 0 || !kernel_name)
        return NULL;

    CMLNVKernel* kernel = (CMLNVKernel*)cml_calloc(1, sizeof(CMLNVKernel));
    if (!kernel)
        return NULL;

    kernel->name = cml_strdup(kernel_name);
    if (!kernel->name) {
        cml_free(kernel);
        return NULL;
    }

    kernel->cubin_data = cml_malloc(size);
    if (!kernel->cubin_data) {
        cml_free(kernel->name);
        cml_free(kernel);
        return NULL;
    }
    memcpy(kernel->cubin_data, cubin, size);
    kernel->cubin_size = size;

    if (nv_parse_cubin(cubin, size, kernel_name, &kernel->meta) == 0) {
        kernel->num_regs   = (int)kernel->meta.num_registers;
        kernel->shared_mem = (int)kernel->meta.shared_mem_size;
        kernel->param_size = (int)kernel->meta.param_size;
        kernel->bar_count  = (int)kernel->meta.bar_count;
    } else {
        kernel->num_regs  = 16;
        kernel->bar_count = 1;
    }

    if (drv && drv->initialized) {
        size_t code_alloc     = NV_ALIGN(size, 256);
        CMLNVBuffer* code_buf = cml_nv_buffer_create(drv, code_alloc, true);
        if (code_buf && !code_buf->cpu_addr) {
            cml_nv_buffer_free(drv, code_buf);
            code_buf = NULL;
        }
        if (code_buf) {
            memcpy(code_buf->cpu_addr, cubin, size);
            if (kernel->meta.code_offset > 0)
                kernel->gpu_addr = code_buf->gpu_va + kernel->meta.code_offset;
            else
                kernel->gpu_addr = code_buf->gpu_va;
            kernel->handle      = code_buf->handle;
            kernel->code_buffer = code_buf;
        }
    }

    return kernel;
}

/**
 * Free a kernel's GPU code buffer, host CUBIN copy, name, and struct.
 * @param drv (CMLNVDriver*)
 * @param kernel (CMLNVKernel*)
 * @return (void)
 */
void cml_nv_kernel_free(CMLNVDriver* drv, CMLNVKernel* kernel) {
    if (!kernel)
        return;

#ifdef __linux__
    if (kernel->code_buffer) {
        cml_nv_buffer_free(drv, kernel->code_buffer);
        kernel->code_buffer = NULL;
        kernel->handle      = 0;
    } else if (drv && drv->initialized && kernel->handle) {
        nv_rm_free(drv->fd_ctl, drv->client_handle, drv->device_handle, kernel->handle);
    }
#else
    (void)drv;
#endif

    cml_free(kernel->cubin_data);
    cml_free(kernel->name);
    cml_free(kernel);
}

/**
 * Launch a kernel by building its QMD, packing args and submitting via GPFIFO.
 * @param drv (CMLNVDriver*)
 * @param kernel (CMLNVKernel*)
 * @param grid (uint32_t[3])
 * @param block (uint32_t[3])
 * @param args (void**)
 * @param num_args (int)
 * @return (int)
 */
int cml_nv_kernel_launch(CMLNVDriver* drv, CMLNVKernel* kernel, uint32_t grid[3], uint32_t block[3],
                         void** args, int num_args) {
    if (!drv || !drv->initialized || !kernel || !grid || !block)
        return -1;
    if (num_args > 0 && !args)
        return -1;

    LOG_DEBUG("NV driver: launching kernel '%s' grid=[%u,%u,%u] block=[%u,%u,%u]", kernel->name,
              grid[0], grid[1], grid[2], block[0], block[1], block[2]);

#ifdef __linux__
    CMLNVPushbuf* pb = &drv->pushbuf;
    if (!pb->buf || !drv->gpfifo.entries || !kernel->code_buffer)
        return -1;

    NVQmd qmd;
    nv_qmd_init(&qmd, drv->gpu_arch);
    nv_qmd_set_program_address(&qmd, kernel->gpu_addr);
    nv_qmd_set_grid_dim(&qmd, grid[0], grid[1], grid[2]);
    nv_qmd_set_block_dim(&qmd, block[0], block[1], block[2]);
    nv_qmd_set_register_count(&qmd, (uint32_t)kernel->num_regs);
    nv_qmd_set_shared_memory(&qmd, (uint32_t)kernel->shared_mem);
    nv_qmd_set_barrier_count(&qmd, (uint32_t)kernel->bar_count);

    CMLNVBuffer* cb0_buf = NULL;
    if (args && num_args > 0) {
        size_t cb0_size = NV_ALIGN((size_t)num_args * 8, 256);
        cb0_buf         = cml_nv_buffer_create(drv, cb0_size, true);
        if (!cb0_buf || !cb0_buf->cpu_addr) {
            if (cb0_buf)
                cml_nv_buffer_free(drv, cb0_buf);
            return -1;
        }
        uint8_t* cb0_data = (uint8_t*)cb0_buf->cpu_addr;
        size_t offset     = 0;
        for (int i = 0; i < num_args; i++) {
            if (args[i]) {
                memcpy(cb0_data + offset, args[i], 8);
            }
            offset += 8;
        }
        nv_qmd_set_constant_buffer(&qmd, 0, cb0_buf->gpu_va, (uint32_t)cb0_size);
    }

    CMLNVBuffer* qmd_buf = cml_nv_buffer_create(drv, NV_ALIGN(NV_QMD_BYTES, 256), true);
    if (!qmd_buf || !qmd_buf->cpu_addr) {
        if (qmd_buf)
            cml_nv_buffer_free(drv, qmd_buf);
        if (cb0_buf)
            cml_nv_buffer_free(drv, cb0_buf);
        return -1;
    }
    memcpy(qmd_buf->cpu_addr, qmd.data, NV_QMD_BYTES);

    __sync_synchronize();

    pushbuf_reset(pb);

    nv_push_invalidate_caches(pb);

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_SEND_PCAS_A, 1);
    pushbuf_emit(pb, (uint32_t)(qmd_buf->gpu_va >> 8));

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_SEND_SIGNALING_PCAS_B, 1);
    pushbuf_emit(pb, 0x1);

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_LOAD_INLINE_QMD_DATA(0), NV_QMD_DWORDS);
    pushbuf_emit_data(pb, qmd.data, NV_QMD_DWORDS);

    pushbuf_emit_method(pb, NVC0_SUBCHANNEL_COMPUTE, NVC3C0_LAUNCH, 1);
    pushbuf_emit(pb, 0x1);

    drv->semaphore_value++;
    nv_push_semaphore_release(pb, drv->semaphore_gpu_va, (uint32_t)drv->semaphore_value);

    __sync_synchronize();

    nv_gpfifo_submit(drv, pb->gpu_va, pb->pos);

    cml_nv_buffer_free(drv, qmd_buf);
    if (cb0_buf)
        cml_nv_buffer_free(drv, cb0_buf);

    return 0;
#else
    (void)args;
    (void)num_args;
    return -1;
#endif
}

/**
 * Block until the semaphore reaches the last released value (polling with a short
 * sleep) or the timeout expires.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
int cml_nv_synchronize(CMLNVDriver* drv) {
    if (!drv || !drv->initialized)
        return -1;

#ifdef __linux__
    if (!drv->semaphore) {
        LOG_WARNING("NV driver: no semaphore mapped, sync is a no-op");
        return 0;
    }

    uint64_t deadline = now_ms() + 5000;
    uint32_t target   = (uint32_t)drv->semaphore_value;

    while (*drv->semaphore < target) {
        __sync_synchronize();

        if (now_ms() >= deadline) {
            LOG_ERROR("NV driver: synchronize timed out (current=%u, target=%u)", *drv->semaphore,
                      target);
            return -1;
        }

        struct timespec ts = {0, 100000};
        nanosleep(&ts, NULL);
    }

    return 0;
#else
    return 0;
#endif
}

/**
 * Generate a standalone PTX elementwise kernel (unary or binary) for an IR node's op,
 * targeting sm_<sm>. Returns NULL for unsupported ops. Caller frees the string.
 * @param node (struct IRNode*)
 * @param sm (int)
 * @return (char*)
 */
char* cml_nv_gen_ptx_for_node(struct IRNode* node, int sm) {
    if (!node)
        return NULL;
    char* ptx         = NULL;
    const char* kname = "nv_auto_kernel";
    size_t buf_size   = 4096;

    switch (node->type) {
    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_ABS:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TANH:
    case UOP_SIGMOID:
    case UOP_RECIP:
    case UOP_SILU: {
        ptx = (char*)cml_malloc(buf_size);
        if (!ptx)
            return NULL;
        const char* op_ptx;
        switch (node->type) {
        case UOP_NEG:
            op_ptx = "neg.f32 %f1, %f0;";
            break;
        case UOP_EXP:
            op_ptx = "mul.f32 %f2, %f0, 0f3FB8AA3B;\n"
                     "    ex2.approx.f32 %f1, %f2;";
            break;
        case UOP_LOG:
            op_ptx = "lg2.approx.f32 %f2, %f0;\n"
                     "    mul.f32 %f1, %f2, 0f3F317218;";
            break;
        case UOP_SQRT:
            op_ptx = "sqrt.approx.f32 %f1, %f0;";
            break;
        case UOP_ABS:
            op_ptx = "abs.f32 %f1, %f0;";
            break;
        case UOP_SIN:
            op_ptx = "sin.approx.f32 %f1, %f0;";
            break;
        case UOP_COS:
            op_ptx = "cos.approx.f32 %f1, %f0;";
            break;
        case UOP_RECIP:
            op_ptx = "rcp.approx.f32 %f1, %f0;";
            break;
        case UOP_SIGMOID:
            op_ptx = "mul.f32 %f2, %f0, 0fBFB8AA3B;\n"
                     "    ex2.approx.f32 %f3, %f2;\n"
                     "    add.f32 %f2, %f3, 0f3F800000;\n"
                     "    rcp.approx.f32 %f1, %f2;";
            break;
        case UOP_SILU:
            op_ptx = "mul.f32 %f2, %f0, 0fBFB8AA3B;\n"
                     "    ex2.approx.f32 %f3, %f2;\n"
                     "    add.f32 %f2, %f3, 0f3F800000;\n"
                     "    rcp.approx.f32 %f3, %f2;\n"
                     "    mul.f32 %f1, %f0, %f3;";
            break;
        case UOP_TANH:
            op_ptx = "add.f32 %f2, %f0, %f0;\n"
                     "    mul.f32 %f3, %f2, 0fBFB8AA3B;\n"
                     "    ex2.approx.f32 %f2, %f3;\n"
                     "    add.f32 %f3, %f2, 0f3F800000;\n"
                     "    rcp.approx.f32 %f2, %f3;\n"
                     "    add.f32 %f3, %f2, %f2;\n"
                     "    sub.f32 %f1, %f3, 0f3F800000;";
            break;
        default:
            cml_free(ptx);
            return NULL;
        }
        snprintf(ptx, buf_size,
                 ".version %s\n.target sm_%d\n.address_size 64\n\n"
                 ".visible .entry %s(\n"
                 "    .param .u64 param_in,\n"
                 "    .param .u64 param_out,\n"
                 "    .param .u32 param_n\n"
                 ") {\n"
                 "    .reg .pred %%p<2>;\n"
                 "    .reg .b32 %%r<8>;\n"
                 "    .reg .b64 %%rd<8>;\n"
                 "    .reg .f32 %%f<4>;\n\n"
                 "    mov.u32 %%r0, %%tid.x;\n"
                 "    mov.u32 %%r1, %%ctaid.x;\n"
                 "    mov.u32 %%r2, %%ntid.x;\n"
                 "    mad.lo.u32 %%r3, %%r1, %%r2, %%r0;\n"
                 "    ld.param.u32 %%r4, [param_n];\n"
                 "    setp.ge.u32 %%p0, %%r3, %%r4;\n"
                 "    @%%p0 ret;\n\n"
                 "    ld.param.u64 %%rd0, [param_in];\n"
                 "    ld.param.u64 %%rd1, [param_out];\n"
                 "    cvt.u64.u32 %%rd2, %%r3;\n"
                 "    shl.b64 %%rd2, %%rd2, 2;\n"
                 "    add.u64 %%rd0, %%rd0, %%rd2;\n"
                 "    add.u64 %%rd1, %%rd1, %%rd2;\n"
                 "    ld.global.f32 %%f0, [%%rd0];\n"
                 "    %s\n"
                 "    st.global.f32 [%%rd1], %%f1;\n"
                 "    ret;\n}\n",
                 nv_ptx_isa_for_sm(sm), sm, kname, op_ptx);
        break;
    }

    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV: {
        ptx = (char*)cml_malloc(buf_size);
        if (!ptx)
            return NULL;
        const char* op_ptx;
        switch (node->type) {
        case UOP_ADD:
            op_ptx = "add.f32 %f2, %f0, %f1;";
            break;
        case UOP_SUB:
            op_ptx = "sub.f32 %f2, %f0, %f1;";
            break;
        case UOP_MUL:
            op_ptx = "mul.f32 %f2, %f0, %f1;";
            break;
        case UOP_DIV:
            op_ptx = "div.approx.f32 %f2, %f0, %f1;";
            break;
        default:
            cml_free(ptx);
            return NULL;
        }
        snprintf(ptx, buf_size,
                 ".version %s\n.target sm_%d\n.address_size 64\n\n"
                 ".visible .entry %s(\n"
                 "    .param .u64 param_a,\n"
                 "    .param .u64 param_b,\n"
                 "    .param .u64 param_out,\n"
                 "    .param .u32 param_n\n"
                 ") {\n"
                 "    .reg .pred %%p<2>;\n"
                 "    .reg .b32 %%r<8>;\n"
                 "    .reg .b64 %%rd<8>;\n"
                 "    .reg .f32 %%f<4>;\n\n"
                 "    mov.u32 %%r0, %%tid.x;\n"
                 "    mov.u32 %%r1, %%ctaid.x;\n"
                 "    mov.u32 %%r2, %%ntid.x;\n"
                 "    mad.lo.u32 %%r3, %%r1, %%r2, %%r0;\n"
                 "    ld.param.u32 %%r4, [param_n];\n"
                 "    setp.ge.u32 %%p0, %%r3, %%r4;\n"
                 "    @%%p0 ret;\n\n"
                 "    ld.param.u64 %%rd0, [param_a];\n"
                 "    ld.param.u64 %%rd1, [param_b];\n"
                 "    ld.param.u64 %%rd2, [param_out];\n"
                 "    cvt.u64.u32 %%rd3, %%r3;\n"
                 "    shl.b64 %%rd3, %%rd3, 2;\n"
                 "    add.u64 %%rd0, %%rd0, %%rd3;\n"
                 "    add.u64 %%rd1, %%rd1, %%rd3;\n"
                 "    add.u64 %%rd2, %%rd2, %%rd3;\n"
                 "    ld.global.f32 %%f0, [%%rd0];\n"
                 "    ld.global.f32 %%f1, [%%rd1];\n"
                 "    %s\n"
                 "    st.global.f32 [%%rd2], %%f2;\n"
                 "    ret;\n}\n",
                 nv_ptx_isa_for_sm(sm), sm, kname, op_ptx);
        break;
    }

    default:
        break;
    }

    return ptx;
}

/**
 * Submit a GPU-side wait that stalls the channel until a semaphore reaches `value`.
 * @param drv (CMLNVDriver*)
 * @param sem_va (uint64_t)
 * @param value (uint32_t)
 * @return (int)
 */
int cml_nv_gpu_wait_semaphore(CMLNVDriver* drv, uint64_t sem_va, uint32_t value) {
#ifdef __linux__
    if (!drv || !drv->initialized)
        return -1;

    CMLNVPushbuf* pb = &drv->pushbuf;
    pb->pos          = 0;

    nv_push_semaphore_acquire(pb, sem_va, value);

    __sync_synchronize();
    nv_gpfifo_submit(drv, pb->gpu_va, pb->pos);
    return 0;
#else
    (void)drv;
    (void)sem_va;
    (void)value;
    return -1;
#endif
}

/**
 * Lazily create and cache a shared HCQ queue used by the graph-execution helpers.
 * @return (CMLHCQQueue*)
 */
static CMLHCQQueue* nv_exec_hcq_queue(void) {
    static CMLHCQQueue* queue;
    if (!queue)
        queue = cml_hcq_queue_create(CML_HCQ_NV);
    return queue;
}

/**
 * Upload host data to a buffer via the HCQ queue when available, else the direct path.
 * @param drv (CMLNVDriver*)
 * @param buf (CMLNVBuffer*)
 * @param src (const void*)
 * @param bytes (size_t)
 * @return (int)
 */
static int nv_exec_upload(CMLNVDriver* drv, CMLNVBuffer* buf, const void* src, size_t bytes) {
    CMLHCQQueue* q = nv_exec_hcq_queue();
    if (q)
        return cml_hcq_memcpy_h2d(q, buf, src, bytes);
    return cml_nv_buffer_upload(drv, buf, src, bytes);
}

/**
 * Download a buffer to host via the HCQ queue when available, else the direct path.
 * @param drv (CMLNVDriver*)
 * @param buf (CMLNVBuffer*)
 * @param dst (void*)
 * @param bytes (size_t)
 * @return (int)
 */
static int nv_exec_download(CMLNVDriver* drv, CMLNVBuffer* buf, void* dst, size_t bytes) {
    CMLHCQQueue* q = nv_exec_hcq_queue();
    if (q)
        return cml_hcq_memcpy_d2h(q, dst, buf, bytes);
    return cml_nv_buffer_download(drv, buf, dst, bytes);
}

/**
 * Synchronize via the HCQ queue when available, else the direct driver sync.
 * @param drv (CMLNVDriver*)
 * @return (int)
 */
static int nv_exec_sync(CMLNVDriver* drv) {
    CMLHCQQueue* q = nv_exec_hcq_queue();
    if (q)
        return cml_hcq_queue_synchronize(q);
    return cml_nv_synchronize(drv);
}

/**
 * Launch a kernel via the HCQ queue (packing a kernel descriptor) when available,
 * else the direct driver launch.
 * @param drv (CMLNVDriver*)
 * @param kernel (CMLNVKernel*)
 * @param grid (uint32_t[3])
 * @param block (uint32_t[3])
 * @param kargs (void**)
 * @param num_args (int)
 * @return (int)
 */
static int nv_exec_launch(CMLNVDriver* drv, CMLNVKernel* kernel, uint32_t grid[3],
                          uint32_t block[3], void** kargs, int num_args) {
    CMLHCQQueue* q = nv_exec_hcq_queue();
    if (q) {
        CMLHCQKernelDesc desc = {0};
        desc.compiled_kernel  = kernel;
        desc.grid[0]          = grid[0];
        desc.grid[1]          = grid[1];
        desc.grid[2]          = grid[2];
        desc.block[0]         = block[0];
        desc.block[1]         = block[1];
        desc.block[2]         = block[2];
        desc.args             = kargs;
        desc.num_args         = num_args;
        return cml_hcq_submit_kernel(q, &desc);
    }
    return cml_nv_kernel_launch(drv, kernel, grid, block, kargs, num_args);
}

/**
 * True when t is a dense, offset-free float32 tensor with host data and numel elements.
 * @param t const Tensor*
 * @param numel size_t
 * @return bool
 */
static bool nv_dense_f32(const Tensor* t, size_t numel) {
    return t && t->data && t->dtype == DTYPE_FLOAT32 && t->is_contiguous &&
           t->storage_offset == 0 && t->numel == numel;
}

/**
 * Execute an IR graph node by node: generate and compile PTX for supported elementwise
 * ops, run them through the GPU upload/launch/download path, else CPU fallback.
 * @param drv (CMLNVDriver*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_nv_execute_graph(CMLNVDriver* drv, CMLGraph_t ir) {
    if (!drv || !ir)
        return -1;
    if (!drv->initialized) {
        LOG_ERROR("NV driver: not initialized");
        return -1;
    }

    int sm = 75;
    if (drv->compute_cap_major > 0)
        sm = drv->compute_cap_major * 10 + drv->compute_cap_minor;

    struct IRNode* node = ir->head;
    while (node) {
        if (node->is_executed) {
            node = node->next;
            continue;
        }

        Tensor* output = node->output;
        if (!output) {
            node = node->next;
            continue;
        }

        bool gpu_ok = false;
        char* ptx   = NULL;
        if (output->dtype == DTYPE_FLOAT32 && output->numel > 0 && output->numel <= UINT32_MAX)
            ptx = cml_nv_gen_ptx_for_node(node, sm);

        if (ptx) {
            CMLNVKernel* kernel = cml_nv_kernel_compile_ptx(drv, ptx, "nv_auto_kernel");
            if (kernel) {
                size_t numel = 1;
                for (int d = 0; d < output->ndim; d++)
                    numel *= (size_t)output->shape[d];

                bool is_unary  = (node->num_inputs == 1);
                bool is_binary = (node->num_inputs == 2);

                if (is_unary && node->inputs && nv_dense_f32(node->inputs[0], numel)) {
                    Tensor* a    = node->inputs[0];
                    size_t bytes = numel * sizeof(float);

                    CMLNVBuffer* buf_in  = cml_nv_buffer_create(drv, bytes, true);
                    CMLNVBuffer* buf_out = cml_nv_buffer_create(drv, bytes, true);

                    if (buf_in && buf_out && nv_exec_upload(drv, buf_in, a->data, bytes) == 0) {
                        uint64_t n_arg        = (uint64_t)numel;
                        void* kargs[]         = {&buf_in->gpu_va, &buf_out->gpu_va, &n_arg};
                        uint32_t block_dim[3] = {256, 1, 1};
                        uint32_t grid_dim[3]  = {(uint32_t)((numel + 255) / 256), 1, 1};

                        if (nv_exec_launch(drv, kernel, grid_dim, block_dim, kargs, 3) == 0 &&
                            nv_exec_sync(drv) == 0) {
                            if (!output->data) {
                                output->data = cml_malloc(bytes);
                                if (output->data)
                                    output->owns_data = true;
                            }
                            if (output->data &&
                                nv_exec_download(drv, buf_out, output->data, bytes) == 0)
                                gpu_ok = true;
                        }
                    }

                    if (buf_in)
                        cml_nv_buffer_free(drv, buf_in);
                    if (buf_out)
                        cml_nv_buffer_free(drv, buf_out);
                } else if (is_binary && node->inputs && nv_dense_f32(node->inputs[0], numel) &&
                           nv_dense_f32(node->inputs[1], numel)) {
                    Tensor* a    = node->inputs[0];
                    Tensor* b    = node->inputs[1];
                    size_t bytes = numel * sizeof(float);

                    CMLNVBuffer* buf_a   = cml_nv_buffer_create(drv, bytes, true);
                    CMLNVBuffer* buf_b   = cml_nv_buffer_create(drv, bytes, true);
                    CMLNVBuffer* buf_out = cml_nv_buffer_create(drv, bytes, true);

                    if (buf_a && buf_b && buf_out &&
                        nv_exec_upload(drv, buf_a, a->data, bytes) == 0 &&
                        nv_exec_upload(drv, buf_b, b->data, bytes) == 0) {
                        uint64_t n_arg = (uint64_t)numel;
                        void* kargs[]  = {&buf_a->gpu_va, &buf_b->gpu_va, &buf_out->gpu_va, &n_arg};
                        uint32_t block_dim[3] = {256, 1, 1};
                        uint32_t grid_dim[3]  = {(uint32_t)((numel + 255) / 256), 1, 1};

                        if (nv_exec_launch(drv, kernel, grid_dim, block_dim, kargs, 4) == 0 &&
                            nv_exec_sync(drv) == 0) {
                            if (!output->data) {
                                output->data = cml_malloc(bytes);
                                if (output->data)
                                    output->owns_data = true;
                            }
                            if (output->data &&
                                nv_exec_download(drv, buf_out, output->data, bytes) == 0)
                                gpu_ok = true;
                        }
                    }

                    if (buf_a)
                        cml_nv_buffer_free(drv, buf_a);
                    if (buf_b)
                        cml_nv_buffer_free(drv, buf_b);
                    if (buf_out)
                        cml_nv_buffer_free(drv, buf_out);
                }

                cml_nv_kernel_free(drv, kernel);
            }
            cml_free(ptx);
        }

        if (!gpu_ok) {
            LOG_DEBUG("NV driver: GPU path failed for op %d, using CPU fallback", (int)node->type);
            if (cpu_execute_node(node) != 0) {
                LOG_ERROR("NV driver: CPU fallback failed for op %d", (int)node->type);
                return -1;
            }
        }

        node->is_executed = true;
        if (output)
            output->is_executed = true;
        node = node->next;
    }

    ir->is_executed = true;
    return 0;
}
