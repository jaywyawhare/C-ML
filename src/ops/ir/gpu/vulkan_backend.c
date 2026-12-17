#include "ops/ir/gpu/vulkan_backend.h"
#include "ops/ir/gpu/gpu_match.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/ir/schedule.h"
#include "tensor/tensor.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "ops/ir/gpu/vk_shaders.h"

#include "core/dynlib.h"
#ifdef __linux__
#define VULKAN_LIB_NAME "libvulkan.so.1"
#elif defined(__APPLE__)
#include "alloc/cml_allocator.h"
#define VULKAN_LIB_NAME "libvulkan.1.dylib"
#elif defined(_WIN32)
#define VULKAN_LIB_NAME "vulkan-1.dll"
#else
#define VULKAN_LIB_NAME NULL
#endif

typedef struct {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo_t* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
} VkInstanceCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
} VkDeviceQueueCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo_t* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
} VkDeviceCreateInfo_t;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t _limits_and_sparse[1024];
} VkPhysicalDeviceProperties_t;

typedef struct {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties_t;

#define VK_QUEUE_COMPUTE_BIT 0x00000002

typedef struct {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType_t;

typedef struct {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap_t;

typedef struct {
    uint32_t memoryTypeCount;
    VkMemoryType_t memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap_t memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties_t;

#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x01
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x02
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x04

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo_t;

#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT 0x01
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x02
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x20

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo_t;

#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x02

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
} VkCommandBufferBeginInfo_t;

#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x01

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
} VkFenceCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const void* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const void* pSignalSemaphores;
} VkSubmitInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
} VkShaderModuleCreateInfo_t;

typedef struct {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
} VkDescriptorSetLayoutBinding_t;

#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_SHADER_STAGE_COMPUTE_BIT 0x20

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding_t* pBindings;
} VkDescriptorSetLayoutCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const void* pPushConstantRanges;
} VkPipelineLayoutCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
} VkPipelineShaderStageCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo_t stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo_t;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize_t* pPoolSizes;
} VkDescriptorPoolCreateInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
} VkDescriptorSetAllocateInfo_t;

typedef struct {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo_t* pBufferInfo;
    const void* pTexelBufferView;
} VkWriteDescriptorSet_t;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy_t;

typedef struct {
    uint32_t sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
} VkMemoryBarrier_t;

#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800
#define VK_PIPELINE_STAGE_TRANSFER_BIT 0x00001000
#define VK_ACCESS_SHADER_WRITE_BIT 0x00000040
#define VK_ACCESS_SHADER_READ_BIT 0x00000020
#define VK_ACCESS_TRANSFER_WRITE_BIT 0x00000100
#define VK_ACCESS_TRANSFER_READ_BIT 0x00000080
#define VK_PIPELINE_BIND_POINT_COMPUTE 1

/**
 * dlopen the Vulkan loader, logging on failure; NULL for a NULL name.
 * @param name (const char*)
 * @return (void*)
 */
static void* vk_load_library(const char* name) {
    if (!name)
        return NULL;
    void* lib = CML_DLOPEN(name, RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        LOG_DEBUG("Failed to load %s: %s", name, CML_DLERROR());
    }
    return lib;
}

/**
 * Resolve a symbol from the loaded Vulkan loader.
 * @param lib (void*)
 * @param name (const char*)
 * @return (void*)
 */
static void* vk_get_symbol(void* lib, const char* name) { return CML_DLSYM(lib, name); }

/**
 * Close the Vulkan loader library.
 * @param lib (void*)
 * @return (void)
 */
static void vk_unload_library(void* lib) {
    if (lib)
        CML_DLCLOSE(lib);
}

#define VK_LOAD_FUNC(name)                                                                         \
    backend->name = vk_get_symbol(backend->vulkan_lib, #name);                                     \
    if (!backend->name) {                                                                          \
        LOG_ERROR("Failed to load Vulkan function: %s", #name);                                    \
        return -1;                                                                                 \
    }

/**
 * Resolve all Vulkan entry points into the backend's pointer table; -1 if any is missing.
 * @param backend (CMLVulkanBackend*)
 * @return (int)
 */
static int load_vulkan_functions(CMLVulkanBackend* backend) {
    VK_LOAD_FUNC(vkCreateInstance);
    VK_LOAD_FUNC(vkDestroyInstance);
    VK_LOAD_FUNC(vkEnumeratePhysicalDevices);
    VK_LOAD_FUNC(vkGetPhysicalDeviceProperties);
    VK_LOAD_FUNC(vkGetPhysicalDeviceMemoryProperties);
    VK_LOAD_FUNC(vkGetPhysicalDeviceQueueFamilyProperties);
    VK_LOAD_FUNC(vkCreateDevice);
    VK_LOAD_FUNC(vkDestroyDevice);
    VK_LOAD_FUNC(vkGetDeviceQueue);
    VK_LOAD_FUNC(vkAllocateMemory);
    VK_LOAD_FUNC(vkFreeMemory);
    VK_LOAD_FUNC(vkMapMemory);
    VK_LOAD_FUNC(vkUnmapMemory);
    VK_LOAD_FUNC(vkCreateBuffer);
    VK_LOAD_FUNC(vkDestroyBuffer);
    VK_LOAD_FUNC(vkGetBufferMemoryRequirements);
    VK_LOAD_FUNC(vkBindBufferMemory);
    VK_LOAD_FUNC(vkCreateCommandPool);
    VK_LOAD_FUNC(vkDestroyCommandPool);
    VK_LOAD_FUNC(vkAllocateCommandBuffers);
    VK_LOAD_FUNC(vkFreeCommandBuffers);
    VK_LOAD_FUNC(vkBeginCommandBuffer);
    VK_LOAD_FUNC(vkEndCommandBuffer);
    VK_LOAD_FUNC(vkResetCommandBuffer);
    VK_LOAD_FUNC(vkQueueSubmit);
    VK_LOAD_FUNC(vkQueueWaitIdle);
    VK_LOAD_FUNC(vkCreateFence);
    VK_LOAD_FUNC(vkDestroyFence);
    VK_LOAD_FUNC(vkWaitForFences);
    VK_LOAD_FUNC(vkResetFences);
    VK_LOAD_FUNC(vkCreateShaderModule);
    VK_LOAD_FUNC(vkDestroyShaderModule);
    VK_LOAD_FUNC(vkCreateComputePipelines);
    VK_LOAD_FUNC(vkDestroyPipeline);
    VK_LOAD_FUNC(vkCreatePipelineLayout);
    VK_LOAD_FUNC(vkDestroyPipelineLayout);
    VK_LOAD_FUNC(vkCreateDescriptorSetLayout);
    VK_LOAD_FUNC(vkDestroyDescriptorSetLayout);
    VK_LOAD_FUNC(vkCreateDescriptorPool);
    VK_LOAD_FUNC(vkDestroyDescriptorPool);
    VK_LOAD_FUNC(vkAllocateDescriptorSets);
    VK_LOAD_FUNC(vkUpdateDescriptorSets);
    VK_LOAD_FUNC(vkCmdBindPipeline);
    VK_LOAD_FUNC(vkCmdBindDescriptorSets);
    VK_LOAD_FUNC(vkCmdDispatch);
    VK_LOAD_FUNC(vkCmdCopyBuffer);
    VK_LOAD_FUNC(vkCmdPipelineBarrier);
    VK_LOAD_FUNC(vkDeviceWaitIdle);
    return 0;
}

#undef VK_LOAD_FUNC

/**
 * Probe for a Vulkan loader exposing vkCreateInstance (Linux only).
 * @return (bool)
 */
bool cml_vulkan_available(void) {
#ifndef __linux__
    (void)VULKAN_LIB_NAME;
    return false;
#else
    if (!VULKAN_LIB_NAME)
        return false;
    void* lib = vk_load_library(VULKAN_LIB_NAME);
    if (!lib)
        return false;
    void* fn = vk_get_symbol(lib, "vkCreateInstance");
    vk_unload_library(lib);
    return fn != NULL;
#endif
}

/**
 * Allocate a zeroed Vulkan backend handle.
 * @return (CMLVulkanBackend*)
 */
CMLVulkanBackend* cml_vulkan_backend_create(void) {
    CMLVulkanBackend* backend = (CMLVulkanBackend*)cml_calloc(1, sizeof(CMLVulkanBackend));
    if (!backend) {
        LOG_ERROR("Failed to allocate Vulkan backend");
        return NULL;
    }
    return backend;
}

/**
 * Find the first memory type matching the type-bits mask and required property flags.
 * @param mem_props (VkPhysicalDeviceMemoryProperties_t*)
 * @param type_bits (uint32_t)
 * @param required_flags (VkFlags)
 * @return (uint32_t)
 */
static uint32_t find_memory_type(VkPhysicalDeviceMemoryProperties_t* mem_props, uint32_t type_bits,
                                 VkFlags required_flags) {
    if (!mem_props)
        return UINT32_MAX;
    for (uint32_t i = 0; i < mem_props->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (mem_props->memoryTypes[i].propertyFlags & required_flags) == required_flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

/**
 * Create the instance/device, pick a compute queue and memory types, and open a command pool.
 * @param backend (CMLVulkanBackend*)
 * @return (int)
 */
int cml_vulkan_backend_init(CMLVulkanBackend* backend) {
    if (!backend)
        return -1;
    if (backend->initialized)
        return 0;

    backend->vulkan_lib = vk_load_library(VULKAN_LIB_NAME);
    if (!backend->vulkan_lib) {
        LOG_ERROR("Failed to load Vulkan library");
        return -1;
    }

    if (load_vulkan_functions(backend) != 0) {
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }

    VkApplicationInfo_t app_info = {0};
    app_info.sType               = 0;
    app_info.pApplicationName    = "C-ML";
    app_info.applicationVersion  = 1;
    app_info.pEngineName         = "C-ML";
    app_info.engineVersion       = 1;
    app_info.apiVersion          = (1u << 22) | (2u << 12);

    VkInstanceCreateInfo_t inst_info = {0};
    inst_info.sType                  = 1;
    inst_info.pApplicationInfo       = &app_info;

    VkResult res = backend->vkCreateInstance(&inst_info, NULL, &backend->instance);
    if (res != VK_SUCCESS) {
        LOG_ERROR("vkCreateInstance failed: %d", res);
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }

    uint32_t dev_count = 0;
    backend->vkEnumeratePhysicalDevices(backend->instance, &dev_count, NULL);
    if (dev_count == 0) {
        LOG_ERROR("No Vulkan physical devices found");
        backend->vkDestroyInstance(backend->instance, NULL);
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }

    VkPhysicalDevice* devices = (VkPhysicalDevice*)cml_calloc(dev_count, sizeof(VkPhysicalDevice));
    if (!devices) {
        backend->vkDestroyInstance(backend->instance, NULL);
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }
    backend->vkEnumeratePhysicalDevices(backend->instance, &dev_count, devices);
    backend->physical_device = devices[0];
    cml_free(devices);

    VkPhysicalDeviceProperties_t props = {0};
    backend->vkGetPhysicalDeviceProperties(backend->physical_device, &props);
    snprintf(backend->device_name, sizeof(backend->device_name), "%s", props.deviceName);
    backend->api_version = props.apiVersion;

    VkPhysicalDeviceMemoryProperties_t mem_props = {0};
    backend->vkGetPhysicalDeviceMemoryProperties(backend->physical_device, &mem_props);

    backend->memory_type_device_local =
        find_memory_type(&mem_props, UINT32_MAX, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    backend->memory_type_host_visible = find_memory_type(&mem_props, UINT32_MAX,
                                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    backend->total_memory = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++) {
        if (mem_props.memoryHeaps[i].flags & 0x01)
            backend->total_memory += mem_props.memoryHeaps[i].size;
    }

    uint32_t qf_count = 0;
    backend->vkGetPhysicalDeviceQueueFamilyProperties(backend->physical_device, &qf_count, NULL);
    VkQueueFamilyProperties_t* qf_props =
        qf_count
            ? (VkQueueFamilyProperties_t*)cml_calloc(qf_count, sizeof(VkQueueFamilyProperties_t))
            : NULL;
    if (qf_props)
        backend->vkGetPhysicalDeviceQueueFamilyProperties(backend->physical_device, &qf_count,
                                                          qf_props);

    backend->compute_queue_family = UINT32_MAX;
    for (uint32_t i = 0; qf_props && i < qf_count; i++) {
        if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            backend->compute_queue_family = i;
            break;
        }
    }
    cml_free(qf_props);

    if (backend->compute_queue_family == UINT32_MAX) {
        LOG_ERROR("No Vulkan compute queue family found");
        backend->vkDestroyInstance(backend->instance, NULL);
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }

    float queue_priority                 = 1.0f;
    VkDeviceQueueCreateInfo_t queue_info = {0};
    queue_info.sType                     = 2;
    queue_info.queueFamilyIndex          = backend->compute_queue_family;
    queue_info.queueCount                = 1;
    queue_info.pQueuePriorities          = &queue_priority;

    VkDeviceCreateInfo_t dev_info = {0};
    dev_info.sType                = 3;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos    = &queue_info;

    res = backend->vkCreateDevice(backend->physical_device, &dev_info, NULL, &backend->device);
    if (res != VK_SUCCESS) {
        LOG_ERROR("vkCreateDevice failed: %d", res);
        backend->vkDestroyInstance(backend->instance, NULL);
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }

    backend->vkGetDeviceQueue(backend->device, backend->compute_queue_family, 0,
                              &backend->compute_queue);

    VkCommandPoolCreateInfo_t pool_info = {0};
    pool_info.sType                     = 39;
    pool_info.flags                     = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex          = backend->compute_queue_family;

    res = backend->vkCreateCommandPool(backend->device, &pool_info, NULL, &backend->command_pool);
    if (res != VK_SUCCESS) {
        LOG_ERROR("vkCreateCommandPool failed: %d", res);
        backend->vkDestroyDevice(backend->device, NULL);
        backend->vkDestroyInstance(backend->instance, NULL);
        vk_unload_library(backend->vulkan_lib);
        backend->vulkan_lib = NULL;
        return -1;
    }

    backend->initialized = true;
    LOG_INFO("Vulkan backend initialized: %s (API %u.%u.%u, %zu MB VRAM)", backend->device_name,
             (backend->api_version >> 22), (backend->api_version >> 12) & 0x3FF,
             backend->api_version & 0xFFF, backend->total_memory / (1024 * 1024));
    return 0;
}

/**
 * Wait for idle, destroy the command pool/device/instance, and free the backend.
 * @param backend (CMLVulkanBackend*)
 * @return (void)
 */
void cml_vulkan_backend_free(CMLVulkanBackend* backend) {
    if (!backend)
        return;

    if (backend->initialized) {
        if (backend->device) {
            backend->vkDeviceWaitIdle(backend->device);
            for (int i = 0; i < 3; i++)
                cml_vulkan_kernel_free(backend, backend->builtin_kernels[i]);
            if (backend->command_pool)
                backend->vkDestroyCommandPool(backend->device, backend->command_pool, NULL);
            backend->vkDestroyDevice(backend->device, NULL);
        }
        if (backend->instance)
            backend->vkDestroyInstance(backend->instance, NULL);
    }

    if (backend->vulkan_lib)
        vk_unload_library(backend->vulkan_lib);

    cml_free(backend);
}

/**
 * Create a storage buffer and backing memory; host-visible buffers are persistently mapped.
 * @param backend (CMLVulkanBackend*)
 * @param size (VkDeviceSize)
 * @param device_local (bool)
 * @return (CMLVulkanBuffer*)
 */
CMLVulkanBuffer* cml_vulkan_buffer_create(CMLVulkanBackend* backend, VkDeviceSize size,
                                          bool device_local) {
    if (!backend || !backend->initialized || size == 0)
        return NULL;

    CMLVulkanBuffer* buf = (CMLVulkanBuffer*)cml_calloc(1, sizeof(CMLVulkanBuffer));
    if (!buf)
        return NULL;

    buf->size            = size;
    buf->is_device_local = device_local;

    VkBufferCreateInfo_t buf_info = {0};
    buf_info.sType                = 12;
    buf_info.size                 = size;
    buf_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buf_info.sharingMode = 0;

    VkResult res = backend->vkCreateBuffer(backend->device, &buf_info, NULL, &buf->buffer);
    if (res != VK_SUCCESS) {
        cml_free(buf);
        return NULL;
    }

    VkMemoryRequirements_t mem_reqs = {0};
    backend->vkGetBufferMemoryRequirements(backend->device, buf->buffer, &mem_reqs);

    VkPhysicalDeviceMemoryProperties_t mem_props = {0};
    backend->vkGetPhysicalDeviceMemoryProperties(backend->physical_device, &mem_props);
    uint32_t mem_type = find_memory_type(&mem_props, mem_reqs.memoryTypeBits,
                                         device_local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                                      : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    if (mem_type == UINT32_MAX && device_local)
        mem_type = find_memory_type(&mem_props, mem_reqs.memoryTypeBits, 0);
    if (mem_type == UINT32_MAX) {
        backend->vkDestroyBuffer(backend->device, buf->buffer, NULL);
        cml_free(buf);
        return NULL;
    }

    VkMemoryAllocateInfo_t alloc_info = {0};
    alloc_info.sType                  = 5;
    alloc_info.allocationSize         = mem_reqs.size;
    alloc_info.memoryTypeIndex        = mem_type;

    res = backend->vkAllocateMemory(backend->device, &alloc_info, NULL, &buf->memory);
    if (res != VK_SUCCESS) {
        backend->vkDestroyBuffer(backend->device, buf->buffer, NULL);
        cml_free(buf);
        return NULL;
    }

    res = backend->vkBindBufferMemory(backend->device, buf->buffer, buf->memory, 0);
    if (res != VK_SUCCESS) {
        backend->vkFreeMemory(backend->device, buf->memory, NULL);
        backend->vkDestroyBuffer(backend->device, buf->buffer, NULL);
        cml_free(buf);
        return NULL;
    }

    if (!device_local) {
        res = backend->vkMapMemory(backend->device, buf->memory, 0, size, 0, &buf->mapped);
        if (res != VK_SUCCESS || !buf->mapped) {
            buf->mapped = NULL;
            cml_vulkan_buffer_free(backend, buf);
            return NULL;
        }
    }

    return buf;
}

/**
 * Unmap, free the memory, destroy the buffer, and free the wrapper.
 * @param backend (CMLVulkanBackend*)
 * @param buf (CMLVulkanBuffer*)
 * @return (void)
 */
void cml_vulkan_buffer_free(CMLVulkanBackend* backend, CMLVulkanBuffer* buf) {
    if (!backend || !buf)
        return;

    if (buf->mapped)
        backend->vkUnmapMemory(backend->device, buf->memory);
    if (buf->memory)
        backend->vkFreeMemory(backend->device, buf->memory, NULL);
    if (buf->buffer)
        backend->vkDestroyBuffer(backend->device, buf->buffer, NULL);
    cml_free(buf);
}

/**
 * Record, submit and wait for a one-shot buffer-to-buffer copy; -1 on any Vulkan failure.
 * @param backend (CMLVulkanBackend*)
 * @param src (VkBuffer)
 * @param dst (VkBuffer)
 * @param size (size_t)
 * @return (int)
 */
static int vk_copy_buffer_sync(CMLVulkanBackend* backend, VkBuffer src, VkBuffer dst, size_t size) {
    VkCommandBufferAllocateInfo_t alloc_info = {0};
    alloc_info.sType                         = 40;
    alloc_info.commandPool                   = backend->command_pool;
    alloc_info.level                         = 0;
    alloc_info.commandBufferCount            = 1;

    VkCommandBuffer cmd = NULL;
    if (backend->vkAllocateCommandBuffers(backend->device, &alloc_info, &cmd) != VK_SUCCESS || !cmd)
        return -1;

    int rc                                = -1;
    VkCommandBufferBeginInfo_t begin_info = {0};
    begin_info.sType                      = 42;
    begin_info.flags                      = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (backend->vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS)
        goto out;

    VkBufferCopy_t region = {0, 0, size};
    backend->vkCmdCopyBuffer(cmd, src, dst, 1, &region);

    if (backend->vkEndCommandBuffer(cmd) != VK_SUCCESS)
        goto out;

    VkSubmitInfo_t submit     = {0};
    submit.sType              = 4;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers    = &cmd;

    if (backend->vkQueueSubmit(backend->compute_queue, 1, &submit, NULL) != VK_SUCCESS)
        goto out;
    if (backend->vkQueueWaitIdle(backend->compute_queue) != VK_SUCCESS)
        goto out;
    rc = 0;

out:
    backend->vkFreeCommandBuffers(backend->device, backend->command_pool, 1, &cmd);
    return rc;
}

/**
 * Upload host data: direct memcpy if mapped, else via a staging buffer and copy command.
 * @param backend (CMLVulkanBackend*)
 * @param dst (CMLVulkanBuffer*)
 * @param src (const void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_vulkan_buffer_upload(CMLVulkanBackend* backend, CMLVulkanBuffer* dst, const void* src,
                             size_t size) {
    if (!backend || !dst || !src || size > dst->size)
        return -1;
    if (size == 0)
        return 0;

    if (dst->mapped) {
        memcpy(dst->mapped, src, size);
        return 0;
    }

    CMLVulkanBuffer* staging = cml_vulkan_buffer_create(backend, size, false);
    if (!staging)
        return -1;

    memcpy(staging->mapped, src, size);
    int rc = vk_copy_buffer_sync(backend, staging->buffer, dst->buffer, size);
    cml_vulkan_buffer_free(backend, staging);
    return rc;
}

/**
 * Download device data: direct memcpy if mapped, else copy to a staging buffer and read back.
 * @param backend (CMLVulkanBackend*)
 * @param src (CMLVulkanBuffer*)
 * @param dst (void*)
 * @param size (size_t)
 * @return (int)
 */
int cml_vulkan_buffer_download(CMLVulkanBackend* backend, CMLVulkanBuffer* src, void* dst,
                               size_t size) {
    if (!backend || !src || !dst || size > src->size)
        return -1;
    if (size == 0)
        return 0;

    if (src->mapped) {
        memcpy(dst, src->mapped, size);
        return 0;
    }

    CMLVulkanBuffer* staging = cml_vulkan_buffer_create(backend, size, false);
    if (!staging)
        return -1;

    int rc = vk_copy_buffer_sync(backend, src->buffer, staging->buffer, size);
    if (rc == 0)
        memcpy(dst, staging->mapped, size);
    cml_vulkan_buffer_free(backend, staging);
    return rc;
}

/**
 * Build a compute pipeline from SPIR-V with `num_buffers` storage bindings + descriptor set.
 * @param backend (CMLVulkanBackend*)
 * @param spirv (const uint32_t*)
 * @param spirv_size (size_t)
 * @param entry_point (const char*)
 * @param num_buffers (int)
 * @return (CMLVulkanKernel*)
 */
CMLVulkanKernel* cml_vulkan_kernel_create(CMLVulkanBackend* backend, const uint32_t* spirv,
                                          size_t spirv_size, const char* entry_point,
                                          int num_buffers) {
    if (!backend || !backend->initialized || !spirv || spirv_size == 0)
        return NULL;
    if (num_buffers < 1 || num_buffers > VK_MAX_BUFFERS_PER_KERNEL)
        return NULL;

    CMLVulkanKernel* kernel = (CMLVulkanKernel*)cml_calloc(1, sizeof(CMLVulkanKernel));
    if (!kernel)
        return NULL;
    backend->kernels_created++;
    kernel->num_buffers = num_buffers;
    kernel->name        = cml_strdup(entry_point ? entry_point : "main");
    if (!kernel->name) {
        cml_free(kernel);
        return NULL;
    }

    VkShaderModuleCreateInfo_t sm_info = {0};
    sm_info.sType                      = 16;
    sm_info.codeSize                   = spirv_size;
    sm_info.pCode                      = spirv;

    VkResult res =
        backend->vkCreateShaderModule(backend->device, &sm_info, NULL, &kernel->shader_module);
    if (res != VK_SUCCESS)
        goto fail;

    VkDescriptorSetLayoutBinding_t* bindings = (VkDescriptorSetLayoutBinding_t*)cml_calloc(
        num_buffers, sizeof(VkDescriptorSetLayoutBinding_t));
    if (!bindings)
        goto fail;
    for (int i = 0; i < num_buffers; i++) {
        bindings[i].binding         = (uint32_t)i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo_t dsl_info = {0};
    dsl_info.sType                             = 32;
    dsl_info.bindingCount                      = (uint32_t)num_buffers;
    dsl_info.pBindings                         = bindings;

    res = backend->vkCreateDescriptorSetLayout(backend->device, &dsl_info, NULL,
                                               &kernel->desc_layout);
    cml_free(bindings);
    if (res != VK_SUCCESS)
        goto fail;

    VkPipelineLayoutCreateInfo_t pl_info = {0};
    pl_info.sType                        = 30;
    pl_info.setLayoutCount               = 1;
    pl_info.pSetLayouts                  = &kernel->desc_layout;

    res =
        backend->vkCreatePipelineLayout(backend->device, &pl_info, NULL, &kernel->pipeline_layout);
    if (res != VK_SUCCESS)
        goto fail;

    VkComputePipelineCreateInfo_t cp_info = {0};
    cp_info.sType                         = 29;
    cp_info.stage.sType                   = 18;
    cp_info.stage.stage                   = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_info.stage.module                  = kernel->shader_module;
    cp_info.stage.pName                   = kernel->name;
    cp_info.layout                        = kernel->pipeline_layout;
    cp_info.basePipelineIndex             = -1;

    res = backend->vkCreateComputePipelines(backend->device, NULL, 1, &cp_info, NULL,
                                            &kernel->pipeline);
    if (res != VK_SUCCESS)
        goto fail;

    VkDescriptorPoolSize_t pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)num_buffers};
    VkDescriptorPoolCreateInfo_t dp_info = {0};
    dp_info.sType                        = 33;
    dp_info.maxSets                      = 1;
    dp_info.poolSizeCount                = 1;
    dp_info.pPoolSizes                   = &pool_size;

    res = backend->vkCreateDescriptorPool(backend->device, &dp_info, NULL, &kernel->desc_pool);
    if (res != VK_SUCCESS)
        goto fail;

    VkDescriptorSetAllocateInfo_t ds_info = {0};
    ds_info.sType                         = 34;
    ds_info.descriptorPool                = kernel->desc_pool;
    ds_info.descriptorSetCount            = 1;
    ds_info.pSetLayouts                   = &kernel->desc_layout;

    res = backend->vkAllocateDescriptorSets(backend->device, &ds_info, &kernel->desc_set);
    if (res != VK_SUCCESS)
        goto fail;

    return kernel;

fail:
    cml_vulkan_kernel_free(backend, kernel);
    return NULL;
}

/**
 * Destroy the kernel's descriptor pool, pipeline, layouts, and shader module.
 * @param backend (CMLVulkanBackend*)
 * @param kernel (CMLVulkanKernel*)
 * @return (void)
 */
void cml_vulkan_kernel_free(CMLVulkanBackend* backend, CMLVulkanKernel* kernel) {
    if (!backend || !kernel)
        return;

    if (kernel->desc_pool)
        backend->vkDestroyDescriptorPool(backend->device, kernel->desc_pool, NULL);
    if (kernel->pipeline)
        backend->vkDestroyPipeline(backend->device, kernel->pipeline, NULL);
    if (kernel->pipeline_layout)
        backend->vkDestroyPipelineLayout(backend->device, kernel->pipeline_layout, NULL);
    if (kernel->desc_layout)
        backend->vkDestroyDescriptorSetLayout(backend->device, kernel->desc_layout, NULL);
    if (kernel->shader_module)
        backend->vkDestroyShaderModule(backend->device, kernel->shader_module, NULL);
    cml_free(kernel->name);
    cml_free(kernel);
}

/**
 * Point a descriptor-set binding at a storage buffer via vkUpdateDescriptorSets.
 * @param backend (CMLVulkanBackend*)
 * @param kernel (CMLVulkanKernel*)
 * @param binding (int)
 * @param buffer (CMLVulkanBuffer*)
 * @return (int)
 */
int cml_vulkan_kernel_bind_buffer(CMLVulkanBackend* backend, CMLVulkanKernel* kernel, int binding,
                                  CMLVulkanBuffer* buffer) {
    if (!backend || !kernel || !buffer)
        return -1;
    if (binding < 0 || binding >= kernel->num_buffers)
        return -1;

    VkDescriptorBufferInfo_t buf_info = {0};
    buf_info.buffer                   = buffer->buffer;
    buf_info.offset                   = 0;
    buf_info.range                    = buffer->size;

    VkWriteDescriptorSet_t write = {0};
    write.sType                  = 35;
    write.dstSet                 = kernel->desc_set;
    write.dstBinding             = (uint32_t)binding;
    write.descriptorCount        = 1;
    write.descriptorType         = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo            = &buf_info;

    backend->vkUpdateDescriptorSets(backend->device, 1, &write, 0, NULL);
    return 0;
}

/**
 * Record and submit a dispatch of (gx,gy,gz) workgroups with a barrier, waiting on a fence.
 * @param backend (CMLVulkanBackend*)
 * @param kernel (CMLVulkanKernel*)
 * @param gx (uint32_t)
 * @param gy (uint32_t)
 * @param gz (uint32_t)
 * @return (int)
 */
int cml_vulkan_kernel_dispatch(CMLVulkanBackend* backend, CMLVulkanKernel* kernel, uint32_t gx,
                               uint32_t gy, uint32_t gz) {
    if (!backend || !kernel)
        return -1;

    VkCommandBufferAllocateInfo_t alloc_info = {0};
    alloc_info.sType                         = 40;
    alloc_info.commandPool                   = backend->command_pool;
    alloc_info.level                         = 0;
    alloc_info.commandBufferCount            = 1;

    VkCommandBuffer cmd = NULL;
    VkResult res        = backend->vkAllocateCommandBuffers(backend->device, &alloc_info, &cmd);
    if (res != VK_SUCCESS || !cmd)
        return -1;

    int rc        = -1;
    VkFence fence = NULL;

    VkCommandBufferBeginInfo_t begin_info = {0};
    begin_info.sType                      = 42;
    begin_info.flags                      = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (backend->vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS)
        goto out;

    backend->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel->pipeline);
    backend->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel->pipeline_layout,
                                     0, 1, &kernel->desc_set, 0, NULL);

    backend->vkCmdDispatch(cmd, gx, gy, gz);

    VkMemoryBarrier_t barrier = {0};
    barrier.sType             = 46;
    barrier.srcAccessMask     = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask     = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    backend->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0, 1, &barrier, 0, NULL, 0, NULL);

    if (backend->vkEndCommandBuffer(cmd) != VK_SUCCESS)
        goto out;

    VkFenceCreateInfo_t fence_info = {0};
    fence_info.sType               = 8;
    if (backend->vkCreateFence(backend->device, &fence_info, NULL, &fence) != VK_SUCCESS) {
        fence = NULL;
        goto out;
    }

    VkSubmitInfo_t submit     = {0};
    submit.sType              = 4;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers    = &cmd;

    if (backend->vkQueueSubmit(backend->compute_queue, 1, &submit, fence) != VK_SUCCESS)
        goto out;
    if (backend->vkWaitForFences(backend->device, 1, &fence, 1, UINT64_MAX) != VK_SUCCESS)
        goto out;
    rc = 0;

out:
    if (fence)
        backend->vkDestroyFence(backend->device, fence, NULL);
    backend->vkFreeCommandBuffers(backend->device, backend->command_pool, 1, &cmd);
    return rc;
}

static CMLVulkanBackend* g_vk_backend = NULL;
static int g_vk_backend_tried         = 0;

/**
 * Lazily create and init the shared process-wide backend; NULL if Vulkan is unavailable.
 * @return (CMLVulkanBackend*)
 */
CMLVulkanBackend* cml_vulkan_get_backend(void) {
    if (g_vk_backend_tried)
        return g_vk_backend;
    g_vk_backend_tried = 1;
    if (!cml_vulkan_available())
        return NULL;
    CMLVulkanBackend* be = cml_vulkan_backend_create();
    if (be && cml_vulkan_backend_init(be) == 0) {
        g_vk_backend = be;
    } else if (be) {
        cml_vulkan_backend_free(be);
    }
    return g_vk_backend;
}

/**
 * Classify an op for GPU dispatch: 1 binary, 2 unary, 3 matmul, 0 unsupported; sets *op_code.
 * @param t (UOpType)
 * @param num_inputs (int)
 * @param op_code (int*)
 * @return (int)
 */
static int vk_classify(UOpType t, int num_inputs, int* op_code) {
    *op_code = 0;
    if (t == UOP_MATMUL)
        return 3;
    if (num_inputs == 2) {
        switch (t) {
        case UOP_ADD:
            *op_code = 0;
            return 1;
        case UOP_SUB:
            *op_code = 1;
            return 1;
        case UOP_MUL:
            *op_code = 2;
            return 1;
        case UOP_DIV:
            *op_code = 3;
            return 1;
        case UOP_MAX:
            *op_code = 4;
            return 1;
        default:
            return 0;
        }
    }
    if (num_inputs == 1) {
        switch (t) {
        case UOP_RELU:
            *op_code = 0;
            return 2;
        case UOP_NEG:
            *op_code = 1;
            return 2;
        case UOP_EXP:
            *op_code = 2;
            return 2;
        case UOP_SQRT:
            *op_code = 3;
            return 2;
        case UOP_SQUARE:
            *op_code = 4;
            return 2;
        case UOP_SIGMOID:
            *op_code = 5;
            return 2;
        case UOP_TANH:
            *op_code = 6;
            return 2;
        case UOP_ABS:
            *op_code = 7;
            return 2;
        case UOP_LOG:
            *op_code = 8;
            return 2;
        case UOP_RECIP:
            *op_code = 9;
            return 2;
        case UOP_RSQRT:
            *op_code = 10;
            return 2;
        default:
            return 0;
        }
    }
    return 0;
}

/**
 * Return the cached pipeline for built-in shader `kind` (1 binary, 2 unary, 3 matmul), building it
 * on first use; dispatch waits for completion, so its descriptor set is free for the next node.
 * @param backend (CMLVulkanBackend*)
 * @param kind (int)
 * @param spv (const uint32_t*)
 * @param spv_size (size_t)
 * @param num_bufs (int)
 * @return (CMLVulkanKernel*)
 */
static CMLVulkanKernel* vk_builtin_kernel(CMLVulkanBackend* backend, int kind, const uint32_t* spv,
                                          size_t spv_size, int num_bufs) {
    CMLVulkanKernel** slot = &backend->builtin_kernels[kind - 1];
    if (!*slot)
        *slot = cml_vulkan_kernel_create(backend, spv, spv_size, "main", num_bufs);
    return *slot;
}

/**
 * Execute one float32 IR node on the GPU; 0 on success, -1 if unsupported (caller falls back to
 * CPU).
 * @param backend (CMLVulkanBackend*)
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_vulkan_execute_node(CMLVulkanBackend* backend, struct IRNode* node) {
    if (!backend || !backend->initialized || !node || !node->output)
        return -1;

    Tensor* out = node->output;
    if (out->dtype != DTYPE_FLOAT32 || out->numel == 0)
        return -1;

    if (cml_ir_node_host_fused(node))
        return -1;

    int op_code = 0;
    int kind    = vk_classify(node->type, node->num_inputs, &op_code);
    if (kind == 0)
        return -1;

    Tensor* in0 = (node->num_inputs >= 1 && node->inputs) ? node->inputs[0] : NULL;
    Tensor* in1 = (node->num_inputs >= 2 && node->inputs) ? node->inputs[1] : NULL;
    if (!in0 || !in0->data || in0->dtype != DTYPE_FLOAT32)
        return -1;
    if ((kind == 1 || kind == 3) && (!in1 || !in1->data || in1->dtype != DTYPE_FLOAT32))
        return -1;
    if (out->numel > UINT32_MAX - 255u)
        return -1;
    if (kind == 2 && in0->numel != out->numel)
        return -1;
    if (kind == 1 && (!cml_gpu_modulo_bcast_ok(in0, out) || !cml_gpu_modulo_bcast_ok(in1, out)))
        return -1;

    uint32_t P[4] = {0, 0, 0, 0};
    uint32_t gx = 1, gy = 1;
    const uint32_t* spv = NULL;
    size_t spv_size     = 0;
    int num_bufs        = 0;
    size_t n            = out->numel;

    if (kind == 3) {
        if (in0->ndim != 2 || in1->ndim != 2 || out->ndim != 2)
            return -1;
        uint32_t M = (uint32_t)out->shape[0], N = (uint32_t)out->shape[1];
        uint32_t K = (uint32_t)in0->shape[1];
        if ((uint32_t)in1->shape[0] != K || (uint32_t)in0->shape[0] != M ||
            (uint32_t)in1->shape[1] != N)
            return -1;
        P[0]     = M;
        P[1]     = N;
        P[2]     = K;
        gx       = (N + 15u) / 16u;
        gy       = (M + 15u) / 16u;
        spv      = VK_SPV_MATMUL;
        spv_size = VK_SPV_MATMUL_SIZE;
        num_bufs = 4;
    } else if (kind == 1) {
        P[0]     = (uint32_t)n;
        P[1]     = (uint32_t)op_code;
        P[2]     = (uint32_t)in0->numel;
        P[3]     = (uint32_t)in1->numel;
        gx       = ((uint32_t)n + 255u) / 256u;
        spv      = VK_SPV_BINARY;
        spv_size = VK_SPV_BINARY_SIZE;
        num_bufs = 4;
    } else {
        P[0]     = (uint32_t)n;
        P[1]     = (uint32_t)op_code;
        gx       = ((uint32_t)n + 255u) / 256u;
        spv      = VK_SPV_UNARY;
        spv_size = VK_SPV_UNARY_SIZE;
        num_bufs = 3;
    }

    if (gx > 65535u || gy > 65535u)
        return -1;

    if (!out->data) {
        out->data = cml_calloc(n, sizeof(float));
        if (!out->data)
            return -1;
        out->owns_data = true;
    }

    CMLVulkanKernel* kernel = vk_builtin_kernel(backend, kind, spv, spv_size, num_bufs);
    if (!kernel)
        return -1;

    int rc                 = -1;
    CMLVulkanBuffer* b_in0 = cml_vulkan_buffer_create(backend, in0->numel * sizeof(float), true);
    CMLVulkanBuffer* b_out = cml_vulkan_buffer_create(backend, n * sizeof(float), true);
    CMLVulkanBuffer* b_in1 =
        in1 ? cml_vulkan_buffer_create(backend, in1->numel * sizeof(float), true) : NULL;
    CMLVulkanBuffer* b_par = cml_vulkan_buffer_create(backend, sizeof(P), true);
    if (!b_in0 || !b_out || !b_par || (in1 && !b_in1))
        goto done;

    if (cml_vulkan_buffer_upload(backend, b_in0, in0->data, in0->numel * sizeof(float)) != 0)
        goto done;
    if (b_in1 &&
        cml_vulkan_buffer_upload(backend, b_in1, in1->data, in1->numel * sizeof(float)) != 0)
        goto done;
    if (cml_vulkan_buffer_upload(backend, b_par, P, sizeof(P)) != 0)
        goto done;

    cml_vulkan_kernel_bind_buffer(backend, kernel, 0, b_in0);
    cml_vulkan_kernel_bind_buffer(backend, kernel, 1, b_out);
    if (kind == 2) {
        cml_vulkan_kernel_bind_buffer(backend, kernel, 2, b_par);
    } else {
        cml_vulkan_kernel_bind_buffer(backend, kernel, 2, b_in1);
        cml_vulkan_kernel_bind_buffer(backend, kernel, 3, b_par);
    }

    if (cml_vulkan_kernel_dispatch(backend, kernel, gx, gy, 1) != 0)
        goto done;
    if (cml_vulkan_buffer_download(backend, b_out, out->data, n * sizeof(float)) != 0)
        goto done;
    rc = 0;

done:
    if (b_in0)
        cml_vulkan_buffer_free(backend, b_in0);
    if (b_in1)
        cml_vulkan_buffer_free(backend, b_in1);
    if (b_out)
        cml_vulkan_buffer_free(backend, b_out);
    if (b_par)
        cml_vulkan_buffer_free(backend, b_par);
    return rc;
}

/**
 * Run each IR node via the per-node GPU path, falling back to the CPU for unsupported nodes.
 * @param backend (CMLVulkanBackend*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_vulkan_execute_graph(CMLVulkanBackend* backend, CMLGraph_t ir) {
    if (!backend || !backend->initialized || !ir)
        return -1;

    for (struct IRNode* node = ir->head; node; node = node->next) {
        if (node->is_executed && node->output && node->output->is_executed)
            continue;
        if (!node->output)
            continue;
        if (cml_vulkan_execute_node(backend, node) != 0) {
            LOG_DEBUG("Vulkan: node op=%d unsupported, falling back to CPU", node->type);
            if (cpu_execute_node(node) != 0)
                return -1;
        }
        node->is_executed         = true;
        node->output->is_executed = true;
    }
    return 0;
}

/**
 * Block until the device finishes all submitted work (vkDeviceWaitIdle).
 * @param backend (CMLVulkanBackend*)
 * @return (int)
 */
int cml_vulkan_synchronize(CMLVulkanBackend* backend) {
    if (!backend || !backend->initialized)
        return -1;
    return backend->vkDeviceWaitIdle(backend->device) == VK_SUCCESS ? 0 : -1;
}
