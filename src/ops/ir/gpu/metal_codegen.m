#include "ops/ir/gpu/metal_backend.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "ops/ir/gpu/cstyle.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"

#import <Metal/Metal.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MSL_BUF_SIZE 4096

#define TILE_SIZE     16
#define OPT_TILE      64
#define OPT_REG       8
#define OPT_TSK       16
#define REDUCE_WG    256

static void buf_appendf(char** buf, size_t* cap, size_t* len,
                         const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int needed = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);

    if (needed < 0) return;

    if (*len + (size_t)needed + 1 > *cap) {
        size_t ncap = *cap;
        while (*len + (size_t)needed + 1 > ncap) ncap *= 2;
        char* tmp = (char*)realloc(*buf, ncap);
        if (!tmp) { LOG_ERROR("metal_codegen: realloc failed"); return; }
        *buf = tmp;
        *cap = ncap;
    }

    va_start(ap, fmt);
    vsnprintf(*buf + *len, *cap - *len, fmt, ap);
    va_end(ap);
    *len += (size_t)needed;
}


char* cml_metal_generate_msl(struct IRNode* node) {
    if (!node) { LOG_ERROR("metal_codegen: NULL node"); return NULL; }

    size_t cap = MSL_BUF_SIZE;
    size_t len = 0;
    char* buf = (char*)malloc(cap);
    if (!buf) return NULL;
    buf[0] = '\0';

    buf_appendf(&buf, &cap, &len,
        "#include <metal_stdlib>\n"
        "using namespace metal;\n\n");

    UOpType type = node->type;

    const char* bin_expr = cml_cstyle_binary_expr(type);
    if (bin_expr) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device const float* b [[buffer(1)]],\n"
            "    device float* out     [[buffer(2)]],\n"
            "    constant uint& n      [[buffer(3)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = %s;\n"
            "}\n", bin_expr);
        return buf;
    }

    const char* un_expr = cml_cstyle_unary_expr(type);
    if (un_expr) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = %s;\n"
            "}\n", un_expr);
        return buf;
    }

    if (type == UOP_RELU) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx]; out[idx] = x < 0.0f ? 0.0f : x;\n"
            "}\n");
        return buf;
    }

    if (type == UOP_SIGMOID) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = 1.0f / (1.0f + exp(-a[idx]));\n"
            "}\n");
        return buf;
    }

    if (type == UOP_TANH) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = tanh(a[idx]);\n"
            "}\n");
        return buf;
    }

    if (type == UOP_RELU6) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx];\n"
            "    out[idx] = isnan(x) ? x : min(max(x, 0.0f), 6.0f);\n"
            "}\n");
        return buf;
    }

    if (type == UOP_ELU) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx];\n"
            "    out[idx] = x > 0.0f ? x : (exp(x) - 1.0f);\n"
            "}\n");
        return buf;
    }

    if (type == UOP_SELU) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float scale = 1.0507009873554805f, alpha = 1.6732632423543772f;\n"
            "    float x = a[idx];\n"
            "    out[idx] = scale * (x > 0.0f ? x : alpha * (exp(x) - 1.0f));\n"
            "}\n");
        return buf;
    }

    if (type == UOP_SILU) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx];\n"
            "    out[idx] = x / (1.0f + exp(-x));\n"
            "}\n");
        return buf;
    }

    if (type == UOP_MISH) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx];\n"
            "    out[idx] = x * tanh(max(x, 0.0f) + log(1.0f + exp(-fabs(x))));\n"
            "}\n");
        return buf;
    }

    if (type == UOP_HARDSWISH) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device float* out     [[buffer(1)]],\n"
            "    constant uint& n      [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx];\n"
            "    out[idx] = x > 3.0f ? x : (x < -3.0f ? 0.0f : x * (x + 3.0f) / 6.0f);\n"
            "}\n");
        return buf;
    }

    if (type == UOP_MAX) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* a [[buffer(0)]],\n"
            "    device const float* b [[buffer(1)]],\n"
            "    device float* out     [[buffer(2)]],\n"
            "    constant uint& n      [[buffer(3)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    float x = a[idx], y = b[idx];\n"
            "    out[idx] = (x != x || y != y) ? x + y : (x > y ? x : y);\n"
            "}\n");
        return buf;
    }

    if (type == UOP_FILL) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device float* out      [[buffer(0)]],\n"
            "    constant float& val    [[buffer(1)]],\n"
            "    constant uint& n       [[buffer(2)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = val;\n"
            "}\n");
        return buf;
    }

    if (type == UOP_WHERE) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* cond [[buffer(0)]],\n"
            "    device const float* a    [[buffer(1)]],\n"
            "    device const float* b    [[buffer(2)]],\n"
            "    device float* out        [[buffer(3)]],\n"
            "    constant uint& n         [[buffer(4)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = cond[idx] != 0.0f ? a[idx] : b[idx];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_GATHER) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* input   [[buffer(0)]],\n"
            "    device const float* indices [[buffer(1)]],\n"
            "    device float* out           [[buffer(2)]],\n"
            "    constant uint& n            [[buffer(3)]],\n"
            "    constant uint& C            [[buffer(4)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (idx >= n) return;\n"
            "    out[idx] = input[(int)indices[idx] * C + idx %% C];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_SUM) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* in     [[buffer(0)]],\n"
            "    device float* out          [[buffer(1)]],\n"
            "    constant uint& n           [[buffer(2)]],\n"
            "    threadgroup float* shmem   [[threadgroup(0)]],\n"
            "    uint lid  [[thread_position_in_threadgroup]],\n"
            "    uint gid  [[threadgroup_position_in_grid]],\n"
            "    uint lsize [[threads_per_threadgroup]]) {\n"
            "    uint i = gid * lsize + lid;\n"
            "    shmem[lid] = (i < n) ? in[i] : 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint s = lsize / 2; s > 0; s >>= 1) {\n"
            "        if (lid < s) shmem[lid] += shmem[lid + s];\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (lid == 0) out[gid] = shmem[0];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_MAX_REDUCE) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* in     [[buffer(0)]],\n"
            "    device float* out          [[buffer(1)]],\n"
            "    constant uint& n           [[buffer(2)]],\n"
            "    threadgroup float* shmem   [[threadgroup(0)]],\n"
            "    uint lid  [[thread_position_in_threadgroup]],\n"
            "    uint gid  [[threadgroup_position_in_grid]],\n"
            "    uint lsize [[threads_per_threadgroup]]) {\n"
            "    uint i = gid * lsize + lid;\n"
            "    shmem[lid] = (i < n) ? in[i] : -INFINITY;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint s = lsize / 2; s > 0; s >>= 1) {\n"
            "        if (lid < s) { float x = shmem[lid], y = shmem[lid + s];\n"
            "            shmem[lid] = (x != x || y != y) ? x + y : (x > y ? x : y); }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (lid == 0) out[gid] = shmem[0];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_MEAN) {
        /* mean = sum then divide; generate same kernel as SUM, division done in executor */
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* in     [[buffer(0)]],\n"
            "    device float* out          [[buffer(1)]],\n"
            "    constant uint& n           [[buffer(2)]],\n"
            "    threadgroup float* shmem   [[threadgroup(0)]],\n"
            "    uint lid  [[thread_position_in_threadgroup]],\n"
            "    uint gid  [[threadgroup_position_in_grid]],\n"
            "    uint lsize [[threads_per_threadgroup]]) {\n"
            "    uint i = gid * lsize + lid;\n"
            "    shmem[lid] = (i < n) ? in[i] : 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint s = lsize / 2; s > 0; s >>= 1) {\n"
            "        if (lid < s) shmem[lid] += shmem[lid + s];\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (lid == 0) out[gid] = shmem[0];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_MIN_REDUCE) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* in     [[buffer(0)]],\n"
            "    device float* out          [[buffer(1)]],\n"
            "    constant uint& n           [[buffer(2)]],\n"
            "    threadgroup float* shmem   [[threadgroup(0)]],\n"
            "    uint lid  [[thread_position_in_threadgroup]],\n"
            "    uint gid  [[threadgroup_position_in_grid]],\n"
            "    uint lsize [[threads_per_threadgroup]]) {\n"
            "    uint i = gid * lsize + lid;\n"
            "    shmem[lid] = (i < n) ? in[i] : INFINITY;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint s = lsize / 2; s > 0; s >>= 1) {\n"
            "        if (lid < s) { float x = shmem[lid], y = shmem[lid + s];\n"
            "            shmem[lid] = (x != x || y != y) ? x + y : (x < y ? x : y); }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (lid == 0) out[gid] = shmem[0];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_PROD) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* in     [[buffer(0)]],\n"
            "    device float* out          [[buffer(1)]],\n"
            "    constant uint& n           [[buffer(2)]],\n"
            "    threadgroup float* shmem   [[threadgroup(0)]],\n"
            "    uint lid  [[thread_position_in_threadgroup]],\n"
            "    uint gid  [[threadgroup_position_in_grid]],\n"
            "    uint lsize [[threads_per_threadgroup]]) {\n"
            "    uint i = gid * lsize + lid;\n"
            "    shmem[lid] = (i < n) ? in[i] : 1.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint s = lsize / 2; s > 0; s >>= 1) {\n"
            "        if (lid < s) shmem[lid] *= shmem[lid + s];\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (lid == 0) out[gid] = shmem[0];\n"
            "}\n");
        return buf;
    }

    if (type == UOP_MATMUL) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* A  [[buffer(0)]],\n"
            "    device const float* B  [[buffer(1)]],\n"
            "    device float* C        [[buffer(2)]],\n"
            "    constant uint& M       [[buffer(3)]],\n"
            "    constant uint& N       [[buffer(4)]],\n"
            "    constant uint& K       [[buffer(5)]],\n"
            "    uint2 tid [[thread_position_in_threadgroup]],\n"
            "    uint2 gid [[threadgroup_position_in_grid]]\n"
            ") {\n"
            "    threadgroup float As[16][16];\n"
            "    threadgroup float Bs[16][16];\n"
            "    uint row = gid.y * 16 + tid.y;\n"
            "    uint col = gid.x * 16 + tid.x;\n"
            "    float acc = 0.0f;\n"
            "    uint num_tiles = (K + 15) / 16;\n"
            "    for (uint t = 0; t < num_tiles; t++) {\n"
            "        uint a_col = t * 16 + tid.x;\n"
            "        uint b_row = t * 16 + tid.y;\n"
            "        As[tid.y][tid.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;\n"
            "        Bs[tid.y][tid.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "        for (uint k = 0; k < 16; k++) acc += As[tid.y][k] * Bs[k][tid.x];\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (row < M && col < N) C[row * N + col] = acc;\n"
            "}\n");
        return buf;
    }

    if (type == UOP_CONV2D) {
        buf_appendf(&buf, &cap, &len,
            "kernel void cml_kernel(\n"
            "    device const float* input  [[buffer(0)]],\n"
            "    device const float* weight [[buffer(1)]],\n"
            "    device const float* bias   [[buffer(2)]],\n"
            "    device float* out          [[buffer(3)]],\n"
            "    constant uint& batch       [[buffer(4)]],\n"
            "    constant uint& in_c        [[buffer(5)]],\n"
            "    constant uint& in_h        [[buffer(6)]],\n"
            "    constant uint& in_w        [[buffer(7)]],\n"
            "    constant uint& out_c       [[buffer(8)]],\n"
            "    constant uint& out_h       [[buffer(9)]],\n"
            "    constant uint& out_w       [[buffer(10)]],\n"
            "    constant uint& kH          [[buffer(11)]],\n"
            "    constant uint& kW          [[buffer(12)]],\n"
            "    constant uint& stride_h    [[buffer(13)]],\n"
            "    constant uint& stride_w    [[buffer(14)]],\n"
            "    constant uint& pad_h       [[buffer(15)]],\n"
            "    constant uint& pad_w       [[buffer(16)]],\n"
            "    constant uint& has_bias    [[buffer(17)]],\n"
            "    uint idx [[thread_position_in_grid]]\n"
            ") {\n"
            "    uint total = batch * out_c * out_h * out_w;\n"
            "    if (idx >= total) return;\n"
            "    uint ow = idx %% out_w; uint tmp = idx / out_w;\n"
            "    uint oh = tmp %% out_h; tmp = tmp / out_h;\n"
            "    uint oc = tmp %% out_c; uint b = tmp / out_c;\n"
            "    float acc = has_bias ? bias[oc] : 0.0f;\n"
            "    for (uint ic = 0; ic < in_c; ic++) {\n"
            "        for (uint fh = 0; fh < kH; fh++) {\n"
            "            for (uint fw = 0; fw < kW; fw++) {\n"
            "                int ih = (int)(oh * stride_h + fh) - (int)pad_h;\n"
            "                int iw = (int)(ow * stride_w + fw) - (int)pad_w;\n"
            "                if (ih >= 0 && ih < (int)in_h && iw >= 0 && iw < (int)in_w) {\n"
            "                    uint in_idx = b*(in_c*in_h*in_w)+ic*(in_h*in_w)+(uint)ih*in_w+(uint)iw;\n"
            "                    uint w_idx  = oc*(in_c*kH*kW)+ic*(kH*kW)+fh*kW+fw;\n"
            "                    acc += input[in_idx] * weight[w_idx];\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    out[idx] = acc;\n"
            "}\n");
        return buf;
    }

    LOG_WARNING("metal_codegen: Unsupported UOp type %d for MSL generation", (int)type);
    free(buf);
    return NULL;
}


static void* mtl_dyn_cache_lookup(CMLMetalBackend* b, int uop_type) {
    for (int i = 0; i < b->dyn_cache_count; i++) {
        if (b->dyn_cache[i].uop_type == uop_type)
            return b->dyn_cache[i].pso;
    }
    return NULL;
}

static void mtl_dyn_cache_insert(CMLMetalBackend* b, int uop_type, void* pso) {
    if (!pso || b->dyn_cache_count >= CML_MTL_DYN_CACHE_SIZE) return;
    CFRetain((CFTypeRef)pso);
    b->dyn_cache[b->dyn_cache_count].uop_type = uop_type;
    b->dyn_cache[b->dyn_cache_count].pso      = pso;
    b->dyn_cache_count++;
}


#ifdef CML_HAS_METAL


typedef struct {
    Tensor* tensor;
    void*   gpu_buf;  /* borrowed from backend buffer cache */
    bool    dirty;
} NodeBufEntry;

typedef struct {
    NodeBufEntry* e;
    int n;
    int cap;
} LiveSet;

static NodeBufEntry* find_gpu(LiveSet* l, Tensor* t) {
    for (int i = 0; i < l->n; i++) {
        if (l->e[i].tensor == t) return &l->e[i];
    }
    return NULL;
}

/**
 * Record or replace the GPU buffer bound to a tensor.
 * @param l LiveSet*
 * @param t Tensor*
 * @param gpu_buf void*
 * @param dirty bool
 * @return bool
 */
static bool live_put(LiveSet* l, Tensor* t, void* gpu_buf, bool dirty) {
    NodeBufEntry* e = find_gpu(l, t);
    if (!e) {
        if (l->n >= l->cap) {
            int ncap = l->cap * 2;
            NodeBufEntry* tmp = (NodeBufEntry*)realloc(l->e, (size_t)ncap * sizeof(NodeBufEntry));
            if (!tmp) return false;
            l->e   = tmp;
            l->cap = ncap;
        }
        e = &l->e[l->n++];
        e->tensor = t;
    }
    e->gpu_buf = gpu_buf;
    e->dirty   = dirty;
    return true;
}

static void* ensure_gpu(CMLMetalBackend* b, Tensor* t, LiveSet* live) {
    if (!t) return NULL;
    NodeBufEntry* e = find_gpu(live, t);
    if (e) return e->gpu_buf;
    if (!t->data) return NULL;
    size_t bytes = t->numel * sizeof(float); /* only float32 supported on Metal */

    bool is_input = (t->ir_node == NULL);
    void* gpu_buf = cml_metal_get_or_upload_buffer(b, t->data, bytes, is_input);
    if (!gpu_buf || !live_put(live, t, gpu_buf, false)) return NULL;
    return gpu_buf;
}

static int download_tensor(CMLMetalBackend* b, Tensor* t, NodeBufEntry* e) {
    size_t bytes = t->numel * sizeof(float);
    if (!t->data) {
        /* cml_malloc, not malloc: tensor_free releases owned data with
         * cml_free, which reads an allocation header in front of the pointer.
         * For a page-aligned malloc block that read faults (SIGBUS on macOS). */
        t->data = cml_malloc(bytes);
        if (!t->data) return -1;
        t->owns_data = true;
    }
    if (cml_metal_download_buffer(b, e->gpu_buf, t->data, bytes) != 0) return -1;
    e->dirty = false;
    return 0;
}

/**
 * Copy GPU-produced inputs of a node back to host memory before CPU execution.
 * @param b CMLMetalBackend*
 * @param node IRNode*
 * @param live LiveSet*
 * @return void
 */
static void sync_inputs_to_host(CMLMetalBackend* b, struct IRNode* node, LiveSet* live) {
    for (int i = 0; i < node->num_inputs; i++) {
        Tensor* inp = node->inputs[i];
        if (!inp) continue;
        NodeBufEntry* e = find_gpu(live, inp);
        if (e && e->dirty) download_tensor(b, inp, e);
    }
}

/**
 * True if a tensor can be bound as a dense float32 Metal buffer.
 * @param t Tensor*
 * @return bool
 */
static bool mtl_tensor_ok(Tensor* t) {
    return t && t->dtype == DTYPE_FLOAT32 && t->quant_type == CML_QUANT_NONE &&
           t->is_contiguous && t->storage_offset == 0;
}

/**
 * True if another node in the graph reads tensor t.
 * @param graph CMLGraph_t
 * @param t Tensor*
 * @param except IRNode*
 * @return bool
 */
static bool mtl_used_elsewhere(CMLGraph_t graph, Tensor* t, struct IRNode* except) {
    for (struct IRNode* n = graph->head; n; n = n->next) {
        if (n == except) continue;
        for (int i = 0; i < n->num_inputs; i++)
            if (n->inputs[i] == t) return true;
    }
    return false;
}

static int exec_reduce(CMLMetalBackend* b,
                        void* cmd_queue,   /* id<MTLCommandQueue> */
                        void* pso,         /* id<MTLComputePipelineState> */
                        void* buf_in,
                        void* buf_out,
                        size_t n,
                        bool is_mean) {
    (void)b;
    if (!pso || n == 0 || n > UINT32_MAX) return -1;

    @autoreleasepool {
        id<MTLCommandQueue>           queue    = (__bridge id<MTLCommandQueue>)cmd_queue;
        id<MTLComputePipelineState>   pipeline = (__bridge id<MTLComputePipelineState>)pso;
        id<MTLBuffer>                 mbuf_in  = (__bridge id<MTLBuffer>)buf_in;
        id<MTLBuffer>                 mbuf_out = (__bridge id<MTLBuffer>)buf_out;
        id<MTLDevice>                 device   = [queue device];

        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
        if (!cmdBuf || !enc) return -1;
        [enc setComputePipelineState:pipeline];

        id<MTLBuffer> cur = mbuf_in;
        size_t cur_n = n;
        do {
            NSUInteger lsize = REDUCE_WG;
            while (lsize > cur_n) lsize >>= 1;
            if (lsize < 1) lsize = 1;
            NSUInteger groups = (cur_n + lsize - 1) / lsize;

            id<MTLBuffer> dst = mbuf_out;
            if (groups > 1) {
                dst = [device newBufferWithLength:groups * sizeof(float)
                                          options:MTLResourceStorageModeShared];
                if (!dst) { [enc endEncoding]; return -1; }
            }
            uint32_t un = (uint32_t)cur_n;
            [enc setBuffer:cur offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&un length:sizeof(un) atIndex:2];
            [enc setThreadgroupMemoryLength:lsize * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(lsize, 1, 1)];
            cur   = dst;
            cur_n = groups;
        } while (cur_n > 1);

        [enc endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];

        if ([cmdBuf error]) return -1;

        if (is_mean) {
            float result;
            memcpy(&result, [mbuf_out contents], sizeof(float));
            result /= (float)n;
            memcpy([mbuf_out contents], &result, sizeof(float));
        }
    }

    return 0;
}


static bool is_view_op(UOpType type) {
    return type == UOP_RESHAPE || type == UOP_EXPAND || type == UOP_PERMUTE ||
           type == UOP_STRIDE  || type == UOP_SLICE;
}

static bool is_gpu_supported(UOpType type) {
    switch (type) {
    case UOP_MATMUL:
    case UOP_ADD: case UOP_SUB: case UOP_MUL: case UOP_DIV:
    case UOP_NEG: case UOP_EXP: case UOP_LOG: case UOP_SQRT:
    case UOP_RELU: case UOP_SIGMOID: case UOP_TANH:
    case UOP_RELU6: case UOP_ELU: case UOP_SELU: case UOP_SILU:
    case UOP_MISH: case UOP_HARDSWISH:
    case UOP_SUM: case UOP_MAX_REDUCE: case UOP_MIN_REDUCE: case UOP_MEAN:
    case UOP_FILL: case UOP_MAX: case UOP_WHERE:
    case UOP_PROD:
        return true;
    default:
        return false;
    }
}

static bool is_full_reduce(UOpType type) {
    return type == UOP_SUM || type == UOP_MEAN || type == UOP_MAX_REDUCE ||
           type == UOP_MIN_REDUCE || type == UOP_PROD;
}

/**
 * True if the Metal kernels support this node's operands and shapes.
 * @param node IRNode*
 * @return bool
 */
static bool mtl_node_eligible(struct IRNode* node) {
    Tensor* out = node->output;
    if (out->dtype != DTYPE_FLOAT32 || node->num_inputs > 8) return false;
    for (int i = 0; i < node->num_inputs; i++)
        if (!mtl_tensor_ok(node->inputs[i])) return false;

    if (node->type == UOP_MATMUL) {
        if (node->num_inputs != 2) return false;
        Tensor* a = node->inputs[0];
        Tensor* bt = node->inputs[1];
        return a->ndim == 2 && bt->ndim == 2 && out->ndim == 2 &&
               a->shape[1] == bt->shape[0] && out->shape[0] == a->shape[0] &&
               out->shape[1] == bt->shape[1];
    }
    if (is_full_reduce(node->type))
        return node->num_inputs == 1 && out->numel == 1 && node->inputs[0]->numel > 0;
    if (node->type == UOP_FILL) return node->num_inputs == 0;
    if (node->type == UOP_ELU) {
        ClampParams* cp = (ClampParams*)node->params;
        if (cp && cp->min_val != 1.0f) return false;
    }
    int want = (node->type == UOP_WHERE) ? 3 : (cml_cstyle_binary_expr(node->type) ||
                                                node->type == UOP_MAX) ? 2 : 1;
    if (node->num_inputs != want) return false;
    for (int i = 0; i < node->num_inputs; i++)
        if (node->inputs[i]->numel != out->numel) return false;
    return true;
}


int cml_metal_execute_graph(CMLMetalBackend* backend, CMLGraph_t graph) {
    if (!backend || !backend->initialized) {
        LOG_ERROR("metal_execute_graph: backend not initialized");
        return -1;
    }
    if (!graph) {
        LOG_ERROR("metal_execute_graph: NULL graph");
        return -1;
    }

    LiveSet live_set = { NULL, 0, 512 };
    live_set.e = (NodeBufEntry*)calloc((size_t)live_set.cap, sizeof(NodeBufEntry));
    if (!live_set.e) return -1;
    LiveSet* live = &live_set;

    struct IRNode* node = graph->head;

    while (node) {
        if (node->is_executed) {
            node = node->next;
            continue;
        }
        if (!node->output) {
            node = node->next;
            continue;
        }

        Tensor* out = node->output;

        if (is_view_op(node->type)) {
            sync_inputs_to_host(backend, node, live);
            cpu_execute_node(node);
            node->is_executed = true;
            out->is_executed  = true;
            node = node->next;
            continue;
        }

        if (!is_gpu_supported(node->type) || !mtl_node_eligible(node)) {
            if (!is_gpu_supported(node->type))
                LOG_WARNING("Metal: unsupported op %d, falling back to CPU", (int)node->type);
            goto cpu_fallback;
        }

        if (node->type == UOP_MATMUL && backend->k_matmul_fused_bias_relu) {
            struct IRNode* add_n  = node->next;
            struct IRNode* relu_n = add_n ? add_n->next : NULL;
            Tensor* mm_out = out;

            if (add_n && relu_n && add_n->output && relu_n->output &&
                add_n->type  == UOP_ADD  && !add_n->is_executed &&
                relu_n->type == UOP_RELU && !relu_n->is_executed &&
                add_n->num_inputs == 2 && relu_n->num_inputs == 1 &&
                (add_n->inputs[0] == mm_out || add_n->inputs[1] == mm_out) &&
                relu_n->inputs[0] == add_n->output &&
                add_n->output->numel == mm_out->numel &&
                relu_n->output->numel == mm_out->numel &&
                relu_n->output->dtype == DTYPE_FLOAT32 &&
                !mtl_used_elsewhere(graph, mm_out, add_n) &&
                !mtl_used_elsewhere(graph, add_n->output, relu_n)) {

                Tensor* bias_t    = (add_n->inputs[0] == mm_out) ? add_n->inputs[1]
                                                                  : add_n->inputs[0];
                Tensor* final_out = relu_n->output;
                Tensor* ta = node->inputs[0], *tb = node->inputs[1];
                int fM = mm_out->shape[0], fN = mm_out->shape[1];
                int fK = ta->shape[1];

                if (mtl_tensor_ok(bias_t) && bias_t->ndim >= 1 &&
                    bias_t->shape[bias_t->ndim - 1] == fN && (int)bias_t->numel == fN &&
                    (fM % OPT_TILE) == 0 && (fN % OPT_TILE) == 0 && (fK % OPT_TSK) == 0 &&
                    fM > 0 && fN > 0 && fK > 0) {

                    void* ba    = ensure_gpu(backend, ta,     live);
                    void* bb2   = ensure_gpu(backend, tb,     live);
                    void* bbias = ensure_gpu(backend, bias_t, live);
                    size_t final_bytes = final_out->numel * sizeof(float);
                    void* bfinal = (ba && bb2 && bbias)
                                       ? cml_metal_alloc_output_buffer(backend, (void*)final_out,
                                                                       final_bytes)
                                       : NULL;
                    if (bfinal) {
                        bool ok = false;
                        @autoreleasepool {
                            id<MTLCommandQueue> queue =
                                (__bridge id<MTLCommandQueue>)backend->command_queue;
                            id<MTLComputePipelineState> pso =
                                (__bridge id<MTLComputePipelineState>)backend->k_matmul_fused_bias_relu;

                            id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:(__bridge id<MTLBuffer>)ba    offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)bb2   offset:0 atIndex:1];
                            [enc setBuffer:(__bridge id<MTLBuffer>)bbias offset:0 atIndex:2];
                            [enc setBuffer:(__bridge id<MTLBuffer>)bfinal offset:0 atIndex:3];
                            uint32_t uM = (uint32_t)fM, uN = (uint32_t)fN, uK = (uint32_t)fK;
                            [enc setBytes:&uM length:4 atIndex:4];
                            [enc setBytes:&uN length:4 atIndex:5];
                            [enc setBytes:&uK length:4 atIndex:6];
                            [enc setThreadgroupMemoryLength:16*65*sizeof(float) atIndex:0];
                            [enc setThreadgroupMemoryLength:16*65*sizeof(float) atIndex:1];
                            MTLSize gs = MTLSizeMake((NSUInteger)(fN/OPT_TILE),
                                                     (NSUInteger)(fM/OPT_TILE), 1);
                            MTLSize ls = MTLSizeMake(OPT_REG, OPT_REG, 1);
                            [enc dispatchThreadgroups:gs threadsPerThreadgroup:ls];
                            [enc endEncoding];
                            [cmdBuf commit];
                            [cmdBuf waitUntilCompleted];
                            ok = cmdBuf && ![cmdBuf error];
                        }
                        if (ok && live_put(live, final_out, bfinal, true)) {
                            node->is_executed = out->is_executed = true;
                            add_n->is_executed = add_n->output->is_executed = true;
                            relu_n->is_executed = final_out->is_executed = true;
                            node = relu_n->next;
                            continue;
                        }
                    }
                }
            }
        }

        void* bufs_in[8] = {0};
        bool input_ok = true;
        for (int i = 0; i < node->num_inputs; i++) {
            bufs_in[i] = ensure_gpu(backend, node->inputs[i], live);
            if (!bufs_in[i]) { input_ok = false; break; }
        }
        if (!input_ok) goto cpu_fallback;

        {
            size_t out_bytes = out->numel * sizeof(float);
            void* gpu_out = cml_metal_alloc_output_buffer(backend, (void*)out, out_bytes);
            if (!gpu_out) goto cpu_fallback;

            int rc = 0;

            if (node->type == UOP_MATMUL) {
                Tensor* a_t  = node->inputs[0];
                Tensor* b_t  = node->inputs[1];
                int M = a_t->shape[0];
                int K = a_t->shape[1];
                int N = b_t->shape[1];

                if (backend->k_matmul_opt && M > 0 && N > 0 && K > 0 &&
                    (M % OPT_TILE) == 0 && (N % OPT_TILE) == 0 && (K % OPT_TSK) == 0) {
                    @autoreleasepool {
                        id<MTLCommandQueue> queue =
                            (__bridge id<MTLCommandQueue>)backend->command_queue;
                        id<MTLComputePipelineState> pso =
                            (__bridge id<MTLComputePipelineState>)backend->k_matmul_opt;

                        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:(__bridge id<MTLBuffer>)bufs_in[0] offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)bufs_in[1] offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)gpu_out     offset:0 atIndex:2];
                        uint32_t uM=(uint32_t)M, uN=(uint32_t)N, uK=(uint32_t)K;
                        [enc setBytes:&uM length:4 atIndex:3];
                        [enc setBytes:&uN length:4 atIndex:4];
                        [enc setBytes:&uK length:4 atIndex:5];
                        [enc setThreadgroupMemoryLength:OPT_TSK*65*sizeof(float) atIndex:0];
                        [enc setThreadgroupMemoryLength:OPT_TSK*65*sizeof(float) atIndex:1];
                        MTLSize gs = MTLSizeMake((NSUInteger)(N/OPT_TILE),
                                                 (NSUInteger)(M/OPT_TILE), 1);
                        MTLSize ls = MTLSizeMake(OPT_REG, OPT_REG, 1);
                        [enc dispatchThreadgroups:gs threadsPerThreadgroup:ls];
                        [enc endEncoding];
                        [cmdBuf commit];
                        [cmdBuf waitUntilCompleted];
                        rc = (!cmdBuf || [cmdBuf error]) ? -1 : 0;
                    }
                } else if (M > 0 && N > 0) {
                    char* msl = cml_metal_generate_msl(node);
                    if (!msl) { rc = -1; goto check_rc; }
                    CMLMetalKernel* k = cml_metal_compile_msl(backend, msl, "cml_kernel");
                    free(msl);
                    if (!k) { rc = -1; goto check_rc; }

                    @autoreleasepool {
                        id<MTLCommandQueue> queue =
                            (__bridge id<MTLCommandQueue>)backend->command_queue;
                        id<MTLComputePipelineState> pso =
                            (__bridge id<MTLComputePipelineState>)k->pipeline;

                        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:(__bridge id<MTLBuffer>)bufs_in[0] offset:0 atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)bufs_in[1] offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)gpu_out     offset:0 atIndex:2];
                        uint32_t uM=(uint32_t)M, uN=(uint32_t)N, uK=(uint32_t)K;
                        [enc setBytes:&uM length:4 atIndex:3];
                        [enc setBytes:&uN length:4 atIndex:4];
                        [enc setBytes:&uK length:4 atIndex:5];
                        size_t ng_x = ((size_t)N + 15) / 16;
                        size_t ng_y = ((size_t)M + 15) / 16;
                        MTLSize gs = MTLSizeMake(ng_x, ng_y, 1);
                        MTLSize ls = MTLSizeMake(16, 16, 1);
                        [enc dispatchThreadgroups:gs threadsPerThreadgroup:ls];
                        [enc endEncoding];
                        [cmdBuf commit];
                        [cmdBuf waitUntilCompleted];
                        rc = (!cmdBuf || [cmdBuf error]) ? -1 : 0;
                    }
                    cml_metal_kernel_free(k);
                } else {
                    rc = -1;
                }
            } else if (node->type == UOP_SUM || node->type == UOP_MEAN) {
                rc = exec_reduce(backend, backend->command_queue,
                                 backend->k_sum_reduce, bufs_in[0], gpu_out,
                                 node->inputs[0]->numel, (node->type == UOP_MEAN));
            } else if (node->type == UOP_MAX_REDUCE) {
                rc = exec_reduce(backend, backend->command_queue,
                                 backend->k_max_reduce, bufs_in[0], gpu_out,
                                 node->inputs[0]->numel, false);
            } else {
                void* static_pso = NULL;
                switch (node->type) {
                case UOP_FILL:    static_pso = backend->k_fill;    break;
                case UOP_RELU:    static_pso = backend->k_relu;    break;
                case UOP_SIGMOID: static_pso = backend->k_sigmoid; break;
                case UOP_TANH:    static_pso = backend->k_tanh_k;  break;
                default: break;
                }

                if (static_pso) {
                    @autoreleasepool {
                        id<MTLCommandQueue> queue =
                            (__bridge id<MTLCommandQueue>)backend->command_queue;
                        id<MTLComputePipelineState> pso =
                            (__bridge id<MTLComputePipelineState>)static_pso;

                        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
                        [enc setComputePipelineState:pso];

                        if (node->type == UOP_FILL) {
                            [enc setBuffer:(__bridge id<MTLBuffer>)gpu_out offset:0 atIndex:0];
                            float val = node->params ? ((FillParams*)node->params)->value : 0.0f;
                            uint32_t un = (uint32_t)out->numel;
                            [enc setBytes:&val length:sizeof(float) atIndex:1];
                            [enc setBytes:&un  length:sizeof(uint32_t) atIndex:2];
                        } else {
                            [enc setBuffer:(__bridge id<MTLBuffer>)bufs_in[0] offset:0 atIndex:0];
                            [enc setBuffer:(__bridge id<MTLBuffer>)gpu_out     offset:0 atIndex:1];
                            uint32_t un = (uint32_t)out->numel;
                            [enc setBytes:&un length:sizeof(uint32_t) atIndex:2];
                        }
                        NSUInteger gsize = ((NSUInteger)out->numel + 255) / 256;
                        [enc dispatchThreadgroups:MTLSizeMake(gsize, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc endEncoding];
                        [cmdBuf commit];
                        [cmdBuf waitUntilCompleted];
                        rc = (!cmdBuf || [cmdBuf error]) ? -1 : 0;
                    }
                } else {
                    void* cached_dpso = mtl_dyn_cache_lookup(backend, (int)node->type);

                    if (!cached_dpso) {
                        char* msl = cml_metal_generate_msl(node);
                        if (!msl) { rc = -1; goto check_rc; }
                        CMLMetalKernel* k = cml_metal_compile_msl(backend, msl, "cml_kernel");
                        free(msl);
                        if (!k) { rc = -1; goto check_rc; }
                        mtl_dyn_cache_insert(backend, (int)node->type, k->pipeline);
                        cached_dpso = mtl_dyn_cache_lookup(backend, (int)node->type);
                        if (!cached_dpso) {
                            cached_dpso = k->pipeline;
                            CFRetain((CFTypeRef)cached_dpso);
                        }
                        cml_metal_kernel_free(k);
                    } else {
                        CFRetain((CFTypeRef)cached_dpso);
                    }

                    if (is_full_reduce(node->type)) {
                        rc = exec_reduce(backend, backend->command_queue, cached_dpso,
                                         bufs_in[0], gpu_out, node->inputs[0]->numel, false);
                    } else {
                        @autoreleasepool {
                            id<MTLCommandQueue> queue =
                                (__bridge id<MTLCommandQueue>)backend->command_queue;
                            id<MTLComputePipelineState> pso =
                                (__bridge id<MTLComputePipelineState>)cached_dpso;

                            id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
                            [enc setComputePipelineState:pso];

                            NSUInteger bidx = 0;
                            for (int i = 0; i < node->num_inputs; i++)
                                [enc setBuffer:(__bridge id<MTLBuffer>)bufs_in[i]
                                       offset:0 atIndex:bidx++];
                            [enc setBuffer:(__bridge id<MTLBuffer>)gpu_out
                                   offset:0 atIndex:bidx++];

                            uint32_t un = (uint32_t)out->numel;
                            [enc setBytes:&un length:sizeof(uint32_t) atIndex:bidx++];

                            NSUInteger ng = ((NSUInteger)out->numel + 255) / 256;
                            [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [enc endEncoding];
                            [cmdBuf commit];
                            [cmdBuf waitUntilCompleted];
                            rc = (!cmdBuf || [cmdBuf error]) ? -1 : 0;
                        }
                    }
                    CFRelease((CFTypeRef)cached_dpso);
                }
            }

        check_rc:
            if (rc != 0 || !live_put(live, out, gpu_out, true)) goto cpu_fallback;

            node->is_executed = true;
            out->is_executed  = true;
            node = node->next;
            continue;
        }

    cpu_fallback:
        sync_inputs_to_host(backend, node, live);
        cpu_execute_node(node);
        node->is_executed = true;
        out->is_executed  = true;
        {
            void* gbuf = NULL;
            if (out->data && out->numel > 0 && out->dtype == DTYPE_FLOAT32)
                gbuf = cml_metal_get_or_upload_buffer(backend, out->data,
                                                      out->numel * sizeof(float), false);
            if (gbuf) {
                live_put(live, out, gbuf, false);
            } else {
                NodeBufEntry* stale = find_gpu(live, out);
                if (stale) *stale = live->e[--live->n];
            }
        }
        node = node->next;
        continue;
    }

    node = graph->head;
    while (node) {
        if (node->output && node->is_executed) {
            Tensor* t = node->output;
            NodeBufEntry* e = find_gpu(live, t);
            if (e && e->dirty) {
                bool consumed = false;
                if (!t->data) {
                    for (struct IRNode* later = node->next; later && !consumed;
                         later = later->next) {
                        if (!later->is_executed) continue;
                        for (int i = 0; i < later->num_inputs; i++) {
                            if (later->inputs[i] == t) { consumed = true; break; }
                        }
                    }
                }
                if (!consumed) download_tensor(backend, t, e);
            }
        }
        node = node->next;
    }

    cml_metal_release_intermediate_buffers(backend);

    graph->is_executed = true;
    free(live_set.e);

    return 0;
}

#else /* !CML_HAS_METAL */
int cml_metal_execute_graph(CMLMetalBackend* backend, CMLGraph_t graph) {
    (void)backend; (void)graph; return -1;
}
#endif /* CML_HAS_METAL */
