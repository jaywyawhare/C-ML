#include "ops/ir/gpu/webgpu_backend.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "core/logging.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include "alloc/cml_allocator.h"

#define WGSL_BUF_INIT_SIZE 4096

#define TILE_SIZE 16

#define WGSL_ISNAN_FN                                                                              \
    "fn cml_isnan(v : f32) -> bool {\n"                                                            \
    "    return (bitcast<u32>(v) & 0x7FFFFFFFu) > 0x7F800000u;\n"                                  \
    "}\n\n"

/**
 * printf-append into a growable heap buffer, doubling capacity as needed.
 * @param buf (char**)
 * @param cap (size_t*)
 * @param len (size_t*)
 * @param fmt (const char*)
 * @param ... variadic arguments
 * @return (void)
 */
static void wgsl_appendf(char** buf, size_t* cap, size_t* len, const char* fmt, ...) {
    if (!*buf)
        return;
    va_list ap;
    va_start(ap, fmt);
    int needed = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);

    if (needed < 0) {
        cml_free(*buf);
        *buf = NULL;
        return;
    }

    size_t new_cap = *cap;
    while (*len + (size_t)needed + 1 > new_cap)
        new_cap *= 2;
    if (new_cap != *cap) {
        char* tmp = (char*)cml_realloc(*buf, new_cap);
        if (!tmp) {
            LOG_ERROR("wgsl_codegen: realloc failed");
            cml_free(*buf);
            *buf = NULL;
            return;
        }
        *buf = tmp;
        *cap = new_cap;
    }

    va_start(ap, fmt);
    vsnprintf(*buf + *len, *cap - *len, fmt, ap);
    va_end(ap);

    *len += (size_t)needed;
}

/**
 * Allocate an empty WGSL source buffer, initializing its capacity/length counters.
 * @param cap (size_t*)
 * @param len (size_t*)
 * @return (char*)
 */
static char* wgsl_buf_new(size_t* cap, size_t* len) {
    *cap      = WGSL_BUF_INIT_SIZE;
    *len      = 0;
    char* buf = (char*)cml_malloc(*cap);
    if (buf)
        buf[0] = '\0';
    return buf;
}

/**
 * Emit an element-wise binary-op WGSL compute shader (result[idx] = x OP y); with `broadcast`
 * the operands are read through the numpy-broadcast strides in the uniform. NULL if `type` is
 * not a supported binary op.
 * @param type (UOpType)
 * @param broadcast (bool)
 * @return (char*)
 */
static char* wgsl_binary_kernel(UOpType type, bool broadcast) {
    static const char* const fmod_fn =
        "fn cml_fmod(a : f32, b : f32) -> f32 {\n"
        "    var x = abs(a);\n"
        "    let y = abs(b);\n"
        "    if (cml_isnan(a) || cml_isnan(b) || x > 3.4028234e38 ||\n"
        "        y == 0.0) {\n"
        "        return bitcast<f32>(0x7FC00000u);\n"
        "    }\n"
        "    if (x < y) {\n"
        "        return a;\n"
        "    }\n"
        "    var s = y;\n"
        "    loop {\n"
        "        let h = s + s;\n"
        "        if (!(h <= x)) {\n"
        "            break;\n"
        "        }\n"
        "        s = h;\n"
        "    }\n"
        "    loop {\n"
        "        if (x >= s) {\n"
        "            x = x - s;\n"
        "        }\n"
        "        s = s * 0.5;\n"
        "        if (!(s >= y)) {\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    return select(x, -x, a < 0.0);\n"
        "}\n\n";
    static const char* const pow_fn =
        "fn cml_pow(x : f32, y : f32) -> f32 {\n"
        "    let inf = bitcast<f32>(0x7F800000u);\n"
        "    if (y == 0.0 || x == 1.0) {\n"
        "        return 1.0;\n"
        "    }\n"
        "    if (cml_isnan(x) || cml_isnan(y)) {\n"
        "        return bitcast<f32>(0x7FC00000u);\n"
        "    }\n"
        "    let ax = abs(x);\n"
        "    let ay = abs(y);\n"
        "    if (ay > 3.4028234e38) {\n"
        "        if (ax == 1.0) {\n"
        "            return 1.0;\n"
        "        }\n"
        "        return select(0.0, inf, (ax > 1.0) == (y > 0.0));\n"
        "    }\n"
        "    let y_int = floor(y) == y;\n"
        "    let x_neg = (bitcast<u32>(x) & 0x80000000u) != 0u;\n"
        "    if (x < 0.0 && !y_int) {\n"
        "        return bitcast<f32>(0x7FC00000u);\n"
        "    }\n"
        "    let y_odd = y_int && ay < 16777216.0 && floor(y * 0.5) * 2.0 != y;\n"
        "    var r : f32;\n"
        "    if (ax == 0.0) {\n"
        "        r = select(0.0, inf, y < 0.0);\n"
        "    } else if (ax > 3.4028234e38) {\n"
        "        r = select(inf, 0.0, y < 0.0);\n"
        "    } else {\n"
        "        r = exp2(y * log2(ax));\n"
        "    }\n"
        "    return select(r, -r, x_neg && y_odd);\n"
        "}\n\n";
    const char* prelude = "";
    const char* expr    = NULL;
    switch (type) {
    case UOP_ADD:
        expr = "x + y";
        break;
    case UOP_SUB:
        expr = "x - y";
        break;
    case UOP_MUL:
        expr = "x * y";
        break;
    case UOP_DIV:
        expr = "x / y";
        break;
    case UOP_MAX:
        expr = "select(select(y, x, x > y), bitcast<f32>(0x7FC00000u), cml_isnan(x) || "
               "cml_isnan(y))";
        break;
    case UOP_POW:
        prelude = pow_fn;
        expr    = "cml_pow(x, y)";
        break;
    case UOP_CMPLT:
        expr = "select(0.0, 1.0, x < y)";
        break;
    case UOP_MOD:
        prelude = fmod_fn;
        expr    = "cml_fmod(x, y)";
        break;
    case UOP_IDIV:
        expr = "floor(x / y)";
        break;
    default:
        return NULL;
    }

    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read> b : array<f32>;\n"
                 "@group(0) @binding(2) var<storage, read_write> result : array<f32>;\n"
                 "\n");
    if (broadcast)
        wgsl_appendf(&buf, &cap, &len,
                     "struct Params {\n"
                     "    n : u32,\n"
                     "    ndim : u32,\n"
                     "    shape : array<vec4<u32>, 2>,\n"
                     "    stride_a : array<vec4<u32>, 2>,\n"
                     "    stride_b : array<vec4<u32>, 2>,\n"
                     "};\n");
    else
        wgsl_appendf(&buf, &cap, &len,
                     "struct Params {\n"
                     "    n : u32,\n"
                     "};\n");
    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(3) var<uniform> params : Params;\n"
                 "\n" WGSL_ISNAN_FN "%s"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n",
                 prelude);
    if (broadcast)
        wgsl_appendf(&buf, &cap, &len,
                     "    var rem = idx;\n"
                     "    var ia = 0u;\n"
                     "    var ib = 0u;\n"
                     "    for (var d = params.ndim; d > 0u; d = d - 1u) {\n"
                     "        let k = d - 1u;\n"
                     "        let extent = params.shape[k / 4u][k %% 4u];\n"
                     "        let coord = rem %% extent;\n"
                     "        rem = rem / extent;\n"
                     "        ia = ia + coord * params.stride_a[k / 4u][k %% 4u];\n"
                     "        ib = ib + coord * params.stride_b[k / 4u][k %% 4u];\n"
                     "    }\n"
                     "    let x = a[ia];\n"
                     "    let y = b[ib];\n");
    else
        wgsl_appendf(&buf, &cap, &len,
                     "    let x = a[idx];\n"
                     "    let y = b[idx];\n");
    wgsl_appendf(&buf, &cap, &len,
                 "    result[idx] = %s;\n"
                 "}\n",
                 expr);
    return buf;
}

/**
 * Emit an element-wise unary-op WGSL compute shader (result[idx] = OP a); NULL if
 * `type` is not a supported unary op.
 * @param type (UOpType)
 * @return (char*)
 */
static char* wgsl_unary_kernel(UOpType type) {
    const char* expr = NULL;
    switch (type) {
    case UOP_NEG:
        expr = "-a[idx]";
        break;
    case UOP_EXP:
        expr = "exp(a[idx])";
        break;
    case UOP_LOG:
        expr = "log(a[idx])";
        break;
    case UOP_SQRT:
        expr = "sqrt(a[idx])";
        break;
    case UOP_ABS:
        expr = "abs(a[idx])";
        break;
    case UOP_SIN:
        expr = "sin(a[idx])";
        break;
    case UOP_COS:
        expr = "cos(a[idx])";
        break;
    case UOP_TAN:
        expr = "tan(a[idx])";
        break;
    case UOP_RECIP:
        expr = "1.0 / a[idx]";
        break;
    case UOP_FLOOR:
        expr = "floor(a[idx])";
        break;
    case UOP_CEIL:
        expr = "ceil(a[idx])";
        break;
    default:
        return NULL;
    }

    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    result[idx] = %s;\n"
                 "}\n",
                 expr);

    return buf;
}

/**
 * Emit the WGSL sigmoid activation compute shader.
 * @return (char*)
 */
static char* wgsl_sigmoid_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    result[idx] = 1.0 / (1.0 + exp(-a[idx]));\n"
                 "}\n");

    return buf;
}

/**
 * Emit the WGSL tanh activation compute shader.
 * @return (char*)
 */
static char* wgsl_tanh_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    result[idx] = tanh(a[idx]);\n"
                 "}\n");

    return buf;
}

/**
 * Emit the WGSL ELU activation compute shader with `alpha` baked in bit-exactly.
 * @param alpha (float)
 * @return (char*)
 */
static char* wgsl_elu_kernel(float alpha) {
    uint32_t alpha_bits;
    memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    let alpha = bitcast<f32>(0x%08Xu);\n"
                 "    let x = a[idx];\n"
                 "    result[idx] = select(alpha * (exp(x) - 1.0), x, x > 0.0);\n"
                 "}\n",
                 alpha_bits);

    return buf;
}

/**
 * Emit the WGSL SELU activation compute shader.
 * @return (char*)
 */
static char* wgsl_selu_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    let scale = 1.0507009873554805;\n"
                 "    let alpha = 1.6732632423543772;\n"
                 "    let x = a[idx];\n"
                 "    result[idx] = scale * select(alpha * (exp(x) - 1.0), x, x > 0.0);\n"
                 "}\n");

    return buf;
}

/**
 * Emit the WGSL SiLU (swish) activation compute shader.
 * @return (char*)
 */
static char* wgsl_silu_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    let x = a[idx];\n"
                 "    result[idx] = x / (1.0 + exp(-x));\n"
                 "}\n");

    return buf;
}

/**
 * Emit the WGSL Mish activation compute shader.
 * @return (char*)
 */
static char* wgsl_mish_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    let x = a[idx];\n"
                 "    result[idx] = x * tanh(log(1.0 + exp(x)));\n"
                 "}\n");

    return buf;
}

/**
 * Emit the WGSL hard-swish activation compute shader.
 * @return (char*)
 */
static char* wgsl_hardswish_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(
        &buf, &cap, &len,
        "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
        "@group(0) @binding(1) var<storage, read_write> result : array<f32>;\n"
        "\n"
        "struct Params {\n"
        "    n : u32,\n"
        "};\n"
        "@group(0) @binding(2) var<uniform> params : Params;\n"
        "\n"
        "@compute @workgroup_size(256)\n"
        "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
        "    let idx = gid.x;\n"
        "    if (idx >= params.n) {\n"
        "        return;\n"
        "    }\n"
        "    let x = a[idx];\n"
        "    result[idx] = select(select(x * (x + 3.0) / 6.0, 0.0, x <= -3.0), x, x >= 3.0);\n"
        "}\n");

    return buf;
}

/**
 * Emit the WGSL fill shader that writes a constant value to every element.
 * @return (char*)
 */
static char* wgsl_fill_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct FillParams {\n"
                 "    n : u32,\n"
                 "    value : f32,\n"
                 "};\n"
                 "@group(0) @binding(1) var<uniform> params : FillParams;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    result[idx] = params.value;\n"
                 "}\n");

    return buf;
}

/**
 * Emit the WGSL where shader (result = cond ? a : b, element-wise).
 * @return (char*)
 */
static char* wgsl_where_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(
        &buf, &cap, &len,
        "@group(0) @binding(0) var<storage, read> cond : array<f32>;\n"
        "@group(0) @binding(1) var<storage, read> a : array<f32>;\n"
        "@group(0) @binding(2) var<storage, read> b : array<f32>;\n"
        "@group(0) @binding(3) var<storage, read_write> result : array<f32>;\n"
        "\n"
        "struct Params {\n"
        "    n : u32,\n"
        "};\n"
        "@group(0) @binding(4) var<uniform> params : Params;\n"
        "\n"
        "@compute @workgroup_size(256)\n"
        "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
        "    let idx = gid.x;\n"
        "    if (idx >= params.n) {\n"
        "        return;\n"
        "    }\n"
        "    result[idx] = select(b[idx], a[idx], (bitcast<u32>(cond[idx]) & 0x7FFFFFFFu) != 0u);\n"
        "}\n");

    return buf;
}

/**
 * Emit the WGSL gather shader (result[idx] = input[idx*C + indices[idx]]).
 * @return (char*)
 */
static char* wgsl_gather_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> input : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read> indices : array<f32>;\n"
                 "@group(0) @binding(2) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct GatherParams {\n"
                 "    n : u32,\n"
                 "    C : u32,\n"
                 "};\n"
                 "@group(0) @binding(3) var<uniform> params : GatherParams;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    if (idx >= params.n) {\n"
                 "        return;\n"
                 "    }\n"
                 "    result[idx] = input[idx * params.C + u32(indices[idx])];\n"
                 "}\n");

    return buf;
}

/**
 * Emit a full-reduction shader for SUM/MEAN/PROD/MAX_REDUCE/MIN_REDUCE: each 256-thread
 * workgroup tree-reduces its slice in shared memory, then one thread folds the partial into
 * result[0] (pre-seeded with the identity) through an atomic compare-exchange loop. MAX/MIN
 * propagate NaN like the CPU.
 * @param type (UOpType)
 * @return (char*)
 */
static char* wgsl_reduce_kernel(UOpType type) {
    const char* combine = NULL;
    const char* ident   = NULL;
    const char* partial = "partial[0]";
    switch (type) {
    case UOP_SUM:
        combine = "acc + v";
        ident   = "0.0";
        break;
    case UOP_MEAN:
        combine = "acc + v";
        ident   = "0.0";
        partial = "partial[0] / f32(params.n)";
        break;
    case UOP_PROD:
        combine = "acc * v";
        ident   = "1.0";
        break;
    case UOP_MAX_REDUCE:
        combine = "select(select(acc, v, v > acc), bitcast<f32>(0x7FC00000u), cml_isnan(acc) || "
                  "cml_isnan(v))";
        ident   = "bitcast<f32>(0xFF800000u)";
        break;
    case UOP_MIN_REDUCE:
        combine = "select(select(acc, v, v < acc), bitcast<f32>(0x7FC00000u), cml_isnan(acc) || "
                  "cml_isnan(v))";
        ident   = "bitcast<f32>(0x7F800000u)";
        break;
    default:
        return NULL;
    }

    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> a : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read_write> result : array<atomic<u32>>;\n"
                 "\n"
                 "struct Params {\n"
                 "    n : u32,\n"
                 "};\n"
                 "@group(0) @binding(2) var<uniform> params : Params;\n"
                 "\n"
                 "var<workgroup> partial : array<f32, 256>;\n"
                 "\n" WGSL_ISNAN_FN "fn combine(acc : f32, v : f32) -> f32 {\n"
                 "    return %s;\n"
                 "}\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>,\n"
                 "        @builtin(local_invocation_index) lid : u32) {\n"
                 "    var v : f32 = %s;\n"
                 "    if (gid.x < params.n) {\n"
                 "        v = a[gid.x];\n"
                 "    }\n"
                 "    partial[lid] = v;\n"
                 "    workgroupBarrier();\n"
                 "    for (var s = 128u; s > 0u; s = s >> 1u) {\n"
                 "        if (lid < s) {\n"
                 "            partial[lid] = combine(partial[lid], partial[lid + s]);\n"
                 "        }\n"
                 "        workgroupBarrier();\n"
                 "    }\n"
                 "    if (lid == 0u) {\n"
                 "        let part = %s;\n"
                 "        var old = atomicLoad(&result[0]);\n"
                 "        loop {\n"
                 "            let next = bitcast<u32>(combine(bitcast<f32>(old), part));\n"
                 "            if (next == old) {\n"
                 "                break;\n"
                 "            }\n"
                 "            let r = atomicCompareExchangeWeak(&result[0], old, next);\n"
                 "            if (r.exchanged) {\n"
                 "                break;\n"
                 "            }\n"
                 "            old = r.old_value;\n"
                 "        }\n"
                 "    }\n"
                 "}\n",
                 combine, ident, partial);
    return buf;
}

/**
 * Emit a tiled (16x16 workgroup, shared-memory) WGSL matmul compute shader.
 * @return (char*)
 */
static char* wgsl_matmul_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> A : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read> B : array<f32>;\n"
                 "@group(0) @binding(2) var<storage, read_write> C : array<f32>;\n"
                 "\n"
                 "struct MatParams {\n"
                 "    M : u32,\n"
                 "    N : u32,\n"
                 "    K : u32,\n"
                 "};\n"
                 "@group(0) @binding(3) var<uniform> params : MatParams;\n"
                 "\n"
                 "var<workgroup> As : array<array<f32, 16>, 16>;\n"
                 "var<workgroup> Bs : array<array<f32, 16>, 16>;\n"
                 "\n"
                 "@compute @workgroup_size(16, 16)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>,\n"
                 "        @builtin(local_invocation_id) lid : vec3<u32>) {\n"
                 "    let row = gid.y;\n"
                 "    let col = gid.x;\n"
                 "    let lr  = lid.y;\n"
                 "    let lc  = lid.x;\n"
                 "\n"
                 "    var acc : f32 = 0.0;\n"
                 "    let num_tiles = (params.K + 15u) / 16u;\n"
                 "\n"
                 "    for (var t : u32 = 0u; t < num_tiles; t = t + 1u) {\n"
                 "        let a_col = t * 16u + lc;\n"
                 "        let b_row = t * 16u + lr;\n"
                 "\n"
                 "        if (row < params.M && a_col < params.K) {\n"
                 "            As[lr][lc] = A[row * params.K + a_col];\n"
                 "        } else {\n"
                 "            As[lr][lc] = 0.0;\n"
                 "        }\n"
                 "\n"
                 "        if (b_row < params.K && col < params.N) {\n"
                 "            Bs[lr][lc] = B[b_row * params.N + col];\n"
                 "        } else {\n"
                 "            Bs[lr][lc] = 0.0;\n"
                 "        }\n"
                 "\n"
                 "        workgroupBarrier();\n"
                 "\n"
                 "        for (var k : u32 = 0u; k < 16u; k = k + 1u) {\n"
                 "            acc = acc + As[lr][k] * Bs[k][lc];\n"
                 "        }\n"
                 "\n"
                 "        workgroupBarrier();\n"
                 "    }\n"
                 "\n"
                 "    if (row < params.M && col < params.N) {\n"
                 "        C[row * params.N + col] = acc;\n"
                 "    }\n"
                 "}\n");

    return buf;
}

/**
 * Emit a direct (one-thread-per-output) WGSL 2D convolution compute shader with padding.
 * @return (char*)
 */
static char* wgsl_conv2d_kernel(void) {
    size_t cap, len;
    char* buf = wgsl_buf_new(&cap, &len);
    if (!buf)
        return NULL;

    wgsl_appendf(&buf, &cap, &len,
                 "@group(0) @binding(0) var<storage, read> input   : array<f32>;\n"
                 "@group(0) @binding(1) var<storage, read> weight  : array<f32>;\n"
                 "@group(0) @binding(2) var<storage, read_write> result : array<f32>;\n"
                 "\n"
                 "struct ConvParams {\n"
                 "    N      : u32,\n"
                 "    Cin    : u32,\n"
                 "    Cout   : u32,\n"
                 "    H      : u32,\n"
                 "    W      : u32,\n"
                 "    KH     : u32,\n"
                 "    KW     : u32,\n"
                 "    stride : u32,\n"
                 "    pad    : u32,\n"
                 "    OH     : u32,\n"
                 "    OW     : u32,\n"
                 "};\n"
                 "@group(0) @binding(3) var<uniform> params : ConvParams;\n"
                 "\n"
                 "@compute @workgroup_size(256)\n"
                 "fn main(@builtin(global_invocation_id) gid : vec3<u32>) {\n"
                 "    let idx = gid.x;\n"
                 "    let total = params.N * params.Cout * params.OH * params.OW;\n"
                 "    if (idx >= total) {\n"
                 "        return;\n"
                 "    }\n"
                 "\n"
                 "    let ow = idx %% params.OW;\n"
                 "    let tmp1 = idx / params.OW;\n"
                 "    let oh = tmp1 %% params.OH;\n"
                 "    let tmp2 = tmp1 / params.OH;\n"
                 "    let co = tmp2 %% params.Cout;\n"
                 "    let n  = tmp2 / params.Cout;\n"
                 "\n"
                 "    var acc : f32 = 0.0;\n"
                 "    for (var ci : u32 = 0u; ci < params.Cin; ci = ci + 1u) {\n"
                 "        for (var kh : u32 = 0u; kh < params.KH; kh = kh + 1u) {\n"
                 "            for (var kw : u32 = 0u; kw < params.KW; kw = kw + 1u) {\n"
                 "                let ih_s = i32(oh * params.stride + kh) - i32(params.pad);\n"
                 "                let iw_s = i32(ow * params.stride + kw) - i32(params.pad);\n"
                 "                if (ih_s >= 0 && ih_s < i32(params.H) && iw_s >= 0 && iw_s < "
                 "i32(params.W)) {\n"
                 "                    let ih = u32(ih_s);\n"
                 "                    let iw = u32(iw_s);\n"
                 "                    let in_idx  = ((n * params.Cin + ci) * params.H + ih) * "
                 "params.W + iw;\n"
                 "                    let w_idx   = ((co * params.Cin + ci) * params.KH + kh) * "
                 "params.KW + kw;\n"
                 "                    acc = acc + input[in_idx] * weight[w_idx];\n"
                 "                }\n"
                 "            }\n"
                 "        }\n"
                 "    }\n"
                 "    result[idx] = acc;\n"
                 "}\n");

    return buf;
}

/**
 * True for the element-wise binary ops wgsl_binary_kernel implements.
 * @param type (UOpType)
 * @return (bool)
 */
static bool wgsl_is_binary(UOpType type) {
    return type == UOP_ADD || type == UOP_SUB || type == UOP_MUL || type == UOP_DIV ||
           type == UOP_MAX || type == UOP_POW || type == UOP_CMPLT || type == UOP_MOD ||
           type == UOP_IDIV;
}

/**
 * True when a binary node's operands differ in element count from its output (numpy broadcast).
 * @param node (const struct IRNode*)
 * @return (bool)
 */
static bool wgsl_needs_broadcast(const struct IRNode* node) {
    if (!node->output || !node->inputs || node->num_inputs < 2)
        return false;
    for (int i = 0; i < 2; i++)
        if (node->inputs[i] && node->inputs[i]->numel != node->output->numel)
            return true;
    return false;
}

/**
 * Generate WGSL compute-shader source for a UOP node by dispatching on its op type;
 * NULL for unsupported ops. Caller owns the returned string.
 * @param node (struct IRNode*)
 * @return (char*)
 */
char* cml_wgsl_generate(struct IRNode* node) {
    if (!node) {
        LOG_ERROR("wgsl_codegen: NULL node");
        return NULL;
    }

    UOpType type = node->type;

    if (wgsl_is_binary(type))
        return wgsl_binary_kernel(type, wgsl_needs_broadcast(node));

    switch (type) {
    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_ABS:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_RECIP:
    case UOP_FLOOR:
    case UOP_CEIL:
        return wgsl_unary_kernel(type);
    default:
        break;
    }

    if (type == UOP_SIGMOID)
        return wgsl_sigmoid_kernel();
    if (type == UOP_TANH)
        return wgsl_tanh_kernel();
    if (type == UOP_ELU) {
        const ClampParams* cp = (const ClampParams*)node->params;
        return wgsl_elu_kernel(cp ? cp->min_val : 1.0f);
    }
    if (type == UOP_SELU)
        return wgsl_selu_kernel();
    if (type == UOP_SILU)
        return wgsl_silu_kernel();
    if (type == UOP_MISH)
        return wgsl_mish_kernel();
    if (type == UOP_HARDSWISH)
        return wgsl_hardswish_kernel();

    if (type == UOP_SUM || type == UOP_MEAN || type == UOP_PROD || type == UOP_MAX_REDUCE ||
        type == UOP_MIN_REDUCE)
        return wgsl_reduce_kernel(type);

    if (type == UOP_MATMUL)
        return wgsl_matmul_kernel();
    if (type == UOP_CONV2D)
        return wgsl_conv2d_kernel();
    if (type == UOP_FILL)
        return wgsl_fill_kernel();
    if (type == UOP_WHERE)
        return wgsl_where_kernel();
    if (type == UOP_GATHER)
        return wgsl_gather_kernel();

    LOG_WARNING("wgsl_codegen: Unsupported UOp type %d", (int)type);
    return NULL;
}

#define WGSL_MAX_WORKGROUPS 65535

#define WGSL_MAX_BCAST_DIMS 8

typedef struct {
    uint32_t params[28];
    size_t params_bytes;
    size_t workgroups[3];
    int num_inputs;
    bool has_init;
    float init;
} WGSLPlan;

/**
 * True for a dense float32 tensor with host data whose element count fits the shaders' u32 math.
 * @param t Tensor*
 * @return bool
 */
static bool wgsl_tensor_ok(const Tensor* t) {
    return t && t->data && t->dtype == DTYPE_FLOAT32 && t->is_contiguous &&
           t->storage_offset == 0 && t->numel > 0 && t->numel <= (size_t)UINT32_MAX;
}

/**
 * Fill the broadcast uniform (n, ndim, out shape, per-operand strides with 0 on broadcast axes)
 * for a binary node; -1 unless both operands numpy-broadcast to the output within 8 dims.
 * @param node struct IRNode*
 * @param plan WGSLPlan*
 * @return int
 */
static int wgsl_plan_broadcast(struct IRNode* node, WGSLPlan* plan) {
    Tensor* out = node->output;
    int nd      = out->ndim;
    if (nd < 1 || nd > WGSL_MAX_BCAST_DIMS)
        return -1;
    plan->params[1] = (uint32_t)nd;
    for (int d = 0; d < nd; d++)
        plan->params[4 + d] = (uint32_t)out->shape[d];
    for (int i = 0; i < 2; i++) {
        Tensor* t       = node->inputs[i];
        int off         = nd - t->ndim;
        uint32_t stride = 1;
        if (off < 0)
            return -1;
        for (int d = nd - 1; d >= 0; d--) {
            int extent = d >= off ? t->shape[d - off] : 1;
            if (extent != 1 && extent != out->shape[d])
                return -1;
            plan->params[12 + 8 * i + d] = extent == 1 ? 0u : stride;
            stride *= (uint32_t)extent;
        }
    }
    plan->params_bytes = 28 * sizeof(uint32_t);
    return 0;
}

/**
 * Build the launch plan for `node`, rejecting shapes/params the generated WGSL cannot compute.
 * @param node struct IRNode*
 * @param plan WGSLPlan*
 * @return int
 */
static int wgsl_plan_node(struct IRNode* node, WGSLPlan* plan) {
    memset(plan, 0, sizeof(*plan));
    Tensor* out = node->output;
    if (!wgsl_tensor_ok(out))
        return -1;
    for (int i = 0; i < node->num_inputs; i++)
        if (!wgsl_tensor_ok(node->inputs[i]))
            return -1;

    uint32_t n          = (uint32_t)out->numel;
    plan->params[0]     = n;
    plan->params_bytes  = 4;
    plan->workgroups[0] = ((size_t)n + 255) / 256;
    plan->workgroups[1] = 1;
    plan->workgroups[2] = 1;
    UOpType type        = node->type;

    switch (type) {
    case UOP_FILL: {
        FillParams* fp = (FillParams*)node->params;
        float v        = fp ? fp->value : 0.0f;
        memcpy(&plan->params[1], &v, sizeof(v));
        plan->params_bytes = 8;
        plan->num_inputs   = 0;
        return 0;
    }
    case UOP_SUM:
    case UOP_MEAN:
    case UOP_PROD:
    case UOP_MAX_REDUCE:
    case UOP_MIN_REDUCE: {
        if (node->num_inputs < 1 || out->numel != 1)
            return -1;
        uint32_t in_n       = (uint32_t)node->inputs[0]->numel;
        plan->params[0]     = in_n;
        plan->workgroups[0] = ((size_t)in_n + 255) / 256;
        plan->num_inputs    = 1;
        plan->has_init      = true;
        plan->init          = type == UOP_PROD         ? 1.0f
                              : type == UOP_MAX_REDUCE ? -INFINITY
                              : type == UOP_MIN_REDUCE ? INFINITY
                                                       : 0.0f;
        return 0;
    }
    case UOP_MATMUL: {
        if (node->num_inputs < 2)
            return -1;
        Tensor* a = node->inputs[0];
        Tensor* b = node->inputs[1];
        if (a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[0] ||
            out->numel != (size_t)a->shape[0] * (size_t)b->shape[1])
            return -1;
        plan->params[0]     = (uint32_t)a->shape[0];
        plan->params[1]     = (uint32_t)b->shape[1];
        plan->params[2]     = (uint32_t)a->shape[1];
        plan->params_bytes  = 12;
        plan->workgroups[0] = ((size_t)b->shape[1] + 15) / 16;
        plan->workgroups[1] = ((size_t)a->shape[0] + 15) / 16;
        plan->num_inputs    = 2;
        return 0;
    }
    case UOP_CONV2D: {
        Conv2DParams* cp = (Conv2DParams*)node->params;
        if (!cp || node->num_inputs != 2 || cp->groups > 1)
            return -1;
        Tensor* in = node->inputs[0];
        Tensor* w  = node->inputs[1];
        int sh = cp->stride ? cp->stride[0] : 1, sw = cp->stride ? cp->stride[1] : 1;
        int ph = cp->padding ? cp->padding[0] : 0, pw = cp->padding ? cp->padding[1] : 0;
        if (sh != sw || ph != pw || sh <= 0 || ph < 0 ||
            (cp->dilation && (cp->dilation[0] != 1 || cp->dilation[1] != 1)))
            return -1;
        if (in->ndim != 4 || w->ndim != 4 || out->ndim != 4 || w->shape[1] != in->shape[1] ||
            out->shape[0] != in->shape[0] || out->shape[1] != w->shape[0])
            return -1;
        uint32_t vals[11] = {(uint32_t)in->shape[0],  (uint32_t)in->shape[1], (uint32_t)w->shape[0],
                             (uint32_t)in->shape[2],  (uint32_t)in->shape[3], (uint32_t)w->shape[2],
                             (uint32_t)w->shape[3],   (uint32_t)sh,           (uint32_t)ph,
                             (uint32_t)out->shape[2], (uint32_t)out->shape[3]};
        memcpy(plan->params, vals, sizeof(vals));
        plan->params_bytes = sizeof(vals);
        plan->num_inputs   = 2;
        return 0;
    }
    case UOP_GATHER: {
        if (node->num_inputs < 2)
            return -1;
        Tensor* in      = node->inputs[0];
        Tensor* idx     = node->inputs[1];
        GatherParams* p = (GatherParams*)node->params;
        int dim         = p ? p->dim : -1;
        if (dim < 0)
            dim += in->ndim;
        if (in->ndim != 2 || idx->ndim != 1 || dim != 1 || out->numel != (size_t)in->shape[0] ||
            idx->numel < out->numel)
            return -1;
        const float* iv = (const float*)idx->data;
        for (size_t i = 0; i < out->numel; i++)
            if (!(iv[i] >= 0.0f && iv[i] < (float)in->shape[1]))
                return -1;
        plan->params[1]    = (uint32_t)in->shape[1];
        plan->params_bytes = 8;
        plan->num_inputs   = 2;
        return 0;
    }
    default:
        break;
    }

    int arity = type == UOP_WHERE ? 3 : wgsl_is_binary(type) ? 2 : 1;
    if (node->num_inputs < arity)
        return -1;
    if (type == UOP_ELU && node->params && !isfinite(((ClampParams*)node->params)->min_val))
        return -1;
    plan->num_inputs = arity;
    if (arity == 2 && wgsl_needs_broadcast(node))
        return wgsl_plan_broadcast(node, plan);
    for (int i = 0; i < arity; i++)
        if (node->inputs[i]->numel != out->numel)
            return -1;
    return 0;
}

/**
 * Execute an IR graph on the WebGPU backend node by node: generate and compile WGSL,
 * upload inputs, launch one workgroup dispatch per node, and download outputs.
 * @param backend (CMLWebGPUBackend*)
 * @param graph (CMLGraph_t)
 * @return (int)
 */
int cml_webgpu_execute_graph(CMLWebGPUBackend* backend, CMLGraph_t graph) {
    if (!backend || !backend->initialized) {
        LOG_ERROR("webgpu_execute_graph: backend not initialised");
        return -1;
    }
    if (!graph) {
        LOG_ERROR("webgpu_execute_graph: NULL graph");
        return -1;
    }

    struct IRNode* node = graph->head;
    while (node) {
        WGSLPlan plan;
        if (wgsl_plan_node(node, &plan) != 0 || plan.workgroups[0] > WGSL_MAX_WORKGROUPS ||
            plan.workgroups[1] > WGSL_MAX_WORKGROUPS || plan.workgroups[2] > WGSL_MAX_WORKGROUPS) {
            LOG_ERROR("webgpu_execute_graph: unsupported shape/dtype for UOp %d", (int)node->type);
            return -1;
        }

        char* wgsl_src = cml_wgsl_generate(node);
        if (!wgsl_src) {
            LOG_ERROR("webgpu_execute_graph: codegen failed for UOp %d", (int)node->type);
            return -1;
        }

        CMLWebGPUKernel* kernel = cml_webgpu_compile_wgsl(backend, wgsl_src, "main");
        cml_free(wgsl_src);
        if (!kernel) {
            LOG_ERROR("webgpu_execute_graph: compile failed for UOp %d", (int)node->type);
            return -1;
        }

        int num_inputs         = plan.num_inputs;
        int out_slot           = num_inputs;
        int total_buffers      = num_inputs + 2;
        void* gpu_buffers[8]   = {0};
        size_t buffer_sizes[8] = {0};
        Tensor* out            = node->output;
        size_t out_size        = out->numel * sizeof(float);

        int ok = 0;
        for (int i = 0; i < num_inputs && ok == 0; i++) {
            Tensor* t       = node->inputs[i];
            size_t sz       = t->numel * sizeof(float);
            buffer_sizes[i] = sz;
            gpu_buffers[i]  = cml_webgpu_alloc(backend, sz);
            if (!gpu_buffers[i] || cml_webgpu_upload(backend, gpu_buffers[i], t->data, sz) != 0)
                ok = -1;
        }

        if (ok == 0) {
            buffer_sizes[out_slot] = out_size;
            gpu_buffers[out_slot]  = cml_webgpu_alloc(backend, out_size);
            if (!gpu_buffers[out_slot] ||
                (plan.has_init &&
                 cml_webgpu_upload(backend, gpu_buffers[out_slot], &plan.init, sizeof(float)) != 0))
                ok = -1;
        }

        if (ok == 0) {
            size_t psz                 = (plan.params_bytes + 15) & ~(size_t)15;
            buffer_sizes[out_slot + 1] = psz;
            gpu_buffers[out_slot + 1]  = cml_webgpu_alloc(backend, psz);
            if (!gpu_buffers[out_slot + 1] ||
                cml_webgpu_upload(backend, gpu_buffers[out_slot + 1], plan.params, psz) != 0)
                ok = -1;
        }

        if (ok == 0)
            ok = cml_webgpu_launch_kernel(backend, kernel, plan.workgroups, gpu_buffers,
                                          buffer_sizes, total_buffers);

        if (ok == 0)
            ok = cml_webgpu_download(backend, out->data, gpu_buffers[out_slot], out_size);

        for (int i = 0; i < total_buffers; i++) {
            if (gpu_buffers[i]) {
                cml_webgpu_free(backend, gpu_buffers[i]);
            }
        }
        cml_webgpu_kernel_free(backend, kernel);

        if (ok != 0) {
            LOG_ERROR("webgpu_execute_graph: execution failed for UOp %d", (int)node->type);
            return -1;
        }

        node->is_executed = true;
        out->is_executed  = true;
        node              = node->next;
    }

    return 0;
}
