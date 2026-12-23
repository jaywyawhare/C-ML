#include "backend/threadpool.h"
#include "ops/ir/aot.h"
#include "ops/ir/gpu/cstyle.h"
#include "ops/ir/kernel_cache.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/context.h"
#include "ops/ir/index_map.h"
#include "ops/ir/rangeify.h"
#include "core/logging.h"
#include "core/serialization.h"
#include "core/cml_flags.h"
#include "core/config.h"
#include "alloc/cml_allocator.h"
#include "nn.h"
#include "nn/state.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "core/dynlib.h"
#include <ctype.h>
#include <unistd.h>
#include <spawn.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/wait.h>

extern const char cml_dtype_convert_src[];
extern const char cml_index_map_src[];

#ifdef CML_HAS_LLVM_BACKEND
#include "ops/ir/llvm/llvm_backend.h"
#endif

/**
 * Return the default AOT compile options (O3, shared lib, PIC, header on).
 * @return (AOTCompileOptions)
 */
AOTCompileOptions cml_aot_default_options(void) {
    AOTCompileOptions opts = {.target_triple        = NULL,
                              .cpu                  = NULL,
                              .features             = NULL,
                              .opt_level            = AOT_OPT_O3,
                              .include_weights      = false,
                              .generate_header      = true,
                              .function_name        = "cml_model_forward",
                              .format               = AOT_FORMAT_SHARED_LIB,
                              .position_independent = true,
                              .runtime_index_maps   = false};
    return opts;
}

#ifdef CML_HAS_LLVM_BACKEND

enum { AOT_KIND_INPUT = 0, AOT_KIND_OUTPUT = 1, AOT_KIND_INTERMEDIATE = 2, AOT_KIND_WEIGHT = 3 };

typedef struct {
    Tensor* t;
    int kind;
    int index;
} AotBuf;

typedef struct {
    AotBuf* items;
    int count;
    int cap;
} AotBufMap;

/**
 * Look up the buffer entry for a tensor, or NULL if not yet mapped.
 * @param m (AotBufMap*)
 * @param t (Tensor*)
 * @return (AotBuf*)
 */
static AotBuf* aot_map_find(AotBufMap* m, Tensor* t) {
    for (int i = 0; i < m->count; i++)
        if (m->items[i].t == t)
            return &m->items[i];
    return NULL;
}

/**
 * Append a tensor->buffer mapping (input/output/intermediate), growing the map.
 * @param m (AotBufMap*)
 * @param t (Tensor*)
 * @param kind (int)
 * @param index (int)
 * @return (AotBuf*)
 */
static AotBuf* aot_map_add(AotBufMap* m, Tensor* t, int kind, int index) {
    if (m->count == m->cap) {
        int nc     = m->cap ? m->cap * 2 : 16;
        AotBuf* ni = realloc(m->items, (size_t)nc * sizeof(AotBuf));
        if (!ni)
            return NULL;
        m->items = ni;
        m->cap   = nc;
    }
    m->items[m->count].t     = t;
    m->items[m->count].kind  = kind;
    m->items[m->count].index = index;
    return &m->items[m->count++];
}

/**
 * Report whether t is one of the tensors to bake into the binary.
 * @param t Tensor* - graph input
 * @param consts Tensor* const* - tensors to bake
 * @param n int - number of consts
 * @return bool - true if t is baked
 */
static bool aot_is_const(Tensor* t, Tensor* const* consts, int n) {
    for (int i = 0; i < n; i++)
        if (consts[i] == t)
            return true;
    return false;
}

/**
 * Emit a baked weight as an aligned read-only byte array named w<index>.
 * @param cf FILE* - generated source
 * @param b AotBuf* - weight buffer entry
 * @return bool - false if the tensor has no contiguous host data
 */
static bool aot_emit_weight(FILE* cf, AotBuf* b) {
    Tensor* t = b->t;
    if (!t->data || !tensor_is_contiguous(t)) {
        LOG_ERROR("AOT: weight %d has no contiguous host data to bundle", b->index);
        return false;
    }
    size_t nbytes            = t->numel * cml_dtype_size(t->dtype);
    const unsigned char* src = t->data;
    fprintf(cf, "static const unsigned char w%d[%zu] __attribute__((aligned(64))) = {", b->index,
            nbytes ? nbytes : 1);
    for (size_t i = 0; i < nbytes; i++)
        fprintf(cf, "%s%u", i % 32 ? "," : (i ? ",\n" : "\n"), src[i]);
    fprintf(cf, "%s};\n", nbytes ? "\n" : "0");
    return true;
}

/**
 * Writes the C pointer expression for tensor t into buf.
 * @param m (AotBufMap*)
 * @param t (Tensor*)
 * @param buf (char*)
 * @param n (size_t)
 * @return (void)
 */
static void aot_ptr_expr(AotBufMap* m, Tensor* t, char* buf, size_t n) {
    AotBuf* b         = t ? aot_map_find(m, t) : NULL;
    const char* open  = t && t->dtype == DTYPE_BOOL ? "((uint8_t*)" : "";
    const char* close = *open ? ")" : "";
    if (!b) {
        snprintf(buf, n, "((float*)0)");
        return;
    }
    switch (b->kind) {
    case AOT_KIND_INPUT:
        snprintf(buf, n, "%sinputs[%d]->aligned%s", open, b->index, close);
        break;
    case AOT_KIND_OUTPUT:
        snprintf(buf, n, "%soutputs[0]->aligned%s", open, close);
        break;
    case AOT_KIND_WEIGHT:
        snprintf(buf, n, "%s((float*)w%d)%s", open, b->index, close);
        break;
    default:
        snprintf(buf, n, "%st%d%s", open, b->index, close);
        break;
    }
}

/**
 * Format a float as a bit-exact C constant expression, including NaN sign and payload.
 * @param buf char*
 * @param cap size_t
 * @param v float
 * @return const char*
 */
static const char* aot_f32(char* buf, size_t cap, float v) {
    if (isnan(v)) {
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        uint32_t m = bits & 0x7fffffu;
        bool quiet = (m & 0x400000u) != 0;
        snprintf(buf, cap, "%s__builtin_nan%sf(\"0x%x\")", (bits >> 31) ? "-" : "",
                 quiet ? "" : "s", quiet ? m & 0x3fffffu : m);
    } else if (isinf(v)) {
        snprintf(buf, cap, v > 0 ? "(1.0f/0.0f)" : "(-1.0f/0.0f)");
    } else {
        snprintf(buf, cap, "%.9g", (double)v);
        if (!strpbrk(buf, ".eE")) {
            size_t len = strlen(buf);
            if (len + 3 < cap) {
                buf[len]     = '.';
                buf[len + 1] = '0';
                buf[len + 2] = '\0';
            }
        }
        size_t len = strlen(buf);
        if (len + 2 < cap) {
            buf[len]     = 'f';
            buf[len + 1] = '\0';
        }
    }
    return buf;
}

/**
 * Emit an elementwise unary loop `for (i) O[i] = <expr>` over `x = A[i]`.
 * @param cf (FILE*)
 * @param name (const char*)
 * @param O (const char*)
 * @param A (const char*)
 * @param n (int64_t)
 * @param expr (const char*)
 * @return (void)
 */
static void aot_emit_unary(FILE* cf, const char* name, const char* O, const char* A, int64_t n,
                           const char* expr) {
    fprintf(cf, "    /* %s */\n", name);
    fprintf(cf,
            "    for (int64_t i = 0; i < %lld; i++) "
            "{ float x = %s[i]; %s[i] = %s; }\n",
            (long long)n, A, O, expr);
}

/**
 * Write the C index expression that reads operand `t` at flat output position `i` under numpy
 * broadcasting against `out`; returns false if `t` does not broadcast to `out`.
 * @param buf (char*)
 * @param cap (size_t)
 * @param t (const Tensor*)
 * @param out (const Tensor*)
 * @return (bool)
 */
static bool aot_bcast_index(char* buf, size_t cap, const Tensor* t, const Tensor* out) {
    if (t->numel == out->numel) {
        snprintf(buf, cap, "i");
        return true;
    }
    if (t->numel == 1) {
        snprintf(buf, cap, "0");
        return true;
    }
    if (t->ndim > out->ndim)
        return false;
    size_t len        = (size_t)snprintf(buf, cap, "(0");
    long long ostride = 1, tstride = 1;
    for (int d = out->ndim - 1; d >= 0; d--) {
        int td  = d - (out->ndim - t->ndim);
        int dim = td >= 0 ? t->shape[td] : 1;
        if (dim != 1 && dim != out->shape[d])
            return false;
        if (dim != 1 && len < cap)
            len += (size_t)snprintf(buf + len, cap - len, " + ((i / %lld) %% %d) * %lld", ostride,
                                    out->shape[d], tstride);
        ostride *= out->shape[d];
        tstride *= dim;
    }
    if (len + 2 > cap)
        return false;
    snprintf(buf + len, cap - len, ")");
    return true;
}

/**
 * Emit an elementwise binary op with numpy broadcasting of either operand onto the output.
 * @param cf (FILE*)
 * @param name (const char*)
 * @param O (const char*)
 * @param A (const char*)
 * @param B (const char*)
 * @param ta (const Tensor*)
 * @param tb (const Tensor*)
 * @param to (const Tensor*)
 * @param expr (const char*)
 * @return (bool)
 */
static bool aot_emit_binary(FILE* cf, const char* name, const char* O, const char* A, const char* B,
                            const Tensor* ta, const Tensor* tb, const Tensor* to,
                            const char* expr) {
    char ai[512], bi[512];
    if (!aot_bcast_index(ai, sizeof(ai), ta, to) || !aot_bcast_index(bi, sizeof(bi), tb, to)) {
        LOG_ERROR("AOT: %s operands do not broadcast to the output", name);
        return false;
    }
    fprintf(cf, "    /* %s */\n", name);
    fprintf(cf,
            "    for (int64_t i = 0; i < %lld; i++) "
            "{ float a = %s[%s]; float b = %s[%s]; %s[i] = %s; }\n",
            (long long)to->numel, A, ai, B, bi, O, expr);
    return true;
}

/**
 * Emit a movement op that reads its input with one stride per output axis.
 * @param cf (FILE*)
 * @param node (struct IRNode*)
 * @param O (const char*)
 * @param A (const char*)
 * @return (bool)
 */
static bool aot_emit_strided(FILE* cf, struct IRNode* node, const char* O, const char* A) {
    Tensor* out = node->output;
    int64_t* m  = node->inputs && node->inputs[0]
                      ? cml_rangeify_chain_map(&node, 1, node->inputs[0], out->shape, out->ndim)
                      : NULL;
    if (!m || m[1] != 1) {
        cml_free(m);
        LOG_ERROR("AOT: unsupported %s parameters", uop_type_to_string(node->type));
        return false;
    }
    int nd            = (int)m[2];
    const int64_t *sh = m + 4, *st = sh + nd;
    fprintf(cf, "    { /* %s */\n    const float* _s = %s + %lld;\n    float* _d = %s;\n",
            uop_type_to_string(node->type), A, (long long)m[3], O);
    for (int d = 0; d < nd; d++)
        fprintf(cf, "    for (int64_t i%d = 0; i%d < %lld; i%d++)\n", d, d, (long long)sh[d], d);
    fprintf(cf, "        *_d++ = _s[0");
    for (int d = 0; d < nd; d++)
        fprintf(cf, " + i%d * %lld", d, (long long)st[d]);
    fprintf(cf, "];\n    }\n");
    cml_free(m);
    return true;
}

/**
 * Emit a pad of any mode through one table per axis of source indices, -1 meaning the pad value.
 * @param cf (FILE*)
 * @param node (struct IRNode*)
 * @param O (const char*)
 * @param A (const char*)
 * @return (bool)
 */
static bool aot_emit_pad(FILE* cf, struct IRNode* node, const char* O, const char* A) {
    const PadParams* p = node->params;
    Tensor *in = node->inputs ? node->inputs[0] : NULL, *out = node->output;
    if (!in || !p || !p->pad_widths || in->ndim != out->ndim || in->ndim < 1) {
        LOG_ERROR("AOT: PAD with unsupported params");
        return false;
    }
    int nd = in->ndim;
    char value[64];
    long long stride[CML_MAX_NDIM];
    stride[nd - 1] = 1;
    for (int d = nd - 2; d >= 0; d--)
        stride[d] = stride[d + 1] * in->shape[d + 1];
    fprintf(cf, "    { /* PAD */\n    float* _d = %s;\n", O);
    for (int d = 0; d < nd; d++) {
        fprintf(cf, "    static const int32_t _t%d[] = {", d);
        for (int i = 0; i < out->shape[d]; i++)
            fprintf(cf, "%d,",
                    cml_pad_source_index(p->mode, i - p->pad_widths[2 * d], in->shape[d]));
        fprintf(cf, "};\n");
    }
    for (int d = 0; d < nd; d++)
        fprintf(cf, "    for (int64_t i%d = 0; i%d < %d; i%d++)\n", d, d, out->shape[d], d);
    fprintf(cf, "        *_d++ = (_t0[i0]");
    for (int d = 1; d < nd; d++)
        fprintf(cf, " | _t%d[i%d]", d, d);
    fprintf(cf, ") < 0 ? %s : (%s)[_t0[i0] * %lldLL", aot_f32(value, sizeof(value), p->value), A,
            stride[0]);
    for (int d = 1; d < nd; d++)
        fprintf(cf, " + _t%d[i%d] * %lldLL", d, d, stride[d]);
    fprintf(cf, "];\n    }\n");
    return true;
}

/**
 * Emit a concatenation as one block copy per input and outer index.
 * @param cf (FILE*)
 * @param map (AotBufMap*)
 * @param node (struct IRNode*)
 * @param O (const char*)
 * @return (bool)
 */
static bool aot_emit_cat(FILE* cf, AotBufMap* map, struct IRNode* node, const char* O) {
    const CatParams* p = node->params;
    Tensor* out        = node->output;
    int dim            = p ? p->dim : 0;
    dim += dim < 0 ? out->ndim : 0;
    if (dim < 0 || dim >= out->ndim) {
        LOG_ERROR("AOT: bad CAT dim");
        return false;
    }
    long long outer = 1, row = 1, at = 0;
    for (int d = 0; d < out->ndim; d++)
        *(d < dim ? &outer : &row) *= out->shape[d];
    fprintf(cf, "    /* CAT */\n    for (int64_t i = 0; i < %lld; i++) {\n", outer);
    for (int k = 0; k < node->num_inputs; k++) {
        char src[64];
        aot_ptr_expr(map, node->inputs[k], src, sizeof(src));
        long long len = (long long)node->inputs[k]->numel / (outer > 0 ? outer : 1);
        fprintf(cf, "        memcpy(%s + i * %lld + %lld, %s + i * %lld, %lld * sizeof(float));\n",
                O, row, at, src, len, len);
        at += len;
    }
    fprintf(cf, "    }\n");
    return true;
}

/**
 * Emit a reduction over `outer x dim x inner` (contiguous input).
 * @param cf (FILE*)
 * @param name (const char*)
 * @param O (const char*)
 * @param A (const char*)
 * @param outer (int64_t)
 * @param dim (int64_t)
 * @param inner (int64_t)
 * @param init (const char*)
 * @param acc (const char*)
 * @param final_ (const char*)
 * @return (void)
 */
static void aot_emit_reduce(FILE* cf, const char* name, const char* O, const char* A, int64_t outer,
                            int64_t dim, int64_t inner, const char* init, const char* acc,
                            const char* final_) {
    fprintf(cf, "    /* %s */\n", name);
    fprintf(cf, "    for (int64_t o = 0; o < %lld; o++)\n", (long long)outer);
    fprintf(cf, "      for (int64_t k = 0; k < %lld; k++) {\n", (long long)inner);
    fprintf(cf, "        float acc = %s;\n", init);
    fprintf(cf,
            "        for (int64_t j = 0; j < %lld; j++) "
            "{ float v = %s[(o * %lld + j) * %lld + k]; acc = %s; }\n",
            (long long)dim, A, (long long)dim, (long long)inner, acc);
    fprintf(cf, "        %s[o * %lld + k] = %s;\n", O, (long long)inner, final_);
    fprintf(cf, "      }\n");
}

/**
 * Return a native buffer type.
 * @param dtype DType
 * @return const char*
 */
static const char* aot_dtype_name(DType dtype) {
    switch (dtype) {
    case DTYPE_FLOAT32:
        return "float";
    case DTYPE_FLOAT64:
        return "double";
    case DTYPE_INT8:
        return "int8_t";
    case DTYPE_INT16:
        return "int16_t";
    case DTYPE_INT32:
        return "int32_t";
    case DTYPE_INT64:
        return "int64_t";
    case DTYPE_BOOL:
    case DTYPE_UINT8:
        return "uint8_t";
    case DTYPE_UINT16:
        return "uint16_t";
    case DTYPE_UINT32:
        return "uint32_t";
    case DTYPE_UINT64:
        return "uint64_t";
    case DTYPE_FLOAT16:
    case DTYPE_BFLOAT16:
        return "uint16_t";
    case DTYPE_FLOAT8_E4M3:
    case DTYPE_FLOAT8_E5M2:
    case DTYPE_FLOAT8_E4M3_FNUZ:
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return "uint8_t";
    default:
        return NULL;
    }
}

/**
 * Return the dtype_convert.h widening function for a packed float dtype.
 * @param dtype DType
 * @return const char*
 */
static const char* aot_dtype_widen(DType dtype) {
    switch (dtype) {
    case DTYPE_FLOAT16:
        return "fp16_to_float";
    case DTYPE_BFLOAT16:
        return "bf16_to_float";
    case DTYPE_FLOAT8_E4M3:
        return "fp8_e4m3_to_float";
    case DTYPE_FLOAT8_E5M2:
        return "fp8_e5m2_to_float";
    case DTYPE_FLOAT8_E4M3_FNUZ:
        return "fp8e4m3fnuz_to_float";
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return "fp8e5m2fnuz_to_float";
    default:
        return NULL;
    }
}

/**
 * Return the dtype_convert.h narrowing function for a packed float dtype.
 * @param dtype DType
 * @return const char*
 */
static const char* aot_dtype_narrow(DType dtype) {
    switch (dtype) {
    case DTYPE_FLOAT16:
        return "float_to_fp16";
    case DTYPE_BFLOAT16:
        return "float_to_bf16";
    case DTYPE_FLOAT8_E4M3:
        return "float_to_fp8_e4m3";
    case DTYPE_FLOAT8_E5M2:
        return "float_to_fp8_e5m2";
    case DTYPE_FLOAT8_E4M3_FNUZ:
        return "float_to_fp8e4m3fnuz";
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return "float_to_fp8e5m2fnuz";
    default:
        return NULL;
    }
}

/**
 * Check fused inputs against an output: supported dtypes, no self-input, only exact elementwise
 * aliasing.
 * @param node struct IRNode*
 * @param output Tensor*
 * @return bool
 */
static bool aot_fused_operands_ok(struct IRNode* node, Tensor* output) {
    FusedElementwiseParams* fp = node->params;
    for (int k = 0; k < node->num_inputs; k++) {
        Tensor* in = node->inputs[k];
        if (!in || in == node->output || in == output || !aot_dtype_name(in->dtype) || !in->numel)
            return false;
        if (!in->data || !output->data)
            continue;
        uintptr_t src = (uintptr_t)in->data, dst = (uintptr_t)output->data;
        bool overlap = src <= dst ? dst - src < in->numel * cml_dtype_size(in->dtype)
                                  : src - dst < output->numel * cml_dtype_size(output->dtype);
        bool exact   = src == dst && in->numel == output->numel &&
                     cml_dtype_size(in->dtype) == cml_dtype_size(output->dtype) &&
                     !(fp->in_map && fp->in_map[k]);
        if (overlap && !exact)
            return false;
    }
    return true;
}

/**
 * Whether every movement index map of a fused node is well formed and stays inside its operand.
 * @param node struct IRNode*
 * @return bool
 */
static bool aot_fused_index_maps_ok(struct IRNode* node) {
    FusedElementwiseParams* fp = node->params;
    if (fp->in_map && fp->num_in < node->num_inputs)
        return false;
    for (int k = 0; fp->in_map && k < node->num_inputs; k++)
        if (fp->in_map[k] && !cml_ixmap_valid(fp->in_map[k], (int64_t)node->inputs[k]->numel))
            return false;
    return true;
}

/**
 * Emit a fused elementwise loop; index maps are baked when index_base < 0, else read from
 * inputs[index_base..].
 * @param cf FILE*
 * @param map AotBufMap*
 * @param node struct IRNode*
 * @param index_base int
 * @return bool
 */
static bool aot_emit_fused(FILE* cf, AotBufMap* map, struct IRNode* node, int index_base) {
    FusedElementwiseParams* fp = node ? node->params : NULL;
    if (!node || node->type != UOP_FUSED_ELEMENTWISE || !node->output ||
        !aot_dtype_name(node->output->dtype) || !node->output->numel || !fp || fp->num_steps <= 0 ||
        fp->num_steps > 256 || !fp->op || !fp->a || !fp->b || !fp->c || !node->inputs ||
        node->num_inputs <= 0 || node->num_inputs > 32)
        return false;
    if (!aot_fused_operands_ok(node, node->output))
        return false;
    bool typed = node->output->dtype != DTYPE_FLOAT32;
    for (int k = 0; k < node->num_inputs; k++)
        typed |= node->inputs[k]->dtype != DTYPE_FLOAT32;
    if (!aot_fused_index_maps_ok(node))
        return false;
    fprintf(cf, "    {\n");
    const char* start = index_base >= 0 ? "outputs[0]->sizes[1]" : "0";
    for (int k = 0; fp->in_map && k < node->num_inputs; k++) {
        if (!fp->in_map[k])
            continue;
        if (index_base >= 0) {
            fprintf(cf, "    const int64_t* m%d = (const int64_t*)inputs[%d]->aligned;\n", k,
                    index_base++);
        } else {
            fprintf(cf, "    static const int64_t m%d[] = {", k);
            for (int64_t w = 0; w < fp->in_map[k][0]; w++)
                fprintf(cf, "%s%lld", w ? "," : "", (long long)fp->in_map[k][w]);
            fprintf(cf, "};\n");
        }
        fprintf(cf, "    CmlIxCursor c%d;\n    cml_ixmap_seek(m%d, &c%d, %s);\n", k, k, k, start);
    }
    const char* compute_type = typed ? "double" : "float";
    if (index_base >= 0)
        fprintf(cf,
                "    for (int64_t i = outputs[0]->sizes[1]; i < outputs[0]->sizes[2]; i++) {\n");
    else
        fprintf(cf, "    for (int64_t i = 0; i < %zu; i++) {\n", node->output->numel);
    for (int k = 0; fp->in_map && k < node->num_inputs; k++)
        if (fp->in_map[k])
            fprintf(cf, "        const int64_t x%d = cml_ixmap_at(m%d, &c%d);\n", k, k, k);
    for (int step = 0; step < fp->num_steps; step++) {
        UOpType op  = fp->op[step];
        bool binary = cml_cstyle_binary_expr(op) != NULL;
        if (!typed && !cml_fuse_elementwise_supported(op))
            return false;
        if (op == UOP_FILL) {
            if (!fp->konst || fp->a[step] != FUSED_UNUSED_REF || fp->b[step] != FUSED_UNUSED_REF ||
                fp->c[step] != FUSED_UNUSED_REF)
                return false;
            char lit[48];
            fprintf(cf, "        volatile %s r%d = %s;\n", compute_type, step,
                    aot_f32(lit, sizeof(lit), fp->konst[step]));
            continue;
        }
        int arity = op == UOP_WHERE ? 3 : binary ? 2 : 1;
        char operands[3][256], expr[2048];
        int refs[3] = {fp->a[step], fp->b[step], fp->c[step]};
        if ((arity < 3 && refs[2] != FUSED_UNUSED_REF) ||
            (arity < 2 && refs[1] != FUSED_UNUSED_REF))
            return false;
        for (int k = 0; k < arity; k++) {
            int ref = refs[k];
            if (ref == FUSED_UNUSED_REF || ref < -step || ref >= node->num_inputs)
                return false;
            if (ref < 0) {
                snprintf(operands[k], sizeof(operands[k]), "r%d", -ref - 1);
            } else {
                char ptr[64];
                aot_ptr_expr(map, node->inputs[ref], ptr, sizeof(ptr));
                Tensor* in = node->inputs[ref];
                char at[32];
                if (fp->in_map && fp->in_map[ref])
                    snprintf(at, sizeof(at), "x%d", ref);
                else if (in->numel == node->output->numel)
                    snprintf(at, sizeof(at), "i");
                else if (in->numel == 1)
                    snprintf(at, sizeof(at), "0");
                else
                    snprintf(at, sizeof(at), "i %% %zu", in->numel);
                const char* storage = aot_dtype_name(in->dtype);
                if (aot_dtype_widen(in->dtype))
                    snprintf(operands[k], sizeof(operands[k]), "(double)%s(((%s*)%s)[%s])",
                             aot_dtype_widen(in->dtype), storage, ptr, at);
                else if (in->dtype == DTYPE_UINT64)
                    snprintf(operands[k], sizeof(operands[k]),
                             "(double)(int64_t)((uint64_t*)%s)[%s]", ptr, at);
                else
                    snprintf(operands[k], sizeof(operands[k]), "(%s)((%s*)%s)[%s]", compute_type,
                             storage, ptr, at);
            }
        }
        for (int k = 0; k < arity; k++) {
            fprintf(cf, "        volatile %s v%d_%d = %s;\n", compute_type, step, k, operands[k]);
            snprintf(operands[k], sizeof(operands[k]), "v%d_%d", step, k);
        }
        int emitted =
            arity == 3 ? cml_cstyle_ternary_apply(op, operands[0], operands[1], operands[2], expr,
                                                  sizeof(expr))
            : binary   ? cml_cstyle_binary_apply(op, operands[0], operands[1], expr, sizeof(expr))
                       : cml_cstyle_unary_apply(op, operands[0], expr, sizeof(expr));
        if (!emitted)
            return false;
        if (op == UOP_ADD || op == UOP_SUB || op == UOP_MUL || op == UOP_DIV || op == UOP_MAX ||
            op == UOP_MINIMUM) {
            char nan_first[sizeof(expr)];
            if (snprintf(nan_first, sizeof(nan_first), "%s != %s ? %s + %s : (%s)", operands[0],
                         operands[0], operands[0], operands[0], expr) >= (int)sizeof(nan_first))
                return false;
            memcpy(expr, nan_first, sizeof(expr));
        }
        if (op == UOP_IDIV)
            fprintf(cf, "        volatile double r%d = %s != 0.0 ? (%s) : 0.0;\n", step,
                    operands[1], expr);
        else
            fprintf(cf, "        volatile %s r%d = %s;\n", compute_type, step, expr);
    }
    {
        char out[64];
        aot_ptr_expr(map, node->output, out, sizeof(out));
        const char* conversion = node->output->dtype == DTYPE_BOOL ? "!= 0.0" : "";
        const char* cast       = node->output->dtype == DTYPE_FLOAT32 ||
                                   node->output->dtype == DTYPE_FLOAT64 ||
                                   node->output->dtype == DTYPE_BOOL
                                     ? ""
                                     : "(int64_t)";
        const char* narrow     = aot_dtype_narrow(node->output->dtype);
        if (narrow)
            fprintf(cf, "        ((%s*)%s)[i] = %s((float)r%d);\n",
                    aot_dtype_name(node->output->dtype), out, narrow, fp->num_steps - 1);
        else
            fprintf(cf, "        ((%s*)%s)[i] = %s(r%d %s);\n", aot_dtype_name(node->output->dtype),
                    out, cast, fp->num_steps - 1, conversion);
        for (int k = 0; fp->in_map && k < node->num_inputs; k++)
            if (fp->in_map[k])
                fprintf(cf, "        cml_ixmap_next(m%d, &c%d);\n", k, k);
        fprintf(cf, "    } }\n");
    }
    return true;
}

#endif

#ifdef CML_HAS_LLVM_BACKEND
/**
 * Whether an op yields a truth value, so its operands and result may be boolean.
 * @param type UOpType
 * @return bool
 */
static bool aot_is_mask_op(UOpType type) {
    switch (type) {
    case UOP_CMPLT:
    case UOP_CMPLE:
    case UOP_CMPGT:
    case UOP_CMPGE:
    case UOP_CMPEQ:
    case UOP_CMPNE:
    case UOP_LOGICAL_AND:
    case UOP_LOGICAL_OR:
    case UOP_LOGICAL_NOT:
        return true;
    default:
        return false;
    }
}

/**
 * Write the complete C source for a graph to cf.
 * @param cf FILE*
 * @param ir CMLGraph_t
 * @param opts const AOTCompileOptions*
 * @param func_name const char*
 * @param consts Tensor* const* - graph inputs baked as read-only data
 * @param num_consts int - number of consts
 * @return bool
 */
static bool aot_emit_source(FILE* cf, CMLGraph_t ir, const AOTCompileOptions* opts,
                            const char* func_name, Tensor* const* consts, int num_consts) {
    AotBufMap map = {0};

    struct IRNode* tail = NULL;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next)
        tail = nd;
    if (!tail || !tail->output) {
        LOG_ERROR("AOT: empty graph or tail node has no output tensor");
        free(map.items);
        return false;
    }

    for (struct IRNode* nd = ir->head; nd; nd = nd->next) {
        if (nd->output && !aot_map_find(&map, nd->output) &&
            !aot_map_add(&map, nd->output, AOT_KIND_INTERMEDIATE, -1)) {
            free(map.items);
            return false;
        }
    }

    int num_inputs = 0, num_weights = 0;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next) {
        for (int k = 0; k < nd->num_inputs; k++) {
            Tensor* in = (nd->inputs) ? nd->inputs[k] : NULL;
            if (!in || aot_map_find(&map, in))
                continue;
            bool baked = aot_is_const(in, consts, num_consts);
            if (!aot_map_add(&map, in, baked ? AOT_KIND_WEIGHT : AOT_KIND_INPUT,
                             baked ? num_weights++ : num_inputs++)) {
                free(map.items);
                return false;
            }
        }
    }

    {
        AotBuf* ob = aot_map_find(&map, tail->output);
        if (ob) {
            ob->kind  = AOT_KIND_OUTPUT;
            ob->index = 0;
        }
    }

    int num_intermediates = 0;
    for (int i = 0; i < map.count; i++)
        if (map.items[i].kind == AOT_KIND_INTERMEDIATE)
            map.items[i].index = num_intermediates++;

    fprintf(cf, "/* Auto-generated by CML AOT compiler */\n");
    fprintf(cf, "#include <stdint.h>\n");
    fprintf(cf, "#include <math.h>\n");
    fprintf(cf, "#include <string.h>\n");
    fprintf(cf, "#include <stdlib.h>\n\n");
    fputs(cml_dtype_convert_src, cf);
    fputs("\n", cf);
    fputs(cml_index_map_src, cf);
    fputs("\n", cf);
    const char* math_ops[] = {"exp", "log", "sqrt", "sin", "cos", "fabs"};
    for (size_t k = 0; k < sizeof(math_ops) / sizeof(math_ops[0]); k++)
        fprintf(cf, "#define %s(x) _Generic((x), float: %sf, default: %s)(x)\n", math_ops[k],
                math_ops[k], math_ops[k]);
    fprintf(cf, "#define pow(x,y) _Generic((x), float: powf, default: pow)(x,y)\n");

    fprintf(cf, "typedef struct {\n");
    fprintf(cf, "    float* allocated;\n");
    fprintf(cf, "    float* aligned;\n");
    fprintf(cf, "    int64_t offset;\n");
    fprintf(cf, "    int64_t sizes[8];\n");
    fprintf(cf, "    int64_t strides[8];\n");
    fprintf(cf, "} MemRef;\n\n");
    {
        Tensor* o = tail->output;
        fprintf(cf, "const int cml_model_output_dtype = %d;\n", (int)o->dtype);
        fprintf(cf, "const int cml_model_output_ndim = %d;\n", o->ndim);
        fprintf(cf, "const int cml_model_output_shape[] = {");
        for (int d = 0; d < o->ndim; d++)
            fprintf(cf, "%s%d", d ? ", " : "", o->shape[d]);
        fprintf(cf, "%s};\n\n", o->ndim ? "" : "0");
        const char* field[] = {"numel", "dtype"};
        fprintf(cf, "const int cml_model_num_inputs = %d;\n", num_inputs);
        for (int f = 0; f < 2; f++) {
            fprintf(cf, "const int64_t cml_model_input_%s[] = {", field[f]);
            for (int i = 0; i < map.count; i++)
                if (map.items[i].kind == AOT_KIND_INPUT)
                    fprintf(cf, "%lld, ",
                            f ? (long long)map.items[i].t->dtype
                              : (long long)map.items[i].t->numel);
            fprintf(cf, "0};\n");
        }
    }
    for (int i = 0; i < map.count; i++) {
        if (map.items[i].kind == AOT_KIND_WEIGHT && !aot_emit_weight(cf, &map.items[i])) {
            free(map.items);
            return false;
        }
    }

    fprintf(cf, "static inline float _cml_sigmoid(float x){ return 1.0f/(1.0f+expf(-x)); }\n");
    fprintf(cf, "/* max(x,0) + log1p(exp(-|x|)): log1pf(expf(x)) alone overflows to inf\n"
                "   for x beyond ~88, where softplus(x) is simply x. */\n"
                "static inline float _cml_softplus(float x){\n"
                "    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));\n"
                "}\n\n");
    fputs("__attribute__((unused)) static float _cml_sum_pairwise(const float* d, int64_t n,\n"
          "                                                       int64_t st) {\n"
          "    if (n <= 128) {\n"
          "        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
          "        int64_t i = 0;\n"
          "        for (; i + 4 <= n; i += 4) {\n"
          "            s0 += d[(i + 0) * st]; s1 += d[(i + 1) * st];\n"
          "            s2 += d[(i + 2) * st]; s3 += d[(i + 3) * st];\n"
          "        }\n"
          "        for (; i < n; i++) s0 += d[i * st];\n"
          "        return (s0 + s1) + (s2 + s3);\n"
          "    }\n"
          "    int64_t h = n / 2;\n"
          "    return _cml_sum_pairwise(d, h, st) + _cml_sum_pairwise(d + h * st, n - h, st);\n"
          "}\n\n",
          cf);

    fprintf(cf, "int %s(MemRef** inputs, MemRef** outputs) {\n    int rc = -1;\n", func_name);
    fprintf(cf, "    (void)inputs; (void)outputs;\n");

    for (int i = 0; i < map.count; i++) {
        if (map.items[i].kind != AOT_KIND_INTERMEDIATE)
            continue;
        int64_t nm = map.items[i].t ? (int64_t)map.items[i].t->numel : 0;
        if (nm < 1)
            nm = 1;
        fprintf(cf, "    float* t%d = (float*)malloc(%lld * %zu);\n", map.items[i].index,
                (long long)nm, cml_dtype_size(map.items[i].t->dtype));
    }
    if (num_intermediates > 0) {
        fprintf(cf, "    if (");
        int first = 1;
        for (int i = 0; i < map.count; i++) {
            if (map.items[i].kind != AOT_KIND_INTERMEDIATE)
                continue;
            fprintf(cf, "%s!t%d", first ? "" : " || ", map.items[i].index);
            first = 0;
        }
        fprintf(cf, ") goto _cml_cleanup;\n");
    }

    bool emit_ok = true;
    for (struct IRNode* node = ir->head; node && emit_ok; node = node->next) {
        if (!node->output)
            continue;

        char o[64], a[64], b[64];
        aot_ptr_expr(&map, node->output, o, sizeof(o));
        int64_t n = (int64_t)node->output->numel;

        Tensor* in0 = (node->num_inputs > 0 && node->inputs) ? node->inputs[0] : NULL;
        Tensor* in1 = (node->num_inputs > 1 && node->inputs) ? node->inputs[1] : NULL;
        int64_t na  = in0 ? (int64_t)in0->numel : 0;
        int64_t nb  = in1 ? (int64_t)in1->numel : 0;
        if (in0)
            aot_ptr_expr(&map, in0, a, sizeof(a));
        if (in1)
            aot_ptr_expr(&map, in1, b, sizeof(b));

        bool needs_binary = false;
        switch (node->type) {
        case UOP_ADD:
        case UOP_SUB:
        case UOP_MUL:
        case UOP_DIV:
        case UOP_MAX:
        case UOP_MINIMUM:
        case UOP_POW:
        case UOP_MOD:
        case UOP_IDIV:
        case UOP_COPYSIGN:
        case UOP_LOGADDEXP:
        case UOP_CMPLT:
        case UOP_CMPLE:
        case UOP_CMPGT:
        case UOP_CMPGE:
        case UOP_CMPEQ:
        case UOP_CMPNE:
        case UOP_LOGICAL_AND:
        case UOP_LOGICAL_OR:
            needs_binary = true;
            break;
        default:
            break;
        }
        if (needs_binary && !in1) {
            LOG_ERROR("AOT: binary UOp %d is missing its second input", (int)node->type);
            emit_ok = false;
            break;
        }
        if (node->type != UOP_FUSED_ELEMENTWISE) {
            bool mask_op = aot_is_mask_op(node->type);
            bool all_f32 = node->output->dtype == DTYPE_FLOAT32 ||
                           (mask_op && node->output->dtype == DTYPE_BOOL);
            for (int k = 0; k < node->num_inputs && node->inputs && all_f32; k++) {
                bool mask = mask_op || (node->type == UOP_WHERE && k == 0);
                all_f32   = !node->inputs[k] || node->inputs[k]->dtype == DTYPE_FLOAT32 ||
                          (mask && node->inputs[k]->dtype == DTYPE_BOOL);
            }
            if (!all_f32) {
                LOG_ERROR("AOT: %s has no C-codegen path for non-float32 operands",
                          uop_type_to_string(node->type));
                emit_ok = false;
                break;
            }
        }

        switch (node->type) {
        case UOP_FUSED_ELEMENTWISE:
            emit_ok = aot_emit_fused(cf, &map, node, opts->runtime_index_maps ? num_inputs : -1);
            break;
        case UOP_ADD:
            emit_ok = aot_emit_binary(cf, "ADD", o, a, b, in0, in1, node->output, "a + b");
            break;
        case UOP_SUB:
            emit_ok = aot_emit_binary(cf, "SUB", o, a, b, in0, in1, node->output, "a - b");
            break;
        case UOP_MUL:
            emit_ok = aot_emit_binary(cf, "MUL", o, a, b, in0, in1, node->output, "a * b");
            break;
        case UOP_DIV:
            emit_ok = aot_emit_binary(cf, "DIV", o, a, b, in0, in1, node->output, "a / b");
            break;
        case UOP_MAX:
            emit_ok = aot_emit_binary(cf, "MAX", o, a, b, in0, in1, node->output,
                                      "((a != a) || (b != b)) ? (a + b) : (a > b ? a : b)");
            break;
        case UOP_MINIMUM:
            emit_ok = aot_emit_binary(cf, "MINIMUM", o, a, b, in0, in1, node->output,
                                      "((a != a) || (b != b)) ? (a + b) : (a < b ? a : b)");
            break;
        case UOP_POW:
            emit_ok = aot_emit_binary(cf, "POW", o, a, b, in0, in1, node->output, "powf(a, b)");
            break;
        case UOP_MOD:
            emit_ok = aot_emit_binary(cf, "MOD", o, a, b, in0, in1, node->output, "fmodf(a, b)");
            break;
        case UOP_IDIV:
            emit_ok = aot_emit_binary(cf, "IDIV", o, a, b, in0, in1, node->output, "floorf(a / b)");
            break;
        case UOP_COPYSIGN:
            emit_ok =
                aot_emit_binary(cf, "COPYSIGN", o, a, b, in0, in1, node->output, "copysignf(a, b)");
            break;
        case UOP_LOGADDEXP:
            emit_ok = aot_emit_binary(cf, "LOGADDEXP", o, a, b, in0, in1, node->output,
                                      "isinf(fmaxf(a, b)) ? fmaxf(a, b) : fmaxf(a, b) + "
                                      "logf(expf(a - fmaxf(a, b)) + expf(b - fmaxf(a, b)))");
            break;
        case UOP_CMPLT:
            emit_ok = aot_emit_binary(cf, "CMPLT", o, a, b, in0, in1, node->output,
                                      "a < b ? 1.0f : 0.0f");
            break;
        case UOP_CMPLE:
            emit_ok = aot_emit_binary(cf, "CMPLE", o, a, b, in0, in1, node->output,
                                      "a <= b ? 1.0f : 0.0f");
            break;
        case UOP_CMPGT:
            emit_ok = aot_emit_binary(cf, "CMPGT", o, a, b, in0, in1, node->output,
                                      "a > b ? 1.0f : 0.0f");
            break;
        case UOP_CMPGE:
            emit_ok = aot_emit_binary(cf, "CMPGE", o, a, b, in0, in1, node->output,
                                      "a >= b ? 1.0f : 0.0f");
            break;
        case UOP_CMPEQ:
            emit_ok = aot_emit_binary(cf, "CMPEQ", o, a, b, in0, in1, node->output,
                                      "a == b ? 1.0f : 0.0f");
            break;
        case UOP_CMPNE:
            emit_ok = aot_emit_binary(cf, "CMPNE", o, a, b, in0, in1, node->output,
                                      "a != b ? 1.0f : 0.0f");
            break;
        case UOP_LOGICAL_AND:
            emit_ok = aot_emit_binary(cf, "LOGICAL_AND", o, a, b, in0, in1, node->output,
                                      "(a != 0.0f && b != 0.0f) ? 1.0f : 0.0f");
            break;
        case UOP_LOGICAL_OR:
            emit_ok = aot_emit_binary(cf, "LOGICAL_OR", o, a, b, in0, in1, node->output,
                                      "(a != 0.0f || b != 0.0f) ? 1.0f : 0.0f");
            break;

        case UOP_NEG:
            aot_emit_unary(cf, "NEG", o, a, n, "-x");
            break;
        case UOP_EXP:
            aot_emit_unary(cf, "EXP", o, a, n, "expf(x)");
            break;
        case UOP_LOG:
            aot_emit_unary(cf, "LOG", o, a, n, "logf(x)");
            break;
        case UOP_SQRT:
            aot_emit_unary(cf, "SQRT", o, a, n, "sqrtf(x)");
            break;
        case UOP_RECIP:
            aot_emit_unary(cf, "RECIP", o, a, n, "1.0f / x");
            break;
        case UOP_ABS:
            aot_emit_unary(cf, "ABS", o, a, n, "fabsf(x)");
            break;
        case UOP_SIN:
            aot_emit_unary(cf, "SIN", o, a, n, "sinf(x)");
            break;
        case UOP_COS:
            aot_emit_unary(cf, "COS", o, a, n, "cosf(x)");
            break;
        case UOP_TAN:
            aot_emit_unary(cf, "TAN", o, a, n, "tanf(x)");
            break;
        case UOP_TANH:
            aot_emit_unary(cf, "TANH", o, a, n, "tanhf(x)");
            break;
        case UOP_SIGMOID:
            aot_emit_unary(cf, "SIGMOID", o, a, n, "_cml_sigmoid(x)");
            break;
        case UOP_SIGN:
            aot_emit_unary(cf, "SIGN", o, a, n, "(float)((x > 0.0f) - (x < 0.0f))");
            break;
        case UOP_FLOOR:
            aot_emit_unary(cf, "FLOOR", o, a, n, "floorf(x)");
            break;
        case UOP_CEIL:
            aot_emit_unary(cf, "CEIL", o, a, n, "ceilf(x)");
            break;
        case UOP_ROUND:
            aot_emit_unary(cf, "ROUND", o, a, n, "rintf(x)");
            break;
        case UOP_LOG2:
            aot_emit_unary(cf, "LOG2", o, a, n, "log2f(x)");
            break;
        case UOP_EXP2:
            aot_emit_unary(cf, "EXP2", o, a, n, "exp2f(x)");
            break;
        case UOP_ASIN:
            aot_emit_unary(cf, "ASIN", o, a, n, "asinf(x)");
            break;
        case UOP_ACOS:
            aot_emit_unary(cf, "ACOS", o, a, n, "acosf(x)");
            break;
        case UOP_ATAN:
            aot_emit_unary(cf, "ATAN", o, a, n, "atanf(x)");
            break;
        case UOP_SQUARE:
            aot_emit_unary(cf, "SQUARE", o, a, n, "x * x");
            break;
        case UOP_RSQRT:
            aot_emit_unary(cf, "RSQRT", o, a, n, "1.0f / sqrtf(x)");
            break;
        case UOP_ERF:
            aot_emit_unary(cf, "ERF", o, a, n, "erff(x)");
            break;
        case UOP_ERFC:
            aot_emit_unary(cf, "ERFC", o, a, n, "erfcf(x)");
            break;
        case UOP_LOG10:
            aot_emit_unary(cf, "LOG10", o, a, n, "log10f(x)");
            break;
        case UOP_SINH:
            aot_emit_unary(cf, "SINH", o, a, n, "sinhf(x)");
            break;
        case UOP_COSH:
            aot_emit_unary(cf, "COSH", o, a, n, "coshf(x)");
            break;
        case UOP_ASINH:
            aot_emit_unary(cf, "ASINH", o, a, n, "asinhf(x)");
            break;
        case UOP_ACOSH:
            aot_emit_unary(cf, "ACOSH", o, a, n, "acoshf(x)");
            break;
        case UOP_ATANH:
            aot_emit_unary(cf, "ATANH", o, a, n, "atanhf(x)");
            break;
        case UOP_TRUNC:
            aot_emit_unary(cf, "TRUNC", o, a, n, "truncf(x)");
            break;
        case UOP_ISINF:
            aot_emit_unary(cf, "ISINF", o, a, n, "isinf(x) ? 1.0f : 0.0f");
            break;
        case UOP_ISNAN:
            aot_emit_unary(cf, "ISNAN", o, a, n, "isnan(x) ? 1.0f : 0.0f");
            break;
        case UOP_ISFINITE:
            aot_emit_unary(cf, "ISFINITE", o, a, n, "isfinite(x) ? 1.0f : 0.0f");
            break;
        case UOP_LOGICAL_NOT:
            aot_emit_unary(cf, "LOGICAL_NOT", o, a, n, "x == 0.0f ? 1.0f : 0.0f");
            break;

        case UOP_RELU:
            aot_emit_unary(cf, "RELU", o, a, n, "x < 0.0f ? 0.0f : x");
            break;
        case UOP_RELU6:
            aot_emit_unary(cf, "RELU6", o, a, n, "x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x)");
            break;
        case UOP_HARD_SIGMOID:
            aot_emit_unary(cf, "HARD_SIGMOID", o, a, n,
                           "x < -3.0f ? 0.0f : (x > 3.0f ? 1.0f : (x + 3.0f) / 6.0f)");
            break;
        case UOP_HARD_TANH:
            aot_emit_unary(cf, "HARD_TANH", o, a, n, "x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x)");
            break;
        case UOP_SOFTPLUS:
            aot_emit_unary(cf, "SOFTPLUS", o, a, n, "_cml_softplus(x)");
            break;
        case UOP_SOFTSIGN:
            aot_emit_unary(cf, "SOFTSIGN", o, a, n, "x / (1.0f + fabsf(x))");
            break;
        case UOP_LOGSIGMOID:
            aot_emit_unary(cf, "LOGSIGMOID", o, a, n, "-_cml_softplus(-x)");
            break;
        case UOP_QUICK_GELU:
            aot_emit_unary(cf, "QUICK_GELU", o, a, n, "x * _cml_sigmoid(1.702f * x)");
            break;
        case UOP_MISH:
            aot_emit_unary(cf, "MISH", o, a, n, "x * tanhf(_cml_softplus(x))");
            break;
        case UOP_SILU:
            aot_emit_unary(cf, "SILU", o, a, n, "x * _cml_sigmoid(x)");
            break;
        case UOP_HARDSWISH:
            aot_emit_unary(cf, "HARDSWISH", o, a, n,
                           "x < -3.0f ? 0.0f : (x > 3.0f ? x : x * (x + 3.0f) / 6.0f)");
            break;
        case UOP_SELU:
            aot_emit_unary(cf, "SELU", o, a, n,
                           "1.05070098f * (x > 0.0f ? x : 1.67326324f * (expf(x) - 1.0f))");
            break;

        case UOP_CLAMP: {
            ClampParams* p = (ClampParams*)node->params;
            float lo = p ? p->min_val : 0.0f, hi = p ? p->max_val : 0.0f;
            char expr[192];
            char lb[40], hb[40];
            aot_f32(lb, sizeof lb, lo);
            aot_f32(hb, sizeof hb, hi);
            snprintf(expr, sizeof(expr), "x < %s ? %s : (x > %s ? %s : x)", lb, lb, hb, hb);
            aot_emit_unary(cf, "CLAMP", o, a, n, expr);
            break;
        }
        case UOP_ELU: {
            ClampParams* p = (ClampParams*)node->params;
            float alpha    = p ? p->min_val : 1.0f;
            char expr[128];
            char ab[40];
            snprintf(expr, sizeof(expr), "x > 0.0f ? x : %s * (expf(x) - 1.0f)",
                     aot_f32(ab, sizeof ab, alpha));
            aot_emit_unary(cf, "ELU", o, a, n, expr);
            break;
        }
        case UOP_CELU: {
            ClampParams* p = (ClampParams*)node->params;
            float alpha    = p ? p->min_val : 1.0f;
            char expr[160], ab1[40], ab2[40];
            snprintf(expr, sizeof(expr), "x > 0.0f ? x : %s * (expf(x / %s) - 1.0f)",
                     aot_f32(ab1, sizeof ab1, alpha), aot_f32(ab2, sizeof ab2, alpha));
            aot_emit_unary(cf, "CELU", o, a, n, expr);
            break;
        }

        case UOP_FILL: {
            FillParams* p = (FillParams*)node->params;
            float v       = p ? p->value : 0.0f;
            fprintf(cf, "    /* FILL */\n");
            char vb[40];
            fprintf(cf, "    for (int64_t i = 0; i < %lld; i++) %s[i] = %s;\n", (long long)n, o,
                    aot_f32(vb, sizeof vb, v));
            break;
        }
        case UOP_CONST: {
            ConstParams* p = (ConstParams*)node->params;
            if (!p || !p->data) {
                LOG_ERROR("AOT: CONST node has no data");
                emit_ok = false;
                break;
            }
            int64_t cn      = (int64_t)(p->data_size / sizeof(float));
            const float* cd = (const float*)p->data;
            int64_t copy_n  = cn < n ? cn : n;
            fprintf(cf, "    /* CONST */\n");
            fprintf(cf, "    {\n        static const float _c[%lld] = {",
                    (long long)(cn > 0 ? cn : 1));
            for (int64_t i = 0; i < cn; i++) {
                char eb[40];
                fprintf(cf, "%s%s", i ? ", " : "", aot_f32(eb, sizeof eb, cd[i]));
            }
            fprintf(cf, "};\n        memcpy(%s, _c, %lld * sizeof(float));\n    }\n", o,
                    (long long)copy_n);
            break;
        }

        case UOP_RESHAPE:
        case UOP_FLATTEN:
        case UOP_UNFLATTEN:
            if (!in0) {
                LOG_ERROR("AOT: movement op missing input");
                emit_ok = false;
                break;
            }
            fprintf(cf, "    /* %s (copy) */\n",
                    node->type == UOP_RESHAPE   ? "RESHAPE"
                    : node->type == UOP_FLATTEN ? "FLATTEN"
                                                : "UNFLATTEN");
            fprintf(cf, "    memcpy(%s, %s, %lld * sizeof(float));\n", o, a,
                    (long long)(na < n ? na : n));
            break;

        case UOP_EXPAND:
        case UOP_PERMUTE:
        case UOP_SHRINK:
        case UOP_SLICE:
        case UOP_FLIP:
            emit_ok = aot_emit_strided(cf, node, o, a);
            break;

        case UOP_PAD:
            emit_ok = aot_emit_pad(cf, node, o, a);
            break;

        case UOP_CAT:
            emit_ok = aot_emit_cat(cf, &map, node, o);
            break;

        case UOP_WHERE: {
            Tensor* in2 = node->num_inputs > 2 ? node->inputs[2] : NULL;
            char c[64], ci[512], ai[512], bi[512];
            if (!in0 || !in1 || !in2 || !aot_bcast_index(ci, sizeof(ci), in0, node->output) ||
                !aot_bcast_index(ai, sizeof(ai), in1, node->output) ||
                !aot_bcast_index(bi, sizeof(bi), in2, node->output)) {
                LOG_ERROR("AOT: WHERE operands do not broadcast to the output");
                emit_ok = false;
                break;
            }
            aot_ptr_expr(&map, in2, c, sizeof(c));
            fprintf(cf,
                    "    /* WHERE */\n    for (int64_t i = 0; i < %lld; i++)\n"
                    "        %s[i] = %s[%s] != 0.0f ? %s[%s] : %s[%s];\n",
                    (long long)n, o, a, ci, b, ai, c, bi);
            break;
        }

        case UOP_CUMSUM: {
            CumsumParams* p = (CumsumParams*)node->params;
            int d           = p ? p->dim : 0;
            d += d < 0 && in0 ? in0->ndim : 0;
            if (!in0 || d < 0 || d >= in0->ndim) {
                LOG_ERROR("AOT: bad CUMSUM dim");
                emit_ok = false;
                break;
            }
            long long len = in0->shape[d], inner = 1;
            for (int i = d + 1; i < in0->ndim; i++)
                inner *= in0->shape[i];
            fprintf(cf,
                    "    /* CUMSUM */\n    for (int64_t i = 0; i < %lld; i += %lld)\n"
                    "        for (int64_t k = 0; k < %lld; k++) {\n"
                    "            double acc = 0.0;\n"
                    "            for (int64_t j = i + k; j < i + %lld; j += %lld)\n"
                    "                %s[j] = (float)(acc += %s[j]);\n        }\n",
                    (long long)n, len * inner, inner, len * inner, inner, o, a);
            break;
        }

        case UOP_SOFTMAX: {
            if (!in0 || in0->ndim < 1) {
                LOG_ERROR("AOT: SOFTMAX missing input");
                emit_ok = false;
                break;
            }
            int len = in0->shape[in0->ndim - 1];
            fprintf(cf,
                    "    /* SOFTMAX */\n    for (int64_t i = 0; i < %lld; i += %d) {\n"
                    "        const float* _x = %s + i;\n        float* _y = %s + i;\n"
                    "        float m = _x[0], s = 0.0f;\n"
                    "        for (int j = 1; j < %d; j++) m = _x[j] > m ? _x[j] : m;\n"
                    "        for (int j = 0; j < %d; j++) s += _y[j] = expf(_x[j] - m);\n"
                    "        s = s > 0.0f ? 1.0f / s : 0.0f;\n"
                    "        for (int j = 0; j < %d; j++) _y[j] *= s;\n    }\n",
                    (long long)n, len, a, o, len, len, len);
            break;
        }

        case UOP_SUM:
        case UOP_MEAN:
        case UOP_PROD:
        case UOP_MAX_REDUCE:
        case UOP_MIN_REDUCE: {
            if (!in0) {
                LOG_ERROR("AOT: reduction missing input");
                emit_ok = false;
                break;
            }
            ReduceParams* p = (ReduceParams*)node->params;
            int nd          = in0->ndim;
            int64_t outer = 1, dim = na, inner = 1;
            bool full = (!p || p->num_dims == 0 || p->num_dims == nd);
            if (!full && p->num_dims == 1) {
                int d = p->dims[0];
                if (d < 0)
                    d += nd;
                if (d < 0 || d >= nd) {
                    LOG_ERROR("AOT: bad reduce dim");
                    emit_ok = false;
                    break;
                }
                for (int i = 0; i < d; i++)
                    outer *= in0->shape[i];
                dim = in0->shape[d];
                for (int i = d + 1; i < nd; i++)
                    inner *= in0->shape[i];
            } else if (!full) {
                if (nd > 16) {
                    LOG_ERROR("AOT: reduce ndim > 16 unsupported");
                    emit_ok = false;
                    break;
                }
                bool reduced[16] = {false};
                for (int i = 0; i < p->num_dims; i++) {
                    int d = p->dims[i];
                    if (d < 0)
                        d += nd;
                    if (d < 0 || d >= nd) {
                        LOG_ERROR("AOT: bad reduce dim");
                        emit_ok = false;
                        break;
                    }
                    reduced[d] = true;
                }
                if (!emit_ok)
                    break;
                int64_t istr[16], ostr_kept[16], count = 1;
                istr[nd - 1] = 1;
                for (int d = nd - 2; d >= 0; d--)
                    istr[d] = istr[d + 1] * in0->shape[d + 1];
                int64_t s = 1;
                for (int d = nd - 1; d >= 0; d--) {
                    if (reduced[d]) {
                        ostr_kept[d] = 0;
                        count *= in0->shape[d];
                    } else {
                        ostr_kept[d] = s;
                        s *= in0->shape[d];
                    }
                }
                const char *mname, *minit, *macc;
                switch (node->type) {
                case UOP_SUM:
                case UOP_MEAN:
                    mname = "SUM";
                    minit = "0.0f";
                    macc  = "acc + v";
                    break;
                case UOP_PROD:
                    mname = "PROD";
                    minit = "1.0f";
                    macc  = "acc * v";
                    break;
                case UOP_MAX_REDUCE:
                    mname = "MAX_REDUCE";
                    minit = "-INFINITY";
                    macc  = "(v != v || v > acc) ? v : acc";
                    break;
                case UOP_MIN_REDUCE:
                    mname = "MIN_REDUCE";
                    minit = "INFINITY";
                    macc  = "(v != v || v < acc) ? v : acc";
                    break;
                default:
                    LOG_ERROR("AOT: unhandled reduction");
                    emit_ok = false;
                    mname   = "";
                    minit   = "";
                    macc    = "";
                    break;
                }
                if (!emit_ok)
                    break;
                fprintf(cf, "    /* %s (multi-dim) */\n", mname);
                fprintf(cf, "    for (int64_t i = 0; i < %lld; i++) %s[i] = %s;\n", (long long)n, o,
                        minit);
                fprintf(cf, "    for (int64_t idx = 0; idx < %lld; idx++) {\n", (long long)na);
                fprintf(cf, "        int64_t rem = idx, out_off = 0;\n");
                for (int d = 0; d < nd; d++) {
                    fprintf(cf,
                            "        { int64_t c = rem / %lld; rem -= c * %lld; out_off += c * "
                            "%lld; }\n",
                            (long long)istr[d], (long long)istr[d], (long long)ostr_kept[d]);
                }
                fprintf(cf, "        float v = %s[idx];\n", a);
                fprintf(cf, "        float acc = %s[out_off];\n", o);
                fprintf(cf, "        %s[out_off] = %s;\n", o, macc);
                fprintf(cf, "    }\n");
                if (node->type == UOP_MEAN) {
                    fprintf(cf, "    for (int64_t i = 0; i < %lld; i++) %s[i] /= %lld.0f;\n",
                            (long long)n, o, (long long)count);
                }
                break;
            }
            const char *name, *init, *acc, *fin = "acc";
            switch (node->type) {
            case UOP_SUM:
                name = "SUM";
                init = "0.0f";
                acc  = "acc + v";
                break;
            case UOP_MEAN:
                name = "MEAN";
                init = "0.0f";
                acc  = "acc + v";
                break;
            case UOP_PROD:
                name = "PROD";
                init = "1.0f";
                acc  = "acc * v";
                break;
            case UOP_MAX_REDUCE:
                name = "MAX_REDUCE";
                init = "-INFINITY";
                acc  = "(v != v || v > acc) ? v : acc";
                break;
            case UOP_MIN_REDUCE:
                name = "MIN_REDUCE";
                init = "INFINITY";
                acc  = "(v != v || v < acc) ? v : acc";
                break;
            default:
                LOG_ERROR("AOT: unhandled reduction %s", uop_type_to_string(node->type));
                emit_ok = false;
                name    = "SUM";
                init    = "0.0f";
                acc     = "acc + v";
                break;
            }
            if (node->type == UOP_SUM || node->type == UOP_MEAN) {
                fprintf(cf, "    /* %s */\n", name);
                fprintf(cf, "    for (int64_t o = 0; o < %lld; o++)\n", (long long)outer);
                fprintf(cf, "      for (int64_t k = 0; k < %lld; k++) {\n", (long long)inner);
                fprintf(cf,
                        "        float acc = _cml_sum_pairwise(&%s[o * %lld * %lld + k], %lld, "
                        "%lld);\n",
                        a, (long long)dim, (long long)inner, (long long)dim, (long long)inner);
                if (node->type == UOP_MEAN)
                    fprintf(cf, "        %s[o * %lld + k] = acc / %.1ff;\n", o, (long long)inner,
                            (double)dim);
                else
                    fprintf(cf, "        %s[o * %lld + k] = acc;\n", o, (long long)inner);
                fprintf(cf, "      }\n");
            } else {
                aot_emit_reduce(cf, name, o, a, outer, dim, inner, init, acc, fin);
            }
            break;
        }

        case UOP_MATMUL: {
            if (!in0 || !in1) {
                LOG_ERROR("AOT: MATMUL missing inputs");
                emit_ok = false;
                break;
            }
            int64_t M = 1, K = 1, N = 1;
            int64_t a_mat = in0->ndim >= 2
                                ? (int64_t)in0->shape[in0->ndim - 2] * in0->shape[in0->ndim - 1]
                                : (int64_t)na;
            int64_t b_mat = in1->ndim >= 2
                                ? (int64_t)in1->shape[in1->ndim - 2] * in1->shape[in1->ndim - 1]
                                : (int64_t)nb;
            if (a_mat != na || b_mat != nb) {
                LOG_ERROR("AOT: batched MATMUL has no C-codegen path");
                emit_ok = false;
                break;
            }
            if (in0->ndim >= 2) {
                M = in0->shape[in0->ndim - 2];
                K = in0->shape[in0->ndim - 1];
            } else if (in0->ndim == 1) {
                M = 1;
                K = in0->shape[0];
            }
            if (in1->ndim >= 2) {
                N = in1->shape[in1->ndim - 1];
            } else if (in1->ndim == 1) {
                N = 1;
            }
            fprintf(cf, "    /* MATMUL */\n    {\n");
            fprintf(cf, "        int64_t M = %lld, K = %lld, N = %lld;\n", (long long)M,
                    (long long)K, (long long)N);
            fprintf(cf, "        for (int64_t m = 0; m < M; m++)\n");
            fprintf(cf, "            for (int64_t nn = 0; nn < N; nn++) {\n");
            fprintf(cf, "                float acc = 0.0f;\n");
            fprintf(cf, "                for (int64_t k = 0; k < K; k++)\n");
            fprintf(cf, "                    acc += %s[m * K + k] * %s[k * N + nn];\n", a, b);
            fprintf(cf, "                %s[m * N + nn] = acc;\n", o);
            fprintf(cf, "            }\n    }\n");
            break;
        }
        case UOP_LINEAR: {
            if (!in0 || !in1) {
                LOG_ERROR("AOT: LINEAR missing inputs");
                emit_ok = false;
                break;
            }
            Tensor* bias = (node->num_inputs > 2 && node->inputs) ? node->inputs[2] : NULL;
            if (in1->ndim < 1) {
                LOG_ERROR("AOT: LINEAR weight has no shape");
                emit_ok = false;
                break;
            }
            int64_t N      = in1->shape[0];
            int64_t K      = in1->ndim >= 2 ? in1->shape[1] : in1->shape[0];
            int64_t M      = K > 0 ? (int64_t)in0->numel / K : 0;
            char bexpr[64] = "";
            if (bias)
                aot_ptr_expr(&map, bias, bexpr, sizeof(bexpr));
            fprintf(cf, "    /* LINEAR */\n    {\n");
            fprintf(cf, "        int64_t M = %lld, K = %lld, N = %lld;\n", (long long)M,
                    (long long)K, (long long)N);
            fprintf(cf, "        for (int64_t m = 0; m < M; m++)\n");
            fprintf(cf, "            for (int64_t nn = 0; nn < N; nn++) {\n");
            fprintf(cf, "                float acc = 0.0f;\n");
            fprintf(cf, "                for (int64_t k = 0; k < K; k++)\n");
            fprintf(cf, "                    acc += %s[m * K + k] * %s[nn * K + k];\n", a, b);
            if (bias)
                fprintf(cf, "                acc += %s[nn];\n", bexpr);
            fprintf(cf, "                %s[m * N + nn] = acc;\n", o);
            fprintf(cf, "            }\n    }\n");
            break;
        }

        default:
            LOG_ERROR("AOT: unsupported UOp %d has no C-codegen path", (int)node->type);
            emit_ok = false;
            break;
        }
    }

    fprintf(cf, "    rc = 0;\n");
    if (num_intermediates > 0)
        fprintf(cf, "_cml_cleanup:\n");
    for (int i = 0; i < map.count; i++)
        if (map.items[i].kind == AOT_KIND_INTERMEDIATE)
            fprintf(cf, "    free(t%d);\n", map.items[i].index);
    fprintf(cf, "    return rc;\n}\n");
    free(map.items);
    return emit_ok;
}

extern char** environ;

/**
 * Run argv[0] with `argv` (no shell, so paths need no quoting), then delete `cleanup_path`.
 * Returns 0 on success, -1 when the tool could not run or exited non-zero.
 * @param argv (char* const*)
 * @param cleanup_path (const char*)
 * @return (int)
 */
static int aot_run_tool(char* const* argv, const char* cleanup_path) {
    pid_t pid;
    int rc     = posix_spawnp(&pid, argv[0], NULL, NULL, argv, environ);
    int status = 0;
    if (rc == 0) {
        while (waitpid(pid, &status, 0) < 0)
            ;
    }
    remove(cleanup_path);
    if (rc != 0) {
        LOG_ERROR("Failed to invoke %s", argv[0]);
        return -1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        LOG_ERROR("%s failed with status %d", argv[0], status);
        return -1;
    }
    return 0;
}
#endif

/**
 * Compile an IR graph to output_path, baking the listed tensors into the binary.
 * @param ir CMLGraph_t - traced graph
 * @param output_path const char* - destination file
 * @param options const AOTCompileOptions* - compile options or NULL
 * @param consts Tensor* const* - graph inputs to bake as read-only data
 * @param num_consts int - number of consts
 * @return int - 0 on success
 */
static int aot_compile_graph(CMLGraph_t ir, const char* output_path,
                             const AOTCompileOptions* options, Tensor* const* consts,
                             int num_consts) {
#ifdef CML_HAS_LLVM_BACKEND
    if (!ir || !output_path) {
        LOG_ERROR("Invalid arguments to cml_aot_compile");
        return -1;
    }

    AOTCompileOptions opts = options ? *options : cml_aot_default_options();

    const char* func_name = opts.function_name ? opts.function_name : "cml_model_forward";

    LOG_INFO("AOT compiling IR graph to: %s (C backend)", output_path);

    if (opts.format == AOT_FORMAT_HEADER_ONLY) {
        return cml_aot_generate_header(ir, output_path, func_name);
    }

    char tmp_c_path[512];
    snprintf(tmp_c_path, sizeof(tmp_c_path), "%s/cml_aot_XXXXXX.c", cml_temp_dir());
    int src_fd = mkstemps(tmp_c_path, 2);
    FILE* cf   = src_fd >= 0 ? fdopen(src_fd, "w") : NULL;
    if (!cf) {
        if (src_fd >= 0) {
            close(src_fd);
            remove(tmp_c_path);
        }
        LOG_ERROR("Failed to create temporary C file: %s", tmp_c_path);
        return -1;
    }

    bool emit_ok = aot_emit_source(cf, ir, &opts, func_name, consts, num_consts);
    fclose(cf);

    if (emit_ok && cml_flag(CML_FLAG_DEBUG) >= 4) {
        FILE* src = fopen(tmp_c_path, "r");
        if (src) {
            char line[512];
            fprintf(stderr, "/* ---- AOT kernel %s ---- */\n", func_name);
            while (fgets(line, sizeof(line), src))
                fputs(line, stderr);
            fclose(src);
        }
    }

    if (!emit_ok) {
        LOG_ERROR("AOT: code generation failed, aborting");
        remove(tmp_c_path);
        return -1;
    }

    if (opts.format == AOT_FORMAT_LLVM_IR) {
        FILE* src = fopen(tmp_c_path, "r");
        if (!src) {
            LOG_ERROR("Failed to re-open temp C file");
            remove(tmp_c_path);
            return -1;
        }
        FILE* dst = cml_atomic_open(output_path);
        if (!dst) {
            LOG_ERROR("Failed to open output: %s", output_path);
            fclose(src);
            remove(tmp_c_path);
            return -1;
        }
        char buf[4096];
        size_t nread;
        bool ok = true;
        while (ok && (nread = fread(buf, 1, sizeof(buf), src)) > 0)
            ok = fwrite(buf, 1, nread, dst) == nread;
        ok = ok && !ferror(src);
        fclose(src);
        remove(tmp_c_path);
        if (cml_atomic_commit(dst, output_path, ok) != 0) {
            LOG_ERROR("AOT: write failed for %s", output_path);
            return -1;
        }
        LOG_INFO("AOT: wrote generated C source to %s", output_path);
        return 0;
    }

    if (opts.format == AOT_FORMAT_OBJECT) {
        char* const argv[] = {
            "cc", "-O2", "-ffp-contract=off", "-c", "-o", (char*)output_path, tmp_c_path, NULL};
        if (aot_run_tool(argv, tmp_c_path) != 0)
            return -1;
        LOG_INFO("AOT: compiled object file %s", output_path);
        return 0;
    }

    if (opts.format == AOT_FORMAT_SHARED_LIB) {
        char* const argv[] = {"cc",      "-O2", "-ffp-contract=off", "-fPIC",
                              "-shared", "-o",  (char*)output_path,  tmp_c_path,
                              "-lm",     NULL};
        if (aot_run_tool(argv, tmp_c_path) != 0)
            return -1;
        LOG_INFO("AOT: compiled shared library %s", output_path);
        return 0;
    }

    if (opts.format == AOT_FORMAT_STATIC_LIB) {
        char tmp_o_path[512];
        snprintf(tmp_o_path, sizeof(tmp_o_path), "%s/cml_aot_XXXXXX.o", cml_temp_dir());
        int obj_fd = mkstemps(tmp_o_path, 2);
        if (obj_fd < 0) {
            LOG_ERROR("Failed to create temporary object file: %s", tmp_o_path);
            remove(tmp_c_path);
            return -1;
        }
        close(obj_fd);

        char* const cc_argv[] = {"cc", "-O2",      "-ffp-contract=off", "-c",
                                 "-o", tmp_o_path, tmp_c_path,          NULL};
        if (aot_run_tool(cc_argv, tmp_c_path) != 0) {
            remove(tmp_o_path);
            return -1;
        }
        char* const ar_argv[] = {"ar", "rcs", (char*)output_path, tmp_o_path, NULL};
        if (aot_run_tool(ar_argv, tmp_o_path) != 0)
            return -1;
        LOG_INFO("AOT: created static library %s", output_path);
        return 0;
    }

    remove(tmp_c_path);
    LOG_ERROR("Unknown AOT format: %d", (int)opts.format);
    return -1;

#else
    (void)ir;
    (void)output_path;
    (void)options;
    (void)consts;
    (void)num_consts;
    LOG_ERROR("AOT compilation requires LLVM backend support");
    return -1;
#endif
}

/**
 * AOT-compile an IR graph whose inputs all stay runtime arguments.
 * @param ir CMLGraph_t - traced graph
 * @param output_path const char* - destination file
 * @param options const AOTCompileOptions* - compile options or NULL
 * @return int - 0 on success, -1 if include_weights is set (needs a module)
 */
int cml_aot_compile(CMLGraph_t ir, const char* output_path, const AOTCompileOptions* options) {
    if (options && options->include_weights) {
        LOG_ERROR("AOT: include_weights needs the module; use cml_aot_compile_module");
        return -1;
    }
    return aot_compile_graph(ir, output_path, options, NULL, 0);
}

#ifdef CML_HAS_LLVM_BACKEND
#define AOT_PARALLEL_MIN_ELEMS 32768

typedef struct {
    float* allocated;
    float* aligned;
    int64_t offset;
    int64_t sizes[8];
    int64_t strides[8];
} AotMemRef;

typedef int (*AotFusedFn)(AotMemRef**, AotMemRef**);

typedef struct {
    AotFusedFn fn;
    AotMemRef desc[64];
    AotMemRef* in[64];
    AotMemRef out;
    int n;
} AotFusedLaunch;

/**
 * Run a fused kernel over output elements [start, end).
 * @param data void*
 * @param start size_t
 * @param end size_t
 * @return void
 */
static void aot_fused_chunk(void* data, size_t start, size_t end) {
    AotFusedLaunch* L  = data;
    AotMemRef out      = L->out;
    out.sizes[1]       = (int64_t)start;
    out.sizes[2]       = (int64_t)end;
    AotMemRef* outs[1] = {&out};
    L->fn(L->in, outs);
}
#endif

#ifdef CML_HAS_LLVM_BACKEND
static pthread_mutex_t g_aot_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_aot_cache_once  = PTHREAD_ONCE_INIT;

/**
 * Release a cached model.
 * @param model void*
 * @return void
 */
static void aot_kernel_free(void* model) { cml_aot_free(model); }

/**
 * Register the AOT model destructor with the default kernel cache.
 * @return void
 */
static void aot_cache_init(void) {
    cml_kernel_cache_set_free_fn(CML_KERNEL_CPU_AOT, aot_kernel_free);
}

/**
 * Directory for compiled fused kernels kept across processes ($CACHE_DIR/aot or
 * ~/.cache/cml/aot), created on demand; NULL when CACHELEVEL < 2 or it cannot be made.
 * @param buf (char*)
 * @param len (size_t)
 * @return (const char*)
 */
static const char* aot_disk_dir(char* buf, size_t len) {
    if (cml_flag(CML_FLAG_CACHELEVEL) < 2)
        return NULL;
    const char* base = getenv("CACHE_DIR");
    const char* home = getenv("HOME");
    if (base && *base)
        snprintf(buf, len, "%s/aot", base);
    else if (home && *home)
        snprintf(buf, len, "%s/.cache/cml/aot", home);
    else
        return NULL;
    for (char* p = buf + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        mkdir(buf, 0755);
        *p = '/';
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST)
        return NULL;
    return buf;
}

/**
 * True when `path` holds exactly `len` bytes equal to `data`.
 * @param path (const char*)
 * @param data (const char*)
 * @param len (size_t)
 * @return (bool)
 */
static bool aot_file_equals(const char* path, const char* data, size_t len) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return false;
    bool same = true;
    char buf[4096];
    size_t off = 0, n;
    while (same && (n = fread(buf, 1, sizeof(buf), f)) > 0) {
        same = off + n <= len && memcmp(buf, data + off, n) == 0;
        off += n;
    }
    fclose(f);
    return same && off == len;
}

/**
 * Load the kernel compiled from `source` from the disk cache, compiling and publishing it there
 * on a miss. The source is stored beside the library and compared on load, so a hash collision
 * can never load the wrong kernel. Files are renamed into place, so concurrent processes only ever
 * see complete files.
 * @param graph (struct CMLGraph*)
 * @param opts (const AOTCompileOptions*)
 * @param key (uint64_t)
 * @param source (const char*)
 * @param source_len (size_t)
 * @return (CMLAOTModel*)
 */
static CMLAOTModel* aot_compile_cached(struct CMLGraph* graph, const AOTCompileOptions* opts,
                                       uint64_t key, const char* source, size_t source_len) {
    char dir[320], so_path[400], src_path[400];
    if (aot_disk_dir(dir, sizeof(dir))) {
        snprintf(so_path, sizeof(so_path), "%s/%016llx.so", dir, (unsigned long long)key);
        snprintf(src_path, sizeof(src_path), "%s/%016llx.c", dir, (unsigned long long)key);
        if (aot_file_equals(src_path, source, source_len)) {
            CMLAOTModel* m = cml_aot_load(so_path);
            if (m)
                return m;
        }
        char tmp_so[440], tmp_src[440];
        snprintf(tmp_so, sizeof(tmp_so), "%s.%ld.tmp", so_path, (long)getpid());
        snprintf(tmp_src, sizeof(tmp_src), "%s.%ld.tmp", src_path, (long)getpid());
        if (cml_aot_compile(graph, tmp_so, opts) == 0) {
            FILE* f    = fopen(tmp_src, "wb");
            bool wrote = f && fwrite(source, 1, source_len, f) == source_len;
            if (f)
                wrote = fclose(f) == 0 && wrote;
            if (wrote && rename(tmp_so, so_path) == 0 && rename(tmp_src, src_path) == 0) {
                CMLAOTModel* m = cml_aot_load(so_path);
                if (m)
                    return m;
            }
        }
        remove(tmp_so);
        remove(tmp_src);
    }
    char tmp_dir[512];
    snprintf(tmp_dir, sizeof(tmp_dir), "%s/cml_fused_XXXXXX", cml_temp_dir());
    if (!mkdtemp(tmp_dir))
        return NULL;
    char path[576];
    snprintf(path, sizeof(path), "%s/kernel.so", tmp_dir);
    CMLAOTModel* model = cml_aot_compile(graph, path, opts) == 0 ? cml_aot_load(path) : NULL;
    remove(path);
    rmdir(tmp_dir);
    return model;
}

/**
 * Serialize everything the single-node fused emitter reads with runtime index maps: the output's
 * dtype and shape, each operand's dtype, size, first-occurrence slot and index-map presence, and
 * the step program with its constants. Equal keys emit identical source. NULL when the node is
 * not emittable or memory runs out.
 * @param node (struct IRNode*)
 * @param len_out (size_t*)
 * @return (char*)
 */
static char* aot_fused_key(struct IRNode* node, size_t* len_out) {
    FusedElementwiseParams* fp = node->params;
    Tensor* out                = node->output;
    int ns = fp->num_steps, ni = node->num_inputs;
    size_t len = 5 * sizeof(int) + sizeof(size_t) + (size_t)out->ndim * sizeof(int) +
                 (size_t)ni * (3 * sizeof(int) + sizeof(size_t)) +
                 (size_t)ns * (sizeof(UOpType) + 3 * sizeof(int) + sizeof(float));
    char* key = malloc(len);
    if (!key)
        return NULL;
    char* w = key;
#define AOT_KEY_PUT(ptr, n)                                                                        \
    do {                                                                                           \
        if ((n) > 0)                                                                               \
            memcpy(w, (ptr), (n));                                                                 \
        w += (n);                                                                                  \
    } while (0)
    int head[5] = {(int)out->dtype, out->ndim, ni, ns, fp->konst != NULL};
    AOT_KEY_PUT(head, sizeof(head));
    AOT_KEY_PUT(&out->numel, sizeof(size_t));
    AOT_KEY_PUT(out->shape, (size_t)out->ndim * sizeof(int));
    for (int k = 0; k < ni; k++) {
        Tensor* in = node->inputs[k];
        int first  = k;
        for (int j = 0; j < k; j++)
            if (node->inputs[j] == in) {
                first = j;
                break;
            }
        int desc[3] = {(int)in->dtype, first, fp->in_map && fp->in_map[k]};
        AOT_KEY_PUT(desc, sizeof(desc));
        AOT_KEY_PUT(&in->numel, sizeof(size_t));
    }
    AOT_KEY_PUT(fp->op, (size_t)ns * sizeof(UOpType));
    AOT_KEY_PUT(fp->a, (size_t)ns * sizeof(int));
    AOT_KEY_PUT(fp->b, (size_t)ns * sizeof(int));
    AOT_KEY_PUT(fp->c, (size_t)ns * sizeof(int));
    if (fp->konst)
        AOT_KEY_PUT(fp->konst, (size_t)ns * sizeof(float));
#undef AOT_KEY_PUT
    *len_out = (size_t)(w - key);
    return key;
}

/**
 * Look up the compiled model for the fused-node key `desc` in the default kernel cache, taking a
 * reference. Caller holds g_aot_cache_lock.
 * @param cache (CMLKernelCache*)
 * @param key (uint64_t)
 * @param desc (const char*)
 * @param desc_len (size_t)
 * @param entry_out (CMLKernelEntry**)
 * @return (CMLAOTModel*)
 */
static CMLAOTModel* aot_cache_get(CMLKernelCache* cache, uint64_t key, const char* desc,
                                  size_t desc_len, CMLKernelEntry** entry_out) {
    CMLKernelEntry* entry = cml_kernel_cache_lookup(cache, key);
    CMLAOTModel* cached   = entry ? entry->compiled : NULL;
    *entry_out            = entry;
    if (cached && cached->cache_key_len == desc_len &&
        memcmp(cached->cache_key, desc, desc_len) == 0) {
        __atomic_add_fetch(&cached->ref_count, 1, __ATOMIC_RELAXED);
        return cached;
    }
    return NULL;
}
#endif

/**
 * Compile a fused elementwise node to a native kernel. Kernels are shared through the default
 * kernel cache under a key holding everything the emitter reads, so a repeated node skips source
 * generation; on a miss the source is emitted and compiled outside the cache lock, and kept on
 * disk (keyed by the source) for later processes.
 * @param node struct IRNode*
 * @return CMLAOTModel*
 */
CMLAOTModel* cml_aot_compile_fused(struct IRNode* node) {
#ifdef CML_HAS_LLVM_BACKEND
    FusedElementwiseParams* fp = node ? node->params : NULL;
    if (!node || node->type != UOP_FUSED_ELEMENTWISE || !node->output || !fp ||
        fp->num_steps <= 0 || fp->num_steps > 256 || !fp->op || !fp->a || !fp->b || !fp->c ||
        !node->inputs || node->num_inputs <= 0 || node->num_inputs > 32 ||
        !aot_fused_operands_ok(node, node->output) || !aot_fused_index_maps_ok(node))
        return NULL;
    size_t desc_len = 0;
    char* desc      = aot_fused_key(node, &desc_len);
    if (!desc)
        return NULL;
    uint64_t key = cml_fnv1a_bytes((uint64_t)CML_KERNEL_CPU_AOT, desc, desc_len);
    pthread_once(&g_aot_cache_once, aot_cache_init);
    CMLKernelCache* cache = cml_kernel_cache_get_default();
    if (!cache) {
        free(desc);
        return NULL;
    }
    CMLKernelEntry* entry;
    pthread_mutex_lock(&g_aot_cache_lock);
    CMLAOTModel* cached = aot_cache_get(cache, key, desc, desc_len, &entry);
    pthread_mutex_unlock(&g_aot_cache_lock);
    if (cached) {
        free(desc);
        return cached;
    }

    struct IRNode copy      = *node;
    copy.next               = NULL;
    struct CMLGraph graph   = {.head = &copy, .tail = &copy, .node_count = 1};
    AOTCompileOptions opts  = cml_aot_default_options();
    opts.runtime_index_maps = true;
    char* source            = NULL;
    size_t source_len       = 0;
    FILE* mem               = open_memstream(&source, &source_len);
    bool emitted = mem && aot_emit_source(mem, &graph, &opts, opts.function_name, NULL, 0);
    if (mem)
        fclose(mem);
    CMLAOTModel* model =
        emitted
            ? aot_compile_cached(&graph, &opts,
                                 cml_fnv1a_bytes((uint64_t)CML_KERNEL_CPU_AOT, source, source_len),
                                 source, source_len)
            : NULL;
    free(source);
    if (!model) {
        free(desc);
        return NULL;
    }
    model->cache_key     = desc;
    model->cache_key_len = desc_len;

    pthread_mutex_lock(&g_aot_cache_lock);
    cached = aot_cache_get(cache, key, desc, desc_len, &entry);
    if (cached) {
        pthread_mutex_unlock(&g_aot_cache_lock);
        cml_aot_free(model);
        return cached;
    }
    if (!entry && cml_kernel_cache_insert(cache, key, CML_KERNEL_CPU_AOT, model, 0) == 0)
        __atomic_add_fetch(&model->ref_count, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&g_aot_cache_lock);
    return model;
#else
    (void)node;
    return NULL;
#endif
}

/**
 * Run a compiled fused kernel with distinct inputs; 1 when buffers no longer allow it.
 * @param model CMLAOTModel*
 * @param node struct IRNode*
 * @param output Tensor*
 * @return int
 */
int cml_aot_execute_fused(CMLAOTModel* model, struct IRNode* node, Tensor* output) {
#ifdef CML_HAS_LLVM_BACKEND
    if (!model || !model->forward_fn || !node || !output || node->num_inputs <= 0 ||
        node->num_inputs > 32)
        return -1;
    if (!aot_fused_operands_ok(node, output))
        return 1;
    if (!output->data && output->numel > 0) {
        output->data      = cml_calloc(output->numel, cml_dtype_size(output->dtype));
        output->owns_data = true;
    }
    if (!output->data)
        return -1;
    AotFusedLaunch L = {.fn = (AotFusedFn)model->forward_fn};
    Tensor* uniq[32];
    for (int k = 0; k < node->num_inputs; k++) {
        Tensor* in = node->inputs[k];
        bool seen  = false;
        for (int j = 0; j < L.n && !seen; j++)
            seen = uniq[j] == in;
        if (seen)
            continue;
        uniq[L.n] = in;
        if (!in->data)
            return -1;
        L.desc[L.n].allocated = L.desc[L.n].aligned = (float*)in->data;
        L.desc[L.n].sizes[0]                        = (int64_t)in->numel;
        L.desc[L.n].strides[0]                      = 1;
        L.n++;
    }
    FusedElementwiseParams* fp = node->params;
    for (int k = 0; k < node->num_inputs && fp->in_map; k++) {
        if (!fp->in_map[k])
            continue;
        L.desc[L.n].allocated = L.desc[L.n].aligned = (float*)(void*)fp->in_map[k];
        L.desc[L.n].sizes[0]                        = fp->in_map[k][0];
        L.desc[L.n].strides[0]                      = 1;
        L.n++;
    }
    for (int i = 0; i < L.n; i++)
        L.in[i] = &L.desc[i];
    L.out.allocated = L.out.aligned = (float*)output->data;
    L.out.sizes[0]                  = (int64_t)output->numel;
    L.out.strides[0]                = 1;
    if (output->numel < AOT_PARALLEL_MIN_ELEMS)
        aot_fused_chunk(&L, 0, output->numel);
    else
        threadpool_parallel_for(NULL, aot_fused_chunk, &L, output->numel);
    return 0;
#else
    (void)model;
    (void)node;
    (void)output;
    return -1;
#endif
}

/**
 * Trace a module's forward pass on a sample input and AOT-compile the graph.
 * @param module struct Module* - model to trace
 * @param sample_input Tensor* - input fixing the traced shapes
 * @param output_path const char* - destination file
 * @param options const AOTCompileOptions* - include_weights bakes the parameters
 * @return int - 0 on success
 */
int cml_aot_compile_module(struct Module* module, Tensor* sample_input, const char* output_path,
                           const AOTCompileOptions* options) {
    if (!module || !sample_input || !output_path) {
        LOG_ERROR("Invalid arguments to cml_aot_compile_module");
        return -1;
    }

    LOG_INFO("AOT compiling module '%s'", module->name ? module->name : "unnamed");

    cml_ir_reset_global_context();
    Tensor* output = module_forward(module, sample_input);
    if (!output) {
        LOG_ERROR("Forward pass failed during AOT tracing");
        return -1;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        LOG_ERROR("No IR captured during forward pass");
        return -1;
    }
    if (!options || !options->include_weights)
        return aot_compile_graph(ir, output_path, options, NULL, 0);

    StateDict* sd = nn_get_state_dict(module, "");
    if (!sd)
        return -1;
    Tensor** consts = calloc(sd->count > 0 ? (size_t)sd->count : 1, sizeof(Tensor*));
    int rc          = -1;
    if (consts) {
        for (int i = 0; i < sd->count; i++)
            consts[i] = sd->entries[i].value;
        rc = aot_compile_graph(ir, output_path, options, consts, sd->count);
    }
    free(consts);
    nn_state_dict_free(sd);
    return rc;
}

/**
 * dlopen a compiled AOT model and resolve its forward entry point
 * (cml_model_forward) and its exported output shape, if any.
 * @param path (const char*)
 * @return (CMLAOTModel*)
 */
CMLAOTModel* cml_aot_load(const char* path) {
    if (!path) {
        LOG_ERROR("NULL path for AOT model load");
        return NULL;
    }

    void* handle = CML_DLOPEN(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        LOG_ERROR("Failed to load AOT model: %s", CML_DLERROR());
        return NULL;
    }

    void* forward_fn = CML_DLSYM(handle, "cml_model_forward");
    if (!forward_fn) {
        LOG_ERROR("No entry function found in AOT model");
        CML_DLCLOSE(handle);
        return NULL;
    }

    CMLAOTModel* model = calloc(1, sizeof(CMLAOTModel));
    if (!model) {
        CML_DLCLOSE(handle);
        return NULL;
    }

    model->ref_count  = 1;
    model->handle     = handle;
    model->forward_fn = forward_fn;
    model->path       = strdup(path);

    const int* ndim  = (const int*)CML_DLSYM(handle, "cml_model_output_ndim");
    const int* shape = (const int*)CML_DLSYM(handle, "cml_model_output_shape");
    const int* dtype = (const int*)CML_DLSYM(handle, "cml_model_output_dtype");
    if (ndim && shape && dtype && *ndim >= 0 && *ndim <= CML_MAX_NDIM) {
        model->output_shapes = calloc(1, sizeof(int*));
        model->output_ndims  = calloc(1, sizeof(int));
        int* sh              = calloc((size_t)(*ndim > 0 ? *ndim : 1), sizeof(int));
        if (model->output_shapes && model->output_ndims && sh) {
            memcpy(sh, shape, (size_t)*ndim * sizeof(int));
            model->output_shapes[0] = sh;
            model->output_ndims[0]  = *ndim;
            model->output_dtype     = (DType)*dtype;
            model->num_outputs      = 1;
        } else {
            free(sh);
        }
    }

    const int* num_inputs = (const int*)CML_DLSYM(handle, "cml_model_num_inputs");
    model->input_numel    = (const int64_t*)CML_DLSYM(handle, "cml_model_input_numel");
    model->input_dtype    = (const int64_t*)CML_DLSYM(handle, "cml_model_input_dtype");
    model->num_inputs     = num_inputs ? *num_inputs : 0;

    LOG_INFO("AOT model loaded from: %s", path);
    return model;
}

/**
 * Whether the tensors have the count, dtype and element count the model was compiled for.
 * @param model (const CMLAOTModel*)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param outputs (Tensor**)
 * @param num_outputs (int)
 * @return (bool)
 */
static bool aot_signature_matches(const CMLAOTModel* model, Tensor** inputs, int num_inputs,
                                  Tensor** outputs, int num_outputs) {
    if (!model->input_numel || !model->input_dtype || model->num_outputs != 1)
        return true;
    if (num_inputs != model->num_inputs || num_outputs != 1) {
        LOG_ERROR("AOT: model takes %d inputs and 1 output, got %d and %d", model->num_inputs,
                  num_inputs, num_outputs);
        return false;
    }
    int64_t numel = 1;
    for (int d = 0; d < model->output_ndims[0]; d++)
        numel *= model->output_shapes[0][d];
    for (int i = 0; i <= num_inputs; i++) {
        const Tensor* t = i < num_inputs ? inputs[i] : outputs[0];
        int64_t want    = i < num_inputs ? model->input_numel[i] : numel;
        int64_t dtype   = i < num_inputs ? model->input_dtype[i] : (int64_t)model->output_dtype;
        if (!t || (int64_t)t->numel != want || (int64_t)t->dtype != dtype) {
            LOG_ERROR("AOT: %s %d does not have the size or dtype the model was compiled for",
                      i < num_inputs ? "input" : "output", i < num_inputs ? i : 0);
            return false;
        }
    }
    return true;
}

/**
 * Wrap input/output tensors in MemRef descriptors matching the generated ABI
 * and invoke the model's forward function (allocating output data if needed).
 * @param model (CMLAOTModel*)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param outputs (Tensor**)
 * @param num_outputs (int)
 * @return (int)
 */
int cml_aot_execute(CMLAOTModel* model, Tensor** inputs, int num_inputs, Tensor** outputs,
                    int num_outputs) {
    if (!model || !model->forward_fn || !inputs || !outputs || num_inputs < 0 || num_outputs < 0) {
        LOG_ERROR("Invalid arguments to cml_aot_execute");
        return -1;
    }
    if (!aot_signature_matches(model, inputs, num_inputs, outputs, num_outputs))
        return -1;

    typedef struct {
        float* allocated;
        float* aligned;
        int64_t offset;
        int64_t sizes[8];
        int64_t strides[8];
    } MemRef;

    int total         = num_inputs + num_outputs;
    MemRef* descs     = calloc((size_t)total, sizeof(MemRef));
    MemRef** in_ptrs  = calloc((size_t)(num_inputs > 0 ? num_inputs : 1), sizeof(MemRef*));
    MemRef** out_ptrs = calloc((size_t)(num_outputs > 0 ? num_outputs : 1), sizeof(MemRef*));
    Tensor** dense    = calloc((size_t)(num_inputs > 0 ? num_inputs : 1), sizeof(Tensor*));
    int rc            = descs && in_ptrs && out_ptrs && dense ? 0 : -1;

    for (int i = 0; i < total && rc == 0; i++) {
        Tensor* t = i < num_inputs ? inputs[i] : outputs[i - num_inputs];
        if (i < num_inputs) {
            t        = t ? tensor_dense(t) : NULL;
            dense[i] = t;
        } else if (t && !t->data && t->numel > 0) {
            t->data      = cml_calloc(t->numel, cml_dtype_size(t->dtype));
            t->owns_data = true;
        }
        if (!t || !t->data) {
            rc = -1;
            break;
        }
        descs[i].allocated  = (float*)t->data;
        descs[i].aligned    = (float*)t->data;
        descs[i].offset     = 0;
        descs[i].sizes[0]   = (int64_t)t->numel;
        descs[i].strides[0] = 1;
        if (i < num_inputs)
            in_ptrs[i] = &descs[i];
        else
            out_ptrs[i - num_inputs] = &descs[i];
    }

    if (rc == 0) {
        typedef int (*ForwardFn)(MemRef**, MemRef**);
        ForwardFn fn = (ForwardFn)model->forward_fn;
        int status   = fn(in_ptrs, out_ptrs);
        if (model->input_numel && status != 0) {
            LOG_ERROR("AOT: compiled model could not allocate its buffers");
            rc = -1;
        }
    }

    for (int i = 0; dense && i < num_inputs; i++)
        if (dense[i] && dense[i] != inputs[i])
            tensor_free(dense[i]);
    free(dense);
    free(descs);
    free(in_ptrs);
    free(out_ptrs);
    return rc;
}

/**
 * Close the model's dynamic library and free its shape metadata and handle.
 * @param model (CMLAOTModel*)
 * @return (void)
 */
void cml_aot_free(CMLAOTModel* model) {
    if (!model || __atomic_sub_fetch(&model->ref_count, 1, __ATOMIC_ACQ_REL) > 0)
        return;

    if (model->handle)
        CML_DLCLOSE(model->handle);

    if (model->input_shapes) {
        for (int i = 0; i < model->num_inputs; i++)
            free(model->input_shapes[i]);
        free(model->input_shapes);
    }
    if (model->output_shapes) {
        for (int i = 0; i < model->num_outputs; i++)
            free(model->output_shapes[i]);
        free(model->output_shapes);
    }
    free(model->input_ndims);
    free(model->output_ndims);
    free((char*)model->path);
    free(model->cache_key);
    free(model);
}

/**
 * Write a C header declaring the generated forward function, inferring the
 * input/output counts from the graph's unproduced-tensor leaves and tail node.
 * @param ir (CMLGraph_t)
 * @param header_path (const char*)
 * @param function_name (const char*)
 * @return (int)
 */
int cml_aot_generate_header(CMLGraph_t ir, const char* header_path, const char* function_name) {
    if (!header_path) {
        LOG_ERROR("NULL header path");
        return -1;
    }

    const char* fname = function_name ? function_name : "cml_model_forward";

    FILE* f = cml_atomic_open(header_path);
    if (!f) {
        LOG_ERROR("Failed to create header: %s", header_path);
        return -1;
    }

    int num_inputs = 0, num_outputs = 1;
    if (ir) {
        int produced_cap = 0, produced_cnt = 0;
        Tensor** produced = NULL;
        for (struct IRNode* nd = ir->head; nd; nd = nd->next) {
            if (!nd->output)
                continue;
            if (produced_cnt == produced_cap) {
                produced_cap = produced_cap ? produced_cap * 2 : 16;
                Tensor** np  = realloc(produced, (size_t)produced_cap * sizeof(Tensor*));
                if (!np)
                    break;
                produced = np;
            }
            produced[produced_cnt++] = nd->output;
        }
        int seen_cap = 0, seen_cnt = 0;
        Tensor** seen = NULL;
        for (struct IRNode* nd = ir->head; nd; nd = nd->next) {
            for (int k = 0; k < nd->num_inputs; k++) {
                Tensor* in = nd->inputs ? nd->inputs[k] : NULL;
                if (!in)
                    continue;
                bool is_produced = false;
                for (int i = 0; i < produced_cnt; i++)
                    if (produced[i] == in) {
                        is_produced = true;
                        break;
                    }
                if (is_produced)
                    continue;
                bool already = false;
                for (int i = 0; i < seen_cnt; i++)
                    if (seen[i] == in) {
                        already = true;
                        break;
                    }
                if (already)
                    continue;
                if (seen_cnt == seen_cap) {
                    int ncap    = seen_cap ? seen_cap * 2 : 16;
                    Tensor** ns = realloc(seen, (size_t)ncap * sizeof(Tensor*));
                    if (!ns)
                        break;
                    seen     = ns;
                    seen_cap = ncap;
                }
                seen[seen_cnt++] = in;
                num_inputs++;
            }
        }
        free(produced);
        free(seen);
    }

    fprintf(f, "/* Auto-generated CML AOT model header */\n");
    fprintf(f, "#ifndef CML_AOT_MODEL_H\n");
    fprintf(f, "#define CML_AOT_MODEL_H\n\n");
    fprintf(f, "#include <stdint.h>\n\n");
    fprintf(f, "#ifdef __cplusplus\n");
    fprintf(f, "extern \"C\" {\n");
    fprintf(f, "#endif\n\n");

    fprintf(f, "typedef struct {\n");
    fprintf(f, "    float* allocated;\n");
    fprintf(f, "    float* aligned;\n");
    fprintf(f, "    int64_t offset;\n");
    fprintf(f, "    int64_t sizes[8];\n");
    fprintf(f, "    int64_t strides[8];\n");
    fprintf(f, "} CMLMemRef;\n\n");

    fprintf(f,
            "/* Forward pass, 0 on success. inputs[] has %d entries, outputs[] has %d entry. */\n",
            num_inputs, num_outputs);
    fprintf(f, "int %s(CMLMemRef** inputs, CMLMemRef** outputs);\n\n", fname);

    fprintf(f, "#ifdef __cplusplus\n");
    fprintf(f, "}\n");
    fprintf(f, "#endif\n\n");
    fprintf(f, "#endif /* CML_AOT_MODEL_H */\n");

    if (cml_atomic_commit(f, header_path, true) != 0) {
        LOG_ERROR("AOT: write failed for %s", header_path);
        return -1;
    }
    LOG_INFO("Generated AOT header: %s", header_path);
    return 0;
}
