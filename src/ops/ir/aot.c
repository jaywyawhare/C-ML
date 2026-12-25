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
#include <errno.h>
#include <sys/stat.h>

extern const char cml_dtype_convert_src[];
extern const char cml_index_map_src[];

#ifdef CML_HAS_LLVM_BACKEND
#include "ops/ir/llvm/llvm_backend.h"
#include <spawn.h>
#include <sys/wait.h>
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
                              .runtime_operands     = false};
    return opts;
}

typedef struct {
    float* allocated;
    float* aligned;
    int64_t offset;
    int64_t sizes[8];
    int64_t strides[8];
} AotMemRef;

#define AOT_MEMREF_DECL                                                                            \
    "typedef struct {\n"                                                                           \
    "    float* allocated;\n"                                                                      \
    "    float* aligned;\n"                                                                        \
    "    int64_t offset;\n"                                                                        \
    "    int64_t sizes[8];\n"                                                                      \
    "    int64_t strides[8];\n"                                                                    \
    "} %s;\n\n"

/**
 * Describe `n` contiguous elements at `data` to a compiled model.
 * @param data (void*)
 * @param n (int64_t)
 * @return (AotMemRef)
 */
static AotMemRef aot_memref(void* data, int64_t n) {
    return (AotMemRef){.allocated = data, .aligned = data, .sizes = {n}, .strides = {1}};
}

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
 * Map every node output, then every graph input as an input or a baked weight.
 * @param m (AotBufMap*)
 * @param ir (CMLGraph_t)
 * @param consts (Tensor* const*) - graph inputs to bake
 * @param num_consts (int)
 * @param num_inputs (int*) - receives the number of unbaked inputs
 * @return (bool)
 */
static bool aot_map_graph(AotBufMap* m, CMLGraph_t ir, Tensor* const* consts, int num_consts,
                          int* num_inputs) {
    int num_weights = 0;
    *num_inputs     = 0;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next)
        if (nd->output && !aot_map_find(m, nd->output) &&
            !aot_map_add(m, nd->output, AOT_KIND_INTERMEDIATE, -1))
            return false;
    for (struct IRNode* nd = ir->head; nd; nd = nd->next) {
        for (int k = 0; k < nd->num_inputs; k++) {
            Tensor* in = nd->inputs ? nd->inputs[k] : NULL;
            if (!in || aot_map_find(m, in))
                continue;
            bool baked = aot_is_const(in, consts, num_consts);
            if (!aot_map_add(m, in, baked ? AOT_KIND_WEIGHT : AOT_KIND_INPUT,
                             baked ? num_weights++ : (*num_inputs)++))
                return false;
        }
    }
    return true;
}

#ifdef CML_HAS_LLVM_BACKEND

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
 * Write the C index expression reading `t` at output position `i`; false if `t` cannot broadcast.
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
 * @return (void)
 */
static void aot_emit_reduce(FILE* cf, const char* name, const char* O, const char* A, int64_t outer,
                            int64_t dim, int64_t inner, const char* init, const char* acc) {
    fprintf(cf, "    /* %s */\n", name);
    fprintf(cf, "    for (int64_t o = 0; o < %lld; o++)\n", (long long)outer);
    fprintf(cf, "      for (int64_t k = 0; k < %lld; k++) {\n", (long long)inner);
    fprintf(cf, "        float acc = %s;\n", init);
    fprintf(cf,
            "        for (int64_t j = 0; j < %lld; j++) "
            "{ float v = %s[(o * %lld + j) * %lld + k]; acc = %s; }\n",
            (long long)dim, A, (long long)dim, (long long)inner, acc);
    fprintf(cf, "        %s[o * %lld + k] = acc;\n", O, (long long)inner);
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
 * Check fused inputs against an output: supported dtypes, no self-input, only exact aliasing.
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
 * Whether a fused node computes in double because an operand is not f32.
 * @param node const struct IRNode*
 * @return bool
 */
static bool aot_fused_typed(const struct IRNode* node) {
    bool typed = node->output->dtype != DTYPE_FLOAT32;
    for (int k = 0; k < node->num_inputs; k++)
        typed |= node->inputs[k]->dtype != DTYPE_FLOAT32;
    return typed;
}

/**
 * Whether a fused node has complete steps, usable operands and index maps inside those operands.
 * @param node struct IRNode*
 * @return bool
 */
static bool aot_fused_node_ok(struct IRNode* node) {
    FusedElementwiseParams* fp = node ? node->params : NULL;
    if (!node || node->type != UOP_FUSED_ELEMENTWISE || !node->output ||
        !aot_dtype_name(node->output->dtype) || !node->output->numel || !fp || fp->num_steps <= 0 ||
        fp->num_steps > 256 || !fp->op || !fp->a || !fp->b || !fp->c || !node->inputs ||
        node->num_inputs <= 0 || node->num_inputs > 32 ||
        !aot_fused_operands_ok(node, node->output))
        return false;
    if (fp->in_map && fp->num_in < node->num_inputs)
        return false;
    for (int k = 0; fp->in_map && k < node->num_inputs; k++)
        if (fp->in_map[k] && !cml_ixmap_valid(fp->in_map[k], (int64_t)node->inputs[k]->numel))
            return false;
    return true;
}

typedef enum { AOT_OPERAND_FULL, AOT_OPERAND_ONE, AOT_OPERAND_WRAP, AOT_OPERAND_MAP } AotOperand;

/**
 * Classify how a fused node reads input k; with the ops and dtypes this fixes the kernel text.
 * @param node const struct IRNode*
 * @param k int
 * @return AotOperand
 */
static AotOperand aot_operand_class(const struct IRNode* node, int k) {
    const FusedElementwiseParams* fp = node->params;
    size_t n                         = node->inputs[k]->numel;
    if (fp->in_map && fp->in_map[k])
        return AOT_OPERAND_MAP;
    if (n == node->output->numel)
        return AOT_OPERAND_FULL;
    return n == 1 ? AOT_OPERAND_ONE : AOT_OPERAND_WRAP;
}

static const char AOT_V4_PRELUDE[] =
    "#if defined(__x86_64__) && defined(__GNUC__)\n"
    "#define CML_V4 1\n"
    "#ifdef __AVX2__\n"
    "#define CML_VL 8\n"
    "#define V4_EACH(e) ((cml_v4){e(0), e(1), e(2), e(3), e(4), e(5), e(6), e(7)})\n"
    "#define V4_INSN(name) \"v\" name \" %1, %0, %0\"\n"
    "#define V4_SQRT \"vsqrtps\"\n"
    "#else\n"
    "#define CML_VL 4\n"
    "#define V4_EACH(e) ((cml_v4){e(0), e(1), e(2), e(3)})\n"
    "#define V4_INSN(name) name \" %1, %0\"\n"
    "#define V4_SQRT \"sqrtps\"\n"
    "#endif\n"
    "typedef float cml_v4 __attribute__((vector_size(CML_VL * 4)));\n"
    "typedef int32_t cml_v4i __attribute__((vector_size(CML_VL * 4)));\n"
    "typedef float cml_v4u __attribute__((vector_size(CML_VL * 4), aligned(4), may_alias));\n"
    "#define V4_FN(name) static inline __attribute__((unused)) cml_v4 cml_v4_##name\n"
    "V4_FN(all)(float x) {\n"
    "#define V4_X(l) x\n"
    "    return V4_EACH(V4_X); }\n"
    "#define V4_ALL(x) cml_v4_all(x)\n"
    "#define V4_BIN(name, insn) V4_FN(name)(cml_v4 a, cml_v4 b) {\\\n"
    "    __asm__(V4_INSN(insn) : \"+x\"(a) : \"x\"(b)); return a; }\n"
    "V4_BIN(add, \"addps\") V4_BIN(sub, \"subps\") V4_BIN(mul, \"mulps\")\n"
    "V4_BIN(div, \"divps\") V4_BIN(gt_or_b, \"maxps\") V4_BIN(lt_or_b, \"minps\")\n"
    "V4_FN(pick)(cml_v4i m, cml_v4 a, cml_v4 b) {\n"
    "    return (cml_v4)((m & (cml_v4i)a) | (~m & (cml_v4i)b)); }\n"
    "V4_FN(max)(cml_v4 a, cml_v4 b) {\n"
    "    return cml_v4_pick((a != a) | (b != b), cml_v4_add(a, b), cml_v4_gt_or_b(a, b)); }\n"
    "V4_FN(min)(cml_v4 a, cml_v4 b) {\n"
    "    return cml_v4_pick((a != a) | (b != b), cml_v4_add(a, b), cml_v4_lt_or_b(a, b)); }\n"
    "V4_FN(neg)(cml_v4 a) { return (cml_v4)((cml_v4i)a ^ (cml_v4i)V4_ALL(-0.0f)); }\n"
    "V4_FN(abs)(cml_v4 a) { return (cml_v4)((cml_v4i)a & ~(cml_v4i)V4_ALL(-0.0f)); }\n"
    "V4_FN(relu)(cml_v4 a) { return cml_v4_gt_or_b(V4_ALL(0.0f), a); }\n"
    "V4_FN(recip)(cml_v4 a) { return cml_v4_div(V4_ALL(1.0f), a); }\n"
    "V4_FN(sqrt)(cml_v4 a) { __asm__(V4_SQRT \" %0, %0\" : \"+x\"(a)); return a; }\n"
    "V4_FN(where)(cml_v4 c, cml_v4 a, cml_v4 b) {\n"
    "    return cml_v4_pick(c != V4_ALL(0.0f), a, b); }\n"
    "#define V4_CMP(name, op) V4_FN(name)(cml_v4 a, cml_v4 b) {\\\n"
    "    return (cml_v4)((a op b) & (cml_v4i)V4_ALL(1.0f)); }\n"
    "V4_CMP(lt, <) V4_CMP(le, <=) V4_CMP(gt, >) V4_CMP(ge, >=) V4_CMP(eq, ==) V4_CMP(ne, !=)\n"
    "#define V4_LIBM(name) V4_FN(name)(cml_v4 a) {\\\n"
    "    __asm__(\"\" : \"+x\"(a));\\\n"
    "    cml_v4 r = a;\\\n"
    "    for (int l = 0; l < CML_VL; l++) r[l] = name##f(a[l]);\\\n"
    "    return r; }\n"
    "V4_LIBM(exp) V4_LIBM(log) V4_LIBM(sin) V4_LIBM(cos) V4_LIBM(tanh)\n"
    "V4_FN(pow)(cml_v4 a, cml_v4 b) {\n"
    "    __asm__(\"\" : \"+x\"(a), \"+x\"(b));\n"
    "#define V4_POW(l) powf(a[l], b[l])\n"
    "    return V4_EACH(V4_POW); }\n"
    "V4_FN(wrap)(const float* d, int64_t n, int64_t i) {\n"
    "    int64_t p = i % n;\n"
    "    if (p + CML_VL <= n) return *(const cml_v4u*)(d + p);\n"
    "#define V4_WRAP(l) d[(p + l) % n]\n"
    "    return V4_EACH(V4_WRAP); }\n"
    "#define V4_AT(l) d[x[l]]\n"
    "V4_FN(map)(const float* d, const int64_t* m, CmlIxCursor* c) {\n"
    "    int64_t x[CML_VL];\n"
    "    for (int l = 0; l < CML_VL; l++) { x[l] = cml_ixmap_at(m, c); cml_ixmap_next(m, c); }\n"
    "    return V4_EACH(V4_AT); }\n"
    "#endif\n\n";

static const char AOT_RUNTIME_PRELUDE[] =
    "static inline __attribute__((unused)) int64_t cml_to_i64(double v) {\n"
    "    return v != v ? 0 : v >= 9223372036854775808.0 ? INT64_MAX\n"
    "         : v < -9223372036854775808.0 ? INT64_MIN : (int64_t)v; }\n"
    "static inline __attribute__((unused)) uint64_t cml_to_u64(double v) {\n"
    "    return v >= 18446744073709551616.0 ? UINT64_MAX\n"
    "         : v >= 9223372036854775808.0 ? (uint64_t)v : (uint64_t)cml_to_i64(v); }\n"
    "#ifdef CML_V4\n"
    "V4_FN(cycle)(const float* d, int64_t n, int64_t* at) {\n"
    "    int64_t p = *at, x[CML_VL];\n"
    "    if (p + CML_VL < n) { *at = p + CML_VL; return *(const cml_v4u*)(d + p); }\n"
    "    for (int l = 0; l < CML_VL; l++) { x[l] = p; if (++p == n) p = 0; }\n"
    "    *at = p;\n"
    "    return V4_EACH(V4_AT); }\n"
    "#endif\n\n";

static const char* const AOT_V4_OPS[UOP_COUNT] = {
    [UOP_ADD] = "add",     [UOP_SUB] = "sub",     [UOP_MUL] = "mul",     [UOP_DIV] = "div",
    [UOP_MAX] = "max",     [UOP_MINIMUM] = "min", [UOP_POW] = "pow",     [UOP_NEG] = "neg",
    [UOP_RECIP] = "recip", [UOP_EXP] = "exp",     [UOP_LOG] = "log",     [UOP_SQRT] = "sqrt",
    [UOP_SIN] = "sin",     [UOP_COS] = "cos",     [UOP_ABS] = "abs",     [UOP_RELU] = "relu",
    [UOP_CMPLT] = "lt",    [UOP_CMPLE] = "le",    [UOP_CMPGT] = "gt",    [UOP_CMPGE] = "ge",
    [UOP_CMPEQ] = "eq",    [UOP_CMPNE] = "ne",    [UOP_WHERE] = "where", [UOP_TANH] = "tanh",
};

/**
 * Write the C expression of a FILL step's constant: a literal, or a read of the runtime constants.
 * @param buf char*
 * @param cap size_t
 * @param fp const FusedElementwiseParams*
 * @param step int
 * @param runtime bool
 * @return const char*
 */
static const char* aot_konst(char* buf, size_t cap, const FusedElementwiseParams* fp, int step,
                             bool runtime) {
    if (!runtime)
        return aot_f32(buf, cap, fp->konst[step]);
    snprintf(buf, cap, "konst[%d]", step);
    return buf;
}

/**
 * Emit the vector loop of an all-f32 fused node; it leaves `i` at the first remaining element.
 * @param cf FILE*
 * @param map AotBufMap*
 * @param node struct IRNode*
 * @param end const char* - C expression of the end element
 * @param runtime bool - read sizes and constants from the arguments instead of baking them
 * @return void
 */
static void aot_emit_fused_v4(FILE* cf, AotBufMap* map, struct IRNode* node, const char* end,
                              bool runtime) {
    FusedElementwiseParams* fp = node->params;
    for (int s = 0; s < fp->num_steps; s++)
        if (fp->op[s] == UOP_FILL ? !fp->konst : !AOT_V4_OPS[fp->op[s]])
            return;
    char ptr[64], lit[48];
    fprintf(cf, "#ifdef CML_V4\n");
    for (int k = 0; k < node->num_inputs; k++) {
        if (aot_operand_class(node, k) != AOT_OPERAND_ONE)
            continue;
        aot_ptr_expr(map, node->inputs[k], ptr, sizeof(ptr));
        fprintf(cf, "    const cml_v4 u%d = V4_ALL(((float*)%s)[0]);\n", k, ptr);
    }
    for (int s = 0; s < fp->num_steps; s++)
        if (fp->op[s] == UOP_FILL)
            fprintf(cf, "    const cml_v4 s%d = V4_ALL(%s);\n", s,
                    aot_konst(lit, sizeof(lit), fp, s, runtime));
    fprintf(cf, "    for (; i + CML_VL <= %s; i += CML_VL) {\n", end);
    for (int k = 0; k < node->num_inputs; k++) {
        AotOperand cls = aot_operand_class(node, k);
        aot_ptr_expr(map, node->inputs[k], ptr, sizeof(ptr));
        if (cls == AOT_OPERAND_MAP)
            fprintf(cf, "        const cml_v4 u%d = cml_v4_map((float*)%s, m%d, &c%d);\n", k, ptr,
                    k, k);
        else if (cls == AOT_OPERAND_FULL)
            fprintf(cf, "        const cml_v4 u%d = *(const cml_v4u*)((float*)%s + i);\n", k, ptr);
        else if (cls == AOT_OPERAND_WRAP && runtime)
            fprintf(cf, "        const cml_v4 u%d = cml_v4_cycle((float*)%s, n%d, &p%d);\n", k, ptr,
                    k, k);
        else if (cls == AOT_OPERAND_WRAP)
            fprintf(cf, "        const cml_v4 u%d = cml_v4_wrap((float*)%s, %zu, i);\n", k, ptr,
                    node->inputs[k]->numel);
    }
    for (int s = 0; s < fp->num_steps; s++) {
        if (fp->op[s] == UOP_FILL)
            continue;
        fprintf(cf, "        const cml_v4 s%d = cml_v4_%s(", s, AOT_V4_OPS[fp->op[s]]);
        int refs[3] = {fp->a[s], fp->b[s], fp->c[s]};
        for (int k = 0; k < 3 && refs[k] != FUSED_UNUSED_REF; k++)
            fprintf(cf, "%s%c%d", k ? ", " : "", refs[k] < 0 ? 's' : 'u',
                    refs[k] < 0 ? -(refs[k] + 1) : refs[k]);
        fprintf(cf, ");\n");
    }
    aot_ptr_expr(map, node->output, ptr, sizeof(ptr));
    fprintf(cf, "        *(cml_v4u*)((float*)%s + i) = s%d;\n    }\n#endif\n", ptr,
            fp->num_steps - 1);
}

/**
 * Emit a fused elementwise loop into the C file; false if the node cannot be emitted.
 * @param cf FILE*
 * @param map AotBufMap*
 * @param node struct IRNode*
 * @param index_base int - first input slot of the runtime operands, negative to bake them in
 * @return bool
 */
static bool aot_emit_fused(FILE* cf, AotBufMap* map, struct IRNode* node, int index_base) {
    if (!aot_fused_node_ok(node))
        return false;
    FusedElementwiseParams* fp = node->params;
    bool typed                 = aot_fused_typed(node);
    bool runtime               = index_base >= 0;
    fprintf(cf, "    {\n");
    const char* start = runtime ? "outputs[0]->sizes[1]" : "0";
    for (int k = 0; fp->in_map && k < node->num_inputs; k++) {
        if (!fp->in_map[k])
            continue;
        if (runtime) {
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
    char end[32]             = "end";
    if (runtime)
        fprintf(cf, "    const int64_t end = outputs[0]->sizes[2];\n");
    else
        snprintf(end, sizeof(end), "%zu", node->output->numel);
    if (runtime && fp->konst)
        fprintf(cf, "    const float* konst = inputs[%d]->aligned;\n    (void)konst;\n",
                index_base);
    for (int k = 0; runtime && k < node->num_inputs; k++)
        if (aot_operand_class(node, k) == AOT_OPERAND_WRAP)
            fprintf(cf,
                    "    const int64_t n%d = inputs[%d]->sizes[0];\n    int64_t p%d = %s %% n%d;\n",
                    k, aot_map_find(map, node->inputs[k])->index, k, start, k);
    fprintf(cf, "    int64_t i = %s;\n", start);
    if (!typed && (runtime || node->output->numel >= 4))
        aot_emit_fused_v4(cf, map, node, end, runtime);
    fprintf(cf, "    for (; i < %s; i++) {\n", end);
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
                    aot_konst(lit, sizeof(lit), fp, step, runtime));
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
                AotOperand cls = aot_operand_class(node, ref);
                if (cls == AOT_OPERAND_MAP)
                    snprintf(at, sizeof(at), "x%d", ref);
                else if (cls == AOT_OPERAND_FULL)
                    snprintf(at, sizeof(at), "i");
                else if (cls == AOT_OPERAND_ONE)
                    snprintf(at, sizeof(at), "0");
                else if (runtime)
                    snprintf(at, sizeof(at), "p%d", ref);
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
                                 : !runtime                            ? "(int64_t)"
                                 : node->output->dtype == DTYPE_UINT64 ? "cml_to_u64"
                                                                       : "cml_to_i64";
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
        for (int k = 0; runtime && k < node->num_inputs; k++)
            if (aot_operand_class(node, k) == AOT_OPERAND_WRAP)
                fprintf(cf, "        if (++p%d == n%d) p%d = 0;\n", k, k, k);
        fprintf(cf, "    } }\n");
    }
    return true;
}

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

static const char* const g_aot_binary_expr[UOP_COUNT] = {
    [UOP_ADD]         = "a + b",
    [UOP_SUB]         = "a - b",
    [UOP_MUL]         = "a * b",
    [UOP_DIV]         = "a / b",
    [UOP_MAX]         = "((a != a) || (b != b)) ? (a + b) : (a > b ? a : b)",
    [UOP_MINIMUM]     = "((a != a) || (b != b)) ? (a + b) : (a < b ? a : b)",
    [UOP_POW]         = "powf(a, b)",
    [UOP_MOD]         = "fmodf(a, b)",
    [UOP_IDIV]        = "floorf(a / b)",
    [UOP_COPYSIGN]    = "copysignf(a, b)",
    [UOP_LOGADDEXP]   = "isinf(fmaxf(a, b)) ? fmaxf(a, b) : fmaxf(a, b) + "
                        "logf(expf(a - fmaxf(a, b)) + expf(b - fmaxf(a, b)))",
    [UOP_CMPLT]       = "a < b ? 1.0f : 0.0f",
    [UOP_CMPLE]       = "a <= b ? 1.0f : 0.0f",
    [UOP_CMPGT]       = "a > b ? 1.0f : 0.0f",
    [UOP_CMPGE]       = "a >= b ? 1.0f : 0.0f",
    [UOP_CMPEQ]       = "a == b ? 1.0f : 0.0f",
    [UOP_CMPNE]       = "a != b ? 1.0f : 0.0f",
    [UOP_LOGICAL_AND] = "(a != 0.0f && b != 0.0f) ? 1.0f : 0.0f",
    [UOP_LOGICAL_OR]  = "(a != 0.0f || b != 0.0f) ? 1.0f : 0.0f",
};

static const char* const g_aot_unary_expr[UOP_COUNT] = {
    [UOP_NEG]          = "-x",
    [UOP_EXP]          = "expf(x)",
    [UOP_LOG]          = "logf(x)",
    [UOP_SQRT]         = "sqrtf(x)",
    [UOP_RECIP]        = "1.0f / x",
    [UOP_ABS]          = "fabsf(x)",
    [UOP_SIN]          = "sinf(x)",
    [UOP_COS]          = "cosf(x)",
    [UOP_TAN]          = "tanf(x)",
    [UOP_TANH]         = "tanhf(x)",
    [UOP_SIGMOID]      = "_cml_sigmoid(x)",
    [UOP_SIGN]         = "(float)((x > 0.0f) - (x < 0.0f))",
    [UOP_FLOOR]        = "floorf(x)",
    [UOP_CEIL]         = "ceilf(x)",
    [UOP_ROUND]        = "rintf(x)",
    [UOP_LOG2]         = "log2f(x)",
    [UOP_EXP2]         = "exp2f(x)",
    [UOP_ASIN]         = "asinf(x)",
    [UOP_ACOS]         = "acosf(x)",
    [UOP_ATAN]         = "atanf(x)",
    [UOP_SQUARE]       = "x * x",
    [UOP_RSQRT]        = "1.0f / sqrtf(x)",
    [UOP_ERF]          = "erff(x)",
    [UOP_ERFC]         = "erfcf(x)",
    [UOP_LOG10]        = "log10f(x)",
    [UOP_SINH]         = "sinhf(x)",
    [UOP_COSH]         = "coshf(x)",
    [UOP_ASINH]        = "asinhf(x)",
    [UOP_ACOSH]        = "acoshf(x)",
    [UOP_ATANH]        = "atanhf(x)",
    [UOP_TRUNC]        = "truncf(x)",
    [UOP_ISINF]        = "isinf(x) ? 1.0f : 0.0f",
    [UOP_ISNAN]        = "isnan(x) ? 1.0f : 0.0f",
    [UOP_ISFINITE]     = "isfinite(x) ? 1.0f : 0.0f",
    [UOP_LOGICAL_NOT]  = "x == 0.0f ? 1.0f : 0.0f",
    [UOP_RELU]         = "x < 0.0f ? 0.0f : x",
    [UOP_RELU6]        = "x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x)",
    [UOP_HARD_SIGMOID] = "x < -3.0f ? 0.0f : (x > 3.0f ? 1.0f : (x + 3.0f) / 6.0f)",
    [UOP_HARD_TANH]    = "x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x)",
    [UOP_SOFTPLUS]     = "_cml_softplus(x)",
    [UOP_SOFTSIGN]     = "x / (1.0f + fabsf(x))",
    [UOP_LOGSIGMOID]   = "-_cml_softplus(-x)",
    [UOP_QUICK_GELU]   = "x * _cml_sigmoid(1.702f * x)",
    [UOP_MISH]         = "x * tanhf(_cml_softplus(x))",
    [UOP_SILU]         = "x * _cml_sigmoid(x)",
    [UOP_HARDSWISH]    = "x < -3.0f ? 0.0f : (x > 3.0f ? x : x * (x + 3.0f) / 6.0f)",
    [UOP_SELU]         = "1.05070098f * (x > 0.0f ? x : 1.67326324f * (expf(x) - 1.0f))",
};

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

    int num_inputs;
    if (!aot_map_graph(&map, ir, consts, num_consts, &num_inputs)) {
        free(map.items);
        return false;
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
#if defined(__x86_64__) && defined(__GNUC__)
    if (opts->runtime_operands && __builtin_cpu_supports("avx2"))
        fputs("#if defined(__x86_64__) && !defined(__clang__)\n"
              "#pragma GCC target(\"avx2\")\n"
              "#endif\n",
              cf);
#endif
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

    fputs(AOT_V4_PRELUDE, cf);
    if (opts->runtime_operands)
        fputs(AOT_RUNTIME_PRELUDE, cf);
    fprintf(cf, AOT_MEMREF_DECL, "MemRef");
    {
        Tensor* o = tail->output;
        int ndim  = opts->runtime_operands ? 0 : o->ndim;
        fprintf(cf, "const int cml_model_output_dtype = %d;\n", (int)o->dtype);
        fprintf(cf, "const int cml_model_output_ndim = %d;\n", ndim);
        fprintf(cf, "const int cml_model_output_shape[] = {");
        for (int d = 0; d < ndim; d++)
            fprintf(cf, "%s%d", d ? ", " : "", o->shape[d]);
        fprintf(cf, "%s};\n\n", ndim ? "" : "0");
        const char* field[] = {"numel", "dtype"};
        fprintf(cf, "const int cml_model_num_inputs = %d;\n", num_inputs);
        for (int f = 0; f < 2; f++) {
            fprintf(cf, "const int64_t cml_model_input_%s[] = {", field[f]);
            for (int i = 0; i < map.count; i++)
                if (map.items[i].kind == AOT_KIND_INPUT)
                    fprintf(cf, "%lld, ",
                            f                        ? (long long)map.items[i].t->dtype
                            : opts->runtime_operands ? 0LL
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

        bool known              = (unsigned)node->type < UOP_COUNT;
        const char* binary_expr = known ? g_aot_binary_expr[node->type] : NULL;
        const char* unary_expr  = known ? g_aot_unary_expr[node->type] : NULL;
        const char* op_name     = uop_type_to_string(node->type);
        if (binary_expr && !in1) {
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
            emit_ok = aot_emit_fused(cf, &map, node, opts->runtime_operands ? num_inputs : -1);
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
            fprintf(cf, "    /* %s (copy) */\n", op_name);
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
            if (node->params) {
                size_t outer, count, inner;
                cml_lanes_of(in0, ((const CumsumParams*)node->params)->dim, &outer, &count, &inner);
                fprintf(
                    cf,
                    "    /* SOFTMAX */\n    for (int64_t i = 0; i < %lld; i += %zu)\n"
                    "        for (int64_t k = 0; k < %zu; k++) {\n"
                    "            const float* _x = %s + i + k;\n"
                    "            float* _y = %s + i + k;\n"
                    "            float m = _x[0];\n"
                    "            for (int64_t j = %zu; j < %zu; j += %zu)\n"
                    "                m = (_x[j] != _x[j] || _x[j] > m) ? _x[j] : m;\n"
                    "            for (int64_t j = 0; j < %zu; j += %zu) _y[j] = expf(_x[j] - m);\n"
                    "            float s = _cml_sum_pairwise(_y, %zu, %zu);\n"
                    "            for (int64_t j = 0; j < %zu; j += %zu) _y[j] /= s;\n        }\n",
                    (long long)n, count * inner, inner, a, o, inner, count * inner, inner,
                    count * inner, inner, count, inner, count * inner, inner);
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
            const char *init = "0.0f", *acc = "acc + v";
            if (node->type == UOP_PROD) {
                init = "1.0f";
                acc  = "acc * v";
            } else if (node->type == UOP_MAX_REDUCE) {
                init = "-INFINITY";
                acc  = "(v != v || v > acc) ? v : acc";
            } else if (node->type == UOP_MIN_REDUCE) {
                init = "INFINITY";
                acc  = "(v != v || v < acc) ? v : acc";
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
                fprintf(cf, "    /* %s (multi-dim) */\n", node->type == UOP_MEAN ? "SUM" : op_name);
                fprintf(cf, "    for (int64_t i = 0; i < %lld; i++) %s[i] = %s;\n", (long long)n, o,
                        init);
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
                fprintf(cf, "        %s[out_off] = %s;\n", o, acc);
                fprintf(cf, "    }\n");
                if (node->type == UOP_MEAN) {
                    fprintf(cf, "    for (int64_t i = 0; i < %lld; i++) %s[i] /= %lld.0f;\n",
                            (long long)n, o, (long long)count);
                }
                break;
            }
            if (node->type == UOP_SUM || node->type == UOP_MEAN) {
                fprintf(cf, "    /* %s */\n", op_name);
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
                aot_emit_reduce(cf, op_name, o, a, outer, dim, inner, init, acc);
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
            if (binary_expr) {
                emit_ok =
                    aot_emit_binary(cf, op_name, o, a, b, in0, in1, node->output, binary_expr);
                break;
            }
            if (unary_expr) {
                aot_emit_unary(cf, op_name, o, a, n, unary_expr);
                break;
            }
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
 * Run argv[0] without a shell, then delete `cleanup_path`; 0 on success, -1 on any failure.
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

    cml_ir_expand_channel_norms(ir);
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

typedef int (*AotFusedFn)(AotMemRef**, AotMemRef**);

typedef struct {
    AotFusedFn fn;
    AotMemRef desc[65];
    AotMemRef* in[65];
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
 * Create and return the on-disk kernel cache directory, or NULL when CACHELEVEL < 2 or it fails.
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
 * Load the kernel built from `source` from the disk cache; a miss compiles it if asked to.
 * @param graph (struct CMLGraph*)
 * @param opts (const AOTCompileOptions*)
 * @param key (uint64_t)
 * @param source (const char*)
 * @param source_len (size_t)
 * @param compile (bool)
 * @return (CMLAOTModel*)
 */
static CMLAOTModel* aot_compile_cached(struct CMLGraph* graph, const AOTCompileOptions* opts,
                                       uint64_t key, const char* source, size_t source_len,
                                       bool compile) {
    char dir[320], so_path[400], src_path[400];
    bool disk = aot_disk_dir(dir, sizeof(dir)) != NULL;
    if (disk) {
        snprintf(so_path, sizeof(so_path), "%s/%016llx.so", dir, (unsigned long long)key);
        snprintf(src_path, sizeof(src_path), "%s/%016llx.c", dir, (unsigned long long)key);
        if (aot_file_equals(src_path, source, source_len)) {
            CMLAOTModel* m = cml_aot_load(so_path);
            if (m)
                return m;
        }
    }
    if (!compile)
        return NULL;
    if (disk) {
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
    if (!cml_make_temp_dir(tmp_dir, sizeof(tmp_dir), "cml_fused"))
        return NULL;
    char path[576];
    snprintf(path, sizeof(path), "%s/kernel.so", tmp_dir);
    CMLAOTModel* model = cml_aot_compile(graph, path, opts) == 0 ? cml_aot_load(path) : NULL;
    remove(path);
    rmdir(tmp_dir);
    return model;
}

/**
 * Serialize all the fused emitter reads into a cache key; caller frees, NULL if out of memory.
 * @param node (struct IRNode*)
 * @param len_out (size_t*)
 * @return (char*)
 */
static char* aot_fused_key(struct IRNode* node, size_t* len_out) {
    FusedElementwiseParams* fp = node->params;
    int ns = fp->num_steps, ni = node->num_inputs;
    *len_out = (size_t)(4 + 3 * ni + 4 * ns) * sizeof(int);
    int* key = malloc(*len_out);
    if (!key)
        return NULL;
    int* w = key;
    *w++   = (int)node->output->dtype;
    *w++   = ni;
    *w++   = ns;
    *w++   = fp->konst != NULL;
    for (int k = 0; k < ni; k++) {
        int first = 0;
        while (node->inputs[first] != node->inputs[k])
            first++;
        *w++ = (int)node->inputs[k]->dtype;
        *w++ = first;
        *w++ = (int)aot_operand_class(node, k);
    }
    for (int s = 0; s < ns; s++) {
        *w++ = (int)fp->op[s];
        *w++ = fp->a[s];
        *w++ = fp->b[s];
        *w++ = fp->c[s];
    }
    return (char*)key;
}

/**
 * Take a reference to the cached model matching `desc`; caller holds g_aot_cache_lock.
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

#define AOT_REPAY_WORK_TYPED (UINT64_C(1) << 23)
#define AOT_REPAY_WORK_F32 (UINT64_C(1) << 28)
#define AOT_F32_KERNEL_MIN_ELEMS 1024

typedef enum { AOT_WORK_WAIT, AOT_WORK_PROBE, AOT_WORK_COMPILE } AotWork;

/**
 * Whether a compiled kernel can beat the interpreter on this fused node.
 * @param node const struct IRNode*
 * @return bool
 */
static bool aot_kernel_can_win(const struct IRNode* node) {
    const FusedElementwiseParams* fp = node->params;
    if (aot_fused_typed(node))
        return true;
    if (node->output->numel < AOT_F32_KERNEL_MIN_ELEMS)
        return false;
    for (int s = 0; s < fp->num_steps; s++)
        if (fp->op[s] == UOP_EXP || fp->op[s] == UOP_LOG || fp->op[s] == UOP_TANH ||
            fp->op[s] == UOP_SIN || fp->op[s] == UOP_POW)
            return false;
    return true;
}

/**
 * Charge one interpreted run to an expression; caller holds g_aot_cache_lock.
 * @param node const struct IRNode*
 * @param key uint64_t
 * @return AotWork - probe the disk on first sight, compile once the work would have repaid it
 */
static AotWork aot_charge_work(const struct IRNode* node, uint64_t key) {
    static struct {
        uint64_t key, work;
    } seen[1024 + 8];
    const FusedElementwiseParams* fp = node->params;
    uint64_t limit = aot_fused_typed(node) ? AOT_REPAY_WORK_TYPED : AOT_REPAY_WORK_F32;
    size_t at      = key % 1024;
    for (size_t s = at, base = at; s < base + 8; s++) {
        if (seen[s].key == key) {
            at = s;
            break;
        }
        if (seen[s].work < seen[at].work)
            at = s;
    }
    bool first = seen[at].key != key;
    seen[at].work =
        (first ? 0 : seen[at].work) + (uint64_t)node->output->numel * (uint64_t)fp->num_steps;
    seen[at].key = key;
    if (seen[at].work < limit)
        return first ? AOT_WORK_PROBE : AOT_WORK_WAIT;
    seen[at].key = seen[at].work = 0;
    return AOT_WORK_COMPILE;
}
#endif

/**
 * Find a fused node's kernel in memory or on disk, compiling it now or once its work repays that.
 * @param node struct IRNode*
 * @param now bool
 * @return CMLAOTModel*
 */
static CMLAOTModel* aot_fused_model(struct IRNode* node, bool now) {
#ifdef CML_HAS_LLVM_BACKEND
    if (!aot_fused_node_ok(node) || (!now && !aot_kernel_can_win(node)))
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
    AotWork work        = cached || now ? AOT_WORK_COMPILE : aot_charge_work(node, key);
    pthread_mutex_unlock(&g_aot_cache_lock);
    if (cached || work == AOT_WORK_WAIT) {
        free(desc);
        return cached;
    }

    struct IRNode copy     = *node;
    copy.next              = NULL;
    struct CMLGraph graph  = {.head = &copy, .tail = &copy, .node_count = 1};
    AOTCompileOptions opts = cml_aot_default_options();
    opts.runtime_operands  = true;
    char* source           = NULL;
    size_t source_len      = 0;
    FILE* mem              = open_memstream(&source, &source_len);
    bool emitted = mem && aot_emit_source(mem, &graph, &opts, opts.function_name, NULL, 0);
    if (mem)
        fclose(mem);
    CMLAOTModel* model =
        emitted
            ? aot_compile_cached(&graph, &opts,
                                 cml_fnv1a_bytes((uint64_t)CML_KERNEL_CPU_AOT, source, source_len),
                                 source, source_len, work == AOT_WORK_COMPILE)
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
    (void)node, (void)now;
    return NULL;
#endif
}

/**
 * Compile a fused elementwise node to a native kernel, reusing the memory and disk caches.
 * @param node struct IRNode*
 * @return CMLAOTModel*
 */
CMLAOTModel* cml_aot_compile_fused(struct IRNode* node) { return aot_fused_model(node, true); }

/**
 * Return the kernel to run a fused node with, or NULL while the interpreter is the better choice.
 * @param node struct IRNode*
 * @return CMLAOTModel*
 */
CMLAOTModel* cml_aot_select_fused(struct IRNode* node) { return aot_fused_model(node, false); }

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
        output->data      = cml_malloc(output->numel * cml_dtype_size(output->dtype));
        output->owns_data = true;
    }
    if (!output->data)
        return -1;
    AotFusedLaunch L;
    L.fn = (AotFusedFn)model->forward_fn;
    L.n  = 0;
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
        L.desc[L.n++] = aot_memref(in->data, (int64_t)in->numel);
    }
    FusedElementwiseParams* fp = node->params;
    for (int k = 0; k < node->num_inputs && fp->in_map; k++)
        if (fp->in_map[k])
            L.desc[L.n++] = aot_memref(fp->in_map[k], fp->in_map[k][0]);
    if (fp->konst)
        L.desc[L.n++] = aot_memref(fp->konst, fp->num_steps);
    for (int i = 0; i < L.n; i++)
        L.in[i] = &L.desc[i];
    L.out = aot_memref(output->data, (int64_t)output->numel);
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
 * Load a compiled AOT library and resolve its forward function and exported output shape.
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
 * Run a compiled model on the given tensors, allocating output data if needed; 0 or -1.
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

    int total            = num_inputs + num_outputs;
    AotMemRef* descs     = calloc((size_t)total, sizeof(AotMemRef));
    AotMemRef** in_ptrs  = calloc((size_t)(num_inputs > 0 ? num_inputs : 1), sizeof(AotMemRef*));
    AotMemRef** out_ptrs = calloc((size_t)(num_outputs > 0 ? num_outputs : 1), sizeof(AotMemRef*));
    Tensor** dense       = calloc((size_t)(num_inputs > 0 ? num_inputs : 1), sizeof(Tensor*));
    int rc               = descs && in_ptrs && out_ptrs && dense ? 0 : -1;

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
        descs[i] = aot_memref(t->data, (int64_t)t->numel);
        if (i < num_inputs)
            in_ptrs[i] = &descs[i];
        else
            out_ptrs[i - num_inputs] = &descs[i];
    }

    if (rc == 0) {
        typedef int (*ForwardFn)(AotMemRef**, AotMemRef**);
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
 * Write a C header declaring the generated forward function for a graph.
 * @param ir (CMLGraph_t)
 * @param header_path (const char*)
 * @param function_name (const char*) - NULL for cml_model_forward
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
        AotBufMap map = {0};
        aot_map_graph(&map, ir, NULL, 0, &num_inputs);
        free(map.items);
    }

    fprintf(f, "/* Auto-generated CML AOT model header */\n");
    fprintf(f, "#ifndef CML_AOT_MODEL_H\n");
    fprintf(f, "#define CML_AOT_MODEL_H\n\n");
    fprintf(f, "#include <stdint.h>\n\n");
    fprintf(f, "#ifdef __cplusplus\n");
    fprintf(f, "extern \"C\" {\n");
    fprintf(f, "#endif\n\n");

    fprintf(f, AOT_MEMREF_DECL, "CMLMemRef");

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
