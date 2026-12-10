#include "ops/ir/tc_opt.h"
#include "ops/ir/pattern_matcher.h"
#include "ops/ir/internal.h"
#include "ops/ir/gpu/wmma.h"
#include "ops/ir/gpu/amx.h"
#include "ops/ir/gpu/xmx.h"
#include "core/logging.h"
#include "core/cml_flags.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

static CMLTCConfig g_tc_config = {
    .min_m         = CML_TC_DEFAULT_MIN_DIM,
    .min_n         = CML_TC_DEFAULT_MIN_DIM,
    .min_k         = CML_TC_DEFAULT_MIN_DIM,
    .tile_m        = 16,
    .tile_n        = 16,
    .tile_k        = 16,
    .allow_padding = true,
    .prefer_fp16   = false,
};

/**
 * Install the global tensor-core eligibility/tiling configuration.
 * @param config (CMLTCConfig*)
 * @return (void)
 */
void cml_tc_set_config(CMLTCConfig* config) {
    if (!config)
        return;
    g_tc_config = *config;
}

/**
 * Return the current global tensor-core configuration.
 * @return (CMLTCConfig)
 */
CMLTCConfig cml_tc_get_config(void) { return g_tc_config; }

/**
 * True when tensor cores are enabled and at least one backend (WMMA/AMX/XMX) is present.
 * @return (bool)
 */
bool cml_tc_available(void) {
    if (!cml_flag_enabled(CML_FLAG_TC))
        return false;
    return cml_wmma_available() || cml_amx_available() || cml_xmx_available();
}

typedef enum {
    TC_HW_NONE,
    TC_HW_WMMA,
    TC_HW_AMX,
    TC_HW_XMX,
} CMLTCHardware;

/**
 * Pick the tensor-core backend, honouring the TC_SELECT override before auto-detection.
 * @return (CMLTCHardware)
 */
static CMLTCHardware tc_detect_hardware(void) {
    int sel = cml_flag(CML_FLAG_TC_SELECT);
    if (sel >= TC_HW_NONE && sel <= TC_HW_XMX)
        return (CMLTCHardware)sel;
    if (cml_wmma_available())
        return TC_HW_WMMA;
    if (cml_amx_available())
        return TC_HW_AMX;
    if (cml_xmx_available())
        return TC_HW_XMX;
    return TC_HW_NONE;
}

/**
 * Report the native M/N/K tile dimensions for the given tensor-core hardware.
 * @param hw (CMLTCHardware)
 * @param tile_m (int*)
 * @param tile_n (int*)
 * @param tile_k (int*)
 * @return (void)
 */
static void tc_get_tile_size(CMLTCHardware hw, int* tile_m, int* tile_n, int* tile_k) {
    switch (hw) {
    case TC_HW_WMMA:
        *tile_m = 16;
        *tile_n = 16;
        *tile_k = 16;
        break;
    case TC_HW_AMX:
        *tile_m = 32;
        *tile_n = 32;
        *tile_k = 32;
        break;
    case TC_HW_XMX:
        *tile_m = 8;
        *tile_n = 16;
        *tile_k = 8;
        break;
    default:
        *tile_m = 16;
        *tile_n = 16;
        *tile_k = 16;
        break;
    }
}

/**
 * Round `val` up to the next multiple of `multiple`.
 * @param val (int)
 * @param multiple (int)
 * @return (int)
 */
static int round_up(int val, int multiple) { return ((val + multiple - 1) / multiple) * multiple; }

/**
 * Check M/N/K against the minimums and 16-alignment (or padding) required for tensor cores.
 * @param m (int)
 * @param n (int)
 * @param k (int)
 * @param cfg (const CMLTCConfig*)
 * @return (bool)
 */
static bool dims_tc_compatible(int m, int n, int k, const CMLTCConfig* cfg) {
    if (m < cfg->min_m || n < cfg->min_n || k < cfg->min_k)
        return false;
    if (m % cfg->tile_m == 0 && n % cfg->tile_n == 0 && k % cfg->tile_k == 0)
        return true;
    return cfg->allow_padding;
}

/**
 * Derive the M/N/K dimensions of a matmul node from its two input shapes (0 if unavailable).
 * @param node (struct IRNode*)
 * @param m (int*)
 * @param n (int*)
 * @param k (int*)
 * @return (void)
 */
static void extract_matmul_dims(struct IRNode* node, int* m, int* n, int* k) {
    *m = 0;
    *n = 0;
    *k = 0;
    if (!node || node->num_inputs < 2)
        return;
    if (!node->input_shapes || !node->input_ndims)
        return;

    int ndim_a = node->input_ndims[0];
    int ndim_b = node->input_ndims[1];
    if (ndim_a < 2 || ndim_b < 2)
        return;

    int* shape_a = node->input_shapes[0];
    int* shape_b = node->input_shapes[1];
    if (!shape_a || !shape_b)
        return;

    *m = shape_a[ndim_a - 2];
    *k = shape_a[ndim_a - 1];
    *n = shape_b[ndim_b - 1];
}

/**
 * Build a single-input rewrite node of @p type reading @p src (NULL for a graph input).
 * @param ir (CMLGraph_t)
 * @param type (UOpType)
 * @param src (struct IRNode*)
 * @param shape (int*)
 * @param ndim (int)
 * @return (struct IRNode*)
 */
static struct IRNode* create_unary_node(CMLGraph_t ir, UOpType type, struct IRNode* src, int* shape,
                                        int ndim) {
    struct IRNode* node = cml_calloc(1, sizeof(struct IRNode));
    if (!node)
        return NULL;

    node->type        = type;
    node->num_inputs  = 1;
    node->input_nodes = cml_malloc(sizeof(struct IRNode*));
    if (!node->input_nodes) {
        cml_free(node);
        return NULL;
    }
    node->input_nodes[0] = src;
    node->id             = cml_ir_next_node_id(ir);
    node->output_ndim    = ndim;
    node->output_shape   = shape;
    return node;
}

/** Build a fused tensor-core matmul node; no params, since MATMUL params mean a fused epilogue. */
static struct IRNode* create_wmma_node(CMLGraph_t ir, struct IRNode* a, struct IRNode* b, int m,
                                       int n, int k, int* output_shape, int output_ndim) {
    struct IRNode* wmma = cml_calloc(1, sizeof(struct IRNode));
    if (!wmma)
        return NULL;

    wmma->type        = UOP_MATMUL;
    wmma->is_fused    = true;
    wmma->fusion_type = FUSION_FMA;
    wmma->num_inputs  = 2;
    wmma->input_nodes = cml_malloc(2 * sizeof(struct IRNode*));
    if (!wmma->input_nodes) {
        cml_free(wmma);
        return NULL;
    }
    wmma->input_nodes[0] = a;
    wmma->input_nodes[1] = b;
    wmma->id             = cml_ir_next_node_id(ir);
    wmma->output_ndim    = output_ndim;
    wmma->output_shape   = tensor_shape_copy(output_shape, output_ndim);
    (void)m;
    (void)n;
    (void)k;

    return wmma;
}

/**
 * Replace a plain MATMUL with a padded WMMA node (plus pad/shrink nodes when the dims
 * are not 16-aligned), rewiring downstream refs. Returns 1 if rewritten, 0 otherwise.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int rewrite_matmul_to_wmma(CMLGraph_t ir, struct IRNode* node) {
    int m, n, k;
    extract_matmul_dims(node, &m, &n, &k);
    if (m == 0 || n == 0 || k == 0)
        return 0;

    if (!dims_tc_compatible(m, n, k, &g_tc_config))
        return 0;

    int pm         = round_up(m, g_tc_config.tile_m);
    int pn         = round_up(n, g_tc_config.tile_n);
    int pk         = round_up(k, g_tc_config.tile_k);
    bool needs_pad = (pm != m || pn != n || pk != k);

    if (needs_pad && !g_tc_config.allow_padding)
        return 0;

    struct IRNode* final_a = cml_ir_producer(node, 0);
    struct IRNode* final_b = cml_ir_producer(node, 1);

    if (needs_pad && node->input_shapes && node->input_ndims) {
        int ndim_a = node->input_ndims[0];
        int ndim_b = node->input_ndims[1];

        if (pm != m || pk != k) {
            int* padded_a = cml_malloc((size_t)ndim_a * sizeof(int));
            if (padded_a) {
                memcpy(padded_a, node->input_shapes[0], (size_t)ndim_a * sizeof(int));
                padded_a[ndim_a - 2] = pm;
                padded_a[ndim_a - 1] = pk;
                struct IRNode* pad_a = create_unary_node(ir, UOP_PAD, final_a, padded_a, ndim_a);
                if (pad_a) {
                    cml_ir_insert_before(ir, pad_a, node);
                    final_a = pad_a;
                } else {
                    cml_free(padded_a);
                }
            }
        }

        if (pk != k || pn != n) {
            int* padded_b = cml_malloc((size_t)ndim_b * sizeof(int));
            if (padded_b) {
                memcpy(padded_b, node->input_shapes[1], (size_t)ndim_b * sizeof(int));
                padded_b[ndim_b - 2] = pk;
                padded_b[ndim_b - 1] = pn;
                struct IRNode* pad_b = create_unary_node(ir, UOP_PAD, final_b, padded_b, ndim_b);
                if (pad_b) {
                    cml_ir_insert_before(ir, pad_b, node);
                    final_b = pad_b;
                } else {
                    cml_free(padded_b);
                }
            }
        }
    }

    int out_ndim   = node->output_ndim > 0 ? node->output_ndim : 2;
    int* out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return 0;

    if (node->output_shape && node->output_ndim > 0) {
        memcpy(out_shape, node->output_shape, (size_t)out_ndim * sizeof(int));
        out_shape[out_ndim - 2] = pm;
        out_shape[out_ndim - 1] = pn;
    } else {
        out_shape[0] = pm;
        out_shape[1] = pn;
    }

    struct IRNode* wmma = create_wmma_node(ir, final_a, final_b, pm, pn, pk, out_shape, out_ndim);
    cml_free(out_shape);
    if (!wmma)
        return 0;

    cml_ir_insert_before(ir, wmma, node);

    struct IRNode* successor = wmma;
    if (needs_pad && node->output_shape) {
        int* slice_shape = tensor_shape_copy(node->output_shape, out_ndim);
        successor =
            slice_shape ? create_unary_node(ir, UOP_SHRINK, wmma, slice_shape, out_ndim) : NULL;
        if (successor)
            cml_ir_insert_before(ir, successor, node);
        else
            cml_free(slice_shape);
    }
    cml_ir_replace_refs(ir, node, successor);

    cml_ir_unlink_node(ir, node);
    cml_ir_destroy_node(ir, node);

    LOG_DEBUG("TC opt: rewrote MATMUL [%d,%d,%d] -> WMMA [%d,%d,%d]", m, n, k, pm, pn, pk);
    return 1;
}

/**
 * Recognize the SUM(MUL(EXPAND a, EXPAND b)) decomposition of a matmul and return its
 * two source operands via out_a/out_b.
 * @param reduce_node (struct IRNode*)
 * @param out_a (struct IRNode**)
 * @param out_b (struct IRNode**)
 * @return (bool)
 */
static bool is_fused_matmul_pattern(struct IRNode* reduce_node, struct IRNode** out_a,
                                    struct IRNode** out_b) {
    if (!reduce_node || reduce_node->type != UOP_SUM || reduce_node->num_inputs != 1)
        return false;

    struct IRNode* mul = cml_ir_producer(reduce_node, 0);
    if (!mul || mul->type != UOP_MUL || mul->num_inputs != 2)
        return false;

    struct IRNode* expand_a = cml_ir_producer(mul, 0);
    struct IRNode* expand_b = cml_ir_producer(mul, 1);

    if (!expand_a || expand_a->type != UOP_EXPAND || expand_a->num_inputs != 1)
        return false;
    if (!expand_b || expand_b->type != UOP_EXPAND || expand_b->num_inputs != 1)
        return false;

    *out_a = cml_ir_producer(expand_a, 0);
    *out_b = cml_ir_producer(expand_b, 0);

    if (!*out_a || !*out_b)
        return false;

    if (!(*out_a)->output_shape || !(*out_b)->output_shape)
        return false;
    if ((*out_a)->output_ndim < 2 || (*out_b)->output_ndim < 2)
        return false;

    return true;
}

/**
 * Replace a recognized SUM(MUL(EXPAND,EXPAND)) matmul decomposition with a WMMA node.
 * @param ir (CMLGraph_t)
 * @param reduce_node (struct IRNode*)
 * @param src_a (struct IRNode*)
 * @param src_b (struct IRNode*)
 * @return (int)
 */
static int rewrite_fused_matmul(CMLGraph_t ir, struct IRNode* reduce_node, struct IRNode* src_a,
                                struct IRNode* src_b) {
    int ndim_a = src_a->output_ndim;
    int ndim_b = src_b->output_ndim;
    int m      = src_a->output_shape[ndim_a - 2];
    int k      = src_a->output_shape[ndim_a - 1];
    int n      = src_b->output_shape[ndim_b - 1];

    if (!dims_tc_compatible(m, n, k, &g_tc_config))
        return 0;

    int pm = round_up(m, g_tc_config.tile_m);
    int pn = round_up(n, g_tc_config.tile_n);
    int pk = round_up(k, g_tc_config.tile_k);

    int out_ndim   = reduce_node->output_ndim > 0 ? reduce_node->output_ndim : 2;
    int* out_shape = cml_malloc((size_t)out_ndim * sizeof(int));
    if (!out_shape)
        return 0;

    if (reduce_node->output_shape && reduce_node->output_ndim > 0)
        memcpy(out_shape, reduce_node->output_shape, (size_t)out_ndim * sizeof(int));
    else {
        out_shape[0] = pm;
        out_shape[1] = pn;
    }

    struct IRNode* wmma = create_wmma_node(ir, src_a, src_b, pm, pn, pk, out_shape, out_ndim);
    cml_free(out_shape);
    if (!wmma)
        return 0;

    cml_ir_insert_before(ir, wmma, reduce_node);

    cml_ir_replace_refs(ir, reduce_node, wmma);
    if (reduce_node->output) {
        reduce_node->output->ir_node    = wmma;
        reduce_node->output->ir_context = ir;
    }

    LOG_DEBUG("TC opt: rewrote SUM(MUL(EXPAND,EXPAND)) -> WMMA [%d,%d,%d]", m, n, k);
    return 1;
}

/**
 * Rewrite eligible matmuls (direct and decomposed) in the graph onto tensor cores,
 * applying the TC_OPT aggressiveness level. Returns the number of matmuls rewritten.
 * @param graph (CMLGraph_t)
 * @return (int)
 */
int cml_tc_optimize(CMLGraph_t graph) {
    if (!graph || !graph->head)
        return 0;
    if (!cml_tc_available())
        return 0;

    int tc_opt = cml_flag(CML_FLAG_TC_OPT);
    if (tc_opt >= 1) {
        g_tc_config.allow_padding = true;
        if (tc_opt >= 2) {
            g_tc_config.prefer_fp16 = true;
            g_tc_config.min_m       = CML_TC_DEFAULT_MIN_DIM / 2;
            g_tc_config.min_n       = CML_TC_DEFAULT_MIN_DIM / 2;
            g_tc_config.min_k       = CML_TC_DEFAULT_MIN_DIM / 2;
        }
    }

    CMLTCHardware hw = tc_detect_hardware();
    tc_get_tile_size(hw, &g_tc_config.tile_m, &g_tc_config.tile_n, &g_tc_config.tile_k);

    int rewrites        = 0;
    struct IRNode* node = graph->head;

    while (node) {
        struct IRNode* next = node->next;

        if (node->type == UOP_MATMUL && !node->is_fused) {
            rewrites += rewrite_matmul_to_wmma(graph, node);
        } else if (node->type == UOP_SUM) {
            struct IRNode* a = NULL;
            struct IRNode* b = NULL;
            if (is_fused_matmul_pattern(node, &a, &b))
                rewrites += rewrite_fused_matmul(graph, node, a, b);
        }

        node = next;
    }

    if (rewrites > 0)
        LOG_INFO("TC optimization: %d matmul(s) rewritten to use tensor cores", rewrites);

    return rewrites;
}
