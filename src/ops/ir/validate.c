#include "ops/ir/validate.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>
#include "alloc/cml_allocator.h"

/**
 * Default validation options: check shapes, dtypes, and cycles; skip dead-code.
 * @return (CMLValidateOpts)
 */
CMLValidateOpts cml_validate_default_opts(void) {
    CMLValidateOpts o;
    o.check_shapes = true;
    o.check_dtypes = true;
    o.check_cycles = true;
    o.check_dead   = false;
    o.max_diags    = 0;
    return o;
}

/**
 * Record a formatted diagnostic, always bumping the count but only writing into
 * `diags` while there is room (respecting max_diags).
 * @param diags (CMLValidateDiag*)
 * @param max_diags (int)
 * @param count (int*)
 * @param code (CMLValidateCode)
 * @param node_idx (int)
 * @param fmt (const char*)
 * @param ... variadic arguments
 * @return (void)
 */
static void push_diag(CMLValidateDiag* diags, int max_diags, int* count, CMLValidateCode code,
                      int node_idx, const char* fmt, ...) {
    (*count)++;
    if (!diags || max_diags <= 0 || (*count) > max_diags)
        return;
    CMLValidateDiag* d = &diags[(*count) - 1];
    d->code            = code;
    d->node_index      = node_idx;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->message, CML_VALIDATE_MSG_LEN, fmt, ap);
    va_end(ap);
}

/** Collect the graph's nodes into a flat array for indexed traversal (caller frees). */
static struct IRNode** collect_nodes(CMLGraph_t ir, int* out_count) {
    *out_count = 0;
    if (!ir || ir->node_count == 0)
        return NULL;
    struct IRNode** arr = cml_malloc((size_t)ir->node_count * sizeof(struct IRNode*));
    if (!arr)
        return NULL;
    int n              = 0;
    struct IRNode* cur = ir->head;
    while (cur && n < ir->node_count) {
        arr[n++] = cur;
        cur      = cur->next;
    }
    *out_count = n;
    return arr;
}

/**
 * Three-color DFS over the data dependency edges; records a diagnostic and
 * returns true if a back-edge (cycle) is found.
 * @param arr (struct IRNode**)
 * @param n (int)
 * @param color (uint8_t*)
 * @param idx (int)
 * @param diags (CMLValidateDiag*)
 * @param max_diags (int)
 * @param ndiags (int*)
 * @return (bool)
 */
static bool dfs_has_cycle(struct IRNode** arr, int n, uint8_t* color, int idx,
                          CMLValidateDiag* diags, int max_diags, int* ndiags) {
    if (color[idx] == 2)
        return false;
    if (color[idx] == 1) {
        push_diag(diags, max_diags, ndiags, CML_VALID_CYCLE, idx, "Cycle detected at node %d (%s)",
                  idx, uop_type_to_string(arr[idx]->type));
        return true;
    }
    color[idx]          = 1;
    struct IRNode* node = arr[idx];
    for (int s = 0; s < node->num_inputs; ++s) {
        struct IRNode* prod = cml_ir_producer(node, s);
        if (!prod)
            continue;
        int j = prod->scratch_idx;
        if (j >= 0 && j < n && arr[j] == prod &&
            dfs_has_cycle(arr, n, color, j, diags, max_diags, ndiags))
            return true;
    }
    color[idx] = 2;
    return false;
}

/**
 * Validate an IR graph (null/empty, node arity, cycles, dtype and shape checks
 * per opts), filling `diags` and returning the first error code encountered.
 * @param ir (CMLGraph_t)
 * @param opts (const CMLValidateOpts*)
 * @param diags (CMLValidateDiag*)
 * @param max_diag_count (int)
 * @param num_diags_out (int*)
 * @return (CMLValidateCode)
 */
CMLValidateCode cml_validate_graph(CMLGraph_t ir, const CMLValidateOpts* opts,
                                   CMLValidateDiag* diags, int max_diag_count, int* num_diags_out) {
    int ndiags            = 0;
    CMLValidateCode first = CML_VALID_OK;

#define RECORD(code, idx, ...)                                                                     \
    do {                                                                                           \
        push_diag(diags, max_diag_count, &ndiags, (code), (idx), __VA_ARGS__);                     \
        if (first == CML_VALID_OK)                                                                 \
            first = (code);                                                                        \
    } while (0)

    if (!ir) {
        RECORD(CML_VALID_NULL_GRAPH, -1, "IR graph pointer is NULL");
        goto done;
    }

    CMLValidateOpts def = cml_validate_default_opts();
    if (!opts)
        opts = &def;

    int num_nodes         = 0;
    struct IRNode** nodes = collect_nodes(ir, &num_nodes);

    if (num_nodes == 0) {
        RECORD(CML_VALID_EMPTY_GRAPH, -1, "IR graph is empty");
        cml_free(nodes);
        goto done;
    }

    for (int i = 0; i < num_nodes; ++i) {
        if (!nodes[i]) {
            RECORD(CML_VALID_NULL_NODE, i, "Node slot %d is NULL", i);
        }
    }
    if (first != CML_VALID_OK) {
        cml_free(nodes);
        goto done;
    }

    for (int i = 0; i < num_nodes; ++i) {
        struct IRNode* n = nodes[i];
        int exp          = uop_arity(n->type);
        if (exp >= 0 && n->num_inputs < exp) {
            RECORD(CML_VALID_MISSING_INPUT, i, "Node %d (%s): has %d inputs, expected %d", i,
                   uop_type_to_string(n->type), n->num_inputs, exp);
        }
        if (n->inputs) {
            for (int s = 0; s < n->num_inputs; ++s) {
                if (!n->inputs[s]) {
                    RECORD(CML_VALID_MISSING_INPUT, i, "Node %d (%s): input slot %d is NULL", i,
                           uop_type_to_string(n->type), s);
                }
            }
        }
    }

    if (opts->check_cycles) {
        for (int i = 0; i < num_nodes; ++i)
            nodes[i]->scratch_idx = i;
        uint8_t* color = cml_calloc((size_t)num_nodes, 1);
        if (color) {
            for (int i = 0; i < num_nodes; ++i)
                if (color[i] == 0 &&
                    dfs_has_cycle(nodes, num_nodes, color, i, diags, max_diag_count, &ndiags) &&
                    first == CML_VALID_OK)
                    first = CML_VALID_CYCLE;
            cml_free(color);
        }
    }

    if (opts->check_dtypes) {
        for (int i = 0; i < num_nodes; ++i) {
            struct IRNode* n = nodes[i];
            if (uop_kind(n->type) != CML_UOP_KIND_BINARY)
                continue;
            if (n->num_inputs < 2 || !n->inputs)
                continue;
            Tensor* a = n->inputs[0];
            Tensor* b = n->inputs[1];
            if (!a || !b || !n->output)
                continue;
            DType want = cml_promote_dtype(a->dtype, b->dtype);
            DType got  = n->output->dtype;
            if (got != want && got != DTYPE_BOOL) {
                RECORD(CML_VALID_DTYPE_MISMATCH, i,
                       "Node %d (%s): output dtype %d is neither bool nor promote(%d, %d) = %d", i,
                       uop_type_to_string(n->type), got, a->dtype, b->dtype, want);
            }
        }
    }

    if (opts->check_shapes) {
        for (int i = 0; i < num_nodes; ++i) {
            struct IRNode* n = nodes[i];
            if (n->is_executed && !n->output) {
                RECORD(CML_VALID_SHAPE_MISMATCH, i,
                       "Node %d (%s): executed but output tensor is NULL", i,
                       uop_type_to_string(n->type));
            }
        }
    }

    cml_free(nodes);

done:
    if (num_diags_out)
        *num_diags_out = ndiags;
    return first;
#undef RECORD
}

/**
 * Validate with default options, printing diagnostics and returning false on failure.
 * @param ir (CMLGraph_t)
 * @return (bool)
 */
bool cml_validate_graph_or_die(CMLGraph_t ir) {
    CMLValidateDiag diags[32];
    int ndiags         = 0;
    CMLValidateCode rc = cml_validate_graph(ir, NULL, diags, 32, &ndiags);
    if (rc != CML_VALID_OK) {
        cml_validate_print_diags(diags, ndiags < 32 ? ndiags : 32);
        LOG_ERROR("IR graph validation failed: %s", cml_validate_code_str(rc));
        return false;
    }
    return true;
}

/**
 * Print each diagnostic to stderr with its node index, code, and message.
 * @param diags (const CMLValidateDiag*)
 * @param num_diags (int)
 * @return (void)
 */
void cml_validate_print_diags(const CMLValidateDiag* diags, int num_diags) {
    for (int i = 0; i < num_diags; ++i) {
        const CMLValidateDiag* d = &diags[i];
        fprintf(stderr, "[validate] node=%d %s: %s\n", d->node_index,
                cml_validate_code_str(d->code), d->message);
    }
}

/**
 * Short string name for a validation result code.
 * @param code (CMLValidateCode)
 * @return (const char*)
 */
const char* cml_validate_code_str(CMLValidateCode code) {
    switch (code) {
    case CML_VALID_OK:
        return "OK";
    case CML_VALID_NULL_GRAPH:
        return "NULL_GRAPH";
    case CML_VALID_NULL_NODE:
        return "NULL_NODE";
    case CML_VALID_CYCLE:
        return "CYCLE";
    case CML_VALID_MISSING_INPUT:
        return "MISSING_INPUT";
    case CML_VALID_TOO_MANY_INPUTS:
        return "TOO_MANY_INPUTS";
    case CML_VALID_SHAPE_MISMATCH:
        return "SHAPE_MISMATCH";
    case CML_VALID_DTYPE_MISMATCH:
        return "DTYPE_MISMATCH";
    case CML_VALID_INVALID_AXIS:
        return "INVALID_AXIS";
    case CML_VALID_UNKNOWN_OP:
        return "UNKNOWN_OP";
    case CML_VALID_EMPTY_GRAPH:
        return "EMPTY_GRAPH";
    case CML_VALID_DEAD_OUTPUT:
        return "DEAD_OUTPUT";
    case CML_VALID_INTERNAL:
        return "INTERNAL";
    default:
        return "UNKNOWN";
    }
}
