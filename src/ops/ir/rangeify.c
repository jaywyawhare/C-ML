#include "ops/ir/rangeify.h"
#include "ops/ir/index_map.h"
#include "ops/ir/internal.h"
#include "ops/ir/schedule.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

#define RG_MAXDIM 8

/**
 * Allocate an empty range program (linked list of RANGE/INDEX nodes).
 * @return (RangeProgram*)
 */
RangeProgram* range_program_create(void) {
    RangeProgram* prog = cml_calloc(1, sizeof(RangeProgram));
    if (!prog)
        return NULL;
    prog->next_id = 0;
    return prog;
}

/**
 * Free a range program and all its nodes.
 * @param prog (RangeProgram*)
 * @return (void)
 */
void range_program_free(RangeProgram* prog) {
    if (!prog)
        return;
    RangeNode* cur = prog->head;
    while (cur) {
        RangeNode* next = cur->next;
        cml_free(cur);
        cur = next;
    }
    cml_free(prog);
}

/**
 * Allocate a node of the given type, assign its id, and append it to the list.
 * @param prog (RangeProgram*)
 * @param type (RangeUOpType)
 * @return (RangeNode*)
 */
static RangeNode* alloc_node(RangeProgram* prog, RangeUOpType type) {
    RangeNode* node = cml_calloc(1, sizeof(RangeNode));
    if (!node)
        return NULL;
    node->type = type;
    node->id   = prog->next_id++;
    node->next = NULL;
    if (!prog->head) {
        prog->head = node;
        prog->tail = node;
    } else {
        prog->tail->next = node;
        prog->tail       = node;
    }
    prog->num_nodes++;
    return node;
}

/**
 * Add a RANGE loop node over [start, end) with the given step and dim; returns its id.
 * @param prog (RangeProgram*)
 * @param start (int)
 * @param end (int)
 * @param step (int)
 * @param dim (int)
 * @return (int)
 */
int range_program_add_range(RangeProgram* prog, int start, int end, int step, int dim) {
    if (!prog || end <= start || step <= 0)
        return -1;
    RangeNode* node = alloc_node(prog, UOP_RANGE);
    if (!node)
        return -1;
    node->range.start = start;
    node->range.end   = end;
    node->range.step  = step;
    node->range.dim   = dim;
    return node->id;
}

/**
 * Add an INDEX node combining range ids with their strides into a flat offset.
 * @param prog (RangeProgram*)
 * @param range_ids (int*)
 * @param strides (size_t*)
 * @param num_ranges (int)
 * @return (int)
 */
int range_program_add_index(RangeProgram* prog, int* range_ids, size_t* strides, int num_ranges) {
    if (!prog || !range_ids || !strides || num_ranges <= 0 || num_ranges > 8)
        return -1;
    RangeNode* node = alloc_node(prog, UOP_INDEX);
    if (!node)
        return -1;
    node->index.num_ranges = num_ranges;
    memcpy(node->index.range_ids, range_ids, (size_t)num_ranges * sizeof(int));
    memcpy(node->index.strides, strides, (size_t)num_ranges * sizeof(size_t));
    return node->id;
}

/**
 * Print each RANGE/INDEX node for debugging.
 * @param prog (const RangeProgram*)
 * @return (void)
 */
void range_program_print(const RangeProgram* prog) {
    if (!prog) {
        printf("RangeProgram: (null)\n");
        return;
    }
    printf("RangeProgram (%d nodes)\n", prog->num_nodes);
    for (RangeNode* n = prog->head; n; n = n->next) {
        if (n->type == UOP_RANGE) {
            printf("  [%d] RANGE  dim=%d start=%d end=%d step=%d\n", n->id, n->range.dim,
                   n->range.start, n->range.end, n->range.step);
        } else {
            printf("  [%d] INDEX  ranges=[", n->id);
            for (int i = 0; i < n->index.num_ranges; i++) {
                if (i > 0)
                    printf(", ");
                printf("r%d*%zu", n->index.range_ids[i], n->index.strides[i]);
            }
            printf("]\n");
        }
    }
}

/**
 * Compute contiguous (row-major) strides for a shape (caller frees).
 * @param shape (const int*)
 * @param ndim (int)
 * @return (size_t*)
 */
static size_t* compute_strides_for_shape(const int* shape, int ndim) {
    if (!shape || ndim <= 0)
        return NULL;
    size_t* strides = cml_malloc((size_t)ndim * sizeof(size_t));
    if (!strides)
        return NULL;
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
        strides[i] = strides[i + 1] * (size_t)shape[i + 1];
    return strides;
}

/**
 * Build a range program for one node: a RANGE per output dimension, the output
 * INDEX, and a broadcast-aware INDEX per input (stride 0 on broadcast axes).
 * @param node (struct IRNode*)
 * @return (RangeProgram*)
 */
static RangeProgram* rangeify_node(struct IRNode* node) {
    if (!node || !node->output_shape || node->output_ndim <= 0)
        return NULL;

    int ndim   = node->output_ndim;
    int* shape = node->output_shape;

    RangeProgram* prog = range_program_create();
    if (!prog)
        return NULL;

    int range_ids[8];
    if (ndim > 8) {
        range_program_free(prog);
        return NULL;
    }

    for (int d = 0; d < ndim; d++) {
        int rid = range_program_add_range(prog, 0, shape[d], 1, d);
        if (rid < 0) {
            range_program_free(prog);
            return NULL;
        }
        range_ids[d] = rid;
    }

    size_t* out_strides = compute_strides_for_shape(shape, ndim);
    if (!out_strides) {
        range_program_free(prog);
        return NULL;
    }
    range_program_add_index(prog, range_ids, out_strides, ndim);

    for (int i = 0; i < node->num_inputs; i++) {
        Tensor* inp = (node->inputs) ? node->inputs[i] : NULL;
        if (!inp || !inp->shape || inp->ndim <= 0)
            continue;

        size_t* inp_strides = compute_strides_for_shape(inp->shape, inp->ndim);
        if (!inp_strides)
            continue;

        int inp_ndim = inp->ndim;
        if (inp_ndim > 8)
            inp_ndim = 8;

        int offset = ndim - inp_ndim;
        if (offset < 0)
            offset = 0;

        int inp_range_ids[8];
        size_t inp_effective_strides[8];
        int count = 0;

        for (int d = 0; d < inp_ndim && count < 8; d++) {
            int out_d = d + offset;
            if (out_d >= ndim)
                break;
            if (inp->shape[d] == 1 && shape[out_d] > 1) {
                inp_range_ids[count]         = range_ids[out_d];
                inp_effective_strides[count] = 0;
            } else {
                inp_range_ids[count]         = range_ids[out_d];
                inp_effective_strides[count] = inp_strides[d];
            }
            count++;
        }

        if (count > 0)
            range_program_add_index(prog, inp_range_ids, inp_effective_strides, count);
        cml_free(inp_strides);
    }

    cml_free(out_strides);
    return prog;
}

/**
 * Add an INDEX node carrying signed strides and a base offset (for movement).
 * @param prog (RangeProgram*)
 * @param range_ids (const int*)
 * @param sstrides (const int64_t*)
 * @param offset (int64_t)
 * @param num_ranges (int)
 * @return (int)
 */
static int range_program_add_index_signed(RangeProgram* prog, const int* range_ids,
                                          const int64_t* sstrides, int64_t offset, int num_ranges) {
    if (!prog || !range_ids || !sstrides || num_ranges <= 0 || num_ranges > RG_MAXDIM)
        return -1;
    RangeNode* node = alloc_node(prog, UOP_INDEX);
    if (!node)
        return -1;
    node->index.num_ranges = num_ranges;
    node->index.offset     = offset;
    for (int i = 0; i < num_ranges; i++) {
        node->index.range_ids[i] = range_ids[i];
        node->index.sstrides[i]  = sstrides[i];
        node->index.strides[i]   = 0;
    }
    return node->id;
}

/**
 * Contiguous (row-major) strides of a shape into out (caller-sized, RG_MAXDIM).
 * @param shape (const int*)
 * @param ndim (int)
 * @param out (int64_t*)
 * @return (void)
 */
static void contig_strides64(const int* shape, int ndim, int64_t* out) {
    int64_t s = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        out[i] = s;
        s *= (int64_t)shape[i];
    }
}

/**
 * Whether an int shape equals another of the same rank.
 * @param a (const int*)
 * @param b (const int*)
 * @param ndim (int)
 * @return (int)
 */
static int shape_eq(const int* a, const int* b, int ndim) {
    for (int d = 0; d < ndim; d++)
        if (a[d] != b[d])
            return 0;
    return 1;
}

/**
 * Compose one well-formed movement op onto the strided view (iv, io) of its input, writing the
 * view (ov, oo) of its output; returns 0 when the op is malformed or not expressible as strides.
 * @param op (struct IRNode*)
 * @param iv (const int64_t*)
 * @param io (int64_t)
 * @param ov (int64_t*)
 * @param oo (int64_t*)
 * @return (int)
 */
static int movement_view_step(struct IRNode* op, const int64_t* iv, int64_t io, int64_t* ov,
                              int64_t* oo) {
    Tensor* in = op && op->inputs && op->num_inputs >= 1 ? op->inputs[0] : NULL;
    if (!in || !in->shape || !op->output_shape)
        return 0;
    int ond       = op->output_ndim;
    int ind       = in->ndim;
    const int* os = op->output_shape;
    const int* is = in->shape;
    if (ond <= 0 || ond > RG_MAXDIM || ind <= 0 || ind > RG_MAXDIM)
        return 0;
    *oo = io;

    switch (op->type) {
    case UOP_RESHAPE: {
        int64_t in_numel = 1, out_numel = 1;
        for (int d = ind - 1; d >= 0; d--) {
            if (is[d] != 1 && iv[d] != in_numel)
                return 0;
            in_numel *= is[d];
        }
        for (int d = 0; d < ond; d++)
            out_numel *= os[d];
        if (in_numel != out_numel)
            return 0;
        contig_strides64(os, ond, ov);
        return 1;
    }
    case UOP_EXPAND: {
        int off = ond - ind;
        if (off < 0)
            return 0;
        for (int d = 0; d < ond; d++) {
            int id = d - off;
            if (id >= 0 && is[id] != 1 && is[id] != os[d])
                return 0;
            ov[d] = (id < 0 || (is[id] == 1 && os[d] > 1)) ? 0 : iv[id];
        }
        return 1;
    }
    case UOP_PERMUTE: {
        PermuteParams* p = (PermuteParams*)op->params;
        if (!p || !p->perm || p->num_dims != ond || ind != ond)
            return 0;
        int seen[RG_MAXDIM] = {0};
        for (int d = 0; d < ond; d++) {
            int src = p->perm[d];
            if (src < 0 || src >= ind || seen[src]++ || os[d] != is[src])
                return 0;
            ov[d] = iv[src];
        }
        return 1;
    }
    case UOP_FLIP: {
        FlipParams* p = (FlipParams*)op->params;
        if (!p || ind != ond || p->dim < 0 || p->dim >= ond || !shape_eq(os, is, ond))
            return 0;
        for (int d = 0; d < ond; d++)
            ov[d] = iv[d];
        ov[p->dim] = -iv[p->dim];
        *oo += (int64_t)(is[p->dim] - 1) * iv[p->dim];
        return 1;
    }
    case UOP_SHRINK: {
        ShrinkParams* p = (ShrinkParams*)op->params;
        if (!p || !p->starts || p->num_dims != ond || ind != ond)
            return 0;
        for (int d = 0; d < ond; d++) {
            if (p->starts[d] < 0 || (int64_t)p->starts[d] + os[d] > is[d])
                return 0;
            ov[d] = iv[d];
            *oo += (int64_t)p->starts[d] * iv[d];
        }
        return 1;
    }
    default:
        return 0;
    }
}

/**
 * Compute a movement node's input strides/offset over the output ranges, for a
 * contiguous base input. Returns 1 if the op is covered, 0 otherwise.
 * @param node (struct IRNode*)
 * @param sstrides (int64_t*)
 * @param offset (int64_t*)
 * @return (int)
 */
static int rangeify_movement_strides(struct IRNode* node, int64_t* sstrides, int64_t* offset) {
    Tensor* in = node->inputs ? node->inputs[0] : NULL;
    if (!in || !in->shape || in->ndim <= 0 || in->ndim > RG_MAXDIM)
        return 0;
    int64_t ics[RG_MAXDIM];
    contig_strides64(in->shape, in->ndim, ics);
    return movement_view_step(node, ics, 0, sstrides, offset);
}

/**
 * Walk a range program, gathering in[input-index] into out[output-index] over
 * the Cartesian product of its RANGE extents.
 * @param prog (const RangeProgram*)
 * @param in (const float*)
 * @param out (float*)
 * @return (int)
 */
static int range_program_execute_gather(const RangeProgram* prog, const float* in, float* out) {
    int extents[RG_MAXDIM];
    int nr                   = 0;
    const IndexInfo* out_idx = NULL;
    const IndexInfo* in_idx  = NULL;
    for (RangeNode* n = prog->head; n; n = n->next) {
        if (n->type == UOP_RANGE) {
            if (nr >= RG_MAXDIM)
                return 0;
            extents[nr++] = n->range.end - n->range.start;
        } else if (!out_idx) {
            out_idx = &n->index;
        } else {
            in_idx = &n->index;
        }
    }
    if (!out_idx || !in_idx || nr == 0)
        return 0;

    int coord[RG_MAXDIM] = {0};
    int64_t total        = 1;
    for (int d = 0; d < nr; d++)
        total *= extents[d];

    for (int64_t it = 0; it < total; it++) {
        int64_t out_flat = 0, in_flat = in_idx->offset;
        for (int d = 0; d < nr; d++) {
            out_flat += (int64_t)coord[d] * (int64_t)out_idx->strides[d];
            in_flat += (int64_t)coord[d] * in_idx->sstrides[d];
        }
        out[out_flat] = in[in_flat];
        for (int d = nr - 1; d >= 0; d--) {
            if (++coord[d] < extents[d])
                break;
            coord[d] = 0;
        }
    }
    return 1;
}

/**
 * Execute a constant PAD via a guarded RANGE loop; returns 1 if handled.
 * @param node (struct IRNode*)
 * @return (int)
 */
static int rangeify_exec_pad(struct IRNode* node) {
    PadParams* p = (PadParams*)node->params;
    Tensor* in   = node->inputs[0];
    Tensor* out  = node->output;
    int ond      = node->output_ndim;
    if (!p || !p->pad_widths || p->mode != PAD_CONSTANT || p->num_dims != ond || in->ndim != ond ||
        ond > RG_MAXDIM)
        return 0;

    int64_t ics[RG_MAXDIM];
    contig_strides64(in->shape, in->ndim, ics);
    int before[RG_MAXDIM];
    for (int d = 0; d < ond; d++)
        before[d] = p->pad_widths[2 * d];

    const float* ind     = (const float*)in->data;
    float* outd          = (float*)out->data;
    int coord[RG_MAXDIM] = {0};
    int64_t total        = 1;
    for (int d = 0; d < ond; d++)
        total *= node->output_shape[d];

    for (int64_t it = 0; it < total; it++) {
        int valid       = 1;
        int64_t in_flat = 0;
        for (int d = 0; d < ond; d++) {
            int ic = coord[d] - before[d];
            if (ic < 0 || ic >= in->shape[d]) {
                valid = 0;
                break;
            }
            in_flat += (int64_t)ic * ics[d];
        }
        outd[it] = valid ? ind[in_flat] : p->value;
        for (int d = ond - 1; d >= 0; d--) {
            if (++coord[d] < node->output_shape[d])
                break;
            coord[d] = 0;
        }
    }
    return 1;
}

/**
 * Execute a movement node via a RANGE-indexed loop over the output, gathering
 * from a contiguous float32 input. Returns 1 if handled, 0 otherwise.
 * @param node (struct IRNode*)
 * @return (int)
 */
int cml_rangeify_exec_movement(struct IRNode* node) {
    if (!node || !node->output_shape || node->output_ndim <= 0 || node->num_inputs != 1)
        return 0;
    Tensor* in  = node->inputs ? node->inputs[0] : NULL;
    Tensor* out = node->output;
    if (!in || !out || in->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return 0;
    if (!in->data || !in->is_contiguous || in->storage_offset != 0 || !out->data)
        return 0;

    if (node->type == UOP_PAD)
        return rangeify_exec_pad(node);

    int64_t sstrides[RG_MAXDIM], offset = 0;
    if (!rangeify_movement_strides(node, sstrides, &offset))
        return 0;

    int ond          = node->output_ndim;
    int64_t in_numel = 1, lo = offset, hi = offset;
    for (int d = 0; d < in->ndim; d++)
        in_numel *= in->shape[d];
    for (int d = 0; d < ond; d++) {
        if (node->output_shape[d] <= 0)
            return 0;
        int64_t span = (int64_t)(node->output_shape[d] - 1) * sstrides[d];
        if (span < 0)
            lo += span;
        else
            hi += span;
    }
    if (lo < 0 || hi >= in_numel)
        return 0;
    RangeProgram* prog = range_program_create();
    if (!prog)
        return 0;
    int range_ids[RG_MAXDIM];
    for (int d = 0; d < ond; d++) {
        range_ids[d] = range_program_add_range(prog, 0, node->output_shape[d], 1, d);
        if (range_ids[d] < 0) {
            range_program_free(prog);
            return 0;
        }
    }
    int64_t ocs[RG_MAXDIM];
    contig_strides64(node->output_shape, ond, ocs);
    size_t ocs_u[RG_MAXDIM];
    for (int d = 0; d < ond; d++)
        ocs_u[d] = (size_t)ocs[d];
    range_program_add_index(prog, range_ids, ocs_u, ond);
    range_program_add_index_signed(prog, range_ids, sstrides, offset, ond);

    int ok = range_program_execute_gather(prog, (const float*)in->data, (float*)out->data);
    range_program_free(prog);
    return ok;
}

#define RG_MAXSEG 16

typedef struct {
    int64_t v[RG_MAXDIM];
    int64_t o;
    const int* shape;
    int ndim;
} RgSegment;

/**
 * Whether a reshape node's ranks fit and its input and output hold the same element count.
 * @param op (struct IRNode*)
 * @return (int)
 */
static int reshape_sizes_match(struct IRNode* op) {
    Tensor* in = op->inputs[0];
    if (op->type != UOP_RESHAPE || op->output_ndim <= 0 || op->output_ndim > RG_MAXDIM ||
        in->ndim <= 0 || in->ndim > RG_MAXDIM)
        return 0;
    int64_t in_numel = 1, out_numel = 1;
    for (int d = 0; d < in->ndim; d++)
        in_numel *= in->shape[d];
    for (int d = 0; d < op->output_ndim; d++)
        out_numel *= op->output_shape[d];
    return in_numel == out_numel;
}

/**
 * Compose a movement chain (outermost first) over a contiguous base into a top strided view of
 * out_shape plus the views below each reshape that could not merge, nearest the base first;
 * returns 0 when a link is malformed.
 * @param chain (struct IRNode**)
 * @param nc (int)
 * @param base (struct Tensor*)
 * @param out_shape (const int*)
 * @param out_ndim (int)
 * @param top (RgSegment*)
 * @param segs (RgSegment*)
 * @param nseg (int*)
 * @return (int)
 */
static int chain_views(struct IRNode** chain, int nc, struct Tensor* base, const int* out_shape,
                       int out_ndim, RgSegment* top, RgSegment* segs, int* nseg) {
    int64_t cur[RG_MAXDIM];
    int64_t off = 0;
    contig_strides64(base->shape, base->ndim, cur);
    *nseg = 0;
    for (int i = nc - 1; i >= 0; i--) {
        struct IRNode* op = chain[i];
        Tensor* in        = op && op->inputs && op->num_inputs >= 1 ? op->inputs[0] : NULL;
        if (!in || !in->shape || !op->output_shape)
            return 0;
        const int* want = i == nc - 1 ? base->shape : chain[i + 1]->output_shape;
        int want_nd     = i == nc - 1 ? base->ndim : chain[i + 1]->output_ndim;
        if (!want || in->ndim != want_nd || !shape_eq(in->shape, want, want_nd))
            return 0;
        int64_t nxt[RG_MAXDIM];
        if (!movement_view_step(op, cur, off, nxt, &off)) {
            if (!reshape_sizes_match(op) || *nseg >= RG_MAXSEG)
                return 0;
            RgSegment* sg = &segs[(*nseg)++];
            memcpy(sg->v, cur, sizeof(cur));
            sg->o     = off;
            sg->shape = in->shape;
            sg->ndim  = in->ndim;
            contig_strides64(op->output_shape, op->output_ndim, nxt);
            off = 0;
        }
        memcpy(cur, nxt, sizeof(nxt));
    }
    if (chain[0]->output_ndim != out_ndim || !shape_eq(chain[0]->output_shape, out_shape, out_ndim))
        return 0;
    memcpy(top->v, cur, sizeof(int64_t) * (size_t)out_ndim);
    top->o = off;
    return 1;
}

/**
 * Append one strided view to a compact index map with unit dims dropped and contiguous adjacent
 * dims merged, skipping it when it is the identity on [*lo, *hi], the indices it can receive;
 * updates [*lo, *hi] to the offsets it can yield.
 * @param m (int64_t*)
 * @param shape (const int*)
 * @param v (const int64_t*)
 * @param off (int64_t)
 * @param ndim (int)
 * @param lo (int64_t*)
 * @param hi (int64_t*)
 * @return (void)
 */
static void ixmap_push(int64_t* m, const int* shape, const int64_t* v, int64_t off, int ndim,
                       int64_t* lo, int64_t* hi) {
    int64_t sh[RG_MAXDIM], st[RG_MAXDIM];
    int nd = 0;
    for (int d = 0; d < ndim; d++) {
        if (shape[d] == 1)
            continue;
        if (nd > 0 && st[nd - 1] == v[d] * shape[d]) {
            sh[nd - 1] *= shape[d];
            st[nd - 1] = v[d];
            continue;
        }
        sh[nd]   = shape[d];
        st[nd++] = v[d];
    }
    if (off == 0 && nd == 1 && st[0] == 1 && *lo >= 0 && *hi < sh[0])
        return;
    int64_t* w = m + m[0];
    w[0]       = nd;
    w[1]       = off;
    *lo = *hi = off;
    for (int d = 0; d < nd; d++) {
        w[2 + d]      = sh[d];
        w[2 + nd + d] = st[d];
        *(st[d] < 0 ? lo : hi) += (sh[d] - 1) * st[d];
    }
    m[0] += 2 + 2 * nd;
    m[1]++;
}

/**
 * Compact index map (see ops/ir/index_map.h) of the base offsets a movement chain reads for each
 * flat index of out_shape: the composed strided view, then one view per reshape of a
 * non-contiguous view, nearest the base last. Caller frees with cml_free; NULL when the chain is
 * malformed or reads outside its base.
 * @param chain (struct IRNode**)
 * @param nc (int)
 * @param base (struct Tensor*)
 * @param out_shape (const int*)
 * @param out_ndim (int)
 * @return (int64_t*)
 */
int64_t* cml_rangeify_chain_map(struct IRNode** chain, int nc, struct Tensor* base,
                                const int* out_shape, int out_ndim) {
    if (!chain || nc <= 0 || !base || !base->shape || base->ndim <= 0 || base->ndim > RG_MAXDIM ||
        !out_shape || out_ndim <= 0 || out_ndim > RG_MAXDIM)
        return NULL;
    int64_t total = 1;
    for (int d = 0; d < out_ndim; d++)
        total *= out_shape[d];
    if (total <= 0)
        return NULL;
    RgSegment top, segs[RG_MAXSEG];
    int nseg = 0;
    if (!chain_views(chain, nc, base, out_shape, out_ndim, &top, segs, &nseg))
        return NULL;
    int64_t* m = cml_malloc(CML_IXMAP_MAXWORDS * sizeof(int64_t));
    if (!m)
        return NULL;
    m[0]       = 2;
    m[1]       = 0;
    int64_t lo = 0, hi = total - 1;
    ixmap_push(m, out_shape, top.v, top.o, out_ndim, &lo, &hi);
    for (int s = nseg - 1; s >= 0; s--)
        ixmap_push(m, segs[s].shape, segs[s].v, segs[s].o, segs[s].ndim, &lo, &hi);
    if (m[1] == 0) {
        m[0] = 6;
        m[1] = 1;
        m[2] = 1;
        m[3] = 0;
        m[4] = total;
        m[5] = 1;
    }
    if (!cml_ixmap_valid(m, (int64_t)base->numel)) {
        cml_free(m);
        return NULL;
    }
    int64_t* fit = cml_realloc(m, (size_t)m[0] * sizeof(int64_t));
    return fit ? fit : m;
}

/**
 * Closed-form sum of a simple summand over [start, end) (reduce-collapse).
 * @param start (int64_t)
 * @param end (int64_t)
 * @param kind (RangeSummandKind)
 * @param arg (int64_t)
 * @param arg2 (int64_t)
 * @param out (int64_t*)
 * @return (int)
 */
int cml_range_sum_collapse(int64_t start, int64_t end, RangeSummandKind kind, int64_t arg,
                           int64_t arg2, int64_t* out) {
    if (!out || end < start)
        return 0;
    int64_t n = end - start;
    switch (kind) {
    case RG_SUMMAND_CONST:
        *out = n * arg;
        return 1;
    case RG_SUMMAND_LINEAR: {
        *out = n * (start + end - 1) / 2;
        return 1;
    }
    case RG_SUMMAND_GATE: {
        int64_t lo = start > arg ? start : arg;
        int64_t hi = end < arg2 ? end : arg2;
        *out       = hi > lo ? hi - lo : 0;
        return 1;
    }
    default:
        return 0;
    }
}

/**
 * Rangeify pass: build range programs for each elementwise/reduction node to
 * expose explicit loop structure. Returns the number of nodes converted.
 * @param graph (CMLGraph_t)
 * @return (int)
 */
int cml_rangeify(CMLGraph_t graph) {
    if (!graph)
        return -1;

    struct CMLGraph* g = (struct CMLGraph*)graph;
    int converted      = 0;

    for (struct IRNode* node = g->head; node; node = node->next) {
        if (!node->output_shape || node->output_ndim <= 0)
            continue;

        bool is_elem   = cml_schedule_is_elementwise(node->type);
        bool is_reduce = cml_schedule_is_reduction(node->type);
        if (!is_elem && !is_reduce)
            continue;

        RangeProgram* rp = rangeify_node(node);
        if (!rp)
            continue;

        LOG_DEBUG("Rangeify: converted %s node (%d dims -> %d range nodes)",
                  uop_type_to_string(node->type), node->output_ndim, rp->num_nodes);

        range_program_free(rp);
        converted++;
    }

    LOG_DEBUG("Rangeify pass: converted %d nodes", converted);
    return converted;
}
