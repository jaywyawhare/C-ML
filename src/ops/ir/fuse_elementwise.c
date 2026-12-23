#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "ops/ir/intern.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "ops/ir/rangeify.h"
#include "core/logging.h"
#include "core/cml_flags.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Whether fusion is enabled; off whenever optimization is off.
 * @return (int)
 */
int cml_ir_fusion_enabled(void) {
    return cml_flag_enabled(CML_FLAG_FUSION_SCHEDULER) &&
           !cml_flag_enabled(CML_FLAG_DISABLE_FUSION) && !cml_flag_enabled(CML_FLAG_NOOPT);
}

/**
 * Report whether a fused f32 elementwise step can run this op.
 * @param t UOpType
 * @return int
 */
int cml_fuse_elementwise_supported(UOpType t) {
    switch (t) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
    case UOP_MAX:
    case UOP_MINIMUM:
    case UOP_POW:
    case UOP_NEG:
    case UOP_RECIP:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_SIN:
    case UOP_COS:
    case UOP_ABS:
    case UOP_RELU:
    case UOP_CMPLT:
    case UOP_CMPLE:
    case UOP_CMPGT:
    case UOP_CMPGE:
    case UOP_CMPEQ:
    case UOP_CMPNE:
    case UOP_WHERE:
    case UOP_FILL:
        return 1;
    default:
        return 0;
    }
}

/**
 * Return the index of node `p` in the array, or -1 if absent.
 * @param nodes (struct IRNode**)
 * @param n (int)
 * @param p (struct IRNode*)
 * @return (int)
 */
static int find_idx(struct IRNode** nodes, int n, struct IRNode* p) {
    if (!p)
        return -1;
    int i = p->scratch_idx;
    if (i >= 0 && i < n && nodes[i] == p)
        return i;
    for (i = 0; i < n; i++)
        if (nodes[i] == p)
            return i;
    return -1;
}

/**
 * The fused executor is float32-only. Only fuse nodes whose output tensor is f32.
 * @param n (struct IRNode*)
 * @return (int)
 */
static int node_is_f32(struct IRNode* n) { return n->output && n->output->dtype == DTYPE_FLOAT32; }

/**
 * Element count of a node's output, from the tensor or its recorded output shape.
 * @param n (struct IRNode*)
 * @return (size_t)
 */
static size_t node_numel(struct IRNode* n) {
    if (n->output && n->output->numel)
        return n->output->numel;
    if (n->output_shape && n->output_ndim > 0) {
        size_t p = 1;
        for (int i = 0; i < n->output_ndim; i++)
            p *= (size_t)n->output_shape[i];
        return p;
    }
    return 0;
}

/**
 * True if `in` broadcasts over rootnode's output by trailing-dim tiling (out[i] = in[i % numel]).
 * @param rootnode (struct IRNode*)
 * @param in (Tensor*)
 * @return (int)
 */
static int is_trailing_bcast(struct IRNode* rootnode, Tensor* in) {
    if (!in)
        return 0;
    int ond  = rootnode->output ? rootnode->output->ndim : rootnode->output_ndim;
    int* osh = rootnode->output ? rootnode->output->shape : rootnode->output_shape;
    return tensor_trailing_bcast_numel(in->shape, in->ndim, osh, ond) == in->numel;
}

/**
 * Whether a node's output may be folded away: nothing pinned it for reading after execution.
 * @param n (const struct IRNode*)
 * @return (bool)
 */
static bool absorbable(const struct IRNode* n) {
    return n->output && n->output->external_refs == 0;
}

/**
 * Whether an op reduces with a slab kernel that can take an elementwise prologue.
 * @param t (UOpType)
 * @return (bool)
 */
static bool is_slab_reduce(UOpType t) {
    return t == UOP_SUM || t == UOP_MEAN || t == UOP_MAX_REDUCE;
}

/**
 * Whether an op runs bit-identically as a lone fused step and in the plain interpreter.
 * @param t (UOpType)
 * @return (bool)
 */
static bool fuse_alone_exact(UOpType t) {
    return t == UOP_ADD || t == UOP_SUB || t == UOP_MUL || t == UOP_NEG || t == UOP_ABS;
}

/**
 * Count the input edges of a fusion group that read tensor t.
 * @param members (struct IRNode* const*)
 * @param m (int)
 * @param t (const Tensor*)
 * @return (int)
 */
static int member_reads(struct IRNode* const* members, int m, const Tensor* t) {
    int reads = 0;
    for (int s = 0; s < m; s++)
        for (int k = 0; members[s]->inputs && k < members[s]->num_inputs; k++)
            reads += members[s]->inputs[k] == t;
    return reads;
}

static __thread int g_fe_allow_grad = 0;
/**
 * Toggle whether requires_grad forward chains may be fused (set only around fwd+bwd execute).
 * @param on (int)
 * @return (void)
 */
void cml_ir_fuse_set_allow_grad(int on) { g_fe_allow_grad = on ? 1 : 0; }

long cml_st_fuse_hits = 0;

__attribute__((destructor)) static void cml_st_fuse_report(void) {
    if (getenv("CML_ST_FUSE_REPORT"))
        fprintf(stderr, "[CML_ST_FUSE_REPORT] movement-fusion hits: %ld\n", cml_st_fuse_hits);
}

/** True for the pure-view movement ops the ShapeTracker can fuse. */
static int is_movement_uop_fe(int type) {
    return type == UOP_RESHAPE || type == UOP_PERMUTE || type == UOP_EXPAND || type == UOP_SHRINK ||
           type == UOP_FLIP;
}

/** Whether to route a movement input through the ShapeTracker. On by default;
 * opt out with CML_ST_FUSE=0. */
static int fe_st_fuse_enabled(void) { return cml_flag_enabled(CML_FLAG_ST_FUSE); }

#define FE_ST_MAXCHAIN 8
/**
 * Build the compact base index map (ops/ir/index_map.h) of a pure-view movement input over a
 * contiguous float32 base; returns 1 on success.
 * @param in (Tensor*)
 * @param onumel (int64_t)
 * @param base_out (Tensor**)
 * @param map_out (int64_t**)
 * @param chain_out (struct IRNode**)
 * @param nchain_out (int*)
 * @return (int)
 */
static int fe_build_movement_map(Tensor* in, int64_t onumel, Tensor** base_out, int64_t** map_out,
                                 struct IRNode** chain_out, int* nchain_out) {
    if (!fe_st_fuse_enabled() || !in || !in->ir_node)
        return 0;

    struct IRNode* chain[FE_ST_MAXCHAIN];
    int nc       = 0;
    Tensor* base = in;
    while (base && base->ir_node && is_movement_uop_fe(((struct IRNode*)base->ir_node)->type) &&
           nc < FE_ST_MAXCHAIN) {
        struct IRNode* mv = (struct IRNode*)base->ir_node;
        if (!mv->inputs || mv->num_inputs < 1 || !mv->inputs[0])
            return 0;
        chain[nc++] = mv;
        base        = mv->inputs[0];
    }
    if (nc == 0 || !base || !base->shape || base->dtype != DTYPE_FLOAT32 || !base->is_contiguous ||
        base->storage_offset != 0 || base->ndim <= 0 || base->ndim > CML_MAX_NDIM) {
        return 0;
    }

    struct IRNode* in_node = (struct IRNode*)in->ir_node;
    int64_t onum_chk       = 1;
    for (int d = 0; d < in_node->output_ndim; d++)
        onum_chk *= in_node->output_shape[d];
    if (onum_chk != onumel)
        return 0;
    int64_t* map =
        cml_rangeify_chain_map(chain, nc, base, in_node->output_shape, in_node->output_ndim);
    if (!map)
        return 0;
    *base_out = base;
    *map_out  = map;
    for (int i = 0; i < nc; ++i)
        chain_out[i] = chain[i];
    *nchain_out = nc;
    return 1;
}

typedef struct {
    struct IRNode* node;
    struct IRNode* heir;
} FeDoomed;

/**
 * qsort/bsearch comparator ordering doomed entries by node address.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int fe_doomed_cmp(const void* a, const void* b) {
    uintptr_t x = (uintptr_t)((const FeDoomed*)a)->node;
    uintptr_t y = (uintptr_t)((const FeDoomed*)b)->node;
    return (x > y) - (x < y);
}

/**
 * Adjust the use count of every in-pass producer that `nd` reads by `delta`.
 * @param nodes (struct IRNode**)
 * @param n (int)
 * @param use (int*)
 * @param nd (struct IRNode*)
 * @param delta (int)
 * @return (void)
 */
static void fe_count_reads(struct IRNode** nodes, int n, int* use, struct IRNode* nd, int delta) {
    for (int k = 0; nd->inputs && k < nd->num_inputs; k++) {
        Tensor* in = nd->inputs[k];
        int pid    = in && in->ir_node ? find_idx(nodes, n, (struct IRNode*)in->ir_node) : -1;
        if (pid >= 0)
            use[pid] += delta;
    }
}

/**
 * Relink the graph list from the surviving pass slots, repoint edges on folded-away nodes at their
 * heirs in one sweep, then free those nodes.
 * @param ir (CMLGraph_t)
 * @param nodes (struct IRNode**)
 * @param n (int)
 * @param doomed (FeDoomed*)
 * @param nd (int)
 * @return (void)
 */
static void fe_commit(CMLGraph_t ir, struct IRNode** nodes, int n, FeDoomed* doomed, int nd) {
    struct IRNode* prev = NULL;
    for (int i = 0; i < n; i++) {
        if (!nodes[i])
            continue;
        if (prev)
            prev->next = nodes[i];
        else
            ir->head = nodes[i];
        prev = nodes[i];
    }
    if (prev)
        prev->next = NULL;
    else
        ir->head = NULL;
    ir->tail = prev;

    qsort(doomed, (size_t)nd, sizeof(*doomed), fe_doomed_cmp);
    for (struct IRNode* p = ir->head; p; p = p->next)
        for (int i = 0; p->input_nodes && i < p->num_inputs; i++) {
            FeDoomed key = {p->input_nodes[i], NULL};
            FeDoomed* hit =
                key.node ? bsearch(&key, doomed, (size_t)nd, sizeof(*doomed), fe_doomed_cmp) : NULL;
            if (hit)
                p->input_nodes[i] = hit->heir;
        }
    for (int i = 0; i < nd; i++)
        cml_ir_destroy_node(ir, doomed[i].node);
}

/**
 * One elementwise fusion sweep over @p ir, root candidates last to first, keeping use counts
 * current as groups collapse; returns the number of groups fused.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int fuse_elementwise_once(CMLGraph_t ir) {
    if (!ir || !ir->head || !cml_ir_fusion_enabled())
        return 0;

    int n = 0;
    for (struct IRNode* p = ir->head; p; p = p->next)
        n++;
    if (n < 2)
        return 0;

    struct IRNode** nodes = cml_malloc((size_t)n * sizeof(struct IRNode*));
    if (!nodes)
        return 0;
    {
        int i = 0;
        for (struct IRNode* p = ir->head; p; p = p->next) {
            nodes[i]       = p;
            p->scratch_idx = i++;
        }
    }

    int* use = cml_calloc((size_t)n * 2, sizeof(int));
    if (!use) {
        cml_free(nodes);
        return 0;
    }
    int* feeds_reduce = use + n;
    for (int i = 0; i < n; i++) {
        struct IRNode* nd = nodes[i];
        for (int k = 0; k < nd->num_inputs && nd->inputs; k++) {
            Tensor* in = nd->inputs[k];
            if (in && in->ir_node) {
                int pid = find_idx(nodes, n, (struct IRNode*)in->ir_node);
                if (pid >= 0) {
                    use[pid]++;
                    feeds_reduce[pid] |= is_slab_reduce(nd->type);
                }
            }
        }
    }

    char* consumed   = cml_calloc((size_t)n, 1);
    FeDoomed* doomed = cml_malloc((size_t)n * sizeof(FeDoomed));
    int fused_count = 0, ndoomed = 0;
    if (!consumed || !doomed) {
        cml_free(nodes);
        cml_free(use);
        cml_free(consumed);
        cml_free(doomed);
        return 0;
    }

    for (int r = n - 1; r >= 0; r--) {
        struct IRNode* root = nodes[r];
        if (!root || consumed[r] || !cml_fuse_elementwise_supported(root->type))
            continue;
        if (root->is_executed || (root->output && root->output->is_executed))
            continue;
        if (root->requires_grad && !g_fe_allow_grad)
            continue;
        if (!node_is_f32(root))
            continue;
        size_t onumel = node_numel(root);
        if (onumel == 0)
            continue;

        struct IRNode* members[256];
        int m        = 0;
        members[m++] = root;
        consumed[r]  = 1;
        for (int qi = 0; qi < m; qi++) {
            struct IRNode* cur = members[qi];
            for (int k = 0; k < cur->num_inputs && cur->inputs; k++) {
                Tensor* in = cur->inputs[k];
                if (!in || !in->ir_node)
                    continue;
                struct IRNode* prod = (struct IRNode*)in->ir_node;
                int pid             = find_idx(nodes, n, prod);
                if (pid < 0)
                    continue;
                if (consumed[pid])
                    continue;
                if (!cml_fuse_elementwise_supported(prod->type))
                    continue;
                if (!node_is_f32(prod))
                    continue;
                if (prod->requires_grad && !g_fe_allow_grad)
                    continue;
                if (prod->is_executed || (prod->output && prod->output->is_executed))
                    continue;
                if (use[pid] != 1 || !absorbable(prod))
                    continue;
                if (node_numel(prod) != onumel)
                    continue;
                if (m >= 256)
                    break;
                consumed[pid] = 1;
                members[m++]  = prod;
            }
        }
        if (m < 2 && !(use[r] == 1 && feeds_reduce[r] && fuse_alone_exact(root->type) &&
                       !root->requires_grad))
            continue;

        for (int i = 0; i < m; i++)
            for (int j = i + 1; j < m; j++)
                if (find_idx(nodes, n, members[j]) < find_idx(nodes, n, members[i])) {
                    struct IRNode* t = members[i];
                    members[i]       = members[j];
                    members[j]       = t;
                }

        Tensor* ext[32];
        struct IRNode* ext_src[32];
        int num_ext  = 0;
        UOpType* ops = cml_malloc((size_t)m * sizeof(UOpType));
        int* aa      = cml_malloc((size_t)m * sizeof(int));
        int* bb      = cml_malloc((size_t)m * sizeof(int));
        int* cc      = cml_malloc((size_t)m * sizeof(int));
        float* kk    = cml_malloc((size_t)m * sizeof(float));
        if (!ops || !aa || !bb || !cc || !kk) {
            cml_free(ops);
            cml_free(aa);
            cml_free(bb);
            cml_free(cc);
            cml_free(kk);
            continue;
        }

        int ok = 1;
        for (int s = 0; s < m; s++) {
            struct IRNode* nd = members[s];
            ops[s]            = nd->type;
            kk[s]             = 0.0f;
            int ref[3]        = {FUSED_UNUSED_REF, FUSED_UNUSED_REF, FUSED_UNUSED_REF};
            if (nd->type == UOP_FILL) {
                FillParams* f = (FillParams*)nd->params;
                kk[s]         = f ? f->value : 0.0f;
            } else {
                for (int k = 0; k < nd->num_inputs && k < 3; k++) {
                    Tensor* in   = nd->inputs[k];
                    int internal = -1;
                    if (in && in->ir_node) {
                        struct IRNode* prod = (struct IRNode*)in->ir_node;
                        for (int j = 0; j < s; j++)
                            if (members[j] == prod) {
                                internal = j;
                                break;
                            }
                    }
                    if (internal >= 0) {
                        ref[k] = -(internal + 1);
                    } else {
                        size_t en = in ? in->numel : 0;
                        if (en != onumel && en != 1 &&
                            !(en > 0 && onumel % en == 0 && is_trailing_bcast(root, in))) {
                            ok = 0;
                            break;
                        }
                        if (!in || in->dtype != DTYPE_FLOAT32) {
                            ok = 0;
                            break;
                        }
                        int idx = -1;
                        for (int e = 0; e < num_ext; e++)
                            if (ext[e] == in) {
                                idx = e;
                                break;
                            }
                        if (idx < 0) {
                            if (num_ext >= 32) {
                                ok = 0;
                                break;
                            }
                            idx              = num_ext;
                            ext_src[num_ext] = cml_ir_producer(nd, k);
                            ext[num_ext++]   = in;
                        }
                        ref[k] = idx;
                    }
                }
            }
            if (!ok)
                break;
            aa[s] = ref[0];
            bb[s] = ref[1];
            cc[s] = ref[2];
        }
        if (!ok) {
            cml_free(ops);
            cml_free(aa);
            cml_free(bb);
            cml_free(cc);
            cml_free(kk);
            continue;
        }

        FusedElementwiseParams* fp = cml_malloc(sizeof(FusedElementwiseParams));
        if (!fp) {
            cml_free(ops);
            cml_free(aa);
            cml_free(bb);
            cml_free(cc);
            cml_free(kk);
            continue;
        }
        fp->num_steps = m;
        fp->op        = ops;
        fp->a         = aa;
        fp->b         = bb;
        fp->c         = cc;
        fp->konst     = kk;
        fp->num_in    = 0;
        fp->in_map    = NULL;

        struct IRNode* fnode = cml_calloc(1, sizeof(struct IRNode));
        if (!fnode) {
            cml_free(fp);
            cml_free(ops);
            cml_free(aa);
            cml_free(bb);
            cml_free(cc);
            cml_free(kk);
            continue;
        }
        fnode->type        = UOP_FUSED_ELEMENTWISE;
        fnode->build_stack = NULL;
        fnode->scope       = NULL;
        for (int mi = 0; mi < m; mi++) {
            if (!fnode->build_stack && members[mi]->build_stack)
                fnode->build_stack = cml_strdup(members[mi]->build_stack);
            if (!fnode->scope && members[mi]->scope)
                fnode->scope = cml_strdup(members[mi]->scope);
        }
        fnode->num_inputs  = num_ext;
        fnode->params      = fp;
        fnode->inputs      = cml_malloc((size_t)(num_ext ? num_ext : 1) * sizeof(Tensor*));
        fnode->input_nodes = cml_calloc((size_t)(num_ext ? num_ext : 1), sizeof(struct IRNode*));
        if (!fnode->inputs) {
            cml_free(fnode->input_nodes);
            cml_free(fnode->build_stack);
            cml_free(fnode->scope);
            cml_free(fnode);
            cml_free(fp);
            cml_free(ops);
            cml_free(aa);
            cml_free(bb);
            cml_free(cc);
            cml_free(kk);
            continue;
        }
        for (int e = 0; e < num_ext; e++) {
            fnode->inputs[e] = ext[e];
            if (fnode->input_nodes)
                fnode->input_nodes[e] = ext_src[e];
        }
        struct IRNode* dead_mv[32];
        int ndead = 0;
        if (fe_st_fuse_enabled()) {
            for (int e = 0; e < num_ext; e++) {
                Tensor* base = NULL;
                int64_t* map = NULL;
                struct IRNode* chain[FE_ST_MAXCHAIN];
                int nchain = 0;
                if (fe_build_movement_map(fnode->inputs[e], (int64_t)onumel, &base, &map, chain,
                                          &nchain)) {
                    if (!fp->in_map) {
                        fp->in_map = cml_calloc((size_t)num_ext, sizeof(int64_t*));
                        fp->num_in = num_ext;
                    }
                    if (fp->in_map) {
                        fnode->inputs[e] = base;
                        fp->in_map[e]    = map;
                        cml_st_fuse_hits++;
                        if (nchain == 1) {
                            int mvid = find_idx(nodes, n, chain[0]);
                            if (mvid >= 0 && absorbable(chain[0]) && ndead < 32 &&
                                use[mvid] == member_reads(members, m, chain[0]->output))
                                dead_mv[ndead++] = chain[0];
                        }
                    } else {
                        cml_free(map);
                    }
                }
            }
        }
        fnode->id = root->id;
        int ond   = root->output ? root->output->ndim : root->output_ndim;
        int* osh  = root->output ? root->output->shape : root->output_shape;
        if (osh && ond > 0) {
            fnode->output_shape = tensor_shape_copy(osh, ond);
            fnode->output_ndim  = ond;
        }
        fnode->requires_grad = root->requires_grad;
        fnode->grad_inert    = root->grad_inert;

        Tensor* out   = root->output;
        fnode->output = out;
        if (out)
            out->ir_node = fnode;

        for (int s = 0; s < m; s++)
            fe_count_reads(nodes, n, use, members[s], -1);
        for (int s = 0; s < ndead; s++)
            fe_count_reads(nodes, n, use, dead_mv[s], -1);
        fe_count_reads(nodes, n, use, fnode, 1);

        for (int s = 0; s < m + ndead; s++) {
            struct IRNode* cnode = s < m ? members[s] : dead_mv[s - m];
            if (cnode == root)
                continue;
            if (cnode->output) {
                cnode->output->ir_node = NULL;
                cml_ir_adopt_detached(ir, cnode->output);
                cnode->output = NULL;
            }
            cml_ir_hand_off_edge_refs(cnode, fnode, fnode);
            nodes[find_idx(nodes, n, cnode)] = NULL;
            doomed[ndoomed++]                = (FeDoomed){cnode, NULL};
        }

        root->output = NULL;
        cml_ir_hand_off_edge_refs(root, fnode, fnode);
        nodes[r]           = fnode;
        fnode->scratch_idx = r;
        doomed[ndoomed++]  = (FeDoomed){root, fnode};

        ir->node_count -= (m - 1) + ndead;
        fused_count++;
    }

    if (fused_count > 0)
        fe_commit(ir, nodes, n, doomed, ndoomed);
    cml_free(nodes);
    cml_free(use);
    cml_free(consumed);
    cml_free(doomed);
    return fused_count;
}

/**
 * Collapse maximal single-use, same-shape f32 elementwise trees into UOP_FUSED_ELEMENTWISE
 * nodes (intermediates kept in registers), restarting until fixpoint. Returns #fusions.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_fuse_elementwise(CMLGraph_t ir) {
    int total = 0, f;
    while ((f = fuse_elementwise_once(ir)) > 0)
        total += f;
    return total;
}

/**
 * Whether a fused node reads any operand through a movement index map.
 * @param sf (const FusedElementwiseParams*)
 * @return (bool)
 */
static bool fused_has_index_map(const FusedElementwiseParams* sf) {
    for (int k = 0; sf->in_map && k < sf->num_in; k++)
        if (sf->in_map[k])
            return true;
    return false;
}

/**
 * Whether a node may still be rewritten: not executed and off the gradient path.
 * @param n (const struct IRNode*)
 * @return (bool)
 */
static bool node_foldable(const struct IRNode* n) {
    return n && n->output && !n->is_executed && !n->output->is_executed && !n->requires_grad;
}

/**
 * Unlink a folded-away node from the graph list and free it.
 * @param ir (CMLGraph_t)
 * @param F (struct IRNode*)
 * @param heir (struct IRNode*)
 * @return (void)
 */
static void unlink_folded(CMLGraph_t ir, struct IRNode* F, struct IRNode* heir) {
    struct IRNode* prev = NULL;
    for (struct IRNode* p = ir->head; p && p != F; p = p->next)
        prev = p;
    if (prev)
        prev->next = F->next;
    else
        ir->head = F->next;
    if (ir->tail == F)
        ir->tail = prev;
    cml_ir_replace_refs(ir, F, heir);
    F->output = NULL;
    cml_ir_hand_off_edge_refs(F, heir, heir);
    cml_ir_destroy_node(ir, F);
    ir->node_count -= 1;
}

/**
 * Move node M to just before the later node F, so it runs after every other input of F.
 * @param ir (CMLGraph_t)
 * @param M (struct IRNode*)
 * @param F (struct IRNode*)
 * @return (void)
 */
static void move_before(CMLGraph_t ir, struct IRNode* M, struct IRNode* F) {
    if (M->next == F)
        return;
    struct IRNode** link = &ir->head;
    while (*link && *link != M)
        link = &(*link)->next;
    *link = M->next;
    while (*link && *link != F)
        link = &(*link)->next;
    *link   = M;
    M->next = F;
}

/**
 * Fold the fused bias/activation consumer F into matmul M as an epilogue.
 * @param ir (CMLGraph_t)
 * @param M (struct IRNode*)
 * @param F (struct IRNode*)
 * @param mi (int)
 * @return (bool)
 */
static bool fold_matmul_epilogue(CMLGraph_t ir, struct IRNode* M, struct IRNode* F, int mi) {
    if (M->type != UOP_MATMUL || M->params || F->type != UOP_FUSED_ELEMENTWISE || !F->params)
        return false;
    if (!node_is_f32(F) || !node_is_f32(M) || node_numel(F) != node_numel(M))
        return false;
    FusedElementwiseParams* sf = (FusedElementwiseParams*)F->params;
    if (F->num_inputs > 33 || sf->num_steps <= 0 || fused_has_index_map(sf))
        return false;

    int ns                     = sf->num_steps;
    int num_epi                = F->num_inputs - 1;
    FusedElementwiseParams* ep = cml_calloc(1, sizeof(FusedElementwiseParams));
    Tensor** newin             = cml_malloc((size_t)(2 + num_epi) * sizeof(Tensor*));
    if (ep) {
        ep->num_steps = ns;
        ep->op        = cml_malloc((size_t)ns * sizeof(UOpType));
        ep->a         = cml_malloc((size_t)ns * sizeof(int));
        ep->b         = cml_malloc((size_t)ns * sizeof(int));
        ep->c         = cml_malloc((size_t)ns * sizeof(int));
        ep->konst     = cml_malloc((size_t)ns * sizeof(float));
    }
    if (!ep || !newin || !ep->op || !ep->a || !ep->b || !ep->c || !ep->konst) {
        if (ep) {
            cml_free(ep->op);
            cml_free(ep->a);
            cml_free(ep->b);
            cml_free(ep->c);
            cml_free(ep->konst);
        }
        cml_free(ep);
        cml_free(newin);
        return false;
    }
#define REMAP(r) ((r) < 0 ? (r) : ((r) == mi ? MATMUL_ACC_REF : ((r) > mi ? (r) - 1 : (r))))
    for (int s = 0; s < ns; s++) {
        ep->op[s]    = sf->op[s];
        ep->konst[s] = sf->konst[s];
        ep->a[s]     = REMAP(sf->a[s]);
        ep->b[s]     = REMAP(sf->b[s]);
        ep->c[s]     = REMAP(sf->c[s]);
    }
#undef REMAP

    struct IRNode** newsrc = cml_calloc((size_t)(2 + num_epi), sizeof(struct IRNode*));
    newin[0]               = M->inputs[0];
    newin[1]               = M->inputs[1];
    int w                  = 2;
    for (int k = 0; k < F->num_inputs; k++)
        if (k != mi) {
            if (newsrc)
                newsrc[w] = cml_ir_producer(F, k);
            newin[w++] = F->inputs[k];
        }
    if (newsrc) {
        newsrc[0] = cml_ir_producer(M, 0);
        newsrc[1] = cml_ir_producer(M, 1);
    }
    cml_intern_remove(ir->intern_table, M);
    cml_ir_set_inputs(M, newin, newsrc, 2 + num_epi);
    M->edge_refs &= 3;
    M->params = ep;

    M->output->ir_node = NULL;
    cml_ir_adopt_detached(ir, M->output);
    M->output          = F->output;
    M->output->ir_node = M;
    cml_ir_set_output_shape(M, F->output_shape, F->output_ndim);
    F->output_shape = NULL;
    M->id           = F->id;
    cml_ir_replace_refs(ir, M, NULL);
    move_before(ir, M, F);
    unlink_folded(ir, F, M);
    return true;
}

/**
 * Fold the elementwise producer F into its single-axis SUM, MEAN or MAX_REDUCE consumer R.
 * @param ir (CMLGraph_t)
 * @param F (struct IRNode*)
 * @param R (struct IRNode*)
 * @return (bool)
 */
static bool fold_reduce_prologue(CMLGraph_t ir, struct IRNode* F, struct IRNode* R) {
    if (!is_slab_reduce(R->type))
        return false;
    const ReduceParams* rp = (const ReduceParams*)R->params;
    if (!rp || R->prologue || rp->num_dims != 1 || !rp->dims || R->num_inputs != 1)
        return false;
    FusedElementwiseParams* sf = (FusedElementwiseParams*)F->params;
    if (F->type != UOP_FUSED_ELEMENTWISE || !sf || sf->num_steps <= 0)
        return false;
    if (F->num_inputs > 32 || !node_is_f32(F) || !node_is_f32(R))
        return false;
    for (int k = 0; k < F->num_inputs; k++)
        if (!F->inputs[k] || F->inputs[k]->dtype != DTYPE_FLOAT32)
            return false;
    Tensor* mid  = F->output;
    size_t outer = 0, len = 0, inner = 0;
    if (!cml_reduce_axis_split(mid->shape, mid->ndim, rp, &outer, &len, &inner) || len == 0 ||
        inner == 0 || node_numel(R) != outer * inner)
        return false;

    bool held_mid = R->edge_refs & 1;
    cml_intern_remove(ir->intern_table, R);
    R->prologue       = sf;
    R->prologue_len   = len;
    R->prologue_inner = inner;
    F->params         = NULL;
    cml_ir_set_inputs(R, F->inputs, F->input_nodes, F->num_inputs);
    R->edge_refs   = F->edge_refs;
    F->inputs      = NULL;
    F->input_nodes = NULL;
    F->num_inputs  = 0;
    F->edge_refs   = 0;

    mid->ir_node = NULL;
    cml_ir_adopt_detached(ir, mid);
    unlink_folded(ir, F, NULL);
    if (held_mid)
        tensor_free(mid);
    return true;
}

/**
 * Fold a single-use 2-D transpose into the plain matmul reading it, as a GEMM transpose flag.
 * @param ir (CMLGraph_t)
 * @param P (struct IRNode*)
 * @param M (struct IRNode*)
 * @param k (int)
 * @return (bool)
 */
static bool fold_matmul_transpose(CMLGraph_t ir, struct IRNode* P, struct IRNode* M, int k) {
    if (P->type != UOP_PERMUTE || M->type != UOP_MATMUL || M->params || k > 1 ||
        (M->gemm_trans & (1u << k)) || P->num_inputs != 1 || !P->inputs || M->num_inputs != 2)
        return false;
    const PermuteParams* pp = (const PermuteParams*)P->params;
    Tensor* base            = P->inputs[0];
    Tensor* other           = M->inputs[1 - k];
    if (!pp || pp->num_dims != 2 || !pp->perm || pp->perm[0] != 1 || pp->perm[1] != 0 || !base ||
        base->ndim != 2 || !base->is_contiguous || base->storage_offset != 0 || !other ||
        other->ndim != 2 || !node_is_f32(M) || base->dtype != DTYPE_FLOAT32 ||
        other->dtype != DTYPE_FLOAT32 || other->quant_type != CML_QUANT_NONE ||
        base->quant_type != CML_QUANT_NONE)
        return false;

    Tensor* mid  = P->output;
    bool held    = M->edge_refs & (1ull << k);
    M->inputs[k] = base;
    if (M->input_nodes)
        M->input_nodes[k] = cml_ir_producer(P, 0);
    M->edge_refs &= ~(1ull << k);
    if (P->edge_refs & 1) {
        M->edge_refs |= 1ull << k;
        P->edge_refs = 0;
    }
    M->gemm_trans |= (unsigned char)(1u << k);
    cml_intern_remove(ir->intern_table, M);

    mid->ir_node = NULL;
    cml_ir_adopt_detached(ir, mid);
    unlink_folded(ir, P, NULL);
    if (held)
        tensor_free(mid);
    return true;
}

/**
 * Fold one single-use producer into its consumer (matmul transpose or epilogue, reduce prologue).
 * @param ir (CMLGraph_t)
 * @return (int)
 */
static int fuse_into_consumer_once(CMLGraph_t ir) {
    if (!ir || !ir->head || !cml_ir_fusion_enabled())
        return 0;
    int n          = 0;
    bool candidate = false;
    for (struct IRNode* p = ir->head; p; p = p->next, n++)
        candidate = candidate || ((p->type == UOP_FUSED_ELEMENTWISE || p->type == UOP_PERMUTE) &&
                                  node_foldable(p));
    if (n < 2 || !candidate)
        return 0;

    struct IRNode** nodes = cml_malloc((size_t)n * sizeof(struct IRNode*));
    int* use              = cml_calloc((size_t)n * 3, sizeof(int));
    if (!nodes || !use) {
        cml_free(nodes);
        cml_free(use);
        return 0;
    }
    {
        int i = 0;
        for (struct IRNode* p = ir->head; p; p = p->next) {
            nodes[i]       = p;
            p->scratch_idx = i++;
        }
    }
    int* cons   = use + n;
    int* cons_k = use + 2 * (size_t)n;
    for (int i = 0; i < n; i++) {
        struct IRNode* nd = nodes[i];
        for (int k = 0; k < nd->num_inputs && nd->inputs; k++) {
            Tensor* in = nd->inputs[k];
            if (in && in->ir_node) {
                int pid = find_idx(nodes, n, (struct IRNode*)in->ir_node);
                if (pid >= 0 && use[pid]++ == 0) {
                    cons[pid]   = i;
                    cons_k[pid] = k;
                }
            }
        }
    }

    int fused = 0;
    for (int i = 0; i < n && !fused; i++) {
        struct IRNode* P = nodes[i];
        if (use[i] != 1 || !node_foldable(P) || !absorbable(P))
            continue;
        struct IRNode* C = nodes[cons[i]];
        int k            = cons_k[i];
        if (!node_foldable(C) || C->inputs[k] != P->output)
            continue;
        fused = fold_matmul_transpose(ir, P, C, k) || fold_matmul_epilogue(ir, P, C, k) ||
                fold_reduce_prologue(ir, P, C);
    }

    cml_free(nodes);
    cml_free(use);
    return fused;
}

/**
 * Fold single-use producers into their consumers until fixpoint: 2-D transposes and
 * bias/activation epilogues into matmuls, elementwise prologues into single-axis reductions.
 * Returns #folds.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_fuse_into_consumers(CMLGraph_t ir) {
    int total = 0;
    while (fuse_into_consumer_once(ir) > 0)
        total++;
    return total;
}

/**
 * Split a single-axis reduce over an input of rank >= 2 into outer, axis length and inner extents.
 * @param shape (const int*)
 * @param ndim (int)
 * @param rp (const ReduceParams*)
 * @param outer (size_t*)
 * @param len (size_t*)
 * @param inner (size_t*)
 * @return (bool)
 */
bool cml_reduce_axis_split(const int* shape, int ndim, const ReduceParams* rp, size_t* outer,
                           size_t* len, size_t* inner) {
    if (!shape || !rp || rp->num_dims != 1 || !rp->dims || ndim < 2)
        return false;
    int d = rp->dims[0] < 0 ? rp->dims[0] + ndim : rp->dims[0];
    if (d < 0 || d >= ndim)
        return false;
    *outer = 1;
    *inner = 1;
    for (int i = 0; i < d; i++)
        *outer *= (size_t)shape[i];
    for (int i = d + 1; i < ndim; i++)
        *inner *= (size_t)shape[i];
    *len = (size_t)shape[d];
    return true;
}

/**
 * Fused elementwise prologue folded into a SUM, MEAN or MAX_REDUCE node, or NULL.
 * @param node (const struct IRNode*)
 * @return (const FusedElementwiseParams*)
 */
const FusedElementwiseParams* cml_ir_reduce_prologue(const struct IRNode* node) {
    return node ? node->prologue : NULL;
}

/**
 * Whether a node only the CPU interpreter can run: a folded epilogue or prologue, or a
 * matmul whose weight is stored quantized without float data.
 * @param node (const struct IRNode*)
 * @return (bool)
 */
bool cml_ir_node_host_fused(const struct IRNode* node) {
    return node && ((node->type == UOP_MATMUL &&
                     (node->params || node->gemm_trans ||
                      (node->num_inputs > 1 && node->inputs[1] && node->inputs[1]->quant_data &&
                       !node->inputs[1]->data))) ||
                    cml_ir_reduce_prologue(node));
}
