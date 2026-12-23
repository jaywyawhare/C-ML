#ifndef CML_OPS_IR_INTERNAL_H
#define CML_OPS_IR_INTERNAL_H

#include "ops/uops.h"
#include "ops/ir/ir.h"
#include "ops/ir/intern.h"
#include "tensor/tensor.h"
#include <stdbool.h>

typedef enum {
    FUSION_NONE = 0,
    FUSION_FMA,
    FUSION_NEG_ADD,
    FUSION_EXP_LOG,
    FUSION_MUL_DIV,
    FUSION_SQRT_MUL,
    FUSION_EXP_RECIP,
    FUSION_CHAIN_ELEMENTWISE,
    FUSION_REDUCE_ELEMENTWISE
} FusionType;

typedef struct BroadcastInfo {
    int* broadcast_dims;
    int num_broadcast_dims;
    size_t* broadcast_strides;
} BroadcastInfo;

struct IRNode {
    UOpType type;
    struct IRNode** input_nodes;
    int num_inputs;
    int scratch_idx;
    uint64_t id;
    char* scope;
    char* build_stack;
    void* params;
    FusedElementwiseParams* prologue;
    size_t prologue_len;
    size_t prologue_inner;
    unsigned char gemm_trans;
    struct IRNode* next;

    uint64_t hash;
    int ref_count;

    Tensor** inputs;
    Tensor* output;

    int** input_shapes;
    int* input_ndims;
    int* output_shape;
    int output_ndim;
    DType output_dtype;
    DeviceType output_device;
    BroadcastInfo* broadcast;

    bool requires_grad;
    bool needs_input_grad[8];
    struct IRNode* backward_node;
    struct IRNode* forward_node;
    void* saved_for_backward;

    bool is_executed;
    bool exec_failed;
    bool retire_ready;
    bool grad_released;
    bool grad_inert;
    uint64_t edge_refs;
    uint64_t* edge_refs_ext;
    void* execution_result;

    bool is_used;
    bool is_fused;
    FusionType fusion_type;
    int use_count;
    struct IRNode** users;
    int users_capacity;
    int chain_id;
};

/**
 * Free an unlinked node: leave the CSE table, move the graph's last-result and frontier pointers
 * off it, detach its output tensor, release its storage.
 * @param ir (CMLGraph_t)
 * @param node (struct IRNode*)
 * @return (void)
 */
void cml_ir_destroy_node(CMLGraph_t ir, struct IRNode* node);
/**
 * Hand @p shape to @p node, freeing any shape it already owns.
 * @param node (struct IRNode*)
 * @param shape (int*)
 * @param ndim (int)
 * @return (void)
 */
void cml_ir_set_output_shape(struct IRNode* node, int* shape, int ndim);
/**
 * Give a fused-away node's output to the graph, which frees it at teardown.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (void)
 */
void cml_ir_adopt_detached(CMLGraph_t ir, Tensor* t);

/**
 * Retire executed, materialized nodes that no grad-requiring value can reach.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_ir_retire_executed(CMLGraph_t ir);
void cml_ir_hand_off_edge_refs(struct IRNode* from, struct IRNode* first, struct IRNode* last);

/**
 * Replace a node's input list, freeing the old inputs, producers and recorded input shapes.
 * @param node (struct IRNode*)
 * @param inputs (Tensor**)
 * @param input_nodes (struct IRNode**)
 * @param n (int)
 * @return (void)
 */
void cml_ir_set_inputs(struct IRNode* node, Tensor** inputs, struct IRNode** input_nodes, int n);
void cml_ir_release_grad_graph(struct IRNode* root);

/**
 * Mark the calling thread as inside an executor, so a nested realization never retires nodes.
 * @return (void)
 */
void cml_ir_exec_enter(void);

/**
 * Leave the executor scope entered by cml_ir_exec_enter.
 * @return (void)
 */
void cml_ir_exec_leave(void);

struct CMLGraph {
    IRTarget target;
    struct IRNode* head;
    struct IRNode* tail;
    struct IRNode* last_result;
    struct IRNode* backward_head;
    int node_count;
    uint64_t node_seq;

    bool is_executed;
    bool is_optimized;
    bool retain_executed;
    int retire_watermark;
    bool growth_warned;
    Tensor** execution_results;
    int execution_results_count;
    int execution_results_capacity;

    int tensor_count;
    int tensor_capacity;
    Tensor** tensor_refs;
    int tensor_refs_count;
    int tensor_refs_capacity;

    bool is_decomposed;

    bool has_backward_nodes;
    bool graph_owns_results;
    struct IRNode* decomposed_frontier;

    Tensor** grad_publish_log;
    int grad_publish_count;
    int grad_publish_cap;
    int* grad_publish_index;
    int grad_publish_index_cap;

    Tensor** detached_outputs;
    int detached_count;
    int detached_cap;

    CMLInternTable* intern_table;
    struct CMLCustomNode* custom_nodes;
};

#define CML_FNV_OFFSET_BASIS 0xcbf29ce484222325ULL
#define CML_FNV_PRIME 0x100000001b3ULL

uint64_t cml_fnv1a_bytes(uint64_t hash, const void* data, size_t len);

/**
 * Structural hash of `ir`'s forward graph (ops, shapes, dtypes, wiring, movement and reduce
 * params) for caches that reuse only shape-dependent state; scalar params are left out.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_hash(CMLGraph_t ir);

/**
 * Complete graph hash for caches that reuse compiled code: the structural hash plus every node's
 * params and each leaf input's layout.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_code_hash(CMLGraph_t ir);

/**
 * Record that @p t received a published gradient in @p ir, once per tensor, in first-publish
 * order; returns -1 when out of memory (the tensor is then not recorded).
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (int)
 */
int cml_ir_grad_log_append(CMLGraph_t ir, Tensor* t);

/**
 * Free @p ir's grad-publish log and its index.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
void cml_ir_grad_log_free(CMLGraph_t ir);

void cml_ir_unlink_node(CMLGraph_t ir, struct IRNode* node);

/**
 * Producer of @p node's input @p i, or NULL when that input comes from outside the graph.
 * @param node (const struct IRNode*)
 * @param i (int)
 * @return (struct IRNode*)
 */
struct IRNode* cml_ir_producer(const struct IRNode* node, int i);

/**
 * True when input @p i of @p a and input @p j of @p b read the same value: the same producer, or
 * the same tensor from outside the graph.
 * @param a (const struct IRNode*)
 * @param i (int)
 * @param b (const struct IRNode*)
 * @param j (int)
 * @return (bool)
 */
bool cml_ir_same_input(const struct IRNode* a, int i, const struct IRNode* b, int j);

/**
 * Next unused node id of @p ir.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_next_node_id(CMLGraph_t ir);

/**
 * Format @p node's display name ("t<id>") into @p buf.
 * @param node (const struct IRNode*)
 * @param buf (char*)
 * @param size (size_t)
 * @return (const char*)
 */
const char* cml_ir_node_label(const struct IRNode* node, char* buf, size_t size);

/**
 * Format the display name of @p node's input @p i into @p buf: its producer's name, "in<uid>" for
 * a tensor from outside the graph, or "null".
 * @param node (const struct IRNode*)
 * @param i (int)
 * @param buf (char*)
 * @param size (size_t)
 * @return (const char*)
 */
const char* cml_ir_input_label(const struct IRNode* node, int i, char* buf, size_t size);

/**
 * Repoint every input edge on @p old_node at @p new_node (NULL drops the edges).
 * @param ir (CMLGraph_t)
 * @param old_node (const struct IRNode*)
 * @param new_node (struct IRNode*)
 * @return (void)
 */
void cml_ir_replace_refs(CMLGraph_t ir, const struct IRNode* old_node, struct IRNode* new_node);

/**
 * Splice `new_node` in just before `before`, or at the tail when `before` is
 * NULL or not in the graph.
 * @param ir (CMLGraph_t)
 * @param new_node (struct IRNode*)
 * @param before (struct IRNode*)
 * @return (void)
 */
void cml_ir_insert_before(CMLGraph_t ir, struct IRNode* new_node, struct IRNode* before);

/**
 * Push a module scope name for the graph view (recorded only under VIZ).
 * @param name (const char*)
 * @return (void)
 */
void cml_ir_scope_push(const char* name);
void cml_ir_scope_pop(void);
const char* cml_ir_scope_current(void);

/**
 * Axis-wise lane decomposition: element (o,j,i) of `t` around `dim` lives at
 * (o*count + j)*inner + i.
 * @param t (const Tensor*)
 * @param dim (int)
 * @param outer (size_t*)
 * @param count (size_t*)
 * @param inner (size_t*)
 * @return (void)
 */
void cml_lanes_of(const Tensor* t, int dim, size_t* outer, size_t* count, size_t* inner);

/**
 * Map an output flat index to the matching input flat index under numpy broadcasting.
 * @param inp (const Tensor*)
 * @param out (const Tensor*)
 * @param flat_i (size_t)
 * @return (size_t)
 */
static inline size_t cml_bcast_index(const Tensor* inp, const Tensor* out, size_t flat_i) {
    if (inp->numel == 1)
        return 0;
    if (inp->numel == out->numel)
        return flat_i;
    size_t idx = 0, rem = flat_i, in_stride = 1;
    int ond = out->ndim, ind = inp->ndim;
    for (int d = ond - 1; d >= 0; d--) {
        size_t extent = (size_t)out->shape[d];
        size_t coord  = extent ? rem % extent : 0;
        rem           = extent ? rem / extent : 0;
        int id        = d - (ond - ind);
        if (id >= 0 && id < ind) {
            if (inp->shape[id] > 1)
                idx += coord * in_stride;
            in_stride *= (size_t)inp->shape[id];
        }
    }
    return idx;
}

size_t cml_nonzero_nd(const Tensor* inp, void* out, DType odt, size_t out_numel);

void cml_lane_order(const void* src, DType dt, size_t base, size_t inner, size_t cnt, size_t k,
                    bool desc, size_t* ord);

/**
 * Map flat output index i of a strided slice to its source offset in in; false if out of bounds.
 * @param in (const Tensor*)
 * @param layout (const Tensor*)
 * @param out (const Tensor*)
 * @param sp (const SliceParams*)
 * @param i (size_t)
 * @param src (size_t*)
 * @return (bool)
 */
bool cml_slice_src(const Tensor* in, const Tensor* layout, const Tensor* out, const SliceParams* sp,
                   size_t i, size_t* src);

/**
 * Input coordinate that padding copies to interior-relative coordinate @p c along an axis of extent
 * @p n; -1 when the position holds the fill value.
 * @param mode (PadMode)
 * @param c (int)
 * @param n (int)
 * @return (int)
 */
static inline int cml_pad_source_index(PadMode mode, int c, int n) {
    if (c >= 0 && c < n)
        return c;
    if (mode == PAD_CONSTANT || n == 0)
        return -1;
    if (mode == PAD_REFLECT)
        c = c < 0 ? -c : 2 * n - 2 - c;
    return c < 0 ? 0 : c >= n ? n - 1 : c;
}

const char* uop_type_to_string(UOpType type);
int cpu_execute_node(struct IRNode* node);

#endif
