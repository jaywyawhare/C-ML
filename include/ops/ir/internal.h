#ifndef CML_OPS_IR_INTERNAL_H
#define CML_OPS_IR_INTERNAL_H

#include "ops/uops.h"
#include "ops/ir/ir.h"
#include "ops/ir/intern.h"
#include "tensor/tensor.h"
#include "backend/threadpool.h"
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
 * Free an unlinked node and drop every reference the graph and its output tensor hold to it.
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
 * Replace a node's input list, freeing the old inputs and producers.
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

#define CML_IR_SCALAR_SLOTS 64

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
    size_t retire_bytes;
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
    struct IRNode* settled;

    Tensor** grad_publish_log;
    int grad_publish_count;
    int grad_publish_cap;
    int* grad_publish_index;
    int grad_publish_index_cap;

    Tensor** detached_outputs;
    int detached_count;
    int detached_cap;

    CMLInternTable* intern_table;
    Tensor* scalars[CML_IR_SCALAR_SLOTS];
    struct CMLCustomNode* custom_nodes;
};

#define CML_FNV_OFFSET_BASIS 0xcbf29ce484222325ULL
#define CML_FNV_PRIME 0x100000001b3ULL

uint64_t cml_fnv1a_bytes(uint64_t hash, const void* data, size_t len);

/**
 * Hash of a graph's ops, shapes, dtypes and wiring; leaves out scalar parameters.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_hash(CMLGraph_t ir);

/**
 * Hash of a graph including all op parameters and leaf layouts, for caches of compiled code.
 * @param ir (CMLGraph_t)
 * @return (uint64_t)
 */
uint64_t cml_ir_graph_code_hash(CMLGraph_t ir);

/**
 * Record once, in first-publish order, that a tensor received a gradient in this graph.
 * @param ir (CMLGraph_t)
 * @param t (Tensor*)
 * @return (int) - 0 on success, -1 when out of memory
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
 * First node still to execute, or NULL; every node before it already ran.
 * @param ir (CMLGraph_t)
 * @param before (struct IRNode**) - receives the preceding node, may be NULL
 * @return (struct IRNode*)
 */
struct IRNode* cml_ir_first_pending(CMLGraph_t ir, struct IRNode** before);

/**
 * Make the next search for pending nodes start from the head; call after un-executing a result.
 * @param ir (CMLGraph_t) - may be NULL
 * @return (void)
 */
void cml_ir_unsettle(CMLGraph_t ir);

/**
 * Producer of @p node's input @p i, or NULL when that input comes from outside the graph.
 * @param node (const struct IRNode*)
 * @param i (int)
 * @return (struct IRNode*)
 */
struct IRNode* cml_ir_producer(const struct IRNode* node, int i);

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
 * Format the display name of a node's input: its producer's name, "in<uid>" or "null".
 * @param node (const struct IRNode*)
 * @param i (int)
 * @param buf (char*) - receives the name
 * @param size (size_t)
 * @return (const char*) - buf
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
 * Insert a node into the graph.
 * @param ir (CMLGraph_t)
 * @param new_node (struct IRNode*)
 * @param before (struct IRNode*) - next node; NULL or a node outside the graph appends at the tail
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
 * Split a shape around an axis: element (o, j, i) lives at (o*count + j)*inner + i.
 * @param t (const Tensor*)
 * @param dim (int)
 * @param outer (size_t*) - receives the product of the dims before dim
 * @param count (size_t*) - receives the size of dim
 * @param inner (size_t*) - receives the product of the dims after dim
 * @return (void)
 */
void cml_lanes_of(const Tensor* t, int dim, size_t* outer, size_t* count, size_t* inner);

/**
 * Compute contiguous row-major strides for an n-d shape, in elements.
 * @param shape (const int*)
 * @param ndim (int)
 * @param st (size_t*)
 * @return (void)
 */
void cml_strides_nd(const int* shape, int ndim, size_t* st);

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

/**
 * Free a Conv2DParams and the arrays it owns.
 * @param p (Conv2DParams*) - may be NULL
 * @return (void)
 */
void cml_conv2d_params_free(Conv2DParams* p);

size_t cml_nonzero_nd(const Tensor* inp, void* out, DType odt, size_t out_numel);

/**
 * Input coordinate that padding reads for a position along one axis.
 * @param mode (PadMode)
 * @param c (int) - position relative to the start of the input
 * @param n (int) - input extent
 * @return (int) - -1 when the position holds the fill value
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

typedef struct {
    uint64_t bits;
    size_t at;
} CMLSortKey;

/**
 * Stable ascending sort by bits: insertion for short runs, else a radix pass per differing byte.
 * @param keys (CMLSortKey*) sorted in place
 * @param scratch (CMLSortKey*) room for @p n keys
 * @param n (size_t)
 * @return (void)
 */
void cml_sort_keys(CMLSortKey* keys, CMLSortKey* scratch, size_t n);

typedef enum { CML_INDEX_CHECK, CML_INDEX_SKIP, CML_INDEX_TRUNCATE } CMLIndexRule;

typedef void (*CMLIndexVisit)(void* user, const int* at, size_t into, size_t from, size_t along,
                              size_t step, size_t n);

/**
 * Walk an index tensor in parallel, visiting the rows of each lane in row-major order.
 * @param index (const Tensor*)
 * @param dim (int) - axis the positions run along
 * @param into_shape (const int*) - dense shape of the indexed side
 * @param from_shape (const int*) - dense shape of the row side; coordinates past it are skipped
 * @param rule (CMLIndexRule) - stop at positions out of range, or pass them as -1
 * @param ordered (bool) - never split a lane, as visits that write cells need
 * @param visit (CMLIndexVisit) - pairs cell into + i * step + at[i] * along with from + i
 * @param user (void*)
 * @return (bool) false when a checked walk met a position out of range
 */
bool cml_index_walk(const Tensor* index, int dim, const int* into_shape, const int* from_shape,
                    CMLIndexRule rule, bool ordered, CMLIndexVisit visit, void* user);

/**
 * Read the element at each index position along an axis into a dense buffer shaped like index.
 * @param src (const void*) - dense elements
 * @param shape (const int*) - shape of src, of the same rank as index
 * @param index (const Tensor*)
 * @param dim (int)
 * @param esz (size_t)
 * @param out (void*)
 * @return (bool) false when a position is out of range
 */
bool cml_take_along(const void* src, const int* shape, const Tensor* index, int dim, size_t esz,
                    void* out);

/**
 * Give a view output its own contiguous buffer before it is written; NULL if out of memory.
 * @param out (Tensor*)
 * @param in_data (const float*)
 * @return (float*)
 */
float* cml_unview_output(Tensor* out, const float* in_data);

/**
 * Run a scatter, one-dimensional gather, sort or small repeat on dense operands.
 * @param node (const struct IRNode*)
 * @param out (Tensor*)
 * @return (bool) false when the general kernels must handle the node
 */
bool cml_exec_indexed(const struct IRNode* node, Tensor* out);

const char* uop_type_to_string(UOpType type);
int cpu_execute_node(struct IRNode* node);

#endif
