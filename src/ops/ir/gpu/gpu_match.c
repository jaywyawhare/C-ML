#include "ops/ir/gpu/gpu_match.h"
#include "ops/ir/internal.h"

/**
 * True when reading `in` at flat index `i % in->numel` equals broadcasting it to `out`.
 * @param in const Tensor*
 * @param out const Tensor*
 * @return bool
 */
bool cml_gpu_modulo_bcast_ok(const Tensor* in, const Tensor* out) {
    return in && out && in->numel > 0 &&
           (in->numel == 1 || in->numel == out->numel ||
            tensor_trailing_bcast_numel(in->shape, in->ndim, out->shape, out->ndim) == in->numel);
}

/**
 * True if `t` is pinned or a node after `from` other than `skip` reads it.
 * @param from struct IRNode*
 * @param t const Tensor*
 * @param skip struct IRNode*
 * @return bool
 */
static bool used_later(struct IRNode* from, const Tensor* t, struct IRNode* skip) {
    if (t->external_refs > 0)
        return true;
    for (struct IRNode* n = from->next; n; n = n->next) {
        if (n == skip)
            continue;
        for (int i = 0; i < n->num_inputs; i++)
            if (n->inputs[i] == t)
                return true;
    }
    return false;
}

/**
 * Match matmul -> add(bias) -> relu that one fused kernel may replace; returns the bias or NULL.
 * @param mm struct IRNode*
 * @param add struct IRNode**
 * @param relu struct IRNode**
 * @return Tensor*
 */
Tensor* cml_gpu_match_matmul_bias_relu(struct IRNode* mm, struct IRNode** add,
                                       struct IRNode** relu) {
    if (!mm || mm->type != UOP_MATMUL || mm->num_inputs < 2 || !mm->output)
        return NULL;
    Tensor* mm_out   = mm->output;
    struct IRNode* a = mm->next;
    struct IRNode* r = a ? a->next : NULL;
    if (!r || a->type != UOP_ADD || a->is_executed || a->num_inputs != 2 || !a->output ||
        r->type != UOP_RELU || r->is_executed || r->num_inputs != 1 || !r->output ||
        a->inputs[0] == a->inputs[1] || (a->inputs[0] != mm_out && a->inputs[1] != mm_out) ||
        r->inputs[0] != a->output)
        return NULL;
    Tensor* bias = a->inputs[0] == mm_out ? a->inputs[1] : a->inputs[0];
    if (!bias || mm_out->ndim != 2 || mm_out->dtype != DTYPE_FLOAT32 ||
        bias->dtype != DTYPE_FLOAT32 || r->output->dtype != DTYPE_FLOAT32 ||
        a->output->numel != mm_out->numel || r->output->numel != mm_out->numel || bias->ndim < 1 ||
        bias->shape[bias->ndim - 1] != mm_out->shape[1] ||
        bias->numel != (size_t)mm_out->shape[1] || used_later(mm, mm_out, a) ||
        used_later(mm, a->output, r))
        return NULL;
    *add  = a;
    *relu = r;
    return bias;
}

/**
 * True for whole-tensor reductions (sum, mean, max, min, prod).
 * @param type (UOpType)
 * @return (bool)
 */
bool cml_gpu_is_full_reduce(UOpType type) {
    return type == UOP_SUM || type == UOP_MEAN || type == UOP_MAX_REDUCE ||
           type == UOP_MIN_REDUCE || type == UOP_PROD;
}

/**
 * True for ops that only change tensor metadata.
 * @param type (UOpType)
 * @return (bool)
 */
bool cml_gpu_is_view_op(UOpType type) {
    return type == UOP_RESHAPE || type == UOP_EXPAND || type == UOP_PERMUTE || type == UOP_STRIDE ||
           type == UOP_SLICE;
}
