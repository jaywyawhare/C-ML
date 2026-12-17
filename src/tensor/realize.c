#include "tensor/realize.h"
#include "ops/ir/execution.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "core/logging.h"
#include "tensor/tensor.h"
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Execute the graph up to @p t and detach it with owned storage; 0 on success.
 * @param t (Tensor*)
 * @return (int)
 */
int tensor_realize(Tensor* t) {
    if (!t)
        return -1;

    if (!t->ir_node && !t->ir_context && t->data)
        return 0;

    int ret = tensor_ensure_executed(t);
    if (ret != 0)
        return ret;

    if (tensor_make_owned_contiguous(t) != 0)
        return -1;

    if (t->ir_node) {
        t->ir_node->output = NULL;
        t->ir_node         = NULL;
    } else {
        cml_ir_disown_detached(t);
    }
    t->ir_context = NULL;

    return 0;
}
