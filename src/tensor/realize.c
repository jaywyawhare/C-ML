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

    if (t->data && !t->owns_data) {
        size_t esz    = cml_dtype_size(t->dtype);
        size_t nbytes = t->numel * esz;
        void* owned   = cml_malloc(nbytes ? nbytes : 1);
        if (!owned)
            return -1;
        bool dense = t->is_contiguous || !t->strides;
        if (dense) {
            memcpy(owned, (const char*)t->data + t->storage_offset * esz, nbytes);
        } else {
            for (size_t i = 0; i < t->numel; i++) {
                size_t off = t->storage_offset, rem = i;
                for (int d = t->ndim - 1; d >= 0; d--) {
                    off += (rem % (size_t)t->shape[d]) * t->strides[d];
                    rem /= (size_t)t->shape[d];
                }
                memcpy((char*)owned + i * esz, (const char*)t->data + off * esz, esz);
            }
            size_t* strides = compute_contiguous_strides(t->shape, t->ndim);
            if (!strides) {
                cml_free(owned);
                return -1;
            }
            cml_free(t->strides);
            t->strides       = strides;
            t->is_contiguous = true;
        }
        t->data           = owned;
        t->owns_data      = true;
        t->storage_offset = 0;
        tensor_storage_release(t);
    }

    if (t->ir_node) {
        t->ir_node->output = NULL;
        t->ir_node         = NULL;
    } else {
        cml_ir_disown_detached(t);
    }
    t->ir_context = NULL;

    return 0;
}
