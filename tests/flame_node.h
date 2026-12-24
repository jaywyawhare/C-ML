#ifndef CML_TEST_FLAME_NODE_H
#define CML_TEST_FLAME_NODE_H

#include <stdlib.h>

#include "ops/ir/internal.h"

/**
 * Bare IR node with a one-dim output shape, released with a single free.
 * @param type (UOpType)
 * @param numel (int)
 * @return (struct IRNode*)
 */
static inline struct IRNode* flame_node(UOpType type, int numel) {
    struct IRNode* n = (struct IRNode*)calloc(1, sizeof(struct IRNode) + sizeof(int));
    if (!n)
        return NULL;
    n->type            = type;
    n->output_ndim     = 1;
    n->output_shape    = (int*)(n + 1);
    n->output_shape[0] = numel;
    return n;
}

#endif
