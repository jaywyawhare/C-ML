#ifndef CML_OPS_IR_SCOPE_H
#define CML_OPS_IR_SCOPE_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;
struct Tensor;
struct CMLSchedule;

/* Scopes instead of kernels.
 *
 * Hotz's direction for the scheduler: "there shouldn't be a thing called a
 * kernel anymore" -- a kernel is just a scope over a set of ops, and the one
 * generic operation is replacing a buffer that crosses the scope boundary with a
 * placeholder (a define_global), applied recursively at every level. A single
 * fused kernel and the whole graph are then the same kind of object, handled by
 * the same code. This models that: a CMLScope is a set of IR nodes plus the
 * placeholders for the buffers crossing its boundary, it nests, and
 * cml_scope_placeholderize() is the one mechanism that works identically on a
 * two-op scope and on the entire program. It analyses the graph; it does not
 * rewrite the live scheduler. */

typedef struct CMLPlaceholder {
    struct Tensor* buffer; /* the boundary buffer this placeholder stands for */
    int global_index;      /* stable define_global slot */
    bool is_input;         /* produced outside the scope (else a scope output) */
} CMLPlaceholder;

typedef struct CMLScope CMLScope;

/**
 * @brief Create a scope over a set of IR nodes (borrowed, not owned).
 * @param nodes struct IRNode**
 * @param num_nodes int
 * @return CMLScope*
 */
CMLScope* cml_scope_create(struct IRNode** nodes, int num_nodes);

/**
 * @brief Nest a child scope under a parent (recursive structure).
 * @param parent CMLScope*
 * @param child CMLScope*
 * @return int
 */
int cml_scope_add_child(CMLScope* parent, CMLScope* child);

/**
 * @brief Replace every boundary buffer with a placeholder; the one generic op.
 * @param scope CMLScope*
 * @return int
 */
int cml_scope_placeholderize(CMLScope* scope);

/**
 * @brief Number of placeholders assigned (0 until placeholderize runs).
 * @param scope const CMLScope*
 * @return int
 */
int cml_scope_num_placeholders(const CMLScope* scope);

/**
 * @brief Access a placeholder by index, or NULL.
 * @param scope const CMLScope*
 * @param i int
 * @return const CMLPlaceholder*
 */
const CMLPlaceholder* cml_scope_placeholder(const CMLScope* scope, int i);

/**
 * @brief Count placeholders flagged as scope inputs.
 * @param scope const CMLScope*
 * @return int
 */
int cml_scope_num_inputs(const CMLScope* scope);

/**
 * @brief Build the scope tree of a real schedule (program parent, kernel children).
 * @param sched const struct CMLSchedule*
 * @return CMLScope*
 */
CMLScope* cml_scope_from_schedule(const struct CMLSchedule* sched);

/**
 * @brief Free a scope and, recursively, its children.
 * @param scope CMLScope*
 * @return void
 */
void cml_scope_free(CMLScope* scope);

#ifdef __cplusplus
}
#endif

#endif
