#ifndef CML_OPS_IR_SCOPE_H
#define CML_OPS_IR_SCOPE_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;
struct Tensor;
struct CMLSchedule;

typedef struct CMLPlaceholder {
    struct Tensor* buffer;
    int global_index;
    bool is_input;
} CMLPlaceholder;

typedef struct CMLScope CMLScope;

/**
 * Create a scope over a set of IR nodes (borrowed, not owned).
 * @param nodes struct IRNode**
 * @param num_nodes int
 * @return CMLScope*
 */
CMLScope* cml_scope_create(struct IRNode** nodes, int num_nodes);

/**
 * Nest a child scope under a parent (recursive structure).
 * @param parent CMLScope*
 * @param child CMLScope*
 * @return int
 */
int cml_scope_add_child(CMLScope* parent, CMLScope* child);

/**
 * Replace every boundary buffer with a placeholder; the one generic op.
 * @param scope CMLScope*
 * @return int
 */
int cml_scope_placeholderize(CMLScope* scope);

/**
 * Number of placeholders assigned (0 until placeholderize runs).
 * @param scope const CMLScope*
 * @return int
 */
int cml_scope_num_placeholders(const CMLScope* scope);

/**
 * Child scope i, or NULL when out of range.
 * @param scope const CMLScope*
 * @param i int
 * @return const CMLScope*
 */
const CMLScope* cml_scope_child(const CMLScope* scope, int i);

/**
 * Access a placeholder by index, or NULL.
 * @param scope const CMLScope*
 * @param i int
 * @return const CMLPlaceholder*
 */
const CMLPlaceholder* cml_scope_placeholder(const CMLScope* scope, int i);

/**
 * Count placeholders flagged as scope inputs.
 * @param scope const CMLScope*
 * @return int
 */
int cml_scope_num_inputs(const CMLScope* scope);

/**
 * Build the scope tree of a real schedule (program parent, kernel children).
 * @param sched const struct CMLSchedule*
 * @return CMLScope*
 */
CMLScope* cml_scope_from_schedule(const struct CMLSchedule* sched);

/**
 * Free a scope and, recursively, its children.
 * @param scope CMLScope*
 * @return void
 */
void cml_scope_free(CMLScope* scope);

#ifdef __cplusplus
}
#endif

#endif
