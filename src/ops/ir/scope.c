#include "ops/ir/scope.h"
#include "ops/ir/internal.h"
#include "ops/ir/schedule.h"
#include "alloc/cml_allocator.h"
#include <stdatomic.h>

struct CMLScope {
    struct IRNode** nodes;
    int num_nodes;
    struct IRNode** owned_nodes;
    CMLPlaceholder* placeholders;
    int num_placeholders;
    int placeholder_cap;
    CMLScope** children;
    int num_children;
    int child_cap;
};

static atomic_int g_scope_global_index = 0;

/**
 * Create a scope over a set of IR nodes (borrowed, not owned).
 * @param nodes (struct IRNode**)
 * @param num_nodes (int)
 * @return (CMLScope*)
 */
CMLScope* cml_scope_create(struct IRNode** nodes, int num_nodes) {
    if (num_nodes < 0)
        return NULL;
    CMLScope* s = (CMLScope*)cml_calloc(1, sizeof(CMLScope));
    if (!s)
        return NULL;
    s->nodes     = nodes;
    s->num_nodes = num_nodes;
    return s;
}

/**
 * Nest a child scope under a parent (recursive structure).
 * @param parent (CMLScope*)
 * @param child (CMLScope*)
 * @return (int)
 */
int cml_scope_add_child(CMLScope* parent, CMLScope* child) {
    if (!parent || !child)
        return -1;
    if (parent->num_children >= parent->child_cap) {
        int ncap      = parent->child_cap ? parent->child_cap * 2 : 4;
        CMLScope** nc = (CMLScope**)cml_realloc(parent->children, (size_t)ncap * sizeof(CMLScope*));
        if (!nc)
            return -1;
        parent->children  = nc;
        parent->child_cap = ncap;
    }
    parent->children[parent->num_children++] = child;
    return 0;
}

/**
 * True if tensor t is produced by a node inside the scope.
 * @param s (const CMLScope*)
 * @param t (const struct Tensor*)
 * @return (int)
 */
static int produced_inside(const CMLScope* s, const struct Tensor* t) {
    for (int i = 0; i < s->num_nodes; i++)
        if (s->nodes[i] && s->nodes[i]->output == t)
            return 1;
    return 0;
}

/**
 * True if tensor t is consumed as an input by some node inside the scope.
 * @param s (const CMLScope*)
 * @param t (const struct Tensor*)
 * @return (int)
 */
static int consumed_inside(const CMLScope* s, const struct Tensor* t) {
    for (int i = 0; i < s->num_nodes; i++) {
        struct IRNode* n = s->nodes[i];
        if (!n)
            continue;
        for (int e = 0; e < n->num_inputs && n->inputs; e++)
            if (n->inputs[e] == t)
                return 1;
    }
    return 0;
}

/**
 * True if a node of parent that is not part of s reads tensor t.
 * @param parent (const CMLScope*)
 * @param s (const CMLScope*)
 * @param t (const struct Tensor*)
 * @return (int)
 */
static int consumed_outside(const CMLScope* parent, const CMLScope* s, const struct Tensor* t) {
    if (!parent)
        return 0;
    for (int i = 0; i < parent->num_nodes; i++) {
        struct IRNode* n = parent->nodes[i];
        if (!n)
            continue;
        int mine = 0;
        for (int j = 0; j < s->num_nodes && !mine; j++)
            mine = s->nodes[j] == n;
        for (int e = 0; !mine && e < n->num_inputs && n->inputs; e++)
            if (n->inputs[e] == t)
                return 1;
    }
    return 0;
}

/**
 * Append a placeholder for buffer t, unless one already exists for it.
 * @param s (CMLScope*)
 * @param t (struct Tensor*)
 * @param is_input (int)
 * @return (int)
 */
static int add_placeholder(CMLScope* s, struct Tensor* t, int is_input) {
    for (int i = 0; i < s->num_placeholders; i++)
        if (s->placeholders[i].buffer == t)
            return 0;
    if (s->num_placeholders >= s->placeholder_cap) {
        int ncap = s->placeholder_cap ? s->placeholder_cap * 2 : 8;
        CMLPlaceholder* np =
            (CMLPlaceholder*)cml_realloc(s->placeholders, (size_t)ncap * sizeof(CMLPlaceholder));
        if (!np)
            return -1;
        s->placeholders    = np;
        s->placeholder_cap = ncap;
    }
    s->placeholders[s->num_placeholders].buffer       = t;
    s->placeholders[s->num_placeholders].global_index = atomic_fetch_add(&g_scope_global_index, 1);
    s->placeholders[s->num_placeholders].is_input     = is_input ? true : false;
    s->num_placeholders++;
    return 0;
}

/**
 * Placeholderize scope; an output is a boundary when nothing inside reads it or a parent node
 * outside it does.
 * @param scope (CMLScope*)
 * @param parent (const CMLScope*)
 * @return (int)
 */
static int placeholderize_within(CMLScope* scope, const CMLScope* parent) {
    for (int c = 0; c < scope->num_children; c++)
        if (placeholderize_within(scope->children[c], scope) != 0)
            return -1;

    scope->num_placeholders = 0;
    for (int i = 0; i < scope->num_nodes; i++) {
        struct IRNode* n = scope->nodes[i];
        if (!n)
            continue;
        for (int e = 0; e < n->num_inputs && n->inputs; e++) {
            struct Tensor* in = n->inputs[e];
            if (in && !produced_inside(scope, in))
                if (add_placeholder(scope, in, 1) != 0)
                    return -1;
        }
        if (n->output &&
            (!consumed_inside(scope, n->output) || consumed_outside(parent, scope, n->output)))
            if (add_placeholder(scope, n->output, 0) != 0)
                return -1;
    }
    return 0;
}

/**
 * Replace every scope boundary buffer with a define_global placeholder, recursing into children
 * first.
 * @param scope (CMLScope*)
 * @return (int)
 */
int cml_scope_placeholderize(CMLScope* scope) {
    if (!scope)
        return -1;
    return placeholderize_within(scope, NULL);
}

/**
 * Child scope i, or NULL when out of range.
 * @param scope (const CMLScope*)
 * @param i (int)
 * @return (const CMLScope*)
 */
const CMLScope* cml_scope_child(const CMLScope* scope, int i) {
    if (!scope || i < 0 || i >= scope->num_children)
        return NULL;
    return scope->children[i];
}

/**
 * Number of placeholders assigned (0 until placeholderize runs).
 * @param scope (const CMLScope*)
 * @return (int)
 */
int cml_scope_num_placeholders(const CMLScope* scope) {
    return scope ? scope->num_placeholders : 0;
}

/**
 * Access a placeholder by index, or NULL.
 * @param scope (const CMLScope*)
 * @param i (int)
 * @return (const CMLPlaceholder*)
 */
const CMLPlaceholder* cml_scope_placeholder(const CMLScope* scope, int i) {
    if (!scope || i < 0 || i >= scope->num_placeholders)
        return NULL;
    return &scope->placeholders[i];
}

/**
 * Count placeholders flagged as scope inputs.
 * @param scope (const CMLScope*)
 * @return (int)
 */
int cml_scope_num_inputs(const CMLScope* scope) {
    if (!scope)
        return 0;
    int c = 0;
    for (int i = 0; i < scope->num_placeholders; i++)
        if (scope->placeholders[i].is_input)
            c++;
    return c;
}

/**
 * Free a scope and, recursively, its children.
 * @param scope (CMLScope*)
 * @return (void)
 */
void cml_scope_free(CMLScope* scope) {
    if (!scope)
        return;
    for (int c = 0; c < scope->num_children; c++)
        cml_scope_free(scope->children[c]);
    cml_free(scope->children);
    cml_free(scope->placeholders);
    cml_free(scope->owned_nodes);
    cml_free(scope);
}

/**
 * Build a scope tree from a schedule, one child per kernel, and placeholderize it.
 * @param sched (const CMLSchedule*)
 * @return (CMLScope*)
 */
CMLScope* cml_scope_from_schedule(const CMLSchedule* sched) {
    if (!sched)
        return NULL;

    int total = 0;
    for (int i = 0; i < sched->num_items; i++)
        if (sched->items[i])
            total += sched->items[i]->num_ops;

    struct IRNode** all =
        (struct IRNode**)cml_calloc((size_t)(total > 0 ? total : 1), sizeof(struct IRNode*));
    if (!all)
        return NULL;
    int w = 0;
    for (int i = 0; i < sched->num_items; i++) {
        CMLScheduleItem* it = sched->items[i];
        if (!it)
            continue;
        for (int o = 0; o < it->num_ops; o++)
            all[w++] = it->ops[o];
    }

    CMLScope* parent = cml_scope_create(all, w);
    if (!parent) {
        cml_free(all);
        return NULL;
    }
    parent->owned_nodes = all;

    for (int i = 0; i < sched->num_items; i++) {
        CMLScheduleItem* it = sched->items[i];
        if (!it || it->num_ops <= 0)
            continue;
        CMLScope* child = cml_scope_create(it->ops, it->num_ops);
        if (!child || cml_scope_add_child(parent, child) != 0) {
            cml_scope_free(child);
            cml_scope_free(parent);
            return NULL;
        }
    }
    if (cml_scope_placeholderize(parent) != 0) {
        cml_scope_free(parent);
        return NULL;
    }
    return parent;
}
