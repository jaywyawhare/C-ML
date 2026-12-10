#include "ops/ir/pattern_matcher.h"
#include "ops/ir/tree_automaton.h"
#include "ops/ir/internal.h"
#include "ops/ir/intern.h"
#include "ops/ir/rewrite_trace.h"
#include "ops/uops.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "tensor/dtype_access.h"

/**
 * Monotonic microsecond clock for per-match rewrite timing.
 * @return (double)
 */
static double rw_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/**
 * Record a capture in a CMLMatchResult.
 * Returns 0 on success, -1 if the capture table is full.
 * @param result (CMLMatchResult*)
 * @param name (const char*)
 * @param node (struct IRNode*)
 * @return (int)
 */
static int record_capture(CMLMatchResult* result, const char* name, struct IRNode* node) {
    if (!result || !name || !node)
        return -1;
    if (result->num_captures >= CML_PATTERN_MAX_CAPTURES)
        return -1;

    for (int i = 0; i < result->num_captures; i++) {
        if (strcmp(result->captures[i].name, name) == 0) {
            return (result->captures[i].node == node) ? 0 : -1;
        }
    }

    CMLCaptureEntry* e = &result->captures[result->num_captures];
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->node = node;
    result->num_captures++;
    return 0;
}

/**
 * Recursively test whether @p pattern matches @p node, recording captures into @p result.
 * @param ir (CMLGraph_t)
 * @param pattern (const CMLPatternNode*)
 * @param node (struct IRNode*)
 * @param result (CMLMatchResult*)
 * @return (bool)
 */
bool cml_pattern_match(CMLGraph_t ir, const CMLPatternNode* pattern, struct IRNode* node,
                       CMLMatchResult* result) {
    if (!pattern || !node)
        return false;

    switch (pattern->kind) {
    case CML_PAT_ANY:
        return true;

    case CML_PAT_OP_ANY:
        return node->type == pattern->op_type;

    case CML_PAT_CAPTURE:
        return record_capture(result, pattern->capture_name, node) == 0;

    case CML_PAT_CONST:
        return cml_pattern_match_const(node, pattern->const_val);

    case CML_PAT_OP: {
        if (node->type != pattern->op_type)
            return false;

        if (pattern->num_inputs != node->num_inputs)
            return false;

        for (int i = 0; i < pattern->num_inputs; i++) {
            if (!pattern->inputs[i])
                return false;

            struct IRNode* producer = cml_ir_producer(node, i);
            if (!producer)
                return false;

            if (!cml_pattern_match(ir, pattern->inputs[i], producer, result))
                return false;
        }
        return true;
    }

    default:
        return false;
    }
}

/**
 * Build an OP pattern node matching @p type with @p num_inputs sub-patterns.
 * @param type (UOpType)
 * @param inputs (CMLPatternNode**)
 * @param num_inputs (int)
 * @return (CMLPatternNode*)
 */
CMLPatternNode* cml_pattern_op(UOpType type, CMLPatternNode** inputs, int num_inputs) {
    if (num_inputs < 0 || num_inputs > CML_PATTERN_MAX_INPUTS)
        return NULL;

    CMLPatternNode* p = cml_calloc(1, sizeof(CMLPatternNode));
    if (!p)
        return NULL;

    p->kind       = CML_PAT_OP;
    p->op_type    = type;
    p->num_inputs = num_inputs;

    for (int i = 0; i < num_inputs; i++) {
        p->inputs[i] = inputs ? inputs[i] : NULL;
    }
    return p;
}

CMLPatternNode* cml_pattern_op_any(UOpType type) {
    CMLPatternNode* p = cml_calloc(1, sizeof(CMLPatternNode));
    if (!p)
        return NULL;

    p->kind       = CML_PAT_OP_ANY;
    p->op_type    = type;
    p->num_inputs = 0;
    return p;
}

/**
 * Build a capture pattern that matches any node and binds it to @p name.
 * @param name (const char*)
 * @return (CMLPatternNode*)
 */
CMLPatternNode* cml_pattern_capture(const char* name) {
    if (!name)
        return NULL;

    CMLPatternNode* p = cml_calloc(1, sizeof(CMLPatternNode));
    if (!p)
        return NULL;

    p->kind = CML_PAT_CAPTURE;
    strncpy(p->capture_name, name, sizeof(p->capture_name) - 1);
    p->capture_name[sizeof(p->capture_name) - 1] = '\0';
    p->num_inputs                                = 0;
    return p;
}

/**
 * Build a wildcard pattern that matches any node.
 * @return (CMLPatternNode*)
 */
CMLPatternNode* cml_pattern_any(void) {
    CMLPatternNode* p = cml_calloc(1, sizeof(CMLPatternNode));
    if (!p)
        return NULL;

    p->kind       = CML_PAT_ANY;
    p->num_inputs = 0;
    return p;
}

/**
 * Build a pattern that matches a UOP_FILL node of a specific constant value.
 * @param value (float)
 * @return (CMLPatternNode*)
 */
CMLPatternNode* cml_pattern_const(float value) {
    CMLPatternNode* p = cml_calloc(1, sizeof(CMLPatternNode));
    if (!p)
        return NULL;
    p->kind      = CML_PAT_CONST;
    p->const_val = value;
    return p;
}

/**
 * True if @p node is a UOP_FILL whose value equals @p value (within epsilon).
 * @param node (const struct IRNode*)
 * @param value (float)
 * @return (bool)
 */
bool cml_pattern_match_const(const struct IRNode* node, float value) {
    if (!node || node->type != UOP_FILL || !node->params)
        return false;
    const FillParams* fp = (const FillParams*)node->params;
    float diff           = fp->value - value;
    if (diff < 0)
        diff = -diff;
    return diff < 1e-7f;
}

/**
 * Recursively free a pattern tree.
 * @param node (CMLPatternNode*)
 * @return (void)
 */
void cml_pattern_free(CMLPatternNode* node) {
    if (!node)
        return;

    for (int i = 0; i < node->num_inputs; i++) {
        cml_pattern_free(node->inputs[i]);
    }
    cml_free(node);
}

/**
 * Allocate an empty rewrite-rule registry.
 * @return (CMLRewriteRegistry*)
 */
CMLRewriteRegistry* cml_rewrite_registry_create(void) {
    CMLRewriteRegistry* reg = cml_calloc(1, sizeof(CMLRewriteRegistry));
    return reg;
}

/**
 * Free a registry and the patterns it owns (emit fns and names are borrowed).
 * @param reg (CMLRewriteRegistry*)
 * @return (void)
 */
void cml_rewrite_registry_free(CMLRewriteRegistry* reg) {
    if (!reg)
        return;

    for (int i = 0; i < reg->num_rules; i++) {
        cml_pattern_free(reg->rules[i].pattern);
    }
    cml_free(reg);
}

/**
 * Register a rewrite rule, keeping rules sorted by descending priority.
 * @param reg (CMLRewriteRegistry*)
 * @param pattern (CMLPatternNode*)
 * @param emit (CMLEmitFn)
 * @param priority (int)
 * @param name (const char*)
 * @return (int)
 */
int cml_rewrite_register(CMLRewriteRegistry* reg, CMLPatternNode* pattern, CMLEmitFn emit,
                         int priority, const char* name) {
    if (!reg || !pattern)
        return -1;
    if (reg->num_rules >= CML_REWRITE_MAX_RULES) {
        LOG_ERROR("Rewrite registry full (%d rules)", CML_REWRITE_MAX_RULES);
        return -1;
    }

    int idx = reg->num_rules;
    for (int i = 0; i < reg->num_rules; i++) {
        if (priority > reg->rules[i].priority) {
            idx = i;
            break;
        }
    }

    if (idx < reg->num_rules) {
        memmove(&reg->rules[idx + 1], &reg->rules[idx],
                (size_t)(reg->num_rules - idx) * sizeof(CMLRewriteRule));
    }

    reg->rules[idx].pattern  = pattern;
    reg->rules[idx].emit     = emit;
    reg->rules[idx].priority = priority;
    reg->rules[idx].name     = name;
    reg->num_rules++;
    return 0;
}

/**
 * Run @p rule's emitter on @p match and splice the replacement in for the matched root, which
 * is freed along with its output tensor binding. Returns true if the graph changed.
 * @param ir (CMLGraph_t)
 * @param rule (const CMLRewriteRule*)
 * @param match (const CMLMatchResult*)
 * @return (bool)
 */
bool cml_rewrite_fire(CMLGraph_t ir, const CMLRewriteRule* rule, const CMLMatchResult* match) {
    struct IRNode* node        = match->matched_root;
    bool trace                 = cml_rewrite_trace_enabled();
    const char* op_name        = trace ? uop_type_to_string(node->type) : NULL;
    double t0                  = trace ? rw_now_us() : 0.0;
    struct IRNode* replacement = rule->emit(ir, match);
    if (!replacement || replacement == node)
        return false;

    if (!replacement->id)
        replacement->id = cml_ir_next_node_id(ir);
    if (trace) {
        char from_name[32], to_name[32];
        cml_rewrite_trace_record(
            rule->name, op_name, cml_ir_node_label(node, from_name, sizeof(from_name)),
            cml_ir_node_label(replacement, to_name, sizeof(to_name)), rw_now_us() - t0);
    }

    struct IRNode* scan = ir->head;
    while (scan && scan != replacement)
        scan = scan->next;
    if (!scan)
        cml_ir_insert_before(ir, replacement, node);

    cml_ir_replace_refs(ir, node, replacement);
    cml_ir_hand_off_edge_refs(node, replacement, replacement);

    cml_ir_unlink_node(ir, node);
    cml_ir_destroy_node(ir, node);
    return true;
}

/**
 * Apply registered rules to @p ir (automaton-accelerated when possible, else
 * iterative linear matching); returns the total number of rewrites performed.
 * @param reg (CMLRewriteRegistry*)
 * @param ir (CMLGraph_t)
 * @param max_iterations (int)
 * @return (int)
 */
int cml_rewrite_apply(CMLRewriteRegistry* reg, CMLGraph_t ir, int max_iterations) {
    if (!reg || !ir)
        return -1;
    if (reg->num_rules == 0)
        return 0;

    CMLAutomaton* aut = cml_automaton_compile(reg);
    if (aut) {
        int result = cml_automaton_rewrite(aut, ir);
        cml_automaton_free(aut);
        return result;
    }

    int max_iter       = (max_iterations > 0) ? max_iterations : CML_REWRITE_DEFAULT_MAX_ITER;
    int total_rewrites = 0;
    bool converged     = false;

    for (int iter = 0; iter < max_iter; iter++) {
        int rewrites_this_pass = 0;

        struct IRNode* node = ir->head;
        while (node) {
            struct IRNode* next_node = node->next;
            bool matched             = false;

            for (int r = 0; r < reg->num_rules && !matched; r++) {
                CMLRewriteRule* rule = &reg->rules[r];

                CMLMatchResult result;
                memset(&result, 0, sizeof(result));
                result.matched_root = node;

                if (cml_pattern_match(ir, rule->pattern, node, &result) &&
                    cml_rewrite_fire(ir, rule, &result)) {
                    rewrites_this_pass++;
                    matched = true;
                }
            }

            node = next_node;
        }

        total_rewrites += rewrites_this_pass;

        if (rewrites_this_pass == 0) {
            converged = true;
            break;
        }
    }

    if (!converged)
        LOG_WARNING("rewrite stalled: no fixed point after %d iterations (%d rewrites); rule set "
                    "may be oscillating",
                    max_iter, total_rewrites);

    return total_rewrites;
}

/** Create a standalone UOP_FILL node of @p value, taking its shape from @p shape_donor. */
static struct IRNode* make_fill_node(CMLGraph_t ir, float value, struct IRNode* shape_donor) {
    struct IRNode* node = cml_calloc(1, sizeof(struct IRNode));
    if (!node)
        return NULL;

    node->type       = UOP_FILL;
    node->num_inputs = 0;
    node->id         = cml_ir_next_node_id(ir);
    node->next       = NULL;

    FillParams* fp = cml_malloc(sizeof(FillParams));
    if (!fp) {
        cml_free(node);
        return NULL;
    }

    fp->value  = value;
    fp->dtype  = (shape_donor && shape_donor->output) ? shape_donor->output->dtype : DTYPE_FLOAT32;
    fp->device = (shape_donor && shape_donor->output) ? shape_donor->output->device : DEVICE_CPU;

    if (shape_donor && shape_donor->output_shape && shape_donor->output_ndim > 0) {
        fp->ndim           = shape_donor->output_ndim;
        fp->shape          = tensor_shape_copy(shape_donor->output_shape, fp->ndim);
        node->output_shape = tensor_shape_copy(shape_donor->output_shape, fp->ndim);
        node->output_ndim  = fp->ndim;
    } else {
        fp->ndim  = 1;
        fp->shape = cml_malloc(sizeof(int));
        if (fp->shape)
            fp->shape[0] = 1;
        node->output_ndim  = 1;
        node->output_shape = cml_malloc(sizeof(int));
        if (node->output_shape)
            node->output_shape[0] = 1;
    }

    node->params = fp;
    return node;
}

/**
 * @brief True when @p x can stand in for @p root: same output shape (no broadcast) and dtype.
 * @param x const struct IRNode* candidate replacement
 * @param root const struct IRNode* node being replaced
 * @return bool
 */
static bool same_result_type(const struct IRNode* x, const struct IRNode* root) {
    if (!x || !root || x->output_ndim != root->output_ndim)
        return false;
    if (root->output_ndim > 0) {
        if (!x->output_shape || !root->output_shape)
            return false;
        for (int i = 0; i < root->output_ndim; i++)
            if (x->output_shape[i] != root->output_shape[i])
                return false;
    }
    if (x->output && root->output && x->output->dtype != root->output->dtype)
        return false;
    return true;
}

/** x * 1 -> x: return the non-constant operand. */
static struct IRNode* emit_mul_one(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_MUL || root->num_inputs != 2)
        return NULL;

    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    if (!lhs || !rhs)
        return NULL;

    if (cml_pattern_match_const(rhs, 1.0f) && same_result_type(lhs, root))
        return lhs;
    if (cml_pattern_match_const(lhs, 1.0f) && same_result_type(rhs, root))
        return rhs;
    return NULL;
}

/**
 * @brief x + z == x bit-exactly: always for integer x, for floats only when z is -0 (-0 + +0 is
 * +0).
 * @param zero const struct IRNode* the FILL(+-0) operand
 * @param x const struct IRNode* the other operand
 * @return bool
 */
static bool add_zero_is_identity(const struct IRNode* zero, const struct IRNode* x) {
    const FillParams* fp = (const FillParams*)zero->params;
    if (x->output && !cml_dtype_is_float(x->output->dtype))
        return true;
    return fp && fp->value == 0.0f && signbit(fp->value);
}

/** x + 0 -> x: return the non-zero operand. */
static struct IRNode* emit_add_zero(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_ADD || root->num_inputs != 2)
        return NULL;

    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    if (!lhs || !rhs)
        return NULL;

    if (cml_pattern_match_const(rhs, 0.0f) && same_result_type(lhs, root) &&
        add_zero_is_identity(rhs, lhs))
        return lhs;
    if (cml_pattern_match_const(lhs, 0.0f) && same_result_type(rhs, root) &&
        add_zero_is_identity(lhs, rhs))
        return rhs;
    return NULL;
}

/** x - x -> FILL(0): disabled, since inf - inf and NaN - NaN are NaN, not 0. */
static struct IRNode* emit_sub_self(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    (void)m;
    return NULL;
}

/** exp(log(x)) -> x: disabled, since exp(log(x)) is NaN for x < 0. */
static struct IRNode* emit_exp_log(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    (void)m;
    return NULL;
}

/** neg(neg(x)) -> x. */
static struct IRNode* emit_neg_neg(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_NEG || root->num_inputs != 1)
        return NULL;

    struct IRNode* inner = cml_ir_producer(root, 0);
    if (!inner || inner->type != UOP_NEG || inner->num_inputs != 1)
        return NULL;

    struct IRNode* x = cml_ir_producer(inner, 0);
    return x;
}

static struct IRNode* emit_relu6_relu6(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_RELU6 || root->num_inputs != 1)
        return NULL;

    struct IRNode* inner = cml_ir_producer(root, 0);
    if (!inner || inner->type != UOP_RELU6)
        return NULL;

    return inner;
}

/**
 * Extract the fill value from a FILL node, return false if not FILL
 * @param node (struct IRNode*)
 * @param out (float*)
 * @return (bool)
 */
static bool get_fill_value(struct IRNode* node, float* out) {
    if (!node || node->type != UOP_FILL || !node->params)
        return false;
    FillParams* fp = (FillParams*)node->params;
    *out           = fp->value;
    return true;
}

/** Constant-fold FILL(a) + FILL(b) -> FILL(a+b). */
static struct IRNode* emit_fold_add(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_ADD || root->num_inputs != 2)
        return NULL;
    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    float a, b;
    if (!get_fill_value(lhs, &a) || !get_fill_value(rhs, &b))
        return NULL;
    return make_fill_node(ir, a + b, root);
}

/** Constant-fold FILL(a) - FILL(b) -> FILL(a-b). */
static struct IRNode* emit_fold_sub(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_SUB || root->num_inputs != 2)
        return NULL;
    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    float a, b;
    if (!get_fill_value(lhs, &a) || !get_fill_value(rhs, &b))
        return NULL;
    return make_fill_node(ir, a - b, root);
}

/** Constant-fold FILL(a) * FILL(b) -> FILL(a*b). */
static struct IRNode* emit_fold_mul(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_MUL || root->num_inputs != 2)
        return NULL;
    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    float a, b;
    if (!get_fill_value(lhs, &a) || !get_fill_value(rhs, &b))
        return NULL;
    return make_fill_node(ir, a * b, root);
}

/** Constant-fold FILL(a) / FILL(b) -> FILL(a/b), skipping div-by-zero. */
static struct IRNode* emit_fold_div(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_DIV || root->num_inputs != 2)
        return NULL;
    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    float a, b;
    if (!get_fill_value(lhs, &a) || !get_fill_value(rhs, &b))
        return NULL;
    if (b == 0.0f)
        return NULL;
    return make_fill_node(ir, a / b, root);
}

/** Constant-fold NEG(FILL(a)) -> FILL(-a). */
static struct IRNode* emit_fold_neg(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_NEG || root->num_inputs != 1)
        return NULL;
    struct IRNode* inner = cml_ir_producer(root, 0);
    float a;
    if (!get_fill_value(inner, &a))
        return NULL;
    return make_fill_node(ir, -a, root);
}

/** x * 2 -> x + x. */
static struct IRNode* emit_mul_two(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_MUL || root->num_inputs != 2)
        return NULL;
    struct IRNode* lhs = cml_ir_producer(root, 0);
    struct IRNode* rhs = cml_ir_producer(root, 1);
    if (!lhs || !rhs)
        return NULL;

    struct IRNode* x = NULL;
    if (cml_pattern_match_const(rhs, 2.0f))
        x = lhs;
    else if (cml_pattern_match_const(lhs, 2.0f))
        x = rhs;
    if (!x)
        return NULL;

    struct IRNode* node = cml_calloc(1, sizeof(struct IRNode));
    if (!node)
        return NULL;
    node->type        = UOP_ADD;
    node->num_inputs  = 2;
    node->input_nodes = cml_malloc(2 * sizeof(struct IRNode*));
    if (!node->input_nodes) {
        cml_free(node);
        return NULL;
    }
    node->input_nodes[0] = x;
    node->input_nodes[1] = x;
    node->id             = cml_ir_next_node_id(ir);
    node->output_ndim    = root->output_ndim;
    if (root->output_shape && root->output_ndim > 0)
        node->output_shape = tensor_shape_copy(root->output_shape, root->output_ndim);
    return node;
}

/** x * 0 -> FILL(0): disabled, since NaN*0 and inf*0 are NaN and -x*0 is -0. */
static struct IRNode* emit_mul_zero(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    (void)m;
    return NULL;
}

/** x / c -> x * (1/c) for constant c, skipping c in {0, 1}. */
static struct IRNode* emit_div_const(CMLGraph_t ir, const CMLMatchResult* m) {
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_DIV || root->num_inputs != 2)
        return NULL;
    struct IRNode* rhs = cml_ir_producer(root, 1);
    float b;
    if (!get_fill_value(rhs, &b))
        return NULL;
    if (b == 0.0f || b == 1.0f || !isfinite(b))
        return NULL;
    int bexp;
    if (fabsf(frexpf(b, &bexp)) != 0.5f || !isfinite(1.0f / b) || 1.0f / b == 0.0f)
        return NULL;

    struct IRNode* recip_node = make_fill_node(ir, 1.0f / b, root);
    if (!recip_node)
        return NULL;

    cml_ir_insert_before(ir, recip_node, root);

    struct IRNode* mul_node = cml_calloc(1, sizeof(struct IRNode));
    if (!mul_node)
        return NULL;
    mul_node->type        = UOP_MUL;
    mul_node->num_inputs  = 2;
    mul_node->input_nodes = cml_malloc(2 * sizeof(struct IRNode*));
    if (!mul_node->input_nodes) {
        cml_free(mul_node);
        return NULL;
    }
    mul_node->input_nodes[0] = cml_ir_producer(root, 0);
    mul_node->input_nodes[1] = recip_node;
    mul_node->id             = cml_ir_next_node_id(ir);
    mul_node->output_ndim    = root->output_ndim;
    if (root->output_shape && root->output_ndim > 0)
        mul_node->output_shape = tensor_shape_copy(root->output_shape, root->output_ndim);
    return mul_node;
}

/** log(exp(x)) -> x. */
static struct IRNode* emit_log_exp(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    struct IRNode* root = m->matched_root;
    if (!root || root->type != UOP_LOG || root->num_inputs != 1)
        return NULL;
    struct IRNode* inner = cml_ir_producer(root, 0);
    if (!inner || inner->type != UOP_EXP || inner->num_inputs != 1)
        return NULL;
    return cml_ir_producer(inner, 0);
}

/** sqrt(x) * sqrt(x) -> x: disabled, since the product is NaN for x < 0 and rounds otherwise. */
static struct IRNode* emit_sqrt_sq(CMLGraph_t ir, const CMLMatchResult* m) {
    (void)ir;
    (void)m;
    return NULL;
}

/**
 * Build pattern: OP(capture("a"), capture("b"))
 * Used for MUL, ADD, SUB patterns with 2 inputs.
 * @param type (UOpType)
 * @return (CMLPatternNode*)
 */
static CMLPatternNode* make_binop_pattern(UOpType type) {
    CMLPatternNode* a = cml_pattern_capture("a");
    CMLPatternNode* b = cml_pattern_capture("b");
    if (!a || !b) {
        cml_pattern_free(a);
        cml_pattern_free(b);
        return NULL;
    }
    CMLPatternNode* inputs[2] = {a, b};
    return cml_pattern_op(type, inputs, 2);
}

/**
 * Build pattern: OUTER(INNER(capture("x")))
 * Used for exp(log(x)), neg(neg(x)), relu6(relu6(x)).
 * @param outer (UOpType)
 * @param inner (UOpType)
 * @return (CMLPatternNode*)
 */
static CMLPatternNode* make_unary_chain_pattern(UOpType outer, UOpType inner) {
    CMLPatternNode* x = cml_pattern_capture("x");
    if (!x)
        return NULL;
    CMLPatternNode* inner_inputs[1] = {x};
    CMLPatternNode* inner_node      = cml_pattern_op(inner, inner_inputs, 1);
    if (!inner_node) {
        cml_pattern_free(x);
        return NULL;
    }
    CMLPatternNode* outer_inputs[1] = {inner_node};
    return cml_pattern_op(outer, outer_inputs, 1);
}

/**
 * Build a registry preloaded with the built-in algebraic simplification and
 * constant-folding rewrite rules.
 * @return (CMLRewriteRegistry*)
 */
CMLRewriteRegistry* cml_rewrite_builtin_rules(void) {
    CMLRewriteRegistry* reg = cml_rewrite_registry_create();
    if (!reg)
        return NULL;

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_MUL);
        if (pat)
            cml_rewrite_register(reg, pat, emit_mul_one, 100, "mul_one");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_ADD);
        if (pat)
            cml_rewrite_register(reg, pat, emit_add_zero, 100, "add_zero");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_SUB);
        if (pat)
            cml_rewrite_register(reg, pat, emit_sub_self, 90, "sub_self");
    }

    {
        CMLPatternNode* pat = make_unary_chain_pattern(UOP_EXP, UOP_LOG);
        if (pat)
            cml_rewrite_register(reg, pat, emit_exp_log, 80, "exp_log");
    }

    {
        CMLPatternNode* pat = make_unary_chain_pattern(UOP_NEG, UOP_NEG);
        if (pat)
            cml_rewrite_register(reg, pat, emit_neg_neg, 80, "neg_neg");
    }

    {
        CMLPatternNode* pat = make_unary_chain_pattern(UOP_RELU6, UOP_RELU6);
        if (pat)
            cml_rewrite_register(reg, pat, emit_relu6_relu6, 70, "relu6_relu6");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_ADD);
        if (pat)
            cml_rewrite_register(reg, pat, emit_fold_add, 120, "fold_add");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_SUB);
        if (pat)
            cml_rewrite_register(reg, pat, emit_fold_sub, 120, "fold_sub");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_MUL);
        if (pat)
            cml_rewrite_register(reg, pat, emit_fold_mul, 120, "fold_mul");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_DIV);
        if (pat)
            cml_rewrite_register(reg, pat, emit_fold_div, 120, "fold_div");
    }

    {
        CMLPatternNode* x = cml_pattern_capture("x");
        if (x) {
            CMLPatternNode* inputs[1] = {x};
            CMLPatternNode* pat       = cml_pattern_op(UOP_NEG, inputs, 1);
            if (pat)
                cml_rewrite_register(reg, pat, emit_fold_neg, 120, "fold_neg");
        }
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_MUL);
        if (pat)
            cml_rewrite_register(reg, pat, emit_mul_two, 95, "mul_two");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_MUL);
        if (pat)
            cml_rewrite_register(reg, pat, emit_mul_zero, 95, "mul_zero");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_DIV);
        if (pat)
            cml_rewrite_register(reg, pat, emit_div_const, 95, "div_const");
    }

    {
        CMLPatternNode* pat = make_unary_chain_pattern(UOP_LOG, UOP_EXP);
        if (pat)
            cml_rewrite_register(reg, pat, emit_log_exp, 80, "log_exp");
    }

    {
        CMLPatternNode* pat = make_binop_pattern(UOP_MUL);
        if (pat)
            cml_rewrite_register(reg, pat, emit_sqrt_sq, 80, "sqrt_sq");
    }
    return reg;
}

/**
 * Mark-and-sweep dead code elimination from output and live-referenced nodes.
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_rewrite_dce(CMLGraph_t ir) {
    if (!ir || !ir->head)
        return 0;

    int count        = 0;
    struct IRNode* n = ir->head;
    while (n) {
        count++;
        n = n->next;
    }
    if (count == 0)
        return 0;

    struct IRNode** nodes = cml_malloc((size_t)count * sizeof(struct IRNode*));
    bool* marked          = cml_calloc((size_t)count, sizeof(bool));
    if (!nodes || !marked) {
        cml_free(nodes);
        cml_free(marked);
        return -1;
    }

    int idx = 0;
    n       = ir->head;
    while (n) {
        n->scratch_idx = idx;
        nodes[idx++]   = n;
        n              = n->next;
    }

    int* worklist = cml_malloc((size_t)count * sizeof(int));
    int wl_head = 0, wl_tail = 0;
    if (!worklist) {
        cml_free(nodes);
        cml_free(marked);
        return -1;
    }

    for (int i = 0; i < count; i++) {
        bool is_live = (nodes[i] == ir->tail) ||
                       (nodes[i]->output && nodes[i]->output->ir_node == nodes[i]) ||
                       (nodes[i]->use_count > 0);
        if (is_live && !marked[i]) {
            marked[i]           = true;
            worklist[wl_tail++] = i;
        }
    }

    while (wl_head < wl_tail) {
        int ci             = worklist[wl_head++];
        struct IRNode* cur = nodes[ci];

        for (int inp = 0; inp < cur->num_inputs; inp++) {
            struct IRNode* producer = cml_ir_producer(cur, inp);
            int j                   = producer ? producer->scratch_idx : -1;
            if (j >= 0 && j < count && nodes[j] == producer && !marked[j]) {
                marked[j]           = true;
                worklist[wl_tail++] = j;
            }
        }
    }

    int removed = 0;
    for (int i = 0; i < count; i++) {
        if (!marked[i]) {
            cml_ir_unlink_node(ir, nodes[i]);
            cml_ir_destroy_node(ir, nodes[i]);
            removed++;
        }
    }

    cml_free(worklist);
    cml_free(nodes);
    cml_free(marked);

    if (removed > 0) {
    }
    return removed;
}
