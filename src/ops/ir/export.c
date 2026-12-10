#include "ops/ir/ir.h"
#include "ops/ir/export.h"
#include "ops/ir/internal.h"
#include "core/logging.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

#define SNIP_LABEL_LEN 32

/**
 * Append a JSON-escaped, quoted string to the growable buffer.
 * @param buffer (char**)
 * @param offset (size_t*)
 * @param capacity (size_t*)
 * @param str (const char*)
 * @return (void)
 */
static void append_json_string(char** buffer, size_t* offset, size_t* capacity, const char* str) {
    if (!str)
        str = "";

    size_t needed = strlen(str) * 6 + 10;
    if (*offset + needed >= *capacity) {
        size_t new_cap = *capacity ? *capacity : 64;
        while (*offset + needed >= new_cap)
            new_cap *= 2;
        char* new_buffer = cml_realloc(*buffer, new_cap);
        if (!new_buffer)
            return;
        *buffer   = new_buffer;
        *capacity = new_cap;
    }

    (*buffer)[(*offset)++] = '"';
    for (const char* p = str; *p; p++) {
        switch (*p) {
        case '"':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = '"';
            break;
        case '\\':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = '\\';
            break;
        case '\n':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = 'n';
            break;
        case '\r':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = 'r';
            break;
        case '\t':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = 't';
            break;
        case '\b':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = 'b';
            break;
        case '\f':
            (*buffer)[(*offset)++] = '\\';
            (*buffer)[(*offset)++] = 'f';
            break;
        default:
            if ((unsigned char)*p < 0x20)
                *offset += (size_t)sprintf(*buffer + *offset, "\\u%04x", (unsigned char)*p);
            else
                (*buffer)[(*offset)++] = *p;
            break;
        }
    }
    (*buffer)[(*offset)++] = '"';
}

/**
 * printf-style append to the growable buffer, resizing to fit the result.
 * @param buffer (char**)
 * @param offset (size_t*)
 * @param capacity (size_t*)
 * @param fmt (const char*)
 * @param ... variadic arguments
 * @return (void)
 */
static void append_format(char** buffer, size_t* offset, size_t* capacity, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);

    va_list args_copy;
    va_copy(args_copy, args);
    int needed = vsnprintf(NULL, 0, fmt, args_copy);
    va_end(args_copy);

    if (needed < 0) {
        va_end(args);
        return;
    }

    if (*offset + (size_t)needed + 1 >= *capacity) {
        size_t new_cap = *capacity ? *capacity : 64;
        while (*offset + (size_t)needed + 1 >= new_cap)
            new_cap *= 2;
        char* new_buffer = cml_realloc(*buffer, new_cap);
        if (!new_buffer) {
            va_end(args);
            return;
        }
        *buffer   = new_buffer;
        *capacity = new_cap;
    }

    int written = vsnprintf(*buffer + *offset, *capacity - *offset, fmt, args);
    if (written > 0) {
        *offset += (size_t)written;
    }

    va_end(args);
}

/**
 * Name of @p node's input @p i formatted into @p buf, or @p dflt when the node has no such input.
 * @param node (const struct IRNode*)
 * @param i (int)
 * @param dflt (const char*)
 * @param buf (char*)
 * @return (const char*)
 */
static const char* snip_name(const struct IRNode* node, int i, const char* dflt, char* buf) {
    if (i < node->num_inputs)
        return cml_ir_input_label(node, i, buf, SNIP_LABEL_LEN);
    return dflt;
}

/**
 * printf-style append into a fixed buffer, truncating instead of overrunning it.
 * @param code (char*)
 * @param cap (size_t)
 * @param off (int*)
 * @param fmt (const char*)
 * @param ... variadic arguments
 * @return (void)
 */
static void snip_append(char* code, size_t cap, int* off, const char* fmt, ...) {
    if ((size_t)*off >= cap)
        return;
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(code + *off, cap - (size_t)*off, fmt, args);
    va_end(args);
    if (n > 0)
        *off = ((size_t)*off + (size_t)n >= cap) ? (int)(cap - 1) : *off + n;
}

/**
 * Generate an illustrative C code snippet for a single node's op (caller frees).
 * @param node (struct IRNode*)
 * @return (char*)
 */
static char* generate_kernel_code_snippet(struct IRNode* node) {
    if (!node)
        return NULL;

    size_t buffer_size = 1024;
    char* code         = cml_malloc(buffer_size);
    if (!code)
        return NULL;

    int offset          = 0;
    const char* op_name = uop_type_to_string(node->type);
    char in[3][SNIP_LABEL_LEN];
    char out[SNIP_LABEL_LEN];

    snip_append(code, buffer_size, &offset, "// %s: %s = ", op_name,
                cml_ir_node_label(node, out, sizeof(out)));

    switch (node->type) {
    case UOP_ADD:
        if (node->num_inputs >= 2) {
            snip_append(code, buffer_size, &offset,
                        "%s + %s\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "inputs[0][i] + inputs[1][i];\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]));
        }
        break;
    case UOP_MUL:
        if (node->num_inputs >= 2) {
            snip_append(code, buffer_size, &offset,
                        "%s * %s\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "inputs[0][i] * inputs[1][i];\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]));
        }
        break;
    case UOP_EXP:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "exp(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "expf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_LOG:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "log(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "logf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_SQRT:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "sqrt(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "sqrtf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_SUB:
        if (node->num_inputs >= 2) {
            snip_append(code, buffer_size, &offset,
                        "%s - %s\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "inputs[0][i] - inputs[1][i];\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]));
        }
        break;
    case UOP_DIV:
        if (node->num_inputs >= 2) {
            snip_append(code, buffer_size, &offset,
                        "%s / %s\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "inputs[0][i] / inputs[1][i];\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]));
        }
        break;
    case UOP_NEG:
        if (node->num_inputs >= 1) {
            snip_append(
                code, buffer_size, &offset,
                "-(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = -inputs[0][i];\n}",
                snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_RECIP:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "1.0f / %s\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = 1.0f "
                        "/ inputs[0][i];\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_SUM:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "sum(%s)\nfloat sum = 0.0f;\nfor (int i = 0; i < n; i++) {\n    sum "
                        "+= inputs[0][i];\n}\noutputs[0][0] = sum;",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_MEAN:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "mean(%s)\nfloat sum = 0.0f;\nfor (int i = 0; i < n; i++) {\n    "
                        "sum += inputs[0][i];\n}\noutputs[0][0] = sum / n;",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_MAX:
        if (node->num_inputs >= 2) {
            snip_append(code, buffer_size, &offset,
                        "max(%s, %s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "((inputs[0][i] != inputs[0][i]) || (inputs[1][i] != inputs[1][i])) ? "
                        "(inputs[0][i] + inputs[1][i]) : "
                        "fmaxf(inputs[0][i], inputs[1][i]);\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]));
        }
        break;
    case UOP_MAX_REDUCE:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "max_reduce(%s)\nfloat m = inputs[0][0];\nfor (int i = 1; i < n; i++) {\n "
                        "   if (inputs[0][i] != inputs[0][i] || inputs[0][i] > m) m = "
                        "inputs[0][i];\n}\noutputs[0][0] = m;",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_SIGMOID:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "sigmoid(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "1.0f / (1.0f + expf(-inputs[0][i]));\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_TANH:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "tanh(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "tanhf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_SIN:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "sin(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "sinf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_COS:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "cos(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "cosf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_ABS:
        if (node->num_inputs >= 1) {
            snip_append(code, buffer_size, &offset,
                        "abs(%s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "fabsf(inputs[0][i]);\n}",
                        snip_name(node, 0, "x", in[0]));
        }
        break;
    case UOP_CMPLT:
        if (node->num_inputs >= 2) {
            snip_append(code, buffer_size, &offset,
                        "%s < %s\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "inputs[0][i] < inputs[1][i] ? 1.0f : 0.0f;\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]));
        }
        break;
    case UOP_WHERE:
        if (node->num_inputs >= 3) {
            snip_append(code, buffer_size, &offset,
                        "where(%s, %s, %s)\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                        "inputs[0][i] != 0.0f ? inputs[1][i] : inputs[2][i];\n}",
                        snip_name(node, 0, "x", in[0]), snip_name(node, 1, "x", in[1]),
                        snip_name(node, 2, "x", in[2]));
        }
        break;
    case UOP_MATMUL:
        snip_append(code, buffer_size, &offset,
                    "matmul(%s, %s)\n// BLAS: cblas_sgemm(CblasRowMajor, CblasNoTrans, "
                    "CblasNoTrans, M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);",
                    snip_name(node, 0, "A", in[0]), snip_name(node, 1, "B", in[1]));
        break;
    case UOP_CONV2D:
        snip_append(code, buffer_size, &offset,
                    "conv2d(%s, %s)\n// 2D convolution: output = input * kernel",
                    snip_name(node, 0, "input", in[0]), snip_name(node, 1, "kernel", in[1]));
        break;
    case UOP_RESHAPE:
    case UOP_PERMUTE:
    case UOP_EXPAND:
    case UOP_SLICE:
    case UOP_STRIDE:
        snip_append(code, buffer_size, &offset,
                    "%s(%s)\n// View operation (no data copy in contiguous case)", op_name,
                    snip_name(node, 0, "tensor", in[0]));
        break;
    default:
        snip_append(
            code, buffer_size, &offset,
            "%s(...)\n// Generic: for (int i = 0; i < n; i++) outputs[0][i] = op(inputs[...][i]);",
            op_name);
        break;
    }

    return code;
}

/**
 * Generate a C code snippet for a fused kernel per its fusion type (caller frees).
 * @param kernel (FusedKernel*)
 * @return (char*)
 */
static char* generate_fused_kernel_code(FusedKernel* kernel) {
    if (!kernel || kernel->num_ops == 0)
        return NULL;

    size_t buffer_size = 2048;
    char* code         = cml_malloc(buffer_size);
    if (!code)
        return NULL;

    int offset = 0;

    switch (kernel->fusion_type) {
    case FUSION_FMA:
        if (kernel->num_ops >= 2) {
            struct IRNode* mul = kernel->ops[0];
            struct IRNode* add = kernel->ops[1];
            char in[2][SNIP_LABEL_LEN];
            char out[SNIP_LABEL_LEN];
            snip_append(code, buffer_size, &offset,
                        "// Fused FMA: %s = %s * %s + ...\nfor (int i = 0; i < n; i++) {\n    "
                        "outputs[0][i] = fmaf(inputs[0][i], inputs[1][i], inputs[2][i]);\n}",
                        cml_ir_node_label(add, out, sizeof(out)), snip_name(mul, 0, "a", in[0]),
                        snip_name(mul, 1, "b", in[1]));
        }
        break;
    case FUSION_CHAIN_ELEMENTWISE:
        snip_append(code, buffer_size, &offset,
                    "// Fused chained kernel: %d operations\nfor (int i = 0; i < n; i++) {\n",
                    kernel->num_ops);
        for (int i = 0; i < kernel->num_ops && i < 5; i++) {
            struct IRNode* op   = kernel->ops[i];
            const char* op_name = uop_type_to_string(op->type);
            snip_append(code, buffer_size, &offset, "    float t%d = /* %s */;\n", i, op_name);
        }
        snip_append(code, buffer_size, &offset, "    outputs[0][i] = t%d;\n}", kernel->num_ops - 1);
        break;
    case FUSION_NEG_ADD:
        snip_append(code, buffer_size, &offset,
                    "// Fused NEG+ADD -> SUB\nfor (int i = 0; i < n; i++) {\n    "
                    "outputs[0][i] = inputs[1][i] - inputs[0][i];\n}");
        break;
    case FUSION_EXP_LOG:
        snip_append(code, buffer_size, &offset,
                    "// Fused EXP+LOG -> identity (cancels out)\nfor (int i = 0; i < n; "
                    "i++) {\n    outputs[0][i] = inputs[0][i];\n}");
        break;
    case FUSION_MUL_DIV:
        snip_append(code, buffer_size, &offset,
                    "// Fused MUL+DIV -> identity (if same operand)\nfor (int i = 0; i < n; "
                    "i++) {\n    outputs[0][i] = inputs[0][i];\n}");
        break;
    case FUSION_SQRT_MUL:
        snip_append(code, buffer_size, &offset,
                    "// Fused SQRT+MUL\nfor (int i = 0; i < n; i++) {\n    outputs[0][i] = "
                    "sqrtf(inputs[0][i]) * inputs[1][i];\n}");
        break;
    case FUSION_EXP_RECIP:
        snip_append(code, buffer_size, &offset,
                    "// Fused EXP+RECIP -> exp(-x)\nfor (int i = 0; i < n; i++) {\n    "
                    "outputs[0][i] = expf(-inputs[0][i]);\n}");
        break;
    case FUSION_REDUCE_ELEMENTWISE:
        snip_append(code, buffer_size, &offset,
                    "// Fused reduction + elementwise: %d operations\n// Performs reduction "
                    "then applies elementwise ops",
                    kernel->num_ops);
        break;
    case FUSION_NONE:
    default:
        snip_append(code, buffer_size, &offset,
                    "// Unfused kernel: %d operations\nfor (int i = 0; i < n; i++) {\n    "
                    "// Sequential operations\n}",
                    kernel->num_ops);
        break;
    }

    return code;
}

/**
 * Producer of @p node's input @p i within @p ir: the node its tensor is bound to, else its producer
 * edge (rewrite-emitted nodes and cml_ir_view copies have edges only).
 * @param ir (CMLGraph_t)
 * @param node (const struct IRNode*)
 * @param i (int)
 * @return (struct IRNode*)
 */
static struct IRNode* input_producer(CMLGraph_t ir, const struct IRNode* node, int i) {
    Tensor* t = node->inputs ? node->inputs[i] : NULL;
    if (t && t->ir_node && t->ir_context == ir)
        return t->ir_node;
    return cml_ir_producer(node, i);
}

/**
 * Compute per-node use counts and liveness flags for dead-code reporting.
 * @param ir (CMLGraph_t)
 * @return (void)
 */
static void analyze_usage(CMLGraph_t ir) {
    if (!ir || !ir->head)
        return;

    int count           = 0;
    struct IRNode* node = ir->head;
    while (node) {
        node->is_used   = false;
        node->use_count = 0;
        count++;
        node = node->next;
    }

    if (count == 0)
        return;

    struct IRNode** nodes = cml_malloc(count * sizeof(struct IRNode*));
    if (!nodes)
        return;

    node = ir->head;
    for (int i = 0; i < count; i++) {
        nodes[i] = node;
        node     = node->next;
    }

    nodes[count - 1]->is_used = true;

    for (int i = count - 1; i >= 0; i--) {
        struct IRNode* curr = nodes[i];

        if (curr->is_used) {
            for (int j = 0; j < curr->num_inputs; j++) {
                struct IRNode* producer = input_producer(ir, curr, j);
                if (producer) {
                    producer->is_used = true;
                    producer->use_count++;
                }
            }
        }
    }

    cml_free(nodes);
}

/**
 * Export a JSON report of the graph's kernel structure (node/fusion/dead-code
 * stats and generated code snippets) as a freshly allocated string (caller frees).
 * @param ir (CMLGraph_t)
 * @param optimized (bool)
 * @return (char*)
 */
char* cml_ir_export_kernel_analysis(CMLGraph_t ir, bool optimized) {
    if (!ir)
        return NULL;

    analyze_usage(ir);

    size_t capacity = 8192;
    char* buffer    = cml_malloc(capacity);
    if (!buffer)
        return NULL;

    size_t offset = 0;

    append_format(&buffer, &offset, &capacity, "{");

    int total_nodes   = 0;
    int dead_nodes    = 0;
    int fused_groups  = 0;
    int fused_members = 0;

    struct IRNode* node = ir->head;
    while (node) {
        total_nodes++;
        if (node->is_used == false && node->use_count == 0)
            dead_nodes++;
        if (node->fused_kernel) {
            fused_members++;
            if (node->fused_kernel->ops[0] == node)
                fused_groups++;
        }
        node = node->next;
    }

    int shown_kernels =
        optimized ? (total_nodes - dead_nodes) - (fused_members - fused_groups) : total_nodes;
    append_format(&buffer, &offset, &capacity,
                  "\"nodeCount\":%d,\"kernelCount\":%d,\"deadNodes\":%d,\"fusedKernels\":%d,"
                  "\"fusionOpportunities\":%d,",
                  total_nodes, shown_kernels, optimized ? 0 : dead_nodes,
                  optimized ? fused_groups : 0, optimized ? 0 : fused_groups);

    append_format(&buffer, &offset, &capacity, "\"kernels\":[");

    node              = ir->head;
    int kernel_idx    = 0;
    bool first_kernel = true;

    while (node) {
        if (optimized && !node->is_used && node->use_count == 0) {
            node = node->next;
            continue;
        }
        if (optimized && node->fused_kernel && node->fused_kernel->ops[0] != node) {
            node = node->next;
            continue;
        }

        bool as_fused = optimized && node->fused_kernel && node->fused_kernel->ops[0] == node;
        char label[SNIP_LABEL_LEN];

        if (!first_kernel) {
            append_format(&buffer, &offset, &capacity, ",");
        }
        first_kernel = false;

        append_format(&buffer, &offset, &capacity, "{");
        append_format(&buffer, &offset, &capacity, "\"id\":%d,", kernel_idx++);

        append_format(&buffer, &offset, &capacity, "\"name\":");
        char kernel_name[64];
        if (as_fused) {
            snprintf(kernel_name, sizeof(kernel_name), "fused_kernel_%d", kernel_idx);
        } else {
            snprintf(kernel_name, sizeof(kernel_name), "kernel_%s_%d",
                     uop_type_to_string(node->type), kernel_idx);
        }
        append_json_string(&buffer, &offset, &capacity, kernel_name);
        append_format(&buffer, &offset, &capacity, ",");

        append_format(&buffer, &offset, &capacity, "\"type\":");
        append_json_string(&buffer, &offset, &capacity, uop_type_to_string(node->type));
        append_format(&buffer, &offset, &capacity, ",");

        append_format(&buffer, &offset, &capacity, "\"code\":");
        char* code = NULL;
        if (as_fused) {
            code = generate_fused_kernel_code(node->fused_kernel);
        } else {
            code = generate_kernel_code_snippet(node);
        }
        append_json_string(&buffer, &offset, &capacity, code ? code : "// Code generation failed");
        if (code)
            cml_free(code);
        append_format(&buffer, &offset, &capacity, ",");

        append_format(&buffer, &offset, &capacity, "\"inputs\":[");

        if (as_fused) {
            FusedKernel* fk = node->fused_kernel;
            struct IRNode* in_op[64];
            int in_idx[64];
            int num_inputs = 0;

            for (int i = 0; i < fk->num_ops; i++) {
                struct IRNode* op = fk->ops[i];
                for (int j = 0; j < op->num_inputs; j++) {
                    struct IRNode* producer = cml_ir_producer(op, j);
                    bool is_internal        = false;
                    for (int k = 0; producer && k < i && k < 64; k++)
                        is_internal |= fk->ops[k] == producer;
                    if (is_internal)
                        continue;
                    bool exists = false;
                    for (int k = 0; k < num_inputs && !exists; k++)
                        exists = cml_ir_same_input(op, j, in_op[k], in_idx[k]);
                    if (!exists && num_inputs < 64) {
                        in_op[num_inputs]    = op;
                        in_idx[num_inputs++] = j;
                    }
                }
            }

            for (int i = 0; i < num_inputs; i++) {
                if (i > 0)
                    append_format(&buffer, &offset, &capacity, ",");
                append_json_string(&buffer, &offset, &capacity,
                                   cml_ir_input_label(in_op[i], in_idx[i], label, sizeof(label)));
            }
        } else {
            for (int i = 0; i < node->num_inputs; i++) {
                if (i > 0)
                    append_format(&buffer, &offset, &capacity, ",");
                append_json_string(&buffer, &offset, &capacity,
                                   cml_ir_input_label(node, i, label, sizeof(label)));
            }
        }
        append_format(&buffer, &offset, &capacity, "],");

        append_format(&buffer, &offset, &capacity, "\"output\":");
        FusedKernel* out_fk = as_fused ? node->fused_kernel : NULL;
        struct IRNode* last =
            out_fk && out_fk->num_ops > 0 ? out_fk->ops[out_fk->num_ops - 1] : node;
        append_json_string(&buffer, &offset, &capacity,
                           cml_ir_node_label(last, label, sizeof(label)));
        append_format(&buffer, &offset, &capacity, ",");

        append_format(&buffer, &offset, &capacity, "\"isDead\":%s,\"isFused\":%s",
                      (!optimized && !node->is_used && node->use_count == 0) ? "true" : "false",
                      as_fused ? "true" : "false");

        if (as_fused) {
            append_format(&buffer, &offset, &capacity, ",\"fusedKernelId\":\"%p\"",
                          (void*)node->fused_kernel);
        }

        if (as_fused) {
            append_format(&buffer, &offset, &capacity, ",\"ops\":[");
            FusedKernel* fk = node->fused_kernel;
            for (int i = 0; i < fk->num_ops; i++) {
                struct IRNode* sub = fk->ops[i];
                if (i > 0)
                    append_format(&buffer, &offset, &capacity, ",");
                append_format(&buffer, &offset, &capacity, "{");

                append_format(&buffer, &offset, &capacity, "\"type\":");
                append_json_string(&buffer, &offset, &capacity, uop_type_to_string(sub->type));
                append_format(&buffer, &offset, &capacity, ",");

                append_format(&buffer, &offset, &capacity, "\"inputs\":[");
                for (int j = 0; j < sub->num_inputs; j++) {
                    if (j > 0)
                        append_format(&buffer, &offset, &capacity, ",");
                    append_json_string(&buffer, &offset, &capacity,
                                       cml_ir_input_label(sub, j, label, sizeof(label)));
                }
                append_format(&buffer, &offset, &capacity, "],");

                append_format(&buffer, &offset, &capacity, "\"output\":");
                append_json_string(&buffer, &offset, &capacity,
                                   cml_ir_node_label(sub, label, sizeof(label)));

                append_format(&buffer, &offset, &capacity, "}");
            }
            append_format(&buffer, &offset, &capacity, "]");
        }

        append_format(&buffer, &offset, &capacity, "}");

        node = node->next;
    }

    append_format(&buffer, &offset, &capacity, "]");
    append_format(&buffer, &offset, &capacity, "}");

    return buffer;
}

/**
 * Serialize the full IR graph (nodes and edges) to a JSON string (caller frees).
 * @param ir (CMLGraph_t)
 * @return (char*)
 */
char* cml_ir_export_graph_json(CMLGraph_t ir) {
    if (!ir)
        return NULL;

    char* buffer = cml_malloc(1024 * 1024);
    if (!buffer)
        return NULL;

    size_t capacity = 1024 * 1024;
    size_t offset   = 0;

    append_format(&buffer, &offset, &capacity, "{");

    struct IRNode* node = ir->head;
    int node_idx        = 0;
    bool first_node     = true;

    int node_count      = 0;
    struct IRNode* temp = ir->head;
    while (temp) {
        node_count++;
        temp = temp->next;
    }

    struct IRNode** nodes = cml_malloc(node_count * sizeof(struct IRNode*));
    if (!nodes) {
        cml_free(buffer);
        return NULL;
    }

    temp = ir->head;
    for (int i = 0; i < node_count; i++) {
        nodes[i] = temp;
        temp     = temp->next;
    }

    node = ir->head;
    while (node) {
        if (!first_node)
            append_format(&buffer, &offset, &capacity, ",");
        first_node = false;

        append_format(&buffer, &offset, &capacity, "\"%d\":{", node_idx);

        append_format(&buffer, &offset, &capacity, "\"label\":");
        append_json_string(&buffer, &offset, &capacity, uop_type_to_string(node->type));

        bool is_dead  = (!node->is_used && node->use_count == 0);
        bool is_fused = (node->fused_kernel != NULL);

        append_format(&buffer, &offset, &capacity, ",\"is_dead\":%s,\"is_fused\":%s",
                      is_dead ? "true" : "false", is_fused ? "true" : "false");

        if (node->scope) {
            append_format(&buffer, &offset, &capacity, ",\"scope\":");
            append_json_string(&buffer, &offset, &capacity, node->scope);
        }

        if (node->fused_kernel) {
            append_format(&buffer, &offset, &capacity, ",\"fusedKernelId\":\"%p\"",
                          (void*)node->fused_kernel);
        }

        if (node->output) {
            append_format(&buffer, &offset, &capacity, ",\"dtype\":\"%s\"",
                          cml_dtype_to_string(node->output->dtype));
            if (node->output->ndim > 0 && node->output->shape) {
                append_format(&buffer, &offset, &capacity, ",\"shape\":[");
                for (int d = 0; d < node->output->ndim; d++)
                    append_format(&buffer, &offset, &capacity, d ? ",%d" : "%d",
                                  node->output->shape[d]);
                append_format(&buffer, &offset, &capacity, "]");
            }
        }

        append_format(&buffer, &offset, &capacity, ",\"src\":[");

        bool first_edge = true;
        for (int i = 0; i < node->num_inputs; i++) {
            struct IRNode* input_node = input_producer(ir, node, i);
            if (input_node) {
                int input_idx = -1;

                for (int j = node_idx - 1; j >= 0; j--) {
                    if (nodes[j] == input_node) {
                        input_idx = j;
                        break;
                    }
                }

                if (input_idx != -1) {
                    if (!first_edge)
                        append_format(&buffer, &offset, &capacity, ",");
                    append_format(&buffer, &offset, &capacity, "[%d,\"%d\"]", i, input_idx);
                    first_edge = false;
                }
            }
        }

        append_format(&buffer, &offset, &capacity, "]}");

        node = node->next;
        node_idx++;
    }

    append_format(&buffer, &offset, &capacity, "}");

    cml_free(nodes);
    return buffer;
}
