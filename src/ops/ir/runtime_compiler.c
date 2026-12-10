#include "ops/ir/runtime_compiler.h"
#include "ops/ir/fused_codegen.h"
#include "ops/ir/schedule.h"
#include "ops/ir/ir.h"
#include "ops/ir/internal.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Compute a content hash over a linear program's ops for cache keying.
 * @param prog (const CMLLinearProgram*)
 * @return (uint64_t)
 */
static uint64_t hash_linear_program(const CMLLinearProgram* prog) {
    uint64_t h = CML_FNV_OFFSET_BASIS;
    h          = cml_fnv1a_bytes(h, &prog->num_ops, sizeof(prog->num_ops));
    h          = cml_fnv1a_bytes(h, &prog->next_vreg, sizeof(prog->next_vreg));

    for (int i = 0; i < prog->num_ops; i++) {
        const CMLLinearOp* op = &prog->ops[i];
        h                     = cml_fnv1a_bytes(h, &op->kind, sizeof(op->kind));
        h                     = cml_fnv1a_bytes(h, &op->uop, sizeof(op->uop));
        h                     = cml_fnv1a_bytes(h, &op->dest_reg, sizeof(op->dest_reg));
        h                     = cml_fnv1a_bytes(h, &op->num_srcs, sizeof(op->num_srcs));
        for (int j = 0; j < op->num_srcs; j++) {
            h = cml_fnv1a_bytes(h, &op->src_regs[j], sizeof(op->src_regs[j]));
        }
    }
    return h;
}

/**
 * Create a runtime compiler with the C backend and caching enabled by default.
 * @return (CMLRuntimeCompiler*)
 */
CMLRuntimeCompiler* cml_runtime_compiler_create(void) {
    CMLRuntimeCompiler* rc = cml_calloc(1, sizeof(CMLRuntimeCompiler));
    if (!rc)
        return NULL;
    rc->preferred_backend = CML_FUSED_BACKEND_C;
    rc->enable_caching    = true;
    rc->verbose           = false;
    return rc;
}

/**
 * Free the compiler and every cached kernel's source/binary/op storage.
 * @param rc (CMLRuntimeCompiler*)
 * @return (void)
 */
void cml_runtime_compiler_free(CMLRuntimeCompiler* rc) {
    if (!rc)
        return;
    for (int i = 0; i < CML_COMPILED_CACHE_SIZE; i++) {
        CMLCompiledKernel* k = &rc->cache[i];
        if (k->valid) {
            cml_free(k->source);
            cml_free(k->binary);
            cml_free(k->ops);
        }
    }
    cml_free(rc);
}

/**
 * Linear-probe the compiled-kernel cache for a matching hash.
 * @param rc (CMLRuntimeCompiler*)
 * @param hash (uint64_t)
 * @return (CMLCompiledKernel*)
 */
static CMLCompiledKernel* cache_lookup(CMLRuntimeCompiler* rc, uint64_t hash) {
    uint64_t idx = hash % CML_COMPILED_CACHE_SIZE;
    for (int probe = 0; probe < CML_COMPILED_CACHE_SIZE; probe++) {
        uint64_t slot        = (idx + (uint64_t)probe) % CML_COMPILED_CACHE_SIZE;
        CMLCompiledKernel* k = &rc->cache[slot];
        if (!k->valid)
            return NULL;
        if (k->hash == hash)
            return k;
    }
    return NULL;
}

/**
 * Reserve a cache slot for `hash`, evicting the home slot if the table is full.
 * @param rc (CMLRuntimeCompiler*)
 * @param hash (uint64_t)
 * @return (CMLCompiledKernel*)
 */
static CMLCompiledKernel* cache_insert(CMLRuntimeCompiler* rc, uint64_t hash) {
    uint64_t idx = hash % CML_COMPILED_CACHE_SIZE;
    for (int probe = 0; probe < CML_COMPILED_CACHE_SIZE; probe++) {
        uint64_t slot        = (idx + (uint64_t)probe) % CML_COMPILED_CACHE_SIZE;
        CMLCompiledKernel* k = &rc->cache[slot];
        if (!k->valid) {
            k->hash  = hash;
            k->valid = true;
            rc->num_cached++;
            return k;
        }
    }
    CMLCompiledKernel* k = &rc->cache[hash % CML_COMPILED_CACHE_SIZE];
    cml_free(k->source);
    cml_free(k->binary);
    cml_free(k->ops);
    memset(k, 0, sizeof(*k));
    k->hash  = hash;
    k->valid = true;
    return k;
}

/**
 * Compile (or return cached) a linear program: codegen for the preferred backend and move
 * the resulting source/binary and op copy into a cache entry.
 * @param rc (CMLRuntimeCompiler*)
 * @param prog (const CMLLinearProgram*)
 * @param work_size (size_t)
 * @return (const CMLCompiledKernel*)
 */
const CMLCompiledKernel* cml_runtime_compile_program(CMLRuntimeCompiler* rc,
                                                     const CMLLinearProgram* prog,
                                                     size_t work_size) {
    if (!rc || !prog)
        return NULL;

    uint64_t hash = hash_linear_program(prog);
    hash          = cml_fnv1a_bytes(hash, &work_size, sizeof(work_size));
    hash          = cml_fnv1a_bytes(hash, &rc->preferred_backend, sizeof(rc->preferred_backend));

    if (rc->enable_caching) {
        CMLCompiledKernel* cached = cache_lookup(rc, hash);
        if (cached) {
            rc->compile_hits++;
            return cached;
        }
    }

    rc->compile_misses++;

    CMLFusedKernel* fused = cml_fused_codegen(prog, rc->preferred_backend, work_size);
    if (!fused) {
        LOG_ERROR("Runtime compiler: fused codegen failed");
        return NULL;
    }

    CMLCompiledKernel* entry = cache_insert(rc, hash);
    if (!entry) {
        cml_fused_kernel_free(fused);
        return NULL;
    }

    entry->backend     = fused->backend;
    entry->source      = fused->source;
    fused->source      = NULL;
    entry->binary      = fused->spirv_words;
    entry->binary_size = fused->spirv_words ? (size_t)fused->spirv_num_words * sizeof(uint32_t) : 0;
    fused->spirv_words = NULL;
    entry->num_inputs  = fused->num_inputs;
    entry->num_outputs = fused->num_outputs;
    entry->work_size   = work_size;

    if (prog->num_ops > 0) {
        entry->ops = cml_malloc((size_t)prog->num_ops * sizeof(CMLLinearOp));
        if (entry->ops) {
            memcpy(entry->ops, prog->ops, (size_t)prog->num_ops * sizeof(CMLLinearOp));
            entry->num_ops   = prog->num_ops;
            entry->num_vregs = prog->next_vreg;
        }
    }

    rc->total_compilations++;

    cml_fused_kernel_free(fused);

    if (rc->verbose) {
        LOG_DEBUG("Runtime compiler: compiled kernel hash=0x%016llx, "
                  "%d inputs, %d outputs, work_size=%zu",
                  (unsigned long long)hash, entry->num_inputs, entry->num_outputs, work_size);
    }

    return entry;
}

/**
 * Linearize a fusion group and compile it, deriving work size from the first node's output.
 * @param rc (CMLRuntimeCompiler*)
 * @param group (const CMLFusionGroup*)
 * @return (const CMLCompiledKernel*)
 */
const CMLCompiledKernel* cml_runtime_compile_group(CMLRuntimeCompiler* rc,
                                                   const CMLFusionGroup* group) {
    if (!rc || !group)
        return NULL;

    CMLLinearProgram* prog = cml_linearize_group(group);
    if (!prog)
        return NULL;

    size_t work_size = 0;
    if (group->num_nodes > 0 && group->nodes[0] && group->nodes[0]->output) {
        Tensor* t = group->nodes[0]->output;
        work_size = 1;
        for (int i = 0; i < t->ndim; i++) {
            work_size *= (size_t)t->shape[i];
        }
    }

    const CMLCompiledKernel* result = cml_runtime_compile_program(rc, prog, work_size);
    cml_linear_program_free(prog);
    return result;
}

/**
 * True if the CPU interpreter in cml_runtime_execute_compiled implements @p op.
 * @param op (UOpType)
 * @return (bool)
 */
static bool interp_supports(UOpType op) {
    switch (op) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_LOG2:
    case UOP_LOG10:
    case UOP_EXP2:
    case UOP_SQRT:
    case UOP_RECIP:
    case UOP_ABS:
    case UOP_SIN:
    case UOP_COS:
    case UOP_TAN:
    case UOP_POW:
    case UOP_MAX:
    case UOP_CMPLT:
        return true;
    default:
        return false;
    }
}

/**
 * Interpret a compiled C-backend kernel on the CPU: run its LOAD/COMPUTE/STORE ops over
 * every element with a small per-element vreg file.
 * @param kernel (const CMLCompiledKernel*)
 * @param inputs (Tensor**)
 * @param num_inputs (int)
 * @param outputs (Tensor**)
 * @param num_outputs (int)
 * @return (int)
 */
int cml_runtime_execute_compiled(const CMLCompiledKernel* kernel, Tensor** inputs, int num_inputs,
                                 Tensor** outputs, int num_outputs) {
    if (!kernel || !inputs || !outputs)
        return -1;
    if (num_inputs < kernel->num_inputs || num_outputs < kernel->num_outputs) {
        LOG_ERROR("Runtime execute: buffer count mismatch");
        return -1;
    }

    if (kernel->backend == CML_FUSED_BACKEND_C && kernel->work_size > 0) {
        size_t n  = kernel->work_size;
        int nregs = kernel->num_vregs > 0 ? kernel->num_vregs : 64;
        if (nregs > 256) {
            LOG_ERROR("Runtime execute: %d vregs exceed the interpreter's register file", nregs);
            return -1;
        }

        if (kernel->ops && kernel->num_ops > 0) {
            int n_loads = 0, n_stores = 0;
            for (int op_i = 0; op_i < kernel->num_ops; op_i++) {
                if (kernel->ops[op_i].kind == LINOP_LOAD)
                    n_loads++;
                else if (kernel->ops[op_i].kind == LINOP_STORE)
                    n_stores++;
            }
            if (n_loads > num_inputs || n_stores > num_outputs) {
                LOG_ERROR("Runtime execute: program needs %d inputs/%d outputs, got %d/%d", n_loads,
                          n_stores, num_inputs, num_outputs);
                return -1;
            }
            for (int op_i = 0; op_i < kernel->num_ops; op_i++)
                if (kernel->ops[op_i].kind == LINOP_COMPUTE &&
                    !interp_supports(kernel->ops[op_i].uop))
                    return -1;
            for (int j = 0; j < n_loads; j++)
                if (!inputs[j] || !inputs[j]->data || inputs[j]->dtype != DTYPE_FLOAT32 ||
                    (size_t)inputs[j]->numel != n)
                    return -1;
            for (int j = 0; j < n_stores; j++)
                if (!outputs[j] || !outputs[j]->data || outputs[j]->dtype != DTYPE_FLOAT32 ||
                    (size_t)outputs[j]->numel != n)
                    return -1;

            for (size_t i = 0; i < n; i++) {
                float vregs[256] = {0};
                int input_idx = 0, output_idx = 0;

                for (int op_i = 0; op_i < kernel->num_ops; op_i++) {
                    const CMLLinearOp* op = &kernel->ops[op_i];
                    int d                 = op->dest_reg;
                    if (d < 0 || d >= nregs)
                        continue;

                    if (op->kind == LINOP_LOAD) {
                        vregs[d] = ((float*)inputs[input_idx++]->data)[i];
                    } else if (op->kind == LINOP_STORE) {
                        ((float*)outputs[output_idx++]->data)[i] = vregs[d];
                    } else if (op->kind == LINOP_COMPUTE) {
                        float a =
                            (op->num_srcs > 0 && op->src_regs[0] >= 0 && op->src_regs[0] < nregs)
                                ? vregs[op->src_regs[0]]
                                : 0.0f;
                        float b =
                            (op->num_srcs > 1 && op->src_regs[1] >= 0 && op->src_regs[1] < nregs)
                                ? vregs[op->src_regs[1]]
                                : 0.0f;

                        switch (op->uop) {
                        case UOP_ADD:
                            vregs[d] = a + b;
                            break;
                        case UOP_SUB:
                            vregs[d] = a - b;
                            break;
                        case UOP_MUL:
                            vregs[d] = a * b;
                            break;
                        case UOP_DIV:
                            vregs[d] = a / b;
                            break;
                        case UOP_NEG:
                            vregs[d] = -a;
                            break;
                        case UOP_EXP:
                            vregs[d] = expf(a);
                            break;
                        case UOP_LOG:
                            vregs[d] = logf(a);
                            break;
                        case UOP_LOG2:
                            vregs[d] = log2f(a);
                            break;
                        case UOP_LOG10:
                            vregs[d] = log10f(a);
                            break;
                        case UOP_EXP2:
                            vregs[d] = exp2f(a);
                            break;
                        case UOP_SQRT:
                            vregs[d] = sqrtf(a);
                            break;
                        case UOP_RECIP:
                            vregs[d] = 1.0f / a;
                            break;
                        case UOP_ABS:
                            vregs[d] = fabsf(a);
                            break;
                        case UOP_SIN:
                            vregs[d] = sinf(a);
                            break;
                        case UOP_COS:
                            vregs[d] = cosf(a);
                            break;
                        case UOP_TAN:
                            vregs[d] = tanf(a);
                            break;
                        case UOP_POW:
                            vregs[d] = powf(a, b);
                            break;
                        case UOP_MAX:
                            vregs[d] = a > b ? a : b;
                            break;
                        case UOP_CMPLT:
                            vregs[d] = a < b ? 1.0f : 0.0f;
                            break;
                        default:
                            vregs[d] = a;
                            break;
                        }
                    }
                }
            }
        } else {
            return -1;
        }
        LOG_DEBUG("Runtime execute: fused C kernel, %zu elements, %d in, %d out", n, num_inputs,
                  num_outputs);
        return 0;
    }

    LOG_DEBUG("Runtime execute: no CPU interpreter for backend %d (%d inputs, %d outputs)",
              kernel->backend, num_inputs, num_outputs);
    return -1;
}

/**
 * Schedule the graph into fusion groups and execute each, trying fused compilation first
 * and falling back to per-node CPU execution.
 * @param rc (CMLRuntimeCompiler*)
 * @param ir (CMLGraph_t)
 * @return (int)
 */
int cml_runtime_execute_graph(CMLRuntimeCompiler* rc, CMLGraph_t ir) {
    if (!rc || !ir)
        return -1;

    CMLFusionSchedule* sched = cml_fusion_schedule_create(ir, NULL);
    if (!sched) {
        LOG_ERROR("Runtime compiler: failed to create schedule");
        return -1;
    }

    int rc_val = 0;

    for (int i = 0; i < sched->num_ordered && rc_val == 0; i++) {
        int idx               = sched->execution_order[i];
        CMLFusionGroup* group = sched->groups[idx];
        if (!group)
            continue;

        bool fused_executed    = false;
        CMLLinearProgram* prog = group->num_nodes > 1 ? cml_linearize_group(group) : NULL;
        if (prog) {
            size_t work_size = 0;
            if (group->nodes[0] && group->nodes[0]->output) {
                Tensor* t = group->nodes[0]->output;
                work_size = 1;
                for (int d = 0; d < t->ndim; d++)
                    work_size *= (size_t)t->shape[d];
            }
            const CMLCompiledKernel* compiled = cml_runtime_compile_program(rc, prog, work_size);
            Tensor* fused_inputs[64]          = {0};
            Tensor* fused_outputs[64]         = {0};
            int n_in = 0, n_out = 0;
            bool io_ok = true;
            for (int k = 0; k < prog->num_ops && io_ok; k++) {
                const CMLLinearOp* op = &prog->ops[k];
                if (op->kind == LINOP_LOAD) {
                    if (n_in < 64)
                        fused_inputs[n_in++] = op->tensor;
                    else
                        io_ok = false;
                } else if (op->kind == LINOP_STORE) {
                    if (n_out < 64)
                        fused_outputs[n_out++] = op->tensor;
                    else
                        io_ok = false;
                }
            }

            if (io_ok && compiled && compiled->backend == CML_FUSED_BACKEND_C &&
                compiled->work_size > 0 &&
                cml_runtime_execute_compiled(compiled, fused_inputs, n_in, fused_outputs, n_out) ==
                    0) {
                for (int j = 0; j < group->num_nodes; j++) {
                    if (group->nodes[j]) {
                        group->nodes[j]->is_executed = true;
                        if (group->nodes[j]->output) {
                            group->nodes[j]->output->is_executed = true;
                        }
                    }
                }
                fused_executed = true;
                LOG_DEBUG("Fused execution of group %d (%d nodes)", idx, group->num_nodes);
            }
            cml_linear_program_free(prog);
        }

        if (!fused_executed) {
            for (int j = 0; j < group->num_nodes && rc_val == 0; j++) {
                struct IRNode* node = group->nodes[j];
                if (!node || node->is_executed)
                    continue;
                rc_val = cpu_execute_node(node);
                if (rc_val == 0)
                    node->is_executed = true;
            }
        }
    }

    cml_fusion_schedule_free(sched);
    return rc_val;
}

/**
 * Report cumulative cache hit/miss and compilation counts via the out-params.
 * @param rc (const CMLRuntimeCompiler*)
 * @param hits (size_t*)
 * @param misses (size_t*)
 * @param compilations (size_t*)
 * @return (void)
 */
void cml_runtime_compiler_stats(const CMLRuntimeCompiler* rc, size_t* hits, size_t* misses,
                                size_t* compilations) {
    if (!rc)
        return;
    if (hits)
        *hits = rc->compile_hits;
    if (misses)
        *misses = rc->compile_misses;
    if (compilations)
        *compilations = rc->total_compilations;
}

/**
 * Free all cached kernels and reset the cache to empty.
 * @param rc (CMLRuntimeCompiler*)
 * @return (void)
 */
void cml_runtime_compiler_clear_cache(CMLRuntimeCompiler* rc) {
    if (!rc)
        return;
    for (int i = 0; i < CML_COMPILED_CACHE_SIZE; i++) {
        CMLCompiledKernel* k = &rc->cache[i];
        if (k->valid) {
            cml_free(k->source);
            cml_free(k->binary);
            cml_free(k->ops);
            memset(k, 0, sizeof(*k));
        }
    }
    rc->num_cached = 0;
}

/**
 * Set the backend used for subsequent compilations.
 * @param rc (CMLRuntimeCompiler*)
 * @param backend (CMLFusedBackend)
 * @return (void)
 */
void cml_runtime_compiler_set_backend(CMLRuntimeCompiler* rc, CMLFusedBackend backend) {
    if (!rc)
        return;
    rc->preferred_backend = backend;
}
