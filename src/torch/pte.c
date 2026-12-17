#include "torch/pte.h"
#include "torch/selective_build.h"
#include "torch/memory.h"
#include "torch/delegate.h"
#include "torch/torch_c.h"
#include "cml.h"
#include "ops/ir/internal.h"
#include "ops/ir/context.h"
#include "ops/ir/aot.h"
#include "ops/uops.h"
#include "autograd/forward_ops.h"
#include "tensor/tensor_views.h"
#include "tensor/realize.h"
#include "nn/state.h"
#include "core/logging.h"
#include "core/error_stack.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define pte_unlink _unlink
#else
#include <unistd.h>
#define pte_unlink unlink
#endif

static int pte_materialize_constants(CMLPTEModel* model);

#define PTE_MAX_SECTIONS 64u

typedef struct {
    uint32_t type;
    uint32_t flags;
    uint64_t offset;
    uint64_t size;
} PTEFileSection;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_sections;
    uint32_t flags;
    uint64_t total_size;
} PTEFileHeader;

/**
 * Default .cpte export options: method "forward", CPU backend, weights and memory plan on.
 * @return (TorchPTEExportOptions)
 */
TorchPTEExportOptions torch_pte_default_export_options(void) {
    TorchPTEExportOptions opts = {0};
    opts.method_name           = "forward";
    opts.backend               = CML_BACKEND_CPU_FALLBACK;
    opts.include_weights       = true;
    opts.compute_memory_plan   = true;
    opts.aot_output_path       = NULL;
    return opts;
}

/**
 * Byte width of a dtype's scalar element, used to size constant/arena buffers.
 * @param dtype (DType)
 * @return (size_t)
 */
static size_t pte_dtype_nbytes(DType dtype) { return cml_dtype_size(dtype); }

/**
 * Lower the IR graph to the flat PTE instruction list, resolving each arg to an
 * input/intermediate/constant slot; fails if any op lacks a PTE runtime kernel.
 * @param ir (CMLGraph_t)
 * @param out_instrs (CMLPTEInstruction**)
 * @param out_count (int*)
 * @param plan (CMLPTEMemoryPlan*)
 * @param module (Module*)
 * @param input (Tensor*) traced sample input, the only tensor mapped to slot 0
 * @param output (Tensor*) forward result, which must be the last traced op
 * @return (int)
 */
static int pte_collect_ir(CMLGraph_t ir, CMLPTEInstruction** out_instrs, int* out_count,
                          CMLPTEMemoryPlan* plan, Module* module, Tensor* input, Tensor* output) {
    if (!ir || !out_instrs || !out_count || !input || !output)
        return -1;

    int cap                   = ir->node_count > 0 ? ir->node_count : 16;
    CMLPTEInstruction* instrs = calloc((size_t)cap, sizeof(CMLPTEInstruction));
    if (!instrs)
        return -1;

    StateDict* sd = module ? nn_get_state_dict(module, "") : NULL;

    int idx        = 0;
    uint64_t arena = 0;

    for (struct IRNode* node = ir->head; node; node = node->next) {
        if (node->num_inputs > CML_PTE_MAX_INSTR_ARGS) {
            LOG_ERROR("PTE export: node has %d inputs (max %d)", node->num_inputs,
                      CML_PTE_MAX_INSTR_ARGS);
            free(instrs);
            if (sd)
                nn_state_dict_free(sd);
            return -1;
        }
        int node_out_ndim = node->output ? node->output->ndim : node->output_ndim;
        if (!torch_pte_runtime_supports((UOpType)node->type) ||
            ((UOpType)node->type == UOP_PERMUTE && node_out_ndim > 2)) {
            LOG_ERROR("PTE export: op %d (%s) has no PTE runtime kernel - refusing export",
                      node->type, uop_type_to_string(node->type));
            free(instrs);
            if (sd)
                nn_state_dict_free(sd);
            return -1;
        }
        int out_ndim = node->output ? node->output->ndim : node->output_ndim;
        if (out_ndim > CML_PTE_MAX_SHAPE_DIMS) {
            LOG_ERROR("PTE export: output has %d dims (max %d)", out_ndim, CML_PTE_MAX_SHAPE_DIMS);
            free(instrs);
            if (sd)
                nn_state_dict_free(sd);
            return -1;
        }
        if (idx >= cap) {
            cap *= 2;
            CMLPTEInstruction* tmp = realloc(instrs, (size_t)cap * sizeof(CMLPTEInstruction));
            if (!tmp) {
                free(instrs);
                if (sd)
                    nn_state_dict_free(sd);
                return -1;
            }
            instrs = tmp;
        }

        CMLPTEInstruction* ins = &instrs[idx];
        memset(ins, 0, sizeof(*ins));
        ins->kind         = CML_PTE_INSTR_KERNEL;
        ins->kernel_id    = (uint16_t)node->type;
        ins->output_index = idx;

        if (node->output) {
            ins->output_ndim = node->output->ndim;
            for (int d = 0; d < node->output->ndim && d < CML_PTE_MAX_SHAPE_DIMS; d++)
                ins->output_shape[d] = node->output->shape[d];
            ins->output_dtype = (int32_t)node->output->dtype;
            arena += node->output->numel * pte_dtype_nbytes(node->output->dtype);
        } else if (node->output_ndim > 0) {
            ins->output_ndim = node->output_ndim;
            for (int d = 0; d < node->output_ndim && d < CML_PTE_MAX_SHAPE_DIMS; d++)
                ins->output_shape[d] = node->output_shape[d];
            ins->output_dtype = (int32_t)node->output_dtype;
        }

        ins->num_args = (uint16_t)node->num_inputs;
        for (int a = 0; a < ins->num_args && node->inputs; a++) {
            Tensor* in = node->inputs[a];
            int slot   = 0;

            int pidx = 0;
            for (struct IRNode* prev = ir->head; prev && prev != node; prev = prev->next, pidx++) {
                if (prev->output == in) {
                    slot = 1 + pidx;
                    break;
                }
            }

            if (slot == 0 && sd && in && in != input) {
                for (int c = 0, k = 0; c < sd->count; c++) {
                    if (!sd->entries[c].value)
                        continue;
                    if (sd->entries[c].value == in) {
                        slot = -(k + 1);
                        break;
                    }
                    k++;
                }
            }
            if (slot == 0 && in != input) {
                LOG_ERROR("PTE export: argument %d of op %s is not the input, an earlier op or a "
                          "module parameter - refusing export",
                          a, uop_type_to_string(node->type));
                free(instrs);
                if (sd)
                    nn_state_dict_free(sd);
                return -1;
            }

            ins->arg_indices[a] = slot;
        }

        idx++;
    }

    if (sd)
        nn_state_dict_free(sd);

    struct IRNode* tail = cml_ir_get_tail(ir);
    if (!tail || tail->output != output) {
        LOG_ERROR("PTE export: forward output is not the last traced op - refusing export");
        free(instrs);
        return -1;
    }

    if (plan) {
        plan->num_buffers       = 1;
        plan->total_bytes       = arena;
        plan->peak_bytes        = arena;
        plan->buffer_sizes[0]   = arena;
        plan->buffer_offsets[0] = 0;
    }

    *out_instrs = instrs;
    *out_count  = idx;
    return 0;
}

/**
 * Flatten a module's state dict into the PTE constant table plus a packed weight blob.
 * @param module (Module*)
 * @param out_consts (CMLPTEConstant**)
 * @param out_data (uint8_t**)
 * @param out_data_size (size_t*)
 * @param out_count (int*)
 * @return (int)
 */
static int pte_collect_constants(Module* module, CMLPTEConstant** out_consts, uint8_t** out_data,
                                 size_t* out_data_size, int* out_count) {
    StateDict* sd = nn_get_state_dict(module, "");
    if (!sd)
        return -1;

    CMLPTEConstant* consts = calloc(sd->count > 0 ? (size_t)sd->count : 1, sizeof(CMLPTEConstant));
    if (!consts) {
        nn_state_dict_free(sd);
        return -1;
    }

    size_t total = 0;
    for (int i = 0; i < sd->count; i++) {
        Tensor* t = sd->entries[i].value;
        if (!t)
            continue;
        if (t->ndim > CML_PTE_MAX_SHAPE_DIMS) {
            LOG_ERROR("PTE export: constant has %d dims (max %d)", t->ndim, CML_PTE_MAX_SHAPE_DIMS);
            free(consts);
            nn_state_dict_free(sd);
            return -1;
        }
        tensor_ensure_executed(t);
        total += t->numel * pte_dtype_nbytes(t->dtype);
    }

    uint8_t* blob = total > 0 ? calloc(1, total) : NULL;
    if (total > 0 && !blob) {
        free(consts);
        nn_state_dict_free(sd);
        return -1;
    }

    size_t offset = 0;
    int n         = 0;
    for (int i = 0; i < sd->count; i++) {
        Tensor* t = sd->entries[i].value;
        if (!t)
            continue;

        CMLPTEConstant* c = &consts[n++];
        strncpy(c->name, sd->entries[i].key ? sd->entries[i].key : "", sizeof(c->name) - 1);
        c->ndim   = t->ndim;
        c->dtype  = (int32_t)t->dtype;
        c->offset = offset;
        for (int d = 0; d < t->ndim && d < 8; d++)
            c->shape[d] = t->shape[d];

        size_t nbytes = t->numel * pte_dtype_nbytes(t->dtype);
        c->nbytes     = nbytes;
        if (blob && t->data)
            memcpy(blob + offset,
                   (const uint8_t*)t->data + t->storage_offset * pte_dtype_nbytes(t->dtype),
                   nbytes);
        offset += nbytes;
    }

    nn_state_dict_free(sd);
    *out_consts    = consts;
    *out_data      = blob;
    *out_data_size = offset;
    *out_count     = n;
    return 0;
}

/**
 * Trace a module and write it as a .cpte program plus selective-build manifest; returns 0 or -1.
 * @param module (Module*)
 * @param sample_input (Tensor*)
 * @param path (const char*)
 * @param opts (const TorchPTEExportOptions*)
 * @return (int)
 */
int torch_pte_export_module(Module* module, Tensor* sample_input, const char* path,
                            const TorchPTEExportOptions* opts) {
    if (!module || !sample_input || !path)
        return -1;

    TorchPTEExportOptions o = opts ? *opts : torch_pte_default_export_options();

    if (sample_input->ir_node)
        tensor_realize(sample_input);

    cml_ir_reset_global_context();
    Tensor* output = module_forward(module, sample_input);
    if (!output) {
        LOG_ERROR("PTE export: forward pass failed");
        return -1;
    }

    CMLGraph_t ir = cml_ir_get_or_create_context();
    if (!ir) {
        LOG_ERROR("PTE export: no IR captured");
        return -1;
    }

    CMLPTEInstruction* instrs = NULL;
    int num_instrs            = 0;
    CMLPTEMemoryPlan plan     = {0};
    if (pte_collect_ir(ir, &instrs, &num_instrs, o.compute_memory_plan ? &plan : NULL, module,
                       sample_input, output) != 0) {
        LOG_ERROR("PTE export: IR collection failed");
        return -1;
    }

    CMLPTEConstant* consts = NULL;
    uint8_t* const_data    = NULL;
    size_t const_data_size = 0;
    int num_consts         = 0;
    if (o.include_weights &&
        pte_collect_constants(module, &consts, &const_data, &const_data_size, &num_consts) != 0) {
        LOG_ERROR("PTE export: constant collection failed");
        free(instrs);
        return -1;
    }

    CMLPTEMetadata meta = {0};
    strncpy(meta.method_name, o.method_name ? o.method_name : "forward",
            sizeof(meta.method_name) - 1);
    meta.backend_id       = (uint32_t)o.backend;
    meta.num_inputs       = 1;
    meta.num_outputs      = 1;
    meta.num_instructions = (uint32_t)num_instrs;
    meta.num_constants    = (uint32_t)num_consts;
    meta.arena_size       = plan.peak_bytes;

    size_t prog_size       = (size_t)num_instrs * sizeof(CMLPTEInstruction);
    size_t const_meta_size = (size_t)num_consts * sizeof(CMLPTEConstant);
    size_t meta_size       = sizeof(CMLPTEMetadata);
    size_t plan_size       = sizeof(CMLPTEMemoryPlan);

    uint32_t num_sections = 4u;
    PTEFileSection sections[4];
    memset(sections, 0, sizeof(sections));

    size_t cursor = sizeof(PTEFileHeader) + num_sections * sizeof(PTEFileSection);

    sections[0].type   = CML_PTE_SECTION_PROGRAM;
    sections[0].offset = cursor;
    sections[0].size   = prog_size;
    cursor += prog_size;

    sections[1].type   = CML_PTE_SECTION_CONSTANTS;
    sections[1].offset = cursor;
    sections[1].size   = const_meta_size + const_data_size;
    cursor += sections[1].size;

    sections[2].type   = CML_PTE_SECTION_MEMORY_PLAN;
    sections[2].offset = cursor;
    sections[2].size   = plan_size;
    cursor += plan_size;

    sections[3].type   = CML_PTE_SECTION_METADATA;
    sections[3].offset = cursor;
    sections[3].size   = meta_size;
    cursor += meta_size;

    FILE* f = fopen(path, "wb");
    if (!f) {
        free(instrs);
        free(consts);
        free(const_data);
        return -1;
    }

    PTEFileHeader hdr = {
        .magic        = CML_PTE_MAGIC,
        .version      = CML_PTE_VERSION,
        .num_sections = num_sections,
        .flags        = 0,
        .total_size   = cursor,
    };
    fwrite(&hdr, sizeof(hdr), 1, f);
    fwrite(sections, sizeof(PTEFileSection), num_sections, f);
    fwrite(instrs, 1, prog_size, f);

    if (num_consts > 0) {
        fwrite(consts, 1, const_meta_size, f);
        if (const_data_size > 0)
            fwrite(const_data, 1, const_data_size, f);
    }

    fwrite(&plan, 1, plan_size, f);
    fwrite(&meta, 1, meta_size, f);

    int write_failed = ferror(f);
    if (fclose(f) != 0)
        write_failed = 1;
    if (write_failed) {
        LOG_ERROR("PTE export: write failed for %s", path);
        pte_unlink(path);
        free(instrs);
        free(consts);
        free(const_data);
        return -1;
    }

    TorchSelectiveBuildConfig sb = torch_selective_build_none();
    for (int i = 0; i < num_instrs; i++)
        torch_selective_build_enable_op(&sb, (UOpType)instrs[i].kernel_id);
    char sb_path[512];
    int sb_len = snprintf(sb_path, sizeof(sb_path), "%s.kernels", path);
    if (sb_len > 0 && (size_t)sb_len < sizeof(sb_path))
        torch_selective_build_save(&sb, sb_path);
    else
        LOG_WARNING("PTE export: path too long for kernel manifest: %s", path);

    if (o.aot_output_path) {
        AOTCompileOptions aot = cml_aot_default_options();
        cml_aot_compile(ir, o.aot_output_path, &aot);
    }

    free(instrs);
    free(consts);
    free(const_data);

    LOG_INFO("PTE exported: %s (%u instructions, %u constants, arena=%llu bytes)", path,
             meta.num_instructions, meta.num_constants, (unsigned long long)meta.arena_size);
    return 0;
}

/**
 * Read exactly `size` bytes at `offset`, failing if the range lies outside the file.
 * @param f (FILE*)
 * @param file_size (uint64_t)
 * @param offset (uint64_t)
 * @param dst (void*)
 * @param size (uint64_t)
 * @return (int)
 */
static int pte_read_at(FILE* f, uint64_t file_size, uint64_t offset, void* dst, uint64_t size) {
    if (offset > file_size || size > file_size - offset || offset > (uint64_t)LONG_MAX ||
        size > SIZE_MAX)
        return -1;
    if (size == 0)
        return 0;
    if (fseek(f, (long)offset, SEEK_SET) != 0)
        return -1;
    return fread(dst, 1, (size_t)size, f) == (size_t)size ? 0 : -1;
}

/**
 * Check that a loaded program's instructions, constants, and memory plan are self-consistent.
 * @param model (const CMLPTEModel*)
 * @return (int)
 */
static int pte_validate_model(const CMLPTEModel* model) {
    uint32_t n  = model->meta.num_instructions;
    uint32_t nc = model->meta.num_constants;

    if (model->memory_plan.num_buffers > CML_PTE_MAX_MEMORY_BUFFERS)
        return -1;

    for (uint32_t i = 0; i < n; i++) {
        const CMLPTEInstruction* ins = &model->instructions[i];
        if (ins->kind != CML_PTE_INSTR_KERNEL && ins->kind != CML_PTE_INSTR_DELEGATE)
            return -1;
        if (ins->num_args > CML_PTE_MAX_INSTR_ARGS || ins->output_ndim < 0 ||
            ins->output_ndim > CML_PTE_MAX_SHAPE_DIMS)
            return -1;
        for (int a = 0; a < ins->num_args; a++) {
            int32_t slot = ins->arg_indices[a];
            if (slot > 0 && (uint32_t)slot > i)
                return -1;
            if (slot == INT32_MIN)
                return -1;
        }
    }

    for (uint32_t c = 0; c < nc; c++) {
        const CMLPTEConstant* k = &model->constants[c];
        if (k->ndim < 0 || k->ndim > CML_PTE_MAX_SHAPE_DIMS || k->dtype < 0 ||
            k->dtype > (int32_t)DTYPE_COMPLEX128)
            return -1;
        uint64_t numel = 1;
        for (int d = 0; d < k->ndim; d++) {
            if (k->shape[d] < 0)
                return -1;
            if (k->shape[d] > 0 && numel > (uint64_t)INT32_MAX / (uint64_t)k->shape[d])
                return -1;
            numel *= (uint64_t)k->shape[d];
        }
        if (k->nbytes > 0) {
            if (k->nbytes != numel * pte_dtype_nbytes((DType)k->dtype))
                return -1;
            if (k->offset > model->constant_data_size ||
                k->nbytes > model->constant_data_size - k->offset)
                return -1;
        }
    }
    return 0;
}

/**
 * Load a .cpte file into an in-memory model, materializing constants and applying its
 * selective-build set; returns NULL on a bad file or allocation failure.
 * @param path (const char*)
 * @return (CMLPTEModel*)
 */
CMLPTEModel* torch_pte_load(const char* path) {
    if (!path)
        return NULL;

    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;

    long end = -1;
    if (fseek(f, 0, SEEK_END) == 0)
        end = ftell(f);
    if (end < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint64_t file_size = (uint64_t)end;

    PTEFileHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != CML_PTE_MAGIC ||
        hdr.version != CML_PTE_VERSION || hdr.num_sections == 0 ||
        hdr.num_sections > PTE_MAX_SECTIONS) {
        fclose(f);
        return NULL;
    }

    PTEFileSection* sections = calloc(hdr.num_sections, sizeof(PTEFileSection));
    if (!sections) {
        fclose(f);
        return NULL;
    }
    if (fread(sections, sizeof(PTEFileSection), hdr.num_sections, f) != hdr.num_sections) {
        free(sections);
        fclose(f);
        return NULL;
    }

    CMLPTEModel* model = calloc(1, sizeof(CMLPTEModel));
    if (!model) {
        free(sections);
        fclose(f);
        return NULL;
    }
    model->path = strdup(path);
    if (!model->path)
        goto fail;

    uint32_t seen = 0;
    for (uint32_t s = 0; s < hdr.num_sections; s++) {
        uint32_t type = sections[s].type;
        if (type < CML_PTE_SECTION_PROGRAM || type > CML_PTE_SECTION_METADATA)
            continue;
        if (seen & (1u << type))
            goto fail;
        seen |= 1u << type;
        if (sections[s].offset > file_size || sections[s].size > file_size - sections[s].offset)
            goto fail;
    }
    if (!(seen & (1u << CML_PTE_SECTION_METADATA)))
        goto fail;

    for (uint32_t s = 0; s < hdr.num_sections; s++) {
        if (sections[s].type != CML_PTE_SECTION_METADATA)
            continue;
        if (pte_read_at(f, file_size, sections[s].offset, &model->meta, sizeof(CMLPTEMetadata)) !=
            0)
            goto fail;
    }
    model->meta.method_name[CML_PTE_MAX_METHOD_NAME - 1] = '\0';
    if (model->meta.num_instructions > (uint32_t)INT_MAX ||
        model->meta.num_constants > (uint32_t)INT_MAX)
        goto fail;
    if (model->meta.num_constants > 0 && !(seen & (1u << CML_PTE_SECTION_CONSTANTS)))
        goto fail;

    uint64_t num_program = 0;
    for (uint32_t s = 0; s < hdr.num_sections; s++) {
        uint64_t off  = sections[s].offset;
        uint64_t size = sections[s].size;
        if (sections[s].type == CML_PTE_SECTION_PROGRAM) {
            if (size % sizeof(CMLPTEInstruction) != 0)
                goto fail;
            num_program = size / sizeof(CMLPTEInstruction);
            if (num_program != model->meta.num_instructions)
                goto fail;
            if (num_program > 0) {
                model->instructions = calloc((size_t)num_program, sizeof(CMLPTEInstruction));
                if (!model->instructions ||
                    pte_read_at(f, file_size, off, model->instructions, size) != 0)
                    goto fail;
            }
        } else if (sections[s].type == CML_PTE_SECTION_CONSTANTS) {
            uint32_t nc         = model->meta.num_constants;
            uint64_t meta_bytes = (uint64_t)nc * sizeof(CMLPTEConstant);
            if (meta_bytes > size)
                goto fail;
            if (nc > 0) {
                model->constants = calloc(nc, sizeof(CMLPTEConstant));
                if (!model->constants ||
                    pte_read_at(f, file_size, off, model->constants, meta_bytes) != 0)
                    goto fail;
            }
            uint64_t data_bytes = size - meta_bytes;
            if (data_bytes > 0) {
                if (data_bytes > SIZE_MAX)
                    goto fail;
                model->constant_data = malloc((size_t)data_bytes);
                if (!model->constant_data || pte_read_at(f, file_size, off + meta_bytes,
                                                         model->constant_data, data_bytes) != 0)
                    goto fail;
                model->constant_data_size = (size_t)data_bytes;
            }
        } else if (sections[s].type == CML_PTE_SECTION_MEMORY_PLAN) {
            if (pte_read_at(f, file_size, off, &model->memory_plan, sizeof(CMLPTEMemoryPlan)) != 0)
                goto fail;
        }
    }
    if (num_program != model->meta.num_instructions)
        goto fail;

    free(sections);
    sections = NULL;
    fclose(f);
    f = NULL;

    if (pte_validate_model(model) != 0) {
        LOG_ERROR("PTE load: %s is malformed", path);
        goto fail;
    }

    for (uint32_t i = 0; i < model->meta.num_instructions; i++) {
        const CMLPTEInstruction* ins = &model->instructions[i];
        if (ins->kind != CML_PTE_INSTR_DELEGATE &&
            !torch_selective_build_is_op_enabled((UOpType)ins->kernel_id)) {
            LOG_ERROR("PTE load: %s needs op %d, disabled by the selective build", path,
                      (int)ins->kernel_id);
            goto fail;
        }
    }

    if (pte_materialize_constants(model) != 0)
        goto fail;

    LOG_INFO("PTE loaded: %s (%u instructions, %u constants)", path, model->meta.num_instructions,
             model->meta.num_constants);
    return model;

fail:
    free(sections);
    if (f)
        fclose(f);
    torch_pte_free(model);
    return NULL;
}

/**
 * Rebuild the model's constant tensors from the packed weight blob at load time.
 * @param model (CMLPTEModel*)
 * @return (int)
 */
static int pte_materialize_constants(CMLPTEModel* model) {
    int nc = (int)model->meta.num_constants;
    if (nc <= 0)
        return 0;

    model->constant_tensors = calloc((size_t)nc, sizeof(Tensor*));
    if (!model->constant_tensors)
        return -1;

    TensorConfig cfg = {.has_dtype = true, .has_device = true, .device = DEVICE_CPU};

    for (int c = 0; c < nc; c++) {
        CMLPTEConstant* meta = &model->constants[c];
        cfg.dtype            = (DType)meta->dtype;
        int shape[CML_PTE_MAX_SHAPE_DIMS];
        if (meta->ndim < 0 || meta->ndim > CML_PTE_MAX_SHAPE_DIMS)
            return -1;
        for (int d = 0; d < meta->ndim; d++)
            shape[d] = meta->shape[d];

        Tensor* t = tensor_zeros(shape, meta->ndim, &cfg);
        if (!t)
            return -1;

        model->constant_tensors[c] = t;
        if (model->constant_data && meta->nbytes > 0 && meta->offset <= model->constant_data_size &&
            meta->nbytes <= model->constant_data_size - meta->offset &&
            meta->nbytes <= (uint64_t)t->numel * cml_dtype_size(t->dtype)) {
            void* dst = tensor_data_ptr(t);
            if (dst)
                memcpy(dst, model->constant_data + meta->offset, (size_t)meta->nbytes);
        }
    }
    return 0;
}

/**
 * Free a loaded PTE model and all of its instructions, constants, and tensors.
 * @param model (CMLPTEModel*)
 * @return (void)
 */
void torch_pte_free(CMLPTEModel* model) {
    if (!model)
        return;
    if (model->constant_tensors) {
        for (uint32_t c = 0; c < model->meta.num_constants; c++) {
            if (model->constant_tensors[c])
                tensor_free(model->constant_tensors[c]);
        }
        free(model->constant_tensors);
    }
    free(model->path);
    free(model->instructions);
    free(model->constants);
    free(model->constant_data);
    free(model);
}

/**
 * Arena size a caller must provide to run the model (memory plan peak, else metadata).
 * @param model (const CMLPTEModel*)
 * @return (size_t)
 */
size_t torch_pte_get_required_arena_size(const CMLPTEModel* model) {
    if (!model)
        return 0;
    if (model->memory_plan.peak_bytes > 0)
        return (size_t)model->memory_plan.peak_bytes;
    return (size_t)model->meta.arena_size;
}

/**
 * Run SUM/MEAN over the single axis that maps the input shape onto the recorded output shape.
 * @param a (Tensor*)
 * @param ins (const CMLPTEInstruction*)
 * @param mean (bool)
 * @return (Tensor*)
 */
static Tensor* pte_exec_reduce(Tensor* a, const CMLPTEInstruction* ins, bool mean) {
    size_t out_numel = 1;
    for (int d = 0; d < ins->output_ndim; d++)
        out_numel *= (size_t)ins->output_shape[d];
    int dim = -2, keepdim = 0;
    if (out_numel == 1) {
        dim     = -1;
        keepdim = ins->output_ndim == a->ndim;
    }
    for (int d = 0; dim == -2 && d < a->ndim; d++) {
        for (int keep = 0; keep < 2 && dim == -2; keep++) {
            if (ins->output_ndim != a->ndim - 1 + keep)
                continue;
            bool match = true;
            for (int k = 0, o = 0; match && k < a->ndim; k++) {
                if (k == d && !keep)
                    continue;
                int want = k == d ? 1 : a->shape[k];
                match    = ins->output_shape[o++] == want;
            }
            if (match) {
                dim     = d;
                keepdim = keep;
            }
        }
    }
    if (dim == -2) {
        LOG_ERROR("PTE execute: reduction output shape is not a single-axis reduce");
        return NULL;
    }
    return mean ? tensor_mean(a, dim, keepdim) : tensor_sum(a, dim, keepdim);
}

/**
 * Dispatch one PTE instruction: map its UOpType to the matching tensor op for the
 * linear interpreter. Returns NULL for disabled or unsupported ops.
 * @param op (UOpType)
 * @param args (Tensor**)
 * @param num_args (int)
 * @param ins (const CMLPTEInstruction*)
 * @return (Tensor*)
 */
static Tensor* pte_exec_kernel(UOpType op, Tensor** args, int num_args,
                               const CMLPTEInstruction* ins) {
    if (!torch_selective_build_is_op_enabled(op))
        return NULL;

    switch (op) {
    case UOP_ADD:
        return num_args >= 2 ? tensor_add(args[0], args[1]) : NULL;
    case UOP_SUB:
        return num_args >= 2 ? tensor_sub(args[0], args[1]) : NULL;
    case UOP_MUL:
        return num_args >= 2 ? tensor_mul(args[0], args[1]) : NULL;
    case UOP_DIV:
        return num_args >= 2 ? tensor_div(args[0], args[1]) : NULL;
    case UOP_MATMUL:
        return num_args >= 2 ? tensor_matmul(args[0], args[1]) : NULL;
    case UOP_RELU:
        return num_args >= 1 ? tensor_relu(args[0]) : NULL;
    case UOP_SIGMOID:
        return num_args >= 1 ? tensor_sigmoid(args[0]) : NULL;
    case UOP_TANH:
        return num_args >= 1 ? tensor_tanh(args[0]) : NULL;
    case UOP_SUM:
        return num_args >= 1 ? pte_exec_reduce(args[0], ins, false) : NULL;
    case UOP_MEAN:
        return num_args >= 1 ? pte_exec_reduce(args[0], ins, true) : NULL;
    case UOP_RESHAPE: {
        if (num_args < 1 || ins->output_ndim <= 0 || ins->output_ndim > CML_PTE_MAX_SHAPE_DIMS)
            return NULL;
        int shape[CML_PTE_MAX_SHAPE_DIMS];
        for (int d = 0; d < ins->output_ndim; d++)
            shape[d] = ins->output_shape[d];
        return tensor_reshape(args[0], shape, ins->output_ndim);
    }
    case UOP_LINEAR:
        return num_args >= 3   ? uop_linear(args[0], args[1], args[2])
               : num_args >= 2 ? uop_linear(args[0], args[1], NULL)
                               : NULL;
    case UOP_POW:
        return num_args >= 2 ? uop_pow(args[0], args[1]) : NULL;
    case UOP_MAX:
        return num_args >= 2 ? uop_max(args[0], args[1]) : NULL;
    case UOP_NEG:
        return num_args >= 1 ? uop_neg(args[0]) : NULL;
    case UOP_EXP:
        return num_args >= 1 ? uop_exp(args[0]) : NULL;
    case UOP_LOG:
        return num_args >= 1 ? uop_log(args[0]) : NULL;
    case UOP_SQRT:
        return num_args >= 1 ? uop_sqrt(args[0]) : NULL;
    case UOP_ABS:
        return num_args >= 1 ? uop_abs(args[0]) : NULL;
    case UOP_PERMUTE: {
        if (num_args < 1 || !args[0])
            return NULL;
        if (args[0]->ndim == 2 && ins->output_ndim == 2)
            return tensor_transpose(args[0], 0, 1);
        LOG_WARNING("PTE execute: PERMUTE beyond 2-D transpose not encodable");
        return NULL;
    }
    case UOP_EXPAND: {
        if (num_args < 1 || ins->output_ndim <= 0 || ins->output_ndim > CML_PTE_MAX_SHAPE_DIMS)
            return NULL;
        int shape[CML_PTE_MAX_SHAPE_DIMS];
        for (int d = 0; d < ins->output_ndim; d++)
            shape[d] = ins->output_shape[d];
        ExpandParams ep = {.new_shape = shape, .new_ndim = ins->output_ndim};
        return uop_expand(args[0], &ep);
    }
    default:
        LOG_WARNING("PTE execute: unsupported kernel %d", (int)op);
        return NULL;
    }
}

/**
 * Report whether the linear interpreter has a kernel for this op. Export uses this to
 * fail fast instead of writing a .cpte that only errors at execution time.
 * @param op (UOpType)
 * @return (bool)
 */
bool torch_pte_runtime_supports(UOpType op) {
    switch (op) {
    case UOP_ADD:
    case UOP_SUB:
    case UOP_MUL:
    case UOP_DIV:
    case UOP_MATMUL:
    case UOP_RELU:
    case UOP_SIGMOID:
    case UOP_TANH:
    case UOP_SUM:
    case UOP_MEAN:
    case UOP_RESHAPE:
    case UOP_LINEAR:
    case UOP_POW:
    case UOP_MAX:
    case UOP_NEG:
    case UOP_EXP:
    case UOP_LOG:
    case UOP_SQRT:
    case UOP_ABS:
    case UOP_PERMUTE:
    case UOP_EXPAND:
        return true;
    default:
        return false;
    }
}

/** Run a loaded PTE model: interpret its instruction list (kernels and delegates) and
 *  write the final result to outputs[0]; returns 0 on success, -1 on failure. */
__attribute__((hot)) int torch_pte_execute(CMLPTEModel* model, Tensor** inputs, int num_inputs,
                                           Tensor** outputs, int num_outputs) {
    if (!model || !inputs || !inputs[0] || num_inputs < 1 || !outputs || num_outputs < 1)
        return -1;
    if ((model->meta.num_instructions > 0 && !model->instructions) ||
        model->meta.num_instructions > (uint32_t)INT_MAX)
        return -1;

    int n  = (int)model->meta.num_instructions;
    int nc = (int)model->meta.num_constants;

    Tensor** intermediates = NULL;
    if (n > 0) {
        intermediates = calloc((size_t)n, sizeof(Tensor*));
        if (!intermediates)
            return -1;
    }

    for (int i = 0; i < n; i++) {
        const CMLPTEInstruction* ins         = &model->instructions[i];
        Tensor* args[CML_PTE_MAX_INSTR_ARGS] = {0};
        int num_args =
            ins->num_args < CML_PTE_MAX_INSTR_ARGS ? ins->num_args : CML_PTE_MAX_INSTR_ARGS;

        for (int a = 0; a < num_args; a++) {
            int64_t slot = ins->arg_indices[a];
            if (slot == 0)
                args[a] = inputs[0];
            else if (slot < 0 && model->constant_tensors && -slot <= nc)
                args[a] = model->constant_tensors[-slot - 1];
            else if (slot > 0 && slot <= i)
                args[a] = intermediates[slot - 1];
            if (!args[a])
                goto fail;
        }

        if (ins->kind == CML_PTE_INSTR_DELEGATE) {
            TorchDelegate* d = torch_delegate_find_by_backend((CMLBackendType)ins->delegate_id);
            Tensor* out      = NULL;
            if (!d || !d->execute || d->execute(d, NULL, 0, args, num_args, &out, 1) != 0) {
                if (out)
                    tensor_free(out);
                goto fail;
            }
            intermediates[i] = out;
        } else {
            intermediates[i] = pte_exec_kernel((UOpType)ins->kernel_id, args, num_args, ins);
        }
        if (!intermediates[i])
            goto fail;
    }

    outputs[0] = n > 0 ? intermediates[n - 1] : inputs[0];

    for (int i = 0; i < n - 1; i++) {
        if (intermediates[i] && intermediates[i] != outputs[0])
            tensor_free(intermediates[i]);
    }

    free(intermediates);
    return outputs[0] ? 0 : -1;

fail:
    for (int i = 0; i < n; i++) {
        if (intermediates[i])
            tensor_free(intermediates[i]);
    }
    free(intermediates);
    outputs[0] = NULL;
    return -1;
}
