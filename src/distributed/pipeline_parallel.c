#include "distributed/pipeline_parallel.h"
#include "distributed/distributed.h"
#include "autograd/autograd.h"
#include "core/logging.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Create a pipeline over a copy of the stages with a per-stage, per-micro-batch activation cache;
 * NULL on error.
 * @param stages (PipelineStage*)
 * @param num_stages (int)
 * @param config (const PipelineConfig*)
 * @return (CMLPipelineParallel*)
 */
CMLPipelineParallel* cml_pipeline_create(PipelineStage* stages, int num_stages,
                                         const PipelineConfig* config) {
    if (!stages || num_stages <= 0) {
        LOG_ERROR("Invalid pipeline stages");
        return NULL;
    }

    for (int i = 0; i < num_stages; i++) {
        if (!stages[i].module) {
            LOG_ERROR("Pipeline stage %d has NULL module", i);
            return NULL;
        }
    }

    CMLPipelineParallel* pipeline = cml_calloc(1, sizeof(CMLPipelineParallel));
    if (!pipeline)
        return NULL;

    pipeline->num_stages = num_stages;
    pipeline->stages     = cml_malloc(num_stages * sizeof(PipelineStage));
    if (!pipeline->stages) {
        cml_free(pipeline);
        return NULL;
    }
    memcpy(pipeline->stages, stages, num_stages * sizeof(PipelineStage));

    if (config) {
        pipeline->config = *config;
    } else {
        pipeline->config.num_micro_batches = 4;
        pipeline->config.num_stages        = num_stages;
        pipeline->config.interleaved       = false;
    }

    pipeline->num_micro_batches = pipeline->config.num_micro_batches;
    pipeline->group             = cml_dist_get_default_group();
    if (pipeline->num_micro_batches <= 0) {
        LOG_ERROR("Pipeline: invalid num_micro_batches=%d", pipeline->num_micro_batches);
        cml_free(pipeline->stages);
        cml_free(pipeline);
        return NULL;
    }

    pipeline->micro_batch_outputs = cml_calloc(num_stages, sizeof(Tensor**));
    if (!pipeline->micro_batch_outputs) {
        cml_free(pipeline->stages);
        cml_free(pipeline);
        return NULL;
    }
    for (int s = 0; s < num_stages; s++) {
        pipeline->micro_batch_outputs[s] = cml_calloc(pipeline->num_micro_batches, sizeof(Tensor*));
        if (!pipeline->micro_batch_outputs[s]) {
            LOG_ERROR("Pipeline: failed to allocate micro-batch buffer for stage %d", s);
            for (int j = 0; j < s; j++)
                cml_free(pipeline->micro_batch_outputs[j]);
            cml_free(pipeline->micro_batch_outputs);
            cml_free(pipeline->stages);
            cml_free(pipeline);
            return NULL;
        }
    }

    LOG_INFO("Pipeline created: %d stages, %d micro-batches", num_stages,
             pipeline->num_micro_batches);
    return pipeline;
}

/**
 * Fill one stage's 1F1B program: warmup forwards, paired forward/backward steps, then remaining
 * backwards.
 * @param out (PipeUnit*)
 * @param stage (int)
 * @param P (int)
 * @param M (int)
 * @return (void)
 */
static void pipe_fill_stage_program(PipeUnit* out, int stage, int P, int M) {
    int k    = 0;
    int warm = P - 1 - stage;
    if (warm > M)
        warm = M;

    for (int m = 0; m < warm; m++)
        out[k++] = (PipeUnit){.stage = stage, .micro_batch = m, .kind = PIPE_UNIT_FORWARD};
    for (int i = 0; i < M - warm; i++) {
        out[k++] = (PipeUnit){.stage = stage, .micro_batch = warm + i, .kind = PIPE_UNIT_FORWARD};
        out[k++] = (PipeUnit){.stage = stage, .micro_batch = i, .kind = PIPE_UNIT_BACKWARD};
    }
    for (int m = M - warm; m < M; m++)
        out[k++] = (PipeUnit){.stage = stage, .micro_batch = m, .kind = PIPE_UNIT_BACKWARD};
}

/**
 * Build a caller-owned GPipe or 1F1B forward/backward schedule and write its unit count; NULL on
 * error.
 * @p out_num_units; returns NULL on bad args, overflow, or a scheduling stall.
 * @param num_stages (int)
 * @param num_micro_batches (int)
 * @param interleaved (bool)
 * @param out_num_units (int*)
 * @return (PipeUnit*)
 */
PipeUnit* cml_pipeline_build_schedule(int num_stages, int num_micro_batches, bool interleaved,
                                      int* out_num_units) {
    int P = num_stages, M = num_micro_batches;
    if (P <= 0 || M <= 0 || !out_num_units)
        return NULL;
    if ((long long)2 * P * M > INT_MAX)
        return NULL;

    int total     = 2 * P * M;
    PipeUnit* out = cml_malloc((size_t)total * sizeof(PipeUnit));
    if (!out)
        return NULL;

    int n = 0;
    if (!interleaved) {
        for (int s = 0; s < P; s++)
            for (int m = 0; m < M; m++)
                out[n++] = (PipeUnit){.stage = s, .micro_batch = m, .kind = PIPE_UNIT_FORWARD};
        for (int s = P - 1; s >= 0; s--)
            for (int m = 0; m < M; m++)
                out[n++] = (PipeUnit){.stage = s, .micro_batch = m, .kind = PIPE_UNIT_BACKWARD};
        *out_num_units = n;
        return out;
    }

    PipeUnit* prog = cml_malloc((size_t)P * (size_t)(2 * M) * sizeof(PipeUnit));
    bool* f_done   = cml_calloc((size_t)P * (size_t)M, sizeof(bool));
    bool* b_done   = cml_calloc((size_t)P * (size_t)M, sizeof(bool));
    int* pc        = cml_calloc((size_t)P, sizeof(int));
    if (!prog || !f_done || !b_done || !pc) {
        cml_free(prog);
        cml_free(f_done);
        cml_free(b_done);
        cml_free(pc);
        cml_free(out);
        return NULL;
    }

    for (int s = 0; s < P; s++)
        pipe_fill_stage_program(prog + (size_t)s * (size_t)(2 * M), s, P, M);

#define PIPE_NEXT(s) (prog[(size_t)(s) * (size_t)(2 * M) + (size_t)pc[s]])
#define PIPE_READY(u)                                                                              \
    ((u).kind == PIPE_UNIT_FORWARD                                                                 \
         ? ((u).stage == 0 ||                                                                      \
            f_done[(size_t)((u).stage - 1) * (size_t)M + (size_t)(u).micro_batch])                 \
         : (f_done[(size_t)(u).stage * (size_t)M + (size_t)(u).micro_batch] &&                     \
            ((u).stage == P - 1 ||                                                                 \
             b_done[(size_t)((u).stage + 1) * (size_t)M + (size_t)(u).micro_batch])))

    while (n < total) {
        bool progress = false;

        for (int s = P - 1; s >= 0 && !progress; s--) {
            if (pc[s] >= 2 * M)
                continue;
            PipeUnit u = PIPE_NEXT(s);
            if (u.kind != PIPE_UNIT_BACKWARD || !PIPE_READY(u))
                continue;
            b_done[(size_t)s * (size_t)M + (size_t)u.micro_batch] = true;
            out[n++]                                              = u;
            pc[s]++;
            progress = true;
        }
        for (int s = 0; s < P && !progress; s++) {
            if (pc[s] >= 2 * M)
                continue;
            PipeUnit u = PIPE_NEXT(s);
            if (u.kind != PIPE_UNIT_FORWARD || !PIPE_READY(u))
                continue;
            f_done[(size_t)s * (size_t)M + (size_t)u.micro_batch] = true;
            out[n++]                                              = u;
            pc[s]++;
            progress = true;
        }

        if (!progress) {
            LOG_ERROR("pipeline: 1F1B schedule stalled at %d/%d units (P=%d, M=%d)", n, total, P,
                      M);
            cml_free(prog);
            cml_free(f_done);
            cml_free(b_done);
            cml_free(pc);
            cml_free(out);
            return NULL;
        }
    }

#undef PIPE_NEXT
#undef PIPE_READY

    cml_free(prog);
    cml_free(f_done);
    cml_free(b_done);
    cml_free(pc);
    *out_num_units = n;
    return out;
}

/**
 * Copy rows [@p start, @p end) of @p input along dim 0 into a fresh
 * caller-owned tensor. Returns NULL on bad range or allocation/overflow.
 * @param input (Tensor*)
 * @param start (int)
 * @param end (int)
 * @return (Tensor*)
 */
static Tensor* slice_batch_dim(Tensor* input, int start, int end) {
    if (!input || input->ndim < 1 || input->dtype != DTYPE_FLOAT32 || start < 0 || end <= start ||
        end > input->shape[0])
        return NULL;

    tensor_ensure_executed(input);
    const float* src = (const float*)tensor_data_ptr(input);
    if (!src)
        return NULL;

    int slice_rows     = end - start;
    size_t row_elems   = input->numel / (size_t)input->shape[0];
    size_t slice_elems = (size_t)slice_rows * row_elems;
    if (row_elems > 0 && slice_elems / row_elems != (size_t)slice_rows) {
        return NULL;
    }

    float* slice_data = cml_malloc(slice_elems * sizeof(float));
    if (!slice_data)
        return NULL;

    memcpy(slice_data, src + (size_t)start * row_elems, slice_elems * sizeof(float));

    int* shape = cml_malloc(input->ndim * sizeof(int));
    if (!shape) {
        cml_free(slice_data);
        return NULL;
    }
    memcpy(shape, input->shape, input->ndim * sizeof(int));
    shape[0] = slice_rows;

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_data(slice_data, shape, input->ndim, &cfg);
    cml_free(slice_data);
    cml_free(shape);
    return result;
}

/**
 * Concatenate @p count tensors along dim 0 into a fresh caller-owned tensor
 * (inverse of slice_batch_dim). Returns NULL on bad args or allocation/overflow.
 * @param tensors (Tensor**)
 * @param count (int)
 * @return (Tensor*)
 */
static Tensor* concat_batch_dim(Tensor** tensors, int count) {
    if (!tensors || count <= 0 || !tensors[0])
        return NULL;

    size_t total_batch = 0;
    int ndim           = tensors[0]->ndim;
    if (ndim < 1 || tensors[0]->shape[0] <= 0)
        return NULL;
    size_t row_elems = tensors[0]->numel / (size_t)tensors[0]->shape[0];

    for (int i = 0; i < count; i++) {
        if (!tensors[i] || tensors[i]->ndim != ndim || tensors[i]->dtype != DTYPE_FLOAT32 ||
            tensors[i]->shape[0] < 0 ||
            tensors[i]->numel != (size_t)tensors[i]->shape[0] * row_elems)
            return NULL;
        total_batch += (size_t)tensors[i]->shape[0];
    }
    if (total_batch > INT_MAX)
        return NULL;

    size_t total_elems = total_batch * row_elems;
    if (row_elems > 0 && total_elems / row_elems != total_batch) {
        return NULL;
    }
    float* out_data = cml_malloc(total_elems * sizeof(float));
    if (!out_data)
        return NULL;

    size_t offset = 0;
    for (int i = 0; i < count; i++) {
        tensor_ensure_executed(tensors[i]);
        const float* src = (const float*)tensor_data_ptr(tensors[i]);
        if (!src) {
            cml_free(out_data);
            return NULL;
        }
        size_t chunk = tensors[i]->numel * sizeof(float);
        memcpy(out_data + offset, src, chunk);
        offset += tensors[i]->numel;
    }

    int* shape = cml_malloc(ndim * sizeof(int));
    if (!shape) {
        cml_free(out_data);
        return NULL;
    }
    memcpy(shape, tensors[0]->shape, ndim * sizeof(int));
    shape[0] = (int)total_batch;

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_data(out_data, shape, ndim, &cfg);
    cml_free(out_data);
    cml_free(shape);
    return result;
}

/**
 * Single-process pipeline forward over micro-batches; returns the concatenated last-stage output,
 * or NULL.
 * @param pipeline (CMLPipelineParallel*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_pipeline_forward(CMLPipelineParallel* pipeline, Tensor* input) {
    if (!pipeline || !input)
        return NULL;

    int num_mb     = pipeline->num_micro_batches;
    int num_stages = pipeline->num_stages;
    int batch_size = input->shape[0];

    if (batch_size <= 0 || num_mb <= 0) {
        LOG_ERROR("Pipeline forward: invalid batch_size=%d or num_micro_batches=%d", batch_size,
                  num_mb);
        return NULL;
    }

    for (int s = 0; s < num_stages; s++) {
        for (int mb = 0; mb < num_mb; mb++) {
            if (pipeline->micro_batch_outputs[s][mb])
                tensor_release(pipeline->micro_batch_outputs[s][mb]);
            pipeline->micro_batch_outputs[s][mb] = NULL;
        }
    }

    int mb_size = batch_size / num_mb;
    if (mb_size < 1)
        mb_size = 1;

    Tensor** input_slices = cml_malloc(num_mb * sizeof(Tensor*));
    if (!input_slices)
        return NULL;

    for (int mb = 0; mb < num_mb; mb++) {
        int start        = mb * mb_size;
        int end          = (mb == num_mb - 1) ? batch_size : start + mb_size;
        input_slices[mb] = slice_batch_dim(input, start, end);
        if (!input_slices[mb]) {
            LOG_ERROR("Pipeline forward: failed to slice input for micro-batch %d", mb);
            for (int j = 0; j < mb; j++)
                tensor_free(input_slices[j]);
            cml_free(input_slices);
            return NULL;
        }
    }

    int num_units = 0;
    PipeUnit* sched =
        cml_pipeline_build_schedule(num_stages, num_mb, pipeline->config.interleaved, &num_units);
    if (!sched) {
        for (int j = 0; j < num_mb; j++)
            tensor_free(input_slices[j]);
        cml_free(input_slices);
        return NULL;
    }

    for (int u = 0; u < num_units; u++) {
        if (sched[u].kind != PIPE_UNIT_FORWARD)
            continue;

        int stage = sched[u].stage;
        int mb    = sched[u].micro_batch;
        Tensor* mb_input =
            (stage == 0) ? input_slices[mb] : pipeline->micro_batch_outputs[stage - 1][mb];

        if (!mb_input) {
            LOG_ERROR("Pipeline forward: NULL input at stage %d, micro-batch %d", stage, mb);
            goto fwd_fail;
        }

        Tensor* mb_output = module_forward(pipeline->stages[stage].module, mb_input);
        if (!mb_output) {
            LOG_ERROR("Pipeline forward: module_forward failed at stage %d, micro-batch %d", stage,
                      mb);
            goto fwd_fail;
        }

        tensor_pin(mb_output);
        pipeline->micro_batch_outputs[stage][mb] = mb_output;
    }
    cml_free(sched);

    for (int mb = 0; mb < num_mb; mb++)
        tensor_free(input_slices[mb]);
    cml_free(input_slices);

    Tensor* final_output = concat_batch_dim(pipeline->micro_batch_outputs[num_stages - 1], num_mb);

    if (!final_output) {
        LOG_ERROR("Pipeline forward: failed to concatenate final outputs");
    }

    return final_output;

fwd_fail:
    cml_free(sched);
    for (int j = 0; j < num_mb; j++)
        tensor_free(input_slices[j]);
    cml_free(input_slices);
    return NULL;
}

/**
 * Single-process pipeline backward over cached micro-batch activations; returns 0 on success, -1 on
 * error.
 * @param pipeline (CMLPipelineParallel*)
 * @param grad_output (Tensor*)
 * @return (int)
 */
int cml_pipeline_backward(CMLPipelineParallel* pipeline, Tensor* grad_output) {
    if (!pipeline || !grad_output)
        return -1;

    int num_mb     = pipeline->num_micro_batches;
    int num_stages = pipeline->num_stages;
    int batch_size = grad_output->shape[0];

    if (batch_size <= 0 || num_mb <= 0) {
        LOG_ERROR("Pipeline backward: invalid batch_size=%d or num_micro_batches=%d", batch_size,
                  num_mb);
        return -1;
    }

    int mb_size = batch_size / num_mb;
    if (mb_size < 1)
        mb_size = 1;

    Tensor** grad_slices = cml_malloc(num_mb * sizeof(Tensor*));
    if (!grad_slices)
        return -1;

    for (int mb = 0; mb < num_mb; mb++) {
        int start       = mb * mb_size;
        int end         = (mb == num_mb - 1) ? batch_size : start + mb_size;
        grad_slices[mb] = slice_batch_dim(grad_output, start, end);
        if (!grad_slices[mb]) {
            LOG_ERROR("Pipeline backward: failed to slice grad for micro-batch %d", mb);
            for (int j = 0; j < mb; j++)
                tensor_free(grad_slices[j]);
            cml_free(grad_slices);
            return -1;
        }
    }

    bool interleaved = pipeline->config.interleaved;
    int num_units    = 0;
    PipeUnit* sched  = cml_pipeline_build_schedule(num_stages, num_mb, interleaved, &num_units);
    if (!sched) {
        for (int mb = 0; mb < num_mb; mb++)
            tensor_free(grad_slices[mb]);
        cml_free(grad_slices);
        return -1;
    }

    for (int u = 0; u < num_units; u++) {
        if (sched[u].kind != PIPE_UNIT_BACKWARD)
            continue;

        int stage         = sched[u].stage;
        int mb            = sched[u].micro_batch;
        Tensor* mb_output = pipeline->micro_batch_outputs[stage][mb];
        if (!mb_output) {
            LOG_ERROR("Pipeline backward: NULL cached output at stage %d, micro-batch %d", stage,
                      mb);
            continue;
        }

        if (stage == num_stages - 1)
            tensor_backward(mb_output, grad_slices[mb], false, false);

        LOG_DEBUG("Pipeline backward: completed stage %d, micro-batch %d", stage, mb);

        if (interleaved && stage == 0) {
            for (int s = 0; s < num_stages; s++) {
                if (pipeline->micro_batch_outputs[s][mb])
                    tensor_release(pipeline->micro_batch_outputs[s][mb]);
                pipeline->micro_batch_outputs[s][mb] = NULL;
            }
        }
    }
    cml_free(sched);

    for (int mb = 0; mb < num_mb; mb++)
        tensor_free(grad_slices[mb]);
    cml_free(grad_slices);

    LOG_DEBUG("Pipeline backward completed: %d stages, %d micro-batches", num_stages, num_mb);
    return 0;
}

#define PIPE_META_LEN 9
#define PIPE_MAX_NDIM 8

/**
 * Send an activation for micro-batch mb: shape header on tag 2*mb, data on tag 2*mb+1.
 * @param t (Tensor*)
 * @param dst (int)
 * @param mb (int)
 * @return (int)
 */
static int pipe_send_tensor(Tensor* t, int dst, int mb) {
    if (!t || t->ndim < 1 || t->ndim > PIPE_MAX_NDIM || t->dtype != DTYPE_FLOAT32)
        return -1;
    tensor_ensure_executed(t);
    if (!t->data)
        return -1;

    float meta[PIPE_META_LEN];
    memset(meta, 0, sizeof(meta));
    meta[0] = (float)t->ndim;
    for (int i = 0; i < t->ndim && i < PIPE_MAX_NDIM; i++)
        meta[1 + i] = (float)t->shape[i];

    int mshape[1] = {PIPE_META_LEN};
    Tensor mt;
    memset(&mt, 0, sizeof(mt));
    mt.data   = meta;
    mt.numel  = PIPE_META_LEN;
    mt.ndim   = 1;
    mt.shape  = mshape;
    mt.dtype  = DTYPE_FLOAT32;
    mt.device = DEVICE_CPU;

    if (cml_dist_send(&mt, dst, 2 * mb) != 0)
        return -1;
    return cml_dist_send(t, dst, 2 * mb + 1);
}

/**
 * Receive an activation sent by pipe_send_tensor; returns a caller-owned tensor, or NULL on error.
 * @param src (int)
 * @param mb (int)
 * @return (Tensor*)
 */
static Tensor* pipe_recv_tensor(int src, int mb) {
    float meta[PIPE_META_LEN];
    int mshape[1] = {PIPE_META_LEN};
    Tensor mt;
    memset(&mt, 0, sizeof(mt));
    mt.data   = meta;
    mt.numel  = PIPE_META_LEN;
    mt.ndim   = 1;
    mt.shape  = mshape;
    mt.dtype  = DTYPE_FLOAT32;
    mt.device = DEVICE_CPU;
    if (cml_dist_recv(&mt, src, 2 * mb) != 0)
        return NULL;

    if (!(meta[0] >= 1.0f && meta[0] <= (float)PIPE_MAX_NDIM))
        return NULL;
    int ndim = (int)meta[0];
    int shape[PIPE_MAX_NDIM];
    size_t numel = 0;
    for (int i = 0; i < ndim; i++) {
        if (!(meta[1 + i] >= 0.0f && meta[1 + i] <= 16777216.0f))
            return NULL;
        shape[i] = (int)meta[1 + i];
    }
    if (!tensor_numel_checked(shape, ndim, &numel))
        return NULL;

    float* data = (float*)cml_malloc(numel * sizeof(float));
    if (!data)
        return NULL;
    Tensor rt;
    memset(&rt, 0, sizeof(rt));
    rt.data   = data;
    rt.numel  = numel;
    rt.ndim   = ndim;
    rt.shape  = shape;
    rt.dtype  = DTYPE_FLOAT32;
    rt.device = DEVICE_CPU;
    if (cml_dist_recv(&rt, src, 2 * mb + 1) != 0) {
        cml_free(data);
        return NULL;
    }

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* out = tensor_from_data(data, shape, ndim, &cfg);
    cml_free(data);
    return out;
}

/**
 * Free the cross-rank forward cache (per-micro-batch stage inputs and outputs)
 * and null the pointers, so a new dist forward can start clean.
 * @param p (CMLPipelineParallel*)
 * @return (void)
 */
static void dist_free_cache(CMLPipelineParallel* p) {
    if (p->dist_stage_inputs) {
        for (int mb = 0; mb < p->num_micro_batches; mb++)
            if (p->dist_stage_inputs[mb])
                tensor_free(p->dist_stage_inputs[mb]);
        cml_free(p->dist_stage_inputs);
        p->dist_stage_inputs = NULL;
    }
    if (p->dist_stage_outputs) {
        for (int mb = 0; mb < p->num_micro_batches; mb++)
            if (p->dist_stage_outputs[mb])
                tensor_release(p->dist_stage_outputs[mb]);
        cml_free(p->dist_stage_outputs);
        p->dist_stage_outputs = NULL;
    }
}

/**
 * Cross-rank pipeline forward where rank r runs stage r; returns the output on the last rank, NULL
 * elsewhere.
 * @param pipeline (CMLPipelineParallel*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_pipeline_dist_forward(CMLPipelineParallel* pipeline, Tensor* input) {
    if (!pipeline)
        return NULL;
    DistProcessGroup* g = pipeline->group;
    if (!g || g->world_size != pipeline->num_stages) {
        LOG_ERROR("dist pipeline: world_size (%d) must equal num_stages (%d)",
                  g ? g->world_size : -1, pipeline->num_stages);
        return NULL;
    }

    int rank      = g->rank;
    int P         = pipeline->num_stages;
    int M         = pipeline->num_micro_batches;
    Module* stage = pipeline->stages[rank].module;
    if (!stage) {
        LOG_ERROR("dist pipeline: rank %d has no stage module", rank);
        return NULL;
    }

    dist_free_cache(pipeline);
    pipeline->dist_stage_inputs  = cml_calloc((size_t)M, sizeof(Tensor*));
    pipeline->dist_stage_outputs = cml_calloc((size_t)M, sizeof(Tensor*));
    if (!pipeline->dist_stage_inputs || !pipeline->dist_stage_outputs) {
        dist_free_cache(pipeline);
        return NULL;
    }

    int batch   = (rank == 0 && input) ? input->shape[0] : 0;
    int mb_size = (batch > 0) ? (batch / M > 0 ? batch / M : 1) : 0;

    Tensor** last_outputs = (rank == P - 1) ? cml_calloc((size_t)M, sizeof(Tensor*)) : NULL;
    if (rank == P - 1 && !last_outputs) {
        dist_free_cache(pipeline);
        return NULL;
    }

    for (int mb = 0; mb < M; mb++) {
        Tensor* x;
        if (rank == 0) {
            int start = mb * mb_size;
            int end   = (mb == M - 1) ? batch : start + mb_size;
            if (!input || start >= end) {
                LOG_ERROR("dist pipeline: bad input slice");
                goto fail;
            }
            x = slice_batch_dim(input, start, end);
        } else {
            x = pipe_recv_tensor(rank - 1, mb);
        }
        if (!x) {
            LOG_ERROR("dist pipeline: rank %d could not obtain input mb %d", rank, mb);
            goto fail;
        }

        tensor_set_requires_grad(x, true);
        Tensor* y = module_forward(stage, x);
        if (!y) {
            tensor_free(x);
            LOG_ERROR("dist pipeline: stage forward failed");
            goto fail;
        }
        tensor_ensure_executed(y);

        tensor_pin(y);
        pipeline->dist_stage_inputs[mb]  = x;
        pipeline->dist_stage_outputs[mb] = y;

        if (rank < P - 1) {
            if (pipe_send_tensor(y, rank + 1, mb) != 0) {
                LOG_ERROR("dist pipeline: send failed");
                goto fail;
            }
        } else {
            last_outputs[mb] = tensor_clone(y);
        }
    }

    if (rank == P - 1) {
        Tensor* out = concat_batch_dim(last_outputs, M);
        for (int mb = 0; mb < M; mb++)
            if (last_outputs[mb])
                tensor_free(last_outputs[mb]);
        cml_free(last_outputs);
        return out;
    }
    return NULL;

fail:
    if (last_outputs) {
        for (int mb = 0; mb < M; mb++)
            if (last_outputs[mb])
                tensor_free(last_outputs[mb]);
        cml_free(last_outputs);
    }
    return NULL;
}

/**
 * Cross-rank pipeline backward following cml_pipeline_dist_forward; returns 0 on success, -1 on
 * error.
 * @param pipeline (CMLPipelineParallel*)
 * @param grad_output (Tensor*)
 * @return (int)
 */
int cml_pipeline_dist_backward(CMLPipelineParallel* pipeline, Tensor* grad_output) {
    if (!pipeline)
        return -1;
    DistProcessGroup* g = pipeline->group;
    if (!g || g->world_size != pipeline->num_stages)
        return -1;

    int rank = g->rank;
    int P    = pipeline->num_stages;
    int M    = pipeline->num_micro_batches;
    if (!pipeline->dist_stage_outputs || !pipeline->dist_stage_inputs) {
        LOG_ERROR("dist pipeline backward: run cml_pipeline_dist_forward first");
        return -1;
    }

    int mb_size = 0;
    if (rank == P - 1) {
        if (!grad_output) {
            LOG_ERROR("dist pipeline backward: last rank needs grad_output");
            return -1;
        }
        int gb  = grad_output->shape[0];
        mb_size = gb / M > 0 ? gb / M : 1;
    }

    for (int mb = 0; mb < M; mb++) {
        Tensor* out = pipeline->dist_stage_outputs[mb];
        Tensor* in  = pipeline->dist_stage_inputs[mb];
        if (!out || !in)
            return -1;

        Tensor* gout;
        if (rank == P - 1) {
            int start = mb * mb_size;
            int end   = (mb == M - 1) ? grad_output->shape[0] : start + mb_size;
            gout      = slice_batch_dim(grad_output, start, end);
        } else {
            gout = pipe_recv_tensor(rank + 1, mb);
        }
        if (!gout)
            return -1;

        tensor_backward(out, gout, false, false);
        tensor_free(gout);

        if (rank > 0) {
            if (!in->grad) {
                LOG_ERROR("dist pipeline backward: no input grad at rank %d", rank);
                return -1;
            }
            if (pipe_send_tensor(in->grad, rank - 1, mb) != 0)
                return -1;
        }
    }
    return 0;
}

/**
 * Free the pipeline: the cross-rank cache, all cached micro-batch activations,
 * the stage copy, and the struct. Does not free the stage modules themselves.
 * @param pipeline (CMLPipelineParallel*)
 * @return (void)
 */
void cml_pipeline_free(CMLPipelineParallel* pipeline) {
    if (!pipeline)
        return;

    dist_free_cache(pipeline);

    if (pipeline->micro_batch_outputs) {
        for (int s = 0; s < pipeline->num_stages; s++) {
            if (pipeline->micro_batch_outputs[s]) {
                for (int mb = 0; mb < pipeline->num_micro_batches; mb++) {
                    if (pipeline->micro_batch_outputs[s][mb]) {
                        tensor_release(pipeline->micro_batch_outputs[s][mb]);
                    }
                }
                cml_free(pipeline->micro_batch_outputs[s]);
            }
        }
        cml_free(pipeline->micro_batch_outputs);
    }

    cml_free(pipeline->stages);
    cml_free(pipeline);
}
