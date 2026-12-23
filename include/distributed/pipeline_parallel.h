#ifndef CML_PIPELINE_PARALLEL_H
#define CML_PIPELINE_PARALLEL_H

#include "distributed/distributed.h"
#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PipelineStage {
    Module* module;
    int device_id;
    DeviceType device;
    int stage_id;
} PipelineStage;

typedef struct {
    int num_micro_batches;
    int num_stages;
    bool interleaved;
} PipelineConfig;

typedef enum { PIPE_UNIT_FORWARD = 0, PIPE_UNIT_BACKWARD = 1 } PipeUnitKind;

typedef struct {
    int stage;
    int micro_batch;
    PipeUnitKind kind;
} PipeUnit;

typedef struct CMLPipelineParallel {
    PipelineStage* stages;
    int num_stages;
    PipelineConfig config;
    DistProcessGroup* group;

    Tensor*** micro_batch_outputs;
    int num_micro_batches;

    Tensor** dist_stage_inputs;
    Tensor** dist_stage_outputs;
} CMLPipelineParallel;

CMLPipelineParallel* cml_pipeline_create(PipelineStage* stages, int num_stages,
                                         const PipelineConfig* config);

/**
 * Build a GPipe or 1F1B execution order of forward and backward units.
 * @param num_stages (int)
 * @param num_micro_batches (int)
 * @param interleaved (bool) - true for 1F1B, false for GPipe
 * @param out_num_units (int*) - receives the length of the schedule
 * @return (PipeUnit*) - free with cml_free, NULL on bad input
 */
PipeUnit* cml_pipeline_build_schedule(int num_stages, int num_micro_batches, bool interleaved,
                                      int* out_num_units);

Tensor* cml_pipeline_forward(CMLPipelineParallel* pipeline, Tensor* input);

/**
 * Back-propagate every unit in schedule order; under 1F1B this consumes the forward cache.
 * @param pipeline (CMLPipelineParallel*)
 * @param grad_output (Tensor*)
 * @return (int)
 */
int cml_pipeline_backward(CMLPipelineParallel* pipeline, Tensor* grad_output);

/**
 * Run this rank's stage of a pipeline forward pass that spans ranks.
 * @param pipeline (CMLPipelineParallel*)
 * @param input (Tensor*)
 * @return (Tensor*) - output on the last rank, NULL elsewhere
 */
Tensor* cml_pipeline_dist_forward(CMLPipelineParallel* pipeline, Tensor* input);

/**
 * Run this rank's stage of the distributed backward; must follow cml_pipeline_dist_forward.
 * @param pipeline (CMLPipelineParallel*)
 * @param grad_output (Tensor*)
 * @return (int)
 */
int cml_pipeline_dist_backward(CMLPipelineParallel* pipeline, Tensor* grad_output);

void cml_pipeline_free(CMLPipelineParallel* pipeline);

#ifdef __cplusplus
}
#endif

#endif
