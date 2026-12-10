#ifndef CML_TRAINING_METRICS_H
#define CML_TRAINING_METRICS_H

#include <stddef.h>
#include <stdbool.h>
#include <time.h>
#include "core/cml_flags.h"

typedef struct Module Module;
typedef struct Optimizer Optimizer;
typedef struct Tensor Tensor;
typedef struct Dataset Dataset;

/**
 * Per-epoch distribution summary of a parameter population, with percentiles from a fixed-bin
 * histogram.
 */
typedef struct {
    float min, p25, p50, p75, max;
    float mean, std;
    float frac_zero;
    float frac_nonfinite;
} DistributionSummary;

typedef struct {
    float* epoch_training_losses;
    float* epoch_training_accuracies;

    float* epoch_testing_losses;
    float* epoch_testing_accuracies;

    float* epoch_validation_losses;
    float* epoch_validation_accuracies;

    size_t num_epochs;
    float best_loss;
    float best_accuracy;
    int total_params;
    int trainable_params;
    char* model_summary;

    float* epoch_times;
    float total_time;
    double epoch_start_time;

    float learning_rate;
    float* epoch_learning_rates;
    char* lr_schedule;
    char* lr_schedule_params;
    float gradient_norm;
    DistributionSummary* epoch_grad_dist;
    DistributionSummary* epoch_weight_dist;
    bool has_distributions;

    float loss_reduction_rate;
    float loss_stability;

    bool early_stopped;
    size_t expected_epochs;
    size_t actual_epochs;
} TrainingMetrics;

/**
 * Return the float32 data of `t` and its element count, or NULL if not float32 or without data.
 * @param t (Tensor*)
 * @param num_elements (size_t*)
 * @return (float*)
 */
float* cml_tensor_float_buffer(Tensor* t, size_t* num_elements);

TrainingMetrics* training_metrics_create(size_t num_epochs);
void training_metrics_start_epoch(TrainingMetrics* metrics);
void training_metrics_record_epoch(TrainingMetrics* metrics, size_t epoch, float loss,
                                   float accuracy);

/**
 * Record train plus optional test/val loss and accuracy for `epoch`. A split is recorded only
 * when its loss and accuracy are both finite and non-negative: pass NAN for one that is absent.
 * @param metrics (TrainingMetrics*)
 * @param epoch (size_t)
 * @param train_loss (float)
 * @param train_accuracy (float)
 * @param test_loss (float)
 * @param test_accuracy (float)
 * @param val_loss (float)
 * @param val_accuracy (float)
 * @return (void)
 */
void training_metrics_record_epoch_full(TrainingMetrics* metrics, size_t epoch, float train_loss,
                                        float train_accuracy, float test_loss, float test_accuracy,
                                        float val_loss, float val_accuracy);

void training_metrics_set_summary(TrainingMetrics* metrics, const char* summary);
void training_metrics_set_params(TrainingMetrics* metrics, int total, int trainable);
void training_metrics_record_epoch_time(TrainingMetrics* metrics, size_t epoch, float time_seconds);
void training_metrics_set_learning_rate(TrainingMetrics* metrics, float lr, const char* scheduler);
void training_metrics_set_lr_schedule_params(TrainingMetrics* metrics, const char* params);
void training_metrics_set_gradient_norm(TrainingMetrics* metrics, float grad_norm);
float training_metrics_calculate_gradient_norm(TrainingMetrics* metrics, void** parameters,
                                               int num_parameters);

/**
 * Summarise the weight and gradient populations for `epoch`. Call once per
 * epoch, after backward; skipped cheaply when the arrays were never allocated.
 * @param metrics (TrainingMetrics*)
 * @param epoch (size_t)
 * @param parameters (void**)
 * @param num_parameters (int)
 * @return (void)
 */
void training_metrics_record_distributions(TrainingMetrics* metrics, size_t epoch,
                                           void** parameters, int num_parameters);

/**
 * Write the metrics as JSON to `path`; `incremental` marks the run as still training. Returns 0
 * on success (and under NO_EXPORT), negative on error.
 * @param metrics (const TrainingMetrics*)
 * @param path (const char*)
 * @param incremental (bool)
 * @return (int)
 */
int training_metrics_export_json(const TrainingMetrics* metrics, const char* path,
                                 bool incremental);
int training_metrics_export_epoch_update(const TrainingMetrics* metrics, size_t epoch,
                                         const char* path);
int training_metrics_export_architecture(Module* module, const char* path);
void training_metrics_free(TrainingMetrics* metrics);
void training_metrics_log(TrainingMetrics* metrics, size_t epoch);

/**
 * Training step helper: forward pass, loss, backward, optimizer step,
 * and automatic metrics recording.
 * @param model (Module*)
 * @param X (Tensor*)
 * @param y (Tensor*)
 * @param loss_fn (Tensor* (*)(Tensor*, Tensor*))
 * @param optimizer (Optimizer*)
 * @param epoch (size_t)
 * @param loss_out (float*)
 * @param accuracy_out (float*)
 * @return (int)
 */
int training_metrics_step(Module* model, Tensor* X, Tensor* y, Tensor* (*loss_fn)(Tensor*, Tensor*),
                          Optimizer* optimizer, size_t epoch, float* loss_out, float* accuracy_out);

TrainingMetrics* training_metrics_get_global(void);
void training_metrics_auto_capture_loss(Tensor* loss_tensor);
void training_metrics_auto_capture_optimizer(Optimizer* optimizer);

/**
 * Record (prediction, target) from a classification loss so per-epoch accuracy can be computed.
 * @param prediction (Tensor*)
 * @param target (Tensor*)
 * @return (void)
 */
void training_metrics_note_prediction(Tensor* prediction, Tensor* target);
void training_metrics_init_global(void);
/**
 * Drop any capture state pointing at @p obj (a Module or Tensor) before it is freed.
 * @param obj (const void*)
 * @return (void)
 */
void training_metrics_forget(const void* obj);
void training_metrics_cleanup_global(void);
void training_metrics_mark_zero_grad(void);

void training_metrics_set_expected_epochs(size_t num_epochs);
void training_metrics_register_model(Module* model);
void training_metrics_auto_export_architecture(Module* model);
void training_metrics_auto_capture_train_accuracy(float train_accuracy);
void training_metrics_auto_capture_validation(float val_loss, float val_accuracy);
void training_metrics_auto_capture_test(float test_loss, float test_accuracy);
int training_metrics_evaluate_dataset(Module* model, Dataset* dataset,
                                      Tensor* (*loss_fn)(Tensor*, Tensor*), bool is_validation);
void training_metrics_mark_early_stop(size_t actual_epochs);

/**
 * Close the current epoch and export; required each epoch under manual epoch control.
 * @return (void)
 */
void training_metrics_complete_epoch(void);

#endif
