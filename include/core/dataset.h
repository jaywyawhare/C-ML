#ifndef CML_CORE_DATASET_H
#define CML_CORE_DATASET_H

#include "tensor/tensor.h"
#include "core/logging.h"
#include "core/augmentation.h"

#ifdef __cplusplus
extern "C" {
#endif

struct Dataset;
struct DataLoader;
struct Batch;

typedef struct Dataset {
    const char* name;

    Tensor* X;
    Tensor* y;
    int num_samples;
    int input_size;
    int output_size;

    DType dtype;
    DeviceType device;
    bool is_normalized;
    bool is_shuffled;

    float* feature_means;
    float* feature_stds;
    float* feature_mins;
    float* feature_maxs;

    char** feature_names;
    char** class_names;
    int num_classes;

    int* indices;
    bool is_loaded;
    char* filepath;
    void* user_data;
} Dataset;

typedef struct DataLoader {
    Dataset* dataset;

    int batch_size;
    bool shuffle;
    bool drop_last;
    int num_workers;
    int prefetch_factor;
    bool pin_memory;

    int current_batch;
    int total_batches;
    int* batch_indices;

    void (*on_batch_start)(struct Batch* batch);
    void (*on_batch_end)(struct Batch* batch);

    int* shuffled_indices;
    int current_epoch;
    void* user_data;

    void* prefetch_queue;
    void* worker_threads;
    void* worker_contexts;
    int num_active_workers;
    int prefetch_cursor;
} DataLoader;

typedef struct Batch {
    Tensor* X;
    Tensor* y;
    int batch_size;
    int batch_index;
    int epoch;
    void* user_data;
} Batch;

Dataset* dataset_create(void);
Dataset* dataset_from_arrays(float* X, float* y, int num_samples, int input_size, int output_size);
int dataset_load_arrays(Dataset* dataset, float* X, float* y, int num_samples, int input_size,
                        int output_size);
int dataset_load_file(Dataset* dataset, const char* filepath, const char* format);
void dataset_free(Dataset* dataset);

int dataset_split(Dataset* dataset, float train_ratio, Dataset** train_dataset,
                  Dataset** val_dataset);
int dataset_split_three(Dataset* dataset, float train_ratio, float val_ratio,
                        Dataset** train_dataset, Dataset** val_dataset, Dataset** test_dataset);
int dataset_normalize(Dataset* dataset, const char* method);
int dataset_shuffle(Dataset* dataset, unsigned int seed);

/**
 * Build a new dataset from the rows at @p indices (deep copy; caller frees).
 * @param dataset (Dataset*)
 * @param indices (const int*)
 * @param count (int)
 * @return (Dataset*)
 */
Dataset* dataset_gather(Dataset* dataset, const int* indices, int count);

/**
 * K-fold split: one fold becomes the validation set and the rest the training set.
 * @param dataset (Dataset*)
 * @param k (int) - number of folds, at least 2
 * @param fold (int) - validation fold, in [0, k)
 * @param shuffle (bool) - permute the rows first, deterministically by seed
 * @param seed (unsigned int)
 * @param train (Dataset**) - receives a new dataset the caller frees
 * @param val (Dataset**) - receives a new dataset the caller frees
 * @return (int) - 0 on success
 */
int dataset_kfold(Dataset* dataset, int k, int fold, bool shuffle, unsigned int seed,
                  Dataset** train, Dataset** val);

/**
 * Stratified k-fold split of a single-output dataset, keeping class balance even across folds.
 * @param dataset (Dataset*)
 * @param k (int) - number of folds
 * @param fold (int) - validation fold, in [0, k)
 * @param seed (unsigned int)
 * @param train (Dataset**) - receives a new dataset the caller frees
 * @param val (Dataset**) - receives a new dataset the caller frees
 * @return (int) - 0 on success
 */
int dataset_kfold_stratified(Dataset* dataset, int k, int fold, unsigned int seed, Dataset** train,
                             Dataset** val);
int dataset_get_statistics(Dataset* dataset, void* stats);

DataLoader* dataloader_create(Dataset* dataset, int batch_size, bool shuffle);
void dataloader_free(DataLoader* dataloader);
int dataloader_reset(DataLoader* dataloader);

Batch* dataloader_next_batch(DataLoader* dataloader);
bool dataloader_has_next(DataLoader* dataloader);
int dataloader_get_batch_count(DataLoader* dataloader);
int dataloader_get_current_batch(DataLoader* dataloader);

void batch_free(Batch* batch);
Tensor* batch_get_input(Batch* batch);
Tensor* batch_get_targets(Batch* batch);
int batch_get_size(Batch* batch);

void dataset_print_summary(Dataset* dataset);
void batch_print_summary(Batch* batch);
size_t dataset_get_memory_usage(Dataset* dataset);
bool dataset_is_valid(Dataset* dataset);
Dataset* dataset_copy(Dataset* dataset);

DataLoader* dataloader_create_with_workers(Dataset* dataset, int batch_size, bool shuffle,
                                           int num_workers);
int dataloader_get_batch_tensors(DataLoader* loader, Tensor*** batch_inputs,
                                 Tensor*** batch_targets);

typedef int (*BatchCallback)(Tensor** inputs, Tensor** targets, int batch_size, void* user_data);
int dataloader_for_each(DataLoader* loader, BatchCallback callback, void* user_data);

Dataset* dataset_xor(void);
Dataset* dataset_random_classification(int num_samples, int num_features, int num_classes);

/**
 * mean/std NULL for auto-compute
 * @param dataset (Dataset*)
 * @param mean (float*)
 * @param std (float*)
 * @return (int)
 */
int transform_normalize(Dataset* dataset, float* mean, float* std);

#ifdef __cplusplus
}
#endif

#endif
