#ifndef CML_DATASETS_H
#define CML_DATASETS_H

#include "core/dataset.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

Dataset* cml_dataset_load(const char* name);

/**
 * Read CIFAR binary records from @p f into X/y starting at *offset, up to @p max samples.
 * @param f (FILE*)
 * @param label_bytes (int)
 * @param label_index (int)
 * @param X (float*)
 * @param y (float*)
 * @param max (int)
 * @param offset (int*)
 * @return (void)
 */
void cml_cifar_read_batch(FILE* f, int label_bytes, int label_index, float* X, float* y, int max,
                          int* offset);

typedef enum {
    CML_CSV_DATE_ISO = 0,
    CML_CSV_DATE_DMY,
    CML_CSV_DATE_MDY,
} CSVDateOrder;

typedef struct {
    int target_col;
    int header;
    char delimiter;
    CSVDateOrder date_order;
    int expand_datetime;
    int cyclical;
} CSVParseOptions;

/**
 * Auto-detects header row, delimiter, and string labels; expands date/time columns.
 * @param filepath (const char*)
 * @param target_col (int)
 * @return (Dataset*)
 */
Dataset* cml_dataset_from_csv(const char* filepath, int target_col);

/**
 * Returns cached path (static buffer) if file already exists.
 * @param url (const char*)
 * @param filename (const char*)
 * @return (const char*)
 */
const char* cml_dataset_download(const char* url, const char* filename);

/**
 * Create a directory and its parents; 0 on success, -1 on failure.
 * @param path (const char*)
 * @return (int)
 */
int cml_dataset_mkdirs(const char* path);

/**
 * Fetch url into path via curl/wget without a shell; max_time_s <= 0 means no limit.
 * @param url (const char*)
 * @param path (const char*)
 * @param max_time_s (int)
 * @return (int)
 */
int cml_dataset_fetch_url(const char* url, const char* path, int max_time_s);

const char* cml_dataset_cache_dir(void);

void cml_dataset_set_cache_dir(const char* dir);

void cml_dataset_compute_stats(Dataset* ds);

float* cml_idx_load_images(const char* path, int* n, int* rows, int* cols);

float* cml_idx_load_labels(const char* path, int* n);

int cml_csv_parse(const char* filepath, int target_col, float** X_out, float** y_out,
                  int* num_samples, int* num_features, int* num_classes, char*** class_names_out);

/**
 * Default parse options: last column target, auto header/delimiter, ISO dates,
 * date/time expansion on, no cyclical encoding.
 * @return (CSVParseOptions)
 */
CSVParseOptions cml_csv_default_options(void);

/**
 * Parse a CSV with full options; outputs are cml_malloc'd, returns 0 on success.
 * @param filepath (const char*)
 * @param opts (const CSVParseOptions*)
 * @param X_out (float**)
 * @param y_out (float**)
 * @param num_samples (int*)
 * @param num_features (int*)
 * @param num_classes (int*)
 * @param class_names_out (char***)
 * @param feature_names_out (char***)
 * @return (int)
 */
int cml_csv_parse_ex(const char* filepath, const CSVParseOptions* opts, float** X_out,
                     float** y_out, int* num_samples, int* num_features, int* num_classes,
                     char*** class_names_out, char*** feature_names_out);

const float* cml_builtin_airline_data(int* n);

const float* cml_builtin_digits_data(int* n, int* features);
const float* cml_builtin_digits_labels(int* n);

#ifdef __cplusplus
}
#endif

#endif
