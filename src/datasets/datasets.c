#define _POSIX_C_SOURCE 200809L
#include "datasets/datasets.h"
#include "core/logging.h"
#include "core/config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <errno.h>
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#define cml_mkdir_(p) _mkdir(p)
#else
#include <sys/wait.h>
#include <fcntl.h>
#include <spawn.h>
#define cml_mkdir_(p) mkdir((p), 0755)
#endif
#include <ctype.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Compute per-feature mean, std, min, and max over the dataset's X matrix and
 * store them on the Dataset (allocating the stat arrays). No-op if X is empty.
 * @param ds (Dataset*)
 * @return (void)
 */
void cml_dataset_compute_stats(Dataset* ds) {
    if (!ds || !ds->X || ds->num_samples == 0 || ds->input_size == 0)
        return;

    int n    = ds->num_samples;
    int nf   = ds->input_size;
    float* X = (float*)tensor_data_ptr(ds->X);
    if (!X)
        return;

    ds->feature_means = cml_calloc(nf, sizeof(float));
    ds->feature_stds  = cml_calloc(nf, sizeof(float));
    ds->feature_mins  = cml_malloc(sizeof(float) * nf);
    ds->feature_maxs  = cml_malloc(sizeof(float) * nf);
    if (!ds->feature_means || !ds->feature_stds || !ds->feature_mins || !ds->feature_maxs)
        return;

    for (int j = 0; j < nf; j++) {
        ds->feature_mins[j] = X[j];
        ds->feature_maxs[j] = X[j];
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < nf; j++) {
            float v = X[(size_t)i * nf + j];
            ds->feature_means[j] += v;
            if (v < ds->feature_mins[j])
                ds->feature_mins[j] = v;
            if (v > ds->feature_maxs[j])
                ds->feature_maxs[j] = v;
        }
    }
    for (int j = 0; j < nf; j++)
        ds->feature_means[j] /= n;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < nf; j++) {
            float d = X[(size_t)i * nf + j] - ds->feature_means[j];
            ds->feature_stds[j] += d * d;
        }
    }
    for (int j = 0; j < nf; j++) {
        ds->feature_stds[j] = sqrtf(ds->feature_stds[j] / n);
    }
}

static char g_cache_dir[512] = "";

/**
 * Return the dataset cache directory, lazily defaulting to $HOME/.cml/datasets
 * (or under cml_temp_dir() when HOME is unset). Points to a static buffer.
 * @return (const char*)
 */
const char* cml_dataset_cache_dir(void) {
    if (g_cache_dir[0] == '\0') {
        const char* home = getenv("HOME");
        if (!home || !home[0])
            home = cml_temp_dir();
        snprintf(g_cache_dir, sizeof(g_cache_dir), "%s/.cml/datasets", home);
    }
    return g_cache_dir;
}

/**
 * Override the dataset cache directory used by subsequent downloads.
 * @param dir (const char*)
 * @return (void)
 */
void cml_dataset_set_cache_dir(const char* dir) {
    if (dir)
        snprintf(g_cache_dir, sizeof(g_cache_dir), "%s", dir);
}

#ifdef _WIN32
/**
 * Run argv[0] from PATH and wait for it, without a shell.
 * @param argv (char* const*)
 * @return (int)
 */
static int run_quiet(char* const argv[]) {
    intptr_t rc = _spawnvp(_P_WAIT, argv[0], (const char* const*)argv);
    return rc == 0 ? 0 : -1;
}
#else
extern char** environ;

/**
 * Run argv[0] from PATH with stdout/stderr sent to /dev/null, without a shell.
 * @param argv (char* const*)
 * @return (int)
 */
static int run_quiet(char* const argv[]) {
    posix_spawn_file_actions_t fa;
    if (posix_spawn_file_actions_init(&fa) != 0)
        return -1;
    posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    pid_t pid;
    int rc = posix_spawnp(&pid, argv[0], &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0)
        return -1;
    int status;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR)
            return -1;
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? 0 : -1;
}
#endif

/**
 * Create the directory (and parents) if it does not already exist. Returns 0 on
 * success, -1 on failure.
 * @param path (const char*)
 * @return (int)
 */
int cml_dataset_mkdirs(const char* path) {
    char buf[1024];
    if (snprintf(buf, sizeof(buf), "%s", path) >= (int)sizeof(buf))
        return -1;
    for (char* p = buf + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        if (cml_mkdir_(buf) != 0 && errno != EEXIST)
            return -1;
        *p = '/';
    }
    if (cml_mkdir_(buf) != 0 && errno != EEXIST)
        return -1;
    return 0;
}

/**
 * Fetch url into path via curl (wget fallback) without a shell, staging in path.part.
 * @param url (const char*)
 * @param path (const char*)
 * @param max_time_s (int)
 * @return (int)
 */
int cml_dataset_fetch_url(const char* url, const char* path, int max_time_s) {
    char part[1100], max_time[16];
    if (!url || !path || snprintf(part, sizeof(part), "%s.part", path) >= (int)sizeof(part))
        return -1;
    snprintf(max_time, sizeof(max_time), "%d", max_time_s > 0 ? max_time_s : 0);
    char* curl_argv[] = {"curl", "-fsSL", "--connect-timeout", "10", "--max-time", max_time, "-o",
                         part,   "--",    (char*)url,          NULL};
    char* wget_argv[] = {"wget", "-q", "--timeout=10", "-O", part, "--", (char*)url, NULL};

    int ret = run_quiet(curl_argv);
    if (ret != 0)
        ret = run_quiet(wget_argv);
    struct stat st;
    if (ret != 0 || stat(part, &st) != 0 || st.st_size == 0 || rename(part, path) != 0) {
        remove(part);
        return -1;
    }
    return 0;
}

/**
 * Download url into the cache as filename unless cached; returns a thread-local path, or NULL on
 * failure.
 * @param url (const char*)
 * @param filename (const char*)
 * @return (const char*)
 */
const char* cml_dataset_download(const char* url, const char* filename) {
    const char* dir = cml_dataset_cache_dir();
    cml_dataset_mkdirs(dir);

    static __thread char path[1024];
    if (!url || !filename || !*filename || strchr(filename, '/') || strcmp(filename, "..") == 0 ||
        snprintf(path, sizeof(path), "%s/%s", dir, filename) >= (int)sizeof(path)) {
        LOG_ERROR("[datasets] Invalid download target: %s", filename ? filename : "(null)");
        return NULL;
    }

    struct stat st;
    if (stat(path, &st) == 0 && st.st_size > 0) {
        LOG_INFO("[datasets] Cached: %s", path);
        return path;
    }

    LOG_INFO("[datasets] Downloading %s ...", url);
    if (cml_dataset_fetch_url(url, path, 60) != 0 || stat(path, &st) != 0) {
        LOG_ERROR("[datasets] Download failed: %s", url);
        return NULL;
    }

    LOG_INFO("[datasets] Saved: %s (%ld bytes)", path, (long)st.st_size);
    return path;
}

/**
 * Helper: decompress .gz file
 * @param url (const char*)
 * @param gz_name (const char*)
 * @param final_name (const char*)
 * @param out (char*)
 * @param outsz (size_t)
 * @return (const char*)
 */
static const char* download_and_gunzip(const char* url, const char* gz_name, const char* final_name,
                                       char* out, size_t outsz) {
    const char* dir = cml_dataset_cache_dir();
    snprintf(out, outsz, "%s/%s", dir, final_name);

    struct stat st;
    if (stat(out, &st) == 0 && st.st_size > 0)
        return out;

    const char* gz_path = cml_dataset_download(url, gz_name);
    if (!gz_path)
        return NULL;

    char* gunzip_argv[] = {"gunzip", "-kf", "--", (char*)gz_path, NULL};
    char* gzip_argv[]   = {"gzip", "-dkf", "--", (char*)gz_path, NULL};
    if (run_quiet(gunzip_argv) != 0)
        run_quiet(gzip_argv);

    if (stat(out, &st) == 0 && st.st_size > 0)
        return out;

    LOG_ERROR("[datasets] Failed to decompress %s", gz_name);
    return NULL;
}

/**
 * Download and parse the UCI Iris dataset (last column is the class label).
 * Returns NULL on download or parse failure.
 * @return (Dataset*)
 */
static Dataset* load_iris(void) {
    const char* path = cml_dataset_download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data", "iris.data");
    if (!path)
        return NULL;

    float* X = NULL;
    float* y = NULL;
    int n = 0, nf = 0, nc = 0;
    char** class_names = NULL;
    if (cml_csv_parse(path, -1, &X, &y, &n, &nf, &nc, &class_names) != 0)
        return NULL;

    Dataset* ds = dataset_from_arrays(X, y, n, nf, 1);
    if (ds) {
        ds->name        = "iris";
        ds->num_classes = nc;
        ds->class_names = class_names;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Download and parse the UCI Wine dataset; the 1-based first-column label becomes 0-based.
 * Returns NULL on failure.
 * @return (Dataset*)
 */
static Dataset* load_wine(void) {
    const char* path = cml_dataset_download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data", "wine.data");
    if (!path)
        return NULL;

    float* X = NULL;
    float* y = NULL;
    int n = 0, nf = 0, nc = 0;
    if (cml_csv_parse(path, 0, &X, &y, &n, &nf, &nc, NULL) != 0)
        return NULL;
    for (int i = 0; i < n; i++) {
        y[i] -= 1.0f;
        if ((int)y[i] + 1 > nc)
            nc = (int)y[i] + 1;
    }

    Dataset* ds = dataset_from_arrays(X, y, n, nf, 1);
    if (ds) {
        ds->name        = "wine";
        ds->num_classes = nc;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Download and parse the Wisconsin breast-cancer dataset (M=1, B=0 target, 30 features); NULL on
 * failure.
 * @return (Dataset*)
 */
static Dataset* load_breast_cancer(void) {
    const char* path =
        cml_dataset_download("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                             "breast-cancer-wisconsin/wdbc.data",
                             "wdbc.data");
    if (!path)
        return NULL;

    FILE* f = fopen(path, "r");
    if (!f)
        return NULL;

    int n = 0;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        if (strlen(line) > 5)
            n++;
    }
    rewind(f);

    float* X = cml_malloc(sizeof(float) * n * 30);
    float* y = cml_malloc(sizeof(float) * n);
    if (!X || !y) {
        cml_free(X);
        cml_free(y);
        fclose(f);
        return NULL;
    }

    int idx = 0;
    while (fgets(line, sizeof(line), f) && idx < n) {
        if (strlen(line) < 5)
            continue;

        char* p = strchr(line, ',');
        if (!p)
            continue;
        p++;

        y[idx] = (*p == 'M') ? 1.0f : 0.0f;
        p      = strchr(p, ',');
        if (!p)
            continue;
        p++;

        for (int j = 0; j < 30; j++) {
            X[idx * 30 + j] = (float)strtod(p, &p);
            if (*p == ',')
                p++;
        }
        idx++;
    }
    fclose(f);

    Dataset* ds = dataset_from_arrays(X, y, idx, 30, 1);
    if (ds) {
        ds->name        = "breast_cancer";
        ds->num_classes = 2;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Download and parse the Boston Housing CSV as a regression dataset (last column
 * is the target; num_classes stays 0). Returns NULL on failure.
 * @return (Dataset*)
 */
static Dataset* load_boston(void) {
    const char* path = cml_dataset_download(
        "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv",
        "boston.csv");
    if (!path)
        return NULL;

    float* X = NULL;
    float* y = NULL;
    int n = 0, nf = 0, nc = 0;
    if (cml_csv_parse(path, -1, &X, &y, &n, &nf, &nc, NULL) != 0)
        return NULL;

    Dataset* ds = dataset_from_arrays(X, y, n, nf, 1);
    if (ds) {
        ds->name        = "boston";
        ds->num_classes = 0;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Load an MNIST-format dataset from local IDX files or base_url, joining train and test; NULL on
 * failure.
 * @param name (const char*)
 * @param base_url (const char*)
 * @return (Dataset*)
 */
static Dataset* load_mnist_dataset(const char* name, const char* base_url) {
    struct stat st;
    static char local_paths[4][1024];
    const char *p_ti = NULL, *p_tl = NULL, *p_vi = NULL, *p_vl = NULL;

    const char* local_names[] = {"train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                                 "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"};
    const char** ptrs[]       = {&p_ti, &p_tl, &p_vi, &p_vl};

    for (int i = 0; i < 4; i++) {
        snprintf(local_paths[i], sizeof(local_paths[i]), "data/%s", local_names[i]);
        if (stat(local_paths[i], &st) == 0 && st.st_size > 0)
            *ptrs[i] = local_paths[i];
    }

    if (!p_ti || !p_tl) {
        char url_train_img[256], url_train_lbl[256];
        char url_test_img[256], url_test_lbl[256];
        char gz_ti[128], gz_tl[128], gz_vi[128], gz_vl[128];
        char fn_ti[128], fn_tl[128], fn_vi[128], fn_vl[128];

        snprintf(url_train_img, sizeof(url_train_img), "%s/train-images-idx3-ubyte.gz", base_url);
        snprintf(url_train_lbl, sizeof(url_train_lbl), "%s/train-labels-idx1-ubyte.gz", base_url);
        snprintf(url_test_img, sizeof(url_test_img), "%s/t10k-images-idx3-ubyte.gz", base_url);
        snprintf(url_test_lbl, sizeof(url_test_lbl), "%s/t10k-labels-idx1-ubyte.gz", base_url);

        snprintf(gz_ti, sizeof(gz_ti), "%s-train-images-idx3-ubyte.gz", name);
        snprintf(gz_tl, sizeof(gz_tl), "%s-train-labels-idx1-ubyte.gz", name);
        snprintf(gz_vi, sizeof(gz_vi), "%s-t10k-images-idx3-ubyte.gz", name);
        snprintf(gz_vl, sizeof(gz_vl), "%s-t10k-labels-idx1-ubyte.gz", name);

        snprintf(fn_ti, sizeof(fn_ti), "%s-train-images-idx3-ubyte", name);
        snprintf(fn_tl, sizeof(fn_tl), "%s-train-labels-idx1-ubyte", name);
        snprintf(fn_vi, sizeof(fn_vi), "%s-t10k-images-idx3-ubyte", name);
        snprintf(fn_vl, sizeof(fn_vl), "%s-t10k-labels-idx1-ubyte", name);

        p_ti = download_and_gunzip(url_train_img, gz_ti, fn_ti, local_paths[0],
                                   sizeof(local_paths[0]));
        p_tl = download_and_gunzip(url_train_lbl, gz_tl, fn_tl, local_paths[1],
                                   sizeof(local_paths[1]));
        p_vi =
            download_and_gunzip(url_test_img, gz_vi, fn_vi, local_paths[2], sizeof(local_paths[2]));
        p_vl =
            download_and_gunzip(url_test_lbl, gz_vl, fn_vl, local_paths[3], sizeof(local_paths[3]));
    }

    if (!p_ti || !p_tl) {
        LOG_ERROR("[datasets] Failed to download %s training data", name);
        return NULL;
    }

    int n_train, rows, cols;
    float* train_img = cml_idx_load_images(p_ti, &n_train, &rows, &cols);
    int n_train_lbl;
    float* train_lbl = cml_idx_load_labels(p_tl, &n_train_lbl);

    if (!train_img || !train_lbl || n_train != n_train_lbl) {
        if (train_img && train_lbl)
            LOG_ERROR("[datasets] %s: %d training images but %d labels", name, n_train,
                      n_train_lbl);
        cml_free(train_img);
        cml_free(train_lbl);
        return NULL;
    }

    int total_n = n_train;
    int feat    = rows * cols;

    float* all_X = NULL;
    float* all_y = NULL;

    if (p_vi && p_vl) {
        int n_test, tr, tc;
        float* test_img = cml_idx_load_images(p_vi, &n_test, &tr, &tc);
        int n_test_lbl;
        float* test_lbl = cml_idx_load_labels(p_vl, &n_test_lbl);

        if (test_img && test_lbl && n_test == n_test_lbl && tr == rows && tc == cols &&
            n_test <= INT32_MAX - n_train) {
            all_X = cml_malloc(sizeof(float) * ((size_t)n_train + n_test) * feat);
            all_y = cml_malloc(sizeof(float) * ((size_t)n_train + n_test));
        }
        if (all_X && all_y) {
            total_n = n_train + n_test;
            memcpy(all_X, train_img, sizeof(float) * n_train * feat);
            memcpy(all_X + (size_t)n_train * feat, test_img, sizeof(float) * n_test * feat);
            memcpy(all_y, train_lbl, sizeof(float) * n_train);
            memcpy(all_y + n_train, test_lbl, sizeof(float) * n_test);
        } else {
            cml_free(all_X);
            cml_free(all_y);
            all_X = NULL;
            all_y = NULL;
        }
        cml_free(test_img);
        cml_free(test_lbl);
    }

    if (!all_X) {
        all_X     = train_img;
        all_y     = train_lbl;
        train_img = NULL;
        train_lbl = NULL;
    }

    Dataset* ds = dataset_from_arrays(all_X, all_y, total_n, feat, 1);
    if (ds) {
        ds->name        = name;
        ds->num_classes = 10;
    }

    if (all_X != train_img) {
        cml_free(all_X);
        cml_free(all_y);
    }
    cml_free(train_img);
    cml_free(train_lbl);
    return ds;
}

/**
 * Load the MNIST handwritten-digit dataset.
 * @return (Dataset*)
 */
static Dataset* load_mnist(void) {
    return load_mnist_dataset("mnist", "https://storage.googleapis.com/cvdf-datasets/mnist");
}

/**
 * Load the Fashion-MNIST dataset (same IDX format as MNIST).
 * @return (Dataset*)
 */
static Dataset* load_fashion_mnist(void) {
    return load_mnist_dataset("fashion_mnist",
                              "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com");
}

/**
 * Read CIFAR binary records from f into X/y starting at *offset, keeping label[label_index].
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
                          int* offset) {
    uint8_t labels[2];
    uint8_t pixels[3072];
    if (!f || !X || !y || !offset || label_bytes < 1 || label_bytes > 2 || label_index < 0 ||
        label_index >= label_bytes)
        return;
    while (*offset < max) {
        if (fread(labels, 1, (size_t)label_bytes, f) != (size_t)label_bytes)
            break;
        if (fread(pixels, 1, 3072, f) != 3072)
            break;
        y[*offset] = (float)labels[label_index];
        for (int j = 0; j < 3072; j++)
            X[(size_t)*offset * 3072 + j] = pixels[j] / 255.0f;
        (*offset)++;
    }
}

/**
 * Download and load CIFAR-10 train and test batches, normalized to [0,1]; NULL on failure.
 * @return (Dataset*)
 */
static Dataset* load_cifar10(void) {
    const char* path = cml_dataset_download(
        "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", "cifar-10-binary.tar.gz");
    if (!path)
        return NULL;

    const char* dir  = cml_dataset_cache_dir();
    char* tar_argv[] = {"tar", "-xzf", (char*)path, "-C", (char*)dir, NULL};
    run_quiet(tar_argv);

    int total = 60000;
    int feat  = 3072;
    float* X  = cml_malloc(sizeof(float) * total * feat);
    float* y  = cml_malloc(sizeof(float) * total);
    if (!X || !y) {
        cml_free(X);
        cml_free(y);
        return NULL;
    }

    int offset                = 0;
    const char* batch_files[] = {"cifar-10-batches-bin/data_batch_1.bin",
                                 "cifar-10-batches-bin/data_batch_2.bin",
                                 "cifar-10-batches-bin/data_batch_3.bin",
                                 "cifar-10-batches-bin/data_batch_4.bin",
                                 "cifar-10-batches-bin/data_batch_5.bin",
                                 "cifar-10-batches-bin/test_batch.bin",
                                 NULL};

    for (int b = 0; batch_files[b]; b++) {
        char fpath[1024];
        snprintf(fpath, sizeof(fpath), "%s/%s", dir, batch_files[b]);
        FILE* f = fopen(fpath, "rb");
        if (!f) {
            LOG_WARNING("[datasets] Cannot open CIFAR batch: %s", fpath);
            continue;
        }

        cml_cifar_read_batch(f, 1, 0, X, y, total, &offset);
        fclose(f);
    }

    Dataset* ds = dataset_from_arrays(X, y, offset, feat, 1);
    if (ds) {
        ds->name        = "cifar10";
        ds->num_classes = 10;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Download and load CIFAR-100 train and test with fine labels, normalized to [0,1]; NULL on
 * failure.
 * @return (Dataset*)
 */
static Dataset* load_cifar100(void) {
    const char* path = cml_dataset_download(
        "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz", "cifar-100-binary.tar.gz");
    if (!path)
        return NULL;

    const char* dir  = cml_dataset_cache_dir();
    char* tar_argv[] = {"tar", "-xzf", (char*)path, "-C", (char*)dir, NULL};
    run_quiet(tar_argv);

    int total = 60000;
    int feat  = 3072;
    float* X  = cml_malloc(sizeof(float) * total * feat);
    float* y  = cml_malloc(sizeof(float) * total);
    if (!X || !y) {
        cml_free(X);
        cml_free(y);
        return NULL;
    }

    int offset                = 0;
    const char* batch_files[] = {"cifar-100-binary/train.bin", "cifar-100-binary/test.bin", NULL};
    for (int b = 0; batch_files[b]; b++) {
        char fpath[1024];
        snprintf(fpath, sizeof(fpath), "%s/%s", dir, batch_files[b]);
        FILE* f = fopen(fpath, "rb");
        if (!f) {
            LOG_WARNING("[datasets] Cannot open CIFAR-100 batch: %s", fpath);
            continue;
        }
        cml_cifar_read_batch(f, 2, 1, X, y, total, &offset);
        fclose(f);
    }

    Dataset* ds = dataset_from_arrays(X, y, offset, feat, 1);
    if (ds) {
        ds->name        = "cifar100";
        ds->num_classes = 100;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Build the airline-passengers regression dataset from built-in data; NULL on allocation failure.
 * @return (Dataset*)
 */
static Dataset* load_airline(void) {
    int n;
    const float* data = cml_builtin_airline_data(&n);

    float* X = cml_malloc(sizeof(float) * n);
    float* y = cml_malloc(sizeof(float) * n);
    if (!X || !y) {
        cml_free(X);
        cml_free(y);
        return NULL;
    }

    memcpy(X, data, sizeof(float) * n);
    memcpy(y, data, sizeof(float) * n);

    Dataset* ds = dataset_from_arrays(X, y, n, 1, 1);
    if (ds) {
        ds->name        = "airline";
        ds->num_classes = 0;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

/**
 * Build the 8x8 digits dataset from the built-in generated data, copying it into
 * mutable buffers for the Dataset. Returns NULL on allocation failure.
 * @return (Dataset*)
 */
static Dataset* load_digits(void) {
    int n, feat;
    const float* data = cml_builtin_digits_data(&n, &feat);
    int nl;
    const float* labels = cml_builtin_digits_labels(&nl);

    float* X = cml_malloc(sizeof(float) * n * feat);
    float* y = cml_malloc(sizeof(float) * n);
    if (!X || !y) {
        cml_free(X);
        cml_free(y);
        return NULL;
    }

    memcpy(X, data, sizeof(float) * n * feat);
    memcpy(y, labels, sizeof(float) * n);

    Dataset* ds = dataset_from_arrays(X, y, n, feat, 1);
    if (ds) {
        ds->name        = "digits";
        ds->num_classes = 10;
    }
    cml_free(X);
    cml_free(y);
    return ds;
}

typedef Dataset* (*LoadFn)(void);

typedef struct {
    const char* name;
    LoadFn load;
} DatasetEntry;

static const DatasetEntry g_registry[] = {{"iris", load_iris},
                                          {"wine", load_wine},
                                          {"breast_cancer", load_breast_cancer},
                                          {"boston", load_boston},
                                          {"mnist", load_mnist},
                                          {"fashion_mnist", load_fashion_mnist},
                                          {"cifar10", load_cifar10},
                                          {"cifar100", load_cifar100},
                                          {"airline", load_airline},
                                          {"digits", load_digits},
                                          {NULL, NULL}};

/**
 * Load a built-in dataset by name (case-insensitive) via the registry, computing
 * feature stats on success. Returns NULL for a NULL or unknown name.
 * @param name (const char*)
 * @return (Dataset*)
 */
Dataset* cml_dataset_load(const char* name) {
    if (!name) {
        LOG_ERROR("[datasets] NULL dataset name");
        return NULL;
    }

    for (int i = 0; g_registry[i].name; i++) {
        if (strcasecmp(name, g_registry[i].name) == 0) {
            LOG_INFO("[datasets] Loading '%s'...", name);
            Dataset* ds = g_registry[i].load();
            if (ds) {
                cml_dataset_compute_stats(ds);
                LOG_INFO("[datasets] Loaded '%s': %d samples, %d features", name, ds->num_samples,
                         ds->input_size);
            }
            return ds;
        }
    }

    LOG_ERROR("[datasets] Unknown dataset: '%s'", name);
    LOG_INFO("[datasets] Available: iris, wine, breast_cancer, boston, mnist, "
             "fashion_mnist, cifar10, airline, digits");
    return NULL;
}
