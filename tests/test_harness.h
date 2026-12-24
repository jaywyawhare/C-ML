#ifndef CML_TEST_HARNESS_H
#define CML_TEST_HARNESS_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ops/ir/ir.h"
#include "tensor/tensor.h"
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

const char* cml_temp_dir(void);

#define TEST_UNUSED __attribute__((unused))

TEST_UNUSED static int tests_run;
TEST_UNUSED static int tests_passed;

TEST_UNUSED static const TensorConfig cpu_f32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
TEST_UNUSED static const TensorConfig cpu_f64 = {
    .dtype = DTYPE_FLOAT64, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
TEST_UNUSED static const TensorConfig cpu_i32 = {
    .dtype = DTYPE_INT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
TEST_UNUSED static const TensorConfig cpu_i64 = {
    .dtype = DTYPE_INT64, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

#define TEST_CASE(name)                                                                            \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-55s ", #name);                                                                 \
        fflush(stdout);                                                                            \
        if (test_##name()) {                                                                       \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else {                                                                                   \
            printf("[FAIL]\n");                                                                    \
        }                                                                                          \
    } while (0)

#define TEST(name) TEST_CASE(name)

#define CHECK(name, cond)                                                                          \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-55s ", name);                                                                  \
        if (cond) {                                                                                \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else {                                                                                   \
            printf("[FAIL]\n");                                                                    \
        }                                                                                          \
    } while (0)

#define CENTRAL_DIFF(out, slot, eps, expr)                                                         \
    do {                                                                                           \
        const float cd_keep = (slot);                                                              \
        (slot)              = cd_keep + (eps);                                                     \
        const float cd_up   = (expr);                                                              \
        (slot)              = cd_keep - (eps);                                                     \
        const float cd_down = (expr);                                                              \
        (slot)              = cd_keep;                                                             \
        (out)               = (cd_up - cd_down) / (2.0f * (eps));                                  \
    } while (0)

#define MAX_GRAD_DIFF(out, buf, grad, n, eps, expr)                                                \
    do {                                                                                           \
        (out) = 0.0f;                                                                              \
        for (int gd_i = 0; gd_i < (n); gd_i++) {                                                   \
            float gd_num;                                                                          \
            CENTRAL_DIFF(gd_num, (buf)[gd_i], eps, expr);                                          \
            (out) = fmaxf(out, fabsf(gd_num - (grad)[gd_i]));                                      \
        }                                                                                          \
    } while (0)

/**
 * Element i of a float tensor, 0 when it has no data.
 * @param t (Tensor*)
 * @param i (int)
 * @return (float)
 */
static inline float tensor_at(Tensor* t, int i) {
    float* d = (float*)tensor_data_ptr(t);
    return d ? d[i] : 0.0f;
}

/**
 * Whether t holds exactly the n values of want, each within tol.
 * @param t (Tensor*)
 * @param want (const float*)
 * @param n (int)
 * @param tol (float)
 * @return (int)
 */
static inline int tensor_matches(Tensor* t, const float* want, int n, float tol) {
    int ok = t && (int)t->numel == n;
    for (int i = 0; ok && i < n; i++)
        ok &= fabsf(tensor_at(t, i) - want[i]) < tol;
    return ok;
}

/**
 * Whether no pair of elements differs by more than tol; NaN only matches NaN.
 * @param got (const float*)
 * @param want (const float*)
 * @param n (int)
 * @param tol (float)
 * @return (int)
 */
static inline int arrays_close(const float* got, const float* want, int n, float tol) {
    for (int i = 0; i < n; i++)
        if (got[i] != want[i] && !(isnan(got[i]) && isnan(want[i])) &&
            !(fabsf(got[i] - want[i]) <= tol))
            return 0;
    return 1;
}

/**
 * Whether a finite-difference gradient agrees with the analytic one, relative to max(1, |grad|).
 * @param i (int) - element index, for the message
 * @param num (float)
 * @param ana (float)
 * @param tol (float)
 * @return (int)
 */
static inline int grad_close(int i, float num, float ana, float tol) {
    float den = fmaxf(1.0f, fmaxf(fabsf(num), fabsf(ana)));
    if (!(fabsf(num - ana) / den > tol))
        return 1;
    printf("\n    MISMATCH i=%d num=%.5f ana=%.5f", i, num, ana);
    return 0;
}

#ifndef _WIN32
/**
 * Run every rank of a process group, rank 0 here and the rest in forked children.
 * @param world_size (int) - at most 16
 * @param run_rank (int (*)(int)) - returns 0 on success
 * @return (int) 1 if every rank succeeded
 */
static inline int run_ranks(int world_size, int (*run_rank)(int)) {
    pid_t pids[16];
    for (int r = 1; r < world_size; r++) {
        pids[r] = fork();
        if (pids[r] < 0) {
            perror("fork");
            return 0;
        }
        if (pids[r] == 0)
            _exit(run_rank(r) == 0 ? 0 : 1);
    }

    int rc0 = run_rank(0);
    if (rc0 != 0)
        fprintf(stderr, "[rank 0] FAILED (mask=%d)\n", rc0);
    int all_ok = rc0 == 0;
    for (int r = 1; r < world_size; r++) {
        int status = 0;
        waitpid(pids[r], &status, 0);
        if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) {
            fprintf(stderr, "[rank %d] child FAILED (status=%d)\n", r, status);
            all_ok = 0;
        }
    }
    return all_ok;
}
#endif

/**
 * Rest of an open file as a string, closing it.
 * @param f (FILE*)
 * @return (char*) heap copy, freed by the caller
 */
static inline char* read_text(FILE* f) {
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* text                            = (char*)malloc((size_t)size + 1);
    text[fread(text, 1, (size_t)size, f)] = '\0';
    fclose(f);
    return text;
}

/**
 * Whether op(a, b) runs and gives exactly the n values of want within tol; frees a and b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param op (Tensor* (*)(Tensor*, Tensor*))
 * @param want (const float*)
 * @param n (int)
 * @param tol (float)
 * @return (int)
 */
static inline int binary_op_gives(Tensor* a, Tensor* b, Tensor* (*op)(Tensor*, Tensor*),
                                  const float* want, int n, float tol) {
    Tensor* c = a && b ? op(a, b) : NULL;
    int ok    = c && tensor_ensure_executed(c) == 0 && c->data && tensor_matches(c, want, n, tol);
    tensor_free(a);
    tensor_free(b);
    tensor_free(c);
    return ok;
}

/**
 * CPU float32 vector holding a copy of data.
 * @param data (const float*)
 * @param n (int)
 * @return (Tensor*)
 */
static inline Tensor* f32_vec(const float* data, int n) {
    return tensor_from_data(data, (int[]){n}, 1, &cpu_f32);
}

/**
 * CPU float32 matrix holding a copy of data.
 * @param data (const float*)
 * @param rows (int)
 * @param cols (int)
 * @return (Tensor*)
 */
static inline Tensor* f32_mat(const float* data, int rows, int cols) {
    return tensor_from_data(data, (int[]){rows, cols}, 2, &cpu_f32);
}

/**
 * Zero tensor filled in place from data, with the given requires_grad.
 * @param data (const float*)
 * @param shape (int*)
 * @param ndim (int)
 * @param grad (bool)
 * @return (Tensor*)
 */
static inline Tensor* f32_leaf(const float* data, int* shape, int ndim, bool grad) {
    Tensor* t = tensor_zeros(shape, ndim, &cpu_f32);
    memcpy(tensor_data_ptr(t), data, tensor_numel(shape, ndim) * sizeof(float));
    t->requires_grad = grad;
    return t;
}

/**
 * Unfilled d0 x d1 tensor with the default dtype and device.
 * @param d0 (int)
 * @param d1 (int)
 * @return (Tensor*)
 */
static inline Tensor* empty_mat(int d0, int d1) {
    TensorConfig cfg = {0};
    return tensor_empty((int[]){d0, d1}, 2, &cfg);
}

/**
 * C-target graph applying each op to the 4x4 tensors ab; all but ADD, SUB and MUL see ab[0] only.
 * @param ab (Tensor**) - receives the two inputs
 * @param ops (const UOpType*)
 * @param n (size_t)
 * @return (CMLGraph_t)
 */
static inline CMLGraph_t ab_graph(Tensor** ab, const UOpType* ops, size_t n) {
    CMLGraph_t g = cml_ir_new(IR_TARGET_C);
    ab[0]        = empty_mat(4, 4);
    ab[1]        = empty_mat(4, 4);
    for (size_t i = 0; i < n; i++) {
        bool binary = ops[i] == UOP_ADD || ops[i] == UOP_SUB || ops[i] == UOP_MUL;
        cml_ir_add_uop(g, ops[i], ab, binary ? 2 : 1, NULL);
    }
    return g;
}

#define AB_GRAPH(ab, ...)                                                                          \
    ab_graph(ab, (const UOpType[]){__VA_ARGS__},                                                   \
             sizeof((const UOpType[]){__VA_ARGS__}) / sizeof(UOpType))

/**
 * Free an AB_GRAPH and its inputs.
 * @param g (CMLGraph_t)
 * @param ab (Tensor**)
 * @return (void)
 */
static inline void ab_graph_free(CMLGraph_t g, Tensor** ab) {
    cml_ir_free(g);
    tensor_free(ab[0]);
    tensor_free(ab[1]);
}

/**
 * C-target graph of a 4x8 by 8x4 matmul followed by an add of the 1x4 bias.
 * @param ab_bias (Tensor**) - receives the two operands and the bias
 * @return (CMLGraph_t)
 */
static inline CMLGraph_t matmul_bias_graph(Tensor** ab_bias) {
    CMLGraph_t g = cml_ir_new(IR_TARGET_C);
    ab_bias[0]   = empty_mat(4, 8);
    ab_bias[1]   = empty_mat(8, 4);
    ab_bias[2]   = empty_mat(1, 4);
    cml_ir_add_uop(g, UOP_MATMUL, ab_bias, 2, NULL);
    cml_ir_add_uop(g, UOP_ADD, (Tensor*[]){ab_bias[0], ab_bias[2]}, 2, NULL);
    return g;
}

/**
 * Set element i to scale * (i % period - offset).
 * @param t (Tensor*)
 * @param period (int)
 * @param offset (int)
 * @param scale (float)
 * @return (void)
 */
static inline void fill_cycle(Tensor* t, int period, int offset, float scale) {
    float* d = (float*)t->data;
    for (size_t i = 0; i < t->numel; i++)
        d[i] = scale * (float)((int)(i % (size_t)period) - offset);
}

/**
 * Copy the first n gradient elements of t, zeros when it has none.
 * @param dst (float*)
 * @param t (Tensor*)
 * @param n (int)
 * @return (void)
 */
static inline void copy_grad(float* dst, Tensor* t, int n) {
    const float* g = (const float*)tensor_data_ptr(t->grad);
    for (int i = 0; i < n; i++)
        dst[i] = g ? g[i] : 0.0f;
}

TEST_UNUSED static uint64_t rng_state;

/**
 * Next xorshift64 value; a test seeds it by defining rng_state with an initializer.
 * @return (uint64_t)
 */
static inline uint64_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

/**
 * Random integer in [lo, hi].
 * @param lo (int)
 * @param hi (int)
 * @return (int)
 */
static inline int rng_int(int lo, int hi) {
    return lo + (int)(rng_next() % (uint64_t)(hi - lo + 1));
}

TEST_UNUSED static uint32_t s_rng;

/**
 * Random float in [lo, hi] from xorshift32; a test seeds it by defining s_rng with an initializer.
 * @param lo (float)
 * @param hi (float)
 * @return (float)
 */
static inline float randf(float lo, float hi) {
    s_rng ^= s_rng << 13;
    s_rng ^= s_rng >> 17;
    s_rng ^= s_rng << 5;
    return lo + ((float)(s_rng & 0xffffff) / (float)0xffffff) * (hi - lo);
}

/** Storage for this process's private scratch directory path (empty until first use). */
static inline char* test_tmp_dir_buf(void) {
    static char dir[512];
    return dir;
}

/** atexit hook: delete the entries the tests left in the scratch directory, then the directory. */
static inline void test_tmp_dir_remove(void) {
    const char* dir = test_tmp_dir_buf();
#ifdef _WIN32
    _rmdir(dir);
#else
    DIR* d = opendir(dir);
    if (d) {
        char path[1024];
        for (struct dirent* e; (e = readdir(d)) != NULL;) {
            if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
                snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
                remove(path);
            }
        }
        closedir(d);
    }
    remove(dir);
#endif
}

/**
 * Scratch directory private to this process, created on first use and removed at exit.
 * @return (const char*)
 */
static inline const char* test_tmp_dir(void) {
    char* dir = test_tmp_dir_buf();
    if (dir[0])
        return dir;
#ifdef _WIN32
    snprintf(dir, 512, "%s/cml_test_%d", cml_temp_dir(), _getpid());
    int ok = _mkdir(dir) == 0;
#else
    snprintf(dir, 512, "%s/cml_test_XXXXXX", cml_temp_dir());
    int ok = mkdtemp(dir) != NULL;
#endif
    if (!ok) {
        fprintf(stderr, "test_tmp_dir: cannot create %s\n", dir);
        abort();
    }
    atexit(test_tmp_dir_remove);
    return dir;
}

/**
 * Path of a file in this process's scratch directory; the same name always gives the same pointer.
 * @param name (const char*) - may end in XXXXXX for mkstemp or mkdtemp
 * @return (const char*)
 */
static inline const char* test_tmp_path(const char* name) {
    static struct {
        char name[128];
        char path[640];
    } cache[128];
    static int count = 0;
    for (int i = 0; i < count; i++)
        if (strcmp(cache[i].name, name) == 0)
            return cache[i].path;
    if (count == (int)(sizeof(cache) / sizeof(cache[0])) || strlen(name) >= sizeof(cache[0].name)) {
        fprintf(stderr, "test_tmp_path: too many or too long names (%s)\n", name);
        abort();
    }
    snprintf(cache[count].name, sizeof(cache[count].name), "%s", name);
    snprintf(cache[count].path, sizeof(cache[count].path), "%s/%s", test_tmp_dir(), name);
    return cache[count++].path;
}

#define TEST_SUMMARY()                                                                             \
    (printf("\nResults: %d/%d passed\n", tests_passed, tests_run),                                 \
     tests_passed == tests_run ? 0 : 1)

#endif
