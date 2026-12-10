#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>

#include "cml.h"
#include "core/safetensors.h"
#include "core/serialization.h"
#include "nn/state.h"
#include "tensor/dtype_access.h"
#include "test_require.h"

static char g_dir[512];

/**
 * Build "<dir>/<name>" into `out`.
 * @param out (char*)
 * @param cap (size_t)
 * @param name (const char*)
 * @return (char*)
 */
static char* tmp_path(char* out, size_t cap, const char* name) {
    snprintf(out, cap, "%s/%s", g_dir, name);
    return out;
}

/**
 * True when a file exists at `path`.
 * @param path (const char*)
 * @return (bool)
 */
static bool file_exists(const char* path) { return access(path, F_OK) == 0; }

/**
 * True when no "<path>.tmp" staging file is left behind.
 * @param path (const char*)
 * @return (bool)
 */
static bool no_tmp_left(const char* path) {
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    return !file_exists(tmp);
}

/**
 * Create a CPU tensor of `dtype` whose element i holds `base + 0.25 * i`.
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param base (double)
 * @return (Tensor*)
 */
static Tensor* make_tensor(int* shape, int ndim, DType dtype, double base) {
    TensorConfig cfg = {
        .dtype = dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty(shape, ndim, &cfg);
    REQUIRE(t != NULL);
    REQUIRE(tensor_ensure_executed(t) == 0 && t->data != NULL);
    for (size_t i = 0; i < t->numel; i++)
        cml_store_f64(t->data, i, dtype, base + 0.25 * (double)i);
    return t;
}

/**
 * True when every element of f32 `t` equals `base + 0.25 * i`.
 * @param t (Tensor*)
 * @param base (double)
 * @return (bool)
 */
static bool has_values(Tensor* t, double base) {
    const float* d = (const float*)tensor_data_ptr(t);
    if (!d || t->dtype != DTYPE_FLOAT32)
        return false;
    for (size_t i = 0; i < t->numel; i++)
        if (d[i] != (float)(base + 0.25 * (double)i))
            return false;
    return true;
}

/**
 * Write a safetensors file holding `weight` and, when given, `bias`.
 * @param path (const char*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @return (void)
 */
static void write_file(const char* path, Tensor* weight, Tensor* bias) {
    SafeTensorsContext* ctx = safetensors_open_write(path);
    REQUIRE(ctx != NULL);
    REQUIRE(safetensors_write_tensor(ctx, "weight", weight) == 0);
    if (bias)
        REQUIRE(safetensors_write_tensor(ctx, "bias", bias) == 0);
    safetensors_close(ctx);
    REQUIRE(file_exists(path));
    REQUIRE(no_tmp_left(path));
}

/**
 * Load f16 safetensors into an f32 Linear and check converted values and failure modes.
 * @return (void)
 */
static void test_safetensors_load(void) {
    char path[600];
    tmp_path(path, sizeof(path), "cml_wls.safetensors");
    int wshape[] = {2, 3};
    int bshape[] = {2};
    int bad[]    = {3, 2};

    Tensor* w16 = make_tensor(wshape, 2, DTYPE_FLOAT16, -1.0);
    Tensor* b16 = make_tensor(bshape, 1, DTYPE_FLOAT16, 4.5);
    write_file(path, w16, b16);

    Linear* lin = cml_nn_linear(3, 2, DTYPE_FLOAT32, DEVICE_CPU, true);
    REQUIRE(lin != NULL);
    REQUIRE(module_load_safetensors((Module*)lin, path) == 0);
    StateDict* sd = nn_get_state_dict((Module*)lin, NULL);
    REQUIRE(sd != NULL);
    REQUIRE(has_values(nn_state_dict_get(sd, "weight"), -1.0));
    REQUIRE(has_values(nn_state_dict_get(sd, "bias"), 4.5));
    nn_state_dict_free(sd);

    Tensor* wbad = make_tensor(bad, 2, DTYPE_BFLOAT16, 0.0);
    write_file(path, wbad, b16);
    REQUIRE(module_load_safetensors((Module*)lin, path) != 0);

    write_file(path, w16, NULL);
    REQUIRE(module_load_safetensors((Module*)lin, path) != 0);

    tensor_free(wbad);
    tensor_free(w16);
    tensor_free(b16);
    module_free((Module*)lin);
    remove(path);
}

/**
 * A safetensors header naming an unknown dtype must be rejected on open.
 * @return (void)
 */
static void test_unknown_dtype(void) {
    char path[600];
    tmp_path(path, sizeof(path), "cml_wls_bad.safetensors");
    const char* header = "{\"weight\":{\"dtype\":\"Q9\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    uint64_t hl        = strlen(header);
    FILE* f            = fopen(path, "wb");
    REQUIRE(f != NULL);
    uint8_t zeros[4] = {0};
    REQUIRE(fwrite(&hl, 8, 1, f) == 1);
    REQUIRE(fwrite(header, 1, hl, f) == hl);
    REQUIRE(fwrite(zeros, 1, sizeof(zeros), f) == sizeof(zeros));
    REQUIRE(fclose(f) == 0);
    REQUIRE(safetensors_open_read(path) == NULL);
    remove(path);
}

/**
 * nn_load_state_dict converts dtypes and rejects shape mismatches and, when strict,
 * missing keys.
 * @return (void)
 */
static void test_state_dict_load(void) {
    int wshape[] = {2, 3};
    int bshape[] = {2};
    int bad[]    = {6};
    Linear* lin  = cml_nn_linear(3, 2, DTYPE_FLOAT32, DEVICE_CPU, true);
    REQUIRE(lin != NULL);

    Tensor* w = make_tensor(wshape, 2, DTYPE_BFLOAT16, 2.0);
    Tensor* b = make_tensor(bshape, 1, DTYPE_FLOAT64, -3.0);
    Tensor* x = make_tensor(bad, 1, DTYPE_FLOAT32, 0.0);

    StateDict* sd = nn_state_dict_create();
    REQUIRE(sd != NULL);
    REQUIRE(nn_state_dict_set(sd, "weight", w) == 0);
    REQUIRE(nn_load_state_dict((Module*)lin, sd, true) != 0);
    REQUIRE(nn_state_dict_set(sd, "bias", b) == 0);
    REQUIRE(nn_load_state_dict((Module*)lin, sd, true) == 0);

    StateDict* mod = nn_get_state_dict((Module*)lin, NULL);
    REQUIRE(mod != NULL);
    REQUIRE(has_values(nn_state_dict_get(mod, "weight"), 2.0));
    REQUIRE(has_values(nn_state_dict_get(mod, "bias"), -3.0));
    nn_state_dict_free(mod);

    REQUIRE(nn_state_dict_set(sd, "weight", x) == 0);
    REQUIRE(nn_load_state_dict((Module*)lin, sd, false) != 0);

    nn_state_dict_free(sd);
    tensor_free(w);
    tensor_free(b);
    tensor_free(x);
    module_free((Module*)lin);
}

/**
 * Every atomic writer leaves the final file in place and no ".tmp" behind.
 * @return (void)
 */
static void test_atomic_saves(void) {
    char path[600];
    Linear* lin = cml_nn_linear(3, 2, DTYPE_FLOAT32, DEVICE_CPU, true);
    REQUIRE(lin != NULL);

    tmp_path(path, sizeof(path), "cml_wls_model.bin");
    REQUIRE(model_save((Module*)lin, path) == 0);
    REQUIRE(file_exists(path) && no_tmp_left(path));
    remove(path);

    tmp_path(path, sizeof(path), "cml_wls_ckpt.bin");
    REQUIRE(model_save_checkpoint((Module*)lin, NULL, 1, 0.5f, path) == 0);
    REQUIRE(file_exists(path) && no_tmp_left(path));
    remove(path);

    tmp_path(path, sizeof(path), "cml_wls_module.cmlm");
    REQUIRE(module_save((Module*)lin, path) == 0);
    REQUIRE(file_exists(path) && no_tmp_left(path));
    remove(path);

    tmp_path(path, sizeof(path), "cml_wls_tensor.bin");
    int shape[] = {4};
    Tensor* t   = make_tensor(shape, 1, DTYPE_FLOAT32, 1.0);
    REQUIRE(tensor_write_file(t, path) == 0);
    REQUIRE(file_exists(path) && no_tmp_left(path));
    remove(path);
    tensor_free(t);

    tmp_path(path, sizeof(path), "cml_wls_missing_dir/x.bin");
    REQUIRE(model_save((Module*)lin, path) != 0);
    REQUIRE(!file_exists(path) && no_tmp_left(path));

    module_free((Module*)lin);
}

/**
 * Run the weight-loading safety checks; 0 on success.
 * @return (int)
 */
int main(void) {
    const char* dir = getenv("TMPDIR");
    snprintf(g_dir, sizeof(g_dir), "%s", dir && dir[0] ? dir : ".");
    test_safetensors_load();
    test_unknown_dtype();
    test_state_dict_load();
    test_atomic_saves();
    printf("test_weight_loading_safety: all passed\n");
    return 0;
}
