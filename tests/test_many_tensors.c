#include "test_harness.h"

#include "cml.h"
#include "core/gguf.h"
#include "core/serialization.h"
#include "nn/layers.h"
#include "nn/layers/sequential.h"
#include "nn/state.h"

#define LAYERS 2100
#define PARAMS (2 * LAYERS)

/**
 * Sequential of LAYERS 1x1 linears whose weight i is base + i and bias i is -(base + i).
 * @param base (float)
 * @return (Module*)
 */
static Module* numbered_model(float base) {
    Sequential* seq = nn_sequential();
    for (int i = 0; seq && i < LAYERS; i++) {
        Linear* fc = nn_linear(1, 1, DTYPE_FLOAT32, DEVICE_CPU, true);
        if (!fc || sequential_add(seq, (Module*)fc) != 0)
            return NULL;
        tensor_set_float(fc->weight->tensor, 0, base + (float)i);
        tensor_set_float(fc->bias->tensor, 0, -(base + (float)i));
    }
    return (Module*)seq;
}

/**
 * Whether model holds the values numbered_model(base) gives it.
 * @param model (Module*)
 * @param base (float)
 * @return (int)
 */
static int holds_numbers(Module* model, float base) {
    int ok = 1;
    for (int i = 0; ok && i < LAYERS; i++) {
        Linear* fc = (Linear*)sequential_get((Sequential*)model, i);
        ok         = tensor_at(fc->weight->tensor, 0) == base + (float)i &&
             tensor_at(fc->bias->tensor, 0) == -(base + (float)i);
    }
    return ok;
}

/**
 * Whether saving one model and loading it into another carries every value over.
 * @param save (int (*)(Module*, const char*))
 * @param load (int (*)(Module*, const char*))
 * @param name (const char*)
 * @return (int)
 */
static int file_round_trip(int (*save)(Module*, const char*), int (*load)(Module*, const char*),
                           const char* name) {
    const char* path = test_tmp_path(name);
    Module* src      = numbered_model(1.0f);
    Module* dst      = numbered_model(9000.0f);
    int ok = src && dst && save(src, path) == 0 && load(dst, path) == 0 && holds_numbers(dst, 1.0f);
    remove(path);
    module_free(src);
    module_free(dst);
    return ok;
}

static int test_module_save_round_trip(void) {
    return file_round_trip(module_save, module_load, "many_module");
}

static int test_gguf_round_trip(void) {
    return file_round_trip(module_save_gguf, module_load_gguf, "many_gguf");
}

static int test_state_dict_round_trip(void) {
    const char* path  = test_tmp_path("many_state");
    Module* src       = numbered_model(1.0f);
    Module* dst       = numbered_model(9000.0f);
    StateDict* sd     = nn_get_state_dict(src, NULL);
    int ok            = sd && sd->count == PARAMS && nn_save(sd, path) == 0;
    StateDict* loaded = ok ? nn_load(path) : NULL;
    ok = loaded && loaded->count == PARAMS && nn_load_state_dict(dst, loaded, true) == 0 &&
         holds_numbers(dst, 1.0f);
    remove(path);
    nn_state_dict_free(sd);
    if (loaded)
        nn_state_dict_free_full(loaded);
    module_free(src);
    module_free(dst);
    return ok;
}

static int test_state_dict_replace_and_remove(void) {
    int shape[]   = {1};
    Tensor* a     = tensor_zeros(shape, 1, &cpu_f32);
    Tensor* b     = tensor_ones(shape, 1, &cpu_f32);
    StateDict* sd = nn_state_dict_create();
    char key[32];
    int ok = a && b && sd;
    for (int i = 0; ok && i < 100; i++) {
        snprintf(key, sizeof(key), "k%d", i);
        ok = nn_state_dict_set(sd, key, a) == 0;
    }
    ok = ok && nn_state_dict_set(sd, "k40", b) == 0 && sd->count == 100;
    ok = ok && nn_state_dict_remove(sd, "k10") == 1 && sd->count == 99;
    ok = ok && !nn_state_dict_get(sd, "k10") && nn_state_dict_get(sd, "k40") == b;
    for (int i = 0; ok && i < 100; i++) {
        snprintf(key, sizeof(key), "k%d", i);
        if (i != 10 && i != 40)
            ok = nn_state_dict_get(sd, key) == a;
    }
    ok = ok && nn_state_dict_set(sd, "k10", b) == 0 && nn_state_dict_get(sd, "k10") == b;
    nn_state_dict_free(sd);
    tensor_free(a);
    tensor_free(b);
    return ok;
}

static int test_duplicate_parameter_rejected(void) {
    Module* model = numbered_model(1.0f);
    int shape[]   = {1};
    Tensor* t     = tensor_zeros(shape, 1, &cpu_f32);
    int count     = model ? model->num_parameters : 0;
    int ok        = count == PARAMS;
    if (ok) {
        const char* taken = model->parameters[count - 1]->name;
        ok = module_add_parameter(model, t, taken, true) != 0 && model->num_parameters == count &&
             module_get_parameter(model, taken) == model->parameters[count - 1];
    }
    tensor_free(t);
    module_free(model);
    return ok;
}

int main(void) {
    printf("Many tensors\n");
    cml_init();

    TEST(module_save_round_trip);
    TEST(gguf_round_trip);
    TEST(state_dict_round_trip);
    TEST(state_dict_replace_and_remove);
    TEST(duplicate_parameter_rejected);

    cml_cleanup();
    return TEST_SUMMARY();
}
