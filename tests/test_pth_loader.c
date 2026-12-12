#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "tensor/tensor.h"
#include "core/pth_loader.h"
#include "test_harness.h"

#define RUN_TEST(test)                                                                             \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  [%d] %-50s ", tests_run, #test);                                                 \
        if (test()) {                                                                              \
            tests_passed++;                                                                        \
            printf("PASS\n");                                                                      \
        } else {                                                                                   \
            printf("FAIL\n");                                                                      \
        }                                                                                          \
    } while (0)

static int test_load_nonexistent(void) {
    CMLPthStateDict* sd = cml_pth_load("/nonexistent/path.pth");
    return sd == NULL;
}

static int test_free_null(void) {
    cml_pth_free(NULL);
    return 1;
}

static int test_get_tensor_null(void) { return cml_pth_get_tensor(NULL, "test") == NULL; }

static int test_num_entries_null(void) { return cml_pth_num_entries(NULL) == 0; }

static int test_get_key_null(void) { return cml_pth_get_key(NULL, 0) == NULL; }

static int test_has_key_null(void) { return !cml_pth_has_key(NULL, "test"); }

static int test_total_params_null(void) { return cml_pth_total_params(NULL) == 0; }

static int test_total_bytes_null(void) { return cml_pth_total_bytes(NULL) == 0; }

static int test_print_null(void) {
    cml_pth_print(NULL);
    return 1;
}

static int test_list_keys_null(void) {
    int count;
    const char** keys = cml_pth_list_keys(NULL, &count);
    return keys == NULL;
}

/**
 * Append one stored (uncompressed) zip local entry.
 * @param f FILE* - output
 * @param name const char* - entry name
 * @param data const void* - payload
 * @param n uint32_t - payload size
 * @return void
 */
static void zip_entry(FILE* f, const char* name, const void* data, uint32_t n) {
    unsigned char h[30] = {0x50, 0x4b, 0x03, 0x04, 20};
    uint16_t nl         = (uint16_t)strlen(name);
    memcpy(h + 18, &n, 4);
    memcpy(h + 22, &n, 4);
    memcpy(h + 26, &nl, 2);
    fwrite(h, 1, sizeof(h), f);
    fwrite(name, 1, nl, f);
    fwrite(data, 1, n, f);
}

/**
 * Protocol-2 pickles name tensors with BINUNICODE ('X', 4-byte length).
 * @return int - 1 on pass
 */
static int test_protocol2_keys(void) {
    const char* path      = "/tmp/cml_pth_proto2.pth";
    unsigned char pkl[64] = {0x80, 0x02, 'X'};
    uint32_t kl           = 9;
    memcpy(pkl + 3, &kl, 4);
    memcpy(pkl + 7, "fc.weight", 9);
    pkl[16]    = '.';
    float w[2] = {1.5f, -2.0f};
    FILE* f    = fopen(path, "wb");
    if (!f)
        return 0;
    zip_entry(f, "archive/data.pkl", pkl, 17);
    zip_entry(f, "archive/data/0", w, sizeof(w));
    fclose(f);
    CMLPthStateDict* sd = cml_pth_load(path);
    Tensor* t           = sd ? cml_pth_get_tensor(sd, "fc.weight") : NULL;
    int ok = t && t->numel == 2 && ((float*)t->data)[0] == 1.5f && ((float*)t->data)[1] == -2.0f;
    cml_pth_free(sd);
    remove(path);
    return ok;
}

int main(void) {
    printf("PTH Loader Tests\n");

    RUN_TEST(test_load_nonexistent);
    RUN_TEST(test_free_null);
    RUN_TEST(test_get_tensor_null);
    RUN_TEST(test_num_entries_null);
    RUN_TEST(test_get_key_null);
    RUN_TEST(test_has_key_null);
    RUN_TEST(test_total_params_null);
    RUN_TEST(test_total_bytes_null);
    RUN_TEST(test_print_null);
    RUN_TEST(test_list_keys_null);
    RUN_TEST(test_protocol2_keys);

    return TEST_SUMMARY();
}
