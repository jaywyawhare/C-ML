#include "cml.h"
#include "core/content_store.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <string.h>

static Tensor* mk(const float* d, int r, int c) {
    int sh[2] = {r, c};
    return cml_tensor((void*)d, sh, 2, NULL);
}

static int test_dedup_identical(void) {
    float d[6]         = {1, 2, 3, 4, 5, 6};
    CMLContentStore* s = cml_cas_create();
    Tensor *a = mk(d, 2, 3), *b = mk(d, 2, 3);
    CMLCasKey ka = {0}, kb = {0};
    int ok = cml_cas_put(s, a, &ka) == 0 && cml_cas_put(s, b, &kb) == 0;
    ok     = ok && cml_cas_key_eq(ka, kb);
    ok     = ok && cml_cas_count(s) == 1;
    ok     = ok && cml_cas_contains(s, ka);
    tensor_free(a);
    tensor_free(b);
    cml_cas_free(s);
    return ok;
}

static int test_distinct_keys(void) {
    float d1[4] = {1, 2, 3, 4}, d2[4] = {1, 2, 3, 5};
    CMLContentStore* s = cml_cas_create();
    Tensor *a = mk(d1, 2, 2), *b = mk(d2, 2, 2);
    CMLCasKey ka = {0}, kb = {0};
    cml_cas_put(s, a, &ka);
    cml_cas_put(s, b, &kb);
    int ok = !cml_cas_key_eq(ka, kb) && cml_cas_count(s) == 2;
    tensor_free(a);
    tensor_free(b);
    cml_cas_free(s);
    return ok;
}

static int test_roundtrip(void) {
    float d[6]         = {-1.5f, 0.0f, 2.25f, 7, 8, 9};
    CMLContentStore* s = cml_cas_create();
    Tensor* a          = mk(d, 3, 2);
    CMLCasKey k;
    cml_cas_put(s, a, &k);
    Tensor* got = cml_cas_get(s, k);
    int ok      = got && got->ndim == 2 && got->shape[0] == 3 && got->shape[1] == 2;
    for (int i = 0; ok && i < 6; i++)
        ok = tensor_get_float(got, (size_t)i) == d[i];
    tensor_free(a);
    tensor_free(got);
    cml_cas_free(s);
    return ok;
}

static int test_key_is_stable_hex(void) {
    float d[4]          = {3.14f, 2.71f, 1.41f, 1.61f};
    CMLContentStore* s1 = cml_cas_create();
    CMLContentStore* s2 = cml_cas_create();
    Tensor *a = mk(d, 2, 2), *b = mk(d, 2, 2);
    CMLCasKey k1 = {0}, k2 = {0};
    int ok = cml_cas_put(s1, a, &k1) == 0 && cml_cas_put(s2, b, &k2) == 0;
    char h1[33], h2[33];
    cml_cas_key_hex(k1, h1);
    cml_cas_key_hex(k2, h2);
    ok = ok && cml_cas_key_eq(k1, k2) && strcmp(h1, h2) == 0 && strlen(h1) == 32;
    tensor_free(a);
    tensor_free(b);
    cml_cas_free(s1);
    cml_cas_free(s2);
    return ok;
}

static int test_shape_distinguishes_key(void) {
    float d[6]         = {1, 2, 3, 4, 5, 6};
    CMLContentStore* s = cml_cas_create();
    Tensor *a = mk(d, 2, 3), *b = mk(d, 3, 2);
    CMLCasKey ka = {0}, kb = {0};
    int ok      = cml_cas_put(s, a, &ka) == 0 && cml_cas_put(s, b, &kb) == 0;
    ok          = ok && !cml_cas_key_eq(ka, kb) && cml_cas_count(s) == 2;
    Tensor* got = ok ? cml_cas_get(s, kb) : NULL;
    ok          = ok && got && got->shape[0] == 3 && got->shape[1] == 2;
    tensor_free(got);
    tensor_free(a);
    tensor_free(b);
    cml_cas_free(s);
    return ok;
}

static int test_one_bit_flips_key(void) {
    unsigned char buf[16];
    for (int i = 0; i < 16; i++)
        buf[i] = (unsigned char)(i * 7 + 1);
    CMLCasKey a = cml_cas_hash_bytes(buf, sizeof(buf));
    buf[9] ^= 0x01;
    CMLCasKey b = cml_cas_hash_bytes(buf, sizeof(buf));
    return !cml_cas_key_eq(a, b);
}

int main(void) {
    cml_init();
    printf("=== content-addressable tensor store ===\n");
    TEST(dedup_identical);
    TEST(distinct_keys);
    TEST(roundtrip);
    TEST(key_is_stable_hex);
    TEST(shape_distinguishes_key);
    TEST(one_bit_flips_key);
    cml_cleanup();
    return TEST_SUMMARY();
}
