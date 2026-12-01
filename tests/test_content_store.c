/* Content-addressable tensor store: identical content hashes to one key and is
 * stored once (dedup), distinct content gets distinct keys, a get round-trips the
 * exact bytes, the key regenerates from the bytes (content-addressable), and a
 * one-bit change flips the key. Hotz's "hash value store" for weights. */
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
    CMLCasKey ka, kb;
    int ok = cml_cas_put(s, a, &ka) == 0 && cml_cas_put(s, b, &kb) == 0;
    ok     = ok && cml_cas_key_eq(ka, kb); /* same content -> same key */
    ok     = ok && cml_cas_count(s) == 1;  /* stored once */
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
    CMLCasKey ka, kb;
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

static int test_key_regenerates_from_bytes(void) {
    float d[4]         = {3.14f, 2.71f, 1.41f, 1.61f};
    CMLCasKey direct   = cml_cas_hash_bytes(d, sizeof(d));
    CMLContentStore* s = cml_cas_create();
    Tensor* a          = mk(d, 2, 2);
    CMLCasKey stored;
    cml_cas_put(s, a, &stored);
    char h1[33], h2[33];
    cml_cas_key_hex(direct, h1);
    cml_cas_key_hex(stored, h2);
    int ok = cml_cas_key_eq(direct, stored) && strcmp(h1, h2) == 0 && strlen(h1) == 32;
    tensor_free(a);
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
    TEST(key_regenerates_from_bytes);
    TEST(one_bit_flips_key);
    cml_cleanup();
    return TEST_SUMMARY();
}
