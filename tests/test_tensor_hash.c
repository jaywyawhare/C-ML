#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "cml.h"
#include "tensor/tensor.h"
#include "ops/ir/ir.h"
#include "ops/ir/context.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static int test_hash_basic(void) {
    CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
    if (!ir)
        return 0;
    cml_ir_set_global_context(ir);

    float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]  = {2, 2};
    Tensor* t    = tensor_from_data(data, shape, 2, NULL);
    if (!t) {
        cml_ir_free(ir);
        return 0;
    }

    uint64_t h = tensor_hash(t);
    int ok     = (h != 0);

    tensor_free(t);
    cml_ir_free(ir);
    return ok;
}

/**
 * Compare the digests of two vectors.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (int)
 * @param keccak (bool) - 32-byte tensor_keccak instead of tensor_hash
 * @return (int) 1 if equal, 0 if not, -1 on setup failure
 */
static int digests_equal(const float* a, const float* b, int n, bool keccak) {
    CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
    if (!ir)
        return -1;
    cml_ir_set_global_context(ir);

    Tensor* t1 = tensor_from_data(a, &n, 1, NULL);
    Tensor* t2 = tensor_from_data(b, &n, 1, NULL);
    int equal  = -1;
    if (t1 && t2 && keccak) {
        uint8_t h1[32], h2[32];
        tensor_keccak(t1, h1, 32);
        tensor_keccak(t2, h2, 32);
        equal = memcmp(h1, h2, 32) == 0;
    } else if (t1 && t2) {
        equal = tensor_hash(t1) == tensor_hash(t2);
    }
    tensor_free(t1);
    tensor_free(t2);
    cml_ir_free(ir);
    return equal;
}

static int test_hash_deterministic(void) {
    return digests_equal((float[]){1.0f, 2.0f, 3.0f}, (float[]){1.0f, 2.0f, 3.0f}, 3, false) == 1;
}

static int test_hash_different_data(void) {
    return digests_equal((float[]){1.0f, 2.0f}, (float[]){3.0f, 4.0f}, 2, false) == 0;
}

static int test_hash_null(void) { return tensor_hash(NULL) == 0; }

static int test_keccak_basic(void) {
    CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
    if (!ir)
        return 0;
    cml_ir_set_global_context(ir);

    float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]  = {4};
    Tensor* t    = tensor_from_data(data, shape, 1, NULL);
    if (!t) {
        cml_ir_free(ir);
        return 0;
    }

    uint8_t hash[32];
    int rc = tensor_keccak(t, hash, 32);
    if (rc != 0) {
        tensor_free(t);
        cml_ir_free(ir);
        return 0;
    }

    int all_zero = 1;
    for (int i = 0; i < 32; i++) {
        if (hash[i] != 0) {
            all_zero = 0;
            break;
        }
    }

    tensor_free(t);
    cml_ir_free(ir);
    return !all_zero;
}

static int test_keccak_deterministic(void) {
    return digests_equal((float[]){5.0f, 6.0f, 7.0f}, (float[]){5.0f, 6.0f, 7.0f}, 3, true) == 1;
}

static int test_keccak_different_data(void) {
    return digests_equal((float[]){1.0f}, (float[]){2.0f}, 1, true) == 0;
}

static int test_keccak_short_output(void) {
    CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
    if (!ir)
        return 0;
    cml_ir_set_global_context(ir);

    float data[] = {42.0f};
    int shape[]  = {1};
    Tensor* t    = tensor_from_data(data, shape, 1, NULL);
    if (!t) {
        cml_ir_free(ir);
        return 0;
    }

    uint8_t full[32], partial[16];
    tensor_keccak(t, full, 32);
    tensor_keccak(t, partial, 16);

    int ok = (memcmp(full, partial, 16) == 0);
    tensor_free(t);
    cml_ir_free(ir);
    return ok;
}

static int test_keccak_null(void) {
    uint8_t out[32];
    return tensor_keccak(NULL, out, 32) != 0;
}

static int test_keccak_large_tensor(void) {
    CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
    if (!ir)
        return 0;
    cml_ir_set_global_context(ir);

    int n       = 1024;
    float* data = cml_malloc(n * sizeof(float));
    for (int i = 0; i < n; i++)
        data[i] = (float)i;
    int shape[] = {n};

    Tensor* t = tensor_from_data(data, shape, 1, NULL);
    cml_free(data);
    if (!t) {
        cml_ir_free(ir);
        return 0;
    }

    uint8_t hash[32];
    int rc = tensor_keccak(t, hash, 32);

    tensor_free(t);
    cml_ir_free(ir);
    return rc == 0;
}

static int test_keccak_known_empty(void) {
    CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
    if (!ir)
        return 0;
    cml_ir_set_global_context(ir);

    float data[] = {0.0f};
    int shape[]  = {1};
    Tensor* t    = tensor_from_data(data, shape, 1, NULL);
    if (!t) {
        cml_ir_free(ir);
        return 0;
    }

    uint8_t hash[32];
    int rc = tensor_keccak(t, hash, 32);

    tensor_free(t);
    cml_ir_free(ir);
    return rc == 0;
}

int main(void) {
    printf("=== Tensor Hash Tests ===\n");

    TEST(hash_basic);
    TEST(hash_deterministic);
    TEST(hash_different_data);
    TEST(hash_null);
    TEST(keccak_basic);
    TEST(keccak_deterministic);
    TEST(keccak_different_data);
    TEST(keccak_short_output);
    TEST(keccak_null);
    TEST(keccak_large_tensor);
    TEST(keccak_known_empty);

    return TEST_SUMMARY();
}
