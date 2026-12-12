#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "backend/disk_backend.h"
#include "tensor/tensor.h"
#include "tensor/tensor_views.h"
#include "ops/uops.h"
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

static const char* TEST_DIR = "/tmp/cml_test_disk";

static void setup_test_dir(void) { mkdir(TEST_DIR, 0755); }

static int test_create_destroy(void) {
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    if (!b)
        return 0;
    cml_disk_backend_free(b);
    return 1;
}

static int test_save_load_tensor(void) {
    setup_test_dir();
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    if (!b)
        return 0;

    int shape[]     = {3, 4};
    TensorConfig tc = {0};
    Tensor* t       = tensor_empty(shape, 2, &tc);
    if (!t) {
        cml_disk_backend_free(b);
        return 0;
    }

    for (size_t i = 0; i < t->numel; i++)
        ((float*)t->data)[i] = (float)i * 0.5f;

    int ret = cml_disk_save_tensor(b, "test_tensor", t);
    if (ret != 0) {
        tensor_free(t);
        cml_disk_backend_free(b);
        return 0;
    }

    Tensor* loaded = cml_disk_load_tensor(b, "test_tensor");
    if (!loaded) {
        tensor_free(t);
        cml_disk_backend_free(b);
        return 0;
    }

    int ok = (loaded->numel == t->numel);
    for (size_t i = 0; i < t->numel && ok; i++) {
        if (((float*)loaded->data)[i] != ((float*)t->data)[i])
            ok = 0;
    }

    tensor_free(loaded);
    tensor_free(t);
    cml_disk_backend_free(b);
    return ok;
}

static int test_load_nonexistent(void) {
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    if (!b)
        return 0;
    Tensor* t = cml_disk_load_tensor(b, "nonexistent_xyz");
    int ok    = (t == NULL);
    cml_disk_backend_free(b);
    return ok;
}

static int test_stats(void) {
    setup_test_dir();
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    if (!b)
        return 0;

    int shape[]     = {2};
    TensorConfig tc = {0};
    Tensor* t       = tensor_empty(shape, 1, &tc);
    if (!t) {
        cml_disk_backend_free(b);
        return 0;
    }

    cml_disk_save_tensor(b, "stats_test", t);
    Tensor* loaded = cml_disk_load_tensor(b, "stats_test");
    tensor_free(loaded);

    uint64_t rd, wr, nr, nw;
    cml_disk_backend_stats(b, &rd, &wr, &nr, &nw);
    int ok = (nw >= 1) && (nr >= 1) && (wr > 0) && (rd > 0);

    tensor_free(t);
    cml_disk_backend_free(b);
    return ok;
}

static int test_mmap_tensor(void) {
    setup_test_dir();
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_MMAP);
    if (!b)
        return 0;

    int shape[]     = {4};
    TensorConfig tc = {0};
    Tensor* t       = tensor_empty(shape, 1, &tc);
    if (!t) {
        cml_disk_backend_free(b);
        return 0;
    }
    for (size_t i = 0; i < t->numel; i++)
        ((float*)t->data)[i] = (float)i;

    cml_disk_save_tensor(b, "mmap_test", t);

    CMLDiskTensor* dt = cml_disk_mmap_tensor(b, "mmap_test");
    int ok            = (dt != NULL);

    if (ok) {
        float buf[4];
        int ret = cml_disk_tensor_read(dt, buf, 0, sizeof(buf));
        ok      = (ret == 0);
        for (int i = 0; i < 4 && ok; i++) {
            if (buf[i] != (float)i)
                ok = 0;
        }
    }

    if (dt)
        cml_disk_tensor_free(dt);
    tensor_free(t);
    cml_disk_backend_free(b);
    return ok;
}

static int test_disk_tensor_to_tensor(void) {
    setup_test_dir();
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    if (!b)
        return 0;

    int shape[]     = {3};
    TensorConfig tc = {0};
    Tensor* t       = tensor_empty(shape, 1, &tc);
    if (!t) {
        cml_disk_backend_free(b);
        return 0;
    }
    ((float*)t->data)[0] = 1.0f;
    ((float*)t->data)[1] = 2.0f;
    ((float*)t->data)[2] = 3.0f;

    cml_disk_save_tensor(b, "convert_test", t);

    CMLDiskTensor* dt = cml_disk_mmap_tensor(b, "convert_test");
    int ok            = (dt != NULL);

    if (ok) {
        Tensor* converted = cml_disk_tensor_to_tensor(dt);
        ok                = (converted != NULL);
        if (ok) {
            ok = (((float*)converted->data)[0] == 1.0f && ((float*)converted->data)[2] == 3.0f);
            tensor_free(converted);
        }
        cml_disk_tensor_free(dt);
    }

    tensor_free(t);
    cml_disk_backend_free(b);
    return ok;
}

static int test_print_no_crash(void) {
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    cml_disk_backend_print(b);
    cml_disk_backend_print(NULL);
    cml_disk_backend_free(b);
    return 1;
}

static int test_free_null(void) {
    cml_disk_backend_free(NULL);
    cml_disk_tensor_free(NULL);
    return 1;
}

/**
 * Async read + wait: identical contract whether io_uring is compiled in or the
 * synchronous fallback runs.
 * @return (int)
 */
static int test_async_read(void) {
    setup_test_dir();
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_ASYNC);
    if (!b)
        return 0;

    int shape[]     = {2, 5};
    TensorConfig tc = {0};
    Tensor* t       = tensor_empty(shape, 2, &tc);
    if (!t) {
        cml_disk_backend_free(b);
        return 0;
    }
    for (size_t i = 0; i < t->numel; i++)
        ((float*)t->data)[i] = (float)i + 100.0f;

    if (cml_disk_save_tensor(b, "async_test", t) != 0) {
        tensor_free(t);
        cml_disk_backend_free(b);
        return 0;
    }

    size_t bytes = t->numel * sizeof(float);
    float* buf   = (float*)malloc(bytes);
    if (!buf) {
        tensor_free(t);
        cml_disk_backend_free(b);
        return 0;
    }

    int ok = 1;
    if (cml_disk_async_read(b, "async_test", buf, bytes) != 0)
        ok = 0;
    if (ok && cml_disk_wait(b) != 0)
        ok = 0;
    for (size_t i = 0; i < t->numel && ok; i++)
        if (buf[i] != ((float*)t->data)[i])
            ok = 0;

    free(buf);
    tensor_free(t);
    cml_disk_backend_free(b);
    return ok;
}

static int test_save_lazy_and_view(void) {
    setup_test_dir();
    CMLDiskBackend* b = cml_disk_backend_create(TEST_DIR, CML_DISK_SYNC);
    if (!b)
        return 0;
    float av[4] = {1, 2, 3, 4}, bv[4] = {10, 20, 30, 40}, base[6] = {0, 1, 2, 3, 4, 5};
    int shape[] = {4}, bs[] = {6}, vs[] = {3};
    size_t st[]     = {1};
    TensorConfig tc = {0};
    Tensor* x       = tensor_from_data(av, shape, 1, &tc);
    Tensor* y       = tensor_from_data(bv, shape, 1, &tc);
    Tensor* sum     = uop_add(x, y);
    Tensor* bt      = tensor_from_data(base, bs, 1, &tc);
    Tensor* v       = tensor_as_strided(bt, vs, 1, st, 2);
    int ok          = sum && v && cml_disk_save_tensor(b, "lazy", sum) == 0 &&
             cml_disk_save_tensor(b, "view", v) == 0;
    Tensor* l1 = ok ? cml_disk_load_tensor(b, "lazy") : NULL;
    Tensor* l2 = ok ? cml_disk_load_tensor(b, "view") : NULL;
    ok         = l1 && l2 && ((float*)l1->data)[0] == 11.0f && ((float*)l1->data)[3] == 44.0f &&
         ((float*)l2->data)[0] == 2.0f && ((float*)l2->data)[2] == 4.0f;
    tensor_free(l1);
    tensor_free(l2);
    tensor_free(v);
    tensor_free(bt);
    tensor_free(sum);
    tensor_free(y);
    tensor_free(x);
    cml_disk_backend_free(b);
    return ok;
}

int main(void) {
    printf("Disk Backend Tests\n");
    setup_test_dir();

    RUN_TEST(test_create_destroy);
    RUN_TEST(test_save_load_tensor);
    RUN_TEST(test_load_nonexistent);
    RUN_TEST(test_stats);
    RUN_TEST(test_mmap_tensor);
    RUN_TEST(test_disk_tensor_to_tensor);
    RUN_TEST(test_print_no_crash);
    RUN_TEST(test_free_null);
    RUN_TEST(test_async_read);
    RUN_TEST(test_save_lazy_and_view);

    return TEST_SUMMARY();
}
