#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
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

static const char* PTH_PATH = "/tmp/cml_test_pth_loader.pth";

typedef struct {
    uint8_t b[4096];
    size_t n;
} Buf;

typedef struct {
    const char* name;
    const void* data;
    uint32_t size;
    uint16_t method;
} ZipEnt;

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
 * Append `n` raw bytes to a buffer.
 * @param B (Buf*)
 * @param p (const void*)
 * @param n (size_t)
 * @return (void)
 */
static void put(Buf* B, const void* p, size_t n) {
    memcpy(B->b + B->n, p, n);
    B->n += n;
}

/**
 * Append one byte to a buffer.
 * @param B (Buf*)
 * @param c (int)
 * @return (void)
 */
static void op(Buf* B, int c) { B->b[B->n++] = (uint8_t)c; }

/**
 * Append a little-endian integer of `w` bytes.
 * @param B (Buf*)
 * @param v (uint64_t)
 * @param w (int)
 * @return (void)
 */
static void le(Buf* B, uint64_t v, int w) {
    for (int i = 0; i < w; i++)
        op(B, (int)((v >> (8 * i)) & 0xFF));
}

/**
 * Pickle BINUNICODE string.
 * @param B (Buf*)
 * @param s (const char*)
 * @return (void)
 */
static void pstr(Buf* B, const char* s) {
    op(B, 'X');
    le(B, strlen(s), 4);
    put(B, s, strlen(s));
}

/**
 * Pickle GLOBAL module.name.
 * @param B (Buf*)
 * @param mod (const char*)
 * @param name (const char*)
 * @return (void)
 */
static void pglobal(Buf* B, const char* mod, const char* name) {
    op(B, 'c');
    put(B, mod, strlen(mod));
    op(B, '\n');
    put(B, name, strlen(name));
    op(B, '\n');
}

/**
 * Pickle a non-negative int with the narrowest BININT opcode.
 * @param B (Buf*)
 * @param v (uint32_t)
 * @return (void)
 */
static void pint(Buf* B, uint32_t v) {
    if (v < 256) {
        op(B, 'K');
        le(B, v, 1);
    } else {
        op(B, 'J');
        le(B, v, 4);
    }
}

/**
 * Pickle torch._utils._rebuild_tensor_v2(storage, offset, size, stride, False, OrderedDict()),
 * the way torch.save emits it (persistent-id storage, OrderedDict global fetched from `hooks`).
 * @param B (Buf*)
 * @param type (const char*)
 * @param key (const char*)
 * @param numel (uint32_t)
 * @param offset (uint32_t)
 * @param ndim (int)
 * @param size (const uint32_t*)
 * @param stride (const uint32_t*)
 * @param hooks (int)
 * @return (void)
 */
static void ptensor(Buf* B, const char* type, const char* key, uint32_t numel, uint32_t offset,
                    int ndim, const uint32_t* size, const uint32_t* stride, int hooks) {
    pglobal(B, "torch._utils", "_rebuild_tensor_v2");
    op(B, '(');
    op(B, '(');
    pstr(B, "storage");
    pglobal(B, "torch", type);
    pstr(B, key);
    pstr(B, "cpu");
    pint(B, numel);
    op(B, 't');
    op(B, 'Q');
    pint(B, offset);
    op(B, '(');
    for (int d = 0; d < ndim; d++)
        pint(B, size[d]);
    op(B, 't');
    op(B, '(');
    for (int d = 0; d < ndim; d++)
        pint(B, stride[d]);
    op(B, 't');
    op(B, 0x89);
    op(B, 'h');
    op(B, hooks);
    op(B, ')');
    op(B, 'R');
    op(B, 't');
    op(B, 'R');
}

/**
 * Begin a protocol-2 state dict: OrderedDict() memoized at 0, then MARK for SETITEMS.
 * @param B (Buf*)
 * @return (void)
 */
static void pbegin(Buf* B) {
    op(B, 0x80);
    op(B, 2);
    pglobal(B, "collections", "OrderedDict");
    op(B, 'q');
    op(B, 0);
    op(B, ')');
    op(B, 'R');
    op(B, '(');
}

/**
 * Close the SETITEMS, BUILD the dict with {"_metadata": {}} and STOP.
 * @param B (Buf*)
 * @return (void)
 */
static void pend(Buf* B) {
    op(B, 'u');
    op(B, '}');
    pstr(B, "_metadata");
    op(B, '}');
    op(B, 's');
    op(B, 'b');
    op(B, '.');
}

/**
 * Write a zip archive with local headers, a central directory and an end record.
 * @param path (const char*)
 * @param e (const ZipEnt*)
 * @param count (int)
 * @return (int)
 */
static int write_zip(const char* path, const ZipEnt* e, int count) {
    static uint8_t out[1 << 16];
    size_t n = 0, offs[16];
    for (int i = 0; i < count; i++) {
        uint8_t h[30] = {0x50, 0x4b, 0x03, 0x04, 20};
        uint16_t nl   = (uint16_t)strlen(e[i].name);
        memcpy(h + 8, &e[i].method, 2);
        memcpy(h + 18, &e[i].size, 4);
        memcpy(h + 22, &e[i].size, 4);
        memcpy(h + 26, &nl, 2);
        offs[i] = n;
        memcpy(out + n, h, 30);
        memcpy(out + n + 30, e[i].name, nl);
        memcpy(out + n + 30 + nl, e[i].data, e[i].size);
        n += 30 + nl + e[i].size;
    }
    size_t cd = n;
    for (int i = 0; i < count; i++) {
        uint8_t h[46] = {0x50, 0x4b, 0x01, 0x02, 20, 0, 20};
        uint16_t nl   = (uint16_t)strlen(e[i].name);
        uint32_t off  = (uint32_t)offs[i];
        memcpy(h + 10, &e[i].method, 2);
        memcpy(h + 20, &e[i].size, 4);
        memcpy(h + 24, &e[i].size, 4);
        memcpy(h + 28, &nl, 2);
        memcpy(h + 42, &off, 4);
        memcpy(out + n, h, 46);
        memcpy(out + n + 46, e[i].name, nl);
        n += 46 + nl;
    }
    uint8_t end[22]  = {0x50, 0x4b, 0x05, 0x06};
    uint16_t cnt     = (uint16_t)count;
    uint32_t cd_size = (uint32_t)(n - cd), cd_off = (uint32_t)cd;
    memcpy(end + 8, &cnt, 2);
    memcpy(end + 10, &cnt, 2);
    memcpy(end + 12, &cd_size, 4);
    memcpy(end + 16, &cd_off, 4);
    memcpy(out + n, end, 22);
    n += 22;
    FILE* f = fopen(path, "wb");
    if (!f)
        return 0;
    int ok = fwrite(out, 1, n, f) == n;
    fclose(f);
    return ok;
}

/**
 * True if `t` has shape `shape` and float32 contents `want`.
 * @param t (Tensor*)
 * @param ndim (int)
 * @param shape (const int*)
 * @param want (const float*)
 * @return (int)
 */
static int is_f32(Tensor* t, int ndim, const int* shape, const float* want) {
    if (!t || t->dtype != DTYPE_FLOAT32 || t->ndim != ndim)
        return 0;
    for (int d = 0; d < ndim; d++)
        if (t->shape[d] != shape[d])
            return 0;
    for (size_t i = 0; i < t->numel; i++)
        if (((float*)t->data)[i] != want[i])
            return 0;
    return 1;
}

/**
 * Views sharing one storage keep their offsets and strides; dtypes and 0-dim shapes survive.
 * @return (int)
 */
static int test_state_dict_views_and_dtypes(void) {
    Buf B = {.n = 0};
    pbegin(&B);
    uint32_t s23[] = {2, 3}, st23[] = {3, 1}, s32[] = {3, 2}, st32[] = {1, 3}, s3[] = {3},
             st1[] = {1}, s2[] = {2};
    pstr(&B, "fc.weight");
    ptensor(&B, "FloatStorage", "0", 6, 0, 2, s23, st23, 0);
    pstr(&B, "fc.weight_t");
    ptensor(&B, "FloatStorage", "0", 6, 0, 2, s32, st32, 0);
    pstr(&B, "row1");
    ptensor(&B, "FloatStorage", "0", 6, 3, 1, s3, st1, 0);
    pstr(&B, "bn.num_batches_tracked");
    ptensor(&B, "LongStorage", "1", 1, 0, 0, NULL, NULL, 0);
    pstr(&B, "half");
    ptensor(&B, "HalfStorage", "2", 2, 0, 1, s2, st1, 0);
    pend(&B);

    float w[6]    = {0, 1, 2, 3, 4, 5};
    int64_t nbt   = 42;
    uint16_t h[2] = {0x3C00, 0xC000};
    ZipEnt ents[] = {{"archive/data.pkl", B.b, (uint32_t)B.n, 0},
                     {"archive/byteorder", "little", 6, 0},
                     {"archive/data/0", w, sizeof(w), 0},
                     {"archive/data/1", &nbt, sizeof(nbt), 0},
                     {"archive/data/2", h, sizeof(h), 0}};
    if (!write_zip(PTH_PATH, ents, 5))
        return 0;
    CMLPthStateDict* sd = cml_pth_load(PTH_PATH);
    int sh23[] = {2, 3}, sh32[] = {3, 2}, sh3[] = {3};
    float wt[] = {0, 3, 1, 4, 2, 5}, r1[] = {3, 4, 5};
    Tensor* n  = sd ? cml_pth_get_tensor(sd, "bn.num_batches_tracked") : NULL;
    Tensor* hf = sd ? cml_pth_get_tensor(sd, "half") : NULL;
    int ok     = sd && cml_pth_num_entries(sd) == 5 &&
             is_f32(cml_pth_get_tensor(sd, "fc.weight"), 2, sh23, w) &&
             is_f32(cml_pth_get_tensor(sd, "fc.weight_t"), 2, sh32, wt) &&
             is_f32(cml_pth_get_tensor(sd, "row1"), 1, sh3, r1) && n && n->dtype == DTYPE_INT64 &&
             n->ndim == 0 && n->numel == 1 && ((int64_t*)n->data)[0] == 42 && hf &&
             hf->dtype == DTYPE_FLOAT16 && memcmp(hf->data, h, sizeof(h)) == 0 &&
             sd->is_half_precision && cml_pth_total_params(sd) == 6 + 6 + 3 + 1 + 2 &&
             cml_pth_total_bytes(sd) == 15 * 4 + 8 + 2 * 2;
    cml_pth_free(sd);

    for (size_t cut = 0; ok && cut < B.n; cut++) {
        ents[0].size = (uint32_t)cut;
        write_zip(PTH_PATH, ents, 5);
        sd = cml_pth_load(PTH_PATH);
        ok = sd == NULL;
        cml_pth_free(sd);
    }
    remove(PTH_PATH);
    return ok;
}

/**
 * Protocol-4 framing, MEMOIZE and STACK_GLOBAL are understood; big-endian archives are swapped.
 * @return (int)
 */
static int test_protocol4_big_endian(void) {
    Buf B = {.n = 0};
    op(&B, 0x80);
    op(&B, 4);
    op(&B, 0x95);
    le(&B, 0, 8);
    op(&B, 0x8c);
    op(&B, 11);
    put(&B, "collections", 11);
    op(&B, 0x94);
    op(&B, 0x8c);
    op(&B, 11);
    put(&B, "OrderedDict", 11);
    op(&B, 0x94);
    op(&B, 0x93);
    op(&B, 0x94);
    op(&B, ')');
    op(&B, 'R');
    op(&B, 0x94);
    op(&B, '(');
    uint32_t s2[] = {2}, st1[] = {1};
    pstr(&B, "w");
    ptensor(&B, "FloatStorage", "7", 2, 0, 1, s2, st1, 2);
    op(&B, 'u');
    op(&B, '.');
    float vals[2] = {1.5f, -2.25f};
    uint8_t be[8];
    for (int k = 0; k < 2; k++) {
        uint8_t raw[4];
        memcpy(raw, &vals[k], 4);
        for (int j = 0; j < 4; j++)
            be[k * 4 + j] = raw[3 - j];
    }
    ZipEnt ents[] = {{"m/data.pkl", B.b, (uint32_t)B.n, 0},
                     {"m/byteorder", "big", 3, 0},
                     {"m/data/7", be, sizeof(be), 0}};
    int sh[]      = {2};
    if (!write_zip(PTH_PATH, ents, 3))
        return 0;
    CMLPthStateDict* sd = cml_pth_load(PTH_PATH);
    int ok              = sd && is_f32(cml_pth_get_tensor(sd, "w"), 1, sh, vals);
    cml_pth_free(sd);
    remove(PTH_PATH);
    return ok;
}

/**
 * Out-of-bounds views, unknown callables, missing or compressed storages, legacy files and a
 * duplicate key are rejected instead of returning wrong data.
 * @return (int)
 */
static int test_rejects_unsupported(void) {
    float w[6]    = {0};
    uint32_t s2[] = {2}, st1[] = {1}, s4[] = {4}, st2[] = {2};
    int ok = 1;
    for (int variant = 0; variant < 7; variant++) {
        Buf B = {.n = 0};
        pbegin(&B);
        pstr(&B, "w");
        if (variant == 0)
            ptensor(&B, "FloatStorage", "0", 6, 5, 1, s2, st1, 0);
        else if (variant == 1)
            ptensor(&B, "FloatStorage", "0", 6, 0, 1, s4, st2, 0);
        else if (variant == 2)
            ptensor(&B, "QInt8Storage", "0", 6, 0, 1, s2, st1, 0);
        else if (variant == 3)
            ptensor(&B, "FloatStorage", "9", 6, 0, 1, s2, st1, 0);
        else if (variant == 4)
            ptensor(&B, "FloatStorage", "0", 7, 0, 1, s2, st1, 0);
        else {
            ptensor(&B, "FloatStorage", "0", 6, 0, 1, s2, st1, 0);
            if (variant == 6) {
                pstr(&B, "w");
                ptensor(&B, "FloatStorage", "0", 6, 0, 1, s2, st1, 0);
            }
        }
        pend(&B);
        if (variant == 5) {
            const char* bad = "torch._utils\n_rebuild_qtensor\n";
            uint8_t* at     = memmem(B.b, B.n, "torch._utils\n_rebuild_tensor_v2\n", 32);
            memcpy(at, bad, strlen(bad));
            memmove(at + strlen(bad), at + 32, B.n - (size_t)(at + 32 - B.b));
            B.n -= 32 - strlen(bad);
        }
        ZipEnt ents[] = {{"archive/data.pkl", B.b, (uint32_t)B.n, 0},
                         {"archive/data/0", w, sizeof(w), 0}};
        write_zip(PTH_PATH, ents, 2);
        CMLPthStateDict* sd = cml_pth_load(PTH_PATH);
        if (sd)
            printf("(variant %d loaded) ", variant);
        ok = ok && sd == NULL;
        cml_pth_free(sd);
    }

    Buf B = {.n = 0};
    pbegin(&B);
    pstr(&B, "w");
    ptensor(&B, "FloatStorage", "0", 6, 0, 1, s2, st1, 0);
    pend(&B);
    ZipEnt deflated[] = {{"archive/data.pkl", B.b, (uint32_t)B.n, 0},
                         {"archive/data/0", w, sizeof(w), 8}};
    write_zip(PTH_PATH, deflated, 2);
    CMLPthStateDict* sd = cml_pth_load(PTH_PATH);
    ok                  = ok && sd == NULL;
    cml_pth_free(sd);

    FILE* f = fopen(PTH_PATH, "wb");
    if (f) {
        fwrite(B.b, 1, B.n, f);
        fclose(f);
    }
    sd = cml_pth_load(PTH_PATH);
    ok = ok && sd == NULL;
    cml_pth_free(sd);
    remove(PTH_PATH);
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
    RUN_TEST(test_state_dict_views_and_dtypes);
    RUN_TEST(test_protocol4_big_endian);
    RUN_TEST(test_rejects_unsupported);

    return TEST_SUMMARY();
}
