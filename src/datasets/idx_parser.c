#include "datasets/datasets.h"
#include "core/logging.h"
#include "core/serialization.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "alloc/cml_allocator.h"

/**
 * Read a big-endian 32-bit unsigned integer from the stream (IDX files are
 * big-endian). Returns 0 on a short read.
 * @param f (FILE*)
 * @return (uint32_t)
 */
static uint32_t read_u32_be(FILE* f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4)
        return 0;
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
}

/**
 * Load an IDX image file (magic 2051) as floats in [0,1]; returns a caller-owned buffer, or NULL.
 * @param path (const char*)
 * @param n (int*)
 * @param rows (int*)
 * @param cols (int*)
 * @return (float*)
 */
float* cml_idx_load_images(const char* path, int* n, int* rows, int* cols) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        LOG_ERROR("[idx] Cannot open: %s", path);
        return NULL;
    }

    uint32_t magic = read_u32_be(f);
    if (magic != 2051) {
        LOG_ERROR("[idx] Invalid image magic: %u (expected 2051)", magic);
        fclose(f);
        return NULL;
    }

    uint32_t un = read_u32_be(f), ur = read_u32_be(f), uc = read_u32_be(f);
    if (un == 0 || ur == 0 || uc == 0 || un > INT32_MAX || ur > 65536 || uc > 65536 ||
        (uint64_t)ur * uc > INT32_MAX || (uint64_t)un * ur * uc > SIZE_MAX / sizeof(float)) {
        LOG_ERROR("[idx] Invalid image header: n=%u rows=%u cols=%u", un, ur, uc);
        fclose(f);
        return NULL;
    }
    *n    = (int)un;
    *rows = (int)ur;
    *cols = (int)uc;

    int px = (*rows) * (*cols);
    if (!cml_stream_has_bytes(f, (uint64_t)un * (uint64_t)px)) {
        LOG_ERROR("[idx] Image file is shorter than its header declares: %s", path);
        fclose(f);
        return NULL;
    }
    float* data = cml_malloc(sizeof(float) * (size_t)(*n) * px);
    if (!data) {
        fclose(f);
        return NULL;
    }

    uint8_t* buf = cml_malloc(px);
    if (!buf) {
        cml_free(data);
        fclose(f);
        return NULL;
    }

    for (int i = 0; i < *n; i++) {
        if ((int)fread(buf, 1, px, f) != px) {
            LOG_ERROR("[idx] Truncated at image %d", i);
            cml_free(data);
            cml_free(buf);
            fclose(f);
            return NULL;
        }
        for (int j = 0; j < px; j++)
            data[(size_t)i * px + j] = buf[j] / 255.0f;
    }

    cml_free(buf);
    fclose(f);
    LOG_INFO("[idx] Loaded %d images (%dx%d) from %s", *n, *rows, *cols, path);
    return data;
}

/**
 * Load an IDX label file (magic 2049) as floats; returns a caller-owned buffer, or NULL.
 * @param path (const char*)
 * @param n (int*)
 * @return (float*)
 */
float* cml_idx_load_labels(const char* path, int* n) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        LOG_ERROR("[idx] Cannot open: %s", path);
        return NULL;
    }

    uint32_t magic = read_u32_be(f);
    if (magic != 2049) {
        LOG_ERROR("[idx] Invalid label magic: %u (expected 2049)", magic);
        fclose(f);
        return NULL;
    }

    uint32_t un = read_u32_be(f);
    if (un == 0 || un > INT32_MAX) {
        LOG_ERROR("[idx] Invalid label count: %u", un);
        fclose(f);
        return NULL;
    }
    if (!cml_stream_has_bytes(f, un)) {
        LOG_ERROR("[idx] Label file is shorter than its header declares: %s", path);
        fclose(f);
        return NULL;
    }
    *n = (int)un;

    float* data = cml_malloc(sizeof(float) * (size_t)(*n));
    if (!data) {
        fclose(f);
        return NULL;
    }

    for (int i = 0; i < *n; i++) {
        uint8_t label;
        if (fread(&label, 1, 1, f) != 1) {
            LOG_ERROR("[idx] Truncated at label %d", i);
            cml_free(data);
            fclose(f);
            return NULL;
        }
        data[i] = (float)label;
    }

    fclose(f);
    LOG_INFO("[idx] Loaded %d labels from %s", *n, path);
    return data;
}
