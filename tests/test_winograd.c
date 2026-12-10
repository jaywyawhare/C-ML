#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "test_require.h"

#include "ops/winograd.h"
#include "alloc/cml_allocator.h"

static void test_winograd_applicable_true(void) {
    printf("  test_winograd_applicable_true...");
    REQUIRE(winograd_applicable(3, 3, 1, 1, 1, 1) == true);
    printf(" PASS\n");
}

static void test_winograd_applicable_false(void) {
    printf("  test_winograd_applicable_false...");
    REQUIRE(winograd_applicable(5, 5, 1, 1, 1, 1) == false);
    REQUIRE(winograd_applicable(3, 3, 2, 2, 1, 1) == false);
    REQUIRE(winograd_applicable(3, 3, 1, 1, 2, 2) == false);
    REQUIRE(winograd_applicable(1, 1, 1, 1, 1, 1) == false);
    REQUIRE(winograd_applicable(3, 5, 1, 1, 1, 1) == false);
    printf(" PASS\n");
}

static void test_winograd_beneficial(void) {
    printf("  test_winograd_beneficial...");
    REQUIRE(winograd_beneficial(64, 64, 32, 32) == true);
    REQUIRE(winograd_beneficial(16, 16, 16, 16) == true);
    REQUIRE(winograd_beneficial(2, 64, 32, 32) == false);
    REQUIRE(winograd_beneficial(64, 2, 32, 32) == false);
    REQUIRE(winograd_beneficial(64, 64, 3, 3) == false);
    REQUIRE(winograd_beneficial(4, 4, 4, 4) == false);
    printf(" PASS\n");
}

static void test_select_variant(void) {
    printf("  test_select_variant...");

    WinogradConfig cfg_small = winograd_select_variant(8, 8);
    REQUIRE(cfg_small.kernel_size == 3);
    REQUIRE(cfg_small.variant == WINOGRAD_F2x2_3x3 || cfg_small.variant == WINOGRAD_F4x4_3x3);
    REQUIRE(cfg_small.tile_size == 4 || cfg_small.tile_size == 6);
    REQUIRE(cfg_small.output_tile == 2 || cfg_small.output_tile == 4);

    WinogradConfig cfg_large = winograd_select_variant(56, 56);
    REQUIRE(cfg_large.kernel_size == 3);
    if (cfg_large.variant == WINOGRAD_F2x2_3x3) {
        REQUIRE(cfg_large.tile_size == 4);
        REQUIRE(cfg_large.output_tile == 2);
    } else {
        REQUIRE(cfg_large.variant == WINOGRAD_F4x4_3x3);
        REQUIRE(cfg_large.tile_size == 6);
        REQUIRE(cfg_large.output_tile == 4);
    }
    printf(" PASS\n");
}

static void test_winograd_conv2d_basic(void) {
    printf("  test_winograd_conv2d_basic...");

    int batch = 1, in_c = 1, out_c = 1;
    int H = 8, W = 8;
    int pad_h = 1, pad_w = 1;
    int groups = 1;

    float* input = (float*)cml_calloc(batch * in_c * H * W, sizeof(float));
    REQUIRE(input != NULL);
    for (int i = 0; i < batch * in_c * H * W; i++) {
        input[i] = 1.0f;
    }

    float* weight = (float*)cml_calloc(out_c * in_c * 3 * 3, sizeof(float));
    REQUIRE(weight != NULL);
    for (int i = 0; i < out_c * in_c * 3 * 3; i++) {
        weight[i] = 1.0f;
    }

    int out_h     = H;
    int out_w     = W;
    float* output = (float*)cml_calloc(batch * out_c * out_h * out_w, sizeof(float));
    REQUIRE(output != NULL);

    WinogradConfig config;
    config.variant     = WINOGRAD_F2x2_3x3;
    config.tile_size   = 4;
    config.output_tile = 2;
    config.kernel_size = 3;

    int ret = winograd_conv2d(input, weight, NULL, output, batch, in_c, out_c, H, W, pad_h, pad_w,
                              groups, &config);
    REQUIRE(ret == 0);

    float center_val = output[3 * out_w + 3];
    REQUIRE(fabsf(center_val - 9.0f) < 1e-3f);

    float corner_val = output[0];
    REQUIRE(fabsf(corner_val - 4.0f) < 1e-3f);

    float edge_val = output[1];
    REQUIRE(fabsf(edge_val - 6.0f) < 1e-3f);

    cml_free(input);
    cml_free(weight);
    cml_free(output);
    printf(" PASS\n");
}

int main(void) {
    printf("Winograd Convolution Tests\n");

    test_winograd_applicable_true();
    test_winograd_applicable_false();
    test_winograd_beneficial();
    test_select_variant();
    test_winograd_conv2d_basic();

    printf("All Winograd tests passed.\n");
    return 0;
}
