#include <math.h>
#include <stdio.h>
#include "core/metrics.h"
#include "test_harness.h"

static int test_mcc(void) {
    int t[] = {1, 1, 0, 0};
    int p[] = {1, 0, 0, 0};
    return fabsf(cml_matthews_corrcoef(t, p, 4) - 1.0f / sqrtf(3.0f)) < 1e-5f;
}

static int test_cohen_kappa(void) {
    int t[]    = {0, 0, 1, 1};
    int p[]    = {0, 1, 1, 1};
    int perf[] = {0, 1, 0, 1};
    int ok     = fabsf(cml_cohen_kappa(t, p, 4, 2) - 0.5f) < 1e-5f;
    ok &= fabsf(cml_cohen_kappa(perf, perf, 4, 2) - 1.0f) < 1e-5f;
    return ok;
}

static int test_pearson(void) {
    float x[] = {1, 2, 3};
    float y[] = {2, 4, 6};
    float z[] = {3, 2, 1};
    int ok    = fabsf(cml_pearson(x, y, 3) - 1.0f) < 1e-5f;
    ok &= fabsf(cml_pearson(x, z, 3) + 1.0f) < 1e-5f;
    return ok;
}

static int test_spearman(void) {
    float x[] = {1, 2, 3, 4};
    float y[] = {1, 4, 9, 16};
    return fabsf(cml_spearman(x, y, 4) - 1.0f) < 1e-5f;
}

static int test_ece(void) {
    float conf[]  = {0.9f, 0.9f};
    int correct[] = {1, 0};
    return fabsf(cml_expected_calibration_error(conf, correct, 2, 10) - 0.4f) < 1e-5f;
}

int main(void) {
    printf("=== correlation / calibration metrics ===\n");
    TEST(mcc);
    TEST(cohen_kappa);
    TEST(pearson);
    TEST(spearman);
    TEST(ece);
    return TEST_SUMMARY();
}
