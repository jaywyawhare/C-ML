#include <math.h>
#include <stdio.h>
#include "core/metrics.h"
#include "test_harness.h"

#define NEAR(a, b) (fabsf((float)(a) - (float)(b)) < 1e-4f)

static int test_top_k(void) {
    float logits[6] = {0.1f, 0.9f, 0.2f, 0.5f, 0.4f, 0.3f};
    int yt[2]       = {2, 1};
    int ok          = NEAR(cml_top_k_accuracy(logits, 2, 3, yt, 1), 0.0f);
    ok &= NEAR(cml_top_k_accuracy(logits, 2, 3, yt, 2), 1.0f);
    return ok;
}

static int test_perplexity(void) {
    float nll[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    int ok        = NEAR(cml_perplexity(nll, 4), 1.0f);
    float nll2[2] = {1.0f, 3.0f};
    ok &= NEAR(cml_perplexity(nll2, 2), expf(2.0f));
    return ok;
}

static int test_iou(void) {
    float a[4] = {0, 0, 2, 2};
    float b[4] = {1, 1, 3, 3};
    int ok     = NEAR(cml_iou(a, b), 1.0f / 7.0f);
    ok &= NEAR(cml_iou(a, a), 1.0f);
    float c[4] = {5, 5, 6, 6};
    ok &= NEAR(cml_iou(a, c), 0.0f);
    return ok;
}

static int test_average_precision(void) {
    int yt[4]    = {0, 0, 1, 1};
    float ys[4]  = {0.1f, 0.2f, 0.8f, 0.9f};
    int ok       = NEAR(cml_average_precision(yt, ys, 4), 1.0f);
    int yt2[4]   = {1, 0, 1, 1};
    float ys2[4] = {0.9f, 0.8f, 0.7f, 0.6f};
    ok &= NEAR(cml_average_precision(yt2, ys2, 4), 0.8055556f);
    return ok;
}

static int test_bleu(void) {
    int ref[5]   = {1, 2, 3, 4, 5};
    int cand[5]  = {1, 2, 3, 4, 5};
    int ok       = NEAR(cml_bleu(cand, 5, ref, 5, 4), 1.0f);
    int cand2[5] = {6, 7, 8, 9, 10};
    ok &= NEAR(cml_bleu(cand2, 5, ref, 5, 4), 0.0f);
    int cand3[3] = {1, 2, 9};
    float bp     = expf(1.0f - 5.0f / 3.0f);
    ok &= NEAR(cml_bleu(cand3, 3, ref, 5, 1), bp * (2.0f / 3.0f));
    return ok;
}

int main(void) {
    printf("=== NLP / detection / top-k metrics ===\n");
    TEST(top_k);
    TEST(perplexity);
    TEST(iou);
    TEST(average_precision);
    TEST(bleu);
    return TEST_SUMMARY();
}
