#include <math.h>
#include <stdio.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"

static int test_kmeans(void) {
    float pts[12]  = {0.0f, 0.0f, 0.1f, 0.1f, 0.0f, 0.2f, 5.0f, 5.0f, 5.1f, 5.0f, 4.9f, 5.1f};
    Tensor* X      = cml_tensor_2d(pts, 6, 2);
    KMeansResult r = cml_kmeans(X, 2, 100);
    int ok         = r.centroids && r.labels;
    int l0         = (int)tensor_at(r.labels, 0);
    int l3         = (int)tensor_at(r.labels, 3);
    ok             = ok && (int)tensor_at(r.labels, 1) == l0 && (int)tensor_at(r.labels, 2) == l0 &&
         (int)tensor_at(r.labels, 4) == l3 && (int)tensor_at(r.labels, 5) == l3 && l0 != l3;
    ok = ok && fabsf(tensor_at(r.centroids, l0 * 2 + 0) - 0.033333f) < 1e-3f &&
         fabsf(tensor_at(r.centroids, l0 * 2 + 1) - 0.1f) < 1e-3f &&
         fabsf(tensor_at(r.centroids, l3 * 2 + 0) - 5.0f) < 1e-3f &&
         fabsf(tensor_at(r.centroids, l3 * 2 + 1) - 5.033333f) < 1e-3f && r.inertia < 0.06f;
    tensor_free(X);
    tensor_free(r.centroids);
    tensor_free(r.labels);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== k-means ===\n");
    TEST(kmeans);
    cml_cleanup();
    return TEST_SUMMARY();
}
