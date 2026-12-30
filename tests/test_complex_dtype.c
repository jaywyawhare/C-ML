#include <math.h>
#include <stdio.h>

#include "cml.h"
#include "tensor/tensor.h"
#include "tensor/complex.h"
#include "test_require.h"
#include "test_harness.h"

static Tensor* real_vec(const float* vals, int n) {
    int shape[1]     = {n};
    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    return tensor_from_data(vals, shape, 1, &cfg);
}

static float cre(Tensor* c, size_t i) {
    Tensor* r = tensor_real(c);
    float v   = tensor_get_float(r, i);
    tensor_free(r);
    return v;
}
static float cim(Tensor* c, size_t i) {
    Tensor* im = tensor_imag(c);
    float v    = tensor_get_float(im, i);
    tensor_free(im);
    return v;
}
static int close_to(float a, float b) { return fabsf(a - b) < 1e-4f; }

static int test_dtype_plumbing(void) {
    REQUIRE(cml_dtype_size(DTYPE_COMPLEX64) == 8);
    REQUIRE(cml_dtype_size(DTYPE_COMPLEX128) == 16);
    REQUIRE(cml_dtype_is_complex(DTYPE_COMPLEX64));
    REQUIRE(cml_dtype_is_complex(DTYPE_COMPLEX128));
    REQUIRE(!cml_dtype_is_complex(DTYPE_FLOAT32));
    REQUIRE(cml_complex_component_dtype(DTYPE_COMPLEX64) == DTYPE_FLOAT32);
    REQUIRE(cml_complex_component_dtype(DTYPE_COMPLEX128) == DTYPE_FLOAT64);
    return 1;
}

static int test_construct_extract(void) {
    float r[3] = {1.0f, 2.0f, 3.0f};
    float i[3] = {4.0f, 5.0f, 6.0f};
    Tensor* re = real_vec(r, 3);
    Tensor* im = real_vec(i, 3);
    Tensor* c  = tensor_complex(re, im);
    REQUIRE(c != NULL);
    REQUIRE(c->dtype == DTYPE_COMPLEX64);
    REQUIRE(c->numel == 3);
    for (size_t k = 0; k < 3; k++) {
        REQUIRE(close_to(cre(c, k), r[k]));
        REQUIRE(close_to(cim(c, k), i[k]));
    }
    tensor_free(re);
    tensor_free(im);
    tensor_free(c);
    return 1;
}

static int test_conj_abs_angle(void) {
    float r[2] = {3.0f, 0.0f};
    float i[2] = {4.0f, 2.0f};
    Tensor* re = real_vec(r, 2);
    Tensor* im = real_vec(i, 2);
    Tensor* c  = tensor_complex(re, im);

    Tensor* cj = tensor_conj(c);
    REQUIRE(close_to(cim(cj, 0), -4.0f));
    REQUIRE(close_to(cre(cj, 0), 3.0f));

    Tensor* ab = tensor_abs(c);
    REQUIRE(ab->dtype == DTYPE_FLOAT32);
    REQUIRE(close_to(tensor_get_float(ab, 0), 5.0f));
    REQUIRE(close_to(tensor_get_float(ab, 1), 2.0f));

    Tensor* an = tensor_angle(c);
    REQUIRE(close_to(tensor_get_float(an, 1), (float)(M_PI / 2.0)));

    tensor_free(re);
    tensor_free(im);
    tensor_free(c);
    tensor_free(cj);
    tensor_free(ab);
    tensor_free(an);
    return 1;
}

static int test_complex_mul(void) {
    float ar[1] = {1.0f}, ai[1] = {2.0f}, br[1] = {3.0f}, bi[1] = {4.0f};
    Tensor* parts[4] = {real_vec(ar, 1), real_vec(ai, 1), real_vec(br, 1), real_vec(bi, 1)};
    Tensor* a        = tensor_complex(parts[0], parts[1]);
    Tensor* b        = tensor_complex(parts[2], parts[3]);
    for (int k = 0; k < 4; k++)
        tensor_free(parts[k]);
    Tensor* p = cml_complex_mul(a, b);
    REQUIRE(close_to(cre(p, 0), -5.0f));
    REQUIRE(close_to(cim(p, 0), 10.0f));

    Tensor* q = cml_complex_div(p, b);
    REQUIRE(close_to(cre(q, 0), 1.0f));
    REQUIRE(close_to(cim(q, 0), 2.0f));

    Tensor* s = cml_complex_add(a, b);
    REQUIRE(close_to(cre(s, 0), 4.0f) && close_to(cim(s, 0), 6.0f));
    Tensor* d = cml_complex_sub(a, b);
    REQUIRE(close_to(cre(d, 0), -2.0f) && close_to(cim(d, 0), -2.0f));
    tensor_free(a);
    tensor_free(b);
    tensor_free(p);
    tensor_free(q);
    tensor_free(s);
    tensor_free(d);
    return 1;
}

static int test_complex_exp(void) {
    float r[1] = {0.0f}, i[1] = {(float)M_PI};
    Tensor* zr = real_vec(r, 1);
    Tensor* zi = real_vec(i, 1);
    Tensor* z  = tensor_complex(zr, zi);
    Tensor* e  = cml_complex_exp(z);
    REQUIRE(close_to(cre(e, 0), -1.0f));
    REQUIRE(close_to(cim(e, 0), 0.0f));
    tensor_free(zr);
    tensor_free(zi);
    tensor_free(z);
    tensor_free(e);
    return 1;
}

static int test_complex_matmul(void) {
    float ar[4]      = {1, 2, 0, 1};
    float ai[4]      = {1, 0, 0, -1};
    float br[4]      = {1, 0, 2, 0};
    float bi[4]      = {0, 1, 0, 0};
    int sh[2]        = {2, 2};
    TensorConfig cfg = {.dtype = DTYPE_FLOAT32, .has_dtype = true};
    Tensor* parts[4] = {tensor_from_data(ar, sh, 2, &cfg), tensor_from_data(ai, sh, 2, &cfg),
                        tensor_from_data(br, sh, 2, &cfg), tensor_from_data(bi, sh, 2, &cfg)};
    Tensor* a        = tensor_complex(parts[0], parts[1]);
    Tensor* b        = tensor_complex(parts[2], parts[3]);
    for (int k = 0; k < 4; k++)
        tensor_free(parts[k]);
    Tensor* m = cml_complex_matmul(a, b);
    REQUIRE(m != NULL && m->numel == 4);
    REQUIRE(close_to(cre(m, 0), 5.0f) && close_to(cim(m, 0), 1.0f));
    REQUIRE(close_to(cre(m, 1), -1.0f) && close_to(cim(m, 1), 1.0f));
    REQUIRE(close_to(cre(m, 2), 2.0f) && close_to(cim(m, 2), -2.0f));
    REQUIRE(close_to(cre(m, 3), 0.0f) && close_to(cim(m, 3), 0.0f));
    tensor_free(a);
    tensor_free(b);
    tensor_free(m);

    int sh8[2]    = {8, 8};
    Tensor* ones  = cml_ones(sh8, 2, &cfg);
    Tensor* zeros = cml_zeros(sh8, 2, &cfg);
    Tensor* eye   = cml_eye(8, &cfg);
    Tensor* z2    = cml_zeros(sh8, 2, &cfg);
    tensor_ensure_executed(ones);
    tensor_ensure_executed(zeros);
    tensor_ensure_executed(eye);
    tensor_ensure_executed(z2);
    Tensor* ca = tensor_complex(ones, zeros);
    Tensor* cb = tensor_complex(eye, z2);
    Tensor* cm = cml_complex_matmul(ca, cb);
    REQUIRE(cm != NULL && cm->numel == 64);
    REQUIRE(close_to(cre(cm, 0), 1.0f) && close_to(cim(cm, 0), 0.0f));
    REQUIRE(close_to(cre(cm, 1), 1.0f) && close_to(cre(cm, 8), 1.0f));
    tensor_free(ones);
    tensor_free(zeros);
    tensor_free(eye);
    tensor_free(z2);
    tensor_free(ca);
    tensor_free(cb);
    tensor_free(cm);
    return 1;
}

static int test_view_roundtrip(void) {
    float r[3] = {1, 2, 3}, i[3] = {-1, -2, -3};
    Tensor* cr = real_vec(r, 3);
    Tensor* ci = real_vec(i, 3);
    Tensor* c  = tensor_complex(cr, ci);
    tensor_free(cr);
    tensor_free(ci);
    Tensor* rr = view_as_real(c);
    REQUIRE(rr->ndim == 2 && rr->shape[0] == 3 && rr->shape[1] == 2);
    Tensor* back = view_as_complex(rr);
    REQUIRE(back->numel == 3);
    for (size_t k = 0; k < 3; k++) {
        REQUIRE(close_to(cre(back, k), r[k]));
        REQUIRE(close_to(cim(back, k), i[k]));
    }
    tensor_free(c);
    tensor_free(rr);
    tensor_free(back);
    return 1;
}

static int test_reductions(void) {
    float r[3] = {1, 2, 3}, i[3] = {4, 5, 6};
    Tensor* cr = real_vec(r, 3);
    Tensor* ci = real_vec(i, 3);
    Tensor* c  = tensor_complex(cr, ci);
    tensor_free(cr);
    tensor_free(ci);
    Tensor* s = cml_complex_sum(c);
    REQUIRE(close_to(cre(s, 0), 6.0f) && close_to(cim(s, 0), 15.0f));
    Tensor* mn = cml_complex_mean(c);
    REQUIRE(close_to(cre(mn, 0), 2.0f) && close_to(cim(mn, 0), 5.0f));
    tensor_free(c);
    tensor_free(s);
    tensor_free(mn);
    return 1;
}

static int test_fft_roundtrip(void) {
    float r[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float i[4] = {0.0f, -1.0f, 0.5f, 2.0f};
    Tensor* xr = real_vec(r, 4);
    Tensor* xi = real_vec(i, 4);
    Tensor* x  = tensor_complex(xr, xi);
    tensor_free(xr);
    tensor_free(xi);
    Tensor* F = cml_fft_complex(x, 0);
    REQUIRE(F != NULL && F->numel == 4);
    Tensor* back = cml_ifft_complex(F);
    REQUIRE(back != NULL);
    for (size_t k = 0; k < 4; k++) {
        REQUIRE(close_to(cre(back, k), r[k]));
        REQUIRE(close_to(cim(back, k), i[k]));
    }
    tensor_free(x);
    tensor_free(F);
    tensor_free(back);
    return 1;
}

int main(void) {
    printf("=== Complex Dtype Tests ===\n");
    TEST(dtype_plumbing);
    TEST(construct_extract);
    TEST(conj_abs_angle);
    TEST(complex_mul);
    TEST(complex_exp);
    TEST(complex_matmul);
    TEST(view_roundtrip);
    TEST(reductions);
    TEST(fft_roundtrip);
    return TEST_SUMMARY();
}
