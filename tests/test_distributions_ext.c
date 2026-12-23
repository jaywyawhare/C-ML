#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cml.h"
#include "core/threefry.h"
#include "nn/distributions.h"
#include "test_harness.h"
#include "test_require.h"

static float scalar(Tensor* t) {
    REQUIRE(t != NULL);
    tensor_ensure_executed(t);
    return ((const float*)tensor_data_ptr(t))[0];
}

static int approx(float got, float want, float tol) { return fabsf(got - want) <= tol; }

static Tensor* filled(int m, float v) {
    int sh[1] = {m};
    Tensor* t = tensor_zeros(sh, 1, &cpu_f32);
    float* d  = (float*)tensor_data_ptr(t);
    for (int i = 0; i < m; i++)
        d[i] = v;
    return t;
}

static void moments(Tensor* s, int m, double* mean, double* var) {
    tensor_ensure_executed(s);
    const float* v = (const float*)tensor_data_ptr(s);
    double mu      = 0;
    for (int i = 0; i < m; i++)
        mu += v[i];
    mu /= m;
    double vv = 0;
    for (int i = 0; i < m; i++) {
        double d = v[i] - mu;
        vv += d * d;
    }
    *mean = mu;
    *var  = vv / m;
}

static int test_uniform(void) {
    cml_reset_ir_context();
    float lo[1] = {0}, hi[1] = {2}, x[1] = {0.5f};
    int sh[1] = {1};
    REQUIRE(
        approx(scalar(cml_uniform_log_prob(f32_leaf(lo, sh, 1, false), f32_leaf(hi, sh, 1, false),
                                           f32_leaf(x, sh, 1, false))),
               -0.693147f, 1e-4f));
    REQUIRE(approx(scalar(cml_uniform_mean(f32_leaf(lo, sh, 1, false), f32_leaf(hi, sh, 1, false))),
                   1.0f, 1e-5f));
    REQUIRE(
        approx(scalar(cml_uniform_variance(f32_leaf(lo, sh, 1, false), f32_leaf(hi, sh, 1, false))),
               1.0f / 3.0f, 1e-5f));
    REQUIRE(
        approx(scalar(cml_uniform_entropy(f32_leaf(lo, sh, 1, false), f32_leaf(hi, sh, 1, false))),
               0.693147f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_exponential(void) {
    cml_reset_ir_context();
    float r[1] = {2}, x[1] = {1.0f};
    int sh[1] = {1};
    REQUIRE(approx(
        scalar(cml_exponential_log_prob(f32_leaf(r, sh, 1, false), f32_leaf(x, sh, 1, false))),
        -1.306853f, 1e-4f));
    REQUIRE(approx(scalar(cml_exponential_mean(f32_leaf(r, sh, 1, false))), 0.5f, 1e-5f));
    REQUIRE(approx(scalar(cml_exponential_variance(f32_leaf(r, sh, 1, false))), 0.25f, 1e-5f));
    REQUIRE(approx(scalar(cml_exponential_entropy(f32_leaf(r, sh, 1, false))), 0.306853f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_laplace(void) {
    cml_reset_ir_context();
    float m[1] = {0}, s[1] = {1}, x[1] = {1.0f};
    int sh[1] = {1};
    REQUIRE(approx(scalar(cml_laplace_log_prob(f32_leaf(m, sh, 1, false), f32_leaf(s, sh, 1, false),
                                               f32_leaf(x, sh, 1, false))),
                   -1.693147f, 1e-4f));
    REQUIRE(approx(scalar(cml_laplace_variance(f32_leaf(s, sh, 1, false))), 2.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_laplace_entropy(f32_leaf(s, sh, 1, false))), 1.693147f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_cauchy(void) {
    cml_reset_ir_context();
    float m[1] = {0}, s[1] = {1}, x[1] = {1.0f};
    int sh[1] = {1};
    REQUIRE(approx(scalar(cml_cauchy_log_prob(f32_leaf(m, sh, 1, false), f32_leaf(s, sh, 1, false),
                                              f32_leaf(x, sh, 1, false))),
                   -1.837877f, 1e-4f));
    REQUIRE(approx(scalar(cml_cauchy_entropy(f32_leaf(s, sh, 1, false))), 2.531024f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_gamma(void) {
    cml_reset_ir_context();
    float a[1] = {2}, b[1] = {1}, x[1] = {1.0f};
    int sh[1] = {1};
    REQUIRE(approx(scalar(cml_gamma_log_prob(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false),
                                             f32_leaf(x, sh, 1, false))),
                   -1.0f, 1e-4f));
    REQUIRE(approx(scalar(cml_gamma_mean(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false))),
                   2.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_gamma_variance(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false))),
                   2.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_gamma_entropy(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false))),
                   1.577216f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_beta(void) {
    cml_reset_ir_context();
    float a[1] = {2}, b[1] = {3}, x[1] = {0.5f};
    int sh[1] = {1};
    REQUIRE(approx(scalar(cml_beta_log_prob(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false),
                                            f32_leaf(x, sh, 1, false))),
                   0.405465f, 1e-4f));
    REQUIRE(approx(scalar(cml_beta_mean(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false))),
                   0.4f, 1e-5f));
    REQUIRE(approx(scalar(cml_beta_variance(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false))),
                   0.04f, 1e-5f));
    REQUIRE(approx(scalar(cml_beta_entropy(f32_leaf(a, sh, 1, false), f32_leaf(b, sh, 1, false))),
                   -0.234907f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_chi2(void) {
    cml_reset_ir_context();
    float df[1] = {4}, x[1] = {2.0f};
    int sh[1] = {1};
    REQUIRE(approx(scalar(cml_chi2_log_prob(f32_leaf(df, sh, 1, false), f32_leaf(x, sh, 1, false))),
                   -1.693147f, 1e-4f));
    REQUIRE(approx(scalar(cml_chi2_mean(f32_leaf(df, sh, 1, false))), 4.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_chi2_variance(f32_leaf(df, sh, 1, false))), 8.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_chi2_entropy(f32_leaf(df, sh, 1, false))), 2.270363f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_studentt(void) {
    cml_reset_ir_context();
    float df[1] = {3}, loc[1] = {0}, sc[1] = {1}, x[1] = {1.0f};
    int sh[1] = {1};
    REQUIRE(
        approx(scalar(cml_studentt_log_prob(f32_leaf(df, sh, 1, false), f32_leaf(loc, sh, 1, false),
                                            f32_leaf(sc, sh, 1, false), f32_leaf(x, sh, 1, false))),
               -1.576253f, 1e-4f));
    REQUIRE(approx(
        scalar(cml_studentt_variance(f32_leaf(df, sh, 1, false), f32_leaf(sc, sh, 1, false))), 3.0f,
        1e-5f));
    REQUIRE(
        approx(scalar(cml_studentt_entropy(f32_leaf(df, sh, 1, false), f32_leaf(sc, sh, 1, false))),
               1.773478f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_poisson(void) {
    cml_reset_ir_context();
    float r[1] = {3}, x[1] = {2.0f};
    int sh[1] = {1};
    REQUIRE(
        approx(scalar(cml_poisson_log_prob(f32_leaf(r, sh, 1, false), f32_leaf(x, sh, 1, false))),
               -1.495923f, 1e-4f));
    REQUIRE(approx(scalar(cml_poisson_mean(f32_leaf(r, sh, 1, false))), 3.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_poisson_variance(f32_leaf(r, sh, 1, false))), 3.0f, 1e-5f));
    cml_reset_ir_context();
    return 1;
}

static int test_geometric(void) {
    cml_reset_ir_context();
    float p[1] = {0.5f}, x[1] = {2.0f};
    int sh[1] = {1};
    REQUIRE(
        approx(scalar(cml_geometric_log_prob(f32_leaf(p, sh, 1, false), f32_leaf(x, sh, 1, false))),
               -2.079442f, 1e-4f));
    REQUIRE(approx(scalar(cml_geometric_mean(f32_leaf(p, sh, 1, false))), 1.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_geometric_variance(f32_leaf(p, sh, 1, false))), 2.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_geometric_entropy(f32_leaf(p, sh, 1, false))), 1.386294f, 1e-4f));
    cml_reset_ir_context();
    return 1;
}

static int test_binomial(void) {
    cml_reset_ir_context();
    float p[1] = {0.5f}, x[1] = {5.0f};
    int sh[1] = {1};
    REQUIRE(approx(
        scalar(cml_binomial_log_prob(10, f32_leaf(p, sh, 1, false), f32_leaf(x, sh, 1, false))),
        -1.402043f, 1e-4f));
    REQUIRE(approx(scalar(cml_binomial_mean(10, f32_leaf(p, sh, 1, false))), 5.0f, 1e-5f));
    REQUIRE(approx(scalar(cml_binomial_variance(10, f32_leaf(p, sh, 1, false))), 2.5f, 1e-5f));
    cml_reset_ir_context();
    return 1;
}

static int test_dirichlet(void) {
    cml_reset_ir_context();
    float a[3] = {1, 1, 1}, x[3] = {1.0f / 3, 1.0f / 3, 1.0f / 3};
    int sh[1] = {3};
    REQUIRE(
        approx(scalar(cml_dirichlet_log_prob(f32_leaf(a, sh, 1, false), f32_leaf(x, sh, 1, false))),
               0.693147f, 1e-4f));

    float a2[3] = {2, 3, 4}, x2[3] = {0.2f, 0.3f, 0.5f};
    REQUIRE(approx(
        scalar(cml_dirichlet_log_prob(f32_leaf(a2, sh, 1, false), f32_leaf(x2, sh, 1, false))),
        2.022871f, 1e-3f));
    REQUIRE(approx(scalar(cml_dirichlet_entropy(f32_leaf(a2, sh, 1, false))), -1.312553f, 1e-4f));

    Tensor* mean = cml_dirichlet_mean(f32_leaf(a2, sh, 1, false));
    tensor_ensure_executed(mean);
    const float* md = (const float*)tensor_data_ptr(mean);
    REQUIRE(approx(md[0], 0.222222f, 1e-5f) && approx(md[1], 0.333333f, 1e-5f) &&
            approx(md[2], 0.444444f, 1e-5f));

    Tensor* var = cml_dirichlet_variance(f32_leaf(a2, sh, 1, false));
    tensor_ensure_executed(var);
    const float* vd = (const float*)tensor_data_ptr(var);
    REQUIRE(approx(vd[0], 0.017284f, 1e-5f) && approx(vd[1], 0.022222f, 1e-5f) &&
            approx(vd[2], 0.024691f, 1e-5f));
    cml_reset_ir_context();
    return 1;
}

static int test_mvn(void) {
    cml_reset_ir_context();
    float mu[2]  = {1.0f, -1.0f};
    float cov[4] = {2.0f, 0.5f, 0.5f, 1.0f};
    float x[2]   = {0.5f, 0.0f};
    int msh[1]   = {2};
    int csh[2]   = {2, 2};
    REQUIRE(
        approx(scalar(cml_mvn_log_prob(f32_leaf(mu, msh, 1, false), f32_leaf(cov, csh, 2, false),
                                       f32_leaf(x, msh, 1, false))),
               -2.903399f, 1e-3f));
    REQUIRE(approx(scalar(cml_mvn_entropy(f32_leaf(cov, csh, 2, false))), 3.117685f, 1e-4f));
    float tiny[4] = {1e-8f, 0.0f, 0.0f, 1e-8f};
    Tensor* smp   = cml_mvn_rsample(f32_leaf(mu, msh, 1, false), f32_leaf(tiny, csh, 2, false));
    REQUIRE(smp != NULL && smp->ndim == 1 && smp->shape[0] == 2);
    tensor_ensure_executed(smp);
    const float* sd = (const float*)tensor_data_ptr(smp);
    REQUIRE(approx(sd[0], mu[0], 1e-3f) && approx(sd[1], mu[1], 1e-3f));
    tensor_free(smp);
    cml_reset_ir_context();
    return 1;
}

static int test_sampling_moments(void) {
    const int M = 40000;
    cml_reset_ir_context();
    cml_rng_set_global_seed(123);

    double mean, var;
    moments(cml_exponential_rsample(filled(M, 2.0f)), M, &mean, &var);
    REQUIRE(fabs(mean - 0.5) < 0.02 && fabs(var - 0.25) < 0.02);

    {
        Tensor* lo = filled(M, 0.0f);
        Tensor* hi = filled(M, 2.0f);
        moments(cml_uniform_rsample(lo, hi), M, &mean, &var);
        REQUIRE(fabs(mean - 1.0) < 0.02 && fabs(var - 1.0 / 3.0) < 0.02);
    }

    moments(cml_gamma_sample(filled(M, 2.0f), filled(M, 1.0f)), M, &mean, &var);
    REQUIRE(fabs(mean - 2.0) < 0.05 && fabs(var - 2.0) < 0.15);

    moments(cml_gamma_sample(filled(M, 0.5f), filled(M, 1.0f)), M, &mean, &var);
    REQUIRE(fabs(mean - 0.5) < 0.03 && fabs(var - 0.5) < 0.08);

    moments(cml_beta_sample(filled(M, 2.0f), filled(M, 3.0f)), M, &mean, &var);
    REQUIRE(fabs(mean - 0.4) < 0.01 && fabs(var - 0.04) < 0.01);

    moments(cml_poisson_sample(filled(M, 4.0f)), M, &mean, &var);
    REQUIRE(fabs(mean - 4.0) < 0.08 && fabs(var - 4.0) < 0.2);

    moments(cml_geometric_sample(filled(M, 0.3f)), M, &mean, &var);
    REQUIRE(fabs(mean - 7.0 / 3.0) < 0.1 && fabs(var - 7.0 / 0.9) < 0.6);

    moments(cml_binomial_sample(10, filled(M, 0.5f)), M, &mean, &var);
    REQUIRE(fabs(mean - 5.0) < 0.05 && fabs(var - 2.5) < 0.1);

    moments(cml_studentt_sample(filled(M, 10.0f), filled(M, 0.0f), filled(M, 1.0f)), M, &mean,
            &var);
    REQUIRE(fabs(mean - 0.0) < 0.03 && fabs(var - 1.25) < 0.15);

    cml_reset_ir_context();
    return 1;
}

static int test_dirichlet_sample_moments(void) {
    const int M = 40000;
    cml_reset_ir_context();
    cml_rng_set_global_seed(321);
    int sh[2] = {M, 3};
    Tensor* a = tensor_zeros(sh, 2, &cpu_f32);
    float* ad = (float*)tensor_data_ptr(a);
    for (int i = 0; i < M; i++) {
        ad[3 * i]     = 2.0f;
        ad[3 * i + 1] = 3.0f;
        ad[3 * i + 2] = 4.0f;
    }
    Tensor* s = cml_dirichlet_sample(a);
    tensor_ensure_executed(s);
    const float* v = (const float*)tensor_data_ptr(s);
    double col[3]  = {0, 0, 0};
    double rowsum  = 0;
    for (int i = 0; i < M; i++) {
        for (int c = 0; c < 3; c++)
            col[c] += v[3 * i + c];
        rowsum += v[3 * i] + v[3 * i + 1] + v[3 * i + 2];
    }
    for (int c = 0; c < 3; c++)
        col[c] /= M;
    float want[3] = {0.222222f, 0.333333f, 0.444444f};
    int ok        = fabs(rowsum / M - 1.0) < 1e-3;
    for (int c = 0; c < 3; c++)
        if (fabs(col[c] - want[c]) > 0.01)
            ok = 0;
    REQUIRE(ok);
    cml_reset_ir_context();
    return 1;
}

static int test_kl(void) {
    cml_reset_ir_context();
    int sh[1] = {1};

    float m1[1] = {0}, s1[1] = {1}, m2[1] = {1}, s2[1] = {2};
    REQUIRE(approx(scalar(cml_kl_divergence(
                       cml_dist_normal(f32_leaf(m1, sh, 1, false), f32_leaf(s1, sh, 1, false)),
                       cml_dist_normal(f32_leaf(m2, sh, 1, false), f32_leaf(s2, sh, 1, false)))),
                   0.443147f, 1e-4f));

    float pb[1] = {0.5f};
    REQUIRE(approx(scalar(cml_kl_divergence(cml_dist_bernoulli(f32_leaf(pb, sh, 1, false)),
                                            cml_dist_bernoulli(f32_leaf(pb, sh, 1, false)))),
                   0.0f, 1e-5f));

    float r1[1] = {2}, r2[1] = {1};
    REQUIRE(approx(scalar(cml_kl_divergence(cml_dist_exponential(f32_leaf(r1, sh, 1, false)),
                                            cml_dist_exponential(f32_leaf(r2, sh, 1, false)))),
                   0.193147f, 1e-4f));

    float ga[1] = {2}, gb[1] = {1}, ga2[1] = {3};
    REQUIRE(approx(scalar(cml_kl_divergence(
                       cml_dist_gamma(f32_leaf(ga, sh, 1, false), f32_leaf(gb, sh, 1, false)),
                       cml_dist_gamma(f32_leaf(ga2, sh, 1, false), f32_leaf(gb, sh, 1, false)))),
                   0.270363f, 1e-4f));

    float ba1[1] = {2}, bb1[1] = {3}, ba2[1] = {2}, bb2[1] = {2};
    REQUIRE(approx(scalar(cml_kl_divergence(
                       cml_dist_beta(f32_leaf(ba1, sh, 1, false), f32_leaf(bb1, sh, 1, false)),
                       cml_dist_beta(f32_leaf(ba2, sh, 1, false), f32_leaf(bb2, sh, 1, false)))),
                   0.109814f, 1e-4f));

    float lo1[1] = {0}, hi1[1] = {1}, lo2[1] = {-1}, hi2[1] = {2};
    REQUIRE(approx(scalar(cml_kl_divergence(
                       cml_dist_uniform(f32_leaf(lo1, sh, 1, false), f32_leaf(hi1, sh, 1, false)),
                       cml_dist_uniform(f32_leaf(lo2, sh, 1, false), f32_leaf(hi2, sh, 1, false)))),
                   1.098612f, 1e-4f));

    float lp[3] = {1, 2, 3}, lq[3] = {0, 0, 0};
    int csh[2] = {1, 3};
    REQUIRE(approx(scalar(cml_kl_divergence(cml_dist_categorical(f32_leaf(lp, csh, 2, false)),
                                            cml_dist_categorical(f32_leaf(lq, csh, 2, false)))),
                   0.266217f, 1e-4f));

    float da[3] = {2, 3, 4}, db[3] = {1, 1, 1};
    int dsh[1] = {3};
    REQUIRE(approx(scalar(cml_kl_divergence(cml_dist_dirichlet(f32_leaf(da, dsh, 1, false)),
                                            cml_dist_dirichlet(f32_leaf(db, dsh, 1, false)))),
                   0.619406f, 1e-4f));

    REQUIRE(cml_kl_divergence(cml_dist_bernoulli(f32_leaf(pb, sh, 1, false)),
                              cml_dist_exponential(f32_leaf(r1, sh, 1, false))) == NULL);
    cml_reset_ir_context();
    return 1;
}

int main(void) {
    printf("test_distributions_ext\n\n");
    TEST(uniform);
    TEST(exponential);
    TEST(laplace);
    TEST(cauchy);
    TEST(gamma);
    TEST(beta);
    TEST(chi2);
    TEST(studentt);
    TEST(poisson);
    TEST(geometric);
    TEST(binomial);
    TEST(dirichlet);
    TEST(mvn);
    TEST(sampling_moments);
    TEST(dirichlet_sample_moments);
    TEST(kl);
    cml_reset_ir_context();
    return TEST_SUMMARY();
}
