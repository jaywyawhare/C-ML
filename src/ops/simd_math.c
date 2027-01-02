#include "ops/simd_math.h"
#include "ops/simd_utils.h"
#include "core/cml_flags.h"
#include "backend/threadpool.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __SSE__
#include <xmmintrin.h>
#endif

/**
 * Report available SIMD capabilities; always empty since no hand-rolled SIMD remains.
 * @return (CMLSimdCaps)
 */
CMLSimdCaps cml_detect_simd_caps(void) {
    CMLSimdCaps caps = {0};
    return caps;
}

/**
 * Return the process-wide (empty) capability record.
 * @return (const CMLSimdCaps*)
 */
const CMLSimdCaps* cml_get_simd_caps(void) {
    static CMLSimdCaps caps = {0};
    return &caps;
}

/**
 * Print a one-line note that vectorization is delegated to the compiler/JIT.
 * @return (void)
 */
void cml_print_simd_caps(void) {
    printf("SIMD: portable scalar kernels (vectorized by the compiler / LLVM JIT)\n");
}

#define UNARY(name, expr)                                                                          \
    CML_SIMD_CLONES void name(const float* in, float* out, size_t n) {                             \
        if (!in || !out || n == 0)                                                                 \
            return;                                                                                \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = in[i];                                                                       \
            out[i]  = (expr);                                                                      \
        }                                                                                          \
    }

#if defined(__x86_64__) && defined(__GNUC__) && !defined(_WIN32)
#include <immintrin.h>

#define LIBM_BLOCK 256
#define LIBM_MIN 8
#define LIBM_PROBES 4096
#define LIBM_HARD 6
#define LIBM_TARGET __attribute__((target("avx2,fma")))

#define EXP_LOWEST (-0x1.9fe368p6f)
#define EXP_HIGHEST 0x1.62e42ep6f

static const uint64_t EXP2_TABLE[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540};
static const double LOG_INVC[16] = {
    0x1.661ec79f8f3bep+0, 0x1.571ed4aaf883dp+0, 0x1.49539f0f010b0p+0, 0x1.3c995b0b80385p+0,
    0x1.30d190c8864a5p+0, 0x1.25e227b0b8ea0p+0, 0x1.1bb4a4a1a343fp+0, 0x1.12358f08ae5bap+0,
    0x1.0953f419900a7p+0, 0x1.0000000000000p+0, 0x1.e608cfd9a47acp-1, 0x1.ca4b31f026aa0p-1,
    0x1.b2036576afce6p-1, 0x1.9c2d163a1aa2dp-1, 0x1.886e6037841edp-1, 0x1.767dcf5534862p-1};
static const double LOG_LOGC[16] = {-0x1.57bf7808caadep-2, -0x1.2bef0a7c06ddbp-2,
                                    -0x1.01eae7f513a67p-2, -0x1.b31d8a68224e9p-3,
                                    -0x1.6574f0ac07758p-3, -0x1.1aa2bc79c8100p-3,
                                    -0x1.a4e76ce8c0e5ep-4, -0x1.1973c5a611cccp-4,
                                    -0x1.252f438e10c1ep-5, 0x0.0p+0,
                                    0x1.aa5aa5df25984p-5,  0x1.c5e53aa362eb4p-4,
                                    0x1.526e57720db08p-3,  0x1.bc2860d224770p-3,
                                    0x1.1058bc8a07ee1p-2,  0x1.4043057b6ee09p-2};

/**
 * glibc expf over n <= LIBM_BLOCK elements in [EXP_LOWEST, EXP_HIGHEST].
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (void)
 */
LIBM_TARGET static inline void libm_exp_core(const float* restrict in, float* restrict out, int n) {
    for (int i = 0; i < n; i++) {
        double x  = in[i];
        double kd = __builtin_fma(0x1.71547652b82fep+5, x, 0x1.8p+52);
        uint64_t k;
        memcpy(&k, &kd, sizeof(k));
        kd -= 0x1.8p+52;
        double r   = __builtin_fma(0x1.71547652b82fep+5, x, -kd);
        uint64_t t = EXP2_TABLE[k & 31] + (k << 47);
        double s;
        memcpy(&s, &t, sizeof(s));
        double hi = __builtin_fma(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
        double lo = __builtin_fma(0x1.62e42ff0c52d6p-6, r, 1.0);
        out[i]    = (float)(__builtin_fma(hi, r * r, lo) * s);
    }
}

/**
 * glibc expf over n <= LIBM_BLOCK elements; false, out unusable, when any |x| >= 88 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_exp_block(const float* restrict in, float* restrict out, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++)
        bad |= !(fabsf(in[i]) < 88.0f);
    if (bad)
        return false;
    libm_exp_core(in, out, n);
    return true;
}

/**
 * libm_exp_block for inputs of any size; false, out unusable, when any is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_exp_wide_block(const float* restrict in, float* restrict out, int n) {
    float safe[LIBM_BLOCK];
    int bad = 0;
    for (int i = 0; i < n; i++)
        bad |= in[i] != in[i];
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        float raised = in[i] < EXP_LOWEST ? EXP_LOWEST : in[i];
        safe[i]      = raised > EXP_HIGHEST ? EXP_HIGHEST : raised;
    }
    libm_exp_core(safe, out, n);
    for (int i = 0; i < n; i++)
        out[i] = in[i] < EXP_LOWEST ? 0.0f : out[i];
    for (int i = 0; i < n; i++)
        out[i] = in[i] > EXP_HIGHEST ? INFINITY : out[i];
    return true;
}

/**
 * glibc logf over n <= LIBM_BLOCK elements; false, out unusable, unless all are positive normals.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_log_block(const float* restrict in, float* restrict out, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++)
        bad |= !(in[i] >= 0x1p-126f) | !(in[i] <= 0x1.fffffep+127f);
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        uint32_t ix;
        memcpy(&ix, &in[i], sizeof(ix));
        uint32_t tmp = ix - 0x3f330000u;
        uint64_t j   = (tmp >> 19) & 15;
        ix -= tmp & 0xff800000u;
        float z;
        memcpy(&z, &ix, sizeof(z));
        double r  = __builtin_fma((double)z, LOG_INVC[j], -1.0);
        double y0 = __builtin_fma((double)((int32_t)tmp >> 23), 0x1.62e42fefa39efp-1, LOG_LOGC[j]);
        double y  = __builtin_fma(0x1.5575b0be00b6ap-2, r, -0x1.ffffef20a4123p-2);
        y         = __builtin_fma(-0x1.00ea348b88334p-2, r * r, y);
        out[i]    = (float)__builtin_fma(y, r * r, y0 + r);
    }
    return true;
}

/**
 * glibc sinf or cosf over n <= LIBM_BLOCK elements; false when any |x| >= 120 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @param cosine (bool)
 * @return (bool)
 */
LIBM_TARGET static inline __attribute__((always_inline)) bool
libm_sincos_block(const float* restrict in, float* restrict out, int n, bool cosine) {
    double sin_v[LIBM_BLOCK], cos_v[LIBM_BLOCK];
    int32_t quad[LIBM_BLOCK];
    int bad = 0;
    for (int i = 0; i < n; i++)
        bad |= !(fabsf(in[i]) < 120.0f);
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        double x  = in[i];
        int32_t q = ((int32_t)(x * 0x1.45f306dc9c883p+23) + 0x800000) >> 24;
        x         = __builtin_fma(-(double)q, 0x1.921fb54442d18p+0, x);
        double x2 = x * x, x3 = x * x2, x4 = x2 * x2;
        double c0 = __builtin_fma(x2, -0x1.ffffffd0c621cp-2, 1.0);
        double c1 = __builtin_fma(x4, 0x1.55553e1068f19p-5, c0);
        double c2 = __builtin_fma(0x1.99343027bf8c3p-16, x2, -0x1.6c087e89a359dp-10);
        double s1 = __builtin_fma(x3, -0x1.555545995a603p-3, x);
        double s2 = __builtin_fma(-0x1.994eb3774cf24p-13, x2, 0x1.1107605230bc4p-7);
        quad[i]   = q + cosine;
        cos_v[i]  = __builtin_fma(c2, x4 * x2, c1);
        sin_v[i]  = __builtin_fma(s2, x3 * x2, s1);
    }
    for (int i = 0; i < n; i++) {
        double v = (quad[i] & 1) ? cos_v[i] : sin_v[i];
        uint64_t bits;
        uint32_t ix;
        memcpy(&bits, &v, sizeof(bits));
        memcpy(&ix, &in[i], sizeof(ix));
        bits ^= (uint64_t)(quad[i] & 2) << 62;
        bits |= (uint64_t)(!cosine && ix == 0x80000000u) << 63;
        memcpy(&v, &bits, sizeof(v));
        out[i] = (float)v;
    }
    return true;
}

/**
 * glibc sinf over n <= LIBM_BLOCK elements; false, out unusable, when any |x| >= 120 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_sin_block(const float* restrict in, float* restrict out, int n) {
    return libm_sincos_block(in, out, n, false);
}

/**
 * glibc cosf over n <= LIBM_BLOCK elements; false, out unusable, when any |x| >= 120 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_cos_block(const float* restrict in, float* restrict out, int n) {
    return libm_sincos_block(in, out, n, true);
}

/**
 * Correctly rounded tanhf, as in glibc, over n <= LIBM_BLOCK elements; false unless all |x| < 9.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_tanh_block(const float* restrict in, float* restrict out, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++)
        bad |= !(fabsf(in[i]) < 9.0f);
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        double x = in[i], z = x * x, z2 = z * z, z4 = z2 * z2;
        double n0 = __builtin_fma(z2, __builtin_fma(z, 0x1.4101377abb729p-14, 0x1.694aa09ae9e5ep-8),
                                  __builtin_fma(z, 0x1.30877b8b72d33p-3, 1.0));
        double n1 =
            __builtin_fma(z2, __builtin_fma(z, 0x1.b06be534182dep-54, 0x1.d62e5abe6ae8ap-41),
                          __builtin_fma(z, 0x1.2533756e546f7p-30, 0x1.e0392b1db0018p-22));
        double d0 = __builtin_fma(z2, __builtin_fma(z, 0x1.7cbdaca0e9fccp-11, 0x1.0d27ed6c95a69p-5),
                                  __builtin_fma(z, 0x1.ed99131b0ebeap-2, 1.0));
        double d1 =
            __builtin_fma(z2, __builtin_fma(z, 0x1.ca8230677aa01p-47, 0x1.35a8b6e2cd94cp-35),
                          __builtin_fma(z, 0x1.a6f707c5c71abp-26, 0x1.b4e60b892578ep-18));
        out[i] = (float)(x * __builtin_fma(z4, n1, n0) / __builtin_fma(z4, d1, d0));
    }
    return true;
}

static const double ERF_RATIO[22] = {
    0x1.20dd750429b7bp+0,  0x1.9d692dbdfdeadp-3,  0x1.f7628182ec32ap-5,   0x1.7012fe4f562f9p-8,
    0x1.66959d976170dp-11, 0x1.3ac6758409e63p-15, 0x1.38955e531e64cp-19,  0x1.32e0729c338afp-24,
    0x1.1e75a1753aefep-29, 0x1.e12b70c66e535p-37, -0x1.b57545d47a716p-49, 0x1.0000000000000p+0,
    0x1.0642b84521c91p-1,  0x1.0068bc2294029p-3,  0x1.3c2b0fdfb17ddp-6,   0x1.11451084acd24p-9,
    0x1.5b3ce8f3f4db9p-13, 0x1.494ef7ef80d10p-17, 0x1.cbb193539919bp-22,  0x1.bcbefcd1e6ecep-27,
    0x1.f1ef6b8042a87p-33, 0x1.606e5aeec7f21p-42};
static const double ATAN_RATIO[12] = {
    0x1.fffffffffff54p-1, 0x1.037ee0d8a93d9p+1,  0x1.6053cb61710dep+0, 0x1.6f582a353b29cp-2,
    0x1.ebbef50ba2c10p-6, 0x1.73f686af459eep-12, 0x1.0000000000000p+0, 0x1.2e298b8351553p+1,
    0x1.f6919fdbf8f78p+0, 0x1.5e21912b85210p-1,  0x1.7699fb4e174fbp-4, 0x1.9b1c4de6e5483p-9};

/**
 * Ratio of two polynomials, given lowest power first.
 * @param c (const double*) - n numerator then n denominator coefficients
 * @param n (int)
 * @param z (double)
 * @return (double)
 */
LIBM_TARGET static inline __attribute__((always_inline)) double poly_ratio(const double* c, int n,
                                                                           double z) {
    double num = c[n - 1], den = c[2 * n - 1];
    for (int d = n - 2; d >= 0; d--) {
        num = __builtin_fma(num, z, c[d]);
        den = __builtin_fma(den, z, c[n + d]);
    }
    return num / den;
}

/**
 * Round y * sign(x) to float where y, within a relative 2^-44, still decides the rounding.
 * @param y (double)
 * @param x (float)
 * @param bad (int*) - set when it does not
 * @return (float)
 */
LIBM_TARGET static inline __attribute__((always_inline)) float round_sure(double y, float x,
                                                                          int* bad) {
    float lo = (float)(y * (1.0 - 0x1p-44)), hi = (float)(y * (1.0 + 0x1p-44));
    *bad |= lo != hi;
    return __builtin_copysignf(lo, x);
}

/**
 * Correctly rounded erff, as in glibc, over n <= LIBM_BLOCK elements; false when unsure of any.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_erf_block(const float* restrict in, float* restrict out, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++) {
        double a = fabsf(in[i]), x = a < 3.94 ? a : 3.94;
        out[i] = round_sure(x * poly_ratio(ERF_RATIO, 11, x * x), in[i], &bad);
        bad |= in[i] != in[i];
    }
    return !bad;
}

/**
 * Correctly rounded atanf, as in glibc, over n <= LIBM_BLOCK elements; false when unsure of any.
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_atan_block(const float* restrict in, float* restrict out, int n) {
    float lo[LIBM_BLOCK], hi[LIBM_BLOCK];
    int bad = 0;
    for (int i = 0; i < n; i++) {
        int32_t a, one = 0x3f800000;
        memcpy(&a, &in[i], sizeof(a));
        a &= INT32_MAX;
        int32_t small = a < one ? a : one, large = a > one ? a : one;
        memcpy(&lo[i], &small, sizeof(small));
        memcpy(&hi[i], &large, sizeof(large));
    }
    for (int i = 0; i < n; i++) {
        double x = (double)lo[i] / hi[i], y = x * poly_ratio(ATAN_RATIO, 6, x * x);
        y      = fabs((hi[i] > 1.0f ? 0x1.921fb54442d18p+0 : 0.0) - y);
        out[i] = round_sure(y, in[i], &bad);
        bad |= in[i] != in[i];
    }
    return !bad;
}

static const double POW_LOGC[16] = {-0x1.efec65b963019p-2, -0x1.b0b6832d4fca4p-2,
                                    -0x1.7418b0a1fb77bp-2, -0x1.39de91a6dcf7bp-2,
                                    -0x1.01d9bf3f2b631p-2, -0x1.97c1d1b3b7af0p-3,
                                    -0x1.2f9e393af3c9fp-3, -0x1.960cbbf788d5cp-4,
                                    -0x1.a6f9db6475fcep-5, 0x0.0p+0,
                                    0x1.338ca9f24f53dp-4,  0x1.476a9543891bap-3,
                                    0x1.e840b4ac4e4d2p-3,  0x1.40645f0c6651cp-2,
                                    0x1.88e9c2c1b9ff8p-2,  0x1.ce0a44eb17bccp-2};

/**
 * glibc powf over n <= LIBM_BLOCK elements; false, out unusable, on special cases.
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
LIBM_TARGET static bool libm_pow_block(const float* restrict a, const float* restrict b,
                                       float* restrict out, int n) {
    double xy[LIBM_BLOCK];
    uint32_t sign[LIBM_BLOCK];
    int bad = 0;
    for (int i = 0; i < n; i++) {
        float x = fabsf(a[i]);
        bad |= !(x >= 0x1p-126f) | !(x <= 0x1.fffffep+127f) | !(fabsf(b[i]) < 0x1p+20f);
    }
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        uint32_t neg  = a[i] < 0.0f;
        int32_t whole = (int32_t)b[i];
        bad |= (int)neg & ((float)whole != b[i]);
        sign[i] = (neg & (uint32_t)whole) << 31;
    }
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        float x = fabsf(a[i]);
        uint32_t ix;
        memcpy(&ix, &x, sizeof(ix));
        uint32_t tmp = ix - 0x3f330000u;
        uint64_t j   = (tmp >> 19) & 15;
        ix -= tmp & 0xff800000u;
        float z;
        memcpy(&z, &ix, sizeof(z));
        double r  = __builtin_fma((double)z, LOG_INVC[j], -1.0);
        double y0 = POW_LOGC[j] + (double)((int32_t)tmp >> 23);
        double r2 = r * r;
        double y  = __builtin_fma(0x1.27616c9496e0bp-2, r, -0x1.71969a075c67ap-2);
        double p  = __builtin_fma(0x1.ec70a6ca7baddp-2, r, -0x1.7154748bef6c8p-1);
        double q  = __builtin_fma(0x1.71547652ab82bp+0, r, y0);
        q         = __builtin_fma(p, r2, q);
        xy[i]     = (double)b[i] * __builtin_fma(y, r2 * r2, q);
    }
    for (int i = 0; i < n; i++)
        bad |= !(fabs(xy[i]) < 126.0);
    if (bad)
        return false;
    for (int i = 0; i < n; i++) {
        double kd = xy[i] + 0x1.8p+47;
        uint64_t k;
        memcpy(&k, &kd, sizeof(k));
        double r   = xy[i] - (kd - 0x1.8p+47);
        uint64_t t = EXP2_TABLE[k & 31] + (k << 47);
        double s;
        memcpy(&s, &t, sizeof(s));
        double hi = __builtin_fma(0x1.c6af84b912394p-5, r, 0x1.ebfce50fac4f3p-3);
        double lo = __builtin_fma(0x1.62e42ff0c52d6p-1, r, 1.0);
        float v   = (float)(__builtin_fma(hi, r * r, lo) * s);
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        bits |= sign[i];
        memcpy(&out[i], &bits, sizeof(bits));
    }
    return true;
}

/**
 * powf with one common exponent: the double power where all within 2^-32 round alike, else powf.
 * @param a (const float*)
 * @param e (float)
 * @param out (float*) - must not overlap a
 * @param n (int)
 * @return (bool) false, out unusable, unless |e| is 2, 3, 4 or 0.5 or e is -1
 */
LIBM_TARGET static bool libm_pow_const_block(const float* restrict a, float e, float* restrict out,
                                             int n) {
    double y[LIBM_BLOCK];
    float m = fabsf(e);
    if (m == 2.0f)
        for (int i = 0; i < n; i++)
            y[i] = (double)a[i] * a[i];
    else if (m == 3.0f)
        for (int i = 0; i < n; i++)
            y[i] = (double)a[i] * a[i] * a[i];
    else if (m == 4.0f)
        for (int i = 0; i < n; i++)
            y[i] = ((double)a[i] * a[i]) * ((double)a[i] * a[i]);
    else if (m == 0.5f)
        for (int i = 0; i < n; i += 4) {
            float x[4] = {0};
            memcpy(x, a + i, (size_t)(n - i < 4 ? n - i : 4) * sizeof(float));
            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(x));
            __m256d r = _mm256_sqrt_pd(v), none = _mm256_set1_pd(NAN);
            __m256d above = _mm256_cmp_pd(v, _mm256_setzero_pd(), _CMP_GT_OQ);
            _mm256_storeu_pd(y + i, _mm256_blendv_pd(none, r, above));
        }
    else if (e == -1.0f)
        for (int i = 0; i < n; i++)
            y[i] = a[i];
    else
        return false;
    if (e < 0.0f)
        for (int i = 0; i < n; i++)
            y[i] = 1.0 / y[i];
    for (int at = 0; at < n; at += 32) {
        int unsure = 0, end = at + 32 < n ? at + 32 : n;
        for (int i = at; i < end; i++) {
            float hi = (float)(y[i] * (1.0 + 0x1p-32));
            out[i]   = (float)(y[i] * (1.0 - 0x1p-32));
            unsure |= out[i] != hi;
        }
        for (int i = at; unsure && i < end; i++)
            if (out[i] != (float)(y[i] * (1.0 + 0x1p-32)))
                out[i] = powf(a[i], e);
    }
    return true;
}

typedef struct {
    bool (*block)(const float* restrict, float* restrict, int);
    float (*scalar)(float);
    float lo, hi;
    float hard[LIBM_HARD];
    bool (*wide)(const float*, float*, int);
    atomic_int state;
} LibmKernel;

static LibmKernel LIBM_EXP = {
    libm_exp_block,
    expf,
    -110.0f,
    95.0f,
    {0x1.04845ep+5f, -0x1.f8cbb2p+5f, EXP_LOWEST, EXP_HIGHEST, INFINITY, -INFINITY},
    libm_exp_wide_block,
    0};
static LibmKernel LIBM_LOG = {
    libm_log_block,
    logf,
    1e-3f,
    1e3f,
    {1.0f, 0x1p-126f, 0x1.fffffep+127f, 0x1.fffffep-1f, 0x1.000002p+0f, 2.0f},
    NULL,
    0};
static LibmKernel LIBM_SIN = {
    libm_sin_block,
    sinf,
    -119.9f,
    119.9f,
    {0x1.ab6152p+5f, 0x1.46b80ep+6f, 0x1.46ba88p+6f, 0x1.52e6cp+6f, 0x1.9eb0a8p+6f, 0x1.d0f4aap+6f},
    NULL,
    0};
static LibmKernel LIBM_COS = {
    libm_cos_block,
    cosf,
    -119.9f,
    119.9f,
    {0x1.921fb6p+0f, -0x1.921fb6p+0f, 0x1.2d97c8p+2f, -0.0f, 0x1p-13f, 0x1.d0f4aap+6f},
    NULL,
    0};
static LibmKernel LIBM_TANH = {
    libm_tanh_block, tanhf, -8.9f, 8.9f, {-0.0f, 0x1p-12f, 0x1p-149f}, NULL, 0};
static LibmKernel LIBM_ERF = {
    libm_erf_block, erff, -4.1f, 4.1f, {-0.0f, 0x1p-12f, 0x1p-149f, -0x1p-30f, 3.9f, INFINITY},
    NULL,           0};
static LibmKernel LIBM_ATAN = {libm_atan_block,
                               atanf,
                               -7.9f,
                               7.9f,
                               {-0.0f, 0x1p-12f, 0x1p-149f, 1.0f, 1e9f, INFINITY},
                               NULL,
                               0};

/**
 * Run the fastest block kernel that covers the inputs; false, out unusable, when none does.
 * @param k (const LibmKernel*)
 * @param in (const float*)
 * @param out (float*)
 * @param n (int)
 * @return (bool)
 */
static inline bool libm_block(const LibmKernel* k, const float* in, float* out, int n) {
    return k->block(in, out, n) || (k->wide && k->wide(in, out, n));
}

/**
 * Whether the block kernel reproduces the running libm: probed once on a sweep and hard inputs.
 * @param k (LibmKernel*)
 * @return (bool)
 */
static bool libm_kernel_usable(LibmKernel* k) {
    int state = atomic_load_explicit(&k->state, memory_order_relaxed);
    if (state)
        return state > 0;
    bool ok = cpu_has_fma();
    for (int p = 0; ok && p < LIBM_PROBES; p += LIBM_BLOCK) {
        float in[LIBM_BLOCK], out[LIBM_BLOCK];
        for (int i = 0; i < LIBM_BLOCK; i++)
            in[i] = i < LIBM_HARD ? k->hard[i]
                                  : k->lo + (k->hi - k->lo) * ((float)(p + i) / (float)LIBM_PROBES);
        ok = libm_block(k, in, out, LIBM_BLOCK);
        for (int i = 0; ok && i < LIBM_BLOCK; i++) {
            float want = k->scalar(in[i]);
            ok         = memcmp(&want, &out[i], sizeof(want)) == 0;
        }
    }
    atomic_store_explicit(&k->state, ok ? 1 : -1, memory_order_relaxed);
    return ok;
}

/**
 * Apply a libm function elementwise, a block at a time where the vector kernel covers the block.
 * @param k (LibmKernel*)
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
static void libm_map(LibmKernel* k, const float* in, float* out, size_t n) {
    size_t i = 0;
    if (n >= LIBM_MIN && libm_kernel_usable(k))
        for (float tmp[LIBM_BLOCK]; i < n;) {
            int m = n - i < LIBM_BLOCK ? (int)(n - i) : LIBM_BLOCK;
            if (!libm_block(k, in + i, tmp, m))
                for (int j = 0; j < m; j++)
                    tmp[j] = k->scalar(in[i + j]);
            memcpy(out + i, tmp, (size_t)m * sizeof(float));
            i += (size_t)m;
        }
    for (; i < n; i++)
        out[i] = k->scalar(in[i]);
}

/**
 * Whether libm_pow_block reproduces the running powf: probed once over bases and exponents.
 * @return (bool)
 */
static bool libm_pow_usable(void) {
    static const float exponents[8] = {3.0f, 2.0f, -1.0f, 0.5f, 2.5f, -3.0f, 5.0f, 0x1.4cccccp+1f};
    static atomic_int probed;
    int state = atomic_load_explicit(&probed, memory_order_relaxed);
    if (state)
        return state > 0;
    bool ok = cpu_has_fma();
    for (int p = 0; ok && p < LIBM_PROBES; p += LIBM_BLOCK) {
        float a[LIBM_BLOCK], b[LIBM_BLOCK], out[LIBM_BLOCK];
        for (int i = 0; i < LIBM_BLOCK; i++) {
            b[i]    = exponents[i & 7];
            float x = 1e-3f + 9.7f * ((float)(p + i) / (float)LIBM_PROBES);
            a[i]    = (i & 8) && b[i] == (float)(int)b[i] ? -x : x;
        }
        ok = libm_pow_block(a, b, out, LIBM_BLOCK);
        for (int i = 0; ok && i < LIBM_BLOCK; i++) {
            float want = powf(a[i], b[i]);
            ok         = memcmp(&want, &out[i], sizeof(want)) == 0;
        }
    }
    atomic_store_explicit(&probed, ok ? 1 : -1, memory_order_relaxed);
    return ok;
}
#else
typedef struct {
    float (*scalar)(float);
} LibmKernel;

static LibmKernel LIBM_EXP = {expf}, LIBM_LOG = {logf}, LIBM_SIN = {sinf}, LIBM_COS = {cosf},
                  LIBM_TANH = {tanhf}, LIBM_ERF = {erff}, LIBM_ATAN = {atanf};

/**
 * Apply a libm function elementwise.
 * @param k (LibmKernel*)
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
static void libm_map(LibmKernel* k, const float* in, float* out, size_t n) {
    for (size_t i = 0; i < n; i++)
        out[i] = k->scalar(in[i]);
}
#endif

#define UNARY_LIBM(name, kernel)                                                                   \
    void name(const float* in, float* out, size_t n) {                                             \
        if (in && out)                                                                             \
            libm_map(&kernel, in, out, n);                                                         \
    }

UNARY_LIBM(simd_libm_exp_f32, LIBM_EXP)
UNARY_LIBM(simd_log_f32, LIBM_LOG)
UNARY_LIBM(simd_sin_f32, LIBM_SIN)
UNARY_LIBM(simd_cos_f32, LIBM_COS)
UNARY_LIBM(simd_tanh_f32, LIBM_TANH)
UNARY_LIBM(simd_erf_f32, LIBM_ERF)
UNARY_LIBM(simd_atan_f32, LIBM_ATAN)

#undef UNARY_LIBM

/**
 * Schraudolph-style approximate exp (about 1e-3 relative error), used when TRANSCENDENTAL >= 2.
 * @param x (float)
 * @return (float)
 */
static inline float fast_expf(float x) {
    if (x > 88.0f)
        x = 88.0f;
    if (x < -87.0f)
        x = -87.0f;
    union {
        uint32_t i;
        float f;
    } v;
    v.i = (uint32_t)(12102203.0f * x + 1064866805.0f);
    return v.f;
}

/**
 * Element-wise expf; switches to the polynomial fast_expf when CML_FLAG_TRANSCENDENTAL >= 2.
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
CML_SIMD_CLONES void simd_exp_f32(const float* in, float* out, size_t n) {
    if (!in || !out || n == 0)
        return;
    if (cml_flag(CML_FLAG_TRANSCENDENTAL) < 2) {
        simd_libm_exp_f32(in, out, n);
        return;
    }
    for (size_t i = 0; i < n; i++)
        out[i] = fast_expf(in[i]);
}

UNARY(simd_rsqrt_f32, 1.0f / sqrtf(x))
UNARY(simd_recip_f32, 1.0f / x)
UNARY(simd_abs_f32, fabsf(x))
UNARY(simd_tan_f32, tanf(x))
UNARY(simd_neg_f32, -x)

#undef UNARY

/**
 * Element-wise 1 / (1 + expf(-x)).
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
CML_SIMD_CLONES void simd_sigmoid_f32(const float* in, float* out, size_t n) {
    if (!in || !out)
        return;
    float tmp[1024];
    for (size_t i = 0; i < n; i += 1024) {
        size_t m = n - i < 1024 ? n - i : 1024;
        simd_neg_f32(in + i, tmp, m);
        simd_libm_exp_f32(tmp, tmp, m);
        for (size_t j = 0; j < m; j++)
            out[i + j] = 1.0f / (1.0f + tmp[j]);
    }
}

/**
 * Element-wise square root.
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_sqrt_f32(const float* in, float* out, size_t n) {
    if (!in || !out)
        return;
    size_t i = 0;
#ifdef __SSE__
    for (; i + 4 <= n; i += 4)
        _mm_storeu_ps(out + i, _mm_sqrt_ps(_mm_loadu_ps(in + i)));
#endif
    for (; i < n; i++)
        out[i] = sqrtf(in[i]);
}

/**
 * NaN-propagating maximum, choosing by bit mask so that loops vectorize.
 * @param x (float)
 * @param y (float)
 * @return (float)
 */
static inline float max_nan_f32(float x, float y) {
    float sum = x + y, max = x > y ? x : y;
    uint32_t nan = -(uint32_t)((x != x) | (y != y)), sum_bits, max_bits;
    memcpy(&sum_bits, &sum, sizeof(sum));
    memcpy(&max_bits, &max, sizeof(max));
    max_bits = (sum_bits & nan) | (max_bits & ~nan);
    memcpy(&max, &max_bits, sizeof(max));
    return max;
}

#define BINARY(name, expr)                                                                         \
    CML_SIMD_CLONES void name(const float* a, const float* b, float* out, size_t n) {              \
        if (!a || !b || !out || n == 0)                                                            \
            return;                                                                                \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = a[i], y = b[i];                                                              \
            out[i] = (expr);                                                                       \
        }                                                                                          \
    }

BINARY(simd_cmplt_f32, (x < y) ? 1.0f : 0.0f)
BINARY(simd_cmpgt_f32, (x > y) ? 1.0f : 0.0f)
BINARY(simd_min_f32, ((x != x) || (y != y)) ? (x + y) : ((x < y) ? x : y))
BINARY(simd_max_f32, max_nan_f32(x, y))
BINARY(simd_add_f32, x + y)
BINARY(simd_sub_f32, x - y)
BINARY(simd_mul_f32, x* y)
BINARY(simd_div_f32, x / y)

#undef BINARY

/**
 * Element-wise powf, a block at a time where the vector kernel covers the block.
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_pow_f32(const float* a, const float* b, float* out, size_t n) {
    if (!a || !b || !out)
        return;
    size_t i = 0;
#ifdef LIBM_BLOCK
    if (n >= LIBM_MIN && libm_pow_usable())
        for (float tmp[LIBM_BLOCK]; i < n;) {
            int m     = n - i < LIBM_BLOCK ? (int)(n - i) : LIBM_BLOCK;
            bool same = memcmp(b + i, b + i + 1, (size_t)(m - 1) * sizeof(float)) == 0;
            if (!(same && libm_pow_const_block(a + i, b[i], tmp, m)) &&
                !libm_pow_block(a + i, b + i, tmp, m))
                for (int j = 0; j < m; j++)
                    tmp[j] = powf(a[i + j], b[i + j]);
            memcpy(out + i, tmp, (size_t)m * sizeof(float));
            i += (size_t)m;
        }
#endif
    for (; i < n; i++)
        out[i] = powf(a[i], b[i]);
}

/**
 * out[i] = cond[i] != 0 ? a[i] : b[i]
 * @param cond (const float*)
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
CML_SIMD_CLONES void simd_where_f32(const float* cond, const float* a, const float* b, float* out,
                                    size_t n) {
    if (!cond || !a || !b || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++) {
        float x = a[i], y = b[i];
        out[i] = cond[i] != 0.0f ? x : y;
    }
}

#ifdef LIBM_TARGET
/**
 * AVX2 body of simd_exp_sum_f32.
 * @param in (const float*)
 * @param rows (size_t)
 * @param stride (size_t)
 * @param w (size_t)
 * @param top (const double*)
 * @param sum (double*)
 * @return (void)
 */
LIBM_TARGET static void exp_sum_avx2(const float* restrict in, size_t rows, size_t stride, size_t w,
                                     const double* restrict top, double* restrict sum) {
    for (size_t r = 0; r < rows; r++, in += stride)
        for (size_t c = 0; c < w; c++) {
            double x  = (double)in[c] - top[c];
            x         = x < -700.0 ? -700.0 : x;
            double kd = __builtin_fma(0x1.71547652b82fep+5, x, 0x1.8p+52);
            uint64_t k;
            memcpy(&k, &kd, sizeof(k));
            kd -= 0x1.8p+52;
            double z = __builtin_fma(-0x1.62e42fefa39efp-6, kd, x), z2 = z * z;
            z          = __builtin_fma(-0x1.abc9e3b39803fp-61, kd, z);
            uint64_t t = EXP2_TABLE[k & 31] + (k << 47);
            double s;
            memcpy(&s, &t, sizeof(s));
            double hi = __builtin_fma(__builtin_fma(z, 1.0 / 720, 1.0 / 120), z, 1.0 / 24);
            double lo = __builtin_fma(z, 1.0 / 6, 0.5);
            sum[c] += __builtin_fma(__builtin_fma(__builtin_fma(hi, z2, lo), z2, z), s, s);
        }
}

/**
 * Transpose an 8 x 8 tile.
 * @param in (const float*)
 * @param is (size_t) - elements between input rows
 * @param out (float*)
 * @param os (size_t) - elements between output rows
 * @return (void)
 */
LIBM_TARGET static void transpose_tile_avx2(const float* in, size_t is, float* out, size_t os) {
    __m256 q[8], p[8];
    for (int k = 0; k < 4; k++) {
        const float *lo = in + (size_t)k * is, *hi = lo + 4 * is;
        q[k] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(lo)), _mm_loadu_ps(hi), 1);
        q[k + 4] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(lo + 4)),
                                        _mm_loadu_ps(hi + 4), 1);
    }
    for (int k = 0; k < 8; k += 4) {
        __m256 a = _mm256_unpacklo_ps(q[k], q[k + 1]), b = _mm256_unpackhi_ps(q[k], q[k + 1]);
        __m256 c = _mm256_unpacklo_ps(q[k + 2], q[k + 3]);
        __m256 d = _mm256_unpackhi_ps(q[k + 2], q[k + 3]);
        p[k]     = _mm256_shuffle_ps(a, c, 0x44);
        p[k + 1] = _mm256_shuffle_ps(a, c, 0xee);
        p[k + 2] = _mm256_shuffle_ps(b, d, 0x44);
        p[k + 3] = _mm256_shuffle_ps(b, d, 0xee);
    }
    for (size_t k = 0; k < 8; k++)
        _mm256_storeu_ps(out + k * os, p[k]);
}
#endif

/**
 * sum[c] += exp(in[r * stride + c] - top[c]) over all rows, each term to within 2^-50.
 * @param in (const float*)
 * @param rows (size_t)
 * @param stride (size_t)
 * @param w (size_t)
 * @param top (const double*) - at least the maximum of each column
 * @param sum (double*)
 * @return (bool) false, sum untouched, when the CPU has no vector kernel
 */
bool simd_exp_sum_f32(const float* in, size_t rows, size_t stride, size_t w, const double* top,
                      double* sum) {
#ifdef LIBM_TARGET
    if (cpu_has_fma()) {
        exp_sum_avx2(in, rows, stride, w, top, sum);
        return true;
    }
#endif
    return false;
}

/**
 * out[c * os + r] = in[r * is + c] over a block of a larger matrix.
 * @param in (const float*)
 * @param is (size_t)
 * @param out (float*)
 * @param os (size_t)
 * @param rows (size_t) - input rows
 * @param cols (size_t) - input columns
 * @return (void)
 */
void simd_transpose_block_f32(const float* in, size_t is, float* out, size_t os, size_t rows,
                              size_t cols) {
#ifdef LIBM_TARGET
    bool tiles = cpu_has_fma();
#endif
    for (size_t c0 = 0; c0 < cols; c0 += 8)
        for (size_t r0 = 0; r0 < rows; r0 += 8) {
            const float* tile = in + r0 * is + c0;
            float* to         = out + c0 * os + r0;
            size_t nr = rows - r0 < 8 ? rows - r0 : 8, nc = cols - c0 < 8 ? cols - c0 : 8;
#ifdef LIBM_TARGET
            if (tiles && nr == 8 && nc == 8) {
                transpose_tile_avx2(tile, is, to, os);
                continue;
            }
#endif
            for (size_t c = 0; c < nc; c++)
                for (size_t r = 0; r < nr; r++)
                    to[c * os + r] = tile[r * is + c];
        }
}

typedef struct {
    const float* in;
    float* out;
    size_t rows, cols;
} TransposeJob;

/**
 * Transpose input columns [start, end) of a matrix, counted in blocks of 8.
 * @param data (void*) - TransposeJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void transpose_task(void* data, size_t start, size_t end) {
    const TransposeJob* j = data;
    size_t c0 = start * 8, c1 = end * 8 < j->cols ? end * 8 : j->cols;
    simd_transpose_block_f32(j->in + c0, j->cols, j->out + c0 * j->rows, j->rows, j->rows, c1 - c0);
}

/**
 * Transpose a row-major [rows, cols] matrix.
 * @param in (const float*)
 * @param out (float*)
 * @param rows (int)
 * @param cols (int)
 * @return (void)
 */
void simd_transpose_f32(const float* in, float* out, int rows, int cols) {
    if (!in || !out || rows <= 0 || cols <= 0)
        return;
    TransposeJob job = {in, out, (size_t)rows, (size_t)cols};
    cpu_parallel(transpose_task, &job, (job.cols + 7) / 8, job.rows * job.cols);
}

#define PANEL_ROWS 6

/**
 * Portable panel kernel: c[r][l] += sum over k of a[r * rs + k * cs] * b[k][l].
 * @param a (const float*)
 * @param rs (size_t)
 * @param cs (size_t)
 * @param b (const float*) - [depth, SIMD_PANEL]
 * @param c (float*) - rows of SIMD_PANEL
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @return (void)
 */
static void panel_kernel(const float* a, size_t rs, size_t cs, const float* b, float* c, size_t ldc,
                         size_t rows, size_t depth) {
    for (size_t r = 0; r < rows; r++) {
        float acc[SIMD_PANEL] = {0};
        for (size_t k = 0; k < depth; k++)
            for (int l = 0; l < SIMD_PANEL; l++)
                acc[l] += a[r * rs + k * cs] * b[k * SIMD_PANEL + l];
        for (int l = 0; l < SIMD_PANEL; l++)
            c[r * ldc + l] += acc[l];
    }
}

#ifdef LIBM_TARGET
/**
 * AVX2 body of panel_kernel, specialised by the compiler for each constant row count.
 * @param a (const float*)
 * @param rs (size_t)
 * @param cs (size_t)
 * @param b (const float*)
 * @param c (float*)
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @return (void)
 */
LIBM_TARGET static inline __attribute__((always_inline)) void
panel_rows_avx2(const float* a, size_t rs, size_t cs, const float* b, float* c, size_t ldc,
                size_t rows, size_t depth) {
    __m256 l0 = _mm256_setzero_ps(), l1 = l0, l2 = l0, l3 = l0, l4 = l0, l5 = l0;
    __m256 h0 = l0, h1 = l0, h2 = l0, h3 = l0, h4 = l0, h5 = l0;
#define PANEL_ROW(r)                                                                               \
    if (rows > r) {                                                                                \
        __m256 v = _mm256_broadcast_ss(a + r * rs);                                                \
        l##r     = _mm256_fmadd_ps(v, lo, l##r);                                                   \
        h##r     = _mm256_fmadd_ps(v, hi, h##r);                                                   \
    }
#define PANEL_STORE(r)                                                                             \
    if (rows > r) {                                                                                \
        float* row = c + r * ldc;                                                                  \
        _mm256_storeu_ps(row, _mm256_add_ps(_mm256_loadu_ps(row), l##r));                          \
        _mm256_storeu_ps(row + 8, _mm256_add_ps(_mm256_loadu_ps(row + 8), h##r));                  \
    }
    for (size_t k = 0; k < depth; k++, a += cs, b += SIMD_PANEL) {
        __m256 lo = _mm256_loadu_ps(b), hi = _mm256_loadu_ps(b + 8);
        PANEL_ROW(0) PANEL_ROW(1) PANEL_ROW(2) PANEL_ROW(3) PANEL_ROW(4) PANEL_ROW(5)
    }
    PANEL_STORE(0) PANEL_STORE(1) PANEL_STORE(2) PANEL_STORE(3) PANEL_STORE(4) PANEL_STORE(5)
#undef PANEL_ROW
#undef PANEL_STORE
}

/**
 * AVX2 panel_kernel.
 * @param a (const float*)
 * @param rs (size_t)
 * @param cs (size_t)
 * @param b (const float*)
 * @param c (float*)
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @return (void)
 */
LIBM_TARGET static void panel_kernel_avx2(const float* a, size_t rs, size_t cs, const float* b,
                                          float* c, size_t ldc, size_t rows, size_t depth) {
#define PANEL_CASE(n)                                                                              \
    case n:                                                                                        \
        panel_rows_avx2(a, rs, cs, b, c, ldc, n, depth);                                           \
        break;
    switch (rows) {
        PANEL_CASE(6) PANEL_CASE(5) PANEL_CASE(4) PANEL_CASE(3) PANEL_CASE(2) PANEL_CASE(1)
    }
#undef PANEL_CASE
}
#endif

/**
 * Add A * B to the first `cols` columns of each row of C, for one packed panel B.
 * @param a (const float*) - element (r, k) at a[r * rs + k * cs]
 * @param rs (size_t)
 * @param cs (size_t)
 * @param b (const float*) - [depth, SIMD_PANEL]
 * @param c (float*)
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @param cols (size_t) - at most SIMD_PANEL
 * @return (void)
 */
void simd_panel_gemm_f32(const float* a, size_t rs, size_t cs, const float* b, float* c, size_t ldc,
                         size_t rows, size_t depth, size_t cols) {
    void (*kernel)(const float*, size_t, size_t, const float*, float*, size_t, size_t, size_t) =
        panel_kernel;
#ifdef LIBM_TARGET
    if (cpu_has_fma())
        kernel = panel_kernel_avx2;
#endif
    for (size_t r = 0; r < rows; r += PANEL_ROWS) {
        size_t n = rows - r < PANEL_ROWS ? rows - r : PANEL_ROWS;
        if (cols == SIMD_PANEL) {
            kernel(a + r * rs, rs, cs, b, c + r * ldc, ldc, n, depth);
            continue;
        }
        float tmp[PANEL_ROWS * SIMD_PANEL] = {0};
        kernel(a + r * rs, rs, cs, b, tmp, SIMD_PANEL, n, depth);
        for (size_t i = 0; i < n; i++)
            for (size_t l = 0; l < cols; l++)
                c[(r + i) * ldc + l] += tmp[i * SIMD_PANEL + l];
    }
}

/**
 * Body of the f64 panel kernel for one or two rows, inlined into each instruction-set variant.
 * @param a (const double*)
 * @param rs (size_t)
 * @param b (const double*)
 * @param c (double*)
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @param cols (size_t)
 * @return (void)
 */
static inline __attribute__((always_inline)) void panel_rows_f64(const double* a, size_t rs,
                                                                 const double* restrict b,
                                                                 double* c, size_t ldc, size_t rows,
                                                                 size_t depth, size_t cols) {
    double lo[SIMD_PANEL] = {0}, hi[SIMD_PANEL] = {0};
    for (size_t k = 0; k < depth; k++, b += SIMD_PANEL) {
        double x = a[k], y = rows > 1 ? a[rs + k] : 0.0;
        for (int l = 0; l < SIMD_PANEL; l++)
            lo[l] += x * b[l];
        for (int l = 0; rows > 1 && l < SIMD_PANEL; l++)
            hi[l] += y * b[l];
    }
    for (size_t l = 0; l < cols; l++)
        c[l] += lo[l];
    for (size_t l = 0; rows > 1 && l < cols; l++)
        c[ldc + l] += hi[l];
}

/**
 * Add A * B to the first `cols` columns of each row of C, for one packed f64 panel B.
 * @param a (const double*) - element (r, k) at a[r * rs + k]
 * @param rs (size_t)
 * @param b (const double*) - [depth, SIMD_PANEL]
 * @param c (double*)
 * @param ldc (size_t)
 * @param rows (size_t)
 * @param depth (size_t)
 * @param cols (size_t) - at most SIMD_PANEL
 * @return (void)
 */
CML_SIMD_CLONES void simd_panel_gemm_f64(const double* a, size_t rs, const double* b, double* c,
                                         size_t ldc, size_t rows, size_t depth, size_t cols) {
    size_t r = 0;
    for (; r + 2 <= rows; r += 2)
        panel_rows_f64(a + r * rs, rs, b, c + r * ldc, ldc, 2, depth, cols);
    if (r < rows)
        panel_rows_f64(a + r * rs, rs, b, c + r * ldc, ldc, 1, depth, cols);
}

#ifdef LIBM_TARGET
/**
 * AVX2 body of simd_fir_f32; returns how many leading elements it covered.
 * @param in (const float*)
 * @param w (const float*)
 * @param taps (size_t)
 * @param dilation (size_t)
 * @param out (float*)
 * @param n (size_t)
 * @return (size_t)
 */
LIBM_TARGET static size_t fir_avx2(const float* in, const float* w, size_t taps, size_t dilation,
                                   float* out, size_t n) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 a0 = _mm256_loadu_ps(out + i), a1 = _mm256_loadu_ps(out + i + 8);
        __m256 a2 = _mm256_loadu_ps(out + i + 16), a3 = _mm256_loadu_ps(out + i + 24);
        for (size_t k = 0; k < taps; k++) {
            const float* x = in + i + k * dilation;
            __m256 v       = _mm256_broadcast_ss(w + k);
            a0             = _mm256_fmadd_ps(v, _mm256_loadu_ps(x), a0);
            a1             = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 8), a1);
            a2             = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 16), a2);
            a3             = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 24), a3);
        }
        _mm256_storeu_ps(out + i, a0);
        _mm256_storeu_ps(out + i + 8, a1);
        _mm256_storeu_ps(out + i + 16, a2);
        _mm256_storeu_ps(out + i + 24, a3);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(out + i);
        for (size_t k = 0; k < taps; k++)
            a = _mm256_fmadd_ps(_mm256_broadcast_ss(w + k), _mm256_loadu_ps(in + i + k * dilation),
                                a);
        _mm256_storeu_ps(out + i, a);
    }
    return i;
}
#endif

/**
 * Correlate a row with a short kernel: out[i] += sum over k of w[k] * in[i + k * dilation].
 * @param in (const float*)
 * @param w (const float*)
 * @param taps (size_t)
 * @param dilation (size_t)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_fir_f32(const float* in, const float* w, size_t taps, size_t dilation, float* out,
                  size_t n) {
    size_t done = 0;
#ifdef LIBM_TARGET
    if (cpu_has_fma())
        done = fir_avx2(in, w, taps, dilation, out, n);
#endif
    for (size_t k = 0; k < taps; k++)
        for (size_t i = done; i < n; i++)
            out[i] += w[k] * in[i + k * dilation];
}

/**
 * Add a broadcast scalar to every element: out[i] = a[i] + scalar.
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
CML_SIMD_CLONES void simd_add_scalar_f32(const float* a, float scalar, float* out, size_t n) {
    if (!a || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = a[i] + scalar;
}

/**
 * Multiply every element by a broadcast scalar: out[i] = a[i] * scalar.
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
CML_SIMD_CLONES void simd_mul_scalar_f32(const float* a, float scalar, float* out, size_t n) {
    if (!a || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = a[i] * scalar;
}

#define DEFINE_BROADCAST_F32(name, op)                                                             \
    void simd_##name##_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n,       \
                                     float* out, size_t out_n) {                                   \
        if (!a || !b || !out || out_n == 0 || a_n == 0 || b_n == 0)                                \
            return;                                                                                \
        if (a_n == 1) {                                                                            \
            simd_##name##_scalar_f32(b, a[0], out, out_n);                                         \
            return;                                                                                \
        }                                                                                          \
        if (b_n == 1) {                                                                            \
            simd_##name##_scalar_f32(a, b[0], out, out_n);                                         \
            return;                                                                                \
        }                                                                                          \
        if (a_n == b_n && a_n == out_n) {                                                          \
            simd_##name##_f32(a, b, out, out_n);                                                   \
            return;                                                                                \
        }                                                                                          \
        if (a_n == out_n && out_n % b_n == 0) {                                                    \
            size_t repeats = out_n / b_n;                                                          \
            for (size_t r = 0; r < repeats; r++)                                                   \
                simd_##name##_f32(&a[r * b_n], b, &out[r * b_n], b_n);                             \
            return;                                                                                \
        }                                                                                          \
        for (size_t i = 0; i < out_n; i++) {                                                       \
            size_t ai = (a_n == 1) ? 0 : i % a_n;                                                  \
            size_t bi = (b_n == 1) ? 0 : i % b_n;                                                  \
            out[i]    = a[ai] op b[bi];                                                            \
        }                                                                                          \
    }

DEFINE_BROADCAST_F32(add, +)
DEFINE_BROADCAST_F32(mul, *)

#undef DEFINE_BROADCAST_F32

/**
 * Broadcasting element-wise maximum with scalar/equal-length/tiled fast paths.
 * @param a (const float*)
 * @param a_n (size_t)
 * @param b (const float*)
 * @param b_n (size_t)
 * @param out (float*)
 * @param out_n (size_t)
 * @return (void)
 */
CML_SIMD_CLONES void simd_max_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n,
                                            float* out, size_t out_n) {
    if (!a || !b || !out || out_n == 0 || a_n == 0 || b_n == 0)
        return;
    if (a_n == b_n && a_n == out_n) {
        simd_max_f32(a, b, out, out_n);
        return;
    }
    if (b_n == 1) {
        float scalar = b[0];
        for (size_t i = 0; i < out_n; i++) {
            size_t ai = (a_n == 1) ? 0 : i % a_n;
            out[i]    = max_nan_f32(a[ai], scalar);
        }
        return;
    }
    if (a_n == out_n && out_n % b_n == 0) {
        size_t repeats = out_n / b_n;
        for (size_t r = 0; r < repeats; r++)
            simd_max_f32(&a[r * b_n], b, &out[r * b_n], b_n);
        return;
    }
    for (size_t i = 0; i < out_n; i++) {
        size_t ai = (a_n == 1) ? 0 : i % a_n;
        size_t bi = (b_n == 1) ? 0 : i % b_n;
        out[i]    = max_nan_f32(a[ai], b[bi]);
    }
}

#include "alloc/cml_allocator.h"

static size_t g_parallel_threshold = 10000;

/**
 * Set the element count below which parallel kernels run serially.
 * @param threshold (size_t)
 * @return (void)
 */
void simd_set_parallel_threshold(size_t threshold) { g_parallel_threshold = threshold; }

typedef struct {
    const float* a;
    const float* b;
    float* out;
} ParallelBinaryData;
typedef struct {
    const float* in;
    float* out;
} ParallelUnaryData;

#define DEFINE_PARALLEL_BINARY(name)                                                               \
    static void parallel_##name##_task(void* data, size_t start, size_t end) {                     \
        ParallelBinaryData* d = (ParallelBinaryData*)data;                                         \
        simd_##name##_f32(&d->a[start], &d->b[start], &d->out[start], end - start);                \
    }                                                                                              \
    void simd_##name##_f32_parallel(const float* a, const float* b, float* out, size_t n) {        \
        if (!a || !b || !out || n == 0)                                                            \
            return;                                                                                \
        if (n < g_parallel_threshold) {                                                            \
            simd_##name##_f32(a, b, out, n);                                                       \
            return;                                                                                \
        }                                                                                          \
        ThreadPool* pool = threadpool_get_global();                                                \
        if (!pool) {                                                                               \
            simd_##name##_f32(a, b, out, n);                                                       \
            return;                                                                                \
        }                                                                                          \
        ParallelBinaryData data = {a, b, out};                                                     \
        threadpool_parallel_for(pool, parallel_##name##_task, &data, n);                           \
    }

#define DEFINE_PARALLEL_UNARY(name)                                                                \
    static void parallel_##name##_task(void* data, size_t start, size_t end) {                     \
        ParallelUnaryData* d = (ParallelUnaryData*)data;                                           \
        simd_##name##_f32(&d->in[start], &d->out[start], end - start);                             \
    }                                                                                              \
    void simd_##name##_f32_parallel(const float* in, float* out, size_t n) {                       \
        if (!in || !out || n == 0)                                                                 \
            return;                                                                                \
        if (n < g_parallel_threshold) {                                                            \
            simd_##name##_f32(in, out, n);                                                         \
            return;                                                                                \
        }                                                                                          \
        ThreadPool* pool = threadpool_get_global();                                                \
        if (!pool) {                                                                               \
            simd_##name##_f32(in, out, n);                                                         \
            return;                                                                                \
        }                                                                                          \
        ParallelUnaryData data = {in, out};                                                        \
        threadpool_parallel_for(pool, parallel_##name##_task, &data, n);                           \
    }

DEFINE_PARALLEL_BINARY(add)
DEFINE_PARALLEL_BINARY(mul)
DEFINE_PARALLEL_BINARY(sub)
DEFINE_PARALLEL_BINARY(div)
DEFINE_PARALLEL_BINARY(max)
DEFINE_PARALLEL_UNARY(exp)
DEFINE_PARALLEL_UNARY(neg)
DEFINE_PARALLEL_UNARY(log)
DEFINE_PARALLEL_UNARY(sqrt)
DEFINE_PARALLEL_UNARY(abs)
DEFINE_PARALLEL_UNARY(sigmoid)
DEFINE_PARALLEL_UNARY(tanh)
DEFINE_PARALLEL_UNARY(sin)
DEFINE_PARALLEL_UNARY(cos)
DEFINE_PARALLEL_UNARY(tan)

typedef struct {
    const float* data;
    float* partial_sums;
    size_t n, chunk;
} ParallelSumData;

/**
 * Threadpool trampoline: sum parts [start, end) into their partial-sum slots.
 * @param data (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void parallel_sum_task(void* data, size_t start, size_t end) {
    ParallelSumData* d = (ParallelSumData*)data;
    for (size_t i = start; i < end; i++) {
        size_t from        = i * d->chunk < d->n ? i * d->chunk : d->n;
        size_t left        = d->n - from;
        d->partial_sums[i] = simd_sum_float(d->data + from, left < d->chunk ? left : d->chunk);
    }
}

/**
 * Sum a float array on the thread pool, or on this thread when it is small.
 * @param data (const float*)
 * @param n (size_t)
 * @return (float)
 */
float simd_sum_f32_parallel(const float* data, size_t n) {
    if (!data || n == 0)
        return 0.0f;
    if (n < g_parallel_threshold)
        return simd_sum_float(data, n);
    ThreadPool* pool = threadpool_get_global();
    if (!pool)
        return simd_sum_float(data, n);
    size_t num_threads = threadpool_get_num_threads(pool);
    if (num_threads == 0)
        num_threads = 1;
    float* partial_sums = cml_calloc(num_threads, sizeof(float));
    if (!partial_sums)
        return simd_sum_float(data, n);
    size_t chunk          = (n + num_threads - 1) / num_threads;
    ParallelSumData pdata = {data, partial_sums, n, chunk};
    threadpool_parallel_for(pool, parallel_sum_task, &pdata, num_threads);
    float total = 0.0f;
    for (size_t i = 0; i < num_threads; i++)
        total += partial_sums[i];
    cml_free(partial_sums);
    return total;
}
