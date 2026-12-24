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
    void name(const float* in, float* out, size_t n) {                                             \
        if (!in || !out || n == 0)                                                                 \
            return;                                                                                \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = in[i];                                                                       \
            out[i]  = (expr);                                                                      \
        }                                                                                          \
    }

#if defined(__x86_64__) && defined(__GNUC__) && !defined(_WIN32)
#define LIBM_BLOCK 256
#define LIBM_PROBES 4096
#define LIBM_HARD 6
#define LIBM_TARGET __attribute__((target("avx2,fma")))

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
 * glibc expf over one block; false, with out unusable, when any |x| >= 88 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @return (bool)
 */
LIBM_TARGET static bool libm_exp_block(const float* restrict in, float* restrict out) {
    int bad = 0;
    for (int i = 0; i < LIBM_BLOCK; i++)
        bad |= !(fabsf(in[i]) < 88.0f);
    if (bad)
        return false;
    for (int i = 0; i < LIBM_BLOCK; i++) {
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
    return true;
}

/**
 * glibc logf over one block; false, with out unusable, when any x is not a positive normal.
 * @param in (const float*)
 * @param out (float*)
 * @return (bool)
 */
LIBM_TARGET static bool libm_log_block(const float* restrict in, float* restrict out) {
    int bad = 0;
    for (int i = 0; i < LIBM_BLOCK; i++)
        bad |= !(in[i] >= 0x1p-126f) | !(in[i] <= 0x1.fffffep+127f);
    if (bad)
        return false;
    for (int i = 0; i < LIBM_BLOCK; i++) {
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
 * glibc sinf over one block; false, with out unusable, when any |x| >= 120 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @return (bool)
 */
LIBM_TARGET static bool libm_sin_block(const float* restrict in, float* restrict out) {
    double sin_v[LIBM_BLOCK], cos_v[LIBM_BLOCK];
    int32_t quad[LIBM_BLOCK];
    int bad = 0;
    for (int i = 0; i < LIBM_BLOCK; i++)
        bad |= !(fabsf(in[i]) < 120.0f);
    if (bad)
        return false;
    for (int i = 0; i < LIBM_BLOCK; i++) {
        double x  = in[i];
        int32_t q = ((int32_t)(x * 0x1.45f306dc9c883p+23) + 0x800000) >> 24;
        x         = __builtin_fma(-(double)q, 0x1.921fb54442d18p+0, x);
        double x2 = x * x, x3 = x * x2, x4 = x2 * x2;
        double c0 = __builtin_fma(x2, -0x1.ffffffd0c621cp-2, 1.0);
        double c1 = __builtin_fma(x4, 0x1.55553e1068f19p-5, c0);
        double c2 = __builtin_fma(0x1.99343027bf8c3p-16, x2, -0x1.6c087e89a359dp-10);
        double s1 = __builtin_fma(x3, -0x1.555545995a603p-3, x);
        double s2 = __builtin_fma(-0x1.994eb3774cf24p-13, x2, 0x1.1107605230bc4p-7);
        quad[i]   = q;
        cos_v[i]  = __builtin_fma(c2, x4 * x2, c1);
        sin_v[i]  = __builtin_fma(s2, x3 * x2, s1);
    }
    for (int i = 0; i < LIBM_BLOCK; i++) {
        double v = (quad[i] & 1) ? cos_v[i] : sin_v[i];
        uint64_t bits;
        uint32_t ix;
        memcpy(&bits, &v, sizeof(bits));
        memcpy(&ix, &in[i], sizeof(ix));
        bits ^= (uint64_t)(quad[i] & 2) << 62;
        bits |= (uint64_t)(ix == 0x80000000u) << 63;
        memcpy(&v, &bits, sizeof(v));
        out[i] = (float)v;
    }
    return true;
}

/**
 * Correctly rounded tanhf, as in glibc, over one block; false when any |x| >= 9 or is NaN.
 * @param in (const float*)
 * @param out (float*)
 * @return (bool)
 */
LIBM_TARGET static bool libm_tanh_block(const float* restrict in, float* restrict out) {
    int bad = 0;
    for (int i = 0; i < LIBM_BLOCK; i++)
        bad |= !(fabsf(in[i]) < 9.0f);
    if (bad)
        return false;
    for (int i = 0; i < LIBM_BLOCK; i++) {
        double x = in[i], z = x * x, z2 = z * z, z4 = z2 * z2;
        double n0 = (1.0 + z * 0x1.30877b8b72d33p-3) +
                    z2 * (0x1.694aa09ae9e5ep-8 + z * 0x1.4101377abb729p-14);
        double n1 = (0x1.e0392b1db0018p-22 + z * 0x1.2533756e546f7p-30) +
                    z2 * (0x1.d62e5abe6ae8ap-41 + z * 0x1.b06be534182dep-54);
        double d0 = (1.0 + z * 0x1.ed99131b0ebeap-2) +
                    z2 * (0x1.0d27ed6c95a69p-5 + z * 0x1.7cbdaca0e9fccp-11);
        double d1 = (0x1.b4e60b892578ep-18 + z * 0x1.a6f707c5c71abp-26) +
                    z2 * (0x1.35a8b6e2cd94cp-35 + z * 0x1.ca8230677aa01p-47);
        out[i] = (float)(x * (n0 + z4 * n1) / (d0 + z4 * d1));
    }
    return true;
}

typedef struct {
    bool (*block)(const float* restrict, float* restrict);
    float (*scalar)(float);
    float lo, hi;
    float hard[LIBM_HARD];
    atomic_int state;
} LibmKernel;

static LibmKernel LIBM_EXP = {
    libm_exp_block, expf, -87.9f, 87.9f, {0x1.04845ep+5f, -0x1.f8cbb2p+5f}, 0};
static LibmKernel LIBM_LOG = {
    libm_log_block,
    logf,
    1e-3f,
    1e3f,
    {1.0f, 0x1p-126f, 0x1.fffffep+127f, 0x1.fffffep-1f, 0x1.000002p+0f, 2.0f},
    0};
static LibmKernel LIBM_SIN = {
    libm_sin_block,
    sinf,
    -119.9f,
    119.9f,
    {0x1.ab6152p+5f, 0x1.46b80ep+6f, 0x1.46ba88p+6f, 0x1.52e6cp+6f, 0x1.9eb0a8p+6f, 0x1.d0f4aap+6f},
    0};
static LibmKernel LIBM_TANH = {
    libm_tanh_block, tanhf, -8.9f, 8.9f, {-0.0f, 0x1p-12f, 0x1p-149f}, 0};

/**
 * Whether the block kernel reproduces the running libm: probed once on a sweep and hard inputs.
 * @param k (LibmKernel*)
 * @return (bool)
 */
static bool libm_kernel_usable(LibmKernel* k) {
    int state = atomic_load_explicit(&k->state, memory_order_relaxed);
    if (state)
        return state > 0;
    bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    for (int p = 0; ok && p < LIBM_PROBES; p += LIBM_BLOCK) {
        float in[LIBM_BLOCK], out[LIBM_BLOCK];
        for (int i = 0; i < LIBM_BLOCK; i++)
            in[i] = i < LIBM_HARD ? k->hard[i]
                                  : k->lo + (k->hi - k->lo) * ((float)(p + i) / (float)LIBM_PROBES);
        ok = k->block(in, out);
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
    if (n >= LIBM_BLOCK && libm_kernel_usable(k))
        for (float tmp[LIBM_BLOCK]; i + LIBM_BLOCK <= n; i += LIBM_BLOCK) {
            if (!k->block(in + i, tmp))
                for (int j = 0; j < LIBM_BLOCK; j++)
                    tmp[j] = k->scalar(in[i + j]);
            memcpy(out + i, tmp, sizeof(tmp));
        }
    for (; i < n; i++)
        out[i] = k->scalar(in[i]);
}
#else
typedef struct {
    float (*scalar)(float);
} LibmKernel;

static LibmKernel LIBM_EXP = {expf}, LIBM_LOG = {logf}, LIBM_SIN = {sinf}, LIBM_TANH = {tanhf};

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
UNARY_LIBM(simd_tanh_f32, LIBM_TANH)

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
void simd_exp_f32(const float* in, float* out, size_t n) {
    if (!in || !out || n == 0)
        return;
    if (cml_flag(CML_FLAG_TRANSCENDENTAL) < 2) {
        simd_libm_exp_f32(in, out, n);
        return;
    }
    for (size_t i = 0; i < n; i++)
        out[i] = fast_expf(in[i]);
}

/**
 * Element-wise 1 / (1 + expf(-x)).
 * @param in (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_sigmoid_f32(const float* in, float* out, size_t n) {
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

UNARY(simd_sqrt_f32, sqrtf(x))
UNARY(simd_rsqrt_f32, 1.0f / sqrtf(x))
UNARY(simd_recip_f32, 1.0f / x)
UNARY(simd_abs_f32, fabsf(x))
UNARY(simd_cos_f32, cosf(x))
UNARY(simd_tan_f32, tanf(x))
UNARY(simd_neg_f32, -x)

#undef UNARY

#define BINARY(name, expr)                                                                         \
    void name(const float* a, const float* b, float* out, size_t n) {                              \
        if (!a || !b || !out || n == 0)                                                            \
            return;                                                                                \
        for (size_t i = 0; i < n; i++) {                                                           \
            float x = a[i], y = b[i];                                                              \
            out[i] = (expr);                                                                       \
        }                                                                                          \
    }

BINARY(simd_pow_f32, powf(x, y))
BINARY(simd_cmplt_f32, (x < y) ? 1.0f : 0.0f)
BINARY(simd_cmpgt_f32, (x > y) ? 1.0f : 0.0f)
BINARY(simd_min_f32, ((x != x) || (y != y)) ? (x + y) : ((x < y) ? x : y))
BINARY(simd_max_f32, ((x != x) || (y != y)) ? (x + y) : ((x > y) ? x : y))
BINARY(simd_add_f32, x + y)
BINARY(simd_sub_f32, x - y)
BINARY(simd_mul_f32, x* y)
BINARY(simd_div_f32, x / y)

#undef BINARY

/**
 * out[i] = cond[i] != 0 ? a[i] : b[i]
 * @param cond (const float*)
 * @param a (const float*)
 * @param b (const float*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_where_f32(const float* cond, const float* a, const float* b, float* out, size_t n) {
    if (!cond || !a || !b || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = (cond[i] != 0.0f) ? a[i] : b[i];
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
    for (size_t c0 = start * 8; c0 < end * 8 && c0 < j->cols; c0 += 8) {
        size_t c1 = c0 + 8 < j->cols ? c0 + 8 : j->cols;
        for (size_t r0 = 0; r0 < j->rows; r0 += 8) {
            size_t r1 = r0 + 8 < j->rows ? r0 + 8 : j->rows;
            for (size_t c = c0; c < c1; c++)
                for (size_t r = r0; r < r1; r++)
                    j->out[c * j->rows + r] = j->in[r * j->cols + c];
        }
    }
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

/**
 * Add a broadcast scalar to every element: out[i] = a[i] + scalar.
 * @param a (const float*)
 * @param scalar (float)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_add_scalar_f32(const float* a, float scalar, float* out, size_t n) {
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
void simd_mul_scalar_f32(const float* a, float scalar, float* out, size_t n) {
    if (!a || !out || n == 0)
        return;
    for (size_t i = 0; i < n; i++)
        out[i] = a[i] * scalar;
}

/**
 * NaN-propagating maximum, matching simd_max_f32.
 * @param x (float)
 * @param y (float)
 * @return (float)
 */
static inline float max_nan_f32(float x, float y) {
    return ((x != x) || (y != y)) ? (x + y) : ((x > y) ? x : y);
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
void simd_max_broadcast_f32(const float* a, size_t a_n, const float* b, size_t b_n, float* out,
                            size_t out_n) {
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
    size_t num_threads;
    size_t chunk;
} ParallelSumData;

/**
 * Threadpool trampoline: sum one chunk and store it in the thread's partial-sum slot.
 * @param data (void*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void parallel_sum_task(void* data, size_t start, size_t end) {
    ParallelSumData* d = (ParallelSumData*)data;
    float sum          = simd_sum_float(&d->data[start], end - start);
    size_t idx         = d->chunk ? start / d->chunk : 0;
    if (idx < d->num_threads)
        d->partial_sums[idx] = sum;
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
    ParallelSumData pdata = {data, partial_sums, num_threads, chunk};
    threadpool_parallel_for(pool, parallel_sum_task, &pdata, n);
    float total = 0.0f;
    for (size_t i = 0; i < num_threads; i++)
        total += partial_sums[i];
    cml_free(partial_sums);
    return total;
}
