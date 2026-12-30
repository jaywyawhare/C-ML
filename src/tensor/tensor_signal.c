#include "alloc/cml_allocator.h"
#include "cml.h"
#include "core/logging.h"
#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "tensor/dtype_access.h"
#include "tensor/numeric_internal.h"
#include "tensor/tensor.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define FFT_CACHED_STAGES 16

typedef struct {
    int n, m;
    double sign;
    double* buf;
} FftPlan;

/**
 * Cosines then sines of pi k / half for k < half; kept for the process when half is small.
 * @param level (int) log2 of half
 * @return (double*) release with stage_release
 */
static double* stage_twiddles(int level) {
    static double* _Atomic cache[FFT_CACHED_STAGES];
    double* tw = level < FFT_CACHED_STAGES ? atomic_load(&cache[level]) : NULL;
    if (tw)
        return tw;
    int half = 1 << level;
    tw       = cml_malloc((size_t)half * 2 * sizeof(double));
    for (int k = 0; tw && k < half; k++) {
        tw[k]        = cos(2.0 * M_PI * k / (2.0 * half));
        tw[half + k] = sin(2.0 * M_PI * k / (2.0 * half));
    }
    double* first = NULL;
    if (tw && level < FFT_CACHED_STAGES &&
        !atomic_compare_exchange_strong(&cache[level], &first, tw)) {
        cml_free(tw);
        return first;
    }
    return tw;
}

/**
 * Free a stage table that stage_twiddles did not keep.
 * @param tw (double*)
 * @param level (int)
 * @return (void)
 */
static void stage_release(double* tw, int level) {
    if (level >= FFT_CACHED_STAGES)
        cml_free(tw);
}

/**
 * Combine two half-length transforms in place.
 * @param re (double*)
 * @param im (double*)
 * @param tw (const double*) stage_twiddles table
 * @param half (int)
 * @param sign (double)
 * @return (void)
 */
static void fft_butterflies(double* restrict re, double* restrict im, const double* restrict tw,
                            int half, double sign) {
    double* restrict hr = re + half, * restrict hi = im + half;
    for (int k = 0; k < half; k++) {
        double wr = tw[k], wi = sign * tw[half + k];
        double vr = hr[k] * wr - hi[k] * wi, vi = hr[k] * wi + hi[k] * wr;
        hr[k] = re[k] - vr;
        hi[k] = im[k] - vi;
        re[k] += vr;
        im[k] += vi;
    }
}

/**
 * Unnormalized in-place FFT of a power-of-two length; -1 when out of memory.
 * @param re (double*)
 * @param im (double*)
 * @param n (int)
 * @param sign (double) -1 forward, +1 inverse
 * @return (int)
 */
static int fft_radix2(double* re, double* im, int n, double sign) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i];
            re[i]    = re[j];
            re[j]    = t;
            t        = im[i];
            im[i]    = im[j];
            im[j]    = t;
        }
    }
    for (int level = 0; 1 << level < n; level++) {
        int half   = 1 << level;
        double* tw = stage_twiddles(level);
        if (!tw)
            return -1;
        for (int i = 0; i < n; i += 2 * half)
            fft_butterflies(re + i, im + i, tw, half, sign);
        stage_release(tw, level);
    }
    return 0;
}

/**
 * Prepare transforms of length n, with a chirp unless n is a power of two; false on failure.
 * @param plan (FftPlan*) release its buf with cml_free
 * @param n (int)
 * @param sign (double) -1 forward, +1 inverse
 * @return (bool)
 */
static bool fft_plan(FftPlan* plan, int n, double sign) {
    *plan = (FftPlan){.n = n, .m = 1, .sign = sign};
    if (n <= 0 || n > 1 << 28)
        return false;
    if ((n & (n - 1)) == 0)
        return true;
    while (plan->m < 2 * n - 1)
        plan->m *= 2;
    int m     = plan->m;
    plan->buf = cml_calloc((size_t)m * 4 + (size_t)n * 2, sizeof(double));
    if (!plan->buf)
        return false;
    double *br = plan->buf, *bi = br + m, *cr = bi + m, *ci = cr + n;
    for (int k = 0; k < n; k++) {
        double ang = M_PI * (double)((long long)k * k % (2LL * n)) / n;
        cr[k]      = cos(ang);
        ci[k]      = sign * sin(ang);
        br[k]      = cr[k];
        bi[k]      = -ci[k];
        if (k > 0) {
            br[m - k] = br[k];
            bi[m - k] = bi[k];
        }
    }
    return fft_radix2(br, bi, m, -1.0) == 0;
}

/**
 * Compute the planned unnormalized FFT in place; returns -1 on failure.
 * @param plan (const FftPlan*)
 * @param re (double*)
 * @param im (double*)
 * @return (int)
 */
static int fft_run(const FftPlan* plan, double* re, double* im) {
    int n = plan->n, m = plan->m;
    if (!plan->buf)
        return fft_radix2(re, im, n, plan->sign);
    double *br = plan->buf, *bi = br + m, *cr = bi + m, *ci = cr + n, *ar = ci + n, *ai = ar + m;
    memset(ar, 0, (size_t)m * 2 * sizeof(double));
    for (int k = 0; k < n; k++) {
        ar[k] = re[k] * cr[k] - im[k] * ci[k];
        ai[k] = re[k] * ci[k] + im[k] * cr[k];
    }
    int rc = fft_radix2(ar, ai, m, -1.0);
    for (int i = 0; !rc && i < m; i++) {
        double r = ar[i] * br[i] - ai[i] * bi[i];
        ai[i]    = ar[i] * bi[i] + ai[i] * br[i];
        ar[i]    = r;
    }
    rc = rc || fft_radix2(ar, ai, m, 1.0);
    for (int k = 0; !rc && k < n; k++) {
        re[k] = (ar[k] * cr[k] - ai[k] * ci[k]) / m;
        im[k] = (ar[k] * ci[k] + ai[k] * cr[k]) / m;
    }
    return rc ? -1 : 0;
}

/**
 * Compute a 1-D FFT of any length in place; the inverse divides by n. Returns -1 on failure.
 * @param re (float*)
 * @param im (float*)
 * @param n (int)
 * @param inverse (int)
 * @return (int)
 */
int cml_fft_1d(float* re, float* im, int n, int inverse) {
    double* buf = re && im && n > 0 ? cml_malloc((size_t)n * 2 * sizeof(double)) : NULL;
    if (!buf)
        return -1;
    for (int i = 0; i < n; i++) {
        buf[i]     = re[i];
        buf[n + i] = im[i];
    }
    FftPlan plan;
    int rc = fft_plan(&plan, n, inverse ? 1.0 : -1.0) ? fft_run(&plan, buf, buf + n) : -1;
    cml_free(plan.buf);
    for (int i = 0; rc == 0 && i < n; i++) {
        re[i] = (float)(inverse ? buf[i] / n : buf[i]);
        im[i] = (float)(inverse ? buf[n + i] / n : buf[n + i]);
    }
    cml_free(buf);
    return rc;
}

/**
 * Transform every spatial axis of an interleaved complex tensor [.., 2] on the host and scale it.
 * @param x (Tensor*)
 * @param sign (double) -1 forward, +1 inverse
 * @param scaled (bool) divide by the number of points
 * @return (Tensor*)
 */
static Tensor* fft_host(Tensor* x, double sign, bool scaled) {
    int points = (int)(x->numel / 2), stride = 1, longest = 1;
    for (int d = 0; d < x->ndim - 1; d++)
        longest = x->shape[d] > longest ? x->shape[d] : longest;
    double *v = num_load(x), *line = cml_malloc((size_t)longest * 2 * sizeof(double));
    bool ok = v && line;
    for (int d = x->ndim - 2; ok && d >= 0; stride *= x->shape[d], d--) {
        int n = x->shape[d];
        FftPlan plan;
        ok = fft_plan(&plan, n, sign);
        for (int first = 0; ok && first < points; first++) {
            if (first / stride % n != 0)
                continue;
            for (int i = 0; i < n; i++) {
                line[i]     = v[2 * (first + (size_t)i * stride)];
                line[n + i] = v[2 * (first + (size_t)i * stride) + 1];
            }
            ok = fft_run(&plan, line, line + n) == 0;
            for (int i = 0; i < n; i++) {
                v[2 * (first + (size_t)i * stride)]     = line[i];
                v[2 * (first + (size_t)i * stride) + 1] = line[n + i];
            }
        }
        cml_free(plan.buf);
    }
    for (size_t i = 0; ok && scaled && i < x->numel; i++)
        v[i] /= points;
    Tensor* out = ok ? num_store(v, x->shape, x->ndim, x) : NULL;
    cml_free(v);
    cml_free(line);
    return out;
}

/**
 * Autograd forward of the complex FFT.
 * @param ctx (CMLAutogradContext*)
 * @param in (Tensor**)
 * @param n (int)
 * @param inverse (void*) non-NULL for the inverse
 * @return (Tensor*)
 */
static Tensor* fft_forward(CMLAutogradContext* ctx, Tensor** in, int n, void* inverse) {
    (void)ctx;
    (void)n;
    return fft_host(in[0], inverse ? 1.0 : -1.0, inverse != NULL);
}

/**
 * Autograd backward of the complex FFT: the conjugate-transposed transform.
 * @param ctx (CMLAutogradContext*)
 * @param grad (Tensor*)
 * @param grads (Tensor**)
 * @param n (int)
 * @param inverse (void*) non-NULL for the inverse
 * @return (void)
 */
static void fft_backward(CMLAutogradContext* ctx, Tensor* grad, Tensor** grads, int n,
                         void* inverse) {
    (void)ctx;
    (void)n;
    grads[0] = fft_host(grad, inverse ? -1.0 : 1.0, inverse != NULL);
}

/**
 * Differentiable complex FFT over ndim-1 axes; NULL unless x is a float [.., 2] of rank ndim.
 * @param x (Tensor*)
 * @param ndim (int)
 * @param inverse (int)
 * @param op (const char*)
 * @return (Tensor*)
 */
static Tensor* fft_nd(Tensor* x, int ndim, int inverse, const char* op) {
    if (!x || x->ndim != ndim || x->shape[ndim - 1] != 2 || x->numel == 0 ||
        !cml_dtype_is_float(x->dtype)) {
        LOG_ERROR("%s: input must be a non-empty float complex signal with a trailing axis of 2",
                  op);
        return NULL;
    }
    static char k_inverse;
    return num_host_op(fft_forward, fft_backward, &x, 1, inverse ? &k_inverse : NULL);
}

/**
 * Compute the FFT of a complex signal stored as [n, 2]; NULL on failure.
 * @param x (Tensor*)
 * @param inverse (int) - nonzero for the inverse transform
 * @return (Tensor*)
 */
Tensor* cml_fft(Tensor* x, int inverse) { return fft_nd(x, 2, inverse, "cml_fft"); }

/**
 * Compute the 2-D FFT of a complex image stored as [H, W, 2]; NULL on failure.
 * @param x (Tensor*)
 * @param inverse (int) - nonzero for the inverse transform
 * @return (Tensor*)
 */
Tensor* cml_fft2(Tensor* x, int inverse) { return fft_nd(x, 3, inverse, "cml_fft2"); }

/**
 * True when x is a non-empty 1-D float signal, logging on behalf of op otherwise.
 * @param x (Tensor*)
 * @param op (const char*)
 * @return (bool)
 */
static bool is_signal(Tensor* x, const char* op) {
    if (x && x->ndim == 1 && x->numel > 0 && cml_dtype_is_float(x->dtype))
        return true;
    LOG_ERROR("%s: input must be a non-empty 1-D float signal", op);
    return false;
}

/**
 * Real signal as interleaved complex [n, 2] with zero imaginary parts, zero-extended to n rows.
 * @param x (Tensor*)
 * @param n (int)
 * @return (Tensor*)
 */
static Tensor* as_complex(Tensor* x, int n) {
    int col[] = {x->shape[0], 1}, widths[] = {0, n - x->shape[0], 0, 1};
    return uop_pad(uop_reshape_to(x, col, 2), widths, 2, 0.0f);
}

/**
 * Real-input FFT of a 1-D float signal [n]; returns the n/2+1 non-redundant bins as [n/2+1, 2].
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_rfft(Tensor* x) {
    if (!is_signal(x, "cml_rfft"))
        return NULL;
    Tensor* full = cml_fft(as_complex(x, x->shape[0]), 0);
    return full ? num_range(full, 0, 0, x->shape[0] / 2 + 1) : NULL;
}

/**
 * Rebuild a real signal of length n from its [n/2+1, 2] complex bins; NULL on a size mismatch.
 * @param x (Tensor*)
 * @param n (int)
 * @return (Tensor*)
 */
Tensor* cml_irfft(Tensor* x, int n) {
    if (!x || n < 1 || x->ndim != 2 || x->shape[1] != 2 || !cml_dtype_is_float(x->dtype) ||
        x->shape[0] != n / 2 + 1) {
        LOG_ERROR("cml_irfft: input must be float [n/2+1, 2] matching n");
        return NULL;
    }
    int shape[] = {n, 2};
    int* rows   = cml_malloc((size_t)n * sizeof(int));
    double* cj  = cml_malloc((size_t)n * 2 * sizeof(double));
    Tensor* t   = NULL;
    if (rows && cj) {
        for (int k = 0; k < n; k++) {
            rows[k]       = k <= n / 2 ? k : n - k;
            cj[2 * k]     = 1.0;
            cj[2 * k + 1] = k <= n / 2 ? 1.0 : -1.0;
        }
        t = uop_mul(uop_index_select(x, 0, rows, n), num_const(cj, shape, 2, x));
        t = t ? cml_fft(t, 1) : NULL;
        t = t ? uop_reshape_to(num_range(t, 1, 0, 1), &n, 1) : NULL;
    }
    cml_free(rows);
    cml_free(cj);
    return t;
}

/**
 * Multiply row k of a [rows, 2] spectrum by the real gain w[k].
 * @param x (Tensor*)
 * @param w (const double*)
 * @return (Tensor*)
 */
static Tensor* scale_bins(Tensor* x, const double* w) {
    int shape[] = {x ? x->shape[0] : 0, 1};
    return x ? uop_mul(x, num_const(w, shape, 2, x)) : NULL;
}

/**
 * Real 1-D convolution through the FFT, trimmed to mode (0 full, 1 same, 2 valid).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param mode (int)
 * @param op (const char*)
 * @return (Tensor*)
 */
static Tensor* convolve(Tensor* a, Tensor* b, int mode, const char* op) {
    if (!is_signal(a, op) || !is_signal(b, op))
        return NULL;
    int na = a->shape[0], nb = b->shape[0], L = na + nb - 1, len = L, start = 0;
    if (mode != 0) {
        int big = na > nb ? na : nb;
        len     = mode == 1 ? big : 2 * big - L;
        start   = mode == 1 ? (L - big) / 2 : L - big;
    }
    int swap[]    = {1, 0};
    double flip[] = {-1.0, 1.0};
    int pair[] = {1, 2}, flat[] = {len};
    Tensor* fa = cml_fft(as_complex(a, L), 0);
    Tensor* fb = cml_fft(as_complex(b, L), 0);
    if (!fa || !fb)
        return NULL;
    Tensor* real = uop_mul(num_range(fb, 1, 0, 1), fa);
    Tensor* turn = uop_mul(uop_index_select(fa, 1, swap, 2), num_const(flip, pair, 2, fa));
    Tensor* f    = uop_add(real, uop_mul(num_range(fb, 1, 1, 2), turn));
    Tensor* full = f ? cml_fft(f, 1) : NULL;
    full         = full ? num_range(num_range(full, 1, 0, 1), 0, start, start + len) : NULL;
    return full ? uop_reshape_to(full, flat, 1) : NULL;
}

/**
 * Convolve two real 1-D signals; NULL on failure.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param mode (int) - 0 full, 1 same, 2 valid
 * @return (Tensor*)
 */
Tensor* cml_convolve1d(Tensor* a, Tensor* b, int mode) {
    return convolve(a, b, mode, "cml_convolve1d");
}

/**
 * Cross-correlate two real 1-D signals; NULL on failure.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param mode (int) - 0 full, 1 same, 2 valid
 * @return (Tensor*)
 */
Tensor* cml_correlate1d(Tensor* a, Tensor* b, int mode) {
    return is_signal(b, "cml_correlate1d") ? convolve(a, uop_flip(b, 0), mode, "cml_correlate1d")
                                           : NULL;
}

/**
 * Interpolate linearly at points x, clamping outside the sample range; NULL on failure.
 * @param x (Tensor*)
 * @param xp (Tensor*) - ascending sample points
 * @param fp (Tensor*) - values at xp
 * @return (Tensor*)
 */
Tensor* cml_interp1d(Tensor* x, Tensor* xp, Tensor* fp) {
    if (!is_signal(x, "cml_interp1d") || !is_signal(xp, "cml_interp1d") ||
        !is_signal(fp, "cml_interp1d") || xp->shape[0] != fp->shape[0]) {
        LOG_ERROR("cml_interp1d: need 1-D x, and xp,fp of equal length");
        return NULL;
    }
    int nq = x->shape[0], np = xp->shape[0];
    double *q = num_load(x), *grid = num_load(xp);
    int* lo         = cml_malloc((size_t)nq * sizeof(int));
    int* hi         = cml_malloc((size_t)nq * sizeof(int));
    double* inside  = cml_malloc((size_t)nq * sizeof(double));
    double* outside = cml_malloc((size_t)nq * sizeof(double));
    Tensor* out     = NULL;
    if (q && grid && lo && hi && inside && outside) {
        for (int i = 0; i < nq; i++) {
            int a = 0, b = np - 1;
            while (b - a > 1) {
                int mid = (a + b) / 2;
                if (grid[mid] <= q[i])
                    a = mid;
                else
                    b = mid;
            }
            inside[i]  = q[i] > grid[0] && q[i] < grid[np - 1] && grid[b] > grid[a];
            outside[i] = 1.0 - inside[i];
            lo[i]      = inside[i] != 0.0 ? a : (q[i] <= grid[0] ? 0 : np - 1);
            hi[i]      = inside[i] != 0.0 ? b : lo[i];
        }
        Tensor *in = num_const(inside, &nq, 1, x), *off = num_const(outside, &nq, 1, x);
        Tensor* x0 = uop_index_select(xp, 0, lo, nq);
        Tensor* dx = uop_add(uop_sub(uop_index_select(xp, 0, hi, nq), x0), off);
        Tensor* t  = uop_mul(uop_div(uop_sub(x, x0), dx), in);
        Tensor* f0 = uop_index_select(fp, 0, lo, nq);
        out        = uop_add(f0, uop_mul(t, uop_sub(uop_index_select(fp, 0, hi, nq), f0)));
    }
    cml_free(q);
    cml_free(grid);
    cml_free(lo);
    cml_free(hi);
    cml_free(inside);
    cml_free(outside);
    return out;
}

/**
 * Analytic signal of a real 1-D signal via the Hilbert transform, returned as [n,2] complex.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_hilbert(Tensor* x) {
    if (!is_signal(x, "cml_hilbert"))
        return NULL;
    int n        = x->shape[0];
    double* gain = cml_calloc((size_t)n, sizeof(double));
    for (int k = 0; gain && k <= n / 2; k++)
        gain[k] = k == 0 || 2 * k == n ? 1.0 : 2.0;
    Tensor* f = gain ? scale_bins(cml_fft(as_complex(x, n), 0), gain) : NULL;
    cml_free(gain);
    return f ? cml_fft(f, 1) : NULL;
}

/**
 * Compute the one-sided power spectral density [n/2+1] of a real signal; NULL on failure.
 * @param x (Tensor*)
 * @param fs (float) - sampling frequency
 * @return (Tensor*)
 */
Tensor* cml_periodogram(Tensor* x, float fs) {
    if (!is_signal(x, "cml_periodogram") || !(fs > 0.0f)) {
        LOG_ERROR("cml_periodogram: need a float 1-D signal and fs>0");
        return NULL;
    }
    int n = x->shape[0], bins = n / 2 + 1;
    double* w  = cml_malloc((size_t)bins * sizeof(double));
    Tensor* f  = cml_rfft(uop_sub(x, uop_mean_dim(x, 0, true)));
    Tensor* pw = f ? uop_sum_dim(uop_square(f), 1, false) : NULL;
    for (int k = 0; w && k < bins; k++)
        w[k] = (k == 0 || 2 * k == n ? 1.0 : 2.0) / ((double)fs * n);
    pw = pw && w ? uop_mul(pw, num_const(w, &bins, 1, x)) : NULL;
    cml_free(w);
    return pw;
}

/**
 * Resample a real 1-D signal to num samples through its spectrum; NULL on failure.
 * @param x (Tensor*)
 * @param num (int)
 * @return (Tensor*)
 */
Tensor* cml_resample(Tensor* x, int num) {
    if (!is_signal(x, "cml_resample") || num < 1)
        return NULL;
    int n = x->shape[0], bins = num / 2 + 1, both = num < n ? num : n, shared = both / 2 + 1;
    int grow[] = {0, bins - shared, 0, 0};
    double* w  = cml_malloc((size_t)shared * sizeof(double));
    for (int k = 0; w && k < shared; k++)
        w[k] = (double)num / n * (2 * k == both && num != n ? (num < n ? 2.0 : 0.5) : 1.0);
    Tensor* f = cml_rfft(x);
    f         = f && w ? scale_bins(num_range(f, 0, 0, shared), w) : NULL;
    f         = f && bins > shared ? uop_pad(f, grow, 2, 0.0f) : f;
    cml_free(w);
    return f ? cml_irfft(f, num) : NULL;
}

/**
 * Autograd forward of the difference equation a * y = b * x over {b, a, x}.
 * @param ctx (CMLAutogradContext*)
 * @param in (Tensor**)
 * @param n (int)
 * @param user (void*)
 * @return (Tensor*)
 */
static Tensor* filter_forward(CMLAutogradContext* ctx, Tensor** in, int n, void* user) {
    int nb = in[0]->shape[0], na = in[1]->shape[0], len = in[2]->shape[0];
    double *b = num_load(in[0]), *a = num_load(in[1]), *x = num_load(in[2]);
    double* y   = cml_malloc((size_t)len * sizeof(double));
    Tensor* out = NULL;
    (void)n;
    (void)user;
    if (b && a && x && y && a[0] == 0.0)
        LOG_ERROR("cml_lfilter: a[0] must be non-zero");
    if (b && a && x && y && a[0] != 0.0) {
        for (int i = 0; i < len; i++) {
            double acc = 0.0;
            for (int j = 0; j < nb && j <= i; j++)
                acc += b[j] * x[i - j];
            for (int j = 1; j < na && j <= i; j++)
                acc -= a[j] * y[i - j];
            y[i] = acc / a[0];
        }
        out = num_store(y, &len, 1, in[2]);
    }
    if (out) {
        Tensor* keep[] = {in[0], in[1], in[2], out};
        cml_autograd_ctx_save(ctx, keep, 4);
    }
    cml_free(b);
    cml_free(a);
    cml_free(x);
    cml_free(y);
    return out;
}

/**
 * Compute the gradients of the difference-equation filter for b, a and x.
 * @param ctx (CMLAutogradContext*)
 * @param grad (Tensor*)
 * @param grads (Tensor**)
 * @param n (int)
 * @param user (void*)
 * @return (void)
 */
static void filter_backward(CMLAutogradContext* ctx, Tensor* grad, Tensor** grads, int n,
                            void* user) {
    int kept   = 0;
    Tensor** t = cml_autograd_ctx_saved(ctx, &kept);
    int nb = t[0]->shape[0], na = t[1]->shape[0], len = t[2]->shape[0];
    double *b = num_load(t[0]), *a = num_load(t[1]), *x = num_load(t[2]), *y = num_load(t[3]);
    double *u = num_load(grad), *gx = cml_calloc((size_t)len, sizeof(double));
    (void)n;
    (void)user;
    if (b && a && x && y && u && gx) {
        for (int i = len - 1; i >= 0; i--) {
            for (int j = 1; j < na && i + j < len; j++)
                u[i] -= a[j] * u[i + j];
            u[i] /= a[0];
        }
        for (int i = 0; i < len; i++)
            for (int j = 0; j < nb && i + j < len; j++)
                gx[i] += b[j] * u[i + j];
        for (int j = 0; j < nb; j++) {
            b[j] = 0.0;
            for (int i = j; i < len; i++)
                b[j] += u[i] * x[i - j];
        }
        for (int j = 0; j < na; j++) {
            a[j] = 0.0;
            for (int i = j; i < len; i++)
                a[j] -= u[i] * y[i - j];
        }
        grads[0] = num_store(b, &nb, 1, t[0]);
        grads[1] = num_store(a, &na, 1, t[1]);
        grads[2] = num_store(gx, &len, 1, t[2]);
    }
    cml_free(b);
    cml_free(a);
    cml_free(x);
    cml_free(y);
    cml_free(u);
    cml_free(gx);
}

Tensor* num_filter(Tensor* b, Tensor* a, Tensor* x) {
    Tensor* in[] = {num_float(b), num_float(a), num_float(x)};
    return num_host_op(filter_forward, filter_backward, in, 3, NULL);
}

/**
 * Apply an IIR/FIR difference-equation filter with numerator b and denominator a to signal x.
 * @param b (Tensor*)
 * @param a (Tensor*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_lfilter(Tensor* b, Tensor* a, Tensor* x) {
    if (!b || !a || !x || b->ndim != 1 || a->ndim != 1 || x->ndim != 1 || b->numel == 0 ||
        a->numel == 0 || x->numel == 0) {
        LOG_ERROR("cml_lfilter: b, a, x must be non-empty 1-D tensors");
        return NULL;
    }
    return num_filter(b, a, x);
}

/**
 * Median filter of a 1-D signal with an odd kernel size (zero-padded edges, SciPy convention).
 * @param x (Tensor*)
 * @param kernel (int)
 * @return (Tensor*)
 */
Tensor* cml_medfilt(Tensor* x, int kernel) {
    if (!x || x->ndim != 1 || x->numel == 0 || kernel < 1 || kernel % 2 == 0) {
        LOG_ERROR("cml_medfilt: need a non-empty 1-D signal and an odd kernel size");
        return NULL;
    }
    int half = kernel / 2, edge[] = {half, half};
    Tensor* w = uop_unfold(uop_pad(x, edge, 1, 0.0f), kernel, 1);
    w         = w ? num_range(uop_sort(w, 1, false), 1, half, half + 1) : NULL;
    return w ? uop_reshape_to(w, x->shape, 1) : NULL;
}

/**
 * Return a [w, w] matrix whose row p gives least-squares fit weights at point p; NULL on failure.
 * @param w (int) - number of even sample points
 * @param deg (int) - polynomial degree
 * @return (double*)
 */
static double* polynomial_projection(int w, int deg) {
    double* hat   = cml_calloc((size_t)w * w, sizeof(double));
    double* basis = cml_malloc((size_t)(deg + 1) * w * sizeof(double));
    for (int q = 0; hat && basis && q <= deg; q++) {
        double *v = basis + (size_t)q * w, norm = 0.0;
        for (int i = 0; i < w; i++)
            v[i] = q == 0 ? 1.0 : v[i - w] * (2.0 * i - (w - 1)) / w;
        for (int pass = 0; pass < 2; pass++)
            for (int r = 0; r < q; r++) {
                double* e  = basis + (size_t)r * w;
                double dot = 0.0;
                for (int i = 0; i < w; i++)
                    dot += v[i] * e[i];
                for (int i = 0; i < w; i++)
                    v[i] -= dot * e[i];
            }
        for (int i = 0; i < w; i++)
            norm += v[i] * v[i];
        for (int i = 0; i < w; i++)
            v[i] /= sqrt(norm);
        for (int i = 0; i < w; i++)
            for (int j = 0; j < w; j++)
                hat[(size_t)i * w + j] += v[i] * v[j];
    }
    if (!basis) {
        cml_free(hat);
        hat = NULL;
    }
    cml_free(basis);
    return hat;
}

/**
 * Savitzky-Golay smoothing filter via a local polynomial fit per point (SciPy mode='interp').
 * @param x (Tensor*)
 * @param window_length (int)
 * @param polyorder (int)
 * @return (Tensor*)
 */
Tensor* cml_savgol_filter(Tensor* x, int window_length, int polyorder) {
    if (!x || x->ndim != 1 || window_length < 1 || window_length % 2 == 0 ||
        polyorder >= window_length || polyorder < 0 || window_length > x->shape[0]) {
        LOG_ERROR("cml_savgol_filter: need odd window_length, polyorder<window_length<=n");
        return NULL;
    }
    x     = num_float(x);
    int n = x ? x->shape[0] : 0, w = window_length, shape[] = {n, w};
    size_t sz   = (size_t)n * w;
    int* idx    = cml_malloc((sz + 1) * sizeof(int));
    double *hat = polynomial_projection(w, polyorder), *fit = cml_malloc((sz + 1) * sizeof(double));
    Tensor* out = NULL;
    if (x && idx && hat && fit) {
        for (int i = 0; i < n; i++) {
            int start = i - w / 2;
            start     = start < 0 ? 0 : (start > n - w ? n - w : start);
            for (int j = 0; j < w; j++)
                idx[(size_t)i * w + j] = start + j;
            memcpy(fit + (size_t)i * w, hat + (size_t)(i - start) * w, (size_t)w * sizeof(double));
        }
        Tensor* v = uop_reshape_to(uop_index_select(x, 0, idx, (int)sz), shape, 2);
        out       = v ? uop_sum_dim(uop_mul(v, num_const(fit, shape, 2, x)), 1, false) : NULL;
    }
    cml_free(idx);
    cml_free(hat);
    cml_free(fit);
    return out;
}

/**
 * Count a tensor's elements in equal-width bins over [lo, hi], dropping values outside.
 * @param a (Tensor*)
 * @param bins (int)
 * @param lo (float) - lo >= hi takes the range from the data
 * @param hi (float)
 * @return (Tensor*)
 */
Tensor* cml_histogram(Tensor* a, int bins, float lo, float hi) {
    if (!a || bins <= 0) {
        LOG_ERROR("cml_histogram: need a tensor and bins>0");
        return NULL;
    }
    extern int tensor_realize(Tensor*);
    if (tensor_realize(a) != 0 || !a->data)
        return NULL;
    if (lo >= hi) {
        lo = INFINITY;
        hi = -INFINITY;
        for (size_t i = 0; i < a->numel; i++) {
            float v = tensor_get_float(a, i);
            if (v < lo)
                lo = v;
            if (v > hi)
                hi = v;
        }
        if (lo >= hi)
            hi = lo + 1.0f;
    }
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[] = {bins};
    Tensor* out = tensor_empty(shape, 1, &cfg);
    if (!out || !out->data)
        return out;
    if (!isfinite(lo) || !isfinite(hi)) {
        LOG_ERROR("cml_histogram: range must be finite");
        tensor_free(out);
        return NULL;
    }
    float* counts = (float*)out->data;
    memset(counts, 0, (size_t)bins * sizeof(float));
    float width = (hi - lo) / bins;
    for (size_t i = 0; i < a->numel; i++) {
        float v = tensor_get_float(a, i);
        if (!(v >= lo && v <= hi))
            continue;
        float pos = (v - lo) / width;
        if (!(pos >= 0.0f))
            continue;
        int idx = pos >= (float)bins ? bins - 1 : (int)pos;
        counts[idx] += 1.0f;
    }
    out->is_executed = true;
    return out;
}

/**
 * Count how often each non-negative integer occurs; NULL on failure.
 * @param a (Tensor*)
 * @param minlength (int) - minimum output length
 * @return (Tensor*)
 */
Tensor* cml_bincount(Tensor* a, int minlength) {
    if (!a) {
        LOG_ERROR("cml_bincount: need a tensor");
        return NULL;
    }
    extern int tensor_realize(Tensor*);
    if (tensor_realize(a) != 0 || !a->data)
        return NULL;
    int maxv = -1;
    for (size_t i = 0; i < a->numel; i++) {
        float f = tensor_get_float(a, i);
        if (!(f > -0.5f) || !(f < 1.0e9f)) {
            LOG_ERROR("cml_bincount: values must be finite, non-negative and below 1e9");
            return NULL;
        }
        int v = (int)(f + 0.5f);
        if (v > maxv)
            maxv = v;
    }
    int length = maxv + 1;
    if (length < minlength)
        length = minlength;
    if (length <= 0)
        length = minlength > 0 ? minlength : 0;
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = a->device, .has_dtype = true, .has_device = true};
    int shape[] = {length};
    Tensor* out = tensor_empty(shape, 1, &cfg);
    if (!out || !out->data || length == 0)
        return out;
    float* counts = (float*)out->data;
    memset(counts, 0, (size_t)length * sizeof(float));
    for (size_t i = 0; i < a->numel; i++)
        counts[(int)(tensor_get_float(a, i) + 0.5f)] += 1.0f;
    out->is_executed = true;
    return out;
}

/** Insertion index of `value` into ascending `sorted[0..n)`; right!=0 inserts after equals. */
static int searchsorted_buf(const float* sorted, int n, float value, int right) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid      = lo + (hi - lo) / 2;
        int go_right = right ? (sorted[mid] <= value) : (sorted[mid] < value);
        if (go_right)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/**
 * Index at which `value` would keep ascending `sorted` ordered; right!=0 inserts after equals.
 * @param sorted (Tensor*)
 * @param value (float)
 * @param right (int)
 * @return (int)
 */
int cml_searchsorted(Tensor* sorted, float value, int right) {
    if (!sorted || sorted->ndim != 1) {
        LOG_ERROR("cml_searchsorted: input must be a 1-D sorted tensor");
        return 0;
    }
    extern int tensor_realize(Tensor*);
    if (tensor_realize(sorted) != 0 || !sorted->data)
        return 0;
    int n = sorted->shape[0];
    if (sorted->dtype == DTYPE_FLOAT32 && tensor_is_contiguous(sorted) &&
        sorted->storage_offset == 0)
        return searchsorted_buf((const float*)sorted->data, n, value, right);
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid      = lo + (hi - lo) / 2;
        float v      = tensor_get_float(sorted, (size_t)mid);
        int go_right = right ? (v <= value) : (v < value);
        if (go_right)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/** Allocate a 1-D window tensor of length N, defaulting to float32/CPU when config is NULL. */
static Tensor* window_tensor(int N, const TensorConfig* config) {
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    if (config) {
        if (config->has_dtype && config->dtype != DTYPE_FLOAT32) {
            LOG_ERROR("window/frequency tensors are float32-only");
            return NULL;
        }
        cfg           = *config;
        cfg.dtype     = DTYPE_FLOAT32;
        cfg.has_dtype = true;
    }
    int shape[] = {N};
    return tensor_empty(shape, 1, &cfg);
}

/** Fill a generalized cosine window w[i] = a0 - a1*cos(2pi i/(N-1)) + a2*cos(4pi i/(N-1)). */
static void fill_cosine_window(float* w, int N, float a0, float a1, float a2) {
    if (N == 1) {
        w[0] = 1.0f;
        return;
    }
    for (int i = 0; i < N; i++) {
        float x = 2.0f * (float)M_PI * i / (N - 1);
        w[i]    = a0 - a1 * cosf(x) + a2 * cosf(2.0f * x);
    }
}

/**
 * Hann window of length N (NumPy np.hanning convention). NULL if N<1.
 * @param N (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* cml_hann_window(int N, const TensorConfig* config) {
    if (N < 1)
        return NULL;
    Tensor* out = window_tensor(N, config);
    if (out && out->data) {
        fill_cosine_window((float*)out->data, N, 0.5f, 0.5f, 0.0f);
        out->is_executed = true;
    }
    return out;
}

/**
 * Hamming window of length N (NumPy np.hamming convention). NULL if N<1.
 * @param N (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* cml_hamming_window(int N, const TensorConfig* config) {
    if (N < 1)
        return NULL;
    Tensor* out = window_tensor(N, config);
    if (out && out->data) {
        fill_cosine_window((float*)out->data, N, 0.54f, 0.46f, 0.0f);
        out->is_executed = true;
    }
    return out;
}

/**
 * Blackman window of length N (NumPy np.blackman convention). NULL if N<1.
 * @param N (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* cml_blackman_window(int N, const TensorConfig* config) {
    if (N < 1)
        return NULL;
    Tensor* out = window_tensor(N, config);
    if (out && out->data) {
        fill_cosine_window((float*)out->data, N, 0.42f, 0.5f, 0.08f);
        out->is_executed = true;
    }
    return out;
}

/**
 * Bartlett (triangular) window of length N (NumPy np.bartlett convention). NULL if N<1.
 * @param N (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* cml_bartlett_window(int N, const TensorConfig* config) {
    if (N < 1)
        return NULL;
    Tensor* out = window_tensor(N, config);
    if (out && out->data) {
        float* w = (float*)out->data;
        if (N == 1) {
            w[0] = 1.0f;
        } else {
            float half = (N - 1) / 2.0f;
            for (int i = 0; i < N; i++)
                w[i] = 1.0f - fabsf((i - half) / half);
        }
        out->is_executed = true;
    }
    return out;
}

/**
 * DFT sample frequencies for a length-n FFT with sample spacing d (NumPy np.fft.fftfreq).
 * @param n (int)
 * @param d (float)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* cml_fftfreq(int n, float d, const TensorConfig* config) {
    if (n < 1 || d == 0.0f)
        return NULL;
    Tensor* out = window_tensor(n, config);
    if (out && out->data) {
        float* f   = (float*)out->data;
        float norm = 1.0f / (d * n);
        int half   = (n - 1) / 2 + 1;
        for (int i = 0; i < n; i++)
            f[i] = (i < half ? i : i - n) * norm;
        out->is_executed = true;
    }
    return out;
}

/**
 * Non-negative DFT frequencies for a length-n real FFT with spacing d (NumPy np.fft.rfftfreq).
 * @param n (int)
 * @param d (float)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* cml_rfftfreq(int n, float d, const TensorConfig* config) {
    if (n < 1 || d == 0.0f)
        return NULL;
    int bins    = n / 2 + 1;
    Tensor* out = window_tensor(bins, config);
    if (out && out->data) {
        float* f   = (float*)out->data;
        float norm = 1.0f / (d * n);
        for (int i = 0; i < bins; i++)
            f[i] = i * norm;
        out->is_executed = true;
    }
    return out;
}

/**
 * Zero-crossing rate of a 1-D signal (fraction of adjacent samples whose sign differs).
 * @param x (Tensor*)
 * @return (float)
 */
float cml_zero_crossing_rate(Tensor* x) {
    if (!x || x->ndim != 1 || x->shape[0] < 2)
        return 0.0f;
    tensor_ensure_executed(x);
    if (!x->data)
        return 0.0f;
    int n       = x->shape[0];
    int crosses = 0;
    for (int i = 1; i < n; i++) {
        float a = tensor_get_float(x, i - 1), b = tensor_get_float(x, i);
        if ((a >= 0.0f) != (b >= 0.0f))
            crosses++;
    }
    return (float)crosses / (n - 1);
}

/**
 * Root-mean-square energy sqrt(mean(x^2)) of a 1-D signal.
 * @param x (Tensor*)
 * @return (float)
 */
float cml_rms_energy(Tensor* x) {
    if (!x || x->ndim != 1 || x->shape[0] < 1)
        return 0.0f;
    tensor_ensure_executed(x);
    if (!x->data)
        return 0.0f;
    int n    = x->shape[0];
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        float v = tensor_get_float(x, i);
        s += (double)v * v;
    }
    return (float)sqrt(s / n);
}

/**
 * Spectral centroid (magnitude-weighted mean frequency) of a 1-D signal at sample rate fs.
 * @param x (Tensor*)
 * @param fs (float)
 * @return (float)
 */
float cml_spectral_centroid(Tensor* x, float fs) {
    if (!x || x->ndim != 1 || fs <= 0.0f)
        return 0.0f;
    Tensor* R = cml_rfft(x);
    if (!R)
        return 0.0f;
    int n      = x->shape[0];
    int bins   = n / 2 + 1;
    float* rd  = (float*)tensor_data_ptr(R);
    double num = 0.0, den = 0.0;
    for (int k = 0; k < bins; k++) {
        double mag  = sqrt((double)rd[2 * k] * rd[2 * k] + (double)rd[2 * k + 1] * rd[2 * k + 1]);
        double freq = (double)k * fs / n;
        num += freq * mag;
        den += mag;
    }
    tensor_free(R);
    return den > 0.0 ? (float)(num / den) : 0.0f;
}
