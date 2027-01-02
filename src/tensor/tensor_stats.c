#include "alloc/cml_allocator.h"
#include "core/logging.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "tensor/dtype_access.h"
#include "tensor/numeric_internal.h"
#include "tensor/tensor.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** Ascending comparator over floats for qsort (NaN sorts last). */
static int value_asc_cmp(const void* x, const void* y) {
    double a = *(const double*)x, b = *(const double*)y;
    if (a < b)
        return -1;
    if (a > b)
        return 1;
    return (a != a) - (b != b);
}

/** Linear-interpolated q-quantile of an ascending-sorted buffer (q in [0,1]). */
static double sorted_quantile(const double* sorted, int n, double q) {
    if (n == 1)
        return sorted[0];
    if (q <= 0.0f)
        return sorted[0];
    if (q >= 1.0f)
        return sorted[n - 1];
    double pos  = q * (n - 1);
    int lo      = (int)pos;
    double frac = pos - lo;
    return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

/**
 * Execute a and check that it holds data and at least min_numel elements.
 * @param a (Tensor*)
 * @param min_numel (size_t)
 * @return (bool)
 */
static bool has_data(Tensor* a, size_t min_numel) {
    if (!a)
        return false;
    tensor_ensure_executed(a);
    return a->data && a->numel >= min_numel;
}

/** Sort all elements of @p a ascending into a fresh buffer; returns NULL if empty. */
static double* tensor_sorted_values(Tensor* a, int* count) {
    *count = 0;
    if (!has_data(a, 1))
        return NULL;
    double* buf = cml_malloc(a->numel * sizeof(double));
    if (!buf)
        return NULL;
    for (size_t i = 0; i < a->numel; i++)
        buf[i] = num_at(a, i);
    qsort(buf, a->numel, sizeof(double), value_asc_cmp);
    *count = (int)a->numel;
    return buf;
}

/** Sorted unique values of @p a in a fresh buffer; returns NULL if empty. */
static double* sorted_unique_values(Tensor* a, int* count) {
    int n       = 0;
    double* buf = tensor_sorted_values(a, &n);
    if (!buf) {
        *count = 0;
        return NULL;
    }
    int u = 0;
    for (int i = 0; i < n; i++)
        if (i == 0 || buf[i] != buf[u - 1])
            buf[u++] = buf[i];
    *count = u;
    return buf;
}

/**
 * q-quantile (q in [0,1], linear interpolation, NumPy convention) over all elements.
 * @param a (Tensor*)
 * @param q (float)
 * @return (float)
 */
float tensor_quantile(Tensor* a, float q) {
    int n       = 0;
    double* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    double v = sorted_quantile(buf, n, q);
    cml_free(buf);
    return v;
}

/**
 * Median of all elements (linear interpolation for an even count); 0 if empty.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_median(Tensor* a) { return tensor_quantile(a, 0.5f); }

/**
 * p-th percentile (p in [0,100]) over all elements.
 * @param a (Tensor*)
 * @param p (float)
 * @return (float)
 */
float tensor_percentile(Tensor* a, float p) { return tensor_quantile(a, p / 100.0f); }

/** Make a 1-D float tensor from a buffer, matching @p ref's dtype/device. */
static Tensor* tensor_vec_like(const double* data, int n, Tensor* ref) {
    return num_store(data, &n, 1, ref);
}

/**
 * Sorted unique values of all elements, returned as a 1-D tensor.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_unique(Tensor* a) {
    int u       = 0;
    double* buf = sorted_unique_values(a, &u);
    if (!buf)
        return NULL;
    Tensor* out = tensor_vec_like(buf, u, a);
    cml_free(buf);
    return out;
}

/**
 * Trapezoidal integral of a 1-D tensor with uniform spacing `dx`.
 * @param y (Tensor*)
 * @param dx (float)
 * @return (float)
 */
float tensor_trapz(Tensor* y, float dx) {
    if (!y || y->ndim != 1)
        return 0.0f;
    tensor_ensure_executed(y);
    if (!y->data || y->shape[0] < 2)
        return 0.0f;
    int n    = y->shape[0];
    double s = 0.0;
    for (int i = 0; i < n - 1; i++)
        s += num_at(y, i) + num_at(y, i + 1);
    return (float)(s * 0.5 * dx);
}

/** Central moments m2, m3, m4 and the mean of all elements, accumulated in double. */
static void central_moments(Tensor* a, double* mean, double* m2, double* m3, double* m4) {
    size_t n  = a->numel;
    double mu = 0.0;
    for (size_t i = 0; i < n; i++)
        mu += num_at(a, i);
    mu /= (double)n;
    double s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d  = num_at(a, i) - mu;
        double d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    *mean = mu;
    *m2   = s2 / n;
    *m3   = s3 / n;
    *m4   = s4 / n;
}

/**
 * Fisher-Pearson sample skewness m3 / m2^1.5 over all elements (biased, SciPy default).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_skewness(Tensor* a) {
    if (!has_data(a, 1))
        return 0.0f;
    double mean, m2, m3, m4;
    central_moments(a, &mean, &m2, &m3, &m4);
    return m2 > 0.0 ? (float)(m3 / pow(m2, 1.5)) : 0.0f;
}

/**
 * Excess kurtosis m4 / m2^2 - 3 over all elements (biased, SciPy default).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_kurtosis(Tensor* a) {
    if (!has_data(a, 1))
        return 0.0f;
    double mean, m2, m3, m4;
    central_moments(a, &mean, &m2, &m3, &m4);
    return m2 > 0.0 ? (float)(m4 / (m2 * m2) - 3.0) : 0.0f;
}

/**
 * Mean of all elements ignoring NaN (0 if all NaN).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_nanmean(Tensor* a) {
    if (!has_data(a, 0))
        return 0.0f;
    double s   = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v == v) {
            s += v;
            cnt++;
        }
    }
    return cnt ? (float)(s / cnt) : 0.0f;
}

/**
 * Sum of all elements ignoring NaN.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_nansum(Tensor* a) {
    if (!has_data(a, 0))
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v == v)
            s += v;
    }
    return (float)s;
}

/** Validate two equal-length 1-D vectors and expose their length, else return 0. */
static int vec_pair(Tensor* a, Tensor* b, int* n) {
    if (!a || !b || a->ndim != 1 || b->ndim != 1 || a->shape[0] != b->shape[0])
        return 0;
    tensor_ensure_executed(a);
    tensor_ensure_executed(b);
    if (!a->data || !b->data)
        return 0;
    *n = a->shape[0];
    return 1;
}

/**
 * Cosine similarity a.b / (|a||b|) of two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_cosine_similarity(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        double x = num_at(a, i), y = num_at(b, i);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    double den = sqrt(na) * sqrt(nb);
    return den > 0.0 ? (float)(dot / den) : 0.0f;
}

/**
 * Euclidean (L2) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_euclidean_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double d = num_at(a, i) - num_at(b, i);
        s += d * d;
    }
    return (float)sqrt(s);
}

/**
 * Manhattan (L1) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_manhattan_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += fabs(num_at(a, i) - num_at(b, i));
    return (float)s;
}

/** Whether a value exists in an ascending-sorted buffer (binary search). */
static int sorted_contains(const double* s, int n, double v) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (s[mid] == v)
            return 1;
        if (s[mid] < v)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return 0;
}

/**
 * Sorted values common to both 1-D tensors (unique).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_intersect1d(Tensor* a, Tensor* b) {
    int na = 0, nb = 0;
    double* ua     = sorted_unique_values(a, &na);
    double* ub     = sorted_unique_values(b, &nb);
    double* out    = ua && ub ? cml_malloc((size_t)(na < nb ? na : nb) * sizeof(double) + 1) : NULL;
    Tensor* result = NULL;
    if (out) {
        int k = 0;
        for (int i = 0, j = 0; i < na && j < nb;) {
            if (ua[i] < ub[j])
                i++;
            else if (ua[i] > ub[j])
                j++;
            else
                out[k++] = ua[i++], j++;
        }
        result = tensor_vec_like(out, k, a);
    }
    cml_free(ua);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Sorted union of the unique values of two 1-D tensors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_union1d(Tensor* a, Tensor* b) {
    int na = 0, nb = 0;
    double* ua     = sorted_unique_values(a, &na);
    double* ub     = sorted_unique_values(b, &nb);
    double* out    = ua && ub ? cml_malloc((size_t)(na + nb) * sizeof(double) + 1) : NULL;
    Tensor* result = NULL;
    if (out) {
        int k = 0, i = 0, j = 0;
        while (i < na || j < nb) {
            double v;
            if (j >= nb || (i < na && ua[i] < ub[j]))
                v = ua[i++];
            else if (i >= na || ub[j] < ua[i])
                v = ub[j++];
            else {
                v = ua[i++];
                j++;
            }
            if (k == 0 || out[k - 1] != v)
                out[k++] = v;
        }
        result = tensor_vec_like(out, k, a);
    }
    cml_free(ua);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Sorted unique values present in a but not in b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_setdiff1d(Tensor* a, Tensor* b) {
    int na = 0, nb = 0;
    double* ua     = sorted_unique_values(a, &na);
    double* ub     = sorted_unique_values(b, &nb);
    double* out    = ua ? cml_malloc((size_t)na * sizeof(double) + 1) : NULL;
    Tensor* result = NULL;
    if (out) {
        int k = 0;
        for (int i = 0; i < na; i++)
            if (!ub || !sorted_contains(ub, nb, ua[i]))
                out[k++] = ua[i];
        result = tensor_vec_like(out, k, a);
    }
    cml_free(ua);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Membership mask (1.0/0.0) the shape of a, marking elements that appear in b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_isin(Tensor* a, Tensor* b) {
    if (!has_data(a, 0))
        return NULL;
    int nb      = 0;
    double* ub  = sorted_unique_values(b, &nb);
    double* out = cml_malloc(a->numel * sizeof(double));
    if (!out) {
        cml_free(ub);
        return NULL;
    }
    for (size_t i = 0; i < a->numel; i++)
        out[i] = (ub && sorted_contains(ub, nb, num_at(a, i))) ? 1.0f : 0.0f;
    Tensor* result = num_store(out, a->shape, a->ndim, a);
    cml_free(ub);
    cml_free(out);
    return result;
}

/**
 * Peak-to-peak range (max - min) over all elements.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_ptp(Tensor* a) {
    if (!has_data(a, 1))
        return 0.0f;
    double lo = num_at(a, 0), hi = lo;
    for (size_t i = 1; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v < lo)
            lo = v;
        if (v > hi)
            hi = v;
    }
    return hi - lo;
}

/**
 * Interquartile range Q3 - Q1 over all elements (linear interpolation).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_iqr(Tensor* a) { return tensor_quantile(a, 0.75f) - tensor_quantile(a, 0.25f); }

/**
 * Most frequent value over all elements (smallest value on ties).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_mode(Tensor* a) {
    int n       = 0;
    double* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    double best    = buf[0];
    int best_count = 1, run = 1;
    for (int i = 1; i < n; i++) {
        run = (buf[i] == buf[i - 1]) ? run + 1 : 1;
        if (run > best_count) {
            best_count = run;
            best       = buf[i];
        }
    }
    cml_free(buf);
    return best;
}

/**
 * Shannon entropy of elements treated as a distribution (normalized to sum 1); base<=0 uses e.
 * @param a (Tensor*)
 * @param base (float)
 * @return (float)
 */
float tensor_entropy(Tensor* a, float base) {
    if (!has_data(a, 1))
        return 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v > 0.0f)
            sum += v;
    }
    if (sum <= 0.0)
        return 0.0f;
    double h = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v > 0.0f) {
            double p = v / sum;
            h -= p * log(p);
        }
    }
    if (base > 0.0f)
        h /= log((double)base);
    return (float)h;
}

/**
 * Geometric mean exp(mean(log x)) over all elements (requires positive values).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_gmean(Tensor* a) {
    if (!has_data(a, 1))
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v <= 0.0f) {
            LOG_ERROR("tensor_gmean: all values must be positive");
            return 0.0f;
        }
        s += log((double)v);
    }
    return (float)exp(s / a->numel);
}

/**
 * Harmonic mean n / sum(1/x) over all elements (requires positive values).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_hmean(Tensor* a) {
    if (!has_data(a, 1))
        return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < a->numel; i++) {
        double v = num_at(a, i);
        if (v <= 0.0f) {
            LOG_ERROR("tensor_hmean: all values must be positive");
            return 0.0f;
        }
        s += 1.0 / v;
    }
    return (float)(a->numel / s);
}

/**
 * Median absolute deviation median(|x - median(x)|) over all elements.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_mad(Tensor* a) {
    int n       = 0;
    double* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    double med = sorted_quantile(buf, n, 0.5f);
    for (int i = 0; i < n; i++)
        buf[i] = fabs(buf[i] - med);
    qsort(buf, n, sizeof(double), value_asc_cmp);
    double mad = sorted_quantile(buf, n, 0.5f);
    cml_free(buf);
    return mad;
}

/**
 * Trimmed mean after discarding a `proportion` fraction of elements from each sorted end.
 * @param a (Tensor*)
 * @param proportion (float)
 * @return (float)
 */
float tensor_trim_mean(Tensor* a, float proportion) {
    if (proportion < 0.0f || proportion >= 0.5f) {
        LOG_ERROR("tensor_trim_mean: proportion must be in [0, 0.5)");
        return 0.0f;
    }
    int n       = 0;
    double* buf = tensor_sorted_values(a, &n);
    if (!buf)
        return 0.0f;
    int cut   = (int)(n * proportion);
    double s  = 0.0;
    int count = 0;
    for (int i = cut; i < n - cut; i++) {
        s += buf[i];
        count++;
    }
    cml_free(buf);
    return count ? (float)(s / count) : 0.0f;
}

/**
 * Standard error of the mean (sample std with ddof=1 divided by sqrt(n)).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_sem(Tensor* a) {
    if (!has_data(a, 2))
        return 0.0f;
    size_t n  = a->numel;
    double mu = 0.0;
    for (size_t i = 0; i < n; i++)
        mu += num_at(a, i);
    mu /= n;
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = num_at(a, i) - mu;
        var += d * d;
    }
    var /= (n - 1);
    return (float)(sqrt(var) / sqrt((double)n));
}

/**
 * Minkowski distance (sum|a-b|^p)^(1/p) between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param p (float)
 * @return (float)
 */
float tensor_minkowski_distance(Tensor* a, Tensor* b, float p) {
    int n;
    if (!vec_pair(a, b, &n) || p <= 0.0f)
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += pow(fabs(num_at(a, i) - num_at(b, i)), p);
    return (float)pow(s, 1.0 / p);
}

/**
 * Chebyshev (L-infinity) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_chebyshev_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    double best = 0.0f;
    for (int i = 0; i < n; i++) {
        double d = fabs(num_at(a, i) - num_at(b, i));
        if (d > best)
            best = d;
    }
    return best;
}

/**
 * Hamming distance (fraction of differing positions) between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_hamming_distance(Tensor* a, Tensor* b) {
    int n;
    if (!vec_pair(a, b, &n))
        return 0.0f;
    int diff = 0;
    for (int i = 0; i < n; i++)
        diff += num_at(a, i) != num_at(b, i);
    return (float)diff / n;
}

/**
 * Mahalanobis distance sqrt((a-b)^T VI (a-b)) with inverse covariance VI [d,d].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param vi (Tensor*)
 * @return (float)
 */
float tensor_mahalanobis_distance(Tensor* a, Tensor* b, Tensor* vi) {
    int n;
    if (!vec_pair(a, b, &n) || !vi || vi->ndim != 2 || vi->shape[0] != n || vi->shape[1] != n) {
        LOG_ERROR("tensor_mahalanobis_distance: need vectors and a matching [d,d] VI");
        return 0.0f;
    }
    tensor_ensure_executed(vi);
    if (!vi->data)
        return 0.0f;
    double* d = cml_malloc((size_t)n * sizeof(double));
    if (!d)
        return 0.0f;
    for (int i = 0; i < n; i++)
        d[i] = num_at(a, i) - num_at(b, i);
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double row = 0.0;
        for (int j = 0; j < n; j++)
            row += (double)d[j] * num_at(vi, (size_t)i * n + j);
        s += row * d[i];
    }
    cml_free(d);
    return (float)sqrt(s > 0.0 ? s : 0.0);
}

typedef struct {
    int label, at;
} CMLLabelAt;

/** Ascending comparator over labels for qsort. */
static int label_at_cmp(const void* x, const void* y) {
    int a = ((const CMLLabelAt*)x)->label, b = ((const CMLLabelAt*)y)->label;
    return (a > b) - (a < b);
}

/**
 * Mean silhouette score of a clustering: x is [samples,features], labels is [samples].
 * @param x (Tensor*)
 * @param labels (Tensor*)
 * @return (float)
 */
float tensor_silhouette_score(Tensor* x, Tensor* labels) {
    if (!x || !labels || x->ndim != 2 || labels->ndim != 1 || labels->shape[0] != x->shape[0]) {
        LOG_ERROR("tensor_silhouette_score: need x [n,d] and labels [n]");
        return 0.0f;
    }
    tensor_ensure_executed(labels);
    int n        = x->shape[0];
    double* dist = num_pairwise(x, x);
    if (!dist)
        return 0.0f;
    int* lab = cml_malloc((size_t)n * sizeof(int));
    if (!lab) {
        cml_free(dist);
        return 0.0f;
    }
    for (int i = 0; i < n; i++)
        lab[i] = (int)(num_at(labels, i) + 0.5f);
    int clusters      = 0;
    int* first        = cml_malloc((size_t)n * sizeof(int));
    int* size         = cml_calloc((size_t)n, sizeof(int));
    double* sum       = cml_malloc((size_t)n * sizeof(double));
    CMLLabelAt* order = cml_malloc((size_t)n * sizeof(CMLLabelAt));
    double total      = 0.0;
    int counted       = 0;
    bool ready        = first && size && sum && order;
    for (int i = 0; ready && i < n; i++)
        order[i] = (CMLLabelAt){lab[i], i};
    if (ready)
        qsort(order, (size_t)n, sizeof(CMLLabelAt), label_at_cmp);
    for (int i = 0; ready && i < n; i++) {
        clusters += i == 0 || order[i].label != order[i - 1].label;
        first[order[i].at] = clusters - 1;
        size[clusters - 1]++;
    }
    for (int i = 0; ready && i < n; i++) {
        int own = first[i];
        if (size[own] < 2)
            continue;
        memset(sum, 0, (size_t)clusters * sizeof(double));
        for (int j = 0; j < n; j++)
            if (j != i)
                sum[first[j]] += dist[(size_t)i * n + j];
        double a = sum[own] / (size[own] - 1), b = INFINITY;
        for (int c = 0; c < clusters; c++)
            if (c != own && sum[c] / size[c] < b)
                b = sum[c] / size[c];
        double denom = a > b ? a : b;
        if (denom > 0.0) {
            total += (b - a) / denom;
            counted++;
        }
    }
    cml_free(first);
    cml_free(size);
    cml_free(sum);
    cml_free(order);
    cml_free(lab);
    cml_free(dist);
    return counted ? (float)(total / counted) : 0.0f;
}

/**
 * k-nearest-neighbor majority-vote prediction of query rows against labeled training rows.
 * @param x_train (Tensor*)
 * @param y_train (Tensor*)
 * @param x_query (Tensor*)
 * @param k (int)
 * @return (Tensor*)
 */
Tensor* tensor_knn_predict(Tensor* x_train, Tensor* y_train, Tensor* x_query, int k) {
    if (!x_train || !y_train || !x_query || x_train->ndim != 2 || x_query->ndim != 2 ||
        y_train->ndim != 1 || x_train->shape[1] != x_query->shape[1] ||
        y_train->shape[0] != x_train->shape[0] || k < 1 || k > x_train->shape[0]) {
        LOG_ERROR("tensor_knn_predict: shape mismatch or invalid k");
        return NULL;
    }
    tensor_ensure_executed(y_train);
    int ntr = x_train->shape[0], nq = x_query->shape[0];
    double* dist = num_pairwise(x_query, x_train);
    if (!dist)
        return NULL;
    int* idx    = cml_malloc((size_t)ntr * sizeof(int));
    double* out = cml_malloc((size_t)nq * sizeof(double));
    if (!idx || !out) {
        cml_free(idx);
        cml_free(out);
        cml_free(dist);
        return NULL;
    }
    for (int q = 0; q < nq; q++) {
        for (int i = 0; i < ntr; i++)
            idx[i] = i;
        for (int a = 0; a < k; a++) {
            int best = a;
            for (int b = a + 1; b < ntr; b++)
                if (dist[(size_t)q * ntr + idx[b]] < dist[(size_t)q * ntr + idx[best]])
                    best = b;
            int t     = idx[a];
            idx[a]    = idx[best];
            idx[best] = t;
        }
        double best_lab = 0.0f;
        int best_count  = -1;
        for (int a = 0; a < k; a++) {
            double cand = num_at(y_train, idx[a]);
            int cnt     = 0;
            for (int b = 0; b < k; b++)
                if (num_at(y_train, idx[b]) == cand)
                    cnt++;
            if (cnt > best_count || (cnt == best_count && cand < best_lab)) {
                best_count = cnt;
                best_lab   = cand;
            }
        }
        out[q] = best_lab;
    }
    cml_free(idx);
    cml_free(dist);
    Tensor* result = tensor_vec_like(out, nq, y_train);
    cml_free(out);
    return result;
}

/**
 * Zero-mean, unit-variance x along dim (population variance); a constant slice becomes zeros.
 * @param x (Tensor*) floating point
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* standardize(Tensor* x, int dim) {
    Tensor* mu = uop_mean_dim(x, dim, true);
    Tensor* d  = uop_sub(x, mu);
    Tensor* v  = d ? uop_mean_dim(uop_square(d), dim, true) : NULL;
    if (!v)
        return NULL;
    double eps    = x->dtype == DTYPE_FLOAT64 ? DBL_EPSILON : FLT_EPSILON;
    eps           = x->dtype == DTYPE_FLOAT16 || x->dtype == DTYPE_BFLOAT16 ? 1e-2 : eps;
    Tensor* one   = uop_fill_ex(v->shape, v->ndim, 1.0f, v->dtype, v->device);
    Tensor* floor = num_scale(uop_square(mu), 100.0 * eps * eps);
    Tensor* some  = uop_cmpgt(v, floor);
    Tensor* sd    = uop_sqrt(uop_where(&(WhereParams){some, v, one}));
    return some && sd ? uop_mul(uop_div(d, sd), uop_cast(some, x->dtype)) : NULL;
}

/**
 * Divide num by den where den is positive and give zeros elsewhere.
 * @param num (Tensor*)
 * @param den (Tensor*) broadcastable to num
 * @return (Tensor*)
 */
static Tensor* divide_positive(Tensor* num, Tensor* den) {
    if (!num || !den)
        return NULL;
    Tensor* zero = uop_fill_ex(den->shape, den->ndim, 0.0f, den->dtype, den->device);
    Tensor* one  = uop_fill_ex(den->shape, den->ndim, 1.0f, den->dtype, den->device);
    Tensor* some = uop_cmpgt(den, zero);
    Tensor* safe = uop_where(&(WhereParams){some, den, one});
    return some && safe ? uop_mul(uop_div(num, safe), uop_cast(some, num->dtype)) : NULL;
}

/**
 * True when x is a non-empty matrix, logging on behalf of op otherwise.
 * @param x (Tensor*)
 * @param op (const char*)
 * @return (bool)
 */
static bool is_matrix(Tensor* x, const char* op) {
    if (x && x->ndim == 2 && x->numel > 0)
        return true;
    LOG_ERROR("%s: input must be a non-empty 2D matrix", op);
    return false;
}

/**
 * True when x is a non-empty vector, logging on behalf of op otherwise.
 * @param x (Tensor*)
 * @param op (const char*)
 * @return (bool)
 */
static bool is_vector(Tensor* x, const char* op) {
    if (x && x->ndim == 1 && x->numel > 0)
        return true;
    LOG_ERROR("%s: input must be a non-empty 1-D tensor", op);
    return false;
}

/**
 * Covariance matrix [v,v] of a 2D [v,obs] (rowvar true) or [obs,v] input; normalized by obs-1.
 * @param a (Tensor*)
 * @param rowvar (bool)
 * @return (Tensor*)
 */
Tensor* tensor_cov(Tensor* a, bool rowvar) {
    if (!is_matrix(a, "tensor_cov"))
        return NULL;
    int obs = a->shape[rowvar ? 1 : 0];
    if (obs < 2) {
        LOG_ERROR("tensor_cov: need at least 2 observations");
        return NULL;
    }
    Tensor* x = num_float(a);
    x         = x && !rowvar ? num_t(x) : x;
    x         = x ? uop_sub(x, uop_mean_dim(x, 1, true)) : NULL;
    return x ? num_scale(uop_matmul(x, num_t(x)), 1.0 / (obs - 1)) : NULL;
}

/**
 * Pearson correlation matrix [v,v], the covariance normalized to unit diagonal.
 * @param a (Tensor*)
 * @param rowvar (bool)
 * @return (Tensor*)
 */
Tensor* tensor_corrcoef(Tensor* a, bool rowvar) {
    if (!is_matrix(a, "tensor_corrcoef"))
        return NULL;
    int obs = a->shape[rowvar ? 1 : 0];
    if (obs < 2) {
        LOG_ERROR("tensor_corrcoef: need at least 2 observations");
        return NULL;
    }
    Tensor* x = num_float(a);
    x         = x && !rowvar ? num_t(x) : x;
    x         = x ? standardize(x, 1) : NULL;
    return x ? uop_clamp(num_scale(uop_matmul(x, num_t(x)), 1.0 / obs), -1.0f, 1.0f) : NULL;
}

/**
 * n-th discrete difference of a 1-D tensor (out[i]=a[i+1]-a[i], applied n times).
 * @param a (Tensor*)
 * @param n (int)
 * @return (Tensor*)
 */
Tensor* tensor_diff(Tensor* a, int n) {
    if (!is_vector(a, "tensor_diff") || n < 0)
        return NULL;
    double none = 0.0;
    int zero    = 0;
    if (n >= a->shape[0])
        return num_store(&none, &zero, 1, a);
    Tensor* t = n == 0 ? uop_reshape_to(a, a->shape, 1) : a;
    for (; n > 0 && t; n--)
        t = uop_sub(num_range(t, 0, 1, t->shape[0]), num_range(t, 0, 0, t->shape[0] - 1));
    return t;
}

/**
 * Tile a 1-D tensor `reps` times end to end, returning [len(a)*reps].
 * @param a (Tensor*)
 * @param reps (int)
 * @return (Tensor*)
 */
Tensor* tensor_tile(Tensor* a, int reps) {
    if (!is_vector(a, "tensor_tile") || reps < 0)
        return NULL;
    double none = 0.0;
    int zero    = 0;
    return reps == 0 ? num_store(&none, &zero, 1, a) : uop_tile(a, &reps, 1);
}

/**
 * Least-squares polynomial fit of degree `deg`; coefficients [deg+1], highest power first.
 * @param x (Tensor*)
 * @param y (Tensor*)
 * @param deg (int)
 * @return (Tensor*)
 */
Tensor* tensor_polyfit(Tensor* x, Tensor* y, int deg) {
    if (!x || !y || x->ndim != 1 || y->ndim != 1 || x->shape[0] != y->shape[0] || deg < 0) {
        LOG_ERROR("tensor_polyfit: x,y must be 1-D of equal length and deg>=0");
        return NULL;
    }
    Tensor* powers = tensor_vander(num_float(x), deg + 1, false);
    return powers ? tensor_lstsq(powers, y) : NULL;
}

/**
 * Evaluate a polynomial (coefficients highest power first) at each element of x (Horner).
 * @param coeffs (Tensor*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_polyval(Tensor* coeffs, Tensor* x) {
    if (!is_vector(coeffs, "tensor_polyval") || !x || !(x = num_float(x)))
        return NULL;
    Tensor* c   = coeffs->dtype == x->dtype ? coeffs : uop_cast(coeffs, x->dtype);
    Tensor* acc = uop_fill_ex(x->shape, x->ndim, 0.0f, x->dtype, x->device);
    for (int i = 0; i < coeffs->shape[0] && c && acc; i++) {
        acc = i == 0 ? acc : uop_mul(acc, x);
        acc = uop_add(acc, num_range(c, 0, i, i + 1));
    }
    return c ? acc : NULL;
}

/**
 * Element-wise z-score (x-mean)/std over all elements (population std, ddof=0).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_zscore(Tensor* a) {
    if (!a || a->numel == 0 || !(a = num_float(a)))
        return NULL;
    int flat  = (int)a->numel;
    Tensor* z = uop_reshape_to(a, &flat, 1);
    z         = z ? standardize(z, 0) : NULL;
    return z ? uop_reshape_to(z, a->shape, a->ndim) : NULL;
}

/**
 * Per-column standardization (x-mean)/std of a 2D [samples,features] matrix (population std).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_standard_scale(Tensor* x) {
    if (!is_matrix(x, "tensor_standard_scale") || !(x = num_float(x)))
        return NULL;
    return standardize(x, 0);
}

/**
 * Per-column min-max scaling to [0,1] of a 2D [samples,features] matrix.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_minmax_scale(Tensor* x) {
    if (!is_matrix(x, "tensor_minmax_scale") || !(x = num_float(x)))
        return NULL;
    Tensor* neg = uop_neg(x);
    Tensor* lo  = neg ? uop_neg(uop_max_reduce_dim(neg, 0, true)) : NULL;
    return lo ? divide_positive(uop_sub(x, lo), uop_sub(uop_max_reduce_dim(x, 0, true), lo)) : NULL;
}

/**
 * Linear-interpolated q-quantile along axis 0 of an ascending-sorted tensor, keeping the axis.
 * @param sorted (Tensor*)
 * @param q (double)
 * @return (Tensor*)
 */
static Tensor* sorted_quantile_axis0(Tensor* sorted, double q) {
    int n      = sorted->shape[0];
    double pos = q * (n - 1);
    int lo     = (int)pos < n - 1 ? (int)pos : n - 1;
    Tensor* a  = num_range(sorted, 0, lo, lo + 1);
    if (pos == lo)
        return a;
    Tensor* step = uop_sub(num_range(sorted, 0, lo + 1, lo + 2), a);
    return uop_add(a, num_scale(step, pos - lo));
}

/**
 * Per-column robust scaling (x-median)/IQR of a 2D [samples,features] matrix.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_robust_scale(Tensor* x) {
    if (!is_matrix(x, "tensor_robust_scale") || !(x = num_float(x)))
        return NULL;
    Tensor* s = uop_sort(x, 0, false);
    if (!s)
        return NULL;
    Tensor* iqr = uop_sub(sorted_quantile_axis0(s, 0.75), sorted_quantile_axis0(s, 0.25));
    return divide_positive(uop_sub(x, sorted_quantile_axis0(s, 0.5)), iqr);
}

/**
 * Compute the float64 L2 norm of x along dim, kept as size 1; a zero norm gets a zero gradient.
 * @param x (Tensor*)
 * @param dim (int) - negative for all elements
 * @return (Tensor*)
 */
static Tensor* l2_norm(Tensor* x, int dim) {
    Tensor* sq = x ? uop_square(uop_cast(x, DTYPE_FLOAT64)) : NULL;
    return num_safe_sqrt(!sq ? NULL : (dim < 0 ? num_sum_all(sq) : uop_sum_dim(sq, dim, true)));
}

/**
 * Per-row L2 normalization of a 2D [samples,features] matrix (zero rows stay zero).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_normalize_l2(Tensor* x) {
    if (!is_matrix(x, "tensor_normalize_l2") || !(x = num_float(x)))
        return NULL;
    Tensor* wide = uop_cast(x, DTYPE_FLOAT64);
    Tensor* out  = divide_positive(wide, l2_norm(x, 1));
    return out ? uop_cast(out, x->dtype) : NULL;
}

/**
 * Scale a tensor so its global L2 norm does not exceed max_norm (unchanged if already within).
 * @param a (Tensor*)
 * @param max_norm (float)
 * @return (Tensor*)
 */
Tensor* tensor_clip_by_norm(Tensor* a, float max_norm) {
    if (!a || !(max_norm > 0.0f) || a->numel == 0) {
        LOG_ERROR("tensor_clip_by_norm: need a non-empty tensor and max_norm>0");
        return NULL;
    }
    a            = num_float(a);
    Tensor* norm = l2_norm(a, -1);
    if (!norm)
        return NULL;
    Tensor* cap   = uop_fill_ex(norm->shape, norm->ndim, max_norm, norm->dtype, norm->device);
    Tensor* scale = uop_div(cap, uop_max(norm, cap));
    Tensor* out   = scale ? uop_mul(uop_cast(a, DTYPE_FLOAT64), scale) : NULL;
    return out ? uop_cast(out, a->dtype) : NULL;
}

/**
 * Principal component analysis of a 2D [samples,features] matrix via covariance eigendecomposition.
 * @param x (Tensor*)
 * @param n_components (int)
 * @return (PCAResult)
 */
PCAResult tensor_pca(Tensor* x, int n_components) {
    PCAResult out = {NULL, NULL, NULL};
    if (!is_matrix(x, "tensor_pca") || n_components < 1 || n_components > x->shape[1] ||
        !(x = num_float(x))) {
        LOG_ERROR("tensor_pca: need a 2D matrix and 1 <= n_components <= features");
        return out;
    }
    int d         = x->shape[1];
    Tensor* cov   = tensor_cov(x, false);
    EigResult eig = {NULL, NULL};
    int* top      = cml_malloc((size_t)n_components * sizeof(int));
    if (cov && top)
        eig = tensor_eigh(cov);
    for (int i = 0; top && i < n_components; i++)
        top[i] = d - 1 - i;
    if (eig.values && eig.vectors && top) {
        Tensor* total = num_sum_all(uop_relu(eig.values));
        Tensor* basis = uop_index_select(eig.vectors, 1, top, n_components);
        out.explained_variance_ratio =
            divide_positive(uop_index_select(eig.values, 0, top, n_components), total);
        out.components  = num_t(basis);
        out.transformed = uop_matmul(uop_sub(x, uop_mean_dim(x, 0, true)), basis);
    }
    cml_free(top);
    return out;
}

/**
 * Lloyd's k-means on a 2D [samples,features] matrix with deterministic first-k initialization.
 * @param x (Tensor*)
 * @param k (int)
 * @param max_iter (int)
 * @return (KMeansResult)
 */
KMeansResult tensor_kmeans(Tensor* x, int k, int max_iter) {
    KMeansResult result = {NULL, NULL, 0.0f};
    if (!x || x->ndim != 2 || k < 1 || k > x->shape[0]) {
        LOG_ERROR("tensor_kmeans: need a 2D matrix and 1 <= k <= samples");
        return result;
    }
    int ns = x->shape[0], d = x->shape[1], shape[] = {k, d};
    double* data   = num_load(x);
    double* cent   = cml_calloc((size_t)k * d + 1, sizeof(double));
    double* labels = cml_calloc((size_t)ns, sizeof(double));
    double* sum    = cml_malloc(((size_t)k * d + 1) * sizeof(double));
    int* counts    = cml_malloc((size_t)k * sizeof(int));
    bool ok        = data && cent && labels && sum && counts;
    if (ok)
        memcpy(cent, data, (size_t)k * d * sizeof(double));
    bool changed   = ok;
    double inertia = 0.0;
    for (int iter = 0, last = max_iter < 1 ? 100 : max_iter; changed && iter < last; iter++) {
        changed = false;
        memset(sum, 0, (size_t)k * d * sizeof(double));
        memset(counts, 0, (size_t)k * sizeof(int));
        for (int i = 0; i < ns; i++) {
            const double* row = data + (size_t)i * d;
            double nearest    = INFINITY;
            int best          = 0;
            for (int c = 0; c < k; c++) {
                double dist = 0.0;
                for (int j = 0; j < d; j++) {
                    double diff = row[j] - cent[(size_t)c * d + j];
                    dist += diff * diff;
                }
                if (dist < nearest) {
                    nearest = dist;
                    best    = c;
                }
            }
            changed |= iter == 0 || labels[i] != best;
            labels[i] = best;
            counts[best]++;
            for (int j = 0; j < d; j++)
                sum[(size_t)best * d + j] += row[j];
        }
        for (int c = 0; c < k; c++)
            for (int j = 0; counts[c] > 0 && j < d; j++)
                cent[(size_t)c * d + j] = sum[(size_t)c * d + j] / counts[c];
    }
    for (int i = 0; ok && i < ns; i++)
        for (int j = 0; j < d; j++) {
            double diff = data[(size_t)i * d + j] - cent[(size_t)labels[i] * d + j];
            inertia += diff * diff;
        }
    Tensor* ref = ok ? num_float(x) : NULL;
    if (ref) {
        result.centroids = num_store(cent, shape, 2, ref);
        result.labels    = num_store(labels, &ns, 1, ref);
        result.inertia   = (float)inertia;
    }
    cml_free(data);
    cml_free(cent);
    cml_free(labels);
    cml_free(sum);
    cml_free(counts);
    return result;
}

/**
 * Rolling window sum of a 1-D tensor, returning [n-window+1].
 * @param a (Tensor*)
 * @param window (int)
 * @return (Tensor*)
 */
Tensor* tensor_rolling_sum(Tensor* a, int window) {
    if (!a || a->ndim != 1 || window < 1 || window > a->shape[0]) {
        LOG_ERROR("tensor_rolling_sum: need a 1-D tensor and 1 <= window <= length");
        return NULL;
    }
    int n = a->shape[0], keep = n - window + 1, blocks = (n + window - 1) / window;
    if (window < 32 || !cml_dtype_is_float(a->dtype)) {
        Tensor* w = uop_unfold(a, window, 1);
        return w ? uop_sum_dim(w, 1, false) : NULL;
    }
    int flat = blocks * window, grid[] = {blocks, window}, tail[] = {0, flat - n};
    Tensor* wide = uop_cast(a, DTYPE_FLOAT64);
    Tensor* x    = flat > n ? uop_pad(wide, tail, 1, 0.0f) : wide;
    x            = x ? uop_reshape_to(x, grid, 2) : NULL;
    Tensor* pre  = x ? uop_cumsum(x, 1) : NULL;
    Tensor* suf  = x ? uop_flip(uop_cumsum(uop_flip(x, 1), 1), 1) : NULL;
    double* skip = cml_malloc((size_t)keep * sizeof(double));
    if (!pre || !suf || !skip) {
        cml_free(skip);
        return NULL;
    }
    for (int i = 0; i < keep; i++)
        skip[i] = i % window == 0;
    Tensor* mask = uop_cast(num_const(skip, &keep, 1, wide), DTYPE_BOOL);
    Tensor* zero = uop_fill_ex(&keep, 1, 0.0f, DTYPE_FLOAT64, a->device);
    cml_free(skip);
    pre = num_range(uop_reshape_to(pre, &flat, 1), 0, window - 1, n);
    suf = num_range(uop_reshape_to(suf, &flat, 1), 0, 0, keep);
    suf = uop_where(&(WhereParams){mask, zero, suf});
    return pre && suf ? uop_cast(uop_add(pre, suf), a->dtype) : NULL;
}

/**
 * Rolling window mean of a 1-D tensor, returning [n-window+1].
 * @param a (Tensor*)
 * @param window (int)
 * @return (Tensor*)
 */
Tensor* tensor_rolling_mean(Tensor* a, int window) {
    Tensor* s = a ? tensor_rolling_sum(num_float(a), window) : NULL;
    return s ? num_scale(s, 1.0 / window) : NULL;
}

/**
 * Running maximum or minimum over the flattened tensor, in its own shape.
 * @param a (Tensor*)
 * @param run (Tensor* (*)(Tensor*, int))
 * @return (Tensor*)
 */
static Tensor* running_extremum(Tensor* a, Tensor* (*run)(Tensor*, int)) {
    int flat  = a ? (int)a->numel : 0;
    Tensor* t = flat > 0 ? run(uop_reshape_to(a, &flat, 1), 0) : NULL;
    return t ? uop_reshape_to(t, a->shape, a->ndim) : NULL;
}

/**
 * Cumulative maximum over all elements (flattened), same shape as input.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cummax(Tensor* a) { return running_extremum(a, uop_cummax); }

/**
 * Cumulative minimum over all elements (flattened), same shape as input.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cummin(Tensor* a) { return running_extremum(a, uop_cummin); }

typedef struct {
    double (*f)(double);
    double (*df)(double);
} ScalarMap;

/** Digamma: reflection for negatives, recurrence up to 10, then the asymptotic series. */
static double digamma_f64(double x) {
    if (x <= 0.0 && x == floor(x))
        return NAN;
    if (x < 0.0)
        return digamma_f64(1.0 - x) - M_PI / tan(M_PI * x);
    double r = 0.0;
    for (; x < 10.0; x += 1.0)
        r -= 1.0 / x;
    double f = 1.0 / (x * x);
    return r + log(x) - 0.5 / x -
           f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
}

/** Trigamma, the derivative of digamma, by the same three steps. */
static double trigamma_f64(double x) {
    if (x <= 0.0 && x == floor(x))
        return INFINITY;
    if (x < 0.0) {
        double s = sin(M_PI * x);
        return M_PI * M_PI / (s * s) - trigamma_f64(1.0 - x);
    }
    double r = 0.0;
    for (; x < 10.0; x += 1.0)
        r += 1.0 / (x * x);
    double f = 1.0 / (x * x);
    return r + 1.0 / x + 0.5 * f +
           f / x * (1.0 / 6 - f * (1.0 / 30 - f * (1.0 / 42 - f * (1.0 / 30 - f * 5.0 / 66))));
}

/**
 * Host forward of an element-wise scalar function.
 * @param ctx (CMLAutogradContext*)
 * @param in (Tensor**)
 * @param n (int)
 * @param map (void*) const ScalarMap*
 * @return (Tensor*)
 */
static Tensor* scalar_map_forward(CMLAutogradContext* ctx, Tensor** in, int n, void* map) {
    (void)n;
    double* x = num_load(in[0]);
    cml_autograd_ctx_save(ctx, in, 1);
    for (size_t i = 0; x && i < in[0]->numel; i++)
        x[i] = ((const ScalarMap*)map)->f(x[i]);
    Tensor* out = num_store(x, in[0]->shape, in[0]->ndim, in[0]);
    cml_free(x);
    return out;
}

/**
 * Host backward of an element-wise scalar function: gradient times the derivative.
 * @param ctx (CMLAutogradContext*)
 * @param grad (Tensor*)
 * @param grads (Tensor**)
 * @param n (int)
 * @param map (void*) const ScalarMap*
 * @return (void)
 */
static void scalar_map_backward(CMLAutogradContext* ctx, Tensor* grad, Tensor** grads, int n,
                                void* map) {
    int count  = 0;
    Tensor* in = cml_autograd_ctx_saved(ctx, &count)[0];
    double *x = num_load(in), *g = num_load(grad);
    (void)n;
    for (size_t i = 0; x && g && i < in->numel; i++)
        x[i] = g[i] * ((const ScalarMap*)map)->df(x[i]);
    grads[0] = g ? num_store(x, in->shape, in->ndim, in) : NULL;
    cml_free(x);
    cml_free(g);
}

/**
 * Apply a scalar function with a known derivative to every element.
 * @param a (Tensor*)
 * @param map (const ScalarMap*)
 * @return (Tensor*)
 */
static Tensor* scalar_map(Tensor* a, const ScalarMap* map) {
    a = num_float(a);
    return a ? num_host_op(scalar_map_forward, scalar_map_backward, &a, 1, (void*)map) : NULL;
}

/**
 * Complementary error function erfc applied element-wise (lazy, via uop_erfc).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_erfc(Tensor* a) { return uop_erfc(a); }

/**
 * Natural log of the absolute gamma function applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_lgamma(Tensor* a) {
    static const ScalarMap map = {lgamma, digamma_f64};
    return scalar_map(a, &map);
}

/**
 * Digamma (psi) function applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_digamma(Tensor* a) {
    static const ScalarMap map = {digamma_f64, trigamma_f64};
    return scalar_map(a, &map);
}

/**
 * Logit log(p/(1-p)) applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_logit(Tensor* a) {
    a            = num_float(a);
    Tensor* one  = a ? uop_fill_ex(a->shape, a->ndim, 1.0f, a->dtype, a->device) : NULL;
    Tensor* odds = one ? uop_div(a, uop_sub(one, a)) : NULL;
    return odds ? uop_log(odds) : NULL;
}

/**
 * Replace NaN with 0 and +/-infinity with +/- the largest finite float, element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_nan_to_num(Tensor* a) {
    if (!a)
        return NULL;
    if (!cml_dtype_is_float(a->dtype))
        return uop_reshape_to(a, a->shape, a->ndim);
    Tensor* zero = uop_fill_ex(a->shape, a->ndim, 0.0f, a->dtype, a->device);
    Tensor* real = uop_clamp(a, -FLT_MAX, FLT_MAX);
    Tensor* bad  = uop_isnan(a);
    return bad && real && zero ? uop_where(&(WhereParams){bad, zero, real}) : NULL;
}

/**
 * Exponentially weighted moving average of a 1-D tensor (y[i]=alpha*x[i]+(1-alpha)*y[i-1]).
 * @param a (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* tensor_ewma(Tensor* a, float alpha) {
    if (!a || a->ndim != 1 || a->numel == 0 || !(alpha > 0.0f && alpha <= 1.0f)) {
        LOG_ERROR("tensor_ewma: need a non-empty 1-D tensor and alpha in (0,1]");
        return NULL;
    }
    a          = num_float(a);
    double num = alpha, den[2] = {1.0, (double)alpha - 1.0};
    int one = 1, two = 2;
    double* gain = a ? cml_malloc(a->numel * sizeof(double)) : NULL;
    if (!gain)
        return NULL;
    for (size_t i = 0; i < a->numel; i++)
        gain[i] = i == 0 ? 1.0 / alpha : 1.0;
    Tensor* x = uop_mul(a, num_const(gain, a->shape, 1, a));
    cml_free(gain);
    return x ? num_filter(num_const(&num, &one, 1, a), num_const(den, &two, 1, a), x) : NULL;
}

/**
 * Remove a trend from a 1-D tensor: type 0 subtracts the mean, type 1 subtracts a fitted line.
 * @param y (Tensor*)
 * @param type (int)
 * @return (Tensor*)
 */
Tensor* tensor_detrend(Tensor* y, int type) {
    if (!is_vector(y, "tensor_detrend") || !(y = num_float(y)))
        return NULL;
    int n       = y->shape[0];
    Tensor* out = uop_sub(y, uop_mean_dim(y, 0, true));
    if (type == 0 || n < 2 || !out)
        return out;
    double* t = cml_malloc((size_t)n * sizeof(double));
    double ss = (double)n * ((double)n * n - 1.0) / 12.0;
    if (!t)
        return NULL;
    for (int i = 0; i < n; i++)
        t[i] = (i - 0.5 * (n - 1)) / sqrt(ss);
    Tensor* axis = num_const(t, &n, 1, y);
    cml_free(t);
    Tensor* slope = axis ? num_sum_all(uop_mul(out, axis)) : NULL;
    return slope ? uop_sub(out, uop_mul(axis, slope)) : NULL;
}

/**
 * Winsorize all elements, clamping the lowest/highest fractions to the kept boundary values.
 * @param a (Tensor*)
 * @param lower (float)
 * @param upper (float)
 * @return (Tensor*)
 */
Tensor* tensor_winsorize(Tensor* a, float lower, float upper) {
    if (!a || a->numel == 0 || !(lower >= 0.0f && upper >= 0.0f && lower + upper < 1.0f)) {
        LOG_ERROR("tensor_winsorize: need lower, upper >= 0 and lower + upper < 1");
        return NULL;
    }
    int n = (int)a->numel, lo = (int)(n * lower), hi = n - 1 - (int)(n * upper);
    if (lo > hi) {
        lo = 0;
        hi = n - 1;
    }
    Tensor* flat   = uop_reshape_to(a, &n, 1);
    Tensor* sorted = flat ? uop_sort(flat, 0, false) : NULL;
    if (!sorted)
        return NULL;
    Tensor* out = uop_minimum(uop_max(flat, num_range(sorted, 0, lo, lo + 1)),
                              num_range(sorted, 0, hi, hi + 1));
    return out ? uop_reshape_to(out, a->shape, a->ndim) : NULL;
}

typedef struct {
    int mode;
    double *acc, *count;
    const double* val;
} ScatterReduceJob;

/**
 * Fold one run of source values into their targets in index order.
 * @param user (void*) - ScatterReduceJob
 * @param at (const int*) - index of each cell, negative to skip it
 * @param into (size_t) - offset of the run in the target
 * @param from (size_t) - offset of the run in the source
 * @param along (size_t) - target stride of the indexed dim
 * @param step (size_t) - target stride of the run
 * @param n (size_t)
 * @return (void)
 */
static void scatter_reduce_visit(void* user, const int* at, size_t into, size_t from, size_t along,
                                 size_t step, size_t n) {
    const ScatterReduceJob j = *(const ScatterReduceJob*)user;
#define FOLD(STMT)                                                                                 \
    for (size_t i = 0; i < n; i++) {                                                               \
        if (at[i] < 0)                                                                             \
            continue;                                                                              \
        size_t cell = into + i * step + (size_t)at[i] * along;                                     \
        double *a = &j.acc[cell], v = j.val[from + i];                                             \
        STMT;                                                                                      \
    }                                                                                              \
    break;
    switch (j.mode) {
    case SCATTER_REDUCE_PROD:
        FOLD(*a = v != v ? v : *a * v)
    case SCATTER_REDUCE_AMAX:
        FOLD(*a = v > *a ? v : *a)
    case SCATTER_REDUCE_AMIN:
        FOLD(*a = v < *a ? v : *a)
    case SCATTER_REDUCE_MEAN:
        for (size_t i = 0; i < n; i++)
            if (at[i] >= 0)
                j.count[into + i * step + (size_t)at[i] * along] += 1.0;
        __attribute__((fallthrough));
    default:
        FOLD(*a += v)
    }
#undef FOLD
}

/**
 * Host forward of scatter_reduce over {self, index, src}.
 * @param ctx (CMLAutogradContext*)
 * @param in (Tensor**)
 * @param n (int)
 * @param user (void*) dim * 8 + mode
 * @return (Tensor*)
 */
static Tensor* scatter_reduce_forward(CMLAutogradContext* ctx, Tensor** in, int n, void* user) {
    int dim = (int)((intptr_t)user / 8), mode = (int)((intptr_t)user % 8);
    Tensor *self = in[0], *index = in[1], *src = in[2], *out = NULL;
    bool mean   = mode == SCATTER_REDUCE_MEAN;
    double *acc = num_load(self), *val = num_load(src);
    double* count = mean ? cml_malloc((self->numel + 1) * sizeof(double)) : NULL;
    if (acc && val && (count || !mean) && num_ready(index)) {
        for (size_t i = 0; mean && i < self->numel; i++)
            count[i] = 1.0;
        ScatterReduceJob job = {mode, acc, count, val};
        cml_index_walk(index, dim, self->shape, src->shape, CML_INDEX_SKIP, true,
                       scatter_reduce_visit, &job);
        for (size_t i = 0; mean && i < self->numel; i++)
            acc[i] /= count[i];
        out = num_store(acc, self->shape, self->ndim, self);
    }
    if (out) {
        Tensor* keep[] = {self, index, src, out};
        cml_autograd_ctx_save(ctx, keep, 4);
    }
    (void)n;
    cml_free(acc);
    cml_free(val);
    cml_free(count);
    return out;
}

typedef struct {
    int mode;
    bool share;
    const double *g, *v, *y;
    double *w, *zeros, *gv;
} ScatterReduceGradJob;

/**
 * Collect one run into the per-target weights, or once `share` is set hand out its gradients.
 * @param user (void*) - ScatterReduceGradJob
 * @param at (const int*) - index of each cell, negative to skip it
 * @param into (size_t) - offset of the run in the target
 * @param from (size_t) - offset of the run in the source
 * @param along (size_t) - target stride of the indexed dim
 * @param step (size_t) - target stride of the run
 * @param n (size_t)
 * @return (void)
 */
static void scatter_reduce_grad_visit(void* user, const int* at, size_t into, size_t from,
                                      size_t along, size_t step, size_t n) {
    const ScatterReduceGradJob j = *(const ScatterReduceGradJob*)user;
    bool extreme                 = j.mode == SCATTER_REDUCE_AMAX || j.mode == SCATTER_REDUCE_AMIN;
    bool prod = j.mode == SCATTER_REDUCE_PROD, mean = j.mode == SCATTER_REDUCE_MEAN;
    for (size_t i = 0; i < n; i++) {
        if (at[i] < 0)
            continue;
        size_t t = into + i * step + (size_t)at[i] * along;
        double x = prod || extreme ? j.v[from + i] : 0.0;
        if (prod && j.share) {
            double all = j.g[t] * j.w[t], z = j.zeros[t];
            j.gv[from + i] += x == 0.0 ? (z == 1.0) * all : (z == 0.0) * all / x;
        } else if (prod) {
            j.zeros[t] += x == 0.0;
            j.w[t] *= x == 0.0 ? 1.0 : x;
        } else if (!j.share) {
            j.w[t] += extreme ? x == j.y[t] : mean;
        } else if (!extreme || x == j.y[t]) {
            j.gv[from + i] += j.g[t] / j.w[t];
        }
    }
}

/**
 * Compute the scatter_reduce gradients for self and src; tied extremes share the gradient.
 * @param ctx (CMLAutogradContext*)
 * @param grad (Tensor*)
 * @param grads (Tensor**)
 * @param n (int)
 * @param user (void*) dim * 8 + mode
 * @return (void)
 */
static void scatter_reduce_backward(CMLAutogradContext* ctx, Tensor* grad, Tensor** grads, int n,
                                    void* user) {
    int dim = (int)((intptr_t)user / 8), mode = (int)((intptr_t)user % 8);
    int kept     = 0;
    Tensor** t   = cml_autograd_ctx_saved(ctx, &kept);
    Tensor *self = t[0], *index = t[1], *src = t[2];
    bool prod    = mode == SCATTER_REDUCE_PROD;
    bool extreme = mode == SCATTER_REDUCE_AMAX || mode == SCATTER_REDUCE_AMIN;
    bool values  = prod || extreme;
    double *g = num_load(grad), *a = values ? num_load(self) : NULL;
    double *v = values ? num_load(src) : NULL, *y = extreme ? num_load(t[3]) : NULL;
    double* ga    = cml_malloc((self->numel + 1) * sizeof(double));
    double* gv    = cml_calloc(src->numel + 1, sizeof(double));
    double* w     = cml_malloc((self->numel + 1) * sizeof(double));
    double* zeros = prod ? cml_malloc((self->numel + 1) * sizeof(double)) : NULL;
    bool ok = g && ga && gv && w && num_ready(index) && (!values || (a && v)) && (!extreme || y) &&
              (!prod || zeros);
    ScatterReduceGradJob job = {mode, false, g, v, y, w, zeros, gv};
    if (ok && prod) {
        for (size_t i = 0; i < self->numel; i++) {
            zeros[i] = a[i] == 0.0;
            w[i]     = a[i] == 0.0 ? 1.0 : a[i];
        }
        cml_index_walk(index, dim, self->shape, src->shape, CML_INDEX_SKIP, true,
                       scatter_reduce_grad_visit, &job);
        for (size_t i = 0; i < self->numel; i++)
            ga[i] = a[i] == 0.0 ? (zeros[i] == 1.0) * g[i] * w[i]
                                : (zeros[i] == 0.0) * g[i] * w[i] / a[i];
    } else if (ok) {
        for (size_t i = 0; i < self->numel; i++)
            w[i] = !extreme || a[i] == y[i];
        cml_index_walk(index, dim, self->shape, src->shape, CML_INDEX_SKIP, true,
                       scatter_reduce_grad_visit, &job);
        for (size_t i = 0; i < self->numel; i++)
            ga[i] = !extreme || a[i] == y[i] ? g[i] / w[i] : 0.0;
    }
    job.share = true;
    if (ok)
        cml_index_walk(index, dim, self->shape, src->shape, CML_INDEX_SKIP, true,
                       scatter_reduce_grad_visit, &job);
    (void)n;
    grads[0] = ok ? num_store(ga, self->shape, self->ndim, self) : NULL;
    grads[2] = ok ? num_store(gv, src->shape, src->ndim, src) : NULL;
    cml_free(g);
    cml_free(a);
    cml_free(v);
    cml_free(y);
    cml_free(ga);
    cml_free(gv);
    cml_free(w);
    cml_free(zeros);
}

/**
 * Reduce src into a copy of self along dim at the given indices; NULL on failure.
 * @param self (Tensor*)
 * @param dim (int)
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @param mode (ScatterReduceMode)
 * @return (Tensor*)
 */
Tensor* tensor_scatter_reduce(Tensor* self, int dim, Tensor* index, Tensor* src,
                              ScatterReduceMode mode) {
    if (!self || !index || !src)
        return NULL;
    dim = dim < 0 ? dim + self->ndim : dim;
    if (dim < 0 || dim >= self->ndim || index->ndim != self->ndim || src->ndim != self->ndim ||
        self->ndim > CML_MAX_NDIM) {
        LOG_ERROR("tensor_scatter_reduce: need a valid dim and index/src of self's rank");
        return NULL;
    }
    src          = src->dtype == self->dtype ? src : uop_cast(src, self->dtype);
    Tensor* in[] = {self, index, src};
    return num_host_op(scatter_reduce_forward, scatter_reduce_backward, in, 3,
                       (void*)((intptr_t)dim * 8 + mode));
}
