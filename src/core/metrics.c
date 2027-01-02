#include <string.h>
#include "core/metrics.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

/**
 * Build a [true][predicted] count matrix, skipping labels outside [0, num_classes).
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @param num_classes (int)
 * @return (CMLConfusionMatrix*)
 */
CMLConfusionMatrix* cml_confusion_matrix(const int* y_true, const int* y_pred, int n,
                                         int num_classes) {
    if (!y_true || !y_pred || n < 0 || num_classes <= 0)
        return NULL;
    CMLConfusionMatrix* cm = cml_malloc(sizeof(CMLConfusionMatrix));
    if (!cm)
        return NULL;
    cm->num_classes = num_classes;
    cm->counts      = cml_calloc((size_t)num_classes * (size_t)num_classes, sizeof(int));
    if (!cm->counts) {
        cml_free(cm);
        return NULL;
    }
    for (int i = 0; i < n; i++) {
        int t = y_true[i], p = y_pred[i];
        if (t >= 0 && t < num_classes && p >= 0 && p < num_classes)
            cm->counts[t * num_classes + p]++;
    }
    return cm;
}

/** Free a confusion matrix.
 * @param cm (CMLConfusionMatrix*)
 * @return (void)
 */
void cml_confusion_matrix_free(CMLConfusionMatrix* cm) {
    if (!cm)
        return;
    cml_free(cm->counts);
    cml_free(cm);
}

/** Fraction of exact matches between n true and predicted labels.
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @return (float)
 */
float cml_accuracy(const int* y_true, const int* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    int correct = 0;
    for (int i = 0; i < n; i++)
        correct += (y_true[i] == y_pred[i]);
    return (float)correct / (float)n;
}

static void class_counts(const CMLConfusionMatrix* cm, int c, long* tp, long* fp, long* fn,
                         long* support) {
    int k  = cm->num_classes;
    long t = 0, f = 0, m = 0, s = 0;
    t = cm->counts[c * k + c];
    for (int i = 0; i < k; i++) {
        if (i != c)
            f += cm->counts[i * k + c];
        s += cm->counts[c * k + i];
    }
    m   = s - t;
    *tp = t;
    *fp = f;
    *fn = m;
    if (support)
        *support = s;
}

static float prf(const CMLConfusionMatrix* cm, CMLAverage average, float* per_class, int kind) {
    if (!cm)
        return 0.0f;
    int k = cm->num_classes;

    if (average == CML_AVG_MICRO) {
        long TP = 0, FP = 0, FN = 0;
        for (int c = 0; c < k; c++) {
            long tp, fp, fn;
            class_counts(cm, c, &tp, &fp, &fn, NULL);
            TP += tp;
            FP += fp;
            FN += fn;
        }
        float prec = (TP + FP) ? (float)TP / (float)(TP + FP) : 0.0f;
        float rec  = (TP + FN) ? (float)TP / (float)(TP + FN) : 0.0f;
        if (kind == 0)
            return prec;
        if (kind == 1)
            return rec;
        return (prec + rec) ? 2.0f * prec * rec / (prec + rec) : 0.0f;
    }

    double acc = 0.0, wsum = 0.0, total_support = 0.0;
    for (int c = 0; c < k; c++) {
        long tp, fp, fn, support;
        class_counts(cm, c, &tp, &fp, &fn, &support);
        float prec = (tp + fp) ? (float)tp / (float)(tp + fp) : 0.0f;
        float rec  = (tp + fn) ? (float)tp / (float)(tp + fn) : 0.0f;
        float v    = kind == 0   ? prec
                     : kind == 1 ? rec
                                 : ((prec + rec) ? 2.0f * prec * rec / (prec + rec) : 0.0f);
        if (per_class)
            per_class[c] = v;
        if (average == CML_AVG_WEIGHTED) {
            acc += (double)v * (double)support;
            total_support += (double)support;
        } else {
            acc += v;
            wsum += 1.0;
        }
    }
    if (average == CML_AVG_WEIGHTED)
        return total_support > 0 ? (float)(acc / total_support) : 0.0f;
    return wsum > 0 ? (float)(acc / wsum) : 0.0f;
}

/** Precision averaged per @p average; @p per_class (optional) gets per-class values.
 * @param cm (const CMLConfusionMatrix*)
 * @param average (CMLAverage)
 * @param per_class (float*)
 * @return (float)
 */
float cml_precision(const CMLConfusionMatrix* cm, CMLAverage average, float* per_class) {
    return prf(cm, average, per_class, 0);
}

/** Recall averaged per @p average; @p per_class (optional) gets per-class values.
 * @param cm (const CMLConfusionMatrix*)
 * @param average (CMLAverage)
 * @param per_class (float*)
 * @return (float)
 */
float cml_recall(const CMLConfusionMatrix* cm, CMLAverage average, float* per_class) {
    return prf(cm, average, per_class, 1);
}

/** F1 averaged per @p average; @p per_class (optional) gets per-class values.
 * @param cm (const CMLConfusionMatrix*)
 * @param average (CMLAverage)
 * @param per_class (float*)
 * @return (float)
 */
float cml_f1_score(const CMLConfusionMatrix* cm, CMLAverage average, float* per_class) {
    return prf(cm, average, per_class, 2);
}

typedef struct {
    float score;
    int label;
} ScoreLabel;

/** Total ascending float order that ranks NaN above every number and equal to other NaNs. */
static int float_total_cmp(float x, float y) {
    int xn = isnan(x), yn = isnan(y);
    if (xn || yn)
        return xn - yn;
    return (x > y) - (x < y);
}

/** True when two scores fall in the same tie group, treating all NaNs as one value. */
static int score_same(float x, float y) { return float_total_cmp(x, y) == 0; }

/** Ascending qsort comparator over ScoreLabel scores using the NaN-total order. */
static int scorelabel_cmp(const void* a, const void* b) {
    return float_total_cmp(((const ScoreLabel*)a)->score, ((const ScoreLabel*)b)->score);
}

/** Binary ROC AUC via the rank-sum (Mann-Whitney U) identity, averaging tied ranks.
 * @param y_true (const int*)
 * @param y_score (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_roc_auc(const int* y_true, const float* y_score, int n) {
    if (!y_true || !y_score || n <= 0)
        return 0.5f;
    ScoreLabel* sl = cml_malloc((size_t)n * sizeof(ScoreLabel));
    if (!sl)
        return 0.5f;
    long n_pos = 0, n_neg = 0;
    for (int i = 0; i < n; i++) {
        sl[i].score = y_score[i];
        sl[i].label = y_true[i] ? 1 : 0;
        if (sl[i].label)
            n_pos++;
        else
            n_neg++;
    }
    if (n_pos == 0 || n_neg == 0) {
        cml_free(sl);
        return 0.5f;
    }
    qsort(sl, (size_t)n, sizeof(ScoreLabel), scorelabel_cmp);
    double rank_sum_pos = 0.0;
    int i               = 0;
    while (i < n) {
        int j = i;
        while (j < n && score_same(sl[j].score, sl[i].score))
            j++;
        double avg_rank = ((double)(i + 1) + (double)j) / 2.0;
        for (int t = i; t < j; t++)
            if (sl[t].label)
                rank_sum_pos += avg_rank;
        i = j;
    }
    double auc = (rank_sum_pos - (double)n_pos * ((double)n_pos + 1.0) / 2.0) /
                 ((double)n_pos * (double)n_neg);
    cml_free(sl);
    return (float)auc;
}

/** Coefficient of determination R^2 = 1 - SS_res / SS_tot.
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_r2_score(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    double mean = 0.0;
    for (int i = 0; i < n; i++)
        mean += y_true[i];
    mean /= n;
    double ss_res = 0.0, ss_tot = 0.0;
    for (int i = 0; i < n; i++) {
        double e = (double)y_true[i] - (double)y_pred[i];
        double d = (double)y_true[i] - mean;
        ss_res += e * e;
        ss_tot += d * d;
    }
    if (ss_tot == 0.0)
        return ss_res == 0.0 ? 1.0f : 0.0f;
    return (float)(1.0 - ss_res / ss_tot);
}

/** Root mean squared error.
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_rmse(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double e = (double)y_true[i] - (double)y_pred[i];
        s += e * e;
    }
    return (float)sqrt(s / n);
}

/** Mean absolute error.
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_mae_metric(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += fabs((double)y_true[i] - (double)y_pred[i]);
    return (float)(s / n);
}

/** Top-k accuracy: fraction of samples whose true class is among the k highest logits.
 * @param logits (const float*)
 * @param n_samples (int)
 * @param n_classes (int)
 * @param y_true (const int*)
 * @param k (int)
 * @return (float)
 */
float cml_top_k_accuracy(const float* logits, int n_samples, int n_classes, const int* y_true,
                         int k) {
    if (!logits || !y_true || n_samples <= 0 || n_classes <= 0 || k <= 0)
        return 0.0f;
    int correct = 0;
    for (int s = 0; s < n_samples; s++) {
        int t = y_true[s];
        if (t < 0 || t >= n_classes)
            continue;
        const float* row = logits + (size_t)s * n_classes;
        float tv         = row[t];
        int higher       = 0;
        for (int c = 0; c < n_classes; c++)
            if (row[c] > tv)
                higher++;
        if (higher < k)
            correct++;
    }
    return (float)correct / (float)n_samples;
}

/** Perplexity exp(mean(nll)) from per-token negative log-likelihoods.
 * @param nll (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_perplexity(const float* nll, int n) {
    if (!nll || n <= 0)
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += nll[i];
    return (float)exp(s / n);
}

/** Intersection-over-union of two axis-aligned boxes [x1, y1, x2, y2].
 * @param a (const float*)
 * @param b (const float*)
 * @return (float)
 */
float cml_iou(const float* a, const float* b) {
    if (!a || !b)
        return 0.0f;
    float ix1 = a[0] > b[0] ? a[0] : b[0];
    float iy1 = a[1] > b[1] ? a[1] : b[1];
    float ix2 = a[2] < b[2] ? a[2] : b[2];
    float iy2 = a[3] < b[3] ? a[3] : b[3];
    float iw = ix2 - ix1, ih = iy2 - iy1;
    if (iw <= 0.0f || ih <= 0.0f)
        return 0.0f;
    float inter  = iw * ih;
    float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    float uni    = area_a + area_b - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

/** Average precision (area under the PR curve) for one class.
 * @param y_true (const int*)
 * @param y_score (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_average_precision(const int* y_true, const float* y_score, int n) {
    if (!y_true || !y_score || n <= 0)
        return 0.0f;
    ScoreLabel* sl = cml_malloc((size_t)n * sizeof(ScoreLabel));
    if (!sl)
        return 0.0f;
    long total_pos = 0;
    for (int i = 0; i < n; i++) {
        sl[i].score = y_score[i];
        sl[i].label = y_true[i] ? 1 : 0;
        total_pos += sl[i].label;
    }
    if (total_pos == 0) {
        cml_free(sl);
        return 0.0f;
    }
    qsort(sl, (size_t)n, sizeof(ScoreLabel), scorelabel_cmp);
    long tp = 0, fp = 0;
    double ap = 0.0, prev_recall = 0.0;
    for (int i = n - 1; i >= 0; i--) {
        if (sl[i].label)
            tp++;
        else
            fp++;
        if (i > 0 && score_same(sl[i - 1].score, sl[i].score))
            continue;
        double recall    = (double)tp / (double)total_pos;
        double precision = (double)tp / (double)(tp + fp);
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
    }
    cml_free(sl);
    return (float)ap;
}

/** Lexicographic order of two n-grams. */
static int ngram_cmp(const int* a, const int* b, int n) {
    for (int i = 0; i < n; i++)
        if (a[i] != b[i])
            return a[i] < b[i] ? -1 : 1;
    return 0;
}

/** Merge sort of n-gram pointers, with t as scratch of the same length. */
static void ngram_sort(const int** v, const int** t, int count, int n) {
    if (count < 2)
        return;
    int half = count / 2;
    ngram_sort(v, t, half, n);
    ngram_sort(v + half, t, count - half, n);
    memcpy(t, v, (size_t)half * sizeof(*v));
    for (int i = 0, j = half, k = 0; i < half; k++)
        v[k] = j < count && ngram_cmp(v[j], t[i], n) < 0 ? v[j++] : t[i++];
}

static int clipped_ngram_matches(const int* cand, int cl, const int* ref, int rl, int n) {
    int cand_ng = cl - n + 1, ref_ng = rl - n + 1;
    if (cand_ng <= 0 || ref_ng <= 0)
        return 0;
    const int** c = cml_malloc((size_t)cand_ng * sizeof(int*));
    const int** r = cml_malloc((size_t)ref_ng * sizeof(int*));
    const int** t = cml_malloc((size_t)(cand_ng > ref_ng ? cand_ng : ref_ng) * sizeof(int*));
    int matched   = 0;
    if (c && r && t) {
        for (int i = 0; i < cand_ng; i++)
            c[i] = cand + i;
        for (int j = 0; j < ref_ng; j++)
            r[j] = ref + j;
        ngram_sort(c, t, cand_ng, n);
        ngram_sort(r, t, ref_ng, n);
        for (int i = 0, j = 0; i < cand_ng && j < ref_ng;) {
            int order = ngram_cmp(c[i], r[j], n);
            matched += order == 0;
            i += order <= 0;
            j += order >= 0;
        }
    }
    cml_free(c);
    cml_free(r);
    cml_free(t);
    return matched;
}

/** Sentence BLEU over token-id sequences (brevity penalty x geometric-mean n-gram precision).
 * @param candidate (const int*)
 * @param cand_len (int)
 * @param reference (const int*)
 * @param ref_len (int)
 * @param max_n (int)
 * @return (float)
 */
float cml_bleu(const int* candidate, int cand_len, const int* reference, int ref_len, int max_n) {
    if (!candidate || !reference || cand_len <= 0 || ref_len <= 0 || max_n <= 0)
        return 0.0f;
    double log_sum = 0.0;
    for (int n = 1; n <= max_n; n++) {
        int cand_ng = cand_len - n + 1;
        if (cand_ng <= 0)
            return 0.0f;
        int m = clipped_ngram_matches(candidate, cand_len, reference, ref_len, n);
        if (m == 0)
            return 0.0f;
        log_sum += log((double)m / (double)cand_ng);
    }
    double geo = exp(log_sum / max_n);
    double bp  = cand_len >= ref_len ? 1.0 : exp(1.0 - (double)ref_len / (double)cand_len);
    return (float)(bp * geo);
}

/**
 * Return the Levenshtein distance between two token sequences, or -1 on error.
 * @param a (const int*)
 * @param alen (int)
 * @param b (const int*)
 * @param blen (int)
 * @return (int)
 */
int cml_edit_distance(const int* a, int alen, const int* b, int blen) {
    if (alen < 0 || blen < 0 || (alen > 0 && !a) || (blen > 0 && !b))
        return -1;
    if (alen == 0)
        return blen;
    if (blen == 0)
        return alen;
    int* prev = cml_malloc((size_t)(blen + 1) * sizeof(int));
    int* cur  = cml_malloc((size_t)(blen + 1) * sizeof(int));
    if (!prev || !cur) {
        cml_free(prev);
        cml_free(cur);
        return -1;
    }
    for (int j = 0; j <= blen; j++)
        prev[j] = j;
    for (int i = 1; i <= alen; i++) {
        cur[0] = i;
        for (int j = 1; j <= blen; j++) {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int del  = prev[j] + 1;
            int ins  = cur[j - 1] + 1;
            int sub  = prev[j - 1] + cost;
            int m    = del < ins ? del : ins;
            cur[j]   = m < sub ? m : sub;
        }
        int* t = prev;
        prev   = cur;
        cur    = t;
    }
    int res = prev[blen];
    cml_free(prev);
    cml_free(cur);
    return res;
}

/**
 * Return the word error rate, edit distance divided by reference length, or -1 on error.
 * @param reference (const int*)
 * @param ref_len (int)
 * @param hypothesis (const int*)
 * @param hyp_len (int)
 * @return (float)
 */
float cml_wer(const int* reference, int ref_len, const int* hypothesis, int hyp_len) {
    if (ref_len <= 0)
        return hyp_len > 0 ? 1.0f : 0.0f;
    int d = cml_edit_distance(reference, ref_len, hypothesis, hyp_len);
    if (d < 0)
        return -1.0f;
    return (float)d / (float)ref_len;
}

/**
 * Return ROUGE-N recall, the fraction of reference n-grams found in the candidate.
 * @param candidate (const int*)
 * @param cand_len (int)
 * @param reference (const int*)
 * @param ref_len (int)
 * @param n (int)
 * @return (float)
 */
float cml_rouge_n(const int* candidate, int cand_len, const int* reference, int ref_len, int n) {
    if (!candidate || !reference || n <= 0)
        return 0.0f;
    int ref_ng = ref_len - n + 1;
    if (ref_ng <= 0)
        return 0.0f;
    int m = clipped_ngram_matches(candidate, cand_len, reference, ref_len, n);
    return (float)m / (float)ref_ng;
}

/** Matthews correlation coefficient for binary labels (0/1); 0 when a margin is empty.
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @return (float)
 */
float cml_matthews_corrcoef(const int* y_true, const int* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    long tp = 0, tn = 0, fp = 0, fn = 0;
    for (int i = 0; i < n; i++) {
        int t = y_true[i] ? 1 : 0, p = y_pred[i] ? 1 : 0;
        if (p && t)
            tp++;
        else if (p && !t)
            fp++;
        else if (!p && t)
            fn++;
        else
            tn++;
    }
    double denom = sqrt((double)(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    if (denom == 0.0)
        return 0.0f;
    return (float)(((double)tp * tn - (double)fp * fn) / denom);
}

/** Cohen's kappa agreement over multi-class labels, via the confusion matrix.
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @param num_classes (int)
 * @return (float)
 */
float cml_cohen_kappa(const int* y_true, const int* y_pred, int n, int num_classes) {
    CMLConfusionMatrix* cm = cml_confusion_matrix(y_true, y_pred, n, num_classes);
    if (!cm)
        return 0.0f;
    int c        = cm->num_classes;
    double total = 0.0, diag = 0.0, expected = 0.0;
    for (int i = 0; i < c; i++)
        for (int j = 0; j < c; j++)
            total += cm->counts[i * c + j];
    if (total == 0.0) {
        cml_confusion_matrix_free(cm);
        return 0.0f;
    }
    for (int k = 0; k < c; k++) {
        double row = 0.0, col = 0.0;
        for (int j = 0; j < c; j++)
            row += cm->counts[k * c + j];
        for (int i = 0; i < c; i++)
            col += cm->counts[i * c + k];
        diag += cm->counts[k * c + k];
        expected += row * col;
    }
    double po = diag / total;
    double pe = expected / (total * total);
    cml_confusion_matrix_free(cm);
    if (pe >= 1.0)
        return 0.0f;
    return (float)((po - pe) / (1.0 - pe));
}

/** Pearson correlation coefficient between two equal-length sequences.
 * @param x (const float*)
 * @param y (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_pearson(const float* x, const float* y, int n) {
    if (!x || !y || n <= 1)
        return 0.0f;
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) {
        mx += x[i];
        my += y[i];
    }
    mx /= n;
    my /= n;
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = x[i] - mx, dy = y[i] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if (sxx == 0.0 || syy == 0.0)
        return 0.0f;
    return (float)(sxy / sqrt(sxx * syy));
}

/** Write tie-averaged 1-based ranks of v[0..n) into out, ordered by original index.
 * @param v (const float*)
 * @param n (int)
 * @param out (float*)
 * @return (void)
 */
void cml_rankdata(const float* v, int n, float* out) {
    if (!v || !out || n <= 0)
        return;
    ScoreLabel* sl = cml_malloc((size_t)n * sizeof(ScoreLabel));
    if (!sl)
        return;
    for (int i = 0; i < n; i++) {
        sl[i].score = v[i];
        sl[i].label = i;
    }
    qsort(sl, (size_t)n, sizeof(ScoreLabel), scorelabel_cmp);
    int i = 0;
    while (i < n) {
        int j = i;
        while (j + 1 < n && score_same(sl[j + 1].score, sl[i].score))
            j++;
        float rank = (i + j) / 2.0f + 1.0f;
        for (int k = i; k <= j; k++)
            out[sl[k].label] = rank;
        i = j + 1;
    }
    cml_free(sl);
}

/** Spearman rank correlation (Pearson correlation of tie-averaged ranks).
 * @param x (const float*)
 * @param y (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_spearman(const float* x, const float* y, int n) {
    if (!x || !y || n <= 1)
        return 0.0f;
    float* rx = cml_malloc((size_t)n * sizeof(float));
    float* ry = cml_malloc((size_t)n * sizeof(float));
    float res = 0.0f;
    if (rx && ry) {
        cml_rankdata(x, n, rx);
        cml_rankdata(y, n, ry);
        res = cml_pearson(rx, ry, n);
    }
    cml_free(rx);
    cml_free(ry);
    return res;
}

/** Expected calibration error: average confidence-accuracy gap over equal-width bins.
 * @param confidences (const float*)
 * @param correct (const int*)
 * @param n (int)
 * @param n_bins (int)
 * @return (float)
 */
float cml_expected_calibration_error(const float* confidences, const int* correct, int n,
                                     int n_bins) {
    if (!confidences || !correct || n <= 0 || n_bins <= 0)
        return 0.0f;
    double* sum_conf = cml_calloc((size_t)n_bins, sizeof(double));
    double* sum_acc  = cml_calloc((size_t)n_bins, sizeof(double));
    long* count      = cml_calloc((size_t)n_bins, sizeof(long));
    if (!sum_conf || !sum_acc || !count) {
        cml_free(sum_conf);
        cml_free(sum_acc);
        cml_free(count);
        return 0.0f;
    }
    for (int i = 0; i < n; i++) {
        float c  = confidences[i];
        float bf = c * (float)n_bins;
        int b    = !(bf > 0.0f) ? 0 : bf >= (float)n_bins ? n_bins - 1 : (int)bf;
        sum_conf[b] += c;
        sum_acc[b] += correct[i] ? 1.0 : 0.0;
        count[b]++;
    }
    double ece = 0.0;
    for (int b = 0; b < n_bins; b++)
        if (count[b] > 0)
            ece += count[b] / (double)n * fabs(sum_acc[b] / count[b] - sum_conf[b] / count[b]);
    cml_free(sum_conf);
    cml_free(sum_acc);
    cml_free(count);
    return (float)ece;
}

/** Descending comparator over floats for qsort (used to build the ideal NDCG ordering). */
static int float_desc_cmp(const void* a, const void* b) {
    return float_total_cmp(*(const float*)b, *(const float*)a);
}

/** Multi-class cross-entropy (log loss): mean -log of the clipped probability of the true class.
 * @param y_true (const int*)
 * @param y_prob (const float*)
 * @param n (int)
 * @param num_classes (int)
 * @return (float)
 */
float cml_log_loss(const int* y_true, const float* y_prob, int n, int num_classes) {
    if (!y_true || !y_prob || n <= 0 || num_classes <= 0)
        return 0.0f;
    const double eps = 1e-15;
    double sum       = 0.0;
    for (int i = 0; i < n; i++) {
        int c = y_true[i];
        if (c < 0 || c >= num_classes)
            continue;
        double p = y_prob[(size_t)i * num_classes + c];
        if (p < eps)
            p = eps;
        if (p > 1.0 - eps)
            p = 1.0 - eps;
        sum -= log(p);
    }
    return (float)(sum / n);
}

/**
 * Mean over classes with a nonzero denominator of the per-class recall or Jaccard index.
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @param num_classes (int)
 * @param jaccard (bool)
 * @return (float)
 */
static float macro_class_score(const int* y_true, const int* y_pred, int n, int num_classes,
                               bool jaccard) {
    CMLConfusionMatrix* cm = cml_confusion_matrix(y_true, y_pred, n, num_classes);
    if (!cm)
        return 0.0f;
    double sum  = 0.0;
    int present = 0;
    for (int c = 0; c < num_classes; c++) {
        long tp, fp, fn, support;
        class_counts(cm, c, &tp, &fp, &fn, &support);
        long denom = jaccard ? tp + fp + fn : support;
        if (denom > 0) {
            sum += (double)tp / denom;
            present++;
        }
    }
    cml_confusion_matrix_free(cm);
    return present ? (float)(sum / present) : 0.0f;
}

/** Balanced accuracy: the macro average of per-class recall over classes with support.
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @param num_classes (int)
 * @return (float)
 */
float cml_balanced_accuracy(const int* y_true, const int* y_pred, int n, int num_classes) {
    return macro_class_score(y_true, y_pred, n, num_classes, false);
}

/** Macro-averaged Jaccard score (intersection over union) over classes with non-empty union.
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @param num_classes (int)
 * @return (float)
 */
float cml_jaccard_score(const int* y_true, const int* y_pred, int n, int num_classes) {
    return macro_class_score(y_true, y_pred, n, num_classes, true);
}

/** Hamming loss: the fraction of labels that are misclassified (1 - accuracy).
 * @param y_true (const int*)
 * @param y_pred (const int*)
 * @param n (int)
 * @return (float)
 */
float cml_hamming_loss(const int* y_true, const int* y_pred, int n) {
    return 1.0f - cml_accuracy(y_true, y_pred, n);
}

/** Normalized discounted cumulative gain at rank k for a single ranked list.
 * @param y_score (const float*)
 * @param y_true_rel (const float*)
 * @param n (int)
 * @param k (int)
 * @return (float)
 */
float cml_ndcg(const float* y_score, const float* y_true_rel, int n, int k) {
    if (!y_score || !y_true_rel || n <= 0)
        return 0.0f;
    if (k <= 0 || k > n)
        k = n;
    ScoreLabel* ranked = cml_malloc((size_t)n * sizeof(ScoreLabel));
    float* ideal       = cml_malloc((size_t)n * sizeof(float));
    if (!ranked || !ideal) {
        cml_free(ranked);
        cml_free(ideal);
        return 0.0f;
    }
    for (int i = 0; i < n; i++) {
        ranked[i].score = y_score[i];
        ranked[i].label = i;
        ideal[i]        = y_true_rel[i];
    }
    qsort(ranked, (size_t)n, sizeof(ScoreLabel), scorelabel_cmp);
    qsort(ideal, (size_t)n, sizeof(float), float_desc_cmp);
    double dcg = 0.0, idcg = 0.0;
    for (int r = 0; r < k; r++) {
        float rel = y_true_rel[ranked[n - 1 - r].label];
        dcg += rel / log2(r + 2.0);
        idcg += ideal[r] / log2(r + 2.0);
    }
    cml_free(ranked);
    cml_free(ideal);
    return idcg > 0.0 ? (float)(dcg / idcg) : 0.0f;
}

/**
 * Compute the ROC curve into new arrays starting at (0, 0); returns the point count or -1.
 * @param y_true (const int*)
 * @param y_score (const float*)
 * @param n (int)
 * @param fpr (float**) - caller frees
 * @param tpr (float**) - caller frees
 * @param thresholds (float**) - caller frees
 * @return (int)
 */
int cml_roc_curve(const int* y_true, const float* y_score, int n, float** fpr, float** tpr,
                  float** thresholds) {
    if (!y_true || !y_score || n <= 0 || !fpr || !tpr || !thresholds)
        return -1;
    ScoreLabel* sl = cml_malloc((size_t)n * sizeof(ScoreLabel));
    if (!sl)
        return -1;
    long P = 0, N = 0;
    for (int i = 0; i < n; i++) {
        sl[i].score = y_score[i];
        sl[i].label = y_true[i] ? 1 : 0;
        P += sl[i].label;
        N += !sl[i].label;
    }
    if (P == 0 || N == 0) {
        cml_free(sl);
        return -1;
    }
    qsort(sl, (size_t)n, sizeof(ScoreLabel), scorelabel_cmp);
    int distinct = 1;
    for (int i = 1; i < n; i++)
        if (!score_same(sl[i].score, sl[i - 1].score))
            distinct++;
    int np   = distinct + 1;
    float* f = cml_malloc((size_t)np * sizeof(float));
    float* t = cml_malloc((size_t)np * sizeof(float));
    float* h = cml_malloc((size_t)np * sizeof(float));
    if (!f || !t || !h) {
        cml_free(sl);
        cml_free(f);
        cml_free(t);
        cml_free(h);
        return -1;
    }
    f[0]    = 0.0f;
    t[0]    = 0.0f;
    h[0]    = INFINITY;
    long tp = 0, fp = 0;
    int pt = 1;
    for (int i = n - 1; i >= 0;) {
        float s = sl[i].score;
        while (i >= 0 && score_same(sl[i].score, s)) {
            if (sl[i].label)
                tp++;
            else
                fp++;
            i--;
        }
        f[pt] = (float)fp / N;
        t[pt] = (float)tp / P;
        h[pt] = s;
        pt++;
    }
    cml_free(sl);
    *fpr        = f;
    *tpr        = t;
    *thresholds = h;
    return np;
}

/**
 * Compute the precision-recall curve into new arrays; returns the threshold count or -1.
 * @param y_true (const int*)
 * @param y_score (const float*)
 * @param n (int)
 * @param precision (float**) - threshold count + 1 values, caller frees
 * @param recall (float**) - threshold count + 1 values, caller frees
 * @param thresholds (float**) - ascending, caller frees
 * @return (int)
 */
int cml_precision_recall_curve(const int* y_true, const float* y_score, int n, float** precision,
                               float** recall, float** thresholds) {
    if (!y_true || !y_score || n <= 0 || !precision || !recall || !thresholds)
        return -1;
    ScoreLabel* sl = cml_malloc((size_t)n * sizeof(ScoreLabel));
    int* suf_pos   = cml_malloc((size_t)(n + 1) * sizeof(int));
    if (!sl || !suf_pos) {
        cml_free(sl);
        cml_free(suf_pos);
        return -1;
    }
    long P = 0;
    for (int i = 0; i < n; i++) {
        sl[i].score = y_score[i];
        sl[i].label = y_true[i] ? 1 : 0;
        P += sl[i].label;
    }
    if (P == 0) {
        cml_free(sl);
        cml_free(suf_pos);
        return -1;
    }
    qsort(sl, (size_t)n, sizeof(ScoreLabel), scorelabel_cmp);
    suf_pos[n] = 0;
    for (int i = n - 1; i >= 0; i--)
        suf_pos[i] = suf_pos[i + 1] + sl[i].label;
    int distinct = 1;
    for (int i = 1; i < n; i++)
        if (!score_same(sl[i].score, sl[i - 1].score))
            distinct++;
    float* pr = cml_malloc((size_t)(distinct + 1) * sizeof(float));
    float* rc = cml_malloc((size_t)(distinct + 1) * sizeof(float));
    float* th = cml_malloc((size_t)distinct * sizeof(float));
    if (!pr || !rc || !th) {
        cml_free(sl);
        cml_free(suf_pos);
        cml_free(pr);
        cml_free(rc);
        cml_free(th);
        return -1;
    }
    int k = 0;
    for (int i = 0; i < n;) {
        float s  = sl[i].score;
        long tp  = suf_pos[i];
        long tot = n - i;
        pr[k]    = (float)tp / tot;
        rc[k]    = (float)tp / P;
        th[k]    = s;
        k++;
        int j = i;
        while (j < n && score_same(sl[j].score, s))
            j++;
        i = j;
    }
    pr[distinct] = 1.0f;
    rc[distinct] = 0.0f;
    cml_free(sl);
    cml_free(suf_pos);
    *precision  = pr;
    *recall     = rc;
    *thresholds = th;
    return distinct;
}

/** Area under a curve by the trapezoidal rule over points (x[i], y[i]).
 * @param x (const float*)
 * @param y (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_auc(const float* x, const float* y, int n) {
    if (!x || !y || n < 2)
        return 0.0f;
    double area = 0.0;
    for (int i = 1; i < n; i++)
        area += (double)(x[i] - x[i - 1]) * (y[i] + y[i - 1]) * 0.5;
    return (float)fabs(area);
}

/** Maximum absolute error between n true and predicted values.
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_max_error(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    float m = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = fabsf(y_true[i] - y_pred[i]);
        if (e > m)
            m = e;
    }
    return m;
}

/** Median of the absolute errors between n true and predicted values.
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_median_absolute_error(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    float* e = cml_malloc((size_t)n * sizeof(float));
    if (!e)
        return 0.0f;
    for (int i = 0; i < n; i++)
        e[i] = fabsf(y_true[i] - y_pred[i]);
    qsort(e, (size_t)n, sizeof(float), float_desc_cmp);
    float med = (n % 2) ? e[n / 2] : 0.5f * (e[n / 2 - 1] + e[n / 2]);
    cml_free(e);
    return med;
}

/** Mean squared logarithmic error mean((log1p(y_true)-log1p(y_pred))^2); needs values > -1.
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_mean_squared_log_error(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double d = log1p((double)y_true[i]) - log1p((double)y_pred[i]);
        s += d * d;
    }
    return (float)(s / n);
}

/** Explained-variance score 1 - Var(y_true - y_pred) / Var(y_true) (population variance).
 * @param y_true (const float*)
 * @param y_pred (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_explained_variance_score(const float* y_true, const float* y_pred, int n) {
    if (!y_true || !y_pred || n <= 0)
        return 0.0f;
    double mt = 0.0, md = 0.0;
    for (int i = 0; i < n; i++) {
        mt += y_true[i];
        md += (double)y_true[i] - y_pred[i];
    }
    mt /= n;
    md /= n;
    double var_err = 0.0, var_true = 0.0;
    for (int i = 0; i < n; i++) {
        double de = ((double)y_true[i] - y_pred[i]) - md;
        double dt = (double)y_true[i] - mt;
        var_err += de * de;
        var_true += dt * dt;
    }
    return var_true > 0.0 ? (float)(1.0 - var_err / var_true) : 0.0f;
}
