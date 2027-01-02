#include "nn/sampling.h"
#include "nn/llm_ops.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/internal.h"
#include "ops/simd_math.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/**
 * Sort key of a value, ascending from the largest; -0 and 0 share a key.
 * @param v (float)
 * @return (uint32_t)
 */
static uint32_t descending_key(float v) {
    uint32_t u;
    v = v == 0.0f ? 0.0f : v;
    memcpy(&u, &v, sizeof(u));
    return u >> 31 ? u : ~u & INT32_MAX;
}

/**
 * Indices of the values above -INFINITY from largest to smallest, ties by smaller index.
 * @param values (const float*)
 * @param n (int)
 * @param count (int*) - receives the number of indices
 * @return (CMLSortKey*) - index in each entry's at; to cml_free, NULL when out of memory
 */
static CMLSortKey* rank_descending(const float* values, int n, int* count) {
    int m = 0;
    for (int i = 0; i < n; i++)
        m += values[i] != -INFINITY;
    CMLSortKey* keys = cml_malloc((2 * (size_t)m + 1) * sizeof(CMLSortKey));
    if (!keys)
        return NULL;
    *count = m;
    m      = 0;
    for (int i = 0; i < n; i++)
        if (values[i] != -INFINITY)
            keys[m++] = (CMLSortKey){descending_key(values[i]), (size_t)i};
    cml_sort_keys(keys, keys + m, (size_t)m);
    return keys;
}

/**
 * The k-th largest of n values, kept in a heap of the k best keys.
 * @param values (const float*)
 * @param n (int)
 * @param k (int) - in [1, n]
 * @param out (float*)
 * @return (bool) - false when out of memory
 */
static bool kth_largest(const float* values, int n, int k, float* out) {
    CMLSortKey* heap = cml_malloc((size_t)k * sizeof(CMLSortKey));
    if (!heap)
        return false;
    for (int i = 0; i < n; i++) {
        uint32_t key = descending_key(values[i]);
        int at       = i;
        if (i < k) {
            for (; at > 0 && heap[(at - 1) / 2].bits < key; at = (at - 1) / 2)
                heap[at] = heap[(at - 1) / 2];
        } else if (key < heap[0].bits) {
            at = 0;
            for (int c = 1; c < k; c = 2 * at + 1) {
                c += c + 1 < k && heap[c + 1].bits > heap[c].bits;
                if (heap[c].bits <= key)
                    break;
                heap[at] = heap[c];
                at       = c;
            }
        } else {
            continue;
        }
        heap[at] = (CMLSortKey){key, (size_t)i};
    }
    *out = values[heap[0].at];
    cml_free(heap);
    return true;
}

/**
 * Accumulate probs in ranked order until threshold and set the remaining logits to -INFINITY.
 * @param logits (float*)
 * @param probs (const float*)
 * @param ranked (const CMLSortKey*)
 * @param ranked_n (int) - entries in ranked; the other logits are already -INFINITY
 * @param n (int)
 * @param threshold (float)
 * @return (int) - number of logits kept
 */
static int mask_cumprob_tail(float* logits, const float* probs, const CMLSortKey* ranked,
                             int ranked_n, int n, float threshold) {
    float cum = 0.0f;
    int kept  = 0;
    while (kept < ranked_n && !(cum >= threshold))
        cum += probs[ranked[kept++].at];
    for (int r = kept; r < ranked_n; r++)
        logits[ranked[r].at] = -INFINITY;
    return cum >= threshold ? kept : n;
}

void cml_logits_temperature(float* logits, int n, float temperature) {
    if (!logits || n <= 0 || temperature <= 0.0f || temperature == 1.0f)
        return;
    float inv = 1.0f / temperature;
    for (int i = 0; i < n; i++)
        logits[i] *= inv;
}

void cml_logits_repetition_penalty(float* logits, int n, const int* tokens, int num_tokens,
                                   float penalty) {
    if (!logits || n <= 0 || !tokens || num_tokens <= 0 || penalty <= 0.0f || penalty == 1.0f)
        return;
    unsigned char* seen = (unsigned char*)cml_calloc((size_t)n, sizeof(unsigned char));
    if (!seen)
        return;
    for (int t = 0; t < num_tokens; t++) {
        int id = tokens[t];
        if (id < 0 || id >= n || seen[id])
            continue;
        seen[id]   = 1;
        logits[id] = (logits[id] > 0.0f) ? logits[id] / penalty : logits[id] * penalty;
    }
    cml_free(seen);
}

int cml_logits_top_k(float* logits, int n, int k) {
    if (!logits || n <= 0)
        return 0;
    if (k <= 0 || k >= n)
        return n;
    float threshold;
    if (!kth_largest(logits, n, k, &threshold))
        return n;
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (logits[i] < threshold)
            logits[i] = -INFINITY;
        else
            kept++;
    }
    return kept;
}

int cml_logits_top_p(float* logits, int n, float top_p) {
    if (!logits || n <= 0)
        return 0;
    if (top_p <= 0.0f || top_p >= 1.0f)
        return n;

    float* probs       = (float*)cml_malloc((size_t)n * sizeof(float));
    int ranked_n       = 0;
    CMLSortKey* ranked = rank_descending(logits, n, &ranked_n);
    int kept           = n;
    if (probs && ranked) {
        cml_softmax_row_temp(logits, n, 1.0f, probs);
        kept = mask_cumprob_tail(logits, probs, ranked, ranked_n, n, top_p);
    }
    cml_free(probs);
    cml_free(ranked);
    return kept;
}

int cml_logits_min_p(float* logits, int n, float min_p) {
    if (!logits || n <= 0)
        return 0;
    if (min_p <= 0.0f)
        return n;

    float* probs = (float*)cml_malloc((size_t)n * sizeof(float));
    if (!probs)
        return n;
    cml_softmax_row_temp(logits, n, 1.0f, probs);
    float max_prob = 0.0f;
    for (int i = 0; i < n; i++)
        if (probs[i] > max_prob)
            max_prob = probs[i];

    float threshold = min_p * max_prob;
    int kept        = 0;
    for (int i = 0; i < n; i++) {
        if (probs[i] < threshold)
            logits[i] = -INFINITY;
        else
            kept++;
    }
    cml_free(probs);
    return kept;
}

void cml_logits_bias(float* logits, int n, const int* ids, const float* biases, int count) {
    if (!logits || n <= 0 || !ids || !biases || count <= 0)
        return;
    for (int k = 0; k < count; k++) {
        int id = ids[k];
        if (id < 0 || id >= n)
            continue;
        logits[id] += biases[k];
    }
}

void cml_logits_suppress_tokens(float* logits, int n, const int* ids, int count) {
    if (!logits || n <= 0 || !ids || count <= 0)
        return;
    for (int k = 0; k < count; k++) {
        int id = ids[k];
        if (id >= 0 && id < n)
            logits[id] = -INFINITY;
    }
}

void cml_logits_frequency_presence_penalty(float* logits, int n, const int* history, int hist_len,
                                           float frequency_penalty, float presence_penalty) {
    if (!logits || n <= 0 || !history || hist_len <= 0)
        return;
    if (frequency_penalty == 0.0f && presence_penalty == 0.0f)
        return;
    unsigned char* seen = (unsigned char*)cml_calloc((size_t)n, sizeof(unsigned char));
    if (!seen)
        return;
    for (int t = 0; t < hist_len; t++) {
        int id = history[t];
        if (id < 0 || id >= n)
            continue;
        logits[id] -= frequency_penalty;
        if (!seen[id]) {
            logits[id] -= presence_penalty;
            seen[id] = 1;
        }
    }
    cml_free(seen);
}

int cml_logits_no_repeat_ngram(float* logits, int n, const int* history, int hist_len,
                               int ngram_size) {
    if (!logits || n <= 0)
        return n;
    if (ngram_size <= 0 || !history || hist_len < ngram_size)
        return n;
    int prefix_len    = ngram_size - 1;
    const int* prefix = history + hist_len - prefix_len;
    int banned        = 0;
    for (int i = 0; i + ngram_size <= hist_len; i++) {
        int match = 1;
        for (int j = 0; j < prefix_len; j++)
            if (history[i + j] != prefix[j]) {
                match = 0;
                break;
            }
        if (match) {
            int tok = history[i + prefix_len];
            if (tok >= 0 && tok < n && logits[tok] != -INFINITY) {
                logits[tok] = -INFINITY;
                banned++;
            }
        }
    }
    return n - banned;
}

int cml_logits_typical(float* logits, int n, float typical_p) {
    if (!logits || n <= 0)
        return 0;
    if (typical_p <= 0.0f || typical_p >= 1.0f)
        return n;

    float* probs       = (float*)cml_malloc((size_t)n * sizeof(float));
    float* score       = (float*)cml_malloc((size_t)n * sizeof(float));
    CMLSortKey* ranked = NULL;
    int ranked_n       = 0;
    int kept           = n;
    if (probs && score) {
        cml_softmax_row_temp(logits, n, 1.0f, probs);
        simd_log_f32(probs, score, (size_t)n);
        float entropy = 0.0f;
        for (int i = 0; i < n; i++)
            if (probs[i] > 0.0f)
                entropy -= probs[i] * score[i];
        for (int i = 0; i < n; i++)
            score[i] = -fabsf((probs[i] > 0.0f ? -score[i] : 1e30f) - entropy);
        ranked = rank_descending(score, n, &ranked_n);
    }
    if (ranked)
        kept = mask_cumprob_tail(logits, probs, ranked, ranked_n, n, typical_p);
    cml_free(probs);
    cml_free(score);
    cml_free(ranked);
    return kept;
}
