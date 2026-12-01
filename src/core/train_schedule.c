#include "core/train_schedule.h"
#include "core/threefry.h"
#include "alloc/cml_allocator.h"
#include <string.h>

struct CMLTrainSchedule {
    const float* X;
    const float* Y;
    int num_samples;
    int feat;
    int label;
    int batch;
    int nsteps;
    int* plan; /* nsteps * batch sample indices, computed up front */
};

/**
 * Fill `perm` with a threefry-shuffled permutation of [0, n) (Fisher-Yates with
 * threefry-drawn swaps), deterministic in (seed, epoch).
 * @param perm (int*)
 * @param n (int)
 * @param seed (uint64_t)
 * @param epoch (int)
 * @return (void)
 */
static void shuffled_perm(int* perm, int n, uint64_t seed, int epoch) {
    for (int i = 0; i < n; i++)
        perm[i] = i;
    CMLRNGState rng;
    cml_rng_init(&rng, seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(epoch + 1));
    for (int i = n - 1; i > 0; i--) {
        uint32_t r;
        cml_rng_uint32(&rng, &r, 1);
        int j   = (int)(r % (uint32_t)(i + 1));
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
}

/**
 * Build a full training schedule: nsteps batches drawn from num_samples. Lays
 * out the whole sample order up front by concatenating reshuffled epochs until
 * the plan is filled, so every batch's membership is known before training.
 * @param X (const float*)
 * @param Y (const float*)
 * @param num_samples (int)
 * @param feat (int)
 * @param label (int)
 * @param batch (int)
 * @param nsteps (int)
 * @param seed (uint64_t)
 * @return (CMLTrainSchedule*)
 */
CMLTrainSchedule* cml_train_schedule_create(const float* X, const float* Y, int num_samples,
                                            int feat, int label, int batch, int nsteps,
                                            uint64_t seed) {
    if (!X || num_samples <= 0 || feat <= 0 || batch <= 0 || nsteps <= 0)
        return NULL;
    CMLTrainSchedule* s = (CMLTrainSchedule*)cml_calloc(1, sizeof(CMLTrainSchedule));
    if (!s)
        return NULL;
    s->X           = X;
    s->Y           = Y;
    s->num_samples = num_samples;
    s->feat        = feat;
    s->label       = label;
    s->batch       = batch;
    s->nsteps      = nsteps;

    size_t total = (size_t)nsteps * batch;
    s->plan      = (int*)cml_malloc(total * sizeof(int));
    int* perm    = (int*)cml_malloc((size_t)num_samples * sizeof(int));
    if (!s->plan || !perm) {
        cml_free(perm);
        cml_train_schedule_free(s);
        return NULL;
    }

    int epoch = 0, pos = num_samples; /* force a reshuffle on the first draw */
    for (size_t k = 0; k < total; k++) {
        if (pos >= num_samples) {
            shuffled_perm(perm, num_samples, seed, epoch++);
            pos = 0;
        }
        s->plan[k] = perm[pos++];
    }
    cml_free(perm);
    return s;
}

/**
 * Sample index used at (step, pos-within-batch), or -1 if out of range.
 * @param s (const CMLTrainSchedule*)
 * @param step (int)
 * @param within (int)
 * @return (int)
 */
int cml_train_schedule_index(const CMLTrainSchedule* s, int step, int within) {
    if (!s || step < 0 || step >= s->nsteps || within < 0 || within >= s->batch)
        return -1;
    return s->plan[(size_t)step * s->batch + within];
}

/**
 * Gather one step's batch into contiguous X/Y buffers (caller-sized).
 * @param s (const CMLTrainSchedule*)
 * @param step (int)
 * @param x_out (float*)
 * @param y_out (float*)
 * @return (int)
 */
int cml_train_schedule_batch(const CMLTrainSchedule* s, int step, float* x_out, float* y_out) {
    if (!s || step < 0 || step >= s->nsteps || !x_out)
        return -1;
    for (int b = 0; b < s->batch; b++) {
        int idx = s->plan[(size_t)step * s->batch + b];
        memcpy(x_out + (size_t)b * s->feat, s->X + (size_t)idx * s->feat,
               (size_t)s->feat * sizeof(float));
        if (y_out && s->Y && s->label > 0)
            memcpy(y_out + (size_t)b * s->label, s->Y + (size_t)idx * s->label,
                   (size_t)s->label * sizeof(float));
    }
    return 0;
}

/**
 * Total scalar sample slots in the plan (nsteps * batch).
 * @param s (const CMLTrainSchedule*)
 * @return (size_t)
 */
size_t cml_train_schedule_plan_len(const CMLTrainSchedule* s) {
    return s ? (size_t)s->nsteps * s->batch : 0;
}

/**
 * Free a schedule and its precomputed plan.
 * @param s (CMLTrainSchedule*)
 * @return (void)
 */
void cml_train_schedule_free(CMLTrainSchedule* s) {
    if (!s)
        return;
    cml_free(s->plan);
    cml_free(s);
}
