/* Whole-job-up-front training schedule: the full (nsteps x batch) sample plan is
 * materialized before any step runs. Within one epoch the plan is a true
 * permutation (every sample once, none repeated); the plan is deterministic and
 * reproducible from the seed and changes with it; a gathered batch returns the
 * exact feature/label rows for its planned indices. Replaces the per-step data
 * loader with a pre-specified schedule. */
#include "cml.h"
#include "core/train_schedule.h"
#include "test_harness.h"
#include <stdlib.h>
#include <string.h>

static int test_plan_is_permutation_within_epoch(void) {
    const int NS = 20, F = 3, L = 1, B = 5, STEPS = 4; /* STEPS*B == NS: one epoch */
    float X[60], Y[20];
    for (int i = 0; i < NS * F; i++)
        X[i] = (float)i;
    for (int i = 0; i < NS; i++)
        Y[i] = (float)i;
    CMLTrainSchedule* s = cml_train_schedule_create(X, Y, NS, F, L, B, STEPS, 123);
    int ok              = s && cml_train_schedule_plan_len(s) == (size_t)(STEPS * B);
    int seen[20]        = {0};
    for (int step = 0; ok && step < STEPS; step++)
        for (int w = 0; w < B; w++) {
            int idx = cml_train_schedule_index(s, step, w);
            if (idx < 0 || idx >= NS || seen[idx])
                ok = 0;
            else
                seen[idx] = 1;
        }
    for (int i = 0; ok && i < NS; i++)
        if (!seen[i])
            ok = 0; /* every sample appears exactly once */
    cml_train_schedule_free(s);
    return ok;
}

static int test_deterministic_and_seed_sensitive(void) {
    const int NS = 16, F = 2, L = 1, B = 4, STEPS = 10; /* wraps several epochs */
    float X[32], Y[16];
    for (int i = 0; i < NS * F; i++)
        X[i] = (float)(i % 7);
    for (int i = 0; i < NS; i++)
        Y[i] = (float)i;
    CMLTrainSchedule* a = cml_train_schedule_create(X, Y, NS, F, L, B, STEPS, 42);
    CMLTrainSchedule* b = cml_train_schedule_create(X, Y, NS, F, L, B, STEPS, 42);
    CMLTrainSchedule* c = cml_train_schedule_create(X, Y, NS, F, L, B, STEPS, 43);
    int same = 1, diff = 0;
    for (int step = 0; step < STEPS; step++)
        for (int w = 0; w < B; w++) {
            if (cml_train_schedule_index(a, step, w) != cml_train_schedule_index(b, step, w))
                same = 0;
            if (cml_train_schedule_index(a, step, w) != cml_train_schedule_index(c, step, w))
                diff = 1;
        }
    cml_train_schedule_free(a);
    cml_train_schedule_free(b);
    cml_train_schedule_free(c);
    return same && diff; /* same seed identical, different seed differs */
}

static int test_batch_gathers_correct_rows(void) {
    const int NS = 12, F = 3, L = 2, B = 4, STEPS = 3;
    float X[36], Y[24];
    for (int i = 0; i < NS * F; i++)
        X[i] = (float)(i + 1) * 0.5f;
    for (int i = 0; i < NS * L; i++)
        Y[i] = (float)(i + 1) * -0.25f;
    CMLTrainSchedule* s = cml_train_schedule_create(X, Y, NS, F, L, B, STEPS, 7);
    float xb[12], yb[8];
    int ok = 1;
    for (int step = 0; ok && step < STEPS; step++) {
        cml_train_schedule_batch(s, step, xb, yb);
        for (int b = 0; ok && b < B; b++) {
            int idx = cml_train_schedule_index(s, step, b);
            for (int f = 0; f < F; f++)
                if (xb[b * F + f] != X[idx * F + f])
                    ok = 0;
            for (int l = 0; l < L; l++)
                if (yb[b * L + l] != Y[idx * L + l])
                    ok = 0;
        }
    }
    cml_train_schedule_free(s);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== whole-job training schedule ===\n");
    TEST(plan_is_permutation_within_epoch);
    TEST(deterministic_and_seed_sensitive);
    TEST(batch_gathers_correct_rows);
    cml_cleanup();
    return TEST_SUMMARY();
}
