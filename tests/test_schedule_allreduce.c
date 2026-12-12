#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>

#include "cml.h"
#include "ops/ir/schedule.h"
#include "ops/ir/schedule_allreduce.h"
#include "test_harness.h"

#define EPS 1e-4f

static Tensor* mk1d(const float* d, int n) {
    int shape[1]     = {n};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    return tensor_from_data(d, shape, 1, &cfg);
}

/**
 * run(SUM) over N identical replicas → each element scaled by N (not doubled).
 * @return (int)
 */
static int test_run_sum_scales_by_device_count(void) {
    float d[8]  = {1, 2, 3, 4, 5, 6, 7, 8};
    Tensor* t   = mk1d(d, 8);
    int devs[4] = {0, 1, 2, 3};

    ScheduleAllReduce* ar = schedule_allreduce_build(t, AR_OP_SUM, AR_ALGO_RING, devs, 4);
    if (!ar) {
        tensor_free(t);
        return 0;
    }

    int ok = (schedule_allreduce_run(ar) == 0);
    tensor_ensure_executed(t);
    const float* out = (const float*)tensor_data_ptr(t);
    for (int i = 0; i < 8 && ok; i++)
        if (fabsf(out[i] - d[i] * 4.0f) > EPS) {
            printf("(run[%d]=%f want %f) ", i, out[i], d[i] * 4.0f);
            ok = 0;
        }

    schedule_allreduce_free(ar);
    tensor_free(t);
    return ok;
}

/**
 * Executing the plan's steps over distinct per-rank buffers leaves every rank with the sum.
 * @param algo (AllReduceAlgo)
 * @param n (int)
 * @param numel (int)
 * @return (int)
 */
static int plan_reduces_to_sum(AllReduceAlgo algo, int n, int numel) {
    float base[16]        = {0};
    Tensor* t             = mk1d(base, numel);
    int devs[8]           = {0, 1, 2, 3, 4, 5, 6, 7};
    ScheduleAllReduce* ar = t ? schedule_allreduce_build(t, AR_OP_SUM, algo, devs, n) : NULL;
    float buf[8][16];
    for (int r = 0; r < n; r++)
        for (int i = 0; i < numel; i++)
            buf[r][i] = (float)((r + 1) * 100 + i);
    int ok = ar != NULL;
    for (int s = 0; ok && s < ar->num_steps; s++) {
        const AllReduceStep* st = &ar->steps[s];
        size_t off = st->chunk_offset / sizeof(float), cnt = st->chunk_bytes / sizeof(float);
        ok = st->src_rank >= 0 && st->src_rank < n && st->dst_rank >= 0 && st->dst_rank < n &&
             off + cnt <= (size_t)numel;
        for (size_t i = off; ok && i < off + cnt; i++)
            buf[st->dst_rank][i] =
                st->is_reduce ? buf[st->dst_rank][i] + buf[st->src_rank][i] : buf[st->src_rank][i];
    }
    for (int r = 0; ok && r < n; r++)
        for (int i = 0; ok && i < numel; i++) {
            float want = 0;
            for (int q = 0; q < n; q++)
                want += (float)((q + 1) * 100 + i);
            ok = fabsf(buf[r][i] - want) <= EPS;
        }
    schedule_allreduce_free(ar);
    tensor_free(t);
    return ok;
}

/**
 * Every algorithm's step plan computes the all-reduce, including uneven buffer splits.
 * @return (int)
 */
static int test_plans_compute_allreduce(void) {
    return plan_reduces_to_sum(AR_ALGO_RING, 3, 10) && plan_reduces_to_sum(AR_ALGO_FLAT, 4, 10) &&
           plan_reduces_to_sum(AR_ALGO_TREE, 4, 10) && plan_reduces_to_sum(AR_ALGO_TREE, 3, 7) &&
           plan_reduces_to_sum(AR_ALGO_RECURSIVE_HALVING, 4, 10) &&
           plan_reduces_to_sum(AR_ALGO_RECURSIVE_HALVING, 8, 13) &&
           plan_reduces_to_sum(AR_ALGO_RECURSIVE_HALVING, 2, 5);
}

/**
 * inject appends one SCHED_COPY item per all-reduce step; free stays consistent.
 * @return (int)
 */
static int test_inject_appends_copy_items(void) {
    CMLGraph_t g   = cml_ir_new(IR_TARGET_C);
    CMLSchedule* s = cml_schedule_create(g, NULL);
    if (!s) {
        cml_ir_free(g);
        return 0;
    }
    int before = s->num_items;

    float d[16];
    for (int i = 0; i < 16; i++)
        d[i] = (float)i;
    Tensor* t             = mk1d(d, 16);
    int devs[4]           = {0, 1, 2, 3};
    ScheduleAllReduce* ar = schedule_allreduce_build(t, AR_OP_SUM, AR_ALGO_RING, devs, 4);
    if (!ar) {
        cml_schedule_free(s);
        cml_ir_free(g);
        tensor_free(t);
        return 0;
    }

    int rc = schedule_allreduce_inject(s, ar);
    int ok = (rc == 0) && (s->num_items == before + ar->num_steps) && (ar->num_steps > 0);
    for (int i = before; i < s->num_items && ok; i++) {
        const CMLScheduleItem* it = cml_schedule_get_item(s, i);
        if (!it || it->type != SCHED_COPY) {
            printf("(item %d not COPY) ", i);
            ok = 0;
        }
    }

    schedule_allreduce_free(ar);
    cml_schedule_free(s);
    cml_ir_free(g);
    tensor_free(t);
    return ok;
}

#undef TEST
#define TEST(fn)                                                                                   \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  %-50s ", #fn);                                                                   \
        fflush(stdout);                                                                            \
        if (fn()) {                                                                                \
            tests_passed++;                                                                        \
            printf("[PASS]\n");                                                                    \
        } else                                                                                     \
            printf("[FAIL]\n");                                                                    \
    } while (0)

int main(void) {
    printf("Schedule all-reduce planner tests:\n");
    TEST(test_run_sum_scales_by_device_count);
    TEST(test_inject_appends_copy_items);
    TEST(test_plans_compute_allreduce);
    return TEST_SUMMARY();
}
