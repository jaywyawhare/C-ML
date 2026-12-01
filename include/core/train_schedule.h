#ifndef CML_CORE_TRAIN_SCHEDULE_H
#define CML_CORE_TRAIN_SCHEDULE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Whole-training-job-up-front schedule.
 *
 * Hotz's point: rather than a data loader that pulls a batch each step inside a
 * Python loop, specify the entire job up front -- every step's samples as one
 * (nsteps x batch) plan -- so the backend sees the whole schedule and nothing is
 * decided per step at runtime. This materializes that plan deterministically
 * from a seed (threefry-shuffled epochs, reshuffled each epoch, wrapping across
 * epochs) so the sample order is fixed, reproducible and inspectable before the
 * first step runs. A batch is then a gather of precomputed indices, not a loader
 * callback.
 */
typedef struct CMLTrainSchedule CMLTrainSchedule;

/**
 * @brief Build a full training schedule: nsteps batches drawn from num_samples.
 * @param X const float*
 * @param Y const float*
 * @param num_samples int
 * @param feat int
 * @param label int
 * @param batch int
 * @param nsteps int
 * @param seed uint64_t
 * @return CMLTrainSchedule*
 */
CMLTrainSchedule* cml_train_schedule_create(const float* X, const float* Y, int num_samples,
                                            int feat, int label, int batch, int nsteps,
                                            uint64_t seed);

/**
 * @brief Sample index used at (step, pos-within-batch), or -1 if out of range.
 * @param s const CMLTrainSchedule*
 * @param step int
 * @param within int
 * @return int
 */
int cml_train_schedule_index(const CMLTrainSchedule* s, int step, int within);

/**
 * @brief Gather one step's batch into contiguous X/Y buffers (caller-sized).
 * @param s const CMLTrainSchedule*
 * @param step int
 * @param x_out float*
 * @param y_out float*
 * @return int
 */
int cml_train_schedule_batch(const CMLTrainSchedule* s, int step, float* x_out, float* y_out);

/**
 * @brief Total scalar sample slots in the plan (nsteps * batch).
 * @param s const CMLTrainSchedule*
 * @return size_t
 */
size_t cml_train_schedule_plan_len(const CMLTrainSchedule* s);

/**
 * @brief Free a schedule and its precomputed plan.
 * @param s CMLTrainSchedule*
 * @return void
 */
void cml_train_schedule_free(CMLTrainSchedule* s);

#ifdef __cplusplus
}
#endif

#endif
