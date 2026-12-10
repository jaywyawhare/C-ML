#include "tensor/shard.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Allocate a sharded-tensor container with owned copies of `shape` and `devices`
 * and a zeroed shard array. Returns NULL on OOM (partial state is freed).
 * @param num_shards (int)
 * @param ndim (int)
 * @param shape (int*)
 * @param devices (DeviceType*)
 * @param axis (int)
 * @return (CMLShardedTensor*)
 */
static CMLShardedTensor* sharded_tensor_alloc(int num_shards, int ndim, int* shape,
                                              DeviceType* devices, int axis) {
    CMLShardedTensor* st = (CMLShardedTensor*)cml_calloc(1, sizeof(CMLShardedTensor));
    if (!st)
        return NULL;

    st->num_shards = num_shards;
    st->axis       = axis;
    st->ndim       = ndim;

    st->shape = (int*)cml_malloc((size_t)ndim * sizeof(int));
    if (!st->shape) {
        cml_free(st);
        return NULL;
    }
    memcpy(st->shape, shape, (size_t)ndim * sizeof(int));

    st->devices = (DeviceType*)cml_malloc((size_t)num_shards * sizeof(DeviceType));
    if (!st->devices) {
        cml_free(st->shape);
        cml_free(st);
        return NULL;
    }
    memcpy(st->devices, devices, (size_t)num_shards * sizeof(DeviceType));

    st->shards = (Tensor**)cml_calloc((size_t)num_shards, sizeof(Tensor*));
    if (!st->shards) {
        cml_free(st->devices);
        cml_free(st->shape);
        cml_free(st);
        return NULL;
    }

    return st;
}

/**
 * Realize `t` and return its float32 elements in dense row-major order; views are copied into
 * `*tmp`.
 * @param t (Tensor*)
 * @param tmp (Tensor**)
 * @return (const float*)
 */
static const float* shard_f32(Tensor* t, Tensor** tmp) {
    *tmp = NULL;
    if (!t)
        return NULL;
    if (t->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("shard: only float32 tensors are supported, got %s",
                  cml_dtype_to_string(t->dtype));
        return NULL;
    }
    const float* d = (const float*)tensor_data_ptr(t);
    if (!d)
        return NULL;
    if (t->is_contiguous || !t->strides)
        return d + t->storage_offset;
    *tmp = tensor_clone(t);
    return *tmp ? (const float*)(*tmp)->data : NULL;
}

/**
 * True when tensors `a` and `b` have the same rank and extents.
 * @param a (const Tensor*)
 * @param b (const Tensor*)
 * @return (bool)
 */
static bool shard_same_shape(const Tensor* a, const Tensor* b) {
    if (!a || !b || a->ndim != b->ndim)
        return false;
    for (int i = 0; i < a->ndim; i++)
        if (a->shape[i] != b->shape[i])
            return false;
    return true;
}

/**
 * Split `t` across `devices` along `axis` (negative indexes from the end) into
 * near-equal contiguous chunks. Returns NULL on bad args.
 * @param t (Tensor*)
 * @param devices (DeviceType*)
 * @param num_devices (int)
 * @param axis (int)
 * @return (CMLShardedTensor*)
 */
CMLShardedTensor* tensor_shard(Tensor* t, DeviceType* devices, int num_devices, int axis) {
    if (!t || !devices || num_devices <= 0) {
        LOG_ERROR("tensor_shard: invalid arguments");
        return NULL;
    }

    int norm_axis = axis < 0 ? t->ndim + axis : axis;
    if (norm_axis < 0 || norm_axis >= t->ndim) {
        LOG_ERROR("tensor_shard: axis %d out of range for ndim %d", axis, t->ndim);
        return NULL;
    }

    int dim_size = t->shape[norm_axis];
    int* sizes   = (int*)cml_malloc((size_t)num_devices * sizeof(int));
    if (!sizes)
        return NULL;

    int base      = dim_size / num_devices;
    int remainder = dim_size % num_devices;
    for (int i = 0; i < num_devices; i++) {
        sizes[i] = base + (i < remainder ? 1 : 0);
    }

    CMLShardedTensor* st = tensor_shard_with_sizes(t, devices, num_devices, norm_axis, sizes);
    cml_free(sizes);
    return st;
}

/**
 * Split `t` along `axis` into explicitly-sized chunks (must sum to the axis
 * length), copying each shard to its device. Returns NULL on mismatch or OOM.
 * @param t (Tensor*)
 * @param devices (DeviceType*)
 * @param num_devices (int)
 * @param axis (int)
 * @param sizes (int*)
 * @return (CMLShardedTensor*)
 */
CMLShardedTensor* tensor_shard_with_sizes(Tensor* t, DeviceType* devices, int num_devices, int axis,
                                          int* sizes) {
    if (!t || !devices || !sizes || num_devices <= 0) {
        LOG_ERROR("tensor_shard_with_sizes: invalid arguments");
        return NULL;
    }

    int norm_axis = axis < 0 ? t->ndim + axis : axis;
    if (norm_axis < 0 || norm_axis >= t->ndim) {
        LOG_ERROR("tensor_shard_with_sizes: axis %d out of range", axis);
        return NULL;
    }

    long total = 0;
    for (int i = 0; i < num_devices; i++) {
        if (sizes[i] < 0) {
            LOG_ERROR("tensor_shard_with_sizes: negative shard size %d", sizes[i]);
            return NULL;
        }
        total += sizes[i];
    }
    if (total != t->shape[norm_axis]) {
        LOG_ERROR("tensor_shard_with_sizes: sizes sum %ld != dim size %d", total,
                  t->shape[norm_axis]);
        return NULL;
    }

    Tensor* tmp      = NULL;
    const float* src = shard_f32(t, &tmp);
    if (!src) {
        LOG_ERROR("tensor_shard_with_sizes: failed to get tensor data");
        return NULL;
    }

    CMLShardedTensor* st = sharded_tensor_alloc(num_devices, t->ndim, t->shape, devices, norm_axis);
    if (!st) {
        tensor_free(tmp);
        return NULL;
    }

    size_t outer = 1;
    for (int i = 0; i < norm_axis; i++)
        outer *= (size_t)t->shape[i];

    size_t inner = 1;
    for (int i = norm_axis + 1; i < t->ndim; i++)
        inner *= (size_t)t->shape[i];

    int full_axis_size = t->shape[norm_axis];
    int offset         = 0;

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    for (int s = 0; s < num_devices; s++) {
        int shard_axis     = sizes[s];
        size_t shard_elems = outer * (size_t)shard_axis * inner;

        float* shard_data = (float*)cml_malloc(shard_elems ? shard_elems * sizeof(float) : 1);
        if (!shard_data) {
            LOG_ERROR("tensor_shard_with_sizes: allocation failed for shard %d", s);
            sharded_tensor_free(st);
            tensor_free(tmp);
            return NULL;
        }

        for (size_t o = 0; o < outer; o++) {
            const float* row_src =
                src + o * (size_t)full_axis_size * inner + (size_t)offset * inner;
            float* row_dst = shard_data + o * (size_t)shard_axis * inner;
            memcpy(row_dst, row_src, (size_t)shard_axis * inner * sizeof(float));
        }

        int* shard_shape = (int*)cml_malloc((size_t)t->ndim * sizeof(int));
        if (!shard_shape) {
            cml_free(shard_data);
            sharded_tensor_free(st);
            tensor_free(tmp);
            return NULL;
        }
        memcpy(shard_shape, t->shape, (size_t)t->ndim * sizeof(int));
        shard_shape[norm_axis] = shard_axis;

        cfg.device    = devices[s];
        st->shards[s] = tensor_from_data(shard_data, shard_shape, t->ndim, &cfg);
        cml_free(shard_data);
        cml_free(shard_shape);

        if (!st->shards[s]) {
            LOG_ERROR("tensor_shard_with_sizes: failed to create shard %d", s);
            sharded_tensor_free(st);
            tensor_free(tmp);
            return NULL;
        }

        offset += shard_axis;
    }

    tensor_free(tmp);
    return st;
}

/**
 * Concatenate the shards back along their split axis into one dense tensor on
 * the CPU. Returns NULL on bad args or OOM.
 * @param st (CMLShardedTensor*)
 * @return (Tensor*)
 */
Tensor* tensor_unshard(CMLShardedTensor* st) {
    if (!st || !st->shards || st->num_shards <= 0) {
        LOG_ERROR("tensor_unshard: invalid arguments");
        return NULL;
    }

    int axis = st->axis;
    int ndim = st->ndim;
    if (axis < 0 || axis >= ndim) {
        LOG_ERROR("tensor_unshard: axis %d out of range", axis);
        return NULL;
    }
    long axis_total = 0;
    for (int s = 0; s < st->num_shards; s++) {
        Tensor* shard = st->shards[s];
        if (!shard || shard->ndim != ndim) {
            LOG_ERROR("tensor_unshard: shard %d has the wrong rank", s);
            return NULL;
        }
        for (int d = 0; d < ndim; d++)
            if (d != axis && shard->shape[d] != st->shape[d]) {
                LOG_ERROR("tensor_unshard: shard %d shape mismatch on dim %d", s, d);
                return NULL;
            }
        axis_total += shard->shape[axis];
    }
    if (axis_total != st->shape[axis]) {
        LOG_ERROR("tensor_unshard: shard extents sum to %ld, expected %d", axis_total,
                  st->shape[axis]);
        return NULL;
    }

    size_t outer = 1;
    for (int i = 0; i < axis; i++)
        outer *= (size_t)st->shape[i];

    size_t inner = 1;
    for (int i = axis + 1; i < ndim; i++)
        inner *= (size_t)st->shape[i];

    size_t total_elems = outer * (size_t)st->shape[axis] * inner;
    float* out_data    = (float*)cml_malloc(total_elems ? total_elems * sizeof(float) : 1);
    if (!out_data) {
        LOG_ERROR("tensor_unshard: allocation failed");
        return NULL;
    }

    int offset         = 0;
    int full_axis_size = st->shape[axis];

    for (int s = 0; s < st->num_shards; s++) {
        Tensor* shard      = st->shards[s];
        Tensor* tmp        = NULL;
        const float* sdata = shard_f32(shard, &tmp);
        if (!sdata) {
            LOG_ERROR("tensor_unshard: failed to get data for shard %d", s);
            cml_free(out_data);
            return NULL;
        }

        int shard_axis = shard->shape[axis];
        for (size_t o = 0; o < outer; o++) {
            float* row_dst = out_data + o * (size_t)full_axis_size * inner + (size_t)offset * inner;
            const float* row_src = sdata + o * (size_t)shard_axis * inner;
            memcpy(row_dst, row_src, (size_t)shard_axis * inner * sizeof(float));
        }
        tensor_free(tmp);

        offset += shard_axis;
    }

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* result = tensor_from_data(out_data, st->shape, ndim, &cfg);
    cml_free(out_data);
    return result;
}

/**
 * Free a sharded tensor: every shard tensor plus the shape/device arrays.
 * @param st (CMLShardedTensor*)
 * @return (void)
 */
void sharded_tensor_free(CMLShardedTensor* st) {
    if (!st)
        return;
    if (st->shards) {
        for (int i = 0; i < st->num_shards; i++) {
            if (st->shards[i])
                tensor_free(st->shards[i]);
        }
        cml_free(st->shards);
    }
    cml_free(st->shape);
    cml_free(st->devices);
    cml_free(st);
}

/**
 * Element-wise add two identically-sharded tensors shard by shard, keeping each
 * shard on its own device. Returns NULL on a layout mismatch or OOM.
 * @param a (CMLShardedTensor*)
 * @param b (CMLShardedTensor*)
 * @return (CMLShardedTensor*)
 */
CMLShardedTensor* sharded_add(CMLShardedTensor* a, CMLShardedTensor* b) {
    if (!a || !b) {
        LOG_ERROR("sharded_add: NULL argument");
        return NULL;
    }
    if (a->num_shards != b->num_shards) {
        LOG_ERROR("sharded_add: shard count mismatch (%d vs %d)", a->num_shards, b->num_shards);
        return NULL;
    }
    if (a->axis != b->axis) {
        LOG_ERROR("sharded_add: axis mismatch (%d vs %d)", a->axis, b->axis);
        return NULL;
    }

    CMLShardedTensor* result =
        sharded_tensor_alloc(a->num_shards, a->ndim, a->shape, a->devices, a->axis);
    if (!result)
        return NULL;

    for (int s = 0; s < a->num_shards; s++) {
        Tensor* sa = a->shards[s];
        Tensor* sb = b->shards[s];
        if (!shard_same_shape(sa, sb)) {
            LOG_ERROR("sharded_add: shard %d shape mismatch", s);
            sharded_tensor_free(result);
            return NULL;
        }
        Tensor *ta = NULL, *tb = NULL;
        const float* da = shard_f32(sa, &ta);
        const float* db = shard_f32(sb, &tb);
        if (!da || !db) {
            LOG_ERROR("sharded_add: failed to get data for shard %d", s);
            tensor_free(ta);
            tensor_free(tb);
            sharded_tensor_free(result);
            return NULL;
        }

        size_t n   = sa->numel;
        float* out = (float*)cml_malloc(n ? n * sizeof(float) : 1);
        if (!out) {
            tensor_free(ta);
            tensor_free(tb);
            sharded_tensor_free(result);
            return NULL;
        }

        for (size_t i = 0; i < n; i++)
            out[i] = da[i] + db[i];
        tensor_free(ta);
        tensor_free(tb);

        TensorConfig cfg = {
            .dtype = DTYPE_FLOAT32, .device = a->devices[s], .has_dtype = true, .has_device = true};
        result->shards[s] = tensor_from_data(out, sa->shape, sa->ndim, &cfg);
        cml_free(out);

        if (!result->shards[s]) {
            sharded_tensor_free(result);
            return NULL;
        }
    }

    return result;
}

/**
 * Sum all shards element-wise and replicate the result back to every device
 * (NCCL-style all-reduce). Returns NULL on bad args or OOM.
 * @param st (CMLShardedTensor*)
 * @return (CMLShardedTensor*)
 */
CMLShardedTensor* sharded_allreduce_sum(CMLShardedTensor* st) {
    if (!st || st->num_shards <= 0) {
        LOG_ERROR("sharded_allreduce_sum: invalid arguments");
        return NULL;
    }

    Tensor* first = st->shards[0];
    if (!first)
        return NULL;
    tensor_ensure_executed(first);
    for (int s = 1; s < st->num_shards; s++) {
        if (!shard_same_shape(first, st->shards[s])) {
            LOG_ERROR("sharded_allreduce_sum: shard %d shape differs from shard 0", s);
            return NULL;
        }
    }
    size_t numel = first->numel;

    float* sum_data = (float*)cml_calloc(numel ? numel : 1, sizeof(float));
    if (!sum_data)
        return NULL;

    for (int s = 0; s < st->num_shards; s++) {
        Tensor* tmp     = NULL;
        const float* sd = shard_f32(st->shards[s], &tmp);
        if (!sd) {
            cml_free(sum_data);
            return NULL;
        }
        for (size_t i = 0; i < numel; i++)
            sum_data[i] += sd[i];
        tensor_free(tmp);
    }

    CMLShardedTensor* result =
        sharded_tensor_alloc(st->num_shards, first->ndim, first->shape, st->devices, st->axis);
    if (!result) {
        cml_free(sum_data);
        return NULL;
    }

    for (int s = 0; s < st->num_shards; s++) {
        TensorConfig cfg  = {.dtype      = DTYPE_FLOAT32,
                             .device     = st->devices[s],
                             .has_dtype  = true,
                             .has_device = true};
        result->shards[s] = tensor_from_data(sum_data, first->shape, first->ndim, &cfg);
        if (!result->shards[s]) {
            cml_free(sum_data);
            sharded_tensor_free(result);
            return NULL;
        }
    }

    cml_free(sum_data);
    return result;
}

/**
 * Naive row-major [M,K] x [K,N] -> [M,N] matmul into `out`.
 * @param a (const float*)
 * @param M (int)
 * @param K (int)
 * @param b (const float*)
 * @param N (int)
 * @param out (float*)
 * @return (void)
 */
static void matmul_2d(const float* a, int M, int K, const float* b, int N, float* out) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a[(size_t)i * K + k] * b[(size_t)k * N + j];
            }
            out[(size_t)i * N + j] = sum;
        }
    }
}

/**
 * Distributed 2-D matmul for row-sharded or inner-dim-sharded inputs; NULL for other layouts.
 * @param a (CMLShardedTensor*)
 * @param b (CMLShardedTensor*)
 * @return (CMLShardedTensor*)
 */
CMLShardedTensor* sharded_matmul(CMLShardedTensor* a, CMLShardedTensor* b) {
    if (!a || !b) {
        LOG_ERROR("sharded_matmul: NULL argument");
        return NULL;
    }
    if (a->ndim != 2 || b->ndim != 2) {
        LOG_ERROR("sharded_matmul: only 2-D tensors supported");
        return NULL;
    }
    if (a->num_shards != b->num_shards) {
        LOG_ERROR("sharded_matmul: shard count mismatch");
        return NULL;
    }

    int num_shards = a->num_shards;
    int M          = a->shape[0];
    int K          = a->shape[1];
    int N          = b->shape[1];
    if (b->shape[0] != K) {
        LOG_ERROR("sharded_matmul: inner dimension mismatch (%d vs %d)", K, b->shape[0]);
        return NULL;
    }

    if (a->axis == 1 && b->axis == 0) {
        int out_shape[2] = {M, N};

        CMLShardedTensor* partial = sharded_tensor_alloc(num_shards, 2, out_shape, a->devices, 0);
        if (!partial)
            return NULL;

        for (int s = 0; s < num_shards; s++) {
            Tensor* sa = a->shards[s];
            Tensor* sb = b->shards[s];
            if (!sa || !sb || sa->ndim != 2 || sb->ndim != 2 || sa->shape[0] != M ||
                sb->shape[1] != N || sa->shape[1] != sb->shape[0]) {
                LOG_ERROR("sharded_matmul: shard %d shapes are incompatible", s);
                sharded_tensor_free(partial);
                return NULL;
            }
            Tensor *ta = NULL, *tb = NULL;
            const float* da = shard_f32(sa, &ta);
            const float* db = shard_f32(sb, &tb);
            if (!da || !db) {
                tensor_free(ta);
                tensor_free(tb);
                sharded_tensor_free(partial);
                return NULL;
            }

            int local_K = sa->shape[1];
            float* out  = (float*)cml_malloc((size_t)M * N * sizeof(float) + 1);
            if (!out) {
                tensor_free(ta);
                tensor_free(tb);
                sharded_tensor_free(partial);
                return NULL;
            }

            matmul_2d(da, M, local_K, db, N, out);
            tensor_free(ta);
            tensor_free(tb);

            TensorConfig cfg   = {.dtype      = DTYPE_FLOAT32,
                                  .device     = a->devices[s],
                                  .has_dtype  = true,
                                  .has_device = true};
            partial->shards[s] = tensor_from_data(out, out_shape, 2, &cfg);
            cml_free(out);

            if (!partial->shards[s]) {
                sharded_tensor_free(partial);
                return NULL;
            }
        }

        CMLShardedTensor* result = sharded_allreduce_sum(partial);
        sharded_tensor_free(partial);
        return result;
    } else if (a->axis == 0) {
        int out_shape[2]         = {M, N};
        CMLShardedTensor* result = sharded_tensor_alloc(num_shards, 2, out_shape, a->devices, 0);
        if (!result)
            return NULL;

        for (int s = 0; s < num_shards; s++) {
            Tensor* sa = a->shards[s];
            Tensor* sb = b->shards[s];
            if (!sa || !sb || sa->ndim != 2 || sb->ndim != 2 || sa->shape[1] != K ||
                sb->shape[0] != K || sb->shape[1] != N) {
                LOG_ERROR("sharded_matmul: shard %d shapes are incompatible (B must be replicated)",
                          s);
                sharded_tensor_free(result);
                return NULL;
            }
            Tensor *ta = NULL, *tb = NULL;
            const float* da = shard_f32(sa, &ta);
            const float* db = shard_f32(sb, &tb);
            if (!da || !db) {
                tensor_free(ta);
                tensor_free(tb);
                sharded_tensor_free(result);
                return NULL;
            }

            int local_M            = sa->shape[0];
            int shard_out_shape[2] = {local_M, N};
            float* out             = (float*)cml_malloc((size_t)local_M * N * sizeof(float) + 1);
            if (!out) {
                tensor_free(ta);
                tensor_free(tb);
                sharded_tensor_free(result);
                return NULL;
            }

            matmul_2d(da, local_M, K, db, N, out);
            tensor_free(ta);
            tensor_free(tb);

            TensorConfig cfg  = {.dtype      = DTYPE_FLOAT32,
                                 .device     = a->devices[s],
                                 .has_dtype  = true,
                                 .has_device = true};
            result->shards[s] = tensor_from_data(out, shard_out_shape, 2, &cfg);
            cml_free(out);

            if (!result->shards[s]) {
                sharded_tensor_free(result);
                return NULL;
            }
        }

        return result;
    } else {
        LOG_ERROR("sharded_matmul: unsupported sharding config (a.axis=%d, b.axis=%d)", a->axis,
                  b->axis);
        return NULL;
    }
}

/**
 * Copy `t` in full onto each device, producing a replicated (unsharded) tensor.
 * Returns NULL on bad args or OOM.
 * @param t (Tensor*)
 * @param devices (DeviceType*)
 * @param num_devices (int)
 * @return (CMLShardedTensor*)
 */
CMLShardedTensor* tensor_replicate(Tensor* t, DeviceType* devices, int num_devices) {
    if (!t || !devices || num_devices <= 0) {
        LOG_ERROR("tensor_replicate: invalid arguments");
        return NULL;
    }

    Tensor* tmp      = NULL;
    const float* src = shard_f32(t, &tmp);
    if (!src) {
        LOG_ERROR("tensor_replicate: failed to get tensor data");
        return NULL;
    }

    CMLShardedTensor* st = sharded_tensor_alloc(num_devices, t->ndim, t->shape, devices, 0);
    if (!st) {
        tensor_free(tmp);
        return NULL;
    }

    for (int i = 0; i < num_devices; i++) {
        TensorConfig cfg = {
            .dtype = DTYPE_FLOAT32, .device = devices[i], .has_dtype = true, .has_device = true};
        st->shards[i] = tensor_from_data(src, t->shape, t->ndim, &cfg);
        if (!st->shards[i]) {
            sharded_tensor_free(st);
            tensor_free(tmp);
            return NULL;
        }
    }

    tensor_free(tmp);
    return st;
}
