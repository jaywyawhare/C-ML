#include "ops/ir/internal.h"
#include "ops/ir/cpu_lazy_materialize.h"
#include "alloc/cml_allocator.h"
#include "backend/threadpool.h"
#include "tensor/dtype_access.h"
#include <stdatomic.h>
#include <string.h>

#define INDEX_BLOCK 256

typedef struct {
    const Tensor* index;
    const size_t *index_str, *into_str, *from_str, *box;
    size_t limit, step, rows, columns;
    int dim, last;
    CMLIndexRule rule;
    bool by_column;
    CMLIndexVisit visit;
    void* user;
    atomic_bool failed;
} WalkJob;

/**
 * Decode n positions, giving -1 for each one outside [0, limit).
 * @param index (const Tensor*)
 * @param at (size_t) - element offset of the first position
 * @param stride (size_t) - elements between positions
 * @param n (size_t)
 * @param limit (size_t) - at most INT_MAX
 * @param rule (CMLIndexRule)
 * @param out (int*)
 * @return (bool) whether every position was in range
 */
static bool decode_index(const Tensor* index, size_t at, size_t stride, size_t n, size_t limit,
                         CMLIndexRule rule, int* out) {
    double low = rule == CML_INDEX_TRUNCATE ? -0x1.fffffffffffffp-1 : 0.0, high = (double)limit;
    int64_t top = (int64_t)limit;
    int all     = 0;
#define DECODE(DT, T, VALID)                                                                       \
    case DT: {                                                                                     \
        const T* p = (const T*)index->data + at;                                                   \
        for (size_t i = 0; i < n; i++) {                                                           \
            T v    = p[i * stride];                                                                \
            out[i] = (VALID) ? (int)v : -1;                                                        \
            all |= out[i];                                                                         \
        }                                                                                          \
        break;                                                                                     \
    }
    switch (index->dtype) {
        DECODE(DTYPE_INT32, int32_t, v >= 0 && v < top)
        DECODE(DTYPE_INT64, int64_t, v >= 0 && v < top)
        DECODE(DTYPE_FLOAT32, float, v >= low && v < high)
    default:
        for (size_t i = 0; i < n; i++) {
            double v = cml_load_f64(index->data, at + i * stride, index->dtype);
            out[i]   = v >= low && v < high ? (int)v : -1;
            all |= out[i];
        }
    }
#undef DECODE
    return all >= 0;
}

/**
 * Visit the rows of a walk: all columns of some outer slabs, or some columns of every slab.
 * @param data (void*) - WalkJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void walk_task(void* data, size_t start, size_t end) {
    WalkJob* j = data;
    int at[INDEX_BLOCK];
    size_t c0 = j->by_column ? start : 0, c1 = j->by_column ? end : j->columns;
    size_t r0 = j->by_column ? 0 : start * j->rows, r1 = j->by_column ? j->rows : end * j->rows;
    for (size_t r = r0; r < r1; r++) {
        size_t rem = r, index = j->index->storage_offset, into = 0, from = 0;
        for (int d = j->last - 1; d >= 0; d--) {
            size_t c = rem % j->box[d];
            rem /= j->box[d];
            index += c * j->index_str[d];
            into += d == j->dim ? 0 : c * j->into_str[d];
            from += c * j->from_str[d];
        }
        for (size_t c = c0, n; c < c1; c += n) {
            n = c1 - c < INDEX_BLOCK ? c1 - c : INDEX_BLOCK;
            if (!decode_index(j->index, index + c * j->index_str[j->last], j->index_str[j->last], n,
                              j->limit, j->rule, at) &&
                j->rule == CML_INDEX_CHECK) {
                atomic_store(&j->failed, true);
                return;
            }
            j->visit(j->user, at, into + c * j->step, from + c, j->into_str[j->dim], j->step, n);
        }
    }
}

bool cml_index_walk(const Tensor* index, int dim, const int* into_shape, const int* from_shape,
                    CMLIndexRule rule, bool ordered, CMLIndexVisit visit, void* user) {
    int nd = index->ndim, last = nd - 1;
    size_t index_str[CML_MAX_NDIM], into_str[CML_MAX_NDIM], from_str[CML_MAX_NDIM];
    size_t box[CML_MAX_NDIM], total = 1, outer = 1;
    cml_strides_nd(index->shape, nd, index_str);
    cml_strides_nd(into_shape, nd, into_str);
    cml_strides_nd(from_shape, nd, from_str);
    for (int d = 0; d < nd; d++) {
        int n  = index->shape[d] < from_shape[d] ? index->shape[d] : from_shape[d];
        box[d] = (size_t)(d != dim && into_shape[d] < n ? into_shape[d] : n);
        total *= box[d];
        outer *= d < dim ? box[d] : 1;
        if (!index->is_contiguous && index->strides)
            index_str[d] = index->strides[d];
    }
    if (total == 0)
        return true;
    size_t rows = total / box[last];
    WalkJob job = {.index     = index,
                   .index_str = index_str,
                   .into_str  = into_str,
                   .from_str  = from_str,
                   .box       = box,
                   .limit     = (size_t)into_shape[dim],
                   .step      = dim < last,
                   .columns   = box[last],
                   .dim       = dim,
                   .last      = last,
                   .rule      = rule,
                   .by_column = (dim < last || !ordered) && box[last] > outer,
                   .visit     = visit,
                   .user      = user};
    job.rows    = job.by_column ? rows : rows / outer;
    cpu_parallel(walk_task, &job, job.by_column ? box[last] : outer, total);
    return !atomic_load(&job.failed);
}

typedef struct {
    char* dst;
    const char* src;
    size_t esz;
    bool gather;
} MoveJob;

/**
 * Copy one run between indexed positions and a row: into the positions, or out of them.
 * @param user (void*) - MoveJob
 * @param at (const int*)
 * @param into (size_t)
 * @param from (size_t)
 * @param along (size_t)
 * @param step (size_t)
 * @param n (size_t)
 * @return (void)
 */
static void move_visit(void* user, const int* at, size_t into, size_t from, size_t along,
                       size_t step, size_t n) {
    const MoveJob job = *(const MoveJob*)user, *j = &job;
#define MOVE(ESZ)                                                                                  \
    for (size_t i = 0; i < n; i++) {                                                               \
        size_t cell = into + i * step + (size_t)at[i] * along;                                     \
        memcpy(j->dst + (j->gather ? from + i : cell) * (ESZ),                                     \
               j->src + (j->gather ? cell : from + i) * (ESZ), ESZ);                               \
    }                                                                                              \
    break;
    switch (j->esz) {
    case 1:
        MOVE(1)
    case 2:
        MOVE(2)
    case 4:
        MOVE(4)
    case 8:
        MOVE(8)
    default:
        MOVE(16)
    }
#undef MOVE
}

bool cml_take_along(const void* src, const int* shape, const Tensor* index, int dim, size_t esz,
                    void* out) {
    MoveJob job = {out, src, esz, true};
    return cml_index_walk(index, dim, shape, index->shape, CML_INDEX_CHECK, false, move_visit,
                          &job);
}

/**
 * Overwrite indexed positions of a copy of the first input; the last write to each one wins.
 * @param node (const struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
static bool exec_scatter(const struct IRNode* node, Tensor* out) {
    const Tensor *a = node->inputs[0], *index = node->inputs[1], *src = node->inputs[2];
    int nd = out->ndim, dim = node->params ? ((const ScatterParams*)node->params)->dim : 0;
    dim += dim < 0 ? nd : 0;
    if (dim < 0 || dim >= nd || index->ndim != nd || src->ndim != nd || src->dtype != out->dtype ||
        a->dtype != out->dtype)
        return false;
    for (int d = 0; d < nd; d++)
        if (index->shape[d] > src->shape[d] || (d != dim && index->shape[d] > out->shape[d]))
            return false;
    MoveJob job = {out->data, src->data, cml_dtype_size(out->dtype), false};
    threadpool_memcpy(out->data, a->data, out->numel * job.esz);
    return cml_index_walk(index, dim, out->shape, src->shape, CML_INDEX_CHECK, true, move_visit,
                          &job);
}

typedef struct {
    const float* src;
    float* out;
    const int* at;
    size_t count, limit, inner;
    bool by_target;
} AddJob;

/**
 * Add one run of source values at its indexed positions, skipping those marked -1.
 * @param user (void*) - AddJob
 * @param at (const int*)
 * @param into (size_t)
 * @param from (size_t)
 * @param along (size_t)
 * @param step (size_t)
 * @param n (size_t)
 * @return (void)
 */
static void add_visit(void* user, const int* at, size_t into, size_t from, size_t along,
                      size_t step, size_t n) {
    const AddJob* j  = user;
    float* out       = j->out;
    const float* src = j->src + from;
    for (size_t i = 0; i < n; i++)
        if (at[i] >= 0)
            out[into + i * step + (size_t)at[i] * along] += src[i];
}

/**
 * Zero and accumulate target slices [start, end) of one slab, or whole slabs [start, end).
 * @param data (void*) - AddJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void add_slices_task(void* data, size_t start, size_t end) {
    const AddJob* j = data;
    size_t slab     = j->by_target ? 1 : j->limit;
    size_t o1 = j->by_target ? 1 : end, lo = j->by_target ? start : 0;
    size_t hi = j->by_target ? end : j->limit;
    memset(j->out + start * slab * j->inner, 0, (end - start) * slab * j->inner * sizeof(float));
    for (size_t o = j->by_target ? 0 : start; o < o1; o++)
        for (size_t i = o * j->count; i < (o + 1) * j->count; i++) {
            if (j->at[i] < 0 || (size_t)j->at[i] < lo || (size_t)j->at[i] >= hi)
                continue;
            float* restrict out = j->out + (o * j->limit + (size_t)j->at[i]) * j->inner;
            const float* src    = j->src + i * j->inner;
            for (size_t k = 0; k < j->inner; k++)
                out[k] += src[k];
        }
}

/**
 * Sum float32 slices, or single elements, of the source into zeros at indexed positions.
 * @param node (const struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
static bool exec_scatter_add(const struct IRNode* node, Tensor* out) {
    const Tensor *index = node->inputs[0], *src = node->inputs[1];
    const ScatterAddParams* p = node->params;
    int dim                   = p ? p->dim : -1;
    dim += p && dim < 0 ? src->ndim : 0;
    if (dim < 0 || dim >= src->ndim || src->ndim > CML_MAX_NDIM || p->dim_size <= 0 ||
        src->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32)
        return false;
    AddJob job   = {.src = src->data, .out = out->data, .limit = (size_t)p->dim_size};
    size_t outer = 1;
    cml_lanes_of(src, dim, &outer, &job.count, &job.inner);
    if (index->numel == src->numel) {
        Tensor view         = *index;
        view.shape          = src->shape;
        view.ndim           = src->ndim;
        view.strides        = NULL;
        view.is_contiguous  = true;
        view.storage_offset = 0;
        cml_cpu_lazy_fill(out, 0.0f);
        return cml_index_walk(&view, dim, out->shape, src->shape, CML_INDEX_TRUNCATE, true,
                              add_visit, &job);
    }
    if (index->numel != outer * job.count)
        return false;
    int* at = cml_malloc(index->numel * sizeof(int));
    if (!at)
        return false;
    decode_index(index, 0, 1, index->numel, job.limit, CML_INDEX_TRUNCATE, at);
    job.at        = at;
    job.by_target = outer == 1;
    cpu_parallel(add_slices_task, &job, job.by_target ? job.limit : outer, src->numel);
    cml_free(at);
    return true;
}

#define SORT_LANES 16
#define SORT_WORK 16
#define SORT_WIDE_MIN 4096

typedef struct {
    const float* in;
    Tensor* out;
    size_t count, inner;
    bool descending, indices;
    atomic_bool failed;
} SortJob;

/**
 * Stable radix sort of a lane by the high half of each key.
 * @param keys (uint64_t*)
 * @param scratch (uint64_t*)
 * @param n (size_t)
 * @param next (uint32_t*) - room for four 256-entry or three 2048-entry tables
 * @return (void)
 */
static void sort_lane(uint64_t* keys, uint64_t* scratch, size_t n, uint32_t* next) {
    int bits = n < SORT_WIDE_MIN ? 8 : 11, passes = (31 + bits) / bits;
    size_t buckets = (size_t)1 << bits, mask = buckets - 1;
    memset(next, 0, (size_t)passes * buckets * sizeof(*next));
    for (size_t i = 0; i < n; i++)
        for (int p = 0; p < passes; p++)
            next[(size_t)p * buckets + (keys[i] >> (32 + p * bits) & mask)]++;
    uint64_t *from = keys, *to = scratch;
    for (int p = 0; p < passes; p++) {
        uint32_t* at = next + (size_t)p * buckets;
        int shift    = 32 + p * bits;
        if (at[from[0] >> shift & mask] == n)
            continue;
        for (size_t b = 0, sum = 0; b < buckets; b++) {
            uint32_t held = at[b];
            at[b]         = (uint32_t)sum;
            sum += held;
        }
        for (size_t i = 0; i < n; i++)
            to[at[from[i] >> shift & mask]++] = from[i];
        uint64_t* swap = from;
        from           = to;
        to             = swap;
    }
    if (from != keys)
        memcpy(keys, from, n * sizeof(*keys));
}

/**
 * Sort lanes [start, end), copying neighbouring ones out together, and write values or indices.
 * @param data (void*) - SortJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void sort_task(void* data, size_t start, size_t end) {
    SortJob* j = data;
    size_t n = j->count, wide = n < SORT_WIDE_MIN && j->inner > 1 ? SORT_LANES : 1;
    size_t tables = 3 * 2048 * sizeof(uint32_t);
    char* block = cml_malloc((wide + 1) * n * sizeof(uint64_t) + tables + wide * n * sizeof(float));
    if (!block) {
        atomic_store(&j->failed, true);
        return;
    }
    uint64_t *keys = (uint64_t*)block, *scratch = keys + wide * n;
    uint32_t* next = (uint32_t*)(scratch + n);
    float* values  = (float*)(next + 3 * 2048);
    uint32_t flip  = j->descending ? UINT32_MAX : 0;
    for (size_t lane = start, w; lane < end; lane += w) {
        size_t m = lane % j->inner, base = (lane - m) * n + m;
        w = j->inner - m < end - lane ? j->inner - m : end - lane;
        w = w < wide ? w : wide;
        for (size_t i = 0; i < n; i++)
            for (size_t l = 0; l < w; l++)
                values[l * n + i] = j->in[base + i * j->inner + l];
        for (size_t l = 0; l < w; l++) {
            for (size_t i = 0; i < n; i++) {
                uint32_t u;
                memcpy(&u, &values[l * n + i], sizeof(u));
                uint32_t size = u & INT32_MAX, key = u >> 31 ? ~u : u | 1U << 31;
                key             = size > 0x7f800000U ? UINT32_MAX : size == 0 ? 1U << 31 : key;
                keys[l * n + i] = (uint64_t)(key ^ flip) << 32 | i;
            }
            sort_lane(keys + l * n, scratch, n, next);
        }
        for (size_t i = 0; i < n; i++)
            for (size_t l = 0; l < w; l++) {
                size_t at = (uint32_t)keys[l * n + i], to = base + i * j->inner + l;
                if (j->indices)
                    cml_store_f64(j->out->data, to, j->out->dtype, (double)at);
                else
                    ((float*)j->out->data)[to] = values[l * n + at];
            }
    }
    cml_free(block);
}

/**
 * Sort or argsort float32 lanes long enough for a radix sort; NaNs rank above everything.
 * @param node (const struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
static bool exec_sort(const struct IRNode* node, Tensor* out) {
    const Tensor* a     = node->inputs[0];
    const SortParams* p = node->params;
    int dim             = p ? p->dim : a->ndim - 1;
    dim += dim < 0 ? a->ndim : 0;
    SortJob job = {.in         = a->data,
                   .out        = out,
                   .descending = p && p->descending,
                   .indices    = node->type == UOP_ARGSORT};
    if (dim < 0 || dim >= a->ndim || a->dtype != DTYPE_FLOAT32 || out->numel != a->numel ||
        (!job.indices && out->dtype != DTYPE_FLOAT32))
        return false;
    size_t outer;
    cml_lanes_of(a, dim, &outer, &job.count, &job.inner);
    if (job.count < 64 || job.count > INT32_MAX)
        return false;
    cpu_parallel(sort_task, &job, outer * job.inner, a->numel * SORT_WORK);
    return !atomic_load(&job.failed);
}

#define REPEAT_MAX 8

typedef struct {
    const float* in;
    float* out;
    size_t in_str[CML_MAX_NDIM];
    const Tensor* shape;
    size_t width, repeat, copies;
} RepeatJob;

/**
 * Write row groups [start, end): each value of an input row repeated, then the row copied down.
 * @param data (void*) - RepeatJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void repeat_task(void* data, size_t start, size_t end) {
    const RepeatJob* j = data;
    size_t row = j->width * j->repeat, r = j->repeat;
    for (size_t g = start; g < end; g++) {
        size_t rem = g * j->copies, at = 0;
        for (int d = j->shape->ndim - 3; d >= 0; d--) {
            at += rem % (size_t)j->shape->shape[d] * j->in_str[d];
            rem /= (size_t)j->shape->shape[d];
        }
        const float* restrict in = j->in + at;
        float* restrict out      = j->out + g * j->copies * row;
        if (r == 2)
            for (size_t i = 0; i < j->width; i++)
                out[2 * i] = out[2 * i + 1] = in[i];
        else
            for (size_t i = 0; i < j->width; i++)
                for (size_t k = 0; k < r; k++)
                    out[i * r + k] = in[i];
        for (size_t c = 1; c < j->copies; c++)
            memcpy(out + c * row, out, row * sizeof(*out));
    }
}

/**
 * Broadcast a trailing axis of one to a few copies, as in nearest upsampling by a whole factor.
 * @param node (const struct IRNode*)
 * @param out (Tensor*)
 * @return (bool)
 */
static bool exec_repeat(const struct IRNode* node, Tensor* out) {
    const Tensor* a = node->inputs[0];
    int nd          = out->ndim;
    if (nd < 3 || a->ndim != nd || a->dtype != DTYPE_FLOAT32 || out->dtype != DTYPE_FLOAT32 ||
        a->shape[nd - 1] != 1 || out->shape[nd - 1] < 2 || out->shape[nd - 1] > REPEAT_MAX ||
        a->shape[nd - 2] != out->shape[nd - 2] || a->shape[nd - 2] < 2)
        return false;
    const float* in = a->data;
    float* to       = cml_unview_output(out, in);
    if (!to)
        return false;
    RepeatJob job = {.in     = in,
                     .out    = to,
                     .shape  = out,
                     .width  = (size_t)a->shape[nd - 2],
                     .repeat = (size_t)out->shape[nd - 1]};
    cml_strides_nd(a->shape, nd, job.in_str);
    for (int d = 0; d < nd; d++)
        job.in_str[d] = a->shape[d] == 1 ? 0 : job.in_str[d];
    job.copies = a->shape[nd - 3] == 1 ? (size_t)out->shape[nd - 3] : 1;
    cpu_parallel(repeat_task, &job, out->numel / (job.width * job.repeat * job.copies), out->numel);
    return true;
}

bool cml_exec_indexed(const struct IRNode* node, Tensor* out) {
    for (int i = 0; i < node->num_inputs; i++) {
        const Tensor* t = node->inputs[i];
        if (!t || !t->data || (t->data == out->data && node->type != UOP_EXPAND) ||
            !t->is_contiguous || t->storage_offset)
            return false;
    }
    if (node->num_inputs < 1 || out->ndim < 1 || out->ndim > CML_MAX_NDIM)
        return false;
    switch (node->type) {
    case UOP_SCATTER:
        return node->num_inputs == 3 && exec_scatter(node, out);
    case UOP_SCATTER_ADD:
        return node->num_inputs == 2 && exec_scatter_add(node, out);
    case UOP_GATHER: {
        const Tensor *a = node->inputs[0], *index = node->num_inputs > 1 ? node->inputs[1] : NULL;
        return a->ndim == 1 && index && index->ndim == 1 && index->numel == out->numel &&
               a->dtype == out->dtype &&
               cml_take_along(a->data, a->shape, index, 0, cml_dtype_size(a->dtype), out->data);
    }
    case UOP_SORT:
    case UOP_ARGSORT:
        return exec_sort(node, out);
    case UOP_EXPAND:
        return exec_repeat(node, out);
    default:
        return false;
    }
}
