#ifndef CML_OPS_IR_INDEX_MAP_H
#define CML_OPS_IR_INDEX_MAP_H

#include <stdint.h>

#define CML_IXMAP_MAXDIM 16
#define CML_IXMAP_MAXVIEW 17
#define CML_IXMAP_MAXWORDS (2 + CML_IXMAP_MAXVIEW * (2 + 2 * CML_IXMAP_MAXDIM))

/**
 * Cursor over a compact index map: the coordinates of the first view and the address they give.
 * Map layout (int64 words): {total words, view count, then per view {ndim, offset,
 * shape[ndim], stride[ndim]}}; each view unravels the running index over its shape (every
 * coordinate taken modulo its extent) and re-linearises it with its strides plus offset.
 */
typedef struct {
    int64_t c[CML_IXMAP_MAXDIM];
    int64_t a;
} CmlIxCursor;

/**
 * Position a cursor at flat index i of the map's first view.
 * @param m (const int64_t*)
 * @param s (CmlIxCursor*)
 * @param i (int64_t)
 * @return (void)
 */
static inline void cml_ixmap_seek(const int64_t* m, CmlIxCursor* s, int64_t i) {
    int64_t nd = m[2], o = m[3];
    for (int64_t d = nd - 1; d >= 0; d--) {
        s->c[d] = i % m[4 + d];
        i /= m[4 + d];
        o += s->c[d] * m[4 + nd + d];
    }
    s->a = o;
}

/**
 * Source offset at a cursor: its first-view address carried through the remaining views.
 * @param m (const int64_t*)
 * @param s (const CmlIxCursor*)
 * @return (int64_t)
 */
static inline int64_t cml_ixmap_at(const int64_t* m, const CmlIxCursor* s) {
    int64_t a        = s->a;
    const int64_t* v = m + 4 + 2 * m[2];
    for (int64_t k = 1; k < m[1]; k++) {
        int64_t nd = v[0], o = v[1];
        for (int64_t d = nd - 1; d >= 0; d--) {
            o += (a % v[2 + d]) * v[2 + nd + d];
            a /= v[2 + d];
        }
        a = o;
        v += 2 + 2 * nd;
    }
    return a;
}

/**
 * Advance a cursor by one flat index of the first view.
 * @param m (const int64_t*)
 * @param s (CmlIxCursor*)
 * @return (void)
 */
static inline void cml_ixmap_next(const int64_t* m, CmlIxCursor* s) {
    int64_t nd = m[2];
    for (int64_t d = nd - 1; d >= 0; d--) {
        s->a += m[4 + nd + d];
        if (++s->c[d] < m[4 + d])
            return;
        s->a -= m[4 + nd + d] * m[4 + d];
        s->c[d] = 0;
    }
}

/**
 * Write the source offsets of flat indices [start, start + n) into out.
 * @param m (const int64_t*)
 * @param start (int64_t)
 * @param n (int64_t)
 * @param out (int64_t*)
 * @return (void)
 */
static inline void cml_ixmap_offsets(const int64_t* m, int64_t start, int64_t n, int64_t* out) {
    CmlIxCursor s;
    cml_ixmap_seek(m, &s, start);
    for (int64_t j = 0; j < n; j++) {
        out[j] = cml_ixmap_at(m, &s);
        cml_ixmap_next(m, &s);
    }
}

/**
 * Whether a map is well formed and every offset it yields for any non-negative index lies in
 * [0, src_numel), with no int64 overflow along the way.
 * @param m (const int64_t*)
 * @param src_numel (int64_t)
 * @return (int)
 */
static inline int cml_ixmap_valid(const int64_t* m, int64_t src_numel) {
    if (!m || m[0] < 4 || m[0] > CML_IXMAP_MAXWORDS || m[1] < 1 || m[1] > CML_IXMAP_MAXVIEW)
        return 0;
    int64_t w = 2, lo = 0, hi = 0;
    for (int64_t k = 0; k < m[1]; k++) {
        if (lo < 0 || w + 2 > m[0])
            return 0;
        int64_t nd = m[w];
        if (nd < 0 || nd > CML_IXMAP_MAXDIM || w + 2 + 2 * nd > m[0])
            return 0;
        lo = hi = m[w + 1];
        for (int64_t d = 0; d < nd; d++) {
            int64_t sh = m[w + 2 + d], st = m[w + 2 + nd + d], span, full;
            if (sh < 1 || __builtin_mul_overflow(sh - 1, st, &span) ||
                __builtin_mul_overflow(sh, st, &full) ||
                (span < 0 ? __builtin_add_overflow(lo, span, &lo)
                          : __builtin_add_overflow(hi, span, &hi)))
                return 0;
        }
        w += 2 + 2 * nd;
    }
    return w == m[0] && lo >= 0 && hi < src_numel;
}

#endif
