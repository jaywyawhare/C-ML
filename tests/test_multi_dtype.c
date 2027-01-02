#include <stdio.h>
#include <stdint.h>
#include <math.h>

#include "tensor/tensor.h"
#include "test_harness.h"
#include "ops/uops.h"

static int test_f64_arith(void) {
    double a[] = {1.0, 2.5, -3.0, 4.0};
    double b[] = {0.5, 0.5, 2.0, 8.0};
    Tensor* ta = tensor_from_data(a, (int[]){4}, 1, &cpu_f64);
    Tensor* tb = tensor_from_data(b, (int[]){4}, 1, &cpu_f64);

    Tensor* s = uop_add(ta, tb);
    tensor_ensure_executed(s);
    Tensor* d = uop_sub(ta, tb);
    tensor_ensure_executed(d);
    Tensor* m = uop_mul(ta, tb);
    tensor_ensure_executed(m);

    int ok           = s->dtype == DTYPE_FLOAT64 && d->dtype == DTYPE_FLOAT64;
    const double* sd = (const double*)s->data;
    const double* dd = (const double*)d->data;
    const double* md = (const double*)m->data;
    for (int i = 0; i < 4; i++) {
        ok = ok && fabs(sd[i] - (a[i] + b[i])) < 1e-12;
        ok = ok && fabs(dd[i] - (a[i] - b[i])) < 1e-12;
        ok = ok && fabs(md[i] - (a[i] * b[i])) < 1e-12;
    }
    tensor_free(ta);
    tensor_free(tb);
    tensor_free(s);
    tensor_free(d);
    tensor_free(m);
    return ok;
}

/**
 * 1e8 + 1 is exact in f64 but rounds to 1e8 in f32 - proves native f64 compute.
 * @return (int)
 */
static int test_f64_precision(void) {
    double a[] = {1e8};
    double b[] = {1.0};
    Tensor* ta = tensor_from_data(a, (int[]){1}, 1, &cpu_f64);
    Tensor* tb = tensor_from_data(b, (int[]){1}, 1, &cpu_f64);
    Tensor* s  = uop_add(ta, tb);
    tensor_ensure_executed(s);
    double got = ((const double*)s->data)[0];
    int ok     = got == 100000001.0;
    tensor_free(ta);
    tensor_free(tb);
    tensor_free(s);
    return ok;
}

/**
 * 2^24 + 1 = 16777217 is exact in int32 but NOT representable in f32.
 * @return (int)
 */
static int test_i32_exact(void) {
    int32_t a[] = {16777216, 100, 7};
    int32_t b[] = {1, 25, 6};
    Tensor* ta  = tensor_from_data(a, (int[]){3}, 1, &cpu_i32);
    Tensor* tb  = tensor_from_data(b, (int[]){3}, 1, &cpu_i32);
    Tensor* s   = uop_add(ta, tb);
    tensor_ensure_executed(s);
    Tensor* p = uop_mul(ta, tb);
    tensor_ensure_executed(p);
    const int32_t* sd = (const int32_t*)s->data;
    const int32_t* pd = (const int32_t*)p->data;
    int ok = s->dtype == DTYPE_INT32 && sd[0] == 16777217 && sd[1] == 125 && sd[2] == 13 &&
             pd[1] == 2500 && pd[2] == 42;
    tensor_free(ta);
    tensor_free(tb);
    tensor_free(s);
    tensor_free(p);
    return ok;
}

/**
 * int64 product 1e6 * 1e6 = 1e12 is exact in int64, lossy as f32.
 * @return (int)
 */
static int test_i64_exact(void) {
    int64_t a[] = {1000000, 9};
    int64_t b[] = {1000000, 8};
    Tensor* ta  = tensor_from_data(a, (int[]){2}, 1, &cpu_i64);
    Tensor* tb  = tensor_from_data(b, (int[]){2}, 1, &cpu_i64);
    Tensor* p   = uop_mul(ta, tb);
    tensor_ensure_executed(p);
    const int64_t* pd = (const int64_t*)p->data;
    int ok            = p->dtype == DTYPE_INT64 && pd[0] == 1000000000000LL && pd[1] == 72;
    tensor_free(ta);
    tensor_free(tb);
    tensor_free(p);
    return ok;
}

/**
 * int64 sums stay exact past 2^53 on both the global and the axis path.
 * @return (int)
 */
static int test_i64_sum_exact(void) {
    enum { N = 300 };
    static int64_t a[2 * N];
    const int64_t big = (int64_t)1 << 53;
    for (int r = 0; r < 2; r++)
        for (int i = 0; i < N; i++)
            a[r * N + i] = i == 0 ? big + r : 1;
    Tensor* ta = tensor_from_data(a, (int[]){2, N}, 2, &cpu_i64);

    Tensor* all = uop_sum(ta, &(ReduceParams){NULL, 0, false});
    tensor_ensure_executed(all);
    int ok = all->dtype == DTYPE_INT64 && ((const int64_t*)all->data)[0] == 2 * (big + N - 1) + 1;

    int d1       = 1;
    Tensor* rows = uop_sum(ta, &(ReduceParams){&d1, 1, false});
    tensor_ensure_executed(rows);
    const int64_t* rd = (const int64_t*)rows->data;
    ok = ok && rows->dtype == DTYPE_INT64 && rd[0] == big + N - 1 && rd[1] == big + N;

    tensor_free(ta);
    tensor_free(all);
    tensor_free(rows);
    return ok;
}

/**
 * f64 broadcasting: scalar * vector.
 * @return (int)
 */
static int test_f64_broadcast(void) {
    double v[] = {1.0, 2.0, 3.0, 4.0};
    double s[] = {2.5};
    Tensor* tv = tensor_from_data(v, (int[]){4}, 1, &cpu_f64);
    Tensor* ts = tensor_from_data(s, (int[]){1}, 1, &cpu_f64);
    Tensor* r  = uop_mul(tv, ts);
    tensor_ensure_executed(r);
    const double* rd = (const double*)r->data;
    int ok           = 1;
    for (int i = 0; i < 4; i++)
        ok = ok && fabs(rd[i] - v[i] * 2.5) < 1e-12;
    tensor_free(tv);
    tensor_free(ts);
    tensor_free(r);
    return ok;
}

/**
 * f64 unary: neg/abs plus exp/log round-trip in double precision.
 * @return (int)
 */
static int test_f64_unary(void) {
    double a[] = {0.5, 1.0, 2.0, 4.0};
    Tensor* ta = tensor_from_data(a, (int[]){4}, 1, &cpu_f64);

    Tensor* ng = uop_neg(ta);
    tensor_ensure_executed(ng);
    Tensor* ab = uop_abs(uop_neg(ta));
    tensor_ensure_executed(ab);
    Tensor* rt = uop_exp(uop_log(ta));
    tensor_ensure_executed(rt);
    Tensor* sq = uop_sqrt(ta);
    tensor_ensure_executed(sq);

    const double* ngd = (const double*)ng->data;
    const double* abd = (const double*)ab->data;
    const double* rtd = (const double*)rt->data;
    const double* sqd = (const double*)sq->data;
    int ok            = ng->dtype == DTYPE_FLOAT64;
    for (int i = 0; i < 4; i++) {
        ok = ok && fabs(ngd[i] + a[i]) < 1e-12;
        ok = ok && fabs(abd[i] - a[i]) < 1e-12;
        ok = ok && fabs(rtd[i] - a[i]) < 1e-6;
        ok = ok && fabs(sqd[i] - sqrt(a[i])) < 1e-12;
    }
    tensor_free(ta);
    return ok;
}

/**
 * integer neg/abs.
 * @return (int)
 */
static int test_int_unary(void) {
    int32_t a[] = {-5, 3, -100, 42};
    Tensor* ta  = tensor_from_data(a, (int[]){4}, 1, &cpu_i32);
    Tensor* ng  = uop_neg(ta);
    tensor_ensure_executed(ng);
    Tensor* ab = uop_abs(ta);
    tensor_ensure_executed(ab);
    const int32_t* ngd = (const int32_t*)ng->data;
    const int32_t* abd = (const int32_t*)ab->data;
    int ok             = ng->dtype == DTYPE_INT32 && ngd[0] == 5 && ngd[2] == 100 && abd[0] == 5 &&
             abd[2] == 100 && abd[3] == 42;
    tensor_free(ta);
    tensor_free(ng);
    tensor_free(ab);
    return ok;
}

/**
 * global reductions across dtypes.
 * @return (int)
 */
static int test_reductions_global(void) {
    double a[]      = {1.0, 2.0, 3.0, 4.0, 5.0};
    Tensor* ta      = tensor_from_data(a, (int[]){5}, 1, &cpu_f64);
    ReduceParams rp = {NULL, 0, false};
    Tensor* s       = uop_sum(ta, &rp);
    tensor_ensure_executed(s);
    Tensor* m = uop_mean(ta, &rp);
    tensor_ensure_executed(m);
    int ok = s->dtype == DTYPE_FLOAT64 && fabs(((const double*)s->data)[0] - 15.0) < 1e-12 &&
             fabs(((const double*)m->data)[0] - 3.0) < 1e-12;

    int64_t b[] = {1000000000000LL, 2000000000000LL, 3};
    Tensor* tb  = tensor_from_data(b, (int[]){3}, 1, &cpu_i64);
    Tensor* sb  = uop_sum(tb, &rp);
    tensor_ensure_executed(sb);
    ok = ok && ((const int64_t*)sb->data)[0] == 3000000000003LL;

    int32_t c[] = {3, -7, 42, 10};
    Tensor* tc  = tensor_from_data(c, (int[]){4}, 1, &cpu_i32);
    Tensor* mx  = uop_max_reduce(tc, &rp);
    tensor_ensure_executed(mx);
    Tensor* mn = uop_min_reduce(tc, &rp);
    tensor_ensure_executed(mn);
    ok = ok && ((const int32_t*)mx->data)[0] == 42 && ((const int32_t*)mn->data)[0] == -7;

    tensor_free(ta);
    tensor_free(tb);
    tensor_free(tc);
    tensor_free(s);
    tensor_free(m);
    tensor_free(sb);
    tensor_free(mx);
    tensor_free(mn);
    return ok;
}

/**
 * per-dimension reductions on an f64 [2,3] matrix.
 * @return (int)
 */
static int test_reductions_axis(void) {
    double a[] = {1, 2, 3, 4, 5, 6};
    Tensor* ta = tensor_from_data(a, (int[]){2, 3}, 2, &cpu_f64);

    int d1           = 1;
    ReduceParams rp1 = {&d1, 1, false};
    Tensor* s1       = uop_sum(ta, &rp1);
    tensor_ensure_executed(s1);
    const double* s1d = (const double*)s1->data;
    int ok            = s1->numel == 2 && fabs(s1d[0] - 6.0) < 1e-12 && fabs(s1d[1] - 15.0) < 1e-12;

    int d0           = 0;
    ReduceParams rp0 = {&d0, 1, false};
    Tensor* s0       = uop_sum(ta, &rp0);
    tensor_ensure_executed(s0);
    const double* s0d = (const double*)s0->data;
    ok = ok && s0->numel == 3 && fabs(s0d[0] - 5.0) < 1e-12 && fabs(s0d[1] - 7.0) < 1e-12 &&
         fabs(s0d[2] - 9.0) < 1e-12;

    tensor_free(ta);
    tensor_free(s1);
    tensor_free(s0);
    return ok;
}

/**
 * mixed-dtype binary ops promote to the wider type (numpy-style).
 * @return (int)
 */
static int test_promotion(void) {
    float af[]  = {1.0f, 2.0f, 3.0f};
    double bd[] = {0.5, 0.5, 0.5};
    Tensor* ta  = tensor_from_data(af, (int[]){3}, 1, &cpu_f32);
    Tensor* tb  = tensor_from_data(bd, (int[]){3}, 1, &cpu_f64);

    Tensor* s = uop_add(ta, tb);
    tensor_ensure_executed(s);
    int ok           = s->dtype == DTYPE_FLOAT64;
    const double* sd = (const double*)s->data;
    ok = ok && fabs(sd[0] - 1.5) < 1e-12 && fabs(sd[1] - 2.5) < 1e-12 && fabs(sd[2] - 3.5) < 1e-12;

    int32_t ai[] = {1000000};
    int64_t bi[] = {1000000000000LL};
    Tensor* tia  = tensor_from_data(ai, (int[]){1}, 1, &cpu_i32);
    Tensor* tib  = tensor_from_data(bi, (int[]){1}, 1, &cpu_i64);
    Tensor* si   = uop_add(tia, tib);
    tensor_ensure_executed(si);
    ok = ok && si->dtype == DTYPE_INT64 && ((const int64_t*)si->data)[0] == 1000001000000LL;

    tensor_free(ta);
    tensor_free(tb);
    tensor_free(s);
    tensor_free(tia);
    tensor_free(tib);
    tensor_free(si);
    return ok;
}

/**
 * precision-preserving cast (not routed through f32).
 * @return (int)
 */
static int test_cast_precision(void) {
    int64_t a[] = {9007199254740993LL, 5};
    Tensor* ta  = tensor_from_data(a, (int[]){2}, 1, &cpu_i64);
    Tensor* tb  = tensor_cast(ta, DTYPE_INT32);
    Tensor* tc  = tensor_cast(ta, DTYPE_INT64);
    int ok      = tb->dtype == DTYPE_INT32 && tc->dtype == DTYPE_INT64 &&
             ((const int64_t*)tc->data)[0] == 9007199254740993LL &&
             ((const int32_t*)tensor_data_ptr(tb))[1] == 5;
    tensor_free(ta);
    tensor_free(tb);
    tensor_free(tc);
    return ok;
}

/**
 * comparisons return DTYPE_BOOL (numpy-style), across input dtypes.
 * @return (int)
 */
static int test_comparisons(void) {
    int32_t a[] = {1, 5, 3, 2};
    int32_t b[] = {2, 2, 2, 2};
    Tensor* ta  = tensor_from_data(a, (int[]){4}, 1, &cpu_i32);
    Tensor* tb  = tensor_from_data(b, (int[]){4}, 1, &cpu_i32);

    Tensor* lt = uop_cmplt(ta, tb);
    tensor_ensure_executed(lt);
    Tensor* gt = uop_cmpgt(ta, tb);
    tensor_ensure_executed(gt);
    const uint8_t* ld = (const uint8_t*)lt->data;
    const uint8_t* gd = (const uint8_t*)gt->data;
    int ok = lt->dtype == DTYPE_BOOL && gt->dtype == DTYPE_BOOL && ld[0] == 1 && ld[1] == 0 &&
             ld[2] == 0 && ld[3] == 0 && gd[0] == 0 && gd[1] == 1 && gd[2] == 1 && gd[3] == 0;

    double c[] = {1.0, 2.0, 3.0};
    double d[] = {1.0, 9.0, 3.0};
    Tensor* tc = tensor_from_data(c, (int[]){3}, 1, &cpu_f64);
    Tensor* td = tensor_from_data(d, (int[]){3}, 1, &cpu_f64);
    Tensor* eq = uop_cmpeq(tc, td);
    tensor_ensure_executed(eq);
    const uint8_t* ed = (const uint8_t*)eq->data;
    ok                = ok && eq->dtype == DTYPE_BOOL && ed[0] == 1 && ed[1] == 0 && ed[2] == 1;

    float fv[]     = {10.0f, 20.0f, 30.0f, 40.0f};
    Tensor* tf     = tensor_from_data(fv, (int[]){4}, 1, &cpu_f32);
    Tensor* masked = uop_mul(tf, lt);
    tensor_ensure_executed(masked);
    const float* mk = (const float*)masked->data;
    ok = ok && masked->dtype == DTYPE_FLOAT32 && mk[0] == 10.0f && mk[1] == 0.0f && mk[2] == 0.0f &&
         mk[3] == 0.0f;

    tensor_free(ta);
    tensor_free(tb);
    tensor_free(lt);
    tensor_free(gt);
    tensor_free(tc);
    tensor_free(td);
    tensor_free(eq);
    tensor_free(tf);
    tensor_free(masked);
    return ok;
}

/**
 * f64 and int matmul in native precision.
 * @return (int)
 */
static int test_matmul(void) {
    double a[] = {1, 2, 3, 4, 5, 6};
    double b[] = {7, 8, 9, 10, 11, 12};
    Tensor* ta = tensor_from_data(a, (int[]){2, 3}, 2, &cpu_f64);
    Tensor* tb = tensor_from_data(b, (int[]){3, 2}, 2, &cpu_f64);
    Tensor* c  = uop_matmul(ta, tb);
    tensor_ensure_executed(c);
    const double* cd = (const double*)c->data;
    int ok           = c->dtype == DTYPE_FLOAT64 && c->numel == 4 && fabs(cd[0] - 58) < 1e-9 &&
             fabs(cd[1] - 64) < 1e-9 && fabs(cd[2] - 139) < 1e-9 && fabs(cd[3] - 154) < 1e-9;

    int32_t ai[] = {1, 2, 3, 4};
    int32_t bi[] = {5, 6, 7, 8};
    Tensor* tia  = tensor_from_data(ai, (int[]){2, 2}, 2, &cpu_i32);
    Tensor* tib  = tensor_from_data(bi, (int[]){2, 2}, 2, &cpu_i32);
    Tensor* ci   = uop_matmul(tia, tib);
    tensor_ensure_executed(ci);
    const int32_t* cid = (const int32_t*)ci->data;
    ok = ok && ci->dtype == DTYPE_INT32 && cid[0] == 19 && cid[1] == 22 && cid[2] == 43 &&
         cid[3] == 50;

    double pa[] = {1e8, 1.0};
    double pb[] = {1.0, 1.0};
    Tensor* tpa = tensor_from_data(pa, (int[]){1, 2}, 2, &cpu_f64);
    Tensor* tpb = tensor_from_data(pb, (int[]){2, 1}, 2, &cpu_f64);
    Tensor* pc  = uop_matmul(tpa, tpb);
    tensor_ensure_executed(pc);
    ok = ok && ((const double*)pc->data)[0] == 100000001.0;

    tensor_free(ta);
    tensor_free(tb);
    tensor_free(c);
    tensor_free(tia);
    tensor_free(tib);
    tensor_free(ci);
    tensor_free(tpa);
    tensor_free(tpb);
    tensor_free(pc);

    float af[]  = {1, 2, 3, 4};
    float bf[]  = {5, 6, 7, 8};
    Tensor* tfa = tensor_from_data(af, (int[]){2, 2}, 2, NULL);
    Tensor* tfb = tensor_from_data(bf, (int[]){2, 2}, 2, NULL);
    Tensor* ha  = tensor_cast(tfa, DTYPE_FLOAT16);
    Tensor* hb  = tensor_cast(tfb, DTYPE_FLOAT16);
    Tensor* hc  = uop_matmul(ha, hb);
    tensor_ensure_executed(hc);
    ok = ok && hc->dtype == DTYPE_FLOAT16 && fabsf(tensor_get_float(hc, 0) - 19.0f) < 1e-2f &&
         fabsf(tensor_get_float(hc, 1) - 22.0f) < 1e-2f &&
         fabsf(tensor_get_float(hc, 2) - 43.0f) < 1e-2f &&
         fabsf(tensor_get_float(hc, 3) - 50.0f) < 1e-2f;

    double ba[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    double bb[] = {1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0};
    Tensor* tba = tensor_from_data(ba, (int[]){2, 2, 3}, 3, &cpu_f64);
    Tensor* tbb = tensor_from_data(bb, (int[]){2, 3, 2}, 3, &cpu_f64);
    Tensor* bc  = uop_matmul(tba, tbb);
    tensor_ensure_executed(bc);
    const double* bcd = (const double*)bc->data;
    ok = ok && bc->dtype == DTYPE_FLOAT64 && fabs(bcd[0] - 1) < 1e-12 && fabs(bcd[1] - 2) < 1e-12 &&
         fabs(bcd[2] - 4) < 1e-12 && fabs(bcd[3] - 5) < 1e-12 && fabs(bcd[4] - 7) < 1e-12 &&
         fabs(bcd[5] - 8) < 1e-12 && fabs(bcd[6] - 10) < 1e-12 && fabs(bcd[7] - 11) < 1e-12;

    double xa[]   = {1, 2, 3, 4};
    double wa[]   = {1, 0, 0, 1};
    double bia[]  = {0.5, -0.5};
    Tensor* tx    = tensor_from_data(xa, (int[]){2, 2}, 2, &cpu_f64);
    Tensor* tw    = tensor_from_data(wa, (int[]){2, 2}, 2, &cpu_f64);
    Tensor* tbias = tensor_from_data(bia, (int[]){2}, 1, &cpu_f64);
    Tensor* ly    = uop_linear(tx, tw, tbias);
    tensor_ensure_executed(ly);
    const double* lyd = (const double*)ly->data;
    ok                = ok && ly->dtype == DTYPE_FLOAT64 && fabs(lyd[0] - 1.5) < 1e-12 &&
         fabs(lyd[1] - 1.5) < 1e-12 && fabs(lyd[2] - 3.5) < 1e-12 && fabs(lyd[3] - 3.5) < 1e-12;

    tensor_free(tfa);
    tensor_free(tfb);
    tensor_free(ha);
    tensor_free(hb);
    tensor_free(hc);
    tensor_free(tba);
    tensor_free(tbb);
    tensor_free(bc);
    tensor_free(tx);
    tensor_free(tw);
    tensor_free(tbias);
    tensor_free(ly);
    return ok;
}

/**
 * f64 direct conv2d: 3x3 input, 2x2 identity-ish kernel, stride 1, no pad.
 * @return (int)
 */
static int test_conv2d(void) {
    double in[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    double w[]  = {1, 0, 0, 1};
    Tensor* ti  = tensor_from_data(in, (int[]){1, 1, 3, 3}, 4, &cpu_f64);
    Tensor* tw  = tensor_from_data(w, (int[]){1, 1, 2, 2}, 4, &cpu_f64);

    int ks[] = {2, 2}, st[] = {1, 1}, pd[] = {0, 0}, dl[] = {1, 1};
    Conv2DParams p = {.kernel_size  = ks,
                      .stride       = st,
                      .padding      = pd,
                      .dilation     = dl,
                      .groups       = 1,
                      .bias         = false,
                      .use_winograd = false};
    Tensor* c      = uop_conv2d(ti, tw, NULL, &p);
    tensor_ensure_executed(c);
    const double* cd = (const double*)c->data;
    int ok           = c && c->dtype == DTYPE_FLOAT64 && c->numel == 4 && fabs(cd[0] - 6) < 1e-9 &&
             fabs(cd[1] - 8) < 1e-9 && fabs(cd[2] - 12) < 1e-9 && fabs(cd[3] - 14) < 1e-9;
    tensor_free(ti);
    tensor_free(tw);
    tensor_free(c);
    return ok;
}

/**
 * f16 and bf16 ops give the right values within half precision.
 * @return (int)
 */
static int test_half(void) {
    float av[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float bv[] = {0.5f, 1.5f, 2.5f, 0.25f};
    Tensor* af = tensor_from_data(av, (int[]){4}, 1, &cpu_f32);
    Tensor* bf = tensor_from_data(bv, (int[]){4}, 1, &cpu_f32);

    Tensor* a = tensor_cast(af, DTYPE_FLOAT16);
    Tensor* b = tensor_cast(bf, DTYPE_FLOAT16);
    int ok    = a && b && a->dtype == DTYPE_FLOAT16;

    Tensor* s = uop_add(a, b);
    tensor_ensure_executed(s);
    Tensor* m = uop_mul(a, b);
    tensor_ensure_executed(m);
    Tensor* ng = uop_neg(a);
    tensor_ensure_executed(ng);
    ok = ok && s->dtype == DTYPE_FLOAT16 && m->dtype == DTYPE_FLOAT16;
    for (int i = 0; i < 4; i++) {
        ok = ok && fabsf(tensor_get_float(s, i) - (av[i] + bv[i])) < 1e-2f;
        ok = ok && fabsf(tensor_get_float(m, i) - (av[i] * bv[i])) < 1e-2f;
        ok = ok && fabsf(tensor_get_float(ng, i) - (-av[i])) < 1e-2f;
    }
    ReduceParams rp = {NULL, 0, false};
    Tensor* sm      = uop_sum(a, &rp);
    tensor_ensure_executed(sm);
    ok = ok && sm->dtype == DTYPE_FLOAT16 && fabsf(tensor_get_float(sm, 0) - 10.0f) < 1e-1f;

    Tensor* ba = tensor_cast(af, DTYPE_BFLOAT16);
    Tensor* bb = tensor_cast(bf, DTYPE_BFLOAT16);
    Tensor* bs = uop_add(ba, bb);
    tensor_ensure_executed(bs);
    ok = ok && bs->dtype == DTYPE_BFLOAT16;
    for (int i = 0; i < 4; i++)
        ok = ok && fabsf(tensor_get_float(bs, i) - (av[i] + bv[i])) < 1e-1f;

    tensor_free(af);
    tensor_free(bf);
    tensor_free(a);
    tensor_free(b);
    tensor_free(s);
    tensor_free(m);
    tensor_free(ng);
    tensor_free(sm);
    tensor_free(ba);
    tensor_free(bb);
    tensor_free(bs);
    return ok;
}

/**
 * Integer matmul wraps in the element width, across the unrolled and tail columns.
 * @return (int)
 */
static int test_int_matmul_wraps(void) {
    int8_t av[3 * 7], bv[7 * 19];
    for (int i = 0; i < 3 * 7; i++)
        av[i] = (int8_t)(i * 37 + 90);
    for (int i = 0; i < 7 * 19; i++)
        bv[i] = (int8_t)(i * 53 - 120);
    TensorConfig cfg = cpu_f32;
    cfg.dtype        = DTYPE_INT8;
    Tensor* a        = tensor_from_data(av, (int[]){3, 7}, 2, &cfg);
    Tensor* b        = tensor_from_data(bv, (int[]){7, 19}, 2, &cfg);
    Tensor* c        = uop_matmul(a, b);
    tensor_ensure_executed(c);
    int ok = c && c->dtype == DTYPE_INT8 && c->numel == 3 * 19;
    for (int m = 0; ok && m < 3; m++)
        for (int n = 0; n < 19; n++) {
            int64_t sum = 0;
            for (int k = 0; k < 7; k++)
                sum += (int64_t)av[m * 7 + k] * bv[k * 19 + n];
            ok = ok && ((const int8_t*)c->data)[m * 19 + n] == (int8_t)sum;
        }
    tensor_free(a);
    tensor_free(b);
    tensor_free(c);
    return ok;
}

/**
 * Grouped, strided, padded conv with bias in one float dtype against a direct loop.
 * @param dt (DType)
 * @return (int)
 */
static int conv_matches_direct(DType dt) {
    enum { B = 2, C = 4, H = 5, W = 19, O = 6, OH = 3, OW = 10 };
    float x[B * C * H * W], w[O * 2 * 3 * 3], bias[O];
    for (int i = 0; i < B * C * H * W; i++)
        x[i] = (float)(i % 7 - 3);
    for (int i = 0; i < O * 2 * 3 * 3; i++)
        w[i] = (float)(i % 5 - 2) * 0.5f;
    for (int i = 0; i < O; i++)
        bias[i] = (float)i;
    Tensor* xf = tensor_from_data(x, (int[]){B, C, H, W}, 4, &cpu_f32);
    Tensor* wf = tensor_from_data(w, (int[]){O, 2, 3, 3}, 4, &cpu_f32);
    Tensor* bf = tensor_from_data(bias, (int[]){O}, 1, &cpu_f32);
    Tensor* xt = tensor_cast(xf, dt);
    Tensor* wt = tensor_cast(wf, dt);
    Tensor* bt = tensor_cast(bf, dt);
    int two[] = {2, 2}, one[] = {1, 1};
    Conv2DParams p = {.stride = two, .padding = one, .dilation = one, .groups = 2, .bias = true};
    Tensor* c      = uop_conv2d(xt, wt, bt, &p);
    tensor_ensure_executed(c);
    int ok = c && c->dtype == dt && c->numel == B * O * OH * OW;
    for (int i = 0; ok && i < B * O * OH * OW; i++) {
        int ow = i % OW, oh = i / OW % OH, oc = i / (OW * OH) % O, b = i / (OW * OH * O);
        float sum = bias[oc];
        for (int t = 0; t < 2 * 3 * 3; t++) {
            int ic = oc / (O / 2) * 2 + t / 9, ih = oh * 2 - 1 + t / 3 % 3, iw = ow * 2 - 1 + t % 3;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                sum += x[((b * C + ic) * H + ih) * W + iw] * w[oc * 18 + t];
        }
        ok = fabsf(tensor_get_float(c, i) - sum) <= 1e-2f * (1.0f + fabsf(sum));
    }
    tensor_free(xf);
    tensor_free(wf);
    tensor_free(bf);
    tensor_free(xt);
    tensor_free(wt);
    tensor_free(bt);
    tensor_free(c);
    return ok;
}

int main(void) {
    printf("=== multi-dtype compute: f64 + integers ===\n");
    CHECK("f64_arith", test_f64_arith());
    CHECK("f64_precision", test_f64_precision());
    CHECK("i32_exact", test_i32_exact());
    CHECK("i64_exact", test_i64_exact());
    CHECK("i64_sum_exact", test_i64_sum_exact());
    CHECK("f64_broadcast", test_f64_broadcast());
    CHECK("f64_unary", test_f64_unary());
    CHECK("int_unary", test_int_unary());
    CHECK("reductions_global", test_reductions_global());
    CHECK("reductions_axis", test_reductions_axis());
    CHECK("promotion", test_promotion());
    CHECK("cast_precision", test_cast_precision());
    CHECK("comparisons", test_comparisons());
    CHECK("matmul", test_matmul());
    CHECK("conv2d", test_conv2d());
    CHECK("half_f16_bf16", test_half());
    CHECK("int_matmul_wraps", test_int_matmul_wraps());
    CHECK("conv2d_f64", conv_matches_direct(DTYPE_FLOAT64));
    CHECK("conv2d_f16", conv_matches_direct(DTYPE_FLOAT16));
    CHECK("conv2d_bf16", conv_matches_direct(DTYPE_BFLOAT16));
    return TEST_SUMMARY();
}
