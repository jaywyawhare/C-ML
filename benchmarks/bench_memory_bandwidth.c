/**
 * Single-core memory-bandwidth ceiling benchmark.
 *
 * Hotz's "Memory Bandwidth Decides" point: most reductions and elementwise ops
 * are memory-bound, not FLOP-bound, so the first thing to measure is how fast a
 * single core can stream through memory. This harness reports GB/s for the four
 * access patterns that bound real kernels -- read (sum), copy, triad, and
 * matvec -- so any reduction/elementwise kernel can be judged against the
 * machine's actual ceiling rather than an abstract FLOP number. Pure C with no
 * project headers: it measures the hardware, not a backend.
 */
#include "bench_timing.h"

enum { WARMUP = 3, TRIALS = 11 };

/**
 * @brief Sum a buffer; returns the sum so the read is not dead-code eliminated.
 * @param a const float*
 * @param n long
 * @return double
 */
static double kernel_sum(const float* a, long n) {
    /* Eight independent accumulators break the serial reduction dependency so
     * the loop is bound by read bandwidth, not FP add latency -- the whole
     * point is to measure the memory ceiling a real reduction kernel targets. */
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    long i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i + 0];
        s1 += a[i + 1];
        s2 += a[i + 2];
        s3 += a[i + 3];
        s4 += a[i + 4];
        s5 += a[i + 5];
        s6 += a[i + 6];
        s7 += a[i + 7];
    }
    double s = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
    for (; i < n; i++)
        s += a[i];
    return s;
}

/**
 * @brief Copy src to dst (one stream in, one stream out).
 * @param dst float*
 * @param src const float*
 * @param n long
 * @return void
 */
static void kernel_copy(float* dst, const float* src, long n) {
    for (long i = 0; i < n; i++)
        dst[i] = src[i];
}

/**
 * @brief STREAM triad: a = b + k*c (two reads, one write).
 * @param a float*
 * @param b const float*
 * @param c const float*
 * @param k float
 * @param n long
 * @return void
 */
static void kernel_triad(float* a, const float* b, const float* c, float k, long n) {
    for (long i = 0; i < n; i++)
        a[i] = b[i] + k * c[i];
}

/**
 * @brief Matrix-vector product y = A x, streaming A once (rows x cols reads).
 * @param y float*
 * @param A const float*
 * @param x const float*
 * @param rows long
 * @param cols long
 * @return void
 */
static void kernel_matvec(float* y, const float* A, const float* x, long rows, long cols) {
    for (long r = 0; r < rows; r++) {
        double acc = 0.0;
        const float* row = A + r * cols;
        for (long c = 0; c < cols; c++)
            acc += row[c] * x[c];
        y[r] = (float)acc;
    }
}

/**
 * @brief Convert a per-trial duration into GB/s given bytes moved.
 * @param bytes double
 * @param seconds double
 * @return double
 */
static double gbps(double bytes, double seconds) {
    return bytes / seconds / 1e9;
}

int main(void) {
    const long N = 64L * 1024 * 1024; /* 64M floats = 256 MB, well past LLC */
    float* a = malloc((size_t)N * sizeof(float));
    float* b = malloc((size_t)N * sizeof(float));
    float* c = malloc((size_t)N * sizeof(float));
    if (!a || !b || !c) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    fill_random(b, (int)(N > 2000000000L ? 2000000000 : N));
    fill_random(c, 1 << 20);
    for (long i = 0; i < N; i++) {
        a[i] = 0.0f;
        if (i >= (1 << 20))
            b[i] = (float)(i & 1023) * 0.001f;
    }

    double samples[TRIALS];
    volatile double guard = 0.0;

    printf("single-core memory bandwidth ceiling (N=%ld floats, %.0f MB)\n", N,
           (double)N * sizeof(float) / 1e6);
    printf("%-10s %12s %12s %12s\n", "pattern", "min GB/s", "median GB/s", "bytes/elt");

    for (int t = 0; t < WARMUP + TRIALS; t++) {
        double t0 = now();
        guard += kernel_sum(a, N);
        double dt = now() - t0;
        if (t >= WARMUP)
            samples[t - WARMUP] = gbps((double)N * sizeof(float), dt);
    }
    BenchStats s = bench_stats(samples, TRIALS);
    printf("%-10s %12.1f %12.1f %12d\n", "sum", s.min, s.median, 4);

    for (int t = 0; t < WARMUP + TRIALS; t++) {
        double t0 = now();
        kernel_copy(a, b, N);
        double dt = now() - t0;
        if (t >= WARMUP)
            samples[t - WARMUP] = gbps(2.0 * (double)N * sizeof(float), dt);
    }
    s = bench_stats(samples, TRIALS);
    printf("%-10s %12.1f %12.1f %12d\n", "copy", s.min, s.median, 8);
    guard += a[N / 2];

    for (int t = 0; t < WARMUP + TRIALS; t++) {
        double t0 = now();
        kernel_triad(a, b, c, 1.5f, N);
        double dt = now() - t0;
        if (t >= WARMUP)
            samples[t - WARMUP] = gbps(3.0 * (double)N * sizeof(float), dt);
    }
    s = bench_stats(samples, TRIALS);
    printf("%-10s %12.1f %12.1f %12d\n", "triad", s.min, s.median, 12);
    guard += a[0];

    const long rows = 8192, cols = N / rows;
    float* x = malloc((size_t)cols * sizeof(float));
    float* y = malloc((size_t)rows * sizeof(float));
    for (long i = 0; i < cols; i++)
        x[i] = (float)(i & 255) * 0.01f;
    for (int t = 0; t < WARMUP + TRIALS; t++) {
        double t0 = now();
        kernel_matvec(y, b, x, rows, cols);
        double dt = now() - t0;
        if (t >= WARMUP)
            samples[t - WARMUP] = gbps((double)rows * cols * sizeof(float), dt);
    }
    s = bench_stats(samples, TRIALS);
    printf("%-10s %12.1f %12.1f %12d\n", "matvec", s.min, s.median, 4);
    guard += y[0];

    printf("\nguard=%.3f (ignore)\n", (double)guard);
    free(a);
    free(b);
    free(c);
    free(x);
    free(y);
    return 0;
}
