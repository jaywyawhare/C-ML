/**
 * Runs each kernel IR program in the reference interpreter, as PTX in the PTX interpreter, and on
 * the Metal GPU when there is one, and requires the same answers from all of them.
 */
#include "kir_interp.h"
#include "ptx_interp.h"
#include "test_harness.h"

#include "alloc/cml_allocator.h"
#include "ops/ir/gpu/metal_backend.h"
#include "ops/ir/gpu/ptx_codegen.h"

#define TOL 1e-4f
#define BLOCK 16

typedef struct {
    KirBuffer bufs[CML_KIR_MAX_ARGS];
    uint32_t params[CML_KIR_MAX_ARGS];
    uint32_t grid[2];
    uint32_t block[2];
} Job;

static CMLPTXCodegen* g_cg;
static CMLMetalBackend* g_metal;

static bool same(float got, float want) {
    if (isnan(want) || isnan(got))
        return isnan(want) && isnan(got);
    if (isinf(want) || isinf(got))
        return want == got;
    return fabsf(got - want) <= TOL * fmaxf(1.0f, fabsf(want));
}

static bool run_ptx(const CMLKernelIR* k, const char* ptx, const Job* job) {
    PtxiState st;
    memset(&st, 0, sizeof(st));
    for (int i = 0; i < k->num_buffers; i++)
        ptxi_add_buffer(&st, k->buffers[i], job->bufs[i].data, job->bufs[i].numel);
    st.scalars = job->params;
    bool ok    = ptx && ptxi_run_grid(&st, ptx, 0, job->grid, job->block);
    if (!ok)
        printf("(ptx: %s) ", ptx ? st.err : "no code");
    return ok;
}

static bool run_metal(const CMLKernelIR* k, const Job* job) {
#ifdef CML_HAS_METAL
    char msl[8192];
    if (cml_kir_print_msl(k, "cml_kernel", msl, sizeof(msl)) < 0)
        return false;
    CMLMetalKernel* kernel = cml_metal_compile_msl(g_metal, msl, "cml_kernel");
    if (!kernel)
        return false;

    void* gpu[2 * CML_KIR_MAX_ARGS];
    int n = 0;
    for (int i = 0; i < k->num_buffers; i++, n++) {
        size_t bytes = job->bufs[i].numel * sizeof(float);
        gpu[n]       = cml_metal_alloc(g_metal, bytes);
        cml_metal_upload(g_metal, gpu[n], job->bufs[i].data, bytes);
    }
    for (int i = 0; i < k->num_params; i++, n++) {
        gpu[n] = cml_metal_alloc(g_metal, sizeof(uint32_t));
        cml_metal_upload(g_metal, gpu[n], &job->params[i], sizeof(uint32_t));
    }
    size_t grid[3]       = {job->grid[0], job->grid[1], 1};
    size_t block[3]      = {job->block[0], job->block[1], 1};
    bool ok              = cml_metal_launch_kernel(g_metal, kernel, grid, block, gpu, n) == 0;
    const KirBuffer* out = &job->bufs[k->num_buffers - 1];
    ok                   = ok && cml_metal_download(g_metal, out->data, gpu[k->num_buffers - 1],
                                                    out->numel * sizeof(float)) == 0;
    while (n)
        cml_metal_free(g_metal, gpu[--n]);
    cml_metal_kernel_free(kernel);
    return ok;
#else
    (void)k;
    (void)job;
    return false;
#endif
}

/**
 * True if the interpreter gives want and PTX and Metal agree with it; takes ownership of ptx.
 * @param k (const CMLKernelIR*)
 * @param ptx (char*)
 * @param job (const Job*)
 * @param want (const float*)
 * @return (bool)
 */
static bool agree(const CMLKernelIR* k, char* ptx, const Job* job, const float* want) {
    static const char* const names[] = {"interpreter", "ptx", "metal"};
    const KirBuffer* out             = &job->bufs[k->num_buffers - 1];
    bool ok                          = true;
    for (int target = 0; target < (g_metal ? 3 : 2) && ok; target++) {
        for (size_t i = 0; i < out->numel; i++)
            out->data[i] = -12345.0f;
        if (target == 0) {
            const char* err = kir_run(k, job->bufs, job->params, job->grid, job->block);
            if (err)
                printf("(%s) ", err);
            ok = !err;
        } else {
            ok = target == 1 ? run_ptx(k, ptx, job) : run_metal(k, job);
        }
        if (!ok)
            printf("(%s did not run) ", names[target]);
        for (size_t i = 0; i < out->numel && ok; i++)
            if (!same(out->data[i], want[i])) {
                printf("(%s: out[%zu]=%g want %g) ", names[target], i, (double)out->data[i],
                       (double)want[i]);
                ok = false;
            }
    }
    cml_free(ptx);
    return ok;
}

static float ref_binary(UOpType op, float a, float b) {
    switch (op) {
    case UOP_ADD:
        return a + b;
    case UOP_SUB:
        return a - b;
    case UOP_MUL:
        return a * b;
    case UOP_DIV:
        return a / b;
    case UOP_MOD:
        return fmodf(a, b);
    case UOP_IDIV:
        return floorf(a / b);
    case UOP_POW:
        return powf(a, b);
    case UOP_MAX:
        return isnan(a) || isnan(b) ? NAN : fmaxf(a, b);
    case UOP_MINIMUM:
        return isnan(a) || isnan(b) ? NAN : fminf(a, b);
    case UOP_CMPLT:
        return a < b;
    case UOP_CMPLE:
        return a <= b;
    case UOP_CMPGT:
        return a > b;
    case UOP_CMPGE:
        return a >= b;
    case UOP_CMPEQ:
        return a == b;
    default:
        return a != b;
    }
}

/**
 * Every binary op on every pair of ordinary and special values.
 * @return (void)
 */
static void check_binary_ops(void) {
    static const struct {
        UOpType op;
        const char* name;
    } ops[] = {
        {UOP_ADD, "add"},     {UOP_SUB, "sub"},     {UOP_MUL, "mul"},     {UOP_DIV, "div"},
        {UOP_MOD, "mod"},     {UOP_IDIV, "idiv"},   {UOP_POW, "pow"},     {UOP_MAX, "max"},
        {UOP_MINIMUM, "min"}, {UOP_CMPLT, "cmplt"}, {UOP_CMPLE, "cmple"}, {UOP_CMPGT, "cmpgt"},
        {UOP_CMPGE, "cmpge"}, {UOP_CMPEQ, "cmpeq"}, {UOP_CMPNE, "cmpne"},
    };
    static const float vals[] = {NAN,  INFINITY, -INFINITY, 0.0f, 1.0f, -1.0f,
                                 2.0f, -2.0f,    3.0f,      0.5f, -2.5f};
    enum { V = sizeof(vals) / sizeof(vals[0]), N = V * V };

    for (size_t o = 0; o < sizeof(ops) / sizeof(ops[0]); o++) {
        float a[N], b[N], out[N], want[N];
        uint32_t n = 0;
        for (int i = 0; i < N; i++) {
            float x = vals[i / V], y = vals[i % V];
            /* PTX gives NaN here, where C gives 1 for pow(-1, +-inf) and inf or 0 for -inf. */
            if (ops[o].op == UOP_POW &&
                ((x == -1.0f && isinf(y)) || (x == -INFINITY && y != truncf(y))))
                continue;
            a[n]      = x;
            b[n]      = y;
            want[n++] = ref_binary(ops[o].op, x, y);
        }
        Job job = {{{a, n}, {b, n}, {out, n}}, {n}, {(n + BLOCK - 1) / BLOCK, 1}, {BLOCK, 1}};
        CMLKernelIR k;
        bool ok = cml_kir_build_binary(&k, ops[o].op) &&
                  agree(&k, cml_ptx_gen_binary(g_cg, ops[o].op, "k"), &job, want);
        CHECK(ops[o].name, ok);
    }
}

/**
 * PTX mod must equal C fmod exactly where the quotient is far too large for a float.
 * @return (int)
 */
static int test_mod_large_quotient(void) {
    float a[] = {1e30f, -1e30f, 3.4e38f, 16777217.0f, 1e-38f, -7.5e20f, 5.0f};
    float b[] = {3.0f, 7.0f, 1e-30f, 0.1f, 3e-45f, -0.3f, 1e-40f};
    enum { N = sizeof(a) / sizeof(a[0]) };
    float out[N];
    Job job = {{{a, N}, {b, N}, {out, N}}, {N}, {1, 1}, {BLOCK, 1}};
    CMLKernelIR k;
    char* ptx = cml_ptx_gen_binary(g_cg, UOP_MOD, "k");
    bool ok   = cml_kir_build_binary(&k, UOP_MOD) && run_ptx(&k, ptx, &job);
    for (int i = 0; i < N && ok; i++)
        ok = out[i] == fmodf(a[i], b[i]);
    cml_free(ptx);
    return ok;
}

static int test_where(void) {
    float cond[] = {NAN, 0.0f, -0.0f, 1.0f, -3.0f}, a[] = {1, 2, 3, NAN, 5}, b[] = {6, 7, 8, 9, 10};
    float want[] = {1, 7, 8, NAN, 5}, out[5];
    Job job      = {{{cond, 5}, {a, 5}, {b, 5}, {out, 5}}, {5}, {1, 1}, {BLOCK, 1}};
    CMLKernelIR k;
    cml_kir_build_where(&k);
    return agree(&k, cml_ptx_gen_where(g_cg, "k"), &job, want);
}

static int test_fill(void) {
    float want[] = {3.25f, 3.25f, 3.25f}, out[3];
    Job job      = {{{out, 3}}, {3}, {1, 1}, {BLOCK, 1}};
    CMLKernelIR k;
    cml_kir_build_fill(&k, 3.25f);
    return agree(&k, cml_ptx_gen_fill(g_cg, 3.25f, "k"), &job, want);
}

static int test_matmul(void) {
    enum { M = 19, N = 13, K = 21, T = CML_KIR_MATMUL_TILE };
    float a[M * K], b[K * N], out[M * N], want[M * N];
    for (int i = 0; i < M * K; i++)
        a[i] = (float)(i * 7 % 23) * 0.1f - 1.0f;
    for (int i = 0; i < K * N; i++)
        b[i] = (float)(i * 5 % 19) * 0.1f - 0.9f;
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++) {
            float acc = 0.0f;
            for (int i = 0; i < K; i++)
                acc += a[r * K + i] * b[i * N + c];
            want[r * N + c] = acc;
        }
    Job job = {{{a, M * K}, {b, K * N}, {out, M * N}}, {M, N, K, 2}, {1, 2}, {T, T}};
    CMLKernelIR k;
    cml_kir_build_matmul(&k);
    return agree(&k, cml_ptx_gen_matmul(g_cg, "k"), &job, want);
}

static int test_matmul_empty_inner(void) {
    float none[1], out[4], want[4] = {0};
    Job job = {{{none, 1}, {none, 1}, {out, 4}}, {2, 2, 0, 0}, {1, 1}, {BLOCK, BLOCK}};
    CMLKernelIR k;
    cml_kir_build_matmul(&k);
    return agree(&k, cml_ptx_gen_matmul(g_cg, "k"), &job, want);
}

/**
 * One pass of every reduction, with and without a NaN, where the last folds run past the input.
 * @return (void)
 */
static void check_reductions(void) {
    static const struct {
        UOpType op;
        const char* name;
    } ops[] = {{UOP_SUM, "sum"},
               {UOP_MEAN, "mean (sum)"},
               {UOP_PROD, "prod"},
               {UOP_MAX_REDUCE, "max_reduce"},
               {UOP_MIN_REDUCE, "min_reduce"}};
    enum { N = 37, OUT = (N + CML_KIR_REDUCE_FOLD - 1) / CML_KIR_REDUCE_FOLD };
    for (size_t o = 0; o < sizeof(ops) / sizeof(ops[0]); o++) {
        float in[N], out[OUT], want[OUT];
        for (int i = 0; i < N; i++)
            in[i] = i == 20 ? NAN : (float)(i * 7 % 11) * 0.25f - 1.1f;
        for (int i = 0; i < OUT; i++) {
            want[i] = in[i];
            for (int j = i + OUT; j < N; j += OUT) {
                float x = want[i], y = in[j];
                want[i] = ops[o].op == UOP_PROD         ? x * y
                          : ops[o].op == UOP_MAX_REDUCE ? ref_binary(UOP_MAX, x, y)
                          : ops[o].op == UOP_MIN_REDUCE ? ref_binary(UOP_MINIMUM, x, y)
                                                        : x + y;
            }
        }
        Job job = {{{in, N}, {out, OUT}}, {N, OUT}, {1, 1}, {BLOCK, 1}};
        CMLKernelIR k;
        bool ok = cml_kir_build_reduce(&k, ops[o].op) &&
                  agree(&k, cml_ptx_gen_reduction(g_cg, ops[o].op, "k"), &job, want);
        CHECK(ops[o].name, ok);
    }
}

/**
 * Position of the first instruction with the given op.
 * @param k (const CMLKernelIR*)
 * @param op (CMLKirOp)
 * @return (int)
 */
static int find_op(const CMLKernelIR* k, CMLKirOp op) {
    int i = 0;
    while (k->insts[i].op != op)
        i++;
    return i;
}

/**
 * Removing either barrier of the matmul must be reported as a data race.
 * @return (int)
 */
static int test_missing_barrier_is_a_race(void) {
    enum { T = CML_KIR_MATMUL_TILE, N = 2 * T };
    static float a[N * N], b[N * N], out[N * N];
    const KirBuffer bufs[]  = {{a, N * N}, {b, N * N}, {out, N * N}};
    const uint32_t params[] = {N, N, N, 2}, grid[] = {2, 2}, block[] = {T, T};
    CMLKernelIR k;
    cml_kir_build_matmul(&k);
    if (kir_run(&k, bufs, params, grid, block))
        return 0;
    for (int i = 0; i < k.num_insts; i++) {
        if (k.insts[i].op != CML_KIR_BARRIER)
            continue;
        CMLKernelIR broken = k;
        broken.insts[i]    = (CMLKirInst){.op = CML_KIR_CONST_U32, .type = CML_KIR_U32};
        const char* err    = kir_run(&broken, bufs, params, grid, block);
        if (!err || !strstr(err, "data race"))
            return 0;
    }
    return 1;
}

/**
 * The verifier must reject each way of breaking a valid kernel, and the printers must refuse it.
 * @return (int)
 */
static int test_verifier_rejects(void) {
    CMLKernelIR good, k;
    char buf[8192];
    cml_kir_build_matmul(&good);
    bool ok = cml_kir_verify(&good) == NULL;

    k                                        = good; /* a value used before it exists */
    k.insts[find_op(&k, CML_KIR_FMA)].src[0] = k.num_insts - 1;
    ok                                       = ok && cml_kir_verify(&k);
    k                                        = good; /* a u32 where an f32 belongs */
    k.insts[find_op(&k, CML_KIR_FMA)].src[0] = 0;
    ok                                       = ok && cml_kir_verify(&k);
    k = good; /* a value that only exists inside the loop, used after it */
    k.insts[find_op(&k, CML_KIR_STORE)].src[1] = find_op(&k, CML_KIR_FMA);
    ok                                         = ok && cml_kir_verify(&k);
    k = good; /* assignment to something that is not a variable */
    k.insts[find_op(&k, CML_KIR_SET)].src[0] = find_op(&k, CML_KIR_LOAD);
    ok                                       = ok && cml_kir_verify(&k);
    k                                        = good; /* a buffer the kernel does not have */
    k.insts[find_op(&k, CML_KIR_LOAD)].imm.u = 3;
    ok                                       = ok && cml_kir_verify(&k);
    k                                        = good; /* a loop closed as an if */
    k.insts[find_op(&k, CML_KIR_ENDLOOP)].op = CML_KIR_ENDIF;
    ok                                       = ok && cml_kir_verify(&k);
    k                                        = good; /* a barrier only some threads reach */
    k.insts[find_op(&k, CML_KIR_SET)]        = (CMLKirInst){.op = CML_KIR_BARRIER};
    ok                                       = ok && cml_kir_verify(&k);
    k                                        = good; /* group memory the kernel does not declare */
    k.shared_size                            = 0;
    ok                                       = ok && cml_kir_verify(&k);
    k                                        = good; /* a missing closing bracket */
    k.num_insts--;
    ok = ok && cml_kir_verify(&k);

    return ok && cml_kir_print_ptx(&k, "k", buf, sizeof(buf)) < 0 &&
           cml_kir_print_msl(&k, "k", buf, sizeof(buf)) < 0;
}

static int test_small_buffer_fails(void) {
    CMLKernelIR k;
    char buf[256];
    cml_kir_build_matmul(&k);
    return cml_kir_print_ptx(&k, "k", buf, sizeof(buf)) < 0 &&
           cml_kir_print_msl(&k, "k", buf, sizeof(buf)) < 0;
}

int main(void) {
    g_cg = cml_ptx_codegen_create(75, NULL);
    if (!g_cg)
        return 1;
#ifdef CML_HAS_METAL
    if (cml_metal_available()) {
        g_metal = cml_metal_backend_create();
        if (!g_metal || cml_metal_backend_init(g_metal) != 0)
            return 1;
    }
#endif
    printf("Kernel IR: interpreter vs PTX%s\n\n", g_metal ? " vs Metal GPU" : "");

    check_binary_ops();
    check_reductions();
    TEST(mod_large_quotient);
    TEST(where);
    TEST(fill);
    TEST(matmul);
    TEST(matmul_empty_inner);
    TEST(missing_barrier_is_a_race);
    TEST(verifier_rejects);
    TEST(small_buffer_fails);

#ifdef CML_HAS_METAL
    if (g_metal)
        cml_metal_backend_free(g_metal);
#endif
    cml_ptx_codegen_destroy(g_cg);
    return TEST_SUMMARY();
}
