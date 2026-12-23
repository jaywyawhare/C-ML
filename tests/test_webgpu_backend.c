#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "test_require.h"

#include "cml.h"
#include "core/error_stack.h"

#include "ops/ir/gpu/webgpu_backend.h"
#include "ops/ir/internal.h"
#include "ops/uops.h"
#include "alloc/cml_allocator.h"

static void test_wgsl_generate_add(void) {
    printf("  test_wgsl_generate_add...");

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type = UOP_ADD;

    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);

    REQUIRE(strstr(wgsl, "@compute") != NULL);
    REQUIRE(strstr(wgsl, "@workgroup_size") != NULL);
    REQUIRE(strstr(wgsl, "var<storage") != NULL);
    REQUIRE(strstr(wgsl, "@binding(0)") != NULL);
    REQUIRE(strstr(wgsl, "@binding(1)") != NULL);
    REQUIRE(strstr(wgsl, "result") != NULL);

    printf(" (generated %zu bytes) ", strlen(wgsl));
    cml_free(wgsl);
    printf("PASS\n");
}

static void test_wgsl_is_not_c(void) {
    printf("  test_wgsl_is_not_c...");
    struct IRNode node;

    memset(&node, 0, sizeof(node));
    node.type  = UOP_CMPLT;
    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "select(") != NULL);
    REQUIRE(strstr(wgsl, "(float)") == NULL);
    cml_free(wgsl);

    memset(&node, 0, sizeof(node));
    node.type = UOP_ABS;
    wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "abs(a[idx])") != NULL);
    REQUIRE(strstr(wgsl, "fabs(") == NULL);
    cml_free(wgsl);

    memset(&node, 0, sizeof(node));
    node.type = UOP_RECIP;
    wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "array<f32>") != NULL);
    REQUIRE(strstr(wgsl, "1.0f") == NULL);
    cml_free(wgsl);

    printf("PASS\n");
}

static void test_wgsl_generate_mul(void) {
    printf("  test_wgsl_generate_mul...");

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type = UOP_MUL;

    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);

    REQUIRE(strstr(wgsl, "@compute") != NULL);
    REQUIRE(strstr(wgsl, "@workgroup_size") != NULL);

    cml_free(wgsl);
    printf(" PASS\n");
}

static void test_wgsl_generate_exp(void) {
    printf("  test_wgsl_generate_exp...");

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type = UOP_EXP;

    char* wgsl = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);

    REQUIRE(strstr(wgsl, "@compute") != NULL);
    REQUIRE(strstr(wgsl, "@workgroup_size") != NULL);

    cml_free(wgsl);
    printf(" PASS\n");
}

/**
 * ELU bakes its alpha, hardswish keeps NaN, and mod uses the exact fmod helper.
 * @return (void)
 */
static void test_wgsl_semantics(void) {
    printf("  test_wgsl_semantics...");
    struct IRNode node;
    ClampParams cp = {.min_val = 0.5f};

    memset(&node, 0, sizeof(node));
    node.type   = UOP_ELU;
    node.params = &cp;
    char* wgsl  = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "bitcast<f32>(0x3F000000u)") != NULL);
    cml_free(wgsl);

    memset(&node, 0, sizeof(node));
    node.type = UOP_HARDSWISH;
    wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "select(x * (x + 3.0) / 6.0, 0.0, x <= -3.0)") != NULL);
    cml_free(wgsl);

    memset(&node, 0, sizeof(node));
    node.type = UOP_MOD;
    wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "result[idx] = cml_fmod(x, y);") != NULL);
    cml_free(wgsl);

    printf(" PASS\n");
}

static void test_webgpu_availability(void) {
    printf("  test_webgpu_availability...");
    bool available = cml_webgpu_available();
    printf(" available=%s", available ? "true" : "false");
    printf(" PASS\n");
}

/**
 * A broadcast binary node gets the strided-index kernel; a same-shape one keeps the flat kernel.
 * @return (void)
 */
static void test_wgsl_broadcast_codegen(void) {
    printf("  test_wgsl_broadcast_codegen...");
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int s23[2] = {2, 3}, s13[2] = {1, 3};
    Tensor* a = tensor_zeros(s23, 2, &cfg);
    Tensor* b = tensor_zeros(s13, 2, &cfg);
    Tensor* o = tensor_zeros(s23, 2, &cfg);
    REQUIRE(a && b && o);
    Tensor* ins[2] = {a, b};
    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type       = UOP_POW;
    node.inputs     = ins;
    node.num_inputs = 2;
    node.output     = o;
    char* wgsl      = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "stride_b") != NULL);
    REQUIRE(strstr(wgsl, "let y = b[ib];") != NULL);
    REQUIRE(strstr(wgsl, "fn cml_pow(") != NULL);
    cml_free(wgsl);
    ins[1] = a;
    wgsl   = cml_wgsl_generate(&node);
    REQUIRE(wgsl != NULL);
    REQUIRE(strstr(wgsl, "stride_b") == NULL);
    REQUIRE(strstr(wgsl, "let y = b[idx];") != NULL);
    cml_free(wgsl);
    tensor_free(a);
    tensor_free(b);
    tensor_free(o);
    printf(" PASS\n");
}

#ifdef CML_HAS_WEBGPU
static CMLWebGPUBackend* g_gpu;
static int g_checked;

/**
 * Float32 CPU tensor holding a copy of `v`.
 * @param shape (const int*)
 * @param ndim (int)
 * @param v (const float*)
 * @return (Tensor*)
 */
static Tensor* make(const int* shape, int ndim, const float* v) {
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_from_data(v, shape, ndim, &cfg);
    REQUIRE(t && t->data);
    return t;
}

/**
 * True when g matches the CPU value c: both NaN, equal (incl. infinities), or within tolerance.
 * @param g (float)
 * @param c (float)
 * @param tol (float)
 * @return (bool)
 */
static bool close_to(float g, float c, float tol) {
    if (isnan(c) || isnan(g))
        return isnan(c) && isnan(g);
    if (isinf(c) || isinf(g))
        return g == c;
    return fabsf(g - c) <= tol * (1.0f + fabsf(c));
}

/**
 * Run `cpu` (the CPU result of the same op, graph-owned) and the single-node WebGPU graph
 * `type(ins)` and require every element to match.
 * @param name (const char*)
 * @param type (UOpType)
 * @param ins (Tensor**)
 * @param n_in (int)
 * @param params (void*)
 * @param cpu (Tensor*)
 * @param tol (float)
 * @return (void)
 */
static void check_op(const char* name, UOpType type, Tensor** ins, int n_in, void* params,
                     Tensor* cpu, float tol) {
    REQUIRE(cpu != NULL);
    tensor_ensure_executed(cpu);
    size_t n   = cpu->numel;
    float* ref = (float*)malloc(n * sizeof(float));
    REQUIRE(ref);
    for (size_t i = 0; i < n; i++)
        ref[i] = tensor_get_float(cpu, i);
    int shape[8];
    int ndim = cpu->ndim;
    for (int d = 0; d < ndim; d++)
        shape[d] = cpu->shape[d];
    cml_reset_ir_context();

    float* zeros = (float*)calloc(n, sizeof(float));
    REQUIRE(zeros);
    int one     = 1;
    Tensor* out = ndim > 0 ? make(shape, ndim, zeros) : make(&one, 1, zeros);
    free(zeros);
    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type       = type;
    node.inputs     = ins;
    node.num_inputs = n_in;
    node.output     = out;
    node.params     = params;
    struct CMLGraph graph;
    memset(&graph, 0, sizeof(graph));
    graph.head = &node;
    graph.tail = &node;
    if (cml_webgpu_execute_graph(g_gpu, &graph) != 0) {
        fprintf(stderr, "    %s: WebGPU execution failed\n", name);
        REQUIRE(0);
    }
    const float* got = (const float*)out->data;
    for (size_t i = 0; i < n; i++) {
        if (!close_to(got[i], ref[i], tol)) {
            fprintf(stderr, "    %s[%zu]: gpu %.9g cpu %.9g\n", name, i, got[i], ref[i]);
            REQUIRE(0);
        }
    }
    g_checked++;
    tensor_free(out);
    free(ref);
}

/**
 * Element-wise unary ops (including NaN, +-inf and large-magnitude inputs) against the CPU.
 * @return (void)
 */
static void test_gpu_unary(void) {
    printf("  test_gpu_unary...");
    float v[12] = {-3.5f, -1.0f, -0.25f, 0.0f, 0.5f, 1.0f, 2.75f, 9.0f, 50.0f, -50.0f, NAN, 0.125f};
    float pos[6] = {0.001f, 0.5f, 1.0f, 2.0f, 100.0f, 1e6f};
    int s12[2]   = {3, 4};
    int s6       = 6;
    Tensor* a    = make(s12, 2, v);
    Tensor* p    = make(&s6, 1, pos);
    check_op("neg", UOP_NEG, &a, 1, NULL, uop_neg(a), 0.0f);
    check_op("abs", UOP_ABS, &a, 1, NULL, uop_abs(a), 0.0f);
    check_op("floor", UOP_FLOOR, &a, 1, NULL, uop_floor(a), 0.0f);
    check_op("exp", UOP_EXP, &a, 1, NULL, uop_exp(a), 1e-5f);
    check_op("sin", UOP_SIN, &a, 1, NULL, uop_sin(a), 1e-5f);
    check_op("tanh", UOP_TANH, &a, 1, NULL, uop_tanh(a), 1e-5f);
    check_op("sigmoid", UOP_SIGMOID, &a, 1, NULL, uop_sigmoid(a), 1e-5f);
    check_op("sqrt", UOP_SQRT, &p, 1, NULL, uop_sqrt(p), 1e-6f);
    check_op("log", UOP_LOG, &p, 1, NULL, uop_log(p), 1e-6f);
    tensor_free(a);
    tensor_free(p);
    printf(" PASS\n");
}

/**
 * Same-shape and broadcast binary ops, including max/add with NaN operands and pow with
 * negative bases, against the CPU.
 * @return (void)
 */
static void test_gpu_binary(void) {
    printf("  test_gpu_binary...");
    float av[8]   = {-2.0f, -1.5f, 0.0f, 3.0f, NAN, 7.25f, -0.5f, 2.0f};
    float bv[8]   = {3.0f, 2.0f, -1.0f, NAN, 1.0f, -4.0f, 2.0f, 0.5f};
    int s8[1]     = {8};
    Tensor* a     = make(s8, 1, av);
    Tensor* b     = make(s8, 1, bv);
    Tensor* ab[2] = {a, b};
    check_op("add", UOP_ADD, ab, 2, NULL, uop_add(a, b), 0.0f);
    check_op("sub", UOP_SUB, ab, 2, NULL, uop_sub(a, b), 0.0f);
    check_op("mul", UOP_MUL, ab, 2, NULL, uop_mul(a, b), 0.0f);
    check_op("div", UOP_DIV, ab, 2, NULL, uop_div(a, b), 1e-6f);
    check_op("max_nan", UOP_MAX, ab, 2, NULL, uop_max(a, b), 0.0f);
    check_op("cmplt", UOP_CMPLT, ab, 2, NULL, uop_cmplt(a, b), 0.0f);
    check_op("mod", UOP_MOD, ab, 2, NULL, uop_mod(a, b), 0.0f);
    check_op("pow", UOP_POW, ab, 2, NULL, uop_pow(a, b), 1e-5f);

    float x24[24], c3[3] = {0.5f, -2.0f, NAN}, r4[4] = {1.0f, -1.0f, 3.0f, 0.25f}, sc = 1.5f;
    for (int i = 0; i < 24; i++)
        x24[i] = (float)(i % 7) - 3.0f + 0.125f * (float)i;
    int s234[3] = {2, 3, 4}, s31[2] = {3, 1}, s41[2] = {4, 1}, s14[2] = {1, 4}, s1 = 1;
    Tensor* x     = make(s234, 3, x24);
    Tensor* c     = make(s31, 2, c3);
    Tensor* r     = make(s41, 2, r4);
    Tensor* q     = make(s14, 2, r4);
    Tensor* k     = make(&s1, 1, &sc);
    Tensor* xc[2] = {x, c};
    Tensor* rq[2] = {r, q};
    Tensor* kx[2] = {k, x};
    check_op("bcast_add", UOP_ADD, xc, 2, NULL, uop_add(x, c), 0.0f);
    check_op("bcast_max", UOP_MAX, xc, 2, NULL, uop_max(x, c), 0.0f);
    check_op("bcast_outer_mul", UOP_MUL, rq, 2, NULL, uop_mul(r, q), 0.0f);
    check_op("bcast_scalar_sub", UOP_SUB, kx, 2, NULL, uop_sub(k, x), 0.0f);
    tensor_free(a);
    tensor_free(b);
    tensor_free(x);
    tensor_free(c);
    tensor_free(r);
    tensor_free(q);
    tensor_free(k);
    printf(" PASS\n");
}

/**
 * Full reductions over several workgroups (and a max/min reduction containing NaN).
 * @return (void)
 */
static void test_gpu_reductions(void) {
    printf("  test_gpu_reductions...");
    enum { N = 1000 };
    ReduceParams all = {.dims = NULL, .num_dims = 0, .keepdim = false};
    float v[N], pr[64];
    for (int i = 0; i < N; i++)
        v[i] = sinf((float)i * 0.37f) * 4.0f;
    for (int i = 0; i < 64; i++)
        pr[i] = 1.0f + 0.01f * cosf((float)i);
    int sn = N, s64 = 64;
    Tensor* a = make(&sn, 1, v);
    Tensor* p = make(&s64, 1, pr);
    check_op("sum", UOP_SUM, &a, 1, NULL, uop_sum(a, &all), 1e-3f);
    check_op("mean", UOP_MEAN, &a, 1, NULL, uop_mean(a, &all), 1e-3f);
    check_op("max_reduce", UOP_MAX_REDUCE, &a, 1, NULL, uop_max_reduce(a, &all), 0.0f);
    check_op("min_reduce", UOP_MIN_REDUCE, &a, 1, NULL, uop_min_reduce(a, &all), 0.0f);
    check_op("prod", UOP_PROD, &p, 1, NULL, uop_prod(p, &all), 1e-5f);
    v[517]    = NAN;
    Tensor* n = make(&sn, 1, v);
    check_op("max_reduce_nan", UOP_MAX_REDUCE, &n, 1, NULL, uop_max_reduce(n, &all), 0.0f);
    check_op("min_reduce_nan", UOP_MIN_REDUCE, &n, 1, NULL, uop_min_reduce(n, &all), 0.0f);
    tensor_free(a);
    tensor_free(p);
    tensor_free(n);
    printf(" PASS\n");
}

/**
 * Tiled matmul with dimensions that are not multiples of the 16x16 tile.
 * @return (void)
 */
static void test_gpu_matmul(void) {
    printf("  test_gpu_matmul...");
    enum { M = 37, K = 53, N = 29 };
    float av[M * K], bv[K * N];
    for (int i = 0; i < M * K; i++)
        av[i] = (float)((i * 7) % 13) * 0.25f - 1.5f;
    for (int i = 0; i < K * N; i++)
        bv[i] = (float)((i * 5) % 11) * 0.125f - 0.6f;
    int sa[2] = {M, K}, sb[2] = {K, N};
    Tensor* a     = make(sa, 2, av);
    Tensor* b     = make(sb, 2, bv);
    Tensor* ab[2] = {a, b};
    check_op("matmul", UOP_MATMUL, ab, 2, NULL, uop_matmul(a, b), 1e-5f);
    tensor_free(a);
    tensor_free(b);
    printf(" PASS\n");
}

/**
 * Where (with a NaN condition, which counts as true) and padded/strided direct conv2d.
 * @return (void)
 */
static void test_gpu_where_conv(void) {
    printf("  test_gpu_where_conv...");
    float cv[6]    = {1.0f, 0.0f, NAN, -0.0f, -2.0f, 0.0f};
    float av[6]    = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    float bv[6]    = {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f};
    int s6         = 6;
    Tensor* c      = make(&s6, 1, cv);
    Tensor* a      = make(&s6, 1, av);
    Tensor* b      = make(&s6, 1, bv);
    WhereParams wp = {.cond = c, .a = a, .b = b};
    Tensor* cab[3] = {c, a, b};
    check_op("where", UOP_WHERE, cab, 3, NULL, uop_where(&wp), 0.0f);

    enum { CIN = 2, H = 6, W = 5, COUT = 3, KS = 3 };
    float xv[CIN * H * W], wv[COUT * CIN * KS * KS];
    for (int i = 0; i < CIN * H * W; i++)
        xv[i] = (float)((i * 3) % 7) * 0.5f - 1.0f;
    for (int i = 0; i < COUT * CIN * KS * KS; i++)
        wv[i] = (float)((i * 5) % 9) * 0.25f - 1.0f;
    int xs[4] = {1, CIN, H, W}, ws[4] = {COUT, CIN, KS, KS};
    Tensor* x     = make(xs, 4, xv);
    Tensor* w     = make(ws, 4, wv);
    Tensor* xw[2] = {x, w};
    int k[2] = {KS, KS}, dil[2] = {1, 1};
    int st1[2] = {1, 1}, pd1[2] = {1, 1}, st2[2] = {2, 2}, pd0[2] = {0, 0};
    Conv2DParams p1 = {
        .kernel_size = k, .stride = st1, .padding = pd1, .dilation = dil, .groups = 1};
    Conv2DParams p2 = {
        .kernel_size = k, .stride = st2, .padding = pd0, .dilation = dil, .groups = 1};
    check_op("conv2d_pad1", UOP_CONV2D, xw, 2, &p1, uop_conv2d(x, w, NULL, &p1), 1e-5f);
    check_op("conv2d_stride2", UOP_CONV2D, xw, 2, &p2, uop_conv2d(x, w, NULL, &p2), 1e-5f);
    tensor_free(c);
    tensor_free(a);
    tensor_free(b);
    tensor_free(x);
    tensor_free(w);
    printf(" PASS\n");
}

/**
 * Invalid WGSL is rejected with NULL instead of aborting the process.
 * @return (void)
 */
static void test_gpu_invalid_wgsl(void) {
    printf("  test_gpu_invalid_wgsl...");
    CMLWebGPUKernel* k = cml_webgpu_compile_wgsl(
        g_gpu, "@compute @workgroup_size(1) fn main() { let x : f32 = undefined_name; }", "main");
    REQUIRE(k == NULL);
    error_stack_clear();
    printf(" PASS\n");
}

/**
 * Create and initialize a WebGPU device; NULL (test skipped) when no library or adapter exists.
 * @return (CMLWebGPUBackend*)
 */
static CMLWebGPUBackend* gpu_open(void) {
    if (!cml_webgpu_available())
        return NULL;
    CMLWebGPUBackend* backend = cml_webgpu_backend_create();
    if (!backend)
        return NULL;
    if (cml_webgpu_backend_init(backend) != 0) {
        cml_webgpu_backend_free(backend);
        return NULL;
    }
    REQUIRE(backend->initialized && backend->device && backend->queue);
    void* buf = cml_webgpu_alloc(backend, 256 * sizeof(float));
    REQUIRE(buf != NULL);
    cml_webgpu_free(backend, buf);
    return backend;
}
#endif

int main(void) {
    cml_init();
    printf("WebGPU Backend Tests\n");

    test_wgsl_generate_add();
    test_wgsl_is_not_c();
    test_wgsl_generate_mul();
    test_wgsl_generate_exp();
    test_wgsl_semantics();
    test_wgsl_broadcast_codegen();
    test_webgpu_availability();

#ifdef CML_HAS_WEBGPU
    g_gpu = gpu_open();
    if (g_gpu) {
        printf("  device: %s\n", g_gpu->device_name);
        test_gpu_unary();
        test_gpu_binary();
        test_gpu_reductions();
        test_gpu_matmul();
        test_gpu_where_conv();
        test_gpu_invalid_wgsl();
        printf("  %d ops matched the CPU on the GPU\n", g_checked);
        cml_webgpu_backend_free(g_gpu);
    } else {
        printf("  SKIP: WebGPU device tests (no wgpu-native library or adapter)\n");
    }
#else
    printf("  SKIP: WebGPU device tests (CML_HAS_WEBGPU not defined)\n");
#endif

    cml_cleanup();
    printf("All WebGPU backend tests passed.\n");
    return 0;
}
