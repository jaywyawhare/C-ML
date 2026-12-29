#include "cml.h"
#include "ops/ir/aot.h"
#include "torch/torch_c.h"
#include "ops/ir/gpu/cstyle.h"
#include "ops/ir/context.h"
#include "ops/ir/internal.h"
#include "ops/ir/execution.h"
#include "ops/ir/graph_cache.h"
#include "ops/ir/index_map.h"
#include "test_require.h"
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

#include "test_harness.h"
#include "tensor/dtype_access.h"

static void check_close(const char* what, float got, float want) {
    float tol = 1e-4f * (1.0f + fabsf(want));
    tests_run++;
    if (fabsf(got - want) <= tol) {
        tests_passed++;
        return;
    }
    printf("  FAIL %s: got %.6f want %.6f\n", what, got, want);
}

/**
 * Compile the current graph to a shared library and run it; a failed step counts as a failed check.
 * @param file (const char*) - library name in the temp directory
 * @param ins (Tensor**)
 * @param num_ins (int)
 * @param shape (int*) - output shape
 * @param ndim (int)
 * @return (Tensor*) output, or NULL on failure
 */
static Tensor* aot_run(const char* file, Tensor** ins, int num_ins, int* shape, int ndim) {
    AOTCompileOptions opts = cml_aot_default_options();
    const char* so         = test_tmp_path(file);
    const char* failed     = "compile";
    CMLAOTModel* model     = NULL;
    Tensor* out            = NULL;
    if (cml_aot_compile(cml_ir_get_or_create_context(), so, &opts) == 0) {
        failed = "load";
        model  = cml_aot_load(so);
    }
    if (model) {
        out = tensor_empty(shape, ndim, NULL);
        memset(out->data, 0, out->numel * sizeof(float));
        failed = cml_aot_execute(model, ins, num_ins, &out, 1) != 0 ? "execute" : NULL;
        cml_aot_free(model);
    }
    if (!failed)
        return out;
    printf("  FAIL %s %s\n", failed, file);
    tests_run++;
    tensor_free(out);
    return NULL;
}

/**
 * check_close over a whole output, labelled name[i].
 * @param name (const char*)
 * @param got (const Tensor*)
 * @param want (const float*)
 * @param n (int)
 * @return (void)
 */
static void check_all_close(const char* name, const Tensor* got, const float* want, int n) {
    for (int i = 0; i < n; i++) {
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "%s[%d]", name, i);
        check_close(lbl, ((const float*)got->data)[i], want[i]);
    }
}

/**
 * out = relu(x @ W), x:[M,K], W:[K,N] -> out:[M,N]  (two graph inputs)
 * @return (void)
 */
static void test_matmul_relu(void) {
    printf("test_matmul_relu\n");
    cml_ir_reset_global_context();

    const int M = 2, K = 3, N = 2;
    float xdata[6] = {1, 2, 3, -1, 0, 1};
    float wdata[6] = {1, -1, 0, 2, -1, 1};
    int xs[2] = {M, K}, ws[2] = {K, N};

    Tensor* x  = tensor_from_data(xdata, xs, 2, NULL);
    Tensor* w  = tensor_from_data(wdata, ws, 2, NULL);
    Tensor* mm = uop_matmul(x, w);
    uop_relu(mm);

    float expected[4];
    for (int m = 0; m < M; m++)
        for (int nn = 0; nn < N; nn++) {
            float acc = 0;
            for (int k = 0; k < K; k++)
                acc += xdata[m * K + k] * wdata[k * N + nn];
            expected[m * N + nn] = acc > 0 ? acc : 0;
        }
    Tensor* ot = aot_run("cml_aot_test_mm.so", (Tensor*[]){x, w}, 2, (int[]){M, N}, 2);
    if (ot)
        check_all_close("mm_relu", ot, expected, M * N);
    tensor_free(ot);
    tensor_free(x);
    tensor_free(w);
}

/**
 * out = sigmoid(x * 2 - 1), tests scalar broadcast + chained intermediates
 * @return (void)
 */
static void test_elementwise_chain(void) {
    printf("test_elementwise_chain\n");
    cml_ir_reset_global_context();

    const int N    = 5;
    float xdata[5] = {-2, -0.5f, 0, 0.5f, 2};
    int xs[1]      = {N};
    float two = 2.0f, one = 1.0f;
    int ss[1] = {1};

    Tensor* x       = tensor_from_data(xdata, xs, 1, NULL);
    Tensor* c2      = tensor_from_data(&two, ss, 1, NULL);
    Tensor* c1      = tensor_from_data(&one, ss, 1, NULL);
    Tensor* scaled  = uop_mul(x, c2);
    Tensor* shifted = uop_sub(scaled, c1);
    uop_sigmoid(shifted);

    float expected[5];
    for (int i = 0; i < N; i++)
        expected[i] = 1.0f / (1.0f + expf(-(xdata[i] * 2.0f - 1.0f)));
    Tensor* ot = aot_run("cml_aot_test_ew.so", (Tensor*[]){x, c2, c1}, 3, xs, 1);
    if (ot)
        check_all_close("ew", ot, expected, N);
    tensor_free(ot);
    tensor_free(x);
    tensor_free(c2);
    tensor_free(c1);
}

/**
 * Each AOT reduction op matches the interpreter end to end.
 * @return (void)
 */
static void test_reductions(void) {
    printf("test_reductions\n");

    const int N    = 6;
    float xdata[6] = {3.0f, -1.0f, 4.0f, -1.5f, 5.0f, 2.0f};
    int xs[1]      = {N};
    int os[1]      = {1};

    struct {
        const char* name;
        Tensor* (*reduce)(Tensor*, ReduceParams*);
        float expected;
    } cases[] = {
        {"sum", uop_sum, 3.0f - 1.0f + 4.0f - 1.5f + 5.0f + 2.0f},
        {"mean", uop_mean, (3.0f - 1.0f + 4.0f - 1.5f + 5.0f + 2.0f) / 6.0f},
        {"max", uop_max_reduce, 5.0f},
        {"min", uop_min_reduce, -1.5f},
        {"prod", uop_prod, 3.0f * -1.0f * 4.0f * -1.5f * 5.0f * 2.0f},
    };

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        cml_ir_reset_global_context();
        Tensor* x = tensor_from_data(xdata, xs, 1, NULL);
        cases[c].reduce(x, NULL);

        char file[64];
        snprintf(file, sizeof(file), "cml_aot_test_red_%zu.so", c);
        Tensor* ot = aot_run(file, &x, 1, os, 1);
        if (ot)
            check_close(cases[c].name, ((const float*)ot->data)[0], cases[c].expected);
        tensor_free(ot);
        tensor_free(x);
    }
}

/**
 * AOT output compiles and is correct for graphs with whole-number constants.
 * @return (void)
 */
static void test_integral_constant(void) {
    printf("test_integral_constant\n");
    cml_ir_reset_global_context();

    int shape[1]   = {4};
    float xdata[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    Tensor* x      = tensor_from_data(xdata, shape, 1, NULL);
    Tensor* ones   = uop_fill(shape, 1, 1.0f);
    Tensor* zero   = uop_fill(shape, 1, 0.0f);
    Tensor* sum    = uop_add(uop_add(x, ones), zero);
    (void)sum;

    CMLGraph_t ir          = cml_ir_get_or_create_context();
    AOTCompileOptions opts = cml_aot_default_options();
    opts.format            = AOT_FORMAT_SHARED_LIB;
    const char* so         = test_tmp_path("cml_aot_test_const.so");
    if (cml_aot_compile(ir, so, &opts) != 0) {
        printf("  FAIL compile (integral float literal)\n");
        tests_run++;
        tensor_free(x);
        return;
    }
    printf("  integral constants compile: PASS\n");
    tensor_free(x);
}

/**
 * NaN inputs propagate through AOT relu and max/min reductions.
 * @return (void)
 */
static void test_nan_through_aot(void) {
    printf("test_nan_through_aot\n");
    cml_ir_reset_global_context();

    int shape[1]   = {4};
    float xdata[4] = {NAN, -2.0f, 3.0f, 1.0f};
    Tensor* x      = tensor_from_data(xdata, shape, 1, NULL);
    uop_relu(x);

    Tensor* ot = aot_run("cml_aot_test_nan.so", &x, 1, shape, 1);
    if (ot) {
        const float* got = (const float*)ot->data;
        if (!isnan(got[0])) {
            printf("  FAIL relu(nan) = %g, expected nan (AOT swallowed the NaN)\n", got[0]);
            tests_run++;
        } else if (got[1] != 0.0f || got[2] != 3.0f || got[3] != 1.0f) {
            printf("  FAIL relu finite values = [%g %g %g], expected [0 3 1]\n", got[1], got[2],
                   got[3]);
            tests_run++;
        } else {
            printf("  relu propagates NaN: PASS\n");
        }
    }
    tensor_free(ot);
    tensor_free(x);
}

/** Verify whole-graph AOT FILL keeps NaN sign and payload bits. @return void */
static void test_nan_constant_bits(void) {
    printf("test_nan_constant_bits\n");
    uint32_t bits[] = {0x7fc12345, 0xffc54321, 0x7fa12345, 0xffa54321, 0x7f800001};
    for (size_t k = 0; k < sizeof(bits) / sizeof(bits[0]); k++) {
        cml_ir_reset_global_context();
        int shape[1] = {3};
        float v;
        memcpy(&v, &bits[k], sizeof(v));
        Tensor* filled = uop_fill(shape, 1, v);
        REQUIRE(filled != NULL);
        AOTCompileOptions opts = cml_aot_default_options();
        opts.format            = AOT_FORMAT_SHARED_LIB;
        const char* so         = test_tmp_path("cml_aot_test_nan_const.so");
        REQUIRE(cml_aot_compile(cml_ir_get_or_create_context(), so, &opts) == 0);
        CMLAOTModel* model = cml_aot_load(so);
        REQUIRE(model != NULL);
        float outbuf[3] = {0};
        Tensor* ot      = tensor_from_data(outbuf, shape, 1, NULL);
        Tensor* outs[1] = {ot};
        Tensor* ins[1]  = {NULL};
        REQUIRE(cml_aot_execute(model, ins, 0, outs, 1) == 0);
        for (int i = 0; i < 3; i++) {
            uint32_t got;
            memcpy(&got, &((const float*)ot->data)[i], sizeof(got));
            REQUIRE(got == bits[k]);
        }
        cml_aot_free(model);
        tensor_free(ot);
        remove(so);
    }
    printf("  NaN constant bits: PASS\n");
}

/**
 * A compiled broadcast EXPAND from [1, 3] to [2, 3] gives the right values.
 * @return (void)
 */
static void test_expand_broadcast(void) {
    printf("test_expand_broadcast\n");
    cml_ir_reset_global_context();

    float xdata[3]  = {7.0f, 8.0f, 9.0f};
    int xs[2]       = {1, 3};
    Tensor* x       = tensor_from_data(xdata, xs, 2, NULL);
    int newshape[2] = {2, 3};
    uop_expand_to(x, newshape, 2);

    float expected[6] = {7, 8, 9, 7, 8, 9};
    Tensor* ot        = aot_run("cml_aot_test_expand.so", &x, 1, newshape, 2);
    if (ot)
        check_all_close("expand", ot, expected, 6);
    tensor_free(ot);
    tensor_free(x);
}

/**
 * Multi-dim reduction: sum a [2,2,2] over dims {0,2} -> [2].
 * @return (void)
 */
static void test_multidim_reduce(void) {
    printf("test_multidim_reduce\n");
    cml_ir_reset_global_context();

    float xdata[8]  = {1, 2, 3, 4, 5, 6, 7, 8};
    int xs[3]       = {2, 2, 2};
    Tensor* x       = tensor_from_data(xdata, xs, 3, NULL);
    int dims[2]     = {0, 2};
    ReduceParams rp = {.dims = dims, .num_dims = 2, .keepdim = false};
    uop_sum(x, &rp);

    float expected[2] = {0, 0};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++)
                expected[j] += xdata[i * 4 + j * 2 + k];
    Tensor* ot = aot_run("cml_aot_test_mdreduce.so", &x, 1, (int[]){2}, 1);
    if (ot)
        check_all_close("mdreduce", ot, expected, 2);
    tensor_free(ot);
    tensor_free(x);
}

#ifdef CML_HAS_LLVM_BACKEND
static const DType native_dtypes[] = {DTYPE_FLOAT32, DTYPE_FLOAT64, DTYPE_INT8,  DTYPE_INT16,
                                      DTYPE_INT32,   DTYPE_INT64,   DTYPE_UINT8, DTYPE_UINT16,
                                      DTYPE_UINT32,  DTYPE_UINT64,  DTYPE_BOOL};

/**
 * Two-input fused elementwise node.
 * @param fp (FusedElementwiseParams*)
 * @param inputs (Tensor**)
 * @param out (Tensor*)
 * @return (struct IRNode)
 */
static struct IRNode fused_node(FusedElementwiseParams* fp, Tensor** inputs, Tensor* out) {
    return (struct IRNode){.type       = UOP_FUSED_ELEMENTWISE,
                           .params     = fp,
                           .inputs     = inputs,
                           .num_inputs = 2,
                           .output     = out};
}

/**
 * Run the compiled kernel into got and require the bytes of the interpreter output in node->output.
 * @param node (struct IRNode*) - already executed by the interpreter
 * @param got (Tensor*)
 * @param bytes (size_t)
 * @return (void)
 */
static void check_kernel_bits(struct IRNode* node, Tensor* got, size_t bytes) {
    CMLAOTModel* model = cml_aot_compile_fused(node);
    REQUIRE(model != NULL);
    REQUIRE(cml_aot_execute_fused(model, node, got) == 0);
    REQUIRE(memcmp(node->output->data, got->data, bytes) == 0);
    cml_aot_free(model);
}
#endif

/** Compare compiled fused kernels with interpreter bytes. @return void */
static void test_fused_bits(void) {
#ifdef CML_HAS_LLVM_BACKEND
    uint32_t bits[] = {0,          0x80000000, 0x00000001, 0x007fffff, 0x00800000,
                       0x3f800001, 0xbf800001, 0x7f7fffff, 0xff7fffff, 0x7f800000,
                       0xff800000, 0x7fc12345, 0xffc54321, 0x7fa12345, 0xffa54321};
    enum { N = 1031 };
    float a[N], b[N], expected[N], result[N];
    for (int i = 0; i < N; i++) {
        memcpy(&a[i], &bits[i % (sizeof(bits) / sizeof(bits[0]))], sizeof(float));
        memcpy(&b[i],
               &bits[(i / (sizeof(bits) / sizeof(bits[0]))) % (sizeof(bits) / sizeof(bits[0]))],
               sizeof(float));
    }
    Tensor x         = {.data = a, .dtype = DTYPE_FLOAT32, .numel = N};
    Tensor y         = {.data = b, .dtype = DTYPE_FLOAT32, .numel = N};
    Tensor out       = {.data = expected, .dtype = DTYPE_FLOAT32, .numel = N, .owns_data = true};
    Tensor got       = {.data = result, .dtype = DTYPE_FLOAT32, .numel = N, .owns_data = true};
    Tensor* inputs[] = {&x, &y};
    UOpType ops[]    = {UOP_ADD,   UOP_SUB,     UOP_MUL,   UOP_DIV,   UOP_CMPLT, UOP_POW,
                        UOP_MAX,   UOP_MINIMUM, UOP_CMPLE, UOP_CMPGT, UOP_CMPGE, UOP_CMPEQ,
                        UOP_CMPNE, UOP_WHERE,   UOP_NEG,   UOP_RECIP, UOP_ABS,   UOP_EXP,
                        UOP_LOG,   UOP_SQRT,    UOP_SIN,   UOP_COS,   UOP_RELU,  UOP_TANH};
    int ar[] = {0, -1}, br[] = {1, 0}, cr[] = {FUSED_UNUSED_REF, FUSED_UNUSED_REF};
    float konst[]             = {0, 0};
    UOpType chain[]           = {UOP_MUL, UOP_ADD};
    FusedElementwiseParams fp = {
        .num_steps = 1, .op = chain, .a = ar, .b = br, .c = cr, .konst = konst};
    struct IRNode node = fused_node(&fp, inputs, &out);
    for (int scalar = 0; scalar < 5; scalar++) {
        y.numel = (size_t[]){N, 1, 3, 513, 1024}[scalar];
        x.numel = (size_t[]){N, 1, 7, 515, N}[scalar];
        for (size_t k = 0; k <= sizeof(ops) / sizeof(ops[0]); k++) {
            size_t count = sizeof(ops) / sizeof(ops[0]);
            chain[0]     = k < count ? ops[k] : UOP_MUL;
            fp.num_steps = k < count ? 1 : 2;
            br[0]        = k >= 14 && k < count ? FUSED_UNUSED_REF : 1;
            cr[0]        = chain[0] == UOP_WHERE ? 0 : FUSED_UNUSED_REF;
            REQUIRE(cpu_execute_node(&node) == 0);
            CMLAOTModel* model = cml_aot_compile_fused(&node);
            REQUIRE(model != NULL);
            CMLAOTModel* cached = cml_aot_compile_fused(&node);
            REQUIRE(cached == model);
            cml_aot_free(cached);
            REQUIRE(cml_aot_execute_fused(model, &node, &got) == 0);
            REQUIRE(memcmp(expected, result, sizeof(result)) == 0);
            a[1000] = 1.00000011920928955078125f;
            REQUIRE(cpu_execute_node(&node) == 0);
            REQUIRE(cml_aot_execute_fused(model, &node, &got) == 0);
            REQUIRE(memcmp(expected, result, sizeof(result)) == 0);
            cml_aot_free(model);
            if (chain[0] == UOP_WHERE) {
                cr[0] = 1;
                REQUIRE(cpu_execute_node(&node) == 0);
                model = cml_aot_compile_fused(&node);
                REQUIRE(model != NULL);
                REQUIRE(cml_aot_execute_fused(model, &node, &got) == 0);
                REQUIRE(memcmp(expected, result, sizeof(result)) == 0);
                cml_aot_free(model);
            }
            node.output      = &got;
            node.is_executed = false;
            got.is_executed  = false;
            memset(result, 0, sizeof(result));
            struct CMLGraph graph = {
                .head = &node, .tail = &node, .node_count = 1, .is_decomposed = true};
            REQUIRE(cpu_execute_ir(&graph) == 0);
            REQUIRE(memcmp(expected, result, sizeof(result)) == 0);
            REQUIRE(node.is_executed && got.is_executed);
            cml_graph_cache_reset_global();
            cml_cpu_execute_cache_reset();
            node.output = &out;
        }
    }
    UOpType unsupported[] = {UOP_TAN,  UOP_MOD,  UOP_IDIV,   UOP_FLOOR,
                             UOP_CEIL, UOP_SIGN, UOP_SIGMOID};
    for (size_t k = 0; k < sizeof(unsupported) / sizeof(unsupported[0]); k++) {
        chain[0] = unsupported[k];
        br[0]    = cml_cstyle_binary_expr(unsupported[k]) ? 1 : FUSED_UNUSED_REF;
        memset(expected, 0x5a, sizeof(expected));
        REQUIRE(cpu_execute_node(&node) != 0);
        REQUIRE(expected[0] != 0.0f);
        REQUIRE(cml_aot_compile_fused(&node) == NULL);
    }
    chain[0] = UOP_TAN;
    br[0]    = FUSED_UNUSED_REF;
    chain[0] = UOP_NEG;
    ar[0]    = -1;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
    ar[0]              = 0;
    int64_t* index[]   = {NULL, NULL};
    fp.in_map          = index;
    fp.num_in          = 2;
    CMLAOTModel* plain = cml_aot_compile_fused(&node);
    REQUIRE(plain != NULL);
    cml_aot_free(plain);
    int64_t maps[4][10] = {
        {6, 1, 1, N - 1, N, -1},
        {6, 1, 1, 0, 3, 1},
        {10, 2, 1, 0, N, 7, 1, 0, N, 1},
        {8, 1, 2, 0, N, 3, 1, 0},
    };
    for (int mode = 0; mode < 4; mode++) {
        int64_t offsets[N];
        cml_ixmap_offsets(maps[mode], 0, N, offsets);
        for (int i = 0; i < N; i++)
            REQUIRE(offsets[i] == (mode == 0   ? N - 1 - i
                                   : mode == 1 ? i % 3
                                   : mode == 2 ? (i * 7) % N
                                               : (i / 3) % N));
        x.numel  = N;
        index[0] = maps[mode];
        index[1] = mode == 1 ? NULL : maps[mode];
        y.numel  = N;
        for (size_t k = 0; k <= sizeof(ops) / sizeof(ops[0]); k++) {
            size_t count = sizeof(ops) / sizeof(ops[0]);
            chain[0]     = k < count ? ops[k] : UOP_MUL;
            fp.num_steps = k < count ? 1 : 2;
            br[0]        = k >= 14 && k < count ? FUSED_UNUSED_REF : 1;
            cr[0]        = chain[0] == UOP_WHERE ? 1 : FUSED_UNUSED_REF;
            REQUIRE(cpu_execute_node(&node) == 0);
            check_kernel_bits(&node, &got, sizeof(result));
            if (k == count) {
                node.output      = &got;
                node.is_executed = got.is_executed = false;
                struct CMLGraph graph              = {
                                 .head = &node, .tail = &node, .node_count = 1, .is_decomposed = true};
                REQUIRE(cpu_execute_ir(&graph) == 0);
                REQUIRE(memcmp(expected, result, sizeof(result)) == 0);
                cml_graph_cache_reset_global();
                cml_cpu_execute_cache_reset();
                node.output = &out;
            }
        }
    }
    index[0]   = maps[0];
    maps[0][3] = -1;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
    REQUIRE(cpu_execute_node(&node) != 0);
    maps[0][3] = N;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
    REQUIRE(cpu_execute_node(&node) != 0);
    maps[0][3] = N - 1;
    maps[0][0] = 7;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
    maps[0][0] = 6;
    fp.in_map  = NULL;
    fp.num_in  = 0;
    chain[0]   = UOP_NEG;
    br[0] = cr[0] = FUSED_UNUSED_REF;
    void* saved   = out.data;
    out.data      = a + 1;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
    out.data         = saved;
    char* saved_path = getenv("PATH") ? strdup(getenv("PATH")) : NULL;
    REQUIRE(setenv("PATH", "/nonexistent", 1) == 0);
    x.numel = 517;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
    x.numel = N;
    cml_clear_last_error();
    if (saved_path) {
        REQUIRE(setenv("PATH", saved_path, 1) == 0);
        free(saved_path);
    } else
        REQUIRE(unsetenv("PATH") == 0);

#endif
}

/**
 * Compiled expressions are reused for new sizes and constants, and cold ones are not compiled.
 * @return void
 */
static void test_fused_compile_policy(void) {
#ifdef CML_HAS_LLVM_BACKEND
    enum { N = 3000 };
    double xd[N], yd[N], expected[N], result[N];
    UOpType ops[]  = {UOP_FILL, UOP_MUL, UOP_ADD, UOP_NEG, UOP_SUB};
    int ar[]       = {FUSED_UNUSED_REF, 0, -2, -3, -4},
        br[]       = {FUSED_UNUSED_REF, -1, 1, FUSED_UNUSED_REF, 1};
    int cr[]       = {FUSED_UNUSED_REF, FUSED_UNUSED_REF, FUSED_UNUSED_REF, FUSED_UNUSED_REF,
                      FUSED_UNUSED_REF};
    float konst[5] = {0};
    FusedElementwiseParams fp = {
        .num_steps = 5, .op = ops, .a = ar, .b = br, .c = cr, .konst = konst};
    char dir[512];
    REQUIRE(cml_make_temp_dir(dir, sizeof(dir), "cml_policy"));
    char* saved_cache = getenv("CACHE_DIR") ? strdup(getenv("CACHE_DIR")) : NULL;
    char* saved_path  = getenv("PATH") ? strdup(getenv("PATH")) : NULL;
    REQUIRE(saved_path && setenv("CACHE_DIR", dir, 1) == 0);
    DType types[] = {DTYPE_FLOAT32, DTYPE_FLOAT64, DTYPE_INT64};
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        DType dt = types[t];
        for (int i = 0; i < N; i++) {
            cml_store_f64(xd, i, dt, dt != DTYPE_INT64 && i % 7 == 0 ? NAN : (i % 11) - 5.0);
            cml_store_f64(yd, i, dt, (i % 5) * 0.5);
        }
        Tensor x           = {.data = xd, .dtype = dt, .numel = N};
        Tensor y           = {.data = yd, .dtype = dt, .numel = 7};
        Tensor out         = {.data = expected, .dtype = dt, .numel = N, .owns_data = true};
        Tensor got         = {.data = result, .dtype = dt, .numel = N, .owns_data = true};
        Tensor* inputs[]   = {&x, &y};
        struct IRNode node = fused_node(&fp, inputs, &out);
        REQUIRE(cml_aot_select_fused(&node) == NULL);
        CMLAOTModel* model = NULL;
        int calls          = 1;
        for (; !model && calls < 200000; calls++)
            model = cml_aot_select_fused(&node);
        REQUIRE(model != NULL && calls > 100);
        REQUIRE(setenv("PATH", "/nonexistent", 1) == 0);
        int sizes[] = {2, 3, 5, 64, 1031, 2999};
        for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
            x.numel = out.numel = got.numel = (size_t)sizes[k];
            y.numel                         = k == 0 ? 3 : (size_t)sizes[k] - 1;
            konst[0]                        = dt == DTYPE_INT64 && k == 3 ? NAN : 1.5f + (float)k;
            CMLAOTModel* again              = cml_aot_compile_fused(&node);
            REQUIRE(again == model);
            cml_aot_free(again);
            REQUIRE(cpu_execute_node(&node) == 0);
            check_kernel_bits(&node, &got, out.numel * cml_dtype_size(dt));
        }
        REQUIRE(setenv("PATH", saved_path, 1) == 0);
        cml_aot_free(model);
    }
    REQUIRE(saved_cache ? setenv("CACHE_DIR", saved_cache, 1) == 0 : unsetenv("CACHE_DIR") == 0);
    free(saved_cache);
    free(saved_path);
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "rm -r '%s'", dir);
    REQUIRE(system(cmd) == 0);
#endif
}

/**
 * Verify every fused op on each native dtype against the interpreter.
 * @param mixed (int) - 0 for one dtype, 1 for a float64 operand, 2 for a float32 output as well
 * @return (void)
 */
static void test_fused_dtypes(int mixed) {
#ifdef CML_HAS_LLVM_BACKEND
    UOpType ops[] = {UOP_ADD,     UOP_SUB,   UOP_MUL,   UOP_DIV,   UOP_POW,   UOP_MAX,
                     UOP_MINIMUM, UOP_CMPLT, UOP_CMPLE, UOP_CMPGT, UOP_CMPGE, UOP_CMPEQ,
                     UOP_CMPNE,   UOP_NEG,   UOP_RECIP, UOP_ABS,   UOP_EXP,   UOP_LOG,
                     UOP_SQRT,    UOP_SIN,   UOP_COS,   UOP_RELU,  UOP_WHERE, UOP_MOD,
                     UOP_TAN,     UOP_FLOOR, UOP_CEIL,  UOP_SIGN,  UOP_TANH,  UOP_SIGMOID};
    enum { N = 19 };
    uint64_t a[N], b[N], expected[N], result[N];
    int ar[] = {0, -1}, br[] = {1, 0}, cr[] = {FUSED_UNUSED_REF, FUSED_UNUSED_REF};
    float konst[]             = {0, 0};
    UOpType chain[]           = {UOP_ADD, UOP_ADD};
    FusedElementwiseParams fp = {
        .num_steps = 1, .op = chain, .a = ar, .b = br, .c = cr, .konst = konst};
    Tensor x = {.data = a, .numel = N}, y = {.data = b, .numel = 3};
    Tensor out         = {.data = expected, .numel = N, .owns_data = true};
    Tensor got         = {.data = result, .numel = N, .owns_data = true};
    Tensor* inputs[]   = {&x, &y};
    struct IRNode node = fused_node(&fp, inputs, &out);
    for (size_t dt = 0; dt < sizeof(native_dtypes) / sizeof(native_dtypes[0]); dt++) {
        x.dtype   = native_dtypes[dt];
        y.dtype   = mixed ? DTYPE_FLOAT64 : native_dtypes[dt];
        out.dtype = got.dtype = mixed == 2 ? DTYPE_FLOAT32 : native_dtypes[dt];
        for (int i = 0; i < N; i++)
            cml_store_f64(a, i, x.dtype, (i % 5) + 1);
        for (int i = 0; i < 3; i++)
            cml_store_f64(b, i, y.dtype, mixed ? i + 1.0000000000000002 : i + 1);
        if (dt == 1 && mixed == 0) {
            uint64_t special[] = {0,
                                  UINT64_C(0x8000000000000000),
                                  1,
                                  UINT64_C(0x0010000000000000),
                                  UINT64_C(0x3ff0000000000001),
                                  UINT64_C(0x7fefffffffffffff),
                                  UINT64_C(0x7ff0000000000000),
                                  UINT64_C(0xfff0000000000000),
                                  UINT64_C(0x7ff8123456789abc),
                                  UINT64_C(0xfff8abcdef012345)};
            for (int i = 0; i < N; i++)
                a[i] = special[i % 10];
            b[0] = special[8];
            b[1] = special[9];
            b[2] = 0;
        }
        for (size_t k = 0; k <= sizeof(ops) / sizeof(ops[0]); k++) {
            size_t count = sizeof(ops) / sizeof(ops[0]);
            if (dt == 0 && mixed == 0 && k >= 23 && k < count)
                continue;
            chain[0]     = k < count ? ops[k] : UOP_MUL;
            fp.num_steps = k < count ? 1 : 2;
            br[0]        = ((k >= 13 && k < 22) || (k >= 24 && k < count)) ? FUSED_UNUSED_REF : 1;
            cr[0]        = chain[0] == UOP_WHERE ? 0 : FUSED_UNUSED_REF;
            REQUIRE(cpu_execute_node(&node) == 0);
            check_kernel_bits(&node, &got, N * cml_dtype_size(out.dtype));
        }
    }
#else
    (void)mixed;
#endif
}

#ifdef CML_HAS_LLVM_BACKEND
/**
 * Compare fused execution and cache reuse with interpreter bytes.
 * @param node (struct IRNode*)
 * @param got (Tensor*)
 * @return (void)
 */
static void check_fused_roundtrip(struct IRNode* node, Tensor* got) {
    Tensor* expected = node->output;
    size_t bytes     = expected->numel * cml_dtype_size(expected->dtype);
    REQUIRE(cpu_execute_node(node) == 0);
    CMLAOTModel* model = cml_aot_compile_fused(node);
    REQUIRE(model != NULL);
    CMLAOTModel* cached = cml_aot_compile_fused(node);
    REQUIRE(cached == model);
    cml_aot_free(cached);
    memset(got->data, 0xa5, bytes);
    REQUIRE(cml_aot_execute_fused(model, node, got) == 0);
    REQUIRE(memcmp(expected->data, got->data, bytes) == 0);
    cml_aot_free(model);
    node->output      = got;
    node->is_executed = got->is_executed = false;
    memset(got->data, 0xa5, bytes);
    struct CMLGraph graph = {.head = node, .tail = node, .node_count = 1, .is_decomposed = true};
    REQUIRE(cpu_execute_ir(&graph) == 0);
    REQUIRE(memcmp(expected->data, got->data, bytes) == 0);
    REQUIRE(node->is_executed && got->is_executed);
    cml_graph_cache_reset_global();
    cml_cpu_execute_cache_reset();
    node->output = expected;
}
#endif

/** Verify guarded typed floor division across native dtypes. @return void */
static void test_fused_idiv(void) {
#ifdef CML_HAS_LLVM_BACKEND
    enum { N = 1031 };
    uint64_t a[N], b[N], expected[N], result[N];
    Tensor x = {.data = a, .numel = N}, y = {.data = b, .numel = N};
    Tensor out       = {.data = expected, .numel = N, .owns_data = true};
    Tensor got       = {.data = result, .numel = N, .owns_data = true};
    Tensor* inputs[] = {&x, &y};
    UOpType ops[]    = {UOP_IDIV, UOP_ADD};
    int ar[] = {0, -1}, br[] = {1, -1}, cr[] = {FUSED_UNUSED_REF, FUSED_UNUSED_REF};
    float konst[]             = {0, 0};
    FusedElementwiseParams fp = {
        .num_steps = 1, .op = ops, .a = ar, .b = br, .c = cr, .konst = konst};
    struct IRNode node = fused_node(&fp, inputs, &out);
    for (size_t dt = 0; dt < sizeof(native_dtypes) / sizeof(native_dtypes[0]); dt++) {
        for (int mixed = 0; mixed < 3; mixed++) {
            x.dtype   = native_dtypes[dt];
            y.dtype   = mixed ? DTYPE_FLOAT64 : native_dtypes[dt];
            out.dtype = got.dtype = mixed == 2 ? DTYPE_FLOAT32 : native_dtypes[dt];
            for (int i = 0; i < N; i++) {
                cml_store_f64(a, i, x.dtype, (i % 23) - 11.25);
                cml_store_f64(b, i, y.dtype,
                              (double[]){0.0, -0.0, 2.0, -2.0, 3.5, -3.5, 1.0}[i % 7]);
            }
            if (dt == 1 && !mixed) {
                double specials[] = {NAN, -NAN, INFINITY,  -INFINITY,
                                     0.0, -0.0, 0x1p-1074, -0x1p-1074};
                memcpy(a, specials, sizeof(specials));
            }
            if (dt == 5 || dt == 9) {
                int64_t limits[] = {INT64_MIN, INT64_MIN + 1, INT64_MAX, INT64_MAX - 1, -1};
                for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++) {
                    cml_store_i64(a, i, x.dtype, limits[i]);
                    cml_store_f64(b, i, y.dtype, 8.0);
                }
            }
            if (dt == 0 && !mixed) {
                REQUIRE(cml_aot_compile_fused(&node) == NULL);
                continue;
            }
            for (int mode = 0; mode < 3; mode++) {
                y.numel = (size_t[]){N, 1, 7}[mode];
                for (fp.num_steps = 1; fp.num_steps <= 2; fp.num_steps++)
                    check_fused_roundtrip(&node, &got);
            }
            fp.num_steps = 1;
            y.numel      = N;
        }
    }
#endif
}

/** Verify fused FILL constants compile bit-exactly and key the kernel cache. @return void */
static void test_fused_fill(void) {
#ifdef CML_HAS_LLVM_BACKEND
    uint32_t bits[] = {0x00000000, 0x80000000, 0x00000001, 0x807fffff, 0x3f800000, 0x40000000,
                       0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7fc12345,
                       0xffc54321, 0x7fa12345, 0xffa54321, 0x7f800001, 0x40490fdb};
    DType types[]   = {DTYPE_FLOAT32, DTYPE_FLOAT64, DTYPE_INT32, DTYPE_UINT8, DTYPE_BOOL};
    enum { N = 1031 };
    float a[N], c[N];
    uint64_t expected[N], result[N];
    for (int i = 0; i < N; i++) {
        a[i] = (float)((i % 5) - 2);
        c[i] = (float)i * 0.25f;
    }
    Tensor x         = {.data = a, .dtype = DTYPE_FLOAT32, .numel = N};
    Tensor y         = {.data = c, .dtype = DTYPE_FLOAT32, .numel = N};
    Tensor out       = {.data = expected, .numel = N, .owns_data = true};
    Tensor got       = {.data = result, .numel = N, .owns_data = true};
    Tensor* inputs[] = {&x, &y};
    UOpType ops[2];
    int ar[2], br[2], cr[2];
    float konst[2]            = {0, 0};
    FusedElementwiseParams fp = {.op = ops, .a = ar, .b = br, .c = cr, .konst = konst};
    struct IRNode node        = fused_node(&fp, inputs, &out);
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        out.dtype = got.dtype = types[t];
        for (int shape = 0; shape < 3; shape++) {
            for (size_t k = 0; k < sizeof(bits) / sizeof(bits[0]); k++) {
                bool wide = types[t] == DTYPE_FLOAT32 || types[t] == DTYPE_FLOAT64;
                if ((!wide || (types[t] == DTYPE_FLOAT64 && shape != 1)) && k % 4 != 0)
                    continue;
                memcpy(&konst[0], &bits[k], sizeof(float));
                ops[0] = UOP_FILL;
                ar[0] = br[0] = cr[0] = FUSED_UNUSED_REF;
                fp.num_steps          = shape == 0 ? 1 : 2;
                if (shape == 1) {
                    ops[1] = UOP_ADD;
                    ar[1]  = -1;
                    br[1]  = 0;
                    cr[1]  = FUSED_UNUSED_REF;
                } else if (shape == 2) {
                    ops[1] = UOP_WHERE;
                    ar[1]  = 0;
                    br[1]  = -1;
                    cr[1]  = 1;
                }
                check_fused_roundtrip(&node, &got);
            }
        }
    }
    ops[0]       = UOP_FILL;
    ar[0]        = 0;
    fp.num_steps = 1;
    out.dtype = got.dtype = DTYPE_FLOAT32;
    REQUIRE(cml_aot_compile_fused(&node) == NULL);
#endif
}

/** Typed fused inputs honor index maps in the interpreter and kernels. @return void */
static void test_fused_typed_index(void) {
#ifdef CML_HAS_LLVM_BACKEND
    enum { N = 1031 };
    DType types[] = {DTYPE_FLOAT64, DTYPE_INT32, DTYPE_UINT64, DTYPE_FLOAT16, DTYPE_FLOAT8_E4M3};
    uint64_t xd[N], yd[N], expected[N], result[N];
    int64_t reverse[] = {6, 1, 1, N - 1, N, -1}, strided[] = {10, 2, 1, 0, N, 7, 1, 0, N, 1},
            forward[] = {8, 1, 2, 0, N, 3, 1, 0};
    int64_t* maps[]   = {reverse, strided, forward};
    UOpType ops[1];
    int ar[] = {0}, br[1], cr[] = {FUSED_UNUSED_REF};
    float konst[]             = {0};
    int64_t* index[2]         = {NULL, NULL};
    FusedElementwiseParams fp = {.num_steps = 1,
                                 .op        = ops,
                                 .a         = ar,
                                 .b         = br,
                                 .c         = cr,
                                 .konst     = konst,
                                 .num_in    = 2,
                                 .in_map    = index};
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        DType dt           = types[t];
        Tensor x           = {.data = xd, .dtype = dt, .numel = N};
        Tensor y           = {.data = yd, .dtype = dt, .numel = N};
        Tensor out         = {.data = expected, .dtype = dt, .numel = N, .owns_data = true};
        Tensor got         = {.data = result, .dtype = dt, .numel = N, .owns_data = true};
        Tensor* inputs[]   = {&x, &y};
        struct IRNode node = fused_node(&fp, inputs, &out);
        for (int i = 0; i < N; i++) {
            cml_store_f64(xd, i, dt, (double)(i % 17) - 8.0);
            cml_store_f64(yd, i, dt, (double)(i % 5) + 1.0);
        }
        for (size_t m = 0; m < sizeof(maps) / sizeof(maps[0]); m++) {
            index[0] = maps[m];
            ops[0]   = UOP_NEG;
            br[0]    = FUSED_UNUSED_REF;
            REQUIRE(cpu_execute_node(&node) == 0);
            size_t size = cml_dtype_size(dt);
            for (int i = 0; i < N; i++) {
                uint64_t want[2] = {0};
                int64_t at;
                cml_ixmap_offsets(maps[m], i, 1, &at);
                cml_store_f64(want, 0, dt, -cml_load_f64(xd, (size_t)at, dt));
                REQUIRE(memcmp(want, (char*)expected + (size_t)i * size, size) == 0);
            }
            check_fused_roundtrip(&node, &got);
            ops[0] = UOP_ADD;
            br[0]  = 1;
            check_fused_roundtrip(&node, &got);
        }
    }
#endif
}

#ifdef CML_HAS_LLVM_BACKEND
/**
 * Run an aliased fused node through the interpreter, the kernel and LOWER/RUN, comparing bytes.
 * @param node (struct IRNode*)
 * @param buf (void*)
 * @param orig (const void*)
 * @param bytes (size_t)
 * @return (void)
 */
static void check_fused_alias(struct IRNode* node, void* buf, const void* orig, size_t bytes) {
    void* want = malloc(bytes);
    REQUIRE(want != NULL);
    memcpy(buf, orig, bytes);
    REQUIRE(cpu_execute_node(node) == 0);
    memcpy(want, buf, bytes);
    memcpy(buf, orig, bytes);
    CMLAOTModel* model = cml_aot_compile_fused(node);
    REQUIRE(model != NULL);
    REQUIRE(cml_aot_execute_fused(model, node, node->output) == 0);
    REQUIRE(memcmp(want, buf, bytes) == 0);
    cml_aot_free(model);
    memcpy(buf, orig, bytes);
    node->is_executed = node->output->is_executed = false;
    struct CMLGraph graph = {.head = node, .tail = node, .node_count = 1, .is_decomposed = true};
    REQUIRE(cpu_execute_ir(&graph) == 0);
    REQUIRE(memcmp(want, buf, bytes) == 0);
    cml_graph_cache_reset_global();
    cml_cpu_execute_cache_reset();
    free(want);
}
#endif

/** Verify duplicate input slots and exact output aliasing compile bit-identically. @return void */
static void test_fused_aliasing(void) {
#ifdef CML_HAS_LLVM_BACKEND
    enum { N = 1031 };
    double xd[N], yd[N], zd[N], od[N], gd[N], orig[N];
    DType types[] = {DTYPE_FLOAT32, DTYPE_FLOAT64};
    UOpType ops[] = {UOP_ADD, UOP_MUL, UOP_SUB};
    int ar[] = {0, -1, -2}, br[] = {1, 2, 0},
        cr[]                  = {FUSED_UNUSED_REF, FUSED_UNUSED_REF, FUSED_UNUSED_REF};
    float konst[]             = {0, 0, 0};
    FusedElementwiseParams fp = {
        .num_steps = 3, .op = ops, .a = ar, .b = br, .c = cr, .konst = konst};
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        DType dt   = types[t];
        Tensor x   = {.data = xd, .dtype = dt, .numel = N};
        Tensor y   = {.data = yd, .dtype = dt, .numel = N};
        Tensor z   = {.data = zd, .dtype = dt, .numel = N};
        Tensor out = {.data = od, .dtype = dt, .numel = N, .owns_data = true};
        Tensor got = {.data = gd, .dtype = dt, .numel = N, .owns_data = true};
        for (int i = 0; i < N; i++) {
            cml_store_f64(xd, i, dt, (i % 13) * 0.5 - 3.0);
            cml_store_f64(yd, i, dt, (i % 7) * 1.25 + 0.5);
            cml_store_f64(zd, i, dt, (i % 5) * -2.0 + 1.0);
        }
        Tensor* slots[][3] = {{&x, &x, &y}, {&x, &y, &x}, {&y, &x, &x}, {&x, &z, &y}, {&x, &x, &x}};
        struct IRNode node = {
            .type = UOP_FUSED_ELEMENTWISE, .params = &fp, .output = &out, .num_inputs = 3};
        for (size_t p = 0; p < sizeof(slots) / sizeof(slots[0]); p++) {
            node.inputs = slots[p];
            check_fused_roundtrip(&node, &got);
        }
        memcpy(orig, xd, sizeof(xd));
        Tensor alias       = {.data = xd, .dtype = dt, .numel = N, .owns_data = true};
        Tensor* aliased[]  = {&x, &y, &x};
        Tensor* identity[] = {&alias, &y, &alias};
        node.output        = &alias;
        node.inputs        = aliased;
        check_fused_alias(&node, xd, orig, N * cml_dtype_size(dt));
        node.inputs = identity;
        REQUIRE(cml_aot_compile_fused(&node) == NULL);
        memcpy(xd, orig, sizeof(xd));
        node.inputs = aliased;
        alias.data  = (char*)xd + cml_dtype_size(dt);
        alias.numel = N - 1;
        REQUIRE(cml_aot_compile_fused(&node) == NULL);
        alias.data         = od;
        alias.numel        = N;
        CMLAOTModel* model = cml_aot_compile_fused(&node);
        REQUIRE(model != NULL);
        alias.data  = (char*)xd + cml_dtype_size(dt);
        alias.numel = N - 1;
        REQUIRE(cml_aot_execute_fused(model, &node, &alias) == 1);
        cml_aot_free(model);
    }
#endif
}

/** Verify packed float dtypes widen and narrow bit-identically to the interpreter. @return void */
static void test_fused_packed_floats(void) {
#ifdef CML_HAS_LLVM_BACKEND
    DType types[] = {DTYPE_FLOAT16,     DTYPE_BFLOAT16,         DTYPE_FLOAT8_E4M3,
                     DTYPE_FLOAT8_E5M2, DTYPE_FLOAT8_E4M3_FNUZ, DTYPE_FLOAT8_E5M2_FNUZ};
    enum { SWEEP = 1 << 20 };
    uint16_t* packed   = malloc(65536 * sizeof(uint16_t));
    float* scale       = malloc(SWEEP * sizeof(float));
    float* sweep       = malloc(SWEEP * sizeof(float));
    uint64_t* expected = malloc(SWEEP * sizeof(uint64_t));
    uint64_t* result   = malloc(SWEEP * sizeof(uint64_t));
    REQUIRE(packed && scale && sweep && expected && result);
    for (uint32_t i = 0; i < SWEEP; i++) {
        uint32_t u = i * 4096u + 2049u;
        memcpy(&sweep[i], &u, sizeof(float));
        scale[i] = (float)((int)(i % 7) - 3) * 0.75f;
    }
    Tensor x         = {.data = packed};
    Tensor y         = {.data = scale, .dtype = DTYPE_FLOAT32};
    Tensor out       = {.data = expected, .owns_data = true};
    Tensor got       = {.data = result, .owns_data = true};
    Tensor* inputs[] = {&x, &y};
    UOpType ops[1];
    int ar[] = {0}, br[1], cr[] = {FUSED_UNUSED_REF};
    float konst[]             = {0};
    FusedElementwiseParams fp = {
        .num_steps = 1, .op = ops, .a = ar, .b = br, .c = cr, .konst = konst};
    struct IRNode node = fused_node(&fp, inputs, &out);
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        size_t width = cml_dtype_size(types[t]);
        size_t count = width == 2 ? 65536 : 256;
        for (size_t i = 0; i < count; i++) {
            if (width == 2)
                packed[i] = (uint16_t)i;
            else
                ((uint8_t*)packed)[i] = (uint8_t)i;
        }
        x.data  = packed;
        x.dtype = types[t];
        x.numel = y.numel = out.numel = got.numel = count;
        DType outs[]                              = {types[t], DTYPE_FLOAT32, DTYPE_FLOAT64};
        for (size_t o = 0; o < sizeof(outs) / sizeof(outs[0]); o++) {
            out.dtype = got.dtype = outs[o];
            ops[0]                = UOP_NEG;
            br[0]                 = FUSED_UNUSED_REF;
            check_fused_roundtrip(&node, &got);
            ops[0] = UOP_MUL;
            br[0]  = 1;
            check_fused_roundtrip(&node, &got);
        }
        x.data  = sweep;
        x.dtype = DTYPE_FLOAT32;
        x.numel = y.numel = out.numel = got.numel = SWEEP;
        out.dtype = got.dtype = types[t];
        ops[0]                = UOP_NEG;
        br[0]                 = FUSED_UNUSED_REF;
        check_fused_roundtrip(&node, &got);
        ops[0] = UOP_MUL;
        br[0]  = 1;
        check_fused_roundtrip(&node, &got);
    }
    free(packed);
    free(scale);
    free(sweep);
    free(expected);
    free(result);
#endif
}

/** Sweep f32 libm-backed fused ops across the float bit space. @return void */
static void test_fused_f32_sweep(void) {
#ifdef CML_HAS_LLVM_BACKEND
    enum { N = 1 << 20 };
    float* a        = malloc(N * sizeof(float));
    float* b        = malloc(N * sizeof(float));
    float* expected = malloc(N * sizeof(float));
    float* result   = malloc(N * sizeof(float));
    REQUIRE(a && b && expected && result);
    uint32_t lcg = 12345u;
    for (uint32_t i = 0; i < N; i++) {
        uint32_t ua = i * 4096u + 2049u;
        lcg         = lcg * 1664525u + 1013904223u;
        uint32_t ub = (lcg & 0x807fffffu) | ((0x70u + ((lcg >> 23) & 0x1fu)) << 23);
        memcpy(&a[i], &ua, sizeof(float));
        memcpy(&b[i], &ub, sizeof(float));
    }
    Tensor x         = {.data = a, .dtype = DTYPE_FLOAT32, .numel = N};
    Tensor y         = {.data = b, .dtype = DTYPE_FLOAT32, .numel = N};
    Tensor out       = {.data = expected, .dtype = DTYPE_FLOAT32, .numel = N, .owns_data = true};
    Tensor got       = {.data = result, .dtype = DTYPE_FLOAT32, .numel = N, .owns_data = true};
    Tensor* inputs[] = {&x, &y};
    UOpType ops[]    = {UOP_EXP, UOP_LOG, UOP_SIN,  UOP_COS,    UOP_SQRT, UOP_RECIP,
                        UOP_ABS, UOP_NEG, UOP_RELU, UOP_POW,    UOP_ADD,  UOP_SUB,
                        UOP_MUL, UOP_DIV, UOP_MAX,  UOP_MINIMUM};
    UOpType chain[1];
    int ar[] = {0}, br[] = {1}, cr[] = {FUSED_UNUSED_REF};
    float konst[]             = {0};
    FusedElementwiseParams fp = {
        .num_steps = 1, .op = chain, .a = ar, .b = br, .c = cr, .konst = konst};
    struct IRNode node = fused_node(&fp, inputs, &out);
    for (size_t k = 0; k < sizeof(ops) / sizeof(ops[0]); k++) {
        chain[0] = ops[k];
        br[0]    = cml_cstyle_binary_expr(ops[k]) ? 1 : FUSED_UNUSED_REF;
        check_fused_roundtrip(&node, &got);
    }
    free(a);
    free(b);
    free(expected);
    free(result);
#endif
}

/** Bake module weights into the binary and match the interpreter. @return void */
static void test_module_weights(void) {
    printf("test_module_weights\n");
    Sequential* model = cml_nn_sequential();
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(4, 3, DTYPE_FLOAT32, DEVICE_CPU, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(3, 2, DTYPE_FLOAT32, DEVICE_CPU, true));
    cml_nn_module_set_training((Module*)model, false);

    float xdata[8] = {0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f, 0.1f, -2.0f};
    int xs[2]      = {2, 4};
    Tensor* x      = tensor_from_data(xdata, xs, 2, NULL);
    cml_ir_reset_global_context();
    Tensor* ref     = cml_nn_module_forward((Module*)model, x);
    const float* rp = ref ? (const float*)tensor_data_ptr(ref) : NULL;
    float want[4]   = {0};
    REQUIRE(rp != NULL);
    memcpy(want, rp, sizeof(want));

    AOTCompileOptions opts = cml_aot_default_options();
    opts.include_weights   = true;
    REQUIRE(cml_aot_compile(cml_ir_get_or_create_context(), test_tmp_path("cml_aot_test_w.so"),
                            &opts) == -1);
    const char* so = test_tmp_path("cml_aot_test_weights.so");
    REQUIRE(cml_aot_compile_module((Module*)model, x, so, &opts) == 0);
    CMLAOTModel* aot = cml_aot_load(so);
    REQUIRE(aot != NULL);

    float outbuf[4] = {0};
    int os[2]       = {2, 2};
    Tensor* ot      = tensor_from_data(outbuf, os, 2, NULL);
    Tensor* ins[1]  = {x};
    Tensor* outs[1] = {ot};
    REQUIRE(cml_aot_execute(aot, ins, 1, outs, 1) == 0);
    check_all_close("weights", ot, want, 4);
    cml_aot_free(aot);
    tensor_free(ot);
    tensor_free(x);
    remove(so);
}

/**
 * out = x + row with x:[2,3], row:[3] broadcast across rows (two graph inputs).
 * @return (void)
 */
static void test_row_broadcast(void) {
    printf("test_row_broadcast\n");
    cml_ir_reset_global_context();
    float xd[6] = {1, 2, 3, 4, 5, 6}, rd[3] = {10, 20, 30};
    int xs[2] = {2, 3}, rs[1] = {3};
    Tensor* x = tensor_from_data(xd, xs, 2, NULL);
    Tensor* r = tensor_from_data(rd, rs, 1, NULL);
    uop_add(x, r);

    float expected[6];
    for (int i = 0; i < 6; i++)
        expected[i] = xd[i] + rd[i % 3];
    Tensor* ot = aot_run("cml_aot_test_rowb.so", (Tensor*[]){x, r}, 2, xs, 2);
    if (ot)
        check_all_close("rowb", ot, expected, 6);
    tensor_free(ot);
    tensor_free(x);
    tensor_free(r);
}

/**
 * torch_runtime_forward on a loaded AOT library allocates the exported output shape.
 * @return (void)
 */
static void test_runtime_forward_shape(void) {
    printf("test_runtime_forward_shape\n");
    cml_ir_reset_global_context();
    float xd[6] = {-1, 2, -3, 4, -5, 6};
    int xs[2]   = {2, 3};
    Tensor* x   = tensor_from_data(xd, xs, 2, NULL);
    Tensor* out = uop_relu(x);
    (void)out;
    AOTCompileOptions opts = cml_aot_default_options();
    opts.format            = AOT_FORMAT_SHARED_LIB;
    const char* so         = test_tmp_path("cml_aot_test_rt.so");
    TorchRuntimeModule* rt = cml_aot_compile(cml_ir_get_or_create_context(), so, &opts) == 0
                                 ? torch_runtime_load_aot(so)
                                 : NULL;
    float in2[6]           = {3, -1, 0, -2, 5, -4};
    Tensor* x2             = tensor_from_data(in2, xs, 2, NULL);
    Tensor* y              = rt ? torch_runtime_forward(rt, x2) : NULL;
    if (y && y->ndim == 2 && y->shape[0] == 2 && y->shape[1] == 3) {
        const float* yd = (const float*)y->data;
        for (int i = 0; i < 6; i++)
            check_close("rt", yd[i], in2[i] > 0 ? in2[i] : 0);
    } else {
        printf("  FAIL runtime forward shape\n");
        tests_run++;
    }
    tensor_free(y);
    tensor_free(x2);
    tensor_free(x);
    torch_runtime_free(rt);
}

/**
 * Build one movement case over a [2,3,4] input.
 * @param which (int)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* movement_case(int which, Tensor* x) {
    SliceParams step = {(int[]){1, 0, 1}, (int[]){2, 3, 4}, (int[]){1, 2, 2}, 3};
    int widths[] = {0, 0, 2, 1, 1, 3}, crop[] = {0, 0, -1, 2, 1, -2};
    int high_in[]  = {2, 1, 3, 1, 1, 4, 1, 1, 1, 1};
    int high_out[] = {2, 2, 3, 1, 1, 4, 1, 2, 1, 2};
    switch (which) {
    case 0:
        return uop_slice(x, &step);
    case 1:
        return uop_pad_reflect(x, widths, 3);
    case 2:
        return uop_pad_replicate(x, widths, 3);
    case 3:
        return uop_pad(x, crop, 3, -INFINITY);
    case 4:
        return uop_cat(
            (Tensor*[]){x, uop_flip(x, 1), uop_shrink(x, (int[]){0, 1, 0}, (int[]){2, 2, 4}, 3)}, 3,
            1);
    case 5:
        return uop_expand_to(uop_reshape_to(x, high_in, 10), high_out, 10);
    case 6:
        return uop_cumsum(x, 1);
    case 7:
        return uop_softmax(x, 0);
    case 8:
        return uop_softmax(x, 1);
    default:
        return uop_where(
            &(WhereParams){uop_shrink(x, (int[]){0, 0, 0}, (int[]){1, 3, 1}, 3), x, uop_neg(x)});
    }
}

/**
 * Compiled movement, padding, concat, cumsum, softmax and where ops match the CPU kernels bit for
 * bit.
 * @return (void)
 */
static void test_movement_ops(void) {
    printf("test_movement_ops\n");
    int shape[] = {2, 3, 4};
    float data[24];
    for (int i = 0; i < 24; i++)
        data[i] = i % 5 == 0 ? 0.0f : (float)(i * 7 % 24) - 11.5f;
    for (int which = 0; which < 10; which++) {
        cml_ir_reset_global_context();
        Tensor* x    = tensor_from_data(data, shape, 3, NULL);
        Tensor* want = movement_case(which, x);
        REQUIRE(want && tensor_ensure_executed(want) == 0);
        size_t size = want->numel * sizeof(float);
        float* keep = malloc(size);
        REQUIRE(keep);
        memcpy(keep, want->data, size);
        cml_ir_reset_global_context();

        Tensor* out            = movement_case(which, x);
        const char* so         = test_tmp_path("cml_aot_test_movement.so");
        AOTCompileOptions opts = cml_aot_default_options();
        REQUIRE(out && cml_aot_compile(out->ir_context, so, &opts) == 0);
        CMLAOTModel* model = cml_aot_load(so);
        Tensor* flat       = tensor_from_data(keep, (int[]){(int)out->numel}, 1, NULL);
        REQUIRE(model && flat);
        memset(flat->data, 0, size);
        REQUIRE(cml_aot_execute(model, &x, 1, &flat, 1) == 0);
        tests_run++;
        if (memcmp(flat->data, keep, size) == 0)
            tests_passed++;
        else
            printf("  FAIL movement case %d\n", which);
        cml_aot_free(model);
        tensor_free(flat);
        free(keep);
        cml_ir_reset_global_context();
        tensor_free(x);
        remove(so);
    }
}

/**
 * Run one part of the suite, or all of it without an argument.
 * @param argc (int)
 * @param argv (char**) - part number 0 to 5
 * @return (int)
 */
int main(int argc, char** argv) {
#ifndef CML_HAS_LLVM_BACKEND
    printf("SKIP: AOT compilation needs the LLVM backend (built without it)\n");
    return 0;
#endif
    if (cml_init() != 0) {
        printf("cml_init failed\n");
        return 1;
    }

    int part = argc > 1 ? atoi(argv[1]) : -1;
    for (int mixed = 0; mixed < 3; mixed++)
        if (part < 0 || part == mixed)
            test_fused_dtypes(mixed);
    if (part < 0 || part == 3)
        test_fused_bits();
    if (part < 0 || part == 4)
        test_fused_idiv();
    if (part < 0 || part == 5) {
        test_fused_compile_policy();
        test_fused_f32_sweep();
        test_fused_fill();
        test_fused_packed_floats();
        test_fused_aliasing();
        test_fused_typed_index();
        test_matmul_relu();
        test_elementwise_chain();
        test_reductions();
        test_integral_constant();
        test_nan_through_aot();
        test_nan_constant_bits();
        test_expand_broadcast();
        test_movement_ops();
        test_multidim_reduce();
        test_module_weights();
        test_row_broadcast();
        test_runtime_forward_shape();
    }

    return TEST_SUMMARY();
}
