/**
 * PTX module cache and the CUDA IR execution path without a GPU: a stub driver records every
 * driver call and runs launched kernels in the PTX interpreter.
 */
#include "cml.h"
#include "ops/ir/ir.h"
#include "ops/ir/context.h"
#include "ops/ir/kernel_ir.h"
#include "ops/ir/gpu/cuda_backend.h"
#include "ops/ir/gpu/ptx_codegen.h"
#include "ops/ir/gpu/ptx_module_cache.h"
#include "alloc/cml_allocator.h"
#include "ptx_interp.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int checks = 0, failures = 0;

/**
 * Record one named check.
 * @param name (const char*)
 * @param ok (bool)
 * @return (void)
 */
static void check(const char* name, bool ok) {
    checks++;
    if (!ok)
        failures++;
    printf("  %-62s %s\n", name, ok ? "[PASS]" : "[FAIL]");
}

static int g_stub_compiles, g_stub_releases;

/**
 * Stub compile hook: a fresh token per compile, NULL for PTX containing "bad".
 * @param ctx (void*)
 * @param ptx (const char*)
 * @param kernel_name (const char*)
 * @return (void*)
 */
static void* stub_compile(void* ctx, const char* ptx, const char* kernel_name) {
    (void)ctx;
    (void)kernel_name;
    if (strstr(ptx, "bad"))
        return NULL;
    g_stub_compiles++;
    return cml_malloc(1);
}

/**
 * Stub release hook: counts and frees the token.
 * @param ctx (void*)
 * @param kernel (void*)
 * @return (void)
 */
static void stub_release(void* ctx, void* kernel) {
    (void)ctx;
    g_stub_releases++;
    cml_free(kernel);
}

/**
 * Cache layer alone: hits for identical keys, separate compiles for every key difference,
 * LRU eviction at the cap and full release on clear.
 * @return (void)
 */
static void test_cache_layer(void) {
    printf("Cache layer (stub compiler):\n");
    CMLPTXCodegen* cg = cml_ptx_codegen_create(75, NULL);
    char* neg_a       = cml_ptx_gen_unary(cg, UOP_NEG, "cml_neg_f32_a1");
    char* exp_a       = cml_ptx_gen_unary(cg, UOP_EXP, "cml_exp_f32_a1");
    char* neg_b       = cml_ptx_gen_unary(cg, UOP_NEG, "cml_neg_f32_a1");
    check("canonical name gives byte-identical PTX across generations",
          neg_a && neg_b && strcmp(neg_a, neg_b) == 0);

    char* neg_f64 = cml_strdup(neg_a);
    for (char* p = neg_f64; (p = strstr(p, ".f32")) != NULL; p += 4)
        memcpy(p, ".f64", 4);

    CMLPTXModuleCache c;
    g_stub_compiles = g_stub_releases = 0;
    cml_ptx_cache_init(&c, stub_compile, stub_release, NULL, 0);
    void* k1 = cml_ptx_cache_get(&c, 0, neg_a, "cml_neg_f32_a1");
    void* k2 = cml_ptx_cache_get(&c, 0, neg_b, "cml_neg_f32_a1");
    check("same PTX twice compiles once and returns the same kernel",
          k1 && k1 == k2 && g_stub_compiles == 1 && c.hits == 1);
    void* k3 = cml_ptx_cache_get(&c, 0, exp_a, "cml_exp_f32_a1");
    check("different op compiles separately", k3 && k3 != k1 && g_stub_compiles == 2);
    void* k4 = cml_ptx_cache_get(&c, 0, neg_f64, "cml_neg_f32_a1");
    check("different dtype compiles separately", k4 && k4 != k1 && g_stub_compiles == 3);
    void* k5 = cml_ptx_cache_get(&c, 1, neg_a, "cml_neg_f32_a1");
    check("different device compiles separately", k5 && k5 != k1 && g_stub_compiles == 4);
    check("compile failure is returned and not cached", !cml_ptx_cache_get(&c, 0, "bad", "k") &&
                                                            !cml_ptx_cache_get(&c, 0, "bad", "k") &&
                                                            c.count == 4);
    cml_ptx_cache_clear(&c);
    check("clear releases every compiled kernel", g_stub_releases == 4 && c.count == 0);

    g_stub_compiles = g_stub_releases = 0;
    cml_ptx_cache_init(&c, stub_compile, stub_release, NULL, 2);
    cml_ptx_cache_get(&c, 0, neg_a, "cml_neg_f32_a1");
    cml_ptx_cache_get(&c, 0, exp_a, "cml_exp_f32_a1");
    cml_ptx_cache_get(&c, 0, neg_a, "cml_neg_f32_a1");
    cml_ptx_cache_get(&c, 0, neg_f64, "cml_neg_f32_a1");
    bool evicted_lru = g_stub_releases == 1 && c.count == 2;
    cml_ptx_cache_get(&c, 0, neg_a, "cml_neg_f32_a1");
    bool kept_recent = g_stub_compiles == 3;
    cml_ptx_cache_get(&c, 0, exp_a, "cml_exp_f32_a1");
    check("cap evicts the least recently used kernel",
          evicted_lru && kept_recent && g_stub_compiles == 4);
    cml_ptx_cache_clear(&c);
    check("every compile is released exactly once", g_stub_releases == g_stub_compiles);

    cml_free(neg_a);
    cml_free(neg_b);
    cml_free(exp_a);
    cml_free(neg_f64);
    cml_ptx_codegen_destroy(cg);
}

#define STREAM ((CUstream)(uintptr_t)0x5157)
#define MAX_ALLOCS 64

typedef struct {
    float* ptr;
    size_t numel;
} DevAlloc;

static struct {
    DevAlloc allocs[MAX_ALLOCS];
    char log[512];
    int log_len;
    int module_loads, module_unloads, launches_off_stream, launch_failures;
    char last_entry[64];
} g_drv;

/**
 * Append one event letter to the driver call log.
 * @param c (char)
 * @return (void)
 */
static void drv_log(char c) {
    if (g_drv.log_len + 1 < (int)sizeof(g_drv.log))
        g_drv.log[g_drv.log_len++] = c;
    g_drv.log[g_drv.log_len] = '\0';
}

/**
 * Element count of a stub device allocation, 0 when unknown.
 * @param p (CUdeviceptr)
 * @return (size_t)
 */
static size_t dev_numel(CUdeviceptr p) {
    for (int i = 0; i < MAX_ALLOCS; i++)
        if (g_drv.allocs[i].ptr && (void*)g_drv.allocs[i].ptr == p)
            return g_drv.allocs[i].numel;
    return 0;
}

/**
 * Stub cuModuleLoadData: the module is a private copy of the PTX text.
 * @param module (CUmodule*)
 * @param image (const void*)
 * @return (CUresult)
 */
static CUresult s_load(CUmodule* module, const void* image) {
    g_drv.module_loads++;
    *module = cml_strdup((const char*)image);
    return *module ? 0 : 1;
}

/**
 * Stub cuModuleUnload.
 * @param m (CUmodule)
 * @return (CUresult)
 */
static CUresult s_unload(CUmodule m) {
    g_drv.module_unloads++;
    cml_free(m);
    return 0;
}

/**
 * Stub cuModuleGetFunction: succeeds only when the module defines that entry; the function
 * handle is the module text.
 * @param f (CUfunction*)
 * @param m (CUmodule)
 * @param name (const char*)
 * @return (CUresult)
 */
static CUresult s_getfn(CUfunction* f, CUmodule m, const char* name) {
    char want[160];
    snprintf(want, sizeof(want), ".visible .entry %s(", name);
    if (!strstr((const char*)m, want))
        return 500;
    *f = m;
    return 0;
}

/**
 * Stub cuLaunchKernel: binds the kernel parameters at launch time (as the driver copies them)
 * and runs the grid in the PTX interpreter on the stub device buffers.
 * @return (CUresult)
 */
static CUresult s_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                         unsigned by, unsigned bz, unsigned shmem, CUstream s, void** params,
                         void** extra) {
    (void)shmem;
    (void)extra;
    drv_log('L');
    if (s != STREAM)
        g_drv.launches_off_stream++;
    const char* ptx   = (const char*)f;
    const char* entry = strstr(ptx, ".visible .entry ");
    const char* open  = entry ? strchr(entry, '(') : NULL;
    const char* close = open ? strchr(open, ')') : NULL;
    if (!close || gz != 1 || bz != 1) {
        g_drv.launch_failures++;
        return 1;
    }
    size_t nlen = (size_t)(open - entry) - strlen(".visible .entry ");
    snprintf(g_drv.last_entry, sizeof(g_drv.last_entry), "%.*s", (int)nlen,
             entry + strlen(".visible .entry "));

    char list[512];
    size_t len = (size_t)(close - open - 1);
    if (len >= sizeof(list)) {
        g_drv.launch_failures++;
        return 1;
    }
    memcpy(list, open + 1, len);
    list[len] = '\0';

    PtxiState* st = (PtxiState*)calloc(1, sizeof(PtxiState));
    uint32_t scalars[PTXI_MAX_PARAMS];
    int ns = 0, i = 0;
    for (char* tok = strtok(list, ","); tok && i < PTXI_MAX_PARAMS; tok = strtok(NULL, ","), i++) {
        if (strstr(tok, ".u64")) {
            CUdeviceptr d = *(CUdeviceptr*)params[i];
            ptxi_add_buffer(st, "buf", (float*)d, dev_numel(d));
        } else {
            scalars[ns++] = *(uint32_t*)params[i];
        }
    }
    st->scalars          = scalars;
    const uint32_t g2[2] = {gx, gy}, b2[2] = {bx, by};
    bool ok = ptxi_run_grid(st, ptx, 0, g2, b2);
    if (!ok) {
        printf("    interpreter: %s\n", st->err);
        g_drv.launch_failures++;
    }
    free(st);
    return ok ? 0 : 1;
}

/**
 * Stub cuMemAlloc backed by host memory.
 * @param d (CUdeviceptr*)
 * @param bytes (size_t)
 * @return (CUresult)
 */
static CUresult s_alloc(CUdeviceptr* d, size_t bytes) {
    for (int i = 0; i < MAX_ALLOCS; i++) {
        if (!g_drv.allocs[i].ptr) {
            g_drv.allocs[i].ptr   = (float*)calloc(1, bytes);
            g_drv.allocs[i].numel = bytes / sizeof(float);
            *d                    = g_drv.allocs[i].ptr;
            return g_drv.allocs[i].ptr ? 0 : 2;
        }
    }
    return 2;
}

/**
 * Stub cuMemFree.
 * @param d (CUdeviceptr)
 * @return (CUresult)
 */
static CUresult s_free(CUdeviceptr d) {
    for (int i = 0; i < MAX_ALLOCS; i++) {
        if (g_drv.allocs[i].ptr && (void*)g_drv.allocs[i].ptr == d) {
            free(g_drv.allocs[i].ptr);
            g_drv.allocs[i].ptr = NULL;
            return 0;
        }
    }
    return 1;
}

/**
 * Stub cuMemcpyHtoD.
 * @return (CUresult)
 */
static CUresult s_h2d(CUdeviceptr dst, const void* src, size_t n) {
    drv_log('H');
    memcpy(dst, src, n);
    return 0;
}

/**
 * Stub cuMemcpyDtoH.
 * @return (CUresult)
 */
static CUresult s_d2h(void* dst, CUdeviceptr src, size_t n) {
    drv_log('D');
    memcpy(dst, src, n);
    return 0;
}

/**
 * Stub cuStreamSynchronize; a sync of any other stream is logged as '?'.
 * @param s (CUstream)
 * @return (CUresult)
 */
static CUresult s_stream_sync(CUstream s) {
    drv_log(s == STREAM ? 'S' : '?');
    return 0;
}

/**
 * Stub cuCtxSynchronize.
 * @return (CUresult)
 */
static CUresult s_ctx_sync(void) {
    drv_log('X');
    return 0;
}

/**
 * Stub cuStreamDestroy / cuCtxDestroy.
 * @param h (void*)
 * @return (CUresult)
 */
static CUresult s_destroy(void* h) {
    (void)h;
    return 0;
}

/**
 * A CUDA backend whose driver entry points are the stubs above.
 * @return (CMLCUDABackend*)
 */
static CMLCUDABackend* stub_backend(void) {
    memset(&g_drv, 0, sizeof(g_drv));
    CMLCUDABackend* b = cml_cuda_backend_create();
    if (!b)
        return NULL;
    b->cuModuleLoadData    = s_load;
    b->cuModuleUnload      = s_unload;
    b->cuModuleGetFunction = s_getfn;
    b->cuLaunchKernel      = s_launch;
    b->cuMemAlloc          = s_alloc;
    b->cuMemFree           = s_free;
    b->cuMemcpyHtoD        = s_h2d;
    b->cuMemcpyDtoH        = s_d2h;
    b->cuStreamSynchronize = s_stream_sync;
    b->cuCtxSynchronize    = s_ctx_sync;
    b->cuStreamDestroy     = s_destroy;
    b->cuCtxDestroy        = s_destroy;
    b->stream              = STREAM;
    b->initialized         = true;
    return b;
}

/**
 * True when every element of t is within tolerance of want.
 * @param t (Tensor*)
 * @param want (const float*)
 * @param n (int)
 * @return (bool)
 */
static bool same_values(Tensor* t, const float* want, int n) {
    if (!t || !t->data)
        return false;
    const float* got = (const float*)t->data;
    for (int i = 0; i < n; i++)
        if (!(fabsf(got[i] - want[i]) <= 1e-5f * fmaxf(1.0f, fabsf(want[i]))))
            return false;
    return true;
}

#define EN 37

/**
 * Build and run out = neg(neg(a + b) + b) through the CUDA PTX path; true when the GPU path
 * produced the right values.
 * @param cg (CMLPTXCodegen*)
 * @param scale (float)
 * @return (bool)
 */
static bool run_chain(CMLPTXCodegen* cg, float scale) {
    cml_reset_ir_context();
    float a[EN], b[EN], want[EN];
    for (int i = 0; i < EN; i++) {
        a[i]    = scale * ((float)i - 18.0f) * 0.25f;
        b[i]    = 1.5f - (float)(i % 5) * 0.5f;
        want[i] = -(-(a[i] + b[i]) + b[i]);
    }
    Tensor* ta  = cml_tensor_1d(a, EN);
    Tensor* tb  = cml_tensor_1d(b, EN);
    Tensor* out = uop_neg(uop_add(uop_neg(uop_add(ta, tb)), tb));
    bool ok     = out && cml_ptx_execute_graph(cg, cml_ir_get_or_create_context()) == 0 &&
              same_values(out, want, EN);
    tensor_free(ta);
    tensor_free(tb);
    cml_reset_ir_context();
    return ok;
}

/**
 * The CUDA IR path compiles each distinct op once across nodes and runs, under canonical entry
 * names, and unloads every module at backend teardown.
 * @return (void)
 */
static void test_cuda_path_compiles_once(void) {
    printf("CUDA IR path (stub driver, PTX interpreter as the device):\n");
    CMLCUDABackend* b = stub_backend();
    CMLPTXCodegen* cg = cml_ptx_codegen_create(75, b);

    bool run1 = run_chain(cg, 1.0f);
    check("run 1: neg(neg(a+b)+b) correct on the GPU path", run1 && g_drv.launch_failures == 0);
    check("run 1: 4 nodes, 2 distinct ops -> 2 module loads", g_drv.module_loads == 2);
    bool run2 = run_chain(cg, -3.0f);
    check("run 2: same ops, new data -> still 2 module loads",
          run2 && g_drv.module_loads == 2 && b->kernel_cache.hits == 6);
    check("entry names are canonical (op + dtype + arity)",
          strcmp(g_drv.last_entry, "cml_neg_f32_a1") == 0);

    cml_reset_ir_context();
    float x[EN], y[EN], want[EN];
    for (int i = 0; i < EN; i++) {
        x[i]    = (float)i * 0.5f - 4.0f;
        y[i]    = 2.0f - (float)i * 0.125f;
        want[i] = x[i] * y[i];
    }
    Tensor* tx = cml_tensor_1d(x, EN);
    Tensor* ty = cml_tensor_1d(y, EN);
    Tensor* m  = uop_mul(tx, ty);
    bool ok    = m && cml_ptx_execute_graph(cg, cml_ir_get_or_create_context()) == 0 &&
              same_values(m, want, EN);
    check("new op (mul) compiles once more", ok && g_drv.module_loads == 3);
    tensor_free(tx);
    tensor_free(ty);
    cml_reset_ir_context();

    cml_ptx_codegen_destroy(cg);
    cml_cuda_backend_free(b);
    check("backend teardown unloads every cached module",
          g_drv.module_unloads == g_drv.module_loads);
}

/**
 * A multi-pass whole-tensor sum: every pass is launched on the backend stream with no sync or
 * host read between passes, then one sync precedes the single device-to-host copy.
 * @return (void)
 */
static void test_reduction_call_order(void) {
    printf("CUDA reduction launch/sync order:\n");
    CMLCUDABackend* b = stub_backend();
    CMLPTXCodegen* cg = cml_ptx_codegen_create(75, b);

    enum { RN = 5000 };
    float* x    = (float*)malloc(RN * sizeof(float));
    double want = 0.0;
    for (int i = 0; i < RN; i++) {
        x[i] = (float)((i * 37) % 101) * 0.01f - 0.5f;
        want += x[i];
    }
    int passes = 0;
    for (uint32_t left = RN; left > 1;
         left          = (left + CML_KIR_REDUCE_FOLD - 1) / CML_KIR_REDUCE_FOLD)
        passes++;
    char expect[64] = "H";
    for (int i = 0; i < passes; i++)
        strcat(expect, "L");
    strcat(expect, "SD");

    cml_reset_ir_context();
    Tensor* tx = cml_tensor_1d(x, RN);
    Tensor* s  = uop_sum(tx, NULL);
    bool ran = s && s->numel == 1 && cml_ptx_execute_graph(cg, cml_ir_get_or_create_context()) == 0;
    float got = ran && s->data ? *(const float*)s->data : NAN;
    printf("    passes=%d log=%s sum=%.6f want=%.6f\n", passes, g_drv.log, (double)got, want);
    check("multi-pass sum matches the host sum",
          ran && g_drv.launch_failures == 0 && fabs((double)got - want) <= 1e-3);
    check("call order is H, one launch per pass, one sync, then D2H",
          passes >= 3 && strcmp(g_drv.log, expect) == 0);
    check("every pass is launched on the backend stream", g_drv.launches_off_stream == 0);
    tensor_free(tx);
    cml_reset_ir_context();
    free(x);
    cml_ptx_codegen_destroy(cg);
    cml_cuda_backend_free(b);
}

int main(void) {
    cml_init();
    test_cache_layer();
    test_cuda_path_compiles_once();
    test_reduction_call_order();
    printf("\n%d checks, %d failures\n", checks, failures);
    cml_cleanup();
    return failures ? 1 : 0;
}
