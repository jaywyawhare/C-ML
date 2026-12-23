#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml.h"
#include "ops/ir/aot.h"
#include "ops/ir/context.h"
#include "ops/ir/internal.h"
#include "ops/ir/tiny_jit.h"
#include "ops/uops.h"
#include "test_harness.h"

#define N_NODES 14
#define N_KINDS 20

typedef struct {
    float leaf[3][16];
    int kind[N_NODES], a[N_NODES], b[N_NODES], arg[N_NODES];
} Program;

static unsigned g_seed = 1;

/** @brief Next pseudo-random integer in [0, n). */
static int draw(int n) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (int)((g_seed >> 12) % (unsigned)n);
}

/**
 * Apply one random op; every operand and result is a 4x4 float matrix.
 * @param kind (int)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param arg (int)
 * @return (Tensor*)
 */
static Tensor* apply(int kind, Tensor* a, Tensor* b, int arg) {
    int sq[] = {4, 4}, flat[] = {2, 8}, one = 1, dim = arg & 1;
    float k         = 0.25f * (float)(arg % 7) - 0.5f;
    PermuteParams t = {(int[]){1, 0}, 2};
    switch (kind) {
    case 0:
        return uop_add(a, b);
    case 1:
        return uop_sub(a, b);
    case 2:
        return uop_mul(uop_tanh(a), b);
    case 3:
        return uop_matmul(a, uop_tanh(b));
    case 4:
        return uop_permute(a, &t);
    case 5:
        return uop_relu(a);
    case 6:
        return uop_mul(a, uop_const(&k, sizeof(k), &one, 1, DTYPE_FLOAT32, DEVICE_CPU));
    case 7:
        return uop_add(uop_fill(&one, 1, k), a);
    case 8:
        return uop_sub(a, uop_mean_dim(b, dim, true));
    case 9:
        return uop_add(b, uop_sum_dim(uop_tanh(a), dim, true));
    case 10:
        return uop_sub(uop_max_reduce_dim(a, dim, true), b);
    case 11:
        return uop_shrink(uop_pad(a, (int[]){1, 0, 0, 2}, 2, k), (int[]){0, dim},
                          (int[]){4, 4 + dim}, 2);
    case 12:
        return uop_flip(a, dim);
    case 13: {
        Tensor* r = uop_reshape_to(a, flat, 2);
        return uop_reshape_to(uop_flip(r, dim), sq, 2);
    }
    case 14:
        return uop_where(&(WhereParams){uop_cmplt(a, b), b, a});
    case 15:
        return uop_expand_to(uop_shrink(a, (int[]){arg % 4, 0}, (int[]){arg % 4 + 1, 4}, 2), sq, 2);
    case 16:
        return uop_matmul(uop_permute(uop_tanh(a), &t), b);
    case 17:
        return uop_softmax(a, dim);
    case 18:
        return uop_cumsum(uop_tanh(a), dim);
    default:
        return uop_cat((Tensor*[]){uop_shrink(a, (int[]){0, 0}, (int[]){4, 2}, 2),
                                   uop_shrink(b, (int[]){0, 1}, (int[]){4, 3}, 2)},
                       2, 1);
    }
}

/**
 * Run a program, realizing after every op when @p stepwise, and collect the last value plus the
 * gradient of its weighted sum with respect to every leaf when @p grads is given.
 * @param p (const Program*)
 * @param stepwise (bool)
 * @param out (float*) 16 values
 * @param grads (float*) 48 values, or NULL
 * @return (int) 0 on success
 */
static int run(const Program* p, bool stepwise, float* out, float* grads) {
    Tensor* v[3 + N_NODES];
    int sq[] = {4, 4}, rc = 0;
    for (int i = 0; i < 3; i++) {
        v[i]                = tensor_from_data(p->leaf[i], sq, 2, NULL);
        v[i]->requires_grad = grads != NULL;
    }
    for (int i = 0; i < N_NODES && rc == 0; i++) {
        v[3 + i] = apply(p->kind[i], v[p->a[i]], v[p->b[i]], p->arg[i]);
        if (!v[3 + i] || (stepwise && tensor_ensure_executed(v[3 + i]) != 0))
            rc = -1;
    }
    if (rc == 0 && grads) {
        float w[16];
        for (int i = 0; i < 16; i++)
            w[i] = 0.5f + 0.1f * (float)(i * 7 % 16);
        tensor_pin(v[2 + N_NODES]);
        Tensor* wt = uop_const(w, sizeof(w), sq, 2, DTYPE_FLOAT32, DEVICE_CPU);
        Tensor* l  = uop_sum(uop_mul(v[2 + N_NODES], wt), &(ReduceParams){0});
        cml_backward(l, NULL, false, false);
        for (int i = 0; i < 48; i++)
            grads[i] = v[i / 16]->grad ? tensor_get_float(v[i / 16]->grad, (size_t)(i % 16)) : 0.0f;
    }
    for (int i = 0; rc == 0 && i < 16; i++)
        out[i] = tensor_get_float(v[2 + N_NODES], (size_t)i);
    cml_reset_ir_context();
    for (int i = 0; i < 3; i++)
        tensor_free(v[i]);
    return rc;
}

/** @brief Largest relative difference between two arrays. */
static float gap(const float* a, const float* b, int n) {
    float worst = 0.0f, scale = 1.0f;
    for (int i = 0; i < n; i++)
        scale = fmaxf(scale, fabsf(b[i]));
    for (int i = 0; i < n; i++)
        worst = isfinite(a[i]) && isfinite(b[i]) ? fmaxf(worst, fabsf(a[i] - b[i])) : INFINITY;
    return worst / scale;
}

/**
 * Random program over three random leaves, mostly chaining each op onto the previous one.
 * @param seed (unsigned)
 * @return (Program)
 */
static Program random_program(unsigned seed) {
    Program p;
    g_seed = seed;
    for (int i = 0; i < 48; i++)
        p.leaf[i / 16][i % 16] = (float)(draw(4001) - 2000) / 1000.0f;
    for (int i = 0; i < N_NODES; i++) {
        p.kind[i] = draw(N_KINDS);
        p.a[i]    = i > 0 && draw(3) ? 2 + i : draw(3 + i);
        p.b[i]    = draw(3 + i);
        p.arg[i]  = draw(64);
    }
    return p;
}

/**
 * Whole-graph execution of random programs matches realizing every op as it is built, with and
 * without a backward pass.
 * @return (int)
 */
static int test_graph_fuzz(void) {
    int bad = 0, trials = getenv("CML_FUZZ_TRIALS") ? atoi(getenv("CML_FUZZ_TRIALS")) : 300;
    for (int trial = 0; trial < trials; trial++) {
        Program p = random_program((unsigned)trial * 7919u + 17u);
        float lazy[16], step[16], with_grad[16], g_lazy[48], g_step[48];
        bool ok = run(&p, false, lazy, NULL) == 0 && run(&p, true, step, NULL) == 0 &&
                  run(&p, false, with_grad, g_lazy) == 0 && run(&p, true, step, g_step) == 0 &&
                  gap(lazy, step, 16) < 1e-4f && gap(with_grad, step, 16) < 1e-4f &&
                  gap(g_lazy, g_step, 48) < 1e-3f;
        if (!ok && bad++ < 5) {
            printf("\n  trial %d: forward %g, with grad %g, gradient %g; ops", trial,
                   gap(lazy, step, 16), gap(with_grad, step, 16), gap(g_lazy, g_step, 48));
            for (int i = 0; i < N_NODES; i++)
                printf(" %d(%d,%d,%d)", p.kind[i], p.a[i], p.b[i], p.arg[i]);
        }
    }
    if (bad)
        printf("\n  %d programs differ\n", bad);
    return bad == 0;
}

/**
 * Run a program through a TinyJit and collect its last value.
 * @param jit (CMLTinyJit*)
 * @param p (const Program*)
 * @param out (float*) 16 values
 * @return (int) 0 on success
 */
static int run_jit(CMLTinyJit* jit, const Program* p, float* out) {
    Tensor* v[3 + N_NODES];
    int sq[] = {4, 4}, rc = 0;
    for (int i = 0; i < 3; i++)
        v[i] = tensor_from_data(p->leaf[i], sq, 2, NULL);
    for (int i = 0; i < N_NODES && rc == 0; i++)
        rc = (v[3 + i] = apply(p->kind[i], v[p->a[i]], v[p->b[i]], p->arg[i])) ? 0 : -1;
    if (rc == 0) {
        tensor_pin(v[2 + N_NODES]);
        rc = v[2 + N_NODES]->ir_context && !v[2 + N_NODES]->is_executed
                 ? cml_tinyjit_execute(jit, v[2 + N_NODES]->ir_context)
                 : 0;
    }
    for (int i = 0; rc == 0 && i < 16; i++)
        out[i] = tensor_get_float(v[2 + N_NODES], (size_t)i);
    cml_reset_ir_context();
    for (int i = 0; i < 3; i++)
        tensor_free(v[i]);
    return rc;
}

/**
 * Repeating one program with new inputs, plainly and through a TinyJit, takes cached plans and
 * compiled kernels but still matches op-by-op execution.
 * @return (int)
 */
static int test_repeated_graph_fuzz(void) {
    int bad = 0, trials = getenv("CML_FUZZ_TRIALS") ? atoi(getenv("CML_FUZZ_TRIALS")) : 60;
    for (int trial = 0; trial < trials; trial++) {
        Program p       = random_program((unsigned)trial * 104729u + 5u);
        CMLTinyJit* jit = cml_tinyjit_create();
        for (int rep = 0; rep < 4; rep++) {
            float lazy[16], step[16], jitted[16];
            for (int i = 0; i < 48; i++)
                p.leaf[i / 16][i % 16] = (float)(draw(4001) - 2000) / 1000.0f;
            int rc =
                run(&p, true, step, NULL) | run(&p, false, lazy, NULL) | run_jit(jit, &p, jitted);
            if ((rc || gap(lazy, step, 16) > 1e-4f || gap(jitted, step, 16) > 1e-4f) && bad++ < 5) {
                printf("\n  trial %d rep %d: rc %d, lazy %g, jit %g; ops", trial, rep, rc,
                       (double)gap(lazy, step, 16), (double)gap(jitted, step, 16));
                for (int i = 0; i < N_NODES; i++)
                    printf(" %d(%d,%d,%d)", p.kind[i], p.a[i], p.b[i], p.arg[i]);
            }
        }
        size_t invalid = 0;
        cml_tinyjit_stats(jit, NULL, NULL, &invalid);
        if (invalid && bad++ < 5)
            printf("\n  trial %d: %zu verified replays failed", trial, invalid);
        cml_tinyjit_free(jit);
    }
    if (bad)
        printf("\n  %d runs differ\n", bad);
    return bad == 0;
}

#ifdef CML_HAS_LLVM_BACKEND
/**
 * Build the part of a program its last value depends on, without running it.
 * @param p (const Program*)
 * @param v (Tensor**) receives the leaves and nodes; unused nodes are NULL
 * @return (Tensor*) the last value
 */
static Tensor* build_live(const Program* p, Tensor** v) {
    bool live[3 + N_NODES] = {0};
    int sq[]               = {4, 4};
    live[2 + N_NODES]      = true;
    for (int i = N_NODES - 1; i >= 0; i--)
        if (live[3 + i])
            live[p->a[i]] = live[p->b[i]] = true;
    for (int i = 0; i < 3; i++)
        v[i] = tensor_from_data(p->leaf[i], sq, 2, NULL);
    for (int i = 0; i < N_NODES; i++)
        v[3 + i] = live[3 + i] ? apply(p->kind[i], v[p->a[i]], v[p->b[i]], p->arg[i]) : NULL;
    return v[2 + N_NODES];
}

/**
 * Leaves in the order the graph first reads them, which is the order of a compiled model's inputs.
 * @param ir (CMLGraph_t)
 * @param v (Tensor**) the three leaves
 * @param used (Tensor**) receives the leaves read
 * @return (int) number read
 */
static int leaves_read(CMLGraph_t ir, Tensor** v, Tensor** used) {
    int count = 0;
    for (struct IRNode* n = ir->head; n; n = n->next)
        for (int k = 0; k < n->num_inputs; k++)
            for (int l = 0; l < 3; l++) {
                bool take = n->inputs[k] == v[l];
                for (int q = 0; q < count; q++)
                    take = take && used[q] != v[l];
                if (take)
                    used[count++] = v[l];
            }
    return count;
}

/**
 * A program compiled ahead of time to a shared library matches op-by-op execution, and refuses to
 * run with an input missing.
 * @return (int)
 */
static int test_compiled_graph_fuzz(void) {
    int bad = 0, trials = getenv("CML_FUZZ_TRIALS") ? atoi(getenv("CML_FUZZ_TRIALS")) : 25;
    AOTCompileOptions options = cml_aot_default_options();
    const char* so            = test_tmp_path("cml_graph_fuzz.so");
    for (int trial = 0; trial < trials; trial++) {
        Program p = random_program((unsigned)trial * 7919u + 17u);
        float step[16], zero[16] = {0};
        int sq[] = {4, 4};
        Tensor *v[3 + N_NODES], *used[3];
        int rc       = run(&p, true, step, NULL);
        Tensor* last = build_live(&p, v);
        int n        = last ? leaves_read(last->ir_context, v, used) : 0;
        Tensor* out  = tensor_from_data(zero, sq, 2, NULL);
        CMLAOTModel* model =
            last && cml_aot_compile(last->ir_context, so, &options) == 0 ? cml_aot_load(so) : NULL;
        bool ok = rc == 0 && model && model->num_inputs == n &&
                  cml_aot_execute(model, used, n, &out, 1) == 0 &&
                  gap((const float*)out->data, step, 16) < 1e-4f &&
                  (n == 0 || cml_aot_execute(model, used, n - 1, &out, 1) != 0);
        if (!ok && bad++ < 5)
            printf("\n  trial %d: %s", trial, model ? "output differs" : "did not compile");
        cml_aot_free(model);
        remove(so);
        tensor_free(out);
        cml_reset_ir_context();
        for (int i = 0; i < 3; i++)
            tensor_free(v[i]);
    }
    if (bad)
        printf("\n  %d programs differ\n", bad);
    return bad == 0;
}
#endif

int main(void) {
    cml_init();
    printf("=== Random graphs: lazy vs op-by-op ===\n");
    TEST(graph_fuzz);
    TEST(repeated_graph_fuzz);
#ifdef CML_HAS_LLVM_BACKEND
    TEST(compiled_graph_fuzz);
#endif
    cml_cleanup();
    return TEST_SUMMARY();
}
