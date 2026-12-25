#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alloc/cml_allocator.h"
#include "cml.h"
#include "ops/ir/internal.h"
#include "ops/ir/intern.h"
#include "ops/uops.h"
#include "tensor/tensor.h"
#include "test_harness.h"

static int test_create_free(void) {
    CMLInternTable* table = cml_intern_table_create();
    if (!table)
        return 0;
    int ok = table->capacity >= 1 && table->count == 0;
    cml_intern_table_free(table);
    return ok;
}

static int test_free_null(void) {
    cml_intern_table_free(NULL);
    return 1;
}

static int test_hash_deterministic(void) {
    uint64_t h1 = cml_intern_hash_node(0, 0, NULL, NULL, 0, NULL, 0);
    uint64_t h2 = cml_intern_hash_node(0, 0, NULL, NULL, 0, NULL, 0);
    return h1 == h2;
}

static int test_hash_varies_by_op(void) {
    uint64_t h1 = cml_intern_hash_node(0, 0, NULL, NULL, 0, NULL, 0);
    uint64_t h2 = cml_intern_hash_node(1, 0, NULL, NULL, 0, NULL, 0);
    return h1 != h2;
}

static int test_hash_varies_by_dtype(void) {
    uint64_t h1 = cml_intern_hash_node(0, 0, NULL, NULL, 0, NULL, 0);
    uint64_t h2 = cml_intern_hash_node(0, 1, NULL, NULL, 0, NULL, 0);
    return h1 != h2;
}

static int test_insert_lookup(void) {
    CMLInternTable* table = cml_intern_table_create();
    if (!table)
        return 0;

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type      = UOP_ADD;
    node.hash      = cml_intern_hash_node(UOP_ADD, 0, NULL, NULL, 0, NULL, 0);
    node.ref_count = 1;

    if (cml_intern_insert(table, &node) != 0 || table->count != 1) {
        cml_intern_table_free(table);
        return 0;
    }

    struct IRNode* found = cml_intern_lookup(table, node.hash, UOP_ADD, 0, NULL, NULL, 0, NULL, 0);
    cml_intern_table_free(table);
    return found == &node;
}

static int test_lookup_miss(void) {
    CMLInternTable* table = cml_intern_table_create();
    if (!table)
        return 0;

    uint64_t hash        = cml_intern_hash_node(UOP_MUL, 0, NULL, NULL, 0, NULL, 0);
    struct IRNode* found = cml_intern_lookup(table, hash, UOP_MUL, 0, NULL, NULL, 0, NULL, 0);
    cml_intern_table_free(table);
    return found == NULL;
}

static int test_remove(void) {
    CMLInternTable* table = cml_intern_table_create();
    if (!table)
        return 0;

    struct IRNode node;
    memset(&node, 0, sizeof(node));
    node.type      = UOP_SUB;
    node.hash      = cml_intern_hash_node(UOP_SUB, 0, NULL, NULL, 0, NULL, 0);
    node.ref_count = 1;

    cml_intern_insert(table, &node);
    cml_intern_remove(table, &node);

    if (table->count != 0) {
        cml_intern_table_free(table);
        return 0;
    }

    struct IRNode* found = cml_intern_lookup(table, node.hash, UOP_SUB, 0, NULL, NULL, 0, NULL, 0);
    cml_intern_table_free(table);
    return found == NULL;
}

static int test_remove_null(void) {
    CMLInternTable* table = cml_intern_table_create();
    cml_intern_remove(table, NULL);
    cml_intern_remove(NULL, NULL);
    cml_intern_table_free(table);
    return 1;
}

static int test_many_inserts_trigger_resize(void) {
    CMLInternTable* table = cml_intern_table_create();
    if (!table)
        return 0;

    size_t initial_cap = table->capacity;

    struct IRNode nodes[100];
    memset(nodes, 0, sizeof(nodes));

    for (int i = 0; i < 100; i++) {
        nodes[i].type      = (UOpType)(i % UOP_COUNT);
        nodes[i].hash      = cml_intern_hash_node(i, i, NULL, NULL, 0, NULL, 0);
        nodes[i].ref_count = 1;
        if (cml_intern_insert(table, &nodes[i]) != 0) {
            cml_intern_table_free(table);
            return 0;
        }
    }

    if (table->count != 100 || table->capacity <= initial_cap) {
        cml_intern_table_free(table);
        return 0;
    }

    for (int i = 0; i < 100; i++) {
        struct IRNode* found =
            cml_intern_lookup(table, nodes[i].hash, nodes[i].type, i, NULL, NULL, 0, NULL, 0);
        if (found != &nodes[i]) {
            cml_intern_table_free(table);
            return 0;
        }
    }

    cml_intern_table_free(table);
    return 1;
}

static int test_graph_has_intern_table(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;

    int ok = (graph->intern_table != NULL);
    cml_ir_free(graph);
    return ok;
}

static int test_node_has_hash(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;

    int shape[] = {2, 3};
    Tensor* a   = tensor_zeros(shape, 2, &cpu_f32);
    Tensor* b   = tensor_zeros(shape, 2, &cpu_f32);
    if (!a || !b) {
        tensor_free(a);
        tensor_free(b);
        cml_ir_free(graph);
        return 0;
    }

    Tensor* inputs[] = {a, b};
    cml_ir_add_uop(graph, UOP_ADD, inputs, 2, NULL);

    struct IRNode* tail = cml_ir_get_tail(graph);
    int ok              = (tail != NULL && tail->hash != 0 && tail->ref_count == 1);

    tensor_free(a);
    tensor_free(b);
    cml_ir_free(graph);
    return ok;
}

static int test_ref_count_on_graph_free(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;

    int shape[] = {4};
    Tensor* a   = tensor_zeros(shape, 1, &cpu_f32);
    if (!a) {
        cml_ir_free(graph);
        return 0;
    }

    Tensor* inputs[] = {a};
    cml_ir_add_uop(graph, UOP_NEG, inputs, 1, NULL);

    tensor_free(a);
    cml_ir_free(graph);
    return 1;
}

static int test_param_cse_dedup(void) {
    cml_reset_ir_context();
    float data[16];
    for (int i = 0; i < 16; i++)
        data[i] = (float)i;
    int sh[2] = {4, 4};
    Tensor* a = cml_tensor(data, sh, 2, NULL);
    Tensor* t = cml_transpose(a, 0, 1);

    int r16[1] = {16};
    Tensor* r1 = cml_reshape(t, r16, 1);
    Tensor* r2 = cml_reshape(t, r16, 1);
    int r28[2] = {2, 8};
    Tensor* r3 = cml_reshape(t, r28, 2);

    int ok =
        r1 && r2 && r3 && r1->ir_node && r1->ir_node == r2->ir_node && r3->ir_node != r1->ir_node;

    tensor_free(r1);
    tensor_free(r2);
    tensor_free(r3);
    tensor_free(t);
    tensor_free(a);
    cml_reset_ir_context();
    return ok;
}

static int test_commutative_cse(void) {
    cml_reset_ir_context();
    float d1[4] = {1, 2, 3, 4}, d2[4] = {5, 6, 7, 8};
    int sh[1]  = {4};
    Tensor* a  = cml_tensor(d1, sh, 1, NULL);
    Tensor* b  = cml_tensor(d2, sh, 1, NULL);
    Tensor* ab = cml_add(a, b);
    Tensor* ba = cml_add(b, a);
    int ok     = ab && ba && ab->ir_node && ab->ir_node == ba->ir_node;
    tensor_free(ab);
    tensor_free(ba);
    tensor_free(a);
    tensor_free(b);
    cml_reset_ir_context();
    return ok;
}

/** Each external input is recorded and referenced once, across index growth. */
static int test_tensor_refs_dedup(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;
    enum { N = 40 };
    int shape[] = {4};
    Tensor* xs[N];
    int before[N];
    for (int i = 0; i < N; i++) {
        xs[i]     = tensor_zeros(shape, 1, &cpu_f32);
        before[i] = xs[i] ? xs[i]->ref_count : 0;
    }
    int ok = 1;
    for (int i = 0; i < N && ok; i++) {
        Tensor* one[]  = {xs[i]};
        Tensor* pair[] = {xs[i], xs[(i + 1) % N]};
        ok             = xs[i] && cml_ir_add_uop(graph, UOP_NEG, one, 1, NULL) == 0 &&
             cml_ir_add_uop(graph, UOP_SUB, pair, 2, NULL) == 0;
    }
    ok = ok && graph->tensor_refs_count == N;
    for (int i = 0; i < N && ok; i++)
        ok = xs[i]->ref_count == before[i] + 1;
    cml_ir_free(graph);
    for (int i = 0; i < N; i++)
        tensor_free(xs[i]);
    return ok;
}

/** ADD stores operands in uid order without reordering the caller's array. */
static int test_add_keeps_caller_order(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;
    int shape[]         = {4};
    Tensor* a           = tensor_zeros(shape, 1, &cpu_f32);
    Tensor* b           = tensor_zeros(shape, 1, &cpu_f32);
    int ok              = a && b && cml_tensor_uid(a) < cml_tensor_uid(b);
    Tensor* inputs[]    = {b, a};
    ok                  = ok && cml_ir_add_uop(graph, UOP_ADD, inputs, 2, NULL) == 0;
    struct IRNode* tail = ok ? cml_ir_get_tail(graph) : NULL;
    ok                  = ok && inputs[0] == b && inputs[1] == a && tail && tail->inputs[0] == a &&
         tail->inputs[1] == b;
    cml_ir_free(graph);
    tensor_free(a);
    tensor_free(b);
    return ok;
}

static int test_dropped_grad_results_retire(void) {
    float wv[4] = {1, 2, 3, 4}, xv[4] = {5, 6, 7, 8};
    int shape[] = {4};
    Tensor* w   = tensor_from_data(wv, shape, 1, NULL);
    Tensor* x   = tensor_from_data(xv, shape, 1, NULL);
    cml_set_requires_grad(w, true);

    Tensor* kept  = cml_mul(cml_mul(w, x), x);
    int ok        = tensor_ensure_executed(kept) == 0;
    CMLGraph_t ir = cml_ir_get_or_create_context();
    int peak      = 0;
    for (int i = 0; i < 600; i++) {
        Tensor* y = cml_mul(w, x);
        Tensor* z = cml_add(y, x);
        ok &= tensor_ensure_executed(z) == 0 && tensor_get_float(z, 3) == 40.0f;
        tensor_free(z);
        tensor_free(y);
        peak = ir->node_count > peak ? ir->node_count : peak;
    }
    ok &= peak <= 256;

    tensor_backward(tensor_sum(kept, 0, false), NULL, false, false);
    ok &= w->grad && tensor_get_float(w->grad, 0) == 25.0f && tensor_get_float(w->grad, 3) == 64.0f;
    cml_reset_ir_context();
    tensor_free(w);
    tensor_free(x);
    return ok;
}

static int test_executed_duplicates_share_one_entry(void) {
    float v[4]  = {1, 2, 3, 4};
    int shape[] = {4};
    Tensor* a   = tensor_from_data(v, shape, 1, NULL);
    Tensor* out[8];
    int ok = 1;
    for (int i = 0; i < 8; i++) {
        out[i] = cml_add(a, a);
        ok &= tensor_ensure_executed(out[i]) == 0;
    }
    ok &= cml_ir_get_or_create_context()->intern_table->count == 1 && out[0] != out[7];
    cml_reset_ir_context();
    tensor_free(a);
    return ok;
}

/**
 * A long chain of scalar ops shares its constants, so it runs as one fused node.
 */
static int test_scalar_chain_fuses(void) {
    cml_ir_reset_global_context();
    float data[4] = {1.0f, 2.0f, -3.0f, 0.5f};
    Tensor* x     = f32_vec(data, 4);
    Tensor* y     = x;
    for (int i = 0; i < 100; i++) {
        Tensor* next =
            cml_arith_float(i & 1 ? CML_ARITH_ADD : CML_ARITH_MUL, y, i & 1 ? 0.1 : 1.01, false);
        if (y != x)
            tensor_release(y);
        y = next;
    }
    int ok = y && tensor_ensure_executed(y) == 0 && y->ir_node &&
             y->ir_node->type == UOP_FUSED_ELEMENTWISE && y->ir_node->num_inputs == 3;
    for (int k = 0; ok && k < 4; k++) {
        float v = data[k];
        for (int i = 0; i < 50; i++) {
            v *= 1.01f;
            v += 0.1f;
        }
        ok = tensor_get_float(y, (size_t)k) == v;
    }
    tensor_release(y);
    tensor_free(x);
    return ok;
}

/**
 * Shared constants outlive their cache slot while a graph reads them, and never merge results.
 */
static int test_shared_scalars(void) {
    cml_ir_reset_global_context();
    Tensor* x = f32_vec((float[]){1.0f}, 1);
    Tensor* out[400];
    int ok = tensor_scalar(2.0, DTYPE_FLOAT32) == tensor_scalar(2.0, DTYPE_FLOAT32) &&
             tensor_scalar(1e300, DTYPE_FLOAT32) == NULL &&
             tensor_scalar_int(128, DTYPE_INT8) == NULL &&
             tensor_scalar_int(-1, DTYPE_UINT64) == NULL;
    for (int i = 0; i < 400; i++)
        out[i] = cml_arith_int(CML_ARITH_ADD, x, i / 2, false);
    for (int i = 0; i < 400; i++) {
        ok = ok && tensor_get_float(out[i], 0) == 1.0f + (float)(i / 2);
        ok = ok && (i == 0 || out[i] != out[i - 1]);
    }
    for (int i = 0; i < 400; i++)
        tensor_release(out[i]);
    tensor_free(x);
    return ok;
}

/**
 * Allocation counters are exact on the calling thread, including the peak.
 */
static int test_allocator_counters(void) {
    size_t live0, peak0, count0, live1, peak1, count1;
    cml_allocator_get_stats(&live0, &peak0, &count0);
    void* p = cml_malloc(100);
    void* q = cml_malloc(1 << 20);
    cml_free(q);
    cml_allocator_get_stats(&live1, &peak1, &count1);
    int ok = live1 >= live0 + 100 && live1 < live0 + (1 << 20) && count1 == count0 + 2 &&
             peak1 >= live0 + (1 << 20) + 100;
    cml_free(p);
    cml_allocator_get_stats(&live1, NULL, NULL);
    return ok && live1 == live0;
}

int main(void) {
    printf("test_intern\n\n");

    TEST(create_free);
    TEST(free_null);
    TEST(hash_deterministic);
    TEST(hash_varies_by_op);
    TEST(hash_varies_by_dtype);
    TEST(insert_lookup);
    TEST(lookup_miss);
    TEST(remove);
    TEST(remove_null);
    TEST(many_inserts_trigger_resize);
    TEST(graph_has_intern_table);
    TEST(node_has_hash);
    TEST(ref_count_on_graph_free);
    TEST(param_cse_dedup);
    TEST(commutative_cse);
    TEST(tensor_refs_dedup);
    TEST(add_keeps_caller_order);
    TEST(dropped_grad_results_retire);
    TEST(executed_duplicates_share_one_entry);
    TEST(scalar_chain_fuses);
    TEST(shared_scalars);
    TEST(allocator_counters);

    return TEST_SUMMARY();
}
