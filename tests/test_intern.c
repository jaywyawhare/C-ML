#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (table->capacity < 1) {
        cml_intern_table_free(table);
        return 0;
    }
    if (table->count != 0) {
        cml_intern_table_free(table);
        return 0;
    }
    cml_intern_table_free(table);
    return 1;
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

    if (cml_intern_insert(table, &node) != 0) {
        cml_intern_table_free(table);
        return 0;
    }
    if (table->count != 1) {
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

    if (table->count != 100) {
        cml_intern_table_free(table);
        return 0;
    }
    if (table->capacity <= initial_cap) {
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

    int shape[]      = {2, 3};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* a = tensor_zeros(shape, 2, &cfg);
    Tensor* b = tensor_zeros(shape, 2, &cfg);
    if (!a || !b) {
        if (a)
            tensor_free(a);
        if (b)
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

    int shape[]      = {4};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* a = tensor_zeros(shape, 1, &cfg);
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

/** @brief Each external input is recorded and referenced once, across index growth. */
static int test_tensor_refs_dedup(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;
    enum { N = 40 };
    int shape[]      = {4};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* xs[N];
    int before[N];
    for (int i = 0; i < N; i++) {
        xs[i]     = tensor_zeros(shape, 1, &cfg);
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

/** @brief ADD stores operands in uid order without reordering the caller's array. */
static int test_add_keeps_caller_order(void) {
    CMLGraph_t graph = cml_ir_new(IR_TARGET_C);
    if (!graph)
        return 0;
    int shape[]      = {4};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* a           = tensor_zeros(shape, 1, &cfg);
    Tensor* b           = tensor_zeros(shape, 1, &cfg);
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

    return TEST_SUMMARY();
}
