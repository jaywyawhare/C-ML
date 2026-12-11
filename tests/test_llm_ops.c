#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "cml.h"
#include "nn/llm_ops.h"
#include "nn/layers/transformer.h"
#include "alloc/cml_allocator.h"
#include "test_harness.h"

static int test_kv_cache_create_free(void) {
    CMLKVCache* cache = cml_kv_cache_create(128, 4, 32);
    if (!cache)
        return 0;
    if (cache->max_seq_len != 128) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (cache->num_kv_heads != 4) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (cache->head_dim != 32) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (cache->current_len != 0) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (!cache->key_cache) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (!cache->value_cache) {
        cml_kv_cache_free(cache);
        return 0;
    }
    cml_kv_cache_free(cache);
    return 1;
}

static int test_kv_cache_append(void) {
    int num_kv_heads  = 2;
    int head_dim      = 4;
    CMLKVCache* cache = cml_kv_cache_create(16, num_kv_heads, head_dim);
    if (!cache)
        return 0;

    int kv_shape[]   = {3, num_kv_heads, head_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* new_k = tensor_ones(kv_shape, 3, &cfg);
    Tensor* new_v = tensor_ones(kv_shape, 3, &cfg);
    if (!new_k || !new_v) {
        if (new_k)
            tensor_free(new_k);
        if (new_v)
            tensor_free(new_v);
        cml_kv_cache_free(cache);
        return 0;
    }

    int result = cml_kv_cache_append(cache, new_k, new_v);
    tensor_free(new_k);
    tensor_free(new_v);

    if (result != 3) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (cache->current_len != 3) {
        cml_kv_cache_free(cache);
        return 0;
    }

    int kv_shape2[] = {2, num_kv_heads, head_dim};
    Tensor* new_k2  = tensor_ones(kv_shape2, 3, &cfg);
    Tensor* new_v2  = tensor_ones(kv_shape2, 3, &cfg);
    if (!new_k2 || !new_v2) {
        if (new_k2)
            tensor_free(new_k2);
        if (new_v2)
            tensor_free(new_v2);
        cml_kv_cache_free(cache);
        return 0;
    }

    result = cml_kv_cache_append(cache, new_k2, new_v2);
    tensor_free(new_k2);
    tensor_free(new_v2);

    if (result != 5) {
        cml_kv_cache_free(cache);
        return 0;
    }
    if (cache->current_len != 5) {
        cml_kv_cache_free(cache);
        return 0;
    }

    cml_kv_cache_free(cache);
    return 1;
}

static int kv_append_one(CMLKVCache* c, float v) {
    int shape[]      = {1, 1, 1};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* k  = tensor_from_data(&v, shape, 3, &cfg);
    Tensor* vv = tensor_from_data(&v, shape, 3, &cfg);
    int r      = (k && vv) ? cml_kv_cache_append(c, k, vv) : -1;
    tensor_free(k);
    tensor_free(vv);
    return r;
}

static int test_kv_cache_window(void) {
    CMLKVCache* c = cml_kv_cache_create(16, 1, 1);
    if (!c)
        return 0;
    cml_kv_cache_set_window(c, 3, 1);
    for (int i = 0; i < 8; i++)
        if (kv_append_one(c, (float)i) < 0) {
            cml_kv_cache_free(c);
            return 0;
        }
    if (c->current_len != 4) {
        cml_kv_cache_free(c);
        return 0;
    }
    Tensor* keys = cml_kv_cache_get_keys(c);
    if (!keys) {
        cml_kv_cache_free(c);
        return 0;
    }
    float* kd     = (float*)tensor_data_ptr(keys);
    float want[4] = {0.0f, 5.0f, 6.0f, 7.0f};
    int ok        = 1;
    for (int i = 0; i < 4; i++)
        if (fabsf(kd[i] - want[i]) > 1e-6f)
            ok = 0;
    tensor_free(keys);
    cml_kv_cache_free(c);
    return ok;
}

static int test_kv_cache_get_keys(void) {
    int num_kv_heads  = 2;
    int head_dim      = 4;
    CMLKVCache* cache = cml_kv_cache_create(16, num_kv_heads, head_dim);
    if (!cache)
        return 0;

    int kv_shape[]   = {3, num_kv_heads, head_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* new_k = tensor_ones(kv_shape, 3, &cfg);
    Tensor* new_v = tensor_ones(kv_shape, 3, &cfg);
    if (!new_k || !new_v) {
        if (new_k)
            tensor_free(new_k);
        if (new_v)
            tensor_free(new_v);
        cml_kv_cache_free(cache);
        return 0;
    }

    cml_kv_cache_append(cache, new_k, new_v);
    tensor_free(new_k);
    tensor_free(new_v);

    Tensor* keys = cml_kv_cache_get_keys(cache);
    if (!keys) {
        cml_kv_cache_free(cache);
        return 0;
    }

    if (keys->ndim != 3) {
        tensor_free(keys);
        cml_kv_cache_free(cache);
        return 0;
    }
    if (keys->shape[0] != 3) {
        tensor_free(keys);
        cml_kv_cache_free(cache);
        return 0;
    }
    if (keys->shape[1] != num_kv_heads) {
        tensor_free(keys);
        cml_kv_cache_free(cache);
        return 0;
    }
    if (keys->shape[2] != head_dim) {
        tensor_free(keys);
        cml_kv_cache_free(cache);
        return 0;
    }

    tensor_ensure_executed(keys);
    float val = tensor_get_float(keys, 0);
    if (fabsf(val - 1.0f) > 1e-5f) {
        tensor_free(keys);
        cml_kv_cache_free(cache);
        return 0;
    }

    tensor_free(keys);
    cml_kv_cache_free(cache);
    return 1;
}

static int test_kv_cache_reset(void) {
    CMLKVCache* cache = cml_kv_cache_create(16, 2, 4);
    if (!cache)
        return 0;

    int kv_shape[]   = {3, 2, 4};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* new_k = tensor_ones(kv_shape, 3, &cfg);
    Tensor* new_v = tensor_ones(kv_shape, 3, &cfg);
    if (!new_k || !new_v) {
        if (new_k)
            tensor_free(new_k);
        if (new_v)
            tensor_free(new_v);
        cml_kv_cache_free(cache);
        return 0;
    }

    cml_kv_cache_append(cache, new_k, new_v);
    tensor_free(new_k);
    tensor_free(new_v);

    if (cache->current_len != 3) {
        cml_kv_cache_free(cache);
        return 0;
    }

    cml_kv_cache_reset(cache);
    if (cache->current_len != 0) {
        cml_kv_cache_free(cache);
        return 0;
    }

    Tensor* keys = cml_kv_cache_get_keys(cache);
    if (keys != NULL) {
        tensor_free(keys);
        cml_kv_cache_free(cache);
        return 0;
    }

    cml_kv_cache_free(cache);
    return 1;
}

static int test_gqa_basic(void) {
    int batch = 1, seq = 4, num_heads = 2, head_dim = 4;
    int dim = num_heads * head_dim;

    int q_shape[]    = {batch, seq, dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* Q = tensor_rand(q_shape, 3, &cfg);
    Tensor* K = tensor_rand(q_shape, 3, &cfg);
    Tensor* V = tensor_rand(q_shape, 3, &cfg);
    if (!Q || !K || !V) {
        if (Q)
            tensor_free(Q);
        if (K)
            tensor_free(K);
        if (V)
            tensor_free(V);
        return 0;
    }

    CMLGQAConfig gqa_cfg = {.num_heads    = num_heads,
                            .num_kv_heads = num_heads,
                            .head_dim     = head_dim,
                            .scale        = 0.0f,
                            .causal       = false};

    Tensor* out = cml_gqa_forward(Q, K, V, &gqa_cfg, NULL);
    tensor_free(Q);
    tensor_free(K);
    tensor_free(V);

    if (!out)
        return 0;

    if (out->ndim != 3) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[0] != batch) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[1] != seq) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[2] != dim) {
        tensor_free(out);
        return 0;
    }

    tensor_free(out);
    return 1;
}

static int test_gqa_grouped(void) {
    int batch = 1, seq = 3, num_heads = 8, num_kv_heads = 2, head_dim = 4;
    int q_dim  = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    int q_shape[]    = {batch, seq, q_dim};
    int kv_shape[]   = {batch, seq, kv_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    Tensor* Q = tensor_rand(q_shape, 3, &cfg);
    Tensor* K = tensor_rand(kv_shape, 3, &cfg);
    Tensor* V = tensor_rand(kv_shape, 3, &cfg);
    if (!Q || !K || !V) {
        if (Q)
            tensor_free(Q);
        if (K)
            tensor_free(K);
        if (V)
            tensor_free(V);
        return 0;
    }

    CMLGQAConfig gqa_cfg = {.num_heads    = num_heads,
                            .num_kv_heads = num_kv_heads,
                            .head_dim     = head_dim,
                            .scale        = 0.0f,
                            .causal       = false};

    Tensor* out = cml_gqa_forward(Q, K, V, &gqa_cfg, NULL);
    tensor_free(Q);
    tensor_free(K);
    tensor_free(V);

    if (!out)
        return 0;
    if (out->shape[0] != batch) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[1] != seq) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[2] != q_dim) {
        tensor_free(out);
        return 0;
    }

    tensor_free(out);
    return 1;
}

static int test_gqa_output_shape(void) {
    int batch = 2, seq_q = 1, kv_len = 5, num_heads = 4, num_kv_heads = 2, head_dim = 8;
    int q_dim  = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    int q_shape[]    = {batch, seq_q, q_dim};
    int kv_shape[]   = {batch, kv_len, kv_dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    Tensor* Q = tensor_rand(q_shape, 3, &cfg);
    Tensor* K = tensor_rand(kv_shape, 3, &cfg);
    Tensor* V = tensor_rand(kv_shape, 3, &cfg);
    if (!Q || !K || !V) {
        if (Q)
            tensor_free(Q);
        if (K)
            tensor_free(K);
        if (V)
            tensor_free(V);
        return 0;
    }

    CMLGQAConfig gqa_cfg = {.num_heads    = num_heads,
                            .num_kv_heads = num_kv_heads,
                            .head_dim     = head_dim,
                            .scale        = 0.0f,
                            .causal       = false};

    Tensor* out = cml_gqa_forward(Q, K, V, &gqa_cfg, NULL);
    tensor_free(Q);
    tensor_free(K);
    tensor_free(V);

    if (!out)
        return 0;
    if (out->ndim != 3) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[0] != batch) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[1] != seq_q) {
        tensor_free(out);
        return 0;
    }
    if (out->shape[2] != q_dim) {
        tensor_free(out);
        return 0;
    }

    tensor_free(out);
    return 1;
}

static int test_gqa_causal(void) {
    int batch = 1, seq = 4, num_heads = 1, head_dim = 2;
    int dim = num_heads * head_dim;

    int shape[]      = {batch, seq, dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    Tensor* Q = tensor_ones(shape, 3, &cfg);
    Tensor* K = tensor_ones(shape, 3, &cfg);
    Tensor* V = tensor_rand(shape, 3, &cfg);
    if (!Q || !K || !V) {
        if (Q)
            tensor_free(Q);
        if (K)
            tensor_free(K);
        if (V)
            tensor_free(V);
        return 0;
    }

    CMLGQAConfig gqa_cfg = {.num_heads    = num_heads,
                            .num_kv_heads = num_heads,
                            .head_dim     = head_dim,
                            .scale        = 0.0f,
                            .causal       = true};

    Tensor* out = cml_gqa_forward(Q, K, V, &gqa_cfg, NULL);
    tensor_free(Q);
    tensor_free(K);
    tensor_free(V);

    if (!out)
        return 0;

    tensor_ensure_executed(out);
    tensor_free(out);
    return 1;
}

static int test_rope_basic(void) {
    int shape[]      = {1, 4, 8};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* x = tensor_ones(shape, 3, &cfg);
    if (!x)
        return 0;

    tensor_ensure_executed(x);
    float orig_val = tensor_get_float(x, 0);

    CMLRoPEConfig rope_cfg = {.dim = 8, .max_seq_len = 128, .base = 10000.0f};

    Tensor* result = cml_rope_forward(x, 0, &rope_cfg);
    if (!result) {
        tensor_free(x);
        return 0;
    }

    tensor_ensure_executed(result);
    float val_at_pos1 = tensor_get_float(result, 8);
    if (fabsf(val_at_pos1 - orig_val) < 1e-6f) {
        tensor_free(x);
        return 0;
    }

    tensor_free(x);
    return 1;
}

static int test_rope_zero_position(void) {
    int shape[]      = {1, 1, 8};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* x = tensor_ones(shape, 3, &cfg);
    if (!x)
        return 0;

    tensor_ensure_executed(x);

    CMLRoPEConfig rope_cfg = {.dim = 8, .max_seq_len = 128, .base = 10000.0f};

    Tensor* result = cml_rope_forward(x, 0, &rope_cfg);
    if (!result) {
        tensor_free(x);
        return 0;
    }

    tensor_ensure_executed(result);

    for (int i = 0; i < 8; i++) {
        float val = tensor_get_float(result, (size_t)i);
        if (fabsf(val - 1.0f) > 1e-5f) {
            tensor_free(x);
            return 0;
        }
    }

    tensor_free(x);
    return 1;
}

static int test_moe_create_free(void) {
    CMLMoEConfig cfg = {.num_experts       = 4,
                        .top_k             = 2,
                        .input_dim         = 16,
                        .hidden_dim        = 32,
                        .capacity_factor   = 1.0f,
                        .normalize_weights = true};

    CMLMoELayer* moe = cml_moe_create(&cfg);
    if (!moe)
        return 0;
    if (moe->config.num_experts != 4) {
        cml_moe_free(moe);
        return 0;
    }
    if (moe->config.top_k != 2) {
        cml_moe_free(moe);
        return 0;
    }
    if (!moe->gate_weight) {
        cml_moe_free(moe);
        return 0;
    }
    if (!moe->expert_w1) {
        cml_moe_free(moe);
        return 0;
    }
    if (!moe->expert_w2) {
        cml_moe_free(moe);
        return 0;
    }
    if (!moe->expert_w1[0]) {
        cml_moe_free(moe);
        return 0;
    }
    if (!moe->expert_w1[3]) {
        cml_moe_free(moe);
        return 0;
    }

    cml_moe_free(moe);
    return 1;
}

static int test_moe_forward_shape(void) {
    CMLMoEConfig cfg = {.num_experts       = 4,
                        .top_k             = 2,
                        .input_dim         = 8,
                        .hidden_dim        = 16,
                        .capacity_factor   = 1.0f,
                        .normalize_weights = true};

    CMLMoELayer* moe = cml_moe_create(&cfg);
    if (!moe)
        return 0;

    int in_shape[]    = {2, 3, 8};
    TensorConfig tcfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* input = tensor_rand(in_shape, 3, &tcfg);
    if (!input) {
        cml_moe_free(moe);
        return 0;
    }

    Tensor* output = cml_moe_forward(moe, input);
    tensor_free(input);

    if (!output) {
        cml_moe_free(moe);
        return 0;
    }

    if (output->ndim != 3) {
        tensor_free(output);
        cml_moe_free(moe);
        return 0;
    }
    if (output->shape[0] != 2) {
        tensor_free(output);
        cml_moe_free(moe);
        return 0;
    }
    if (output->shape[1] != 3) {
        tensor_free(output);
        cml_moe_free(moe);
        return 0;
    }
    if (output->shape[2] != 8) {
        tensor_free(output);
        cml_moe_free(moe);
        return 0;
    }

    tensor_free(output);
    cml_moe_free(moe);
    return 1;
}

static int test_moe_routing(void) {
    CMLMoEConfig cfg = {.num_experts       = 4,
                        .top_k             = 2,
                        .input_dim         = 8,
                        .hidden_dim        = 16,
                        .capacity_factor   = 1.0f,
                        .normalize_weights = true};

    CMLMoELayer* moe = cml_moe_create(&cfg);
    if (!moe)
        return 0;

    int in_shape[]    = {1, 2, 8};
    TensorConfig tcfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* input = tensor_rand(in_shape, 3, &tcfg);
    if (!input) {
        cml_moe_free(moe);
        return 0;
    }

    Tensor* routing = cml_moe_get_routing(moe, input);
    tensor_free(input);

    if (!routing) {
        cml_moe_free(moe);
        return 0;
    }

    if (routing->ndim != 2) {
        tensor_free(routing);
        cml_moe_free(moe);
        return 0;
    }
    if (routing->shape[0] != 2) {
        tensor_free(routing);
        cml_moe_free(moe);
        return 0;
    }
    if (routing->shape[1] != 4) {
        tensor_free(routing);
        cml_moe_free(moe);
        return 0;
    }

    tensor_ensure_executed(routing);
    for (int t = 0; t < 2; t++) {
        float sum = 0.0f;
        for (int e = 0; e < 4; e++) {
            float val = tensor_get_float(routing, (size_t)(t * 4 + e));
            if (val < 0.0f) {
                tensor_free(routing);
                cml_moe_free(moe);
                return 0;
            }
            sum += val;
        }
        if (fabsf(sum - 1.0f) > 1e-4f) {
            tensor_free(routing);
            cml_moe_free(moe);
            return 0;
        }
    }

    tensor_free(routing);
    cml_moe_free(moe);
    return 1;
}

static int test_moe_single_expert(void) {
    CMLMoEConfig cfg = {.num_experts       = 2,
                        .top_k             = 2,
                        .input_dim         = 4,
                        .hidden_dim        = 8,
                        .capacity_factor   = 1.0f,
                        .normalize_weights = true};

    CMLMoELayer* moe = cml_moe_create(&cfg);
    if (!moe)
        return 0;

    int in_shape[]    = {1, 1, 4};
    TensorConfig tcfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* input = tensor_rand(in_shape, 3, &tcfg);
    if (!input) {
        cml_moe_free(moe);
        return 0;
    }

    Tensor* output = cml_moe_forward(moe, input);
    tensor_free(input);

    if (!output) {
        cml_moe_free(moe);
        return 0;
    }
    if (output->shape[2] != 4) {
        tensor_free(output);
        cml_moe_free(moe);
        return 0;
    }

    tensor_free(output);
    cml_moe_free(moe);
    return 1;
}

static int test_tokenizer_create_free(void) {
    char* vocab[]  = {"a", "b", "c", "d", "ab", "cd", "abcd"};
    int vocab_size = 7;
    char* merges[] = {"ab", "cd", "abcd"};
    int num_merges = 3;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, merges, num_merges);
    if (!tok)
        return 0;
    if (tok->vocab_size != vocab_size) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (tok->num_merges != num_merges) {
        cml_tokenizer_free(tok);
        return 0;
    }
    cml_tokenizer_free(tok);
    return 1;
}

static int test_tokenizer_encode_simple(void) {
    char* vocab[]  = {"h", "e", "l", "o"};
    int vocab_size = 4;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, NULL, 0);
    if (!tok)
        return 0;

    int num_tokens = 0;
    int* ids       = cml_tokenizer_encode(tok, "hello", &num_tokens);
    if (!ids) {
        cml_tokenizer_free(tok);
        return 0;
    }

    if (num_tokens != 5) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[0] != 0) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[1] != 1) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[2] != 2) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[3] != 2) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[4] != 3) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_free(ids);
    cml_tokenizer_free(tok);
    return 1;
}

static int test_tokenizer_decode_simple(void) {
    char* vocab[]  = {"h", "e", "l", "o"};
    int vocab_size = 4;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, NULL, 0);
    if (!tok)
        return 0;

    int tokens[] = {0, 1, 2, 2, 3};
    char* text   = cml_tokenizer_decode(tok, tokens, 5);
    if (!text) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (strcmp(text, "hello") != 0) {
        cml_free(text);
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_free(text);
    cml_tokenizer_free(tok);
    return 1;
}

static int test_tokenizer_encode_decode_roundtrip(void) {
    char* vocab[]  = {"a", "b", "c", "ab"};
    int vocab_size = 4;
    char* merges[] = {"ab"};
    int num_merges = 1;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, merges, num_merges);
    if (!tok)
        return 0;

    const char* original = "abc";
    int num_tokens       = 0;
    int* ids             = cml_tokenizer_encode(tok, original, &num_tokens);
    if (!ids) {
        cml_tokenizer_free(tok);
        return 0;
    }

    if (num_tokens != 2) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }

    char* decoded = cml_tokenizer_decode(tok, ids, num_tokens);
    cml_free(ids);

    if (!decoded) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (strcmp(decoded, original) != 0) {
        cml_free(decoded);
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_free(decoded);
    cml_tokenizer_free(tok);
    return 1;
}

static int test_tokenizer_special_tokens(void) {
    char* vocab[]  = {"<bos>", "<eos>", "<pad>", "<unk>", "a"};
    int vocab_size = 5;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, NULL, 0);
    if (!tok)
        return 0;

    cml_tokenizer_set_special(tok, 0, 1, 2, 3);
    if (tok->bos_token_id != 0) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (tok->eos_token_id != 1) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (tok->pad_token_id != 2) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (tok->unk_token_id != 3) {
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_tokenizer_free(tok);
    return 1;
}

static int test_tokenizer_vocab_size(void) {
    char* vocab[]  = {"a", "b", "c"};
    int vocab_size = 3;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, NULL, 0);
    if (!tok)
        return 0;
    if (cml_tokenizer_vocab_size(tok) != 3) {
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_tokenizer_free(tok);

    if (cml_tokenizer_vocab_size(NULL) != 0)
        return 0;

    return 1;
}

static int test_tokenizer_unknown_token(void) {
    char* vocab[]  = {"a", "b"};
    int vocab_size = 2;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, NULL, 0);
    if (!tok)
        return 0;

    cml_tokenizer_set_special(tok, -1, -1, -1, 1);

    int num_tokens = 0;
    int* ids       = cml_tokenizer_encode(tok, "ax", &num_tokens);
    if (!ids) {
        cml_tokenizer_free(tok);
        return 0;
    }
    if (num_tokens != 2) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }

    if (ids[0] != 0) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[1] != 1) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_free(ids);
    cml_tokenizer_free(tok);
    return 1;
}

static int test_tokenizer_bpe_merge(void) {
    char* vocab[]  = {"a", "b", "c", "ab", "abc"};
    int vocab_size = 5;
    char* merges[] = {"ab", "abc"};
    int num_merges = 2;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, merges, num_merges);
    if (!tok)
        return 0;

    int num_tokens = 0;
    int* ids       = cml_tokenizer_encode(tok, "abc", &num_tokens);
    if (!ids) {
        cml_tokenizer_free(tok);
        return 0;
    }

    if (num_tokens != 1) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }
    if (ids[0] != 4) {
        cml_free(ids);
        cml_tokenizer_free(tok);
        return 0;
    }

    cml_free(ids);
    cml_tokenizer_free(tok);
    return 1;
}

static int test_kv_cache_survives_ir_reset(void) {
    CMLKVCache* cache = cml_kv_cache_create(16, 2, 4);
    KVCache* mcache   = kv_cache_create(1, 2, 16, 4, DTYPE_FLOAT32, DEVICE_CPU);
    if (!cache || !mcache)
        return 0;
    int ok = !cache->key_cache->ir_node && cache->key_cache->owns_data &&
             !mcache->value_cache->ir_node && mcache->value_cache->owns_data;

    int kv_shape[]   = {3, 2, 4};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* new_k = tensor_ones(kv_shape, 3, &cfg);
    Tensor* new_v = tensor_ones(kv_shape, 3, &cfg);
    ok            = ok && cml_kv_cache_append(cache, new_k, new_v) == 3;
    tensor_free(new_k);
    tensor_free(new_v);

    cml_reset_ir_context();

    const float* kd = (const float*)cache->key_cache->data;
    ok = ok && kd && kd[0] == 1.0f && kd[3 * 2 * 4 - 1] == 1.0f && kd[3 * 2 * 4] == 0.0f;
    const float* md = (const float*)mcache->key_cache->data;
    ok              = ok && md && md[0] == 0.0f;

    new_k = tensor_ones(kv_shape, 3, &cfg);
    new_v = tensor_ones(kv_shape, 3, &cfg);
    ok    = ok && cml_kv_cache_append(cache, new_k, new_v) == 6;
    tensor_free(new_k);
    tensor_free(new_v);

    kv_cache_free(mcache);
    cml_kv_cache_free(cache);
    return ok;
}

/** SentencePiece with a merge list ranks pairs by merge order, not score. @return int */
static int test_tokenizer_sentencepiece_merge_rank(void) {
    char* vocab[]      = {"<unk>", "<s>", "\xe2\x96\x81", "a", "b", "c", "ab", "bc"};
    float scores[8]    = {0};
    char* orders[2][2] = {{"b c", "a b"}, {"a b", "b c"}};
    int want[2][4]     = {{1, 2, 3, 7}, {1, 2, 6, 5}};
    for (int k = 0; k < 2; k++) {
        CMLTokenizer* tok = cml_tokenizer_create(vocab, 8, orders[k], 2);
        if (!tok)
            return 0;
        cml_tokenizer_set_special(tok, 1, -1, -1, 0);
        int n    = 0;
        int* ids = cml_tokenizer_set_sentencepiece(tok, scores, true, true) == 0
                       ? cml_tokenizer_encode(tok, "abc", &n)
                       : NULL;
        int ok   = ids && n == 4 && memcmp(ids, want[k], sizeof(want[k])) == 0;
        cml_free(ids);
        cml_tokenizer_free(tok);
        if (!ok)
            return 0;
    }
    return 1;
}

int main(void) {
    printf("test_llm_ops\n\n");

    TEST(kv_cache_create_free);
    TEST(kv_cache_append);
    TEST(kv_cache_get_keys);
    TEST(kv_cache_reset);
    TEST(kv_cache_window);
    TEST(kv_cache_survives_ir_reset);

    TEST(gqa_basic);
    TEST(gqa_grouped);
    TEST(gqa_output_shape);
    TEST(gqa_causal);

    TEST(rope_basic);
    TEST(rope_zero_position);

    TEST(moe_create_free);
    TEST(moe_forward_shape);
    TEST(moe_routing);
    TEST(moe_single_expert);

    TEST(tokenizer_create_free);
    TEST(tokenizer_encode_simple);
    TEST(tokenizer_decode_simple);
    TEST(tokenizer_encode_decode_roundtrip);
    TEST(tokenizer_special_tokens);
    TEST(tokenizer_vocab_size);
    TEST(tokenizer_unknown_token);
    TEST(tokenizer_bpe_merge);
    TEST(tokenizer_sentencepiece_merge_rank);

    return TEST_SUMMARY();
}
