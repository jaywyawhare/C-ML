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
    int ok = cache->max_seq_len == 128 && cache->num_kv_heads == 4 && cache->head_dim == 32 &&
             cache->current_len == 0 && cache->key_cache && cache->value_cache;
    cml_kv_cache_free(cache);
    return ok;
}

/**
 * Append n positions of ones to cache.
 * @param cache (CMLKVCache*)
 * @param n (int)
 * @return (int) new length, or -1 on failure
 */
static int append_ones(CMLKVCache* cache, int n) {
    int shape[] = {n, cache->num_kv_heads, cache->head_dim};
    Tensor* k   = tensor_ones(shape, 3, &cpu_f32);
    Tensor* v   = tensor_ones(shape, 3, &cpu_f32);
    int len     = (k && v) ? cml_kv_cache_append(cache, k, v) : -1;
    tensor_free(k);
    tensor_free(v);
    return len;
}

/**
 * Whether t is a [d0, d1, d2] tensor.
 * @param t (Tensor*)
 * @param d0 (int)
 * @param d1 (int)
 * @param d2 (int)
 * @return (int)
 */
static int shape3_is(Tensor* t, int d0, int d1, int d2) {
    return t->ndim == 3 && t->shape[0] == d0 && t->shape[1] == d1 && t->shape[2] == d2;
}

/**
 * Attention over Q, K and V, which are freed.
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param num_heads (int)
 * @param num_kv_heads (int)
 * @param head_dim (int)
 * @param causal (bool)
 * @return (Tensor*)
 */
static Tensor* run_gqa(Tensor* Q, Tensor* K, Tensor* V, int num_heads, int num_kv_heads,
                       int head_dim, bool causal) {
    CMLGQAConfig cfg = {.num_heads    = num_heads,
                        .num_kv_heads = num_kv_heads,
                        .head_dim     = head_dim,
                        .scale        = 0.0f,
                        .causal       = causal};
    Tensor* out      = Q && K && V ? cml_gqa_forward(Q, K, V, &cfg, NULL) : NULL;
    tensor_free(Q);
    tensor_free(K);
    tensor_free(V);
    return out;
}

/**
 * Whether attention over random Q, K and V gives a [batch, seq_q, num_heads * head_dim] tensor.
 * @param batch (int)
 * @param seq_q (int)
 * @param seq_kv (int)
 * @param num_heads (int)
 * @param num_kv_heads (int)
 * @param head_dim (int)
 * @return (int)
 */
static int gqa_shape_ok(int batch, int seq_q, int seq_kv, int num_heads, int num_kv_heads,
                        int head_dim) {
    int q_shape[]  = {batch, seq_q, num_heads * head_dim};
    int kv_shape[] = {batch, seq_kv, num_kv_heads * head_dim};
    Tensor* Q      = tensor_rand(q_shape, 3, &cpu_f32);
    Tensor* K      = tensor_rand(kv_shape, 3, &cpu_f32);
    Tensor* V      = tensor_rand(kv_shape, 3, &cpu_f32);
    Tensor* out    = run_gqa(Q, K, V, num_heads, num_kv_heads, head_dim, false);
    int ok         = out && shape3_is(out, batch, seq_q, num_heads * head_dim);
    tensor_free(out);
    return ok;
}

static int test_kv_cache_append(void) {
    CMLKVCache* cache = cml_kv_cache_create(16, 2, 4);
    if (!cache)
        return 0;
    int ok = append_ones(cache, 3) == 3 && cache->current_len == 3 && append_ones(cache, 2) == 5 &&
             cache->current_len == 5;
    cml_kv_cache_free(cache);
    return ok;
}

static int kv_append_one(CMLKVCache* c, float v) {
    int shape[] = {1, 1, 1};
    Tensor* k   = tensor_from_data(&v, shape, 3, &cpu_f32);
    Tensor* vv  = tensor_from_data(&v, shape, 3, &cpu_f32);
    int r       = (k && vv) ? cml_kv_cache_append(c, k, vv) : -1;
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
    CMLKVCache* cache = cml_kv_cache_create(16, 2, 4);
    if (!cache)
        return 0;
    append_ones(cache, 3);

    Tensor* keys = cml_kv_cache_get_keys(cache);
    int ok       = keys && shape3_is(keys, 3, 2, 4);
    if (ok) {
        tensor_ensure_executed(keys);
        ok = !(fabsf(tensor_get_float(keys, 0) - 1.0f) > 1e-5f);
    }
    tensor_free(keys);
    cml_kv_cache_free(cache);
    return ok;
}

static int test_kv_cache_reset(void) {
    CMLKVCache* cache = cml_kv_cache_create(16, 2, 4);
    if (!cache)
        return 0;
    append_ones(cache, 3);
    int ok = cache->current_len == 3;

    cml_kv_cache_reset(cache);
    ok           = ok && cache->current_len == 0;
    Tensor* keys = cml_kv_cache_get_keys(cache);
    ok           = ok && !keys;
    tensor_free(keys);
    cml_kv_cache_free(cache);
    return ok;
}

static int test_gqa_basic(void) { return gqa_shape_ok(1, 4, 4, 2, 2, 4); }

static int test_gqa_grouped(void) { return gqa_shape_ok(1, 3, 3, 8, 2, 4); }

static int test_gqa_output_shape(void) { return gqa_shape_ok(2, 1, 5, 4, 2, 8); }

static int test_gqa_causal(void) {
    int shape[] = {1, 4, 2};
    Tensor* Q   = tensor_ones(shape, 3, &cpu_f32);
    Tensor* K   = tensor_ones(shape, 3, &cpu_f32);
    Tensor* V   = tensor_rand(shape, 3, &cpu_f32);
    Tensor* out = run_gqa(Q, K, V, 1, 1, 2, true);
    if (!out)
        return 0;

    tensor_ensure_executed(out);
    tensor_free(out);
    return 1;
}

static int test_rope_basic(void) {
    int shape[] = {1, 4, 8};
    Tensor* x   = tensor_ones(shape, 3, &cpu_f32);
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
    int ok            = !(fabsf(val_at_pos1 - orig_val) < 1e-6f);
    tensor_free(x);
    return ok;
}

static int test_rope_zero_position(void) {
    int shape[] = {1, 1, 8};
    Tensor* x   = tensor_ones(shape, 3, &cpu_f32);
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

/**
 * Two-of-num_experts routed MoE layer.
 * @param num_experts (int)
 * @param input_dim (int)
 * @param hidden_dim (int)
 * @return (CMLMoELayer*)
 */
static CMLMoELayer* make_moe(int num_experts, int input_dim, int hidden_dim) {
    CMLMoEConfig cfg = {.num_experts       = num_experts,
                        .top_k             = 2,
                        .input_dim         = input_dim,
                        .hidden_dim        = hidden_dim,
                        .capacity_factor   = 1.0f,
                        .normalize_weights = true};
    return cml_moe_create(&cfg);
}

/**
 * Whether a random [batch, seq, dim] input keeps its shape through an MoE layer.
 * @param num_experts (int)
 * @param batch (int)
 * @param seq (int)
 * @param dim (int)
 * @return (int)
 */
static int moe_shape_ok(int num_experts, int batch, int seq, int dim) {
    CMLMoELayer* moe = make_moe(num_experts, dim, 2 * dim);
    int in_shape[]   = {batch, seq, dim};
    Tensor* input    = moe ? tensor_rand(in_shape, 3, &cpu_f32) : NULL;
    Tensor* output   = input ? cml_moe_forward(moe, input) : NULL;
    int ok           = output && shape3_is(output, batch, seq, dim);
    tensor_free(input);
    tensor_free(output);
    cml_moe_free(moe);
    return ok;
}

static int test_moe_create_free(void) {
    CMLMoELayer* moe = make_moe(4, 16, 32);
    if (!moe)
        return 0;
    int ok = moe->config.num_experts == 4 && moe->config.top_k == 2 && moe->gate_weight &&
             moe->expert_w1 && moe->expert_w2 && moe->expert_w1[0] && moe->expert_w1[3];
    cml_moe_free(moe);
    return ok;
}

static int test_moe_routing(void) {
    CMLMoELayer* moe = make_moe(4, 8, 16);
    if (!moe)
        return 0;

    int in_shape[] = {1, 2, 8};
    Tensor* input  = tensor_rand(in_shape, 3, &cpu_f32);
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

    if (routing->ndim != 2 || routing->shape[0] != 2 || routing->shape[1] != 4) {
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

static int test_moe_forward_shape(void) { return moe_shape_ok(4, 2, 3, 8); }

static int test_moe_single_expert(void) { return moe_shape_ok(2, 1, 1, 4); }

static int test_tokenizer_create_free(void) {
    char* vocab[]  = {"a", "b", "c", "d", "ab", "cd", "abcd"};
    int vocab_size = 7;
    char* merges[] = {"ab", "cd", "abcd"};
    int num_merges = 3;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, merges, num_merges);
    if (!tok)
        return 0;
    int ok = tok->vocab_size == vocab_size && tok->num_merges == num_merges;
    cml_tokenizer_free(tok);
    return ok;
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

    int ok =
        num_tokens == 5 && ids[0] == 0 && ids[1] == 1 && ids[2] == 2 && ids[3] == 2 && ids[4] == 3;
    cml_free(ids);
    cml_tokenizer_free(tok);
    return ok;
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
    int ok = strcmp(text, "hello") == 0;
    cml_free(text);
    cml_tokenizer_free(tok);
    return ok;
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
    int ok = strcmp(decoded, original) == 0;
    cml_free(decoded);
    cml_tokenizer_free(tok);
    return ok;
}

static int test_tokenizer_special_tokens(void) {
    char* vocab[]  = {"<bos>", "<eos>", "<pad>", "<unk>", "a"};
    int vocab_size = 5;

    CMLTokenizer* tok = cml_tokenizer_create(vocab, vocab_size, NULL, 0);
    if (!tok)
        return 0;

    cml_tokenizer_set_special(tok, 0, 1, 2, 3);
    int ok = tok->bos_token_id == 0 && tok->eos_token_id == 1 && tok->pad_token_id == 2 &&
             tok->unk_token_id == 3;
    cml_tokenizer_free(tok);
    return ok;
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

    int ok = ids[0] == 0 && ids[1] == 1;
    cml_free(ids);
    cml_tokenizer_free(tok);
    return ok;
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

    int ok = num_tokens == 1 && ids[0] == 4;
    cml_free(ids);
    cml_tokenizer_free(tok);
    return ok;
}

static int test_kv_cache_survives_ir_reset(void) {
    CMLKVCache* cache = cml_kv_cache_create(16, 2, 4);
    KVCache* mcache   = kv_cache_create(1, 2, 16, 4, DTYPE_FLOAT32, DEVICE_CPU);
    if (!cache || !mcache)
        return 0;
    int ok = !cache->key_cache->ir_node && cache->key_cache->owns_data &&
             !mcache->value_cache->ir_node && mcache->value_cache->owns_data;

    int kv_shape[] = {3, 2, 4};
    Tensor* new_k  = tensor_ones(kv_shape, 3, &cpu_f32);
    Tensor* new_v  = tensor_ones(kv_shape, 3, &cpu_f32);
    ok             = ok && cml_kv_cache_append(cache, new_k, new_v) == 3;
    tensor_free(new_k);
    tensor_free(new_v);

    cml_reset_ir_context();

    const float* kd = (const float*)cache->key_cache->data;
    ok = ok && kd && kd[0] == 1.0f && kd[3 * 2 * 4 - 1] == 1.0f && kd[3 * 2 * 4] == 0.0f;
    const float* md = (const float*)mcache->key_cache->data;
    ok              = ok && md && md[0] == 0.0f;

    new_k = tensor_ones(kv_shape, 3, &cpu_f32);
    new_v = tensor_ones(kv_shape, 3, &cpu_f32);
    ok    = ok && cml_kv_cache_append(cache, new_k, new_v) == 6;
    tensor_free(new_k);
    tensor_free(new_v);

    kv_cache_free(mcache);
    cml_kv_cache_free(cache);
    return ok;
}

/**
 * Training merges the most frequent pair, and among equals the one whose last place comes first.
 * @return (int)
 */
static int test_tokenizer_train_merges(void) {
    const char* corpus[] = {"xyxyzwzwaaaaa", NULL, "aab"};
    const char* expect[] = {"x", "y", "z", "w", "a", "b", "aa", "xy", "zw"};
    CMLTokenizer* tok    = cml_tokenizer_train(corpus, 3, 9);
    int ok               = tok && tok->vocab_size == 9 && tok->num_merges == 3;
    for (int i = 0; ok && i < 9; i++)
        ok = strcmp(tok->vocab[i], expect[i]) == 0;
    cml_tokenizer_free(tok);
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
    TEST(tokenizer_train_merges);
    TEST(tokenizer_sentencepiece_merge_rank);

    return TEST_SUMMARY();
}
