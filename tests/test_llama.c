#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "cml.h"
#include "nn/llama.h"
#include "core/gguf.h"
#include "tensor/dtype_access.h"
#include "core/gguf_quant.h"
#include "core/threefry.h"
#include "alloc/cml_allocator.h"
#include "ops/ir/internal.h"
#include "test_harness.h"
#include "llama_test_model.h"

static int test_config_7b(void) {
    CMLLLaMAConfig cfg = cml_llama_config_7b();
    if (cfg.hidden_size != 4096)
        return 0;
    if (cfg.num_layers != 32)
        return 0;
    if (cfg.num_heads != 32)
        return 0;
    if (cfg.num_kv_heads != 32)
        return 0;
    if (cfg.vocab_size != 32000)
        return 0;
    if (cfg.intermediate_size != 11008)
        return 0;
    if (cfg.max_seq_len != 2048)
        return 0;
    if (fabsf(cfg.rope_theta - 10000.0f) > 1e-3f)
        return 0;
    if (fabsf(cfg.rms_norm_eps - 1e-5f) > 1e-8f)
        return 0;
    return 1;
}

static int test_config_13b(void) {
    CMLLLaMAConfig cfg = cml_llama_config_13b();
    if (cfg.hidden_size != 5120)
        return 0;
    if (cfg.num_layers != 40)
        return 0;
    if (cfg.num_heads != 40)
        return 0;
    if (cfg.num_kv_heads != 40)
        return 0;
    if (cfg.intermediate_size != 13824)
        return 0;
    return 1;
}

static int test_config_70b(void) {
    CMLLLaMAConfig cfg = cml_llama_config_70b();
    if (cfg.hidden_size != 8192)
        return 0;
    if (cfg.num_layers != 80)
        return 0;
    if (cfg.num_heads != 64)
        return 0;
    if (cfg.num_kv_heads != 8)
        return 0;
    if (cfg.intermediate_size != 28672)
        return 0;
    if (cfg.max_seq_len != 4096)
        return 0;
    return 1;
}

static int test_model_create_free(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;
    int ok = model->num_layers == cfg.num_layers && !model->weights_loaded &&
             model->current_seq_len == 0 && model->layers && model->layers[0] && model->layers[1] &&
             model->layers[0]->kv_cache;
    cml_llama_free(model);
    return ok;
}

static int test_model_create_null_config(void) {
    CMLLLaMAModel* model = cml_llama_create(NULL);
    if (model != NULL) {
        cml_llama_free(model);
        return 0;
    }
    return 1;
}

static int test_model_free_null(void) {
    cml_llama_free(NULL);
    return 1;
}

static int test_forward_basic(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;

    if (init_model_random(model) != 0) {
        cml_llama_free(model);
        return 0;
    }

    int tokens[]   = {1, 5, 10, 3};
    int seq_len    = 4;
    Tensor* logits = cml_llama_forward(model, tokens, seq_len);

    if (!logits) {
        cml_llama_free(model);
        return 0;
    }

    if (logits->ndim != 2 || logits->shape[0] != seq_len || logits->shape[1] != cfg.vocab_size) {
        tensor_free(logits);
        cml_llama_free(model);
        return 0;
    }

    int ok = model->current_seq_len == seq_len;
    tensor_free(logits);
    cml_llama_free(model);
    return ok;
}

static int test_forward_single_token(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;

    if (init_model_random(model) != 0) {
        cml_llama_free(model);
        return 0;
    }

    int tokens[]   = {7};
    Tensor* logits = cml_llama_forward(model, tokens, 1);
    if (!logits) {
        cml_llama_free(model);
        return 0;
    }
    int ok = logits->ndim == 2 && logits->shape[0] == 1 && logits->shape[1] == cfg.vocab_size;
    tensor_free(logits);
    cml_llama_free(model);
    return ok;
}

/** Shift uniform [0, 1] weights to be centred on zero. */
static void center(Tensor* t) {
    for (size_t j = 0; j < t->numel; j++)
        ((float*)tensor_data_ptr(t))[j] -= 0.5f;
}

/** rope_theta changes the logits, so the rotation reaches attention with or without grad. */
static int test_forward_applies_rope(void) {
    CMLLLaMAConfig cfg = tiny_test_config();
    CMLLLaMAModel* m   = cml_llama_create(&cfg);
    if (!m || init_model_random(m) != 0)
        return 0;
    int ids[] = {3, 7, 11, 2};
    int ok    = 1;
    for (int i = 0; i < m->config.num_layers; i++) {
        CMLLLaMALayer* l = m->layers[i];
        center(l->q_proj);
        center(l->k_proj);
        center(l->v_proj);
    }
    center(m->embed_tokens);
    for (int grad = 0; grad < 2 && ok; grad++) {
        for (int i = 0; i < m->config.num_layers; i++) {
            m->layers[i]->q_proj->requires_grad = grad;
            m->layers[i]->k_proj->requires_grad = grad;
        }
        float first[4 * 64] = {0}, moved = 0.0f;
        for (int k = 0; k < 2 && ok; k++) {
            m->config.rope_theta = k ? 10.0f : 10000.0f;
            cml_llama_reset(m);
            Tensor* out = cml_llama_forward(m, ids, 4);
            ok          = out && tensor_ensure_executed(out) == 0;
            for (size_t j = 0; ok && j < out->numel; j++)
                if (!k)
                    first[j] = tensor_at(out, j);
                else
                    moved = fmaxf(moved, fabsf(tensor_at(out, j) - first[j]));
            tensor_free(out);
        }
        ok = ok && moved > 1e-4f;
    }
    cml_llama_free(m);
    return ok;
}

/**
 * Decoding must free every intermediate: the graph keeps no more results after many tokens.
 * @return (int)
 */
static int test_forward_frees_intermediates(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model || init_model_random(model) != 0) {
        cml_llama_free(model);
        return 0;
    }
    CMLGraph_t ir = cml_ir_get_or_create_context();
    int before = 0, ok = 1;
    for (int i = 0; ok && i < 12; i++) {
        int token      = i;
        Tensor* logits = cml_llama_forward(model, &token, 1);
        ok             = logits && tensor_data_ptr(logits);
        tensor_free(logits);
        if (i == 2)
            before = ir->detached_count;
    }
    ok = ok && ir->detached_count <= before;
    cml_llama_free(model);
    return ok;
}

static int test_forward_no_weights(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;

    int tokens[]   = {1, 2};
    Tensor* logits = cml_llama_forward(model, tokens, 2);
    if (logits != NULL) {
        tensor_free(logits);
        cml_llama_free(model);
        return 0;
    }

    cml_llama_free(model);
    return 1;
}

static int test_forward_invalid_args(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;

    Tensor* logits = cml_llama_forward(model, NULL, 4);
    if (logits != NULL) {
        tensor_free(logits);
        cml_llama_free(model);
        return 0;
    }

    int tokens[] = {1};
    logits       = cml_llama_forward(model, tokens, 0);
    if (logits != NULL) {
        tensor_free(logits);
        cml_llama_free(model);
        return 0;
    }

    logits = cml_llama_forward(NULL, tokens, 1);
    if (logits != NULL) {
        tensor_free(logits);
        cml_llama_free(model);
        return 0;
    }

    cml_llama_free(model);
    return 1;
}

static int test_sample_greedy(void) {
    float data[]   = {0.1f, 0.5f, 2.0f, 0.3f, -1.0f};
    int shape[]    = {5};
    Tensor* logits = tensor_from_data(data, shape, 1, &cpu_f32);
    if (!logits)
        return 0;

    CMLGenerationConfig gen_cfg = cml_generation_default_config();
    gen_cfg.do_sample           = false;

    int token = cml_llama_sample_token(logits, &gen_cfg, NULL, 0, NULL);
    tensor_free(logits);

    if (token != 2)
        return 0;
    return 1;
}

static int test_sample_greedy_2d(void) {
    float data[]   = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 0.0f};
    int shape[]    = {2, 5};
    Tensor* logits = tensor_from_data(data, shape, 2, &cpu_f32);
    if (!logits)
        return 0;

    CMLGenerationConfig gen_cfg = cml_generation_default_config();
    gen_cfg.do_sample           = false;

    int token = cml_llama_sample_token(logits, &gen_cfg, NULL, 0, NULL);
    tensor_free(logits);

    if (token != 3)
        return 0;
    return 1;
}

static int test_sample_with_temperature(void) {
    float data[]   = {1.0f, 2.0f, 3.0f, 0.5f};
    int shape[]    = {4};
    Tensor* logits = tensor_from_data(data, shape, 1, &cpu_f32);
    if (!logits)
        return 0;

    CMLGenerationConfig gen_cfg = cml_generation_default_config();
    gen_cfg.do_sample           = true;
    gen_cfg.temperature         = 0.5f;
    gen_cfg.top_k               = 4;
    gen_cfg.top_p               = 1.0f;

    int token = cml_llama_sample_token(logits, &gen_cfg, NULL, 0, NULL);
    tensor_free(logits);

    if (token < 0 || token >= 4)
        return 0;
    return 1;
}

static int test_sample_null_args(void) {
    CMLGenerationConfig gen_cfg = cml_generation_default_config();
    int token                   = cml_llama_sample_token(NULL, &gen_cfg, NULL, 0, NULL);
    if (token != -1)
        return 0;

    float data[]   = {1.0f};
    int shape[]    = {1};
    Tensor* logits = tensor_from_data(data, shape, 1, &cpu_f32);
    if (!logits)
        return 0;

    token = cml_llama_sample_token(logits, NULL, NULL, 0, NULL);
    tensor_free(logits);
    if (token != -1)
        return 0;
    return 1;
}

static int test_generation_default_config(void) {
    CMLGenerationConfig cfg = cml_generation_default_config();
    if (fabsf(cfg.temperature - 0.8f) > 1e-5f)
        return 0;
    if (fabsf(cfg.top_p - 0.9f) > 1e-5f)
        return 0;
    if (cfg.top_k != 40)
        return 0;
    if (cfg.max_new_tokens != 256)
        return 0;
    if (cfg.eos_token_id != 2)
        return 0;
    if (!cfg.do_sample)
        return 0;
    return 1;
}

static Tensor* logits_1d(const float* data, int n) {
    int shape[] = {n};
    return tensor_from_data((float*)data, shape, 1, &cpu_f32);
}

static int test_sample_logprob(void) {
    float data[]   = {1.0f, 2.0f, 3.0f, 0.5f};
    Tensor* logits = logits_1d(data, 4);
    if (!logits)
        return 0;
    CMLGenerationConfig gc = cml_generation_default_config();
    gc.do_sample           = false;
    float lp               = 0.0f;
    int tok                = cml_llama_sample_token(logits, &gc, NULL, 0, &lp);
    tensor_free(logits);
    if (tok != 2)
        return 0;
    float mx = 3.0f, se = 0.0f;
    for (int i = 0; i < 4; i++)
        se += expf(data[i] - mx);
    float want = (data[2] - mx) - logf(se);
    return (fabsf(lp - want) < 1e-3f) ? 1 : 0;
}

static int test_sample_logit_bias(void) {
    float data[]   = {1.0f, 2.0f, 3.0f, 0.5f};
    Tensor* logits = logits_1d(data, 4);
    if (!logits)
        return 0;
    CMLGenerationConfig gc = cml_generation_default_config();
    gc.do_sample           = true;
    gc.temperature         = 1.0f;
    gc.top_k               = 0;
    gc.top_p               = 1.0f;
    int ids[1]             = {3};
    float bias[1]          = {100.0f};
    gc.logit_bias_ids      = ids;
    gc.logit_bias_values   = bias;
    gc.logit_bias_count    = 1;
    int ok                 = 1;
    for (int t = 0; t < 16; t++)
        if (cml_llama_sample_token(logits, &gc, NULL, 0, NULL) != 3) {
            ok = 0;
            break;
        }
    tensor_free(logits);
    return ok;
}

static int test_sample_seed_reproducible(void) {
    float data[]   = {0.5f, 1.0f, 1.5f, 2.0f, 0.2f, 0.8f};
    Tensor* logits = logits_1d(data, 6);
    if (!logits)
        return 0;
    CMLGenerationConfig gc = cml_generation_default_config();
    gc.do_sample           = true;
    gc.temperature         = 1.0f;
    gc.top_k               = 0;
    gc.top_p               = 1.0f;
    cml_rng_set_global_seed(12345);
    int a = cml_llama_sample_token(logits, &gc, NULL, 0, NULL);
    cml_rng_set_global_seed(12345);
    int b = cml_llama_sample_token(logits, &gc, NULL, 0, NULL);
    tensor_free(logits);
    return (a == b) ? 1 : 0;
}

static int test_model_reset(void) {
    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;

    if (init_model_random(model) != 0) {
        cml_llama_free(model);
        return 0;
    }

    int tokens[]   = {1, 2, 3};
    Tensor* logits = cml_llama_forward(model, tokens, 3);
    if (!logits) {
        cml_llama_free(model);
        return 0;
    }
    tensor_free(logits);

    if (model->current_seq_len != 3) {
        cml_llama_free(model);
        return 0;
    }

    cml_llama_reset(model);
    if (model->current_seq_len != 0) {
        cml_llama_free(model);
        return 0;
    }

    for (int i = 0; i < model->num_layers; i++) {
        if (model->layers[i]->kv_cache->current_len != 0) {
            cml_llama_free(model);
            return 0;
        }
    }

    cml_llama_free(model);
    return 1;
}

static int test_print_config(void) {
    CMLLLaMAConfig cfg = cml_llama_config_7b();
    cml_llama_print_config(&cfg);
    cml_llama_print_config(NULL);
    return 1;
}

static int test_generation_result_free(void) {
    cml_generation_result_free(NULL);

    CMLGenerationResult* result = (CMLGenerationResult*)cml_calloc(1, sizeof(CMLGenerationResult));
    if (!result)
        return 0;
    result->token_ids  = (int*)cml_malloc(4 * sizeof(int));
    result->num_tokens = 4;
    result->text       = (char*)cml_malloc(16);
    if (result->text)
        strcpy(result->text, "hello");
    cml_generation_result_free(result);
    return 1;
}

static int test_model_gqa_config(void) {
    CMLLLaMAConfig cfg = tiny_test_config();
    cfg.num_heads      = 8;
    cfg.num_kv_heads   = 2;
    cfg.hidden_size    = 64;

    CMLLLaMAModel* model = cml_llama_create(&cfg);
    if (!model)
        return 0;

    if (model->layers[0]->kv_cache->num_kv_heads != 2) {
        cml_llama_free(model);
        return 0;
    }

    int ok = model->layers[0]->kv_cache->head_dim == 8;
    cml_llama_free(model);
    return ok;
}

/** Append a GGUF string (u64 length + bytes). @param f FILE* @param str const char* @return void */
static void put_str(FILE* f, const char* str) {
    uint64_t n = strlen(str);
    fwrite(&n, 8, 1, f);
    fwrite(str, 1, n, f);
}

/** Append a GGUF array header. @param f FILE* @param key const char* @param type uint32_t
 * @param n uint64_t @return void */
static void put_array(FILE* f, const char* key, uint32_t type, uint64_t n) {
    uint32_t arr = 9;
    put_str(f, key);
    fwrite(&arr, 4, 1, f);
    fwrite(&type, 4, 1, f);
    fwrite(&n, 8, 1, f);
}

/** Load a SentencePiece vocab from GGUF metadata and check encode/decode. @return int */
static int test_gguf_sentencepiece_tokenizer(void) {
    const char* vocab[] = {"<unk>",
                           "<s>",
                           "</s>",
                           "<0x21>",
                           "\xe2\x96\x81",
                           "h",
                           "i",
                           "\xe2\x96\x81h",
                           "\xe2\x96\x81hi",
                           "hi",
                           "t",
                           "\xe2\x96\x81t",
                           "e",
                           "a",
                           "b",
                           "c",
                           "ab",
                           "bc",
                           "<0xC3>",
                           "<0xA9>"};
    float scores[]      = {0,   0,  0,   0,   -10, -10, -10, -1, -0.5f, -2,
                           -10, -3, -10, -10, -10, -10, 0,   1,  0,     0};
    enum { N = sizeof(vocab) / sizeof(vocab[0]) };
    const char* path = test_tmp_path("cml_test_spm.gguf");
    FILE* f          = fopen(path, "wb");
    if (!f)
        return 0;
    uint32_t magic = 0x46554747, version = 3, t_str = 8, t_f32 = 6, t_u32 = 4, t_bool = 7;
    uint64_t n_tensors = 0, n_kv = 11;
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&n_tensors, 8, 1, f);
    fwrite(&n_kv, 8, 1, f);
    put_str(f, "tokenizer.ggml.model");
    fwrite(&t_str, 4, 1, f);
    put_str(f, "llama");
    put_array(f, "tokenizer.ggml.tokens", t_str, N);
    for (int i = 0; i < N; i++)
        put_str(f, vocab[i]);
    put_array(f, "tokenizer.ggml.scores", t_f32, N);
    fwrite(scores, sizeof(float), N, f);
    uint32_t bos = 1;
    put_str(f, "tokenizer.ggml.bos_token_id");
    fwrite(&t_u32, 4, 1, f);
    fwrite(&bos, 4, 1, f);
    uint8_t yes = 1;
    put_str(f, "tokenizer.ggml.add_bos_token");
    fwrite(&t_bool, 4, 1, f);
    fwrite(&yes, 1, 1, f);
    put_str(f, "general.architecture");
    fwrite(&t_str, 4, 1, f);
    put_str(f, "llama");
    const char* hp_keys[] = {"llama.embedding_length", "llama.block_count",
                             "llama.feed_forward_length", "llama.attention.head_count",
                             "llama.attention.head_count_kv"};
    uint32_t hp[]         = {32, 2, 64, 4, 2};
    for (int i = 0; i < 5; i++) {
        put_str(f, hp_keys[i]);
        fwrite(&t_u32, 4, 1, f);
        fwrite(&hp[i], 4, 1, f);
    }
    fclose(f);

    CMLLLaMAConfig read;
    if (cml_llama_config_from_gguf(path, &read) != 0 || read.vocab_size != N ||
        read.hidden_size != 32 || read.num_layers != 2 || read.intermediate_size != 64 ||
        read.num_heads != 4 || read.num_kv_heads != 2 || read.max_seq_len != 2048) {
        remove(path);
        return 0;
    }

    CMLLLaMAConfig cfg   = tiny_test_config();
    CMLLLaMAModel* model = cml_llama_create(&cfg);
    int ok               = model && cml_llama_load_gguf(model, path) == 0 && model->tokenizer;
    remove(path);
    struct {
        const char* text;
        int ids[8];
        int n;
    } cases[] = {{"hi te!", {1, 8, 11, 12, 3}, 5},
                 {"abc", {1, 4, 13, 17}, 4},
                 {"\xc3\xa9", {1, 4, 18, 19}, 4}};
    for (size_t c = 0; ok && c < sizeof(cases) / sizeof(cases[0]); c++) {
        int n    = 0;
        int* ids = cml_tokenizer_encode(model->tokenizer, cases[c].text, &n);
        ok = ids && n == cases[c].n && memcmp(ids, cases[c].ids, (size_t)n * sizeof(int)) == 0;
        char* back = ok ? cml_tokenizer_decode(model->tokenizer, ids, n) : NULL;
        ok         = back && strcmp(back, cases[c].text) == 0;
        cml_free(back);
        cml_free(ids);
    }
    cml_llama_free(model);
    return ok;
}

/** A weight whose shape disagrees with the config fails the load. @return int */
static int test_gguf_shape_mismatch(void) {
    const char* path   = test_tmp_path("cml_test_shape.gguf");
    CMLLLaMAConfig cfg = tiny_test_config();
    int good[2]        = {cfg.intermediate_size, cfg.hidden_size};
    int bad[2]         = {cfg.hidden_size, cfg.intermediate_size};
    int ok             = 1;
    for (int k = 0; k < 2; k++) {
        GGUFContext* w = gguf_open_write(path);
        Tensor* t      = tensor_zeros(k ? bad : good, 2, NULL);
        ok             = ok && w && t && gguf_write_tensor(w, "blk.0.ffn_gate.weight", t) == 0;
        gguf_close(w);
        tensor_free(t);
        CMLLLaMAModel* model = cml_llama_create(&cfg);
        int rc               = model ? cml_llama_load_gguf(model, path) : -1;
        ok = ok && (k ? rc == -1 : rc == 0 && model->layers[0]->gate_proj->shape[0] == 32);
        cml_llama_free(model);
    }
    remove(path);
    return ok;
}

/**
 * Write tensor info for a 2-D GGUF tensor. @param f FILE* @param name const char*
 * @param in uint64_t @param out uint64_t @param type uint32_t @param off uint64_t @return void
 */
static void put_tensor_info(FILE* f, const char* name, uint64_t in, uint64_t out, uint32_t type,
                            uint64_t off) {
    uint32_t nd = 2;
    put_str(f, name);
    fwrite(&nd, 4, 1, f);
    fwrite(&in, 8, 1, f);
    fwrite(&out, 8, 1, f);
    fwrite(&type, 4, 1, f);
    fwrite(&off, 8, 1, f);
}

/**
 * gguf_read_tensor returns floats; gguf_read_linear returns [in, out] with quantized blocks kept.
 * @return int
 */
static int test_gguf_read_linear(void) {
    const char* path = test_tmp_path("cml_test_linear.gguf");
    enum { IN8 = 32, OUT8 = 2, IN4 = 256, OUT4 = 3 };
    uint8_t q8[OUT8 * 34], q4[OUT4 * 144];
    uint32_t r = 7;
    for (size_t i = 0; i < sizeof q8; i++)
        q8[i] = (uint8_t)(r = r * 1103515245u + 12345u) >> 3;
    for (size_t i = 0; i < sizeof q4; i++)
        q4[i] = (uint8_t)((r = r * 1103515245u + 12345u) >> 16);
    for (int b = 0; b < OUT8; b++) {
        q8[b * 34]     = 0x00;
        q8[b * 34 + 1] = 0x24;
    }
    for (int b = 0; b < OUT4; b++) {
        q4[b * 144 + 1] = 0x24;
        q4[b * 144 + 3] = 0x20;
    }
    FILE* f = fopen(path, "wb");
    if (!f)
        return 0;
    uint32_t magic = 0x46554747, version = 3;
    uint64_t n_tensors = 2, n_kv = 0;
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&n_tensors, 8, 1, f);
    fwrite(&n_kv, 8, 1, f);
    put_tensor_info(f, "q8", IN8, OUT8, 8, 0);
    put_tensor_info(f, "q4k", IN4, OUT4, 12, 96);
    static const uint8_t zeros[32];
    long pos = ftell(f);
    fwrite(zeros, 1, (size_t)((32 - pos % 32) % 32), f);
    fwrite(q8, 1, sizeof q8, f);
    fwrite(zeros, 1, 96 - sizeof q8, f);
    fwrite(q4, 1, sizeof q4, f);
    fclose(f);

    float d8[OUT8 * IN8], d4[OUT4 * IN4];
    GGUFContext* ctx = gguf_open_read(path);
    int ok           = ctx && gguf_dequantize(GGUF_TENSOR_Q8_0, q8, d8, OUT8 * IN8) == 0 &&
             gguf_dequantize(GGUF_TENSOR_Q4_K, q4, d4, OUT4 * IN4) == 0;
    Tensor* plain = ok ? gguf_read_tensor(ctx, "q8") : NULL;
    Tensor* lin8  = ok ? gguf_read_linear(ctx, "q8") : NULL;
    Tensor* lin4  = ok ? gguf_read_linear(ctx, "q4k") : NULL;
    gguf_close(ctx);
    remove(path);
    ok = plain && lin8 && lin4 && plain->shape[0] == OUT8 && plain->shape[1] == IN8 &&
         plain->quant_type == CML_QUANT_NONE && !plain->quant_data &&
         memcmp(plain->data, d8, sizeof d8) == 0 && lin8->shape[0] == IN8 &&
         lin8->shape[1] == OUT8 && lin8->quant_type == CML_QUANT_GGUF_Q8_0 && lin8->quant_data &&
         !lin8->data && memcmp(lin8->quant_data, q8, sizeof q8) == 0 && lin4->shape[0] == IN4 &&
         lin4->shape[1] == OUT4 && !lin4->data && lin4->quant_type == CML_QUANT_GGUF_Q4_K &&
         lin4->quant_data;

    float xd[IN4];
    for (int i = 0; i < IN4; i++)
        xd[i] = (float)((i * 37) % 17 - 8) / 8.0f;
    Tensor* x = ok ? tensor_from_data(xd, (int[]){1, IN4}, 2, NULL) : NULL;
    Tensor* y = x ? tensor_matmul(x, lin4) : NULL;
    ok        = ok && y && tensor_ensure_executed(y) == 0 && y->data;
    for (int o = 0; ok && o < OUT4; o++) {
        double ref = 0, mag = 0;
        for (int i = 0; i < IN4; i++) {
            ref += (double)xd[i] * d4[o * IN4 + i];
            mag += fabs((double)xd[i] * d4[o * IN4 + i]);
        }
        ok = fabs(((float*)y->data)[o] - ref) <= 1e-4 * mag + 1e-6;
    }
    tensor_free(y);
    tensor_free(x);
    tensor_free(plain);
    tensor_free(lin8);
    tensor_free(lin4);
    return ok;
}

/**
 * A half-precision GGUF with tied embeddings loads as float32 and runs like the float32 one.
 * @return int
 */
static int test_gguf_half_weights(void) {
    const char* path   = test_tmp_path("cml_test_half.gguf");
    CMLLLaMAConfig cfg = tiny_test_config();
    cfg.num_layers     = 1;
    int H = cfg.hidden_size, I = cfg.intermediate_size;
    struct {
        const char* name;
        int shape[2];
    } weights[] = {{"token_embd.weight", {cfg.vocab_size, H}},
                   {"output_norm.weight", {H}},
                   {"blk.0.attn_norm.weight", {H}},
                   {"blk.0.ffn_norm.weight", {H}},
                   {"blk.0.attn_q.weight", {H, H}},
                   {"blk.0.attn_k.weight", {H, H}},
                   {"blk.0.attn_v.weight", {H, H}},
                   {"blk.0.attn_output.weight", {H, H}},
                   {"blk.0.ffn_gate.weight", {I, H}},
                   {"blk.0.ffn_up.weight", {I, H}},
                   {"blk.0.ffn_down.weight", {H, I}}};
    float logits[2][64];
    int ok = cfg.vocab_size == 64;
    for (int half = 0; ok && half < 2; half++) {
        GGUFContext* w = gguf_open_write(path);
        for (size_t k = 0; ok && k < sizeof(weights) / sizeof(weights[0]); k++) {
            TensorConfig tc = cpu_f32;
            tc.dtype        = half ? DTYPE_FLOAT16 : DTYPE_FLOAT32;
            Tensor* t       = tensor_empty(weights[k].shape, weights[k].shape[1] ? 2 : 1, &tc);
            ok              = t && tensor_ensure_executed(t) == 0;
            for (size_t i = 0; ok && i < t->numel; i++)
                cml_store_f64(t->data, i, t->dtype, (double)((i * 37 + k) % 17) / 64.0 - 0.125);
            ok = ok && gguf_write_tensor(w, weights[k].name, t) == 0;
            tensor_free(t);
        }
        gguf_close(w);
        CMLLLaMAModel* model = cml_llama_create(&cfg);
        int tokens[]         = {3, 17, 5};
        ok                   = ok && model && cml_llama_load_gguf(model, path) == 0;
        Tensor* y            = ok ? cml_llama_forward_last(model, tokens, 3) : NULL;
        ok                   = y && y->numel == 64;
        if (ok)
            memcpy(logits[half], tensor_data_ptr(y), sizeof logits[half]);
        tensor_free(y);
        cml_llama_free(model);
    }
    remove(path);
    return ok && memcmp(logits[0], logits[1], sizeof logits[0]) == 0;
}

int main(void) {
    printf("test_llama\n\n");

    TEST(config_7b);
    TEST(config_13b);
    TEST(config_70b);

    TEST(model_create_free);
    TEST(model_create_null_config);
    TEST(model_free_null);
    TEST(model_gqa_config);

    TEST(forward_basic);
    TEST(forward_single_token);
    TEST(forward_frees_intermediates);
    TEST(forward_applies_rope);
    TEST(forward_no_weights);
    TEST(forward_invalid_args);

    TEST(sample_greedy);
    TEST(sample_greedy_2d);
    TEST(sample_with_temperature);
    TEST(sample_null_args);
    TEST(sample_logprob);
    TEST(sample_logit_bias);
    TEST(sample_seed_reproducible);

    TEST(generation_default_config);
    TEST(generation_result_free);

    TEST(model_reset);
    TEST(print_config);
    TEST(gguf_sentencepiece_tokenizer);
    TEST(gguf_shape_mismatch);
    TEST(gguf_read_linear);
    TEST(gguf_half_weights);

    return TEST_SUMMARY();
}
