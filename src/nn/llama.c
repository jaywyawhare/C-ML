#include "nn/llama.h"
#include "autograd/autograd.h"
#include "core/threefry.h"
#include "nn/llm_ops.h"
#include "nn/sampling.h"
#include "core/gguf.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "tensor/tensor.h"
#include "tensor/dtype_access.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "alloc/cml_allocator.h"

/**
 * Standard hyperparameters for LLaMA-7B (32 layers, hidden 4096, MHA).
 * @return (CMLLLaMAConfig)
 */
CMLLLaMAConfig cml_llama_config_7b(void) {
    CMLLLaMAConfig config = {.vocab_size        = 32000,
                             .hidden_size       = 4096,
                             .intermediate_size = 11008,
                             .num_layers        = 32,
                             .num_heads         = 32,
                             .num_kv_heads      = 32,
                             .max_seq_len       = 2048,
                             .rope_theta        = 10000.0f,
                             .rms_norm_eps      = 1e-5f};
    return config;
}

/**
 * Standard hyperparameters for LLaMA-13B (40 layers, hidden 5120, MHA).
 * @return (CMLLLaMAConfig)
 */
CMLLLaMAConfig cml_llama_config_13b(void) {
    CMLLLaMAConfig config = {.vocab_size        = 32000,
                             .hidden_size       = 5120,
                             .intermediate_size = 13824,
                             .num_layers        = 40,
                             .num_heads         = 40,
                             .num_kv_heads      = 40,
                             .max_seq_len       = 2048,
                             .rope_theta        = 10000.0f,
                             .rms_norm_eps      = 1e-5f};
    return config;
}

/**
 * Standard hyperparameters for LLaMA-70B (80 layers, hidden 8192, GQA with 8 KV heads).
 * @return (CMLLLaMAConfig)
 */
CMLLLaMAConfig cml_llama_config_70b(void) {
    CMLLLaMAConfig config = {.vocab_size        = 32000,
                             .hidden_size       = 8192,
                             .intermediate_size = 28672,
                             .num_layers        = 80,
                             .num_heads         = 64,
                             .num_kv_heads      = 8,
                             .max_seq_len       = 4096,
                             .rope_theta        = 10000.0f,
                             .rms_norm_eps      = 1e-5f};
    return config;
}

/**
 * Default sampling config for generation (temp 0.8, top-p 0.9, top-k 40).
 * @return (CMLGenerationConfig)
 */
CMLGenerationConfig cml_generation_default_config(void) {
    CMLGenerationConfig config = {.temperature          = 0.8f,
                                  .top_p                = 0.9f,
                                  .top_k                = 40,
                                  .min_p                = 0.0f,
                                  .typical_p            = 0.0f,
                                  .repetition_penalty   = 1.0f,
                                  .frequency_penalty    = 0.0f,
                                  .presence_penalty     = 0.0f,
                                  .no_repeat_ngram_size = 0,
                                  .logit_bias_ids       = NULL,
                                  .logit_bias_values    = NULL,
                                  .logit_bias_count     = 0,
                                  .stop_sequences       = NULL,
                                  .num_stop_sequences   = 0,
                                  .seed                 = 0,
                                  .min_new_tokens       = 0,
                                  .max_new_tokens       = 256,
                                  .eos_token_id         = 2,
                                  .do_sample            = true};
    return config;
}

/**
 * RMSNorm over the last dim scaled by @p weight, as one fused UOP_RMSNORM.
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
static Tensor* rms_norm(Tensor* x, Tensor* weight, float eps) {
    if (!x || !weight)
        return NULL;
    return uop_rmsnorm(x, weight, eps);
}

/**
 * SwiGLU feed-forward block: down_proj(silu(x·gate_proj) * (x·up_proj)).
 * @param x (Tensor*)
 * @param gate_proj (Tensor*)
 * @param up_proj (Tensor*)
 * @param down_proj (Tensor*)
 * @return (Tensor*)
 */
static Tensor* swiglu_ffn(Tensor* x, Tensor* gate_proj, Tensor* up_proj, Tensor* down_proj) {
    if (!x || !gate_proj || !up_proj || !down_proj)
        return NULL;

    Tensor* gate_out       = uop_matmul(x, gate_proj);
    Tensor* gate_activated = gate_out ? uop_silu(gate_out) : NULL;
    Tensor* up_out         = gate_activated ? uop_matmul(x, up_proj) : NULL;
    Tensor* combined       = up_out ? uop_mul(gate_activated, up_out) : NULL;
    Tensor* output         = combined ? uop_matmul(combined, down_proj) : NULL;
    if (output)
        tensor_ensure_executed(output);
    tensor_free(combined);
    tensor_free(up_out);
    tensor_free(gate_activated);
    tensor_free(gate_out);
    return output;
}

/**
 * Allocate one transformer layer with its own KV cache; weight tensors start NULL.
 * @param config (const CMLLLaMAConfig*)
 * @return (CMLLLaMALayer*)
 */
static CMLLLaMALayer* llama_layer_create(const CMLLLaMAConfig* config) {
    CMLLLaMALayer* layer = (CMLLLaMALayer*)cml_calloc(1, sizeof(CMLLLaMALayer));
    if (!layer)
        return NULL;

    int head_dim = config->hidden_size / config->num_heads;

    layer->kv_cache = cml_kv_cache_create(config->max_seq_len, config->num_kv_heads, head_dim);
    if (!layer->kv_cache) {
        cml_free(layer);
        return NULL;
    }

    return layer;
}

/**
 * Free a layer's weight tensors and KV cache.
 * @param layer (CMLLLaMALayer*)
 * @return (void)
 */
static void llama_layer_free(CMLLLaMALayer* layer) {
    if (!layer)
        return;

    if (layer->q_proj)
        tensor_free(layer->q_proj);
    if (layer->k_proj)
        tensor_free(layer->k_proj);
    if (layer->v_proj)
        tensor_free(layer->v_proj);
    if (layer->o_proj)
        tensor_free(layer->o_proj);
    if (layer->gate_proj)
        tensor_free(layer->gate_proj);
    if (layer->up_proj)
        tensor_free(layer->up_proj);
    if (layer->down_proj)
        tensor_free(layer->down_proj);
    if (layer->input_layernorm)
        tensor_free(layer->input_layernorm);
    if (layer->post_attn_layernorm)
        tensor_free(layer->post_attn_layernorm);
    if (layer->kv_cache)
        cml_kv_cache_free(layer->kv_cache);

    cml_free(layer);
}

/**
 * Allocate a LLaMA model and all its layers from `config`; weights loaded separately.
 * @param config (const CMLLLaMAConfig*)
 * @return (CMLLLaMAModel*)
 */
CMLLLaMAModel* cml_llama_create(const CMLLLaMAConfig* config) {
    if (!config) {
        LOG_ERROR("cml_llama_create: NULL config");
        return NULL;
    }

    CMLLLaMAModel* model = (CMLLLaMAModel*)cml_calloc(1, sizeof(CMLLLaMAModel));
    if (!model) {
        LOG_ERROR("cml_llama_create: allocation failed");
        return NULL;
    }

    model->config          = *config;
    model->num_layers      = config->num_layers;
    model->weights_loaded  = false;
    model->current_seq_len = 0;

    model->layers = (CMLLLaMALayer**)cml_calloc((size_t)config->num_layers, sizeof(CMLLLaMALayer*));
    if (!model->layers) {
        LOG_ERROR("cml_llama_create: layer array allocation failed");
        cml_free(model);
        return NULL;
    }

    for (int i = 0; i < config->num_layers; i++) {
        model->layers[i] = llama_layer_create(config);
        if (!model->layers[i]) {
            LOG_ERROR("cml_llama_create: layer %d creation failed", i);
            for (int j = 0; j < i; j++) {
                llama_layer_free(model->layers[j]);
            }
            cml_free(model->layers);
            cml_free(model);
            return NULL;
        }
    }

    LOG_INFO("LLaMA model created: %d layers, hidden=%d, heads=%d, kv_heads=%d", config->num_layers,
             config->hidden_size, config->num_heads, config->num_kv_heads);

    return model;
}

/**
 * Free the model: all layers, embedding/norm/head weights and the tokenizer.
 * @param model (CMLLLaMAModel*)
 * @return (void)
 */
void cml_llama_free(CMLLLaMAModel* model) {
    if (!model)
        return;

    if (model->layers) {
        for (int i = 0; i < model->num_layers; i++) {
            llama_layer_free(model->layers[i]);
        }
        cml_free(model->layers);
    }

    if (model->embed_tokens)
        tensor_free(model->embed_tokens);
    if (model->norm)
        tensor_free(model->norm);
    if (model->lm_head && model->lm_head != model->embed_tokens)
        tensor_free(model->lm_head);

    if (model->tokenizer)
        cml_tokenizer_free(model->tokenizer);

    cml_free(model);
}

typedef struct {
    const char* hf;
    const char* gguf;
    size_t slot;
    bool transpose;
    char rows;
    char cols;
} LlamaLayerWeight;

static const LlamaLayerWeight LLAMA_LAYER_WEIGHTS[] = {
    {"self_attn.q_proj.weight", "attn_q.weight", offsetof(CMLLLaMALayer, q_proj), true, 'h', 'q'},
    {"self_attn.k_proj.weight", "attn_k.weight", offsetof(CMLLLaMALayer, k_proj), true, 'h', 'k'},
    {"self_attn.v_proj.weight", "attn_v.weight", offsetof(CMLLLaMALayer, v_proj), true, 'h', 'k'},
    {"self_attn.o_proj.weight", "attn_output.weight", offsetof(CMLLLaMALayer, o_proj), true, 'q',
     'h'},
    {"mlp.gate_proj.weight", "ffn_gate.weight", offsetof(CMLLLaMALayer, gate_proj), true, 'h', 'i'},
    {"mlp.up_proj.weight", "ffn_up.weight", offsetof(CMLLLaMALayer, up_proj), true, 'h', 'i'},
    {"mlp.down_proj.weight", "ffn_down.weight", offsetof(CMLLLaMALayer, down_proj), true, 'i', 'h'},
    {"input_layernorm.weight", "attn_norm.weight", offsetof(CMLLLaMALayer, input_layernorm), false,
     'h', 0},
    {"post_attention_layernorm.weight", "ffn_norm.weight",
     offsetof(CMLLLaMALayer, post_attn_layernorm), false, 'h', 0},
};

/**
 * Size of a symbolic weight dimension under the model config.
 * @param cfg const CMLLLaMAConfig* - model config
 * @param d char - 'h', 'q', 'k', 'i' or 'v' (vocab)
 * @return int - the size
 */
static int llama_dim(const CMLLLaMAConfig* cfg, char d) {
    int head_dim = cfg->hidden_size / cfg->num_heads;
    switch (d) {
    case 'q':
        return cfg->num_heads * head_dim;
    case 'k':
        return cfg->num_kv_heads * head_dim;
    case 'i':
        return cfg->intermediate_size;
    case 'v':
        return cfg->vocab_size;
    default:
        return cfg->hidden_size;
    }
}

/**
 * Check a loaded weight against its expected shape.
 * @param t Tensor* - weight in model layout
 * @param cfg const CMLLLaMAConfig* - model config
 * @param rows char - first dimension symbol
 * @param cols char - second dimension symbol, 0 for 1-D
 * @return bool - true if the shape matches
 */
static bool llama_shape_ok(const Tensor* t, const CMLLLaMAConfig* cfg, char rows, char cols) {
    if (!cols)
        return t->ndim == 1 && t->shape[0] == llama_dim(cfg, rows);
    return t->ndim == 2 && t->shape[0] == llama_dim(cfg, rows) &&
           t->shape[1] == llama_dim(cfg, cols);
}

/**
 * Load one GGUF tensor into the matching weight slot after a shape check.
 * @param model CMLLLaMAModel* - destination model
 * @param ctx GGUFContext* - open file
 * @param name const char* - tensor name
 * @return int - 0 bound, -1 unknown name, -2 unreadable or wrong shape
 */
static int load_tensor_by_name(CMLLLaMAModel* model, GGUFContext* ctx, const char* name) {
    const CMLLLaMAConfig* cfg           = &model->config;
    static const LlamaLayerWeight embed = {NULL, NULL, 0, false, 'v', 'h'};
    static const LlamaLayerWeight norm  = {NULL, NULL, 0, false, 'h', 0};
    static const LlamaLayerWeight head  = {NULL, NULL, 0, true, 'h', 'v'};
    const LlamaLayerWeight* w           = NULL;
    Tensor** slot                       = NULL;

    if (strcmp(name, "model.embed_tokens.weight") == 0 || strcmp(name, "token_embd.weight") == 0) {
        w    = &embed;
        slot = &model->embed_tokens;
    } else if (strcmp(name, "model.norm.weight") == 0 || strcmp(name, "output_norm.weight") == 0) {
        w    = &norm;
        slot = &model->norm;
    } else if (strcmp(name, "lm_head.weight") == 0 || strcmp(name, "output.weight") == 0) {
        w    = &head;
        slot = &model->lm_head;
    } else {
        const char* suffix = NULL;
        int layer_idx      = -1;
        const char* p      = strncmp(name, "model.layers.", 13) == 0 ? name + 13
                             : strncmp(name, "blk.", 4) == 0         ? name + 4
                                                                     : NULL;
        if (p) {
            layer_idx = (int)strtol(p, (char**)&suffix, 10);
            if (suffix == p || *suffix != '.')
                layer_idx = -1;
            else
                suffix++;
        }
        if (layer_idx < 0 || layer_idx >= model->num_layers) {
            LOG_WARNING("GGUF: unrecognized tensor name '%s'", name);
            return -1;
        }
        for (size_t i = 0; i < sizeof(LLAMA_LAYER_WEIGHTS) / sizeof(LLAMA_LAYER_WEIGHTS[0]); i++)
            if (strcmp(suffix, LLAMA_LAYER_WEIGHTS[i].hf) == 0 ||
                strcmp(suffix, LLAMA_LAYER_WEIGHTS[i].gguf) == 0) {
                w    = &LLAMA_LAYER_WEIGHTS[i];
                slot = (Tensor**)((char*)model->layers[layer_idx] + w->slot);
                break;
            }
        if (!w) {
            LOG_WARNING("GGUF: unrecognized layer suffix '%s' for layer %d", suffix, layer_idx);
            return -1;
        }
    }

    Tensor* t = w->transpose ? gguf_read_linear(ctx, name) : gguf_read_f32(ctx, name);
    if (!t)
        return -2;
    if (!llama_shape_ok(t, cfg, w->rows, w->cols)) {
        LOG_ERROR("GGUF: tensor '%s' has shape [%d%s%d] but the config expects [%d, %d]", name,
                  t->shape[0], t->ndim > 1 ? ", " : "", t->ndim > 1 ? t->shape[1] : 0,
                  llama_dim(cfg, w->rows), w->cols ? llama_dim(cfg, w->cols) : 0);
        tensor_free(t);
        return -2;
    }
    if ((slot == &model->embed_tokens || slot == &model->lm_head) &&
        model->lm_head == model->embed_tokens)
        model->lm_head = NULL;
    if (*slot)
        tensor_free(*slot);
    *slot = t;
    return 0;
}

/**
 * Read a LLaMA config from GGUF metadata (general.architecture "llama").
 * @param filepath const char* - GGUF file
 * @param out CMLLLaMAConfig* - receives the config
 * @return int - 0 on success, -1 if unreadable or not a LLaMA file
 */
int cml_llama_config_from_gguf(const char* filepath, CMLLLaMAConfig* out) {
    GGUFContext* ctx = filepath && out ? gguf_open_read(filepath) : NULL;
    if (!ctx)
        return -1;
    const char* arch    = gguf_get_string(ctx, "general.architecture");
    double v[8]         = {0};
    const char* keys[8] = {"embedding_length",        "block_count",
                           "feed_forward_length",     "attention.head_count",
                           "attention.head_count_kv", "context_length",
                           "rope.freq_base",          "attention.layer_norm_rms_epsilon"};
    bool have[8];
    for (int i = 0; i < 8; i++) {
        char key[96];
        snprintf(key, sizeof(key), "llama.%s", keys[i]);
        have[i] = gguf_get_number(ctx, key, &v[i]);
    }
    const GGUFTokenizer* tok = gguf_get_tokenizer(ctx);
    double vocab             = 0;
    bool ok = arch && strcmp(arch, "llama") == 0 && have[0] && have[1] && have[2] && have[3] &&
              (gguf_get_number(ctx, "llama.vocab_size", &vocab) || tok);
    if (ok) {
        *out = (CMLLLaMAConfig){.vocab_size        = vocab > 0 ? (int)vocab : tok->num_tokens,
                                .hidden_size       = (int)v[0],
                                .num_layers        = (int)v[1],
                                .intermediate_size = (int)v[2],
                                .num_heads         = (int)v[3],
                                .num_kv_heads      = have[4] ? (int)v[4] : (int)v[3],
                                .max_seq_len       = have[5] ? (int)v[5] : 2048,
                                .rope_theta        = have[6] ? (float)v[6] : 10000.0f,
                                .rms_norm_eps      = have[7] ? (float)v[7] : 1e-5f};
        ok   = out->num_heads > 0 && out->num_kv_heads > 0 &&
             out->hidden_size % out->num_heads == 0 && out->num_heads % out->num_kv_heads == 0;
    }
    if (!ok)
        LOG_ERROR("cml_llama_config_from_gguf: '%s' is not a complete LLaMA GGUF", filepath);
    gguf_close(ctx);
    return ok ? 0 : -1;
}

/**
 * Create the tokenizer described by GGUF metadata, SentencePiece or plain BPE.
 * @param g const GGUFTokenizer* - borrowed metadata, may be NULL
 * @return CMLTokenizer* - NULL when absent or of an unsupported kind
 */
static CMLTokenizer* llama_tokenizer_from_gguf(const GGUFTokenizer* g) {
    if (!g) {
        LOG_WARNING("GGUF file has no tokenizer.ggml.tokens metadata; "
                    "generate() will return token IDs without text");
        return NULL;
    }
    bool spm = g->model && strcmp(g->model, "llama") == 0;
    if (g->model && !spm) {
        LOG_WARNING("GGUF tokenizer model '%s' is not supported; only 'llama' (SentencePiece)",
                    g->model);
        return NULL;
    }
    if (spm && (!g->scores || g->num_scores != g->num_tokens)) {
        LOG_WARNING("GGUF SentencePiece tokenizer has %d scores for %d tokens", g->num_scores,
                    g->num_tokens);
        return NULL;
    }
    CMLTokenizer* tok = cml_tokenizer_create(g->tokens, g->num_tokens, g->merges, g->num_merges);
    if (!tok)
        return NULL;
    cml_tokenizer_set_special(tok, g->bos_id, g->eos_id, g->pad_id, g->unk_id);
    if (spm && cml_tokenizer_set_sentencepiece(tok, g->scores, g->add_bos != 0,
                                               g->add_space_prefix != 0) != 0) {
        cml_tokenizer_free(tok);
        return NULL;
    }
    LOG_INFO("Loaded GGUF tokenizer: %d tokens (%s)", g->num_tokens, spm ? "SentencePiece" : "BPE");
    return tok;
}

/**
 * Load weights and tokenizer from a GGUF file into model; returns 0 on success.
 * @param model (CMLLLaMAModel*)
 * @param filepath (const char*)
 * @return (int)
 */
int cml_llama_load_gguf(CMLLLaMAModel* model, const char* filepath) {
    if (!model || !filepath) {
        LOG_ERROR("cml_llama_load_gguf: NULL argument");
        return -1;
    }

    GGUFContext* ctx = gguf_open_read(filepath);
    if (!ctx) {
        LOG_ERROR("cml_llama_load_gguf: failed to open '%s'", filepath);
        return -1;
    }

    int num_tensors = gguf_get_num_tensors(ctx);
    LOG_INFO("Loading GGUF: %s (%d tensors)", filepath, num_tensors);

    int loaded  = 0;
    int skipped = 0;

    for (int i = 0; i < num_tensors; i++) {
        const char* name = gguf_get_tensor_name(ctx, i);
        if (!name)
            continue;

        int rc = load_tensor_by_name(model, ctx, name);
        if (rc == -2) {
            gguf_close(ctx);
            return -1;
        }
        if (rc == 0)
            loaded++;
        else
            skipped++;
    }

    if (!model->tokenizer)
        model->tokenizer = llama_tokenizer_from_gguf(gguf_get_tokenizer(ctx));

    if (!model->lm_head && model->embed_tokens) {
        LOG_INFO("Weight tying: lm_head shares embed_tokens");
        model->lm_head = gguf_read_blocks(ctx, "token_embd.weight");
        if (!model->lm_head)
            model->lm_head = gguf_read_blocks(ctx, "model.embed_tokens.weight");
        if (!model->lm_head)
            model->lm_head = model->embed_tokens;
    }

    gguf_close(ctx);

    model->weights_loaded = true;
    LOG_INFO("GGUF loading complete: %d loaded, %d skipped", loaded, skipped);

    return 0;
}

/**
 * Gather embedding rows for `token_ids` into a [seq_len, hidden_size] tensor.
 * @param embed (Tensor*)
 * @param token_ids (const int*)
 * @param seq_len (int)
 * @return (Tensor*)
 */
static Tensor* embed_tokens_lookup(Tensor* embed, const int* token_ids, int seq_len) {
    if (!embed || !token_ids || seq_len <= 0)
        return NULL;

    int hidden_size = embed->shape[1];
    int shape[]     = {seq_len, hidden_size};
    Tensor* output  = tensor_zeros(shape, 2, NULL);
    if (!output)
        return NULL;

    tensor_ensure_executed(embed);
    tensor_ensure_executed(output);

    float* embed_data = (float*)tensor_data_ptr(embed);
    float* out_data   = (float*)tensor_data_ptr(output);
    if (!embed_data || !out_data) {
        tensor_free(output);
        return NULL;
    }

    int vocab_size = embed->shape[0];
    for (int i = 0; i < seq_len; i++) {
        int tid = token_ids[i];
        if (tid < 0 || tid >= vocab_size) {
            LOG_WARNING("Token ID %d out of range [0, %d)", tid, vocab_size);
            tid = 0;
        }
        memcpy(out_data + i * hidden_size, embed_data + tid * hidden_size,
               (size_t)hidden_size * sizeof(float));
    }

    return output;
}

/**
 * Replace the [rows, heads * dim] tensor @p t with its rotary-embedded copy.
 * @param t (Tensor**)
 * @param heads (int)
 * @param start_pos (int)
 * @param rope (const CMLRoPEConfig*)
 * @return (bool)
 */
static bool rope_rows(Tensor** t, int heads, int start_pos, const CMLRoPEConfig* rope) {
    int rows = (*t)->shape[0], cols = (*t)->shape[1];
    Tensor* view    = tensor_reshape(*t, (int[]){1, rows, heads, rope->dim}, 4);
    Tensor* rotated = view ? cml_rope_forward(view, start_pos, rope) : NULL;
    Tensor* flat    = rotated ? tensor_reshape(rotated, (int[]){rows, cols}, 2) : NULL;
    if (rotated != view)
        tensor_free(rotated);
    tensor_free(view);
    if (!flat)
        return false;
    tensor_free(*t);
    *t = flat;
    return tensor_ensure_executed(flat) == 0;
}

/**
 * Cached causal self-attention over @p normed, projected back to the hidden size.
 * @param model (CMLLLaMAModel*)
 * @param layer (CMLLLaMALayer*)
 * @param normed (Tensor*)
 * @param start_pos (int) - position of the first token in the KV cache
 * @return (Tensor*)
 */
static Tensor* llama_attention(CMLLLaMAModel* model, CMLLLaMALayer* layer, Tensor* normed,
                               int start_pos) {
    const CMLLLaMAConfig* cfg = &model->config;
    int head_dim              = cfg->hidden_size / cfg->num_heads;
    CMLRoPEConfig rope        = {
               .dim = head_dim, .max_seq_len = cfg->max_seq_len, .base = cfg->rope_theta};
    CMLGQAConfig gqa = {.num_heads    = cfg->num_heads,
                        .num_kv_heads = cfg->num_kv_heads,
                        .head_dim     = head_dim,
                        .scale        = 0.0f,
                        .causal       = true};
    Tensor* weight[] = {layer->q_proj, layer->k_proj, layer->v_proj};
    Tensor *qkv[3] = {0}, *batched[3] = {0}, *attn = NULL, *flat = NULL, *out = NULL;

    bool ok = true;
    for (int i = 0; i < 3 && ok; i++) {
        qkv[i] = uop_matmul(normed, weight[i]);
        ok     = qkv[i] && tensor_ensure_executed(qkv[i]) == 0;
    }
    ok = ok && rope_rows(&qkv[0], cfg->num_heads, start_pos, &rope) &&
         rope_rows(&qkv[1], cfg->num_kv_heads, start_pos, &rope);
    for (int i = 0; i < 3 && ok; i++) {
        int shape[] = {1, qkv[i]->shape[0], qkv[i]->shape[1]};
        batched[i]  = tensor_reshape(qkv[i], shape, 3);
        ok          = batched[i] != NULL;
    }
    if (ok)
        attn = cml_gqa_forward_cached(batched[0], batched[1], batched[2], layer->kv_cache, &gqa);
    if (attn)
        flat = tensor_reshape(attn, (int[]){attn->shape[1], attn->shape[2]}, 2);
    if (flat)
        out = uop_matmul(flat, layer->o_proj);
    if (out)
        tensor_ensure_executed(out);
    tensor_free(flat);
    tensor_free(attn);
    for (int i = 0; i < 3; i++) {
        tensor_free(batched[i]);
        tensor_free(qkv[i]);
    }
    return out;
}

/**
 * Add @p delta to @p base and free @p delta.
 * @param base (Tensor*)
 * @param delta (Tensor*) - may be NULL, giving NULL
 * @return (Tensor*)
 */
static Tensor* add_residual(Tensor* base, Tensor* delta) {
    Tensor* sum = delta ? uop_add(base, delta) : NULL;
    if (sum)
        tensor_ensure_executed(sum);
    tensor_free(delta);
    return sum;
}

/**
 * Run one decoder layer: cached causal attention, then the FFN, each with pre-norm and residual.
 * @param model (CMLLLaMAModel*)
 * @param layer (CMLLLaMALayer*)
 * @param hidden (Tensor*)
 * @param start_pos (int) - position of the first token in the KV cache
 * @return (Tensor*)
 */
static Tensor* llama_layer_run(CMLLLaMAModel* model, CMLLLaMALayer* layer, Tensor* hidden,
                               int start_pos) {
    float eps      = model->config.rms_norm_eps;
    Tensor* normed = rms_norm(hidden, layer->input_layernorm, eps);
    Tensor* mid =
        normed ? add_residual(hidden, llama_attention(model, layer, normed, start_pos)) : NULL;
    tensor_free(normed);
    normed      = mid ? rms_norm(mid, layer->post_attn_layernorm, eps) : NULL;
    Tensor* out = normed ? add_residual(mid, swiglu_ffn(normed, layer->gate_proj, layer->up_proj,
                                                        layer->down_proj))
                         : NULL;
    tensor_free(normed);
    tensor_free(mid);
    return out;
}

/**
 * Decoder layer forward for cached generation; runs without recording gradients.
 * @param model (CMLLLaMAModel*)
 * @param layer (CMLLLaMALayer*)
 * @param hidden (Tensor*)
 * @param start_pos (int)
 * @return (Tensor*)
 */
Tensor* cml_llama_layer_forward(CMLLLaMAModel* model, CMLLLaMALayer* layer, Tensor* hidden,
                                int start_pos) {
    if (!model || !layer || !hidden)
        return NULL;
    autograd_no_grad_enter();
    Tensor* out = llama_layer_run(model, layer, hidden, start_pos);
    autograd_no_grad_exit();
    return out;
}

/**
 * Run token_ids through the model, returning logits and advancing the KV cache position.
 * @param model (CMLLLaMAModel*)
 * @param token_ids (const int*)
 * @param seq_len (int)
 * @param last_only (bool) - true returns [1, vocab] for the last token
 * @return (Tensor*)
 */
static Tensor* llama_forward_impl(CMLLLaMAModel* model, const int* token_ids, int seq_len,
                                  bool last_only) {
    if (!model || !token_ids || seq_len <= 0) {
        LOG_ERROR("cml_llama_forward: invalid arguments");
        return NULL;
    }

    if (!model->embed_tokens) {
        LOG_ERROR("cml_llama_forward: embed_tokens not loaded");
        return NULL;
    }

    int start_pos = model->current_seq_len;

    Tensor* hidden = embed_tokens_lookup(model->embed_tokens, token_ids, seq_len);
    if (!hidden) {
        LOG_ERROR("cml_llama_forward: embedding lookup failed");
        return NULL;
    }

    for (int i = 0; i < model->num_layers; i++) {
        Tensor* next_hidden = cml_llama_layer_forward(model, model->layers[i], hidden, start_pos);
        tensor_free(hidden);
        if (!next_hidden) {
            LOG_ERROR("cml_llama_forward: layer %d failed", i);
            return NULL;
        }
        hidden = next_hidden;
    }

    Tensor* last    = (last_only && seq_len > 1) ? tensor_narrow(hidden, 0, seq_len - 1, 1) : NULL;
    Tensor* head_in = last ? last : hidden;
    Tensor* normed =
        model->norm ? rms_norm(head_in, model->norm, model->config.rms_norm_eps) : NULL;
    if (normed)
        head_in = normed;

    Tensor* logits  = NULL;
    Tensor* embed_t = NULL;
    if ((last_only && seq_len > 1 && !last) || (model->norm && !normed)) {
        LOG_ERROR("cml_llama_forward: final norm failed");
    } else if (model->lm_head && model->lm_head != model->embed_tokens) {
        logits = uop_matmul(head_in, model->lm_head);
    } else {
        PermuteParams pp = {.perm = (int[]){1, 0}, .num_dims = 2};
        embed_t          = uop_permute(model->embed_tokens, &pp);
        if (embed_t)
            logits = uop_matmul(head_in, embed_t);
    }
    if (logits)
        tensor_ensure_executed(logits);
    tensor_free(embed_t);
    tensor_free(normed);
    tensor_free(last);
    tensor_free(hidden);

    if (!logits) {
        LOG_ERROR("cml_llama_forward: lm_head projection failed");
        return NULL;
    }

    model->current_seq_len = start_pos + seq_len;
    return logits;
}

/**
 * Full forward pass returning [seq_len, vocab] logits for every position.
 * @param model (CMLLLaMAModel*)
 * @param token_ids (const int*)
 * @param seq_len (int)
 * @return (Tensor*)
 */
Tensor* cml_llama_forward(CMLLLaMAModel* model, const int* token_ids, int seq_len) {
    return llama_forward_impl(model, token_ids, seq_len, false);
}

/**
 * Forward pass returning [1, vocab] logits for the last position only (decode/prefill sampling).
 * @param model (CMLLLaMAModel*)
 * @param token_ids (const int*)
 * @param seq_len (int)
 * @return (Tensor*)
 */
Tensor* cml_llama_forward_last(CMLLLaMAModel* model, const int* token_ids, int seq_len) {
    return llama_forward_impl(model, token_ids, seq_len, true);
}

/**
 * Return a pointer to the last logits row; NULL on a bad rank or unrealized data.
 * @param logits (Tensor*) - [vocab] or [seq_len, vocab]
 * @param out_vocab (int*)
 * @return (float*)
 */
static float* llama_logits_last_row(Tensor* logits, int* out_vocab) {
    tensor_ensure_executed(logits);
    float* data = (float*)tensor_data_ptr(logits);
    if (!data)
        return NULL;
    if (logits->ndim == 2) {
        *out_vocab = logits->shape[1];
        return data + (logits->shape[0] - 1) * logits->shape[1];
    }
    if (logits->ndim == 1) {
        *out_vocab = logits->shape[0];
        return data;
    }
    LOG_ERROR("llama_logits_last_row: unexpected logits ndim=%d", logits->ndim);
    return NULL;
}

/**
 * Sample the next token from the last position's logits using the generation config.
 * @param logits (Tensor*)
 * @param config (const CMLGenerationConfig*)
 * @param history (const int*)
 * @param history_len (int)
 * @param out_logprob (float*)
 * @return (int)
 */
int cml_llama_sample_token(Tensor* logits, const CMLGenerationConfig* config, const int* history,
                           int history_len, float* out_logprob) {
    if (!logits || !config)
        return -1;

    int vocab_size;
    float* token_logits = llama_logits_last_row(logits, &vocab_size);
    if (!token_logits)
        return -1;

    if (!config->do_sample || config->temperature <= 0.0f) {
        int best_id    = 0;
        float best_val = token_logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (token_logits[i] > best_val) {
                best_val = token_logits[i];
                best_id  = i;
            }
        }
        if (out_logprob) {
            double se = 0.0;
            for (int i = 0; i < vocab_size; i++)
                se += exp((double)(token_logits[i] - best_val));
            *out_logprob = (float)((double)(token_logits[best_id] - best_val) - log(se));
        }
        return best_id;
    }

    float* work  = (float*)cml_malloc((size_t)vocab_size * sizeof(float));
    float* probs = (float*)cml_malloc((size_t)vocab_size * sizeof(float));
    if (!work || !probs) {
        cml_free(work);
        cml_free(probs);
        return -1;
    }
    memcpy(work, token_logits, (size_t)vocab_size * sizeof(float));

    cml_logits_bias(work, vocab_size, config->logit_bias_ids, config->logit_bias_values,
                    config->logit_bias_count);
    cml_logits_repetition_penalty(work, vocab_size, history, history_len,
                                  config->repetition_penalty);
    cml_logits_frequency_presence_penalty(work, vocab_size, history, history_len,
                                          config->frequency_penalty, config->presence_penalty);
    cml_logits_no_repeat_ngram(work, vocab_size, history, history_len,
                               config->no_repeat_ngram_size);
    cml_logits_temperature(work, vocab_size, config->temperature);
    cml_logits_top_k(work, vocab_size, config->top_k);
    cml_logits_typical(work, vocab_size, config->typical_p);
    cml_logits_top_p(work, vocab_size, config->top_p);
    cml_logits_min_p(work, vocab_size, config->min_p);
    cml_softmax_row_temp(work, vocab_size, 1.0f, probs);

    float r;
    cml_rng_uniform(cml_rng_get_global(), &r, 1);
    float acc      = 0.0f;
    float best     = -1.0f;
    int sampled_id = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (probs[i] > best) {
            best       = probs[i];
            sampled_id = i;
        }
        acc += probs[i];
        if (r <= acc) {
            sampled_id = i;
            break;
        }
    }

    if (out_logprob) {
        float p      = probs[sampled_id];
        *out_logprob = (p > 0.0f) ? logf(p) : -INFINITY;
    }

    cml_free(work);
    cml_free(probs);
    return sampled_id;
}

/**
 * True when the decoded generated tokens contain any non-empty stop sequence.
 * @param tok (CMLTokenizer*)
 * @param gen_ids (const int*)
 * @param gen_len (int)
 * @param stops (const char**)
 * @param num_stops (int)
 * @return (bool)
 */
static bool generated_hits_stop(CMLTokenizer* tok, const int* gen_ids, int gen_len,
                                const char** stops, int num_stops) {
    if (!tok || num_stops <= 0 || gen_len <= 0)
        return false;
    char* text = cml_tokenizer_decode(tok, gen_ids, gen_len);
    if (!text)
        return false;
    bool hit = false;
    for (int s = 0; s < num_stops; s++) {
        if (stops[s] && stops[s][0] && strstr(text, stops[s])) {
            hit = true;
            break;
        }
    }
    cml_free(text);
    return hit;
}

/**
 * Generate up to max_new_tokens from prompt, returning tokens, text, logprobs and timing.
 * @param model (CMLLLaMAModel*)
 * @param prompt (const char*)
 * @param config (const CMLGenerationConfig*)
 * @return (CMLGenerationResult*)
 */
CMLGenerationResult* cml_llama_generate(CMLLLaMAModel* model, const char* prompt,
                                        const CMLGenerationConfig* config) {
    if (!model || !prompt || !config) {
        LOG_ERROR("cml_llama_generate: NULL argument");
        return NULL;
    }

    if (!model->weights_loaded) {
        LOG_ERROR("cml_llama_generate: weights not loaded");
        return NULL;
    }

    int num_prompt_tokens = 0;
    int* prompt_tokens    = NULL;

    if (model->tokenizer) {
        prompt_tokens = cml_tokenizer_encode(model->tokenizer, prompt, &num_prompt_tokens);
    }

    if (!prompt_tokens || num_prompt_tokens <= 0) {
        LOG_ERROR("cml_llama_generate: tokenization failed or empty prompt");
        if (prompt_tokens)
            cml_free(prompt_tokens);
        return NULL;
    }

    if (num_prompt_tokens > model->config.max_seq_len) {
        LOG_ERROR("cml_llama_generate: prompt of %d tokens exceeds max_seq_len %d",
                  num_prompt_tokens, model->config.max_seq_len);
        cml_free(prompt_tokens);
        return NULL;
    }
    int max_new = config->max_new_tokens > 0 ? config->max_new_tokens : 0;
    if (max_new > model->config.max_seq_len - num_prompt_tokens + 1)
        max_new = model->config.max_seq_len - num_prompt_tokens + 1;
    int max_total               = num_prompt_tokens + max_new;
    CMLGenerationResult* result = (CMLGenerationResult*)cml_calloc(1, sizeof(CMLGenerationResult));
    if (!result) {
        cml_free(prompt_tokens);
        return NULL;
    }

    result->token_ids = (int*)cml_malloc((size_t)max_total * sizeof(int));
    if (!result->token_ids) {
        cml_free(prompt_tokens);
        cml_free(result);
        return NULL;
    }

    result->token_logprobs =
        max_new > 0 ? (float*)cml_malloc((size_t)max_new * sizeof(float)) : NULL;
    result->num_logprobs = 0;

    memcpy(result->token_ids, prompt_tokens, (size_t)num_prompt_tokens * sizeof(int));
    result->num_tokens = num_prompt_tokens;

    if (config->seed != 0)
        cml_rng_set_global_seed(config->seed);

    cml_llama_reset(model);

    struct timespec ts_start, ts_end;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    Tensor* logits = cml_llama_forward_last(model, prompt_tokens, num_prompt_tokens);
    cml_free(prompt_tokens);

    if (!logits) {
        LOG_ERROR("cml_llama_generate: prefill forward failed");
        cml_free(result->token_ids);
        cml_free(result);
        return NULL;
    }

    for (int step = 0; step < max_new; step++) {
        if (step < config->min_new_tokens) {
            int vocab;
            float* row = llama_logits_last_row(logits, &vocab);
            if (row)
                cml_logits_suppress_tokens(row, vocab, &config->eos_token_id, 1);
        }

        float lp = 0.0f;
        int next_token =
            cml_llama_sample_token(logits, config, result->token_ids, result->num_tokens,
                                   result->token_logprobs ? &lp : NULL);
        tensor_free(logits);
        logits = NULL;

        if (next_token < 0) {
            LOG_ERROR("cml_llama_generate: sampling failed at step %d", step);
            break;
        }

        result->token_ids[result->num_tokens] = next_token;
        result->num_tokens++;
        if (result->token_logprobs)
            result->token_logprobs[result->num_logprobs++] = lp;

        if (next_token == config->eos_token_id) {
            break;
        }

        if (generated_hits_stop(model->tokenizer, result->token_ids + num_prompt_tokens,
                                result->num_tokens - num_prompt_tokens, config->stop_sequences,
                                config->num_stop_sequences)) {
            break;
        }

        if (model->current_seq_len >= model->config.max_seq_len) {
            LOG_WARNING("cml_llama_generate: max sequence length reached");
            break;
        }

        logits = cml_llama_forward_last(model, &next_token, 1);
        if (!logits) {
            LOG_ERROR("cml_llama_generate: decode forward failed at step %d", step);
            break;
        }
    }

    if (logits)
        tensor_free(logits);

    clock_gettime(CLOCK_MONOTONIC, &ts_end);
    double elapsed_ms =
        (ts_end.tv_sec - ts_start.tv_sec) * 1000.0 + (ts_end.tv_nsec - ts_start.tv_nsec) / 1e6;
    result->total_time_ms = (float)elapsed_ms;

    int generated_tokens = result->num_tokens - num_prompt_tokens;
    if (elapsed_ms > 0.0) {
        result->tokens_per_second = (float)(generated_tokens * 1000.0 / elapsed_ms);
    }

    if (model->tokenizer) {
        result->text =
            cml_tokenizer_decode(model->tokenizer, result->token_ids, result->num_tokens);
    } else {
        result->text = NULL;
    }

    LOG_INFO("Generation complete: %d tokens in %.1f ms (%.1f tok/s)", generated_tokens,
             result->total_time_ms, result->tokens_per_second);

    return result;
}

/**
 * Free a generation result's token array and decoded text.
 * @param result (CMLGenerationResult*)
 * @return (void)
 */
void cml_generation_result_free(CMLGenerationResult* result) {
    if (!result)
        return;
    if (result->token_ids)
        cml_free(result->token_ids);
    if (result->text)
        cml_free(result->text);
    if (result->token_logprobs)
        cml_free(result->token_logprobs);
    cml_free(result);
}

/**
 * Clear every layer's KV cache and reset the current sequence position to 0.
 * @param model (CMLLLaMAModel*)
 * @return (void)
 */
void cml_llama_reset(CMLLLaMAModel* model) {
    if (!model)
        return;

    for (int i = 0; i < model->num_layers; i++) {
        if (model->layers[i] && model->layers[i]->kv_cache) {
            cml_kv_cache_reset(model->layers[i]->kv_cache);
        }
    }
    model->current_seq_len = 0;
}

/**
 * Print the config fields and an estimated parameter count to stdout.
 * @param config (const CMLLLaMAConfig*)
 * @return (void)
 */
void cml_llama_print_config(const CMLLLaMAConfig* config) {
    if (!config)
        return;

    int head_dim           = config->hidden_size / config->num_heads;
    int q_params           = config->hidden_size * config->num_heads * head_dim;
    int kv_params          = 2 * config->hidden_size * config->num_kv_heads * head_dim;
    int ffn_params         = 3 * config->hidden_size * config->intermediate_size;
    int layer_params       = q_params + kv_params + ffn_params;
    long long total_params = (long long)config->num_layers * layer_params +
                             (long long)config->vocab_size * config->hidden_size * 2;

    printf("LLaMA Configuration:\n");
    printf("  vocab_size:        %d\n", config->vocab_size);
    printf("  hidden_size:       %d\n", config->hidden_size);
    printf("  intermediate_size: %d\n", config->intermediate_size);
    printf("  num_layers:        %d\n", config->num_layers);
    printf("  num_heads:         %d\n", config->num_heads);
    printf("  num_kv_heads:      %d\n", config->num_kv_heads);
    printf("  head_dim:          %d\n", head_dim);
    printf("  max_seq_len:       %d\n", config->max_seq_len);
    printf("  rope_theta:        %.1f\n", config->rope_theta);
    printf("  rms_norm_eps:      %.1e\n", config->rms_norm_eps);
    printf("  est. parameters:   %.1fB\n", total_params / 1e9);
}
