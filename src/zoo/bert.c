#include "zoo/bert.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "autograd/forward_ops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Config for BERT-Tiny: 2 layers, 2 heads, hidden 128, intermediate 512.
 * @return (BERTConfig)
 */
BERTConfig cml_zoo_bert_config_tiny(void) {
    return (BERTConfig){.vocab_size        = 30522,
                        .n_layer           = 2,
                        .n_head            = 2,
                        .hidden_size       = 128,
                        .intermediate_size = 512,
                        .max_position      = 512};
}

/**
 * Config for BERT-Mini: 4 layers, 4 heads, hidden 256, intermediate 1024.
 * @return (BERTConfig)
 */
BERTConfig cml_zoo_bert_config_mini(void) {
    return (BERTConfig){.vocab_size        = 30522,
                        .n_layer           = 4,
                        .n_head            = 4,
                        .hidden_size       = 256,
                        .intermediate_size = 1024,
                        .max_position      = 512};
}

/**
 * Config for BERT-Small: 4 layers, 8 heads, hidden 512, intermediate 2048.
 * @return (BERTConfig)
 */
BERTConfig cml_zoo_bert_config_small(void) {
    return (BERTConfig){.vocab_size        = 30522,
                        .n_layer           = 4,
                        .n_head            = 8,
                        .hidden_size       = 512,
                        .intermediate_size = 2048,
                        .max_position      = 512};
}

/**
 * Config for BERT-Base: 12 layers, 12 heads, hidden 768, intermediate 3072.
 * @return (BERTConfig)
 */
BERTConfig cml_zoo_bert_config_base(void) {
    return (BERTConfig){.vocab_size        = 30522,
                        .n_layer           = 12,
                        .n_head            = 12,
                        .hidden_size       = 768,
                        .intermediate_size = 3072,
                        .max_position      = 512};
}

/**
 * Config for BERT-Large: 24 layers, 16 heads, hidden 1024, intermediate 4096.
 * @return (BERTConfig)
 */
BERTConfig cml_zoo_bert_config_large(void) {
    return (BERTConfig){.vocab_size        = 30522,
                        .n_layer           = 24,
                        .n_head            = 16,
                        .hidden_size       = 1024,
                        .intermediate_size = 4096,
                        .max_position      = 512};
}

typedef struct {
    Module base;
    MultiHeadAttention* attn;
    LayerNorm* attn_norm;
    Sequential* mlp;
    LayerNorm* mlp_norm;
} BERTEncoderBlock;

/**
 * Post-norm encoder block forward: self-attention + residual + LN, then MLP + residual + LN.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* bert_block_forward(Module* module, Tensor* input) {
    BERTEncoderBlock* block = (BERTEncoderBlock*)module;
    if (!block || !input)
        return NULL;

    Tensor* attn_out = multihead_attention_forward(block->attn, input, input, input, NULL);
    if (!attn_out)
        return NULL;

    Tensor* x = tensor_add(input, attn_out);
    if (!x)
        return NULL;

    x = module_forward((Module*)block->attn_norm, x);
    if (!x)
        return NULL;

    Tensor* mlp_out = module_forward((Module*)block->mlp, x);
    if (!mlp_out)
        return NULL;

    Tensor* y = tensor_add(x, mlp_out);
    if (!y)
        return NULL;

    return module_forward((Module*)block->mlp_norm, y);
}

/**
 * Free a BERT encoder block's attention, MLP and layer norms.
 * @param module (Module*)
 * @return (void)
 */
static void bert_block_free(Module* module) {
    BERTEncoderBlock* block = (BERTEncoderBlock*)module;
    if (!block)
        return;
    if (block->attn)
        module_free((Module*)block->attn);
    if (block->attn_norm)
        module_free((Module*)block->attn_norm);
    if (block->mlp)
        module_free((Module*)block->mlp);
    if (block->mlp_norm)
        module_free((Module*)block->mlp_norm);
    cml_free(block);
}

/**
 * Build one BERT encoder block (MHA + GELU MLP, post-norm) with depth-scaled residual init.
 * @param hidden_size (int)
 * @param n_head (int)
 * @param intermediate_size (int)
 * @param n_layer (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_bert_block(int hidden_size, int n_head, int intermediate_size, int n_layer,
                                 DType dtype, DeviceType device) {
    BERTEncoderBlock* block = cml_malloc(sizeof(BERTEncoderBlock));
    if (!block)
        return NULL;

    if (module_init((Module*)block, "BERTEncoderBlock", bert_block_forward, bert_block_free) != 0) {
        cml_free(block);
        return NULL;
    }

    block->attn = nn_multihead_attention(hidden_size, n_head, 0.0f, dtype, device);

    block->attn_norm = nn_layernorm(hidden_size, 1e-12f, true, dtype, device);

    block->mlp = nn_sequential();
    sequential_add(block->mlp,
                   (Module*)nn_linear(hidden_size, intermediate_size, dtype, device, true));
    sequential_add(block->mlp, (Module*)nn_gelu(false));
    Linear* mlp_proj = nn_linear(intermediate_size, hidden_size, dtype, device, true);
    sequential_add(block->mlp, (Module*)mlp_proj);

    block->mlp_norm = nn_layernorm(hidden_size, 1e-12f, true, dtype, device);

    if (!block->attn || !block->attn_norm || !block->mlp || !block->mlp_norm) {
        module_free((Module*)block);
        return NULL;
    }

    float scale = zoo_residual_scale(n_layer);
    zoo_scale_param(mlp_proj ? mlp_proj->weight : NULL, scale);
    zoo_scale_param(block->attn ? block->attn->W_o : NULL, scale);

    zoo_adopt_params((Module*)block, (Module*)block->attn, "attention");
    zoo_adopt_params((Module*)block, (Module*)block->attn_norm, "attention_norm");
    zoo_adopt_params((Module*)block, (Module*)block->mlp, "mlp");
    zoo_adopt_params((Module*)block, (Module*)block->mlp_norm, "output_norm");

    return (Module*)block;
}

typedef struct {
    Module base;
    Embedding* tok_emb;
    Embedding* pos_emb;
    Embedding* seg_emb;
    LayerNorm* emb_norm;
    ModuleList* layers;
    Linear* pooler;
    int n_layer;
    int hidden_size;
} BERTModel;

/**
 * Forward: token + position + segment-0 embeddings and norm, the encoder stack, then the
 * pooler (tanh(dense(h_CLS))).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* bert_forward(Module* module, Tensor* input) {
    BERTModel* bert = (BERTModel*)module;
    if (!bert || !input)
        return NULL;

    int seq_len = input->shape[input->ndim - 1];
    if (seq_len > bert->pos_emb->num_embeddings) {
        LOG_ERROR("BERT: sequence length %d exceeds max position %d", seq_len,
                  bert->pos_emb->num_embeddings);
        return NULL;
    }

    Tensor* x = module_forward((Module*)bert->tok_emb, input);
    if (!x)
        return NULL;

    Tensor* pos_ids = zoo_position_ids(0, seq_len);
    Tensor* seg_ids = zoo_position_ids(0, seq_len);
    if (!pos_ids || !seg_ids)
        return NULL;
    float* seg_data = (float*)tensor_data_ptr(seg_ids);
    if (!seg_data)
        return NULL;
    for (int i = 0; i < seq_len; i++)
        seg_data[i] = 0.0f;

    Tensor* pos = module_forward((Module*)bert->pos_emb, pos_ids);
    Tensor* seg = module_forward((Module*)bert->seg_emb, seg_ids);
    if (!pos || !seg)
        return NULL;
    x = tensor_add(x, pos);
    if (!x)
        return NULL;
    x = tensor_add(x, seg);
    if (!x)
        return NULL;

    x = module_forward((Module*)bert->emb_norm, x);
    if (!x)
        return NULL;

    for (int i = 0; i < bert->n_layer; i++) {
        Module* layer = module_list_get(bert->layers, i);
        if (!layer)
            return NULL;
        x = module_forward(layer, x);
        if (!x)
            return NULL;
    }

    Tensor* cls = zoo_first_token(x);
    if (!cls)
        return NULL;
    Tensor* pooled = module_forward((Module*)bert->pooler, cls);
    if (!pooled)
        return NULL;
    return tensor_tanh(pooled);
}

/**
 * Free the BERT embeddings, embedding norm, encoder layers and pooler.
 * @param module (Module*)
 * @return (void)
 */
static void bert_free(Module* module) {
    BERTModel* bert = (BERTModel*)module;
    if (!bert)
        return;
    if (bert->tok_emb)
        module_free((Module*)bert->tok_emb);
    if (bert->pos_emb)
        module_free((Module*)bert->pos_emb);
    if (bert->seg_emb)
        module_free((Module*)bert->seg_emb);
    if (bert->emb_norm)
        module_free((Module*)bert->emb_norm);
    if (bert->layers)
        module_free((Module*)bert->layers);
    if (bert->pooler)
        module_free((Module*)bert->pooler);
    cml_free(bert);
}

/**
 * Build a BERT encoder from @p config: token/pos/segment embeddings, N blocks and pooler.
 * @param config (BERTConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_bert_create(BERTConfig* config, DType dtype, DeviceType device) {
    if (!config)
        return NULL;

    BERTModel* bert = cml_malloc(sizeof(BERTModel));
    if (!bert)
        return NULL;

    if (module_init((Module*)bert, "BERT", bert_forward, bert_free) != 0) {
        cml_free(bert);
        return NULL;
    }

    bert->n_layer     = config->n_layer;
    bert->hidden_size = config->hidden_size;

    bert->tok_emb  = nn_embedding(config->vocab_size, config->hidden_size, 0, dtype, device);
    bert->pos_emb  = nn_embedding(config->max_position, config->hidden_size, -1, dtype, device);
    bert->seg_emb  = nn_embedding(2, config->hidden_size, -1, dtype, device);
    bert->emb_norm = nn_layernorm(config->hidden_size, 1e-12f, true, dtype, device);

    bert->layers = nn_module_list();
    for (int i = 0; i < config->n_layer; i++)
        module_list_append(bert->layers, create_bert_block(config->hidden_size, config->n_head,
                                                           config->intermediate_size,
                                                           config->n_layer, dtype, device));

    bert->pooler = nn_linear(config->hidden_size, config->hidden_size, dtype, device, true);

    if (!bert->tok_emb || !bert->pos_emb || !bert->seg_emb || !bert->emb_norm || !bert->layers ||
        !bert->pooler || bert->layers->num_modules != config->n_layer) {
        module_free((Module*)bert);
        return NULL;
    }
    zoo_adopt_params((Module*)bert, (Module*)bert->tok_emb, "word_embeddings");
    zoo_adopt_params((Module*)bert, (Module*)bert->pos_emb, "position_embeddings");
    zoo_adopt_params((Module*)bert, (Module*)bert->seg_emb, "token_type_embeddings");
    zoo_adopt_params((Module*)bert, (Module*)bert->emb_norm, "embeddings_norm");
    zoo_adopt_params((Module*)bert, (Module*)bert->layers, "encoder");
    zoo_adopt_params((Module*)bert, (Module*)bert->pooler, "pooler");

    LOG_INFO("Created BERT (%d layers, %d hidden, %d heads, %d vocab)", config->n_layer,
             config->hidden_size, config->n_head, config->vocab_size);
    return (Module*)bert;
}
