#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "tensor/tensor.h"
#include "nn.h"
#include "alloc/cml_allocator.h"
#include "zoo/zoo.h"
#include "zoo/t5.h"
#include "zoo/rnnt.h"
#include "cml.h"
#include "test_harness.h"
#include <string.h>

static const TensorConfig cpu_f32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * Build a [batch, seq] float id tensor from ids.
 * @param ids (const float*)
 * @param batch (int)
 * @param seq (int)
 * @return (Tensor*)
 */
static Tensor* make_ids(const float* ids, int batch, int seq) {
    int shape[2] = {batch, seq};
    return tensor_from_data(ids, shape, 2, &cpu_f32);
}

/**
 * Seeded uniform [-1, 1) tensor of the given shape.
 * @param shape (int*)
 * @param ndim (int)
 * @param seed (unsigned)
 * @return (Tensor*)
 */
static Tensor* make_input(int* shape, int ndim, unsigned seed) {
    size_t n = 1;
    for (int i = 0; i < ndim; i++)
        n *= (size_t)shape[i];
    float* buf = malloc(n * sizeof(float));
    if (!buf)
        return NULL;
    for (size_t i = 0; i < n; i++) {
        seed   = seed * 1103515245u + 12345u;
        buf[i] = (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
    Tensor* t = tensor_from_data(buf, shape, ndim, &cpu_f32);
    free(buf);
    return t;
}

/**
 * True if out has exactly the given shape and only finite values.
 * @param out (Tensor*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (int)
 */
static int shape_is(Tensor* out, const int* shape, int ndim) {
    if (!out || out->ndim != ndim)
        return 0;
    for (int i = 0; i < ndim; i++)
        if (out->shape[i] != shape[i])
            return 0;
    const float* d = (const float*)tensor_data_ptr(out);
    for (size_t i = 0; d && i < out->numel; i++)
        if (!isfinite(d[i]))
            return 0;
    return d != NULL;
}

/**
 * Copy of a tensor's float data (caller frees), or NULL.
 * @param t (Tensor*)
 * @return (float*)
 */
static float* snapshot(Tensor* t) {
    const float* d = t ? (const float*)tensor_data_ptr(t) : NULL;
    float* copy    = d ? malloc(t->numel * sizeof(float)) : NULL;
    if (copy)
        memcpy(copy, d, t->numel * sizeof(float));
    return copy;
}

/**
 * True if the first n floats of a and b agree within tol.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (size_t)
 * @param tol (float)
 * @return (int)
 */
static int all_near(const float* a, const float* b, size_t n, float tol) {
    if (!a || !b)
        return 0;
    for (size_t i = 0; i < n; i++)
        if (fabsf(a[i] - b[i]) > tol)
            return 0;
    return 1;
}

/**
 * Number of distinct parameter tensors of m whose name ends with suffix.
 * @param m (Module*)
 * @param suffix (const char*)
 * @return (int)
 */
static int count_params_with_suffix(Module* m, const char* suffix) {
    Tensor* seen[256];
    int n       = 0;
    size_t slen = strlen(suffix);
    for (int i = 0; i < m->num_parameters; i++) {
        Parameter* p = m->parameters[i];
        size_t len   = p && p->name ? strlen(p->name) : 0;
        if (len < slen || strcmp(p->name + len - slen, suffix) != 0)
            continue;
        int dup = 0;
        for (int k = 0; k < n; k++)
            dup |= seen[k] == p->tensor;
        if (!dup && n < 256)
            seen[n++] = p->tensor;
    }
    return n;
}

static int test_resnet18(void) {
    Module* m = cml_zoo_resnet18_create(1000, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_resnet34(void) {
    Module* m = cml_zoo_resnet34_create(10, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_free(m);
    return 1;
}

static int test_resnet50(void) {
    Module* m = cml_zoo_resnet50_create(10, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_gpt2_small(void) {
    GPT2Config cfg = cml_zoo_gpt2_config_small();
    Module* m      = cml_zoo_gpt2_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_free(m);
    return 1;
}

static int test_gpt2_configs(void) {
    GPT2Config sm = cml_zoo_gpt2_config_small();
    GPT2Config md = cml_zoo_gpt2_config_medium();
    GPT2Config lg = cml_zoo_gpt2_config_large();
    GPT2Config xl = cml_zoo_gpt2_config_xl();

    if (sm.n_layer >= md.n_layer)
        return 0;
    if (md.n_layer >= lg.n_layer)
        return 0;
    if (lg.n_layer >= xl.n_layer)
        return 0;

    if (sm.n_embd <= 0 || md.n_embd <= 0)
        return 0;
    return 1;
}

static int test_bert_tiny(void) {
    BERTConfig cfg = cml_zoo_bert_config_tiny();
    Module* m      = cml_zoo_bert_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_free(m);
    return 1;
}

static int test_bert_configs(void) {
    BERTConfig tiny  = cml_zoo_bert_config_tiny();
    BERTConfig mini  = cml_zoo_bert_config_mini();
    BERTConfig small = cml_zoo_bert_config_small();
    BERTConfig base  = cml_zoo_bert_config_base();

    if (tiny.hidden_size > mini.hidden_size)
        return 0;
    if (mini.hidden_size > small.hidden_size)
        return 0;
    if (small.hidden_size > base.hidden_size)
        return 0;
    if (base.vocab_size <= 0)
        return 0;
    return 1;
}

static int test_vit_tiny(void) {
    ViTConfig cfg = cml_zoo_vit_config_tiny();
    Module* m     = cml_zoo_vit_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_vit_configs(void) {
    ViTConfig tiny  = cml_zoo_vit_config_tiny();
    ViTConfig small = cml_zoo_vit_config_small();
    ViTConfig base  = cml_zoo_vit_config_base();

    if (tiny.hidden_size > small.hidden_size)
        return 0;
    if (small.hidden_size > base.hidden_size)
        return 0;
    if (base.n_head <= 0)
        return 0;
    return 1;
}

/**
 * Total number of parameter elements in a module tree.
 * @param m Module* - root module
 * @return size_t - summed numel
 */
static size_t count_parameter_elements(Module* m) {
    Parameter** p = NULL;
    int n         = 0;
    size_t total  = 0;
    if (module_collect_parameters(m, &p, &n, true) != 0)
        return 0;
    for (int i = 0; i < n; i++)
        total += p[i]->tensor->numel;
    cml_free(p);
    return total;
}

static int test_convnext_tiny(void) {
    ConvNeXtConfig cfg = cml_zoo_convnext_config_tiny();
    Module* m          = cml_zoo_convnext_create(&cfg, 1000, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    if (count_parameter_elements(m) != 28589128) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_convnext_configs_increasing(void) {
    ConvNeXtConfig tiny  = cml_zoo_convnext_config_tiny();
    ConvNeXtConfig small = cml_zoo_convnext_config_small();
    ConvNeXtConfig base  = cml_zoo_convnext_config_base();

    if (tiny.dims[0] > small.dims[0])
        return 0;
    if (small.dims[0] > base.dims[0])
        return 0;
    return 1;
}

static int test_efficientnet_b0(void) {
    EfficientNetConfig cfg = efficientnet_b0_config(1000);
    Module* m              = cml_zoo_efficientnet_b0(&cfg);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_efficientnet_scaling(void) {
    EfficientNetConfig b0_cfg = efficientnet_b0_config(1000);
    EfficientNetConfig b7_cfg = efficientnet_b7_config(1000);

    if (b7_cfg.width_mult <= b0_cfg.width_mult)
        return 0;
    if (b7_cfg.depth_mult <= b0_cfg.depth_mult)
        return 0;
    return 1;
}

static int test_whisper_tiny(void) {
    WhisperConfig cfg = whisper_tiny_config();
    Module* m         = cml_zoo_whisper(&cfg);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

/**
 * Whisper's attentions match OpenAI/HF: q/v/out projections have biases, k_proj has none.
 * @return (int)
 */
static int test_whisper_key_projection_unbiased(void) {
    WhisperConfig cfg = whisper_tiny_config();
    cfg.n_vocab       = 64;
    Module* m         = cml_zoo_whisper(&cfg);
    if (!m)
        return 0;
    const char* attns[3] = {"encoder.blocks.0.WhisperEncoderBlock.attn",
                            "decoder.blocks.0.WhisperDecoderBlock.attn",
                            "decoder.blocks.0.WhisperDecoderBlock.cross_attn"};
    int ok               = 1;
    char name[128];
    for (int i = 0; i < 3; i++) {
        snprintf(name, sizeof(name), "%s.W_k", attns[i]);
        ok = ok && module_get_parameter(m, name);
        snprintf(name, sizeof(name), "%s.b_q", attns[i]);
        ok = ok && module_get_parameter(m, name);
        snprintf(name, sizeof(name), "%s.b_k", attns[i]);
        ok = ok && !module_get_parameter(m, name);
    }
    module_free(m);
    return ok;
}

static int test_whisper_configs(void) {
    WhisperConfig tiny   = whisper_tiny_config();
    WhisperConfig medium = whisper_medium_config();
    WhisperConfig large  = whisper_large_config();

    if (tiny.n_audio_state >= medium.n_audio_state)
        return 0;
    if (medium.n_audio_state >= large.n_audio_state)
        return 0;
    return 1;
}

static int test_yolov8n(void) {
    YOLOv8Config cfg = yolov8n_config(80);
    Module* m        = cml_zoo_yolov8n(&cfg);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_yolov8_configs(void) {
    YOLOv8Config n = yolov8n_config(80);
    YOLOv8Config s = yolov8s_config(80);
    YOLOv8Config x = yolov8x_config(80);

    if (n.input_size <= 0)
        return 0;
    if (s.input_size != n.input_size)
        return 0;

    if (n.num_classes != 80 || s.num_classes != 80 || x.num_classes != 80)
        return 0;
    return 1;
}

static int test_clip_vit_b32(void) {
    CMLCLIPConfig cfg = cml_zoo_clip_config_vit_b32();
    Module* m         = cml_zoo_clip_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    if (module_get_total_parameters(m) <= 0) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

static int test_clip_configs(void) {
    CMLCLIPConfig b32 = cml_zoo_clip_config_vit_b32();
    CMLCLIPConfig b16 = cml_zoo_clip_config_vit_b16();
    CMLCLIPConfig l14 = cml_zoo_clip_config_vit_l14();

    if (b32.embed_dim <= 0)
        return 0;

    if (l14.vision_dim <= b32.vision_dim)
        return 0;
    (void)b16;
    return 1;
}

static int test_t5_configs(void) {
    T5Config sm = cml_zoo_t5_config_small();
    T5Config ba = cml_zoo_t5_config_base();
    T5Config lg = cml_zoo_t5_config_large();
    if (sm.d_model >= ba.d_model)
        return 0;
    if (ba.d_model >= lg.d_model)
        return 0;
    return 1;
}

/**
 * The T5 bucket function matches values of HF T5Attention._relative_position_bucket
 * (32 buckets, max_distance 128) for both directions.
 * @return (int)
 */
static int test_t5_relative_bucket(void) {
    static const int rels[] = {-300, -128, -127, -100, -64, -33, -32, -31, -20, -16, -12, -9, -8,
                               -7,   -5,   -1,   0,    1,   2,   7,   8,   9,   12,  15,  16, 17,
                               20,   31,   32,   33,   63,  64,  90,  127, 128, 129, 500};
    static const int bi[]   = {15, 15, 15, 15, 14, 12, 12, 11, 10, 10, 9,  8,  8,
                               7,  5,  1,  0,  17, 18, 23, 24, 24, 25, 25, 26, 26,
                               26, 27, 28, 28, 29, 30, 30, 31, 31, 31, 31};
    static const int uni[]  = {31, 31, 31, 30, 26, 21, 21, 21, 17, 16, 12, 9, 8, 7, 5, 1, 0, 0, 0,
                               0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < sizeof(rels) / sizeof(rels[0]); i++) {
        if (cml_zoo_t5_relative_bucket(rels[i], true, 32, 128) != bi[i] ||
            cml_zoo_t5_relative_bucket(rels[i], false, 32, 128) != uni[i]) {
            printf("(rel %d) ", rels[i]);
            return 0;
        }
    }
    return 1;
}

/**
 * Small T5: no linear/norm biases, one relative_attention_bias table per stack, encoder and
 * decoder shapes, determinism, and causal decoding (later targets never change earlier logits).
 * @return (int)
 */
static int test_t5_forward(void) {
    T5Config cfg = {.vocab_size   = 40,
                    .n_layer      = 2,
                    .n_head       = 2,
                    .d_model      = 16,
                    .d_ff         = 32,
                    .max_position = 64,
                    .num_buckets  = 32};
    Module* m    = cml_zoo_t5_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    int ok = count_params_with_suffix(m, "relative_attention_bias") == 2 &&
             count_params_with_suffix(m, "bias") == 2;

    Parameter* table = NULL;
    for (int i = 0; i < m->num_parameters && !table; i++)
        if (strstr(m->parameters[i]->name, "encoder") &&
            strstr(m->parameters[i]->name, "relative_attention_bias"))
            table = m->parameters[i];
    float* tdata = table ? (float*)tensor_data_ptr(table->tensor) : NULL;
    for (size_t i = 0; tdata && i < table->tensor->numel; i++)
        tdata[i] = 0.05f * (float)(i % 7);

    float src[]     = {3, 7, 1, 9, 4, 2, 5, 8, 6, 1};
    float tgt[]     = {1, 2, 3, 4, 5, 6};
    Tensor* ids     = make_ids(src, 2, 5);
    Tensor* t       = make_ids(tgt, 2, 3);
    int enc_shape[] = {2, 5, 16};
    int dec_shape[] = {2, 3, 40};

    Tensor* mem    = t5_encode(m, ids);
    float* mem1    = snapshot(mem);
    Tensor* logits = mem ? t5_decode(m, t, mem) : NULL;
    ok             = ok && shape_is(mem, enc_shape, 3) && shape_is(logits, dec_shape, 3);
    float* l1      = snapshot(logits);

    Tensor* mem2 = t5_encode(m, ids);
    ok           = ok && all_near(mem1, (const float*)tensor_data_ptr(mem2), mem2->numel, 0.0f);

    float tgt2[] = {1, 2, 9, 4, 5, 0};
    Tensor* t2   = make_ids(tgt2, 2, 3);
    Tensor* l2   = t5_decode(m, t2, mem2);
    float* l2d   = snapshot(l2);
    for (int b = 0; ok && b < 2; b++)
        ok = all_near(l1 + (size_t)b * 3 * 40, l2d + (size_t)b * 3 * 40, 2 * 40, 1e-5f) &&
             !all_near(l1 + ((size_t)b * 3 + 2) * 40, l2d + ((size_t)b * 3 + 2) * 40, 40, 1e-6f);

    free(mem1);
    free(l1);
    free(l2d);
    tensor_free(ids);
    tensor_free(t);
    tensor_free(t2);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small GPT-2: tied LM head (no separate lm_head parameter), [B, S, vocab] logits, causality.
 * @return (int)
 */
static int test_gpt2_forward(void) {
    GPT2Config cfg = {.vocab_size = 30, .n_layer = 2, .n_head = 2, .n_embd = 16, .block_size = 8};
    Module* m      = cml_zoo_gpt2_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    int ok      = count_params_with_suffix(m, "lm_head.weight") == 0;
    float a[]   = {1, 5, 7, 2};
    float b[]   = {1, 5, 7, 9};
    Tensor* ia  = make_ids(a, 1, 4);
    Tensor* ib  = make_ids(b, 1, 4);
    int shape[] = {1, 4, 30};
    Tensor* la  = module_forward(m, ia);
    ok          = ok && shape_is(la, shape, 3);
    float* la_d = snapshot(la);
    Tensor* lb  = module_forward(m, ib);
    float* lb_d = snapshot(lb);
    ok = ok && all_near(la_d, lb_d, 3 * 30, 1e-5f) && !all_near(la_d + 90, lb_d + 90, 30, 1e-6f);
    free(la_d);
    free(lb_d);
    tensor_free(ia);
    tensor_free(ib);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small BERT returns a [B, hidden] tanh-pooled output, identical across repeated calls.
 * @return (int)
 */
static int test_bert_forward(void) {
    BERTConfig cfg = {.vocab_size        = 30,
                      .n_layer           = 2,
                      .n_head            = 2,
                      .hidden_size       = 16,
                      .intermediate_size = 32,
                      .max_position      = 16};
    Module* m      = cml_zoo_bert_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    float ids[]  = {2, 4, 6, 8, 1, 3, 5, 7};
    Tensor* in   = make_ids(ids, 2, 4);
    int shape[]  = {2, 16};
    Tensor* out  = module_forward(m, in);
    int ok       = shape_is(out, shape, 2);
    float* first = snapshot(out);
    Tensor* out2 = module_forward(m, in);
    ok           = ok && all_near(first, (const float*)tensor_data_ptr(out2), out2->numel, 0.0f);
    for (size_t i = 0; ok && i < out->numel; i++)
        ok = fabsf(first[i]) <= 1.0f;
    free(first);
    tensor_free(in);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * ResNet-18 on a 32x32 image yields [1, classes] logits and is deterministic in eval mode.
 * @return (int)
 */
static int test_resnet18_forward(void) {
    Module* m = cml_zoo_resnet18_create(10, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    int in_shape[] = {1, 3, 32, 32};
    int shape[]    = {1, 10};
    Tensor* x      = make_input(in_shape, 4, 7);
    Tensor* out    = x ? module_forward(m, x) : NULL;
    int ok         = shape_is(out, shape, 2);
    float* first   = snapshot(out);
    Tensor* out2   = ok ? module_forward(m, x) : NULL;
    ok             = ok && out2 && all_near(first, (const float*)tensor_data_ptr(out2), 10, 0.0f);
    free(first);
    tensor_free(x);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small ViT classifies a 32x32 image into [B, classes] logits.
 * @return (int)
 */
static int test_vit_forward(void) {
    ViTConfig cfg = {.image_size  = 32,
                     .patch_size  = 8,
                     .num_classes = 5,
                     .n_layer     = 2,
                     .n_head      = 2,
                     .hidden_size = 16,
                     .mlp_dim     = 32};
    Module* m     = cml_zoo_vit_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    int in_shape[] = {2, 3, 32, 32};
    int shape[]    = {2, 5};
    Tensor* x      = make_input(in_shape, 4, 11);
    int ok         = shape_is(x ? module_forward(m, x) : NULL, shape, 2);
    tensor_free(x);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small RNN-T forward gives per-batch [B, frames, vocab] first-step joint logits.
 * @return (int)
 */
static int test_rnnt_forward(void) {
    CMLRNNTConfig cfg = {.input_features   = 8,
                         .encoder_layers   = 1,
                         .encoder_dim      = 12,
                         .pred_layers      = 1,
                         .pred_dim         = 6,
                         .joint_dim        = 10,
                         .vocab_size       = 5,
                         .subsample_stride = 2,
                         .subsample_kernel = 3};
    Module* m         = cml_zoo_rnnt_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    int in_shape[] = {2, 8, 10};
    int shape[]    = {2, 5, 5};
    Tensor* x      = make_input(in_shape, 3, 3);
    int ok         = shape_is(x ? module_forward(m, x) : NULL, shape, 3);
    tensor_free(x);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small Whisper: encoder features [B, T/2, d], logits [B, L, vocab], determinism, causal decoder
 * (a later token never changes earlier logits) and audio reaching the logits via cross-attention.
 * @return (int)
 */
static int test_whisper_forward(void) {
    WhisperConfig cfg = {.size          = WHISPER_TINY,
                         .n_mels        = 8,
                         .n_audio_ctx   = 8,
                         .n_audio_state = 16,
                         .n_audio_head  = 2,
                         .n_audio_layer = 2,
                         .n_text_ctx    = 8,
                         .n_text_state  = 16,
                         .n_text_head   = 2,
                         .n_text_layer  = 2,
                         .n_vocab       = 20,
                         .dtype         = DTYPE_FLOAT32,
                         .device        = DEVICE_CPU};
    Module* m         = cml_zoo_whisper(&cfg);
    if (!m)
        return 0;
    module_set_training(m, false);
    int mel_shape[] = {2, 8, 12};
    int enc_shape[] = {2, 6, 16};
    int out_shape[] = {2, 4, 20};
    float ta[]      = {1, 5, 7, 2, 3, 4, 9, 11};
    float tb[]      = {1, 5, 7, 13, 3, 4, 9, 0};
    Tensor* mel     = make_input(mel_shape, 3, 5);
    Tensor* mel2    = make_input(mel_shape, 3, 6);
    Tensor* ida     = make_ids(ta, 2, 4);
    Tensor* idb     = make_ids(tb, 2, 4);

    int ok      = shape_is(cml_whisper_encode(m, mel), enc_shape, 3);
    Tensor* la  = cml_whisper_forward(m, mel, ida);
    ok          = ok && shape_is(la, out_shape, 3);
    float* la_d = snapshot(la);
    Tensor* la2 = cml_whisper_forward(m, mel, ida);
    ok          = ok && la2 && all_near(la_d, (const float*)tensor_data_ptr(la2), la2->numel, 0.0f);
    Tensor* lb  = cml_whisper_forward(m, mel, idb);
    float* lb_d = snapshot(lb);
    for (int b = 0; ok && b < 2; b++)
        ok = all_near(la_d + (size_t)b * 80, lb_d + (size_t)b * 80, 3 * 20, 1e-5f) &&
             !all_near(la_d + (size_t)b * 80 + 60, lb_d + (size_t)b * 80 + 60, 20, 1e-6f);
    Tensor* lc  = cml_whisper_forward(m, mel2, ida);
    float* lc_d = snapshot(lc);
    ok          = ok && lc_d && !all_near(la_d, lc_d, 20, 1e-6f);

    free(la_d);
    free(lb_d);
    free(lc_d);
    tensor_free(mel);
    tensor_free(mel2);
    tensor_free(ida);
    tensor_free(idb);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small SD UNet: noise prediction keeps the latent shape, is deterministic, and depends on both
 * the timestep (time embedding wired) and the text context (cross-attention wired); a 2-step
 * DDIM loop runs through it.
 * @return (int)
 */
static int test_sd_unet_forward(void) {
    UNetConfig cfg = {.in_channels               = 4,
                      .model_channels            = 8,
                      .out_channels              = 4,
                      .num_res_blocks            = 1,
                      .attention_resolutions     = {1, 2},
                      .num_attention_resolutions = 2,
                      .channel_mult              = {1, 2},
                      .num_channel_mult          = 2,
                      .num_heads                 = 2,
                      .context_dim               = 12,
                      .time_embed_dim            = 32,
                      .norm_groups               = 4,
                      .dtype                     = DTYPE_FLOAT32,
                      .device                    = DEVICE_CPU};
    Module* u      = cml_zoo_stable_diffusion_unet(&cfg);
    if (!u)
        return 0;
    module_set_training(u, false);
    int lat_shape[] = {2, 4, 8, 8};
    int ctx_shape[] = {2, 3, 12};
    int one         = 1;
    float t10 = 10.0f, t500 = 500.0f;
    Tensor* lat  = make_input(lat_shape, 4, 21);
    Tensor* ctx  = make_input(ctx_shape, 3, 22);
    Tensor* ctx2 = make_input(ctx_shape, 3, 23);
    Tensor* ta   = tensor_from_data(&t10, &one, 1, &cpu_f32);
    Tensor* tb   = tensor_from_data(&t500, &one, 1, &cpu_f32);

    Tensor* e1  = cml_sd_unet_forward(u, lat, ta, ctx);
    int ok      = shape_is(e1, lat_shape, 4);
    float* e1_d = snapshot(e1);
    size_t n    = e1 ? e1->numel : 0;
    Tensor* e2  = cml_sd_unet_forward(u, lat, ta, ctx);
    ok          = ok && e2 && all_near(e1_d, (const float*)tensor_data_ptr(e2), n, 0.0f);
    Tensor* e3  = cml_sd_unet_forward(u, lat, tb, ctx);
    ok          = ok && e3 && !all_near(e1_d, (const float*)tensor_data_ptr(e3), n, 1e-6f);
    Tensor* e4  = cml_sd_unet_forward(u, lat, ta, ctx2);
    ok          = ok && e4 && !all_near(e1_d, (const float*)tensor_data_ptr(e4), n, 1e-6f);
    ok          = ok && module_forward(u, lat) == NULL;

    CMLSDScheduler* sched = cml_sd_scheduler_create(1000, 0.00085f, 0.012f);
    Tensor* gen           = sched ? cml_sd_generate(u, sched, lat, ctx, 2) : NULL;
    ok                    = ok && shape_is(gen, lat_shape, 4);

    free(e1_d);
    tensor_free(gen);
    cml_sd_scheduler_free(sched);
    tensor_free(lat);
    tensor_free(ctx);
    tensor_free(ctx2);
    tensor_free(ta);
    tensor_free(tb);
    module_free(u);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small SD VAE: encode gives [B, z, H/2, W/2] mean and clamped logvar, decode maps a latent back
 * to [B, 3, H, W], and the module forward reconstructs deterministically.
 * @return (int)
 */
static int test_sd_vae_forward(void) {
    VAEConfig cfg = {.latent_channels = 4,
                     .image_channels  = 3,
                     .block_channels  = {8, 16},
                     .num_levels      = 2,
                     .num_res_blocks  = 1,
                     .norm_groups     = 4,
                     .dtype           = DTYPE_FLOAT32,
                     .device          = DEVICE_CPU};
    Module* v     = cml_zoo_stable_diffusion_vae(&cfg);
    if (!v)
        return 0;
    module_set_training(v, false);
    int img_shape[] = {1, 3, 8, 8};
    int lat_shape[] = {1, 4, 4, 4};
    Tensor* img     = make_input(img_shape, 4, 31);
    Tensor* lat     = make_input(lat_shape, 4, 32);
    Tensor* logvar  = NULL;
    Tensor* mean    = cml_sd_vae_encode(v, img, &logvar);
    int ok          = shape_is(mean, lat_shape, 4) && shape_is(logvar, lat_shape, 4);
    const float* lv = ok ? (const float*)tensor_data_ptr(logvar) : NULL;
    for (size_t i = 0; lv && i < logvar->numel; i++)
        ok = ok && lv[i] >= -30.0f && lv[i] <= 20.0f;
    ok          = ok && shape_is(cml_sd_vae_decode(v, lat), img_shape, 4);
    Tensor* r1  = module_forward(v, img);
    ok          = ok && shape_is(r1, img_shape, 4);
    float* r1_d = snapshot(r1);
    Tensor* r2  = module_forward(v, img);
    ok          = ok && r2 && all_near(r1_d, (const float*)tensor_data_ptr(r2), r2->numel, 0.0f);
    free(r1_d);
    tensor_free(img);
    tensor_free(lat);
    module_free(v);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small SD CLIP text encoder: per-token context [B, S, D] with causal attention.
 * @return (int)
 */
static int test_sd_text_encoder_forward(void) {
    CLIPConfig cfg = {.vocab_size     = 30,
                      .embed_dim      = 16,
                      .num_heads      = 2,
                      .num_layers     = 2,
                      .max_seq_len    = 8,
                      .projection_dim = 16,
                      .dtype          = DTYPE_FLOAT32,
                      .device         = DEVICE_CPU};
    Module* te     = cml_zoo_stable_diffusion_clip(&cfg);
    if (!te)
        return 0;
    module_set_training(te, false);
    float a[]   = {1, 5, 7, 2};
    float b[]   = {1, 5, 7, 9};
    Tensor* ia  = make_ids(a, 1, 4);
    Tensor* ib  = make_ids(b, 1, 4);
    int shape[] = {1, 4, 16};
    Tensor* ha  = module_forward(te, ia);
    int ok      = shape_is(ha, shape, 3);
    float* ha_d = snapshot(ha);
    float* hb_d = snapshot(module_forward(te, ib));
    ok = ok && all_near(ha_d, hb_d, 3 * 16, 1e-5f) && !all_near(ha_d + 48, hb_d + 48, 16, 1e-6f);
    free(ha_d);
    free(hb_d);
    tensor_free(ia);
    tensor_free(ib);
    module_free(te);
    cml_reset_ir_context();
    return ok;
}

/**
 * Total element count of a module's (re-exported) parameters.
 * @param m (Module*)
 * @return (long long)
 */
static long long param_numel(Module* m) {
    long long n = 0;
    for (int i = 0; m && i < m->num_parameters; i++)
        n += (long long)m->parameters[i]->tensor->numel;
    return n;
}

/**
 * True if parameter @p name exists with the 4-D shape (a, b, c, d).
 * @param m (Module*)
 * @param name (const char*)
 * @param a (int)
 * @param b (int)
 * @param c (int)
 * @param d (int)
 * @return (int)
 */
static int param_shape4(Module* m, const char* name, int a, int b, int c, int d) {
    Parameter* p = module_get_parameter(m, name);
    if (!p || !p->tensor || p->tensor->ndim != 4)
        return 0;
    const int* s = p->tensor->shape;
    return s[0] == a && s[1] == b && s[2] == c && s[3] == d;
}

static int test_yolov8_param_counts(void) {
    YOLOv8Config cfg = yolov8n_config(80);
    Module* n        = cml_zoo_yolov8n(&cfg);
    Module* s        = cml_zoo_yolov8s(&cfg);
    int ok           = param_numel(n) == 3157184LL && param_numel(s) == 11166544LL;
    module_free(n);
    module_free(s);
    return ok;
}

static int test_yolov8_c2f_sppf_detect_channels(void) {
    YOLOv8Config cfg = yolov8n_config(80);
    Module* m        = cml_zoo_yolov8n(&cfg);
    int ok           = m && param_shape4(m, "model.2.cv1.conv.weight", 32, 32, 1, 1) &&
             param_shape4(m, "model.2.m.0.cv1.conv.weight", 16, 16, 3, 3) &&
             param_shape4(m, "model.2.cv2.conv.weight", 32, 48, 1, 1) &&
             param_shape4(m, "model.4.cv2.conv.weight", 64, 128, 1, 1) &&
             param_shape4(m, "model.9.cv1.conv.weight", 128, 256, 1, 1) &&
             param_shape4(m, "model.9.cv2.conv.weight", 256, 512, 1, 1) &&
             param_shape4(m, "model.12.cv1.conv.weight", 128, 384, 1, 1) &&
             param_shape4(m, "model.21.cv1.conv.weight", 256, 384, 1, 1) &&
             param_shape4(m, "model.22.cv2.2.0.conv.weight", 64, 256, 3, 3) &&
             param_shape4(m, "model.22.cv2.0.2.weight", 64, 64, 1, 1) &&
             param_shape4(m, "model.22.cv3.0.2.weight", 80, 80, 1, 1) &&
             !module_get_parameter(m, "model.4.m.2.cv1.conv.weight");
    module_free(m);
    return ok;
}

static int test_yolov8_forward_levels(void) {
    YOLOv8Config cfg = yolov8n_config(3);
    Module* m        = cml_zoo_yolov8n(&cfg);
    if (!m)
        return 0;
    module_set_training(m, false);
    int in_shape[] = {2, 3, 64, 64}, bad_shape[] = {1, 3, 48, 48};
    int s0[] = {2, 67, 8, 8}, s1[] = {2, 67, 4, 4}, s2[] = {2, 67, 2, 2}, so[] = {2, 67, 84};
    Tensor* x   = make_input(in_shape, 4, 7);
    Tensor* bad = make_input(bad_shape, 4, 7);
    Tensor* lv[3];
    int ok   = cml_zoo_yolov8_forward_levels(m, x, lv) == 0;
    int held = ok ? 3 : 0;
    for (int i = 0; i < held; i++) {
        lv[i]->ref_count++;
        tensor_pin(lv[i]);
    }
    ok        = ok && shape_is(lv[0], s0, 4) && shape_is(lv[1], s1, 4) && shape_is(lv[2], s2, 4);
    Tensor* a = ok ? module_forward(m, x) : NULL;
    ok        = ok && shape_is(a, so, 3);
    Tensor* b = ok ? module_forward(m, x) : NULL;
    ok        = ok && shape_is(b, so, 3) &&
         memcmp(tensor_data_ptr(a), tensor_data_ptr(b), a->numel * sizeof(float)) == 0;
    const float* ad = ok ? (const float*)tensor_data_ptr(a) : NULL;
    const float* l0 = ok ? (const float*)tensor_data_ptr(lv[0]) : NULL;
    const float* l2 = ok ? (const float*)tensor_data_ptr(lv[2]) : NULL;
    for (int n = 0; ok && n < 2; n++) {
        for (int ch = 0; ch < 67; ch++) {
            const float* row = ad + ((size_t)n * 67 + ch) * 84;
            ok               = ok && fabsf(row[0] - l0[(n * 67 + ch) * 64]) < 1e-4f &&
                 fabsf(row[83] - l2[(n * 67 + ch) * 4 + 3]) < 1e-4f;
        }
    }
    for (int i = 0; i < held; i++)
        tensor_release(lv[i]);
    ok = ok && cml_zoo_yolov8_forward_levels(m, bad, lv) != 0;
    tensor_free(x);
    tensor_free(bad);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

/**
 * Small Mask R-CNN config for tests: 4 classes, 16 FPN channels, 32-wide box head.
 * @return (MaskRCNNConfig)
 */
static MaskRCNNConfig small_mask_rcnn(void) {
    MaskRCNNConfig cfg      = cml_zoo_mask_rcnn_default_config();
    cfg.num_classes         = 4;
    cfg.fpn_channels        = 16;
    cfg.representation_size = 32;
    cfg.rpn_pre_nms_top_n   = 50;
    cfg.rpn_post_nms_top_n  = 20;
    cfg.detections_per_img  = 5;
    return cfg;
}

/**
 * Structural checks on detections of a [2, 3, 64, 64] batch with 4 classes and 28x28 masks.
 * @param d (const MaskRCNNDetections*)
 * @return (int)
 */
static int detections_valid(const MaskRCNNDetections* d) {
    int N = d->num_detections;
    if (N <= 0 || N > 10)
        return 0;
    int s4[] = {N, 4}, s1[] = {N}, sm[] = {N, 1, 28, 28};
    if (!shape_is(d->boxes, s4, 2) || !shape_is(d->scores, s1, 1) || !shape_is(d->labels, s1, 1) ||
        !shape_is(d->image_ids, s1, 1) || !shape_is(d->masks, sm, 4))
        return 0;
    const float* bx = (const float*)tensor_data_ptr(d->boxes);
    const float* sc = (const float*)tensor_data_ptr(d->scores);
    const float* lb = (const float*)tensor_data_ptr(d->labels);
    const float* id = (const float*)tensor_data_ptr(d->image_ids);
    const float* mk = (const float*)tensor_data_ptr(d->masks);
    for (int i = 0; i < N; i++) {
        const float* b = bx + i * 4;
        if (!(b[0] >= 0 && b[1] >= 0 && b[2] <= 64 && b[3] <= 64 && b[2] > b[0] && b[3] > b[1]))
            return 0;
        if (!(sc[i] > 0.05f && sc[i] <= 1.0f) || (lb[i] != 1 && lb[i] != 2 && lb[i] != 3))
            return 0;
        if ((id[i] != 0 && id[i] != 1) || (i > 0 && id[i] < id[i - 1]))
            return 0;
        if (i > 0 && id[i] == id[i - 1] && sc[i] > sc[i - 1])
            return 0;
    }
    for (int i = 0; i < N * 28 * 28; i++)
        if (!(mk[i] >= 0.0f && mk[i] <= 1.0f))
            return 0;
    return 1;
}

static int test_mask_rcnn_detect(void) {
    MaskRCNNConfig cfg = small_mask_rcnn();
    Module* m          = cml_zoo_mask_rcnn_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, false);
    int in_shape[] = {2, 3, 64, 64};
    Tensor* x      = make_input(in_shape, 4, 11);
    MaskRCNNDetections d1, d2;
    int ok = cml_zoo_mask_rcnn_detect(m, x, &d1) == 0 && detections_valid(&d1);
    ok = ok && cml_zoo_mask_rcnn_detect(m, x, &d2) == 0 && d2.num_detections == d1.num_detections;
    Tensor* pairs[5][2] = {{d1.boxes, d2.boxes},
                           {d1.scores, d2.scores},
                           {d1.labels, d2.labels},
                           {d1.image_ids, d2.image_ids},
                           {d1.masks, d2.masks}};
    for (int i = 0; ok && i < 5; i++)
        ok = memcmp(tensor_data_ptr(pairs[i][0]), tensor_data_ptr(pairs[i][1]),
                    pairs[i][0]->numel * sizeof(float)) == 0;

    Tensor* packed = ok ? module_forward(m, x) : NULL;
    int ps[]       = {d1.num_detections, 7 + 28 * 28};
    ok             = ok && shape_is(packed, ps, 2);
    if (ok) {
        const float* row = (const float*)tensor_data_ptr(packed);
        const float* bx  = (const float*)tensor_data_ptr(d1.boxes);
        const float* mk  = (const float*)tensor_data_ptr(d1.masks);
        ok               = row[1] == bx[0] && row[4] == bx[3] && row[7] == mk[0] && row[6] >= 1.0f;
    }
    tensor_free(packed);

    module_set_training(m, true);
    MaskRCNNDetections d3;
    ok = ok && cml_zoo_mask_rcnn_detect(m, x, &d3) != 0 && d3.num_detections == 0;

    cml_zoo_mask_rcnn_detections_free(&d1);
    cml_zoo_mask_rcnn_detections_free(&d2);
    tensor_free(x);
    module_free(m);
    cml_reset_ir_context();
    return ok;
}

static int test_mask_rcnn_rejects_bad_anchors(void) {
    MaskRCNNConfig cfg = small_mask_rcnn();
    cfg.num_anchors    = 4;
    Module* m          = cml_zoo_mask_rcnn_create(&cfg, DTYPE_FLOAT32, DEVICE_CPU);
    module_free(m);
    return m == NULL;
}

static int test_module_double_free_safe(void) {
    module_free(NULL);
    return 1;
}

static int test_module_training_flag(void) {
    Module* m = cml_zoo_resnet18_create(10, DTYPE_FLOAT32, DEVICE_CPU);
    if (!m)
        return 0;
    module_set_training(m, true);
    if (!module_is_training(m)) {
        module_free(m);
        return 0;
    }
    module_set_training(m, false);
    if (module_is_training(m)) {
        module_free(m);
        return 0;
    }
    module_free(m);
    return 1;
}

int main(void) {
    printf("Zoo Model Instantiation Tests\n");

    TEST(resnet18);
    TEST(resnet34);
    TEST(resnet50);

    TEST(gpt2_small);
    TEST(gpt2_configs);

    TEST(bert_tiny);
    TEST(bert_configs);

    TEST(vit_tiny);
    TEST(vit_configs);

    TEST(convnext_tiny);
    TEST(convnext_configs_increasing);

    TEST(efficientnet_b0);
    TEST(efficientnet_scaling);

    TEST(whisper_tiny);
    TEST(whisper_configs);
    TEST(whisper_key_projection_unbiased);

    TEST(yolov8n);
    TEST(yolov8_configs);

    TEST(clip_vit_b32);
    TEST(clip_configs);

    TEST(t5_configs);
    TEST(t5_relative_bucket);
    TEST(t5_forward);
    TEST(gpt2_forward);
    TEST(bert_forward);
    TEST(resnet18_forward);
    TEST(vit_forward);
    TEST(rnnt_forward);
    TEST(whisper_forward);
    TEST(sd_unet_forward);
    TEST(sd_vae_forward);
    TEST(sd_text_encoder_forward);

    TEST(yolov8_param_counts);
    TEST(yolov8_c2f_sppf_detect_channels);
    TEST(yolov8_forward_levels);
    TEST(mask_rcnn_detect);
    TEST(mask_rcnn_rejects_bad_anchors);

    TEST(module_double_free_safe);
    TEST(module_training_flag);

    return TEST_SUMMARY();
}
