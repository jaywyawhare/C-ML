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

    TEST(module_double_free_safe);
    TEST(module_training_flag);

    return TEST_SUMMARY();
}
