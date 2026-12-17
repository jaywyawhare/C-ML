#include "cml.h"
#include "core/safetensors.h"
#include "zoo/zoo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_KEYS 64

typedef struct {
    char key[64];
    int value;
} ConfigEntry;

static ConfigEntry g_cfg[MAX_KEYS];
static int g_ncfg;

/**
 * Read "key value" integer lines from @p path into the global config table.
 * @param path (const char*)
 * @return (int)
 */
static int config_read(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    while (g_ncfg < MAX_KEYS && fscanf(f, "%63s %d", g_cfg[g_ncfg].key, &g_cfg[g_ncfg].value) == 2)
        g_ncfg++;
    fclose(f);
    return 0;
}

/**
 * Integer config value for @p key; exits if absent.
 * @param key (const char*)
 * @return (int)
 */
static int cfg(const char* key) {
    for (int i = 0; i < g_ncfg; i++)
        if (strcmp(g_cfg[i].key, key) == 0)
            return g_cfg[i].value;
    fprintf(stderr, "config key '%s' missing\n", key);
    exit(2);
}

/**
 * Build the zoo model named @p model from the config table.
 * @param model (const char*)
 * @return (Module*)
 */
static Module* build(const char* model) {
    if (strcmp(model, "gpt2") == 0) {
        GPT2Config c = {.vocab_size = cfg("vocab_size"),
                        .n_layer    = cfg("n_layer"),
                        .n_head     = cfg("n_head"),
                        .n_embd     = cfg("n_embd"),
                        .block_size = cfg("block_size")};
        return cml_zoo_gpt2_create(&c, DTYPE_FLOAT32, DEVICE_CPU);
    }
    if (strcmp(model, "bert") == 0) {
        BERTConfig c = {.vocab_size        = cfg("vocab_size"),
                        .n_layer           = cfg("n_layer"),
                        .n_head            = cfg("n_head"),
                        .hidden_size       = cfg("hidden_size"),
                        .intermediate_size = cfg("intermediate_size"),
                        .max_position      = cfg("max_position")};
        return cml_zoo_bert_create(&c, DTYPE_FLOAT32, DEVICE_CPU);
    }
    if (strcmp(model, "t5") == 0) {
        T5Config c = {.vocab_size   = cfg("vocab_size"),
                      .n_layer      = cfg("n_layer"),
                      .n_head       = cfg("n_head"),
                      .d_model      = cfg("d_model"),
                      .d_ff         = cfg("d_ff"),
                      .max_position = cfg("max_position"),
                      .num_buckets  = cfg("num_buckets")};
        return cml_zoo_t5_create(&c, DTYPE_FLOAT32, DEVICE_CPU);
    }
    if (strcmp(model, "whisper") == 0) {
        WhisperConfig c = whisper_tiny_config();
        c.n_mels        = cfg("n_mels");
        c.n_audio_ctx   = cfg("n_audio_ctx");
        c.n_audio_state = cfg("n_state");
        c.n_text_state  = cfg("n_state");
        c.n_audio_head  = cfg("n_audio_head");
        c.n_text_head   = cfg("n_text_head");
        c.n_audio_layer = cfg("n_audio_layer");
        c.n_text_layer  = cfg("n_text_layer");
        c.n_text_ctx    = cfg("n_text_ctx");
        c.n_vocab       = cfg("n_vocab");
        return cml_zoo_whisper(&c);
    }
    if (strcmp(model, "clip") == 0) {
        CMLCLIPConfig c = {.image_size    = cfg("image_size"),
                           .patch_size    = cfg("patch_size"),
                           .vision_layers = cfg("vision_layers"),
                           .vision_heads  = cfg("vision_heads"),
                           .vision_dim    = cfg("vision_dim"),
                           .text_layers   = cfg("text_layers"),
                           .text_heads    = cfg("text_heads"),
                           .text_dim      = cfg("text_dim"),
                           .vocab_size    = cfg("vocab_size"),
                           .max_text_len  = cfg("max_text_len"),
                           .embed_dim     = cfg("embed_dim")};
        return cml_zoo_clip_create(&c, DTYPE_FLOAT32, DEVICE_CPU);
    }
    fprintf(stderr, "unknown model '%s'\n", model);
    return NULL;
}

/**
 * Copy every model parameter from @p path by exact name; fails on a missing, misshapen or unused
 * key.
 * @param m (Module*)
 * @param path (const char*)
 * @return (int)
 */
static int load_strict(Module* m, const char* path) {
    SafeTensorsContext* ctx = safetensors_open_read(path);
    if (!ctx)
        return -1;
    int rc = 0;
    for (int i = 0; i < m->num_parameters; i++) {
        Parameter* p = m->parameters[i];
        Tensor* src  = safetensors_read_tensor(ctx, p->name);
        if (!src) {
            fprintf(stderr, "missing weight '%s'\n", p->name);
            rc = -1;
            continue;
        }
        Tensor* dst = p->tensor;
        tensor_ensure_executed(dst);
        bool same = src->ndim == dst->ndim && src->dtype == dst->dtype;
        for (int d = 0; same && d < dst->ndim; d++)
            same = src->shape[d] == dst->shape[d];
        if (!same || !tensor_data_ptr(dst)) {
            fprintf(stderr, "shape mismatch for '%s'\n", p->name);
            rc = -1;
        } else {
            memcpy(tensor_data_ptr(dst), tensor_data_ptr(src), dst->numel * sizeof(float));
        }
        tensor_free(src);
    }
    int n = safetensors_get_num_tensors(ctx);
    for (int i = 0; i < n; i++) {
        const char* name = safetensors_get_tensor_name(ctx, i);
        if (!module_get_parameter(m, name)) {
            fprintf(stderr, "unused weight '%s'\n", name);
            rc = -1;
        }
    }
    safetensors_close(ctx);
    return rc;
}

/**
 * Write an executed copy of @p t under @p name; -1 if @p t is NULL.
 * @param out (SafeTensorsContext*)
 * @param name (const char*)
 * @param t (Tensor*)
 * @return (int)
 */
static int emit(SafeTensorsContext* out, const char* name, Tensor* t) {
    if (!t || tensor_ensure_executed(t) != 0) {
        fprintf(stderr, "forward for '%s' failed\n", name);
        return -1;
    }
    return safetensors_write_tensor(out, name, t);
}

/**
 * Write T5 relative buckets for rel in [-300, 300] (bidirectional and causal) under @p out.
 * @param out (SafeTensorsContext*)
 * @return (int)
 */
static int emit_t5_buckets(SafeTensorsContext* out) {
    int n = 601, shape[2] = {2, n};
    float* data = malloc(2 * (size_t)n * sizeof(float));
    if (!data)
        return -1;
    for (int i = 0; i < n; i++) {
        data[i]     = (float)cml_zoo_t5_relative_bucket(i - 300, true, cfg("num_buckets"), 128);
        data[n + i] = (float)cml_zoo_t5_relative_bucket(i - 300, false, cfg("num_buckets"), 128);
    }
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_from_data(data, shape, 2, &tc);
    free(data);
    int rc = emit(out, "buckets", t);
    tensor_free(t);
    return rc;
}

/**
 * Run @p model on the inputs and write its outputs to @p out.
 * @param model (const char*)
 * @param m (Module*)
 * @param in (SafeTensorsContext*)
 * @param out (SafeTensorsContext*)
 * @return (int)
 */
static int run(const char* model, Module* m, SafeTensorsContext* in, SafeTensorsContext* out) {
    Tensor* ids = safetensors_read_tensor(in, "ids");
    int rc      = 0;
    if (strcmp(model, "gpt2") == 0) {
        rc = emit(out, "logits", module_forward(m, ids));
    } else if (strcmp(model, "bert") == 0) {
        rc = emit(out, "pooled", module_forward(m, ids));
    } else if (strcmp(model, "t5") == 0) {
        Tensor* dec = safetensors_read_tensor(in, "dec_ids");
        Tensor* mem = t5_encode(m, ids);
        rc          = emit(out, "encoder", mem);
        rc |= emit(out, "logits", mem ? t5_decode(m, dec, mem) : NULL);
        rc |= emit_t5_buckets(out);
        tensor_free(dec);
    } else if (strcmp(model, "whisper") == 0) {
        Tensor* mel = safetensors_read_tensor(in, "mel");
        Tensor* enc = cml_whisper_encode(m, mel);
        rc          = emit(out, "encoder", enc);
        rc |= emit(out, "logits", enc ? cml_whisper_decode(m, ids, enc) : NULL);
        tensor_free(mel);
    } else if (strcmp(model, "clip") == 0) {
        Tensor* pixels = safetensors_read_tensor(in, "pixels");
        rc             = emit(out, "image_embeds", clip_encode_image(m, pixels));
        rc |= emit(out, "text_embeds", clip_encode_text(m, ids));
        tensor_free(pixels);
    }
    tensor_free(ids);
    return rc;
}

/**
 * parity_lang <model> <dir> [names]: build the zoo model from dir/config.txt, then either list
 * its parameter names and shapes or load dir/weights.safetensors, run dir/inputs.safetensors and
 * write dir/cml_out.safetensors.
 * @param argc (int)
 * @param argv (char**)
 * @return (int)
 */
int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <gpt2|bert|t5|whisper|clip> <dir> [names]\n", argv[0]);
        return 2;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.txt", argv[2]);
    if (config_read(path) != 0)
        return 2;
    cml_init();
    Module* m = build(argv[1]);
    if (!m)
        return 1;
    module_set_training(m, false);
    int rc = 0;
    if (argc > 3 && strcmp(argv[3], "names") == 0) {
        for (int i = 0; i < m->num_parameters; i++) {
            Tensor* t = m->parameters[i]->tensor;
            printf("%s", m->parameters[i]->name);
            for (int d = 0; d < t->ndim; d++)
                printf(" %d", t->shape[d]);
            printf("\n");
        }
    } else {
        snprintf(path, sizeof(path), "%s/weights.safetensors", argv[2]);
        rc = load_strict(m, path);
        snprintf(path, sizeof(path), "%s/inputs.safetensors", argv[2]);
        SafeTensorsContext* in = rc == 0 ? safetensors_open_read(path) : NULL;
        snprintf(path, sizeof(path), "%s/cml_out.safetensors", argv[2]);
        SafeTensorsContext* out = in ? safetensors_open_write(path) : NULL;
        rc                      = out ? run(argv[1], m, in, out) : -1;
        if (in)
            safetensors_close(in);
        if (out)
            safetensors_close(out);
    }
    module_free(m);
    cml_cleanup();
    return rc == 0 ? 0 : 1;
}
