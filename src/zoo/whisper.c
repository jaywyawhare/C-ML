#include "zoo/whisper.h"
#include "zoo/zoo.h"
#include "nn.h"
#include "nn/layers.h"
#include "nn/model_io.h"
#include "cml.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "ops/uops.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define WHISPER_N_FFT 400
#define WHISPER_HOP 160
#define WHISPER_SAMPLE_RATE 16000

/**
 * Convert a frequency in Hz to the Slaney mel scale (librosa default, htk=False).
 * @param hz (float)
 * @return (float)
 */
static float hz_to_mel(float hz) {
    const float f_sp = 200.0f / 3.0f, min_log_hz = 1000.0f;
    const float logstep = logf(6.4f) / 27.0f;
    if (hz < min_log_hz)
        return hz / f_sp;
    return min_log_hz / f_sp + logf(hz / min_log_hz) / logstep;
}
/**
 * Convert a Slaney mel-scale value back to frequency in Hz.
 * @param mel (float)
 * @return (float)
 */
static float mel_to_hz(float mel) {
    const float f_sp = 200.0f / 3.0f, min_log_hz = 1000.0f;
    const float min_log_mel = min_log_hz / f_sp, logstep = logf(6.4f) / 27.0f;
    if (mel < min_log_mel)
        return f_sp * mel;
    return min_log_hz * expf(logstep * (mel - min_log_mel));
}

/**
 * Compute the Whisper log-mel spectrogram for @p audio: STFT with a Hann window, triangular
 * mel filterbank, log10 and normalization. Returns an [n_mels, frames] CPU float tensor.
 * @param audio (const float*)
 * @param num_samples (int)
 * @param n_mels (int)
 * @return (Tensor*)
 */
Tensor* cml_whisper_log_mel(const float* audio, int num_samples, int n_mels) {
    if (!audio || num_samples < WHISPER_N_FFT || n_mels <= 0) {
        LOG_ERROR("cml_whisper_log_mel: need at least %d samples", WHISPER_N_FFT);
        return NULL;
    }

    int n_fft  = WHISPER_N_FFT;
    int n_bins = n_fft / 2 + 1;
    int half   = n_fft / 2;
    int frames = num_samples / WHISPER_HOP;

    float* window = (float*)cml_malloc((size_t)n_fft * sizeof(float));
    float* re     = (float*)cml_malloc((size_t)n_fft * sizeof(float));
    float* im     = (float*)cml_malloc((size_t)n_fft * sizeof(float));
    float* power  = (float*)cml_malloc((size_t)frames * (size_t)n_bins * sizeof(float));
    if (!window || !re || !im || !power) {
        cml_free(window);
        cml_free(re);
        cml_free(im);
        cml_free(power);
        return NULL;
    }
    for (int i = 0; i < n_fft; i++)
        window[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)n_fft));

    for (int t = 0; t < frames; t++) {
        for (int i = 0; i < n_fft; i++) {
            long k = (long)t * WHISPER_HOP + i - half;
            if (k < 0)
                k = -k;
            else if (k >= num_samples)
                k = 2L * (num_samples - 1) - k;
            re[i] = audio[k] * window[i];
            im[i] = 0.0f;
        }
        if (cml_fft_1d(re, im, n_fft, 0) != 0) {
            cml_free(window);
            cml_free(re);
            cml_free(im);
            cml_free(power);
            return NULL;
        }
        for (int b = 0; b < n_bins; b++)
            power[(size_t)t * n_bins + b] = re[b] * re[b] + im[b] * im[b];
    }
    cml_free(window);
    cml_free(re);
    cml_free(im);

    float mel_lo   = hz_to_mel(0.0f);
    float mel_hi   = hz_to_mel((float)WHISPER_SAMPLE_RATE / 2.0f);
    float* centers = (float*)cml_malloc((size_t)(n_mels + 2) * sizeof(float));
    if (!centers) {
        cml_free(power);
        return NULL;
    }
    for (int m = 0; m < n_mels + 2; m++) {
        float mel  = mel_lo + (mel_hi - mel_lo) * (float)m / (float)(n_mels + 1);
        centers[m] = mel_to_hz(mel);
    }
    float bin_hz = (float)WHISPER_SAMPLE_RATE / (float)n_fft;

    int mel_shape[2] = {n_mels, frames};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* mel = tensor_empty(mel_shape, 2, &cfg);
    if (!mel) {
        cml_free(power);
        cml_free(centers);
        return NULL;
    }
    float* mdata = (float*)tensor_data_ptr(mel);

    float log_max = -1e30f;
    for (int m = 0; m < n_mels; m++) {
        float f0 = centers[m], f1 = centers[m + 1], f2 = centers[m + 2];
        float enorm = f2 > f0 ? 2.0f / (f2 - f0) : 0.0f;
        for (int t = 0; t < frames; t++) {
            float acc = 0.0f;
            for (int b = 0; b < n_bins; b++) {
                float f     = (float)b * bin_hz;
                float lower = f1 > f0 ? (f - f0) / (f1 - f0) : 0.0f;
                float upper = f2 > f1 ? (f2 - f) / (f2 - f1) : 0.0f;
                float w     = lower < upper ? lower : upper;
                if (w > 0.0f)
                    acc += w * enorm * power[(size_t)t * n_bins + b];
            }
            float v                       = log10f(acc > 1e-10f ? acc : 1e-10f);
            mdata[(size_t)m * frames + t] = v;
            if (v > log_max)
                log_max = v;
        }
    }
    cml_free(power);
    cml_free(centers);

    float floor_v = log_max - 8.0f;
    for (size_t i = 0; i < (size_t)n_mels * (size_t)frames; i++) {
        float v  = mdata[i] < floor_v ? floor_v : mdata[i];
        mdata[i] = (v + 4.0f) / 4.0f;
    }

    mel->is_executed = true;
    return mel;
}

/**
 * Whisper-tiny config: 80 mels, 384-dim, 6 heads, 4 encoder + 4 decoder layers.
 * @return (WhisperConfig)
 */
WhisperConfig whisper_tiny_config(void) {
    WhisperConfig cfg = {.size          = WHISPER_TINY,
                         .n_mels        = 80,
                         .n_audio_ctx   = 1500,
                         .n_audio_state = 384,
                         .n_audio_head  = 6,
                         .n_audio_layer = 4,
                         .n_text_ctx    = 448,
                         .n_text_state  = 384,
                         .n_text_head   = 6,
                         .n_text_layer  = 4,
                         .n_vocab       = 51865,
                         .dtype         = DTYPE_FLOAT32,
                         .device        = DEVICE_CPU};
    return cfg;
}

/**
 * Whisper-base config: 80 mels, 512-dim, 8 heads, 6 encoder + 6 decoder layers.
 * @return (WhisperConfig)
 */
WhisperConfig whisper_base_config(void) {
    WhisperConfig cfg = {.size          = WHISPER_BASE,
                         .n_mels        = 80,
                         .n_audio_ctx   = 1500,
                         .n_audio_state = 512,
                         .n_audio_head  = 8,
                         .n_audio_layer = 6,
                         .n_text_ctx    = 448,
                         .n_text_state  = 512,
                         .n_text_head   = 8,
                         .n_text_layer  = 6,
                         .n_vocab       = 51865,
                         .dtype         = DTYPE_FLOAT32,
                         .device        = DEVICE_CPU};
    return cfg;
}

/**
 * Whisper-small config: 80 mels, 768-dim, 12 heads, 12 encoder + 12 decoder layers.
 * @return (WhisperConfig)
 */
WhisperConfig whisper_small_config(void) {
    WhisperConfig cfg = {.size          = WHISPER_SMALL,
                         .n_mels        = 80,
                         .n_audio_ctx   = 1500,
                         .n_audio_state = 768,
                         .n_audio_head  = 12,
                         .n_audio_layer = 12,
                         .n_text_ctx    = 448,
                         .n_text_state  = 768,
                         .n_text_head   = 12,
                         .n_text_layer  = 12,
                         .n_vocab       = 51865,
                         .dtype         = DTYPE_FLOAT32,
                         .device        = DEVICE_CPU};
    return cfg;
}

/**
 * Whisper-medium config: 80 mels, 1024-dim, 16 heads, 24 encoder + 24 decoder layers.
 * @return (WhisperConfig)
 */
WhisperConfig whisper_medium_config(void) {
    WhisperConfig cfg = {.size          = WHISPER_MEDIUM,
                         .n_mels        = 80,
                         .n_audio_ctx   = 1500,
                         .n_audio_state = 1024,
                         .n_audio_head  = 16,
                         .n_audio_layer = 24,
                         .n_text_ctx    = 448,
                         .n_text_state  = 1024,
                         .n_text_head   = 16,
                         .n_text_layer  = 24,
                         .n_vocab       = 51865,
                         .dtype         = DTYPE_FLOAT32,
                         .device        = DEVICE_CPU};
    return cfg;
}

/**
 * Whisper-large(-v3) config: 128 mels, 1280-dim, 20 heads, 32 encoder + 32 decoder layers,
 * 51866-token vocab.
 * @return (WhisperConfig)
 */
WhisperConfig whisper_large_config(void) {
    WhisperConfig cfg = {.size          = WHISPER_LARGE,
                         .n_mels        = 128,
                         .n_audio_ctx   = 1500,
                         .n_audio_state = 1280,
                         .n_audio_head  = 20,
                         .n_audio_layer = 32,
                         .n_text_ctx    = 448,
                         .n_text_state  = 1280,
                         .n_text_head   = 20,
                         .n_text_layer  = 32,
                         .n_vocab       = 51866,
                         .dtype         = DTYPE_FLOAT32,
                         .device        = DEVICE_CPU};
    return cfg;
}

typedef struct {
    Module base;
    LayerNorm* attn_ln;
    MultiHeadAttention* attn;
    LayerNorm* cross_attn_ln;
    MultiHeadAttention* cross_attn;
    LayerNorm* mlp_ln;
    Sequential* mlp;
} WhisperDecoderBlock;

typedef struct {
    Module base;
    Conv1d* conv1;
    Conv1d* conv2;
    GELU* gelu;
    ModuleList* enc_blocks;
    LayerNorm* ln_post;
    Embedding* tok_emb;
    Embedding* pos_emb;
    ModuleList* dec_blocks;
    LayerNorm* ln;
    WhisperConfig cfg;
} WhisperModel;

/**
 * Whisper decoder block: pre-LN causal self-attention, cross-attention over @p xa, and GELU MLP,
 * each added back to the residual stream.
 * @param block (WhisperDecoderBlock*)
 * @param x (Tensor*)
 * @param xa (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
static Tensor* whisper_decoder_block_run(WhisperDecoderBlock* block, Tensor* x, Tensor* xa,
                                         Tensor* mask) {
    Tensor* h = module_forward((Module*)block->attn_ln, x);
    h         = h ? multihead_attention_forward(block->attn, h, h, h, mask) : NULL;
    x         = h ? tensor_add(x, h) : NULL;
    h         = x ? module_forward((Module*)block->cross_attn_ln, x) : NULL;
    h         = h ? multihead_attention_forward(block->cross_attn, h, xa, xa, NULL) : NULL;
    x         = h ? tensor_add(x, h) : NULL;
    h         = x ? module_forward((Module*)block->mlp_ln, x) : NULL;
    h         = h ? module_forward((Module*)block->mlp, h) : NULL;
    return h ? tensor_add(x, h) : NULL;
}

/**
 * Module forward hook of a decoder block: refuses, since it needs the encoder output and the
 * causal mask; run it through cml_whisper_decode.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* whisper_decoder_block_forward(Module* module, Tensor* input) {
    (void)input;
    LOG_ERROR("%s runs only inside cml_whisper_decode (needs the audio features)", module->name);
    return NULL;
}

/**
 * Free a decoder block's norms, attentions and MLP.
 * @param module (Module*)
 * @return (void)
 */
static void whisper_decoder_block_free(Module* module) {
    WhisperDecoderBlock* block = (WhisperDecoderBlock*)module;
    module_free((Module*)block->attn_ln);
    module_free((Module*)block->attn);
    module_free((Module*)block->cross_attn_ln);
    module_free((Module*)block->cross_attn);
    module_free((Module*)block->mlp_ln);
    module_free((Module*)block->mlp);
    cml_free(block);
}

/**
 * Build a Whisper decoder block of width @p d with @p n_head heads and a 4*d GELU MLP.
 * @param d (int)
 * @param n_head (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* whisper_decoder_block_create(int d, int n_head, DType dtype, DeviceType device) {
    WhisperDecoderBlock* block = cml_calloc(1, sizeof(WhisperDecoderBlock));
    if (!block)
        return NULL;
    if (module_init((Module*)block, "WhisperDecoderBlock", whisper_decoder_block_forward,
                    whisper_decoder_block_free) != 0) {
        cml_free(block);
        return NULL;
    }
    block->attn_ln       = nn_layernorm(d, 1e-5f, true, dtype, device);
    block->attn          = nn_multihead_attention_ex(d, n_head, 0.0f, false, dtype, device);
    block->cross_attn_ln = nn_layernorm(d, 1e-5f, true, dtype, device);
    block->cross_attn    = nn_multihead_attention_ex(d, n_head, 0.0f, false, dtype, device);
    block->mlp_ln        = nn_layernorm(d, 1e-5f, true, dtype, device);
    block->mlp           = nn_sequential();
    if (block->mlp) {
        sequential_add(block->mlp, (Module*)nn_linear(d, 4 * d, dtype, device, true));
        sequential_add(block->mlp, (Module*)nn_gelu(false));
        sequential_add(block->mlp, (Module*)nn_linear(4 * d, d, dtype, device, true));
    }
    if (!block->attn_ln || !block->attn || !block->cross_attn_ln || !block->cross_attn ||
        !block->mlp_ln || !block->mlp || block->mlp->num_modules != 3) {
        module_free((Module*)block);
        return NULL;
    }
    module_adopt((Module*)block, (Module*)block->attn_ln, "attn_ln");
    module_adopt((Module*)block, (Module*)block->attn, "attn");
    module_adopt((Module*)block, (Module*)block->cross_attn_ln, "cross_attn_ln");
    module_adopt((Module*)block, (Module*)block->cross_attn, "cross_attn");
    module_adopt((Module*)block, (Module*)block->mlp_ln, "mlp_ln");
    module_adopt((Module*)block, (Module*)block->mlp, "mlp");
    return (Module*)block;
}

/**
 * Whisper's fixed sinusoidal audio position table [1, length, channels]: sin then cos halves
 * with timescales exp(-log(10000) * i / (channels/2 - 1)).
 * @param length (int)
 * @param channels (int)
 * @return (Tensor*)
 */
static Tensor* whisper_sinusoids(int length, int channels) {
    int half         = channels / 2;
    int shape[3]     = {1, length, channels};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t   = tensor_empty(shape, 3, &cfg);
    float* data = t ? (float*)tensor_data_ptr(t) : NULL;
    if (!data) {
        tensor_free(t);
        return NULL;
    }
    double inc = half > 1 ? log(10000.0) / (double)(half - 1) : 0.0;
    for (int p = 0; p < length; p++) {
        for (int i = 0; i < half; i++) {
            double a                              = (double)p * exp(-inc * (double)i);
            data[(size_t)p * channels + i]        = (float)sin(a);
            data[(size_t)p * channels + half + i] = (float)cos(a);
        }
    }
    t->is_executed = true;
    return t;
}

/**
 * Encode a log-mel spectrogram [B, n_mels, T] (or [n_mels, T]) into audio features
 * [B, ceil(T/2), d]: conv1+GELU, stride-2 conv2+GELU, sinusoidal positions, pre-LN blocks, ln_post.
 * @param model (Module*)
 * @param mel (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_whisper_encode(Module* model, Tensor* mel) {
    WhisperModel* w = (WhisperModel*)model;
    if (!w || !mel)
        return NULL;
    if (mel->ndim == 2) {
        int shape3[3] = {1, mel->shape[0], mel->shape[1]};
        mel           = uop_reshape_to(mel, shape3, 3);
        if (!mel)
            return NULL;
    }
    if (mel->ndim != 3 || mel->shape[1] != w->cfg.n_mels) {
        LOG_ERROR("Whisper encoder expects a mel spectrogram [batch, %d, frames]", w->cfg.n_mels);
        return NULL;
    }
    Tensor* x = module_forward((Module*)w->conv1, mel);
    x         = x ? module_forward((Module*)w->gelu, x) : NULL;
    x         = x ? module_forward((Module*)w->conv2, x) : NULL;
    x         = x ? module_forward((Module*)w->gelu, x) : NULL;
    if (!x)
        return NULL;
    int frames = x->shape[2];
    if (frames > w->cfg.n_audio_ctx) {
        LOG_ERROR("Whisper encoder: %d frames exceed the audio context %d", frames,
                  w->cfg.n_audio_ctx);
        return NULL;
    }
    int perm[3]      = {0, 2, 1};
    PermuteParams pp = {.perm = perm, .num_dims = 3};
    x                = uop_permute(x, &pp);
    Tensor* pos      = x ? whisper_sinusoids(frames, w->cfg.n_audio_state) : NULL;
    x                = pos ? tensor_add(x, pos) : NULL;
    tensor_free(pos);
    for (int i = 0; x && i < w->cfg.n_audio_layer; i++)
        x = module_forward(module_list_get(w->enc_blocks, i), x);
    return x ? module_forward((Module*)w->ln_post, x) : NULL;
}

/**
 * Decode token ids [B, L] against audio features [B, T', d]: token + learned position
 * embeddings, causal pre-LN blocks with cross-attention, final LN, logits [B, L, vocab] from the
 * head tied to the token embedding.
 * @param model (Module*)
 * @param tokens (Tensor*)
 * @param audio_features (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_whisper_decode(Module* model, Tensor* tokens, Tensor* audio_features) {
    WhisperModel* w = (WhisperModel*)model;
    if (!w || !tokens || !audio_features)
        return NULL;
    if (tokens->ndim != 2 || audio_features->ndim != 3 ||
        audio_features->shape[0] != tokens->shape[0] ||
        audio_features->shape[2] != w->cfg.n_text_state) {
        LOG_ERROR("Whisper decoder expects tokens [batch, len] and audio features [batch, frames, "
                  "%d]",
                  w->cfg.n_text_state);
        return NULL;
    }
    int len = tokens->shape[1];
    if (len > w->cfg.n_text_ctx) {
        LOG_ERROR("Whisper decoder: %d tokens exceed the text context %d", len, w->cfg.n_text_ctx);
        return NULL;
    }
    Tensor* x         = module_forward((Module*)w->tok_emb, tokens);
    Tensor* positions = x ? zoo_position_ids(0, len) : NULL;
    Tensor* pos       = positions ? module_forward((Module*)w->pos_emb, positions) : NULL;
    tensor_free(positions);
    x            = pos ? tensor_add(x, pos) : NULL;
    Tensor* mask = x ? nn_causal_mask(len, len) : NULL;
    if (!mask)
        return NULL;
    for (int i = 0; x && i < w->cfg.n_text_layer; i++)
        x = whisper_decoder_block_run((WhisperDecoderBlock*)module_list_get(w->dec_blocks, i), x,
                                      audio_features, mask);
    tensor_free(mask);
    x = x ? module_forward((Module*)w->ln, x) : NULL;
    return x ? uop_linear(x, w->tok_emb->weight->tensor, NULL) : NULL;
}

/**
 * Full Whisper forward: encode @p mel, then decode @p tokens against it into [B, L, vocab] logits.
 * @param model (Module*)
 * @param mel (Tensor*)
 * @param tokens (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_whisper_forward(Module* model, Tensor* mel, Tensor* tokens) {
    Tensor* xa = cml_whisper_encode(model, mel);
    return xa ? cml_whisper_decode(model, tokens, xa) : NULL;
}

/**
 * Module forward hook: runs the audio encoder over a mel spectrogram.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* whisper_module_forward(Module* module, Tensor* input) {
    return cml_whisper_encode(module, input);
}

/**
 * Free the Whisper conv stem, encoder and decoder stacks, embeddings and norms.
 * @param module (Module*)
 * @return (void)
 */
static void whisper_free(Module* module) {
    WhisperModel* w = (WhisperModel*)module;
    module_free((Module*)w->conv1);
    module_free((Module*)w->conv2);
    module_free((Module*)w->gelu);
    module_free((Module*)w->enc_blocks);
    module_free((Module*)w->ln_post);
    module_free((Module*)w->tok_emb);
    module_free((Module*)w->pos_emb);
    module_free((Module*)w->dec_blocks);
    module_free((Module*)w->ln);
    cml_free(w);
}

/**
 * Build a Whisper encoder-decoder from @p config (defaults to base).
 * @param config (const WhisperConfig*)
 * @return (Module*)
 */
Module* cml_zoo_whisper(const WhisperConfig* config) {
    WhisperConfig cfg = config ? *config : whisper_base_config();
    int d             = cfg.n_audio_state;
    if (cfg.n_mels <= 0 || cfg.n_audio_ctx <= 0 || cfg.n_text_ctx <= 0 || cfg.n_vocab <= 0 ||
        d < 4 || d % 2 != 0 || cfg.n_text_state != d || cfg.n_audio_head <= 0 ||
        cfg.n_text_head <= 0 || d % cfg.n_audio_head != 0 || d % cfg.n_text_head != 0 ||
        cfg.n_audio_layer < 0 || cfg.n_text_layer < 0) {
        LOG_ERROR("cml_zoo_whisper: invalid config (audio and text widths must match and divide "
                  "into heads)");
        return NULL;
    }
    DType dt       = cfg.dtype;
    DeviceType dev = cfg.device;

    WhisperModel* w = cml_calloc(1, sizeof(WhisperModel));
    if (!w)
        return NULL;
    if (module_init((Module*)w, "Whisper", whisper_module_forward, whisper_free) != 0) {
        cml_free(w);
        return NULL;
    }
    w->cfg        = cfg;
    w->conv1      = nn_conv1d(cfg.n_mels, d, 3, 1, 1, 1, true, dt, dev);
    w->conv2      = nn_conv1d(d, d, 3, 2, 1, 1, true, dt, dev);
    w->gelu       = nn_gelu(false);
    w->enc_blocks = nn_module_list();
    w->ln_post    = nn_layernorm(d, 1e-5f, true, dt, dev);
    w->tok_emb    = nn_embedding(cfg.n_vocab, d, -1, dt, dev);
    w->pos_emb    = nn_embedding(cfg.n_text_ctx, d, -1, dt, dev);
    w->dec_blocks = nn_module_list();
    w->ln         = nn_layernorm(d, 1e-5f, true, dt, dev);
    for (int i = 0; w->enc_blocks && i < cfg.n_audio_layer; i++)
        module_list_append(w->enc_blocks,
                           (Module*)zoo_prenorm_block_ex("WhisperEncoderBlock", d, cfg.n_audio_head,
                                                         4 * d, 1e-5f, false, false, dt, dev));
    for (int i = 0; w->dec_blocks && i < cfg.n_text_layer; i++)
        module_list_append(w->dec_blocks,
                           whisper_decoder_block_create(d, cfg.n_text_head, dt, dev));

    if (!w->conv1 || !w->conv2 || !w->gelu || !w->enc_blocks || !w->ln_post || !w->tok_emb ||
        !w->pos_emb || !w->dec_blocks || !w->ln ||
        w->enc_blocks->num_modules != cfg.n_audio_layer ||
        w->dec_blocks->num_modules != cfg.n_text_layer) {
        module_free((Module*)w);
        return NULL;
    }
    module_adopt((Module*)w, (Module*)w->conv1, "encoder.conv1");
    module_adopt((Module*)w, (Module*)w->conv2, "encoder.conv2");
    module_adopt((Module*)w, (Module*)w->enc_blocks, "encoder.blocks");
    module_adopt((Module*)w, (Module*)w->ln_post, "encoder.ln_post");
    module_adopt((Module*)w, (Module*)w->tok_emb, "decoder.token_embedding");
    module_adopt((Module*)w, (Module*)w->pos_emb, "decoder.positional_embedding");
    module_adopt((Module*)w, (Module*)w->dec_blocks, "decoder.blocks");
    module_adopt((Module*)w, (Module*)w->ln, "decoder.ln");

    LOG_INFO("Created Whisper: %d encoder layers, %d decoder layers, dim=%d", cfg.n_audio_layer,
             cfg.n_text_layer, d);
    return (Module*)w;
}
