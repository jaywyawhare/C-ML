#ifndef CML_ZOO_WHISPER_H
#define CML_ZOO_WHISPER_H

#include "nn.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WHISPER_TINY,
    WHISPER_BASE,
    WHISPER_SMALL,
    WHISPER_MEDIUM,
    WHISPER_LARGE
} WhisperSize;

typedef struct {
    WhisperSize size;
    int n_mels;
    int n_audio_ctx;
    int n_audio_state;
    int n_audio_head;
    int n_audio_layer;
    int n_text_ctx;
    int n_text_state;
    int n_text_head;
    int n_text_layer;
    int n_vocab;
    DType dtype;
    DeviceType device;
} WhisperConfig;

WhisperConfig whisper_tiny_config(void);
WhisperConfig whisper_base_config(void);
WhisperConfig whisper_small_config(void);
WhisperConfig whisper_medium_config(void);
WhisperConfig whisper_large_config(void);

/**
 * Build a Whisper encoder-decoder (n_audio_state must equal n_text_state). Its module forward
 * runs the audio encoder; use cml_whisper_forward for logits.
 * @param config (const WhisperConfig*)
 * @return (Module*)
 */
Module* cml_zoo_whisper(const WhisperConfig* config);

/**
 * Audio encoder: mel [B, n_mels, T] (or [n_mels, T]) -> features [B, ceil(T/2), n_audio_state].
 * Lazy result, graph-owned until cml_reset_ir_context.
 * @param model (Module*)
 * @param mel (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_whisper_encode(Module* model, Tensor* mel);

/**
 * Text decoder: token ids [B, L] (nn_embedding index tensor) attending to audio features
 * [B, T', n_text_state] -> logits [B, L, n_vocab]. Causal: logits at position i depend only on
 * tokens 0..i. Lazy result, graph-owned until cml_reset_ir_context.
 * @param model (Module*)
 * @param tokens (Tensor*)
 * @param audio_features (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_whisper_decode(Module* model, Tensor* tokens, Tensor* audio_features);

/**
 * Encode @p mel and decode @p tokens against it: logits [B, L, n_vocab] (graph-owned).
 * @param model (Module*)
 * @param mel (Tensor*)
 * @param tokens (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_whisper_forward(Module* model, Tensor* mel, Tensor* tokens);

/**
 * Compute a Whisper log-mel spectrogram [n_mels, frames] from 16 kHz mono audio.
 * @param audio (const float*)
 * @param num_samples (int)
 * @param n_mels (int)
 * @return (Tensor*)
 */
Tensor* cml_whisper_log_mel(const float* audio, int num_samples, int n_mels);

#ifdef __cplusplus
}
#endif

#endif
