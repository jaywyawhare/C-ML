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
 * Build Whisper; its forward runs only the audio encoder, so use cml_whisper_forward for logits.
 * @param config (const WhisperConfig*) - n_audio_state must equal n_text_state
 * @return (Module*)
 */
Module* cml_zoo_whisper(const WhisperConfig* config);

/**
 * Encode a mel spectrogram to audio features.
 * @param model (Module*)
 * @param mel (Tensor*) - [B, n_mels, T] or [n_mels, T]
 * @return (Tensor*) - [B, ceil(T/2), n_audio_state], owned by the graph until cml_reset_ir_context
 */
Tensor* cml_whisper_encode(Module* model, Tensor* mel);

/**
 * Decode token ids causally to logits, attending to the audio features.
 * @param model (Module*)
 * @param tokens (Tensor*) - [B, L] token ids
 * @param audio_features (Tensor*) - [B, T', n_text_state]
 * @return (Tensor*) - [B, L, n_vocab], owned by the graph until cml_reset_ir_context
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
