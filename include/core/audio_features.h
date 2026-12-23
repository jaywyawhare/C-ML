#ifndef CML_CORE_AUDIO_FEATURES_H
#define CML_CORE_AUDIO_FEATURES_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Hann-windowed STFT spectrogram.
 * @param signal (const float*)
 * @param n (int) - samples in signal
 * @param n_fft (int) - window and FFT length
 * @param hop (int) - samples between frames
 * @param power (int) - 1 for magnitude, 2 for power
 * @param frames (int*) - receives the frame count
 * @param bins (int*) - receives n_fft/2+1
 * @return (float*) - row-major [frames, bins], NULL on bad arguments
 */
float* cml_spectrogram(const float* signal, int n, int n_fft, int hop, int power, int* frames,
                       int* bins);

/**
 * Triangular mel filterbank weights, [n_mels, n_fft/2+1] row-major. NULL on bad arguments.
 * @param n_mels (int)
 * @param n_fft (int)
 * @param sample_rate (int)
 * @param fmin (float)
 * @param fmax (float)
 * @return (float*)
 */
float* cml_mel_filterbank(int n_mels, int n_fft, int sample_rate, float fmin, float fmax);

/**
 * Mel spectrogram: the power spectrogram projected through a mel filterbank.
 * @param signal (const float*)
 * @param n (int) - samples in signal
 * @param sample_rate (int) - in Hz
 * @param n_fft (int)
 * @param hop (int) - samples between frames
 * @param n_mels (int)
 * @param frames (int*) - receives the frame count
 * @param out_mels (int*) - receives n_mels
 * @return (float*) - row-major [frames, n_mels], NULL on bad arguments
 */
float* cml_melspectrogram(const float* signal, int n, int sample_rate, int n_fft, int hop,
                          int n_mels, int* frames, int* out_mels);

/**
 * Mel-frequency cepstral coefficients: DCT-II of the log mel spectrogram.
 * @param signal (const float*)
 * @param n (int) - samples in signal
 * @param sample_rate (int) - in Hz
 * @param n_fft (int)
 * @param hop (int) - samples between frames
 * @param n_mels (int)
 * @param n_mfcc (int)
 * @param frames (int*) - receives the frame count
 * @param out_coeffs (int*) - receives n_mfcc
 * @return (float*) - row-major [frames, n_mfcc], NULL on bad arguments
 */
float* cml_mfcc(const float* signal, int n, int sample_rate, int n_fft, int hop, int n_mels,
                int n_mfcc, int* frames, int* out_coeffs);

#ifdef __cplusplus
}
#endif

#endif
