#ifndef CML_CORE_AUDIO_IO_H
#define CML_CORE_AUDIO_IO_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Load a PCM or float WAV into an interleaved [-1,1] float buffer; caller frees, NULL on error.
 * @param path (const char*)
 * @param frames (int*)
 * @param channels (int*)
 * @param sample_rate (int*)
 * @return (float*)
 */
float* cml_wav_load(const char* path, int* frames, int* channels, int* sample_rate);

/**
 * Save interleaved float samples (in [-1,1]) as a 16-bit PCM WAV file. Returns 0 on success.
 * @param path (const char*)
 * @param samples (const float*)
 * @param frames (int)
 * @param channels (int)
 * @param sample_rate (int)
 * @return (int)
 */
int cml_wav_save(const char* path, const float* samples, int frames, int channels, int sample_rate);

#ifdef __cplusplus
}
#endif

#endif
