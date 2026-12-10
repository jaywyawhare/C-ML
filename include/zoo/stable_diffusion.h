#ifndef CML_ZOO_STABLE_DIFFUSION_H
#define CML_ZOO_STABLE_DIFFUSION_H

#include "nn.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int latent_channels;
    int image_channels;
    int block_channels[4];
    int num_res_blocks;
    int attention_resolutions[2];
    int num_attention_resolutions;
    DType dtype;
    DeviceType device;
} VAEConfig;

typedef struct {
    int in_channels;
    int model_channels;
    int out_channels;
    int num_res_blocks;
    int attention_resolutions[3];
    int num_attention_resolutions;
    int channel_mult[4];
    int num_channel_mult;
    int num_heads;
    int context_dim;
    int time_embed_dim;
    DType dtype;
    DeviceType device;
} UNetConfig;

typedef struct {
    int vocab_size;
    int embed_dim;
    int num_heads;
    int num_layers;
    int max_seq_len;
    int projection_dim;
    DType dtype;
    DeviceType device;
} CLIPConfig;

typedef struct {
    VAEConfig vae;
    UNetConfig unet;
    CLIPConfig clip;
    int num_timesteps;
    float beta_start;
    float beta_end;
} StableDiffusionConfig;

StableDiffusionConfig stable_diffusion_v1_config(void);

Module* cml_zoo_stable_diffusion_vae(const VAEConfig* config);
Module* cml_zoo_stable_diffusion_unet(const UNetConfig* config);
Module* cml_zoo_stable_diffusion_clip(const CLIPConfig* config);
Module* cml_zoo_stable_diffusion(const StableDiffusionConfig* config);

typedef struct CMLSDScheduler {
    int num_train_timesteps;
    float* alphas_cumprod;
    int* timesteps;
    int num_inference_steps;
} CMLSDScheduler;

/**
 * Scaled-linear beta schedule (SD v1 convention).
 * @param num_timesteps (int)
 * @param beta_start (float)
 * @param beta_end (float)
 * @return (CMLSDScheduler*)
 */
CMLSDScheduler* cml_sd_scheduler_create(int num_timesteps, float beta_start, float beta_end);
void cml_sd_scheduler_free(CMLSDScheduler* sched);

/**
 * Choose the evenly spaced inference timestep subsequence (descending).
 * @param sched (CMLSDScheduler*)
 * @param num_inference_steps (int)
 * @return (int)
 */
int cml_sd_scheduler_set_steps(CMLSDScheduler* sched, int num_inference_steps);

/**
 * Apply one deterministic DDIM (eta=0) update to the latent in place.
 * @param sched (CMLSDScheduler*)
 * @param eps (const float*)
 * @param latent (float*)
 * @param numel (size_t)
 * @param step_index (int)
 * @return (int)
 */
int cml_sd_scheduler_step(CMLSDScheduler* sched, const float* eps, float* latent, size_t numel,
                          int step_index);

/**
 * Run the DDIM denoising loop with unet as the noise predictor; returns the final latent (caller
 * frees).
 * @param unet (Module*)
 * @param sched (CMLSDScheduler*)
 * @param initial_latent (Tensor*)
 * @param num_inference_steps (int)
 * @return (Tensor*)
 */
Tensor* cml_sd_generate(Module* unet, CMLSDScheduler* sched, Tensor* initial_latent,
                        int num_inference_steps);

#ifdef __cplusplus
}
#endif

#endif
