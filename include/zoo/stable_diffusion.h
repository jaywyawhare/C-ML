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
    int num_levels;
    int num_res_blocks;
    int norm_groups;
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
    int norm_groups;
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

#define CML_SD_VAE_SCALE_FACTOR 0.18215f

StableDiffusionConfig stable_diffusion_v1_config(void);

/**
 * Build the Stable Diffusion VAE; its forward reconstructs an image through the posterior mean.
 * @param config (const VAEConfig*) - norm_groups 0 means 32
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_vae(const VAEConfig* config);

/**
 * Build the Stable Diffusion UNet; run it with cml_sd_unet_forward, as module_forward refuses.
 * @param config (const UNetConfig*) - norm_groups 0 means 32
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_unet(const UNetConfig* config);

/**
 * Build the CLIP text encoder: forward(token ids [B, S]) -> context [B, S, projection_dim].
 * @param config (const CLIPConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_clip(const CLIPConfig* config);

/**
 * Build the pipeline container; children[0..2] are the text encoder, UNet and VAE.
 * @param config (const StableDiffusionConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion(const StableDiffusionConfig* config);

/**
 * Predict the noise in a latent.
 * @param unet (Module*)
 * @param latent (Tensor*) - [B, in_ch, H, W], H and W divisible by 2^(levels-1)
 * @param timesteps (Tensor*) - float32, 1 or B values
 * @param context (Tensor*) - [B, S, context_dim]
 * @return (Tensor*) - [B, out_ch, H, W], owned by the graph until cml_reset_ir_context
 */
Tensor* cml_sd_unet_forward(Module* unet, Tensor* latent, Tensor* timesteps, Tensor* context);

/**
 * Encode an image to the unscaled posterior mean; multiply by CML_SD_VAE_SCALE_FACTOR for the UNet.
 * @param vae (Module*)
 * @param image (Tensor*) - [B, image_ch, H, W]
 * @param logvar_out (Tensor**) - receives the clamped log-variance, may be NULL
 * @return (Tensor*) - [B, latent_ch, H/f, W/f] with f = 2^(num_levels-1), owned by the graph
 */
Tensor* cml_sd_vae_encode(Module* vae, Tensor* image, Tensor** logvar_out);

/**
 * Decode a latent to an image.
 * @param vae (Module*)
 * @param latent (Tensor*) - [B, latent_ch, h, w], scaled by CML_SD_VAE_SCALE_FACTOR
 * @return (Tensor*) - [B, image_ch, h*f, w*f], owned by the graph
 */
Tensor* cml_sd_vae_decode(Module* vae, Tensor* latent);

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
 * Run the DDIM denoising loop with unet as the noise predictor.
 * @param unet (Module*)
 * @param sched (CMLSDScheduler*)
 * @param initial_latent (Tensor*)
 * @param context (Tensor*) - conditioning passed to the UNet
 * @param num_inference_steps (int)
 * @return (Tensor*) - final latent the caller frees, NULL on error
 */
Tensor* cml_sd_generate(Module* unet, CMLSDScheduler* sched, Tensor* initial_latent,
                        Tensor* context, int num_inference_steps);

#ifdef __cplusplus
}
#endif

#endif
