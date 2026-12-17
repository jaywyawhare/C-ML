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
 * Build the AutoencoderKL VAE (norm_groups 0 means 32). Its module forward reconstructs an image
 * through the posterior mean.
 * @param config (const VAEConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_vae(const VAEConfig* config);

/**
 * Build the conditional denoising UNet (norm_groups 0 means 32). Its module forward refuses;
 * call cml_sd_unet_forward.
 * @param config (const UNetConfig*)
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
 * UNet noise prediction for @p latent [B, in_ch, H, W] (H, W divisible by 2^(levels-1)) at
 * float32 @p timesteps (1 or B values) given @p context [B, S, context_dim]; returns
 * [B, out_ch, H, W], graph-owned until cml_reset_ir_context.
 * @param unet (Module*)
 * @param latent (Tensor*)
 * @param timesteps (Tensor*)
 * @param context (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_sd_unet_forward(Module* unet, Tensor* latent, Tensor* timesteps, Tensor* context);

/**
 * VAE encode: image [B, image_ch, H, W] -> unscaled posterior mean [B, latent_ch, H/f, W/f]
 * (f = 2^(num_levels-1)); optional *logvar_out gets the clamped log-variance. Scale a sample by
 * CML_SD_VAE_SCALE_FACTOR before the UNet. Results are graph-owned.
 * @param vae (Module*)
 * @param image (Tensor*)
 * @param logvar_out (Tensor**)
 * @return (Tensor*)
 */
Tensor* cml_sd_vae_encode(Module* vae, Tensor* image, Tensor** logvar_out);

/**
 * VAE decode: scaled latent (divided by CML_SD_VAE_SCALE_FACTOR internally) -> image
 * [B, image_ch, h*f, w*f], graph-owned.
 * @param vae (Module*)
 * @param latent (Tensor*)
 * @return (Tensor*)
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
 * Run the DDIM denoising loop with unet as the noise predictor conditioned on context; returns
 * the final latent (caller frees).
 * @param unet (Module*)
 * @param sched (CMLSDScheduler*)
 * @param initial_latent (Tensor*)
 * @param context (Tensor*)
 * @param num_inference_steps (int)
 * @return (Tensor*)
 */
Tensor* cml_sd_generate(Module* unet, CMLSDScheduler* sched, Tensor* initial_latent,
                        Tensor* context, int num_inference_steps);

#ifdef __cplusplus
}
#endif

#endif
