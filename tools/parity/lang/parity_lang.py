"""Numerical parity of C-ML's GPT-2, BERT, T5, Whisper and CLIP against HF transformers.

Each model is built with random init from a tiny config, its state dict is renamed to C-ML
parameter names, and the C driver (build/bin/parity_lang) runs the same inputs.
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import torch
import transformers as tf
from safetensors.torch import load_file, save_file

TOL = 1e-4


CONFIGS = {
    "gpt2": dict(vocab_size=97, n_layer=2, n_head=4, n_embd=64, block_size=32),
    "bert": dict(vocab_size=101, n_layer=2, n_head=4, hidden_size=64, intermediate_size=128,
                 max_position=40),
    "t5": dict(vocab_size=103, n_layer=2, n_head=4, d_model=64, d_ff=128, max_position=512,
               num_buckets=32),
    "whisper": dict(n_mels=16, n_audio_ctx=24, n_state=64, n_audio_head=4, n_text_head=4,
                    n_audio_layer=2, n_text_layer=2, n_text_ctx=32, n_vocab=89),
    "clip": dict(image_size=32, patch_size=8, vision_layers=2, vision_heads=4, vision_dim=64,
                 text_layers=2, text_heads=4, text_dim=48, vocab_size=99, max_text_len=16,
                 embed_dim=40),
}


def randomize(model):
    """Redraw every trainable parameter at O(1) scale so activation variants (GELU form, eps,
    scaling) move the outputs well above fp32 noise; frozen tables (Whisper sinusoids) stay."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            r = torch.randn(p.shape, generator=g)
            if p.ndim == 1 and name.endswith("weight"):
                p.copy_(1.0 + 0.3 * r)
            elif p.ndim <= 1:
                p.copy_(0.3 * r)
            elif "embed" in name or "shared" in name or "wte" in name or "wpe" in name:
                p.copy_(r)
            else:
                p.copy_(r * (1.5 / np.sqrt(p[0].numel())))
    return model.eval()


def block_attn(prefix, q, k, v, o):
    """C-ML MultiHeadAttention params from four (weight, bias) projections; a None key bias
    (Whisper's k_proj) has no C-ML counterpart."""
    out = {f"{prefix}.W_q": q[0], f"{prefix}.b_q": q[1], f"{prefix}.W_k": k[0],
           f"{prefix}.W_v": v[0], f"{prefix}.b_v": v[1], f"{prefix}.W_o": o[0],
           f"{prefix}.b_o": o[1]}
    if k[1] is not None:
        out[f"{prefix}.b_k"] = k[1]
    return out


def lin(sd, name):
    """(weight, bias) of an nn.Linear in a state dict."""
    return sd[f"{name}.weight"], sd.get(f"{name}.bias")


def ln(dst, src_sd, src, name, bias=True):
    """Copy a LayerNorm's weight (and bias) under C-ML name `name`."""
    dst[f"{name}.weight"] = src_sd[f"{src}.weight"]
    if bias:
        dst[f"{name}.bias"] = src_sd[f"{src}.bias"]


def mlp(dst, sd, fc1, fc2, name, bias=True):
    """Copy a two-layer MLP into C-ML Sequential slots 0 and 2."""
    dst[f"{name}.mlp.0.Linear.weight"] = sd[f"{fc1}.weight"]
    dst[f"{name}.mlp.2.Linear.weight"] = sd[f"{fc2}.weight"]
    if bias:
        dst[f"{name}.mlp.0.Linear.bias"] = sd[f"{fc1}.bias"]
        dst[f"{name}.mlp.2.Linear.bias"] = sd[f"{fc2}.bias"]


def gpt2(c, rng):
    """GPT-2 LM-head logits."""
    hf = tf.GPT2Config(vocab_size=c["vocab_size"], n_positions=c["block_size"], n_embd=c["n_embd"],
                       n_layer=c["n_layer"], n_head=c["n_head"], bos_token_id=0, eos_token_id=0)
    model = randomize(tf.GPT2LMHeadModel(hf))
    sd = model.state_dict()
    w = {"wte.weight": sd["transformer.wte.weight"], "wpe.weight": sd["transformer.wpe.weight"]}
    e = c["n_embd"]
    for i in range(c["n_layer"]):
        s, d = f"transformer.h.{i}", f"h.{i}.GPT2Block"
        ln(w, sd, f"{s}.ln_1", f"{d}.ln_1.0.LayerNorm")
        ln(w, sd, f"{s}.ln_2", f"{d}.ln_2.0.LayerNorm")
        cw, cb = sd[f"{s}.attn.c_attn.weight"].t(), sd[f"{s}.attn.c_attn.bias"]
        w.update(block_attn(f"{d}.attn", (cw[:e], cb[:e]), (cw[e:2 * e], cb[e:2 * e]),
                            (cw[2 * e:], cb[2 * e:]),
                            (sd[f"{s}.attn.c_proj.weight"].t(), sd[f"{s}.attn.c_proj.bias"])))
        w[f"{d}.mlp.0.Linear.weight"] = sd[f"{s}.mlp.c_fc.weight"].t()
        w[f"{d}.mlp.0.Linear.bias"] = sd[f"{s}.mlp.c_fc.bias"]
        w[f"{d}.mlp.2.Linear.weight"] = sd[f"{s}.mlp.c_proj.weight"].t()
        w[f"{d}.mlp.2.Linear.bias"] = sd[f"{s}.mlp.c_proj.bias"]
    ln(w, sd, "transformer.ln_f", "ln_f")
    ids = torch.tensor(rng.integers(0, c["vocab_size"], (2, 20)))
    with torch.no_grad():
        ref = {"logits": model(input_ids=ids).logits}
    return w, {"ids": ids.float()}, ref


def bert(c, rng):
    """BERT pooler output."""
    hf = tf.BertConfig(vocab_size=c["vocab_size"], hidden_size=c["hidden_size"],
                       num_hidden_layers=c["n_layer"], num_attention_heads=c["n_head"],
                       intermediate_size=c["intermediate_size"],
                       max_position_embeddings=c["max_position"])
    model = randomize(tf.BertModel(hf))
    with torch.no_grad():
        model.pooler.dense.weight.mul_(0.3)
    sd = model.state_dict()
    w = {}
    for n in ("word_embeddings", "position_embeddings", "token_type_embeddings"):
        w[f"{n}.weight"] = sd[f"embeddings.{n}.weight"]
    ln(w, sd, "embeddings.LayerNorm", "embeddings_norm")
    for i in range(c["n_layer"]):
        s, d = f"encoder.layer.{i}", f"encoder.{i}.BERTEncoderBlock"
        w.update(block_attn(f"{d}.attention", lin(sd, f"{s}.attention.self.query"),
                            lin(sd, f"{s}.attention.self.key"),
                            lin(sd, f"{s}.attention.self.value"),
                            lin(sd, f"{s}.attention.output.dense")))
        ln(w, sd, f"{s}.attention.output.LayerNorm", f"{d}.attention_norm")
        mlp(w, sd, f"{s}.intermediate.dense", f"{s}.output.dense", d)
        ln(w, sd, f"{s}.output.LayerNorm", f"{d}.output_norm")
    w["pooler.weight"], w["pooler.bias"] = lin(sd, "pooler.dense")
    ids = torch.tensor(rng.integers(0, c["vocab_size"], (2, 24)))
    ids[:, 5] = 0
    with torch.no_grad():
        ref = {"pooled": model(input_ids=ids).pooler_output}
    return w, {"ids": ids.float()}, ref


def t5_attn(w, sd, src, dst, table):
    """Copy a T5 attention's q/k/v/o (and its relative_attention_bias table if `table`)."""
    for p in "qkvo":
        w[f"{dst}.{p}.weight"] = sd[f"{src}.{p}.weight"]
    if table:
        w[f"{dst}.relative_attention_bias"] = sd[f"{src}.relative_attention_bias.weight"]


def t5_buckets(num_buckets):
    """HF T5 relative buckets for rel in [-300, 300], bidirectional and causal."""
    rel = torch.arange(-300, 301)
    b = tf.models.t5.modeling_t5.T5Attention._relative_position_bucket
    return torch.stack([b(rel, True, num_buckets, 128), b(rel, False, num_buckets, 128)]).float()


def t5(c, rng):
    """T5 v1.0 encoder states, LM logits, and the relative-bucket table."""
    hf = tf.T5Config(vocab_size=c["vocab_size"], d_model=c["d_model"],
                     d_kv=c["d_model"] // c["n_head"], d_ff=c["d_ff"], num_layers=c["n_layer"],
                     num_decoder_layers=c["n_layer"], num_heads=c["n_head"],
                     relative_attention_num_buckets=c["num_buckets"],
                     relative_attention_max_distance=128, feed_forward_proj="relu",
                     tie_word_embeddings=True)
    model = randomize(tf.T5ForConditionalGeneration(hf))
    sd = model.state_dict()
    w = {"shared.weight": sd["shared.weight"]}
    for i in range(c["n_layer"]):
        s, d = f"encoder.block.{i}", f"encoder.{i}.T5EncoderBlock"
        t5_attn(w, sd, f"{s}.layer.0.SelfAttention", f"{d}.self_attn", i == 0)
        w[f"{d}.norm1.weight"] = sd[f"{s}.layer.0.layer_norm.weight"]
        w[f"{d}.norm2.weight"] = sd[f"{s}.layer.1.layer_norm.weight"]
        mlp(w, sd, f"{s}.layer.1.DenseReluDense.wi", f"{s}.layer.1.DenseReluDense.wo", d, False)
        s, d = f"decoder.block.{i}", f"decoder.{i}.T5DecoderBlock"
        t5_attn(w, sd, f"{s}.layer.0.SelfAttention", f"{d}.self_attn", i == 0)
        t5_attn(w, sd, f"{s}.layer.1.EncDecAttention", f"{d}.cross_attn", False)
        w[f"{d}.norm1.weight"] = sd[f"{s}.layer.0.layer_norm.weight"]
        w[f"{d}.norm2.weight"] = sd[f"{s}.layer.1.layer_norm.weight"]
        w[f"{d}.norm3.weight"] = sd[f"{s}.layer.2.layer_norm.weight"]
        mlp(w, sd, f"{s}.layer.2.DenseReluDense.wi", f"{s}.layer.2.DenseReluDense.wo", d, False)
    w["encoder_norm.weight"] = sd["encoder.final_layer_norm.weight"]
    w["decoder_norm.weight"] = sd["decoder.final_layer_norm.weight"]
    ids = torch.tensor(rng.integers(0, c["vocab_size"], (2, 40)))
    dec = torch.tensor(rng.integers(0, c["vocab_size"], (2, 24)))
    with torch.no_grad():
        out = model(input_ids=ids, decoder_input_ids=dec)
    ref = {"encoder": out.encoder_last_hidden_state, "logits": out.logits,
           "buckets": t5_buckets(c["num_buckets"])}
    return w, {"ids": ids.float(), "dec_ids": dec.float()}, ref


def whisper(c, rng):
    """Whisper encoder states and decoder logits."""
    d = c["n_state"]
    hf = tf.WhisperConfig(vocab_size=c["n_vocab"], num_mel_bins=c["n_mels"], d_model=d,
                          encoder_layers=c["n_audio_layer"], decoder_layers=c["n_text_layer"],
                          encoder_attention_heads=c["n_audio_head"],
                          decoder_attention_heads=c["n_text_head"], encoder_ffn_dim=4 * d,
                          decoder_ffn_dim=4 * d, max_source_positions=c["n_audio_ctx"],
                          max_target_positions=c["n_text_ctx"], pad_token_id=0, bos_token_id=1,
                          eos_token_id=2, decoder_start_token_id=1)
    model = randomize(tf.WhisperForConditionalGeneration(hf))
    sd = model.state_dict()
    w = {}
    for n in ("conv1", "conv2"):
        w[f"encoder.{n}.weight"], w[f"encoder.{n}.bias"] = lin(sd, f"model.encoder.{n}")

    def attn(src, dst):
        w.update(block_attn(dst, *(lin(sd, f"{src}.{p}_proj") for p in ("q", "k", "v", "out"))))

    for i in range(c["n_audio_layer"]):
        s, d = f"model.encoder.layers.{i}", f"encoder.blocks.{i}.WhisperEncoderBlock"
        ln(w, sd, f"{s}.self_attn_layer_norm", f"{d}.norm1")
        attn(f"{s}.self_attn", f"{d}.attn")
        ln(w, sd, f"{s}.final_layer_norm", f"{d}.norm2")
        mlp(w, sd, f"{s}.fc1", f"{s}.fc2", d)
    ln(w, sd, "model.encoder.layer_norm", "encoder.ln_post")
    w["decoder.token_embedding.weight"] = sd["model.decoder.embed_tokens.weight"]
    w["decoder.positional_embedding.weight"] = sd["model.decoder.embed_positions.weight"]
    for i in range(c["n_text_layer"]):
        s, d = f"model.decoder.layers.{i}", f"decoder.blocks.{i}.WhisperDecoderBlock"
        ln(w, sd, f"{s}.self_attn_layer_norm", f"{d}.attn_ln")
        attn(f"{s}.self_attn", f"{d}.attn")
        ln(w, sd, f"{s}.encoder_attn_layer_norm", f"{d}.cross_attn_ln")
        attn(f"{s}.encoder_attn", f"{d}.cross_attn")
        ln(w, sd, f"{s}.final_layer_norm", f"{d}.mlp_ln")
        mlp(w, sd, f"{s}.fc1", f"{s}.fc2", d)
    ln(w, sd, "model.decoder.layer_norm", "decoder.ln")
    frames = 2 * c["n_audio_ctx"]
    mel = torch.tensor(rng.standard_normal((2, c["n_mels"], frames)), dtype=torch.float32)
    ids = torch.tensor(rng.integers(0, c["n_vocab"], (2, 12)))
    with torch.no_grad():
        out = model(input_features=mel, decoder_input_ids=ids)
    ref = {"encoder": out.encoder_last_hidden_state, "logits": out.logits}
    return w, {"ids": ids.float(), "mel": mel}, ref


def clip_tower(w, sd, src, dst, n_layer):
    """Copy a CLIP encoder stack's layers into C-ML pre-norm blocks."""
    kind = "CLIPVisionBlock" if dst.startswith("vision") else "CLIPTextBlock"
    for i in range(n_layer):
        s, d = f"{src}.encoder.layers.{i}", f"{dst}.{i}.{kind}"
        ln(w, sd, f"{s}.layer_norm1", f"{d}.norm1")
        w.update(block_attn(f"{d}.attn", *(lin(sd, f"{s}.self_attn.{p}_proj")
                                           for p in ("q", "k", "v", "out"))))
        ln(w, sd, f"{s}.layer_norm2", f"{d}.norm2")
        mlp(w, sd, f"{s}.mlp.fc1", f"{s}.mlp.fc2", d)


def clip(c, rng):
    """CLIP image and text embeddings (projected, unnormalized)."""
    tc = tf.CLIPTextConfig(vocab_size=c["vocab_size"], hidden_size=c["text_dim"],
                           intermediate_size=4 * c["text_dim"], num_hidden_layers=c["text_layers"],
                           num_attention_heads=c["text_heads"],
                           max_position_embeddings=c["max_text_len"], bos_token_id=0,
                           eos_token_id=2, projection_dim=c["embed_dim"])
    vc = tf.CLIPVisionConfig(hidden_size=c["vision_dim"], intermediate_size=4 * c["vision_dim"],
                             num_hidden_layers=c["vision_layers"],
                             num_attention_heads=c["vision_heads"], image_size=c["image_size"],
                             patch_size=c["patch_size"], projection_dim=c["embed_dim"])
    hf = tf.CLIPConfig(text_config=tc.to_dict(), vision_config=vc.to_dict(),
                       projection_dim=c["embed_dim"])
    model = randomize(tf.CLIPModel(hf))
    sd = model.state_dict()
    v, t = "vision_model", "text_model"
    w = {"vision_cls_token": sd[f"{v}.embeddings.class_embedding"].reshape(1, 1, -1),
         "vision_pos_embed": sd[f"{v}.embeddings.position_embedding.weight"].unsqueeze(0),
         "vision_patch_embed.weight": sd[f"{v}.embeddings.patch_embedding.weight"],
         "text_pos_embed": sd[f"{t}.embeddings.position_embedding.weight"].unsqueeze(0),
         "text_tok_embed.weight": sd[f"{t}.embeddings.token_embedding.weight"],
         "logit_scale": sd["logit_scale"].reshape(1),
         "vision_proj.weight": sd["visual_projection.weight"],
         "text_proj.weight": sd["text_projection.weight"]}
    ln(w, sd, f"{v}.pre_layrnorm", "vision_ln_pre")
    ln(w, sd, f"{v}.post_layernorm", "vision_norm")
    ln(w, sd, f"{t}.final_layer_norm", "text_norm")
    clip_tower(w, sd, v, "vision_blocks", c["vision_layers"])
    clip_tower(w, sd, t, "text_blocks", c["text_layers"])
    size, vocab = c["image_size"], c["vocab_size"]
    pixels = torch.tensor(rng.standard_normal((2, 3, size, size)), dtype=torch.float32)
    ids = torch.tensor(rng.integers(3, vocab - 1, (2, c["max_text_len"])))
    ids[0, 9], ids[1, -1] = vocab - 1, vocab - 1
    with torch.no_grad():
        img = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
        txt = model.text_projection(model.text_model(input_ids=ids).pooler_output)
    return w, {"ids": ids.float(), "pixels": pixels}, {"image_embeds": img,
                                                          "text_embeds": txt}


MODELS = {"gpt2": gpt2, "bert": bert, "t5": t5, "whisper": whisper, "clip": clip}


def write_config(workdir, config):
    """Write the driver's `key value` config file."""
    with open(os.path.join(workdir, "config.txt"), "w") as f:
        for k, v in config.items():
            f.write(f"{k} {v}\n")


def run_model(binary, name, root):
    """Build the reference, run the C driver, return {output: (max_abs_diff, ref_scale)}."""
    workdir = os.path.join(root, name)
    os.makedirs(workdir, exist_ok=True)
    config = CONFIGS[name]
    write_config(workdir, config)
    torch.manual_seed(0)
    weights, inputs, ref = MODELS[name](config, np.random.default_rng(0))
    save_file({k: v.detach().contiguous().float() for k, v in weights.items()},
              os.path.join(workdir, "weights.safetensors"))
    save_file({k: v.contiguous() for k, v in inputs.items()},
              os.path.join(workdir, "inputs.safetensors"))
    proc = subprocess.run([binary, name, workdir], capture_output=True, text=True, cwd=workdir)
    if proc.returncode != 0:
        raise RuntimeError(f"{name}: driver failed\n{proc.stderr[-4000:]}")
    got = load_file(os.path.join(workdir, "cml_out.safetensors"))
    result = {}
    for key, r in ref.items():
        g = got[key].reshape(r.shape)
        result[key] = ((g - r.float()).abs().max().item(), r.abs().max().item())
    return result


def main():
    """Run the requested models and print max abs diff per output; exit 1 on any failure."""
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--workdir", default=os.path.expanduser("~/.cache/cmlrev/parity/lang"))
    p.add_argument("models", nargs="*", default=list(MODELS))
    a = p.parse_args()
    ok = True
    for name in a.models:
        try:
            res = run_model(a.binary, name, a.workdir)
        except Exception as e:  # noqa: BLE001
            print(f"{name:8s} ERROR {e}")
            ok = False
            continue
        for key, (diff, scale) in res.items():
            passed = diff <= TOL * max(1.0, scale)
            ok &= passed
            print(f"{name:8s} {key:13s} max_abs_diff={diff:.3e} ref_max={scale:.3e} "
                  f"{'PASS' if passed else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
