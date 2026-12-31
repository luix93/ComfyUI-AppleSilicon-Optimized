# Copyright (c) 2020 Phil Wang
# Copyright (c) 2023 Stability AI
# Copyright (c) 2023-present, Descript
# Copyright (c) 2024 NVIDIA CORPORATION.
# Copyright (c) The εar-VAE Authors (Eps-Acoustic-Revolution-Lab).
# Modifications Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# From εar-VAE (https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE, model/ear_vae.py, model/autoencoders.py and
# model/transformer.py, Apache License 2.0), which builds on stable-audio-tools
# (https://github.com/Stability-AI/stable-audio-tools, stable_audio_tools/models/autoencoders.py and transformer.py,
# MIT License), itself partly from x-transformers (https://github.com/lucidrains/x-transformers, MIT License);
# SnakeBeta is adapted from BigVGAN (https://github.com/NVIDIA/BigVGAN, activations.py, MIT License) and the
# weight-normalized convolutions from descript-audio-codec (https://github.com/descriptinc/descript-audio-codec,
# dac/nn/layers.py, MIT License). The MIT license texts are in THIRD_PARTY_LICENSES.md.
# Modified by SandAI: inference only, in the one configuration of the 44.1 kHz εar-VAE (snake activations,
# transposed-convolution upsampling, a rotary self-attention transformer before the decoder), the attention in
# FlashAttention; the encoder returns the posterior mean; the latents are normalized for MAGI-2.

# Modified for ComfyUI-MAGI2Wrapper: load only decoder weights, use native
# PyTorch SDPA, and process convolutional activations in overlapping chunks.
"""Decode 64-channel MAGI-2 audio latents into 44.1 kHz stereo waveforms."""

import math
from functools import reduce

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file
from torch import nn

# The release stores weight_g / weight_v. The hook on PyTorch's newer
# parametrization API loads this format and we fold it once at load time.
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations


def WNConv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class SnakeBeta(nn.Module):
    """x + 1 / beta * sin^2(alpha * x), per channel, alpha and beta on a log scale."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        alpha = torch.exp(self.alpha.unsqueeze(0).unsqueeze(-1))  # line up with x to [B, C, T]
        beta = torch.exp(self.beta.unsqueeze(0).unsqueeze(-1))
        return x + (1.0 / (beta + 0.000000001)) * torch.pow(torch.sin(x * alpha), 2)


class ResidualUnit(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        act = SnakeBeta(channels)
        padding = (dilation * (7 - 1)) // 2
        self.layers = nn.Sequential(
            act,
            WNConv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            act,
            WNConv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            WNConvTranspose1d(
                in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)
            ),
            ResidualUnit(out_channels, dilation=1),
            ResidualUnit(out_channels, dilation=3),
            ResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x):
        return self.layers(x)


class OobleckDecoder(nn.Module):
    """[B, latent_dim, A] -> [B, out_channels, A * prod(strides)]."""

    def __init__(self, out_channels, channels, latent_dim, c_mults, strides):
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers = [WNConv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        layers += [DecoderBlock(widths[i], widths[i - 1], strides[i - 1]) for i in range(len(strides), 0, -1)]
        layers += [SnakeBeta(widths[0]), WNConv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------------------------
# Latent transformer
# ---------------------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    @torch.amp.autocast("cuda", enabled=False)
    def forward_from_seq_len(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).to(torch.float32)
        freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def rotate_half(x):
    x = rearrange(x, "... (j d) -> ... j d", j=2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def apply_rotary_pos_emb(t, freqs):
    out_dtype = t.dtype

    # cast to float32 if necessary for numerical stability
    dtype = reduce(torch.promote_types, (t.dtype, freqs.dtype, torch.float32))
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs, t = freqs.to(dtype), t.to(dtype)
    freqs = freqs[-seq_len:, :]

    # partial rotary embeddings, Wang et al. GPT-J
    t, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    t = (t * freqs.cos()) + (rotate_half(t) * freqs.sin())

    t, t_unrotated = t.to(out_dtype), t_unrotated.to(out_dtype)

    return torch.cat((t, t_unrotated), dim=-1)


class LayerNorm(nn.Module):
    """Bias-less layer norm (the bias is a fixed zero buffer)."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class GLU(nn.Module):
    def __init__(self, dim_in, dim_out, activation):
        super().__init__()
        self.act = activation
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * self.act(gate)


class FeedForward(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, dim, mult=4):
        super().__init__()
        inner_dim = int(dim * mult)
        # The identities keep the parameter names of the checkpoint (ff.0 / ff.2).
        self.ff = nn.Sequential(GLU(dim, inner_dim, nn.SiLU()), nn.Identity(), nn.Linear(inner_dim, dim), nn.Identity())

    def forward(self, x):
        return self.ff(x)


class Attention(nn.Module):
    def __init__(self, dim, dim_heads):
        super().__init__()
        self.num_heads = dim // dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, rotary_pos_emb):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))

        dtype = q.dtype
        freqs = rotary_pos_emb.to(torch.float32)
        q = apply_rotary_pos_emb(q.to(torch.float32), freqs).to(dtype)
        k = apply_rotary_pos_emb(k.to(torch.float32), freqs).to(dtype)

        # Match the original FlashAttention input precision on NVIDIA devices.
        if x.is_cuda:
            q, k, v = (t.half() for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v).to(x.dtype)
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class TransformerBlock(nn.Module):
    def __init__(self, dim, dim_heads):
        super().__init__()
        self.pre_norm = LayerNorm(dim)
        self.self_attn = Attention(dim, dim_heads)
        self.ff_norm = LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x, rotary_pos_emb):
        x = x + self.self_attn(self.pre_norm(x), rotary_pos_emb)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    """[B, N, dim] -> [B, N, dim]."""

    def __init__(self, dim, depth, dim_heads):
        super().__init__()
        self.rotary_pos_emb = RotaryEmbedding(max(dim_heads // 2, 32))
        self.layers = nn.ModuleList([TransformerBlock(dim, dim_heads) for _ in range(depth)])

    def forward(self, x):
        rotary_pos_emb = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, rotary_pos_emb)
        return x


# ---------------------------------------------------------------------------
# The VAE
# ---------------------------------------------------------------------------


class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformers = ContinuousTransformer(64, depth=2, dim_heads=32)
        self.decoder = OobleckDecoder(2, 128, 64, [1, 2, 4, 8, 16], [2, 4, 4, 4, 8])

    def forward(self, z, chunk=128, interrupt=None):
        # Attend over the whole sequence first. The five convolution stages
        # have a combined receptive radius under 16 latent rows on each side.
        h = self.transformers(z).transpose(1, 2)
        samples = torch.empty(1, 2, h.shape[-1] * 1024, dtype=torch.float32, device="cpu")
        for start in range(0, h.shape[-1], chunk):
            if interrupt:
                interrupt()
            end = min(start + chunk, h.shape[-1])
            left = max(0, start - 16)
            decoded = self.decoder(h[:, :, left:end + 16])
            samples[..., start * 1024:end * 1024].copy_(decoded[..., (start - left) * 1024:(end - left) * 1024])
            del decoded
        return samples


def decode(path, stats, audio, device, interrupt=None):
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = AudioDecoder()
    model.load_state_dict({k: v for k, v in weights.items() if not k.startswith("encoder.")}, assign=True)
    for layer in list(model.modules()):
        if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
            remove_parametrizations(layer, "weight", leave_parametrized=True)
    del weights
    model.eval().requires_grad_(False).to(device)
    stats = load_file(stats)
    latent = audio.float().cpu() * stats["std"].reshape(1, 64) + stats["mean"].reshape(1, 64)
    return model(latent[None].to(device), interrupt=interrupt)
