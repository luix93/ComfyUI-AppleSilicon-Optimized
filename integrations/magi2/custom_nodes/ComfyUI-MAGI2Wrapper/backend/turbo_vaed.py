# Copyright 2024 The Lightricks team and The HuggingFace Team. All rights reserved.
# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# Modifications Copyright (c) 2025-2026 SandAI. All Rights Reserved.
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
# The Turbo-VAED video decoder (https://github.com/hustvl/Turbo-VAED, autoencoder_kl_turbo_vaed.py, itself modified
# from diffusers' autoencoder_kl_ltx.py), with WanUpsample / WanResample from diffusers' autoencoder_kl_wan.py and
# RMSNorm from diffusers. Modified by SandAI: decoder only, for the latents of the Wan2.2 VAE, decoded in
# overlapping temporal windows.
# Modified for ComfyUI-MAGI2Wrapper: specialize to SandAI's released decoder,
# load weights directly into PyTorch and stream temporal windows to the caller.
"""Turbo-VAED decoder for the released MAGI-2 48-channel video latents."""

import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file


def latent_stats():
    """Wan 2.2 normalization shared by the first-frame encoder and decoder."""

    mean = torch.tensor(
        [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
            -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
            -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
            -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
            0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
        ],
        dtype=torch.float32,
    )
    std = torch.tensor(
        [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
        ],
        dtype=torch.float32,
    )
    return mean, 1.0 / std


def _norm(x, eps=1e-8):
    # Bound FP32 intermediates on the largest upsampling levels.
    batch = max(1, (16 << 20) // (x.shape[0] * x.shape[1] * x.shape[3] * x.shape[4]))
    result = torch.empty_like(x)
    for start in range(0, x.shape[2], batch):
        part = x[:, :, start:start + batch].float()
        gain = torch.rsqrt(part.square().mean(1, keepdim=True) + eps)
        result[:, :, start:start + batch] = part * gain
    return result


class _Conv(nn.Module):
    """Replicate in time, zero-pad in space."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        kt, kh, kw = (k, k, k) if isinstance(k, int) else k
        self.conv = nn.Conv3d(cin, cout, (kt, kh, kw), padding=(0, kh // 2, kw // 2))

    def forward(self, x):
        if self.conv.kernel_size[0] == 3:
            x = torch.cat((x[:, :, :1], x, x[:, :, -1:]), dim=2)
        return self.conv(x)


class _Residual(nn.Module):
    def __init__(self, cin, cout, use_relu=False, eps=1e-6):
        super().__init__()
        self.conv1 = _Conv(cin, cout)
        self.conv2 = _Conv(cout, cout)
        self.conv_shortcut = _Conv(cin, cout, 1) if cin != cout else None
        self.activation = nn.ReLU(inplace=True) if use_relu else nn.SiLU(inplace=True)
        self.eps = eps

    def forward(self, x):
        h = self.conv1(self.activation(_norm(x)))
        # Drop the old activation before the next temporal padding allocation.
        h = F.silu(_norm(h), inplace=True)
        h = self.conv2(h)
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(_norm(x, self.eps))
        return h.add_(x)


class _Upsample(nn.Module):
    def __init__(self, channels, temporal):
        super().__init__()
        self.time_conv = _Conv(channels, 2 * channels, (3, 1, 1)) if temporal else None
        self.resample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest-exact"),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x, first):
        if self.time_conv is not None:
            x = rearrange(self.time_conv(x), "b (u c) t h w -> b c (t u) h w", u=2)
            if first:
                x = x[:, :, 1:]
        b, c, t, h, w = x.shape
        # Avoid promoting an entire decoded window to FP32 during interpolation.
        result = x.new_empty(b, c, t, h * 2, w * 2)
        for start in range(0, t, 4):
            chunk = rearrange(x[:, :, start:start + 4], "b c t h w -> (b t) c h w")
            chunk = self.resample[0](chunk.float()).to(x.dtype)
            result[:, :, start:start + 4] = rearrange(self.resample[1](chunk), "(b t) c h w -> b c t h w", b=b)
        return result


class _Block(nn.Module):
    def __init__(self, cin, cout, depth, upscale=False, temporal=False, eps=1e-6):
        super().__init__()
        self.conv_in = _Residual(cin, cout, eps=eps) if cin != cout else None
        self.upsamplers = nn.ModuleList([_Upsample(cout, temporal)] if upscale else [])
        self.resnets = nn.Sequential(*(_Residual(cout, cout, use_relu=upscale) for _ in range(depth)))

    def forward(self, x, first):
        if self.conv_in is not None:
            x = self.conv_in(x)
        for up in self.upsamplers:
            x = up(x, first)
        if x.device.type == "mps":
            # Do not keep the first upsampled window alive through the stack.
            for layer in self.resnets:
                x = layer(x)
            return x
        return self.resnets(x)


class TurboDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        widths = config["decoder_block_out_channels"][::-1]
        depths = config["decoder_layers_per_block"][::-1]
        upscale = config["decoder_spatio_temporal_scaling"][::-1]
        spatial_only = config["decoder_spatio_only"][::-1]
        if (config["latent_channels"] != 48 or config["patch_size"] != 2 or not config["use_unpatchify"]
                or config["temporal_compression_ratio"] != 4 or config["spatial_compression_ratio"] != 16
                or config["decoder_causal"] or any(config["decoder_is_dw_conv"])):
            raise ValueError("Expected the MAGI-2-TurboVAED config.json")
        self.first = config["first_chunk_size"]
        self.step = config["step_size"]
        self.conv_in = _Conv(48, widths[0])
        self.mid_block = _Block(widths[0], widths[0], depths[0])
        self.up_blocks = nn.ModuleList()
        cin = widths[0]
        for i, c in enumerate(widths):
            self.up_blocks.append(_Block(cin, c, depths[i + 1], upscale[i], not spatial_only[i],
                                         config["resnet_norm_eps"]))
            cin = c
        self.conv_out = _Conv(cin, 12)
        self.reclaim_mps = False

    def forward(self, z, first):
        x = self.mid_block(self.conv_in(z), first)
        for i, block in enumerate(self.up_blocks):
            if self.reclaim_mps and i >= 2 and x.device.type == "mps":
                # The two largest levels need distinct buffer sizes. Return
                # unused buffers while the sampler keeps its packed weights.
                torch.mps.empty_cache()
            x = block(x, first)
        x = F.silu(_norm(x), inplace=True)
        x = self.conv_out(x)
        return rearrange(x, "b (c r q) t h w -> b c t (h q) (w r)", r=2, q=2)

    def windows(self, latent):
        """Yield unpadded frame ranges with upstream's one-latent overlap."""
        mean, inv_std = (t.to(latent.device).view(1, 48, 1, 1, 1) for t in latent_stats())
        z = (latent / inv_std + mean).to(latent.dtype)
        count = z.shape[2]
        pad = self.first - count if count < self.first else (self.first - count) % self.step
        if pad:
            z = torch.cat((z, z[:, :, -1:].expand(-1, -1, pad, -1, -1)), dim=2)
        start = 0
        while start < count:
            first = start == 0
            end = self.first if first else start + self.step
            chunk = self(z[:, :, max(0, start - 1):end + 1], first)
            skip = 0 if first else 4
            length = (min(end, count) - start) * 4 - (3 if first else 0)
            yield chunk[0, :, skip:skip + length]
            del chunk
            start = end


def load_decoder(path, device, dtype):
    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        model = TurboDecoder(config)
    weights = load_file(path / "model.safetensors")
    model.load_state_dict({k.removeprefix("decoder."): v for k, v in weights.items()}, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=dtype)
