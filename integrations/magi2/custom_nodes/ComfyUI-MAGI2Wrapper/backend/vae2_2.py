# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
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
# The Wan2.2 VAE, from https://github.com/Wan-Video/Wan2.2 (wan/modules/vae2_2.py). Modified by SandAI: the blocks
# are compiled with torch.compile, encode / decode take one tensor, some names are changed and the training-only
# code is removed.
# Modified for ComfyUI-MAGI2Wrapper: first-frame encoding only, no cached
# features or compilation. Materialize the last slice of each causal kernel.
"""Wan 2.2 VAE encoder specialized to MAGI-2 image-to-video inputs."""

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from .turbo_vaed import latent_stats


class _RMSNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.scale = channels**0.5
        self.gamma = nn.Parameter(torch.ones(channels, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class _Residual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.residual = nn.Sequential(
            _RMSNorm(cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1),
            _RMSNorm(cout), nn.SiLU(), nn.Identity(), nn.Conv2d(cout, cout, 3, padding=1),
        )
        self.shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


class _Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _RMSNorm(channels)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        q, k, v = self.to_qkv(self.norm(x)).flatten(2).transpose(1, 2).contiguous().chunk(3, -1)
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])
        return x + self.proj(out[:, 0].transpose(1, 2).reshape_as(x))


class _Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(channels, channels, 3, stride=2),
        )

    def forward(self, x):
        # The temporal convolution is skipped on Wan's first frame.
        return self.resample(x)


class _DownBlock(nn.Module):
    def __init__(self, cin, cout, temporal, spatial=True):
        super().__init__()
        self.cout = cout
        self.temporal = temporal
        self.stride = 2 if spatial else 1
        self.downsamples = nn.Sequential(_Residual(cin, cout), _Residual(cout, cout))
        if spatial:
            self.downsamples.append(_Downsample(cout))

    def forward(self, x):
        # Wan AvgDown3D prepends a zero frame before temporal downsampling.
        residual = x[:, :, None]
        if self.temporal:
            residual = F.pad(residual, (0, 0, 0, 0, 1, 0))
        residual = rearrange(residual, "b c t (h j) (w k) -> b (c t j k) h w", j=self.stride, k=self.stride)
        residual = rearrange(residual, "b (o g) h w -> b o g h w", o=self.cout).mean(2)
        return self.downsamples(x) + residual


class FrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.conv1 = nn.Conv2d(12, 160, 3, padding=1)
        self.encoder.downsamples = nn.Sequential(
            _DownBlock(160, 160, False),
            _DownBlock(160, 320, True),
            _DownBlock(320, 640, True),
            _DownBlock(640, 640, False, spatial=False),
        )
        self.encoder.middle = nn.Sequential(_Residual(640, 640), _Attention(640), _Residual(640, 640))
        self.encoder.head = nn.Sequential(_RMSNorm(640), nn.SiLU(), nn.Conv2d(640, 96, 3, padding=1))
        self.conv1 = nn.Conv2d(96, 96, 1)

    def forward(self, x):
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=2, r=2)
        x = self.encoder.downsamples(self.encoder.conv1(x))
        mu = self.conv1(self.encoder.head(self.encoder.middle(x))).chunk(2, 1)[0]
        mean, inv_std = (t.view(1, 48, 1, 1).to(mu) for t in latent_stats())
        return ((mu - mean) * inv_std).unsqueeze(2)


def load_encoder(path, device):
    tensors = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = FrameEncoder()
    weights = {}
    for key in model.state_dict():
        w = tensors[key]
        if w.ndim == 5:
            # At t=0 every earlier input to a causal 3D convolution is padding.
            w = w[:, :, -1].contiguous()
        if key.endswith(".gamma") and w.ndim == 4:
            w = w.squeeze(1)
        weights[key] = w
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
