# Modified for ComfyUI-MAGI2Wrapper. Local imports and single-device execution.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The token sequence of one denoising forward: rows, RoPE coordinates and modalities.

Rows:   [video] [audio] [text] [ref audios] [ref images] [ref videos] [pad]

Every latent is patchified with patch size 1, i.e. a [C, T, H, W] latent becomes T * H * W rows of C channels in
(t, h, w) order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from .magi2_config import DataProxyConfig
from . import parallel
from .magi2 import AUDIO, TEXT, VIDEO, Magi2Transformer

REFERENCE_VIDEO_FPS = 12.5


@dataclass
class References:
    """Reference latents of a request, in slot order per kind. ``audio_parents[k]`` is the index of the video whose
    own track audio k is, or -1 for a standalone audio."""

    audios: list[torch.Tensor] = field(default_factory=list)  # [T, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)


def tokens(latent: torch.Tensor) -> torch.Tensor:
    """[C, T, H, W] -> [T * H * W, C]."""
    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(shape, ref_shape, time_positions: Optional[torch.Tensor] = None, device=None):
    """[T * H * W, 9] coords (t, h, w, T, H, W, ref_T, ref_H, ref_W) of a (T, H, W) grid; ``time_positions`` [T]
    replace arange(T) on the time axis."""
    T, H, W = shape
    t = torch.arange(T, device=device, dtype=torch.float32) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(
        t,
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([T, H, W, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9-dim coords; text rows sit on that axis alone (``zero_thw``)."""
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


class _Clock:
    """Positions on the shared time axis (``time_pos_fps`` units per second) of video latents and audio rows."""

    def __init__(self, cfg: DataProxyConfig, stride: int, device) -> None:
        self.cfg, self.stride, self.device = cfg, stride, device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        """Span of ``latent_t`` latents: the first frame alone, then ``stride`` frames each."""
        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, n: int) -> float:
        return n / self.cfg.audio_latent_fps if n > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: Optional[float] = None) -> torch.Tensor:
        """The first latent is the first frame alone, at 0; the others at the centres of equal shares of the rest."""
        seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device)
        if latent_t == 1:
            return zero
        chunk = (seconds - 1.0 / fps) / (latent_t - 1)
        idx = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + chunk * (idx + 0.5)]) * self.cfg.time_pos_fps

    def audio_positions(self, n: int, start: float, seconds: Optional[float] = None) -> torch.Tensor:
        idx = torch.arange(n, device=self.device, dtype=torch.float32)
        step = 1.0 / self.cfg.audio_latent_fps if seconds is None else seconds / n
        return start + (idx + 0.5) * step * self.cfg.time_pos_fps


def _coords(
    cfg: DataProxyConfig, grid, fps: float, stride: int, audio_len: int, text_len: int, refs: References, device
) -> list:
    """Grouped multimodal coords. On the text axis the video, the audio and every reference slot are one position
    each and the text one per token; on the time axis the generated clip (its video at ``fps``) comes first and the
    references (videos at ``REFERENCE_VIDEO_FPS``) follow one after another, each a second apart, a video and its own
    track sharing a slot."""
    clock, tpf, ref_fps = _Clock(cfg, stride, device), cfg.time_pos_fps, REFERENCE_VIDEO_FPS
    T, H, W = grid
    seconds = max(clock.video_seconds(T, fps), clock.audio_seconds(audio_len))
    coords, cursor = [], 0

    def add(value, group, text=False):
        n = value.shape[0]
        axis = torch.arange(group, group + n, device=device) if text else torch.full((n,), group, device=device)
        coords.append(to_4axis(value, axis, zero_thw=text))

    add(get_coords((T, H, W), (T, H, W), clock.video_positions(T, fps, seconds), device), cursor)
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, device), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1), device=device), cursor, text=True)
        cursor += text_len + 1

    paired = {p: k for k, p in enumerate(refs.audio_parents) if p != -1}
    slots = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], ref_fps)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))
    where, start = {}, (seconds + 1.0) * tpf
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * tpf

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        n = audio.shape[0]
        add(get_coords((n, 1, 1), (n, 1, 1), clock.audio_positions(n, t0), device), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2:]
        add(get_coords((1, h, w), (1, h, w), torch.tensor([t0], device=device), device), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1:]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, ref_fps), device), group)
    return coords


class Sequence:
    """The rows of one request, the same at every denoising step but for the noisy video and audio (and their
    times): text [L, 5120] (the joint prompt features), the video at ``fps`` on a ``grid`` latent grid, ``audio_len``
    audio rows and the references grouped by slot."""

    def __init__(
        self,
        cfg: DataProxyConfig,
        *,
        grid: tuple[int, int, int],
        fps: float,
        stride: int,
        audio_len: int,
        text: torch.Tensor,
        refs: References,
        device: torch.device,
    ) -> None:
        self.cfg, self.grid, self.device = cfg, grid, device
        self.V, self.A, L = math.prod(grid), audio_len, text.shape[0]
        chunks = [(AUDIO, a) for a in refs.audios]
        chunks += [(VIDEO, tokens(i)) for i in refs.images] + [(VIDEO, tokens(v)) for v in refs.videos]
        sizes = [self.V, self.A, L] + [rows.shape[0] for _, rows in chunks]
        self.valid = sum(sizes)
        self.total = math.ceil(self.valid / parallel.world_size()) * parallel.world_size()
        pad = self.total - self.valid

        modality = [VIDEO, AUDIO, TEXT] + [m for m, _ in chunks] + [TEXT]
        self.modality = torch.repeat_interleave(
            torch.tensor(modality, device=device), torch.tensor(sizes + [pad], device=device)
        )
        pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=device)
        pad_coords = to_4axis(pad_coords, torch.zeros(pad, device=device), zero_thw=True)
        self.coords = torch.cat(_coords(cfg, grid, fps, stride, audio_len, L, refs, device) + [pad_coords])

        # Latent rows of everything but the noisy video and audio; text rows: the text, then the padding.
        self.static_x = torch.zeros(self.total, 64, device=device)
        start = self.V + self.A + L
        for _, rows in chunks:
            self.static_x[start : start + rows.shape[0], : rows.shape[1]] = rows.float()
            start += rows.shape[0]
        self.text = torch.cat([text, text.new_zeros(pad, text.shape[1])])

    def forward(
        self, model: Magi2Transformer, video: torch.Tensor, video_t: torch.Tensor, audio: torch.Tensor, audio_t: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Velocity of the video [C, T, H, W] (diffusion time ``video_t`` [T] per latent frame) and audio [A, 64]
        (``audio_t``). Returns the video [C, T, H, W] and audio [A, 64] velocities, fp32."""
        x = self.static_x.clone()
        x[: self.V, : video.shape[0]] = tokens(video).float()
        raw_t = torch.zeros(self.total, device=self.device)
        raw_t[: self.V] = video_t.float().to(self.device).repeat_interleave(self.V // video_t.numel())
        if self.A:
            x[self.V : self.V + self.A, : audio.shape[1]] = audio.float()
            raw_t[self.V : self.V + self.A] = audio_t
        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, raw_t)
        time_features[self.valid :] = 0

        out = model(x, self.text, self.coords, self.modality, time_features, self.valid)
        T, H, W = self.grid
        video_v = out[: self.V, : video.shape[0]].reshape(T, H, W, -1).permute(3, 0, 1, 2)
        audio_v = out[self.V : self.V + self.A]
        return video_v, audio_v
