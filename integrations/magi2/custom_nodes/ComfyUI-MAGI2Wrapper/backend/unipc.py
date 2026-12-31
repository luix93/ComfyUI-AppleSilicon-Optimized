"""Second-order BH2 updates for MAGI-2 rectified flow, one evaluation per step.

Adapted for the Mac wrapper from alisson-anjos/MAGI-2-ComfyUI at a79a0ca5
(backend/unipc_rf.py and the audio time mapping in backend/pipeline.py).
"""
import math
from typing import NamedTuple

import torch


def timesteps(steps, video_shift, audio_shift, sampler_name):
    """CPU time grids for the two modalities. Keep the original Euler rounding."""
    if sampler_name in ("euler", "unipc2_bh2_shifted"):
        t = torch.linspace(1., 0., steps + 1, device="cpu")
        return (video_shift * t / (1 + (video_shift - 1) * t),
                audio_shift * t / (1 + (audio_shift - 1) * t))
    if sampler_name != "unipc2_bh2_logsnr":
        raise ValueError(f"Unknown MAGI-2 sampler: {sampler_name}")

    # Space the inner knots uniformly in log-SNR between Euler-16's 15/16 and 1/16.
    if steps < 3:
        t = torch.linspace(1., 0., steps + 1, dtype=torch.float64, device="cpu")
    else:
        edge = math.log(15)
        inner = torch.linspace(edge, -edge, steps - 1, dtype=torch.float64, device="cpu").sigmoid()
        t = torch.cat((inner.new_ones(1), inner, inner.new_zeros(1)))
    video = (video_shift * t / (1 + (video_shift - 1) * t)).float()
    # The reference derives audio from the rounded video knot. Keep doubles on the CPU.
    v = video.double()
    t = v / (video_shift - (video_shift - 1) * v)
    return video, audio_shift * t / (1 + (audio_shift - 1) * t)


class _History(NamedTuple):
    clean: torch.Tensor
    base: torch.Tensor
    slope_term: torch.Tensor | float
    correction: float
    weight: float
    h: float


class UniPC2:
    """Each audio or video trajectory owns one previous BH2 predictor."""

    def __init__(self):
        self.previous = None

    def step(self, x, velocity, sigma, target):
        s, t = float(sigma), float(target)
        clean = x - s * velocity.float()
        if t == 0:
            self.previous = None
            return clean

        prev = self.previous
        if prev is not None:
            delta = prev.slope_term + prev.correction * (clean - prev.clean)
            x = prev.base + prev.weight * delta
        ratio = t / s
        weight = 1 - ratio
        base = ratio * x + weight * clean
        if s == 1:  # Infinite log-SNR interval at the initial noise endpoint.
            self.previous = None
            return base

        h = math.log((1 - t) * s / (t * (1 - s)))
        if prev is None:
            self.previous = _History(clean, base, 0., .5, weight, h)
            return base

        r = -prev.h / h
        b = math.expm1(-h)
        phi = b / (-h) - 1
        first = phi / b
        second = (2 * phi / (-h) - 1) / b
        coeff = (second - first) / (r - 1)
        slope = (prev.clean - clean) / r
        self.previous = _History(clean, base, coeff * slope, first - coeff, weight, h)
        return base + (.5 * weight) * slope
