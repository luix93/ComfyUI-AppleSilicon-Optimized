"""Per-clip residual reuse for MAGI-2. Approximate, independent of weight retention.

The audio/video gate is informed by the public MAGI-2 W4A8 wrapper by
alisson-anjos (c79f6600f6a1346cddce159894cb6273390c35a9). This implementation
keeps BF16 endpoints on the Mac GPU, computes drift in bounded chunks and
makes its decision before scheduling any expert-bank reads. See README.md.
"""

import logging
import math
from dataclasses import dataclass

import torch

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Policy:
    warmup: int
    tail: int
    max_hits: int
    video: float
    audio: float

    def __call__(self, total):
        return ClipState(self, total)


MODES = {
    "Off": None,
    "Guarded": Policy(4, 3, 1, 0.065, 0.075),
    "Fast": Policy(3, 2, 2, 0.080, 0.092),
    # Wider gate. Always refresh the anchor immediately after a hit.
    "Alternate": Policy(2, 1, 1, 0.200, 0.260),
}


def drift(current, anchor):
    """Absolute change relative to the most recent full pass, without a full FP32 video copy."""
    if not len(current):
        return math.inf
    num = []
    den = []
    for a, b in zip(current.split(1024), anchor.split(1024)):
        old = b.float()
        num.append((a.float() - old).abs_().sum())
        den.append(old.abs_().sum())
    denom = torch.stack(den).sum()
    diff = torch.stack(num).sum() / denom.clamp_min(1.0e-6 * current.numel())
    return float(diff)


class ClipState:
    """One sampler invocation. The object never goes into the persistent weight session."""

    def __init__(self, policy, total):
        self.policy = policy
        self.total = total
        self.step = self.in_a_row = self.hits = 0
        self.before = self.after = self.sizes = None

    def start(self):
        self.step += 1
        p = self.policy
        return (
            p.warmup < self.step <= self.total - p.tail
            and self.in_a_row < p.max_hits
            and self.before is not None
            and self.after is not None
        )

    def can_store(self):
        return self.policy.warmup <= self.step < self.total - self.policy.tail

    def capture(self, x, sizes):
        # Drop stale endpoints promptly. Never retain a view of the in-place residual streams.
        self.in_a_row = 0
        self.before = self.after = self.sizes = None
        if self.can_store():
            self.before = x.clone()
            self.sizes = tuple(sizes)

    def finish(self, x):
        if self.before is not None:
            self.after = x.clone()

    def apply(self, x, sizes):
        if (
            self.sizes != tuple(sizes)
            or self.before is None
            or self.after is None
            or len(sizes) != 3
            or sum(sizes) != len(x)
            or x.shape != self.before.shape
            or self.after.shape != x.shape
            or x.dtype != self.before.dtype
            or x.device != self.before.device
        ):
            return False
        boundary = sizes[0]
        sound = slice(boundary, boundary + sizes[1])
        a = drift(x[sound], self.before[sound])
        v = drift(x[:boundary], self.before[:boundary])
        hit = math.isfinite(a) and math.isfinite(v) and a <= self.policy.audio and v <= self.policy.video
        log.info(
            "MAGI-2 reuse check %d/%d video %.5f audio %.5f, %s",
            self.step,
            self.total,
            v,
            a,
            "reuse layers 2-37" if hit else "full evaluation",
        )
        if not hit:
            return False
        # The previous outputs and inputs are both BF16. Subtract in FP32
        # here to avoid storing a rounded BF16 residual for all future hits.
        for live, pre, post in zip(x.split(1024), self.before.split(1024), self.after.split(1024)):
            live.copy_(post.float().sub_(pre.float()).add_(live.float()))
        self.in_a_row += 1
        self.hits += 1
        return True
