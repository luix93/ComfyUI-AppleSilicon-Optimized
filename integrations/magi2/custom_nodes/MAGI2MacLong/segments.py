"""Probe the dense projection plan above the normal token limit.

Always partition the four-stream buffer before projecting it. Even on this
machine a single full-size tensor can have more than 2^31 elements. Preserve
each modality's ordering, last partial block, and the original per-head MPS
route, including the discontinuity at 65,536 tokens.
"""

from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace


@lru_cache(maxsize=4)
def bounded(base):
    class Segments(base):
        def residual_input(self, branch, h, ctx, post, res, x):
            start = 0
            for modality, size in enumerate(ctx.sizes):
                for i in range(0, size, 32768):
                    n = min(size - i, 32768)
                    piece = slice(start + i, start + i + n)
                    sizes = [0] * 3
                    sizes[modality] = n
                    sub = SimpleNamespace(sizes=sizes)
                    if not super().residual_input(branch, h[piece], sub, post[piece], res[piece], x[piece]):
                        return False
                start += size
            return True

    return Segments


@dataclass(eq=False)
class Extend:
    native: object
    kernels: object
    projections: object

    def __call__(self, *args):
        return self.native(*args)

    def layer_plan(self, ctx, options, hidden, index):
        n = len(hidden)
        if n <= 65536:
            return self.native.layer_plan(ctx, options, hidden, index)
        if (
            n > 122880
            or n != ctx.valid
            or not ctx.identity_order
            or len(ctx.sizes) != 3
            or min(ctx.sizes) < 0
            or sum(ctx.sizes) != n
            or options.token_chunk != 2048
            or options.mps_projection_rows
            or not 0 <= index < 40
            or not self.kernels._bf16(hidden, (n, 24576))
            or self.native.weights._available_ram() < 32 * (1 << 30)
        ):
            return None
        return bounded(self.projections.Plan)(self.native)
