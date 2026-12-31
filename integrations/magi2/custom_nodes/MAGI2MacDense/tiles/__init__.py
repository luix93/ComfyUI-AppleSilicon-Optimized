"""INT8 attention with optional spatial blocks on the MAGI-2 latent grid."""

import logging
import math
from dataclasses import dataclass
from functools import partial

from ..magi2_dense import attention as dense
from .attention import MAX_ROWS, MAX_VIDEO_TILES, attention as weighted
from .layout import spatial, temporal, temporal_rows

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoTiles:
    """No mutable clip state. Bind the actual latent grid anew in each call."""

    fraction: float = 0.25
    use_time: bool = False

    def __post_init__(self):
        if not 0.10 <= self.fraction <= 1:
            raise ValueError("The fraction of selected video tiles must be between 0.1 and 1.")

    def for_grid(self, grid, sizes, valid, ordered, layer):
        # The full reference implementation is still required on the two
        # input and two output layers, and for unsupported token layouts.
        if (
            layer < 2
            or layer >= 38
            or not ordered
            or grid is None
            or len(grid) != 3
            or len(sizes) != 3
            or sum(sizes) != valid
            or min(grid) <= 0
            or math.prod(grid) != sizes[0]
            or valid > MAX_ROWS
        ):
            if layer == 2:
                log.info("MAGI-2 spatial fallback for incompatible sequence, grid %s", grid)
            return dense
        t, h, w = grid
        blocks = temporal_rows(grid) // 64 if self.use_time else t * (h // 8) * (w // 8)
        if not (16 <= blocks <= MAX_VIDEO_TILES) or blocks * 64 < 0.6 * sizes[0]:
            if layer == 2:
                log.info("MAGI-2 spatial fallback for insufficient or oversized coverage, grid %s", grid)
            return dense
        if layer == 2:
            log.info(
                "MAGI-2 %s attention selects %d of %d video tiles per query tile and head, "
                "%d protected tokens, grid %s",
                "temporal" if self.use_time else "spatial",
                max(3, math.ceil(blocks * self.fraction)),
                blocks,
                valid - blocks * 64,
                grid,
            )
        if self.use_time:
            return partial(temporal, weighted, tuple(grid), self.fraction)
        return partial(spatial, weighted, tuple(grid), (1, 8, 8), self.fraction)

    def __call__(self, *args):
        raise RuntimeError("The installed MAGI-2 wrapper must support latent grids to use video tiles.")
