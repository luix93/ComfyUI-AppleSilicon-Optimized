"""Per-workflow MAGI-2 Spark attention. No global interception or shared clip state."""

from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
import logging
import math
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spark:
    dense: object
    fraction: float

    def __post_init__(self):
        if not 0.1 <= self.fraction <= 1:
            raise ValueError("Select 10 to 100 percent for MAGI-2 Spark")

    def for_grid(self, grid, sizes, valid, ordered, layer):
        from .backend import MAX_ROWS, attention

        if layer < 2 or layer >= 38 or self.fraction == 1:
            return self.dense
        if (
            not ordered
            or grid is None
            or len(grid) != 3
            or sizes is None
            or len(sizes) != 3
            or any(type(d) is not int or d <= 0 for d in grid)
            or min(sizes) < 0
            or sum(sizes) != valid
            or math.prod(grid) != sizes[0]
            or valid > MAX_ROWS
            or sizes[0] < 16 * 64
        ):
            if layer == 2:
                log.warning(
                    "MAGI-2 Spark is using dense INT8 for unsupported grid %s, sizes %s", grid, sizes
                )
            return self.dense
        tiles = sizes[0] // 64
        keep = math.ceil(tiles * self.fraction)
        if keep >= tiles:
            return self.dense
        if layer == 2:
            log.info(
                "MAGI-2 Spark GQA 8:1, rank 64, layers 2–37, %d/%d full video tiles per query tile and head, %d protected rows, grid %s",
                keep,
                tiles,
                valid - tiles * 64,
                grid,
            )
        return partial(attention, grid=tuple(grid), density=self.fraction, rank=64)

    def __call__(self, *args):
        raise RuntimeError("The installed MAGI-2 wrapper must support latent grids to use Spark.")


class MAGI2SparkMetal:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "select"
    DESCRIPTION = (
        "Optional Spark attention for MAGI-2 INT8 on the M5 Ultra. Connect after the INT8 "
        "selectors and before the transformer loader. Changes the picture and sound. "
        "Switch off for the incoming settings."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "swap": ("MAGI2_SWAP",),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Enable per-group video reblocking and per-head selection. Requires INT8 attention, video tiles off and reuse Off.",
                    },
                ),
                "tile_percent": (
                    "FLOAT",
                    {
                        "default": 12.5,
                        "min": 10.0,
                        "max": 100.0,
                        "step": 2.5,
                        "tooltip": "Percentage of complete video tiles evaluated in full for each video query tile and head. Remaining tiles contribute weighted summaries. At 100% use unchanged dense INT8.",
                    },
                ),
            }
        }

    def select(self, swap, enabled=False, tile_percent=12.5):
        if not enabled:
            return (swap,)
        base = getattr(swap, "mps_attention", None)
        module = getattr(base, "__module__", "")
        if not (
            module.endswith(".magi2_dense")
            and base is import_module(module).attention
            and getattr(swap, "mps_reuse", None) is None
        ):
            raise ValueError(
                "Spark needs MAGI-2 Metal options with INT8 attention on, video_tiles off and reuse Off. Connect the INT8 companion before Spark."
            )
        config = Spark(base, tile_percent / 100)
        if config.fraction == 1:
            return (swap,)
        import torch

        if (
            not torch.backends.mps.is_available()
            or getattr(torch.backends.mps, "get_name", lambda: "")() != "Apple M5 Ultra"
            or not hasattr(torch.mps, "compile_shader")
        ):
            raise RuntimeError(
                "MAGI-2 Spark requires the M5 Ultra and a Metal-enabled PyTorch with compile_shader."
            )
        from .backend import DENSE_DIR
        from .shader import source

        if Path(import_module(module).__file__).resolve().parent != DENSE_DIR.resolve():
            raise ValueError(
                "Install the matching MAGI2MacDense and MAGI2MacSpark in the same custom_nodes folder."
            )
        source(DENSE_DIR)
        log.info("MAGI-2 Spark enabled at %.2f%% video density with the learned sink", tile_percent)
        return (replace(swap, mps_attention=config),)


NODE_CLASS_MAPPINGS = {"MAGI2SparkMetal": MAGI2SparkMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2SparkMetal": "MAGI-2 · Spark attention (M5 Ultra)"}
