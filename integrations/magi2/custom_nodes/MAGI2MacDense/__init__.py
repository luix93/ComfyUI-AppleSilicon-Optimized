"""Per-workflow MAGI-2 Metal experiments. Importing the node makes no dispatch changes."""

import logging
from dataclasses import replace

log = logging.getLogger(__name__)


class MAGI2DenseMetal:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "select"
    DESCRIPTION = (
        "Optional approximations for full MAGI-2 on the M5. These can change video and audio. "
        "Leave all switches disabled and reuse Off for standard PyTorch BF16 attention and experts."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "swap": ("MAGI2_SWAP",),
                "int8_attention": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Dense Metal. Approximate all valid attention scores and products with tiled INT8 arithmetic and grouped KV heads.",
                    },
                ),
                "int8_experts": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Quantize the rotated inputs of routed expert projections per row. Requires fast_grouped_mm.",
                    },
                ),
                "reuse": (
                    ["Off", "Guarded", "Fast", "Alternate"],
                    {
                        "default": "Off",
                        "tooltip": "Optional residual reuse. For sufficiently similar video AND audio, reuse the middle 36 layers and read no expert banks on that pass. Changes output. Requires Metal prefetch.",
                    },
                ),
            },
            "optional": {
                "int8_linear": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Quantize rotated inputs to dense INT4 attention, feed-forward and merge projections. The routing split projection stays BF16.",
                    },
                ),
                "video_tiles": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Experimental 8×8 video tiles. Keep selected tiles and summarize the rest. Audio and text use all keys. Requires INT8 attention. Changes output.",
                    },
                ),
                "tile_percent": (
                    "FLOAT",
                    {
                        "default": 25.0,
                        "min": 10.0,
                        "max": 100.0,
                        "step": 2.5,
                        "tooltip": "With video tiles enabled, keep this percentage of eligible video tiles at full detail. Lower values change the output more. Disable video_tiles for ordinary dense attention.",
                    },
                ),
                "temporal_tiles": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When video tiles are on, group pairs of latent frames after the first frame. This covers more of some grids, including 640 × 352, and changes the picture and sound.",
                    },
                ),
            },
        }

    def select(
        self,
        swap,
        int8_attention,
        int8_experts,
        reuse,
        int8_linear=False,
        video_tiles=False,
        tile_percent=25.0,
        temporal_tiles=False,
    ):
        if not hasattr(swap, "mps_linear"):
            raise RuntimeError("The Metal options node needs the matching patched MAGI-2 wrapper.")
        if int8_experts and not swap.fast_grouped_mm:
            raise ValueError("Enable fast_grouped_mm to use INT8 expert activations")
        if reuse != "Off" and not swap.prefetch:
            raise ValueError("Residual reuse requires prefetch")
        if video_tiles and not int8_attention:
            raise ValueError("Enable INT8 attention to use video tiles")
        att = expert = policy = linear = None
        if int8_linear:
            from .magi2_linear import prepare

            linear = prepare
        if video_tiles:
            from .tiles import VideoTiles

            att = VideoTiles(tile_percent / 100, use_time=temporal_tiles)
        elif int8_attention:
            from .magi2_dense import attention

            att = attention
        if int8_experts:
            from .magi2_expert import expand, project, project_glu, project_indexed

            expert = (expand, project, project_glu, project_indexed)
        if reuse != "Off":
            from .reuse import MODES

            policy = MODES[reuse]
        log.info(
            "MAGI-2 Metal options: INT8 attention %s, INT8 expert activations %s, residual reuse %s, INT8 linear %s, video tiles %s",
            int8_attention,
            int8_experts,
            reuse,
            int8_linear,
            video_tiles,
        )
        return (replace(swap, mps_attention=att, mps_experts=expert, mps_reuse=policy, mps_linear=linear),)


NODE_CLASS_MAPPINGS = {"MAGI2DenseMetal": MAGI2DenseMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2DenseMetal": "MAGI-2 Metal options (M5)"}
