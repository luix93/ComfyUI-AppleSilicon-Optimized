"""Two bounded, opt-in accelerations for long MAGI-2 BF16 sequences."""

from dataclasses import replace
from importlib import import_module
import logging
import hashlib
import json
from pathlib import Path

from .attention import Long, MAGI2LongMetal as FullAttention
from .segments import Extend

log = logging.getLogger(__name__)


def has_hook(attention):
    try:
        folder = Path(attention.kernels.__file__).resolve().parent
        pin = json.loads((folder / "backend.json").read_text())["stream.py"]
        stream = Path(attention.native.stream.__file__)
        return (
            isinstance(pin, list)
            and len(pin) == 2
            and hashlib.sha256(stream.read_bytes()).hexdigest() == pin[1]
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


class MAGI2LongMetal(FullAttention):
    DESCRIPTION = (
        "Use after M5 Ultra BF16 with all three options on. Extends full attention to 122,880 tokens. "
        "The second switch also enables bounded projections above 65,536 tokens on the matching patched wrapper. "
        "Switch off enabled to bypass both changes."
    )

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        spec["required"]["long_projections"] = ("BOOLEAN", {"default": False})
        return spec

    def select(self, swap, enabled=True, long_projections=False):
        opts = super().select(swap, enabled)[0]
        if not (enabled and long_projections) or opts is swap:
            return (opts,)
        attention = opts.mps_attention
        if not isinstance(attention, Long) or not has_hook(attention):
            log.warning(
                "MAGI-2 bounded projections require the matching stream patch. Keeping standard projections."
            )
            return (opts,)
        module = import_module(attention.kernels.__package__ + ".projections")
        new = Extend(attention.native, attention.kernels, module)
        log.info("MAGI-2 long BF16 projections enabled with a 32 GiB memory guard")
        return (replace(opts, mps_linear=new),)


NODE_CLASS_MAPPINGS = {"MAGI2LongMetal": MAGI2LongMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2LongMetal": "MAGI-2 · Long BF16"}
