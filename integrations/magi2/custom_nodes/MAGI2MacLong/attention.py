"""Opt in to the same full-attention M5 kernel on longer BF16 sequences."""

from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
import logging
import hashlib
import json
import sys

log = logging.getLogger(__name__)
MINIMUM = 65537
MAXIMUM = 122880


@dataclass(frozen=True)
class Long:
    native: object
    kernels: object

    def accepts(self, q, k, v, sinks):
        n = len(q)
        torch = self.kernels.torch
        good = self.kernels._bf16
        return (
            MINIMUM <= n <= MAXIMUM
            and good(q, (n, 64, 128))
            and good(k, (n, 8, 128))
            and good(v, (n, 8, 128))
            and sinks.shape == (64,)
            and sinks.device == q.device
            and sinks.dtype == torch.float32
            and not torch.is_grad_enabled()
            and self.native.weights._available_ram() >= 24 * (1 << 30)
        )

    def __call__(self, q, k, v, sinks):
        if not self.accepts(q, k, v, sinks):
            return self.native.attention(q, k, v, sinks)
        # 122,880 rows keep every input and output below 2 GiB and all offsets in range.
        n = len(q)
        torch = self.kernels.torch
        attention_lib = self.kernels.attention_lib
        lib = attention_lib()
        tiles = n // 32 + 1
        kp = k.new_empty((8, tiles, 32, 128))
        vp = torch.empty_like(kp)
        out = torch.empty_like(q)
        lib.right_pair(k, v, kp, vp, n, 8, threads=(tiles * 512, 8), group_size=(128, 1))
        lib.native_sink(
            q,
            kp,
            vp,
            out,
            sinks.bfloat16().contiguous(),
            n,
            64,
            8,
            128**-0.5,
            threads=(((n + 15) // 16) * 128, 16),
            group_size=(128, 1),
        )
        return out


def checked(kernels):
    try:
        pins = json.loads(Path(__file__).with_name("tested.json").read_text())
        folder = Path(kernels.__file__).resolve().parent
        return all(hashlib.sha256((folder / name).read_bytes()).hexdigest() == v for name, v in pins.items())
    except (OSError, ValueError, TypeError):
        return False


class MAGI2LongMetal:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "select"
    DESCRIPTION = "Extend the tested M5 Ultra full BF16 attention kernel from 65,536 to 122,880 valid tokens. Connect immediately after M5 Ultra BF16 with all three options on."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"swap": ("MAGI2_SWAP",), "enabled": ("BOOLEAN", {"default": True})}}

    def select(self, swap, enabled=True):
        if not enabled:
            return (swap,)
        cls = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {}).get("MAGI2NativeMetal")
        if cls is None:
            raise ValueError("Enable MAGI2MacBF16 before selecting long BF16 attention.")
        kernels = import_module(cls.__module__ + ".kernels")
        package = type(swap).__module__.rsplit(".", 1)[0]
        if not kernels.supported() or not checked(kernels) or not kernels.compatible_backend(package):
            log.warning(
                "MAGI-2 long BF16 attention needs the tested M5 Ultra build. Keeping incoming settings."
            )
            return (swap,)
        native = kernels.provider(package)
        if not (
            swap.mps_attention == native.attention
            and swap.mps_linear is native
            and swap.mps_reuse is None
            and swap.mps_experts == (native.prepare, native.grouped, native.activated_down, native.expert)
        ):
            raise ValueError(
                "Connect the BF16 node with all three switches on. Other selectors must be removed."
            )
        log.info("MAGI-2 M5 Ultra long BF16 attention enabled for 65,537–122,880 tokens")
        return (replace(swap, mps_attention=Long(native, kernels)),)


NODE_CLASS_MAPPINGS = {"MAGI2LongMetal": MAGI2LongMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2LongMetal": "MAGI-2 · Long BF16 attention"}
