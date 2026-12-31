"""Optional M5 Ultra BF16 path. Loading the package does not change any GPU dispatch."""

import logging
from dataclasses import replace

log = logging.getLogger(__name__)


class MAGI2NativeMetal:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "select"
    DESCRIPTION = (
        "Experimental BF16 kernels for MAGI-2 INT4 ConvRot on the tested M5 Ultra. "
        "Use 64 experts and a 2048 token chunk. The optional stream patch activates additional "
        "exact projection kernels through direct unpack. Keeps full attention and every step."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "swap": ("MAGI2_SWAP",),
                "bf16_attention": ("BOOLEAN", {"default": True}),
                "bf16_experts": ("BOOLEAN", {"default": True}),
                "direct_unpack": ("BOOLEAN", {"default": True}),
            }
        }

    def select(self, swap, bf16_attention=True, bf16_experts=True, direct_unpack=True):
        if not (bf16_attention or bf16_experts or direct_unpack):
            return (swap,)
        from . import kernels

        if not kernels.supported():
            log.warning("MAGI-2 native Metal is untested on this build. Using the incoming settings.")
            return (swap,)
        fields = ("mps_attention", "mps_experts", "mps_linear", "mps_reuse", "mps_projection_rows")
        package = type(swap).__module__.rsplit(".", 1)[0]
        if not all(hasattr(swap, k) for k in fields) or not kernels.compatible_backend(package):
            log.warning("MAGI-2 BF16 needs the tested Apple Silicon wrapper. Using the incoming settings.")
            return (swap,)
        if any(getattr(swap, k) is not None for k in fields[:-1]) or swap.mps_projection_rows:
            raise ValueError("Connect the BF16 node directly to MAGI-2 Block Swap.")
        if (swap.experts_per_batch, swap.token_chunk, swap.fast_grouped_mm) != (64, 2048, True):
            raise ValueError(
                "This BF16 test requires 64 experts, 2048 token chunks and fast_grouped_mm enabled."
            )
        native = kernels.provider(package)
        if bf16_attention:
            kernels.attention_lib()
        if bf16_experts:
            kernels.product_lib()
        hooks = (native.prepare, native.grouped, native.activated_down, native.expert)
        log.info(
            "MAGI-2 native BF16 on M5 Ultra, sink attention %s, grouped experts %s, direct unpack %s",
            bf16_attention,
            bf16_experts,
            direct_unpack,
        )
        return (
            replace(
                swap,
                mps_attention=native.attention if bf16_attention else None,
                mps_experts=hooks if bf16_experts else None,
                mps_linear=native if direct_unpack else None,
            ),
        )


NODE_CLASS_MAPPINGS = {"MAGI2NativeMetal": MAGI2NativeMetal}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2NativeMetal": "MAGI-2 · M5 Ultra BF16 (experimental)"}
