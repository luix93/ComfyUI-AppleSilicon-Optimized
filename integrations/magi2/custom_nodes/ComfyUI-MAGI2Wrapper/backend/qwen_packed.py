"""Layer-at-a-time BF16 decoding for Qwen/Qwen3.5-27B-FP8.

The official weights use 128x128 E4M3FN blocks. Embeddings, norms, convolutions
and some projections remain ordinary floating-point tensors. No FP8 GEMM or
quantized Transformers model is needed.
"""

import json
from contextlib import ExitStack

from .text import PREFIX, _Weights


class PackedWeights(_Weights):
    """Keep the original sparse embedding reads and unpack one decoder layer."""

    def __init__(self, path, config):
        super().__init__(path)
        # Qwen3_5TextConfig can discard the top-level quantization settings.
        if isinstance(config, dict):
            quant = config.get("quantization_config", config)
        else:
            quant = getattr(config, "quantization_config", None)
        if not quant or (isinstance(quant, dict) and "quant_method" not in quant):
            raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
            quant = raw.get("quantization_config", {})
        if hasattr(quant, "to_dict"):
            quant = quant.to_dict()
        if not isinstance(quant, dict) or quant.get("quant_method") != "fp8" or (
            quant.get("weight_block_size") not in ([128, 128], (128, 128))
        ):
            raise ValueError("Expected Qwen/Qwen3.5-27B-FP8 with 128x128 weight blocks")

    def layer(self, i, module, device):
        import torch
        from safetensors import safe_open

        prefix = f"{PREFIX}layers.{i}."
        state = {}
        with ExitStack() as stack:
            opened = {}

            def read(name):
                path = self.file(name)
                if path not in opened:
                    opened[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                return opened[path].get_tensor(name)

            for key, param in module.state_dict().items():
                name = prefix + key
                weight = read(name)
                if weight.shape != param.shape:
                    raise ValueError(f"{name} has shape {tuple(weight.shape)}, expected {tuple(param.shape)}")
                if weight.dtype == torch.float8_e4m3fn:
                    scale = read(name + "_scale_inv")
                    state[key] = _decode(weight, scale, name, device)
                elif weight.dtype in (torch.float32, torch.bfloat16, torch.float16) and (
                    name + "_scale_inv" not in self.files
                ):
                    state[key] = weight.to(device=device, dtype=torch.bfloat16)
                else:
                    raise ValueError(f"Unexpected Qwen tensor or quantization metadata for {name}: {weight.dtype}")
        module.load_state_dict(state, strict=True, assign=True)


def _decode(weight, scale, name, device):
    import torch

    if weight.ndim != 2 or any(dim % 128 for dim in weight.shape):
        raise ValueError(f"{name} must be a matrix aligned to 128x128 blocks")
    rows, cols = (dim // 128 for dim in weight.shape)
    if scale.shape != (rows, cols) or scale.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Invalid {name}_scale_inv, expected a BF16 or FP32 grid of shape {(rows, cols)}")
    # Transfer the FP8 payload first. BF16 represents every E4M3 value exactly.
    # Broadcast the dequantization multipliers in place, avoiding an expanded
    # scale grid or a second full-size copy of the largest projection.
    out = weight.to(device=device).bfloat16()
    out.view(rows, 128, cols, 128).mul_(scale.to(device=device)[:, None, :, None])
    return out
