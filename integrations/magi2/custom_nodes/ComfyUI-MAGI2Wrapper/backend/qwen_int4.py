"""Stream Qwen3.5 AWQ GEMM or GPTQ Int4 shards using PyTorch and safetensors.

For both formats, groups run along the input axis. AWQ packs eight interleaved
output channels per word. GPTQ packs eight consecutive inputs per word but
stores its zero points across output channels. Decode only the current block.
"""

import json
from contextlib import ExitStack

from .text import PREFIX, _Weights

# Physical AWQ lane order is 0,2,4,6,1,3,5,7. Index it in logical channel order.
_AWQ_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)
_GPTQ_SHIFTS = tuple(range(0, 32, 4))
_CHUNK_ELEMENTS = 4 * 1024 * 1024


class Int4Weights(_Weights):
    """Read plain embeddings and unpack mixed-precision decoder layers."""

    def __init__(self, path, config):
        super().__init__(path)
        if isinstance(config, dict):
            quant = config.get("quantization_config", config)
        else:
            quant = getattr(config, "quantization_config", None)
        if hasattr(quant, "to_dict"):
            quant = quant.to_dict()
        if not quant or "quant_method" not in quant:
            # The Transformers text subconfig lacks the root quantization data.
            root = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
            quant = root.get("quantization_config", {})
        method = str(quant.get("quant_method", "")).lower()
        if method not in ("awq", "gptq") or quant.get("bits") != 4:
            raise ValueError("Expected 4-bit AWQ GEMM or GPTQ Qwen3.5-27B weights")
        self.group_size = quant.get("group_size", 128)
        if not isinstance(self.group_size, int) or (self.group_size != -1 and self.group_size <= 0):
            raise ValueError("Invalid Qwen INT4 group_size")
        self.awq = method == "awq"
        if self.awq:
            if str(quant.get("version", "gemm")).lower() != "gemm" or not quant.get("zero_point", True):
                raise ValueError("Only AWQ GEMM with explicit zero points is supported")
        else:
            fmt = quant.get("checkpoint_format") or quant.get("format") or "gptq"
            if fmt not in ("gptq", "gptq_v2"):
                raise ValueError(f"Unsupported GPTQ packing format: {fmt}")
            self.desc_act = quant.get("desc_act", False)
            self.symmetric = quant.get("sym") is True
            # Original GPTQ saves zero_point - 1. GPTQ v2 stores it directly.
            self.zero_offset = int(fmt == "gptq")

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
                stem = name.removesuffix("weight")
                if name.endswith(".weight") and stem + "qweight" in self.files:
                    if name in self.files:
                        raise ValueError(f"Conflicting plain and packed weights for {name}")
                    state[key] = self._decode(stem, param.shape, read, device)
                else:
                    value = read(name)
                    if value.shape != param.shape or value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        raise ValueError(f"Unexpected plain tensor for {name}: {value.shape}, {value.dtype}")
                    state[key] = value.to(device=device, dtype=torch.bfloat16)
        module.load_state_dict(state, strict=True, assign=True)

    def _decode(self, stem, shape, read, device):
        import torch

        if len(shape) != 2:
            raise ValueError(f"Expected a packed linear matrix for {stem}qweight")
        n, k = shape
        group = k if self.group_size == -1 else self.group_size
        if n % 8 or k % group or (not self.awq and group % 8):
            raise ValueError(f"{stem}qweight shape {tuple(shape)} is incompatible with group size {group}")
        groups = k // group
        qweight = read(stem + "qweight")
        qzeros = read(stem + "qzeros")
        scales = read(stem + "scales")
        packed_shape = (k, n // 8) if self.awq else (k // 8, n)
        if qweight.shape != packed_shape or qweight.dtype != torch.int32:
            raise ValueError(f"Expected {stem}qweight to be int32 {packed_shape}")
        if qzeros.shape != (groups, n // 8) or qzeros.dtype != torch.int32:
            raise ValueError(f"Expected {stem}qzeros to be int32 {(groups, n // 8)}")
        if scales.shape != (groups, n) or scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"Expected {stem}scales to be floating point {(groups, n)}")

        # Most GPTQ checkpoints use consecutive groups. A nontrivial g_idx
        # maps each logical input to its scale and zero row after act-order.
        index = None
        if not self.awq and (self.desc_act or stem + "g_idx" in self.files):
            g_idx = read(stem + "g_idx")
            if g_idx.shape != (k,) or g_idx.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Invalid {stem}g_idx shape or dtype")
            if not torch.equal(g_idx, torch.arange(k, dtype=g_idx.dtype) // group):
                if g_idx.min() < 0 or g_idx.max() >= groups:
                    raise ValueError(f"Out-of-range {stem}g_idx")
                index = g_idx.to(device=device, dtype=torch.long)

        shifts = torch.tensor(_AWQ_SHIFTS if self.awq else _GPTQ_SHIFTS, device=device, dtype=torch.int32)
        if not self.awq and self.symmetric:
            # Qwen3.5-27B-GPTQ-Int4 omits the format field but stores 0x88888888
            # directly. Legacy symmetric GPTQ stores 0x77777777. Both represent
            # midpoint 8. Validate the packed words before using that midpoint.
            low, high = torch.aminmax(qzeros)
            if low != high or low.item() not in (0x77777777, 0x88888888 - 2**32):
                raise ValueError(f"Unsupported symmetric GPTQ zero points for {stem}qzeros")
            zeros = torch.full((groups, n), 8.0, device=device, dtype=torch.float32)
        else:
            zeros = (qzeros.to(device).unsqueeze(-1) >> shifts).bitwise_and_(15).view(groups, n).float()
            if not self.awq:
                zeros.add_(self.zero_offset)
        scales = scales.to(device=device, dtype=torch.float32)
        packed = qweight.to(device)
        result = torch.empty((n, k), device=device, dtype=torch.bfloat16)
        # Bound transient INT32 / FP32 storage even for 17408-wide MLPs.
        step = group * max(1, _CHUNK_ELEMENTS // (n * group))
        for start in range(0, k, step):
            stop = min(k, start + step)
            if self.awq:
                words = packed[start:stop].unsqueeze(-1) >> shifts
            else:
                words = packed[start // 8:stop // 8].unsqueeze(1) >> shifts[:, None]
            values = words.bitwise_and_(15).view(-1, n).float()
            if index is None:
                rows = slice(start // group, stop // group)
                values.view(-1, group, n).sub_(zeros[rows, None]).mul_(scales[rows, None])
            else:
                ids = index[start:stop]
                values.sub_(zeros.index_select(0, ids)).mul_(scales.index_select(0, ids))
            result[:, start:stop].copy_(values.T)
        return result
