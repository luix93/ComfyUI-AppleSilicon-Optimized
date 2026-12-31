"""Stream llama.cpp Qwen3.5 GGUF tensors into one HF decoder block at a time.

The inverse transforms follow ggml-org/llama.cpp conversion/qwen.py
(Qwen3NextModel, _LinearAttentionVReorderBase and Qwen3_5TextModel).
The GGUF token list is not used. MAGI's tokenizer and chat template are fixed.
"""

from contextlib import contextmanager
from pathlib import Path

import torch

_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.norm.weight": "ssm_norm.weight",
}
# Newer converters may concatenate projections sharing an input.
_MERGED = {
    "attn_qkv.weight": ("attn_qkv_gate.weight", False),
    "attn_gate.weight": ("attn_qkv_gate.weight", True),
    "ssm_beta.weight": ("ssm_beta_alpha.weight", False),
    "ssm_alpha.weight": ("ssm_beta_alpha.weight", True),
}
_FAST = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}
_CHUNK_ELEMENTS = 4 << 20


def _unpack(data, kind):
    """Expand a chunk of complete GGML blocks on the GPU, in float32."""
    def fp16(b):
        return b.contiguous().view(torch.float16).float()

    if kind == "Q8_0":
        b = data.reshape(-1, 34)
        return fp16(b[:, :2]) * b[:, 2:].view(torch.int8).float()
    if kind == "Q6_K":
        b = data.reshape(-1, 210)
        low = b[:, :128].reshape(-1, 2, 1, 64)
        high = b[:, 128:192].reshape(-1, 2, 1, 32)
        scale = fp16(b[:, -2:]) * b[:, 192:208].view(torch.int8).float()
        shifts = torch.arange(4, device=b.device, dtype=torch.uint8)
        lo = ((low >> (shifts[::2] * 2)[:, None]) & 15).reshape(-1, 2, 4, 32)
        hi = ((high >> (shifts * 2)[:, None]) & 3) << 4
        codes = (lo | hi).reshape(-1, 16, 16).float() - 32
        return (codes * scale.unsqueeze(-1)).reshape(-1, 256)
    if kind not in ("Q4_K", "Q5_K"):
        raise ValueError(f"Unknown GGML block layout {kind}")
    b = data.reshape(-1, 144 if kind == "Q4_K" else 176)
    # Eight 6-bit scales and eight 6-bit minima are interleaved in 12 bytes.
    a, m, tail = b[:, 4:16].split(4, dim=1)
    scale = torch.cat((a & 63, (tail & 15) | ((a >> 6) << 4)), dim=1)
    minimum = torch.cat((m & 63, (tail >> 4) | ((m >> 6) << 4)), dim=1)
    scale = fp16(b[:, :2]) * scale
    minimum = fp16(b[:, 2:4]) * minimum
    low = b[:, -128:].reshape(-1, 4, 32)
    codes = torch.stack((low & 15, low >> 4), dim=2).reshape(-1, 8, 32)
    if kind == "Q5_K":
        shifts = torch.arange(8, device=b.device, dtype=torch.uint8)
        codes |= ((b[:, None, 16:48] >> shifts[:, None]) & 1) << 4
    return (scale.unsqueeze(-1) * codes - minimum.unsqueeze(-1)).reshape(-1, 256)


def _decode(tensor, raw, shape, device, *, source=None, staged=None):
    """Transfer only packed chunks for common GPU formats. Use GGUF's decoder otherwise."""
    import gguf

    kind = tensor.tensor_type.name
    device = torch.device(device)
    # Keep vector norms and A coefficients in float32 until the inverse transforms.
    dtype = torch.float32 if len(shape) == 1 else torch.bfloat16
    result = torch.empty(shape, dtype=dtype, device=device)
    if (device.type == 'mps' and kind in _FAST and dtype == torch.bfloat16
            and source is not None and raw.flags.c_contiguous and raw.nbytes <= 256 * 1024**2
            and hasattr(torch.mps, '_host_alias_storage') and hasattr(torch.mps, 'compile_shader')):
        # A merged QKV projection may be a slice of a larger GGUF tensor.
        # Only read contiguous views within that tensor. Embedding rows are gathered separately.
        delta = raw.ctypes.data - tensor.data.ctypes.data
        if 0 <= delta and delta + raw.nbytes <= tensor.n_bytes:
            from .metal_stream import read_gguf
            from .mps import gguf_into
            cached = staged.get(tensor.name) if staged else None
            if cached is not None and cached.numel() == tensor.n_bytes:
                packed = cached[delta:delta+raw.nbytes]
            else:
                packed = read_gguf(source, tensor.data_offset + delta, raw.nbytes, device)
            if gguf_into(packed, kind, result):
                return result
    step = max(1, _CHUNK_ELEMENTS // shape[-1]) if len(shape) > 1 else shape[0]
    for start in range(0, shape[0], step):
        chunk = raw[start:start + step]
        target = result[start:start + step]
        if device.type == "mps" and kind in _FAST and dtype == torch.bfloat16:
            from .mps import gguf_into
            packed = torch.from_numpy(chunk.copy()).to(device)
            if gguf_into(packed, kind, target):
                continue
        if device.type == "cuda" and kind in _FAST:
            packed = torch.from_numpy(chunk.copy()).to(device)
            target.copy_(_unpack(packed, kind).reshape(target.shape))
        else:
            try:
                values = gguf.dequantize(chunk, tensor.tensor_type)
            except NotImplementedError as exc:
                raise ValueError(f"Unsupported GGUF encoding {kind} for {tensor.name}") from exc
            if not values.flags.writeable:
                values = values.copy()
            target.copy_(torch.from_numpy(values).reshape(target.shape))
    return result


def _restore(name, data, config):
    """Undo GGML's tiled V heads, RMSNorm offset, and SSM coefficient transform."""
    def untile(t, axis, width):
        keys = config.linear_num_key_heads
        repeats = config.linear_num_value_heads // keys
        return t.unflatten(axis, (repeats, keys, width)).transpose(axis, axis + 1).reshape(t.shape)

    if name == "ssm_a":
        data = (-data).log()
    elif name.endswith("norm.weight") and name != "ssm_norm.weight":
        data = data - 1
    if name in ("ssm_a", "ssm_dt.bias", "ssm_alpha.weight", "ssm_beta.weight"):
        data = untile(data, 0, 1)
    elif name in ("ssm_conv1d.weight", "attn_qkv.weight"):
        qk = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        data = torch.cat((data[:qk], untile(data[qk:], 0, config.linear_value_head_dim)))
        if name == "ssm_conv1d.weight":
            data = data.unsqueeze(1)
    elif name == "attn_gate.weight":
        data = untile(data, 0, config.linear_value_head_dim)
    elif name == "ssm_out.weight":
        data = untile(data, 1, config.linear_value_head_dim)
    return data.bfloat16().contiguous()


def _tensor_reader(gguf):
    """Use gguf's tensor index, omitting unused large tokenizer arrays.

    MAGI-2 always uses its separate HF tokenizer. Keep scalar metadata,
    architecture checks, alignment, tensor indexing and any unfamiliar data
    with gguf. Only use this shortcut with the tested little-endian reader.
    """
    import struct
    import sys
    from importlib.metadata import PackageNotFoundError, version

    base = gguf.GGUFReader
    if sys.byteorder != "little" or not hasattr(base, "_get_field_parts"):
        return base
    try:
        if version("gguf") != "0.19.0":
            return base
    except PackageNotFoundError:
        return base

    kind = gguf.GGUFValueType
    fields = (b"tokenizer.ggml.tokens", b"tokenizer.ggml.merges",
              b"tokenizer.ggml.scores", b"tokenizer.ggml.token_type")
    markers = tuple(struct.pack("<Q", len(name)) + name for name in fields)

    class TensorReader(base):
        def _get_field_parts(self, orig_offs, raw_type):
            if raw_type != kind.ARRAY or self.byte_order != "I":
                return super()._get_field_parts(orig_offs, raw_type)
            end = int(orig_offs) - 4
            if not any(end >= len(tag) and self.data[end-len(tag):end].tobytes() == tag
                       for tag in markers):
                return super()._get_field_parts(orig_offs, raw_type)
            data = self.data
            cursor = int(orig_offs)
            limit = len(data)
            if cursor + 12 > limit:
                raise ValueError("Truncated GGUF tokenizer array header")
            tag, count = struct.unpack_from("<IQ", data, cursor)
            cursor += 12
            if tag == kind.STRING:
                size_at = struct.Struct("<Q").unpack_from
                if count > (limit - cursor) // 8:
                    raise ValueError("Invalid GGUF tokenizer string count")
                for _ in range(count):
                    if cursor + 8 > limit:
                        raise ValueError("Truncated GGUF token length")
                    cursor += 8 + size_at(data, cursor)[0]
                    if cursor > limit:
                        raise ValueError("Truncated GGUF token")
            elif tag in (kind.INT32, kind.UINT32, kind.FLOAT32):
                cursor += 4 * count
                if cursor > limit:
                    raise ValueError("Truncated GGUF tokenizer values")
            else:
                return super()._get_field_parts(orig_offs, raw_type)
            # Only the local weight reader consumes this index. No caller
            # retrieves the tokenizer metadata fields via this object.
            return cursor - int(orig_offs), [], [], [kind.ARRAY, kind(tag)]
    return TensorReader


def _stage_ranges(tensors, index):
    """Bound each lookahead slot. Return full packed matrices, including merged QKV."""
    from .metal_stream import _padding

    prefix = f"blk.{index}."
    mib = 1024**2
    ranges = []
    total = 0
    for name, tensor in tensors.items():
        if not (name.startswith(prefix) and tensor.tensor_type.name in _FAST
                and len(tensor.shape) == 2 and tensor.data.flags.c_contiguous
                and mib <= tensor.n_bytes <= 256 * mib and tensor.n_bytes == tensor.data.nbytes):
            continue
        length = int(tensor.n_bytes)
        offset = int(tensor.data_offset)
        pad = _padding(offset, length)
        if offset < pad or total + length + pad > 320 * mib:
            continue
        ranges.append((name, offset - pad, pad, length + pad))
        total += length + pad
    return sorted(ranges, key=lambda span: -span[-1])


def _queue_layer(weights, index, device, pool, stop):
    """Stage directly into one layer's shared Metal buffers."""
    from .metal_stream import _host_buffer, _read

    items = _stage_ranges(weights.tensors, index)
    raw = {name: torch.empty(size, device=device, dtype=torch.uint8)
           for name, _, _, size in items}
    if not raw:
        return {}, []
    # MPS can recycle these allocations from the previous layer. CPU
    # writers must wait for all outstanding uses of those buffers.
    torch.mps.synchronize()
    futures = []
    chunk = 32 * 1024**2
    for name, start, pad, size in items:
        buf = _host_buffer(raw[name])
        for pos in range(0, size, chunk):
            futures.append(pool.submit(_read, weights.path, start + pos, buf[pos:pos+chunk], stop))
    return {name: raw[name][pad:] for name, _, pad, _ in items}, futures


class GGUFWeights:
    def __init__(self, path, config):
        try:
            import gguf
        except ImportError as exc:
            raise RuntimeError("Install gguf>=0.19.0 in ComfyUI's Python environment to use GGUF text encoders.") from exc

        path = Path(path)
        self.path = path
        reader = _tensor_reader(gguf)(path, mode="r")
        arch = reader.get_field("general.architecture")
        if not arch or arch.contents() != "qwen35":
            raise ValueError(f"Expected a Qwen3.5-27B language GGUF, got {path.name}")
        count = reader.get_field("split.count")
        if count and count.contents() > 1:
            raise ValueError("Select a single-file Qwen3.5-27B GGUF. Split GGUF archives are not supported.")
        self.config = config
        # The tensor views keep their mmap alive. Drop token metadata and the
        # reader itself instead of caching hundreds of thousands of strings.
        self.tensors = {t.name: t for t in reader.tensors}
        embed = self.tensors.get("token_embd.weight")
        if embed is None or tuple(embed.shape) != (config.hidden_size, config.vocab_size):
            raise ValueError("Expected a Qwen3.5-27B GGUF with the matching token embedding shape.")

    def embeddings(self, token_ids, device):
        embed = self.tensors["token_embd.weight"]
        ids = token_ids.reshape(-1).cpu().numpy()
        rows = embed.data[ids]
        return _decode(embed, rows, (len(ids), self.config.hidden_size), device).unsqueeze(0)

    @contextmanager
    def layer_reader(self, device, count):
        """One-block lookahead for Metal. Scope the reader and its buffers to this prompt."""
        import threading
        from concurrent.futures import ThreadPoolExecutor

        if (torch.device(device).type != "mps" or count < 1 or not hasattr(self, "path")
                or not hasattr(torch.mps, "_host_alias_storage") or not hasattr(torch.mps, "compile_shader")):
            yield self.layer
            return
        from .apple_memory import vm_stats
        initial = vm_stats()
        if initial is None or initial[0] < 12 * 1024**3:
            yield self.layer
            return

        stop = threading.Event()
        with ThreadPoolExecutor(4, thread_name_prefix="magi-qwen") as pool:
            pending = {}

            def load(i, module, target):
                if i not in pending:
                    self.layer(i, module, target)
                    return
                current, jobs = pending.pop(i)
                for job in jobs:
                    job.result()
                torch.mps.synchronize()
                if i + 1 < count:
                    pending[i + 1] = _queue_layer(self, i + 1, device, pool, stop)
                self.layer(i, module, target, staged=current)

            try:
                pending[0] = _queue_layer(self, 0, device, pool, stop)
                yield load
            finally:
                stop.set()
        pending.clear()

    def layer(self, i, module, device, *, staged=None):
        state = {}
        prefix = f"blk.{i}."
        for key, parameter in module.state_dict().items():
            name = _NAMES[key]
            tensor = self.tensors.get(prefix + name)
            shape = tuple(parameter.shape)
            expected = (shape[0], shape[-1]) if name == "ssm_conv1d.weight" else shape
            merged = None
            if tensor is None and name in _MERGED:
                merged, trailing = _MERGED[name]
                tensor = self.tensors.get(prefix + merged)
            if tensor is None:
                raise ValueError(f"Qwen3.5 GGUF is missing {prefix}{name}")
            actual = tuple(reversed(tensor.shape.tolist()))
            raw = tensor.data
            if merged is not None:
                c = self.config
                combined = (2 * c.linear_num_value_heads if merged == "ssm_beta_alpha.weight" else
                            2 * (c.linear_num_key_heads * c.linear_key_head_dim +
                                 c.linear_num_value_heads * c.linear_value_head_dim))
                if actual != (combined, c.hidden_size):
                    raise ValueError(f"Unexpected merged shape for {tensor.name}: {actual}")
                raw = raw[-shape[0]:] if trailing else raw[:shape[0]]
            elif actual != expected:
                raise ValueError(f"Unexpected shape for {tensor.name}: {actual}, expected {expected}")
            state[key] = _restore(name, _decode(tensor, raw, expected, device,
                                                source=getattr(self, 'path', None),
                                                staged=staged), self.config)
        module.load_state_dict(state, strict=True, assign=True)
