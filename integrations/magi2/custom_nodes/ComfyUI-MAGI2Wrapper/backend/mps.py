"""Apple Metal acceleration for MAGI-2. No device discovery at import time."""

from functools import lru_cache
from pathlib import Path

import torch

# The reduction order belongs to this pinned MPS build. Keep the portable
# torch.mean fallback for shorter rows and every other torch version.
_MATCH_MOMENTS = getattr(torch.version, "git_version", None) == "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_name("magi2.metal").read_text())


def unpack_int4(q, scale):
    """Expand low-nibble-first signed weights with one FP32 scale per output row."""
    if (
        q.device.type != "mps"
        or q.dtype != torch.int8
        or q.ndim not in (2, 3)
        or scale.dtype != torch.float32
        or scale.shape != q.shape[:-1]
        or scale.device != q.device
        or not q.is_contiguous()
        or not scale.is_contiguous()
        or q.shape[-1] % 64
        or not 0 < q.numel() < 2**31
        or not hasattr(torch.mps, "compile_shader")
    ):
        return None
    out = q.new_empty((*q.shape[:-1], 2 * q.shape[-1]), dtype=torch.bfloat16)
    _library().magi_unpack(q, scale, out, q.shape[-1] // 4, threads=(q.numel() // 4,), group_size=(256,))
    return out


def gguf_into(packed, kind, dst):
    """Decode complete Qwen blocks directly to a contiguous BF16 destination."""
    size = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "Q8_0": 34}.get(kind)
    if (
        size is None
        or dst.dtype != torch.bfloat16
        or not dst.is_contiguous()
        or packed.dtype != torch.uint8
        or not packed.is_contiguous()
        or dst.device != packed.device
        or dst.device.type != "mps"
        or not hasattr(torch.mps, "compile_shader")
    ):
        return False
    count = 32 if size == 34 else 256
    if not 0 < dst.numel() < 2**31 or dst.numel() % count or packed.numel() != dst.numel() // count * size:
        return False
    _library().magi_gguf(packed, dst, size, threads=(dst.numel(),), group_size=(256,))
    return True


def _valid_bf16(x):
    return (
        x.device.type == "mps"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and 0 < x.numel() < 2**31
        and not (torch.is_grad_enabled() and x.requires_grad)
        and hasattr(torch.mps, "compile_shader")
    )


def swiglu(pair):
    """Apply the FP32 clamped gate and up projection, rounded back to BF16."""
    if not _valid_bf16(pair) or pair.shape[-1] % 8:
        return None
    d = pair.shape[-1] // 2
    result = pair.new_empty((*pair.shape[:-1], d))
    _library().magi_swiglu(pair, result, d // 4, threads=(result.numel() // 4,), group_size=(256,))
    return result


def mix_input(streams, pre):
    """Reduce four streams using the MPS FP32 contraction order."""
    if not (_valid_bf16(streams) and _valid_bf16(pre)):
        return None
    tokens, n, width = streams.shape
    if n != 4 or width != 6144 or pre.shape != (tokens, n):
        return None
    mixed = streams.new_empty((tokens, width))
    _library().mix_pre(streams, pre, mixed, width // 4, threads=(mixed.numel() // 4,), group_size=(256,))
    return mixed


def finish_residual(streams, branch, post, res):
    """Fuse the four-way FP32 residual contraction, branch update and BF16 cast."""
    if not all(_valid_bf16(x) for x in (streams, branch, post, res)):
        return False
    tokens, n, width = streams.shape
    if (
        n != 4
        or width % 4
        or branch.shape != (tokens, width)
        or post.shape != (tokens, n)
        or res.shape != (tokens, n, n)
    ):
        return False
    if width == 6144:
        _library().mix_post(
            streams, branch, post, res, width // 4, threads=(branch.numel() // 4,), group_size=(256,)
        )
    else:
        # MPS selects another contraction order for some smaller widths.
        mixed = torch.einsum("tij,tjc->tic", res.float(), streams.float()).contiguous()
        _library().magi_finish_residual(
            mixed, branch, post, streams, width // 4, threads=(branch.numel() // 4,), group_size=(256,)
        )
    return True


def rms_rows(x, scale, output):
    """Keep torch's reduction order and FP32 reciprocal square root.

    Read BF16 and square in registers for the measured contiguous cases.
    For short rows, PyTorch selects a different split reduction.
    """
    if x.ndim != 2 or not _valid_bf16(x):
        return None
    unscaled = scale is None
    if unscaled:
        if x.shape[1] != 24576 or output != torch.float32:
            return None
    elif (
        x.shape[1] != 6144
        or output != torch.bfloat16
        or scale.shape != (6144,)
        or scale.device != x.device
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
    ):
        return None
    lib = _library()
    shape = {"threads": (x.numel() // 4,), "group_size": (256,)}
    square = None
    if _MATCH_MOMENTS and len(x) >= 512:
        means = x.new_empty((len(x), 1), dtype=torch.float32)
        lib.magi_moment(x, means, x.shape[-1] // 4, threads=(len(x) * 32,), group_size=(256,))
    else:
        square = x.new_empty(x.shape, dtype=torch.float32)
        lib.magi_power(x, square, **shape)
        means = square.mean(-1, keepdim=True)
    inverse = torch.rsqrt(means + 1e-6)
    if unscaled:
        if square is None:
            square = x.new_empty(x.shape, dtype=torch.float32)
        lib.magi_normalize(x, inverse, square, x.shape[-1] // 4, **shape)
        return square
    del square
    out = torch.empty_like(x)
    lib.magi_rescale(x, inverse, scale, out, x.shape[-1] // 4, **shape)
    return out


def sinkhorn4(matrix, iterations, epsilon):
    """Match both four-element sums on the pinned MPS build for large batches."""
    if not (
        _MATCH_MOMENTS
        and iterations == 20
        and epsilon == 1e-12
        and matrix.device.type == "mps"
        and matrix.dtype == torch.float32
        and matrix.ndim == 3
        and matrix.shape[1:] == (4, 4)
        and matrix.is_contiguous()
        and matrix.storage_offset() % 4 == 0
        and 4096 <= len(matrix) < 2**26
        and not (matrix.requires_grad and torch.is_grad_enabled())
        and hasattr(torch.mps, "compile_shader")
    ):
        return None
    result = torch.empty_like(matrix)
    _library().magi_sinkhorn4(matrix, result, threads=(len(matrix),), group_size=(128,))
    return result


def apply_attention_gate(attended, gates):
    """Expand, multiply and round without writing an intermediate FP32 sequence."""
    if not (
        _valid_bf16(attended)
        and attended.ndim == 3
        and attended.shape[1:] == (64, 128)
        and gates.device == attended.device
        and gates.dtype == torch.float32
        and gates.shape == attended.shape[:2]
        and gates.is_contiguous()
        and attended.storage_offset() % 4 == 0
    ):
        return None
    part = attended.new_empty((len(attended), 8192))
    _library().magi_attention_gate(attended, gates, part, threads=(part.numel() // 4,), group_size=(256,))
    return part


def route_heads(src, routing, bias, scale):
    """Keep the per-head FP32 routing math and issue one count transfer per layer.

    Sorting within a row of [heads, tokens * 8] is independent for each head.
    Integer scatter counts are order independent. Preserve the stable order
    of tokens with the same expert, including top-k ties.
    """
    import torch.nn.functional as F

    heads = src.shape[1]
    weights, indices = [], []
    for h in range(heads):
        scores = torch.sigmoid(F.linear(src[:, h].float(), routing[h]))
        ids = (scores + bias[h]).topk(8, dim=-1).indices
        weights.append(F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * scale)
        indices.append(ids.flatten())
    del scores, ids
    flat = torch.stack(indices)
    order = flat.argsort(stable=True, dim=-1)
    sorted_w = torch.stack(weights).view(heads, -1).gather(1, order)
    tokens = order // 8
    counts = torch.zeros(heads, routing.shape[1], dtype=torch.int32, device=src.device)
    counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int32))
    return list(zip(tokens, sorted_w, order, counts.tolist(), strict=True))


def reduce_experts(rows, weights, order):
    """Sum eight projections in a fixed expert order for each token, in FP32."""
    count, dim = rows.shape
    # order maps each sorted contribution to its original token and top-k slot.
    # Invert that permutation, then sort each token's 8 positions by expert.
    inverse = torch.empty(count, device=rows.device, dtype=torch.int32)
    inverse.scatter_(0, order, torch.arange(count, device=rows.device, dtype=torch.int32))
    pos = inverse.view(-1, 8).sort(-1).values
    result = rows.new_empty(count // 8, dim)
    _library().magi_reduce8(
        rows, pos, weights, result, dim // 4, threads=(result.numel() // 4,), group_size=(256,)
    )
    return result


def qk_rope(raw, q_scale, k_scale, angles, q, k):
    """Use PyTorch's original FP32 row reduction, then fuse the elementwise work."""
    n = len(raw)
    if (
        raw.shape != (n, 10240)
        or q.shape != (n, 64, 128)
        or k.shape != (n, 8, 128)
        or not all(_valid_bf16(x) for x in (raw, q, k))
        or q_scale.shape != (128,)
        or k_scale.shape != (128,)
        or angles.shape not in ((n, 96), (n, 128))
        or any(
            x.dtype != torch.float32 or not x.is_contiguous() or x.device != raw.device
            for x in (q_scale, k_scale, angles)
        )
        or q.device != raw.device
        or k.device != raw.device
    ):
        return False

    # Keep query and key reductions separate. The reduction order for
    # short sequences can change if we concatenate all 72 heads first.
    if _MATCH_MOMENTS and n >= 64:
        means = raw.new_empty((n, 72), dtype=torch.float32)
        _library().magi_qk_moment(raw, means, threads=(n * 72 * 8,), group_size=(256,))
        inverse = torch.rsqrt(means + 1.0e-6)
    else:
        q_sq = q.new_empty(q.shape, dtype=torch.float32)
        k_sq = k.new_empty(k.shape, dtype=torch.float32)
        _library().magi_qk_power(raw, q_sq, k_sq, threads=(n * 72 * 32,), group_size=(256,))
        inverse = torch.cat(
            (torch.rsqrt(q_sq.mean(-1) + 1.0e-6), torch.rsqrt(k_sq.mean(-1) + 1.0e-6)), dim=-1
        )
        del q_sq, k_sq
    _library().magi_qk_rope(
        raw,
        inverse,
        q_scale,
        k_scale,
        angles,
        q,
        k,
        angles.shape[1] // 8,
        threads=(n * 72 * 16,),
        group_size=(256,),
    )
    return True
