"""Grouped expert projections for single-device inference.

Inputs are already sorted by expert. The CUDA path uses a small table of row
tiles, so a busy expert never pads unrelated experts to its token count.
"""
import logging
from itertools import accumulate
from functools import lru_cache
from operator import index

import torch

from . import mps

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_devices = set()
_failed_int8_devices = set()
_failed_swiglu = set()
_failed_swiglu_rot = set()

if triton is not None:
    @triton.jit
    def _grouped_kernel(X, W, Y, Tiles,
                        N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        col = pid % (N // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Y + row[:, None] * N + col[None, :], acc, mask=row[:, None] < end)

    @triton.jit
    def _grouped_int8_kernel(X, Q, Scales, Y, Tiles, num_tiles,
                             N: tl.constexpr, K: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                             GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        n_blocks = N // BN
        group_size = GROUP_M * n_blocks
        group_id = pid // group_size
        first_tile = group_id * GROUP_M
        group_m = tl.minimum(num_tiles - first_tile, GROUP_M)
        in_group = pid % group_size
        tile = first_tile + (in_group % group_m)
        col = (in_group // group_m) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2).to(tl.int64)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = Q + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            bq = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            # Every signed int8 integer [-128, 127] converts losslessly to BF16.
            acc = tl.dot(a, tl.trans(bq.to(tl.bfloat16)), acc)
        s = tl.load(Scales + expert * N + col)
        tl.store(Y + row[:, None] * N + col[None, :], acc * s[None, :], mask=row[:, None] < end)

    @triton.jit
    def _swiglu7_kernel(Pairs, Out, count, D: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        # Each source row is [gate | up]. Only gate has an unbounded lower tail.
        src = i + i // D * D
        gate = tl.load(Pairs + src, mask=i < count, other=0.0).to(tl.float32)
        up = tl.load(Pairs + src + D, mask=i < count, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out + i, v, mask=i < count)

    @triton.jit
    def _swiglu7_rotate_kernel(Pairs, H16, Out, D: tl.constexpr):
        # ConvRot's 256x256 transform factors as H16 (x) H16, where H16 = (H4 (x) H4) / 4.
        # Reshaping each 256-wide block as [16, 16] gives H16 @ X @ H16 in 16 FMAs/element.
        pid = tl.program_id(0)
        blocks_per_row = D // 256
        row = (pid // blocks_per_row).to(tl.int64)
        blk = pid % blocks_per_row
        idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        src = row * (2 * D) + blk * 256 + idx
        gate = tl.load(Pairs + src).to(tl.float32)
        up = tl.load(Pairs + src + D).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        v = (gate * tl.sigmoid(1.702 * gate) * (up + 1.0)).to(tl.bfloat16).to(tl.float32)
        h16 = tl.load(H16 + idx)
        rot = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
        dst = row * D + blk * 256 + idx
        tl.store(Out + dst, rot)


@lru_cache(maxsize=8)
def _h16(device):
    h4 = 1 - 2 * torch.eye(4, device="cpu", dtype=torch.float32).flip(1)
    return (torch.kron(h4, h4) / 4.0).to(device=device, dtype=torch.float32).contiguous()


def can_use_triton_swiglu(device, dtype=torch.bfloat16):
    device = torch.device(device)
    return (triton is not None and device.type == "cuda" and not torch.version.hip
            and device not in _failed_swiglu and dtype == torch.bfloat16
            and torch.cuda.get_device_capability(device)[0] >= 8)


def swiglu7(pair, *, fast=True):
    """Apply MAGI-2's clamped SwiGLU in FP32, returning the input dtype."""
    if pair.ndim < 1 or not pair.shape[-1] or pair.shape[-1] % 2:
        raise ValueError("SwiGLU expects two equal projections along the last axis")
    if fast and pair.device.type == 'mps':
        out = mps.swiglu(pair)
        if out is not None:
            return out
    if (fast and can_use_triton_swiglu(pair.device, pair.dtype) and pair.is_contiguous()
            and 0 < pair.numel() < 2**31 and not (torch.is_grad_enabled() and pair.requires_grad)):
        try:
            d = pair.shape[-1] // 2
            with torch.cuda.device(pair.device):
                out = pair.new_empty((*pair.shape[:-1], d))
                _swiglu7_kernel[(triton.cdiv(out.numel(), 1024),)](
                    pair, out, out.numel(), d, 1024, num_warps=4)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_swiglu.add(pair.device)
            log.warning("MAGI-2 Triton SwiGLU unavailable on %s, using PyTorch: %s", pair.device, exc)
    gate, up = pair.chunk(2, dim=-1)
    gate, up = gate.float().clamp(max=7.0), up.float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(pair.dtype)


def swiglu7_rotate(pair, *, fast=True):
    """Fused clamped SwiGLU followed by ConvRot 256-wide orthogonal rotation."""
    if pair.ndim < 1 or not pair.shape[-1] or pair.shape[-1] % 2:
        raise ValueError("SwiGLU expects two equal projections along the last axis")
    d = pair.shape[-1] // 2
    if (fast and triton is not None and pair.is_cuda and not torch.version.hip
            and pair.device not in _failed_swiglu_rot and pair.dtype == torch.bfloat16
            and pair.is_contiguous() and d % 256 == 0
            and 0 < pair.numel() < 2**31 and not (torch.is_grad_enabled() and pair.requires_grad)
            and torch.cuda.get_device_capability(pair.device)[0] >= 8):
        try:
            rows = pair.numel() // (2 * d)
            blocks = rows * (d // 256)
            with torch.cuda.device(pair.device):
                out = pair.new_empty((*pair.shape[:-1], d))
                _swiglu7_rotate_kernel[(blocks,)](
                    pair, _h16(pair.device), out, d, num_warps=4)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_swiglu_rot.add(pair.device)
            log.warning("MAGI-2 fused SwiGLU+ConvRot unavailable on %s, using separate ops: %s",
                        pair.device, exc)
    from .weights import rotate
    return rotate(swiglu7(pair, fast=fast))


class _Groups:
    """One routed row batch. Share its tile map across gate/up and down."""

    def __init__(self, counts):
        self.counts = tuple(index(n) for n in counts)
        if any(n < 0 for n in self.counts):
            raise ValueError("Expert row counts cannot be negative")
        self.rows = sum(self.counts)
        self.bm = 32 if self.rows <= len(self.counts) * 32 else 64
        self.table = self.stream = None
        self.metal_offsets = None

    def device_table(self, device):
        # Keep the table local to this batch and stream. Portable execution
        # never builds a table or allocates pinned host memory.
        stream = torch.cuda.current_stream(device)
        if self.table is None or self.stream != stream:
            tiles, offset = [], 0
            for i, count in enumerate(self.counts):
                end = offset + count
                tiles.extend((start, end, i) for start in range(offset, end, self.bm))
                offset = end
            tab = torch.tensor(tiles, dtype=torch.int32, device="cpu", pin_memory=True)
            self.table = tab.to(device, non_blocking=True)
            self.stream = stream
        return self.table


def prepare_groups(counts):
    """Prepare a reusable per-batch grouping from a CPU list of row counts."""
    return counts if isinstance(counts, _Groups) else _Groups(counts)


def _fast(x, w, groups):
    _, n, k = w.shape
    bn, bk = 128, 64
    with torch.cuda.device(x.device):
        tab = groups.device_table(x.device)
        out = x.new_empty((x.shape[0], n))
        _grouped_kernel[(len(tab) * (n // bn),)](
            x, w, out, tab, n, k, groups.bm, bn, bk, num_warps=4, num_stages=3)
    return out


def _fast_int8(x, q, scale, groups):
    _, n, k = q.shape
    bn, bk = 128, 64
    scales = scale.reshape(-1)
    with torch.cuda.device(x.device):
        tab = groups.device_table(x.device)
        out = x.new_empty((x.shape[0], n))
        _grouped_int8_kernel[(len(tab) * (n // bn),)](
            x, q, scales, out, tab, len(tab), n, k, groups.bm, bn, bk, 8,
            num_warps=4, num_stages=3)
    return out


def can_use_int8_grouped_mm(device, data):
    """Return True when packed int8_tensorwise expert banks can skip dense BF16 unpack."""
    if len(data) != 2:
        return False
    q, scale = data
    device = torch.device(device)
    if (triton is None or device.type != "cuda" or torch.version.hip
            or device in _failed_int8_devices or q.ndim != 3 or q.dtype != torch.int8
            or scale.dtype != torch.float32 or q.device != device or scale.device != device
            or not q.is_contiguous() or not scale.is_contiguous()
            or q.requires_grad or scale.requires_grad
            or scale.shape not in ((*q.shape[:-1], 1), q.shape[:-1])):
        return False
    _, n, k = q.shape
    return (bool(q.numel()) and n > 0 and n % 128 == 0 and k % 64 == 0
            and q.numel() < 2**31 and torch.cuda.get_device_capability(device)[0] >= 8)


def grouped_mm_int8(x, q, scale, counts, *, fast=True):
    """Apply packed [E,N,K] int8 experts and [E,N,1]/[E,N] FP32 row scales to BF16 [M,K] rows."""
    if x.ndim != 2 or q.ndim != 3 or x.shape[1] != q.shape[2]:
        raise ValueError(f"Expected x[M,K] and q[E,N,K], got {x.shape} and {q.shape}")
    if q.dtype != torch.int8 or scale.dtype != torch.float32:
        raise ValueError(f"Expected int8 weights and float32 scales, got {q.dtype} and {scale.dtype}")
    if scale.shape not in ((*q.shape[:-1], 1), q.shape[:-1]):
        raise ValueError(f"Unexpected scale shape {scale.shape} for weights {q.shape}")
    if x.device != q.device or x.device != scale.device:
        raise ValueError("Inputs, weights and scales must share a device")
    groups = prepare_groups(counts)
    if len(groups.counts) != q.shape[0] or groups.rows != x.shape[0]:
        raise ValueError("Expected one nonnegative count per expert summing to the number of input rows")
    if not x.shape[0]:
        return x.new_empty((0, q.shape[1]))
    _, n, k = q.shape
    if (fast and not (torch.is_grad_enabled() and x.requires_grad)
            and x.dtype == torch.bfloat16 and x.is_contiguous()
            and max(x.numel(), x.shape[0] * n) < 2**31
            and can_use_int8_grouped_mm(x.device, (q, scale))):
        try:
            return _fast_int8(x, q, scale, groups)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_int8_devices.add(x.device)
            log.warning("MAGI-2 fused INT8 expert projection unavailable on %s, falling back to unpack: %s",
                        x.device, exc)
    w = (q.float() * scale.reshape(*q.shape[:-1], 1)).to(x.dtype)
    return grouped_mm(x, w, groups, fast=fast)


def _portable(x, w, counts):
    # Avoid a second output-sized allocation for cat().
    out = x.new_empty((x.shape[0], w.shape[1]))
    start = 0
    for i, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end], w[i].T, out=out[start:end])
            start = end
    return out


def grouped_mm(x, w, counts, *, fast=True):
    """Apply [E,N,K] expert weights to consecutive groups of [M,K] tokens.

    counts is a CPU sequence of E row counts or prepare_groups output. Fast mode
    accelerates aligned BF16 inference on supported CUDA and Metal devices. Other devices
    use one PyTorch matmul per nonempty expert.
    """
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[2]:
        raise ValueError(f"Expected x[M,K] and w[E,N,K], got {x.shape} and {w.shape}")
    if x.device != w.device or x.dtype != w.dtype:
        raise ValueError("Inputs and weights must share a dtype and device")
    groups = prepare_groups(counts)
    counts = groups.counts
    if len(counts) != w.shape[0] or groups.rows != x.shape[0]:
        raise ValueError("Expected one nonnegative count per expert summing to the number of input rows")
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad) and counts:
        return torch.cat([torch.nn.functional.linear(a, b) for a, b in zip(x.split(counts), w)])
    _, n, k = w.shape
    if (fast and x.device.type == "mps" and x.dtype == torch.bfloat16 and x.numel()
            and n % 16 == 0 and k % 16 == 0 and hasattr(torch.nn.functional, "grouped_mm")):
        if groups.metal_offsets is None:
            offsets = torch.tensor(list(accumulate(counts)), device="cpu", dtype=torch.int32)
            groups.metal_offsets = offsets.to(x.device, non_blocking=True)
        return torch.nn.functional.grouped_mm(x, w.transpose(-2, -1), offs=groups.metal_offsets)
    if (fast and triton is not None and x.is_cuda and x.device not in _failed_devices
            and x.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and x.numel() and n and n % 128 == 0 and k % 64 == 0
            and max(x.numel(), w.numel(), x.shape[0] * n) < 2**31
            and torch.cuda.get_device_capability(x.device)[0] >= 8):
        try:
            return _fast(x, w, groups)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(x.device)
            log.warning("MAGI-2 Triton expert projection unavailable on %s, using PyTorch: %s", x.device, exc)
    return _portable(x, w, counts)
