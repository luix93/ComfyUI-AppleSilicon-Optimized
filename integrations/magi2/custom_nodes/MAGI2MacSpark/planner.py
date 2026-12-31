"""Spark-Reblock for MAGI-2. Adapted from this pack's MiniMax H3 MPS path.

All eight Q heads contribute to a common KV metric. Each call computes a new
order. Only the small, geometry-only sampling indices and shaders are cached.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
import torch

SHADERS = Path(__file__).parent
TILE = 64


@lru_cache(maxsize=8)
def grid_order(grid):
    """3-D Hilbert index, omitting unused coordinates of the enclosing cube."""
    # Convert Cartesian coordinates to the transposed Hilbert integer by
    # undoing exchanges, then Gray coding. No padding tokens enter the metric.
    import numpy as np

    if len(grid) != 3 or min(grid) < 1:
        raise ValueError("Invalid video grid")
    X = np.indices(grid, dtype=np.int64).reshape(3, -1)
    bits = (max(grid) - 1).bit_length()
    if not bits:
        return torch.zeros(1, dtype=torch.long)
    for k in range(bits - 1, 0, -1):
        bit = 1 << k
        for i in range(3):
            mask = (X[i] & bit) != 0
            exchange = np.where(mask, 0, (X[0] ^ X[i]) & (bit - 1))
            X[0] ^= np.where(mask, bit - 1, exchange)
            X[i] ^= exchange
    X[1] ^= X[0]
    X[2] ^= X[1]
    correction = np.zeros_like(X[0])
    for bit in (1 << k for k in range(bits - 1, 0, -1)):
        correction ^= np.where(X[2] & bit, bit - 1, 0)
    X ^= correction
    order = np.zeros_like(correction)
    for k in range(bits - 1, -1, -1):
        for x in X:
            order = (order << 1) | ((x >> k) & 1)
    return torch.from_numpy(order.argsort(kind="stable"))


@lru_cache(maxsize=32)
def _landmarks(grid, device):
    count = math.prod(grid) // 64
    indices = ((torch.arange(count) * 2 + 1) * math.prod(grid)) // (2 * count)
    return grid_order(grid)[indices].to(device=device, dtype=torch.int32)


@lru_cache(maxsize=4)
def _planner(rank):
    if rank not in (16, 32, 64, 128):
        raise ValueError("Invalid Spark rank")
    return torch.mps.compile_shader(
        f"#define SPARK_RANK {rank}\n" + (SHADERS / "partition.metal").read_text()
    )


def _metric(q, hk, grid, rank):
    sample = q.index_select(0, _landmarks(grid, q.device))
    # A head-major view of short samples only. Never expand KV to Q width.
    sample = sample.view(len(sample), hk, -1, 128).transpose(0, 1).reshape(hk, -1, 128).float()
    # Pivot by the sampled second moment's diagonal. Ordering the small
    # sample (then scattering the factor back) leaves the long K untouched.
    order = sample.square().sum(1).argsort(dim=1, descending=True, stable=True)
    sample = sample.gather(2, order[:, None, :].expand_as(sample))
    moment = torch.bmm(sample.transpose(1, 2), sample) / sample.shape[1]
    diag = moment.diagonal(dim1=1, dim2=2)
    diag.add_(diag.mean(1, keepdim=True) * 0.001)
    factor, status = torch.linalg.cholesky_ex(moment, check_errors=False)
    factor = factor[:, :, :rank]
    unpermuted = torch.empty_like(factor)
    unpermuted.scatter_(1, order[:, :, None].expand_as(factor), factor)
    return unpermuted.to(torch.bfloat16).contiguous(), status


def _partition(raw, status, record=None):
    heads, n, rank = raw.shape
    lib = _planner(rank)
    device = raw.device
    x = torch.empty_like(raw, dtype=torch.float16, memory_format=torch.contiguous_format)
    ids = torch.empty((heads, n), device=device, dtype=torch.int32)
    nxt = torch.empty_like(ids)
    codes = torch.empty_like(ids, dtype=torch.int16)
    levels = (n // 64 - 1).bit_length()
    dirs = torch.empty((heads, 1 << (levels - 1), rank), device=device, dtype=torch.float32)
    lib.spark_normalize(raw, x, ids, status, n, threads=n * heads, group_size=128)
    if record:
        record("normalize", ids)
    for level in range(levels):
        groups = 1 << level
        lib.spark_directions(
            x, ids, dirs, n, groups, threads=(groups * 32, heads), group_size=(32, 1)
        )
        lib.spark_split(
            x, ids, nxt, dirs, codes, n, groups, threads=(groups * 256, heads), group_size=(256, 1)
        )
        ids, nxt = nxt, ids
        if record:
            record(f"split{level}", ids)
    return ids


def reblock(q, k, grid, rank=64, record=None):
    """Integer indices [kv_heads, complete_video_rows] in new -> old order."""
    n = math.prod(grid) // TILE * TILE
    if n < 2 * TILE or math.prod(grid) > len(q) or q.shape[1] % k.shape[1]:
        raise ValueError("Invalid grouped video span")
    factor, info = _metric(q, k.shape[1], grid, rank)
    if record:
        record("metric", info)
    projected = torch.bmm(k[:n].transpose(0, 1).contiguous(), factor)
    if record:
        record("project", projected)
    return _partition(projected, info, record)
