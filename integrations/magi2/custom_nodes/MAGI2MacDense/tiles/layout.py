"""Permutations for checking spatial and temporal neighborhoods on a fixed latent grid."""

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=12)
def layout(grid, block, n, device):
    t, h, w = grid
    bt, bh, bw = block
    if math.prod(block) != 64 or any(v <= 0 for v in grid + block) or n < math.prod(grid):
        raise ValueError("Invalid attention layout")
    # Keep any incomplete leading frame(s), rows and columns at the end.
    # Their attention stays dense, as do all audio and text rows.
    idx = torch.arange(n, dtype=torch.int64, device="cpu")
    tokens = idx[: t * h * w].view(t, h, w)
    a = t % bt
    b = h // bh * bh
    c = w // bw * bw
    kept = tokens[a:, :b, :c].reshape(t // bt, bt, h // bh, bh, w // bw, bw)
    first = kept.permute(0, 2, 4, 1, 3, 5).flatten()
    return _complete(idx, first, device)


def _complete(idx, first, device):
    rest = torch.ones(len(idx), dtype=torch.bool, device="cpu")
    rest[first] = False
    perm = torch.cat((first, idx[rest]))
    return len(first), perm.to(device), perm.argsort().to(device)


def temporal_rows(grid):
    """Eligible rows for spatial first frame, pairs, then groups of four."""
    t, h, w = grid
    if min(grid) <= 0:
        raise ValueError("Invalid temporal grid")
    first = h // 8 * 8
    pairs = ((t - 1) // 2 * 2) * (h // 4 * 4)
    bottom = ((t - 1) // 4 * 4) * ((h % 4) // 2 * 2)
    return (first + pairs + bottom) * (w // 8 * 8)


@lru_cache(maxsize=12)
def temporal_layout(grid, n, device):
    """Group time after the distinct first frame. Keep uncovered tokens dense."""
    t, h, w = grid
    count = temporal_rows(grid)
    if n < math.prod(grid):
        raise ValueError("Temporal video rows exceed the sequence")
    idx = torch.arange(n, dtype=torch.int64, device="cpu")
    tokens = idx[: t * h * w].view(t, h, w)
    z = w // 8 * 8

    def tiles(rows, time):
        frames, height, width = rows.shape
        y = 8 // time
        if not rows.numel():
            return idx[:0]
        return (
            rows.reshape(frames // time, time, height // y, y, width // 8, 8)
            .permute(0, 2, 4, 1, 3, 5)
            .flatten()
        )

    top = h // 4 * 4
    first = tiles(tokens[:1, : h // 8 * 8, :z], 1)
    pairs = tiles(tokens[1 : 1 + (t - 1) // 2 * 2, :top, :z], 2)
    bottom = tiles(tokens[1 : 1 + (t - 1) // 4 * 4, top : h // 2 * 2, :z], 4)
    full = torch.cat((first, pairs, bottom))
    if len(full) != count or count % 64:
        raise ValueError("Invalid temporal layout")
    return _complete(idx, full, device)


def temporal(fn, grid, density, q, k, v, sinks):
    size, perm, inverse = temporal_layout(grid, len(q), q.device)
    return _apply(fn, size, perm, inverse, density, q, k, v, sinks)


def spatial(fn, grid, block, density, q, k, v, sinks):
    size, perm, inverse = layout(grid, block, len(q), q.device)
    return _apply(fn, size, perm, inverse, density, q, k, v, sinks)


def _apply(fn, size, perm, inverse, density, q, k, v, sinks):
    if size < 256:
        raise ValueError("Too few eligible tiles")
    xs = [x.index_select(0, perm) for x in (q, k, v)]
    out = fn(*xs, sinks, size, density)
    return out.index_select(0, inverse)
