"""Independent, bounded Spark-H3 checks. No ComfyUI imports or GPU requirement.

Reblock follows Tang et al., arXiv:2611.24256, Algorithm 1. This control uses
one depth per pass, deterministic two-sweep seeds and stable child partitions.
Reweight is evaluated using ordinary softmax in natural-log units.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from _patches.h3_spark_mps import grid_order

B = 64


def interior(begin, end):
    if not (0 <= begin <= end):
        raise ValueError("Invalid video interval")
    lo = min(end, (begin + B - 1) // B * B)
    return lo, max(lo, end // B * B)


def midpoints(n, count):
    if count < 1 or n < count:
        raise ValueError("Expected distinct sample points")
    return ((2 * torch.arange(count) + 1) * n) // (2 * count)


def preference(qvideo, keys, grid=None, rank=0):
    """Uncentered Mahalanobis features, or their sampled low-rank version."""
    n, d = qvideo.shape[-2:]
    idx = midpoints(n, rank or max(1, n // B))
    if grid is not None:
        if math.prod(grid) != n:
            raise ValueError("Grid does not cover video")
        idx = grid_order(tuple(grid))[idx]
    sample = qvideo.index_select(-2, idx.to(qvideo.device))
    if rank:
        factor = sample.transpose(-1, -2)
    else:
        moment = sample.transpose(-1, -2) @ sample / sample.shape[-2]
        avg = moment.diagonal(dim1=-1, dim2=-2).mean(-1)
        if not (avg.isfinite() & (avg > 0)).all():
            raise ValueError("Invalid query moment")
        reg = (moment + moment.transpose(-1, -2)) * 0.5 + 0.001 * avg[..., None, None] * torch.eye(
            d, device=sample.device, dtype=sample.dtype
        )
        factor = torch.linalg.cholesky(reg)
    out = F.normalize(keys @ factor, dim=-1, eps=1e-12)
    if not out.isfinite().all():
        raise ValueError("Non-finite features")
    return out


def _direction(x):
    """For each group, seed with distant landmarks and run two Lloyd steps."""

    def furthest(a):
        scores = (x @ a.unsqueeze(-1)).squeeze(-1)
        idx = scores.argmin(-1)
        return x[torch.arange(x.shape[0], device=x.device), idx]

    left = furthest(x[:, 0])
    right = furthest(left)
    for _ in range(2):
        mask = (x @ (right - left).unsqueeze(-1)) > 0
        plus = (mask.transpose(1, 2).to(x.dtype) @ x).squeeze(1)
        minus = x.sum(1) - plus

        def unit(y, old):
            n = y.norm(dim=-1, keepdim=True)
            return torch.where(n > 1e-6, y / n.clamp_min(1e-12), old)

        right = unit(plus, right)
        left = unit(minus, left)
    return right - left


def partitions(blocks, depth):
    count = 1 << depth
    for i in range(count):
        a, b = i * blocks // count, (i + 1) * blocks // count
        if b > a + 1:
            yield a * B, ((2 * i + 1) * blocks // (2 * count)) * B, b * B


def balanced_order(features):
    """Return original row indices for each new position within the interior."""
    h, n, d = features.shape
    if n % B:
        raise ValueError("Only complete tiles may participate")
    out = torch.arange(n, device=features.device).repeat(h, 1)
    if n <= B:
        return out
    blocks = n // B
    for depth in range((blocks - 1).bit_length()):
        groups = {}
        for start, split, end in partitions(blocks, depth):
            groups.setdefault((end - start, split - start), []).append(start)
        for (size, left), starts in groups.items():
            pos = torch.tensor(starts, device=out.device)[:, None] + torch.arange(
                size, device=out.device
            )
            orig = out[:, pos]
            subseq = features[torch.arange(h, device=out.device)[:, None, None], orig].reshape(
                -1, size, d
            )
            landmarks = subseq[:, midpoints(size, 32).to(out.device)]
            direction = _direction(landmarks)
            scores = (subseq @ direction.unsqueeze(-1)).squeeze(-1)
            ranks = scores.argsort(stable=True).view_as(orig)
            # Each parent is in original-ID order. Keep that invariant in
            # both children, including when every score is equal.
            chosen = torch.zeros_like(orig)
            chosen.scatter_(-1, ranks[..., :left], 1)
            prefix = chosen.cumsum(-1)
            dest = torch.where(
                chosen.bool(), prefix - 1, left + torch.arange(size, device=out.device) - prefix
            )
            out[:, pos] = torch.empty_like(orig).scatter_(-1, dest, orig)
    return out


def full_order(q, k, begin, grid=None, rank=0):
    h, n, d = q.shape
    lo, hi = interior(begin, n)
    out = torch.arange(n, device=q.device).repeat(h, 1)
    if hi - lo > 64:
        out[:, lo:hi] = balanced_order(preference(q[:, begin:], k[:, lo:hi], grid, rank)) + lo
    return out


def representatives(anchor, k, v, scale):
    """k,v are [heads, tiles, rows, channels]. Each tile is entirely live."""
    z = (k * anchor[:, None, None, :]).sum(-1) * scale
    w = z.softmax(-1)
    bias = z.logsumexp(-1) - (w * z).sum(-1)
    return ((w[..., None] * k).sum(-2), (w[..., None] * v).sum(-2), bias)


def evaluate(q, k, v, begin, order, rows, budgets, scale=None, scope="video", self_only=False):
    """FP64/FP32 oracle for selected queries against every original key.

    Returns outputs, probability mass and skipped log-mass error. No N×N
    activation is formed. Query rows remain in original order.
    """
    h, n, d = q.shape
    scale = d**-0.5 if scale is None else float(scale)
    lo, hi = interior(begin, n)
    u = (hi - lo) // B
    if any(b < 0 or b > u for b in budgets):
        raise ValueError("Invalid budget")
    head = torch.arange(h, device=q.device)[:, None]
    queries = q[:, rows]
    new_q, new_k, new_v = [x[head, order] for x in (q, k, v)]
    logits = (queries @ new_k.transpose(1, 2)) * scale
    dense = logits.softmax(-1) @ new_v
    result = {"dense": dense}
    if not u:
        return result
    query_index = order.argsort(1)[:, rows]
    video_rows = (query_index >= lo) & (query_index < hi)
    tile_idx = (query_index - lo).clamp(0, hi - lo - 1) // B
    qt, kt, vt = [x[:, lo:hi].reshape(h, u, B, d) for x in (new_q, new_k, new_v)]
    qm, km, vm = [x.mean(-2) for x in (qt, kt, vt)]
    rank = qm[head, tile_idx] @ km.transpose(1, 2) * scale
    if self_only:
        rank.scatter_(2, tile_idx.unsqueeze(-1), math.inf)
    ranked = rank.argsort(dim=-1, descending=True, stable=True).argsort(-1)
    anchor = q[:, begin if scope == "video" else 0 :].mean(1)
    tail = representatives(anchor, kt, vt, scale)
    actual = logits[:, :, lo:hi].reshape(h, len(rows), u, B).logsumexp(-1)
    true_video = actual.softmax(-1)
    true_all = (actual - logits.logsumexp(-1, keepdim=True)).exp()
    for b in budgets:
        selected = (ranked < b) | ~video_rows.unsqueeze(-1)
        sk = ~selected
        scores = logits.clone()
        scores[:, :, lo:hi].masked_fill_(sk.repeat_interleave(B, dim=-1), -math.inf)
        for label, (ck, cv, beta) in (("plain", (km, vm, math.log(B))), ("weighted", tail)):
            summary = (
                (queries @ ck.transpose(1, 2)) * scale + beta
                if isinstance(beta, float)
                else (queries @ ck.transpose(1, 2)) * scale + beta[:, None, :]
            )
            error = (summary - actual).abs().masked_fill(selected, 0)
            merged = torch.cat((scores, summary.masked_fill(selected, -math.inf)), dim=-1).softmax(-1)
            result[(b, label)] = dict(
                output=merged[:, :, :n] @ new_v + merged[:, :, n:] @ cv,
                mass=(selected * true_video).sum(-1),
                mass_all=1 - (sk * true_all).sum(-1),
                log_error=error.sum((-1, -2)) / sk.sum((-1, -2)).clamp_min(1),
            )
    return result
