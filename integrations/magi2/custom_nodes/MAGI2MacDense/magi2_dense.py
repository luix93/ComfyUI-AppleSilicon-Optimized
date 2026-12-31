"""MAGI-2-only grouped, sink-aware variant of the local M5 tiled INT8 attention.

This optional implementation approximates BF16 attention. Only one
[rows, heads, 128] sequence is accepted. No global PyTorch hooks.
"""

from functools import lru_cache
from pathlib import Path

import torch

DIM = 128
THREADS = (128, 1, 1)


@lru_cache(maxsize=1)
def _library():
    path = Path(__file__).with_suffix(".metal")
    fragments = (path.parent / "magi2_kv.metal").read_text()
    return torch.mps.compile_shader(path.read_text().replace('#include "magi2_kv.metal"', fragments))


def _check(q, k, v, sinks):
    if any(
        x.ndim != 3
        or x.shape[-1] != DIM
        or x.dtype != torch.bfloat16
        or x.device.type != "mps"
        or x.device != q.device
        or x.stride(-1) != 1
        for x in (q, k, v)
    ):
        raise ValueError("Dense MAGI-2 requires Metal BF16 128-wide [sequence, head, channel] tensors")
    rows, hq, _ = q.shape
    hk = k.shape[1]
    if (
        k.shape != v.shape
        or len(k) != rows
        or not 1 <= rows <= 131072
        or not 0 < hk <= hq <= 64
        or hq % hk
        or sinks.numel() != hq
        or sinks.device != q.device
    ):
        raise ValueError("Incompatible sequence lengths, heads or attention sinks")
    return rows, hq, hk


@torch.inference_mode()
def attention(q, k, v, sinks):
    """Evaluate every valid key, without duplicating K/V eight times."""
    rows, hq, hk = _check(q, k, v, sinks)
    dev = q.device
    blocks = (rows + 63) // 64
    padded = blocks * 64
    chunks = (rows + 255) // 256
    result = torch.empty((rows, hq, DIM), device=dev, dtype=q.dtype)
    layout = [1, hq, rows, rows]
    for x in (q, k, v, result):
        layout.extend((0, x.stride(1), x.stride(0)))
    layout.append(hq // hk)
    params = torch.tensor(layout, device=dev, dtype=torch.int64)

    def tmp(*shape, dtype=torch.float32):
        return torch.empty(shape, device=dev, dtype=dtype)

    lib = _library()
    # Statistics and K/V stay in grouped form. One Q buffer and one
    # adjusted-sink value per query/head suffice for every softmax tile.
    partial = tmp(hk, chunks, DIM, 4)
    partial_sum = tmp(hk, chunks, DIM)
    kc, vc, vscale = tmp(hk, DIM), tmp(hk, DIM), tmp(hk, DIM)
    lib.i8a_stats(k, v, partial, params, partial_sum, threads=(chunks * 128, hk, 1), group_size=THREADS)
    lib.i8a_finalize(
        partial, kc, vc, vscale, params, partial_sum, threads=(hk * 128, 1, 1), group_size=THREADS
    )
    qi = tmp(hq, padded, DIM, dtype=torch.int8)
    ki = tmp(hk, padded, DIM, dtype=torch.int8)
    vi = torch.empty_like(ki)
    qs, ks = tmp(hq, blocks * 4), tmp(hk, blocks)
    bias = tmp(hq, padded)
    vblock = tmp(hk, blocks, DIM, dtype=torch.int16)
    lib.i8a_quant_q_rot(
        q,
        qi,
        qs,
        params,
        kc,
        sinks.float().contiguous(),
        bias,
        threads=(blocks * 4 * 128, hq, 1),
        group_size=THREADS,
    )
    lib.i8a_quant_kv_rot(
        k, v, ki, vi, ks, kc, vc, vscale, params, vblock, threads=(blocks * 128, hk, 1), group_size=THREADS
    )
    lib.i8a_attention_tiled(
        qi,
        ki,
        vi,
        qs,
        ks,
        vscale,
        vc,
        result,
        params,
        DIM**-0.5 * 1.4426950408889634,
        vblock,
        bias,
        threads=(blocks * hq * 128, 1, 1),
        group_size=THREADS,
    )
    return result
