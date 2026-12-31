"""Opt-in Spark-Reblock and Spark-Reweight for the M5 MAGI-2 INT8 backend."""

import math
from pathlib import Path
import torch

from .planner import reblock
from .shader import library

DIM = 128
MAX_ROWS = 131072
THREADS = (128, 1, 1)
DENSE_DIR = Path(__file__).resolve().parents[1] / "MAGI2MacDense"


def _check(q, k, v, sinks, grid, density, rank):
    if any(
        x.ndim != 3
        or x.shape[-1] != DIM
        or x.dtype != torch.bfloat16
        or x.device.type != "mps"
        or x.device != q.device
        or x.stride(-1) != 1
        for x in (q, k, v)
    ):
        raise ValueError(
            "MAGI-2 Spark requires Metal BF16 128-wide [sequence, head, channel] tensors"
        )
    rows, hq, _ = q.shape
    hk = k.shape[1]
    if (
        k.shape != v.shape
        or len(k) != rows
        or not 1 <= rows <= MAX_ROWS
        or not 0 < hk <= hq <= 64
        or hq != 8 * hk
        or sinks.numel() != hq
        or sinks.device != q.device
    ):
        raise ValueError("MAGI-2 Spark needs matching sequences, sinks and eight Q heads per KV head")
    if (
        len(grid) != 3
        or any(type(d) is not int or d <= 0 for d in grid)
        or not 128 <= math.prod(grid) <= rows
        or not 0 < density <= 1
        or rank not in (16, 32, 64, 128)
    ):
        raise ValueError("Invalid MAGI-2 Spark grid, density or rank")
    return rows, hq, hk


@torch.inference_mode()
def attention(q, k, v, sinks, *, grid, density, rank=64, return_lse=False, record=None):
    """Use complete video tiles, in row-major video/audio/text input order.

    By default the unchanged INT8 kernel applies the learned zero-value sink.
    return_lse=True instead gives FP32 unsunk outputs and uncentered natural-log
    normalizers [row, Q head] for an independent correction. The optional record
    callback is for tests and never retains state across renders.
    """
    rows, hq, hk = _check(q, k, v, sinks, grid, density, rank)
    blocks = (rows + 63) // 64
    padded = blocks * 64
    chunks = (rows + 255) // 256
    vtiles = math.prod(grid) // 64
    video = vtiles * 64
    keep = math.ceil(density * vtiles)
    tails = (vtiles + 63) // 64
    npad = tails * 64
    dev = q.device
    lib = library(DENSE_DIR, return_lse)

    def tmp(*shape, dtype=torch.float32):
        return torch.empty(shape, device=dev, dtype=dtype)

    result = tmp(rows, hq, DIM, dtype=torch.float32 if return_lse else q.dtype)
    layout = [1, hq, rows, rows]
    for x in (q, k, v, result):
        layout.extend((0, x.stride(1), x.stride(0)))
    layout.append(hq // hk)
    params = torch.tensor(layout + [video, 0, vtiles], device=dev, dtype=torch.int64)
    if blocks > vtiles:
        protected = torch.tensor(layout + [0, vtiles, blocks - vtiles], device=dev, dtype=torch.int64)
    sinks = sinks.float().contiguous()
    extra = (tmp(rows, hq),) if return_lse else ()

    order = reblock(q, k, tuple(grid), rank, record)
    if record:
        record("order", order)

    partial = tmp(hk, chunks, DIM, 4)
    partial_sum = tmp(hk, chunks, DIM)
    kc, vc, vscale = tmp(hk, DIM), tmp(hk, DIM), tmp(hk, DIM)
    lib.i8a_stats(
        k, v, partial, params, partial_sum, threads=(chunks * 128, hk, 1), group_size=THREADS
    )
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
        *(() if return_lse else (sinks,)),
        bias,
        order,
        threads=(blocks * 4 * 128, hq, 1),
        group_size=THREADS,
    )

    def pack(p):
        lib.i8a_quant_kv_rot(
            k,
            v,
            ki,
            vi,
            ks,
            kc,
            vc,
            vscale,
            p,
            vblock,
            order,
            threads=(blocks * 128, hk, 1),
            group_size=THREADS,
        )

    pack(params)
    if record:
        record("pack", bias)

    qm, km = tmp(hq, vtiles, DIM), tmp(hk, vtiles, DIM)
    for i, (x, means) in enumerate(((q, qm), (k, km))):
        lib.spark_means(
            x, order, means, params, i, threads=(vtiles * 128, len(means), 1), group_size=THREADS
        )
    selected = tmp(hq, vtiles, keep, dtype=torch.int32)
    mask = tmp(hq, vtiles, npad, dtype=torch.uint8)
    lib.spark_route(
        qm,
        km,
        mask,
        selected,
        vtiles,
        keep,
        hq // hk,
        threads=(vtiles * 128, hq, 1),
        group_size=THREADS,
    )
    if record:
        record("means", (qm, km))
        record("routes", (selected, mask))

    ck = tmp(hq, npad, DIM, dtype=torch.int8)
    cv = torch.empty_like(ck)
    sparams = tmp(hq, npad, 2)
    ssum = tmp(hq, tails, DIM, dtype=torch.int16)
    anchor = q[:video].mean(0, dtype=torch.float32).contiguous()
    lib.magi_tail_prep(
        k,
        anchor,
        ki,
        vi,
        ks,
        params,
        ck,
        cv,
        sparams,
        vtiles,
        order,
        threads=(npad * 128, hq, 1),
        group_size=THREADS,
    )
    lib.magi_tail_sum(cv, ssum, threads=(ssum.numel(),), group_size=(128,))
    if record:
        record("summaries", sparams)

    def apply(p, count):
        lib.i8a_attention_tiled(
            qi,
            ki,
            vi,
            qs,
            ks,
            vscale,
            vc,
            result,
            p,
            DIM**-0.5 * 1.4426950408889634,
            vblock,
            bias,
            selected,
            mask,
            ck,
            cv,
            sparams,
            ssum,
            vtiles,
            keep,
            order,
            *extra,
            threads=(count * hq * 128, 1, 1),
            group_size=THREADS,
        )

    apply(params, vtiles)
    if record:
        record("video", video)
    if blocks > vtiles:
        # Regrouping changes the INT8 key scales. Restore the original order
        # and quantization for partial video, audio and text queries. Reuse
        # the same KV buffers. Their own Q rows never moved.
        pack(protected)
        apply(protected, blocks - vtiles)
    if record:
        record("protected", rows - video)
    return (result, extra[0]) if return_lse else result
