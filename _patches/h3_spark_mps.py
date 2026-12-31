"""Opt-in MPS implementation of Spark-Reblock and Spark-Reweight for H3 video.

The order, routes and summaries are invocation-local. Only the sample grid,
device constants and compiled shaders can be reused between calls.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
import torch

SHADERS = Path(__file__).with_name("h3_spark_shaders")
TILE = 64


def specialize(source):
    """Expand only the Spark hooks, before PyTorch compacts kernel bindings."""
    marker = "kernel void sol_attention("
    hooks = {
        marker: (SHADERS / "fragments.metal").read_text() + "\n" + marker,
        "// H3_SPARK_ARGUMENTS": """device const float* multiplicity [[buffer(22)]],
  device const uint* order [[buffer(23)]],
  uint lane [[thread_index_in_simdgroup]],""",
        "// H3_SPARK_SELECTED": (SHADERS / "selected.metal").read_text(),
    }
    for key, text in hooks.items():
        if source.count(key) != 1:
            raise RuntimeError(f"H3 Spark shader hook changed: {key}")
        source = source.replace(key, text)
    return "#define H3_SPARK 1\n" + source + "\n" + (SHADERS / "prepare.metal").read_text()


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
def _landmarks(grid, begin, device):
    count = math.prod(grid) // 64
    indices = ((torch.arange(count) * 2 + 1) * math.prod(grid)) // (2 * count)
    return (grid_order(grid)[indices] + begin).to(device=device, dtype=torch.int32)


@lru_cache(maxsize=4)
def _planner(rank):
    if rank not in (16, 32, 64, 128):
        raise ValueError("Invalid Spark rank")
    return torch.mps.compile_shader(
        f"#define SPARK_RANK {rank}\n" + (SHADERS / "partition.metal").read_text()
    )


def _metric(q, begin, grid, rank):
    sample = q.index_select(1, _landmarks(grid, begin, q.device)).float()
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


def _order(q, k, begin, grid, rank=64, record=None):
    lo, hi = (begin + 63) // 64 * 64, q.shape[2] // 64 * 64
    factor, info = _metric(q[0], begin, grid, rank)
    if record:
        record("metric", info)
    projected = torch.bmm(k[0, :, lo:hi], factor)
    if record:
        record("project", projected)
    return _partition(projected, info, record), info


def span(tokens, video_start, ratio):
    """Align the sparse interior inward. The budget counts only complete video tiles."""
    if not (
        isinstance(tokens, int)
        and isinstance(video_start, int)
        and 0 <= video_start < tokens <= 4096 * TILE
        and math.isfinite(ratio)
        and 0 < ratio < 1
    ):
        raise ValueError("Invalid Spark video span or density")
    lo = (video_start + 63) // 64 * 64
    hi = tokens // 64 * 64
    tiles = (hi - lo) // 64
    if tiles < 2:
        raise ValueError("Spark needs two complete video tiles")
    return lo, hi, math.ceil(ratio * tiles)


def scratch_bytes(tokens, heads):
    from . import h3_sol_mps as sol

    # Include two feature planes even for the full-rank diagnostic, ID
    # ping-pong and scores, batched moments, sampled Q and weighted summaries.
    blocks = (tokens + 63) // 64
    return (
        sol.scratch_bytes(tokens, heads)
        + heads * tokens * (4 * 128 + 10)
        + heads * (blocks + 64) * (128 * 20 + 16)
        + heads * 128 * 128 * 20
    )


def check_workspace(tokens, heads, memory_budget_gib):
    from . import h3_sol_mps as sol

    size = scratch_bytes(tokens, heads)
    budget, _ = sol.workspace_budget(memory_budget_gib)
    if size > budget:
        raise sol.WorkspaceBudgetExceeded(
            f"Spark requires {size / 2**30:.2f} GiB temporary, budget {budget / 2**30:.2f} GiB"
        )
    return size


@lru_cache(maxsize=64)
def _params(n, h, lo, hi, scale, keep, device):
    import struct

    # Reuse the SOL parameter layout. No local band, the last slot is the
    # integer video budget used by the Spark router.
    raw = struct.pack("=6I2f2I", 1, n, h, 64, lo, hi, scale, 0.0, 64, keep)
    return torch.tensor(list(raw), dtype=torch.uint8, device=device)


def attention(
    q,
    k,
    v,
    *,
    video_start,
    grid,
    topk_ratio,
    scale=None,
    memory_budget_gib=0.0,
    _rank=32,
    _record=None,
    _inspect=None,
    _identity=False,
    _uniform=False,
    _status=None,
):
    """Return original-order output, device counts and the number of tile pairs.

    Internal switches isolate the planner and summary on the same captured
    inputs. Live workflows always use both. No mask, padding tokens or GQA.
    """
    from . import h3_sol_mps as sol

    if not sol.supported():
        raise RuntimeError("H3 Spark requires Metal tensor operations on M5")
    if (
        q.ndim != 4
        or q.shape[0] != 1
        or q.shape[3] != 128
        or not q.shape[1]
        or any(
            x.shape != q.shape
            or x.device.type != "mps"
            or x.device != q.device
            or x.dtype != torch.bfloat16
            or x.requires_grad
            for x in (q, k, v)
        )
    ):
        raise ValueError("Expected matching MPS BF16 [1,H,T,128] inference tensors")
    _, heads, n, _ = q.shape
    scale = 128**-0.5 if scale is None else float(scale)
    lo, hi, keep = span(n, video_start, topk_ratio)
    if not (
        len(grid) == 3
        and all(isinstance(z, int) and z > 0 for z in grid)
        and math.prod(grid) == n - video_start
        and math.isfinite(scale)
        and scale > 0
    ):
        raise ValueError("Spark video geometry or scale mismatch")
    check_workspace(n, heads, memory_budget_gib)
    grid = tuple(grid)
    blocks = (n + 63) // 64
    pad = (blocks + 63) // 64 * 64
    lib, bindings = sol._library(n, heads, True, "linear", spark=True)
    inputs = [x.contiguous() for x in (q, k, v)]
    if _identity:
        ids = torch.arange(hi - lo, dtype=torch.int32, device=q.device).repeat(heads, 1)
        info = torch.zeros(heads, dtype=torch.int32, device=q.device)
    else:
        ids, info = _order(*inputs[:2], video_start, grid, _rank, _record)
    if _status is not None:
        _status(info)

    def alloc(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=q.device)

    anchor = inputs[0][0, :, video_start:].mean(dim=1, dtype=torch.float32)
    if _uniform:
        anchor.zero_()
    out = torch.empty_like(inputs[0])
    qmean = alloc(heads, blocks, 128)
    kmean = alloc(heads, pad, 128, dtype=torch.half)
    wv = alloc(heads, pad, 128)
    routes = alloc(heads, blocks, blocks, dtype=torch.uint8)
    qkv = [alloc(heads, blocks * 64, 128, dtype=torch.int8) for _ in range(3)]
    qs = alloc(heads, blocks * 4)
    ks, vs = (alloc(heads, blocks) for _ in range(2))
    vm = alloc(heads, 128)
    ki = alloc(heads, pad, 128, dtype=torch.int8)
    vh = alloc(heads, pad, 128, dtype=torch.half)
    kcs, vcs = (alloc(heads, pad // 64) for _ in range(2))
    bits = alloc(heads, blocks, (blocks + 31) // 32, dtype=torch.int32)
    mass = alloc(heads, pad)
    wk = alloc(heads, pad, 128, dtype=torch.half)
    counts = alloc(heads, blocks, dtype=torch.int32)
    params = _params(n, heads, lo, hi, scale, keep, q.device)
    # The common summary kernel also declares an optional per-head
    # statistics pass. That extra group isn't dispatched by Spark.
    stats = alloc(heads, 128, 2)
    buffers = [
        *inputs,
        out,
        qmean,
        kmean,
        wv,
        stats,
        routes,
        *qkv,
        qs,
        ks,
        vs,
        vm,
        ki,
        vh,
        kcs,
        vcs,
        bits,
        params,
        mass,
        ids,
        anchor,
        wk,
        counts,
    ]

    def dispatch(name, w, height, t=128):
        bufs = [buffers[i] for i in bindings[name]]
        if name == "sol_prepare_summaries":
            bufs[bindings[name].index(5)] = wk
        getattr(lib, name)(*bufs, threads=(w * t, height, 1), group_size=(t, 1, 1))
        if _record:
            _record(name, None)

    tile = 1
    while tile < (4 if n <= 20480 else 8) and heads >= tile * 8:
        tile *= 2
    if _record:
        _record("anchor and buffers", None)
    dispatch(
        "sol_v_mean",
        (1 << (heads - 1).bit_length()) * (32 // tile),
        1,
        max(256 if n <= 20480 else 128, 32 * tile),
    )
    dispatch("spark_pack", blocks, heads)
    dispatch("sol_prepare_summaries", pad // 64, heads)
    dispatch("spark_route", blocks, heads)
    dispatch("sol_attention", blocks * heads, 1)
    # Keep both ends in original order with the full, unquantized K/V.
    # Combine small bands into one SDPA call without crossing the separate
    # 2048-row MPP threshold. MPS SDPA selects a different short-query
    # reduction at 1..8 rows. Joining those changes some BF16 results.
    if lo and n - hi > 8 and lo + n - hi < 2048:
        protected = sol.protected_attention(
            torch.cat((q[:, :, :lo], q[:, :, hi:]), dim=2), k, v, scale=scale
        )
        out[:, :, :lo].copy_(protected[:, :, :lo])
        out[:, :, hi:].copy_(protected[:, :, lo:])
    else:
        for begin, end in ((0, lo), (hi, n)):
            if end > begin:
                out[:, :, begin:end].copy_(
                    sol.protected_attention(q[:, :, begin:end], k, v, scale=scale)
                )
    if _record:
        _record("protected", None)
    if _inspect is not None:
        _inspect.update(
            order=ids,
            info=info,
            anchor=anchor,
            vm=vm,
            wk=wk,
            wv=wv,
            mass=mass,
            qmean=qmean,
            kmean=kmean,
            routes=routes,
            bits=bits,
            counts=counts,
            qkv=qkv,
            qs=qs,
            ks=ks,
            vs=vs,
            ki=ki,
            vh=vh,
            kcs=kcs,
            vcs=vcs,
        )
    return out, counts, heads * blocks * blocks


# These paths change the sequence or the sampling schedule. A second node
# can attach one after Spark, so also check the live transformer options.
CONFLICTS = frozenset(
    (
        "asfp8_h3cache",
        "asfp8_h3_structure",
        "asfp8_h3_vsa",
        "minimax_h3_motioncache",
        "spectrum_h3_binding",
        "spectrum_h3_runtime",
    )
)


def incompatible(options):
    return not CONFLICTS.isdisjoint(options) or bool(
        (options.get("patches_replace") or {}).get("dit")
    )


def layout_reason(options, grid, audio_rows, seq):
    """Only plain single-example H3 packed text/audio/video is known safe."""
    if not isinstance(options, dict) or not grid or not audio_rows or audio_rows % 2:
        return "spark_geometry"
    if incompatible(options) or options.get("seamless_tiling") or options.get("torus"):
        return "spark_incompatible_patch"
    if type(options.get("block_index")) is not int or options["block_index"] < 0:
        return "spark_block_index"
    if seq > 4096 * TILE:
        return "spark_too_long"
    layout = options.get("minimax_h3_layout")
    t, h, w = grid
    start = seq - t * h * w
    text = start - audio_rows
    if text <= 0 or getattr(layout, "seq_len", None) != seq:
        return "spark_layout"
    if getattr(layout, "signature", None) != (text, t, h * 2, w * 2, audio_rows // 2):
        return "spark_signature"
    segments = getattr(layout, "segments", None)
    if not isinstance(segments, (list, tuple)) or tuple(segments) != (
        (0, text, "text"),
        (text, start, "audio"),
        (start, seq, "video"),
    ):
        return "spark_segments"
    if seq // TILE - ((start + 63) // TILE) < 2:
        return "spark_too_few_tiles"
    return None


@lru_cache(maxsize=1)
@torch.inference_mode()
def verify_device():
    """A small one-time layout canary for Metal cooperative tensors.

    Every query has a unique, highly peaked key. Both 64-row tiles are
    selected. Wrong K/V lane packing, inverse indices or empty-tail handling
    would change the channel IDs. No global RNG or model data is touched.
    """
    base = torch.eye(128, dtype=torch.float32)
    q = (base * 32).to(device="mps", dtype=torch.bfloat16)[None, None]
    v = base.roll(37, dims=1).to(device="mps", dtype=torch.bfloat16)[None, None]
    result, _, _ = attention(q, q, v, video_start=0, grid=(2, 8, 8), topk_ratio=0.75)
    cpu = result[0, 0].float().cpu()
    if not torch.allclose(cpu, base.roll(37, dims=1), rtol=0, atol=0.015):
        raise RuntimeError("H3 Spark M5 fragment or permutation self-test failed")
    return True
