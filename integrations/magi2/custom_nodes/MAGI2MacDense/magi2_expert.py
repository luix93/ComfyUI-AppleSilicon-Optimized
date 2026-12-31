"""M5 grouped expert projections with per-row activation quantization.

The model remains INT4 on disk and in the weight cache. These kernels expand
the active expert group to signed int8 and apply scales after the product.
The extra activation quantization makes this an opt-in approximate route.
"""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


@lru_cache(maxsize=1)
def _gate_table(device):
    # The clamped gate is rounded to BF16 before the sigmoid. Each of the
    # 65,536 bit patterns can be transformed once using the same Metal math.
    # This holds 256 KiB and contains no weights or prompt-specific values.
    table = torch.empty(65536, device=device, dtype=torch.float32)
    _library().precompute_glu(table, threads=(65536,), group_size=(256,))
    return table


def _fragments(packed):
    """Keep the logical shape but store each active bank in SIMD lane order."""
    k = 2 * packed.shape[-1]
    coeff = packed.new_empty((*packed.shape[:-1], k))
    _library().magi_expand_i8(
        packed, coeff, threads=(2 * k, coeff.numel() // (k * 16), 1), group_size=(256, 1, 1)
    )
    return coeff


def expand(packed, scales):
    """Prepare an opaque bank for the grouped kernels below."""
    if (
        packed.device.type != "mps"
        or packed.dtype != torch.int8
        or not packed.is_contiguous()
        or packed.ndim != 3
        or packed.shape[-1] not in (256, 1024)
        or packed.shape[-2] % 128
        or not 0 < packed.numel() < 2**30
        or scales.dtype != torch.float32
        or not scales.is_contiguous()
        or scales.device != packed.device
        or scales.shape != packed.shape[:-1]
    ):
        raise ValueError("Unsupported expert bank layout")
    return _fragments(packed), scales


def quantize(x):
    if (
        x.device.type != "mps"
        or x.ndim != 2
        or x.shape[-1] not in (512, 2048)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not 0 < x.numel() < 2**30
    ):
        raise ValueError("Unsupported activation layout")
    rows, k = x.shape
    # Extra tail rows cover partial loads at the last group. All stores are masked.
    q = x.new_empty((rows + 127, k), dtype=torch.int8)
    scales = x.new_empty(rows, dtype=torch.float32)
    _library().magi_act_i8(x, q, scales, k // 4, threads=(rows * 128,), group_size=(128,))
    return q, scales


def plan(counts, bm, device):
    if bm not in (32, 64, 128):
        raise ValueError("Unexpected M tile")
    offset = 0
    table = []
    for i, c in enumerate(counts):
        if c < 0:
            raise ValueError("Negative expert size")
        end = offset + c
        table.extend((start, end, i) for start in range(offset, end, bm))
        offset = end
    return torch.tensor(table, device="cpu", dtype=torch.int32).to(device, non_blocking=True)


def _gemm(a, b, table, bm, barrier, out=None, *, paired=False):
    x, xs = a
    w, ws = b
    _, n, k = w.shape
    if out is None:
        out = w.new_empty((len(xs), n), dtype=torch.bfloat16)
    elif (
        out.shape != (len(xs), n)
        or out.dtype != torch.bfloat16
        or out.device != w.device
        or not out.is_contiguous()
    ):
        raise ValueError("Invalid grouped output buffer")
    fn = getattr(_library(), "magi_grouped_" + str(bm) + ("b" if barrier else ""))
    threads = bm * 4
    if (bm, barrier, n, k) == (128, False, 512, 2048):
        down = _library().magi_down_paired if paired else _library().magi_down_128
        down(
            x,
            w,
            out,
            xs,
            ws,
            table,
            threads=(threads * (n // 128), len(table), 1),
            group_size=(threads, 1, 1),
        )
        return out
    fn(
        x,
        w,
        out,
        xs,
        ws,
        table,
        n,
        k,
        threads=(threads * (n // 128), len(table), 1),
        group_size=(threads, 1, 1),
    )
    return out


@torch.inference_mode()
def project(x, bank, groups, bm=128, barrier=False):
    """Reuse the map of nonempty tiles for the two projections of a batch."""
    w, scales = bank
    if (
        len(groups.counts) != len(w)
        or groups.rows != len(x)
        or x.shape[1] != w.shape[-1]
        or w.device != x.device
        or w.dtype != torch.int8
        or w.shape[1] % 128
        or not w.is_contiguous()
        or scales.shape != w.shape[:-1]
        or scales.device != w.device
        or scales.dtype != torch.float32
        or not scales.is_contiguous()
        or w.shape[1] * len(x) >= 2**30
    ):
        raise ValueError("Mismatched projection inputs")
    previous = getattr(groups, "magi_m5_tiles", None)
    if previous is None or previous[0] != bm or previous[1].device != x.device:
        previous = (bm, plan(groups.counts, bm, x.device))
        groups.magi_m5_tiles = previous
    return _gemm(quantize(x), bank, previous[1], bm, barrier)


@torch.inference_mode()
def project_glu(pair, bank, groups, bm=128, barrier=False, *, out=None, activated=False):
    """Fuse the clamped gate, four-stage ConvRot and down activation quantization."""
    w, scales = bank
    rows = len(pair)
    if (
        pair.device.type != "mps"
        or pair.dtype != torch.bfloat16
        or pair.shape != (groups.rows, 2048 if activated else 4096)
        or not pair.is_contiguous()
        or not 0 < pair.numel() < 2**30
        or w.shape != (len(groups.counts), 512, 2048)
        or w.device != pair.device
        or w.dtype != torch.int8
        or not w.is_contiguous()
        or scales.shape != w.shape[:-1]
        or scales.dtype != torch.float32
        or scales.device != pair.device
        or not scales.is_contiguous()
    ):
        raise ValueError("Mismatched fused down inputs")
    previous = getattr(groups, "magi_m5_tiles", None)
    if previous is None or previous[0] != bm or previous[1].device != pair.device:
        previous = (bm, plan(groups.counts, bm, pair.device))
        groups.magi_m5_tiles = previous
    s = pair.new_empty((rows,), dtype=torch.float32)
    if activated and bm == 128 and not barrier:
        # Give each expert tile 128 rows even when the previous group
        # ended mid-fragment. The scale and final output still use true IDs.
        table = previous[1]
        if len(table) * 128 * 2048 >= 2**30:
            raise ValueError("Exceeded the packed activation budget")
        q = pair.new_empty((len(table) * 128, 2048), dtype=torch.int8)
        _library().magi_hidden_paired(
            pair, q, s, table, threads=(256 * 128, len(table), 1), group_size=(256, 1, 1)
        )
        return _gemm((q, s), bank, table, bm, barrier, out, paired=True)
    q = pair.new_empty((rows + 127, 2048), dtype=torch.int8)
    encode = _library().magi_hidden_rotate if activated else _library().magi_glu_rotate
    encode(pair, q, s, threads=(256 * rows,), group_size=(256,))
    return _gemm((q, s), bank, previous[1], bm, barrier, out)


@torch.inference_mode()
def project_indexed(head, ids, gate, down, groups, out):
    """For the fixed MAGI-2 layout, fuse the gather and write the down result in place."""
    w, scale = gate
    rows = len(ids)
    if (
        head.shape != (len(head), 512)
        or not head.is_contiguous()
        or head.dtype != torch.bfloat16
        or head.device.type != "mps"
        or ids.shape != (groups.rows,)
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or head.device != ids.device
        or not 0 < len(head) <= 131072
        or not 0 < rows < 2**18
        or w.shape != (len(groups.counts), 4096, 512)
        or w.device != head.device
        or not w.is_contiguous()
        or w.dtype != torch.int8
        or scale.shape != w.shape[:2]
        or scale.device != head.device
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
    ):
        raise ValueError("Invalid indexed expert layout")
    table = plan(groups.counts, 128, head.device)
    if sum(groups.counts) != rows or len(table) * 128 * 2048 >= 2**30:
        raise ValueError("Invalid grouped tile allocation")
    quant = head.new_empty((len(table) * 128, 512), dtype=torch.int8)
    scales = head.new_empty(rows, dtype=torch.float32)
    _library().magi_take_quantized(
        head,
        ids,
        quant,
        scales,
        len(head),
        table,
        threads=(128 * 128, len(table), 1),
        group_size=(128, 1, 1),
    )
    groups.magi_m5_tiles = (128, table)
    hidden = head.new_empty((rows, 2048))
    _library().magi_fused_gate(
        quant,
        w,
        hidden,
        scales,
        scale,
        table,
        _gate_table(head.device),
        threads=(512 * 32, len(table), 1),
        group_size=(512, 1, 1),
    )
    del quant, scales
    return project_glu(hidden, down, groups, out=out, activated=True)
