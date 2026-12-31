"""M5 W4A8 products for rotated, non-routed MAGI-2 projection blocks."""

from functools import lru_cache

import torch

from . import magi2_expert as ex


@lru_cache(maxsize=64)
def _linear_tiles(rows, bm, device):
    return ex.plan((rows,), bm, device)


def _values(x, *, paired=False):
    rows, k = x.shape
    if not (
        x.dtype == torch.bfloat16
        and x.device.type == "mps"
        and x.is_contiguous()
        and k in (2048, 6144, 8192, 16384)
        and 0 < x.numel() < 2**30
    ):
        raise ValueError("Invalid activation for dense projections")
    q = x.new_empty((rows + 127, k), dtype=torch.int8)
    scales = x.new_empty(rows, dtype=torch.float32)
    lib = ex._library()
    encode = lib.magi_act_paired if paired else lib.magi_act_i8
    encode(x, q, scales, k // 4, threads=(rows * 128,), group_size=(128,))
    return q, scales


class Linear:
    def __init__(self, packed, scales):
        rows, k = packed.shape
        if not (
            packed.dtype == torch.int8
            and packed.device.type == "mps"
            and packed.is_contiguous()
            and k * 2 in (2048, 6144, 8192, 16384)
            and not rows % 128
            and 0 < packed.numel() < 2**30
            and scales.dtype == torch.float32
            and scales.device == packed.device
            and scales.shape == (rows,)
            and scales.is_contiguous()
        ):
            raise ValueError("Unsupported dense projection weight")
        self.w = ex._fragments(packed).view(1, rows, k * 2)
        self.s = scales.view(1, rows)

    def __call__(self, x, out=None, *, bm=128, barrier=False):
        if not (
            x.ndim == 2
            and x.shape[-1] == self.w.shape[-1]
            and x.device == self.w.device
            and 0 < self.w.shape[1] * len(x) < 2**30
        ):
            raise ValueError("Shape mismatch in MAGI-2 projections")
        paired = bm == 128 and not barrier
        a = _values(x, paired=paired)
        plan = _linear_tiles(len(x), bm, x.device)
        if out is None:
            out = x.new_empty((len(x), self.w.shape[1]))
        if not (
            out.is_contiguous()
            and out.dtype == x.dtype
            and out.device == x.device
            and out.shape == (len(x), self.w.shape[1])
        ):
            raise ValueError("Shape mismatch in output of MAGI-2 projections")
        threads = bm * 4
        lib = ex._library()
        fn = (
            lib.magi_linear_128
            if paired
            else getattr(lib, "magi_grouped_" + str(bm) + ("b" if barrier else ""))
        )
        n, k = self.w.shape[1:]
        fn(
            a[0],
            self.w,
            out,
            a[1],
            self.s,
            plan,
            n,
            k,
            threads=(threads * (n // 128), len(plan), 1),
            group_size=(threads, 1, 1),
        )
        return out


def prepare(matrix, begin, end, device):
    if matrix.fmt != "convrot_w4a4" or not matrix.rotated or matrix.bank or device.type != "mps":
        return None
    return Linear(*(x.to(device) for x in matrix.read(begin, end)))
