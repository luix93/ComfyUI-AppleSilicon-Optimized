"""One-pass CUDA and Metal weight decoding. The inputs stay in the stored ConvRot basis.

No persistent GPU tables and no expanded integer or floating-point buffers.
Unsupported devices or tensor layouts are handled by the caller's PyTorch path.
"""
import logging

import torch

from . import mps

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except (ImportError, OSError, RuntimeError):
    triton = None

_failed = set()
log = logging.getLogger(__name__)


if triton is not None:
    @triton.jit
    def _e4m3(x):
        # E4M3FN and FP16 differ in exponent bias by eight. Shifting bits
        # also handles subnormals and needs no native FP8 support on Ampere.
        v = x.to(tl.uint16)
        bits = ((v & 127) << 7) | ((v & 128) << 8)
        f = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        return tl.where((v & 127) == 127, float("nan"), f * 256.0)

    @triton.jit
    def _e2m1(x):
        bits = ((x & 7) << 9) | ((x & 8) << 12)
        return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0

    @triton.jit
    def _unpack_kernel(Q, Scales, Extra, Lut, Out,
                       KIND: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr,
                       BLOCK: tl.constexpr):
        base = tl.program_id(0) * BLOCK
        idx = base + tl.arange(0, BLOCK)
        row = idx // WIDTH
        v = tl.load(Q + idx).to(tl.int32)
        if KIND == "int8_tensorwise":
            tl.store(Out + idx, v.to(tl.float32) * tl.load(Scales + row))
        else:
            if KIND == "convrot_w4a4":
                # Sign-extend the low nibble. The high nibble is already signed.
                first = ((v & 15) ^ 8) - 8
                second = v >> 4
                s = tl.load(Scales + row)
            elif KIND == "nvfp4":
                # cuBLAS scale tile, [row//128, col//4, row%32, row//32%4, col%4].
                col = (idx % WIDTH) // 8
                tile = (row // 128) * (WIDTH // 32) + col // 4
                offset = tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + col % 4
                s = _e4m3(tl.load(Scales + offset)) * tl.load(Extra + row // ROWS)
                first = _e2m1(v >> 4)
                second = _e2m1(v & 15)
            else:
                rel = _e4m3(tl.load(Scales + idx // 8))
                a = tl.load(Lut + (v & 15))
                b = tl.load(Lut + ((v >> 4) & 15))
                first = tl.clamp(libdevice.rint(a * rel), -127.0, 127.0)
                second = tl.clamp(libdevice.rint(b * rel), -127.0, 127.0)
                s = tl.load(Extra + row)
            out = tl.interleave((first * s).to(tl.bfloat16), (second * s).to(tl.bfloat16))
            tl.store(Out + base * 2 + tl.arange(0, BLOCK * 2), out)


def _arguments(fmt, data):
    """Check all lengths before the unmasked kernel reads a checkpoint tile."""
    q = data[0]
    rows = q.numel() // q.shape[-1]
    shapes = q.shape[:-1]
    if fmt in ("int8_tensorwise", "convrot_w4a4") and len(data) == 2:
        s = data[1]
        shape = (*shapes, 1) if fmt == "int8_tensorwise" else shapes
        if q.dtype == torch.int8 and s.shape == shape and s.dtype == torch.float32:
            return s, None, None
    if fmt in ("nvfp4", "asym_w4a8_int8") and len(data) >= 3:
        s, extra = data[1:3]
        if (s.dtype != torch.float8_e4m3fn or extra.dtype != torch.float32
                or s.shape != (*shapes, q.shape[-1] // 8)):
            return None
        if fmt == "nvfp4" and len(data) == 3 and q.dtype == torch.uint8:
            if q.shape[-2] % 128 == 0 and extra.numel() == rows // q.shape[-2]:
                return s.view(torch.uint8), extra, None
        if fmt == "asym_w4a8_int8" and len(data) == 4 and q.dtype == torch.int8:
            lut = data[3]
            if extra.shape == shapes and lut.shape == (16,) and lut.dtype == torch.float32:
                return s.view(torch.uint8), extra, lut
    return None


def fast_unpack(fmt, data):
    """Return one contiguous BF16 tensor or None to request portable decoding."""
    q = data[0]
    if q.device.type == "mps" and fmt == "convrot_w4a4" and len(data) == 2:
        return mps.unpack_int4(q, data[1])
    if (triton is None or not q.is_cuda or torch.version.hip or q.ndim not in (2, 3)
            or (q.device, fmt) in _failed or not 0 < q.numel() < 2**30
            or q.shape[-1] % 32 or q.numel() % 1024
            or any(t.device != q.device or not t.is_contiguous() or t.requires_grad for t in data)
            or torch.cuda.get_device_capability(q.device)[0] < 8):
        return None
    args = _arguments(fmt, data)
    if args is None:
        return None
    k = q.shape[-1] * (1 if fmt == "int8_tensorwise" else 2)
    try:
        with torch.cuda.device(q.device):
            out = q.new_empty((*q.shape[:-1], k), dtype=torch.bfloat16)
            _unpack_kernel[(q.numel() // 1024,)](
                q, *args, out, fmt, q.shape[-1], q.shape[-2], 1024, num_warps=4)
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _failed.add((q.device, fmt))
        log.warning("MAGI-2 fused %s decoding unavailable on %s, using PyTorch: %s", fmt, q.device, exc)
        return None
