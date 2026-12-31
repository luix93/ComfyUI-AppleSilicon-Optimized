"""Per-clip resource planning for MAGI-2. No device discovery at import time."""
from dataclasses import replace
import logging
import math
import os

import torch

from .weights import Swap, _GIB, _available_ram, _cuda_headroom

log = logging.getLogger(__name__)


def requested_limits(experts=0, chunk=0, prefetch=True, grouped=True, ram=-1, vram=-1):
    """Expand automatic UI values to upper bounds. Explicit zero caches stay off."""
    if ram < -1 or vram < -1 or chunk < 0:
        raise ValueError("Invalid MAGI-2 memory setting")
    return Swap(experts or 128, chunk or 4096, prefetch, grouped,
                512 if ram == -1 else ram, 256 if vram == -1 else vram)


def activation_reserve(tokens):
    # The full model's four residual streams, attention input, QKV and
    # attention result alone occupy ~96 KiB/token. Allow scratch and overhead.
    return max(8, 4 + math.ceil(tokens * 128 / 1024**2))


def fit_limits(options, tokens, ram_gib, vram_gib, *, retain=False):
    """Choose upper bounds from reclaimable memory, including any reusable cache."""
    reserve = activation_reserve(tokens) + (4 if retain else 0)
    # Leave space for the desktop, codec and allocator fragmentation. Keep
    # two streamed shards' worth of file cache on machines which can afford it.
    ram = max(0, int(min(ram_gib * .85, ram_gib - max(12, min(ram_gib / 2, 26)))))
    vram = max(0, int(min(vram_gib * .83, vram_gib - reserve)))
    if vram_gib < 13:
        vram = 0
    elif vram_gib < 40:
        vram = min(vram, int(vram_gib / 2))
    ram = min(ram, options.ram_cache_gb)
    vram = min(vram, options.vram_cache_gb)

    # A graph exported from a 96 GB server can ask for very large batches.
    # Reduce them on smaller devices and as longer clips fill the residuals.
    spare = vram_gib - vram - tokens * 112 / 1024**2
    if vram_gib < 9 or spare < 4:
        experts, chunk = 8, 256
    elif vram_gib < 17 or spare < 7:
        experts, chunk = 16, 512
    elif vram_gib < 33 or spare < 10:
        experts, chunk = 32, 1024
    elif vram_gib < 65 or spare < 13 or tokens > 65536:
        experts, chunk = 64, 2048
    else:
        experts, chunk = 128, 4096
    return replace(options, experts_per_batch=min(experts, options.experts_per_batch),
                   token_chunk=min(chunk, options.token_chunk), ram_cache_gb=ram, vram_cache_gb=vram)


def fit_mps_limits(options, tokens, available_gib, metal_gib, *, retain=False,
                   free_gib=None, direct=False):
    """CPU and Metal allocations spend the same budget on Apple silicon."""
    scratch = activation_reserve(tokens) + (4 if retain else 0)
    extra_rows = 0
    if (options.mps_linear is not None and options.token_chunk > 2048 and options.fast_grouped_mm
            and tokens <= 32768 and min(available_gib, metal_gib) >= 192):
        extra_rows = min(8192, options.token_chunk)
        scratch += 3
    # Keep room for the desktop, a pair of mapped expert layers and Metal workspace.
    reserve = scratch + min(26, max(16, available_gib * .13))
    packed = max(0, int(available_gib - reserve))
    if free_gib is not None:
        # macOS may compress inactive unified tensors before evicting mapped
        # files. Prefer genuinely free pages when using a large fixed cache.
        if direct:
            # Aligned uncached reads need no duplicate file-cache working set.
            # Credit only part of the reclaimable pages, and keep a ceiling
            # for allocator fragmentation and for a busy desktop.
            usable = free_gib + .70 * max(0, available_gib - free_gib)
            packed = min(packed, max(0, int(min(available_gib * .74, usable - reserve))))
        else:
            packed = min(packed, max(0, int(max(available_gib * .35, free_gib - reserve))))
    gpu = min(options.vram_cache_gb, packed, max(0, int(metal_gib - scratch - 6)))
    cpu = min(options.ram_cache_gb, packed - gpu)
    batch = 64 if available_gib >= 48 and metal_gib >= 16 else 16
    chunk = 2048 if batch == 64 else 512
    return replace(options, experts_per_batch=min(batch, options.experts_per_batch),
                   token_chunk=min(chunk, options.token_chunk), ram_cache_gb=cpu, vram_cache_gb=gpu,
                   mps_projection_rows=extra_rows)


def _metal_headroom():
    ratio = float(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0"))
    ceiling = torch.mps.recommended_max_memory() * min(ratio or 1.0, 1.0)
    return max(0, ceiling - torch.mps.driver_allocated_memory())


def mps_decode_plan(width, height, size, frames, *, allow_reclaim=True):
    """Return (tile limit, reclaim buffers) under the current CPU and MPS limits."""
    room = min(_available_ram(), _metal_headroom())
    # FP32 TurboVAE used ~36 GiB for 848 x 480 here. Account separately for
    # the complete CPU frame buffer and leave space for the desktop.
    budget = max(0, room - 12 * _GIB - width * height * 12 * frames)
    log.info("MAGI-2 Metal decoder: %.2f GiB room, %.2f GiB after frame buffer and reserve",
             room / _GIB, budget / _GIB)
    pixels = budget // (112 * 1024)
    if min(width, size) * min(height, size) <= pixels:
        return size, False
    # A full 896 x 512 window on this MPS build can fit with the sampler
    # cache still live if the decoder sheds unused heaps at levels 2 and 3.
    # Restrict the tighter allowance to the measured layout and window count.
    # Explicit smaller tiles and other PyTorch versions keep the general rule.
    if (allow_reclaim and (width, height, size, frames) == (896, 512, 896, 65)
            and getattr(torch.version, "git_version", None) == "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
            and budget >= 26 * _GIB):
        return size, True
    return min(size, max(128, math.isqrt(int(pixels)) // 16 * 16)), False


def mps_decode_size(width, height, size, frames):
    """Conservative cap for callers which cannot request buffer reclamation."""
    return mps_decode_plan(width, height, size, frames, allow_reclaim=False)[0]


def plan_clip(options, tokens, device, session=None):
    target = torch.device(device)
    if target.type == "mps":
        from .apple_memory import vm_stats
        cpu, gpu = session.retained_gib(target) if session else (0, 0)
        metal_gib = _metal_headroom() / _GIB + gpu
        available = _available_ram() / _GIB + cpu + gpu
        stats = vm_stats(include_files=False)
        free = stats[0] / _GIB + cpu + gpu if stats else None
        direct = options.prefetch and options.vram_cache_gb >= 16 and hasattr(torch.mps, '_host_alias_storage')
        safe = fit_mps_limits(options, tokens, available, metal_gib, retain=session is not None,
                              free_gib=free, direct=direct)
        if session is not None and cpu + gpu > 0:
            # A second prompt can have very few *unused* pages because the model
            # and allocator are still live. Keep the same plan if it still fits
            # the combined headroom and the requested bounds haven't tightened.
            previous = session.retained_limits(target)
            room = fit_mps_limits(options, tokens, available, metal_gib, retain=True)
            if (previous is not None and previous.vram_cache_gb <= room.vram_cache_gb
                    and previous.ram_cache_gb <= options.ram_cache_gb
                    and previous.ram_cache_gb + previous.vram_cache_gb <= room.ram_cache_gb + room.vram_cache_gb
                    and replace(previous, vram_cache_gb=room.vram_cache_gb, ram_cache_gb=room.ram_cache_gb) == room):
                safe = previous
        if safe.mps_projection_rows:
            log.info("MAGI-2 Metal INT8 projections up to %d rows", safe.mps_projection_rows)
        log.info("MAGI-2 Metal: %d experts, %d tokens/chunk, packed cache ≤ %d GiB "
                 "(%d Metal + %d host) with %.1f GiB available for %d tokens",
                 safe.experts_per_batch, safe.token_chunk, safe.vram_cache_gb + safe.ram_cache_gb,
                 safe.vram_cache_gb, safe.ram_cache_gb, available, tokens)
        return safe
    if target.type != "cuda":
        return fit_limits(options, tokens, _available_ram() / _GIB, 0)
    cpu, gpu = session.retained_gib(target) if session else (0, 0)
    ram_gib = _available_ram() / _GIB + cpu
    vram_gib = _cuda_headroom(target) / _GIB + gpu
    safe = fit_limits(options, tokens, ram_gib, vram_gib, retain=session is not None)
    log.info("MAGI-2 planned %d experts, %d tokens/chunk, RAM cache ≤ %d GiB and VRAM cache ≤ %d GiB "
             "for %d tokens with %.1f GiB available VRAM",
             safe.experts_per_batch, safe.token_chunk, safe.ram_cache_gb, safe.vram_cache_gb,
             tokens, vram_gib)
    return safe
