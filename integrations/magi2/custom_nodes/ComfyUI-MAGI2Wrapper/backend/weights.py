"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import json
import logging
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open

from .unpack import fast_unpack

_GIB = 1024**3
_MIN_CACHE_BYTES = 1024**2
_WARM_CHUNK_BYTES = 4 * 1024**2
_MIN_WARM_BYTES = 64 * 1024**2
_WARM_RESERVE_BYTES = 2 * _GIB
_EVICT_RESERVE_BYTES = 4 * _GIB


def _container_available(root=Path("/sys/fs/cgroup"), *, for_readahead=False):
    """Bound cache growth by the pod's memory limit, including reclaimable cache."""
    if not root.is_dir():
        return None
    try:
        # Docker with a private cgroup namespace exposes this process's limits
        # at the mount root. Honour v1 mounts on older Linux hosts as well.
        if (root / "memory.max").is_file():
            limit = (root / "memory.max").read_text().strip()
            if limit == "max":
                return None
            used = int((root / "memory.current").read_text())
            reclaimable = "inactive_file"
        else:
            root = root / "memory"
            limit = (root / "memory.limit_in_bytes").read_text()
            used = int((root / "memory.usage_in_bytes").read_text())
            reclaimable = "total_inactive_file"
        stats = dict(row.split() for row in (root / "memory.stat").read_text().splitlines())
        file_bytes = int(stats.get(reclaimable, 0))
        # Only the read-ahead budget subtracts the current shard explicitly.
        # Its pages can already have moved from inactive to active on first use.
        if for_readahead:
            file_bytes += int(stats.get(reclaimable.replace("inactive", "active"), 0))
        return max(0, int(limit) - used + min(used, file_bytes))
    except (OSError, ValueError):
        return None


def _available_ram(*, for_readahead=False):
    import psutil
    available = psutil.virtual_memory().available
    if sys.platform == "darwin":
        from .apple_memory import vm_stats
        stats = vm_stats()
        if stats is not None:
            available = min(available, stats[0])
    pod = _container_available(for_readahead=for_readahead)
    return min(available, pod) if pod is not None else available


def _readahead_capacity():
    return _available_ram(for_readahead=True)


def supports_readahead():
    # Keep ordinary expert prefetch on every platform. The extra disk readers
    # depend on Linux file-cache accounting and eviction hints.
    return sys.platform.startswith("linux") and hasattr(os, "posix_fadvise")


def readahead_workers(device, cache):
    """Use additional sequential read streams only on roomy multi-core hosts."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    if cores < 4:
        return 1
    if cores >= 16:
        ram, vram = cache.used_gib() if cache else (0, 0)
        if (_cuda_headroom(device) / _GIB + vram >= 48
                and _readahead_capacity() / _GIB + ram >= 128):
            return 8
    return 2


def _host_headroom():
    # Leave space for the OS, file cache, transient pinned batches and other apps.
    return max(0, _available_ram() - 8 * _GIB)


def _cuda_headroom(device):
    """Usable free CUDA bytes respecting any active per-process allocator cap."""
    device = torch.device(device)
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(device)
    headroom = min(free + torch.cuda.memory_reserved(device), total * fraction)
    return int(max(0, headroom - torch.cuda.memory_allocated(device)))


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: int = 0
    vram_cache_gb: int = 0
    # Optional per-loader attention provider. No global interception of SDPA.
    mps_attention: Callable | None = None
    # Optional INT4 expert hooks: prepare, project, fused down, direct indexed pair.
    mps_experts: tuple[Callable, ...] | None = None
    # Factory only. Actual residual tensors belong to a single sampling job.
    mps_reuse: Callable | None = None
    mps_linear: Callable | None = None
    # Planner-only cap for opt-in dense INT8 projections. Residual and router
    # chunks remain bounded separately on unified memory.
    mps_projection_rows: int = 0

    def __post_init__(self):
        if min(self.ram_cache_gb, self.vram_cache_gb) < 0:
            raise ValueError("Cache sizes cannot be negative")
        if not 1 <= self.experts_per_batch <= 128 or self.token_chunk < 1:
            raise ValueError("Invalid expert batch or token chunk size")
        if not 0 <= self.mps_projection_rows <= 8192:
            raise ValueError("Invalid Metal projection length")


def inspect_checkpoint(root, layers=40):
    """Validate all file references up front without reading tensor payloads."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {index}. Download a complete MAGI-2 model folder.")
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = []
    for i in range(-1, layers):
        prefix = "block.layers.%d." % i
        names = {path for k, path in keys.items() if k.startswith(
            ("pre_adapter.", "post_adapter.") if i == -1 else prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected one shard for {'adapters' if i < 0 else prefix}, found {len(names)}")
        name, = names
        if not name.endswith(".safetensors") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid MAGI-2 shard filename {name}")
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 download, missing {file}")
        # A partial download should fail before Qwen or a denoising pass runs.
        with safe_open(file, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in keys.items() if v == name}:
                raise ValueError(f"Shard and index disagree for {name}")
        files.append(file)
    return files


@lru_cache(maxsize=8)
def _hadamard(device, dtype):
    h = 1 - 2 * torch.eye(4, device="cpu").flip(1)
    h = torch.kron(h, h)
    return (torch.kron(h, h) / 16).to(device=device, dtype=dtype)


def rotate(x):
    """ConvRot is orthogonal. Rotate the much smaller input instead of the weights."""
    return torch.mm(x.reshape(-1, 256), _hadamard(x.device, x.dtype)).view_as(x)


@lru_cache(maxsize=8)
def _levels(device):
    mag = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(mag + tuple(-v for v in mag), device=device, dtype=torch.float32)


AUX = {
    "int8_tensorwise": ("weight_scale",),
    "convrot_w4a4": ("weight_scale",),
    "asym_w4a8_int8": ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    "nvfp4": ("weight_scale", "weight_scale_2"),
    "bf16": (),
}


def unpack(fmt, data):
    """Return dense BF16 in the stored basis. Expert dimensions are preserved."""
    q, *aux = data
    if fmt == "bf16":
        return q
    fused = fast_unpack(fmt, data)
    if fused is not None:
        return fused
    if fmt == "int8_tensorwise":
        return (q.float() * aux[0]).bfloat16()
    if fmt == "convrot_w4a4":
        v = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
        return v.float().mul_(aux[0].unsqueeze(-1)).bfloat16()
    if fmt == "nvfp4":
        tiles, scale = aux
        rows, cols = tiles.shape[-2:]
        s = tiles.view(torch.uint8).reshape(-1, rows // 128, cols // 4, 32, 4, 4)
        s = s.permute(0, 1, 4, 3, 2, 5).reshape(-1, rows, cols).view(torch.float8_e4m3fn)
        s = s.float().mul_(scale.reshape(-1, 1, 1))
        codes = torch.stack((q >> 4, q & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), _levels(q.device)[:, None])
        return v.view(*s.shape, 16).mul_(s[..., None]).reshape(*q.shape[:-1], -1).bfloat16()
    if fmt == "asym_w4a8_int8":
        relative, channel, lut = aux
        codes = torch.stack((q & 15, (q >> 4) & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), lut[:, None]).view(*relative.shape, 16)
        v.mul_(relative.float()[..., None]).round_().clamp_(-127, 127)
        return v.flatten(-2).mul_(channel[..., None]).bfloat16()
    raise ValueError(f"Unsupported MAGI-2 format {fmt}")


class HostCache:
    """Hold packed tensors across steps in optional VRAM and host memory budgets.

    Use a fixed set of weights, as rotating LRU caches have no hits with
    repeated sequential passes over a model larger than host RAM.
    """
    def __init__(self, budget_gb, vram_gb=0, device="cpu"):
        self.remaining = int(budget_gb * _GIB)
        self.device = torch.device(device)
        self.vram_remaining = 0
        if vram_gb and self.device.type == "mps":
            self.vram_remaining = int(max(0, min(vram_gb * _GIB, _host_headroom())))
        if vram_gb and self.device.type == "cuda":
            headroom = _cuda_headroom(self.device) - 8 * _GIB
            self.vram_remaining = int(max(0, min(vram_gb * _GIB, headroom)))
        self.tensors = {}
        self.frozen = False
        self.ram_used = self.vram_used = 0

    def limits_gib(self):
        """Effective startup budgets. Host headroom is also checked on every insertion."""
        ram = min(self.remaining, _host_headroom()) if self.remaining else 0
        return ram / _GIB, self.vram_remaining / _GIB

    def used_gib(self):
        # A safety stop can zero a remaining budget without using it.
        return self.ram_used / _GIB, self.vram_used / _GIB

    def get(self, handle, key):
        if key in self.tensors:
            return self.tensors[key]
        value = handle.get_tensor(key)
        if self.frozen or value.nbytes < _MIN_CACHE_BYTES:
            return value
        if self.device.type == "mps" and _host_headroom() < value.nbytes + 6 * _GIB:
            logging.getLogger(__name__).warning("Stopping MAGI-2 cache growth to preserve unified memory")
            self.remaining = self.vram_remaining = 0
            self.frozen = True
            return value
        if value.nbytes <= self.vram_remaining:
            try:
                self.tensors[key] = value.to(self.device)
                self.vram_remaining -= value.nbytes
                self.vram_used += value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.vram_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        if value.nbytes > self.remaining:
            return value
        if _host_headroom() < value.nbytes:
            logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
            # A later, smaller tensor can still fit in the GPU cache.
            self.remaining = 0
            self.frozen = self.vram_remaining < _MIN_CACHE_BYTES
            return value
        self.tensors[key] = value.clone()
        self.remaining -= value.nbytes
        self.ram_used += value.nbytes
        return self.tensors[key]


class Matrix:
    """Readers refer to a live CPU memory map. Slices select rows or whole experts."""
    def __init__(self, handle, key, shape, cache=None):
        self.shape = tuple(shape)
        self.bank = len(shape) == 3
        prefix = key if self.bank else key.removesuffix(".weight")
        meta = prefix + ".comfy_quant"
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]
        self.parts = [cache.get(handle, name) if cache else handle.get_tensor(name) for name in names]
        packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8")
        expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}")
        self.rotated = self.fmt in ("convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8")

    def read(self, begin, end, pin=False):
        result = []
        for i, t in enumerate(self.parts):
            shared = (self.fmt == "asym_w4a8_int8" and i == 3) or (
                self.fmt == "nvfp4" and i == 2 and not self.bank)
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin and part.device.type == "cpu" else part)
        return result

    def materialize(self, start, end, device):
        # Bound peak scratch for the large dense GLUs. All projection widths
        # and modality boundaries in MAGI-2 align with the NVFP4 scale tiles.
        k = self.shape[-1]
        rows = max(128, (16 * 1024**2 // k // 128) * 128)
        if end - start <= rows:
            data = [v.to(device) for v in self.read(start, end)]
            return unpack(self.fmt, data)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [v.to(device) for v in self.read(pos, stop)]
            out[pos-start:stop-start].copy_(unpack(self.fmt, data))
        return out

    def apply(self, x, start, end):
        w = self.materialize(start, end, x.device)
        return torch.nn.functional.linear(rotate(x) if self.rotated else x, w)


@lru_cache(maxsize=8)
def _copy_stream(device):
    # Reuse the same CUDA allocator pool for all heads, layers and steps.
    return torch.cuda.Stream(device=device)


def evict_file(path):
    """Best-effort hint to drop a consumed shard from the OS page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        with open(path, "rb") as f:
            fadvise(f.fileno(), 0, 0, dontneed)
    except OSError:
        pass


def uncached_file_ranges(path, cached_keys=None, *, min_gap=None, min_bytes=None):
    """Return merged [start, end) byte intervals of tensors in path not present in cached_keys."""
    if min_gap is None:
        min_gap = _WARM_CHUNK_BYTES
    if min_bytes is None:
        min_bytes = _MIN_WARM_BYTES
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size < min_bytes:
        return []
    if not cached_keys:
        return [(0, size)]
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return [(0, size)]
            header_len, = struct.unpack("<Q", raw_len)
            if header_len > min(size - 8, 100_000_000):
                return [(0, size)]
            header = json.loads(f.read(header_len).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return [(0, size)]
    data_start = 8 + header_len
    spans = []
    for key, info in header.items():
        if key == "__metadata__" or key in cached_keys:
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if not offsets or len(offsets) != 2:
            continue
        a, b = data_start + int(offsets[0]), data_start + int(offsets[1])
        if b > a:
            spans.append((a, b))
    if not spans:
        return []
    # Check raw uncached payload before gap merging so small non-cached params
    # straddling cached matrices never trigger warming of a cached shard.
    if sum(b - a for a, b in spans) < min_bytes:
        return []
    spans.sort()
    merged = [spans[0]]
    for a, b in spans[1:]:
        pa, pb = merged[-1]
        if a <= pb + min_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _split_ranges(ranges, parts, limit):
    """Truncate merged byte ranges to limit bytes and partition evenly across parts."""
    clipped = []
    remain = limit
    for a, b in ranges:
        if remain <= 0:
            break
        take = min(b - a, remain)
        if take > 0:
            clipped.append((a, a + take))
            remain -= take
    total = sum(b - a for a, b in clipped)
    if total <= 0:
        return []
    if parts <= 1 or total < 2 * _WARM_CHUNK_BYTES:
        return [clipped]
    out = []
    idx = 0
    pos = clipped[0][0]
    for p in range(parts):
        want = total * (p + 1) // parts - total * p // parts
        bucket = []
        while want > 0 and idx < len(clipped):
            a, b = clipped[idx]
            start = max(a, pos)
            take = min(b - start, want)
            if take > 0:
                bucket.append((start, start + take))
                want -= take
                pos = start + take
            if pos >= b:
                idx += 1
                pos = clipped[idx][0] if idx < len(clipped) else pos
        if bucket:
            out.append(bucket)
    return out


class ShardWarmer:
    """Read ahead into the OS page cache using one 4 MiB buffer per worker."""
    def __init__(self, enabled, *, workers=2, chunk_bytes=_WARM_CHUNK_BYTES,
                 reserve_bytes=_WARM_RESERVE_BYTES, min_bytes=_MIN_WARM_BYTES,
                 available_fn=_readahead_capacity):
        self.enabled = bool(enabled)
        self.workers = max(1, int(workers))
        self.chunk_bytes = int(chunk_bytes)
        self.reserve_bytes = int(reserve_bytes)
        self.min_bytes = int(min_bytes)
        self._available_fn = available_fn
        self._pool = None
        self._lock = threading.Lock()
        self._closed = False
        self._active = None  # (path, cancel_event, futures)
        self._queued = None  # (path, ranges, current_bytes)

    def __enter__(self):
        if self.enabled:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="magi-warm")
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            self._queued = None
            active = self._active
        if active is not None:
            active[1].set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        with self._lock:
            self._active = None

    def _read_worker(self, path, ranges, cancel, state):
        buf = memoryview(bytearray(self.chunk_bytes))
        try:
            with open(path, "rb", buffering=0) as f:
                for a, b in ranges:
                    if cancel.is_set():
                        break
                    f.seek(a)
                    remain = b - a
                    while remain > 0 and not cancel.is_set():
                        n = f.readinto(buf[:min(self.chunk_bytes, remain)])
                        if not n:
                            break
                        remain -= n
        except OSError:
            pass
        finally:
            with self._lock:
                state[0] -= 1
                if state[0] == 0:
                    if self._active is not None and self._active[1] is cancel:
                        self._active = None
                    if not self._closed and self._queued is not None:
                        queued = self._queued
                        self._queued = None
                        self._submit_locked(*queued)

    def _submit_locked(self, path, ranges, current_bytes):
        if self._pool is None or self._closed or not ranges:
            return
        total = sum(b - a for a, b in ranges)
        if total < self.min_bytes:
            return
        try:
            avail = self._available_fn()
        except Exception:
            return
        budget = avail - current_bytes - self.reserve_bytes
        if budget < self.min_bytes:
            return
        buckets = _split_ranges(ranges, self.workers, min(total, budget))
        if not buckets:
            return
        cancel = threading.Event()
        state = [len(buckets)]
        futures = [self._pool.submit(self._read_worker, path, bucket, cancel, state)
                   for bucket in buckets]
        self._active = (path, cancel, futures)

    def schedule(self, path, ranges, current_bytes=0):
        """Start warming path now, or queue it immediately behind the active warm."""
        if not self.enabled or self._pool is None or not ranges:
            return
        path = Path(path)
        with self._lock:
            if self._closed:
                return
            if self._active is None:
                self._submit_locked(path, ranges, current_bytes)
            elif self._active[0] != path:
                self._queued = (path, ranges, current_bytes)

    def finish_layer(self, path, *, evict=False):
        """Stop any still-running warm of path, then optionally evict its clean pages."""
        path = Path(path)
        to_wait = None
        with self._lock:
            if self._active is not None and self._active[0] == path:
                self._active[1].set()
                to_wait = self._active[2]
            if self._queued is not None and self._queued[0] == path:
                self._queued = None
        if to_wait is not None:
            for fut in to_wait:
                fut.result()
        if evict:
            evict_file(path)


class PinnedStaging:
    """Two-slot reusable pinned host slab for BankReader H2D copies.

    Avoids per-span cudaHostAlloc/free churn while keeping pinned RAM bounded
    to two expert batches across the entire sampling run.
    """
    def __init__(self):
        self._slabs = [None, None]
        self._events = [None, None]
        self._next = 0
        self._pageable = False

    def stage_to(self, groups, device, stream):
        slot = self._next & 1
        self._next += 1
        prev = self._events[slot]
        if prev is not None:
            prev.synchronize()
        total = 0
        for group in groups:
            for t in group:
                if t.device.type == "cpu" and t.nbytes:
                    total = ((total + 255) & ~255) + t.nbytes
        slab = self._slabs[slot]
        if total and not self._pageable and (slab is None or slab.numel() < total):
            try:
                slab = torch.empty(total, dtype=torch.uint8, device='cpu', pin_memory=True)
                self._slabs[slot] = slab
            except (RuntimeError, MemoryError) as error:
                self.clear()
                self._pageable = True
                logging.getLogger(__name__).warning(
                    "MAGI-2 could not pin the transfer buffer. Using pageable copies: %s", error)
        if self._pageable:
            with torch.cuda.device(device), torch.cuda.stream(stream):
                out = tuple([t.to(device, non_blocking=False) for t in group] for group in groups)
                return out, stream.record_event()
        offset = 0
        staged = []
        for group in groups:
            pinned_group = []
            for t in group:
                if t.device.type == "cpu" and t.nbytes:
                    offset = (offset + 255) & ~255
                    dst = slab[offset:offset + t.nbytes].view(t.dtype).view(t.shape)
                    dst.copy_(t)
                    offset += t.nbytes
                    pinned_group.append(dst)
                else:
                    pinned_group.append(t)
            staged.append(pinned_group)
        with torch.cuda.device(device), torch.cuda.stream(stream):
            out = tuple(
                [t.to(device, non_blocking=(t.device.type == "cpu")) for t in group]
                for group in staged
            )
            ready = stream.record_event()
        self._events[slot] = ready
        return out, ready

    def clear(self):
        for ev in self._events:
            if ev is not None:
                ev.synchronize()
        self._slabs = [None, None]
        self._events = [None, None]


class BankReader:
    """Pipeline file reads, host-to-device transfer and expert execution.

    The producer owns one copy stream for the layer. The main thread waits
    only for the current batch, and records the consuming stream so CUDA's
    allocator cannot reuse a buffer before the GEMM input has been decoded.
    """
    def __init__(self, gate, down, device, prefetch, staging=None):
        self.gate, self.down = gate, down
        self.device = torch.device(device)
        self._on_device = all(t.device == self.device for t in (*gate.parts, *down.parts))
        self.stream = _copy_stream(self.device) if (
            prefetch and self.device.type == "cuda") else None
        self._staging = staging
        self._owns_staging = False
        self.pool = None

    def __enter__(self):
        if self.stream is not None and not self._on_device:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-read")
            if self._staging is None:
                self._staging = PinnedStaging()
                self._owns_staging = True
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        if self._owns_staging and self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _transfer(self, span):
        a, b = span
        pin = self.stream is not None and not self._on_device
        return tuple([t.to(self.device, non_blocking=pin) for t in bank.read(a, b, pin)]
                     for bank in (self.gate, self.down))

    @torch.inference_mode()
    def _stage(self, span):
        a, b = span
        groups = (self.gate.read(a, b, False), self.down.read(a, b, False))
        return self._staging.stage_to(groups, self.device, self.stream)

    def batches(self, spans):
        if not spans:
            return
        if self.pool is None:
            for span in spans:
                yield self._transfer(span)
            return
        consumer = torch.cuda.current_stream(self.device)
        pending = self.pool.submit(self._stage, spans[0])
        for i in range(len(spans)):
            batch, ready = pending.result()
            if i + 1 < len(spans):
                pending = self.pool.submit(self._stage, spans[i+1])
            consumer.wait_event(ready)
            for group in batch:
                for t in group:
                    t.record_stream(consumer)
            yield batch
            del batch
