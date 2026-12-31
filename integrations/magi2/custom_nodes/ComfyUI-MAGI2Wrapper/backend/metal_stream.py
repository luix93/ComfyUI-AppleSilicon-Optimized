"""Overlap INT4 bank reads with the previous layer on Apple silicon.

Read one or two layers ahead into shared MTLBuffers. No persistent CPU copy or
read-ahead of cached tensors. The normal safetensors loader owns every
other tensor. This path is specific to the full 482B INT4 checkpoint.
"""

import json
import logging
import math
import mmap
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from .apple_memory import disk_read_bytes, vm_stats
from .weights import _GIB

log = logging.getLogger(__name__)


def _padding(offset, size):
    # F_NOCACHE still populates the file cache on unaligned bulk reads. Start
    # the I/O at the previous VM page and expose only the real tensor bytes.
    return offset % mmap.PAGESIZE if size >= 1024**2 else 0


@dataclass(frozen=True)
class Bank:
    key: str
    offset: int
    size: int
    shape: tuple
    dtype: torch.dtype = torch.int8

    @property
    def padding(self):
        return _padding(self.offset, self.size)

    @property
    def allocation(self):
        return self.size + self.padding


def _banks(path, i):
    prefix = f"block.layers.{i}.mlp.moe_mlp."
    names = {prefix + "W_down.weight": (4096, 512, 1024), prefix + "W_gate_up.weight": (4096, 4096, 256)}
    # Let safetensors validate the entire header before using any offsets.
    with safe_open(path, framework="pt", device="cpu") as handle:
        if not names.keys() <= set(handle.keys()):
            return ()
        with Path(path).open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > 100_000_000:
                raise ValueError(f"Oversize safetensors header in {path}")
            header = json.loads(f.read(length))
        pairs = []
        for key, shape in names.items():
            meta = header[key]
            if meta["dtype"] != "I8" or tuple(meta["shape"]) != shape:
                return ()
            start, end = meta["data_offsets"]
            if start < 0 or end - start != shape[0] * shape[1] * shape[2]:
                raise ValueError(f"Bad INT4 bank size for {key}")
            pairs.append(Bank(key, 8 + length + start, end - start, shape))
        # Also stage the large attention, scale and routing matrices. Faulting
        # them from a competing mapping on the compute thread serializes I/O.
        for key, meta in header.items():
            if key in names or key == "__metadata__" or meta["dtype"] not in ("F32", "I8"):
                continue
            start, end = meta["data_offsets"]
            if end - start < 1024**2:
                continue
            shape = tuple(meta["shape"])
            dtype = torch.float32 if meta["dtype"] == "F32" else torch.int8
            if start < 0 or end - start != math.prod(shape) * dtype.itemsize:
                raise ValueError(f"Bad tensor size for {key}")
            pairs.append(Bank(key, 8 + length + start, end - start, shape, dtype))
        return tuple(pairs)


def resident_keys(pairs, budget):
    """Spread SSD work evenly. Hold both banks, only the gate, only down, or neither."""
    units = min(len(pairs) * 3, max(0, budget // (2 * _GIB)))
    keys = set()
    for i, (down, gate) in enumerate(pairs):
        cost = (i + 1) * units // len(pairs) - i * units // len(pairs)
        if cost & 1:
            keys.add(down.key)
        if cost & 2:
            keys.add(gate.key)
    return keys


def reclaimable_keys(pairs, keep, gib):
    """Allow a few evenly spaced, nonresident 2 GiB banks into the system file cache."""
    candidates = [b.key for b, _ in pairs if b.size == 2 * _GIB and b.key not in keep]
    n = len(candidates)
    limit = min(n, max(0, min(22, gib)) // 2)
    return {
        key for i, key in enumerate(candidates)
        if (i + 1) * limit // n > i * limit // n
    }


def file_cache_limit(retained, requested=None):
    """Bound cache hints by the free plus reclaimable pool at the start of a job."""
    stats = vm_stats()
    if stats is None or stats[0] < 32 * _GIB:
        return 0
    # Subtracting the retained weights twice would penalize a warm request.
    # This is an upper bound on eligible file ranges, never a pinned allocation.
    capacity = 22 if stats[0] + retained >= 212 * _GIB else 16
    if requested is None:
        return capacity
    return min(capacity, max(0, int(requested)))


def _read(path, offset, target, stop, allow_cache=False):
    import fcntl

    with open(path, "rb", buffering=0) as f:
        # All permanent Metal allocations bypass the file cache. A bounded
        # subset of repeatedly streamed ranges may use normal read hints.
        if not allow_cache:
            try:
                fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
            except (AttributeError, OSError):
                # Some network and virtual filesystems don't implement F_NOCACHE.
                pass
        f.seek(offset)
        pos = 0
        while pos < len(target) and not stop.is_set():
            n = f.readinto(target[pos : pos + 8 * 1024**2])
            if not n:
                raise EOFError(f"Short read in {path} at {offset + pos}")
            pos += n


def _host_buffer(tensor):
    store = torch.mps._host_alias_storage(tensor.untyped_storage())
    view = torch.empty(0, dtype=torch.uint8, device="cpu").set_(store, 0, (tensor.nbytes,), (1,))
    return memoryview(view.numpy()).cast("B")


def read_gguf(path, offset, length, device):
    """Direct read of one contiguous GGUF matrix using the same ordering as a bank."""
    pad = _padding(offset, length)
    data = torch.empty(length + pad, dtype=torch.uint8, device=device)
    torch.mps.synchronize()
    _read(path, offset - pad, _host_buffer(data), threading.Event())
    torch.mps.synchronize()
    return data[pad:]


class _LayerCache:
    def __init__(self, base, temporary):
        self.base = base
        self.temporary = temporary

    def get(self, handle, key):
        if key in self.temporary:
            return self.temporary[key]
        return self.base.get(handle, key)


def _ahead(pending, frozen, short_clip):
    """Add one scratch slot for short jobs with enough headroom and only down banks missing."""
    if (not short_clip or not frozen or len(pending) < 3 or
            any(len(group) != 1 or group[0].size > 2 * _GIB for _, group in pending)):
        return 1
    stats = vm_stats()
    return 2 if stats is not None and stats[0] >= 34 * _GIB else 1


def _scratch_plan(pending, keep, slots=2):
    """Reserve independent current/next slots. Never let a 2 GiB weight pin a recycled 4 GiB buffer."""
    plan = {}
    for seq, (_, group) in enumerate(pending):
        cold = sorted((b for b in group if b.key not in keep), key=lambda b: -b.size)
        for pos, bank in enumerate(cold):
            slot = (seq % slots, pos)
            plan[slot] = max(plan.get(slot, 0), bank.allocation)
    return plan


def _submit(pool, cancel, path, banks, device, slots, parity, keep, paged=()):
    tensors, raw = {}, {}
    pos = 0
    for b in sorted(banks, key=lambda b: -b.size):
        if b.key in keep:
            data = torch.empty(b.allocation, device=device, dtype=torch.int8)
        else:
            data = slots[parity, pos][: b.allocation]
            pos += 1
        raw[b.key] = data
        tensors[b.key] = data[b.padding :].view(b.dtype).view(b.shape)
    # _host_alias_storage bypasses automatic ordering. Drain outstanding
    # Metal work before CPU writes, and fence again after the futures join.
    torch.mps.synchronize()
    futures = []
    for bank in banks:
        buf = _host_buffer(raw[bank.key])
        for start in range(0, bank.allocation, _GIB):
            futures.append(
                pool.submit(
                    _read, path, bank.offset - bank.padding + start, buf[start : start + _GIB], cancel,
                    bank.key in paged and bank.key not in keep,
                )
            )
    return tensors, futures


class PressureMonitor:
    """Relieve early compression before it turns into sustained swap I/O."""

    def __init__(self):
        self.initial = self.last = vm_stats()
        self.allow_file_cache = self.initial is not None and self.initial[0] >= 32 * _GIB
        self.auto_cache = os.getenv("MAGI2_MAC_FILE_CACHE_GIB") is None
        self.weak_passes = 0

    def file_ranges(self, candidates, banks):
        """Shrink within the existing warm set. Never request a new range on a miss."""
        if not self.allow_file_cache:
            return ()
        if self.weak_passes < 3 or len(candidates) <= 8:
            return candidates
        # Retain eight 2 GiB down banks distributed across the original layers.
        eligible = [b.key for layer in banks for b in layer if b.key in candidates]
        n = len(eligible)
        return {key for i, key in enumerate(eligible) if (i + 1) * 8 // n > i * 8 // n}

    def observe_reads(self, logical, before, after):
        """Use physical I/O as a hint only. The counter also includes unrelated reads."""
        if not self.auto_cache or not self.allow_file_cache or self.weak_passes >= 3:
            return
        if before is None or after is None or not 0 <= after - before <= logical + _GIB:
            self.weak_passes = 0
            return
        # Give macOS several sweeps to settle. If we consistently save less
        # than 15 GiB, fall back to the smaller 16 GiB set until this clip ends.
        benefit = logical - (after - before)
        self.weak_passes = self.weak_passes + 1 if benefit < 15 * _GIB else 0
        if self.weak_passes == 3:
            log.info("MAGI-2 lowered file-cache allowance to 16 GiB after three low-hit passes")

    def trim(self, cache, completed):
        stats = vm_stats()
        if stats is None or self.initial is None:
            self.allow_file_cache = False
            return
        available, compressed, out = stats
        # Disable the optional read hint before the pressure guard would
        # have to release packed weights. File-backed pages stay reclaimable.
        if available < 29 * _GIB or compressed - self.initial[1] > _GIB // 2 or out > self.initial[2]:
            self.allow_file_cache = False
        if (
            available < 10 * _GIB
            or compressed - self.initial[1] > 6 * _GIB
            or out - self.initial[2] > _GIB // 4
        ):
            raise MemoryError(
                "MAGI-2 stopped under unified memory pressure. "
                "Reduce the Metal cache or clip resolution and retry."
            )
        if available >= 18 * _GIB and compressed - self.last[1] < _GIB and out - self.last[2] < _GIB // 16:
            return
        # Do not invalidate the current prefetch plan. Only retire banks which
        # have finished executing. The next step will refill them from disk.
        released = 0
        for pair in completed:
            for b in pair[:2]:
                if b.key in cache.tensors:
                    del cache.tensors[b.key]
                    cache.vram_used -= b.size
                    released += b.size
            if released >= 12 * _GIB:
                break
        cache.remaining = cache.vram_remaining = 0
        cache.frozen = True
        if released:
            torch.mps.synchronize()
            torch.mps.empty_cache()
            self.last = stats
            log.warning(
                "MAGI-2 released %.1f GiB of packed Metal weights under memory pressure", released / _GIB
            )


class MetalStream:
    @classmethod
    def create(cls, files, cache):
        if (
            sys.platform != "darwin"
            or cache is None
            or cache.device.type != "mps"
            or not hasattr(torch.mps, "_host_alias_storage")
            or cache.vram_remaining + cache.vram_used < 16 * _GIB
        ):
            return None
        banks = [_banks(path, i) for i, path in enumerate(files)]
        pairs = [p[:2] for p in banks if p]
        if not pairs:
            return None
        size = sum(b.size for pair in pairs for b in pair)
        other = sum(Path(f).stat().st_size for f in files) - size
        keep = resident_keys(pairs, cache.vram_remaining + cache.vram_used - other)
        log.info(
            "MAGI-2 Metal direct reads: %d of %d expert banks selected for retention",
            len(keep),
            len(pairs) * 2,
        )
        keep.update(b.key for group in banks for b in group[2:])
        result = cls(files, banks, keep)
        if cache.vram_remaining + cache.vram_used >= 150 * _GIB:
            hint = file_cache_limit(cache.vram_used, os.getenv("MAGI2_MAC_FILE_CACHE_GIB"))
            result.paged = reclaimable_keys(pairs, keep, hint)
            log.info("MAGI-2 allows reclaimable file caching on %d GiB of streamed weights",
                     len(result.paged) * 2)
        return result

    def __init__(self, files, banks, keep):
        self.files, self.banks, self.keep = files, banks, keep
        self.paged = set()

    def layers(self, cache, interrupt, *, pressure=None, start_layer=0, short_clip=False):
        pending = []
        for i, pair in enumerate(self.banks):
            if i < start_layer:
                continue
            needed = [b for b in pair if b.key not in cache.tensors]
            if needed:
                pending.append((i, needed))
        stop = threading.Event()
        wait = 0.0
        total = sum(b.size for _, group in pending for b in group)
        keep = self.keep if not cache.frozen else set()
        ahead = _ahead(pending, cache.frozen, short_clip)
        plan = _scratch_plan(pending, keep, ahead + 1)
        slots = {key: torch.empty(n, device=cache.device, dtype=torch.int8) for key, n in plan.items()}
        seq = 0

        def schedule():
            nonlocal seq
            if not pending:
                return None, None, None
            i, banks = pending.pop(0)
            parity = seq % (ahead + 1)
            seq += 1
            paged = eligible if pressure.allow_file_cache else ()
            return i, *_submit(pool, stop, self.files[i], banks, cache.device, slots, parity, keep, paged)

        with ThreadPoolExecutor(4, thread_name_prefix="magi-metal") as pool:
            succeeded = False
            try:
                if pressure is None:
                    pressure = PressureMonitor()
                eligible = pressure.file_ranges(self.paged, self.banks)
                observe = (pressure.auto_cache and cache.frozen and len(eligible) > 8
                           and total >= 2 * len(eligible) * _GIB and start_layer <= 2)
                before = disk_read_bytes() if observe else None
                # A ring with one slot for the active layer and one per
                # pending read. The previous GPU reader has drained when
                # its slot comes around again. Keep the queue bounded.
                queue = [schedule() for _ in range(ahead)]
                for i, path in enumerate(self.files):
                    if i < start_layer:
                        continue
                    interrupt()
                    pressure.trim(cache, self.banks[:i])
                    if i != queue[0][0]:
                        yield i, path, cache
                        continue
                    _, current, futures = queue.pop(0)
                    begin = time.perf_counter()
                    for future in futures:
                        future.result()
                    torch.mps.synchronize()
                    wait += time.perf_counter() - begin
                    if not cache.frozen:
                        for key, value in current.items():
                            if key in keep and value.nbytes <= cache.vram_remaining:
                                cache.tensors[key] = value
                                cache.vram_remaining -= value.nbytes
                                cache.vram_used += value.nbytes
                        del value
                    queue.append(schedule())
                    try:
                        yield i, path, _LayerCache(cache, current)
                    finally:
                        current.clear()
                pressure.trim(cache, self.banks)
                if observe:
                    pressure.observe_reads(total, before, disk_read_bytes())
                succeeded = True
            finally:
                stop.set()
                if not succeeded:
                    # A cancelled generator or a failed read can leave traceback
                    # frames alive. Drop their references to the full cache.
                    cache.tensors.clear()
                    cache.ram_used = cache.vram_used = 0
                    cache.remaining = cache.vram_remaining = 0
                    cache.frozen = True
        cache.frozen = True
        log.info(
            "MAGI-2 Metal streamed %.2f GiB, %.2f GiB staging, %.2f s at layer boundaries, "
            "%.2f GiB live / %.2f GiB driver",
            total / _GIB,
            sum(plan.values()) / _GIB,
            wait,
            torch.mps.current_allocated_memory() / _GIB,
            torch.mps.driver_allocated_memory() / _GIB,
        )
