"""Optional reuse of packed weights between prompts sharing one ComfyUI loader."""
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import torch

from .stream import StreamingTransformer
from .weights import _GIB, _cuda_headroom, _host_headroom


def _identity(path):
    path = Path(path)
    st = path.stat()
    return path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class WeightSession:
    """Owned by the loader output. Never retain prompts, latents or callbacks."""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._packed = None

    def retained_gib(self, device):
        packed = self._packed
        if packed is None or self._key[1] != device:
            return 0, 0
        return packed[0].used_gib()

    def retained_limits(self, device):
        if self._packed is not None and self._key[1] == device:
            return self._key[0]
        return None

    @contextmanager
    def open(self, root, swap, device, on_layer, interrupt, cfg, *, files):
        # A session has a single owner at a time, including on cancellation.
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("The MAGI-2 loader cache is in use by another sampler")
        try:
            target = torch.device(device)
            if target.type == "cuda" and target.index is None:
                target = torch.device("cuda", torch.cuda.current_device())
            packed, self._packed = self._packed, None
            key = (swap, target, _identity(Path(root) / "model.safetensors.index.json"),
                   tuple(map(_identity, files)))
            if packed is not None and (
                    key != self._key or (packed[0].ram_used and not _host_headroom())
                    or (packed[0].vram_used and target.type == "cuda" and _cuda_headroom(target) < 8 * _GIB)
                    or (target.type == "mps" and _host_headroom() < 6 * _GIB)):
                packed = None
            model = StreamingTransformer(root, swap, target, on_layer, interrupt, cfg, files=files)
            try:
                if packed is not None:
                    model.cache, model._disk_plan = packed
                yield model
            finally:
                model.close()
            # This point is reached only after successful sampling and cleanup.
            if model.cache and model.cache.frozen and model.cache.tensors:
                self._packed = (model.cache, model._disk_plan)
                self._key = key
        finally:
            self._lock.release()
