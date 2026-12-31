"""Preserve opaque alpha on ComfyUI's PyTorch Lanczos path.

The 0.50 Lanczos path can turn a uniform 1.0 into 0.9999998. PNG export
truncates to 8 bits, so those pixels become 254. SeedVR2 copies that alpha
plane back after decoding. Keep the upstream color calculation and restore
only planes known to have been entirely opaque before interpolation.

ASFP8_LANCZOS=pillow selects the 0.49.1 resize convention for older seeds.
ASFP8_LANCZOS=native leaves the current core untouched.
"""
import functools
import hashlib
import inspect
import os

import torch

from ._common import inference_only

_SOURCE = "14c676bac73b8ccb6612dda4eb5f61ae317946730d7eab721397170a17b976aa"


def _pillow(samples, width, height):
    """Reproduce the uint8 boundary in ComfyUI v0.49.1 comfy/utils.py, lanczos."""
    import numpy as np
    from PIL import Image

    frames = samples.detach().cpu()
    if frames.dtype == torch.bfloat16:
        frames = frames.float()
    if frames.ndim == 4:
        frames = frames[:, 0] if frames.shape[1] == 1 else frames.movedim(1, -1)
    batch = []
    for frame in frames.numpy():
        pixels = np.clip(frame * 255., 0, 255).astype(np.uint8)
        resized = Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS)
        batch.append(torch.from_numpy(np.array(resized, dtype=np.float32) / 255.))
    result = torch.stack(batch)
    if result.ndim == 4:
        result = result.movedim(-1, 1).contiguous()
    return result.to(samples)


def _legacy(original):
    @functools.wraps(original)
    def lanczos(samples, width, height):
        if (inference_only() and samples.is_floating_point() and samples.shape[0]
                and (samples.ndim == 3 or (samples.ndim == 4 and 1 <= samples.shape[1] <= 4))):
            return _pillow(samples, width, height)
        return original(samples, width, height)
    return lanczos


def _wrap(original):
    @functools.wraps(original)
    def lanczos(samples, width, height):
        result = original(samples, width, height)
        if (samples.ndim == 4 and samples.shape[1] in (2, 4)
                and samples.shape[-2:] != (height, width)
                and samples.dtype in (torch.float32, torch.float64)
                and samples.device.type in ("cpu", "mps") and inference_only()):
            # The checked function allocates a fresh result for a resize.
            # Keep the decision per image and on device, including mixed batches.
            opaque = (samples[:, -1] == 1).all(dim=(-2, -1), keepdim=True)
            result[:, -1].masked_fill_(opaque, 1.)
        return result
    return lanczos


def install():
    mode = os.environ.get("ASFP8_LANCZOS", "auto")
    if mode not in ("auto", "pillow") or not torch.backends.mps.is_available():
        return
    if not hasattr(torch.ops.aten, "_upsample_lanczos2d_aa"):
        return
    import comfy.utils as utils
    original = getattr(utils, "lanczos", None)
    if original is None or hasattr(original, "__wrapped__"):
        return
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return
    if hashlib.sha256(source.encode()).hexdigest() != _SOURCE:
        return
    if mode == "pillow":
        utils.lanczos = _legacy(original)
        print("[AppleSilicon-Optimized/lanczos_alpha] Using ComfyUI 0.49.1 Pillow resize for older workflows.")
        return
    with torch.inference_mode():
        alpha = original(torch.ones(1, 4, 16, 19), 57, 48)[0, -1]
        if not (0.9999 < alpha.min().item() < 1.):
            return
    utils.lanczos = _wrap(original)
    print("[AppleSilicon-Optimized/lanczos_alpha] Preserving fully opaque alpha during Lanczos resize.")
