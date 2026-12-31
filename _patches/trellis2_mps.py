"""Trellis 2 / Pixal3D on MPS (ComfyUI nightly fca60fe7+).

Multi-view fix: Pixal3D's multi-view conditioning picks each view of a
[views, C, H, W] feature stack with a stepped slice (`feat[v::views]`). At
1024x1024 x 1024 channels that leaves a size-1 dimension whose stride is 2**32
elements, and MPS grid_sample raises "value cannot be converted to type int32_t
without overflow" (stock ComfyUI fails the same way in Trellis2TextureStage).
A size-1 dimension's stride addresses nothing, so the tensor is re-viewed with
an in-range stride: same memory, same bytes, no copy.

Sampler (inside Trellis2.forward):
- The INT8 route stands down: ComfyUI's W8A16 path gives stock's bytes, and the
  pack's W8A8 kernel only saved about 3 s of 160 here (ASFP8_TRELLIS2_INT8=1
  keeps W8A8).
- Dense self-attention (12 heads x 128, BF16, up to 32,768 tokens, batch 1-2)
  takes the exact query-cached PyTorch MPP kernel: 27.6 -> 23.2 ms per call at
  20,082 tokens, byte-identical (ASFP8_TRELLIS2_ATTN=0 keeps native SDPA).

Conditioning: the fp32 DINOv3 encode keeps ComfyUI's own attention (the
router's legacy bmm route changed its bytes and was not faster).

Kill switch: ASFP8_TRELLIS2_FAST=0.
"""
from contextvars import ContextVar
import functools
import os

import torch

# True while Trellis2.forward runs; read by torch_mpp_qcache._trellis2.
scope = ContextVar("asfp8_trellis2", default=False)

TAG = "[AppleSilicon-Optimized/trellis2]"
_installed = False
_INT32_MAX = 2 ** 31 - 1


def int32_safe_view(t):
    """`t` with every stride representable as int32, without copying when the
    oversized strides sit on size-1 dimensions."""
    strides = t.stride()
    if all(s <= _INT32_MAX for s in strides):
        return t
    if any(s > _INT32_MAX and n != 1 for s, n in zip(strides, t.shape)):
        return t.contiguous()
    fixed, running = [], 1
    for s, n in zip(reversed(strides), reversed(t.shape)):
        fixed.append(running if n == 1 and s > _INT32_MAX else s)
        running = max(running, fixed[-1] * n)
    return t.as_strided(t.shape, tuple(reversed(fixed)))


def install():
    global _installed
    if _installed or os.environ.get("ASFP8_TRELLIS2_FAST", "1") != "1":
        return
    if not torch.backends.mps.is_available():
        return
    try:
        import comfy.ldm.trellis2.model as TM
    except ImportError:
        return
    original = getattr(TM, "_sample_features", None)
    if original is None:
        return

    @functools.wraps(original)
    def _sample_features(feature_map, uv_ndc):
        if feature_map.device.type == "mps":
            feature_map = int32_safe_view(feature_map)
        return original(feature_map, uv_ndc)

    TM._sample_features = _sample_features

    from . import int8_linear_kernel_mps as int8
    keep_int8 = os.environ.get("ASFP8_TRELLIS2_INT8") == "1"
    forward = TM.Trellis2.forward

    @functools.wraps(forward)
    def trellis2_forward(self, *args, **kwargs):
        tokens = [scope.set(True)] + ([] if keep_int8 else [int8.stand_down.set(True)])
        try:
            return forward(self, *args, **kwargs)
        finally:
            if not keep_int8:
                int8.stand_down.reset(tokens[1])
            scope.reset(tokens[0])

    TM.Trellis2.forward = trellis2_forward

    # ComfyUI registers its built-in node files under their bare module name
    # ("nodes_trellis2"); importing comfy_extras.nodes_trellis2 would patch an
    # unused second copy, so take the loaded module by file.
    import sys
    from . import attn_router_mps as router
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None) or ""
        encode = getattr(module, "_dinov3_encode", None)
        if not path.endswith("nodes_trellis2.py") or encode is None or getattr(encode, "_asfp8", False):
            continue

        def _dinov3_encode(*args, _encode=encode, **kwargs):
            token = router.stock_default.set(True)
            try:
                return _encode(*args, **kwargs)
            finally:
                router.stock_default.reset(token)

        _dinov3_encode._asfp8 = True
        module._dinov3_encode = _dinov3_encode
    from . import sdforcer_mps
    sdforcer_mps.install()
    _installed = True
    print(f"{TAG} Trellis 2 / Pixal3D on MPS: multi-view feature sampling fixed, exact query-cached "
          "self-attention, ComfyUI's INT8 W8A16 path kept. Stock bytes.")
