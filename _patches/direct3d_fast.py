"""Direct3D-V3 on MPS (ComfyUI v0.48+).

Sampler (inside Direct3DV3._forward):
- The INT8 route stands down: ComfyUI's W8A16 path gives stock's bytes and is
  faster here than the pack's W8A8 kernel (76 against 93 s for the 1536 stage;
  ASFP8_DIRECT3D_INT8=1 keeps W8A8).
- Split-window self-attention (8 heads x 96, FP16 in v1.0 and BF16 in v1.1, windows of 4,096 to 32,768
  tokens) and cross-attention (16 heads x 96, up to 65,536 queries against the
  image tokens) take the exact query-cached PyTorch MPP kernel, byte-identical
  to PyTorch's own attention (ASFP8_DIRECT3D_ATTN=0 keeps native SDPA).
- The rows move between token order and window order in one Metal copy each
  way (ASFP8_DIRECT3D_WINDOWS=0 keeps the index operations).
- RoPE on q and k is one Metal pass with Kitchen's eager arithmetic
  (ASFP8_DIRECT3D_ROPE=0 keeps the eager chain).

Conditioning: the fp32 DINOv3 encode (1,029 / 4,101 / 9,221 tokens for the three
stages) takes ComfyUI's PyTorch attention at every length. The router's legacy
routes for long fp32 sequences changed its bytes from 4,096 tokens and were not
faster (ASFP8_DIRECT3D_DINO=0 keeps the router).

Staging: the SDF of every stage's voxelization is a closest-point search over
the mesh; `mesh_bake_mps` gives the Direct3D-V3 nodes its exact Metal traversal.

Kill switch: ASFP8_DIRECT3D_FAST=0.
"""
from contextvars import ContextVar
import functools
import os
from pathlib import Path

import torch

# True while Direct3DV3._forward runs; read by torch_mpp_qcache._direct3d.
scope = ContextVar("asfp8_direct3d", default=False)

TAG = "[AppleSilicon-Optimized/direct3d]"
_installed = False
_libraries = {}
_dead = False
_rope_calls = 0


def _lib(dtype=torch.float16):
    global _dead
    if dtype not in _libraries and not _dead:
        try:
            real = "half" if dtype == torch.float16 else "bfloat"
            _libraries[dtype] = torch.mps.compile_shader(f"#define REAL {real}\n" + Path(__file__).with_suffix(".metal").read_text())
        except Exception as exc:
            _dead = True
            print(f"{TAG} keeping the eager RoPE ({exc!r}).")
    return _libraries.get(dtype)


def rope(xq, xk, freqs_cis):
    """Kitchen's apply_rope for the model's layout as one Metal pass: (q, k), or None to keep the eager chain."""
    global _rope_calls
    if (_dead or os.environ.get("ASFP8_DIRECT3D_ROPE", "1") != "1"
            or os.environ.get("PYTORCH_MPS_FAST_MATH", "0") != "0"
            or any(type(t) is not torch.Tensor or not t.is_mps for t in (xq, xk, freqs_cis))
            or xq.dtype not in (torch.float16, torch.bfloat16) or xk.dtype != xq.dtype or freqs_cis.dtype != torch.float32
            or xq.ndim != 4 or xq.shape != xk.shape or xq.shape[-1] % 2 or xq.numel() == 0
            or not xq.is_contiguous() or not xk.is_contiguous() or not freqs_cis.is_contiguous()
            or freqs_cis.shape != (1, xq.shape[1], 1, xq.shape[3] // 2, 2, 2)
            or xq.numel() // 2 >= 2 ** 32 or torch.is_grad_enabled() or _lib(xq.dtype) is None):
        return None
    batch, tokens, heads, dim = xq.shape
    out_q, out_k = torch.empty_like(xq), torch.empty_like(xk)
    _lib(xq.dtype).rope_pairs(xq, xk, freqs_cis, out_q, out_k, heads, dim // 2, tokens,
                        threads=(xq.numel() // 2, 2), group_size=(256, 1))
    _rope_calls += 1
    return out_q, out_k


def _rows(t, reference=None):
    """A [B, N, heads, dim] slice of some heads of one contiguous [B, N, all heads, dim] tensor that 8-byte loads can read."""
    return (type(t) is torch.Tensor and t.is_mps and t.ndim == 4 and t.element_size() == 2 and t.shape[3] % 4 == 0
            and t.stride(3) == 1 and t.stride(2) == t.shape[3] and t.stride(1) % 4 == 0 and t.storage_offset() % 4 == 0
            and (t.shape[0] == 1 or t.stride(0) == t.shape[1] * t.stride(1)) and t.numel() > 0
            and (reference is None or t.shape == reference.shape and t.stride() == reference.stride() and t.dtype == reference.dtype))


def window_attention(original, module, q, k, v, partition, out, **kwargs):
    """ComfyUI's window attention with its row gather and scatter as one Metal pass each. `order` is a permutation."""
    order, lengths = partition
    if (_dead or os.environ.get("ASFP8_DIRECT3D_WINDOWS", "1") != "1" or torch.is_grad_enabled() or not _rows(q)
            or not all(_rows(t, q) for t in (k, v)) or not _rows(out, q) or order.dtype != torch.int64 or not order.is_contiguous()
            or order.numel() != q.shape[1] or sum(lengths) != q.shape[1] or _lib(torch.float16) is None):
        return original(q, k, v, partition, out, **kwargs)
    batch, tokens, heads, dim = q.shape
    lib, row = _lib(torch.float16), q.stride(1) // 4
    qo, ko, vo = (torch.empty((batch, tokens, heads, dim), device=q.device, dtype=q.dtype) for _ in range(3))
    lib.gather(q, k, v, order, qo, ko, vo, heads * dim // 4, row, tokens, threads=(heads * dim // 4, tokens, batch), group_size=(64, 4, 1))
    start = 0
    for length in lengths:
        qw, kw, vw = (module.AttentionTensorContainer(t[:, start:start + length].transpose(1, 2)) for t in (qo, ko, vo))
        r = module.optimized_attention(qw, kw, vw, heads, skip_reshape=True, skip_output_reshape=True, **kwargs)
        lib.scatter(r.contiguous(), order[start:start + length], out, dim // 4, heads, length, row, tokens,
                    threads=(heads * dim // 4, length, batch), group_size=(64, 4, 1))
        start += length
    return out


def install():
    global _installed
    if _installed or os.environ.get("ASFP8_DIRECT3D_FAST", "1") != "1":
        return
    if not torch.backends.mps.is_available():
        return
    try:
        import comfy.ldm.direct3d_v3.model as DM
    except ImportError:
        return
    forward = getattr(getattr(DM, "Direct3DV3", None), "_forward", None)
    if forward is None or getattr(forward, "_asfp8", False):
        return

    from . import int8_linear_kernel_mps as int8
    keep_int8 = os.environ.get("ASFP8_DIRECT3D_INT8") == "1"

    @functools.wraps(forward)
    def direct3d_forward(self, *args, **kwargs):
        tokens = [scope.set(True)] + ([] if keep_int8 else [int8.stand_down.set(True)])
        try:
            return forward(self, *args, **kwargs)
        finally:
            if not keep_int8:
                int8.stand_down.reset(tokens[1])
            scope.reset(tokens[0])

    direct3d_forward._asfp8 = True
    DM.Direct3DV3._forward = direct3d_forward

    windows = getattr(DM, "window_attention", None)
    if windows is not None and not getattr(windows, "_asfp8", False):
        fast = functools.wraps(windows)(lambda *args, **kwargs: window_attention(windows, DM, *args, **kwargs))
        fast._asfp8 = True
        DM.window_attention = fast

    eager_rope = getattr(DM, "apply_rope", None)
    if eager_rope is not None and not getattr(eager_rope, "_asfp8", False):
        @functools.wraps(eager_rope)
        def apply_rope(xq, xk, freqs_cis):
            global _dead
            out = None
            if not _dead:
                try:
                    out = rope(xq, xk, freqs_cis)
                except Exception as exc:
                    _dead = True
                    print(f"{TAG} Metal RoPE failed, keeping the eager chain ({exc!r}).")
            return out if out is not None else eager_rope(xq, xk, freqs_cis)

        apply_rope._asfp8 = True
        DM.apply_rope = apply_rope

    # ComfyUI registers its built-in node files under their bare module name, so take the loaded module by file.
    if os.environ.get("ASFP8_DIRECT3D_DINO", "1") == "1":
        import sys
        from . import attn_router_mps as router
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None) or ""
            encode = getattr(module, "_encode_views", None)
            if not path.endswith("nodes_direct3d_v3.py") or encode is None or getattr(encode, "_asfp8", False):
                continue

            def _encode_views(*args, _encode=encode, **kwargs):
                token = router.pytorch_default.set(True)
                try:
                    return _encode(*args, **kwargs)
                finally:
                    router.pytorch_default.reset(token)

            _encode_views._asfp8 = True
            module._encode_views = _encode_views
    _installed = True
    print(f"{TAG} Direct3D-V3 on MPS: exact query-cached window and cross attention, one-pass RoPE, PyTorch attention for the image encoder, "
          "ComfyUI's INT8 W8A16 path kept. Stock bytes.")
