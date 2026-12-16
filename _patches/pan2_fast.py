"""PAN2 (FastPan2) on MPS: exact glue around its INT8 projections.

- q/k RMSNorm + 3D RoPE: one Metal pass over (1, N, 32, 128) BF16 with the FP32 rotation table, the kernel
  Qwen-Image 2.1 already uses (``qwen21_fast.metal``: PyTorch's RMSNorm reduction, a materialised BF16 norm, then
  Kitchen's eager rotation arithmetic). Same bytes as ``comfy_kitchen.rms_rope``.

The feed-forward's second layer takes the INT8 kernel through ``int8_linear_kernel_mps`` (``gelu_tanh`` input
activation) and the sparse attention of the ``Model Sparse Attention`` node through ``pan2_vsa2``.
``ASFP8_PAN2_FAST=0`` restores ComfyUI's functions; ``ASFP8_PAN2_ROPE=0`` only the eager norm and RoPE.
"""
import os

import torch

from . import qwen21_fast, torch_mpp_qcache

TAG = "[AppleSilicon-Optimized/pan2]"
_installed = False
_model = _ops = None
_original_rms_rope = None
calls = {"rms_rope": 0, "rms_rope_eager": 0}


def _plain(t, dtype):
    return (type(t) in (torch.Tensor, torch.nn.Parameter) and t.device.type == "mps" and t.dtype == dtype
            and t.is_contiguous())


def rope_supported(q, k, pe, heads=32):
    """Layout the kernel reads: batch 1, (N, 32, 128) BF16 q/k and an FP32 (1, N, 1, 64, 2, 2) table."""
    return (os.environ.get("ASFP8_PAN2_ROPE", "1") == "1" and not torch.is_grad_enabled()
            and _plain(q, torch.bfloat16) and _plain(k, torch.bfloat16) and q.shape == k.shape and q.ndim == 4
            and q.shape[0] == 1 and tuple(q.shape[2:]) == (heads, 128) and heads == 32
            and _plain(pe, torch.float32) and tuple(pe.shape) == (1, q.shape[1], 1, 64, 2, 2)
            and 0 < q.numel() < 2**31)


def rms_rope(q, k, q_norm, k_norm, pe):
    """``comfy.ldm.pan2.model.rms_rope`` with the fused kernel where the layout allows it."""
    if (_model.comfy.model_management.in_training or q_norm.eps != k_norm.eps or not rope_supported(q, k, pe)
            or qwen21_fast._lib() is None):
        calls["rms_rope_eager"] += 1
        return _original_rms_rope(q, k, q_norm, k_norm, pe)
    q_scale, _, q_stream = _ops.cast_bias_weight(q_norm, q, offloadable=True)
    k_scale, _, k_stream = _ops.cast_bias_weight(k_norm, k, offloadable=True)
    try:
        if _plain(q_scale, torch.bfloat16) and _plain(k_scale, torch.bfloat16) and q_scale.numel() == k_scale.numel() == 128:
            oq, ok = torch.empty_like(q), torch.empty_like(k)
            qwen21_fast._lib().rms_rope(q, k, q_scale, k_scale, pe, oq, ok, 32, float(q_norm.eps),
                                       threads=(q.shape[1] * 32, 32, 2), group_size=(32, 1, 1))
            calls["rms_rope"] += 1
        else:
            oq, ok = _model.comfy.quant_ops.ck.rms_rope(q, k, pe, q_scale, k_scale, q_norm.eps)
            calls["rms_rope_eager"] += 1
    finally:
        _ops.uncast_bias_weight(q_norm, q_scale, None, q_stream)
        _ops.uncast_bias_weight(k_norm, k_scale, None, k_stream)
    return oq, ok


def install():
    global _installed, _model, _ops, _original_rms_rope
    if (_installed or os.environ.get("ASFP8_PAN2_FAST", "1") != "1"
            or not torch.backends.mps.is_available() or not torch_mpp_qcache._torch_build_supported()):
        return
    try:
        import comfy.ops as ops
        import comfy.ldm.pan2.model as model
    except ImportError:
        return
    if not all(hasattr(model, name) for name in ("rms_rope", "JointAttention")) or not hasattr(ops, "cast_bias_weight"):
        return
    _model, _ops = model, ops
    _original_rms_rope = model.rms_rope
    model.rms_rope = rms_rope
    _installed = True
    print(f"{TAG} FastPan2: exact one-pass q/k RMSNorm + RoPE. Same bytes as ComfyUI's eager chain.")
