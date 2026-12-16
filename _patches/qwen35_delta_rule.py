"""Qwen3.5's chunked gated-delta rule on MPS: prompts, the ACE Music Flash DiT and its text towers.

A linear-attention layer that sees a whole sequence runs `torch_chunk_gated_delta_rule`: for every 64-token chunk it
solves a 64 x 64 triangular system in 63 Python steps, then it walks the chunks one after the other with about 15
small operations each. A one-minute song issues some 1,000 GPU commands per layer that way, 18 layers per step.

Here the two loops are one kernel each (`qwen35_delta_rule.metal`). The operations around them stay PyTorch's, only the
per-chunk ones are issued once for all chunks. The result has the same bytes:

- the middle-axis sum of the solve is PyTorch's `reduction_outer_small_dim`: eight accumulators in turn, added in order;
- the matrix products of these shapes add in index order with fused multiply-adds, whatever the batch (measured with
  three-term probes), so a kernel can carry the state through the chunks itself.

Both facts belong to this PyTorch and macOS: the first call compares a random sequence with the original and keeps the
original if a single bit differs. Sequences below four chunks take another summation path in PyTorch and stay there.

`ASFP8_DELTA_RULE=0` restores the original.
"""
import functools
import logging
import os
from pathlib import Path

import torch
import torch.nn.functional as F

TAG = '[AppleSilicon-Optimized/delta_rule]'
_library = None
_tested = {}
_installed = False
calls = 0


def library():
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())
    return _library


def _covers(query, value, g, beta, chunk_size, initial_state):
    return (os.environ.get('ASFP8_DELTA_RULE', '1') == '1' and query.device.type == 'mps' and not torch.is_grad_enabled()
            and chunk_size == 64 and initial_state is None and query.ndim == 4 and query.shape[0] == 1
            and query.shape[-1] == value.shape[-1] == 128 and query.shape[2] == value.shape[2]
            and g.dtype == torch.float32 and (query.shape[1] + 63) // 64 * query.shape[2] >= 64
            and query.shape[1] * query.shape[2] < 1 << 22)


def rule(query, key, value, g, beta, output_final_state=False):
    """`torch_chunk_gated_delta_rule` for one sequence, 128-wide heads and chunks of 64."""
    dtype, length = query.dtype, query.shape[1]
    query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    heads, device = query.shape[1], query.device
    pad = (64 - length % 64) % 64
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta, k_beta = value * beta.unsqueeze(-1), key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [x.reshape(1, heads, -1, 64, 128) for x in (query, key, k_beta, v_beta)]
    chunks = query.shape[2]
    g = g.reshape(1, heads, -1, 64).cumsum(dim=-1)
    ones = torch.ones(64, 64, dtype=torch.bool, device=device)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay).masked_fill(ones.triu(0), 0)
    solved = torch.empty_like(attn)
    lib = library()
    lib.solve(attn.contiguous(), solved, threads=heads * chunks * 64, group_size=64)
    attn = solved + torch.eye(64, dtype=attn.dtype, device=device)
    grow = g.exp().unsqueeze(-1)
    value = attn @ v_beta
    k_decay = attn @ (k_beta * grow)
    seen = (query @ key.transpose(-1, -2) * decay).masked_fill_(ones.triu(1), 0)
    last = g[..., -1:]
    d = key * (last - g).exp()[..., None]
    state = value.new_zeros((1, heads, 128, 128))
    out = torch.empty_like(value)
    lib.recurrence(k_decay.mT.contiguous(), (query * grow).mT.contiguous(), seen.mT.contiguous(), d, value, last.exp().contiguous(),
                   out, state, chunks, threads=(4 * 512, heads), group_size=(512, 1))
    out = out.reshape(1, heads, -1, 128)[:, :, :length].transpose(1, 2).contiguous().to(dtype)
    return out, state if output_final_state else None


def _selftest(original, heads, device):
    key = (heads, str(device))
    if key not in _tested:
        r = torch.Generator().manual_seed(5)

        def rand(*shape, scale=1.0):
            return (torch.randn(*shape, generator=r) * scale).to(torch.bfloat16).to(device)
        same = True
        for length in (64 * max(5, 64 // heads + 1) - 7, 1003):
            q, k, v = (rand(1, length, heads, 128) for _ in range(3))
            k[:, ::3] = k[:, :1]             # correlated keys: large corrections, so the solve and the state matter
            g = -(torch.rand(1, length, heads, generator=r) * .05).to(device)
            beta = rand(1, length, heads).sigmoid()
            want, got = original(q, k, v, g=g, beta=beta, output_final_state=True), rule(q, k, v, g, beta, True)
            same = same and torch.equal(want[0].view(torch.int16), got[0].view(torch.int16)) \
                and torch.equal(want[1].view(torch.int32), got[1].view(torch.int32))
        _tested[key] = same
        if not same:
            logging.warning('%s the kernels do not reproduce PyTorch here; keeping the original loops.', TAG)
    return _tested[key]


def _wrap(original):
    @functools.wraps(original)
    def chunked(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False):
        global calls
        if _covers(query, value, g, beta, chunk_size, initial_state) and _selftest(original, query.shape[2], query.device):
            calls += 1
            return rule(query, key, value, g, beta, output_final_state)
        return original(query, key, value, g=g, beta=beta, chunk_size=chunk_size, initial_state=initial_state,
                        output_final_state=output_final_state)
    chunked._asfp8 = True
    return chunked


def install():
    global _installed
    if _installed or not torch.backends.mps.is_available() or os.environ.get('PYTORCH_MPS_FAST_MATH', '0') != '0':
        return
    try:
        from comfy.text_encoders import qwen35
        original = qwen35.torch_chunk_gated_delta_rule
        net = qwen35.GatedDeltaNet
    except (ImportError, AttributeError):
        return
    replacement = _wrap(original)
    qwen35.torch_chunk_gated_delta_rule = replacement
    # newer cores take the rule as a default argument, bound when the method was defined
    defaults = net.forward.__defaults__ or ()
    if original in defaults:
        net.forward.__defaults__ = tuple(replacement if d is original else d for d in defaults)
    try:
        from comfy.ldm.ace import music_flash
        if getattr(music_flash, 'torch_chunk_gated_delta_rule', None) is original:
            music_flash.torch_chunk_gated_delta_rule = replacement
    except ImportError:
        pass
    _installed = True
