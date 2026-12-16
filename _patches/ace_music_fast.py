"""ACE Music v1 Flash on MPS: the language model that writes the plan, the score and the music tokens.

The model runs its 24 Qwen3.5 layers with the middle eight looped, so every token is 32 layer passes, and a song
needs 25 music tokens per second on top of the score. Two things cost the time on MPS:

1. "Generate Music" is an encode, not a `CLIP.generate`, so the prepared-weight scope of `textgen_cache` did not cover
   it and every token converted the whole INT8 checkpoint again (9 tokens/s). The encode now owns such a scope.

2. ComfyUI issues several hundred GPU operations per token. Once the prompt is processed, `step` below replaces them with a
   fixed list of 8 kernels per layer pass whose arguments are bound once per stage: RMS norm, projections read from the
   INT8 weights (textgen_direct), one kernel for the whole gated-delta core or the whole attention, SwiGLU, residuals.

Every kernel reproduces the original's bytes. The gated-delta core and the attention are first compared with the PyTorch
path on random data, and the first token of every stage runs through both paths; any difference keeps ComfyUI's own.

`ASFP8_ACE_FAST=0` disables everything here, `ASFP8_ACE_STEP=0` only the fused step.
"""
import functools
import logging
import os
from pathlib import Path

import torch

from . import textgen_block, textgen_cache, textgen_direct as direct

TAG = '[AppleSilicon-Optimized/ace_music]'
_library = None
_dead = False
_tested = {}
last_stats = {}


def _enabled(part=None):
    return (not _dead and os.environ.get('ASFP8_ACE_FAST', '1') == '1'
            and (part is None or os.environ.get('ASFP8_ACE_' + part, '1') == '1'))


def library():
    global _library
    if _library is None:
        _library = torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())
    return _library


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


# ---- the gated-delta core ------------------------------------------------------------------------

def delta_call(proj, conv_state, conv_w, ab, dt_bias, g_decay, state, norm_w, out, heads, scale, eps):
    from . import qwen35_decode
    conv, sigmoid, silu = qwen35_decode._luts(proj.device)
    return (library().delta_step,
            (proj, conv_state, conv_w, ab, dt_bias, g_decay, state, norm_w, conv, sigmoid, silu, out,
             float(scale), float(eps), 0.0, heads), dict(threads=heads * 128, group_size=128))


def delta_selftest(device, heads=16, steps=10):
    """Random decode steps through this kernel and through the PyTorch path qwen35_decode keeps as its reference."""
    key = ('delta', heads, str(device))
    if key in _tested:
        return _tested[key]
    from . import qwen35_decode as qd
    sm, channels, bf = 8, 3 * heads * 128, torch.bfloat16
    g = torch.Generator().manual_seed(11)

    def rand(*shape, dtype=bf, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(dtype).to(device)
    wa, wb = rand(heads, 64, scale=.1), rand(heads, 64, scale=.1)
    dt_bias, g_decay = rand(heads, dtype=torch.float32), -torch.rand(heads, generator=g).to(device)
    conv_w, norm_w = rand(channels, 4, scale=.5), rand(128)
    state = (torch.randn(1, heads, 128, 128, generator=g) * .05).to(device)
    conv = rand(1, channels, 3)
    mine, mine_conv = state.clone(), conv.clone()
    ctl = torch.zeros(2 + 3 * sm, dtype=torch.int32, device=device)
    tracker = ctl._as_tracker = {'host': torch.zeros((2, 2 + 3 * sm), dtype=torch.int32), 'parity': 0}
    side = dict(proj=torch.zeros(2, 1, sm, channels, dtype=bf, device=device), qkv=torch.zeros(2, 1, channels, sm, dtype=bf, device=device),
                gates=torch.zeros(2, 1, sm, heads, 2, device=device), sumsq=torch.zeros(2, 1, sm, heads, 2, device=device))
    same, parity = True, 0
    calls = qd._calls
    for i in range(steps):
        parity ^= 1
        host = torch.tensor([min(i, 1), parity] + list(range(sm)) + [-1] * sm + list(range(sm)), dtype=torch.int32)
        tracker['parity'] = parity
        tracker['host'][parity] = host
        ctl.copy_(host)
        proj, x, z = rand(1, 1, channels), rand(1, 1, 64), rand(1, 1, heads * 128)
        qd._conv(None, sm, proj, conv, conv_w, None, side['proj'], side['qkv'], ctl, kernel=False)
        want = qd._decode(None, sm, x, wa, wb, dt_bias, g_decay, state, heads * 128, heads, 128 ** -0.5, z, norm_w, 1e-6,
                          side['qkv'], side['gates'], side['sumsq'], ctl, kernel=False)
        if i:
            same = same and torch.equal(_bits(before), _bits(state))      # the reference commits a step later
        ab = torch.cat((torch.nn.functional.linear(x, wa), torch.nn.functional.linear(x, wb)), -1)
        got = torch.empty(heads * 128, dtype=bf, device=device)
        fn, args, kw = delta_call(torch.cat((proj, z), -1), mine_conv, conv_w, ab, dt_bias, g_decay, mine, norm_w, got,
                                  heads, 128 ** -0.5, 1e-6)
        fn(*args, **kw)
        before = mine.clone()
        same = same and torch.equal(_bits(got), _bits(want).reshape(-1))
    qd._calls = calls
    _tested[key] = same
    if not same:
        logging.warning('%s the gated-delta kernel does not reproduce the PyTorch path here; keeping ComfyUI\'s.', TAG)
    return same


# ---- the attention -------------------------------------------------------------------------------

def sum_plan(cap):
    """PyTorch's split of `sum(-1)` over [8, cap] (select_inner_reduction in ReduceOps.mm): segments, values each."""
    if cap < 2048:
        return 1, cap
    wanted = min(1024, (cap + 63) // 64)
    length = -(-cap // wanted)
    segments = -(-cap // length)
    return segments, -(-cap // segments)


def attention_calls(qkv, qw, kw, rope, pos, q, key, value, scores, lse, out, eps, cap, sigmoid, lanes=512):
    lib = library()
    segments, length = sum_plan(cap)
    return [
        (lib.attention_in, (qkv, qw, kw, rope, pos, q, key, value, float(eps), cap), dict(threads=12 * 64, group_size=64)),
        (lib.attention_scores, (q, key, scores, pos, cap), dict(threads=(cap, 2), group_size=(min(cap, 256), 1))),
        (lib.attention_lse, (scores, lse, pos, cap, segments, length), dict(threads=8 * 512, group_size=512)),
        (lib.attention_out, (scores, lse, value, qkv, sigmoid, out, pos, cap, lanes), dict(threads=(4 * 512, 8), group_size=(512, 1)))]


def attention_selftest(device, cap):
    """The kernels against the operations of GatedAttention's decode branch at this cache capacity.

    Half of the values cancel the other half, so the products are mostly rounding error, where any other order shows."""
    key = ('attention', cap, str(device))
    if key in _tested:
        return _tested[key]
    from comfy.text_encoders.qwen35 import apply_partial_rope
    from comfy_kitchen.flash_attention import _decode_gqa_torch
    from . import qwen35_decode
    g, bf = torch.Generator().manual_seed(cap), torch.bfloat16

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(bf).to(device)
    angle = torch.rand(1, 1, cap, 32, generator=g) * 6.28
    rope = torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), -1).reshape(1, 1, cap, 32, 2, 2).to(device)
    qw, kw = rand(256, scale=.1) + 1, rand(256, scale=.1) + 1
    k, v = rand(1, 2, cap, 256), rand(1, 2, cap, 256)
    v[:, :, 1::2] = -v[:, :, :cap // 2 * 2:2]
    k[:, :, 1::2] = k[:, :, :cap // 2 * 2:2]
    q, out, scores, lse = (torch.empty(n, device=device, dtype=t) for n, t in ((2048, bf), (2048, bf), (8 * cap, torch.float32), (8, torch.float32)))
    same = True
    for index in sorted({1, 37, cap // 3, cap // 2, cap - 1} & set(range(cap))):
        qkv = rand(1, 1, 5120)
        pos = torch.tensor([index], dtype=torch.int32, device=device)
        mk, mv = k.clone(), v.clone()
        for fn, args, kwargs in attention_calls(qkv, qw, kw, rope, pos, q, mk, mv, scores, lse, out, 1e-6, cap, qwen35_decode._luts(device)[1]):
            fn(*args, **kwargs)
        qg, xk, xv = qkv.split((4096, 512, 512), dim=-1)
        qg = qg.view(1, 1, 8, 512)
        xq = torch.nn.functional.rms_norm(qg[..., :256], (256,), qw, 1e-6).transpose(1, 2)
        xk = torch.nn.functional.rms_norm(xk.view(1, 1, 2, 256), (256,), kw, 1e-6).transpose(1, 2)
        xq, xk = apply_partial_rope(xq, xk, rope[:, :, index:index + 1], 64)
        k[:, :, index:index + 1] = xk
        v[:, :, index:index + 1] = xv.view(1, 1, 2, 256).transpose(1, 2)
        want = _decode_gqa_torch(xq, k, v, torch.tensor([index + 1], dtype=torch.int32, device=device), True)[0]
        want = want * qg[..., 256:].reshape(1, 1, 2048).sigmoid()
        same = same and all(torch.equal(_bits(a).reshape(-1), _bits(b).reshape(-1)) for a, b in ((mk, k), (mv, v), (out, want)))
    _tested[key] = same
    if not same:
        logging.warning('%s the attention kernels do not reproduce PyTorch here (capacity %d); keeping ComfyUI\'s.', TAG, cap)
    return same


# ---- one stage -----------------------------------------------------------------------------------

class Unsupported(Exception):
    pass


def _need(condition, what):
    if not condition:
        raise Unsupported(what)


def _bf16(t, device):
    _need(type(t) in (torch.Tensor, torch.nn.Parameter) and t.dtype == torch.bfloat16 and t.device == device
          and t.is_contiguous(), 'a tensor that is not plain BF16 on the GPU')
    return t.detach()


class Runner:
    """The bound kernel calls of one token, for one stage's caches."""

    def __init__(self, lm, layers, caches, rotary, device):
        state = (textgen_cache._scope.get() or {}).get('direct')
        _need(state is not None and state['live'], 'no prepared INT8 weights')
        _need(lm.config.hidden_size == 2048 and len(layers) == len(caches), 'an unknown layout')
        _need(len(layers) % 8 == 0 and len(layers) >= 24, 'an unknown loop')
        self.state, self.device = state, device
        new = functools.partial(torch.empty, device=device, dtype=torch.bfloat16)
        self.x, self.h, self.loop_in, self.out = new((1, 1, 2048)), new((1, 1, 2048)), new(2048), new((1, 1, 2048))
        self.write, self.wproj, self.norm = new(2048), new((1, 1, 2048)), torch.empty(1, device=device)
        self.wide, self.mid, self.core, self.ab = new((1, 1, 8192)), new((1, 1, 6144)), new((1, 1, 2048)), new((1, 1, 32))
        self.pos = torch.zeros(1, dtype=torch.int32, device=device)
        self.one = torch.ones(1, dtype=torch.int32, device=device)
        self.source, self.sink = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32, device=device)
        self.flush = os.environ.get('ASFP8_ACE_FLUSH', '1') == '1'
        self.rotary, self.keep, self.gates = rotary, [], {}
        self.glue, self.lib = direct.library(), library()
        self.table = _bf16(lm.embed_tokens.weight, device)
        self.initial = _bf16(lm.initial_state.weight, device)
        _need(self._plain_module(lm.embed_tokens) and self._plain_module(lm.initial_state), 'a patched embedding')
        self.calls = []
        loops = range(8, len(layers) - 8, 8)
        for visit, (layer, kv) in enumerate(zip(layers, caches)):
            if visit in loops:
                self.inject(lm, visit == 8)
            if layer.layer_type == 'linear_attention':
                self.linear(layer, kv)
            else:
                self.attention(layer, kv)
            self.feed_forward(layer)
        self.rms(lm.norm, self.x, self.out)

    @staticmethod
    def _plain_module(m):
        return not (getattr(m, 'weight_function', None) or getattr(m, 'weight_lowvram_function', None) is not None
                    or hasattr(m, '_v') or 'forward' in m.__dict__ or m._forward_hooks or m._forward_pre_hooks)

    def add(self, fn, args, **kw):
        self.calls.append((fn, args, kw))

    def part(self, module):
        d = direct.part(self.state, module)
        _need(d is not None, 'a projection the kernels cannot read')
        return d

    def rms(self, norm, x, y):
        w = _bf16(norm.scale(), self.device)
        self.keep.append(w)
        self.add(self.glue.rms_row, (x, w, y, float(norm.eps), 2048), threads=512, group_size=512)

    def gemv(self, d, x, y, residual=None):
        self.add(direct.library(d.kind).gemv, (*d.args, x, y, x if residual is None else residual, int(residual is not None), d.k, d.n),
                 **direct._groups(d.n))

    def gemv3(self, a, b, c, y):
        _need(a.kind == b.kind == c.kind, 'mixed projection formats')
        total = a.n + b.n + (c.n if c is not b else 0)
        self.add(direct.library(a.kind).gemv3, (*a.args, *b.args, *c.args, self.h, y, a.n, b.n, a.k, total), **direct._groups(total))

    def inject(self, lm, first):
        if first:
            d = direct.plain(_bf16(lm.projection.weight, self.device))
            _need(d is not None and direct.unmodified(lm.projection), 'a patched projection')
            self.gemv(d, self.x, self.wproj)
        self.add(self.lib.inject, (self.x, self.wproj, _bf16(lm.scale, self.device), self.loop_in, _bf16(lm.decay, self.device),
                                   self.write, self.norm, int(first)), threads=256, group_size=256)

    def feed_forward(self, layer):
        from .textgen_block import _silu_table
        mlp = layer.mlp
        _need(not mlp.merged_mlp and mlp.activation is torch.nn.functional.silu, 'another activation')
        g, u, d = (self.part(m) for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        _need(g.kind == u.kind and g.n == u.n == 6144, 'mixed projection formats')
        self.rms(layer.post_attention_layernorm, self.x, self.h)
        self.add(direct.library(g.kind).swiglu, (*g.args, *u.args, self.h, self.mid, _silu_table(self.device), g.k, g.n), **direct._groups(g.n))
        self.gemv(d, self.mid, self.x, self.x)

    def linear(self, layer, kv):
        net = layer.linear_attn
        _need(net.num_key_heads == net.num_value_heads == 16 and net.key_head_dim == net.value_head_dim == 128
              and net.conv1d.bias is None and delta_selftest(self.device), 'an unknown gated-delta layout')
        qkv, z, o = (self.part(m) for m in (net.in_proj_qkv, net.in_proj_z, net.out_proj))
        ab = self.gates.get(id(net))
        if ab is None:
            _need(all(direct.unmodified(m) for m in (net.in_proj_a, net.in_proj_b)), 'patched gates')
            ab = self.gates[id(net)] = direct.plain(torch.cat([_bf16(m.weight, self.device) for m in (net.in_proj_a, net.in_proj_b)]))
        conv_state, state = kv.storage['key'].weight, kv.storage['value'].weight
        conv_w = _bf16(net.conv1d.weight, self.device)
        _need(tuple(conv_state.shape) == (1, 6144, 3) and tuple(state.shape) == (1, 16, 128, 128) and conv_w.numel() == 6144 * 4
              and conv_state.dtype == torch.bfloat16 and state.dtype == torch.float32 and kv.g_decay is not None, 'an unknown cache')
        self.rms(layer.input_layernorm, self.x, self.h)
        self.gemv3(qkv, z, z, self.wide)
        self.gemv(ab, self.h, self.ab)
        fn, args, kw = delta_call(self.wide, conv_state.detach(), conv_w, self.ab, kv.dt_bias, kv.g_decay, state.detach(),
                                  _bf16(kv.norm_weight, self.device), self.core, 16, net.key_head_dim ** -0.5, net.norm.eps)
        self.add(fn, args, **kw)
        self.gemv(o, self.core, self.x, self.x)

    def attention(self, layer, kv):
        from . import qwen35_decode
        from comfy.text_encoders.llama import FixedKVCache
        import comfy.model_management as mm
        net = layer.self_attn
        key, value = kv.storage['key'].weight.detach(), kv.storage['value'].weight.detach()
        cap = key.shape[2]
        _need(type(kv) is FixedKVCache and net.comfy_attention.method is None and not mm.comfy_kitchen_attention_enabled(),
              'a selected attention backend')
        _need((net.num_heads, net.num_kv_heads, net.head_dim, net.rotary_dim) == (8, 2, 256, 64) and tuple(key.shape) == (1, 2, cap, 256)
              and key.dtype == value.dtype == torch.bfloat16 and self.rotary.numel() >= cap * 128 and self.rotary.dtype == torch.float32
              and self.rotary.is_contiguous() and cap <= 65536 and net.q_norm.eps == net.k_norm.eps, 'an unknown attention layout')
        _need(attention_selftest(self.device, cap), 'the attention kernels differ here')
        q, k, v, o = (self.part(m) for m in (net.q_proj, net.k_proj, net.v_proj, net.o_proj))
        if not hasattr(self, 'scores'):
            self.q = torch.empty(2048, device=self.device, dtype=torch.bfloat16)
            self.scores, self.lse = torch.empty(8 * cap, device=self.device), torch.empty(8, device=self.device)
        qw, kw = (_bf16(n.scale(), self.device) for n in (net.q_norm, net.k_norm))
        self.keep += [qw, kw]
        self.rms(layer.input_layernorm, self.x, self.h)
        self.gemv3(q, k, v, self.wide)
        for fn, args, kwargs in attention_calls(self.wide, qw, kw, self.rotary, self.pos, self.q, key, value, self.scores, self.lse,
                                                self.core, net.q_norm.eps, cap, qwen35_decode._luts(self.device)[1]):
            self.add(fn, args, **kwargs)
        self.gemv(o, self.core, self.x, self.x)

    def step(self, tokens, start):
        if start != getattr(self, 'next', None):
            self.pos.fill_(start)
        else:
            self.pos.add_(self.one)
        self.next = start + 1
        self.lib.rows(self.table, tokens, self.initial, self.pos, self.x, self.loop_in, 2048, threads=2048, group_size=512)
        for fn, args, kw in self.calls:
            fn(*args, **kw)
        if self.flush:      # a copy from host memory submits the commands: the GPU starts on this token now
            self.sink.copy_(self.source, non_blocking=True)
        return self.out


def _tensors(caches):
    return [m.weight for kv in caches for m in kv.storage.values()]


def _step(original, lm, tokens, layers, caches, rotary, buffers):
    start = caches[0].index
    first = caches[0]
    runner = first.__dict__.get('_asfp8_runner')
    if (runner is False or not _enabled('STEP') or tokens.shape[1] != 1 or start == 0 or torch.is_grad_enabled()
            or tokens.device.type != 'mps' or buffers[0].dtype != torch.bfloat16):
        return original(lm, tokens, layers, caches, rotary, buffers)
    if runner is None:
        return _begin(original, lm, tokens, layers, caches, rotary, buffers, start)
    out = runner.step(tokens, start)
    for kv in caches:
        kv.index += 1
    last_stats['steps'] = last_stats.get('steps', 0) + 1
    return out


def _begin(original, lm, tokens, layers, caches, rotary, buffers, start):
    """The first token of a stage: run ComfyUI's step and the kernels from one snapshot of the caches and compare."""
    saved = [t.detach().clone() for t in _tensors(caches)]
    want = original(lm, tokens, layers, caches, rotary, buffers).clone()
    after = [t.detach().clone() for t in _tensors(caches)]
    caches[0].__dict__['_asfp8_runner'] = False
    started = False
    try:
        _need(_tested.get('step', True), 'an earlier mismatch')
        runner = Runner(lm, layers, caches, rotary, tokens.device)
        started = True
        _restore(caches, saved)
        if torch.equal(_bits(runner.step(tokens, start)), _bits(want)):
            caches[0].__dict__['_asfp8_runner'] = runner
            return want
        _tested['step'] = False
        logging.warning('%s the fused step did not match ComfyUI\'s; keeping the original.', TAG)
    except Unsupported as exc:
        logging.info('%s fused step not used: %s.', TAG, exc)
    except Exception as exc:
        _tested['step'] = False
        logging.warning('%s fused step failed (%r); keeping ComfyUI\'s.', TAG, exc)
    if started:
        _restore(caches, after)
    return want


def _restore(caches, values):
    with torch.no_grad():
        for t, v in zip(_tensors(caches), values):
            t.copy_(v)


# ---- audio decoder ---------------------------------------------------------------------------------

_snake_tables = {}


def _snake_table(device):
    """sin(p)^2 for every FP16 bit pattern, by the two in-place torch calls of the original."""
    key = str(device)
    if key not in _snake_tables:
        every = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
        bits = torch.cat((every[32768:], every[:32768])).view(torch.float16).to(device)
        _snake_tables[key] = bits.clone().sin_().square_()
    return _snake_tables[key]


def _snake(original, module, x):
    """One pass instead of five over tensors of up to 134 million values."""
    width = module.alpha.numel()
    if (not _enabled('SNAKE') or type(x) is not torch.Tensor or x.device.type != 'mps' or x.dtype != torch.float16
            or torch.is_grad_enabled() or not 0 < x.numel() < 1 << 31):
        return original(module, x)
    if x.ndim == 4 and x.shape[0] == 1 and x.is_contiguous(memory_format=torch.channels_last) and x.shape[3] == width and module.shape[-1] == -1:
        inner = x.shape[1]
    elif x.is_contiguous() and (x.ndim == 4 and module.shape[-1] == -1 and x.shape[3] == width):
        inner = 1
    elif x.is_contiguous() and x.ndim == 3 and module.shape == (1, -1, 1) and x.shape[1] == width:
        inner = x.shape[2]
    else:
        return original(module, x)
    import comfy.ops as ops
    y = torch.empty_like(x)
    library().snake(x, ops.cast_to_input(module.alpha, x, copy=False).contiguous(), ops.cast_to_input(module.inverse_beta, x, copy=False).contiguous(),
                    _snake_table(x.device), y, inner, width, threads=x.numel(), group_size=256)
    return y


# ---- scope ---------------------------------------------------------------------------------------

def _encode(original, model, tokens, *args, **kwargs):
    """Give the encode what `CLIP.generate` gets from textgen_cache: prepared weights, kept until it ends."""
    import comfy.model_management as mm
    if (not _enabled() or not textgen_cache.available() or torch.device(model.execution_device).type != 'mps'
            or not model.lm.embed_tokens.weight.is_mps):
        return original(model, tokens, *args, **kwargs)
    patcher = next((m.model for m in mm.current_loaded_models if m.model is not None and m.model.model is model), None)
    attach = (lambda state: direct.attach(model)) if direct.enabled() else (lambda state: None)
    with textgen_cache.session(model, patcher, attach):
        return original(model, tokens, *args, **kwargs)


_installed = False


def install():
    global _installed
    if _installed or not torch.backends.mps.is_available() or os.environ.get('ASFP8_ACE_FAST', '1') != '1':
        return
    try:
        from comfy.text_encoders import ace_music_flash as ace
    except ImportError:
        return
    encode, step = ace.AceMusicFlashTextEncoder.encode_token_weights, ace.FlashLM.step

    @functools.wraps(encode)
    def encode_token_weights(self, tokens, *args, **kwargs):
        return _encode(encode, self, tokens, *args, **kwargs)

    @functools.wraps(step)
    def fused(self, tokens, layers, caches, rotary, buffers):
        return _step(step, self, tokens, layers, caches, rotary, buffers)
    try:
        from comfy.ldm.ace.music_flash_decoder import FoldedSnake
        forward = FoldedSnake.forward
        FoldedSnake.forward = functools.wraps(forward)(lambda self, x: _snake(forward, self, x))
    except (ImportError, AttributeError):
        pass
    ace.AceMusicFlashTextEncoder.encode_token_weights = encode_token_weights
    ace.FlashLM.step = fused
    _installed = True
    logging.info('%s language model fast path enabled.', TAG)
