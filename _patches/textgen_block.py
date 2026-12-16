"""One-token step of a Qwen3-style decoder layer in nine GPU dispatches (see textgen_direct.py).

ComfyUI issues about 33 per layer, and copies the whole key/value cache four times over
for grouped-query attention. `layer` below issues:

  RMS norm | q, k, v products | q/k norm + RoPE + cache write | Q x K and scale | softmax and P x V |
  output product + residual | RMS norm | gate, up and SiLU | down product + residual

with the bytes of each original operation. The first eligible step of every layer shape
runs both paths and compares hidden state and cache; a mismatch keeps ComfyUI's layer.
"""
import functools
import logging
import os

import torch

from . import textgen_direct as direct

_verified = {}
_attention = {}
_silu = {}


def enabled():
    return os.environ.get('ASFP8_TEXTGEN_DIRECT_BLOCK', '1') == '1'


def _silu_table(device):
    key = str(device)
    if key not in _silu:
        every = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
        bits = torch.cat((every[32768:], every[:32768])).view(torch.bfloat16).to(device)
        _silu[key] = torch.nn.functional.silu(bits)
    return _silu[key]


def _eligible_layer(layer, llama):
    attention, mlp = layer.self_attn, layer.mlp
    norms = (layer.input_layernorm, layer.post_attention_layernorm, attention.q_norm, attention.k_norm)
    if (attention.merged_qkv or mlp.merged_mlp or attention.head_dim != 128
            or mlp.activation is not torch.nn.functional.silu
            or attention.num_heads % attention.num_kv_heads
            or any(type(n) is not llama.RMSNorm or n.add or 'forward' in n.__dict__
                   or n._forward_hooks or n._forward_pre_hooks for n in norms)
            or any('forward' in m.__dict__ or m._forward_hooks or m._forward_pre_hooks
                   for m in (layer, attention, mlp))):
        return False
    # A BF16 or FP8 layer has no weight test of its own: the one of the INT8 kernel covers the shared product.
    return all(direct.candidate(m) is not None or direct.unmodified(m)
               and direct.selftest((256, False), torch.device('mps'))[0] for m in _linears(layer))


def _linears(layer):
    a, m = layer.self_attn, layer.mlp
    return a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj


def attach(state, model):
    if not enabled():
        return
    try:
        from comfy.text_encoders import llama
    except ImportError:
        return
    try:
        from comfy.text_encoders import qwen35
    except ImportError:
        qwen35 = None
    for module in model.modules():
        if type(module) is llama.TransformerBlock and _eligible_layer(module, llama):
            _wrap(state, module, llama)
        elif qwen35 is not None and type(module) is qwen35.Qwen35TransformerBlock and _eligible_qwen35(module, llama):
            _wrap_qwen35(state, module)


def _rope_matrix(state, freqs_cis, llama, device):
    if state['rope'][0] is not freqs_cis:
        matrix = llama.rope_matrix(freqs_cis)
        if (matrix.numel() != 256 or tuple(matrix.shape[-3:]) != (64, 2, 2) or matrix.dtype != torch.float32
                or matrix.device != device):
            return None
        state['rope'] = (freqs_cis, matrix.contiguous())
    return state['rope'][1]


def _weight(norm, x):
    w = norm.weight
    return w if type(w) in (torch.Tensor, torch.nn.Parameter) and w.dtype == x.dtype and w.device == x.device \
        and w.is_contiguous() else None


def rms(x, weight, eps):
    d = x.shape[-1]
    y = torch.empty_like(x)
    threads = 1024 if d > 4096 else ((d + 3) // 4 + 31) // 32 * 32
    direct.library().rms_row(x, weight, y, float(eps), d, threads=threads, group_size=threads)
    return y


def softmax_chunks(rows, length):
    """PyTorch's split of one long softmax row (SoftMax.mm)."""
    return max(1, min(512 // rows, (length + 2047) // 2048))


def attention_reproduced(device):
    """Whether this machine's PyTorch adds in the order of `query_keys` and `softmax_values`.

    Both products get inputs that cancel, so what is compared is their rounding error."""
    key = str(device)
    if key not in _attention:
        from comfy.ldm.modules import attention as am
        generator = torch.Generator().manual_seed(7)
        same = True
        for length in (40, 100, 200, 1400, 3000):
            half = length // 2
            q = torch.randn((32, 128), generator=generator)
            k = torch.randn((1, 8, length, 128), generator=generator)
            v = torch.randn((1, 8, length, 128), generator=generator)
            q[:, 64:], k[..., 64:] = q[:, :64], -k[..., :64]
            k[:, :, half:], v[:, :, half:] = k[:, :, :half], -v[:, :, :half]
            q, k, v = (t.to(torch.bfloat16).to(device) for t in (q, k, v))
            want = am.attention_basic(q.view(1, 32, 1, 128), k, v, 32, mask=None, skip_reshape=True, enable_gqa=True)
            same = same and torch.equal(_attention_kernels(q, k[0], v[0], length, 4).view(torch.int16), want.view(torch.int16))
        _attention[key] = same
        if not same:
            logging.info('%s attention kernels differ from this PyTorch or GPU; using ComfyUI\'s attention.', direct.TAG)
    return _attention[key]


def attention_output(q, key, value, length, groups):
    """ComfyUI's attention_basic for one query row: q [HQ, 128], cache [HK, capacity, 128] -> [1, 1, HQ * 128]."""
    hq = key.shape[0] * groups
    # PyTorch's P x V order depends on the number of heads: only 32 is reproduced
    if hq != 32 or groups > 4 or not attention_reproduced(q.device):
        from comfy.ldm.modules import attention as am
        return am.attention_basic(q.view(1, hq, 1, 128), key[None, :, :length], value[None, :, :length], hq,
                                  mask=None, skip_reshape=True, **({'enable_gqa': True} if groups > 1 else {}))
    return _attention_kernels(q, key, value, length, groups)


def _attention_kernels(q, key, value, length, groups):
    hk, capacity = key.shape[0], key.shape[1]
    hq = hk * groups
    sim = torch.empty((hq, length), device=q.device, dtype=torch.bfloat16)
    direct.library().query_keys(q, key, sim, length, capacity, groups, 128 ** -0.5, threads=(length, hk),
                                group_size=(min(length, 256), 1))
    y = torch.empty((1, 1, hq * 128), device=q.device, dtype=torch.bfloat16)
    direct.library().softmax_values(sim, value, y, length, capacity, groups, softmax_chunks(hq, length),
                                    threads=hq * 256, group_size=256)
    return y


def step(layer, parts, x, matrix, key, value, index, weights):
    """One layer, one token. key/value: [1, HK, capacity, 128], written at `index`."""
    a = layer.self_attn
    dq, dk, dv, do, dg, du, dd = parts
    hq, hk, capacity = a.num_heads, a.num_kv_heads, key.shape[2]
    n1, n2, nq, nk = weights
    device = x.device
    h = rms(x, n1, layer.input_layernorm.eps)
    total = dq.n + dk.n + dv.n
    qkv = torch.empty(total, device=device, dtype=torch.bfloat16)
    direct.library(dq.kind).gemv3(*dq.args, *dk.args, *dv.args, h, qkv, dq.n, dk.n, dq.k, total, **direct._groups(total))
    q = torch.empty((hq, 128), device=device, dtype=torch.bfloat16)
    direct.library().rope_write(qkv, nq, nk, matrix, q, key, value, float(a.q_norm.eps), hq, hk, capacity, index,
                                threads=(hq + 2 * hk) * 32, group_size=32)
    out = attention_output(q, key[0], value[0], index + 1, hq // hk)
    x = direct.gemv(do, out, residual=x)
    return feed_forward(dg, du, dd, n2, layer.post_attention_layernorm.eps, x)


def feed_forward(dg, du, dd, weight, eps, x, out=None):
    """x + down(silu(gate(norm(x))) * up(norm(x)))"""
    h = rms(x, weight, eps)
    mid = torch.empty((1, 1, dg.n), device=x.device, dtype=torch.bfloat16)
    direct.library(dg.kind).swiglu(*dg.args, *du.args, h, mid, _silu_table(x.device), dg.k, dg.n, **direct._groups(dg.n))
    return direct.gemv(dd, mid, residual=x, out=out)


def _ready(state, layer, x, attention_mask, freqs_cis, optimized_attention, past, llama):
    """Everything one fused step needs, or None for ComfyUI's own layer."""
    from comfy.ldm.modules import attention as am
    a = layer.self_attn
    if (not state['live'] or attention_mask is not None or x.ndim != 3 or x.shape[:2] != (1, 1)
            or not direct._rows(x) == 1 or optimized_attention is not am.attention_basic
            or type(past) is not tuple or len(past) != 3 or type(freqs_cis) is not tuple):
        return None
    key, value, index = past
    if (key.dtype != x.dtype or value.dtype != x.dtype or not key.is_contiguous() or not value.is_contiguous()
            or tuple(key.shape[:2]) != (1, a.num_kv_heads) or key.shape != value.shape or key.shape[3] != 128
            or index < 1 or key.shape[2] < index + 1 or a.q_norm.eps != a.k_norm.eps):
        return None
    parts = [direct.part(state, m) for m in _linears(layer)]
    if any(p is None for p in parts) or len({p.kind for p in parts[:3]}) != 1 or parts[4].kind != parts[5].kind \
            or parts[4].n != parts[5].n or parts[4].k != parts[5].k:
        return None
    weights = [_weight(n, x) for n in (layer.input_layernorm, layer.post_attention_layernorm, a.q_norm, a.k_norm)]
    matrix = _rope_matrix(state, freqs_cis, llama, x.device)
    if any(w is None for w in weights) or matrix is None:
        return None
    return parts, matrix, weights


def _wrap(state, layer, llama):
    import comfy.ops as ops
    original = layer.forward
    shape = (layer.self_attn.hidden_size, layer.self_attn.num_heads, layer.self_attn.num_kv_heads,
             layer.mlp.gate_proj.out_features)

    @functools.wraps(original)
    def forward(x, attention_mask=None, freqs_cis=None, optimized_attention=None, past_key_value=None):
        def native():
            return original(x=x, attention_mask=attention_mask, freqs_cis=freqs_cis,
                            optimized_attention=optimized_attention, past_key_value=past_key_value)
        if _verified.get(shape) is False:
            return native()
        ready = _ready(state, layer, x, attention_mask, freqs_cis, optimized_attention, past_key_value, llama)
        if ready is None:
            return native()
        parts, matrix, weights = ready
        key, value, index = past_key_value
        # Checked once per layer shape in each length regime of PyTorch's softmax and products.
        regime = (shape,) + tuple(index + 1 > bound for bound in (64, 128, 1024, 2048))
        if regime not in _verified:
            before = x.clone()
            mine = step(layer, parts, x, matrix, key, value, index, weights)
            mk, mv = key[:, :, index].clone(), value[:, :, index].clone()
            state['live'] = False       # the reference runs ComfyUI's operations throughout
            try:
                want, present = original(x=before, attention_mask=None, freqs_cis=freqs_cis,
                                         optimized_attention=optimized_attention, past_key_value=past_key_value)
            finally:
                state['live'] = True
            same = all(torch.equal(p.view(torch.int16), r.view(torch.int16)) for p, r in
                       ((mine, want), (mk, key[:, :, index]), (mv, value[:, :, index])))
            _verified[regime] = same
            if not same:
                _verified[shape] = False
                logging.warning('%s the fused layer did not match ComfyUI\'s at length %d; keeping the original.',
                                direct.TAG, index)
            return want, present
        ops.run_every_op()
        state['blocks'] += 1
        return step(layer, parts, x, matrix, key, value, index, weights), (key, value, index + 1)
    direct._override(state, layer, 'forward', forward)


# ---- Qwen3.5: gated-delta and gated-attention layers -----------------------------------------------------

def _plain_norm(norm, llama):
    return (type(norm) is llama.RMSNorm and 'forward' not in norm.__dict__
            and not norm._forward_hooks and not norm._forward_pre_hooks)


def _eligible_qwen35(layer, llama):
    mlp = layer.mlp
    if (mlp.merged_mlp or mlp.activation is not torch.nn.functional.silu
            or not _plain_norm(layer.input_layernorm, llama) or not _plain_norm(layer.post_attention_layernorm, llama)):
        return False
    linears = [mlp.gate_proj, mlp.up_proj, mlp.down_proj]
    if layer.layer_type == 'linear_attention':
        linears += [layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z, layer.linear_attn.out_proj]
    return all(direct.candidate(m) is not None for m in linears)


def _wrap_qwen35(state, layer):
    """One token through a Qwen3.5 layer. The gated-delta core stays ComfyUI's call (qwen35_decode fuses it), the
    attention of every fourth layer stays ComfyUI's; norms, projections, SwiGLU and residuals are the kernels'."""
    import comfy.ops as ops
    original = layer.forward
    linear = layer.layer_type == 'linear_attention'
    mlp = layer.mlp
    norms = (layer.input_layernorm, layer.post_attention_layernorm)
    key = ('qwen35', linear, mlp.gate_proj.in_features, mlp.gate_proj.out_features)

    def scale(norm, x):
        w = norm.scale()
        return w if type(w) in (torch.Tensor, torch.nn.Parameter) and w.dtype == x.dtype and w.device == x.device \
            and w.is_contiguous() else None

    def mixer(x, weight, kv):
        """The gated-delta half: h = out_proj(delta(norm(x))), added to x."""
        net = layer.linear_attn
        dp, dz, do = (direct.current(m) for m in (net.in_proj_qkv, net.in_proj_z, net.out_proj))
        h = rms(x, weight, norms[0].eps)
        total = dp.n + dz.n
        both = torch.empty((1, 1, total), device=x.device, dtype=torch.bfloat16)
        direct.library(dp.kind).gemv3(*dp.args, *dz.args, *dz.args, h, both, dp.n, dz.n, dp.k, total, **direct._groups(total))
        core = _delta_core(net, h, both[..., :dp.n], both[..., dp.n:], kv)
        return direct.gemv(do, core.reshape(1, 1, -1), residual=x)

    @functools.wraps(original)
    def forward(x, attention_mask=None, freqs_cis=None, optimized_attention=None, past_key_value=None):
        def native():
            return original(x, attention_mask=attention_mask, freqs_cis=freqs_cis,
                            optimized_attention=optimized_attention, past_key_value=past_key_value)
        kv = past_key_value
        if (_verified.get(key) is False or not state['live'] or x.ndim != 3 or direct._rows(x) != 1 or kv is None
                or linear and (kv.g_decay is None or not kv.decode_step(1))):
            return native()
        parts = [direct.current(m) for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)]
        if linear:
            net = layer.linear_attn
            more = [direct.current(m) for m in (net.in_proj_qkv, net.in_proj_z, net.out_proj)]
            if any(p is None for p in more) or more[0].kind != more[1].kind:
                return native()
        weights = [scale(n, x) for n in norms]
        if any(p is None for p in parts) or any(w is None for w in weights) or parts[0].kind != parts[1].kind:
            return native()
        check = key not in _verified
        if check and linear:        # the delta core commits the previous step into its state: compare from one snapshot
            saved = [t.clone() for t in (kv.conv_state, kv.recurrent_state, kv.qkv_buf, kv.proj_buf, kv.gates_buf, kv.sumsq_buf)]
        before = x.clone() if check else None
        ops.run_every_op()
        if linear:
            h, present = mixer(x, weights[0], kv), kv
        else:
            a, present = layer.self_attn(rms(x, weights[0], norms[0].eps), attention_mask=attention_mask, freqs_cis=freqs_cis,
                                         optimized_attention=optimized_attention, past_key_value=kv)
            h = torch.add(x, a, out=x)
        # like the original, the result lands in the input buffer
        out = feed_forward(*parts, weights[1], norms[1].eps, h, out=None if check else x)
        if not check:
            state['blocks'] += 1
            return out, present
        if linear:
            for t, s in zip((kv.conv_state, kv.recurrent_state, kv.qkv_buf, kv.proj_buf, kv.gates_buf, kv.sumsq_buf), saved):
                t.copy_(s)
        state['live'] = False
        try:
            want, present = original(before, attention_mask=attention_mask, freqs_cis=freqs_cis,
                                     optimized_attention=optimized_attention, past_key_value=past_key_value)
        finally:
            state['live'] = True
        _verified[key] = torch.equal(want.view(torch.int16), out.view(torch.int16))
        if not _verified[key]:
            logging.warning('%s the fused Qwen3.5 layer did not match ComfyUI\'s; keeping the original.', direct.TAG)
        # ComfyUI's layer leaves its result in the input buffer, and ACE Music Flash reads it there
        return x.copy_(want), present
    direct._override(state, layer, 'forward', forward)


def _delta_core(net, x, proj, z, kv):
    """GatedDeltaNet's decode branch between its projections, as ComfyUI writes it."""
    import comfy.ops as ops
    import comfy_kitchen
    from comfy_kitchen.tensor import QuantizedTensor
    with ops.CastBiasWeightContext(net.conv1d, proj, offloadable=True) as (weight, bias):
        comfy_kitchen.deltanet_conv_step_deferred(proj, kv.conv_state, weight, bias, kv.proj_buf, kv.qkv_buf, kv.ctl)
    with ops.CastBiasWeightContext(net.in_proj_a, x, offloadable=True) as (wa, _), \
            ops.CastBiasWeightContext(net.in_proj_b, x, offloadable=True) as (wb, _):
        wa, wb = (w.dequantize() if isinstance(w, QuantizedTensor) else w for w in (wa, wb))
        return comfy_kitchen.gated_delta_decode_deferred(
            x, wa, wb, kv.dt_bias, kv.g_decay, kv.recurrent_state, net.key_dim, net.num_key_heads, net.key_head_dim ** -0.5,
            z, kv.norm_weight, net.norm.eps, kv.qkv_buf, kv.gates_buf, kv.sumsq_buf, kv.ctl)
