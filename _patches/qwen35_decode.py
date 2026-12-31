"""Qwen3.5 token generation on MPS: the gated-delta decode step, exact and fused.

Qwen3.5's linear-attention layers decode through two Kitchen functions,
`deltanet_conv_step_deferred` and `gated_delta_decode_deferred`. They are CUDA
kernels; everywhere else Kitchen runs a PyTorch stand-in that reproduces the
kernel's semantics with the control vector (`ctl`) kept on the device. Not
knowing how many of the token slots are live (8, or 16 from Kitchen 0.2.43), the
stand-in replays all of them on every step and masks the dead ones, and it
selects rows with device indices. On MPS that is about 7,000 small GPU operations per generated token for
Qwen3.5-9B, against 250 projections.

Two layers of this patch, both byte-identical to the stand-in:

1. **Live slots only, in PyTorch.** ComfyUI builds `ctl` on the host and copies
   it to the device (`LinearKV.prepare`), so the host copy says which slots are
   live. The same PyTorch operations then run on those only:
   - every reduction and matrix product keeps its original operand shapes;
   - a dead slot of the original is `state * 1 + 0 * 0`. Its only effect on the
     bits is turning a `-0.0` state element into `+0.0`, which one `state + 0`
     reproduces;
   - the output product of a replayed slot is discarded by the original and is
     not computed;
   - the side buffers are written for the live rows only. The original
     zero-fills the others and never reads them unmasked.

2. **Two Metal kernels per layer** (`qwen35_decode.metal`): the conv step, and
   gates + replay + delta rule + RMS norm + gate. They reproduce what MPS
   computes for each operation: the accumulation order of the 128-term matrix
   product (64 fused-multiply lanes, adjacent tree), of the RMS mean (32
   sequential lanes, adjacent tree) and of the 4-tap sum; `precise` exp, log
   and sqrt; PyTorch's own log1p for softplus; activations through lookup tables
   that PyTorch fills over all 65,536 BF16 inputs. PyTorch handles the 128-term
   sum over the middle axis. Above eight rows the reduction order can change,
   so PyTorch sums Q and K separately and finishes the RMS norm and gate.
   These orders belong to this PyTorch and macOS, so the first decode of each
   layer shape runs 20 steps including a full-width tree through both paths and keeps the kernels
   only if every state, buffer row and output matches bit for bit.

Not covered: a state that already holds inf or NaN, where the original's dead
slots would spread NaN and this keeps the values.

`ASFP8_QWEN35_DECODE=0` restores Kitchen's stand-in; `ASFP8_QWEN35_DECODE_KERNEL=0`
keeps the PyTorch live-slot path. `ASFP8_QWEN35_DECODE_CHECK=1` compares the host
control vector with the device copy on every call (slow).
"""
import functools
import logging
import os
import random
import weakref
from pathlib import Path

import torch

TAG = '[AppleSilicon-Optimized/qwen35_decode]'
_installed = False
_calls = 0
_kernel_calls = 0
_dead = False
_index_cache = {}
_zero = {}
_library = None
_kernel_dead = False
_tested = {}        # (channels, slots) -> the kernels reproduced the PyTorch path on this machine
_tables = {}


def _enabled():
    return not _dead and os.environ.get('ASFP8_QWEN35_DECODE', '1') == '1'


def _control(ctl, slot_max):
    """(pending, parity, slots, parent, prog) from the host copy of ctl, or None."""
    tracker = getattr(ctl, '_as_tracker', None)
    if tracker is None or ctl.device.type != 'mps':
        return None
    host = tracker['host'][tracker['parity']].tolist()
    if len(host) != 2 + 3 * slot_max:
        return None
    if os.environ.get('ASFP8_QWEN35_DECODE_CHECK') == '1' and ctl.tolist() != host:
        raise RuntimeError(f'{TAG} host control vector differs from the device copy')
    pending, parity = host[0], host[1]
    slots = host[2:2 + slot_max]
    parent = host[2 + slot_max:2 + 2 * slot_max]
    prog = host[2 + 2 * slot_max:]
    if not (0 <= pending <= slot_max and parity in (0, 1)
            and all(0 <= s < slot_max for s in slots[:pending])):
        return None
    return pending, parity, slots, parent, prog


def _index(values, device):
    """A device index tensor for a small tuple of row numbers (reused across tokens)."""
    key = (values, str(device))
    idx = _index_cache.get(key)
    if idx is None:
        if len(_index_cache) > 8192:
            _index_cache.clear()
        idx = _index_cache[key] = torch.tensor(values, dtype=torch.long, device=device)
    return idx


def _take(buf, dim, rows):
    """buf[..., rows, ...] along dim: a slice when the rows are 0..n-1, else index_select."""
    if rows == tuple(range(len(rows))):
        return buf.narrow(dim, 0, len(rows))
    return buf.index_select(dim, _index(rows, buf.device))


def _positive_zero(device):
    z = _zero.get(str(device))
    if z is None:
        z = _zero[str(device)] = torch.zeros((), dtype=torch.float32, device=device)
    return z


def _kernels_wanted():
    return not _kernel_dead and os.environ.get('ASFP8_QWEN35_DECODE_KERNEL', '1') == '1'


def _lib():
    global _library, _kernel_dead
    if _library is None and not _kernel_dead:
        try:
            _library = torch.mps.compile_shader(Path(__file__).with_suffix('.metal').read_text())
        except Exception as exc:
            _kernel_dead = True
            logging.warning('%s kernels unavailable, keeping the PyTorch path: %s', TAG, exc)
    return _library


def _luts(device):
    """Activation tables over every BF16 bit pattern, filled by the same MPS ops the stand-in runs."""
    tables = _tables.get(str(device))
    if tables is None:
        import numpy as np
        bits = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16).copy())
        vals = bits.view(torch.bfloat16).to(device)
        y = vals.float()
        tables = _tables[str(device)] = (
            (y / (1.0 + torch.exp(-y))).to(torch.bfloat16),     # the conv step's activation
            vals.sigmoid(),
            torch.nn.functional.silu(vals))
    return tables


def _plain(t):
    return t.is_contiguous() and t.storage_offset() == 0


def _readable(t):
    return t if _plain(t) else t.clone(memory_format=torch.contiguous_format)


def _conv_kernel(proj, conv_state, conv_w, conv_b, proj_buf, qkv_buf, ctl, seq, parity, slot_max=8):
    """The whole conv step in one kernel. False when this call is outside what the kernel covers."""
    batch, _, channels = proj.shape
    bf = torch.bfloat16
    if (conv_b is not None or batch != 1 or seq > slot_max or conv_state.shape[2] != 3 or conv_w.shape != (channels, 4)
            or not (proj.dtype == conv_state.dtype == conv_w.dtype == proj_buf.dtype == qkv_buf.dtype == bf)
            or tuple(proj_buf.shape) != (2, 1, slot_max, channels) or tuple(qkv_buf.shape) != (2, 1, channels, slot_max)
            or ctl.numel() != 2 + 3 * slot_max or slot_max > 16
            or not (_plain(conv_state) and _plain(proj_buf) and _plain(qkv_buf) and _plain(ctl))
            or ctl.dtype != torch.int32):
        return False
    lib = _lib()
    if lib is None:
        return False
    tracker = ctl._as_tracker
    scratch = tracker.setdefault('_as_qk32', {})
    entry = scratch.get(id(qkv_buf))
    if entry is None:
        entry = scratch[id(qkv_buf)] = {'buf': torch.empty(channels * slot_max, dtype=torch.float32, device=proj.device), 'owner': qkv_buf}
    lib.conv_step(_readable(proj), conv_state, _readable(conv_w), proj_buf, qkv_buf, entry['buf'], ctl,
                  _luts(proj.device)[0], channels, seq, 3, channels, slot_max, threads=channels, group_size=128)
    entry['stamp'] = (parity, seq)
    return True


def _decode_kernel(x, w_a, w_b, dt_bias, g_decay, state, key_dim, num_key_heads, scale, z, norm_weight, eps,
                   qkv_buf, gates_buf, sumsq_buf, ctl, seq, parity, slot_max=8):
    """Gates, replay, delta rule, RMS norm and gate in one kernel. None when not covered."""
    batch = x.shape[0]
    heads, key_dim_head, value_dim = state.shape[1], state.shape[2], state.shape[3]
    channels = 2 * key_dim + heads * value_dim
    bf, f32 = torch.bfloat16, torch.float32
    entry = getattr(ctl, '_as_tracker', {}).get('_as_qk32', {}).get(id(qkv_buf))
    if (entry is None or entry.get('stamp') != (parity, seq) or batch != 1 or seq > slot_max or key_dim_head != 128 or value_dim != 128
            or key_dim != num_key_heads * 128 or heads % num_key_heads
            or not (x.dtype == z.dtype == norm_weight.dtype == qkv_buf.dtype == bf)
            or not (state.dtype == gates_buf.dtype == sumsq_buf.dtype == dt_bias.dtype == g_decay.dtype == f32)
            or tuple(qkv_buf.shape) != (2, 1, channels, slot_max) or tuple(gates_buf.shape) != (2, 1, slot_max, heads, 2)
            or tuple(sumsq_buf.shape) != (2, 1, slot_max, num_key_heads, 2) or z.numel() != seq * heads * 128
            or ctl.numel() != 2 + 3 * slot_max or slot_max > 16
            or norm_weight.numel() != 128 or dt_bias.numel() != heads or g_decay.numel() != heads
            or not (_plain(state) and _plain(qkv_buf) and _plain(gates_buf) and _plain(sumsq_buf) and _plain(ctl))):
        return None
    lib = _lib()
    if lib is None:
        return None
    entry['stamp'] = None
    a = torch.nn.functional.linear(x, w_a)      # [1, S, Hv] bf16
    b = torch.nn.functional.linear(x, w_b)
    # the q and k rows as the conv kernel left them in fp32: [1, 2 * Hk, 128, S]
    qk = entry['buf'][:2 * key_dim * seq].view(1, 2 * num_key_heads, 128, seq)
    # On a full 16-row verify, combining Q and K changes MPS's reduction
    # order for 16 heads. Match Kitchen's two reductions on wider calls.
    if seq > 8:
        q, k = qk.chunk(2, dim=1)
        ss = torch.cat((q.square().sum(2), k.square().sum(2)), dim=1)
    else:
        ss = qk.square().sum(2)
    out = torch.empty((1, seq, heads, 128), dtype=bf, device=x.device)
    _, sigmoid, silu = _luts(x.device)
    lib.delta_decode(state, qkv_buf, gates_buf, sumsq_buf, ss, _readable(a), _readable(b), _readable(dt_bias),
                     _readable(g_decay), _readable(z), _readable(norm_weight), sigmoid, silu, ctl, out,
                     seq, num_key_heads, heads // num_key_heads, float(scale), float(eps), 0.0, slot_max,
                     threads=heads * 128, group_size=128)
    return _norm_gate(out, z, norm_weight, eps) if seq > 8 else out


def _conv(original, slot_max, proj, conv_state, conv_w, conv_b, proj_buf, qkv_buf, ctl, kernel=None):
    control = _control(ctl, slot_max) if _enabled() else None
    batch, seq, channels = proj.shape
    if control is None or not 1 <= seq <= slot_max:
        return original(proj, conv_state, conv_w, conv_b, proj_buf, qkv_buf, ctl)
    pending, parity, slots, parent, _ = control
    global _calls, _kernel_calls
    if kernel or (kernel is None and _kernels_wanted() and _tested.get((channels, slot_max))):
        if _conv_kernel(proj, conv_state, conv_w, conv_b, proj_buf, qkv_buf, ctl, seq, parity, slot_max):
            _calls += 1
            _kernel_calls += 1
            return
    window = conv_state.shape[2]
    taps = conv_w.shape[1]
    # committed window = the last `window` of [conv_state, the accepted previous rows]
    if pending:
        prev = _take(proj_buf[1 - parity], 1, tuple(slots[:pending])).transpose(1, 2)   # [B, C, pending]
        committed = torch.cat([conv_state, prev], dim=2)[:, :, pending:pending + window]
        conv_state.copy_(committed)
        committed = conv_state
    else:
        committed = conv_state
    win = torch.cat([committed, proj.transpose(1, 2)], dim=2).float()   # [B, C, window + S]
    # tap d of row s: its own projection, then its ancestors through parent[], then the
    # committed window, newest first
    src = []
    for s in range(seq):
        p, missing = s, 0
        src.append(window + s)
        for _ in range(1, taps):
            p = parent[p] if p >= 0 else -1
            if p < 0:
                missing += 1
            src.append(window + p if p >= 0 else window - missing)
    if min(src) < 0 or max(src) >= window + seq:
        return original(proj, conv_state, conv_w, conv_b, proj_buf, qkv_buf, ctl)
    gathered = win.index_select(2, _index(tuple(src), win.device)).view(batch, channels, seq, taps)
    acc = (gathered * conv_w.float().flip(1).view(1, channels, 1, taps)).sum(-1)
    if conv_b is not None:
        acc = acc + conv_b.float().view(1, channels, 1)
    y = acc.to(proj.dtype).float()
    out = (y / (1.0 + torch.exp(-y))).to(proj.dtype)    # [B, C, S]
    qkv_buf[parity, :, :, :seq] = out
    proj_buf[parity, :, :seq] = proj
    _calls += 1


def _decode(original, slot_max, x, w_a, w_b, dt_bias, g_decay, state, key_dim, num_key_heads, scale,
            z, norm_weight, eps, qkv_buf, gates_buf, sumsq_buf, ctl, kernel=None):
    control = _control(ctl, slot_max) if _enabled() else None
    batch, seq, _ = x.shape
    if control is None or not 1 <= seq <= slot_max:
        return original(x, w_a, w_b, dt_bias, g_decay, state, key_dim, num_key_heads, scale,
                        z, norm_weight, eps, qkv_buf, gates_buf, sumsq_buf, ctl)
    pending, parity, slots, _, prog = control
    rows = [p & 15 for p in prog[:seq]]
    if any(r >= seq for r in rows):
        return original(x, w_a, w_b, dt_bias, g_decay, state, key_dim, num_key_heads, scale,
                        z, norm_weight, eps, qkv_buf, gates_buf, sumsq_buf, ctl)
    heads, key_dim_head, value_dim = state.shape[1], state.shape[2], state.shape[3]
    groups = heads // num_key_heads
    dtype = x.dtype
    global _calls, _kernel_calls
    channels = 2 * key_dim + heads * value_dim
    if kernel is None and _kernels_wanted() and (channels, slot_max) not in _tested:
        _tested[(channels, slot_max)] = _selftest(num_key_heads, heads, x.device, slot_max)
    if kernel or (kernel is None and _kernels_wanted() and _tested.get((channels, slot_max))):
        out = _decode_kernel(x, w_a, w_b, dt_bias, g_decay, state, key_dim, num_key_heads, scale, z, norm_weight, eps,
                             qkv_buf, gates_buf, sumsq_buf, ctl, seq, parity, slot_max)
        if out is not None:
            _calls += 1
            _kernel_calls += 1
            return out

    # gates of the current rows: bf16 projections and sigmoid, fp32 softplus and exp
    beta = torch.nn.functional.linear(x, w_b).sigmoid().float()     # [B, S, Hv]
    aa = torch.nn.functional.linear(x, w_a).float() + dt_bias
    decay = torch.exp(g_decay * torch.nn.functional.softplus(aa))
    cur = qkv_buf[parity][:, :, :seq]                               # [B, C, S]
    cur_q = cur[:, :key_dim].reshape(batch, num_key_heads, key_dim_head, seq).float()
    cur_k = cur[:, key_dim:2 * key_dim].reshape(batch, num_key_heads, key_dim_head, seq).float()
    cur_v = cur[:, 2 * key_dim:].reshape(batch, heads, value_dim, seq).float()
    cur_ss = torch.stack([cur_q.square().sum(2), cur_k.square().sum(2)], dim=-1)    # [B, Hk, S, 2]
    gates_buf[parity, :, :seq] = torch.stack([decay, beta], dim=-1)
    sumsq_buf[parity, :, :seq] = cur_ss.transpose(1, 2)

    def normalized(q, k, ss):
        n = ss.sqrt().clamp(min=1e-12).unsqueeze(2)                 # [B, Hk, 1, T, 2]
        if q is not None:
            q = (q / n[..., 0] * scale).repeat_interleave(groups, dim=1)
        k = (k / n[..., 1]).repeat_interleave(groups, dim=1)
        return q, k

    def update(st, k, v, decay, beta):
        # k [B, Hv, DK], v [B, Hv, DV], decay/beta [B, Hv]
        sgs = st * decay[:, :, None, None]
        kvm = torch.einsum("bhk,bhkv->bhv", k, sgs)
        delta = (v - kvm) * beta[:, :, None]
        return sgs + k[:, :, :, None] * delta[:, :, None, :]

    st = state
    if pending:
        live = tuple(slots[:pending])
        prev = _take(qkv_buf[1 - parity], 2, live)                  # [B, C, pending]
        prev_k = prev[:, key_dim:2 * key_dim].reshape(batch, num_key_heads, key_dim_head, pending).float()
        prev_v = prev[:, 2 * key_dim:].reshape(batch, heads, value_dim, pending).float()
        prev_gates = _take(gates_buf[1 - parity], 1, live)          # [B, pending, Hv, 2]
        prev_ss = _take(sumsq_buf[1 - parity], 1, live).transpose(1, 2)     # [B, Hk, pending, 2]
        _, k = normalized(None, prev_k, prev_ss)       # a replayed row's query only feeds a discarded output
        for i in range(pending):
            st = update(st, k[..., i], prev_v[..., i], prev_gates[:, i, :, 0], prev_gates[:, i, :, 1])
    if pending < slot_max:
        # what the original's masked slots do to the bits: -0.0 becomes +0.0
        st = st + _positive_zero(st.device)
    state.copy_(st)

    q, k = normalized(cur_q, cur_k, cur_ss)
    oc = torch.empty((batch, seq, heads, value_dim), dtype=torch.float32, device=x.device)
    for e in range(seq):
        row = rows[e]
        n = update(st, k[..., row], cur_v[..., row], decay[:, row], beta[:, row])
        oc[:, row] = torch.einsum("bhk,bhkv->bhv", q[..., row], n)
        if prog[e] & 32:
            st = n

    _calls += 1
    return _norm_gate(oc.to(dtype), z, norm_weight, eps)


def _norm_gate(oc, z, norm_weight, eps):
    """Match Kitchen's RMS reduction and single rounding before the SiLU gate."""
    x = oc.float()
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    y = (x * rstd * norm_weight.float()).to(oc.dtype)
    return y * torch.nn.functional.silu(z.view_as(oc))


def _random_tree(rnd, seq):
    """A verify program as ComfyUI builds them: parent[] and prog[] (row | commit << 5, depth first)."""
    parent = [-1] + [rnd.randrange(-1, r) if rnd.random() < .3 else r - 1 for r in range(1, seq)]
    if rnd.random() < .5:
        parent = [-1] + list(range(seq - 1))
    children = {r: [c for c in range(seq) if parent[c] == r] for r in range(-1, seq)}
    prog = []

    def walk(r, chain):
        for j, c in enumerate(children[r]):
            on_chain = chain and j == 0
            prog.append(c | (32 if on_chain else 0))
            walk(c, on_chain)
    walk(-1, True)
    return parent, prog


def compare_paths(num_key_heads, heads, device, steps=(('single', 6), ('tree', 14)), seed=0, reference=None, hidden=64,
                  slot_max=8, max_rows=8):
    """Run the same random decode steps through two paths and compare every result bit for bit.

    The second path is the kernels; the first is the PyTorch live-slot path, or `reference`
    (conv, decode) callables such as Kitchen's stand-in. Returns (identical, kernel_calls)."""
    window, taps = 3, 4
    key_dim = num_key_heads * 128
    channels = 2 * key_dim + heads * 128
    bf = torch.bfloat16
    g, rnd = torch.Generator().manual_seed(seed), random.Random(seed)

    def R(*shape, dtype=bf, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(dtype).to(device)
    w_a, w_b = R(heads, hidden, scale=.1), R(heads, hidden, scale=.1)
    dt_bias, g_decay = R(heads, dtype=torch.float32), -torch.rand(heads, generator=g).to(device)
    conv_w, norm_w = R(channels, taps, scale=.5), R(128)

    def side():
        gg = torch.Generator().manual_seed(seed + 1)

        def E(*shape, dtype):       # stands in for torch.empty's leftovers
            return torch.randn(*shape, generator=gg).to(dtype).to(device)
        state = (torch.randn(1, heads, 128, 128, generator=gg) * .05).to(device)
        state[0, 0, :4, :4] = -0.0
        state[0, 1 % heads, 0, :8] = 1e-42
        state[0, 2 % heads, 0, :8] = -1e-44
        ctl = torch.zeros(2 + 3 * slot_max, dtype=torch.int32, device=device)
        tracker = {'host': torch.zeros((2, 2 + 3 * slot_max), dtype=torch.int32), 'parity': 0}
        ctl._as_tracker = tracker
        return dict(state=state, conv_state=E(1, channels, window, dtype=bf), qkv=E(2, 1, channels, slot_max, dtype=bf),
                    proj=E(2, 1, slot_max, channels, dtype=bf), gates=E(2, 1, slot_max, heads, 2, dtype=torch.float32).abs(),
                    sumsq=E(2, 1, slot_max, num_key_heads, 2, dtype=torch.float32).abs(), ctl=ctl, tracker=tracker)
    a, b = side(), side()
    before = _kernel_calls
    parity = prev_seq = 0

    def bits(t):
        return t.float().cpu().reshape(-1).view(torch.int32)
    for mode, count in steps:
        for _ in range(count):
            seq = 1 if mode == 'single' else max_rows if mode == 'full' else rnd.randrange(1, max_rows + 1)
            pending = min(prev_seq, 1) if mode == 'single' else rnd.randrange(0, prev_seq + 1)
            slots = list(range(slot_max))
            if mode != 'single' and pending:
                slots[:pending] = rnd.sample(range(prev_seq), pending)
            parent, prog = ([-1] * slot_max, list(range(slot_max))) if mode == 'single' else _random_tree(rnd, seq)
            parent = parent + [-1] * (slot_max - len(parent))
            prog = prog + list(range(len(prog), slot_max))
            parity ^= 1
            host = torch.tensor([pending, parity] + slots + parent + prog, dtype=torch.int32)
            proj, x, z = R(1, seq, channels), R(1, seq, hidden), R(1, seq, heads * 128)
            outs = []
            for s, use_kernel in ((a, False), (b, True)):
                s['tracker']['parity'] = parity
                s['tracker']['host'][parity] = host
                s['ctl'].copy_(host)
                args_c = (proj, s['conv_state'], conv_w, None, s['proj'], s['qkv'], s['ctl'])
                args_d = (x, w_a, w_b, dt_bias, g_decay, s['state'], key_dim, num_key_heads, 128 ** -0.5, z, norm_w, 1e-6,
                          s['qkv'], s['gates'], s['sumsq'], s['ctl'])
                if not use_kernel and reference is not None:
                    reference[0](*args_c)
                    outs.append(reference[1](*args_d))
                else:
                    _conv(None, slot_max, *args_c, kernel=use_kernel)
                    outs.append(_decode(None, slot_max, *args_d, kernel=use_kernel))
            same = (torch.equal(bits(outs[0]), bits(outs[1])) and torch.equal(bits(a['state']), bits(b['state']))
                    and torch.equal(bits(a['conv_state']), bits(b['conv_state']))
                    and torch.equal(bits(a['qkv'][parity][:, :, :seq]), bits(b['qkv'][parity][:, :, :seq]))
                    and torch.equal(bits(a['proj'][parity][:, :seq]), bits(b['proj'][parity][:, :seq]))
                    and torch.equal(bits(a['gates'][parity][:, :seq]), bits(b['gates'][parity][:, :seq]))
                    and torch.equal(bits(a['sumsq'][parity][:, :seq]), bits(b['sumsq'][parity][:, :seq])))
            if not same:
                return False, _kernel_calls - before
            prev_seq = seq
    return True, _kernel_calls - before


def _selftest(num_key_heads, heads, device, slot_max=8):
    """Do the kernels reproduce the PyTorch path on this machine, OS and PyTorch? Once per layer shape."""
    global _calls, _kernel_calls
    saved = _calls, _kernel_calls
    try:
        same, ran = compare_paths(num_key_heads, heads, device, slot_max=slot_max, max_rows=slot_max,
                                  steps=(('single', 5), ('full', 1), ('single', 1), ('tree', 13)))
        ok = same and ran == 40       # both kernels on every one of the 20 steps
    except Exception as exc:
        logging.warning('%s kernel self-test failed to run (%s); keeping the PyTorch path.', TAG, exc)
        ok = False
    _calls, _kernel_calls = saved
    if ok:
        logging.info('%s fused decode kernels verified against the PyTorch path (%d key heads, %d value heads).',
                     TAG, num_key_heads, heads)
    else:
        logging.warning('%s fused decode kernels do not reproduce the PyTorch path here; keeping the PyTorch path.', TAG)
    return ok


def _ordered_upload(ctl):
    """Give `ctl.copy_(host, non_blocking=True)` a source that nobody overwrites.

    ComfyUI reuses a host row every other step and waits for its previous copy only on CUDA. On MPS the copy is a
    command that reads the host memory when the GPU gets there. A loop that does not read every token back (ACE Music
    Flash reads every eighth) overwrites the row before that, and the step replays tokens it should not. The few
    distinct vectors of a generation are kept as they were instead."""
    if ctl.device.type != 'mps':
        return
    kept = {}
    copy = torch.Tensor.copy_
    ref = weakref.ref(ctl)

    def copy_(source, non_blocking=False):
        if source.device.type == 'cpu':
            source = kept.setdefault(tuple(source.tolist()), source.clone())
        return copy(ref(), source, non_blocking=non_blocking)
    ctl.copy_ = copy_


def _guard(fast, original, name):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        if kwargs or not _enabled():
            return original(*args, **kwargs)
        return fast(*args)
    return wrapped


def install():
    global _installed
    if _installed or not torch.backends.mps.is_available():
        return
    try:
        import comfy_kitchen.gated_delta as gd
        from comfy.text_encoders.qwen35 import LinearKV
    except ImportError:
        return
    conv = getattr(gd, '_conv_deferred_torch', None)
    decode = getattr(gd, '_decode_deferred_torch', None)
    slot_max = getattr(gd, 'SLOT_MAX', None)
    make = getattr(LinearKV, 'deferred_tracker', None)
    if conv is None or decode is None or slot_max not in (8, 16) or make is None:
        from . import route_status
        route_status.stand_down('Qwen3.5 decode step', "Comfy Kitchen's gated-delta module differs from the versions this release was checked on")
        return  # a different Kitchen: keep its own path

    def tracked(device):
        tracker = make(device)
        try:
            # every layer shares this tensor: the decode functions find the host copy through it
            tracker['ctl']._as_tracker = tracker
            _ordered_upload(tracker['ctl'])
        except Exception:
            pass
        return tracker
    LinearKV.deferred_tracker = staticmethod(tracked)
    gd._conv_deferred_torch = _guard(functools.partial(_conv, conv, slot_max), conv, 'conv')
    gd._decode_deferred_torch = _guard(functools.partial(_decode, decode, slot_max), decode, 'decode')
    _installed = True
    logging.info('%s exact gated-delta decode enabled.', TAG)
